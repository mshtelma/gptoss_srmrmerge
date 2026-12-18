"""Merge a LoRA adapter into a native MXFP4 GPT-OSS checkpoint.

``merge_lora`` writes one merged model per method. Attention weights become ``bf16(W + s * B @ A)`` with every method.
For the experts:

- ``mr`` and ``sr`` keep MXFP4. Every block of 32 values keeps its E8M0 scale byte, and only the 4-bit codes change,
  to a rounding of ``D(W) + s * B_e @ A_e`` onto that block's grid. ``mr``, matched rounding, multiplies each output
  row's update by the factor, found by bisection over [0.25, 1000], whose round-to-nearest result has a projection
  onto the update closest to one; a row that no factor serves at least half of keeps its codes. ``sr``, stochastic
  rounding, rounds each value up with the probability that keeps its expectation, using random numbers fixed by the
  seed and the value's layer, matrix, expert and position. Every other byte of every shard is copied unchanged and
  checked afterwards, so the merged model has the base's files and size.
- ``bf16``, ``fp8`` and ``fp8-mr`` store the experts at higher precision; see ``export``.

Products are float32 with TF32 off. Only one factor pair and one expert's update are on the GPU at a time.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch

from . import export
from . import reference_mxfp4 as mx
from .adapter import LoraAdapter, LoraTarget
from .arithmetic import (
    GROUP,
    Stats,
    exact_float32,
    expert_update,
    expert_variates,
    merge_attention,
    moments,
    round_mxfp4,
)
from .checkpoints import COPY_CHUNK, TensorInfo, read_bytes, read_index, to_bytes, to_tensor
from .records import EXPERT_LOG, MergeResult, copy_metadata, describe_base, describe_target, finish
from .reference_matched import MATCHED_ITERATIONS, MATCHED_RANGE

METHODS = ("mr", "sr", "bf16", "fp8", "fp8-mr")
MXFP4_METHODS = ("mr", "sr")


def merge_lora(
    base_dir: Path,
    adapter: LoraAdapter,
    outputs: dict[str, Path],
    *,
    seed: int = 0,
    device: str = "cuda",
    inputs: dict | None = None,
) -> dict[str, MergeResult]:
    """Write one merged model per method in ``outputs`` (method -> new directory) and return their records.

    ``inputs`` describes where the base and adapter came from; it is stored in each ``merge.json``. The MXFP4
    methods share one pass over the base.
    """
    base_dir = Path(base_dir).resolve()
    outputs = {method: Path(path).resolve() for method, path in outputs.items()}
    _check(base_dir, adapter, outputs, device)
    results = {}
    if mxfp4 := {method: path for method, path in outputs.items() if method in MXFP4_METHODS}:
        results.update(_merge_mxfp4(base_dir, adapter, mxfp4, seed=seed, device=device, inputs=inputs))
    for method, path in outputs.items():
        if method not in MXFP4_METHODS:
            results[method] = export.write_model(base_dir, adapter, path, method, device=device, inputs=inputs)
    return results


def _check(base_dir: Path, adapter: LoraAdapter, outputs: dict[str, Path], device: str) -> None:
    if not outputs or set(outputs) - set(METHODS):
        raise ValueError(f"Choose merge methods from {METHODS}, not {sorted(outputs)}")
    if len(set(outputs.values())) != len(outputs):
        raise ValueError("Give each merge method its own output directory")
    for path in outputs.values():
        if {base_dir, adapter.directory.resolve()} & {path, *path.parents}:
            raise ValueError(f"Write the merged model outside the base and adapter directories: {path}")
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f"{path} already exists; delete it or choose another output directory")
    config = json.loads((base_dir / "config.json").read_text())
    if config.get("model_type") != "gpt_oss" or config.get("quantization_config", {}).get("quant_method") != "mxfp4":
        raise ValueError(f"{base_dir} is not a native MXFP4 GPT-OSS checkpoint, such as openai/gpt-oss-120b")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is available; set the device to 'cpu' only for small test checkpoints")


def _merge_mxfp4(base_dir: Path, adapter: LoraAdapter, outputs: dict[str, Path], *, seed, device, inputs):
    tensors = read_index(base_dir)
    shards = sorted({info.shard for info in tensors.values()})
    base_bytes = sum((base_dir / shard).stat().st_size for shard in shards)
    for path in outputs.values():
        path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(next(iter(outputs.values()))).free
    if free < base_bytes * len(outputs) + 4 * 1024**3:
        raise OSError(f"Need {base_bytes * len(outputs) / 1024**3:.0f} GiB of free disk, have {free / 1024**3:.0f} GiB")
    for path in outputs.values():
        copy_metadata(base_dir, path)

    by_shard: dict[str, list[tuple[str, TensorInfo]]] = defaultdict(list)
    for name in adapter.targets:
        by_shard[tensors[name].shard].append((name, tensors[name]))
    started = time.monotonic()
    merger = _TensorMerger(base_dir, tensors, adapter, outputs, seed=seed, device=device)
    base_hashes, output_hashes, kept = {}, defaultdict(dict), {}
    try:
        with torch.no_grad(), exact_float32():
            for number, shard in enumerate(shards, 1):
                destinations = {method: path / shard for method, path in outputs.items()}
                base_hashes[shard], hashes, kept[shard] = _rewrite_shard(
                    base_dir / shard, destinations, by_shard.get(shard, []), merger
                )
                for method, digest in hashes.items():
                    output_hashes[method][shard] = digest
                print(f"Shard {number}/{len(shards)} written: {shard}", flush=True)
    finally:
        merger.close()

    for path in outputs.values():
        for shard in shards:
            _verify_unchanged(path / shard, (base_dir / shard).stat().st_size, kept[shard])
    unchanged = len(tensors) - len(adapter.targets)
    print(f"Verified the bytes of all {unchanged} unchanged tensors in every output", flush=True)

    seconds = time.monotonic() - started
    results = {}
    for method, path in outputs.items():
        settings = {"seed": seed} if method == "sr" else {"range": MATCHED_RANGE, "iterations": MATCHED_ITERATIONS}
        record = {
            "method": method,
            "experts": "MXFP4 on the base's block scales",
            "inputs": inputs or {},
            "base": describe_base(base_dir, base_hashes),
            "adapter": {"path": str(adapter.directory), "files_sha256": adapter.file_hashes, "config": adapter.config},
            "settings": settings,
            "targets": {name: describe_target(target) for name, target in adapter.targets.items()},
            "stats": merger.stats[method].summary(),
            "unchanged_tensors_verified": unchanged,
            "versions": {"torch": torch.__version__},
            "seconds": round(seconds, 1),
        }
        results[method] = finish(path, record, output_hashes[method])
    if not any(target.kind == "experts" for target in adapter.targets.values()) and len(outputs) > 1:
        if len({json.dumps(output_hashes[method], sort_keys=True) for method in outputs}) != 1:
            raise AssertionError("An attention-only adapter must give the same model with every method")
    print(f"Merged in {seconds / 60:.1f} minutes", flush=True)
    return results


class _TensorMerger:
    """Merge the adapter's update into one base tensor for every method, accumulating statistics."""

    def __init__(self, base_dir: Path, tensors: dict, adapter: LoraAdapter, outputs: dict[str, Path], *, seed, device):
        self.base_dir, self.tensors, self.adapter = base_dir, tensors, adapter
        self.methods = tuple(outputs)
        self.seed, self.device = int(seed), device
        self.stats = {method: Stats() for method in self.methods}
        self.expert_logs = {method: (path / EXPERT_LOG).open("w") for method, path in outputs.items()}

    def __call__(self, name: str, data: bytes) -> dict[str, bytes]:
        target = self.adapter.targets[name]
        if target.kind == "attention":
            return self._attention(target, data)
        return self._experts(target, data)

    def close(self) -> None:
        for log in self.expert_logs.values():
            log.close()

    def _attention(self, target: LoraTarget, data: bytes) -> dict[str, bytes]:
        weight = to_tensor(data, self.tensors[target.weight]).to(self.device)
        a, b = (factor.to(self.device, dtype=torch.float32) for factor in self.adapter.load(target))
        merged, values = merge_attention(weight, a, b, target.scale)
        for method in self.methods:
            self.stats[method].counts["attention_tensors"] += 1
            self.stats[method].add(("attention",), values)
        merged_bytes = to_bytes(merged)
        return {method: merged_bytes for method in self.methods}

    def _experts(self, target: LoraTarget, data: bytes) -> dict[str, bytes]:
        info = self.tensors[target.weight]
        scales_info = self.tensors[target.weight.removesuffix("_blocks") + "_scales"]
        a, b = self.adapter.load(target)
        experts, rows, columns = a.shape[0], b.shape[1], a.shape[-1]
        if info.shape[:2] != (experts, rows) or info.size * 2 != experts * rows * columns:
            raise ValueError(f"Packed expert axes do not match the update of {target.weight}")
        packed = to_tensor(data, info).reshape(experts, rows, columns // 2)
        scales = to_tensor(read_bytes(self.base_dir, scales_info), scales_info).reshape(experts, rows, columns // GROUP)
        merged = {method: packed.clone() for method in self.methods}
        for expert in range(experts):
            base_rows = mx.pack_mxfp4_rows(packed[expert].to(self.device), scales[expert].to(self.device), GROUP)
            delta = expert_update(target, a, b, expert, self.device)
            original = mx.dequantize_mxfp4_rows(base_rows, GROUP).float()
            for method in self.methods:
                variates = None
                if method == "sr":
                    variates = expert_variates(
                        target.layer, expert, target.projection, rows, columns, seed=self.seed, device=self.device
                    )
                new_rows, unmatched, matched = round_mxfp4(method, base_rows, delta, variates)
                codes, kept_scales = mx.split_mxfp4_rows(new_rows, GROUP)
                if not torch.equal(kept_scales.cpu(), scales[expert]):
                    raise AssertionError("The merge changed a block scale")
                merged[method][expert].copy_(codes.cpu())
                values = moments(delta, mx.dequantize_mxfp4_rows(new_rows, GROUP).float() - original)
                changed = mx.mxfp4_code_changes(base_rows, new_rows, GROUP)
                _count_expert(self.stats[method], self.expert_logs[method], target, expert, delta.numel(), values,
                              changed_codes=changed, unmatched_rows=unmatched, matched_rows=matched)  # fmt: skip
        print(f"Merged layer {target.layer} {target.projection}: {experts} experts", flush=True)
        return {method: to_bytes(value.reshape(info.shape)) for method, value in merged.items()}


def _count_expert(stats: Stats, log, target: LoraTarget, expert: int, elements: int, values: list[float], **counts):
    """Add one expert matrix's update to the statistics and to ``merge_experts.jsonl``."""
    stats.counts["expert_matrices"] += 1
    stats.counts["expert_elements"] += elements
    for key, value in counts.items():
        stats.counts[key] += value
    stats.add(("experts", target.projection), values)
    line = {"layer": target.layer, "projection": target.projection, "expert": expert, "elements": elements, **counts,
            "dot": values[0], "delta_squared": values[1], "served_squared": values[2]}  # fmt: skip
    log.write(json.dumps(line) + "\n")


def _rewrite_shard(source: Path, destinations: dict[str, Path], replacements: list, merge_tensor):
    """Copy one shard to every destination, replacing the adapted tensors' bytes.

    Return the source's SHA-256, each destination's SHA-256, and the unchanged byte ranges with their SHA-256.
    """
    source_hash = hashlib.sha256()
    output_hashes = {method: hashlib.sha256() for method in destinations}
    kept: list[tuple[int, int, str]] = []
    writers = {method: path.open("xb") for method, path in destinations.items()}
    try:
        with source.open("rb") as reader:
            position = 0

            def copy_until(end: int) -> None:
                nonlocal position
                start, range_hash = position, hashlib.sha256()
                while position < end:
                    chunk = reader.read(min(COPY_CHUNK, end - position))
                    if not chunk:
                        raise ValueError(f"{source} ended early")
                    source_hash.update(chunk)
                    range_hash.update(chunk)
                    for method, writer in writers.items():
                        writer.write(chunk)
                        output_hashes[method].update(chunk)
                    position += len(chunk)
                if end > start:
                    kept.append((start, end, range_hash.hexdigest()))

            for name, info in sorted(replacements, key=lambda item: item[1].start):
                copy_until(info.start)
                data = reader.read(info.size)
                if len(data) != info.size:
                    raise ValueError(f"{source} ends inside {name}")
                source_hash.update(data)
                position += info.size
                for method, merged in merge_tensor(name, data).items():
                    if len(merged) != info.size:
                        raise AssertionError(f"The merge changed the byte size of {name}")
                    writers[method].write(merged)
                    output_hashes[method].update(merged)
            copy_until(source.stat().st_size)
    finally:
        for writer in writers.values():
            writer.close()
    return source_hash.hexdigest(), {method: digest.hexdigest() for method, digest in output_hashes.items()}, kept


def _verify_unchanged(path: Path, size: int, kept: list[tuple[int, int, str]]) -> None:
    if path.stat().st_size != size:
        raise AssertionError(f"{path} has a different size than its base shard")
    with path.open("rb") as handle:
        for start, end, expected in kept:
            handle.seek(start)
            digest, remaining = hashlib.sha256(), end - start
            while remaining:
                chunk = handle.read(min(COPY_CHUNK, remaining))
                if not chunk:
                    raise AssertionError(f"{path} ended early")
                digest.update(chunk)
                remaining -= len(chunk)
            if digest.hexdigest() != expected:
                raise AssertionError(f"Bytes {start}-{end} of {path} differ from the base")
