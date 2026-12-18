"""Write a merged GPT-OSS checkpoint whose experts are stored in BF16 or FP8 instead of MXFP4.

The experts are decoded from MXFP4, the update is added in float32, and the sum is stored in Hugging Face's
unquantized layout, ``model.layers.<i>.mlp.experts.gate_up_proj`` as ``[experts, in, out]``:

- ``bf16``: the BF16 sum, the merge with the least rounding noise. About 214 GiB for GPT-OSS 120B.
- ``fp8``: the BF16 sum rounded to E4M3 with one scale per expert matrix, ``max|W| / 448``, stored as
  ``<name>.weight_scale``, with ``quantization_config`` set for vLLM's FP8 method and dynamic FP8 activations.
  About 111 GiB for GPT-OSS 120B.
- ``fp8-mr``: the same files, with the power-of-two scale and matched rounding of ``fp8.py``.

Experts the adapter does not adapt are converted too, with a zero update. Attention is merged into BF16 as in
``merge``, and stays BF16 in the FP8 models. Every other tensor is copied unchanged and checked afterwards.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import struct
import time
from pathlib import Path

import torch

from . import fp8
from . import reference_mxfp4 as mx
from .adapter import ATTENTION, LoraAdapter
from .arithmetic import GROUP, Stats, exact_float32, expert_update, merge_attention, merge_bf16, merge_fp8, moments
from .checkpoints import DTYPE_BYTES, TensorInfo, read_bytes, read_index, sha256_file, to_bytes, to_tensor
from .records import EXPERT_LOG, MergeResult, copy_metadata, describe_base, describe_target, finish
from .reference_matched import MATCHED_ITERATIONS, MATCHED_RANGE

METHODS = ("bf16", "fp8", "fp8-mr")
DESCRIPTIONS = {
    "bf16": "BF16 sum of the decoded base and the update",
    "fp8": "E4M3 of the BF16 sum, one max|W|/448 scale per expert matrix, round to nearest",
    "fp8-mr": "E4M3 on a power-of-two scale per expert matrix that keeps the base values, matched rounding",
}
EXPERT_BLOCKS = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)_blocks")


def fp8_quantization_config(layers: int) -> dict:
    """Return vLLM's FP8 config for FP8 experts, BF16 attention and dynamic FP8 activations."""
    attention = [f"model.layers.{layer}.self_attn.{projection}" for layer in range(layers) for projection in ATTENTION]
    return {"quant_method": "fp8", "activation_scheme": "dynamic", "ignored_layers": ["lm_head", *attention]}


def write_model(
    base_dir: Path, adapter: LoraAdapter, output: Path, method: str, *, device: str = "cuda", inputs: dict | None = None
) -> MergeResult:
    """Write the merged model for ``method`` (one of ``METHODS``) to the new directory ``output``."""
    if method not in METHODS:
        raise ValueError(f"Choose a method from {METHODS}, not {method}")
    base_dir, output = Path(base_dir), Path(output)
    tensors = read_index(base_dir)
    config = json.loads((base_dir / "config.json").read_text())
    shards = sorted({info.shard for info in tensors.values()})
    plans = {shard: plan_shard(tensors, shard, method) for shard in shards}
    size = sum(
        math.prod(shape) * DTYPE_BYTES[dtype]
        for plan in plans.values()
        for _, specs in plan
        for _, dtype, shape in specs
    )
    output.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output).free
    if free < size + 4 * 1024**3:
        raise OSError(f"Need {size / 1024**3:.0f} GiB of free disk, have {free / 1024**3:.0f} GiB")
    copy_metadata(base_dir, output, skip=("config.json", "model.safetensors.index.json"))

    started = time.monotonic()
    writer = _ExpertWriter(base_dir, tensors, adapter, method, device, output / EXPERT_LOG)
    shard_hashes, kept = {}, {}
    try:
        with torch.no_grad(), exact_float32():
            for number, shard in enumerate(shards, 1):
                specs = [spec for _, group in plans[shard] for spec in group]
                with _SafetensorsWriter(output / shard, specs) as file:
                    for name, _ in plans[shard]:
                        target = adapter.targets.get(name)
                        if EXPERT_BLOCKS.fullmatch(name):
                            for tensor_name, data in writer.experts(name):
                                file.write(tensor_name, data)
                        elif target is not None:
                            file.write(name, writer.attention(target))
                        else:
                            data = read_bytes(base_dir, tensors[name])
                            kept[name] = hashlib.sha256(data).hexdigest()
                            file.write(name, data)
                shard_hashes[shard] = file.digest.hexdigest()
                print(f"Shard {number}/{len(shards)} written: {shard}", flush=True)
    finally:
        writer.log.close()

    weight_map = {name: shard for shard, plan in plans.items() for _, specs in plan for name, _, _ in specs}
    index = {"metadata": {"total_size": size}, "weight_map": dict(sorted(weight_map.items()))}
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    output_config = {key: value for key, value in config.items() if key != "quantization_config"}
    if method != "bf16":
        output_config["quantization_config"] = fp8_quantization_config(config["num_hidden_layers"])
    (output / "config.json").write_text(json.dumps(output_config, indent=2))

    written = read_index(output)
    expected = {
        name: (dtype, tuple(shape)) for plan in plans.values() for _, specs in plan for name, dtype, shape in specs
    }
    if {name: (info.dtype, info.shape) for name, info in written.items()} != expected:
        raise AssertionError(f"{output} does not hold the planned tensors")
    for name, digest in kept.items():
        if hashlib.sha256(read_bytes(output, written[name])).hexdigest() != digest:
            raise AssertionError(f"{name} changed while copying")
    print(f"Verified the bytes of all {len(kept)} unchanged tensors", flush=True)
    seconds = time.monotonic() - started
    record = {
        "method": method,
        "experts": DESCRIPTIONS[method],
        "inputs": inputs or {},
        "base": describe_base(base_dir, {shard: sha256_file(base_dir / shard) for shard in shards}),
        "adapter": {"path": str(adapter.directory), "files_sha256": adapter.file_hashes, "config": adapter.config},
        "settings": {"layout": "Hugging Face [experts, in, out]", "attention": "BF16"}
        | ({"range": MATCHED_RANGE, "iterations": MATCHED_ITERATIONS} if method == "fp8-mr" else {}),
        "targets": {name: describe_target(target) for name, target in adapter.targets.items()},
        "stats": writer.stats.summary(),
        "unchanged_tensors_verified": len(kept),
        "versions": {"torch": torch.__version__},
        "seconds": round(seconds, 1),
    }
    print(f"Merged in {seconds / 60:.1f} minutes", flush=True)
    return finish(output, record, shard_hashes)


def plan_shard(tensors: dict[str, TensorInfo], shard: str, method: str) -> list[tuple[str, list]]:
    """Return the shard's tensors in order, each with the output tensors (name, dtype, shape) it becomes."""
    plan = []
    for name, info in sorted(((n, i) for n, i in tensors.items() if i.shard == shard), key=lambda item: item[1].start):
        if name.endswith("_scales") and EXPERT_BLOCKS.fullmatch(name.removesuffix("_scales") + "_blocks"):
            continue
        if match := EXPERT_BLOCKS.fullmatch(name):
            experts, rows = info.shape[:2]
            columns = info.size * 2 // (experts * rows)
            prefix = name.removesuffix("_blocks")
            specs = [(prefix, "BF16" if method == "bf16" else "F8_E4M3", (experts, columns, rows))]
            if method != "bf16":
                specs.append(
                    (f"{prefix}.weight_scale", "F32", (experts, 2) if match[2] == "gate_up_proj" else (experts,))
                )
            plan.append((name, specs))
        else:
            plan.append((name, [(name, info.dtype, info.shape)]))
    return plan


class _ExpertWriter:
    """Produce the merged bytes of attention weights and expert tensors, accumulating statistics."""

    def __init__(self, base_dir: Path, tensors: dict, adapter: LoraAdapter, method: str, device, log_path: Path):
        self.base_dir, self.tensors, self.adapter, self.method, self.device = base_dir, tensors, adapter, method, device
        self.stats = Stats()
        self.log = log_path.open("w")

    def attention(self, target) -> bytes:
        weight = to_tensor(read_bytes(self.base_dir, self.tensors[target.weight]), self.tensors[target.weight])
        a, b = (factor.to(self.device, dtype=torch.float32) for factor in self.adapter.load(target))
        merged, values = merge_attention(weight.to(self.device), a, b, target.scale)
        self.stats.counts["attention_tensors"] += 1
        self.stats.add(("attention",), values)
        return to_bytes(merged)

    def experts(self, name: str):
        """Yield the output tensors of one packed expert tensor: the experts, then their FP8 scales."""
        info = self.tensors[name]
        prefix = name.removesuffix("_blocks")
        scales_info = self.tensors[prefix + "_scales"]
        experts, rows = info.shape[:2]
        columns = info.size * 2 // (experts * rows)
        packed = to_tensor(read_bytes(self.base_dir, info), info).reshape(experts, rows, columns // 2)
        block_scales = to_tensor(read_bytes(self.base_dir, scales_info), scales_info).reshape(experts, rows, -1)
        target = self.adapter.targets.get(name)
        a, b = self.adapter.load(target) if target else (None, None)
        dtype = torch.bfloat16 if self.method == "bf16" else torch.float8_e4m3fn
        merged = torch.empty(experts, columns, rows, dtype=dtype)
        scales = torch.empty(experts, dtype=torch.float32)
        for expert in range(experts):
            base_rows = mx.pack_mxfp4_rows(packed[expert].to(self.device), block_scales[expert].to(self.device), GROUP)
            original = mx.dequantize_mxfp4_rows(base_rows, GROUP).float()
            delta = expert_update(target, a, b, expert, self.device) if target else None
            counts = {}
            if self.method == "bf16":
                stored = merge_bf16(original, delta)
                served = stored.float() - original
            else:
                recipe = "fp8" if self.method == "fp8" else "fp8-mr"
                rows8, unmatched, matched, inexact = merge_fp8(
                    recipe, original, delta, block_scales[expert].to(self.device)
                )
                stored, scales[expert] = fp8.codes(rows8), float(rows8.scale)
                served = fp8.dequantize(rows8) - original
                reference = merge_bf16(original, delta).float()
                self.stats.sums["fp8_error_squared"] += float((served + original - reference).square().sum())
                self.stats.sums["bf16_squared"] += float(reference.square().sum())
                self.stats.counts["base_values_not_exact_in_fp8"] += inexact
                counts = {"unmatched_rows": unmatched, "matched_rows": matched} if recipe == "fp8-mr" else {}
            merged[expert].copy_(stored.t().cpu())
            self.stats.counts["experts_converted"] += 1
            if target is not None:
                self._count(target, expert, delta, served, changed_values=int((served != 0).sum()), **counts)
        print(f"Converted layer {name.split('.')[2]} {prefix.rsplit('.', 1)[-1]}: {experts} experts", flush=True)
        yield prefix, to_bytes(merged)
        if self.method != "bf16":
            yield f"{prefix}.weight_scale", to_bytes(scales[:, None].repeat(1, 2) if "gate_up" in prefix else scales)

    def _count(self, target, expert: int, delta: torch.Tensor, served: torch.Tensor, **counts) -> None:
        values = moments(delta, served)
        stats = self.stats
        stats.counts["expert_matrices"] += 1
        stats.counts["expert_elements"] += delta.numel()
        for key, value in counts.items():
            stats.counts[key] += value
        stats.add(("experts", target.projection), values)
        line = {"layer": target.layer, "projection": target.projection, "expert": expert, "elements": delta.numel(),
                **counts, "dot": values[0], "delta_squared": values[1], "served_squared": values[2]}  # fmt: skip
        self.log.write(json.dumps(line) + "\n")


class _SafetensorsWriter:
    """Write a safetensors file whose tensors are declared up front, then written in order."""

    def __init__(self, path: Path, specs: list[tuple[str, str, tuple[int, ...]]]):
        header: dict = {"__metadata__": {"format": "pt"}}
        self.expected, offset = [], 0
        for name, dtype, shape in specs:
            size = math.prod(shape) * DTYPE_BYTES[dtype]
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
            self.expected.append((name, size))
            offset += size
        text = json.dumps(header, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 8)
        self.file = Path(path).open("xb")
        self.digest = hashlib.sha256()
        self._emit(struct.pack("<Q", len(text)) + text)
        self.written = 0

    def write(self, name: str, data: bytes) -> None:
        expected_name, size = self.expected[self.written]
        if name != expected_name or len(data) != size:
            raise AssertionError(f"Expected {expected_name} ({size} bytes), got {name} ({len(data)} bytes)")
        self._emit(data)
        self.written += 1

    def __enter__(self) -> _SafetensorsWriter:
        return self

    def __exit__(self, error_type, error, traceback) -> None:
        self.file.close()
        if error_type is None and self.written != len(self.expected):
            raise AssertionError(f"{self.file.name} is missing {len(self.expected) - self.written} tensors")

    def _emit(self, data: bytes) -> None:
        self.file.write(data)
        self.digest.update(data)
