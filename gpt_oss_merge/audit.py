"""Check a finished merge against its base and adapter, and summarize how well it carries the update.

The audit reads ``merge.json``, ``merge_experts.jsonl`` and the output's tensor index, then checks that every target
was merged, that every adapted expert matrix has exactly one record and the records add up to the statistics, that
the output holds the expected tensors, and that the merge verified every unchanged tensor. It recomputes a few
sampled targets from the base and adapter and compares them with the output bytes.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import export, fp8
from . import reference_mxfp4 as mx
from .adapter import LoraAdapter
from .arithmetic import (
    BOUNDED,
    BOUNDED_NOTE,
    GROUP,
    exact_float32,
    expert_update,
    expert_variates,
    merge_attention,
    merge_bf16,
    merge_fp8,
    round_mxfp4,
)
from .checkpoints import read_bytes, read_index, sha256_file, to_bytes, to_tensor
from .records import EXPERT_LOG, completed_merge

GIB = 1024**3


def audit_merge(
    path: Path,
    base_dir: Path,
    adapter: LoraAdapter,
    *,
    spot_checks: int = 2,
    verify_files: bool = True,
    seed: int = 0,
    device: str = "cuda",
) -> dict:
    """Return the audit of the merged model in ``path``: the checks, with their results, and a summary.

    ``verify_files`` rehashes every file against ``merge.json``, which reads the whole model once.
    """
    path, base_dir = Path(path), Path(base_dir)
    record = completed_merge(path)
    if record is None:
        raise ValueError(f"{path} is not a finished merge")
    method = record["method"]
    base, output = read_index(base_dir), read_index(path)
    attention = [t for t in adapter.targets.values() if t.kind == "attention"]
    experts = [t for t in adapter.targets.values() if t.kind == "experts"]
    expert_tensors = [n for n in base if export.EXPERT_BLOCKS.fullmatch(n)]
    log = [json.loads(line) for line in (path / EXPERT_LOG).read_text().splitlines()]
    stats = record["stats"]
    expected_matrices = sum(base[t.weight].shape[0] for t in experts)

    checks = {}
    if verify_files:
        files = record["files_sha256"]
        with ThreadPoolExecutor(8) as pool:
            hashes = dict(zip(files, pool.map(lambda name: sha256_file(path / name), files), strict=True))
        checks[f"all {len(files)} files match the SHA-256 in merge.json"] = hashes == files
    checks["every adapter target merged"] = set(record["targets"]) == set(adapter.targets)
    keys = {(line["layer"], line["projection"], line["expert"]) for line in log}
    checks["one record per adapted expert matrix"] = len(log) == len(keys) == expected_matrices
    checks["records add up to the statistics"] = _reconciles(log, stats)
    if method in export.METHODS:
        shards = {info.shard for info in base.values()}
        plans = [specs for shard in shards for _, specs in export.plan_shard(base, shard, method)]
        planned = {name for specs in plans for name, _, _ in specs}
        checks["output holds the planned tensors"] = set(output) == planned
        unchanged = len(base) - len(attention) - 2 * len(expert_tensors)
        checks[f"all {len(expert_tensors)} expert tensors converted"] = stats.get("experts_converted", 0) == sum(
            base[n].shape[0] for n in expert_tensors
        )
    else:
        same = all(output.get(n) and (output[n].dtype, output[n].shape) == (i.dtype, i.shape) for n, i in base.items())
        checks["output has the base's tensors"] = same and len(output) == len(base)
        unchanged = len(base) - len(adapter.targets)
    checks[f"all {unchanged} unchanged tensors verified byte for byte"] = (
        record["unchanged_tensors_verified"] == unchanged
    )
    sr_seed = record["settings"]["seed"] if method == "sr" else None  # the seed the merge used
    chooser = random.Random(seed)
    samples = chooser.sample(experts, min(spot_checks, len(experts))) + chooser.sample(
        attention, min(spot_checks, len(attention))
    )
    with torch.no_grad(), exact_float32():
        matches = [
            _recompute(target, method, base_dir, base, path, output, adapter, chooser, device, sr_seed)
            for target in samples
        ]
    checks[f"{len(samples)} sampled targets recomputed from the base and adapter"] = all(matches)

    by_layer = defaultdict(lambda: [0.0, 0.0])
    for line in log:
        totals = by_layer[(line["layer"], line["projection"])]
        totals[0] += line["dot"]
        totals[1] += line["delta_squared"]
    retained = {key: dot / squared for key, (dot, squared) in by_layer.items() if squared}
    return {
        "path": str(path),
        "method": method,
        "experts": record["experts"],
        "checks": checks,
        "passed": all(checks.values()),
        "attention_targets": len(attention),
        "expert_targets": len(experts),
        "expert_matrices": expected_matrices,
        "unchanged_tensors": unchanged,
        "stats": stats,
        "lowest_layer": min(retained.items(), key=lambda item: item[1]) if retained else None,
        "highest_layer": max(retained.items(), key=lambda item: item[1]) if retained else None,
        "size_bytes": sum((path / s).stat().st_size for s in {i.shard for i in output.values()}),
        "base_bytes": sum((base_dir / s).stat().st_size for s in {i.shard for i in base.values()}),
    }


def _reconciles(log: list[dict], stats: dict) -> bool:
    """Return whether the per-expert records reproduce the merge's counts and update statistics."""
    for key in ("changed_codes", "changed_values", "unmatched_rows", "matched_rows"):
        if key in stats and sum(line.get(key, 0) for line in log) != stats[key]:
            return False
    for kind in ("experts", "gate_up_proj", "down_proj"):
        lines = [line for line in log if kind == "experts" or line["projection"] == kind]
        if kind not in stats or not lines:
            continue
        dot, delta_squared, served_squared = (
            sum(line[k] for line in lines) for k in ("dot", "delta_squared", "served_squared")
        )
        projection = dot / delta_squared
        noise = math.sqrt(max(0.0, served_squared / delta_squared - projection**2))
        expected = stats[kind]
        if not (math.isclose(projection, expected["retained_projection"], rel_tol=1e-6, abs_tol=1e-9)
                and math.isclose(noise, expected["noise_to_update"], rel_tol=1e-6, abs_tol=1e-9)):  # fmt: skip
            return False
    return True


def _recompute(target, method, base_dir, base, path, output, adapter, chooser, device, sr_seed) -> bool:
    """Return whether one target's bytes in the output equal a fresh merge of that target."""
    a, b = adapter.load(target)
    if target.kind == "attention":
        weight = to_tensor(read_bytes(base_dir, base[target.weight]), base[target.weight]).to(device)
        merged, _ = merge_attention(weight, a.to(device, torch.float32), b.to(device, torch.float32), target.scale)
        return to_bytes(merged) == read_bytes(path, output[target.weight])
    info, scales_info = base[target.weight], base[target.weight.removesuffix("_blocks") + "_scales"]
    experts, rows = info.shape[:2]
    columns = info.size * 2 // (experts * rows)
    expert = chooser.randrange(experts)
    packed = to_tensor(read_bytes(base_dir, info), info).reshape(experts, rows, columns // 2)[expert]
    block_scales = to_tensor(read_bytes(base_dir, scales_info), scales_info).reshape(experts, rows, -1)[expert]
    base_rows = mx.pack_mxfp4_rows(packed.to(device), block_scales.to(device), GROUP)
    original = mx.dequantize_mxfp4_rows(base_rows, GROUP).float()
    delta = expert_update(target, a, b, expert, device)
    if method in ("mr", "sr"):
        variates = None
        if method == "sr":
            variates = expert_variates(
                target.layer, expert, target.projection, rows, columns, seed=sr_seed, device=device
            )
        merged, _, _ = round_mxfp4(method, base_rows, delta, variates)
        codes, _ = mx.split_mxfp4_rows(merged, GROUP)
        stored = to_tensor(read_bytes(path, output[target.weight]), output[target.weight]).reshape(experts, rows, -1)
        return torch.equal(stored[expert], codes.cpu())
    prefix = target.weight.removesuffix("_blocks")
    stored = to_tensor(read_bytes(path, output[prefix]), output[prefix])[expert]
    if method == "bf16":
        return torch.equal(
            stored.view(torch.uint8), merge_bf16(original, delta).t().cpu().contiguous().view(torch.uint8)
        )
    rows8, *_ = merge_fp8(method, original, delta, block_scales.to(device))
    scales = to_tensor(read_bytes(path, output[f"{prefix}.weight_scale"]), output[f"{prefix}.weight_scale"])
    same_codes = torch.equal(stored.view(torch.uint8), fp8.codes(rows8).t().cpu().contiguous().view(torch.uint8))
    return same_codes and bool((scales.reshape(experts, -1)[expert] == float(rows8.scale)).all())


def print_audit(report: dict) -> None:
    stats = report["stats"]
    print(f"Audit of {report['path']} ({report['method']}: {report['experts']})")
    print(f"  Coverage: {report['attention_targets']} attention weights and {report['expert_targets']} expert tensors, "
          f"{report['expert_matrices']:,} expert matrices")  # fmt: skip
    print(f"  Unchanged: {report['unchanged_tensors']} tensors, verified byte for byte against the base")
    for kind, label in (("experts", "Experts"), ("attention", "Attention")):
        if kind in stats:
            line = (f"  {label}: retained projection {stats[kind]['retained_projection']:.4f}, "
                    f"noise / update {stats[kind]['noise_to_update']:.3f}")  # fmt: skip
            if kind == "experts":
                changed = stats.get("changed_codes", stats.get("changed_values", 0))
                line += f", {changed / max(1, stats.get('expert_elements', 1)):.2%} of values changed"
                if "unmatched_rows" in stats:
                    line += f", {stats['unmatched_rows']} unmatched rows"
            print(line)
    retained = stats.get("experts", {}).get("retained_projection", 1.0)
    if report["method"] in BOUNDED and retained < 0.9:
        print(f"  Note: only {retained:.0%} of the expert update survives. {BOUNDED_NOTE}")
    if "fp8_error_vs_bf16" in stats:
        print(f"  FP8 rounding error relative to the BF16 merge: {stats['fp8_error_vs_bf16']:.2%} RMS; "
              f"{stats.get('base_values_not_exact_in_fp8', 0):,} base values not exact in FP8")  # fmt: skip
    if report["lowest_layer"]:
        (low_layer, low_projection), low = report["lowest_layer"]
        (high_layer, high_projection), high = report["highest_layer"]
        print(f"  By layer: expert retained projection from {low:.4f} (layer {low_layer} {low_projection}) "
              f"to {high:.4f} (layer {high_layer} {high_projection})")  # fmt: skip
    print(f"  Size: {report['size_bytes'] / GIB:.1f} GiB (base {report['base_bytes'] / GIB:.1f} GiB)")
    for check, passed in report["checks"].items():
        print(f"  [{'ok' if passed else 'FAILED'}] {check}")
    print("  All checks passed." if report["passed"] else "  Some checks FAILED; do not use this model.")
