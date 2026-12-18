"""Compare the merge methods on a sample of the adapter's expert matrices, without writing a checkpoint.

Every method merges the same sampled updates, with the same arithmetic as the full merge. For each method the table
reports how much of the update the experts keep (retained projection, 1 when all of it), the extra error orthogonal
to it (noise / update), the share of values the merge changed, and for FP8 the rounding error relative to the BF16
merge. Plain round-to-nearest MXFP4 is included to show why MR and SR exist: it drops most small updates.
"""

from __future__ import annotations

import random
from pathlib import Path

import torch

from . import fp8
from . import reference_mxfp4 as mx
from .adapter import LoraAdapter, LoraTarget
from .arithmetic import (
    BOUNDED,
    BOUNDED_NOTE,
    GROUP,
    LOW_RETAINED,
    Stats,
    decode_expert,
    exact_float32,
    expert_update,
    expert_variates,
    merge_bf16,
    merge_fp8,
    moments,
    round_mxfp4,
)
from .checkpoints import read_expert_tensor, read_index

# The merge methods, and round-to-nearest MXFP4 for reference.
COMPARED = {
    "mxfp4-rtn": "MXFP4, round to nearest (reference only)",
    "mr": "MXFP4, matched rounding",
    "sr": "MXFP4, stochastic rounding",
    "bf16": "BF16",
    "fp8": "FP8, max/448 scale, round to nearest",
    "fp8-mr": "FP8, power-of-two scale, matched rounding",
}


def compare_methods(
    base_dir: Path, adapter: LoraAdapter, *, samples: int = 16, seed: int = 0, device: str = "cuda"
) -> list[dict]:
    """Merge ``samples`` expert matrices, spread over the adapted layers, with every method; return one row each.

    ``seed`` picks the sampled experts, and seeds stochastic rounding as the merge's seed does.
    """
    if samples < 1:
        raise ValueError(f"Sample at least one expert matrix, not {samples}")
    targets = sorted(
        (t for t in adapter.targets.values() if t.kind == "experts"), key=lambda t: (t.layer, t.projection)
    )
    if not targets:
        return []
    count = min(len(targets), samples)
    last, intervals = len(targets) - 1, max(1, count - 1)
    picked = list(dict.fromkeys(targets[i * last // intervals] for i in range(count)))  # evenly spaced, first to last
    per_target = max(1, samples // len(picked))
    tensors = read_index(base_dir)
    stats = {method: Stats() for method in COMPARED}
    chooser = random.Random(seed)
    sampled = 0
    with torch.no_grad(), exact_float32():
        for target in picked:
            packed, block_scales = read_expert_tensor(base_dir, tensors, target.weight)
            experts = packed.shape[0]
            a, b = adapter.load(target)
            for expert in chooser.sample(range(experts), min(per_target, experts)):
                base_rows, original = decode_expert(packed[expert], block_scales[expert], device)
                delta = expert_update(target, a, b, expert, device)
                reference = merge_bf16(original, delta).float()
                sampled += 1
                for method in COMPARED:
                    served = _served(
                        method, target, expert, base_rows, original, delta, block_scales[expert], seed, device
                    )
                    result = stats[method]
                    result.add(("experts",), moments(delta, served))
                    result.counts["values"] += delta.numel()
                    result.counts["changed"] += int((served != 0).sum())
                    if method.startswith("fp8"):
                        result.sums["fp8_error_squared"] += float((served + original - reference).square().sum())
                        result.sums["bf16_squared"] += float(reference.square().sum())
    table = []
    for method, label in COMPARED.items():
        summary = stats[method].summary()
        table.append({
            "method": method, "description": label, "matrices": sampled,
            "retained_projection": summary["experts"]["retained_projection"],
            "noise_to_update": summary["experts"]["noise_to_update"],
            "changed": summary["changed"] / summary["values"],
            "fp8_error_vs_bf16": summary.get("fp8_error_vs_bf16"),
        })  # fmt: skip
    return table


def _served(
    method: str,
    target: LoraTarget,
    expert: int,
    base_rows: torch.Tensor,
    original: torch.Tensor,
    delta: torch.Tensor,
    block_scales: torch.Tensor,
    seed: int,
    device: str,
) -> torch.Tensor:
    """Return the update a method serves: its merged expert matrix minus the decoded base."""
    if method == "bf16":
        return merge_bf16(original, delta).float() - original
    if method.startswith("fp8"):
        rows, *_ = merge_fp8(method, original, delta, block_scales.to(device))
        return fp8.dequantize(rows) - original
    rounding = "rtn" if method == "mxfp4-rtn" else method
    variates = None
    if rounding == "sr":
        variates = expert_variates(target.layer, expert, target.projection, *delta.shape, seed=seed, device=device)
    merged, _, _ = round_mxfp4(rounding, base_rows, delta, variates)
    return mx.dequantize_mxfp4_rows(merged, GROUP).float() - original


def print_comparison(table: list[dict]) -> None:
    """Print the table ``compare_methods`` returns."""
    if not table:
        print("The adapter has no expert targets: every method gives the same attention merge.")
        return
    print(f"{'method':<11}{'retained projection':>21}{'noise / update':>16}{'values changed':>16}{'FP8 vs BF16':>13}")
    for row in table:
        error = "" if row["fp8_error_vs_bf16"] is None else f"{row['fp8_error_vs_bf16']:.2%}"
        print(f"{row['method']:<11}{row['retained_projection']:>21.4f}{row['noise_to_update']:>16.3f}"
              f"{row['changed']:>16.2%}{error:>13}   {row['description']}")  # fmt: skip
    short = [row["method"] for row in table if row["method"] in BOUNDED and row["retained_projection"] < LOW_RETAINED]
    if short:
        print(f"\n{', '.join(short)} keep less than {LOW_RETAINED:.0%} of this adapter's expert update. {BOUNDED_NOTE}")
