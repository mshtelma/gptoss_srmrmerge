"""The merge arithmetic for one tensor: the LoRA update, its rounding into each format, and update statistics.

Products are float32; callers turn TF32 off. Statistics compare the served update, the merged weight minus the
base, with the intended update ``delta``: ``retained_projection = <served, delta> / |delta|^2`` is 1 when the served
update has the intended component, and ``noise_to_update`` is the norm of the rest of it relative to ``|delta|``.
"""

from __future__ import annotations

import contextlib
import math
from collections import defaultdict

import torch

from . import fp8
from . import reference_mxfp4 as mx
from .adapter import LoraTarget
from .reference_matched import matched_multipliers

GROUP = mx.MXFP4_GROUP_SIZE
# Methods whose scales come from the base's, so a large update can push values past what they can store.
BOUNDED = ("mr", "sr", "fp8-mr")
BOUNDED_NOTE = (
    "mr and sr keep the base's MXFP4 block scales and fp8-mr a scale derived from them, which leave little room above "
    "the base's largest values: they cannot hold changes this large, and matched rounding leaves a row unchanged when "
    "it would keep less than half of its update. A bf16 or fp8 merge keeps more."
)


@contextlib.contextmanager
def exact_float32():
    """Turn TF32 off for float32 products while the block runs."""
    previous = torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous[0]
        torch.set_float32_matmul_precision(previous[1])


def merge_attention(weight: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float):
    """Return ``bf16(W + scale * B @ A)`` and the update's moments; all tensors on one device."""
    delta = scale * (b @ a)
    if delta.shape != weight.shape or not torch.isfinite(delta).all():
        raise ValueError(f"Invalid attention update of shape {list(delta.shape)}")
    merged = (weight.float() + delta).to(torch.bfloat16)
    return merged, moments(delta, merged.float() - weight.float())


def expert_update(target: LoraTarget, a: torch.Tensor, b: torch.Tensor, expert: int, device) -> torch.Tensor:
    """Return one expert's float32 update ``scale * B_e @ A_e`` of shape ``[out, in]``."""
    delta = target.scale * (b[expert].to(device, dtype=torch.float32) @ a[expert].to(device, dtype=torch.float32))
    if not torch.isfinite(delta).all():
        raise ValueError(f"Non-finite update for expert {expert} of {target.weight}")
    return delta


def expert_variates(layer: int, expert: int, projection: str, rows: int, columns: int, *, seed: int, device):
    """Return SR's uniform variates for one expert matrix in GPT-OSS row order.

    The variates are keyed like the trainer's fused [all gate rows; all up rows] matrix. GPT-OSS interleaves the
    rows (gate_0, up_0, gate_1, up_1, ...), so gate_up_proj variates are interleaved the same way.
    """
    matrix = 1 if projection == "gate_up_proj" else 2
    values = mx.frozen_variates((seed, layer + 1, matrix, expert), rows * columns, device=device)
    if projection == "gate_up_proj":
        return values.reshape(2, rows // 2, columns).transpose(0, 1).reshape(rows, columns).contiguous()
    return values.reshape(rows, columns)


def round_mxfp4(rounding: str, rows: torch.Tensor, delta: torch.Tensor, variates=None):
    """Return MXFP4 ``rows + delta`` on the rows' own block scales, its unmatched rows and its matched rows."""
    if rounding == "sr":
        return mx.requantize_mxfp4_rows(rows, delta, GROUP, rounding="sr", variates=variates), 0, 0
    if rounding == "rtn":
        return mx.requantize_mxfp4_rows(rows, delta, GROUP, rounding="rtn"), 0, 0
    multipliers, unmatched = matched_multipliers(mx, rows, delta)
    merged = mx.requantize_mxfp4_rows(rows, multipliers * delta, GROUP, rounding="rtn")
    return merged, unmatched, int((multipliers > 0).sum())


def merge_bf16(original: torch.Tensor, delta: torch.Tensor | None) -> torch.Tensor:
    """Return ``bf16(D(W) + delta)`` for one decoded expert matrix."""
    return (original if delta is None else original + delta).to(torch.bfloat16)


def merge_fp8(recipe: str, original: torch.Tensor, delta: torch.Tensor | None, block_scales: torch.Tensor):
    """Return one expert matrix merged into FP8 by ``recipe`` (see ``fp8``), as ``(rows, unmatched, matched, inexact)``.

    ``inexact`` counts base values the FP8 grid does not hold exactly.
    """
    if recipe == "fp8":
        merged = merge_bf16(original, delta).float()
        rows, _ = fp8.on_grid(merged, fp8.max_scale(merged))
        return rows, 0, 0, fp8.on_grid(original, rows.scale)[1]
    base_rows, inexact = fp8.on_grid(original, fp8.exact_scale(block_scales))
    if delta is None:
        return base_rows, 0, 0, inexact
    multipliers, unmatched = matched_multipliers(fp8.MATCHED_GRID, base_rows, delta)
    return fp8.requantize(base_rows, multipliers * delta), unmatched, int((multipliers > 0).sum()), inexact


def moments(delta: torch.Tensor, served: torch.Tensor) -> list[float]:
    return [float((delta * served).sum()), float(delta.square().sum()), float(served.square().sum())]


class Stats:
    """Counts, sums, and the moments ``<delta, served>``, ``|delta|^2`` and ``|served|^2`` per kind of tensor."""

    def __init__(self):
        self.counts: dict[str, int] = defaultdict(int)
        self.sums: dict[str, float] = defaultdict(float)
        self.moments: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])

    def add(self, kinds: tuple[str, ...], values: list[float]) -> None:
        for kind in kinds:
            for i, value in enumerate(values):
                self.moments[kind][i] += value

    def summary(self) -> dict:
        summary: dict = dict(self.counts)
        for kind in ("attention", "experts", "gate_up_proj", "down_proj"):
            dot, delta_squared, served_squared = self.moments.get(kind, (0.0, 0.0, 0.0))
            if delta_squared:
                projection = dot / delta_squared
                noise = math.sqrt(max(0.0, served_squared / delta_squared - projection**2))
                summary[kind] = {"retained_projection": projection, "noise_to_update": noise}
        if self.sums.get("bf16_squared"):
            # FP8's rounding error relative to the BF16 merge of the same matrices, as a fraction of their RMS.
            summary["fp8_error_vs_bf16"] = math.sqrt(self.sums["fp8_error_squared"] / self.sums["bf16_squared"])
        return summary
