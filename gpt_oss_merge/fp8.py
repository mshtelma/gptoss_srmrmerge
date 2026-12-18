"""FP8 E4M3 rounding of merged expert matrices, with one scale per expert matrix.

``fp8`` follows the usual recipe: the merged BF16 matrix is divided by ``max|W| / 448`` and rounded to nearest. That
scale is not a power of two, so it re-rounds the base weights as well as the update.

``fp8-mr`` uses the power of two ``2^(m - 6)``, for ``m`` the matrix's largest MXFP4 block exponent. An MXFP4 value
``c * 2^e`` (``|c| <= 6``, one mantissa bit) then becomes at most ``6 * 2^6 = 384`` in scale units (E4M3 reaches 448)
and is held exactly unless its block exponent is more than 14 below ``m``. A zero update leaves the base unchanged,
and the update is placed with matched rounding, as in MR. Both recipes store the same tensors.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import torch

FP8_MAX = 448.0  # the largest finite float8_e4m3fn value


class Fp8Rows(NamedTuple):
    """Matrix rows as E4M3 values in units of the matrix scale."""

    values: torch.Tensor  # [N, K] float32, each value on the E4M3 grid
    scale: torch.Tensor  # [] float32


def round_nearest(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest E4M3 value (ties to even), saturating at +-448."""
    return x.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()


def max_scale(merged: torch.Tensor) -> torch.Tensor:
    return merged.float().abs().amax().clamp_min(1e-12) / FP8_MAX


def exact_scale(block_scales: torch.Tensor) -> torch.Tensor:
    """Return ``2^(m - 6)`` from a matrix's MXFP4 E8M0 block scale bytes."""
    return torch.exp2((block_scales.to(torch.int32).amax() - 127 - 6).to(torch.float32))


def on_grid(values: torch.Tensor, scale: torch.Tensor) -> tuple[Fp8Rows, int]:
    """Return values rounded onto the grid of ``scale``, and how many of them the grid did not hold exactly."""
    scaled = values / scale
    rounded = round_nearest(scaled)
    return Fp8Rows(rounded, scale), int((rounded != scaled).sum())


def dequantize(rows: Fp8Rows) -> torch.Tensor:
    return rows.values * rows.scale


def requantize(rows: Fp8Rows, delta: torch.Tensor) -> Fp8Rows:
    """Return ``rows + delta`` rounded to nearest on the same grid."""
    return Fp8Rows(round_nearest(rows.values + delta / rows.scale), rows.scale)


def codes(rows: Fp8Rows) -> torch.Tensor:
    return rows.values.to(torch.float8_e4m3fn)


# The FP8 grid in the interface of the quantizer module that reference_matched.matched_multipliers searches with.
MATCHED_GRID = SimpleNamespace(
    MXFP4_GROUP_SIZE=None,
    dequantize_mxfp4_rows=lambda rows, group: dequantize(rows),
    requantize_mxfp4_rows=lambda rows, delta, group, rounding: requantize(rows, delta),
)
