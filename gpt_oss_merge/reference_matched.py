"""Exact MR function and constants from the pinned, previously tested research merger.

See provenance.json for source identity.
"""

MATCHED_RANGE = (0.25, 1000.0)

MATCHED_ITERATIONS = 20

def matched_multipliers(mxfp4, rows, delta, *, bounds=MATCHED_RANGE, iterations=MATCHED_ITERATIONS):
    """Each row's multiple ``m`` of its update whose rounding to nearest serves the row's update in full.

    Rounding an update to nearest serves almost none of an update far below half a grid step: every base value sits on
    the grid. Rounding ``m * delta`` to nearest moves the elements whose update is largest against their grid step,
    and it is the least-noise grid update with its projection (minimising |E|^2 subject to <E, delta> = |delta|^2 has
    the Lagrangian solution: round (lambda / 2) * delta to nearest, elementwise). Each row's projection
    <E_r, delta_r> / |delta_r|^2 of the served E = D(Q(D(P0) + m delta)) - D(P0) grows with m in steps; bisection over
    ``bounds`` brackets 1, and the row takes the bracketing multiple whose projection is nearer 1. One multiple per
    row keeps each output channel's share of the update, and so the update's low-rank structure. A row without an
    update, or one no multiple within ``bounds`` serves at least half of (counted as unmatched), takes 0: it keeps
    its base codes. Returns the [rows, 1] multiples and the unmatched rows' count."""
    import torch

    group = mxfp4.MXFP4_GROUP_SIZE
    base = mxfp4.dequantize_mxfp4_rows(rows, group).float()
    target = delta.square().sum(1, keepdim=True)
    has_update = target > 0

    def projection(multiple):
        served = mxfp4.dequantize_mxfp4_rows(
            mxfp4.requantize_mxfp4_rows(rows, multiple * delta, group, rounding="rtn"), group
        ).float() - base
        return (served * delta).sum(1, keepdim=True) / torch.where(has_update, target, torch.ones_like(target))

    low = torch.full_like(target, bounds[0])
    high = torch.full_like(target, bounds[1])
    for _ in range(iterations):
        middle = (low * high).sqrt()
        enough = projection(middle) >= 1.0
        high, low = torch.where(enough, middle, high), torch.where(enough, low, middle)
    at_low, at_high = projection(low), projection(high)
    multiple = torch.where((at_low - 1.0).abs() < (at_high - 1.0).abs(), low, high)
    served = torch.where(multiple == low, at_low, at_high)
    unmatched = has_update & (served < 0.5)
    keep = has_update & ~unmatched
    return torch.where(keep, multiple, torch.zeros_like(multiple)), int(unmatched.sum())
