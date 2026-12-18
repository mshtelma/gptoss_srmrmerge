"""MXFP4 (E2M1 elements + E8M0 block scales) pack/unpack.

Torch-only, so checkpoint tooling can use it without importing Megatron.
"""

import torch

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
MXFP4_GROUP_SIZE = 32  # OCP MXFP4: one E8M0 scale per 32 elements


def quantize_mxfp4(weight, group_size):
    assert weight.shape[-1] % group_size == 0
    assert weight.shape[-1] % 2 == 0

    blocks = weight.reshape(-1, group_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True).float()
    scale_exp = torch.ceil(torch.log2(amax / 6.0)).clamp_(-127, 127)
    normalized = blocks.float() * torch.exp2(-scale_exp)

    magnitude = torch.zeros_like(normalized, dtype=torch.uint8)
    for bound in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        magnitude.add_(normalized.abs() > bound)
    encoded = magnitude | (torch.signbit(normalized).to(torch.uint8) << 3)

    packed = encoded[:, 0::2] | (encoded[:, 1::2] << 4)
    packed = packed.reshape(*weight.shape[:-1], weight.shape[-1] // 2).contiguous()
    scale = (scale_exp + 127).to(torch.uint8)
    scale = scale.reshape(*weight.shape[:-1], weight.shape[-1] // group_size).contiguous()
    return packed, scale


def dequantize_mxfp4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    assert weight_packed.dtype == torch.uint8
    assert weight_scale.dtype == torch.uint8
    assert group_size > 0

    unpacked = torch.empty(
        *weight_packed.shape[:-1],
        weight_packed.shape[-1] * 2,
        dtype=torch.uint8,
        device=weight_packed.device,
    )
    unpacked[..., 0::2] = weight_packed & 0x0F
    unpacked[..., 1::2] = (weight_packed >> 4) & 0x0F

    signs = 1.0 - 2.0 * ((unpacked & 0b1000) >> 3).float()
    magnitudes = unpacked & 0b0111
    values = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=weight_packed.device)
    dequantized = signs * values[magnitudes.long()]

    assert dequantized.numel() % group_size == 0
    assert weight_scale.numel() == dequantized.numel() // group_size
    dequantized = dequantized.reshape(-1, group_size)
    scales = torch.exp2(weight_scale.float().reshape(-1, 1) - 127.0)
    return (dequantized * scales).reshape(unpacked.shape).to(torch.bfloat16).contiguous()


def mxfp4_row_width(in_features: int, group_size: int) -> int:
    """Bytes per output row of a packed row tensor: K/2 codes, then K/group_size scales."""
    assert in_features % group_size == 0 and in_features % 2 == 0, (in_features, group_size)
    return in_features // 2 + in_features // group_size


def pack_mxfp4_rows(weight_packed: torch.Tensor, weight_scale: torch.Tensor, group_size: int) -> torch.Tensor:
    """[N, K/2] codes and [N, K/group_size] scales -> one [N, K/2 + K/group_size] uint8 tensor."""
    assert weight_packed.dtype == torch.uint8 and weight_scale.dtype == torch.uint8
    assert weight_packed.shape[0] == weight_scale.shape[0]
    assert weight_packed.shape[1] * 2 == weight_scale.shape[1] * group_size
    return torch.cat([weight_packed, weight_scale], dim=1)


def split_mxfp4_rows(rows: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The codes and scales a packed row tensor holds; the inverse of ``pack_mxfp4_rows``."""
    assert rows.dtype == torch.uint8
    width = rows.shape[-1]
    # width = K/2 + K/group_size = K (group_size + 2) / (2 group_size)
    assert (width * 2 * group_size) % (group_size + 2) == 0, (width, group_size)
    in_features = width * 2 * group_size // (group_size + 2)
    return rows[:, : in_features // 2], rows[:, in_features // 2 :]


def dequantize_mxfp4_rows(rows: torch.Tensor, group_size: int) -> torch.Tensor:
    """The BF16 [N, K] weight a packed row tensor encodes; exact."""
    return dequantize_mxfp4(*split_mxfp4_rows(rows, group_size), group_size)


# --- merged-weight requantization with frozen block scales ------------------------------------------------------
#
# A LoRA update merged into a native MXFP4 tensor is ``Q(D(P0) + delta)``: the checkpoint's packed bytes P0, dequantized,
# plus the continuous update, rounded back onto the grid of the *checkpoint's own* block scales. Keeping the scales
# fixed makes the operation elementwise (any row shard computes its rows alone) and makes a zero update return P0 byte
# for byte. The same function feeds the QAT training forward and the weight sync/export, so the trainer differentiates
# exactly the bytes the engine serves.

MXFP4_ROUNDINGS = ("rtn", "sr")
# decision boundaries between neighbouring E2M1 magnitudes; a tie rounds to the smaller magnitude, like quantize_mxfp4
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_MASK32 = 0xFFFFFFFF
# odd multipliers below 2**31, so a 32-bit lane times a multiplier stays inside int64 on every device
_HASH_MUL = (0x7FEB352D, 0x2C1B3C6D)


def _unpack_codes(weight_packed: torch.Tensor) -> torch.Tensor:
    codes = torch.empty(
        *weight_packed.shape[:-1], weight_packed.shape[-1] * 2, dtype=torch.uint8, device=weight_packed.device
    )
    codes[..., 0::2] = weight_packed & 0x0F
    codes[..., 1::2] = (weight_packed >> 4) & 0x0F
    return codes


def _pack_codes(codes: torch.Tensor) -> torch.Tensor:
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()


def hash32(x: torch.Tensor) -> torch.Tensor:
    """A 32-bit integer mix (xorshift-multiply) in int64 lanes; identical on CPU and CUDA."""
    x = x & _MASK32
    for mul in _HASH_MUL:
        x = x ^ (x >> 16)
        x = (x * mul) & _MASK32
    return x ^ (x >> 15)


def frozen_variates(key: tuple[int, ...], numel: int, *, device) -> torch.Tensor:
    """One uniform [0, 1) variate per element, a pure function of ``key`` and the element's index.

    The key names the logical tensor (e.g. seed, layer, matrix, global expert); the index is the element's row-major
    position in that tensor. Learner shards and the exporter therefore draw the same variate for the same element
    without storing anything, and the variates never change during a run ("frozen-variate" stochastic rounding).
    """
    h = torch.zeros((), dtype=torch.int64, device=device)
    for part in key:
        h = hash32(h ^ (int(part) & _MASK32))
    index = torch.arange(numel, dtype=torch.int64, device=device)
    bits = hash32(hash32(index & _MASK32) ^ h ^ (index >> 32))
    return (bits >> 8).to(torch.float32) * (1.0 / (1 << 24))


def requantize_mxfp4_rows(
    rows: torch.Tensor,
    delta: torch.Tensor,
    group_size: int = MXFP4_GROUP_SIZE,
    *,
    rounding: str = "rtn",
    variates: torch.Tensor | None = None,
) -> torch.Tensor:
    """``Q(D(rows) + delta)`` as packed rows, keeping every block's scale byte.

    ``rows`` is a packed row tensor (``pack_mxfp4_rows`` layout, [N, K/2 + K/group_size] uint8) and ``delta`` the
    [N, K] update in any float dtype (summed in float32). ``rtn`` rounds to the nearest grid value (ties to the
    smaller magnitude); ``sr`` rounds up with probability equal to the position between the two neighbours, using
    ``variates`` ([N*K] or [N, K] uniforms, see ``frozen_variates``). Values beyond the block's +-6 * scale saturate.
    A zero update returns ``rows`` unchanged, including the sign of zero codes.
    """
    assert rows.dtype == torch.uint8, rows.dtype
    assert rounding in MXFP4_ROUNDINGS, rounding
    weight_packed, weight_scale = split_mxfp4_rows(rows, group_size)
    num_rows, in_features = weight_packed.shape[0], weight_packed.shape[1] * 2
    assert delta.shape == (num_rows, in_features), (tuple(delta.shape), (num_rows, in_features))
    device = rows.device

    base = _unpack_codes(weight_packed)
    base_negative = (base & 0b1000) != 0
    grid = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=device)
    base_values = torch.where(base_negative, -1.0, 1.0) * grid[(base & 0b0111).long()]
    # the scale is a power of two, so dividing the update by it is exact and the sum below rounds once
    inv_scale = torch.exp2(127.0 - weight_scale.float()).repeat_interleave(group_size, dim=-1)
    merged = base_values + delta.to(device=device, dtype=torch.float32) * inv_scale
    magnitude = merged.abs()

    if rounding == "rtn":
        code = torch.zeros_like(base)
        for bound in _E2M1_MIDPOINTS:
            code.add_(magnitude > bound)
    else:
        assert variates is not None, "stochastic rounding needs its frozen variates"
        variates = variates.reshape(num_rows, in_features).to(device=device, dtype=torch.float32)
        lower = torch.zeros_like(base)
        for value in _E2M1_VALUES[1:]:
            lower.add_(magnitude >= value)  # 7 means at or beyond the grid's end
        upper = (lower + 1).clamp_(max=7)
        low_value, high_value = grid[lower.long()], grid[upper.long()]
        gap = torch.where(lower == 7, 1.0, high_value - low_value)
        round_up = (lower < 7) & (variates < (magnitude - low_value) / gap)
        code = lower + round_up.to(torch.uint8)

    # a result of zero keeps the base element's sign bit, so an untouched -0 stays byte-identical
    negative = torch.where(code == 0, base_negative, merged < 0)
    code = code | (negative.to(torch.uint8) << 3)
    return pack_mxfp4_rows(_pack_codes(code), weight_scale, group_size)


def mxfp4_code_changes(old_rows: torch.Tensor, new_rows: torch.Tensor, group_size: int = MXFP4_GROUP_SIZE) -> int:
    """How many elements' codes differ between two packed row tensors of the same shape."""
    old_packed, _ = split_mxfp4_rows(old_rows, group_size)
    new_packed, _ = split_mxfp4_rows(new_rows, group_size)
    return int((_unpack_codes(old_packed) != _unpack_codes(new_packed)).sum())
