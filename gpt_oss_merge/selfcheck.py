"""Check the merge arithmetic on the current device against independently computed results.

The checks take seconds. They test the FP4 rounding rules on hand-computed cases, the mapping of PEFT's expert
factors and of the packed MXFP4 layout to GPT-OSS's weights, a complete file-to-file MR/SR merge of a tiny checkpoint
at each rank, compared tensor by tensor with an independent computation of the update, and the BF16 and FP8 exports
against an independent decode of the base.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import reference_mxfp4 as mx
from .adapter import LoraAdapter, expert_factors
from .arithmetic import expert_variates
from .fixtures import write_random_adapter, write_tiny_base
from .merge import merge_lora
from .reference_matched import matched_multipliers

GROUP = mx.MXFP4_GROUP_SIZE
FP4_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def run(device: str = "cuda", ranks: tuple[int, ...] = (8, 32, 128)) -> None:
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        check_rounding(device)
        check_expert_layout(device)
        for rank in ranks:
            check_file_merge(device, rank)
        check_exports(device)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    print(f"Self-check passed on {device}: FP4 rounding, expert layout, MR/SR merges at ranks {list(ranks)}, "
          "and the BF16 and FP8 exports")  # fmt: skip


def check_rounding(device: str) -> None:
    """Check SR and MR on cases small enough to compute by hand."""
    # A zero update returns every code unchanged, including negative zero, at several scales.
    codes = torch.arange(16, dtype=torch.uint8, device=device).repeat(2).repeat(3, 1)
    rows = mx.pack_mxfp4_rows(codes[:, 0::2] | (codes[:, 1::2] << 4), _scales([123, 127, 131], device), GROUP)
    zero = torch.zeros(3, 32, device=device)
    for rounding in ("rtn", "sr"):
        variates = mx.frozen_variates((0, 1, 1, 0), zero.numel(), device=device) if rounding == "sr" else None
        if not torch.equal(mx.requantize_mxfp4_rows(rows, zero, GROUP, rounding=rounding, variates=variates), rows):
            raise AssertionError(f"A zero update changed the codes ({rounding})")

    # 1 + 1/8 lies a quarter of the way from 1 to 1.5, so SR rounds up exactly when the variate is below 0.25.
    ones = mx.pack_mxfp4_rows(torch.full((1, 16), 0x22, dtype=torch.uint8, device=device), _scales([127], device), 32)
    variates = torch.tensor([0.0, 0.24, 0.25, 0.99], device=device).repeat(8).reshape(1, 32)
    sr = mx.requantize_mxfp4_rows(
        ones, torch.full((1, 32), 0.125, device=device), GROUP, rounding="sr", variates=variates
    )
    expected = torch.tensor([1.5, 1.5, 1.0, 1.0], device=device).repeat(8).reshape(1, 32).to(torch.bfloat16)
    if not torch.equal(mx.dequantize_mxfp4_rows(sr, GROUP), expected):
        raise AssertionError("SR does not round with the hand-computed probabilities")

    # The grid step at 1 is 0.5. MR serves a lone 0.3 as 0.5 (projection 5/3, the closest to one it can reach), and
    # keeps the base codes for a lone 0.001, which no multiple in range serves.
    rows, delta = ones.repeat(3, 1), torch.zeros(3, 32, device=device)
    delta[0, 0], delta[1, 0] = 0.3, 0.001
    multipliers, unmatched = matched_multipliers(mx, rows, delta)
    merged = mx.dequantize_mxfp4_rows(mx.requantize_mxfp4_rows(rows, multipliers * delta, GROUP, rounding="rtn"), 32)
    expected = torch.ones(3, 32, dtype=torch.bfloat16, device=device)
    expected[0, 0] = 1.5
    if unmatched != 1 or not torch.equal(merged, expected):
        raise AssertionError("MR does not match the hand-computed projections")

    # SR's variates are the same on every device, and gate_up_proj's interleaved rows keep the trainer's keys.
    cpu = mx.frozen_variates((0, 7, 1, 11), 256, device="cpu")
    if not torch.equal(cpu, mx.frozen_variates((0, 7, 1, 11), 256, device=device).cpu()):
        raise AssertionError(f"SR variates differ between the CPU and {device}")
    mapped = expert_variates(6, 11, "gate_up_proj", 8, 32, seed=0, device=device).cpu()
    if not torch.equal(mapped[0::2].flatten(), cpu[:128]) or not torch.equal(mapped[1::2].flatten(), cpu[128:]):
        raise AssertionError("gate_up_proj variates are not interleaved like its rows")


def check_expert_layout(device: str) -> None:
    """Check the expert factor mapping against PEFT's equation, and the packed layout against GPT-OSS's weights."""
    experts, rank, in_features, out_features = 3, 2, 32, 8
    a = torch.arange(experts * rank * in_features, dtype=torch.float32, device=device).reshape(-1, in_features) / 128
    b = torch.arange(out_features * rank * experts, dtype=torch.float32, device=device).reshape(out_features, -1) / 32
    # PEFT's ParamWrapper update in the parameter's [E, in, out] axes. Distinct values per expert and rank catch an
    # expert-major reading of B's rank-major columns.
    peft = torch.einsum("ore,eri->eio", b.reshape(out_features, rank, experts), a.reshape(experts, rank, in_features))
    factor_a, factor_b = expert_factors(a, b, experts, rank)
    torch.testing.assert_close(torch.bmm(factor_b, factor_a), peft.transpose(1, 2), rtol=0, atol=0)

    # Transformers dequantizes the stored [E, out, in] nibbles and scales, then transposes to [E, in, out].
    codes = torch.arange(experts * out_features * in_features, device=device).reshape(experts, out_features, -1) % 16
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    scales = torch.arange(experts * out_features, device=device).reshape(experts, out_features, 1) % 7 + 123
    values = torch.tensor(FP4_GRID, dtype=torch.bfloat16, device=device)[codes]
    logical = (values * torch.exp2(scales.float() - 127)).to(torch.bfloat16).transpose(1, 2)
    for expert in range(experts):
        rows = mx.pack_mxfp4_rows(packed[expert], scales[expert].to(torch.uint8), GROUP)
        stored = mx.dequantize_mxfp4_rows(rows, GROUP).view(torch.uint8)
        if not torch.equal(stored, logical[expert].transpose(0, 1).contiguous().view(torch.uint8)):
            raise AssertionError("The packed MXFP4 layout does not match GPT-OSS's weight axes")


def check_file_merge(device: str, rank: int) -> None:
    """Merge a tiny checkpoint with both methods and compare every tensor with an independent computation."""
    torch.manual_seed(rank)
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        base_dir = write_tiny_base(root / "base", seed=rank)
        alpha_pattern = {"mlp.experts.gate_up_proj": 2 * rank, "mlp.experts.down_proj": rank / 2}
        adapter_dir = write_random_adapter(
            base_dir, root / "adapter", rank=rank, attention=("q_proj", "o_proj"), alpha_pattern=alpha_pattern,
            shards=2, seed=rank,
        )  # fmt: skip
        adapter = LoraAdapter(adapter_dir, base_dir)
        outputs = {"mr": root / "mr", "sr": root / "sr"}
        with contextlib.redirect_stdout(io.StringIO()):
            merge_lora(base_dir, adapter, outputs, device=device)
        base = {**load_file(str(base_dir / "model-00001-of-00002.safetensors")),
                **load_file(str(base_dir / "model-00002-of-00002.safetensors"))}  # fmt: skip
        factors = {**load_file(str(adapter_dir / "adapter_model-00001-of-00002.safetensors")),
                   **load_file(str(adapter_dir / "adapter_model-00002-of-00002.safetensors"))}  # fmt: skip
        merged = {}
        for method, path in outputs.items():
            merged[method] = {**load_file(str(path / "model-00001-of-00002.safetensors")),
                              **load_file(str(path / "model-00002-of-00002.safetensors"))}  # fmt: skip
            for name, tensor in base.items():
                adapted = name.endswith(("q_proj.weight", "o_proj.weight", "gate_up_proj_blocks", "down_proj_blocks"))
                if not adapted and not torch.equal(merged[method][name], tensor):
                    raise AssertionError(f"{method} changed {name}, which the adapter does not adapt")
            for projection in ("q_proj", "o_proj"):
                stem = f"base_model.model.model.layers.0.self_attn.{projection}"
                a, b = (factors[f"{stem}.lora_{f}.weight"].float().to(device) for f in "AB")
                weight = base[f"model.layers.0.self_attn.{projection}.weight"]
                expected = (weight.float().to(device) + b @ a).to(torch.bfloat16).cpu()
                if not torch.equal(merged[method][f"model.layers.0.self_attn.{projection}.weight"], expected):
                    raise AssertionError(f"{method} merged {projection} differently from the independent update")
            for projection, stem, alpha in (("gate_up_proj", ".base_layer", 2 * rank), ("down_proj", "", rank / 2)):
                name = f"model.layers.0.mlp.experts.{projection}_blocks"
                a = factors[f"base_model.model.model.layers.0.mlp.experts{stem}.lora_A.weight"].float()
                b = factors[f"base_model.model.model.layers.0.mlp.experts{stem}.lora_B.weight"].float()
                experts, in_features = 3, a.shape[-1]
                out_features = b.shape[0]
                update = (alpha / rank) * torch.einsum(
                    "ore,eri->eio", b.reshape(out_features, rank, experts), a.reshape(experts, rank, in_features)
                ).transpose(1, 2)
                blocks = base[name].reshape(experts, out_features, -1)
                scales = base[name.removesuffix("_blocks") + "_scales"].reshape(experts, out_features, -1)
                for expert in range(experts):
                    rows = mx.pack_mxfp4_rows(blocks[expert].to(device), scales[expert].to(device), GROUP)
                    delta = update[expert].to(device)
                    if method == "sr":
                        variates = expert_variates(0, expert, projection, *delta.shape, seed=0, device=device)
                        expected = mx.requantize_mxfp4_rows(rows, delta, GROUP, rounding="sr", variates=variates)
                    else:
                        multiples, _ = matched_multipliers(mx, rows, delta)
                        expected = mx.requantize_mxfp4_rows(rows, multiples * delta, GROUP, rounding="rtn")
                    codes, _ = mx.split_mxfp4_rows(expected, GROUP)
                    if not torch.equal(merged[method][name][expert].reshape(out_features, -1), codes.cpu()):
                        raise AssertionError(f"{method} merged {projection} expert {expert} differently at rank {rank}")
        if all(torch.equal(merged["mr"][name], merged["sr"][name]) for name in merged["mr"]):
            raise AssertionError("MR and SR gave the same experts for a random adapter")


def _scales(values: list[int], device: str) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.uint8, device=device).reshape(-1, 1)


def check_exports(device: str) -> None:
    """Write the BF16 and FP8 models of a tiny checkpoint and compare them with an independent decode of the base.

    Layer 0 is adapted and layer 1 is not. BF16 must be the base plus the update within one BF16 step, FP8 within
    E4M3's rounding error of that, and fp8-mr must keep the unadapted layer exactly.
    """
    rank = 16
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        base_dir = write_tiny_base(root / "base", layers=2, experts=3, hidden=64, seed=rank)
        adapter_dir = write_random_adapter(base_dir, root / "adapter", rank=rank, attention=(), layers=(0,), seed=rank)
        adapter = LoraAdapter(adapter_dir, base_dir)
        outputs = {method: root / method for method in ("bf16", "fp8", "fp8-mr")}
        with contextlib.redirect_stdout(io.StringIO()):
            merge_lora(base_dir, adapter, outputs, device=device)
        base = _load(base_dir)
        factors = load_file(str(adapter_dir / "adapter_model.safetensors"))
        merged = {method: _load(path) for method, path in outputs.items()}
        for method, path in outputs.items():
            quantization = json.loads((path / "config.json").read_text()).get("quantization_config")
            if (quantization or {}).get("quant_method") != (None if method == "bf16" else "fp8"):
                raise AssertionError(f"{method} has the wrong quantization_config: {quantization}")
        projections = (("gate_up_proj", ".base_layer"), ("down_proj", ""))
        for layer, (projection, stem) in ((layer, item) for layer in (0, 1) for item in projections):
            name = f"model.layers.{layer}.mlp.experts.{projection}"
            blocks, scales = base[f"{name}_blocks"], base[f"{name}_scales"]
            experts, rows = blocks.shape[:2]
            packed = blocks.reshape(experts, rows, -1)
            codes = torch.stack([packed & 0x0F, packed >> 4], -1).reshape(experts, rows, -1)
            original = torch.tensor(FP4_GRID)[codes.long()]
            original = (original * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=-1)).transpose(1, 2)
            update = torch.zeros_like(original)
            if layer == 0:
                a = factors[f"base_model.model.model.layers.0.mlp.experts{stem}.lora_A.weight"].float()
                b = factors[f"base_model.model.model.layers.0.mlp.experts{stem}.lora_B.weight"].float()
                update = torch.einsum("ore,eri->eio", b.reshape(rows, rank, experts), a.reshape(experts, rank, -1))
            expected = original + update  # [E, in, out], as stored
            if not torch.all((merged["bf16"][name].float() - expected).abs() <= expected.abs() * 2**-8 + 1e-30):
                raise AssertionError(f"bf16 {name} is not the base plus the update")
            served = {}
            for method in ("fp8", "fp8-mr"):
                scale = merged[method][f"{name}.weight_scale"].reshape(experts, -1)[:, :1, None]
                served[method] = merged[method][name].float() * scale
            scale = merged["fp8"][f"{name}.weight_scale"].reshape(experts, -1)[:, :1, None]
            if not torch.all((served["fp8"] - expected).abs() <= expected.abs() * 2**-4 + scale * 2**-9):
                raise AssertionError(f"fp8 {name} is not the BF16 merge rounded to E4M3")
            # Matched rounding scales each row's update to keep its projection, so check that instead.
            change = served["fp8-mr"] - original
            if layer == 1 and torch.any(change != 0):
                raise AssertionError(f"fp8-mr changed the unadapted {name}")
            if layer == 0 and abs(float((change * update).sum() / update.square().sum()) - 1) > 0.1:
                raise AssertionError(f"fp8-mr {name} does not keep the update's projection")


def _load(directory: Path) -> dict[str, torch.Tensor]:
    tensors = {}
    for shard in sorted(Path(directory).glob("*.safetensors")):
        tensors.update(load_file(str(shard)))
    return tensors
