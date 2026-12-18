"""Write tiny GPT-OSS-like checkpoints and random, untrained PEFT adapters, for the self-check and the tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file

from .adapter import ATTENTION, EXPERTS
from .checkpoints import read_index


def write_tiny_base(directory: Path, *, layers: int = 1, experts: int = 3, hidden: int = 32, seed: int = 0) -> Path:
    """Write a native-MXFP4 GPT-OSS checkpoint small enough for unit tests, with one untouched extra tensor."""
    directory = Path(directory)
    directory.mkdir(parents=True)
    generator = torch.Generator().manual_seed(seed)
    heads, head_dim = 2, hidden // 4
    config = {
        "model_type": "gpt_oss", "quantization_config": {"quant_method": "mxfp4"}, "num_local_experts": experts,
        "num_hidden_layers": layers, "hidden_size": hidden, "intermediate_size": hidden,
        "num_attention_heads": heads, "num_key_value_heads": 1, "head_dim": head_dim,
    }  # fmt: skip
    tensors = {"model.norm.weight": torch.tensor([2, 1, 255], dtype=torch.uint8)}
    shapes = {"q_proj": (heads * head_dim, hidden), "k_proj": (head_dim, hidden), "v_proj": (head_dim, hidden),
              "o_proj": (hidden, heads * head_dim)}  # fmt: skip
    for layer in range(layers):
        for projection, shape in shapes.items():
            weight = torch.randn(shape, generator=generator).to(torch.bfloat16)
            tensors[f"model.layers.{layer}.self_attn.{projection}.weight"] = weight
        for projection, rows in (("gate_up_proj", 2 * hidden), ("down_proj", hidden)):
            name = f"model.layers.{layer}.mlp.experts.{projection}"
            blocks = torch.randint(0, 256, (experts, rows, hidden // 32, 16), generator=generator, dtype=torch.uint8)
            tensors[f"{name}_blocks"] = blocks
            tensors[f"{name}_scales"] = torch.full((experts, rows, hidden // 32), 123, dtype=torch.uint8)
            tensors[f"{name}_bias"] = torch.randn(experts, rows, generator=generator).to(torch.bfloat16)
    names = sorted(tensors)
    halves = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    for shard, subset in halves.items():
        save_file({name: tensors[name] for name in subset}, str(directory / shard))
    weight_map = {name: shard for shard, subset in halves.items() for name in subset}
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def write_random_adapter(
    base_dir: Path,
    directory: Path,
    *,
    rank: int,
    layers: tuple[int, ...] = (0,),
    attention: tuple[str, ...] = ATTENTION,
    experts: tuple[str, ...] = EXPERTS,
    lora_alpha: float | None = None,
    rank_pattern: dict | None = None,
    alpha_pattern: dict | None = None,
    use_rslora: bool = False,
    shards: int = 1,
    seed: int = 0,
) -> Path:
    """Write an untrained PEFT adapter with nonzero random factors, in PEFT's own key names and layouts."""
    directory = Path(directory)
    directory.mkdir(parents=True)
    base = read_index(base_dir)
    num_experts = json.loads((Path(base_dir) / "config.json").read_text())["num_local_experts"]
    generator = torch.Generator().manual_seed(seed)

    def random(*shape: int, std: float) -> torch.Tensor:
        return (torch.randn(shape, generator=generator) * std).to(torch.bfloat16)

    def rank_of(module: str) -> int:
        return next((r for key, r in (rank_pattern or {}).items() if module.endswith(key)), rank)

    tensors = {}
    for layer in layers:
        for projection in attention:
            module = f"model.layers.{layer}.self_attn.{projection}"
            out_features, in_features = base[f"{module}.weight"].shape
            r = rank_of(module)
            tensors[f"base_model.model.{module}.lora_A.weight"] = random(r, in_features, std=0.1)
            tensors[f"base_model.model.{module}.lora_B.weight"] = random(out_features, r, std=0.02)
        for depth, projection in enumerate(reversed([p for p in EXPERTS if p in experts])):
            module = f"model.layers.{layer}.mlp.experts.{projection}"
            blocks = base[f"{module}_blocks"]
            out_features, in_features = blocks.shape[1], math.prod(blocks.shape[2:]) * 2
            r = rank_of(module)
            stem = f"base_model.model.model.layers.{layer}.mlp.experts" + ".base_layer" * depth
            tensors[f"{stem}.lora_A.weight"] = random(num_experts * r, in_features, std=0.1)
            tensors[f"{stem}.lora_B.weight"] = random(out_features, r * num_experts, std=0.02)
    names = sorted(tensors)
    if shards == 1:
        save_file(tensors, str(directory / "adapter_model.safetensors"))
    else:
        weight_map = {}
        for i in range(shards):
            shard = f"adapter_model-{i + 1:05d}-of-{shards:05d}.safetensors"
            save_file({name: tensors[name] for name in names[i::shards]}, str(directory / shard))
            weight_map.update({name: shard for name in names[i::shards]})
        (directory / "adapter_model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    config = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "bias": "none", "r": rank,
        "lora_alpha": rank if lora_alpha is None else lora_alpha, "lora_dropout": 0.0, "use_rslora": use_rslora,
        "target_modules": list(attention), "target_parameters": [f"mlp.experts.{p}" for p in experts],
        "rank_pattern": rank_pattern or {}, "alpha_pattern": alpha_pattern or {}, "use_dora": False,
    }  # fmt: skip
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2))
    return directory
