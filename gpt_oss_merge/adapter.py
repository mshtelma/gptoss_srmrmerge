"""Read a PEFT LoRA adapter for GPT-OSS and map each factor pair to the base tensor it updates.

The attention projections (q/k/v/o_proj) are ordinary LoRA layers: ``A: [r, in]`` and ``B: [out, r]``. The MoE
experts are 3D parameters, which PEFT adapts through ``target_parameters``. Each targeted parameter wraps the experts
module in one more ParamWrapper, so the keys are ``...mlp.experts.lora_A.weight``,
``...mlp.experts.base_layer.lora_A.weight`` and so on. PEFT wraps the parameters in the order the module defines
them, so the innermost wrapper (the longest ``base_layer`` chain) holds gate_up_proj. Expert factors are
``A: [E*r, in]``, expert-major, and ``B: [out, r*E]``, rank-major. Factors saved under the parameter's own name with
explicit axes, ``A: [E, r, in]`` and ``B: [E, out, r]``, are read too.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .checkpoints import TensorInfo, read_index, sha256_file

ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
EXPERTS = ("gate_up_proj", "down_proj")  # the order GptOssExperts defines them
FACTOR_DTYPES = ("BF16", "F16", "F32")
UNSUPPORTED_OPTIONS = (
    "use_dora", "use_qalora", "use_bdlora", "lora_bias", "modules_to_save", "alora_invocation_tokens",
    "trainable_token_indices", "layer_replication", "fan_in_fan_out", "arrow_config",
)  # fmt: skip
VLLM_MARKER = "vllm_adapter.json"

_ATTENTION_KEY = re.compile(r"model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)")
_EXPERT_KEY = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)")
_WRAPPED_EXPERT_KEY = re.compile(r"model\.layers\.(\d+)\.mlp\.experts((?:\.base_layer)*)")


@dataclass(frozen=True)
class LoraTarget:
    """One adapted base tensor and the adapter factors that update it."""

    weight: str  # the base tensor: an attention weight, or the packed expert blocks
    kind: str  # "attention" or "experts"
    layer: int
    projection: str
    lora_a: str
    lora_b: str
    rank: int
    alpha: float
    scale: float  # alpha / rank, or alpha / sqrt(rank) with RSLoRA

    @property
    def module(self) -> str:
        """Return the name PEFT matches against rank_pattern and alpha_pattern."""
        return self.weight.removesuffix(".weight").removesuffix("_blocks")


class LoraAdapter:
    """A PEFT LoRA adapter, checked against the GPT-OSS checkpoint it is merged into."""

    def __init__(self, directory: Path, base_dir: Path):
        self.directory = Path(directory)
        if (self.directory / VLLM_MARKER).exists():
            raise ValueError(f"{directory} is a copy prepared for vLLM; use the original PEFT adapter")
        config_path = self.directory / "adapter_config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"{config_path} not found; expected a PEFT adapter directory")
        self.config = json.loads(config_path.read_text())
        _check_options(self.config)
        base_config = json.loads((Path(base_dir) / "config.json").read_text())
        self.num_experts = int(base_config["num_local_experts"])
        self.base_tensors = read_index(base_dir)
        self.tensors = read_index(self.directory, prefix="adapter_model")
        self.targets = self._map_targets()

    @cached_property
    def file_hashes(self) -> dict[str, str]:
        names = ["adapter_config.json", *sorted({info.shard for info in self.tensors.values()})]
        index = self.directory / "adapter_model.safetensors.index.json"
        return {name: sha256_file(self.directory / name) for name in names + ([index.name] if index.exists() else [])}

    @property
    def max_rank(self) -> int:
        return max(target.rank for target in self.targets.values())

    @property
    def expert_rank(self) -> int | None:
        """Return the largest rank of the expert targets, or None if the adapter adapts no experts."""
        return max((target.rank for target in self.targets.values() if target.kind == "experts"), default=None)

    def load(self, target: LoraTarget) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the target's factors on the CPU; expert factors as ``A: [E, r, in]`` and ``B: [E, out, r]``."""
        a, b = self.read(target.lora_a), self.read(target.lora_b)
        if target.kind == "experts":
            a, b = expert_factors(a, b, self.num_experts, target.rank)
        return a, b

    def read(self, key: str) -> torch.Tensor:
        with safe_open(str(self.directory / self.tensors[key].shard), framework="pt", device="cpu") as handle:
            tensor = handle.get_tensor(key)
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Adapter tensor {key} has non-finite values")
        return tensor

    def summary(self) -> list[dict]:
        """Return one row per adapted projection: its layers, ranks, alphas and scales."""
        rows: dict[tuple[str, str], dict[str, set]] = defaultdict(lambda: defaultdict(set))
        for target in self.targets.values():
            row = rows[(target.kind, target.projection)]
            for key, value in (("layers", target.layer), ("rank", target.rank), ("alpha", target.alpha)):
                row[key].add(value)
            row["scale"].add(round(target.scale, 6))
        return [
            {"target": f"{kind}.{projection}", "layers": _ranges(row["layers"]), "rank": _values(row["rank"]),
             "alpha": _values(row["alpha"]), "scale": _values(row["scale"])}
            for (kind, projection), row in sorted(rows.items(), key=lambda item: (item[0][0], _order(item[0][1])))
        ]  # fmt: skip

    def _map_targets(self) -> dict[str, LoraTarget]:
        targets: dict[str, LoraTarget] = {}
        used: set[str] = set()
        for lora_a in sorted(key for key in self.tensors if key.endswith(".lora_A.weight")):
            stem = lora_a.removesuffix(".lora_A.weight")
            lora_b = f"{stem}.lora_B.weight"
            if lora_b not in self.tensors:
                raise ValueError(f"{stem} has a lora_A factor but no lora_B")
            kind, layer, projection = self._locate(stem.removeprefix("base_model.model."))
            if kind == "attention":
                weight = f"model.layers.{layer}.self_attn.{projection}.weight"
            else:
                weight = f"model.layers.{layer}.mlp.experts.{projection}_blocks"
            module = weight.removesuffix(".weight").removesuffix("_blocks")
            rank = int(pattern_value(self.config.get("rank_pattern"), module, self.config["r"]))
            alpha = float(pattern_value(self.config.get("alpha_pattern"), module, self.config["lora_alpha"]))
            if rank < 1 or not math.isfinite(alpha):
                raise ValueError(f"{module}: rank {rank} and alpha {alpha} are not a valid LoRA scaling")
            scale = alpha / (math.sqrt(rank) if self.config.get("use_rslora") else rank)
            if weight not in self.base_tensors:
                raise ValueError(f"The base checkpoint has no {weight}, which {stem} updates")
            if weight in targets:
                raise ValueError(f"Two factor pairs update {weight}")
            target = LoraTarget(weight, kind, layer, projection, lora_a, lora_b, rank, alpha, scale)
            self._check_shapes(target)
            targets[weight] = target
            used.update((lora_a, lora_b))
        if not targets:
            raise ValueError(f"{self.directory} has no LoRA factors")
        if unused := sorted(set(self.tensors) - used):
            raise ValueError(f"Unsupported adapter tensors (not merged, so not ignored either): {unused[:5]}")
        return targets

    def _locate(self, name: str) -> tuple[str, int, str]:
        if match := _ATTENTION_KEY.fullmatch(name):
            return "attention", int(match[1]), match[2]
        if match := _EXPERT_KEY.fullmatch(name):
            return "experts", int(match[1]), match[2]
        if match := _WRAPPED_EXPERT_KEY.fullmatch(name):
            layer = int(match[1])
            targeted = targeted_experts(self.config.get("target_parameters") or [], layer)
            depth = match[2].count(".base_layer")
            if depth >= len(targeted):
                raise ValueError(f"{name} is not one of the expert parameters target_parameters lists")
            return "experts", layer, targeted[len(targeted) - 1 - depth]
        raise ValueError(f"Unsupported LoRA target {name}: only q/k/v/o_proj and the MoE experts can be merged")

    def _check_shapes(self, target: LoraTarget) -> None:
        a, b = self.tensors[target.lora_a], self.tensors[target.lora_b]
        weight = self.base_tensors[target.weight]
        rank = target.rank
        if a.dtype not in FACTOR_DTYPES or b.dtype not in FACTOR_DTYPES:
            raise ValueError(f"{target.module}: LoRA factors must be BF16, F16 or F32, not {a.dtype} and {b.dtype}")
        if target.kind == "attention":
            out_features, in_features = weight.shape
            fits = weight.dtype == "BF16" and a.shape == (rank, in_features) and b.shape == (out_features, rank)
        else:
            experts, out_features = weight.shape[:2]
            in_features = math.prod(weight.shape[2:]) * 2
            scales = self.base_tensors.get(target.weight.removesuffix("_blocks") + "_scales")
            flat = a.shape == (experts * rank, in_features) and b.shape == (out_features, rank * experts)
            explicit = a.shape == (experts, rank, in_features) and b.shape == (experts, out_features, rank)
            native = weight.dtype == "U8" and scales is not None and scales.dtype == "U8"
            fits = experts == self.num_experts and native and (flat or explicit)
        if not fits:
            raise ValueError(
                f"{target.module}: factors {list(a.shape)} and {list(b.shape)} at rank {rank} do not fit the base "
                f"tensor {target.weight} {list(weight.shape)} {weight.dtype}"
            )


def _check_options(config: dict) -> None:
    if config.get("peft_type") != "LORA" or config.get("bias", "none") != "none":
        raise ValueError("Only PEFT LoRA adapters without bias terms can be merged")
    if used := [key for key in UNSUPPORTED_OPTIONS if config.get(key)]:
        raise ValueError(f"Unsupported LoRA options: {used}")


def targeted_experts(target_parameters: list[str], layer: int) -> list[str]:
    """Return the expert parameters PEFT adapts in a layer, in the order it wraps them."""
    names = {projection: f"model.layers.{layer}.mlp.experts.{projection}" for projection in EXPERTS}
    return [
        projection
        for projection in EXPERTS
        if any(names[projection] == key or names[projection].endswith(f".{key}") for key in target_parameters)
    ]


def pattern_value(patterns: dict | None, name: str, default):
    """Return the first pattern value whose key matches the end of ``name``, as PEFT's ``get_pattern_key`` does."""
    for key, value in (patterns or {}).items():
        if re.match(rf"(.*\.)?({key})$", name):
            return value
    return default


def expert_factors(a: torch.Tensor, b: torch.Tensor, experts: int, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return expert factors as ``A: [E, r, in]`` and ``B: [E, out, r]``, from either saved layout."""
    if a.ndim == 3:
        return a, b
    return a.reshape(experts, rank, a.shape[-1]), b.reshape(b.shape[0], rank, experts).permute(2, 0, 1)


def peft_expert_factors(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return explicit-axis expert factors in PEFT's flattened layout; the inverse of ``expert_factors``."""
    experts, rank, in_features = a.shape
    return a.reshape(experts * rank, in_features), b.permute(1, 2, 0).reshape(b.shape[1], rank * experts)


def write_vllm_adapter(adapter: LoraAdapter, destination: Path) -> dict:
    """Write a copy of the adapter that vLLM serves with the same effect as the merge, and return its description.

    vLLM reads a single ``adapter_model.safetensors`` and scales every target by one ``lora_alpha / r``, ignoring
    rank_pattern, alpha_pattern and RSLoRA's square root. The copy folds each target's own scale into its B factor and
    sets ``lora_alpha = r``. vLLM also expects gate_up_proj under ``experts.base_layer`` and down_proj under
    ``experts`` in every layer that adapts experts; a missing one gets zero factors. Factors that need none of these
    changes keep their bytes.
    """
    destination = Path(destination)
    marker = destination / VLLM_MARKER
    source = {"adapter": str(adapter.directory), "files_sha256": adapter.file_hashes}
    existing = json.loads(marker.read_text()) if marker.exists() else {}
    if existing.get("source") == source and not existing.get("as_trained"):
        return existing
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)

    tensors: dict[str, torch.Tensor] = {}
    folded: dict[str, float] = {}
    expert_layers: dict[int, dict[str, tuple[int, torch.dtype]]] = defaultdict(
        dict
    )  # layer -> projection -> (rank, dtype)
    for target in adapter.targets.values():
        a, b = adapter.read(target.lora_a), adapter.read(target.lora_b)
        if target.kind == "experts":
            if a.ndim == 3:
                a, b = peft_expert_factors(a, b)
            stem = _vllm_expert_stem(target.layer, target.projection)
            expert_layers[target.layer][target.projection] = (target.rank, a.dtype)
        else:
            stem = f"base_model.model.model.layers.{target.layer}.self_attn.{target.projection}"
        if target.scale != 1.0:
            b = (b.float() * target.scale).to(b.dtype)
            folded[target.module] = target.scale
        tensors[f"{stem}.lora_A.weight"], tensors[f"{stem}.lora_B.weight"] = a.contiguous(), b.contiguous()

    zero_filled = []
    for layer, present in sorted(expert_layers.items()):
        for projection in EXPERTS:
            if projection in present:
                continue
            rank, dtype = next(iter(present.values()))
            blocks: TensorInfo = adapter.base_tensors[f"model.layers.{layer}.mlp.experts.{projection}_blocks"]
            experts, out_features = blocks.shape[:2]
            in_features = math.prod(blocks.shape[2:]) * 2
            stem = _vllm_expert_stem(layer, projection)
            tensors[f"{stem}.lora_A.weight"] = torch.zeros(experts * rank, in_features, dtype=dtype)
            tensors[f"{stem}.lora_B.weight"] = torch.zeros(out_features, rank * experts, dtype=dtype)
            zero_filled.append(f"model.layers.{layer}.mlp.experts.{projection}")

    shards = {info.shard for info in adapter.tensors.values()}
    unchanged = not folded and not zero_filled and set(tensors) == set(adapter.tensors) and len(shards) == 1
    weights_path = destination / "adapter_model.safetensors"
    if unchanged:
        link_or_copy(adapter.directory / shards.pop(), weights_path)
    else:
        save_file(tensors, str(weights_path))
    del tensors

    rank = adapter.max_rank
    attention = sorted({t.projection for t in adapter.targets.values() if t.kind == "attention"}, key=_order)
    config = {
        **adapter.config,
        "r": rank,
        "lora_alpha": rank,
        "use_rslora": False,
        "rank_pattern": {},
        "alpha_pattern": {},
        "target_parameters": None,
        "target_modules": attention + (["experts"] if expert_layers else []),
    }
    (destination / "adapter_config.json").write_text(json.dumps(config, indent=2))
    description = {
        "source": source,
        "max_rank": rank,
        "folded_scales": folded,
        "zero_filled": zero_filled,
        "factor_bytes_unchanged": unchanged,
    }
    marker.write_text(json.dumps(description, indent=2))
    return description


def copy_peft_adapter(adapter: LoraAdapter, destination: Path) -> dict:
    """Copy the adapter as PEFT wrote it, for vLLM 0.35 and later, and return the copy's description.

    Those versions scale each target by its own rank and alpha, as PEFT does (rank_pattern, alpha_pattern), and size
    the experts' LoRA buffers by the experts' rank, so the adapter is served as trained. vLLM reads one
    ``adapter_model.safetensors``.
    """
    shards = sorted({info.shard for info in adapter.tensors.values()})
    if shards != ["adapter_model.safetensors"]:
        raise ValueError(f"vLLM reads one adapter_model.safetensors; {adapter.directory} has {', '.join(shards)}")
    destination = Path(destination)
    marker = destination / VLLM_MARKER
    source = {"adapter": str(adapter.directory), "files_sha256": adapter.file_hashes}
    existing = json.loads(marker.read_text()) if marker.exists() else {}
    if existing.get("source") == source and existing.get("as_trained"):
        return existing
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        link_or_copy(adapter.directory / name, destination / name)
    description = {
        "source": source,
        "as_trained": True,
        "max_rank": adapter.max_rank,
        "expert_rank": adapter.expert_rank,
    }
    marker.write_text(json.dumps(description, indent=2))
    return description


def _vllm_expert_stem(layer: int, projection: str) -> str:
    inner = ".base_layer" if projection == "gate_up_proj" else ""
    return f"base_model.model.model.layers.{layer}.mlp.experts{inner}"


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def _order(projection: str) -> int:
    return (ATTENTION + EXPERTS).index(projection)


def _values(values: set) -> str:
    return ", ".join(f"{value:g}" for value in sorted(values))


def _ranges(numbers: set[int]) -> str:
    """Return the numbers as ranges of consecutive ones: {0, 1, 2, 5} gives "0-2, 5"."""
    spans: list[list[int]] = []
    for number in sorted(numbers):
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    return ", ".join(f"{first}" if first == last else f"{first}-{last}" for first, last in spans)
