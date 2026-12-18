"""CPU tests of the merge package on tiny synthetic GPT-OSS checkpoints.

Run from the repository root: ``python -m unittest discover -s tests``.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import load_file, save_file

FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOLDER))

import gpt_oss_merge  # noqa: E402
from gpt_oss_merge import checkpoints, cli, isolated, reference_mxfp4, selfcheck, serving  # noqa: E402
from gpt_oss_merge.adapter import LoraAdapter, _ranges, copy_peft_adapter, write_vllm_adapter  # noqa: E402
from gpt_oss_merge.arithmetic import round_mxfp4  # noqa: E402
from gpt_oss_merge.audit import audit_merge, print_audit  # noqa: E402
from gpt_oss_merge.compare import (  # noqa: E402
    COMPARED,
    compare_methods,
    print_comparison,
)
from gpt_oss_merge.deploy import WORKLOAD_GPU_BYTES, choose_workload, register_model  # noqa: E402
from gpt_oss_merge.fixtures import write_random_adapter, write_tiny_base  # noqa: E402
from gpt_oss_merge.merge import merge_lora  # noqa: E402
from gpt_oss_merge.records import completed_merge, copy_merged_model, same_merge  # noqa: E402

GIB = 1024**3
GPT_OSS_120B = {
    "hidden_size": 2880, "intermediate_size": 2880, "num_attention_heads": 64, "num_key_value_heads": 8,
    "head_dim": 64, "num_local_experts": 128, "num_hidden_layers": 36,
}  # fmt: skip
EXPERT_RANKS = {"mlp.experts.gate_up_proj": 8, "mlp.experts.down_proj": 8}


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def raise_an_error_that_cannot_be_pickled():
    """Run in a child process by IsolatedTest: a lambda in an exception cannot be pickled back."""
    raise ValueError("not picklable", lambda: None)


class Scratch(unittest.TestCase):
    def setUp(self):
        self._scratch = tempfile.TemporaryDirectory()
        self.root = Path(self._scratch.name)
        self.base = write_tiny_base(self.root / "base", layers=2, experts=4, hidden=64)

    def tearDown(self):
        self._scratch.cleanup()

    def adapter(self, name="adapter", **kwargs) -> Path:
        return write_random_adapter(self.base, self.root / name, **{"rank": 16, "layers": (0, 1), **kwargs})

    def edit_config(self, directory: Path, **changes) -> None:
        config = json.loads((directory / "adapter_config.json").read_text())
        (directory / "adapter_config.json").write_text(json.dumps({**config, **changes}))

    def merge(self, adapter_dir: Path, name: str, method: str = "mr") -> Path:
        with quiet():
            return merge_lora(self.base, LoraAdapter(adapter_dir, self.base), {method: self.root / name}, device="cpu")[
                method
            ].path


class SelfCheckTest(unittest.TestCase):
    def test_passes_on_cpu(self):
        with quiet():
            selfcheck.run("cpu", ranks=(8, 128))


class AdapterTest(Scratch):
    def test_layers_print_as_ranges(self):
        self.assertEqual(_ranges({0, 1, 2, 5, 7, 8}), "0-2, 5, 7-8")
        self.assertEqual(_ranges({3}), "3")

    def test_scales_follow_rank_and_alpha_patterns(self):
        adapter = LoraAdapter(self.adapter(rank=32, rank_pattern=EXPERT_RANKS), self.base)
        by_kind = {(t.kind, t.rank, t.scale) for t in adapter.targets.values()}
        self.assertEqual(by_kind, {("attention", 32, 1.0), ("experts", 8, 4.0)})
        self.assertEqual(len(adapter.targets), 2 * (4 + 2))

    def test_rslora_divides_by_the_square_root_of_the_rank(self):
        adapter = LoraAdapter(self.adapter(rank=16, lora_alpha=32, use_rslora=True), self.base)
        self.assertEqual({t.scale for t in adapter.targets.values()}, {8.0})

    def test_any_rank_is_accepted(self):
        self.assertEqual(LoraAdapter(self.adapter(rank=256), self.base).max_rank, 256)

    def test_expert_nesting_does_not_depend_on_the_order_of_target_parameters(self):
        normal = self.adapter("normal", seed=1)
        flipped = self.adapter("flipped", seed=1)
        self.edit_config(flipped, target_parameters=["mlp.experts.down_proj", "mlp.experts.gate_up_proj"])
        self.assertEqual(
            {k: v.projection for k, v in LoraAdapter(normal, self.base).targets.items()},
            {k: v.projection for k, v in LoraAdapter(flipped, self.base).targets.items()},
        )

    def test_target_parameters_match_by_suffix(self):
        directory = self.adapter()
        self.edit_config(directory, target_parameters=["gate_up_proj", "experts.down_proj"])
        projections = {t.projection for t in LoraAdapter(directory, self.base).targets.values() if t.kind == "experts"}
        self.assertEqual(projections, {"gate_up_proj", "down_proj"})

    def test_a_single_expert_parameter_is_the_outer_wrapper(self):
        adapter = LoraAdapter(self.adapter(experts=("down_proj",)), self.base)
        experts = [t for t in adapter.targets.values() if t.kind == "experts"]
        self.assertEqual(
            {(t.projection, t.lora_a.endswith("experts.lora_A.weight")) for t in experts}, {("down_proj", True)}
        )

    def test_explicit_expert_axes_merge_like_peft_layout(self):
        flat = self.adapter("flat", attention=())
        explicit = self.root / "explicit"
        explicit.mkdir()
        tensors, rank, experts = load_file(str(flat / "adapter_model.safetensors")), 16, 4
        converted = {}
        for depth, projection in enumerate(("down_proj", "gate_up_proj")):
            for layer in range(2):
                stem = f"base_model.model.model.layers.{layer}.mlp.experts" + ".base_layer" * depth
                a, b = tensors[f"{stem}.lora_A.weight"], tensors[f"{stem}.lora_B.weight"]
                name = f"base_model.model.model.layers.{layer}.mlp.experts.{projection}"
                converted[f"{name}.lora_A.weight"] = a.reshape(experts, rank, -1).contiguous()
                converted[f"{name}.lora_B.weight"] = b.reshape(b.shape[0], rank, experts).permute(2, 0, 1).contiguous()
        save_file(converted, str(explicit / "adapter_model.safetensors"))
        (explicit / "adapter_config.json").write_text((flat / "adapter_config.json").read_text())
        first, second = self.merge(flat, "from_flat"), self.merge(explicit, "from_explicit")
        for shard in first.glob("*.safetensors"):
            self.assertEqual(shard.read_bytes(), (second / shard.name).read_bytes())

    def test_rejects_what_it_cannot_merge(self):
        cases = {
            "rank_mismatch": lambda d: self.edit_config(d, rank_pattern={"q_proj": 8}),
            "dora": lambda d: self.edit_config(d, use_dora=True),
            "bias": lambda d: self.edit_config(d, bias="all"),
            "not_lora": lambda d: self.edit_config(d, peft_type="IA3"),
            "router": lambda d: save_file(
                {
                    **load_file(str(d / "adapter_model.safetensors")),
                    "base_model.model.model.layers.0.mlp.router.lora_A.weight": torch.zeros(16, 64),
                    "base_model.model.model.layers.0.mlp.router.lora_B.weight": torch.zeros(4, 16),
                },
                str(d / "adapter_model.safetensors"),
            ),
        }
        for name, break_it in cases.items():
            with self.subTest(name):
                directory = self.adapter(name)
                break_it(directory)
                with self.assertRaises(ValueError):
                    LoraAdapter(directory, self.base)

    def test_summary_lists_layers_and_scales(self):
        rows = LoraAdapter(self.adapter(rank=32, rank_pattern=EXPERT_RANKS), self.base).summary()
        self.assertEqual(
            rows[0], {"target": "attention.q_proj", "layers": "0-1", "rank": "32", "alpha": "32", "scale": "1"}
        )
        self.assertEqual(rows[-1]["target"], "experts.down_proj")
        self.assertEqual(rows[-1]["scale"], "4")


class VllmAdapterTest(Scratch):
    def effective_updates(self, directory: Path, scale_of) -> dict[str, torch.Tensor]:
        tensors = load_file(str(next(directory.glob("adapter_model*.safetensors"))))
        if (directory / "adapter_model.safetensors.index.json").exists():
            tensors = {}
            for shard in directory.glob("adapter_model-*.safetensors"):
                tensors.update(load_file(str(shard)))
        return {
            key: scale_of(key) * (tensors[key.replace("lora_A", "lora_B")].double() @ tensors[key].double())
            for key in tensors
            if "lora_A" in key
        }

    def test_scales_are_folded_into_b(self):
        source = self.adapter(rank=32, rank_pattern=EXPERT_RANKS, shards=2)
        adapter = LoraAdapter(source, self.base)
        description = write_vllm_adapter(adapter, self.root / "view")
        config = json.loads((self.root / "view" / "adapter_config.json").read_text())
        self.assertEqual((config["r"], config["lora_alpha"], config["rank_pattern"]), (32, 32, {}))
        self.assertEqual(config["target_modules"], ["q_proj", "k_proj", "v_proj", "o_proj", "experts"])
        self.assertIsNone(config["target_parameters"])
        self.assertFalse(description["factor_bytes_unchanged"])
        scales = {t.lora_a: t.scale for t in adapter.targets.values()}
        original = self.effective_updates(source, lambda key: scales[key])
        served = self.effective_updates(self.root / "view", lambda key: 1.0)
        self.assertEqual(original.keys(), served.keys())
        for key in original:
            torch.testing.assert_close(served[key], original[key], rtol=0, atol=0)

    def test_uniform_scale_keeps_the_factor_bytes(self):
        source = self.adapter(rank=128)
        description = write_vllm_adapter(LoraAdapter(source, self.base), self.root / "view")
        self.assertTrue(description["factor_bytes_unchanged"])
        self.assertEqual(
            (source / "adapter_model.safetensors").read_bytes(),
            (self.root / "view" / "adapter_model.safetensors").read_bytes(),
        )

    def test_a_missing_expert_projection_gets_zero_factors(self):
        description = write_vllm_adapter(LoraAdapter(self.adapter(experts=("down_proj",)), self.base), self.root / "v")
        self.assertEqual(description["zero_filled"], [f"model.layers.{i}.mlp.experts.gate_up_proj" for i in (0, 1)])
        tensors = load_file(str(self.root / "v" / "adapter_model.safetensors"))
        zero = tensors["base_model.model.model.layers.0.mlp.experts.base_layer.lora_B.weight"]
        self.assertEqual((tuple(zero.shape), int(zero.abs().sum())), ((128, 16 * 4), 0))

    def test_vllm_035_gets_the_adapter_as_trained(self):
        source = self.adapter(rank=32, rank_pattern=EXPERT_RANKS)
        adapter = LoraAdapter(source, self.base)
        self.assertEqual((adapter.max_rank, adapter.expert_rank), (32, 8))
        self.assertIsNone(LoraAdapter(self.adapter("attention", experts=()), self.base).expert_rank)
        copy = self.root / "copy"
        description = copy_peft_adapter(adapter, copy)
        self.assertEqual((description["as_trained"], description["expert_rank"]), (True, 8))
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            self.assertEqual((source / name).read_bytes(), (copy / name).read_bytes())
        self.assertEqual(copy_peft_adapter(adapter, copy), description)
        # Each kind of copy replaces the other in the same folder rather than taking it for its own.
        self.assertNotIn("as_trained", write_vllm_adapter(adapter, copy))
        self.assertEqual(json.loads((copy / "adapter_config.json").read_text())["rank_pattern"], {})
        self.assertTrue(copy_peft_adapter(adapter, copy)["as_trained"])
        self.assertEqual(json.loads((copy / "adapter_config.json").read_text())["rank_pattern"], EXPERT_RANKS)
        with self.assertRaises(ValueError):
            copy_peft_adapter(LoraAdapter(self.adapter("sharded", shards=2), self.base), self.root / "sharded-copy")

    def test_a_view_is_not_accepted_as_the_source_adapter(self):
        write_vllm_adapter(LoraAdapter(self.adapter(), self.base), self.root / "view")
        with self.assertRaises(ValueError):
            LoraAdapter(self.root / "view", self.base)


class MergeTest(Scratch):
    def test_a_finished_merge_is_recognized_and_reused(self):
        source = self.adapter()
        adapter = LoraAdapter(source, self.base)
        output = self.merge(source, "merged", "sr")
        record = completed_merge(output)
        self.assertTrue(same_merge(record, self.base, adapter, "sr", seed=0))
        self.assertFalse(same_merge(record, self.base, adapter, "sr", seed=1))
        self.assertFalse(same_merge(record, self.base, adapter, "mr", seed=0))
        self.assertEqual(record["unchanged_tensors_verified"], len(checkpoints.read_index(self.base)) - 2 * (4 + 2))
        with self.assertRaises(FileExistsError):
            self.merge(source, "merged", "sr")

    def test_matched_rounding_keeps_the_update_projection(self):
        stats = completed_merge(self.merge(self.adapter(rank=64), "merged"))["stats"]
        self.assertAlmostEqual(stats["experts"]["retained_projection"], 1.0, delta=0.05)
        self.assertEqual(stats["expert_matrices"], 2 * 2 * 4)

    def test_copy_checks_every_file(self):
        adapter = self.adapter()
        output = self.merge(adapter, "merged")
        copy = self.root / "volume" / "model"
        with quiet():
            copy_merged_model(output, copy)
        self.assertEqual(completed_merge(copy), completed_merge(output))
        # The same model merged again in another run has another merge.json; a different model is refused.
        again = self.merge(adapter, "merged-again")
        record = json.loads((again / "merge.json").read_text())
        (again / "merge.json").write_text(json.dumps({**record, "seconds": record["seconds"] + 60}, indent=2))
        (again / ".complete").write_text(checkpoints.sha256_file(again / "merge.json") + "\n")
        with quiet():
            copy_merged_model(again, copy)
        self.assertEqual(completed_merge(copy)["seconds"], record["seconds"] + 60)
        with self.assertRaises(FileExistsError):
            copy_merged_model(self.merge(self.adapter("other-adapter", seed=1), "other"), copy)
        shard = next(copy.glob("model-*.safetensors"))
        shard.write_bytes(b"x" * shard.stat().st_size)  # same size, other bytes: copied again
        with quiet():
            copy_merged_model(output, copy)
        self.assertEqual(checkpoints.sha256_file(shard), completed_merge(output)["files_sha256"][shard.name])
        shard.unlink()
        source = output / shard.name
        source.write_bytes(b"y" * source.stat().st_size)  # a source file that no longer matches merge.json
        with self.assertRaises(OSError):
            copy_merged_model(output, copy)


STAND_IN_VLLM = '''
"""Answers like vLLM's OpenAI server, after checking the command's flags and the bundle layout."""
import argparse, json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
for flag in ("--model", "--served-model-name", "--host", "--dtype", "--gpu-memory-utilization", "--max-loras",
             "--kv-cache-memory-bytes", "--max-lora-rank", "--max-expert-lora-rank", "--max-num-seqs",
             "--compilation-config"):
    parser.add_argument(flag)
parser.add_argument("--port", type=int)
parser.add_argument("--max-model-len", type=int)
parser.add_argument("--enable-lora", action="store_true")
parser.add_argument("--lora-modules", nargs="*", default=[])
parser.add_argument("--lora-target-modules", nargs="*")
args = parser.parse_args()
assert Path(args.model, "config.json").is_file() and os.environ["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
adapters = dict(module.split("=", 1) for module in args.lora_modules)
assert all(Path(path, "adapter_config.json").is_file() for path in adapters.values())
assert bool(adapters) == args.enable_lora
names = [args.served_model_name, *adapters]
if os.environ.get("STAND_IN_VLLM_ARGS"):  # where the test reads the flags the server got
    Path(os.environ["STAND_IN_VLLM_ARGS"]).write_text(json.dumps(vars(args)))
print("\\x1b[0;36m(EngineCore pid=1)\\x1b[0;0m \\x1b[32mINFO\\x1b[0m \\x1b[90m[kv_cache_utils.py:1]\\x1b[0m "
      "GPU KV cache size: 94,471 tokens", flush=True)  # as vLLM logs it, in color


class Handler(BaseHTTPRequestHandler):
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"data": [{"id": name} for name in names]} if self.path == "/v1/models" else {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = body.get("model", args.served_model_name)
        if model not in names or len(body.get("prompt", [])) >= args.max_model_len:
            self.send_error(400, f"unknown model {model} or prompt too long")
        elif self.path == "/v1/completions":
            usage = {"prompt_tokens": len(body["prompt"]), "completion_tokens": body.get("min_tokens") or 1}
            self.reply({"choices": [{"text": "x"}], "usage": usage})
        else:
            self.reply({"choices": [{"message": {"content": f"1411 ({model})"}}]})

    def log_message(self, *args):
        pass


ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
'''


def write_stand_in_vllm(site: Path, base: Path, version: str | None = None) -> Path:
    """Write the stand-in vLLM server into ``site``, and a tokenizer into ``base``; return ``site``.

    With ``version``, ``site`` also gets package metadata, so ``serving.vllm_version()`` reports that version.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({"Ġthe": 0, "[UNK]": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.save(str(base / "tokenizer.json"))
    (base / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))
    server_module = site / "vllm" / "entrypoints" / "openai" / "api_server.py"
    server_module.parent.mkdir(parents=True)
    for package in (server_module.parent, server_module.parent.parent, server_module.parent.parent.parent):
        (package / "__init__.py").write_text("")
    server_module.write_text(STAND_IN_VLLM)
    if version:
        metadata = site / f"vllm-{version}.dist-info" / "METADATA"
        metadata.parent.mkdir()
        metadata.write_text(f"Metadata-Version: 2.1\nName: vllm\nVersion: {version}\n")
    return site


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class ExportTest(Scratch):
    def load(self, directory: Path) -> dict[str, torch.Tensor]:
        tensors = {}
        for shard in sorted(directory.glob("*.safetensors")):
            tensors.update(load_file(str(shard)))
        return tensors

    def test_fp8_and_bf16_follow_the_evaluated_recipe(self):
        # Transcribed from the export that was served and evaluated: decode, add the update in float32, cast to BF16;
        # for FP8, round each expert matrix to E4M3 with the scale max|W| / 448, both stored as [experts, in, out].
        adapter = LoraAdapter(self.adapter(rank=128, rank_pattern={"mlp.experts.down_proj": 8}), self.base)
        base = self.load(self.base)
        for method in ("bf16", "fp8"):
            merged = self.load(self.merge(adapter.directory, method, method))
            for target in (t for t in adapter.targets.values() if t.kind == "experts"):
                a, b = adapter.load(target)
                source = target.weight.removesuffix("_blocks")
                experts, rows = base[target.weight].shape[:2]
                packed = base[target.weight].reshape(experts, rows, -1)
                scales = base[source + "_scales"].reshape(experts, rows, -1)
                stored, fp8_scales = [], []
                for expert in range(experts):
                    original = reference_mxfp4.dequantize_mxfp4(packed[expert], scales[expert], 32).float()
                    weight = (original + target.scale * (b[expert].float() @ a[expert].float())).to(torch.bfloat16)
                    scale = weight.float().abs().amax().clamp_min(1e-12) / 448.0
                    quantized = (weight.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
                    stored.append((weight if method == "bf16" else quantized).T)
                    fp8_scales.append(float(scale))
                expected = torch.stack(stored).contiguous()
                self.assertTrue(torch.equal(merged[source].view(torch.uint8), expected.view(torch.uint8)), source)
                if method == "fp8":
                    scale_tensor = torch.tensor(fp8_scales)
                    if target.projection == "gate_up_proj":
                        scale_tensor = scale_tensor[:, None].repeat(1, 2)
                    self.assertTrue(torch.equal(merged[source + ".weight_scale"], scale_tensor))

    def test_every_expert_is_converted_and_the_config_matches(self):
        adapter_dir = self.adapter(layers=(0,))
        for method in ("bf16", "fp8", "fp8-mr"):
            with self.subTest(method):
                output = self.merge(adapter_dir, method, method)
                index = checkpoints.read_index(output)
                for layer in (0, 1):
                    self.assertEqual(index[f"model.layers.{layer}.mlp.experts.gate_up_proj"].shape, (4, 64, 128))
                    self.assertNotIn(f"model.layers.{layer}.mlp.experts.gate_up_proj_blocks", index)
                    self.assertIn(f"model.layers.{layer}.mlp.experts.gate_up_proj_bias", index)
                quantization = json.loads((output / "config.json").read_text()).get("quantization_config")
                if method == "bf16":
                    self.assertIsNone(quantization)
                else:
                    self.assertEqual(
                        (quantization["quant_method"], quantization["activation_scheme"]), ("fp8", "dynamic")
                    )
                    self.assertIn("model.layers.1.self_attn.o_proj", quantization["ignored_layers"])
                    self.assertEqual(index["model.layers.1.mlp.experts.down_proj.weight_scale"].shape, (4,))
                    self.assertEqual(index["model.layers.1.mlp.experts.gate_up_proj"].dtype, "F8_E4M3")
                record = completed_merge(output)
                self.assertEqual(record["stats"]["experts_converted"], 2 * 2 * 4)
                self.assertEqual(record["stats"]["expert_matrices"], 2 * 4)

    def test_exact_fp8_scale_keeps_unadapted_experts(self):
        output = self.merge(self.adapter(layers=(0,)), "fp8-mr", "fp8-mr")
        record = completed_merge(output)
        self.assertEqual(record["stats"]["base_values_not_exact_in_fp8"], 0)
        merged, base = self.load(output), self.load(self.base)
        scale = merged["model.layers.1.mlp.experts.down_proj.weight_scale"][:, None, None]
        experts, rows = base["model.layers.1.mlp.experts.down_proj_blocks"].shape[:2]
        packed = base["model.layers.1.mlp.experts.down_proj_blocks"].reshape(experts, rows, -1)
        scales = base["model.layers.1.mlp.experts.down_proj_scales"].reshape(experts, rows, -1)
        original = torch.stack([reference_mxfp4.dequantize_mxfp4(packed[e], scales[e], 32).float().T for e in range(4)])
        self.assertTrue(torch.equal(merged["model.layers.1.mlp.experts.down_proj"].float() * scale, original))


class AuditTest(Scratch):
    def test_passes_for_every_method_and_catches_a_changed_file(self):
        adapter = LoraAdapter(self.adapter(rank=32), self.base)
        outputs = {method: self.root / method for method in ("mr", "sr", "bf16", "fp8", "fp8-mr")}
        with quiet():
            merge_lora(self.base, adapter, outputs, device="cpu")
        for method, path in outputs.items():
            report = audit_merge(path, self.base, adapter, device="cpu")
            self.assertTrue(report["passed"], (method, report["checks"]))
            self.assertEqual(report["expert_matrices"], 2 * 2 * 4)
        shard = next(outputs["mr"].glob("model-*.safetensors"))
        data = bytearray(shard.read_bytes())
        data[-100] ^= 0xFF
        shard.write_bytes(bytes(data))
        self.assertFalse(audit_merge(outputs["mr"], self.base, adapter, device="cpu")["passed"])

    def test_comparison_shows_why_matched_rounding_is_needed(self):
        table = {
            row["method"]: row
            for row in compare_methods(self.base, LoraAdapter(self.adapter(), self.base), device="cpu")
        }
        self.assertEqual(set(table), set(COMPARED))
        self.assertAlmostEqual(table["mr"]["retained_projection"], 1.0, delta=0.05)
        self.assertAlmostEqual(table["bf16"]["retained_projection"], 1.0, delta=0.01)
        self.assertLess(table["mxfp4-rtn"]["retained_projection"], table["mr"]["retained_projection"])
        self.assertLess(table["mr"]["noise_to_update"], table["sr"]["noise_to_update"])

    def test_the_comparison_seed_seeds_stochastic_rounding(self):
        adapter = LoraAdapter(self.adapter(), self.base)
        tables = [
            {row["method"]: row for row in compare_methods(self.base, adapter, seed=seed, device="cpu")}
            for seed in (0, 5)
        ]
        # The tiny base has few enough experts that both seeds sample all of them, in different orders.
        self.assertAlmostEqual(tables[0]["mr"]["retained_projection"], tables[1]["mr"]["retained_projection"], 9)
        self.assertNotEqual(tables[0]["sr"]["retained_projection"], tables[1]["sr"]["retained_projection"])
        with self.assertRaises(ValueError):
            compare_methods(self.base, adapter, samples=0, device="cpu")

    def test_an_unknown_rounding_is_refused(self):
        with self.assertRaises(ValueError):
            round_mxfp4("nearest", torch.zeros(1, 32), torch.zeros(1, 32))

    def test_an_update_too_large_for_the_base_scales_is_pointed_out(self):
        adapter = LoraAdapter(self.adapter(lora_alpha=4096), self.base)
        table = compare_methods(self.base, adapter, device="cpu")
        retained = {row["method"]: row["retained_projection"] for row in table}
        self.assertLess(max(retained["mr"], retained["fp8-mr"]), 0.1)
        self.assertGreater(min(retained["bf16"], retained["fp8"]), 0.99)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_comparison(table)
            merge_lora(self.base, adapter, {"mr": self.root / "mr"}, device="cpu")
            print_audit(audit_merge(self.root / "mr", self.base, adapter, device="cpu"))
        self.assertIn("mr, sr, fp8-mr keep less than 90% of this adapter's expert update", output.getvalue())
        self.assertIn("Note: only 0% of the expert update survives", output.getvalue())


class ServingTest(Scratch):
    def test_local_server_journey_with_a_stand_in_vllm(self):
        site = write_stand_in_vllm(self.root / "site", self.base)
        merged = self.merge(self.adapter(rank=32, rank_pattern=EXPERT_RANKS), "merged")
        live_adapter = LoraAdapter(self.adapter("live", rank=32, rank_pattern=EXPERT_RANKS), self.base)
        options = serving.ServeOptions("gpt-oss-test", max_model_len=64)
        port = free_port()
        for name, model_dir, adapter in (("merged", merged, None), ("live", self.base, live_adapter)):
            with self.subTest(name), mock.patch.object(serving, "fetch_harmony_vocab", return_value=False):
                bundle = self.root / f"bundle-{name}"
                with quiet():
                    serving.prepare_bundle(bundle, model_dir, adapter=adapter)
                command, plan = serving.serving_command(bundle, port, 80 * GIB, options, adapter=adapter)
                self.assertEqual("--enable-lora" in command, adapter is not None)
                server = serving.VllmServer(command, cwd=bundle, port=port, log_path=self.root / f"{name}.log")
                with mock.patch.dict(os.environ, {"PYTHONPATH": str(site)}), quiet():
                    server.start(timeout=60)
                try:
                    with quiet():
                        answers = serving.smoke_test(server, options, adapter_name="adapter" if adapter else None)
                    self.assertEqual(answers["invocations"], "1411 (gpt-oss-test)")
                    if adapter:
                        self.assertEqual(answers["adapter"], "1411 (adapter)")
                finally:
                    server.stop()
                self.assertIsNotNone(server.process.poll())

    def test_live_adapter_on_vllm_035_journey_with_a_stand_in_vllm(self):
        site = write_stand_in_vllm(self.root / "site", self.base)
        adapter = LoraAdapter(self.adapter("live", rank=32, rank_pattern=EXPERT_RANKS), self.base)
        options = serving.ServeOptions("gpt-oss-test", max_model_len=64, max_num_seqs=4)
        bundle, port, flags = self.root / "bundle", free_port(), self.root / "flags.json"
        with (
            mock.patch.object(serving, "vllm_has_expert_lora_rank", return_value=True),
            mock.patch.object(serving, "fetch_harmony_vocab", return_value=False),
            quiet(),
        ):
            serving.prepare_bundle(bundle, self.base, adapter=adapter)
            command, _ = serving.serving_command(bundle, port, 80 * GIB, options, adapter=adapter, kv_cache_bytes=GIB)
        for name in ("adapter_config.json", "adapter_model.safetensors"):  # served as trained
            self.assertEqual((bundle / "adapters/adapter" / name).read_bytes(), (adapter.directory / name).read_bytes())
        server = serving.VllmServer(command, cwd=bundle, port=port, log_path=self.root / "live.log")
        with mock.patch.dict(os.environ, {"PYTHONPATH": str(site), "STAND_IN_VLLM_ARGS": str(flags)}), quiet():
            server.start(timeout=60)
        try:
            with quiet():
                answers = serving.smoke_test(server, options, adapter_name="adapter")
                batch = serving.batch_test(server, options, "adapter", 4)
        finally:
            server.stop()
        self.assertEqual((answers["adapter"], batch["requests"]), ("1411 (adapter)", 4))
        got = json.loads(flags.read_text())
        self.assertEqual(
            [got[key] for key in ("max_lora_rank", "max_expert_lora_rank", "max_num_seqs", "kv_cache_memory_bytes")],
            ["32", "8", "4", str(GIB)],
        )

    def test_expert_lora_rank_needs_vllm_035(self):
        adapter = LoraAdapter(self.adapter(rank=128, rank_pattern=EXPERT_RANKS), self.base)
        for version, ranks in {"0.35.0": (128, 8), "0.36.1+cu130": (128, 8), "0.34.2": (128, None)}.items():
            with self.subTest(version), mock.patch("importlib.metadata.version", return_value=version):
                self.assertEqual(serving.lora_ranks(adapter), ranks)
        with mock.patch("importlib.metadata.version", side_effect=importlib.metadata.PackageNotFoundError("vllm")):
            self.assertIsNone(serving.vllm_version())
            self.assertEqual(serving.lora_ranks(adapter), (128, None))
        same = LoraAdapter(self.adapter("same", rank=16), self.base)
        attention_only = LoraAdapter(self.adapter("attention", rank=16, experts=()), self.base)
        with mock.patch.object(serving, "vllm_has_expert_lora_rank", return_value=True):
            self.assertEqual(serving.lora_ranks(same), (16, None))  # no lower rank to give the experts
            self.assertEqual(serving.lora_ranks(attention_only), (16, None))
        config = json.loads((self.base / "config.json").read_text())
        plan = serving.memory_plan(self.base, 80 * GIB, adapter=adapter, max_lora_rank=128, max_expert_lora_rank=8)
        attention, experts = (
            serving.lora_buffer_bytes(config, 128, {"attention"}),
            serving.lora_buffer_bytes(config, 8, {"experts"}),
        )
        self.assertEqual(plan.lora, attention + experts)

    def test_a_failed_start_reports_the_engine_error_first(self):
        log = self.root / "vllm.log"
        worker = "(Worker pid=7) ERROR [multiproc_executor.py:941] RuntimeError: flashinfer-cubin version (0.6.12) "
        log.write_text("\n".join([
            "(APIServer pid=1) INFO starting", *[worker + "does not match"] * 8, *["  File x.py, line 1"] * 50,
            "(APIServer pid=1) RuntimeError: Engine core initialization failed. See root cause above.",
        ]))  # fmt: skip
        report = serving.VllmServer("true", cwd=self.root, port=3999, log_path=log).log_tail(lines=5)
        lines = report.splitlines()
        self.assertEqual(lines[1], "RuntimeError: flashinfer-cubin version (0.6.12) does not match")
        self.assertEqual(lines[2], "RuntimeError: Engine core initialization failed. See root cause above.")
        self.assertEqual(lines[3], "Last lines:")
        self.assertEqual(len(lines), 9)

    def test_lora_rank_rounds_up_to_a_value_vllm_accepts(self):
        self.assertEqual([serving.vllm_lora_rank(r) for r in (1, 2, 8, 24, 32, 128, 200)], [1, 8, 8, 32, 32, 128, 256])
        with self.assertRaises(ValueError):
            serving.vllm_lora_rank(600)

    def test_command_names_bundle_folders(self):
        options = serving.ServeOptions("gpt-oss-120b", extra_args=("--enforce-eager",))
        merged = serving.vllm_command(8080, options)
        self.assertIn("--model model --served-model-name gpt-oss-120b", merged)
        environment = [
            "VLLM_USE_FLASHINFER_SAMPLER=0",
            "VLLM_WORKER_MULTIPROC_METHOD=spawn",
            "TIKTOKEN_ENCODINGS_BASE=harmony_vocab",
        ]
        self.assertEqual(merged.split()[:4], [*environment, "python"])
        self.assertNotIn("--enable-lora", merged)
        self.assertTrue(merged.endswith("--enforce-eager"))
        live = serving.vllm_command(
            3080, options, adapters={"adapter": "adapters/adapter"}, max_lora_rank=128, kv_cache_bytes=2 * GIB
        )
        self.assertIn("--kv-cache-memory-bytes 2147483648", live)
        self.assertIn("--enable-lora --max-loras 1 --max-lora-rank 128 --lora-modules adapter=adapters/adapter", live)
        few_graphs = serving.vllm_command(3080, options, max_cuda_graph_tokens=64)
        self.assertIn("""--compilation-config '{"max_cudagraph_capture_size": 64}'""", few_graphs)
        self.assertNotIn("--max-num-seqs", live + few_graphs)
        tuned = serving.vllm_command(
            3080, serving.ServeOptions("gpt-oss-120b", max_num_seqs=64), adapters={"adapter": "adapters/adapter"},
            max_lora_rank=128, max_expert_lora_rank=8,
        )  # fmt: skip
        self.assertIn("--max-model-len 16384 --gpu-memory-utilization 0.9 --max-num-seqs 64", tuned)
        self.assertIn("--max-lora-rank 128 --max-expert-lora-rank 8 --lora-modules adapter=adapters/adapter", tuned)

    def test_memory_estimates_match_gpt_oss_120b_on_one_gpu(self):
        lora128 = serving.lora_buffer_bytes(GPT_OSS_120B, 128, {"attention", "experts"})
        self.assertAlmostEqual(lora128 / GIB, 16.0, delta=0.05)
        lora32, lora64 = (serving.lora_buffer_bytes(GPT_OSS_120B, rank, {"attention", "experts"}) for rank in (32, 64))
        weights, h100, rtx = int(60.77 * GIB), WORKLOAD_GPU_BYTES["GPU_XLARGE"], WORKLOAD_GPU_BYTES["GPU_LARGE_RTX"]
        merged = serving.MemoryPlan(weights, 0, h100)
        self.assertTrue(merged.fits)
        self.assertEqual((merged.kv_cache_bytes, merged.cuda_graph_tokens), (None, None))
        # Measured with vLLM 0.28: live rank 32 starts on one H100 only with fewer CUDA graphs; rank 64 does not start.
        rank32 = serving.MemoryPlan(weights, lora32, h100)
        self.assertTrue(rank32.fits)
        self.assertEqual((rank32.kv_cache_bytes, rank32.cuda_graph_tokens), (2 * GIB, 64))
        self.assertFalse(serving.MemoryPlan(weights, lora64, h100).fits)
        self.assertFalse(serving.MemoryPlan(weights, lora128, h100).fits)
        rank128 = serving.MemoryPlan(weights, lora128, rtx)
        self.assertTrue(rank128.fits)
        self.assertEqual((rank128.kv_cache_bytes, rank128.cuda_graph_tokens), (2 * GIB, 64))
        self.assertEqual(choose_workload("aws", weights, 0), "GPU_XLARGE")
        self.assertEqual(choose_workload("aws", weights, lora32), "GPU_XLARGE")
        self.assertEqual(choose_workload("aws", weights, lora128), "GPU_LARGE_RTX")
        self.assertEqual(choose_workload("azure", weights, 0), "GPU_LARGE")
        self.assertIsNone(choose_workload("azure", weights, lora128))  # an 80 GB A100 cannot hold live rank 128
        # Rank-128 attention and rank-8 experts: 16 GiB of buffers before vLLM 0.35, which fit only the RTX PRO 6000,
        # and 1.2 GiB with the experts at their own rank, which fit one H100 (measured with vLLM 0.35).
        split = serving.lora_buffer_bytes(GPT_OSS_120B, 128, {"attention"})
        split += serving.lora_buffer_bytes(GPT_OSS_120B, 8, {"experts"})
        self.assertAlmostEqual(split / GIB, 1.17, delta=0.01)
        self.assertEqual(choose_workload("aws", weights, split), "GPU_XLARGE")

    def test_large_merges_are_spread_over_gpus(self):
        h100 = int(79.2 * GIB)
        fp8, bf16 = int(110.8 * GIB), int(214 * GIB)
        self.assertIsNone(choose_workload("aws", fp8, 0))
        for weights, available, layout in ((fp8, 8, (2, 4)), (fp8, 2, (2, 1)), (bf16, 4, (4, 1)), (bf16, 8, (2, 4))):
            plan_for = lambda gpus, weights=weights: serving.MemoryPlan(weights, 0, h100, gpus)  # noqa: E731
            self.assertEqual(serving.parallel_layout(plan_for, available), layout)
        self.assertEqual(serving.MemoryPlan(fp8, 0, h100, 8).kv_cache_bytes, 2 * GIB)
        with self.assertRaises(ValueError):
            serving.parallel_layout(lambda gpus: serving.MemoryPlan(bf16, 0, h100, gpus), 2)
        command = serving.vllm_command(
            3080, serving.ServeOptions("m", tensor_parallel_size=2, pipeline_parallel_size=4)
        )
        self.assertIn("--tensor-parallel-size 2 --pipeline-parallel-size 4", command)

    def test_bundle_hard_links_the_model_and_mlflow_logs_it(self):
        import mlflow
        from mlflow.pyfunc.model import ChatCompletionResponse, ChatModel

        class Placeholder(ChatModel):
            def predict(self, context, messages, params):
                return ChatCompletionResponse.from_dict({"choices": []})

        merged = self.merge(self.adapter(), "merged")
        with mock.patch.object(serving, "fetch_harmony_vocab", return_value=False), quiet():
            artifacts = serving.prepare_bundle(self.root / "bundle", merged)
            live = serving.prepare_bundle(
                self.root / "live", self.base, adapter=LoraAdapter(self.adapter("a2"), self.base)
            )
        shard = next(merged.glob("model-*.safetensors"))
        self.assertEqual((artifacts["model"] / shard.name).stat().st_ino, shard.stat().st_ino)
        self.assertFalse((artifacts["model"] / ".complete").exists())
        self.assertEqual(sorted(live), ["adapters", "model"])
        saved = self.root / "mlflow_model"
        mlflow.pyfunc.save_model(str(saved), python_model=Placeholder(), artifacts={k: str(v) for k, v in live.items()})
        for name in ("model/config.json", "adapters/adapter/adapter_model.safetensors"):
            path = saved / "artifacts" / name
            self.assertTrue(path.is_file() and not path.is_symlink(), name)

    def test_vllm_fp8_scale_fix_goes_before_the_weight_branch(self):
        package = self.root / "site" / "vllm"
        target = package / "model_executor" / "models" / "gpt_oss.py"
        target.parent.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        loader = (
            "class Model:\n"
            "    def _load_weights_other(\n        self,\n    ):\n"
            "        for name, weight in weights:\n"
            '            if ".w13_weight" in name:\n                pass\n'
            "\n    def load_weights(self):\n"
            '            if ".w13_weight" in name:\n                pass\n'
        )
        target.write_text(loader)
        sys.path.insert(0, str(self.root / "site"))
        try:
            self.assertIn("applied", serving.patch_vllm_fp8_expert_scales())
            self.assertIn("already", serving.patch_vllm_fp8_expert_scales())
            patched = target.read_text()
            self.assertLess(patched.index(".w13_weight_scale"), patched.index('if ".w13_weight" in name'))
            self.assertEqual(patched.count("Per-expert FP8 scales"), 1)
            target.write_text("class Model:\n    pass\n")
            with self.assertRaises(RuntimeError):
                serving.patch_vllm_fp8_expert_scales()
        finally:
            sys.path.remove(str(self.root / "site"))

    def test_vllm_fix_is_applied_once_and_only_where_needed(self):
        package = self.root / "site" / "vllm"
        target = package / "lora" / "ops" / "triton_ops" / "lora_shrink_op.py"
        target.parent.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        target.write_text("def _lora_shrink(inputs):\n    assert inputs.is_contiguous()\n    return inputs\n")
        sys.path.insert(0, str(self.root / "site"))
        try:
            self.assertIn("applied", serving.patch_vllm_lora_shrink())
            self.assertIn("already", serving.patch_vllm_lora_shrink())
            namespace = {}
            exec(target.read_text(), namespace)
            self.assertTrue(namespace["_lora_shrink"](torch.zeros(4, 6)[:, :3]).is_contiguous())
            target.write_text("def _lora_shrink(inputs):\n    return inputs\n")
            self.assertIn("not needed", serving.patch_vllm_lora_shrink())
        finally:
            sys.path.remove(str(self.root / "site"))


class IsolatedTest(Scratch):
    def test_work_runs_in_a_child_process_that_reports_back(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            index = isolated.call(checkpoints.read_index, self.base)
            isolated.call(selfcheck.run, "cpu")
        self.assertEqual(index, checkpoints.read_index(self.base))
        self.assertIn("Self-check passed on cpu", output.getvalue())
        with self.assertRaises(FileNotFoundError) as caught:
            isolated.call(LoraAdapter, self.root / "missing", self.base)
        self.assertIn("In the process running LoraAdapter", caught.exception.__notes__[0])
        self.assertFalse(torch.cuda.is_initialized())
        self.assertNotIn("RuntimeWarning", output.getvalue())  # the package must not import isolated, the entry point

    def test_an_error_that_cannot_be_pickled_arrives_with_the_childs_traceback(self):
        with self.assertRaises(RuntimeError) as caught, quiet():
            isolated.call(raise_an_error_that_cannot_be_pickled)
        self.assertIn("ValueError: ('not picklable'", str(caught.exception))
        self.assertIn('raise ValueError("not picklable", lambda: None)', caught.exception.__notes__[0])


class CheckpointsTest(Scratch):
    def test_local_directories_are_used_in_place(self):
        resolved = checkpoints.resolve(str(self.base), self.root / "cache")
        self.assertEqual(resolved.path, self.base.resolve())
        with self.assertRaises(FileNotFoundError):
            checkpoints.resolve(str(self.root / "missing"), self.root / "cache")

    def test_hub_repos_skip_other_weight_formats_and_can_name_a_folder(self):
        api = mock.MagicMock()
        api.return_value.model_info.return_value.sha = "abc123"

        def download(repo_id, revision, local_dir, allow_patterns, ignore_patterns):
            (Path(local_dir) / "checkpoint-500").mkdir(parents=True)
            self.assertEqual((repo_id, revision, ignore_patterns), ("org/adapter", "abc123", ("original/*", "metal/*")))
            self.assertIn("checkpoint-500/*.safetensors", allow_patterns)

        with (
            mock.patch("huggingface_hub.HfApi", api),
            mock.patch("huggingface_hub.snapshot_download", download),
            quiet(),
        ):
            resolved = checkpoints.resolve("org/adapter/checkpoint-500", self.root / "cache")
        self.assertEqual((resolved.path.name, resolved.revision), ("checkpoint-500", "abc123"))

    def test_mlflow_uris_are_downloaded(self):
        with mock.patch("mlflow.artifacts.download_artifacts", return_value=str(self.base)) as download:
            resolved = checkpoints.resolve("runs:/0123/adapter", self.root / "cache")
        self.assertEqual(resolved.path, self.base)
        self.assertEqual(download.call_args.kwargs["artifact_uri"], "runs:/0123/adapter")


class ApiTest(Scratch):
    def test_load_merge_and_save(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            inputs = gpt_oss_merge.load(str(self.base), str(self.adapter()), work_dir=self.root / "work")
            merged = inputs.merge("sr", seed=3, device="cpu")
            again = inputs.merge("sr", seed=3, device="cpu")
            saved = merged.save(self.root / "volume" / "sr")
        self.assertTrue(merged.audit["passed"])
        self.assertEqual(merged.path, self.root / "work" / "merged-sr")
        self.assertIn(f"Reusing the finished merge in {merged.path}", output.getvalue())
        self.assertEqual(again.record, merged.record)
        self.assertEqual(completed_merge(saved)["files_sha256"], merged.record["files_sha256"])
        with self.assertRaises(ValueError):
            inputs.merge("rtn", device="cpu")

    def test_a_saved_merge_opens_checked_without_merging_again(self):
        with quiet():
            inputs = gpt_oss_merge.load(str(self.base), str(self.adapter()), work_dir=self.root / "work")
            saved = inputs.merge("mr", device="cpu").save(self.root / "volume" / "mr")
            opened = gpt_oss_merge.load_merged(saved, work_dir=self.root / "elsewhere")
        self.assertEqual((opened.method, opened.path, opened.audit), ("mr", self.root / "elsewhere" / "merged-mr", {}))
        self.assertEqual(opened.record["files_sha256"], completed_merge(saved)["files_sha256"])
        (saved / ".complete").unlink()
        with self.assertRaises(ValueError):
            gpt_oss_merge.load_merged(saved, work_dir=self.root / "elsewhere")

    def test_registering_refuses_in_an_ai_runtime_job(self):
        with mock.patch.dict(os.environ, {"DATABRICKS_AIR": "true"}), self.assertRaises(RuntimeError) as raised:
            register_model("main.models.tiny", {}, "true")
        self.assertIn("load_merged", str(raised.exception))

    def test_register_logs_a_model_an_endpoint_can_serve_and_deploy_serves_it(self):
        import mlflow
        from mlflow.utils.env_pack import EnvPackConfig

        with quiet():
            merged = gpt_oss_merge.load(str(self.base), str(self.adapter()), work_dir=self.root / "work").merge(
                "mr", device="cpu"
            )
        client = mock.MagicMock()
        client.config.host = "https://example.cloud.databricks.com"
        self.enterContext(mock.patch.dict(os.environ, {"MLFLOW_ALLOW_FILE_STORE": "true"}))
        mlflow.set_tracking_uri((self.root / "mlruns").as_uri())
        self.addCleanup(mlflow.set_tracking_uri, None)
        packed = EnvPackConfig(name="databricks_model_serving", install_dependencies=False)
        for runtime, env_pack in ((None, None), ("client.6-gpu", packed)):
            with (
                self.subTest(runtime=runtime),
                mock.patch("databricks.sdk.WorkspaceClient", return_value=client),
                mock.patch.object(serving, "fetch_harmony_vocab", return_value=False),
                mock.patch("mlflow.utils.databricks_utils.get_databricks_runtime_version", return_value=runtime),
                mock.patch("mlflow.set_registry_uri"),
                mock.patch("mlflow.register_model", return_value=mock.Mock(version=3)) as register,
                quiet(),
            ):
                registered = merged.register("main.models.tiny")
            self.assertEqual(registered, gpt_oss_merge.Registered("main.models.tiny", "3", "GPU_XLARGE", "base"))
            model_uri, name = register.call_args.args
            self.assertEqual((name, register.call_args.kwargs["env_pack"]), ("main.models.tiny", env_pack))
            logged = Path(mlflow.artifacts.download_artifacts(model_uri, dst_path=str(self.root / f"logged-{runtime}")))
            metadata = mlflow.models.Model.load(logged).metadata
            self.assertEqual(metadata["task"], "llm/v1/chat")
            self.assertIn("--model model --served-model-name base --host 0.0.0.0 --port 8080", metadata["entrypoint"])
            self.assertTrue((logged / "artifacts" / "model" / "config.json").is_file())
        with (
            mock.patch("databricks.sdk.WorkspaceClient", return_value=client),
            mock.patch("gpt_oss_merge.deploy.deploy_endpoint") as deploy,
            mock.patch("gpt_oss_merge.deploy.query", return_value="1411") as query,
            quiet(),
        ):
            registered.deploy("tiny")
        deploy.assert_called_once_with(client, "tiny", "main.models.tiny", "3", "GPU_XLARGE", scale_to_zero=False)
        self.assertEqual(query.call_args.args[:2], (client, "tiny"))

    def test_live_registers_the_base_with_the_adapter_and_deploy_asks_both(self):
        with (
            mock.patch.object(serving, "fetch_harmony_vocab", return_value=False),
            mock.patch.object(serving, "vllm_has_expert_lora_rank", return_value=True),
            quiet(),
        ):
            adapter = self.adapter(rank=32, rank_pattern=EXPERT_RANKS)
            inputs = gpt_oss_merge.load(str(self.base), str(adapter), work_dir=self.root / "work")
            live = inputs.live(adapter_name="lora", workload_type="GPU_XLARGE", max_num_seqs=64, kv_cache_bytes=6 * GIB)
        self.assertIn("--port 8080", live.entrypoint)
        self.assertIn(f"--max-num-seqs 64 --kv-cache-memory-bytes {6 * GIB}", live.entrypoint)
        self.assertIn("--max-lora-rank 32 --max-expert-lora-rank 8 --lora-modules lora=adapters/lora", live.entrypoint)
        self.assertEqual(sorted(live.artifacts), ["adapters", "model"])
        with mock.patch("gpt_oss_merge.deploy.register_model", return_value="5") as register, quiet():
            registered = live.register("main.models.live")
        self.assertEqual(registered, gpt_oss_merge.Registered("main.models.live", "5", "GPU_XLARGE", "base", "lora"))
        self.assertEqual(register.call_args.args[::2], ("main.models.live", live.entrypoint))
        self.assertEqual(register.call_args.kwargs["params"]["max_num_seqs"], 64)
        with (
            mock.patch("databricks.sdk.WorkspaceClient", return_value=mock.MagicMock()),
            mock.patch("gpt_oss_merge.deploy.deploy_endpoint"),
            mock.patch("gpt_oss_merge.deploy.query", return_value="1411") as query,
            quiet(),
        ):
            registered.deploy("live")
        self.assertEqual([call.kwargs.get("adapter_name") for call in query.call_args_list], [None, "lora"])


class CommandLineTest(Scratch):
    def test_merges_audits_and_saves(self):
        output = self.root / "volume" / "fp8-mr"
        arguments = ["--base", str(self.base), "--adapter", str(self.adapter()), "--method", "fp8-mr"]
        with quiet():
            cli.main([*arguments, "--device", "cpu", "--work-dir", str(self.root / "work"), "--output", str(output)])
        self.assertEqual(completed_merge(output)["method"], "fp8-mr")

    def test_registers_and_deploys_when_asked(self):
        arguments = ["--base", str(self.base), "--adapter", str(self.adapter()), "--device", "cpu"]
        arguments += ["--work-dir", str(self.root / "work")]
        with mock.patch.object(gpt_oss_merge.Merged, "register") as register, quiet():
            cli.main([*arguments, "--uc-model", "main.models.tiny", "--endpoint", "tiny"])
        register.assert_called_once_with("main.models.tiny")
        register.return_value.deploy.assert_called_once_with("tiny")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli.main([*arguments, "--endpoint", "tiny"])

    def test_registers_a_saved_merge_without_merging_again(self):
        saved = self.root / "volume" / "mr"
        arguments = ["--base", str(self.base), "--adapter", str(self.adapter()), "--device", "cpu"]
        with quiet():
            cli.main([*arguments, "--work-dir", str(self.root / "work"), "--output", str(saved)])
        elsewhere = ["--merged", str(saved), "--work-dir", str(self.root / "elsewhere")]
        with (
            mock.patch.object(gpt_oss_merge.Merged, "register") as register,
            mock.patch.object(cli, "check") as check,
            quiet(),
        ):
            cli.main([*elsewhere, "--uc-model", "main.models.tiny"])
        register.assert_called_once_with("main.models.tiny")
        check.assert_not_called()
        self.assertTrue((self.root / "elsewhere" / "merged-mr" / ".complete").is_file())
        merge_settings = [[*elsewhere, "--method", "sr"], [*elsewhere, "--seed", "3"], [*elsewhere, "--compare"]]
        for wrong in ([], ["--base", str(self.base)], [*elsewhere, "--base", str(self.base)], *merge_settings):
            with self.subTest(wrong=wrong), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                cli.main(wrong)

    def test_runs_as_a_module(self):
        environment = {**os.environ, "PYTHONPATH": str(FOLDER)}
        command = [sys.executable, "-m", "gpt_oss_merge", "--help"]
        result = subprocess.run(command, capture_output=True, text=True, env=environment, check=True)
        self.assertIn("--adapter", result.stdout)


class ProvenanceTest(unittest.TestCase):
    def test_the_reference_modules_match_their_recorded_source(self):
        package = Path(reference_mxfp4.__file__).parent
        recorded = json.loads((package / "provenance.json").read_text())
        for name in ("mxfp4", "matched"):
            digest = checkpoints.sha256_file(package / f"reference_{name}.py")
            self.assertEqual(digest, recorded[f"vendored_{name}_sha256"], name)


if __name__ == "__main__":
    unittest.main()
