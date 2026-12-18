"""Tests that the notebooks and the AI Runtime job run the package in this repository.

The notebook tests run every cell on the CPU, on tiny checkpoints. The merge notebook runs once to merge and save,
once to load the saved merge. The live-LoRA notebooks run against a stand-in vLLM server that reports version 0.35,
and stop before registering; the self-contained one runs from a folder outside the repository. They need nbclient
and ipykernel (the ``test`` extra), and are skipped without them.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(REPOSITORY / "tests"))  # test_gpt_oss_merge, however the tests are started

from test_gpt_oss_merge import EXPERT_RANKS, GIB, write_stand_in_vllm  # noqa: E402

from gpt_oss_merge import cli  # noqa: E402
from gpt_oss_merge.fixtures import write_random_adapter, write_tiny_base  # noqa: E402
from gpt_oss_merge.records import completed_merge  # noqa: E402

JOB = REPOSITORY / "yaml" / "merge.yaml"
NOTEBOOK = REPOSITORY / "notebook" / "merge.ipynb"
LIVE_NOTEBOOK = REPOSITORY / "notebook" / "serve_live.ipynb"
SELF_CONTAINED_NOTEBOOK = REPOSITORY / "notebook" / "serve_live_self_contained.ipynb"
NOTEBOOK_TOOLS = importlib.util.find_spec("nbclient") and importlib.util.find_spec("ipykernel")


class JobTest(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load(JOB.read_text())

    def test_uploads_the_package_from_the_repository_root(self):
        source = self.config["code_source"]
        self.assertEqual((JOB.parent / source["root_path"]).resolve(), REPOSITORY)
        self.assertEqual(source["include_paths"], ["gpt_oss_merge"])

    def test_merges_and_saves_without_registering(self):
        command = self.config["command"]
        subprocess.run(["bash", "-n", "-c", command], check=True)
        lines = command.replace("\\\n", " ").splitlines()
        self.assertEqual(lines[0], 'cd "$CODE_SOURCE_PATH"')
        words = shlex.split(lines[1])
        self.assertEqual(words[:3], ["python", "-m", "gpt_oss_merge"])
        self.assertEqual(len(lines), 2, "the job runs only the package")
        with mock.patch.object(cli, "check") as check, mock.patch.object(cli, "load") as load:
            cli.main(words[3:])  # argparse exits on any argument the command line does not take
        check.assert_called_once_with("cuda")
        self.assertEqual(load.call_args.args[0], "openai/gpt-oss-120b")
        merged = load.return_value.merge.return_value
        load.return_value.merge.assert_called_once_with("mr", seed=0, device="cuda")
        merged.save.assert_called_once_with(Path("/Volumes/main/mshtelma/data/gpt_oss_lora_merge/cuad-r128-mr"))
        merged.register.assert_not_called()


def run_notebook(test: unittest.TestCase, path: Path, settings: dict[str, str], *, package: bool = True) -> str:
    """Run the notebook's cells, except those tagged install, in its folder as Databricks does; return their output.

    Without the repository on PYTHONPATH, the kernel finds the package only through the notebook's own import cell.
    ``package=False`` checks instead that the notebook never imported it.
    """
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.read(path, as_version=4)
    notebook.cells = [cell for cell in notebook.cells if "install" not in cell.metadata.get("tags", [])]
    check = "gpt_oss_merge.__file__" if package else "sorted(m for m in sys.modules if m.startswith('gpt_oss_merge'))"
    notebook.cells.append(nbformat.v4.new_code_cell(f"print('package:', {check})"))
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    with mock.patch.dict(os.environ, {**environment, **settings}, clear=True):
        client = NotebookClient(notebook, timeout=900, resources={"metadata": {"path": str(path.parent)}})
        client.execute()
    output = "".join(item.get("text", "") for cell in notebook.cells for item in cell.get("outputs", []))
    test.assertIn(f"package: {REPOSITORY / 'gpt_oss_merge' / '__init__.py' if package else []}", output)
    return output


@unittest.skipUnless(NOTEBOOK_TOOLS, "needs nbclient and ipykernel")
class NotebookTest(unittest.TestCase):
    def test_merges_saves_and_loads_the_saved_merge_with_the_repository_package(self):
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            base = write_tiny_base(scratch / "base", layers=2, experts=4, hidden=64)
            adapter = write_random_adapter(base, scratch / "adapter", rank=16, layers=(0, 1))
            saved = scratch / "volume" / "sr"
            settings = {
                "GPT_OSS_MERGED": "",
                "GPT_OSS_BASE": str(base),
                "GPT_OSS_ADAPTER": str(adapter),
                "GPT_OSS_METHOD": "sr",
                "GPT_OSS_OUTPUT": str(saved),
                "GPT_OSS_UC_MODEL": "",
                "GPT_OSS_ENDPOINT": "",
                "GPT_OSS_DEVICE": "cpu",
                "GPT_OSS_WORK_DIR": str(scratch / "work"),
            }
            output = run_notebook(self, NOTEBOOK, settings)
            self.assertIn(f"Copied and verified 6 files in {saved}", output)
            self.assertIsNotNone(completed_merge(saved))

            elsewhere = scratch / "elsewhere"
            output = run_notebook(
                self, NOTEBOOK, {**settings, "GPT_OSS_MERGED": str(saved), "GPT_OSS_WORK_DIR": str(elsewhere)}
            )
            self.assertIn(f"Copied and verified 6 files in {elsewhere / 'merged-sr'}", output)
            self.assertIn(f"Skipped: the merge is saved in {saved}", output)


@unittest.skipUnless(NOTEBOOK_TOOLS, "needs nbclient and ipykernel")
class LiveNotebookTest(unittest.TestCase):
    def test_lays_out_and_checks_the_live_adapter_then_stops_before_registering(self):
        ranks = {name: 4 for name in EXPERT_RANKS}
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            base = write_tiny_base(scratch / "base", layers=2, experts=4, hidden=64)
            adapter = write_random_adapter(base, scratch / "adapter", rank=16, layers=(0, 1), rank_pattern=ranks)
            site = write_stand_in_vllm(scratch / "site", base, version="0.35.0")  # on PYTHONPATH, with no package
            work, flags = scratch / "work", scratch / "flags.json"
            vocabulary = work / "serve-live" / "harmony_vocab"  # present, so nothing is downloaded
            vocabulary.mkdir(parents=True)
            for name in ("o200k_base.tiktoken", "cl100k_base.tiktoken"):
                (vocabulary / name).write_text("stand-in")
            settings = {
                "GPT_OSS_BASE": str(base),
                "GPT_OSS_ADAPTER": str(adapter),
                "GPT_OSS_ADAPTER_NAME": "lora",
                "GPT_OSS_MAX_NUM_SEQS": "8",
                "GPT_OSS_KV_CACHE_GIB": "0.5",
                "GPT_OSS_WORKLOAD_TYPE": "GPU_XLARGE",
                "GPT_OSS_UC_MODEL": "",
                "GPT_OSS_ENDPOINT": "",
                "GPT_OSS_MAX_MODEL_LEN": "64",
                "GPT_OSS_WORK_DIR": str(work),
                "PYTHONPATH": str(site),
                "STAND_IN_VLLM_ARGS": str(flags),
            }
            output = run_notebook(self, LIVE_NOTEBOOK, settings)
            self.assertIn("vLLM 0.35.0", output)
            self.assertIn("\nGPU KV cache size: 94,471 tokens\n", output)  # vLLM's log line, without its colors
            self.assertIn("--max-lora-rank 16 --max-expert-lora-rank 4 --lora-modules lora=adapters/lora", output)
            self.assertIn("8 requests at once of 31 + 32 tokens, model=lora: all answered", output)
            self.assertIn("Skipped: set 7 Register as UC model", output)
            self.assertIn("Skipped: set 8 Deploy to endpoint", output)
            served = json.loads(flags.read_text())
            self.assertEqual((served["max_num_seqs"], served["max_expert_lora_rank"]), ("8", "4"))
            self.assertEqual((served["port"], served["kv_cache_memory_bytes"]), (3080, str(GIB // 2)))
            as_trained = work / "serve-live" / "adapters" / "lora" / "adapter_config.json"
            self.assertEqual(as_trained.read_bytes(), (adapter / "adapter_config.json").read_bytes())

            # Empty: vLLM's own limit; auto: the package's KV cache estimate.
            run_notebook(self, LIVE_NOTEBOOK, {**settings, "GPT_OSS_MAX_NUM_SEQS": "", "GPT_OSS_KV_CACHE_GIB": "auto"})
            served = json.loads(flags.read_text())
            self.assertEqual((served["max_num_seqs"], served["kv_cache_memory_bytes"]), (None, None))


@unittest.skipUnless(NOTEBOOK_TOOLS, "needs nbclient and ipykernel")
class SelfContainedNotebookTest(unittest.TestCase):
    def run_copy(self, scratch: Path, settings: dict[str, str]) -> str:
        """Run a copy of the notebook in a folder of its own, where it cannot import the repository's package."""
        folder = scratch / "imported"
        folder.mkdir(exist_ok=True)
        shutil.copy(SELF_CONTAINED_NOTEBOOK, folder)
        return run_notebook(self, folder / SELF_CONTAINED_NOTEBOOK.name, settings, package=False)

    def test_serves_the_adapter_as_trained_and_checks_it_without_the_package(self):
        ranks = {name: 4 for name in EXPERT_RANKS}
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            base = write_tiny_base(scratch / "base", layers=2, experts=4, hidden=64)
            adapter = write_random_adapter(base, scratch / "adapter", rank=16, layers=(0, 1), rank_pattern=ranks)
            site = write_stand_in_vllm(scratch / "site", base, version="0.35.0")  # on PYTHONPATH, with no package
            work, flags = scratch / "work", scratch / "flags.json"
            vocabulary = work / "bundle" / "harmony_vocab"  # present, so nothing is downloaded
            vocabulary.mkdir(parents=True)
            for name in ("o200k_base.tiktoken", "cl100k_base.tiktoken"):
                (vocabulary / name).write_text("stand-in")
            settings = {
                "GPT_OSS_BASE": str(base),
                "GPT_OSS_ADAPTER": str(adapter),
                "GPT_OSS_ADAPTER_NAME": "lora",
                "GPT_OSS_MAX_NUM_SEQS": "8",
                "GPT_OSS_KV_CACHE_GIB": "0.5",
                "GPT_OSS_WORKLOAD_TYPE": "GPU_XLARGE",
                "GPT_OSS_UC_MODEL": "",
                "GPT_OSS_ENDPOINT": "",
                "GPT_OSS_MAX_MODEL_LEN": "64",
                "GPT_OSS_WORK_DIR": str(work),
                "PYTHONPATH": str(site),
                "STAND_IN_VLLM_ARGS": str(flags),
            }
            output = self.run_copy(scratch, settings)
            self.assertIn("vLLM 0.35.0", output)
            self.assertIn("  attention: 8 modules in 2 layers, rank 16\n", output)
            self.assertIn("  experts: 4 modules in 2 layers, rank 4\n", output)
            self.assertIn("--max-lora-rank 16 --max-expert-lora-rank 4 --lora-modules lora=adapters/lora", output)
            self.assertIn("--port 8080", output)  # the entrypoint
            self.assertIn("\nGPU KV cache size: 94,471 tokens\n", output)  # vLLM's log line, without its colors
            self.assertIn("/v1/chat/completions model=lora: '1411 (lora)'", output)
            self.assertIn("8 requests at once of 31 + 32 tokens, model=lora: all answered", output)
            self.assertIn("A request of 63 prompt tokens, the most the context holds, answered", output)
            self.assertIn("Skipped: set 7 Register as UC model", output)
            self.assertIn("Skipped: set 8 Deploy to endpoint", output)
            served = json.loads(flags.read_text())
            self.assertEqual((served["port"], served["max_num_seqs"]), (3080, "8"))
            self.assertEqual((served["kv_cache_memory_bytes"], served["max_expert_lora_rank"]), (str(GIB // 2), "4"))
            self.assertEqual(json.loads(served["compilation_config"]), {"max_cudagraph_capture_size": 64})
            self.assertIsNone(served["lora_target_modules"])  # the experts are adapted: vLLM's default modules
            as_trained = work / "bundle" / "adapters" / "lora"
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                self.assertEqual((as_trained / name).read_bytes(), (adapter / name).read_bytes())
            self.assertEqual(
                sorted(p.name for p in (work / "bundle").iterdir()), ["adapters", "harmony_vocab", "model"]
            )

            # Attention only: no expert buffers. Empty: vLLM's own request limit; auto: vLLM sizes the KV cache.
            attention = write_random_adapter(base, scratch / "attention", rank=8, layers=(0,), experts=())
            settings.update(GPT_OSS_ADAPTER=str(attention), GPT_OSS_MAX_NUM_SEQS="", GPT_OSS_KV_CACHE_GIB="auto")
            output = self.run_copy(scratch, settings)
            self.assertIn("--max-lora-rank 8 --lora-target-modules qkv_proj o_proj --lora-modules", output)
            served = json.loads(flags.read_text())
            self.assertEqual((served["max_num_seqs"], served["kv_cache_memory_bytes"]), (None, None))
            self.assertEqual(
                (served["max_expert_lora_rank"], served["lora_target_modules"]), (None, ["qkv_proj", "o_proj"])
            )
            self.assertIn("8 requests at once of 31 + 32 tokens", output)

    def test_stops_on_settings_and_adapters_it_cannot_serve(self):
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            base = write_tiny_base(scratch / "base", layers=1, experts=4, hidden=64)
            sharded = write_random_adapter(base, scratch / "sharded", rank=8, shards=2)
            site = write_stand_in_vllm(scratch / "site", base, version="0.35.0")
            settings = {
                "GPT_OSS_BASE": str(base),
                "GPT_OSS_ADAPTER": str(sharded),
                "GPT_OSS_UC_MODEL": "",
                "GPT_OSS_ENDPOINT": "",
                "GPT_OSS_WORK_DIR": str(scratch / "work"),
                "PYTHONPATH": str(site),
            }
            from nbclient.exceptions import CellExecutionError

            for changes, message in (
                ({}, "vLLM reads one adapter_model.safetensors"),
                ({"GPT_OSS_UC_MODEL": "main.models"}, "must be a catalog.schema.model name"),
                ({"GPT_OSS_UC_MODEL": "", "GPT_OSS_ENDPOINT": "an-endpoint"}, "set both"),
            ):
                with self.subTest(changes=changes), self.assertRaisesRegex(CellExecutionError, message):
                    self.run_copy(scratch, {**settings, **changes})


if __name__ == "__main__":
    unittest.main()
