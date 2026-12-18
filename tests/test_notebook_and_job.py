"""Tests that the notebook and the AI Runtime job run the package in this repository.

The notebook test runs every cell on the CPU, on tiny checkpoints: once to merge and save, once to load the saved
merge. It needs nbclient and ipykernel (the ``test`` extra), and is skipped without them.
"""

from __future__ import annotations

import importlib.util
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))

from gpt_oss_merge import cli  # noqa: E402
from gpt_oss_merge.fixtures import write_random_adapter, write_tiny_base  # noqa: E402
from gpt_oss_merge.records import completed_merge  # noqa: E402

JOB = REPOSITORY / "yaml" / "merge.yaml"
NOTEBOOK = REPOSITORY / "notebook" / "merge.ipynb"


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


@unittest.skipUnless(
    importlib.util.find_spec("nbclient") and importlib.util.find_spec("ipykernel"), "needs nbclient and ipykernel"
)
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
            output = self.run_notebook(settings)
            self.assertIn(f"Copied and verified 6 files in {saved}", output)
            self.assertIsNotNone(completed_merge(saved))

            elsewhere = scratch / "elsewhere"
            output = self.run_notebook({**settings, "GPT_OSS_MERGED": str(saved), "GPT_OSS_WORK_DIR": str(elsewhere)})
            self.assertIn(f"Copied and verified 6 files in {elsewhere / 'merged-sr'}", output)
            self.assertIn(f"Skipped: the merge is saved in {saved}", output)

    def run_notebook(self, settings: dict[str, str]) -> str:
        """Run every cell in the notebook's folder, as Databricks does, and return what the cells printed."""
        import nbformat
        from nbclient import NotebookClient

        notebook = nbformat.read(NOTEBOOK, as_version=4)
        notebook.cells.append(nbformat.v4.new_code_cell("print('package:', gpt_oss_merge.__file__)"))
        # Without PYTHONPATH, the kernel finds the package only through the notebook's own import cell.
        environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        with mock.patch.dict(os.environ, {**environment, **settings}, clear=True):
            client = NotebookClient(notebook, timeout=900, resources={"metadata": {"path": str(NOTEBOOK.parent)}})
            client.execute()
        output = "".join(item.get("text", "") for cell in notebook.cells for item in cell.get("outputs", []))
        self.assertIn(f"package: {REPOSITORY / 'gpt_oss_merge' / '__init__.py'}", output)
        return output


if __name__ == "__main__":
    unittest.main()
