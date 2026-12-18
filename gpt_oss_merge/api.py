"""Get a base model and an adapter, merge them with one method, audit the merge, save it, and serve it.

    inputs = load("openai/gpt-oss-120b", "/Volumes/main/models/adapter")
    merged = inputs.merge("mr")
    merged.save("/Volumes/main/models/merged-mr")
    model = merged.register("main.models.gpt_oss_120b_mr")  # a version a Custom LLM Serving endpoint can serve
    model.deploy("gpt-oss-120b-mr")

``load_merged("/Volumes/main/models/merged-mr")`` opens a saved merge, for example one an AI Runtime job saved, to
register and serve it without merging again. The notebooks and the command line (``cli``) run these steps. The GPU
work runs in child processes (``isolated``), so the calling process holds no GPU memory afterwards and a vLLM server
can start on an empty GPU.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from . import selfcheck
from .adapter import LoraAdapter
from .audit import audit_merge, print_audit
from .checkpoints import GIB, Resolved, resolve
from .compare import compare_methods, print_comparison
from .merge import METHODS, merge_lora
from .records import completed_merge, copy_merged_model, same_merge

T = TypeVar("T")


def default_work_dir() -> Path:
    """Return ``gpt-oss-merge`` on /local_disk0, or in the temporary folder where /local_disk0 is not writable.

    Serverless GPU compute cannot write to /local_disk0; its temporary folder is on the same large disk.
    """
    disk = "/local_disk0" if os.access("/local_disk0", os.W_OK) else tempfile.gettempdir()
    return Path(disk, "gpt-oss-merge")


def check(device: str = "cuda") -> list[tuple[str, int]]:
    """Print the GPUs and run the self-check on ``device``; return each GPU's name and memory in bytes."""
    from .isolated import gpu_info

    gpus = _in_child(gpu_info) if device == "cuda" else []
    if gpus:
        print(f"GPU: {len(gpus)} x {gpus[0][0]}, {gpus[0][1] / GIB:.0f} GiB each")
    _in_child(selfcheck.run, device)
    return gpus


def load(
    base: str,
    adapter: str,
    *,
    work_dir: str | Path | None = None,
    base_revision: str | None = None,
    adapter_revision: str | None = None,
) -> Inputs:
    """Get the base model and the adapter, and check that every adapter tensor maps to a base weight.

    Each is a Hugging Face repo id, optionally followed by a folder in the repo (``org/name/checkpoint-500``), a
    local or /Volumes directory, or an MLflow artifact URI. Downloads, and copies of volume directories, go to
    ``work_dir/inputs``; the revisions pin Hugging Face downloads.
    """
    work_dir = Path(work_dir) if work_dir else default_work_dir()
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"Work directory: {work_dir}, {shutil.disk_usage(work_dir).free / GIB:.0f} GiB free")
    base_source = resolve(base, work_dir / "inputs", revision=base_revision)
    adapter_source = resolve(adapter, work_dir / "inputs", revision=adapter_revision)
    lora = LoraAdapter(adapter_source.path, base_source.path)
    print(f"Base: {base_source.path}")
    print(f"Adapter: {adapter_source.path}, trained on {lora.config.get('base_model_name_or_path')}")
    for row in lora.summary():
        print("  {target:<22} layers {layers:<8} rank {rank:<5} alpha {alpha:<6} scale {scale}".format(**row))
    return Inputs(base_source, adapter_source, lora, work_dir)


def load_merged(path: str | Path, *, work_dir: str | Path | None = None) -> Merged:
    """Copy a merge that ``Merged.save`` saved, for example to a volume, to ``work_dir`` and check every file.

    The copy can be registered and served without merging again. Its ``audit`` is empty: the merge was audited
    before it was saved, and the copy is checked against the SHA-256 of every file in ``merge.json``.
    """
    work_dir = Path(work_dir) if work_dir else default_work_dir()
    record = completed_merge(Path(path))
    if record is None:
        raise ValueError(f"{path} holds no finished merge: merge.json, or the .complete marker matching it, is missing")
    local = work_dir / f"merged-{record['method']}"
    held = completed_merge(local) if local.exists() else None
    if local.exists() and (held is None or held["files_sha256"] != record["files_sha256"]):
        print(f"Replacing {local}, which holds an unfinished or different merge")
        shutil.rmtree(local)
    copy_merged_model(Path(path), local)
    return Merged(record["method"], local, completed_merge(local), {}, work_dir)


@dataclass(frozen=True)
class Inputs:
    """A base model and an adapter, as local directories, ready to merge."""

    base: Resolved
    adapter_source: Resolved
    adapter: LoraAdapter
    work_dir: Path

    def compare(self, *, seed: int = 0, device: str = "cuda") -> list[dict]:
        """Merge a sample of expert matrices with every method, and print how much of the update each keeps.

        ``seed`` is the merge's: it seeds stochastic rounding here as it does in ``merge``.
        """
        table = _in_child(compare_methods, self.base.path, self.adapter, seed=seed, device=device)
        print_comparison(table)
        return table

    def merge(self, method: str = "mr", *, seed: int = 0, device: str = "cuda") -> Merged:
        """Merge into ``work_dir/merged-<method>``, or reuse the same finished merge there, and audit the result.

        ``seed`` fixes the random numbers of stochastic rounding (``sr``). Raises if the audit fails.
        """
        if method not in METHODS:
            raise ValueError(f"Unknown merge method {method!r}; choose one of {', '.join(METHODS)}")
        path = self.work_dir / f"merged-{method}"
        record = completed_merge(path)
        if record and same_merge(record, self.base.path, self.adapter, method, seed):
            print(f"Reusing the finished merge in {path}")
        else:
            if path.exists():
                print(f"Replacing {path}, which holds an unfinished or different merge")
                shutil.rmtree(path)
            sources = {"base": self.base.describe(), "adapter": self.adapter_source.describe()}
            outputs = {method: path}
            results = _in_child(
                merge_lora, self.base.path, self.adapter, outputs, seed=seed, device=device, inputs=sources
            )
            record = results[method].record
        audit = _in_child(audit_merge, path, self.base.path, self.adapter, device=device)
        print_audit(audit)
        if not audit["passed"]:
            raise RuntimeError(f"The audit of {path} failed; delete it and merge again")
        return Merged(method, path, record, audit, self.work_dir)


@dataclass(frozen=True)
class Merged:
    """A finished merge that passed its audit, in ``work_dir``."""

    method: str
    path: Path
    record: dict  # the contents of merge.json
    audit: dict  # empty for a merge opened with load_merged
    work_dir: Path  # where register lays out the serving bundle

    def save(self, destination: str | Path) -> Path:
        """Copy the merged model to ``destination``, for example a /Volumes directory, and check every file's SHA-256.

        Files already there are kept, so a rerun only copies what is missing.
        """
        destination = Path(destination)
        copy_merged_model(self.path, destination)
        return destination

    def register(
        self,
        uc_model: str,
        *,
        workload_type: str = "auto",
        served_model_name: str | None = None,
        max_model_len: int = 16384,
    ) -> Registered:
        """Register the merged model as a new version of ``uc_model`` that a Custom LLM Serving endpoint can serve.

        The version runs vLLM, from this Python environment, which MLflow packs into it, on one endpoint GPU of
        ``workload_type``. "auto" picks the smallest that holds the model: on AWS an H100 (``GPU_XLARGE``), else an
        RTX PRO 6000 (``GPU_LARGE_RTX``); on Azure an A100 (``GPU_LARGE``). Run it in a serverless GPU notebook or
        notebook job; an environment packed in an AI Runtime job does not start on Custom LLM Serving. It needs
        ``CREATE MODEL`` on the schema. ``served_model_name`` defaults to the base's name.
        """
        from databricks.sdk import WorkspaceClient

        from .deploy import WORKLOAD_GPU_BYTES, endpoint_workload, register_model
        from .serving import ServeOptions, patch_vllm_fp8_expert_scales, prepare_bundle, serving_command

        if self.method.startswith("fp8"):
            print(patch_vllm_fp8_expert_scales())  # the packed environment's vLLM then loads the FP8 scales
        bundle = self.work_dir / "serve"
        artifacts = prepare_bundle(bundle, self.path)
        workload = endpoint_workload(WorkspaceClient(), bundle, workload_type)
        if workload is None:
            raise ValueError(f"No single-GPU endpoint holds the {self.method} merge; serve it with vLLM on more GPUs")
        base = self.record["inputs"]["base"]
        name = served_model_name or Path(base["source"].rstrip("/")).name
        gpu_bytes = WORKLOAD_GPU_BYTES.get(workload)
        if gpu_bytes is None:
            gpu_bytes = WORKLOAD_GPU_BYTES["GPU_XLARGE"]
            print(f"The GPU memory of {workload} is not known here; sizing vLLM for an 80 GB H100 (GPU_XLARGE)")
        options = ServeOptions(name, max_model_len, gpu_memory_utilization=0.95)
        entrypoint, plan = serving_command(bundle, 8080, gpu_bytes, options)
        print(f"Endpoint GPU {workload}: {plan.describe()}")
        print(f"Entrypoint: {entrypoint}")
        params = {
            "base_model": base["source"],
            "adapter": self.record["inputs"]["adapter"]["source"],
            "merge_method": self.method,
            "workload_type": workload,
        }
        version = register_model(
            uc_model, artifacts, entrypoint, params=params, record=self.record, audit=self.audit,
            tmp_dir=self.work_dir / "tmp",
        )  # fmt: skip
        return Registered(uc_model, version, workload, name)


@dataclass(frozen=True)
class Registered:
    """A Unity Catalog model version that a Custom LLM Serving endpoint can serve."""

    model: str
    version: str
    workload_type: str
    served_model_name: str

    def deploy(self, endpoint: str, *, scale_to_zero: bool = False) -> dict:
        """Create the endpoint, or point it at this version, wait until it answers, and print one answer.

        A first deployment of GPT-OSS 120B can take an hour; rerunning resumes the wait. The endpoint bills until you
        delete it. Custom LLM Serving is in Public Preview: a workspace admin enables it on the Previews page.
        """
        from databricks.sdk import WorkspaceClient

        from .deploy import deploy_endpoint, query

        client = WorkspaceClient()
        state = deploy_endpoint(
            client, endpoint, self.model, self.version, self.workload_type, scale_to_zero=scale_to_zero
        )
        print(f"{self.served_model_name}: {query(client, endpoint, 'What is 17 * 83?')}")
        return state


def _in_child(function: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    # Imported here: ``isolated`` is also the child processes' entry point, and runs as __main__ there.
    from .isolated import call

    return call(function, *args, **kwargs)
