"""Register a serving bundle in Unity Catalog, deploy it to a Custom LLM Serving endpoint, and send it chat requests.

Endpoints are created and updated through the REST API, so workload types newer than the installed SDK's enum, such
as ``GPU_LARGE_RTX``, work too.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from datetime import timedelta
from pathlib import Path

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound

from .adapter import LoraAdapter
from .checkpoints import GIB
from .serving import HttpError, MemoryPlan, chat, lora_ranks, memory_plan

# GPU memory of the single-GPU workload types that can hold GPT-OSS 120B, as CUDA reports it.
WORKLOAD_GPU_BYTES = {
    "GPU_XLARGE": 85_019_590_656,  # 1x H100 80GB (AWS), 79.2 GiB
    "GPU_LARGE_RTX": 102_643_269_632,  # 1x RTX PRO 6000 96GB, 95.6 GiB
    "GPU_LARGE": int(79.1 * GIB),  # 1x A100 80GB on Azure
}


def cloud_of(client: WorkspaceClient) -> str:
    """Return "aws", "azure" or "gcp", from the workspace's host name."""
    host = (client.config.host or "").rstrip("/")
    if host.endswith(".azuredatabricks.net"):
        return "azure"
    if ".gcp.databricks.com" in host:
        return "gcp"
    if not host.endswith(".cloud.databricks.com"):
        print(f"Cannot tell the cloud from {host}; choosing endpoint GPUs as on AWS (set workload_type to choose)")
    return "aws"


def choose_workload(cloud: str, weights: int, lora: int) -> str | None:
    """Return the smallest single-GPU workload type that holds the weights and live-LoRA buffers, or None."""
    if cloud == "gcp":
        raise ValueError("Custom LLM Serving is not available on Google Cloud")
    candidates = ("GPU_LARGE",) if cloud == "azure" else ("GPU_XLARGE", "GPU_LARGE_RTX")
    for workload in candidates:
        if MemoryPlan(weights, lora, WORKLOAD_GPU_BYTES[workload]).fits:
            return workload
    return None


def endpoint_workload(
    client: WorkspaceClient, bundle: Path, requested: str = "auto", *, adapter: LoraAdapter | None = None
) -> str | None:
    """Return ``requested``, or for "auto" the smallest workload type that holds the bundle's model, or None.

    With ``adapter``, served live, the GPU must also hold its LoRA buffers.
    """
    if requested != "auto":
        return requested
    rank, expert_rank = lora_ranks(adapter) if adapter else (0, None)
    plan = memory_plan(Path(bundle) / "model", 0, adapter=adapter, max_lora_rank=rank, max_expert_lora_rank=expert_rank)
    return choose_workload(cloud_of(client), plan.weights, plan.lora)  # the sizes do not depend on the GPU


def register_model(
    uc_model: str,
    artifacts: dict[str, Path],
    entrypoint: str,
    *,
    params: dict | None = None,
    record: dict | None = None,
    audit: dict | None = None,
    tmp_dir: Path | None = None,
) -> str:
    """Log the serving bundle as an MLflow model that runs ``entrypoint``, register it, and return the new version.

    Custom LLM Serving runs the entrypoint in the model's artifacts folder, with the Python environment packed into
    the version (``env_pack``), and never calls the model's ``predict``. Packing needs a serverless notebook or
    notebook job; elsewhere the version is registered without it, and an endpoint cannot serve it. An AI Runtime job
    can pack its environment, but Custom LLM Serving does not start it: vLLM never runs and the container restarts,
    so this raises there. MLflow stages three copies of the bundle in ``tmp_dir`` (default: the temporary folder) and
    uploads the weights twice, as the logged model and as the packed version. While it runs, ``tempfile.tempdir`` is
    ``tmp_dir`` for the whole process.
    """
    if "DATABRICKS_AIR" in os.environ:
        raise RuntimeError(
            "Custom LLM Serving does not start an environment packed in an AI Runtime job. Save the merge to a volume "
            "here, and register it in a serverless GPU notebook: gpt_oss_merge.load_merged(path).register(uc_model)"
        )
    import mlflow
    from mlflow.pyfunc.model import ChatCompletionResponse, ChatModel
    from mlflow.utils.databricks_utils import get_databricks_runtime_version
    from mlflow.utils.env_pack import EnvPackConfig

    class Placeholder(ChatModel):  # defined here, so MLflow saves the class itself rather than a reference to it
        def predict(self, context, messages, params):
            return ChatCompletionResponse.from_dict({"choices": []})

    tmp_dir = Path(tmp_dir or tempfile.gettempdir())
    tmp_dir.mkdir(parents=True, exist_ok=True)
    files = [path for folder in artifacts.values() for path in Path(folder).rglob("*") if path.is_file()]
    needed = 3 * sum(path.stat().st_size for path in files) + 20 * GIB
    if (free := shutil.disk_usage(tmp_dir).free) < needed:
        raise OSError(f"Registering needs about {needed / GIB:.0f} GiB free in {tmp_dir}, there are {free / GIB:.0f}")
    serverless = (get_databricks_runtime_version() or "").startswith("client.")
    if not serverless:
        print("Not on serverless compute: registering without env_pack, so Custom LLM Serving cannot deploy it")
    # Pack this environment as it is: its vLLM runs the entrypoint. Installing the model's pip requirements into it
    # first fails where the package index has no MLflow, and adds nothing the entrypoint uses.
    env_pack = EnvPackConfig(name="databricks_model_serving", install_dependencies=False) if serverless else None
    previous, tempfile.tempdir = tempfile.tempdir, str(tmp_dir)
    try:
        mlflow.set_registry_uri("databricks-uc")
        with mlflow.start_run():
            if params:
                mlflow.log_params(params)
            if record:
                mlflow.log_dict(record, "merge.json")
            if audit:
                mlflow.log_dict(audit, "audit.json")
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=Placeholder(),
                artifacts={name: str(path) for name, path in artifacts.items()},
                metadata={"task": "llm/v1/chat", "entrypoint": entrypoint},
                extra_pip_requirements=[f"mlflow=={mlflow.__version__}"],
            )
        version = str(mlflow.register_model(info.model_uri, uc_model, env_pack=env_pack).version)
    finally:
        tempfile.tempdir = previous
    print(f"Registered {uc_model} version {version}")
    return version


def deploy_endpoint(
    client: WorkspaceClient,
    name: str,
    model: str,
    version: str,
    workload_type: str,
    *,
    scale_to_zero: bool = False,
    timeout: timedelta = timedelta(minutes=90),
) -> dict:
    """Create the endpoint, or point it at this model version, and wait until it answers requests.

    Rerunning resumes the wait if the endpoint is still updating to the same version.
    """
    entity = {
        "entity_name": model,
        "entity_version": str(version),
        "workload_type": workload_type,
        "workload_size": "Small",
        "scale_to_zero_enabled": scale_to_zero,
    }
    api = client.api_client
    try:
        endpoint = api.do("GET", f"/api/2.0/serving-endpoints/{name}")
    except NotFound:
        api.do("POST", "/api/2.0/serving-endpoints", body={"name": name, "config": {"served_entities": [entity]}})
        action = "Creating"
    else:
        served = (endpoint.get("config") or {}).get("served_entities", [])
        pending = (endpoint.get("pending_config") or {}).get("served_entities", [])
        if others := {e.get("entity_name") for e in served + pending} - {model}:
            raise ValueError(f"Endpoint {name} serves {sorted(others)}; choose another endpoint name")
        if any(_same_entity(e, entity) for e in (pending or served)):
            action = "Waiting for"
        else:
            api.do("PUT", f"/api/2.0/serving-endpoints/{name}/config", body={"served_entities": [entity]})
            action = "Updating"
    print(f"{action} endpoint {name} ({model} version {version} on {workload_type}).")
    print(f"Follow progress at {client.config.host}/ml/endpoints/{name}", flush=True)
    client.serving_endpoints.wait_get_serving_endpoint_not_updating(name, timeout=timeout)
    endpoint = api.do("GET", f"/api/2.0/serving-endpoints/{name}")
    served = (endpoint.get("config") or {}).get("served_entities", [])
    if not any(_same_entity(e, entity) for e in served) or endpoint["state"].get("ready") != "READY":
        raise RuntimeError(f"Endpoint {name} is not serving version {version}: {endpoint.get('state')}")
    _wait_until_answering(client, name)
    print(f"Endpoint {name} serves {model} version {version}.")
    return endpoint


def _same_entity(current: dict, desired: dict) -> bool:
    return all(str(current.get(key)) == str(value) for key, value in desired.items())


def _wait_until_answering(client: WorkspaceClient, name: str, timeout: float = 15 * 60) -> None:
    """Wait for the first answer: a new endpoint can report ready a few minutes before it accepts requests."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            query(client, name, "Hi", max_tokens=1)
            return
        except HttpError as error:
            if error.status not in (404, 503) or time.monotonic() > deadline:  # 404 and 503 while it starts
                raise
            time.sleep(15)


def query(
    client: WorkspaceClient, name: str, prompt: str, *, adapter_name: str | None = None, max_tokens: int = 1024
) -> str:
    """Send one chat message to the endpoint; ``adapter_name`` selects a live LoRA adapter instead of the base model.

    The endpoint's ``/invocations`` route always uses the base model, so adapter requests go to the workspace's
    chat-completions route with the endpoint named in a header.
    """
    headers = client.config.authenticate()
    if adapter_name is None:
        return chat(f"{client.config.host}/serving-endpoints/{name}/invocations", prompt, max_tokens=max_tokens,
                    headers=headers)  # fmt: skip
    headers = {**headers, "Databricks-Model-Serving-Endpoint": name}
    url = f"{client.config.host}/serving-endpoints/chat/completions"
    return chat(url, prompt, model=adapter_name, max_tokens=max_tokens, headers=headers)
