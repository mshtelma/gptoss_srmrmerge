"""Serve a merged model, or the base model with the adapter applied live, with vLLM's OpenAI-compatible server.

The same command runs in the notebook and, as the logged entrypoint, on Model Serving. It names its folders relative
to its working directory: the serving bundle here, and the model's artifacts folder on the endpoint. The bundle holds
``model/`` (the merged model, or the base), ``adapters/<name>/`` for live LoRA, and ``harmony_vocab/``, the
tokenizer files GPT-OSS's chat format loads at startup, so the endpoint needs no internet access for them.
"""

from __future__ import annotations

import gc
import importlib.metadata
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from transformers import AutoTokenizer

from .adapter import LoraAdapter, copy_peft_adapter, link_or_copy, write_vllm_adapter
from .checkpoints import GIB

VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)  # the values vLLM accepts for --max-lora-rank
EXPERT_LORA_RANK_VLLM = (0, 35)  # the first vLLM with --max-expert-lora-rank
HARMONY_VOCAB_URL = "https://openaipublic.blob.core.windows.net/encodings/"
HARMONY_VOCAB_FILES = ("o200k_base.tiktoken", "cl100k_base.tiktoken")
# Memory beyond weights and LoRA buffers that a 16K-context server needs: activations, CUDA graphs, a minimal KV cache.
RESERVED_BYTES = 6 * GIB
FIXED_KV_CACHE_BYTES = 2 * GIB
# vLLM 0.28 on one H100, with a 2 GiB KV cache, loads GPT-OSS 120B in 61.4 GiB without LoRA, and with live LoRA in
# 70.4 GiB at --max-lora-rank 32 and 74.5 GiB at 64. The LoRA buffers grow as lora_buffer_bytes estimates; the other
# 5 GiB are vLLM's Marlin kernels for the MXFP4 experts, which it switches to for LoRA, and its LoRA bookkeeping.
LORA_FIXED_BYTES = 5 * GIB
# GPT-OSS has vLLM capture CUDA graphs for batches of up to 1,024 tokens, 2 GiB of them with live LoRA. Up to 64 tokens
# they take 0.3 GiB, which lets rank-32 live LoRA start on one H100.
FEW_CUDA_GRAPHS = 64
# An exception message in vLLM's log, or PyTorch's report of a failed GPU allocation, which a kernel can turn into
# an unrelated-looking error. The engine's own error comes long before the server's last lines.
LOG_ERROR = re.compile(r"\b[A-Z]\w*(?:Error|Exception): .+|memory allocation failed with OOM.+")


@dataclass(frozen=True)
class ServeOptions:
    """vLLM settings shared by the local server and the endpoint."""

    served_model_name: str
    max_model_len: int = 16384
    gpu_memory_utilization: float = 0.90
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    max_num_seqs: int | None = None  # requests vLLM runs at once; more wait in its queue. None: vLLM's default
    extra_args: tuple[str, ...] = ()

    @property
    def gpus(self) -> int:
        return self.tensor_parallel_size * self.pipeline_parallel_size


def vllm_lora_rank(rank: int) -> int:
    """Return the smallest ``--max-lora-rank`` vLLM accepts for an adapter of this rank."""
    for allowed in VLLM_LORA_RANKS:
        if allowed >= rank:
            return allowed
    raise ValueError(f"vLLM serves LoRA ranks up to {VLLM_LORA_RANKS[-1]}, not {rank}; serve the merged model")


def vllm_version() -> tuple[int, ...] | None:
    """Return the installed vLLM's version as numbers, such as (0, 35, 0), or None if vLLM is not installed."""
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return None
    return tuple(int(number) for number in re.findall(r"\d+", version.split("+")[0])[:3])


def vllm_has_expert_lora_rank() -> bool:
    """Return whether the installed vLLM sizes the experts' LoRA buffers by their own rank (0.35 and later).

    Earlier versions size every module's buffers, all 128 experts of every layer included, by ``--max-lora-rank``:
    an adapter with rank-128 attention and rank-8 experts takes 16 GiB of buffers there, and 1.2 GiB on 0.35.
    """
    version = vllm_version()
    return version is not None and version >= EXPERT_LORA_RANK_VLLM


def lora_ranks(adapter: LoraAdapter) -> tuple[int, int | None]:
    """Return ``--max-lora-rank`` and, where vLLM has it and it is lower, ``--max-expert-lora-rank`` for the adapter."""
    rank = vllm_lora_rank(adapter.max_rank)
    expert_rank = adapter.expert_rank if vllm_has_expert_lora_rank() else None
    return rank, expert_rank if expert_rank is not None and expert_rank < rank else None


def vllm_command(
    port: int,
    options: ServeOptions,
    *,
    adapters: dict[str, str] | None = None,
    max_lora_rank: int | None = None,
    max_expert_lora_rank: int | None = None,
    kv_cache_bytes: int | None = None,
    max_cuda_graph_tokens: int | None = None,
    harmony_vocab: bool = True,
) -> str:
    """Return the shell command that serves ``model/`` (plus live ``adapters``: name -> folder) on ``port``."""
    # FlashInfer's sampler fails at startup on serverless GPU; the evaluated servers started their engines with spawn.
    env = ["VLLM_USE_FLASHINFER_SAMPLER=0", "VLLM_WORKER_MULTIPROC_METHOD=spawn"]
    if harmony_vocab:
        env.append("TIKTOKEN_ENCODINGS_BASE=harmony_vocab")
    args = [
        "python", "-u", "-m", "vllm.entrypoints.openai.api_server",
        "--model", "model",
        "--served-model-name", options.served_model_name,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--dtype", "bfloat16",
        "--max-model-len", str(options.max_model_len),
        "--gpu-memory-utilization", str(options.gpu_memory_utilization),
    ]  # fmt: skip
    if options.tensor_parallel_size > 1:
        args += ["--tensor-parallel-size", str(options.tensor_parallel_size)]
    if options.pipeline_parallel_size > 1:
        args += ["--pipeline-parallel-size", str(options.pipeline_parallel_size)]
    if options.max_num_seqs:
        args += ["--max-num-seqs", str(options.max_num_seqs)]
    if kv_cache_bytes:
        args += ["--kv-cache-memory-bytes", str(kv_cache_bytes)]
    if max_cuda_graph_tokens:
        args += ["--compilation-config", json.dumps({"max_cudagraph_capture_size": max_cuda_graph_tokens})]
    if adapters:
        modules = [f"{name}={folder}" for name, folder in adapters.items()]
        args += ["--enable-lora", "--max-loras", str(len(adapters)), "--max-lora-rank", str(max_lora_rank)]
        if max_expert_lora_rank:
            args += ["--max-expert-lora-rank", str(max_expert_lora_rank)]
        args += ["--lora-modules", *modules]
    return " ".join(env + [shlex.quote(arg) for arg in args + list(options.extra_args)])


def serving_command(
    bundle: Path,
    port: int,
    gpu_bytes: int,
    options: ServeOptions,
    *,
    adapter: LoraAdapter | None = None,
    adapter_name: str = "adapter",
    kv_cache_bytes: int | str | None = "auto",
) -> tuple[str, MemoryPlan]:
    """Return the vLLM command that serves the bundle on GPUs of ``gpu_bytes`` each, and its memory estimate.

    With ``kv_cache_bytes="auto"``, the KV cache is sized as ``MemoryPlan.kv_cache_bytes`` says. When live LoRA leaves
    little room, the command also limits the CUDA graphs vLLM captures, as ``MemoryPlan.cuda_graph_tokens`` says.
    """
    rank, expert_rank = lora_ranks(adapter) if adapter else (0, None)
    plan = memory_plan(
        Path(bundle) / "model", gpu_bytes, adapter=adapter, max_lora_rank=rank, max_expert_lora_rank=expert_rank,
        gpus=options.gpus,
    )  # fmt: skip
    vocab = all((Path(bundle) / "harmony_vocab" / name).is_file() for name in HARMONY_VOCAB_FILES)
    command = vllm_command(
        port,
        options,
        adapters={adapter_name: f"adapters/{adapter_name}"} if adapter else None,
        max_lora_rank=rank or None,
        max_expert_lora_rank=expert_rank,
        kv_cache_bytes=plan.kv_cache_bytes if kv_cache_bytes == "auto" else kv_cache_bytes,
        max_cuda_graph_tokens=plan.cuda_graph_tokens,
        harmony_vocab=vocab,
    )
    return command, plan


def prepare_bundle(
    bundle: Path, model_dir: Path, *, adapter: LoraAdapter | None = None, adapter_name: str = "adapter"
) -> dict[str, Path]:
    """Lay out the folders the vLLM command names, and return them as the artifacts to log.

    ``model`` holds hard links to the files of ``model_dir`` (copies if it is on another file system): MLflow logs
    regular files but not linked folders. With ``adapter``, ``adapters/<adapter_name>`` holds a copy of the adapter
    for the installed vLLM: as trained for vLLM 0.35 and later (``copy_peft_adapter``), else prepared for it
    (``write_vllm_adapter``).
    """
    bundle = Path(bundle)
    model = bundle / "model"
    if model.exists():
        shutil.rmtree(model)
    model.mkdir(parents=True)
    for path in sorted(Path(model_dir).iterdir()):
        if path.is_file() and not path.name.startswith("."):
            link_or_copy(path, model / path.name)
    artifacts = {"model": model}
    if adapter is not None:
        write = copy_peft_adapter if vllm_has_expert_lora_rank() else write_vllm_adapter
        description = write(adapter, bundle / "adapters" / adapter_name)
        print(f"Adapter prepared for vLLM: {json.dumps({k: v for k, v in description.items() if k != 'source'})}")
        artifacts["adapters"] = bundle / "adapters"
    if fetch_harmony_vocab(bundle / "harmony_vocab"):
        artifacts["harmony_vocab"] = bundle / "harmony_vocab"
    return artifacts


def fetch_harmony_vocab(destination: Path) -> bool:
    """Download the tiktoken files GPT-OSS's chat format needs; return False if they cannot be downloaded."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name in HARMONY_VOCAB_FILES:
        path = destination / name
        if path.exists() and path.stat().st_size:
            continue
        try:
            response = requests.get(HARMONY_VOCAB_URL + name, timeout=60)
            response.raise_for_status()
        except requests.RequestException as error:
            print(f"Could not download {name} ({error}); vLLM will download it when it starts")
            return False
        path.write_bytes(response.content)
    return True


@dataclass(frozen=True)
class MemoryPlan:
    """Estimated GPU memory of a vLLM server, and the KV-cache budget and CUDA-graph limit to request."""

    weights: int
    lora: int  # vLLM's LoRA buffers, sized by --max-lora-rank; 0 without live LoRA
    gpu: int  # memory of each GPU
    gpus: int = 1

    @property
    def needed(self) -> int:
        """Return the memory each GPU needs, if tensor and pipeline parallelism split the weights evenly."""
        kernels = LORA_FIXED_BYTES if self.lora else 0
        return (self.weights + self.lora) // self.gpus + kernels + RESERVED_BYTES

    @property
    def fits(self) -> bool:
        return self.needed <= self.gpu

    @property
    def tight(self) -> bool:
        """Return whether live LoRA leaves little room on the GPU."""
        return bool(self.lora) and self.needed > 0.85 * self.gpu

    @property
    def kv_cache_bytes(self) -> int | None:
        """Return a fixed 2 GiB KV cache per GPU, or None to let vLLM size it from the memory left.

        The budget is fixed when live LoRA leaves little room, and on several GPUs, the setting the BF16 and FP8
        merges were evaluated with.
        """
        return FIXED_KV_CACHE_BYTES if self.gpus > 1 or self.tight else None

    @property
    def cuda_graph_tokens(self) -> int | None:
        """Return the largest batch, in tokens, to capture CUDA graphs for, or None for vLLM's default."""
        return FEW_CUDA_GRAPHS if self.tight else None

    def describe(self) -> str:
        text = f"weights {self.weights / GIB:.1f} GiB"
        if self.lora:
            text += f" + live LoRA {self.lora / GIB:.1f} GiB of buffers and {LORA_FIXED_BYTES / GIB:.0f} GiB of kernels"
        per_gpu = f" over {self.gpus} GPUs, {self.needed / GIB:.0f} GiB each" if self.gpus > 1 else ""
        text += f" + ~{RESERVED_BYTES / GIB:.0f} GiB working memory{per_gpu}, on {self.gpu / GIB:.0f} GiB GPUs"
        if self.tight:
            text += f"; a {FIXED_KV_CACHE_BYTES / GIB:.0f} GiB KV cache and CUDA graphs up to {FEW_CUDA_GRAPHS} tokens"
        return text + ("" if self.fits else " -- does not fit")


def memory_plan(
    model_dir: Path,
    gpu_bytes: int,
    *,
    adapter: LoraAdapter | None = None,
    max_lora_rank: int = 0,
    max_expert_lora_rank: int | None = None,
    gpus: int = 1,
) -> MemoryPlan:
    """Estimate the GPU memory of serving ``model_dir``, with ``adapter`` attached live if given.

    The experts' buffers are sized by ``max_expert_lora_rank`` if given, else by ``max_lora_rank`` like the rest.
    """
    weights = sum(path.stat().st_size for path in Path(model_dir).glob("*.safetensors"))
    if adapter is None:
        return MemoryPlan(weights, 0, gpu_bytes, gpus)
    config = json.loads((Path(model_dir) / "config.json").read_text())
    kinds = {target.kind for target in adapter.targets.values()}
    lora = lora_buffer_bytes(config, max_lora_rank, kinds - {"experts"})
    if "experts" in kinds:
        lora += lora_buffer_bytes(config, max_expert_lora_rank or max_lora_rank, {"experts"})
    return MemoryPlan(weights, lora, gpu_bytes, gpus)


def parallel_layout(plan_for, gpus_available: int) -> tuple[int, int]:
    """Return the (tensor, pipeline) parallel sizes for serving a model on up to ``gpus_available`` GPUs.

    ``plan_for(gpus)`` returns the ``MemoryPlan`` on that many GPUs. A model that fits one GPU uses one. Otherwise
    eight GPUs use tensor parallelism 2 and pipeline parallelism 4, the layout the BF16 and FP8 merges were evaluated
    with, and fewer GPUs use tensor parallelism alone.
    """
    if plan_for(1).fits:
        return 1, 1
    if gpus_available >= 8 and plan_for(8).fits:
        return 2, 4
    for gpus in (2, 4):
        if gpus <= gpus_available and plan_for(gpus).fits:
            return gpus, 1
    raise ValueError(f"The model does not fit on {gpus_available} GPUs: {plan_for(gpus_available).describe()}")


def lora_buffer_bytes(config: dict, max_lora_rank: int, kinds: set[str], max_loras: int = 1) -> int:
    """Estimate the BF16 buffers vLLM allocates for LoRA: rank x (in + out) for every adaptable matrix."""
    hidden, intermediate = config["hidden_size"], config["intermediate_size"]
    head_dim = config.get("head_dim") or hidden // config["num_attention_heads"]
    q_size, kv_size = config["num_attention_heads"] * head_dim, config["num_key_value_heads"] * head_dim
    per_layer = 0
    if "attention" in kinds:
        per_layer += (hidden + q_size) + 2 * (hidden + kv_size) + (q_size + hidden)
    if "experts" in kinds:
        per_layer += config["num_local_experts"] * ((hidden + 2 * intermediate) + (intermediate + hidden))
    return 2 * max_loras * max_lora_rank * per_layer * config["num_hidden_layers"]


def release_gpu_memory() -> None:
    """Free the GPU memory PyTorch caches in this process after the merge, which vLLM would count as in use.

    vLLM refuses to start unless ``--gpu-memory-utilization`` of each GPU is free, and with a fixed KV cache it does
    not leave room for memory other processes hold.
    """
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        gc.collect()
        torch.cuda.empty_cache()


class VllmServer:
    """A vLLM server running in the background, with its output in a log file."""

    def __init__(self, command: str, *, cwd: Path, port: int, log_path: Path):
        self.command, self.cwd, self.port, self.log_path = command, Path(cwd), port, Path(log_path)
        self.url = f"http://127.0.0.1:{port}"
        self.process: subprocess.Popen | None = None

    def start(self, timeout: float = 30 * 60) -> None:
        """Start the server and wait until it answers health checks."""
        if self.ready():
            raise RuntimeError(f"A server already answers on port {self.port}; stop it first")
        release_gpu_memory()
        env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
        with self.log_path.open("w") as log:
            self.process = subprocess.Popen(
                self.command, shell=True, cwd=self.cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )  # fmt: skip
        started = last_report = time.monotonic()
        while not self.ready():
            if self.process.poll() is not None:
                raise RuntimeError(f"vLLM exited with code {self.process.returncode}:\n{self.log_tail()}")
            if time.monotonic() - started > timeout:
                self.stop()
                raise TimeoutError(f"vLLM did not start within {timeout / 60:.0f} minutes:\n{self.log_tail()}")
            if time.monotonic() - last_report > 60:
                print(f"Waiting for vLLM to load the model ({time.monotonic() - started:.0f} s)", flush=True)
                last_report = time.monotonic()
            time.sleep(5)
        print(f"vLLM is ready at {self.url} after {time.monotonic() - started:.0f} s; log: {self.log_path}")

    def ready(self) -> bool:
        try:
            return requests.get(f"{self.url}/health", timeout=2).ok
        except requests.RequestException:
            return False

    def stop(self) -> None:
        """Stop the server and every process it started."""
        if self.process is None or self.process.poll() is not None:
            return
        for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
            try:
                os.killpg(self.process.pid, sig)
            except ProcessLookupError:
                return
            try:
                self.process.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                continue
        print(f"vLLM (process group {self.process.pid}) did not exit; it may still hold GPU memory", flush=True)

    def log_tail(self, lines: int = 40) -> str:
        """Return the log's distinct errors, of which the first is usually the cause, and its end."""
        log = self.log_path.read_text(errors="replace").splitlines()
        errors = {}  # errors that differ only in their numbers, such as sizes or process ids, count as one
        for line in log:
            if match := LOG_ERROR.search(line):
                errors.setdefault(re.sub(r"\d+", "#", match.group(0)), match.group(0))
        summary = [f"Errors in {self.log_path}:", *list(errors.values())[:5], "Last lines:"] if errors else []
        return "\n".join([*summary, *log[-lines:]])


class HttpError(RuntimeError):
    """An HTTP error response from a server or an endpoint, with its status code."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def chat(
    url: str,
    prompt: str,
    *,
    model: str | None = None,
    max_tokens: int = 1024,
    headers: dict[str, str] | None = None,
    **extra: Any,
) -> str:
    """Send one user message to an OpenAI-style chat route and return the answer; raise ``HttpError`` on failure."""
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, **extra}
    if model:
        body["model"] = model
    response = requests.post(url, json=body, headers=headers, timeout=600)
    if not response.ok:
        raise HttpError(response.status_code, f"HTTP {response.status_code} from {url}: {response.text[:500]}")
    return answer(response.json()["choices"][0]["message"])


def answer(message: dict) -> str:
    """Return a chat message's text, or its reasoning if a reasoning model stopped before answering."""
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return (content or message.get("reasoning_content") or message.get("reasoning") or "").strip()


def smoke_test(server: VllmServer, options: ServeOptions, *, adapter_name: str | None = None) -> dict:
    """Check the routes Model Serving uses, a multi-token decode and a full-context prefill; return the answers."""
    models = {row["id"] for row in requests.get(f"{server.url}/v1/models", timeout=10).json()["data"]}
    expected = {options.served_model_name} | ({adapter_name} if adapter_name else set())
    if not expected <= models:
        raise AssertionError(f"The server lists {sorted(models)}, not {sorted(expected)}")
    prompt = "What is 17 * 83? Answer with the number only."
    results = {"invocations": chat(f"{server.url}/invocations", prompt, max_tokens=512, reasoning_effort="low")}
    print(f"/invocations ({options.served_model_name}): {results['invocations']!r}")
    if adapter_name:
        for name in (options.served_model_name, adapter_name):
            results[name] = chat(f"{server.url}/v1/chat/completions", prompt, model=name, reasoning_effort="low")
            print(f"/v1/chat/completions model={name}: {results[name]!r}")
    # Token ids give an exact prompt length. Eight forced tokens run the decode kernels, which a one-token reply skips.
    model = adapter_name or options.served_model_name
    token = AutoTokenizer.from_pretrained(server.cwd / "model").encode(" the", add_special_tokens=False)[0]
    decode = _completion(server, model, [token] * min(128, options.max_model_len // 2), max_tokens=8, min_tokens=8,
                         ignore_eos=True)  # fmt: skip
    if decode["usage"]["completion_tokens"] != 8:
        raise AssertionError(f"Expected 8 generated tokens, got {decode['usage']}")
    prefill = _completion(server, model, [token] * (options.max_model_len - 1), max_tokens=1)
    if prefill["usage"]["prompt_tokens"] != options.max_model_len - 1:
        raise AssertionError(f"The full-context request did not run as sent: {prefill['usage']}")
    print(f"Decoded 8 tokens and prefilled {options.max_model_len - 1} tokens with model={model}")
    return results


def batch_test(
    server: VllmServer, options: ServeOptions, model: str, concurrency: int, *, prompt_tokens: int = 1024,
    max_tokens: int = 256,
) -> dict:  # fmt: skip
    """Send ``concurrency`` requests at once and check that every one generates ``max_tokens`` tokens.

    Each prompt is ``prompt_tokens`` tokens long and starts with a different token, so the prefix cache shares
    nothing. At ``options.max_num_seqs`` concurrency the batch is as large as the server runs: a KV cache or CUDA
    graph setting that cannot hold it fails here rather than on the endpoint. Returns the throughput.
    """
    vocabulary = AutoTokenizer.from_pretrained(server.cwd / "model")
    token = vocabulary.encode(" the", add_special_tokens=False)[0]
    max_tokens = min(max_tokens, options.max_model_len // 2)
    length = min(prompt_tokens, options.max_model_len - max_tokens - 1)

    def one(index: int) -> dict:
        prompt = [index % len(vocabulary)] + [token] * (length - 1)
        return _completion(server, model, prompt, max_tokens=max_tokens, min_tokens=max_tokens, ignore_eos=True)

    started = time.monotonic()
    with ThreadPoolExecutor(concurrency) as pool:
        replies = list(pool.map(one, range(concurrency)))
    seconds = time.monotonic() - started
    generated = [reply["usage"]["completion_tokens"] for reply in replies]
    if set(generated) != {max_tokens} or not server.ready():
        raise AssertionError(f"Expected {max_tokens} tokens from each request, got {sorted(set(generated))}")
    result = {"requests": concurrency, "seconds": round(seconds, 1), "tokens_per_s": round(sum(generated) / seconds)}
    print(f"{concurrency} requests at once of {length} + {max_tokens} tokens, model={model}: all answered in "
          f"{seconds:.1f} s, {result['tokens_per_s']} generated tokens/s")  # fmt: skip
    return result


def _completion(server: VllmServer, model: str, prompt: list[int], **params) -> dict:
    response = requests.post(
        f"{server.url}/v1/completions", json={"model": model, "prompt": prompt, "temperature": 0, **params}, timeout=900
    )
    if not response.ok:
        raise HttpError(response.status_code, f"HTTP {response.status_code}: {response.text[:500]}")
    return response.json()


_SHRINK_ASSERT = "    assert inputs.is_contiguous()\n"
_SHRINK_FIX = "    inputs = inputs.contiguous()  # GPT-OSS MXFP4 layers can pass a strided view\n"


def patch_vllm_lora_shrink() -> str:
    """Let vLLM's LoRA shrink kernel take the strided activations GPT-OSS's MXFP4 layers produce.

    With LoRA enabled, vLLM 0.28 can hand the kernel a strided view of a padded MXFP4 activation, which fails the
    kernel's ``assert inputs.is_contiguous()``. The fix copies the view to contiguous memory first. It edits the
    installed file, so a model registered afterwards packs the fixed vLLM. vLLM versions without that exact line are
    left unchanged.
    """
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        return "vLLM is not installed"
    path = Path(spec.origin).parent / "lora" / "ops" / "triton_ops" / "lora_shrink_op.py"
    source = path.read_text() if path.exists() else ""
    if "inputs = inputs.contiguous()" in source:
        return f"vLLM LoRA fix already in {path}"
    if source.count(_SHRINK_ASSERT) != 1:
        return f"vLLM LoRA fix not needed: {path} does not have the line it fixes"
    path.write_text(source.replace(_SHRINK_ASSERT, _SHRINK_FIX + _SHRINK_ASSERT))
    return f"vLLM LoRA fix applied to {path}"


_FP8_SCALE_SITE = '            if ".w13_weight" in name:\n'
_FP8_SCALE_FIX = """            # Per-expert FP8 scales are not spatial weight tensors.
            if name.endswith((".w13_weight_scale", ".w2_weight_scale")):
                param = params_dict[name]
                if use_ep:
                    weight = weight[ep_rank_start:ep_rank_end]
                if param.shape != weight.shape:
                    raise ValueError(f"FP8 expert scale shape mismatch: {name}")
                param.data.copy_(weight)
                loaded_params.add(name)
                continue
"""


def patch_vllm_fp8_expert_scales() -> str:
    """Let vLLM's GPT-OSS loader read the per-expert weight scales of the fp8 models.

    vLLM 0.28's loader for unquantized and FP8 GPT-OSS checkpoints matches ``.w13_weight`` inside
    ``.w13_weight_scale``, so it slices and transposes the scales as if they were expert weights. The fix copies the
    scales directly, before that branch. It changes neither arithmetic nor kernels, and edits the installed file only
    where it has exactly the line it fixes.
    """
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        return "vLLM is not installed"
    path = Path(spec.origin).parent / "model_executor" / "models" / "gpt_oss.py"
    source = path.read_text()
    before, method, rest = source.partition("    def _load_weights_other(\n")
    body, next_method, after = rest.partition("\n    def ")
    if _FP8_SCALE_FIX in body:
        return f"vLLM FP8 scale fix already in {path}"
    if not method or body.count(_FP8_SCALE_SITE) != 1:
        raise RuntimeError(f"{path} does not have the loader code the FP8 fix was written for; check FP8 loading")
    body = body.replace(_FP8_SCALE_SITE, _FP8_SCALE_FIX + _FP8_SCALE_SITE)
    path.write_text(before + method + body + next_method + after)
    return f"vLLM FP8 scale fix applied to {path}"
