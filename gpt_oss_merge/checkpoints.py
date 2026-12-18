"""Find, download, index and copy Hugging Face checkpoints without loading their weights.

A checkpoint source is one of:

- a local directory, including a Unity Catalog volume path (``/Volumes/<catalog>/<schema>/<volume>/...``);
- an MLflow artifact URI (``runs:/``, ``models:/`` or ``dbfs:/``);
- a Hugging Face repo id, optionally followed by a folder inside the repo (``org/name`` or ``org/name/sub/dir``).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

# Files a model or adapter directory needs. GPT-OSS repos also hold the same weights in other formats
# (original/ and metal/), which are skipped.
HF_PATTERNS = ("*.json", "*.safetensors", "*.jinja", "*.model", "*.txt", "LICENSE", "USAGE_POLICY")
HF_SKIP = ("original/*", "metal/*")
MLFLOW_SCHEMES = ("runs:/", "models:/", "dbfs:/")
GIB = 1024**3
COPY_CHUNK = 64 * 1024**2
DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "BF16": 2, "F16": 2, "F32": 4, "I32": 4, "F64": 8, "I64": 8}
TORCH_DTYPES = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16, "F16": torch.float16,
                "F32": torch.float32}  # fmt: skip


@dataclass(frozen=True)
class Resolved:
    """A checkpoint available as a local directory, and where it came from."""

    path: Path
    source: str
    revision: str | None = None  # the Hugging Face commit, when downloaded from the Hub

    def describe(self) -> dict:
        return {"source": self.source, "revision": self.revision, "path": str(self.path)}


def resolve(source: str, cache_dir: Path, *, revision: str | None = None) -> Resolved:
    """Return a local directory holding the checkpoint, downloading or copying it under ``cache_dir`` if needed.

    Volume directories are copied to local disk: the merge reads each file several times, and vLLM loads faster from
    local disk.
    """
    source = source.strip()
    if not source:
        raise ValueError("Set the checkpoint location: a directory, an MLflow URI or a Hugging Face repo id")
    destination = Path(cache_dir) / _slug(source, revision)
    if source.startswith(MLFLOW_SCHEMES):
        import mlflow

        destination.mkdir(parents=True, exist_ok=True)
        path = mlflow.artifacts.download_artifacts(artifact_uri=source, dst_path=str(destination))
        return Resolved(Path(path), source)
    local = Path(source).expanduser()
    if local.is_dir():
        if local.resolve().parts[1:2] == ("Volumes",):
            print(f"Copying {local} to local disk at {destination}", flush=True)
            copy_tree(local, destination)
            return Resolved(destination, source)
        return Resolved(local.resolve(), source)
    if source.startswith(("/", ".", "~")):
        raise FileNotFoundError(f"Checkpoint directory not found: {source}")
    return _download_from_hub(source, destination, revision)


def _download_from_hub(source: str, destination: Path, revision: str | None) -> Resolved:
    from huggingface_hub import HfApi, snapshot_download

    parts = source.removeprefix("hf://").strip("/").split("/")
    repo_id, subfolder = "/".join(parts[:2]), "/".join(parts[2:])
    patterns = [f"{subfolder}/{pattern}" if subfolder else pattern for pattern in HF_PATTERNS]
    commit = HfApi().model_info(repo_id, revision=revision).sha
    print(f"Downloading {repo_id}{'/' + subfolder if subfolder else ''} at {commit} to {destination}", flush=True)
    snapshot_download(repo_id, revision=commit, local_dir=destination, allow_patterns=patterns, ignore_patterns=HF_SKIP)
    path = destination / subfolder if subfolder else destination
    if not path.is_dir():
        raise FileNotFoundError(f"{source} has no files matching {patterns}")
    return Resolved(path, source, commit)


def _slug(source: str, revision: str | None) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", source.strip("/"))[-80:]
    return f"{name}@{revision}" if revision else name


@dataclass(frozen=True)
class TensorInfo:
    """Where one tensor's bytes are in a safetensors shard."""

    shard: str
    start: int  # absolute offset of the data in the shard file
    size: int
    shape: tuple[int, ...]
    dtype: str

    @property
    def end(self) -> int:
        return self.start + self.size


def read_index(directory: Path, prefix: str = "model") -> dict[str, TensorInfo]:
    """Index every tensor of ``<prefix>.safetensors`` or of the shards its ``.index.json`` lists."""
    directory = Path(directory)
    index_path = directory / f"{prefix}.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"] if index_path.exists() else None
    shards = sorted(set(weight_map.values())) if weight_map else [f"{prefix}.safetensors"]
    tensors: dict[str, TensorInfo] = {}
    for shard in shards:
        if Path(shard).name != shard:
            raise ValueError(f"Shard names must be plain file names: {shard}")
        path = directory / shard
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; expected {prefix}.safetensors or its sharded index")
        file_size = path.stat().st_size
        with path.open("rb") as handle:
            (header_size,) = struct.unpack("<Q", handle.read(8))
            if not 2 <= header_size <= min(file_size - 8, 100 * 1024**2):
                raise ValueError(f"Invalid safetensors header in {path}")
            header = json.loads(handle.read(header_size))
        data_start = 8 + header_size
        ranges = []
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            begin, end = entry["data_offsets"]
            if name in tensors or not 0 <= begin <= end <= file_size - data_start:
                raise ValueError(f"Duplicate tensor or invalid offsets in {path}: {name}")
            item_size = DTYPE_BYTES.get(entry["dtype"])
            if item_size is None or math.prod(entry["shape"]) * item_size != end - begin:
                raise ValueError(f"Unsupported dtype or wrong byte length in {path}: {name}")
            tensors[name] = TensorInfo(shard, data_start + begin, end - begin, tuple(entry["shape"]), entry["dtype"])
            ranges.append((begin, end))
        ranges.sort()
        if any(previous[1] > current[0] for previous, current in itertools.pairwise(ranges)):
            raise ValueError(f"Overlapping tensors in {path}")
    if weight_map and (set(tensors) != set(weight_map) or any(weight_map[n] != t.shard for n, t in tensors.items())):
        raise ValueError(f"{index_path} disagrees with the shard headers")
    return tensors


def read_bytes(directory: Path, info: TensorInfo) -> bytes:
    with (Path(directory) / info.shard).open("rb") as handle:
        handle.seek(info.start)
        data = handle.read(info.size)
    if len(data) != info.size:
        raise ValueError(f"{info.shard} ends inside a tensor")
    return data


def to_tensor(data: bytes, info: TensorInfo) -> torch.Tensor:
    return torch.frombuffer(bytearray(data), dtype=TORCH_DTYPES[info.dtype]).reshape(info.shape)


def to_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def copy_tree(source: Path, destination: Path, *, workers: int = 8) -> None:
    """Copy every file under ``source`` to ``destination`` in parallel, skipping files already copied."""
    files = [path for path in sorted(Path(source).rglob("*")) if path.is_file()]

    def copy(path: Path) -> None:
        target = Path(destination) / path.relative_to(source)
        if not target.exists() or target.stat().st_size != path.stat().st_size:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(copy, files))


def require_free_disk(path: Path, needed: int, *, margin: int = 4 * GIB) -> None:
    """Raise unless the disk holding ``path`` has ``needed`` bytes free, plus ``margin``."""
    free = shutil.disk_usage(path).free
    if free < needed + margin:
        raise OSError(f"Need {needed / GIB:.0f} GiB of free disk, have {free / GIB:.0f} GiB")


def read_expert_tensor(
    directory: Path, tensors: dict[str, TensorInfo], blocks: str, data: bytes | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a packed MXFP4 expert tensor as ``[experts, rows, columns / 2]`` codes and its block scales.

    ``blocks`` names the ``..._blocks`` tensor; ``data`` is its bytes, if already read.
    """
    info, scales = tensors[blocks], tensors[blocks.removesuffix("_blocks") + "_scales"]
    experts, rows = info.shape[:2]
    packed = to_tensor(read_bytes(directory, info) if data is None else data, info).reshape(experts, rows, -1)
    return packed, to_tensor(read_bytes(directory, scales), scales).reshape(experts, rows, -1)
