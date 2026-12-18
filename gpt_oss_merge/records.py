"""The files that describe a merged model: ``merge.json``, ``merge_experts.jsonl`` and the ``.complete`` marker.

``merge.json`` records the inputs, every target, the statistics and the SHA-256 of every other file. ``.complete``
holds the SHA-256 of ``merge.json`` and is written last, so a model without it is unfinished.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

from .adapter import LoraAdapter, LoraTarget
from .checkpoints import sha256_file

RECORD, MARKER, EXPERT_LOG = "merge.json", ".complete", "merge_experts.jsonl"
METADATA_SUFFIXES = (".json", ".jinja", ".model", ".txt")
METADATA_NAMES = ("LICENSE", "USAGE_POLICY")


@dataclass(frozen=True)
class MergeResult:
    method: str
    path: Path
    record: dict  # the contents of merge.json


def copy_metadata(base_dir: Path, output: Path, *, skip: tuple[str, ...] = ()) -> None:
    """Copy the base's tokenizer, chat template, configs and license files."""
    for item in Path(base_dir).iterdir():
        if not item.is_file() or item.name.startswith(".") or item.name in (RECORD, "adapter_config.json", *skip):
            continue
        if item.suffix in METADATA_SUFFIXES or item.name in METADATA_NAMES:
            shutil.copy2(item, Path(output) / item.name)


def finish(output: Path, record: dict, file_hashes: dict[str, str]) -> MergeResult:
    """Hash the remaining files, write ``merge.json`` with the manifest, and mark the model complete."""
    output = Path(output)
    files = dict(file_hashes)
    for item in sorted(output.iterdir()):
        if item.is_file() and item.name not in files and item.name not in (RECORD, MARKER):
            files[item.name] = sha256_file(item)
    record = {**record, "files_sha256": files}
    (output / RECORD).write_text(json.dumps(record, indent=2))
    (output / MARKER).write_text(sha256_file(output / RECORD) + "\n")
    return MergeResult(record["method"], output, record)


def describe_target(target: LoraTarget) -> dict:
    return {"kind": target.kind, "layer": target.layer, "projection": target.projection, "rank": target.rank,
            "alpha": target.alpha, "scale": target.scale, "lora_a": target.lora_a, "lora_b": target.lora_b}  # fmt: skip


def merge_record(
    method: str,
    experts: str,
    *,
    inputs: dict | None,
    base_dir: Path,
    base_hashes: dict[str, str],
    adapter: LoraAdapter,
    settings: dict,
    stats: dict,
    unchanged: int,
    seconds: float,
) -> dict:
    """Return the contents of ``merge.json`` without the file manifest, which ``finish`` adds."""
    return {
        "method": method,
        "experts": experts,
        "inputs": inputs or {},
        "base": describe_base(base_dir, base_hashes),
        "adapter": {"path": str(adapter.directory), "files_sha256": adapter.file_hashes, "config": adapter.config},
        "settings": settings,
        "targets": {name: describe_target(target) for name, target in adapter.targets.items()},
        "stats": stats,
        "unchanged_tensors_verified": unchanged,
        "versions": {"torch": torch.__version__},
        "seconds": round(seconds, 1),
    }


def describe_base(base_dir: Path, shard_hashes: dict[str, str]) -> dict:
    base_dir = Path(base_dir)
    return {
        "path": str(base_dir),
        "config_sha256": sha256_file(base_dir / "config.json"),
        "shards_sha256": shard_hashes,
        "shards_bytes": {shard: (base_dir / shard).stat().st_size for shard in shard_hashes},
    }


def completed_merge(path: Path) -> dict | None:
    """Return the ``merge.json`` of a finished merge in ``path``, or None if there is no finished merge."""
    record, marker = Path(path) / RECORD, Path(path) / MARKER
    if not record.exists() or not marker.exists() or marker.read_text().strip() != sha256_file(record):
        return None
    return json.loads(record.read_text())


def same_merge(record: dict, base_dir: Path, adapter: LoraAdapter, method: str, seed: int) -> bool:
    """Return whether a finished merge used this base, adapter, method and seed."""
    shards = record["base"]["shards_bytes"]
    return (
        record["method"] == method
        and (method != "sr" or record["settings"]["seed"] == seed)
        and record["adapter"]["files_sha256"] == adapter.file_hashes
        and record["base"]["path"] == str(Path(base_dir).resolve())
        and all((Path(base_dir) / shard).stat().st_size == size for shard, size in shards.items())
    )


def copy_merged_model(source: Path, destination: Path, *, workers: int = 8) -> None:
    """Copy a finished merge, for example to a Unity Catalog volume, and check every file's SHA-256.

    Files already there with the right SHA-256 are kept, so an interrupted copy, or one of the same model merged again
    in another run, only copies what is missing. The completion marker is removed first and copied last.
    """
    source, destination = Path(source), Path(destination)
    record = completed_merge(source)
    if record is None:
        raise ValueError(f"{source} is not a finished merge")
    existing = destination / RECORD
    # merge.json also records the run, such as its local paths and timings, so compare the model files' hashes.
    if existing.exists() and json.loads(existing.read_text()).get("files_sha256") != record["files_sha256"]:
        raise FileExistsError(f"{destination} holds a different merge; choose another destination")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / MARKER).unlink(missing_ok=True)
    expected = {**record["files_sha256"], RECORD: sha256_file(source / RECORD)}

    def copy(name: str) -> None:
        target = destination / name
        kept = name != RECORD and target.exists() and target.stat().st_size == (source / name).stat().st_size
        if kept and sha256_file(target) == expected[name]:
            return
        shutil.copyfile(source / name, target)
        if sha256_file(target) != expected[name]:
            raise OSError(f"{target} does not match its SHA-256 after copying")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(copy, expected))
    shutil.copyfile(source / MARKER, destination / MARKER)
    print(f"Copied and verified {len(expected)} files in {destination}")
