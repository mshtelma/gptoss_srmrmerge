"""The command line: merge an adapter into a base model, audit the merge, save it, and serve it.

    python -m gpt_oss_merge --base openai/gpt-oss-120b --adapter /Volumes/main/models/adapter \\
        --method mr --output /Volumes/main/models/merged-mr
    python -m gpt_oss_merge --merged /Volumes/main/models/merged-mr \\
        --uc-model main.models.gpt_oss_120b_mr --endpoint gpt-oss-120b-mr

The second command registers and serves a saved merge without merging again. Register in a serverless GPU notebook
or notebook job: Custom LLM Serving does not start an environment packed in an AI Runtime job. Installing the
package also installs the command as ``gpt-oss-merge``. A merge runs the self-check first, then the steps of ``api``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .api import check, default_work_dir, load, load_merged
from .merge import METHODS

# Settings of the merge itself, which a saved merge (--merged) already fixed.
MERGE_SETTINGS = ("method", "seed", "base_revision", "adapter_revision", "compare")


def main(argv: list[str] | None = None) -> None:
    """Run the command line on ``argv``, by default the process's arguments."""
    parser = argparse.ArgumentParser(
        prog="gpt-oss-merge",
        description="Merge a PEFT LoRA adapter into a native MXFP4 GPT-OSS checkpoint, audit the merge, save it to a "
        "directory, register it in Unity Catalog, and serve it on a Custom LLM Serving endpoint.",
    )
    parser.add_argument("--base", help="Hugging Face repo id (org/name, optionally /folder), directory, or MLflow URI")
    parser.add_argument("--adapter", help="the PEFT LoRA adapter, in any form --base takes")
    parser.add_argument("--merged", type=Path, help="a merge saved with --output, instead of --base and --adapter")
    parser.add_argument("--method", default="mr", choices=METHODS, help="merge method (default: %(default)s)")
    parser.add_argument("--output", type=Path, help="directory to save the merged model to, for example in a volume")
    parser.add_argument("--uc-model", help="register the merged model as a new version of this catalog.schema.model")
    parser.add_argument("--endpoint", help="create or update this Custom LLM Serving endpoint to serve that version")
    parser.add_argument("--base-revision", help="commit, branch or tag of a Hugging Face base")
    parser.add_argument("--adapter-revision", help="commit, branch or tag of a Hugging Face adapter")
    parser.add_argument("--seed", type=int, default=0, help="seed of stochastic rounding (default: %(default)s)")
    parser.add_argument("--device", default="cuda", help='"cpu" only for tiny test checkpoints')
    parser.add_argument("--work-dir", type=Path, default=default_work_dir(), help="default: %(default)s")
    parser.add_argument("--compare", action="store_true", help="compare the methods on this adapter first")
    args = parser.parse_args(argv)
    if args.merged:
        if args.base or args.adapter:
            parser.error("--merged replaces --base and --adapter: give one or the other")
        changed = [name for name in MERGE_SETTINGS if getattr(args, name) != parser.get_default(name)]
        if changed:
            flags = ", ".join("--" + name.replace("_", "-") for name in changed)
            parser.error(f"{flags} set how to merge, and --merged starts from a merge already made")
    elif not (args.base and args.adapter):
        parser.error("give --base and --adapter to merge, or --merged to start from a saved merge")
    if args.endpoint and not args.uc_model:
        parser.error("--endpoint needs --uc-model: the endpoint serves the version registered there")

    if args.merged:
        merged = load_merged(args.merged, work_dir=args.work_dir)
    else:
        check(args.device)
        inputs = load(
            args.base,
            args.adapter,
            work_dir=args.work_dir,
            base_revision=args.base_revision,
            adapter_revision=args.adapter_revision,
        )
        if args.compare:
            inputs.compare(seed=args.seed, device=args.device)
        merged = inputs.merge(args.method, seed=args.seed, device=args.device)
    if args.output:
        merged.save(args.output)
    elif not args.merged:
        print(f"Merged model: {merged.path}")
    if args.uc_model:
        registered = merged.register(args.uc_model)
        if args.endpoint:
            registered.deploy(args.endpoint)
