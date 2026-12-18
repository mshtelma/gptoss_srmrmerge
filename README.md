# gptoss_srmrmerge

Merge a PEFT LoRA adapter into GPT-OSS while keeping its native MXFP4 expert weights. Then save, register and serve
the merged model on Databricks.

GPT-OSS stores its expert weights in MXFP4. Blocks of 32 values share one power-of-two scale, and each value is a
4-bit code on a coarse grid. A LoRA update is far smaller than one step of that grid, so rounding `W + ΔW` to the
nearest code gives back `W`, and the update is lost. Two methods keep the update in the same format, with the base's
scales, files and size (61 GiB for GPT-OSS 120B):

- **SR, stochastic rounding.** Each value moves one grid step toward its update with probability
  `update / step`, and stays otherwise. On average every value is `W + ΔW`. It is reproducible with a seed.
- **MR, matched rounding.** It is deterministic, and its noise is about a third of SR's. Each output row's update is
  multiplied by the factor whose round-to-nearest result, projected onto the update, equals the update. Rounding a
  multiple of the update to nearest is the least noisy change on the grid that gives that projection (a Lagrange
  multiplier argument). Only the values whose update is largest relative to their grid step move. A row that no
  factor serves at least half of keeps its codes.

Attention weights are merged into BF16 with every method. `bf16`, `fp8` and `fp8-mr` also store the experts at higher
precision, for multi-GPU serving.

| Method | Experts | GPT-OSS 120B | Serves on |
|---|---|---|---|
| `mr` (default) | MXFP4 on the base's block scales, matched rounding | 61 GiB | 1 H100, or an endpoint |
| `sr` | MXFP4 on the base's block scales, stochastic rounding | 61 GiB | 1 H100, or an endpoint |
| `bf16` | BF16 | 214 GiB | 4-8 H100s |
| `fp8` | E4M3, one `max\|W\|/448` scale per expert matrix | 111 GiB | 2-8 H100s |
| `fp8-mr` | `fp8`'s format, with a power-of-two scale that keeps the base values, and matched rounding | 111 GiB | 2-8 H100s |

The table below is for a rank-128 adapter trained for contract-clause extraction, scored on 96 held-out excerpts.
The differences among the live adapter and its merges are within the test's 95% intervals.

| Model | Span F1 | Token F1 |
|---|---:|---:|
| Base | 14.91% | 32.93% |
| Live LoRA | 57.85% | 66.10% |
| SR | 58.78% | 67.71% |
| MR | 59.26% | 69.81% |
| BF16 | 58.88% | 68.16% |
| FP8 | 57.05% | 67.28% |

## What is here

- [`gpt_oss_merge/`](gpt_oss_merge/): the package, which is the source of the wheel.
  - `api` holds the steps below, and `cli` the command line.
  - `checkpoints` finds, downloads and copies checkpoints, and `adapter` reads PEFT adapters.
  - `merge` and `arithmetic` do the merge itself, and `export` the BF16 and FP8 merges.
  - `compare` and `audit` check a merge before and after.
  - `serving` builds the vLLM command and the serving bundle, and `deploy` registers in Unity Catalog and creates
    Custom LLM Serving endpoints.
  - `selfcheck` runs numerical checks on the GPU, and `isolated` runs GPU work in child processes.
- [`air_merge_job/`](air_merge_job/): a self-contained folder that holds:
  - the wheel `gpt_oss_merge-0.1.0-py3-none-any.whl`;
  - `merge.yaml`, an AI Runtime job;
  - `merge.ipynb`, a notebook that runs the same steps with the same wheel;
  - its own README.
- [`tests/`](tests/): CPU tests on tiny synthetic checkpoints.

## Use it

```python
import gpt_oss_merge

gpt_oss_merge.check()  # the GPU, and a self-check of the merge arithmetic on it
inputs = gpt_oss_merge.load("openai/gpt-oss-120b", "/Volumes/main/models/adapter")
inputs.compare()  # optional: how much of this adapter's update each method keeps
merged = inputs.merge("mr")  # mr, sr, bf16, fp8 or fp8-mr; audited after merging
merged.save("/Volumes/main/models/merged-mr")  # every file checked against its SHA-256
model = merged.register("main.models.gpt_oss_120b_mr")  # a version Custom LLM Serving can serve
model.deploy("gpt-oss-120b-mr")  # creates or updates the endpoint, and waits until it answers
```

The base and the adapter can each be a Hugging Face repo id, a local or `/Volumes` directory, or an MLflow artifact
URI. The same steps run from the command line, which the wheel also installs as `gpt-oss-merge`:

```bash
python -m gpt_oss_merge --base openai/gpt-oss-120b --adapter /Volumes/main/models/adapter \
    --method mr --output /Volumes/main/models/merged-mr \
    --uc-model main.models.gpt_oss_120b_mr --endpoint gpt-oss-120b-mr
```

On Databricks, run them as the AI Runtime job, `cd air_merge_job && databricks air run --file merge.yaml -p
<profile>`, or as the notebook `air_merge_job/merge.ipynb` on serverless GPU compute. First, edit the example paths
in `merge.yaml` and the notebook's defaults. Registering packs the running Python environment into the model
version, and the endpoint runs vLLM from it, so registering needs serverless compute. The details are in
[`air_merge_job/README.md`](air_merge_job/README.md).

Merging needs PyTorch, safetensors and `huggingface_hub`. The Databricks AI environment has them, so the job and the
notebook install the wheel with `--no-deps`. The `serving` and `databricks` extras list what serving and deployment
use.

## Tests and the wheel

```bash
python -m unittest discover -s tests                 # CPU, tiny synthetic checkpoints, under a minute
uv build --wheel && cp dist/*.whl air_merge_job/     # after changing the package
```

The tests check that the wheel in `air_merge_job/` holds this source. They also check that `reference_mxfp4.py` and
`reference_matched.py` are byte-identical to the research merger they were copied from, using the hashes recorded in
`provenance.json`.

On Databricks, `merge.yaml` and `merge.ipynb` each merged the contract-clause adapter into GPT-OSS 120B on one H100,
in about 12 minutes. The merges were byte-identical in every file across four runs: the job and the notebook, on an
AWS and an Azure workspace, with the base from a volume or from Hugging Face.
