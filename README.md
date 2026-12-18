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

- [`gpt_oss_merge/`](gpt_oss_merge/): the package.
  - `api` holds the steps below, and `cli` the command line.
  - `checkpoints` finds, downloads and copies checkpoints, and `adapter` reads PEFT adapters.
  - `merge` and `arithmetic` do the merge itself, and `export` the BF16 and FP8 merges.
  - `compare` and `audit` check a merge before and after.
  - `serving` builds the vLLM command and the serving bundle, and `deploy` registers in Unity Catalog and creates
    Custom LLM Serving endpoints.
  - `selfcheck` runs numerical checks on the GPU, and `isolated` runs GPU work in child processes.
- [`notebook/merge.ipynb`](notebook/merge.ipynb): merges, saves, registers and serves. It can also register and
  serve a merge that the job saved.
- [`yaml/merge.yaml`](yaml/merge.yaml): an AI Runtime job that merges and saves.
- [`tests/`](tests/): CPU tests on tiny synthetic checkpoints, including a run of the notebook.

The notebook and the job both run the package from this repository. The Databricks AI environment has everything it
needs, so neither installs anything.

## Use it

```python
import gpt_oss_merge

gpt_oss_merge.check()  # the GPU, and a self-check of the merge arithmetic on it
inputs = gpt_oss_merge.load("openai/gpt-oss-120b", "/Volumes/main/models/adapter")
inputs.compare()  # optional: how much of this adapter's update each method keeps
merged = inputs.merge("mr")  # mr, sr, bf16, fp8 or fp8-mr; audited after merging
merged.save("/Volumes/main/models/merged-mr")  # every file checked against its SHA-256
# In a serverless GPU notebook, for this merge or a saved one:
merged = gpt_oss_merge.load_merged("/Volumes/main/models/merged-mr")
model = merged.register("main.models.gpt_oss_120b_mr")  # a version Custom LLM Serving can serve
model.deploy("gpt-oss-120b-mr")  # creates or updates the endpoint, and waits until it answers
```

The base and the adapter can each be a Hugging Face repo id, a local or `/Volumes` directory, or an MLflow artifact
URI. The same steps run from the command line:

```bash
python -m gpt_oss_merge --base openai/gpt-oss-120b --adapter /Volumes/main/models/adapter \
    --method mr --output /Volumes/main/models/merged-mr
python -m gpt_oss_merge --merged /Volumes/main/models/merged-mr \
    --uc-model main.models.gpt_oss_120b_mr --endpoint gpt-oss-120b-mr
```

The second command registers and serves the saved merge without merging again. `pip install .` also installs the
command as `gpt-oss-merge`, and `uv build --wheel` builds a wheel.

## On Databricks

**Merge with the job.** First edit the paths in the job's command. Then, from the `yaml` folder of a local clone:

```bash
databricks air run --file merge.yaml -p <profile>
```

The job uploads `gpt_oss_merge/`, merges on one H100, checks the merge and saves it to the volume.

**Register and serve with the notebook.**
1. Clone this repository into the workspace as a Git folder.
2. Open `notebook/merge.ipynb`, and run it on serverless GPU compute with one H100 and the AI environment
   (`AI v6`). It is set up for that.
3. Set `0 Saved merge` to the job's `--output` folder to register and serve that merge. Leave it empty to merge in the
   notebook as well.

Registering packs the running Python environment into the model version, and the endpoint runs vLLM from it.
Custom LLM Serving starts an environment packed in a serverless notebook, but not one packed in an AI Runtime job. A
version registered in a job had the same files and entrypoint, but its container restarted every few minutes
without starting vLLM. So the package refuses to register inside a job.

The settings, by the notebook's widget number and the command line's flag:

- **`--base`, `--adapter`** (`1`, `2`): each a `/Volumes` or local directory, a Hugging Face repo id such as
  `openai/gpt-oss-120b` (pin it with `--base-revision`), or an MLflow artifact URI. Volume inputs are copied to
  local disk first, and the others downloaded.
- **`--method`** (`3`): `mr` (the default) or `sr` keep the base's MXFP4 experts, 61 GiB for GPT-OSS 120B, which fits
  one endpoint GPU. `bf16`, `fp8` and `fp8-mr` write larger models.
- **`--output`** (`4`): the volume directory for the merged model. It is a Hugging Face model directory with two
  extra files:
  - `merge.json`, which records the inputs, every target, the statistics and every file's SHA-256;
  - `.complete`, which is written last.

  A rerun copies only what is missing, and stops if the folder holds a different merge.
- **`--merged`** (`0`): a saved merge to start from, instead of the base and the adapter.
- **`--uc-model`** (`5`): registers the merge as a new version of `catalog.schema.model`. The version runs vLLM on
  port 8080.
- **`--endpoint`** (`6`): creates the Custom LLM Serving endpoint, or points an existing one at the new version. It
  then waits until the endpoint answers, and prints one answer. The endpoint runs on an H100 (`GPU_XLARGE`) on AWS, or
  an A100 (`GPU_LARGE`) on Azure.

Leave out `--endpoint`, or both `--uc-model` and `--endpoint`, to stop after an earlier step.

**Permissions and previews.** The job and the notebook run as you, and need:

- `READ VOLUME` on the inputs' volumes and `WRITE VOLUME` on the output's;
- `CREATE MODEL` on the model's schema;
- Custom LLM Serving, which is in Public Preview and must be enabled by a workspace admin on the Previews page.

**Time and cost.** For GPT-OSS 120B and a rank-128 adapter, on one H100:

- The job took 14 minutes: the download, the self-check, a 12-minute merge, and the copy to the volume.
- The notebook took 19 minutes to serve the job's saved merge:
  - 1 minute to copy the merge and check it;
  - 11 minutes to register it (MLflow uploads the weights twice, as the logged model and as the packed version);
  - 7 minutes until the new endpoint answered.

  A first deployment can take up to an hour.
- The endpoint bills until you delete it: `databricks serving-endpoints delete <endpoint> -p <profile>`.

Query the endpoint with any OpenAI client, as the notebook's last cell does; `model` is the endpoint's name.

## Tests

```bash
pip install -e ".[test]"             # or use an environment that has PyTorch, MLflow and nbclient
python -m unittest discover -s tests  # CPU, tiny synthetic checkpoints, under two minutes
ruff check . && ruff format --check .
```

The tests run the notebook on the CPU, and check the job's command against the command line. They also check that
`reference_mxfp4.py` and `reference_matched.py` are byte-identical to the research merger they were copied from,
using the hashes in `gpt_oss_merge/provenance.json`.

On Databricks, the job and the notebook each merged the contract-clause adapter into GPT-OSS 120B on one H100, in
about 12 minutes. The merges were byte-identical in every file across four runs: the job and the notebook, on an AWS
and an Azure workspace, with the base from a volume or from Hugging Face. A merge the job saved was then checked in
place: every file's SHA-256 and twelve targets recomputed from the base and adapter. vLLM then served it with the
endpoint's settings. From this repository's layout, as a Git folder on AWS, `yaml/merge.yaml` and
`notebook/merge.ipynb` each merged the same model again, byte-identical in every file. The notebook then registered
the job's saved merge and served it on a new endpoint, which answered.
