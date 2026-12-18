# gptoss_srmrmerge

Merge a PEFT LoRA adapter into GPT-OSS while keeping its native MXFP4 expert weights. Then save, register and serve
the merged model on Databricks. Or serve the adapter live, unmerged, with vLLM 0.35 (see
[Serve the adapter live](#serve-the-adapter-live)).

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
- [`notebook/serve_live.ipynb`](notebook/serve_live.ipynb): serves the base model with the adapter applied live by
  vLLM 0.35, checks it on the notebook's GPU, then registers and serves it.
- [`notebook/serve_live_self_contained.ipynb`](notebook/serve_live_self_contained.ipynb): does the same with all of
  its code in its cells. Import the one file into any workspace: it needs no clone of this repository.
- [`yaml/merge.yaml`](yaml/merge.yaml): an AI Runtime job that merges and saves.
- [`tests/`](tests/): CPU tests on tiny synthetic checkpoints, including runs of the notebooks.

The notebooks and the job run the package from this repository, except the self-contained notebook, which needs only
vLLM and MLflow. For the merge notebook and the job, the Databricks AI environment has everything they need, so they
install nothing. The live notebooks install vLLM 0.35.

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

## Serve the adapter live

[`notebook/serve_live.ipynb`](notebook/serve_live.ipynb) serves the base model with the adapter applied by vLLM at
request time, unmerged. One endpoint serves both: requests whose `model` is the adapter's name get the adapter, the
others get the base model. The expert update is not rounded to MXFP4, and another adapter needs only a new
registration. Live LoRA costs throughput, though.

It needs vLLM 0.35 or later. Earlier versions size the LoRA buffers of every module, the 128 experts of each layer
included, by the adapter's largest rank. vLLM 0.35 sizes the experts' buffers by their own rank
(`--max-expert-lora-rank`), and applies PEFT's `rank_pattern` and `alpha_pattern` itself. An adapter with rank-128
attention and rank-8 experts then needs 1.2 GiB of buffers instead of 16 GiB, and fits one H100 next to the 61 GiB
base. The package reads the installed vLLM's version. With 0.35 or later it serves the adapter as trained and sets
the experts' rank. With an older vLLM it serves a copy with each target's scale folded in, as before.

```python
inputs = gpt_oss_merge.load("openai/gpt-oss-120b", "/Volumes/main/models/adapter")
live = inputs.live(adapter_name="adapter", max_num_seqs=64, kv_cache_bytes=int(6.5 * 2**30))
live.verify()  # vLLM on this GPU with the endpoint's settings: every route, then one full batch
live.register("main.models.gpt_oss_120b_live").deploy("gpt-oss-120b-live")
```

Run the notebook on serverless GPU compute with one H100 and the standard environment, `Standard v6`. The AI
environment ships vLLM 0.24, so the notebook's first cell installs vLLM 0.35 instead. Its settings:

- `1 Base model`, `2 LoRA adapter`: as for the merge notebook. The adapter is PEFT's output.
- `3 Adapter name`: the `model` that requests name to get the adapter.
- `4 Max requests at once`: vLLM's `--max-num-seqs`, 64 by default. Requests beyond it wait in vLLM's queue.
- `5 KV cache GiB`: vLLM's `--kv-cache-memory-bytes`, 6.5 GiB by default (about 94,000 tokens), which fits one H100
  next to the base and an adapter like the one above. `auto` takes the package's estimate, 2 GiB when the GPU is
  nearly full.
- `6 Endpoint GPU`: `auto` picks the smallest single GPU that holds the base and the LoRA buffers.
- `7 Register as UC model`, `8 Deploy to endpoint`: as for the merge notebook. Leave them empty to stop earlier.

Before registering, the notebook starts vLLM on its own GPU with the endpoint's settings. It checks every route, then
sends one full batch: `4 Max requests at once` requests of 1,024 + 256 tokens at once. A KV cache or batch the GPU
cannot hold fails there, not on the endpoint.

**Without this repository.** [`notebook/serve_live_self_contained.ipynb`](notebook/serve_live_self_contained.ipynb) runs
the same steps from one file, every step's code in its own cell, and installs only vLLM 0.35 and MLflow. Its widgets are
the same, with two differences. `6 Endpoint GPU` has no `auto`: it defaults to `GPU_XLARGE`, and the notebook prints a
memory estimate for the GPU chosen. `5 KV cache GiB` set to `auto` lets vLLM size the cache from what is free of 95% of
the GPU: on one H100, for a rank-128 adapter of attention only, that was 7.1 GiB, about 103,000 tokens. The notebook
reads the adapter's ranks from the shapes of its factors. When the adapter adapts only attention, the command also has
`--lora-target-modules qkv_proj o_proj`, so vLLM keeps no LoRA buffers for the experts.

**What one H100 endpoint holds.** These numbers come from a `GPU_XLARGE` endpoint running the vLLM command of the
notebook's defaults, measured with [AIPerf](https://docs.nvidia.com/nim/benchmarking/llm/latest/index.html) from a
notebook in the same region. Each request had a different 1,091-token prompt and exactly 256 generated tokens, and was
streamed. The adapter had rank-128 attention and rank-8 experts, with random factors. Not one of 1,728 adapter requests
and 1,024 base-model requests failed or was rate limited.

| Requests in flight | Adapter: requests/s | tokens/s | latency p50 / p95 | first token p50 | Base model: tokens/s | latency p50 |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 0.5 | 129 | 1.9 / 2.0 s | 0.14 s | 203 | 1.3 s |
| 8 | 2.5 | 629 | 3.2 / 3.3 s | 0.49 s | 856 | 2.4 s |
| 32 | 5.4 | 1,373 | 5.9 / 6.1 s | 1.7 s | 1,762 | 4.6 s |
| 64 | 7.2 | 1,847 | 8.8 / 10.3 s | 2.3 s | 2,331 | 7.0 s |
| 128 | 7.2 | 1,850 | 17.6 / 18.9 s | 10.5 s | 2,345 | 13.9 s |

One endpoint replica holds about 7 adapter requests per second of this size, and the base model 9. Past 64 requests in
flight, `--max-num-seqs 64` keeps throughput there, and the extra requests wait for their first token. The same
measurements on the notebook's own H100, without the endpoint, gave the same throughput within about 2%. With no limit,
at 128 requests in flight, vLLM's throughput fell to 1,046 tokens/s and each token took 100 ms instead of 27 ms: the
batch outgrew the KV cache and the CUDA graphs, which are captured for batches of up to 64.

## Tests

```bash
pip install -e ".[test]"             # or use an environment that has PyTorch, MLflow and nbclient
python -m unittest discover -s tests  # CPU, tiny synthetic checkpoints, under two minutes
ruff check . && ruff format --check .
```

The tests run the notebooks on the CPU, the live ones against a stand-in vLLM server, and check the job's command
against the command line. The self-contained notebook runs from a folder outside the repository, and must not import
the package. They also check that
`reference_mxfp4.py` and `reference_matched.py` are byte-identical to the research merger they were copied from,
using the hashes in `gpt_oss_merge/provenance.json`.

On Databricks, the job and the notebook each merged the contract-clause adapter into GPT-OSS 120B on one H100, in
about 12 minutes. The merges were byte-identical in every file across four runs: the job and the notebook, on an AWS
and an Azure workspace, with the base from a volume or from Hugging Face. A merge the job saved was then checked in
place: every file's SHA-256 and twelve targets recomputed from the base and adapter. vLLM then served it with the
endpoint's settings. From this repository's layout, as a Git folder on AWS, `yaml/merge.yaml` and
`notebook/merge.ipynb` each merged the same model again, byte-identical in every file. The notebook then registered
the job's saved merge and served it on a new endpoint, which answered.

`notebook/serve_live.ipynb` ran on one H100 on AWS from this layout, with the base from Hugging Face and the adapter
above from a volume. With `4 Max requests at once` at 32 and the later settings empty, it installed vLLM 0.35, checked
every route and served a batch of 32, then stopped. With 64, it checked a batch of 64, registered the version and
served it on a new endpoint, where the base model and the adapter each answered, in 29 minutes in all.

`notebook/serve_live_self_contained.ipynb` ran the same way, imported as one file into a workspace folder outside any
repository. With the adapter above, 64 requests at once and a 6.5 GiB KV cache, it loaded in 67.4 GiB, checked a batch
of 64, registered a version and served it on a new endpoint. There the base model and the adapter each answered, also
through the OpenAI client and streamed, in 29 minutes in all. With an attention-only copy of that adapter, 32 requests
at once and `auto`, it loaded in 66.3 GiB, checked a batch of 32 and stopped, in 7 minutes.
