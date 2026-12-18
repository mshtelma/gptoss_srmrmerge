# Merge a LoRA adapter into GPT-OSS and serve it

This folder is self-contained. It holds:

- the wheel `gpt_oss_merge-0.1.0-py3-none-any.whl`;
- [`merge.yaml`](merge.yaml), an AI Runtime job;
- [`merge.ipynb`](merge.ipynb), a notebook that runs the same steps with the same wheel.

The steps are:

1. On one H100, merge a PEFT LoRA adapter into GPT-OSS's native MXFP4 checkpoint and check the merge.
2. Save the merged model to a Unity Catalog volume.
3. Register it as a Unity Catalog model version that Custom LLM Serving can serve.
4. Create the endpoint.

The folder above has the full notebook, with local serving, live LoRA, the method comparison and the larger merges.

**As a job**, from this folder:

```bash
databricks air run --file merge.yaml -p <profile>
```

**As a notebook**, copy `merge.ipynb` and the wheel into one workspace folder. Run it on serverless GPU compute with
one H100 and the AI environment (`AI v6`); the notebook is set up for that. The notebook's widgets take the job's
arguments.

The arguments, as the job names them:

- **`--base`, `--adapter`**: each a `/Volumes` or local directory, a Hugging Face repo id such as
  `openai/gpt-oss-120b` (pin it with `--base-revision`), or an MLflow artifact URI. Volume inputs are copied to local
  disk first, and the others downloaded.
- **`--method`**: `mr` (the default) or `sr` keep the base's MXFP4 experts. For GPT-OSS 120B that is 61 GiB, which
  fits one endpoint GPU. `bf16`, `fp8` and `fp8-mr` write larger models (see the README in the folder above).
- **`--output`**: the volume directory for the merged model. It is a Hugging Face model directory with two extra
  files:
  - `merge.json`, which records the inputs, every target, the statistics and every file's SHA-256;
  - `.complete`, which is written last.

  A rerun copies only what is missing, and stops if the folder holds a different merge.
- **`--uc-model`**: registers the merged model as a new version of `catalog.schema.model`. The version runs vLLM on
  port 8080 from the job's or notebook's own Python environment, which MLflow packs into the version. That is why
  this step needs serverless compute.
- **`--endpoint`**: creates the Custom LLM Serving endpoint, or points an existing one at the new version, then waits
  until it answers and prints one answer. The endpoint runs on an H100 (`GPU_XLARGE`) on AWS, or an A100
  (`GPU_LARGE`) on Azure.

Leave out `--endpoint`, or both `--uc-model` and `--endpoint`, to stop after an earlier step.

**Permissions and previews.** The job runs as you, and needs:

- `READ VOLUME` on the inputs' volumes and `WRITE VOLUME` on the output's;
- `CREATE MODEL` on the model's schema;
- Custom LLM Serving, which is in Public Preview and must be enabled by a workspace admin on the Previews page.

**Time and cost.**

- The merge takes about 12 minutes.
- Registering takes longer, because MLflow uploads the weights twice: once as the logged model and once as the
  packed version.
- A first endpoint deployment can take an hour, and the job holds its H100 while it waits.
- The endpoint bills until you delete it: `databricks serving-endpoints delete <endpoint> -p <profile>`.

**Query the endpoint** with any OpenAI client, as the notebook's last cell does; `model` is the endpoint's name.

**The same steps in Python**, anywhere the wheel is installed:

```python
import gpt_oss_merge

gpt_oss_merge.check()
merged = gpt_oss_merge.load(base, adapter).merge("mr")
merged.save("/Volumes/<catalog>/<schema>/<volume>/<folder>")
merged.register("<catalog>.<schema>.<model>").deploy("<endpoint>")
```

