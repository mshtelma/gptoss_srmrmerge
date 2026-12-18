"""Merge PEFT LoRA adapters into native MXFP4 GPT-OSS checkpoints, and serve the result with vLLM.

    import gpt_oss_merge

    gpt_oss_merge.check()  # the GPUs, and a self-check of the merge arithmetic on them
    inputs = gpt_oss_merge.load("openai/gpt-oss-120b", "/Volumes/main/models/adapter")
    inputs.compare()  # optional: how much of this adapter's update each method keeps
    merged = inputs.merge("mr")  # mr, sr, bf16, fp8 or fp8-mr; audited
    merged.save("/Volumes/main/models/merged-mr")
    model = merged.register("main.models.gpt_oss_120b_mr")  # in a serverless GPU notebook
    model.deploy("gpt-oss-120b-mr")  # a Custom LLM Serving endpoint; bills until deleted

    gpt_oss_merge.load_merged("/Volumes/main/models/merged-mr")  # a saved merge, to register without merging again

    live = inputs.live(adapter_name="adapter", max_num_seqs=64)  # or serve the adapter live, unmerged
    live.verify()  # on this GPU: the endpoint's routes and one full batch
    live.register("main.models.gpt_oss_120b_live").deploy("gpt-oss-120b-live")

``python -m gpt_oss_merge --base ... --adapter ... --output ... --uc-model ... --endpoint ...`` runs the same steps.

- ``api``: the steps above. ``cli``: the command line.
- ``checkpoints``: find, download, index and copy Hugging Face checkpoints.
- ``adapter``: read a PEFT adapter and map its factors to the base tensors; write the copy vLLM serves live.
- ``merge``: the streamed merge (matched or stochastic rounding of the MXFP4 experts); ``export``: BF16 and FP8.
- ``compare``, ``audit``: the method comparison before a merge and the checks after it.
- ``serving``: the vLLM command, the serving bundle, memory estimates, and a local server.
- ``deploy``: register in Unity Catalog, and Custom LLM Serving endpoints.
- ``selfcheck``: quick numerical checks on the current device.
- ``isolated``: run a function in a child process, which frees its GPU memory when it exits.
- ``reference_mxfp4``, ``reference_matched``: the reference MXFP4 quantizer and matched-rounding search, kept
  byte-identical to the tested research code (see ``provenance.json``).
"""

from .api import METHODS, Inputs, Live, Merged, Registered, check, default_work_dir, load, load_merged

__all__ = ["METHODS", "Inputs", "Live", "Merged", "Registered", "check", "default_work_dir", "load", "load_merged"]
