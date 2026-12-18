"""Run GPU work in a child process, so that the notebook's own Python process never holds GPU memory.

vLLM needs almost all of each GPU and refuses to start unless ``--gpu-memory-utilization`` of it is free. A process
that has used CUDA keeps part of a GPU until it exits: after a merge in the notebook's own process, even with
PyTorch's cache emptied, vLLM found 5 GiB of an RTX PRO 6000 in use and would not start. So the self-check, the
comparison, the merge and the audit each run in a fresh process that exits when it finishes, and the local server
starts on an empty GPU, as the endpoint's does.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


def call(function: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Return ``function(*args, **kwargs)`` run in a fresh Python process; what it prints appears here as it runs.

    The function must be importable, its arguments and result picklable. An exception it raises is raised here, with
    the child's traceback as a note.
    """
    with tempfile.TemporaryDirectory() as directory:
        task, outcome = Path(directory, "task.pickle"), Path(directory, "outcome.pickle")
        task.write_bytes(pickle.dumps((function, args, kwargs)))
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
        with subprocess.Popen(
            [sys.executable, "-u", "-m", __name__, str(task), str(outcome)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=env,
        ) as process:  # fmt: skip
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                process.wait()
            finally:
                if process.poll() is None:  # the cell was interrupted: stop the work
                    process.terminate()
                    process.wait()
        if not outcome.exists():
            raise RuntimeError(f"The process running {function.__name__} exited with code {process.returncode}")
        kind, value = pickle.loads(outcome.read_bytes())
    if kind == "result":
        return value
    error, trace = value
    error.add_note(f"In the process running {function.__name__}:\n{trace}")
    raise error


def gpu_info() -> list[tuple[str, int]]:
    """Return the name and memory in bytes of each visible GPU; run it with ``call``, which keeps CUDA out of here."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU found: attach serverless GPU compute with H100s and the AI v6 environment")
    properties = [torch.cuda.get_device_properties(index) for index in range(torch.cuda.device_count())]
    return [(gpu.name, gpu.total_memory) for gpu in properties]


def _run(task: Path, outcome: Path) -> None:
    function, args, kwargs = pickle.loads(task.read_bytes())
    try:
        result = ("result", function(*args, **kwargs))
    except BaseException as error:  # report every failure to the parent
        result = ("error", (error, traceback.format_exc()))
    try:
        data = pickle.dumps(result)
    except Exception:  # an exception or result that cannot be pickled
        if result[0] == "error":
            error, trace = result[1]  # keep the child's traceback of the error itself
        else:
            error, trace = TypeError("The result cannot be pickled"), traceback.format_exc()
        data = pickle.dumps(("error", (RuntimeError(f"{type(error).__name__}: {error}"), trace)))
    outcome.write_bytes(data)


if __name__ == "__main__":
    _run(Path(sys.argv[1]), Path(sys.argv[2]))
