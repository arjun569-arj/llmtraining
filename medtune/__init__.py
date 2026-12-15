"""MedTune Studio: fine-tune open LLMs on public medical data plus your own domain data."""
__version__ = "0.1.0"

import importlib.util as _ilu
import os as _os

# PyTorch on Windows ships without Triton, the GPU compiler behind torch.compile. Some models and library
# versions call torch.compile internally (or during generation), which then fails with
# "No module named 'triton'". Without Triton, turn torch.compile into a no-op so everything runs in normal
# (eager) mode: same results, it just skips the optional compile speed-up.
# This runs before torch is imported, because every entry point imports the medtune package first.
TRITON_AVAILABLE = _ilu.find_spec("triton") is not None
if not TRITON_AVAILABLE:
    _os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

# Newer transformers versions, when the optional `kernels` package is installed, download compiled layers
# (e.g. kernels-community/rotary) from the Hugging Face Hub at load time and again whenever the model switches
# between training and evaluation. That is outside code running on a server that handles clinical data, it
# needs internet mid-run, and it fails with "could not verify publisher trust status". Keep it off; the
# standard PyTorch layers give the same results. Set USE_HUB_KERNELS=1 before starting the app to opt back in.
_os.environ.setdefault("USE_HUB_KERNELS", "0")

# Long documents allocate GPU memory in many different block sizes; letting PyTorch grow segments instead of
# reserving fixed ones avoids "out of memory" errors caused by fragmentation rather than real shortage.
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def triton_help(exc: BaseException, trace: str = "") -> str | None:
    """A plain-language fix when an error comes from missing or broken Triton, else None."""
    text = f"{exc} {trace}"
    if "triton" not in text.lower():
        return None
    caller = ""
    for line in reversed(trace.splitlines()):        # the last library frame that asked for Triton
        line = line.strip()
        if not line.startswith('File "'):
            continue
        path = line.split('"')[1].replace("\\", "/")
        if "/triton/" in path or path.startswith("<frozen"):
            continue
        parts = path.split("site-packages/")
        caller = parts[-1] if len(parts) > 1 else path.split("/")[-1]
        break
    where = f" (requested by {caller})" if caller else ""
    if "DLL load failed" in text:
        return ("Triton is installed but cannot load" + where + ". Install the latest Microsoft Visual C++ "
                "Redistributable (https://aka.ms/vs/17/release/vc_redist.x64.exe), restart, and try again.")
    return ("This run needs Triton, the GPU compiler that PyTorch does not ship on Windows" + where + ". "
            "Close the app and run setup_windows.bat again: it installs the matching triton-windows package. "
            "Or pick a different base model, or turn off 4-bit in 2 · Train.")
