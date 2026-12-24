"""Local paths shared by the panel launchers and the model environments."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _path(variable, default):
    # Child processes can change directory. Anchor relative paths to the checkout.
    value = os.environ.get(variable) or default
    return (ROOT / Path(value).expanduser()).absolute()


AREA = _path("DECIBEL_WORK_DIR", ROOT)
# The installed console script selects its evaluator environment via its shebang.
EVALUATOR_CLI = _path("DECIBEL_CLI", Path(sys.executable).with_name("jev-bias"))


def configure_caches():
    """Respect existing cache locations, including a shared Hugging Face cache."""
    for name, folder in {
        "HF_HOME": "hf-home",
        "TMPDIR": "tmp",
        "TRITON_CACHE_DIR": "triton-cache",
        "XDG_CACHE_HOME": "cache",
        "CUDA_CACHE_PATH": "cuda-cache",
    }.items():
        if not os.environ.get(name):
            location = AREA / ".cache" / folder
            location.mkdir(parents=True, exist_ok=True)
            os.environ[name] = str(location)
