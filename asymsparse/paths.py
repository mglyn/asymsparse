"""Package paths, writable JIT cache root, and CUDA toolchain discovery."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent


def cache_root() -> Path:
    """Return a writable cache directory for JIT-compiled CUDA extensions."""
    env = os.environ.get("ASYMSPARSE_CACHE_DIR")
    if env:
        root = Path(env).expanduser()
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        root = (Path(xdg).expanduser() if xdg else Path.home() / ".cache") / "asymsparse"
    root.mkdir(parents=True, exist_ok=True)
    return root


def find_nvcc() -> str:
    """Locate nvcc via CUDA_HOME, PATH, or standard /usr/local/cuda."""
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        candidate = Path(cuda_home) / "bin" / "nvcc"
        if candidate.exists():
            return str(candidate)
    which = shutil.which("nvcc")
    if which:
        return which
    default = Path("/usr/local/cuda/bin/nvcc")
    if default.exists():
        return str(default)
    raise FileNotFoundError(
        "Could not locate nvcc. Set CUDA_HOME or add nvcc to PATH."
    )
