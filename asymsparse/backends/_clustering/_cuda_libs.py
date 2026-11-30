"""Dynamic CUDA shared library loader for cuBLAS and cuSOLVER across CUDA 12/13."""
from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from pathlib import Path
import torch

_CANDIDATES = {
    "cublas": (
        ("nvidia/cu13/lib", "libcublas.so.13"),
        ("nvidia/cublas/lib", "libcublas.so.12"),
        ("nvidia/cublas/lib", "libcublas.so.13"),
        ("nvidia/cublas/lib", "libcublas.so"),
    ),
    "cusolver": (
        ("nvidia/cu13/lib", "libcusolver.so.12"),
        ("nvidia/cusolver/lib", "libcusolver.so.11"),
        ("nvidia/cusolver/lib", "libcusolver.so.12"),
        ("nvidia/cusolver/lib", "libcusolver.so"),
    ),
}

_FALLBACK_NAMES = {
    "cublas": ("libcublas.so.13", "libcublas.so.12", "libcublas.so"),
    "cusolver": ("libcusolver.so.12", "libcusolver.so.11", "libcusolver.so"),
}


@lru_cache(None)
def load_cuda_library(kind: str) -> ctypes.CDLL:
    if kind not in _CANDIDATES:
        raise ValueError(f"Unsupported CUDA library kind: {kind}")
    site_packages = Path(torch.__file__).resolve().parents[1]
    for subdir, soname in _CANDIDATES[kind]:
        path = site_packages / subdir / soname
        if path.exists():
            return ctypes.cdll.LoadLibrary(str(path))
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        for soname in _FALLBACK_NAMES[kind]:
            path = Path(cuda_home) / "lib64" / soname
            if path.exists():
                return ctypes.cdll.LoadLibrary(str(path))
    last_error = None
    for soname in _FALLBACK_NAMES[kind]:
        try:
            return ctypes.cdll.LoadLibrary(soname)
        except OSError as exc:
            last_error = exc
    raise OSError(f"Unable to load {kind} shared library") from last_error
