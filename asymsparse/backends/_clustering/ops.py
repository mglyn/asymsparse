# Adapted from ClusterAttention (MIT License)
# Copyright (c) 2026 Kasper Nordenram and Amelie Dittmann
# See THIRD_PARTY_NOTICES.md for the full license text.

from functools import lru_cache
import torch

from .center import center
from .normalize import normalize
from .find_best_axis import find_best_axis as find_split_direction
from .collect_axis import collect_axis as project
from .partition import partition, deterministic_debug_partition, _sliced_hist_kernel, _sliced_select_kernel


@lru_cache(None)
def _contraction():
    from .contraction import Contraction
    return Contraction()


def matmul(a, b, transA=False, transB=False):
    return _contraction()(a, b, transA=transA, transB=transB)


def _second_moment(x):
    x = x.flatten(1, 2) if x.dim() == 4 else x
    return matmul(x, x, transA=True) / x.shape[1]


def cov(a, b):
    return matmul(a, b, transA=True) / a.shape[1]


def _eigh_clamp(m, ridge_epsilon=0, eigenvalue_floor=0):
    from .batched_eigh import BatchedEigh
    assert m.dtype == torch.float32
    eigvals, eigvecs = BatchedEigh.eigh(m)
    mean_eigval = eigvals.mean(dim=-1, keepdim=True)
    eigvals = (1 - ridge_epsilon) * eigvals + ridge_epsilon * mean_eigval
    return eigvals.clamp(min=mean_eigval * eigenvalue_floor), eigvecs
