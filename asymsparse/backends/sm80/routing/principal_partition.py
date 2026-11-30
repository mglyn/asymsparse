"""Deterministic capacity-128 local principal-direction partition for SM80 v5.

Each node uses 128 uniform samples and four fixed-seed power iterations.
BF16 projections feed the stable partition primitive; no random generator.
"""
import torch
import triton as tr
import triton.language as tl


# Reuse unchanged arithmetic kernels; bind only the SM80 splitter below.
from asymsparse.backends.sm90.routing.principal_partition import _direction, _project


def principal_split(x, rounds=4):
    from asymsparse.backends._clustering import plan_splits_device
    from .stable_partition import partition
    h, n, d = x.shape
    if not x.is_cuda or not x.is_contiguous() or d not in (16, 32, 64) or n < 1 or h < 1:
        raise ValueError("Expected contiguous CUDA features [H,N,D], D16/32/64")
    perm = torch.arange(n, device=x.device, dtype=torch.int32).repeat(h, 1)
    buf = torch.empty_like(perm)
    proj = torch.empty(h, n, device=x.device, dtype=torch.bfloat16)
    for maximum, offsets, sizes, left in plan_splits_device(n, 128, x.device):
        nodes = len(offsets)
        w = torch.empty(h*nodes, d, device=x.device)
        _direction[(h*nodes,)](x, perm, offsets, sizes, w, n, nodes, d, rounds)
        _project[(h*nodes, tr.cdiv(maximum,128))](x, perm, proj, offsets, sizes, w, n, nodes, d)
        partition(proj, perm, buf, offsets, sizes, left, maximum, 128)
        perm, buf = buf, perm
    return perm
