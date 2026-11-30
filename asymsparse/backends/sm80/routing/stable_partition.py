"""Stable parallel version of ClusterAttention's BF16 histogram partition.

Retains upstream thresholds and fixed sampling. Chunk-prefix offsets replace
atomic scatter counters: ties take the earliest positions in the current order.
Integer histogram atomics remain safe (exact sums, no ordering dependency).
"""
import importlib

import torch
import triton as tr
import triton.language as tl


# Reuse unchanged integer histogram/scatter kernels.
from asymsparse.backends.sm90.routing.stable_partition import _counts, _prefix, _scatter


def partition(proj, perm, buf, offs, szs, lefts, max_size, target_size,
              sm_factor=32, block_m_max=512, num_warps_simple=2,
              num_warps_sliced=4, allow_sort=False):
    from asymsparse.backends._clustering import partition as upstream
    batch, n = perm.shape
    s = offs.numel()
    rows = batch * s
    slices = sm_factor * torch.cuda.get_device_properties(perm.device).multi_processor_count // rows
    if slices <= 2:
        return upstream.deterministic_debug_partition(
            proj, perm, buf, offs, szs, lefts, max_size, target_size,
            block_m_max=block_m_max, num_warps=num_warps_simple)
    hists = torch.zeros((2, rows, 256), device=perm.device, dtype=torch.int32)
    hi, before, threshold, budget = [torch.empty(rows, device=perm.device, dtype=torch.int32) for _ in range(4)]
    for low in (False, True):
        upstream._sliced_hist_kernel[(rows, slices)](
            proj, offs, szs, hi, hists[int(low)], n, s, target_size, slices,
            LO_PASS=low, BLOCK_M=block_m_max, num_warps=num_warps_sliced)
        upstream._sliced_select_kernel[(rows,)](
            hists[int(low)], szs, lefts, hi, before, threshold, budget,
            s, target_size, LO_PASS=low)
    chunks = tr.cdiv(max_size, block_m_max)
    counts = torch.empty((rows, 2, chunks), device=perm.device, dtype=torch.int32)
    _counts[(rows, chunks)](proj, offs, szs, threshold, counts, n, s,
                            target_size, chunks, block_m_max)
    _prefix[(rows,)](counts, chunks, tr.next_power_of_2(chunks))
    _scatter[(rows, chunks)](proj, perm, buf, offs, szs, lefts, threshold,
                             budget, counts, n, s, target_size, chunks, block_m_max)


def recursive_split(vectors, target_size=64, intermediate_size=None, sample=128,
                    verbose=False, attention_backend=None, allow_sort=False):
    from asymsparse.backends._clustering import plan_splits_device
    from asymsparse.backends._clustering.ops import find_split_direction, project
    batch, n, _ = vectors.shape
    perm = torch.arange(n, device=vectors.device, dtype=torch.int32).repeat(batch, 1)
    buf = torch.empty_like(perm)
    proj = torch.empty((batch, n), device=vectors.device, dtype=torch.bfloat16)
    for maximum, offsets, sizes, left in plan_splits_device(n, target_size, vectors.device, intermediate_size):
        axis = find_split_direction(vectors, perm, offsets, sizes, maximum, sample, target_size)
        project(vectors, perm, proj, offsets, sizes, axis, maximum, target_size)
        partition(proj, perm, buf, offsets, sizes, left, maximum, target_size)
        perm, buf = buf, perm
    return None, perm, None
