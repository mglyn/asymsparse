"""Stable parallel version of ClusterAttention's BF16 histogram partition.

Retains upstream thresholds and fixed sampling. Chunk-prefix offsets replace
atomic scatter counters: ties take the earliest positions in the current order.
Integer histogram atomics remain safe (exact sums, no ordering dependency).
"""
import importlib

import torch
import triton as tr
import triton.language as tl


@tr.jit
def _key(x):
    bits = x.to(tl.uint16, bitcast=True)
    return tl.where(bits >> 15 != 0, bits ^ 0xFFFF, bits ^ 0x8000).to(tl.int32)


@tr.jit
def _counts(P, Offs, Sizes, Threshold, Counts, N: tl.constexpr,
            S: tl.constexpr, T: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
    row, chunk = tl.program_id(0), tl.program_id(1)
    segment = row % S
    size = tl.load(Sizes + segment)
    x = chunk * B + tl.arange(0, B)
    valid = (x < size) & (size > T)
    start = row // S * N + tl.load(Offs + segment)
    keys = _key(tl.load(P + start + x, valid, 0))
    threshold = tl.load(Threshold + row, size > T, 0)
    lt = tl.sum((valid & (keys < threshold)).to(tl.int32), 0)
    eq = tl.sum((valid & (keys == threshold)).to(tl.int32), 0)
    tl.store(Counts + row * 2 * C + chunk, lt)
    tl.store(Counts + row * 2 * C + C + chunk, eq)


@tr.jit
def _prefix(Counts, C: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    x = tl.arange(0, B)
    for channel in tl.static_range(2):
        ptr = Counts + row * 2 * C + channel * C + x
        val = tl.load(ptr, x < C, 0)
        tl.store(ptr, tl.cumsum(val, 0) - val, x < C)


@tr.jit
def _scatter(P, Perm, Out, Offs, Sizes, Lefts, Threshold, Budget, Counts,
             N: tl.constexpr, S: tl.constexpr, T: tl.constexpr,
             C: tl.constexpr, B: tl.constexpr):
    row, chunk = tl.program_id(0), tl.program_id(1)
    segment = row % S
    size = tl.load(Sizes + segment)
    x = chunk * B + tl.arange(0, B)
    valid = x < size
    start = row // S * N + tl.load(Offs + segment)
    p = tl.load(Perm + start + x, valid, 0)
    if size <= T:
        tl.store(Out + start + x, p, valid)
    else:
        keys = _key(tl.load(P + start + x, valid, 0))
        threshold = tl.load(Threshold + row)
        budget = tl.load(Budget + row)
        lt_prefix = tl.load(Counts + row * 2 * C + chunk)
        eq_prefix = tl.load(Counts + row * 2 * C + C + chunk)
        eq = valid & (keys == threshold)
        eq_rank = tl.cumsum(eq.to(tl.int32), 0) - 1
        left = valid & ((keys < threshold) | (eq & (eq_prefix + eq_rank < budget)))
        right = valid & ~left
        # All previous chunks are full whenever this chunk has valid elements.
        left_start = lt_prefix + tl.minimum(eq_prefix, budget)
        right_start = chunk * B - left_start
        lp = left_start + tl.cumsum(left.to(tl.int32), 0) - 1
        rp = tl.load(Lefts + segment) + right_start + tl.cumsum(right.to(tl.int32), 0) - 1
        tl.store(Out + start + lp, p, left)
        tl.store(Out + start + rp, p, right)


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
