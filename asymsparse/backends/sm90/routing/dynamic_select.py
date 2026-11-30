"""Exact finite-FP32 top-k masks with bounded per-CTA token vectors.

Rows may have distinct quotas. Ties use ascending K index. Inputs are [R,K]
or [R,2,K] (two Q64 partials, summed in FP32); strides are preserved. There
is no GPU->CPU synchronization. Allocate Workspace outside measured/captured
regions. The tiled path has 11 launches and scratch O(R*ceil(K/2048)*256).
This experimental backend is opt-in; production routing is not changed.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@triton.jit
def _keys(
    P,
    row,
    k,
    K: tl.constexpr,
    SR: tl.constexpr,
    SP: tl.constexpr,
    SK: tl.constexpr,
    PARTS: tl.constexpr,
):
    offset = row.to(tl.int64) * SR + k.to(tl.int64) * SK
    x = tl.load(P + offset, k < K, 0.0).to(tl.float32)
    if PARTS == 2:
        x += tl.load(P + offset + SP, k < K, 0.0).to(tl.float32)
    # Numeric ties include +0 == -0. Other finite FP32 values map bijectively.
    x = tl.where(x == 0.0, 0.0, x)
    raw = x.to(tl.uint32, bitcast=True)
    return raw ^ tl.where((raw & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)


@triton.jit
def _histogram(
    P,
    Prefix,
    Hist,
    K: tl.constexpr,
    C: tl.constexpr,
    SR: tl.constexpr,
    SP: tl.constexpr,
    SK: tl.constexpr,
    PARTS: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, chunk = tl.program_id(0), tl.program_id(1)
    k = chunk * BLOCK + tl.arange(0, BLOCK)
    key = _keys(P, row, k, K, SR, SP, SK, PARTS)
    active = k < K
    if SHIFT < 24:
        prefix = tl.load(Prefix + row)
        active &= (key >> (SHIFT + 8)) == (prefix >> (SHIFT + 8))
    digit = ((key >> SHIFT) & 255).to(tl.int32)
    # Mask padded/inactive elements explicitly; out-of-range bins are undefined.
    hist = tl.histogram(digit, 256, mask=active)
    bins = tl.arange(0, 256)
    tl.store(Hist + (row.to(tl.int64) * C + chunk) * 256 + bins, hist)


@triton.jit
def _choose(
    Hist,
    Quota,
    Prefix,
    Rank,
    K: tl.constexpr,
    C: tl.constexpr,
    SHIFT: tl.constexpr,
    QS: tl.constexpr,
):
    row = tl.program_id(0)
    bins = tl.arange(0, 256)
    counts = tl.full((256,), 0, tl.int32)
    # Bounded live state even for huge K; avoid [nextpow2(C),256] temporaries.
    for chunk in range(C):
        counts += tl.load(Hist + (row.to(tl.int64) * C + chunk) * 256 + bins)
    if SHIFT == 24:
        quota = tl.minimum(tl.maximum(tl.load(Quota + row * QS), 1), K)
        rank = K - quota + 1  # ascending rank of kth-largest
        prefix = tl.full((), 0, tl.uint32)
    else:
        rank = tl.load(Rank + row)
        prefix = tl.load(Prefix + row)
    cumulative = tl.cumsum(counts)
    chosen = tl.min(tl.where(cumulative >= rank, bins, 256), 0)
    rank -= tl.sum(tl.where(bins < chosen, counts, 0), 0)
    prefix |= chosen.to(tl.uint32) << SHIFT
    tl.store(Prefix + row, prefix)
    tl.store(Rank + row, rank)


@triton.jit
def _count(
    P,
    Prefix,
    Counts,
    K: tl.constexpr,
    C: tl.constexpr,
    SR: tl.constexpr,
    SP: tl.constexpr,
    SK: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, chunk = tl.program_id(0), tl.program_id(1)
    k = chunk * BLOCK + tl.arange(0, BLOCK)
    key = _keys(P, row, k, K, SR, SP, SK, PARTS)
    threshold = tl.load(Prefix + row)
    above = tl.sum(((k < K) & (key > threshold)).to(tl.int32), 0)
    ties = tl.sum(((k < K) & (key == threshold)).to(tl.int32), 0)
    offset = (row.to(tl.int64) * C + chunk) * 2
    tl.store(Counts + offset, above)
    tl.store(Counts + offset + 1, ties)


@triton.jit
def _prefix_counts(Counts, C: tl.constexpr):
    row = tl.program_id(0)
    total = tl.full((), 0, tl.int32)
    for c in range(C):
        total += tl.load(Counts + (row.to(tl.int64) * C + c) * 2)
    prefix = tl.full((), 0, tl.int32)
    for c in range(C):
        offset = (row.to(tl.int64) * C + c) * 2
        ties = tl.load(Counts + offset + 1)
        tl.store(Counts + offset, total)
        tl.store(Counts + offset + 1, prefix)
        prefix += ties


@triton.jit
def _pack(
    P,
    Quota,
    Prefix,
    Counts,
    Mask,
    K: tl.constexpr,
    C: tl.constexpr,
    SR: tl.constexpr,
    SP: tl.constexpr,
    SK: tl.constexpr,
    QS: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, chunk = tl.program_id(0), tl.program_id(1)
    offset = (row.to(tl.int64) * C + chunk) * 2
    above_count = tl.load(Counts + offset)
    preceding_ties = tl.load(Counts + offset + 1)
    quota = tl.minimum(tl.maximum(tl.load(Quota + row * QS), 0), K)
    k = chunk * BLOCK + tl.arange(0, BLOCK)
    key = _keys(P, row, k, K, SR, SP, SK, PARTS)
    threshold = tl.load(Prefix + row)
    tied = (k < K) & (key == threshold)
    tie_rank = preceding_ties + tl.cumsum(tied.to(tl.int32))
    keep = (k < K) & ((key > threshold) | (tied & (tie_rank <= quota - above_count)))
    keep &= quota > 0
    bits = tl.where(keep, tl.full((), 1, tl.uint32) << (k % 32), 0)
    packed = tl.sum(tl.reshape(bits, (BLOCK // 32, 32)), 1)
    word = chunk * (BLOCK // 32) + tl.arange(0, BLOCK // 32)
    tl.store(
        Mask + row.to(tl.int64) * tl.cdiv(K, 32) + word, packed, word < tl.cdiv(K, 32)
    )


@dataclass
class Workspace:
    """Reusable scratch/output; one workspace per concurrently executing call."""

    rows: int
    width: int
    prefix: torch.Tensor
    rank: torch.Tensor
    histogram: torch.Tensor
    counts: torch.Tensor
    mask: torch.Tensor

    @classmethod
    def allocate(cls, rows, width, device):
        if rows < 1 or width < 1:
            raise ValueError("rows and K width must be positive")
        chunks = triton.cdiv(width, 2048)

        def empty(shape, dtype=torch.int32):
            return torch.empty(shape, device=device, dtype=dtype)

        return cls(
            rows,
            width,
            empty((rows,), torch.uint32),
            empty((rows,)),
            empty((rows, chunks, 256)),
            empty((rows, chunks, 2)),
            empty((rows, triton.cdiv(width, 32)), torch.uint32),
        )


def select(scores, quotas, *, workspace=None, method="auto"):
    """Return packed uint32 exact-topk masks. Values and their sums must be finite.

    This precondition is not scanned on the host. Quotas are integer GPU values,
    clamped to [0,K]. Strided scores are allowed; output aliases workspace.mask.
    """
    if scores.ndim not in (2, 3) or (scores.ndim == 3 and scores.shape[1] != 2):
        raise ValueError("scores must have shape [rows,K] or [rows,2,K]")
    rows, width = scores.shape[0], scores.shape[-1]
    if rows < 1 or not 1 <= width < 2**31:
        raise ValueError("positive rows and 1 <= K < 2**31 required")
    if not scores.is_cuda or scores.dtype != torch.float32:
        raise ValueError("scores must be CUDA float32")
    if (
        quotas.shape != (rows,)
        or quotas.dtype not in (torch.int32, torch.int64)
        or quotas.device != scores.device
    ):
        raise ValueError("quotas must be an integer vector on the scores device")
    work = workspace or Workspace.allocate(rows, width, scores.device)
    if (work.rows, work.width) != (rows, width) or work.mask.device != scores.device:
        raise ValueError("workspace shape/device mismatch")
    chunks = triton.cdiv(width, 2048)
    parts = 2 if scores.ndim == 3 else 1
    strides = (
        scores.stride(0),
        scores.stride(1) if parts == 2 else 0,
        scores.stride(-1),
    )
    # H200 paired crossover evidence: small vectors stay single-CTA; for
    # moderately padded vectors enough rows also favor single. Very long K
    # or few rows use bounded chunks. Explicit override enables other GPUs.
    if method not in ("auto", "single", "tiled"):
        raise ValueError("method must be auto, single or tiled")
    if method == "single" or (
        method == "auto" and (width <= 65536 or (width <= 81920 and rows >= 512))
    ):
        block = max(32, triton.next_power_of_2(width))
        warps = 4 if block <= 4096 else (8 if block <= 16384 else 16)
        _single[(rows,)](
            scores,
            quotas,
            work.mask,
            width,
            *strides,
            quotas.stride(0),
            parts,
            block,
            num_warps=warps
        )
        return work.mask
    for shift in (24, 16, 8, 0):
        _histogram[(rows, chunks)](
            scores,
            work.prefix,
            work.histogram,
            width,
            chunks,
            *strides,
            parts,
            shift,
            2048,
            num_warps=4
        )
        _choose[(rows,)](
            work.histogram,
            quotas,
            work.prefix,
            work.rank,
            width,
            chunks,
            shift,
            quotas.stride(0),
            num_warps=4,
        )
    _count[(rows, chunks)](
        scores,
        work.prefix,
        work.counts,
        width,
        chunks,
        *strides,
        parts,
        2048,
        num_warps=4
    )
    _prefix_counts[(rows,)](work.counts, chunks, num_warps=4)
    _pack[(rows, chunks)](
        scores,
        quotas,
        work.prefix,
        work.counts,
        work.mask,
        width,
        chunks,
        *strides,
        quotas.stride(0),
        parts,
        2048,
        num_warps=4
    )
    return work.mask


@triton.jit
def _single(
    P,
    Quota,
    Mask,
    K: tl.constexpr,
    SR: tl.constexpr,
    SP: tl.constexpr,
    SK: tl.constexpr,
    QS: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    key = _keys(P, row, k, K, SR, SP, SK, PARTS)
    quota = tl.minimum(tl.maximum(tl.load(Quota + row * QS), 0), K)
    lo = tl.min(tl.where(k < K, key, 0xFFFFFFFF), 0)
    hi = tl.max(tl.where(k < K, key, 0), 0)
    while lo < hi:
        mid = lo + ((hi - lo + 1) >> 1)
        count = tl.sum(((k < K) & (key >= mid)).to(tl.int32), 0)
        enough = count >= tl.maximum(quota, 1)
        lo = tl.where(enough, mid, lo)
        hi = tl.where(enough, hi, mid - 1)
    above = (k < K) & (key > lo)
    tied = (k < K) & (key == lo)
    slots = quota - tl.sum(above.to(tl.int32), 0)
    keep = (above | (tied & (tl.cumsum(tied.to(tl.int32)) <= slots))) & (quota > 0)
    bits = tl.where(keep, tl.full((), 1, tl.uint32) << (k % 32), 0)
    packed = tl.sum(tl.reshape(bits, (BLOCK // 32, 32)), 1)
    word = tl.arange(0, BLOCK // 32)
    tl.store(
        Mask + row.to(tl.int64) * tl.cdiv(K, 32) + word, packed, word < tl.cdiv(K, 32)
    )
