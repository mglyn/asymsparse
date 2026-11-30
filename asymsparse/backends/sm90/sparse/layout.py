"""Fused Q permutation/NHD-HND conversion, with 64-bit element offsets."""
import triton
import triton.language as tl

@triton.jit
def q_layout(X, Y, ORDER, N: tl.constexpr, H: tl.constexpr, INVERSE: tl.constexpr, PREFIX: tl.constexpr = 512):
    t = tl.program_id(0) * 32 + tl.arange(0, 32)
    h = tl.program_id(1)
    d = tl.arange(0, 128)
    original = tl.where(
        t < PREFIX, t,
        tl.load(ORDER + h * (N - PREFIX) + t - PREFIX, (t >= PREFIX) & (t < N), 0) + PREFIX,
    )
    nhd = original[:, None].to(tl.int64) * H * 128 + h * 128 + d[None, :]
    hnd = (h.to(tl.int64) * N + t[:, None].to(tl.int64)) * 128 + d[None, :]
    src = hnd if INVERSE else nhd
    dst = nhd if INVERSE else hnd
    x = tl.load(X + src, t[:, None] < N, 0)
    tl.store(Y + dst, x, t[:, None] < N)
