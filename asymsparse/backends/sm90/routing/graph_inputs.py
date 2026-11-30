"""Vectorized NHD views to contiguous HND graph inputs; no temporary tensors."""
import triton as tr
import triton.language as tl


@tr.jit
def _copy_qk(Q, K, STATIC_Q, STATIC_K, M: tl.constexpr, H: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    head = tl.program_id(1).to(tl.int64)
    dims = tl.arange(0, 128)
    source = (rows[:, None].to(tl.int64) * H + head) * 128 + dims[None, :]
    target = (head * M + rows[:, None].to(tl.int64)) * 128 + dims[None, :]
    valid = rows[:, None] < M
    tl.store(STATIC_Q + target, tl.load(Q + source, valid, 0), valid)
    tl.store(STATIC_K + target, tl.load(K + source, valid, 0), valid)


def copy_inputs(q, k, static_q, static_k):
    """Specialize NHD128 views; other valid HND strides use PyTorch copy_."""
    heads, tokens, _ = q.shape
    if q.stride() == k.stride() == (128, heads * 128, 1):
        _copy_qk[(tr.cdiv(tokens, 32), heads)](
            q, k, static_q, static_k, tokens, heads, num_warps=4)
    else:
        static_q.copy_(q)
        static_k.copy_(k)
