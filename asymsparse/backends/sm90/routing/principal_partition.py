"""Deterministic capacity-128 local principal-direction partition for SM90 v5.

Each node uses 128 uniform samples and four fixed-seed power iterations.
BF16 projections feed the stable partition primitive; no random generator.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _direction(X, Perm, Offs, Sizes, W, N: tl.constexpr, S: tl.constexpr,
               D: tl.constexpr, ROUNDS: tl.constexpr, B: tl.constexpr = 128):
    node = tl.program_id(0)
    head = node // S
    slot = node % S
    n = tl.load(Sizes + slot)
    if n <= 128:
        return
    off = tl.load(Offs + slot)
    i = tl.arange(0, B)
    j = tl.arange(0, D)
    # Uniform node-local samples, deterministic and independent of activations.
    pos = i * (n - 1) // (B - 1)
    ids = tl.load(Perm + head*N + off + pos)
    x = tl.load(X + (head*N + ids[:, None])*D + j[None, :]).to(tl.float32)
    x = x - tl.sum(x, axis=0)[None, :] / B
    cov = tl.dot(tl.trans(x), x, input_precision='tf32x3')
    w = tl.sin(j.to(tl.float32) + 1.)
    for _ in range(ROUNDS):
        w = tl.sum(cov * w[None, :], axis=1)
        w = w * tl.rsqrt(tl.maximum(tl.sum(w*w, axis=0), 1.e-30))
    tl.store(W + node*D + j, w)


@tr.jit
def _project(X, Perm, Proj, Offs, Sizes, W, N: tl.constexpr,
             S: tl.constexpr, D: tl.constexpr, B: tl.constexpr = 128):
    node, tile = tl.program_id(0), tl.program_id(1)
    head, slot = node // S, node % S
    n, off = tl.load(Sizes + slot), tl.load(Offs + slot)
    if n <= 128:
        return
    i = tile*B + tl.arange(0, B)
    j = tl.arange(0, D)
    ids = tl.load(Perm + head*N + off+i, i<n, 0)
    x = tl.load(X + (head*N + ids[:, None])*D + j[None, :], i[:, None]<n, 0).to(tl.float32)
    w = tl.load(W + node*D + j)
    projection = tl.sum(x*w[None, :], axis=1)
    tl.store(Proj + head*N + off+i, projection, i<n)


def principal_split(x, rounds=4):
    from asymsparse.backends._clustering import plan_splits_device
    from asymsparse.backends.sm90.routing.stable_partition import partition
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

