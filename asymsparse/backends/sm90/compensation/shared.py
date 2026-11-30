"""V3.3: shared current K/V representatives with mask-dependent multiplicity.

One K128 mean is shared by every Q group. Only the omitted count depends on the
Q128 mask; decode it in the consumer, never materialize quadratic moments/counts.
Inputs K/V and mask use the same clustered coordinate system. Exact output is
in original Q order; exact LSE is log2 and packed-Q order, as in CompactFA3.
"""
from contextlib import nullcontext

import torch
import triton as tr
import triton.language as tl


@tr.jit
def _means(K, V, KM, VM, N: tl.constexpr, H: tl.constexpr,
           G: tl.constexpr, PREFIX: tl.constexpr, H0):
    bucket, bh = tl.program_id(0), tl.program_id(1)
    t = bucket * 128 + tl.arange(0, 128)
    d = tl.arange(0, 128)
    head = H0 + bh
    offset = ((t[:, None].to(tl.int64) + PREFIX) * H + head) * 128 + d[None, :]
    k = tl.load(K + offset, t[:, None] < N - PREFIX, 0).to(tl.float32)
    v = tl.load(V + offset, t[:, None] < N - PREFIX, 0).to(tl.float32)
    size = tl.minimum(128, N - PREFIX - bucket * 128)
    dest = (bh.to(tl.int64) * G + bucket) * 128 + d
    tl.store(KM + dest, tl.sum(k, 0) / size)
    tl.store(VM + dest, tl.sum(v, 0) / size)


@tr.jit
def _apply(Q, O, LSE, ORDER, MASK, KM, VM,
           N: tl.constexpr, H: tl.constexpr, G: tl.constexpr,
           W: tl.constexpr, PREFIX: tl.constexpr, H0,
           BQ: tl.constexpr = 64, BC: tl.constexpr = 64):
    group = tl.program_id(0) // (128 // BQ)
    part = tl.program_id(0) % (128 // BQ)
    bh = tl.program_id(1)
    head = H0 + bh
    rows = group * 128 + part * BQ + tl.arange(0, BQ)
    d = tl.arange(0, 128)
    valid = rows < N - PREFIX
    original = tl.load(ORDER + head.to(tl.int64) * (N-PREFIX) + rows, valid, 0) + PREFIX
    off = (original[:, None].to(tl.int64) * H + head) * 128 + d[None, :]
    q = tl.load(Q + off, valid[:, None], 0)
    maximum = tl.full((BQ,), -1.e30, tl.float32)
    denominator = tl.zeros((BQ,), tl.float32)
    numerator = tl.zeros((BQ, 128), tl.float32)
    for begin in range(tl.cdiv(G, BC)):
        buckets = begin * BC + tl.arange(0, BC)
        base = (bh.to(tl.int64) * G + buckets) * 128
        k = tl.load(KM + base[:, None] + d[None, :], buckets[:, None] < G, 0)
        v = tl.load(VM + base[:, None] + d[None, :], buckets[:, None] < G, 0)
        # Four mask words per representative; last word's padding is ignored.
        words = buckets[:, None] * 4 + tl.arange(0, 4)[None, :]
        bits = tl.load(MASK + (head.to(tl.int64) * G + group) * W + words, words < W, 0).to(tl.uint32)
        left = tl.minimum(tl.maximum(N-PREFIX-words*32, 0), 32)
        valid_bits = tl.full((), 0xffffffff, tl.uint32) >> (32-tl.maximum(left, 1))
        bits = bits & tl.where(left > 0, valid_bits, 0)
        pop = tl.inline_asm_elementwise("popc.b32 $0, $1;", constraints="=r,r", args=[bits], dtype=tl.int32, is_pure=True, pack=1)
        count = tl.minimum(tl.maximum(N-PREFIX-buckets*128, 0),128)-tl.sum(pop,1)
        logits = tl.dot(q, tl.trans(k)).to(tl.float32)
        logits = tl.where(count[None, :] > 0, logits, -1.e30)
        next_max = tl.maximum(maximum, tl.max(logits,1)*(1.4426950408889634/11.313708498984761))
        correction = tl.exp2(maximum-next_max)
        p = tl.where(count[None,:]>0, tl.exp2(logits*(1.4426950408889634/11.313708498984761)-next_max[:,None]), 0.)
        weighted = p * count[None,:].to(tl.float32)
        numerator = numerator*correction[:,None]+tl.dot(weighted.to(v.dtype),v)
        denominator = denominator*correction+tl.sum(weighted,1)
        maximum = next_max
    exact_lse = tl.load(LSE+head.to(tl.int64)*N+rows+PREFIX,valid,0)
    exact = tl.load(O+off,valid[:,None],0).to(tl.float32)
    merged_max = tl.maximum(exact_lse,maximum)
    exact_scale, tail_scale = tl.exp2(exact_lse-merged_max),tl.exp2(maximum-merged_max)
    result = (exact*exact_scale[:,None]+numerator*tail_scale[:,None])/(exact_scale+denominator*tail_scale)[:,None]
    tl.store(O+off,result,valid[:,None])


def workspace_plan(n, heads, head_batch=None, q_chunk=None, workspace_mb=4096, prefix=512):
    """Linear all-head means; legacy batching/budget arguments are ignored."""
    if heads < 1:
        raise ValueError('Positive head count required')
    g = tr.cdiv(n-prefix,128)
    if g < 1:
        return 0,0,0
    return heads,g,heads*g*128*2*2


@torch.inference_mode()
def compensate(q,k,v,out,lse,state,head_batch=None,phase=None,
               moments_backend='tensor',q_chunk=None,workspace_mb=4096,
               kv_reordered=False, bq=64, bc=64, stages=2, means=None):
    if state.get('mask_k_layout','original') != 'clustered' or not kv_reordered:
        raise ValueError('V3.3 shared compensation requires clustered mask and reordered K/V')
    n,h,d=q.shape
    prefix=state.get('prefix',512)
    if (d!=128 or q.dtype!=torch.bfloat16 or lse.shape!=(h,n)
            or any(x.shape!=q.shape or x.dtype!=q.dtype or x.device!=q.device for x in [k,v,out])
            or lse.device!=q.device or not q.is_cuda):
        raise ValueError('Expected BF16 NHD128 and packed log2 LSE[H,N]')
    if bq not in (32,64,128) or bc not in (32,64,128):
        raise ValueError('Invalid shared compensation tile')
    if state['q'].shape!=(h,n-prefix) or state['mask'].shape!=(h,tr.cdiv(n-prefix,128),tr.cdiv(n-prefix,32)):
        raise ValueError('Q permutation/mask shape does not match inputs')
    if not all(x.is_contiguous() for x in [q,k,v,out,lse,state['q'],state['mask']]):
        raise ValueError('Shared compensation requires contiguous inputs')
    phase=phase or (lambda name:nullcontext())
    batch,g,_=workspace_plan(n,h,head_batch,q_chunk,workspace_mb,prefix)
    if g==0:
        return out
    w=tr.cdiv(n-prefix,32)
    if means is None:
        km=torch.empty((batch,g,128),device=q.device,dtype=q.dtype)
        vm=torch.empty_like(km)
    else:
        km,vm=means
        if any(x.shape!=(h,g,128) or x.dtype!=q.dtype or x.device!=q.device
               or not x.is_contiguous() for x in (km,vm)):
            raise ValueError('Expected all-head contiguous BF16 K/V means[H,G,128]')
    for h0 in range(0,h,batch):
        active=min(batch,h-h0)
        if means is None:
            with phase('tail_moments'):
                _means[(g,active)](k,v,km,vm,n,h,g,prefix,h0,num_warps=4)
        with phase('tail_attention_merge'):
            _apply[(g*(128//bq),active)](q,out,lse,state['q'],state['mask'],km,vm,n,h,g,w,prefix,h0,BQ=bq,BC=bc,num_warps=4,num_stages=stages)
    return out
