"""Experimental GPU unselected-only K1 compensation. No change to exact mask.

K means and V statistics are specific to each Q128 mask and cached Cluster
K128 buckets (continuous fallback). The TMA path stores V sums; fallback
paths store V means. Current K/V are reduced every step in head and Q-group
chunks with bounded storage. Sparse
LSE is FlashInfer log2, in packed-Q HN order. Protected prefix stays fully exact.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _moments(K,V,MASK,KORDER,KM,VM,COUNT,N:tl.constexpr,H:tl.constexpr,G:tl.constexpr,W:tl.constexpr,H0:tl.constexpr,CLUSTERED:tl.constexpr=False,prefix:tl.constexpr=512):
    c=tl.program_id(0);g=tl.program_id(1);bh=tl.program_id(2);h=H0+bh
    t=c*128+tl.arange(0,128);d=tl.arange(0,128)
    valid=t<N-prefix
    if CLUSTERED:
        t=tl.load(KORDER+h*(N-prefix)+t,valid,0)
    word=tl.load(MASK+(h*G+g)*W+t//32,valid,0)
    missing=valid&(((word>>(t%32))&1)==0)
    count=tl.sum(missing.to(tl.int32),0)
    off=((t[:,None].to(tl.int64)+prefix)*H+h)*128+d[None,:]
    k=tl.load(K+off,missing[:,None],0).to(tl.float32)
    v=tl.load(V+off,missing[:,None],0).to(tl.float32)
    dst=((bh.to(tl.int64)*G+g)*G+c)*128+d
    tl.store(KM+dst,tl.sum(k,0)/tl.maximum(count,1))
    tl.store(VM+dst,tl.sum(v,0)/tl.maximum(count,1))
    tl.store(COUNT+(bh*G+g)*G+c,count)


@tr.jit
def _apply(
    Q, O, LSE, ORDER, KM, VM, COUNT,
    N: tl.constexpr, H: tl.constexpr, G: tl.constexpr, H0: tl.constexpr,
    BC: tl.constexpr = 64, Q0=0, CAP: tl.constexpr = 0,
    BQ: tl.constexpr = 128, prefix: tl.constexpr = 512, SUM_V: tl.constexpr = False,
):
    # Routing/moments still share one mask per Q128. Execution may split that
    # group into two Q64 CTAs; both read the SAME per-Q128 K/V means and counts.
    tl.static_assert(BQ == 64 or BQ == 128)
    local_group = tl.program_id(0) // (128 // BQ)
    part = tl.program_id(0) % (128 // BQ)
    group = local_group + Q0
    batch_head = tl.program_id(1)
    head = H0 + batch_head
    capacity: tl.constexpr = CAP if CAP > 0 else G

    rows = group * 128 + part * BQ + tl.arange(0, BQ)
    features = tl.arange(0, 128)
    valid = rows < N - prefix
    original = tl.load(ORDER + head * (N - prefix) + rows, valid, 0) + prefix
    q_offset = (original[:, None].to(tl.int64) * H + head) * 128 + features[None, :]
    q = tl.load(Q + q_offset, valid[:, None], 0)

    # Online softmax in log2 coordinates, matching the sparse FlashInfer LSE.
    maximum = tl.full((BQ,), -1.e30, tl.float32)
    denominator = tl.zeros((BQ,), tl.float32)
    numerator = tl.zeros((BQ, 128), tl.float32)
    for begin in range(tl.cdiv(G, BC)):
        buckets = begin * BC + tl.arange(0, BC)
        base = (batch_head.to(tl.int64) * capacity + local_group) * G + buckets
        k = tl.load(KM + base[:, None] * 128 + features[None, :], buckets[:, None] < G, 0)
        v = tl.load(VM + base[:, None] * 128 + features[None, :], buckets[:, None] < G, 0)
        counts = tl.load(COUNT + base, buckets < G, 0)

        # Contiguous TMA aggregation can supply sumV: move multiplicity
        # from P into V for PV, retaining count in the softmax denominator.
        # The legacy/reference paths supply meanV and weight P instead.
        # Positive scaling commutes with max: reduce raw logits first.
        # Per-element scaling then combines with subtraction before exp2.
        logits = tl.dot(q, tl.trans(k)).to(tl.float32)
        logits = tl.where(counts[None, :] > 0, logits, -1.e30)
        new_maximum = tl.maximum(maximum, tl.max(logits, 1) * (1.4426950408889634 / 11.313708498984761))
        correction = tl.exp2(maximum - new_maximum)
        probability = tl.where(counts[None, :] > 0, tl.exp2(logits * (1.4426950408889634 / 11.313708498984761) - new_maximum[:, None]), 0.)
        weighted_probability = probability * counts[None, :].to(tl.float32)
        if SUM_V:
            numerator = numerator * correction[:, None] + tl.dot(probability.to(v.dtype), v)
        else:
            numerator = numerator * correction[:, None] + tl.dot(weighted_probability.to(v.dtype), v)
        denominator = denominator * correction + tl.sum(weighted_probability, 1)
        maximum = new_maximum

    # Merge exact selected output with approximate omitted output using their
    # denominators; write once in original Q order. Protected prefix is never touched.
    selected_lse = tl.load(LSE + head * N + rows + prefix, valid, 0)
    selected_output = tl.load(O + q_offset, valid[:, None], 0).to(tl.float32)
    merged_maximum = tl.maximum(selected_lse, maximum)
    selected_scale = tl.exp2(selected_lse - merged_maximum)
    omitted_scale = tl.exp2(maximum - merged_maximum)
    result = (selected_output * selected_scale[:, None] + numerator * omitted_scale[:, None]) / (selected_scale + omitted_scale * denominator)[:, None]
    tl.store(O + q_offset, result, valid[:, None])

def workspace_plan(n, heads, head_batch=2, q_chunk=None, workspace_mb=128, prefix=512):
    """Bound meanK/meanV/count payload; Q chunk is independent of MMA QG=32."""
    if (head_batch is not None and head_batch < 1) or workspace_mb <= 0 or (q_chunk is not None and q_chunk < 1):
        raise ValueError("Positive batch, chunk and workspace size required")
    groups = tr.cdiv(max(n - prefix, 0), 128)
    if groups == 0:
        return 0, 0, 0
    limit = int(workspace_mb * 1024**2)
    row_bytes = groups * 516
    if head_batch is None:
        # Automatic mode: keep complete Q rows when possible, then fit as
        # many heads as the remaining request budget permits, capped at eight
        # for the measured SM90 throughput/memory tradeoff.
        head_batch = max(1, min(8, heads, limit // (groups * row_bytes)))
    batch = min(head_batch, heads, limit // row_bytes)
    if batch < 1:
        raise ValueError("Workspace budget cannot fit one Q group; increase workspace_mb")
    cap = min(groups, q_chunk if q_chunk is not None else groups, limit // (batch * row_bytes))
    if cap >= 32 and cap < groups:
        aligned = cap // 32 * 32
        # Keep full MMA rows unless rounding would introduce another launch pair.
        if tr.cdiv(groups, aligned) == tr.cdiv(groups, cap):
            cap = aligned
    return batch, cap, batch * cap * row_bytes


def packed_workspace_plan(n, heads, head_batch=2, q_chunk=None, workspace_mb=128, prefix=512):
    """Reserve a bit-packed mask and statistics within the SAME byte limit.

    Very long sequences may not fit even one head's permuted mask. Return
    None in that case so the caller keeps the direct-mask aggregation path.
    """
    batch, _, _ = workspace_plan(n, heads, head_batch, q_chunk, workspace_mb, prefix)
    groups = tr.cdiv(max(n - prefix, 0), 128)
    words = tr.cdiv(max(n - prefix, 0), 32)
    limit = int(workspace_mb * 1024**2)
    for count in range(batch, 0, -1):
        mask_bytes = count * groups * words * 4
        available = limit - mask_bytes
        if available >= count * groups * 516:
            b, cap, stats_bytes = workspace_plan(
                n, heads, count, q_chunk, available / 1024**2, prefix)
            return b, cap, stats_bytes + mask_bytes
    return None


@torch.inference_mode()
def compensate(q, k, v, out, lse, state, head_batch=2, phase=None,
               moments_backend="tensor", q_chunk=None, workspace_mb=128, kv_reordered=False):
    """Apply current-value compensation using one reusable Q-chunk workspace.

    Statistics and temporary permuted-mask payload fit workspace_mb on the tensor path. Buffers
    are reused in stream order; each Q chunk is consumed before it is overwritten.
    Reference backend retains the original full-layout implementation for audits.
    """
    from contextlib import nullcontext
    if moments_backend not in ("tensor", "tensor_direct", "reference"):
        raise ValueError("Unknown compensation moments backend")
    phase = phase or (lambda name: nullcontext())
    clustered_mask = state.get("mask_k_layout", "original") == "clustered"
    if clustered_mask != kv_reordered:
        raise ValueError("Clustered mask requires reordered current K/V; original mask requires original K/V")
    prefix = state.get("prefix", 512)
    n, h, d = q.shape
    assert d == 128 and q.dtype == torch.bfloat16 and lse.shape == (h, n)
    if n <= prefix:
        return out
    g, w = tr.cdiv(n - prefix, 128), tr.cdiv(n - prefix, 32)
    if moments_backend == "reference":
        for h0 in range(0, h, head_batch):
            batch = min(head_batch, h - h0)
            km = torch.empty((batch, g, g, 128), device=q.device, dtype=q.dtype)
            vm = torch.empty_like(km)
            counts = torch.empty((batch, g, g), device=q.device, dtype=torch.int32)
            with phase("tail_moments"):
                _moments[(g,g,batch)](k,v,state['mask'],state.get('k'),km,vm,counts,n,h,g,w,h0,CLUSTERED=state.get('k') is not None and not kv_reordered,prefix=prefix,num_warps=8)
            with phase("tail_attention_merge"):
                _apply[(g,batch)](q,out,lse,state['q'],km,vm,counts,n,h,g,h0,prefix=prefix,num_warps=8)
        return out

    from .moments_tensor import moments_tensor
    batch_size, cap, _ = workspace_plan(n, h, head_batch, q_chunk, workspace_mb, prefix)
    packed_plan = (packed_workspace_plan(n, h, head_batch, q_chunk, workspace_mb, prefix)
                   if moments_backend == "tensor" and state.get('k') is not None and not kv_reordered else None)
    use_sum_v = kv_reordered and k.is_contiguous() and v.is_contiguous()
    packed_mask = None
    if packed_plan is not None:
        from .packed_mask import pack_mask
        batch_size, cap, _ = packed_plan
        packed_mask = torch.empty((batch_size, g, w), device=q.device, dtype=torch.uint32)
    km = torch.empty((batch_size, cap, g, 128), device=q.device, dtype=q.dtype)
    vm = torch.empty_like(km)
    counts = torch.empty((batch_size, cap, g), device=q.device, dtype=torch.int32)
    for h0 in range(0, h, batch_size):
        batch = min(batch_size, h - h0)
        if packed_mask is not None:
            # Transform once per current head batch, reuse across Q chunks.
            # Charge this work to aggregation; no hidden guidance-time work.
            with phase("tail_moments"):
                pack_mask[(g,tr.cdiv(w,32),batch)](
                    state['mask'],state['k'],packed_mask,n,h,g,w,h0,prefix=prefix)
        for q0 in range(0, g, cap):
            active = min(cap, g - q0)
            with phase("tail_moments"):
                # TMA requires contiguous, physically reordered K/V. Retain
                # the original gather implementation for legacy layouts.
                if use_sum_v:
                    from .moments_wgmma import direct
                    direct(n, h, prefix, batch, CAP=cap, SUM_V=True)(
                        k, v, state['mask'].view(torch.int32),
                        km[:batch], vm[:batch], counts[:batch], h0, q0)
                else:
                    moments_tensor[(tr.cdiv(active,32),g,batch)](
                        k,v,packed_mask if packed_mask is not None else state['mask'],state.get('k'),km,vm,counts,n,h,g,w,h0,
                        CLUSTERED=state.get('k') is not None and not kv_reordered,QG=32,REUSE_K=True,
                        Q0=q0,CAP=cap,MASK_CLUSTERED=packed_mask is not None,prefix=prefix,num_warps=4)
            with phase("tail_attention_merge"):
                # Two Q64 CTAs reduce accumulator/shared-memory pressure on SM90.
                # Q128 membership and the BC64 summation order stay unchanged.
                _apply[(active * 2, batch)](
                    q, out, lse, state['q'], km, vm, counts, n, h, g, h0,
                    Q0=q0, CAP=cap, BQ=64, prefix=prefix, SUM_V=use_sum_v, num_warps=4)
    return out
