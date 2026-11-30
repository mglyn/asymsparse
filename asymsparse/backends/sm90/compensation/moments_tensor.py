"""Exact omitted-token sums using Tensor Cores and reuse across Q groups.

Each CTA shares one K128 bucket across QG Q groups. A binary QG x 128
membership matrix multiplies current BF16 K/V; accumulation and division are
FP32. The membership is exact, including partial buckets and zero omissions.
"""
import triton as tr
import triton.language as tl


@tr.jit
def moments_tensor(K, V, MASK, ORDER, KM, VM, COUNT,
                   N: tl.constexpr, H: tl.constexpr, G: tl.constexpr,
                   W: tl.constexpr, H0: tl.constexpr,
                   CLUSTERED: tl.constexpr, QG: tl.constexpr = 16,
                   PACKED: tl.constexpr = False, REUSE_K: tl.constexpr = False,
                   Q0=0, CAP: tl.constexpr = 0,
                   MASK_CLUSTERED: tl.constexpr = False, prefix: tl.constexpr = 512):
    bucket = tl.program_id(1) if REUSE_K else tl.program_id(0)
    groups = (tl.program_id(0) if REUSE_K else tl.program_id(1)) * QG + tl.arange(0, QG)
    capacity: tl.constexpr = CAP if CAP > 0 else G
    local_groups = groups
    groups = groups + Q0
    live_groups = (groups < G) & (local_groups < capacity)
    bh = tl.program_id(2)
    head = H0 + bh
    slot = bucket * 128 + tl.arange(0, 128)
    valid = slot < N - prefix
    token = slot
    if CLUSTERED:
        token = tl.load(ORDER + head * (N - prefix) + slot, valid, 0)
    mask_rows = head * G + groups
    mask_token = token
    if MASK_CLUSTERED:
        # The temporary mask covers this head batch, in K-cluster order.
        # Its address no longer depends on the ORDER load used for K/V.
        mask_rows = bh * G + groups
        mask_token = slot
    if H * G * W > 2147483647:
        mask_rows = mask_rows.to(tl.int64)
    words = tl.load(MASK + mask_rows[:, None] * W + mask_token[None, :] // 32,
                    live_groups[:, None] & valid[None, :], 0)
    missing = ((words >> (mask_token[None, :] % 32)) & 1) == 0
    missing = missing & valid[None, :] & live_groups[:, None]
    count = tl.sum(missing.to(tl.int32), 1)
    weights = missing.to(tl.bfloat16)
    dims = tl.arange(0, 128)
    source = ((token[:, None].to(tl.int64) + prefix) * H + head) * 128 + dims[None, :]
    if PACKED:
        source = (bh.to(tl.int64) * (N - prefix) + slot[:, None]) * 128 + dims[None, :]
    keys = tl.load(K + source, valid[:, None], 0)
    values = tl.load(V + source, valid[:, None], 0)
    sum_k = tl.dot(weights, keys)
    sum_v = tl.dot(weights, values)
    destination = ((bh.to(tl.int64) * capacity + local_groups[:, None]) * G + bucket) * 128 + dims[None, :]
    divisor = tl.maximum(count, 1).to(tl.float32)
    tl.store(KM + destination, sum_k / divisor[:, None], live_groups[:, None])
    tl.store(VM + destination, sum_v / divisor[:, None], live_groups[:, None])
    tl.store(COUNT + (bh * capacity + local_groups) * G + bucket, count, live_groups)


@tr.jit
def pack_kv(K, V, ORDER, PK, PV, N: tl.constexpr, H: tl.constexpr, H0: tl.constexpr,
            CLUSTERED: tl.constexpr, prefix: tl.constexpr = 512):
    slot = tl.program_id(0) * 32 + tl.arange(0, 32)
    bh = tl.program_id(1)
    head = H0 + bh
    valid = slot < N - prefix
    token = slot
    if CLUSTERED:
        token = tl.load(ORDER + head * (N - prefix) + slot, valid, 0)
    d = tl.arange(0, 128)
    src = ((token[:, None].to(tl.int64) + prefix) * H + head) * 128 + d[None, :]
    dst = (bh.to(tl.int64) * (N - prefix) + slot[:, None]) * 128 + d[None, :]
    tl.store(PK + dst, tl.load(K + src, valid[:, None], 0), valid[:, None])
    tl.store(PV + dst, tl.load(V + src, valid[:, None], 0), valid[:, None])
