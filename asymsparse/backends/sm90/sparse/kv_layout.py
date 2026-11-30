"""Current-value K/V permutation; protected prefix remains in original order."""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _pack_kv(K, V, PK, PV, ORDER, N: tl.constexpr, H: tl.constexpr, prefix: tl.constexpr = 512):
    slot = tl.program_id(0) * 32 + tl.arange(0, 32)
    head = tl.program_id(1)
    dims = tl.arange(0, 128)
    original = tl.where(slot < prefix, slot, prefix + tl.load(
        ORDER + head * (N - prefix) + slot - prefix,
        (slot >= prefix) & (slot < N), 0))
    src = (original[:, None].to(tl.int64) * H + head) * 128 + dims[None, :]
    dst = (slot[:, None].to(tl.int64) * H + head) * 128 + dims[None, :]
    valid = slot[:, None] < N
    tl.store(PK + dst, tl.load(K + src, valid, 0), valid)
    tl.store(PV + dst, tl.load(V + src, valid, 0), valid)


@tr.jit
def _pack_key_suffix(K, ORDER, PK, N: tl.constexpr, H: tl.constexpr,
                     H0: tl.constexpr, PAD_N: tl.constexpr, prefix: tl.constexpr = 512):
    slot = tl.program_id(0) * 32 + tl.arange(0, 32)
    bh = tl.program_id(1)
    head = H0 + bh
    dims = tl.arange(0, 128)
    token = tl.load(ORDER + head * (N - prefix) + slot, slot < N - prefix, 0) + prefix
    src = (token[:, None].to(tl.int64) * H + head) * 128 + dims[None, :]
    dst = (bh.to(tl.int64) * PAD_N + slot[:, None]) * 128 + dims[None, :]
    valid = slot[:, None] < N - prefix
    tl.store(PK + dst, tl.load(K + src, valid, 0), slot[:, None] < PAD_N)


def pack_kv(k, v, order, prefix=512):
    """Pack current K/V once; both exact and compensation consumers reuse them."""
    n, h, d = k.shape
    if d != 128 or v.shape != k.shape or order.shape != (h, n - prefix):
        raise ValueError("Expected NHD128 K/V and suffix-local K permutation")
    if not (k.is_contiguous() and v.is_contiguous() and order.is_contiguous()):
        raise ValueError("K/V/permutation must be contiguous")
    pk, pv = torch.empty_like(k), torch.empty_like(v)
    _pack_kv[(tr.cdiv(n, 32), h)](k, v, pk, pv, order, n, h, prefix=prefix, num_warps=4)
    return pk, pv


@tr.jit
def _pack_kv_means(K, V, PK, PV, KM, VM, ORDER,
                   N: tl.constexpr, H: tl.constexpr,
                   PREFIX: tl.constexpr, G: tl.constexpr):
    tile, head = tl.program_id(0), tl.program_id(1)
    slots = tile * 128 + tl.arange(0, 128)
    dims = tl.arange(0, 128)
    original = tl.where(slots < PREFIX, slots, PREFIX + tl.load(
        ORDER + head * (N - PREFIX) + slots - PREFIX,
        (slots >= PREFIX) & (slots < N), 0))
    source = (original[:, None].to(tl.int64) * H + head) * 128 + dims[None, :]
    target = (slots[:, None].to(tl.int64) * H + head) * 128 + dims[None, :]
    mean_target = (head.to(tl.int64) * G + tile - PREFIX // 128) * 128 + dims
    size = tl.minimum(128, N - tile * 128)
    # Process K then V to avoid retaining both FP32 tiles during reduction.
    keys = tl.load(K + source, slots[:, None] < N, 0)
    tl.store(PK + target, keys, slots[:, None] < N)
    if tile >= PREFIX // 128:
        tl.store(KM + mean_target, tl.sum(keys.to(tl.float32), 0) / size)
    values = tl.load(V + source, slots[:, None] < N, 0)
    tl.store(PV + target, values, slots[:, None] < N)
    if tile >= PREFIX // 128:
        tl.store(VM + mean_target, tl.sum(values.to(tl.float32), 0) / size)


@torch.inference_mode()
def pack_kv_with_means(k, v, order, prefix=512):
    """Pack current K/V and form all-head K128 means in the same data pass."""
    n, h, d = k.shape
    if (d != 128 or v.shape != k.shape or not 0 <= prefix < n
            or prefix % 128 or order.shape != (h, n - prefix)
            or k.dtype != torch.bfloat16 or v.dtype != k.dtype
            or not k.is_cuda or v.device != k.device or order.device != k.device
            or order.dtype not in (torch.int32, torch.int64)
            or not all(x.is_contiguous() for x in (k, v, order))):
        raise ValueError('Expected contiguous CUDA BF16 NHD128 K/V, suffix permutation and aligned prefix')
    groups = tr.cdiv(n - prefix, 128)
    pk, pv = torch.empty_like(k), torch.empty_like(v)
    km = torch.empty((h, groups, d), device=k.device, dtype=k.dtype)
    vm = torch.empty_like(km)
    _pack_kv_means[(tr.cdiv(n, 128), h)](
        k, v, pk, pv, km, vm, order, n, h, prefix, groups, num_warps=4)
    return pk, pv, (km, vm)


def pack_key_suffix(k, order, begin, end, prefix=512, alignment=1):
    """Head-batched guidance view, without a full all-head extra K allocation."""
    n, h, d = k.shape
    if alignment not in (1, 8):
        raise ValueError("Key packing alignment must be 1 or 8")
    padded_n = tr.cdiv(n - prefix, alignment) * alignment
    result = torch.empty((end - begin, padded_n, d), device=k.device, dtype=k.dtype)
    _pack_key_suffix[(tr.cdiv(padded_n, 32), end - begin)](
        k, order, result, n, h, begin, padded_n, prefix=prefix, num_warps=4)
    return result
