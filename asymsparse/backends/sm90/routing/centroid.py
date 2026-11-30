"""V3 refresh mechanism: current Q128 centroids -> per-token K selection.

No step policy, model execution or V input. Returned masks are independent of selector scratch. Refresh overwrites the
previous mask in place; failed execution requires resetting the request.
Current backend contract: SM90, BF16 NHD128, nonnegative Q128-aligned protected prefix, Q128 groups.
A router instance is sequential, single-stream, like V2's grouping graph cache.
"""

from contextlib import contextmanager, nullcontext
from functools import lru_cache

import numpy as np
import torch
import triton as tr
import triton.language as tl

from .cluster_q import cluster, cluster_qk as mutual_cluster_qk
from .grouping import cluster_qk
from .native_select import NativeSelector
from .workspace import routing_plan, SELECTOR_BYTES_PER_ROW


@contextmanager
def _fp32_matmul():
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


@tr.jit
def _group_mean(
    Q,
    Order,
    Means,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    PREFIX: tl.constexpr,
):
    group, head = tl.program_id(0), tl.program_id(1)
    rows = group * 128 + tl.arange(0, 128)
    dims = tl.arange(0, 128)
    valid = rows < N - PREFIX
    source = tl.load(Order + head * (N - PREFIX) + rows, valid, 0).to(tl.int64) + PREFIX
    values = tl.load(
        Q + (source[:, None] * H + head) * 128 + dims[None, :], valid[:, None], 0
    ).to(tl.float32)
    mean = tl.sum(values, axis=0) / tl.minimum(128, N - PREFIX - group * 128)
    tl.store(Means + (head * G + group) * 128 + dims, mean)


def group_means(q, order, dtype=torch.float32, prefix=512):
    """Accumulate means in FP32; optionally round once on store for Tensor Cores."""
    n, h, _ = q.shape
    g = tr.cdiv(n - prefix, 128)
    means = torch.empty((h, g, 128), device=q.device, dtype=dtype)
    _group_mean[(g, h)](q, order, means, n, h, g, prefix, num_warps=8)
    return means


@lru_cache(None)
def allocation(n, budget, prefix=512):
    """Shape-only uniform K quotas; exact ragged cost, including final K tile.

    Allocate whole 128-token increments, except the final increment to full K.
    Equal-count rows receive extras in row order when the remaining cost fits.
    Unlike old apportion, a saturated short Q row cannot make the leftover
    budget assertion fail while longer rows are too expensive to increment.
    """
    m = n - prefix
    g = (m + 127) // 128
    lengths = np.minimum(128, m - np.arange(g) * 128)
    fixed = prefix * n + m * prefix
    available = int(budget * n * n) - fixed
    if available < 0 or not 0 < budget <= 1:
        raise ValueError("Budget cannot cover prefix pairs")
    initial = min(g, int(available // m // 128))
    counts = np.full(g, initial, dtype=np.int64)
    quotas = np.minimum(counts * 128, m)
    left = available - int(quotas @ lengths)
    while True:
        cost = np.minimum(128, m - quotas) * lengths
        eligible = np.flatnonzero((quotas < m) & (cost <= left))
        if not len(eligible):
            break
        row = int(eligible[np.argmin(counts[eligible])])
        counts[row] += 1
        left -= int(cost[row])
        quotas[row] = min(counts[row] * 128, m)
    pairs = fixed + int(quotas @ lengths)
    assert pairs <= int(budget * n * n)
    return counts, quotas, pairs


@lru_cache(None)
def route_metadata(n, heads, budget, device, prefix=512):
    counts, quotas, pairs = allocation(n, budget, prefix)
    return (
        torch.as_tensor(np.tile(counts, (heads, 1)), device=device, dtype=torch.int32),
        torch.as_tensor(np.tile(quotas, (heads, 1)), device=device, dtype=torch.int32),
        heads * pairs,
    )


class CentroidRouter:
    """Call refresh(q,k,previous=...) wherever a new K1 mask is wanted.

    `rebuild_q=False` reuses only group membership, NEVER old Q means/scores.
    `grouper` is injectable and must return int32 [H,N-prefix] permutations.
    Phase callback takes a stage name and returns a context manager.
    """

    def __init__(self, head_batch=4, grouper=None, score_backend="tensor_bf16", max_sequence_length=65535, cluster_k=False, mask_k_layout="original", prefix=512, score_dtype="bfloat16", grouping_algorithm="v5", joint_grouper=None, selector_factory=None, score_consumer=None):
        if mask_k_layout not in ("original", "clustered"):
            raise ValueError("mask_k_layout must be original or clustered")
        if mask_k_layout == "clustered" and (not cluster_k or score_backend == "hopper"):
            raise ValueError("Clustered mask requires joint clustering and a tensor/fp32 scorer")
        if not isinstance(prefix, int) or prefix < 0 or prefix % 128:
            raise ValueError("Protected prefix must be a nonnegative multiple of 128")
        if prefix != 512 and score_backend == "hopper":
            raise ValueError("Hopper centroid scorer currently requires prefix=512")
        if score_dtype not in ("float32", "bfloat16"):
            raise ValueError("score_dtype must be float32 or bfloat16")
        if score_dtype == "bfloat16" and score_backend != "tensor_bf16":
            raise ValueError("BF16 score output requires tensor_bf16 scorer")
        if grouping_algorithm not in ("v5", "mutual"):
            raise ValueError("grouping_algorithm must be v5 or mutual")
        self.joint_grouper = joint_grouper
        self.selector_factory = selector_factory
        self.score_consumer = score_consumer
        self.grouping_algorithm = grouping_algorithm
        self.score_dtype = score_dtype
        self.prefix = prefix
        self.mask_k_layout = mask_k_layout
        self.cluster_k = cluster_k
        if cluster_k and grouper is not None:
            raise ValueError("Joint Q/K grouping cannot use a Q-only grouper")
        if score_backend not in ("fp32", "tensor_bf16", "hopper"):
            raise ValueError("Unknown centroid score backend")
        self.max_sequence_length = max_sequence_length
        self.score_backend = score_backend
        if not isinstance(head_batch, int) or head_batch < 1:
            raise ValueError("head_batch must be a positive integer")
        self.head_batch = head_batch
        self.grouper = grouper or cluster
        self.selectors = {}
        self._selector_spec = None

    @staticmethod
    def validate_inputs(q, k, budget, max_sequence_length=65535, prefix=512):
        if (
            q.ndim != 3
            or k.shape != q.shape
            or not q.is_cuda
            or k.device != q.device
            or q.dtype != torch.bfloat16
            or k.dtype != q.dtype
            or not q.is_contiguous()
            or not k.is_contiguous()
        ):
            raise ValueError("Expected contiguous same-device BF16 Q/K [N,H,128]")
        n, h, d = q.shape
        if not prefix < n <= max_sequence_length or h < 1 or n*h > 2147483647 or d != 128:
            raise ValueError(f"V3 SM90 route requires {prefix}<N<={max_sequence_length}, H>0, N*H<=int32, D128")
        if torch.cuda.get_device_capability(q.device) != (9, 0):
            raise ValueError("V3 currently requires Hopper SM90")
        fixed = prefix * n + (n - prefix) * prefix
        if not 0 < budget <= 1 or int(budget * n * n) < fixed:
            raise ValueError("Budget must cover protected prefix pairs and be <=1")

    @torch.inference_mode()
    def refresh(self, q, k, *, budget, previous=None, rebuild_q=False, phase=None, memory_plan=None):
        budget = float(budget)
        self.validate_inputs(q, k, budget, self.max_sequence_length, self.prefix)
        n, h, _ = q.shape
        prefix = self.prefix
        m, g = n - prefix, tr.cdiv(n - prefix, 128)
        phase = phase or (lambda name: nullcontext())
        if previous is not None and (
            previous["shape"] != tuple(q.shape) or previous["q"].device != q.device
            or previous.get("prefix", 512) != self.prefix
        ):
            raise ValueError(
                "Shape/device changed: reset the request or build with previous=None"
            )
        if previous is not None and previous.get("mask_k_layout", "original") != self.mask_k_layout:
            raise ValueError("Mask coordinate system changed; reset the route")
        if memory_plan is None and self.score_backend == "tensor_bf16":
            memory_plan = routing_plan(n, h, prefix, 2 if self.score_dtype == "bfloat16" else 4)
        if memory_plan is not None and self.score_backend != "tensor_bf16":
            raise ValueError("Shared score budget requires tensor_bf16 scorer")
        selector_spec = (tuple(q.shape), str(q.device), self.score_dtype,
                         memory_plan.head_batch if memory_plan else self.head_batch,
                         memory_plan.q_chunk if memory_plan else g)
        if selector_spec != self._selector_spec or self.score_dtype != "bfloat16":
            self.selectors.clear()
            self._selector_spec = selector_spec
        if previous is not None and previous.get("grouping_algorithm", self.grouping_algorithm) != self.grouping_algorithm:
            raise ValueError("Grouping algorithm changed; reset the request")
        k_order = None
        if self.cluster_k:
            if previous is None or rebuild_q or previous.get("k") is None:
                with phase("qk_capacity_clustering"):
                    group = self.joint_grouper or (cluster_qk if self.grouping_algorithm == "v5" else mutual_cluster_qk)
                    order, k_order = group(
                        q[prefix:].permute(1, 0, 2),
                        k[prefix:].permute(1, 0, 2),
                        deterministic=True,
                    )
            else:
                order, k_order = previous["q"], previous["k"]
        elif previous is None or rebuild_q:
            with phase("q_capacity_clustering"):
                order = self.grouper(
                    q[prefix:].permute(1, 0, 2).contiguous(),
                    k.permute(1, 0, 2).contiguous(),
                )
                if (
                    order.shape != (h, m)
                    or order.dtype != torch.int32
                    or order.device != q.device
                    or not order.is_contiguous()
                ):
                    raise ValueError(
                        "Grouper must return contiguous CUDA int32 [H,N-512]"
                    )
        else:
            order = previous["q"]
        with phase("centroid_q_mean"):
            means = group_means(
                q,
                order,
                torch.bfloat16 if self.score_backend != "fp32" else torch.float32, prefix=prefix,
            )
        counts, quotas, pairs = route_metadata(n, h, budget, q.device, prefix)
        actual_quotas = torch.empty_like(quotas) if self.score_dtype == "bfloat16" else quotas
        tie_policy = "drop" if self.score_dtype == "bfloat16" else "exact"
        mask = (previous["mask"] if previous is not None else
                torch.empty((h, g, tr.cdiv(m, 32)), device=q.device, dtype=torch.uint32))
        batch = memory_plan.head_batch if memory_plan is not None else self.head_batch
        chunk = memory_plan.q_chunk if memory_plan is not None else g
        if previous is not None:
            previous["valid"] = False  # No rollback copy; reject reuse if writing fails.
        for begin in range(0, h, batch):
            end = min(h, begin + batch)
            packed_keys = None
            if self.mask_k_layout == "clustered":
                from asymsparse.backends.sm90.sparse.kv_layout import pack_key_suffix
                with phase("guidance_k_pack"):
                    # BF16 GEMM needs an aligned N to select the fast Hopper path.
                    # Padding is zero-filled by this existing packing kernel.
                    packed_keys = pack_key_suffix(k, k_order, begin, end, prefix=prefix,
                                                  alignment=8 if self.score_dtype == "bfloat16" else 1)
            keys = (packed_keys.transpose(1, 2) if packed_keys is not None
                    else k[prefix:, begin:end].permute(1, 2, 0))
            for q0 in range(0, g, chunk):
                q1 = min(g, q0 + chunk)
                with phase("centroid_qk"), torch.autocast(device_type="cuda", enabled=False):
                    if self.score_backend == "hopper":
                        from .centroid_qk import centroid_qk_kernel
                        scores = centroid_qk_kernel(n, h, g, end - begin)(means, k, begin)
                    elif self.score_backend == "tensor_bf16":
                        if self.score_dtype == "bfloat16":
                            scores = torch.bmm(means[begin:end, q0:q1], keys)
                        else:
                            scores = torch.bmm(means[begin:end, q0:q1], keys, out_dtype=torch.float32)
                    else:
                        with _fp32_matmul():
                            keys = keys.float()
                            scores = torch.bmm(means[begin:end, q0:q1], keys) * (128**-0.5)
                # Padding is for GEMM only: never expose it to quotas/selection.
                scores = scores[..., :m]
                if memory_plan is not None:
                    assert scores.untyped_storage().nbytes() <= memory_plan.score_bytes
                with phase("native_k_select"):
                    if self.score_dtype == "bfloat16":
                        # Scores are contiguous across head/Q even when the final
                        # output is a strided Q slice. Select all rows in one call.
                        rows = (end - begin) * (q1 - q0)
                        partials = scores.view(rows, m)[:, None, :].expand(rows, 2, m)
                        quota = quotas[begin:end, q0:q1].contiguous().view(rows)
                        direct = q0 == 0 and q1 == g
                        target = mask[begin:end].view(rows, -1) if direct else None
                        key = (tuple(partials.shape), partials.stride(), str(q.device), direct)
                        if key not in self.selectors:
                            # Bound cached native state and optional chunk-mask
                            # scratch across changing shapes, not just within a call.
                            if len(self.selectors) >= 2:
                                del self.selectors[next(iter(self.selectors))]
                            selector = (self.selector_factory or NativeSelector)(
                                partials, quota, output=target, tie_policy=tie_policy,
                                retain_output=not direct)
                            state_bytes = sum(getattr(selector, name).nbytes
                                              for name in ("actual", "state", "counts")
                                              if hasattr(selector, name))
                            if state_bytes > rows * SELECTOR_BYTES_PER_ROW:
                                raise RuntimeError("Native selector scratch contract changed")
                            self.selectors[key] = selector
                        selector = self.selectors[key]
                        result = selector(partials, quota, output=target)
                        actual_quotas[begin:end, q0:q1].copy_(
                            selector.actual.view(end-begin, q1-q0))
                        if not direct:
                            mask[begin:end, q0:q1].copy_(
                                result.view(end-begin, q1-q0, -1))
                        del partials, selector, result, quota, target
                    else:
                        direct_selector = None
                        for local in range(end - begin):
                            partials = scores[local, :, None, :].expand(q1-q0, 2, m)
                            quota = quotas[begin + local, q0:q1]
                            target = mask[begin + local, q0:q1]
                            if memory_plan is not None:
                                if direct_selector is None:
                                    direct_selector = (self.selector_factory or NativeSelector)(partials, quota, output=target, tie_policy=tie_policy)
                                selector = direct_selector
                            else:
                                key = (tuple(partials.shape), partials.stride(), str(q.device))
                                if key not in self.selectors:
                                    self.selectors[key] = NativeSelector(partials, quota, tie_policy=tie_policy)
                                selector = self.selectors[key]
                            if selector.backend == "generic":
                                raise RuntimeError("V3 requires native signed radix selection")
                            actual_target = actual_quotas[begin + local, q0:q1] if tie_policy == "drop" else None
                            if memory_plan is not None:
                                selector(partials, quota, output=target, actual_output=actual_target)
                            else:
                                target.copy_(selector(partials, quota, actual_output=actual_target))
                        # partials aliases scores: release it before the next bmm.
                        del partials, selector, direct_selector
                if self.score_consumer is not None:
                    self.score_consumer(q, k, means, scores, mask, k_order,
                                        begin, end, q0, q1, phase)
                del scores
            del keys, packed_keys
        if tie_policy == "drop":
            counts = (actual_quotas + 127) // 128
            lengths = (m - torch.arange(g, device=q.device) * 128).clamp(max=128)
            pairs = (actual_quotas.long() * lengths).sum() + h * (prefix * n + prefix * m)
        if previous is not None:
            previous["valid"] = True
        return {
            "valid": True,
            "q": order,
            "grouping_algorithm": self.grouping_algorithm,
            "k": k_order,  # Suffix-local permutation, never cached K values.
            "mask_k_layout": self.mask_k_layout,
            "mask": mask,
            "counts": counts,
            "compact_counts": actual_quotas + prefix,
            "pairs": pairs,
            "tie_policy": tie_policy,
            "shape": tuple(q.shape),
            "budget": budget,
            "version": "v3",
            "prefix": prefix,
            "memory_plan": memory_plan.as_dict() if memory_plan is not None else None,
        }

    def reset(self):
        self.selectors.clear()
        self._selector_spec = None
