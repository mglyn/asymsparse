"""Q-only and mutual clustering helpers + CUDA Graph wrapper for AsymSparse routing."""
from functools import lru_cache
import inspect
from types import FunctionType
import torch

from asymsparse.backends._clustering import (
    ops as clustering_ops,
    recursive_split as clustering_recursive_split,
    linear_transforms_diagonalized_clustering as _upstream_mutual,
)


@lru_cache(None)
def primitives():
    return clustering_ops, clustering_recursive_split, None


@torch.inference_mode()
@torch.autocast(device_type='cuda', enabled=False)
def transform(q, k):
    """K-aware unit-norm Q followed by ONE global PCA coordinate rotation."""
    ops, _, _ = primitives()
    kc = ops.center(k, k.mean(1, dtype=torch.float32))
    eigenvalues, eigenvectors = ops._eigh_clamp(ops._second_moment(kc))
    root = (eigenvectors * eigenvalues.sqrt().unsqueeze(-2)).to(torch.bfloat16)
    x = ops.normalize(torch.bmm(q, root))
    x = ops.center(x, x.mean(1, dtype=torch.float32), out=x)
    _, axes = ops._eigh_clamp(ops._second_moment(x))
    return torch.bmm(x, axes.to(torch.bfloat16))


@torch.inference_mode()
@torch.autocast(device_type='cuda', enabled=False)
def eager(q, k, *, refinement_rounds=0, deterministic=True):
    if refinement_rounds != 0:
        raise ValueError('AsymSparse uses recursive clustering without swap refinement')
    _, split, _ = primitives()
    if deterministic:
        from .stable_partition import recursive_split as split
    x = transform(q, k)
    return split(x, target_size=128, sample=128)[1]


_GRAPHS = {}


class _JointGraph:
    """Own the joint graph inputs/results; sequential replay on the worker stream."""

    def __init__(self, build, q, k, *, pool=None):
        self.inputs = (q.contiguous().clone(), k.contiguous().clone())
        self.pool = pool if pool is not None else torch.cuda.graph_pool_handle()
        build(*self.inputs)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=self.pool):
            self.result = build(*self.inputs)

    def __call__(self, q, k):
        from .graph_inputs import copy_inputs

        copy_inputs(q, k, *self.inputs)
        self.graph.replay()
        # Route state must survive the next refresh of this cached graph.
        return tuple(value.clone() for value in self.result)


@torch.inference_mode()
@torch.autocast(device_type='cuda', enabled=False)
def cluster(q, k, *, refinement_rounds=0, use_graph=True, deterministic=True):
    if (q.ndim != 3 or k.ndim != 3 or q.shape[0] != k.shape[0] or
        q.shape[-1] != 128 or k.shape[-1] != 128 or not q.is_cuda or
        q.device != k.device or q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or
        not q.is_contiguous() or not k.is_contiguous() or min(q.shape[:2]) < 1 or k.shape[1] < 1):
        raise ValueError('Expected contiguous same-device CUDA BF16 Q[H,M,128], K[H,N,128]')
    if refinement_rounds != 0:
        raise ValueError('AsymSparse uses recursive clustering without swap refinement')
    if torch.cuda.get_device_capability(q.device) != (9, 0):
        raise ValueError('SM90 clustering requires compute capability (9, 0)')
    if not use_graph:
        return eager(q, k, refinement_rounds=refinement_rounds, deterministic=deterministic)
    key = (str(q.device), tuple(q.shape), tuple(k.shape), refinement_rounds, deterministic)
    if key not in _GRAPHS:
        def build(a, b):
            return (eager(a, b, refinement_rounds=refinement_rounds, deterministic=deterministic),)
        _GRAPHS[key] = _JointGraph(build, q, k)
    return _GRAPHS[key](q, k)[0]


def clear_graph_cache():
    _GRAPHS.clear()


@torch.inference_mode()
def cluster_qk(q, k, *, deterministic=True):
    """Joint mutual transform/split; suffix-local Q/K128 permutations."""
    if (q.ndim != 3 or q.shape != k.shape or q.shape[-1] != 128
            or min(q.shape[:2]) < 1 or not q.is_cuda or q.device != k.device
            or q.dtype != torch.bfloat16 or k.dtype != q.dtype):
        raise ValueError('Expected same-device CUDA BF16 Q/K[H,M,128]')
    fn = _stable_joint_transform() if deterministic else _upstream_mutual
    key = ("joint_qk", str(q.device), tuple(q.shape), tuple(k.shape), deterministic)
    if key not in _GRAPHS:
        def build(queries, keys):
            _, k_order, _, q_order = fn(
                keys, queries, key_target_size=128, query_target_size=128,
                sample=128,
            )
            return q_order, k_order

        graph = _JointGraph(build, q, k)
        result = graph(q, k)
        _GRAPHS[key] = graph
        return result
    return _GRAPHS[key](q, k)


@lru_cache(None)
def _stable_joint_transform():
    """Bind the mutual transform to our deterministic stable splitter."""
    from .stable_partition import recursive_split
    source = inspect.unwrap(_upstream_mutual)
    scope = dict(source.__globals__, recursive_split=recursive_split)
    fn = FunctionType(source.__code__, scope, source.__name__, source.__defaults__, source.__closure__)
    fn.__kwdefaults__ = source.__kwdefaults__
    return fn
