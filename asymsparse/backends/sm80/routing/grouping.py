"""SM80 v5: logit-aware Q32 features and K-self16 compensation groups.

Both produce capacity-128 permutations. Q/K feature dimensions are independent
of routing/compute granularity. Graph intermediates share a pool on one device
and stream; returned permutations are cloned before any subsequent replay.
Shape priming is explicit: do not evict a graph and recapture during measurement.
"""
import torch
from .cluster_q import primitives, _JointGraph
from .principal_partition import principal_split

GRAPHS = {}
POOLS = {}


@torch.inference_mode()
@torch.autocast(device_type='cuda', enabled=False)
def build(q, k):
    """Exact arithmetic of the validated combined experimental candidate."""
    ops, _, _ = primitives()
    kc = ops.center(k, k.mean(1, dtype=torch.float32))
    values, axes = ops._eigh_clamp(ops._second_moment(kc).float())
    root = axes * values.sqrt().unsqueeze(-2)
    meanq = q.mean(1, dtype=torch.float32)
    cq = ops._second_moment(q).float() - meanq[:, :, None] * meanq[:, None, :]
    _, qaxes = ops._eigh_clamp(root.transpose(-1, -2) @ cq @ root)
    qfeat = torch.bmm(q, (root @ qaxes[:, :, -32:]).to(q.dtype))
    kfeat = torch.bmm(kc, axes[:, :, -16:].to(k.dtype))
    return principal_split(qfeat), principal_split(kfeat)


@torch.inference_mode()
@torch.autocast(device_type='cuda', enabled=False)
def cluster_qk(q, k, *, deterministic=True):
    """BF16 Q/K[H,N,128], including strided NHD views; int32 full permutations."""
    if (q.ndim != 3 or q.shape != k.shape or q.shape[-1] != 128
            or min(q.shape[:2]) < 1 or not q.is_cuda or q.device != k.device
            or q.dtype != torch.bfloat16 or k.dtype != q.dtype):
        raise ValueError('Expected same-device CUDA BF16 Q/K[H,N,128]')
    if torch.cuda.get_device_capability(q.device) != (8, 0):
        raise ValueError('V5 grouping requires SM80')
    if not deterministic:
        raise ValueError('V5 grouping only supports deterministic partitioning')
    lane = (q.device.index, torch.cuda.current_stream(q.device).cuda_stream)
    key = (lane, tuple(q.shape), tuple(k.shape))
    if key not in GRAPHS:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Prime v5 grouping before enclosing graph capture')
        primitives()
        if lane not in POOLS:
            POOLS[lane] = torch.cuda.graph_pool_handle()
        GRAPHS[key] = _JointGraph(build, q, k, pool=POOLS[lane])
    return GRAPHS[key](q, k)


def clear_graph_cache(device=None):
    """Explicit session boundary; clears v5 graphs, never retained route clones.

    Call before re-priming a new shape set, outside timed requests. Model weights
    are unaffected. Automatic LRU eviction would cause hidden formal captures.
    """
    if device is not None:
        device = torch.device(device)
        index = device.index if device.index is not None else torch.cuda.current_device()
    else:
        index = None
    lanes = [lane for lane in POOLS if index is None or lane[0] == index]
    for dev in {lane[0] for lane in lanes}:
        torch.cuda.synchronize(dev)
    for key in list(GRAPHS):
        if key[0] in lanes:
            del GRAPHS[key]
    for lane in lanes:
        del POOLS[lane]
