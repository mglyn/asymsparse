"""Resolve operators from actual hardware and tensor contracts, not model names.

Only SM90 is implemented today. This is explicit dispatch, not autotuning;
NativeSelector's shape-dependent chunk policy is unchanged.
"""
from dataclasses import dataclass
from functools import lru_cache
import torch
from asymsparse.backends.interface import AttentionBackend

@dataclass(frozen=True)
class ModelSpec:
    prefix: int
    max_sequence_length: int  # Existing validated recipe range, not backend selection.

MODEL_SPECS = {
    'minimax_h3': ModelSpec(512, 65535),
    'wan21': ModelSpec(512, 75600),
    'ltx25': ModelSpec(0, 262144),
}

def model_spec(model):
    try:
        return MODEL_SPECS[model]
    except KeyError:
        raise ValueError(f'Unsupported model: {model}') from None

def routing_prefix(model, cfg):
    """Protect all H3 nonvideo Q/K rows, aligned to the sparse Q tile."""
    minimum = model_spec(model).prefix
    if model != 'minimax_h3':
        return minimum
    boundary = cfg.get('capacity_layout', {}).get('video_start', 441)
    if not isinstance(boundary, int) or boundary < 0:
        raise ValueError('H3 video_start must be a nonnegative integer')
    return max(minimum, ((boundary + 127) // 128) * 128)

@lru_cache(maxsize=128)
def select_backend(capability, shape, dtype, prefix=512, layout='NHD') -> AttentionBackend:
    """Pure metadata dispatch; cache contains no request tensors or route state."""
    if capability == (8, 0):
        from asymsparse.backends.sm80.dispatch import select_backend as select_sm80
        return select_sm80(shape, dtype, prefix, layout)
    if capability != (9, 0):
        raise ValueError(f'No AsymSparse backend for compute capability {capability}; SM80 and SM90 are supported')
    from asymsparse.backends.sm90.dispatch import select_backend as select_sm90
    return select_sm90(shape, dtype, prefix, layout)

def get_backend(q, *, prefix=512):
    if q.device.type != 'cuda' or not q.is_contiguous():
        raise ValueError('FineRoute requires contiguous CUDA Q/K/V in NHD layout')
    return select_backend(torch.cuda.get_device_capability(q.device), tuple(q.shape), q.dtype, prefix)

def create_router(model, cfg, q):
    spec = model_spec(model)
    prefix = routing_prefix(model, cfg)
    backend = get_backend(q, prefix=prefix)
    return backend.router(
        head_batch=cfg.get('guidance_head_batch', 4),
        max_sequence_length=spec.max_sequence_length,
        cluster_k=cfg.get('cluster_k', True),
        mask_k_layout=cfg.get('mask_k_layout', 'clustered'),
        prefix=prefix,
        score_dtype=cfg.get('guidance_score_dtype', 'bfloat16'),
        grouping_algorithm=cfg.get('grouping_algorithm', 'v5'),
    )
