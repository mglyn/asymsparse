"""SM80 FA2 execution with the shared V5 routing and compensation algorithm."""
from contextlib import nullcontext
from asymsparse.backends.sm90.ops import pack_kv, pack_kv_with_means, compensate
from .routing.centroid import SM80Router

def dense(q, k, v):
    import flashinfer
    return flashinfer.single_prefill_with_kv_cache(q, k, v, causal=False, backend='fa2')

def router(**kwargs):
    return SM80Router(**kwargs)

class SparseFA2:
    def __init__(self, n, h, mask, counts, prefix=512):
        if prefix != 512:
            raise ValueError('SM80 FA2 requires prefix512')
        if tuple(counts.shape) != tuple(mask.shape[:2]):
            raise ValueError('Counts shape differs from mask')
        self.n, self.h, self.mask = n, h, mask

    def __call__(self, q, k, v, order, return_lse=False, phase=None):
        from .sparse.flashinfer_bitmask import attention
        if tuple(q.shape) != (self.n, self.h, 128):
            raise ValueError('Sparse input shape differs from route state')
        with phase('sparse_fa2_lse') if phase else nullcontext():
            return attention(q, k, v, self.mask, order, return_lse=return_lse)

def sparse(n, h, mask, counts, **kwargs):
    return SparseFA2(n, h, mask, counts, **kwargs)
