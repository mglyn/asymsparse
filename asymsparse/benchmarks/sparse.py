"""Include KV/Q packing, exact attention with LSE and output unpermutation."""
from contextlib import nullcontext

def run(backend, q, k, v, state, phase=None):
    phase = phase or (lambda name: nullcontext())
    prefix = state['prefix']
    with phase('kv_pack'):
        sk, sv = backend.pack_kv(k, v, state['k'], prefix=prefix)
    op = backend.sparse(*q.shape[:2], state['mask'], state['compact_counts'], prefix=prefix)
    out, lse = op(q, sk, sv, state['q'], return_lse=True, phase=phase)
    return sk, sv, out, lse
