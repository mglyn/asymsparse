"""Aggregate omitted current KV and merge compensation into the exact output."""
def run(backend, q, sk, sv, out, lse, state, head_batch, workspace_mb, phase=None, algorithm='omitted'):
    return backend.compensate(q, sk, sv, out, lse, state, kv_reordered=True,
                              head_batch=head_batch, workspace_mb=workspace_mb, phase=phase, algorithm=algorithm)
