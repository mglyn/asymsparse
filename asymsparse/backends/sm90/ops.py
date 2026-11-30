"""SM90 operator bundle. Import/compile concrete kernels only when used."""
def dense(q, k, v):
    import flashinfer
    return flashinfer.single_prefill_with_kv_cache(q, k, v, causal=False, backend='fa3')

def router(**kwargs):
    from asymsparse.backends.sm90.routing.centroid import CentroidRouter
    return CentroidRouter(**kwargs)

def pack_kv(*args, **kwargs):
    from asymsparse.backends.sm90.sparse.kv_layout import pack_kv as impl
    return impl(*args, **kwargs)

def pack_kv_with_means(*args, **kwargs):
    from asymsparse.backends.sm90.sparse.kv_layout import pack_kv_with_means as impl
    return impl(*args, **kwargs)

def sparse(n, h, mask, counts, **kwargs):
    from asymsparse.backends.sm90.sparse.adapter import CompactFA3
    return CompactFA3(n, h, mask, counts, **kwargs)

def compensate(*args, **kwargs):
    algorithm = kwargs.pop('algorithm', 'omitted')
    if algorithm == 'shared':
        from asymsparse.backends.sm90.compensation.shared import compensate as impl
    elif algorithm == 'omitted':
        from asymsparse.backends.sm90.compensation.k1_tail import compensate as impl
    else:
        raise ValueError(f'Unknown compensation algorithm: {algorithm}')
    return impl(*args, **kwargs)
