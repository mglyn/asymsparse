"""Hopper representative QK only: BF16 WGMMA, FP32 scores, no softmax/PV."""

from functools import lru_cache

import tilelang
import tilelang.language as T


@lru_cache(maxsize=32)
@tilelang.jit(out_idx=[2])
def centroid_qk_kernel(n: int, heads: int, groups: int, batch: int):
    @T.prim_func
    def main(
        Q: T.Tensor([heads, groups, 128], T.bfloat16),
        K: T.Tensor([n, heads, 128], T.bfloat16),
        S: T.Tensor([batch, groups, n - 512], T.float32),
        start: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(groups, 64), T.ceildiv(n - 512, 128), batch, threads=128
        ) as (x, y, h):
            qs = T.alloc_shared([64, 128], T.bfloat16)
            ks = T.alloc_shared([128, 128], T.bfloat16)
            scores = T.alloc_fragment([64, 128], T.float32)
            T.copy(Q[start + h, x * 64 : (x + 1) * 64, :], qs)
            T.copy(K[512 + y * 128 : 512 + (y + 1) * 128, start + h, :], ks)
            T.clear(scores)
            T.gemm(qs, ks, scores, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
            T.copy(scores, S[h, x * 64 : (x + 1) * 64, y * 128 : (y + 1) * 128])

    return main
