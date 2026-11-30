"""SM90 omitted K/V moments: one mask decode, sequential K and V WGMMA.

QG=64 denotes 64 routing groups, each sharing a Q128 mask. Each CTA
handles one K128 bucket and one head. Reuse membership and a single FP32
accumulator for K/V; BF16 results/counts keep the existing workspace layout.
CAP is the allocated Q-group stride; q0 selects the current global chunk.
Only contiguous, physically reordered K/V with clustered mask use this path.
"""

from pathlib import Path
import tilelang
import tilelang.language as T
from tilelang.layout import make_swizzled_layout


@tilelang.jit(
    out_idx=[],
    compile_flags=["-include", str(Path(__file__).with_name("mean_div.cuh"))],
)
def direct(N, H, PREFIX, HB=8, QG=64, CAP=0, SUM_V=False):
    G = (N - PREFIX + 127) // 128
    W = (N - PREFIX + 31) // 32
    C = CAP if CAP else G

    @T.prim_func
    def main(
        K: T.Tensor((N, H, 128), "bfloat16"),
        V: T.Tensor((N, H, 128), "bfloat16"),
        MASK: T.Tensor((H, G, W), "int32"),
        KM: T.Tensor((HB, C, G, 128), "bfloat16"),
        VM: T.Tensor((HB, C, G, 128), "bfloat16"),
        COUNT: T.Tensor((HB, C, G), "int32"),
        h0: T.int32,
        q0: T.int32,
    ):
        with T.Kernel(T.ceildiv(C, QG), G, HB, threads=128) as (bq, bk, bz):
            data = T.alloc_shared((128, 128), "bfloat16")
            result = T.alloc_shared((QG, 128), "bfloat16")
            weights = T.alloc_fragment((QG, 128), "bfloat16")
            words = T.alloc_fragment((QG, 4), "uint32")
            acc = T.alloc_fragment((QG, 128), "float32")
            counts = T.alloc_fragment((QG,), "int32")
            ready = T.alloc_barrier([128])
            T.annotate_layout(
                {
                    result: make_swizzled_layout(result),
                    data: make_swizzled_layout(data),
                    words: T.Fragment(
                        (QG, 4),
                        forward_thread_fn=lambda i, j, r: (
                            (i // 16) * 32 + (i % 8) * 4 + r
                        ),
                        forward_index_fn=lambda i, j: ((i % 16) // 8) * 4 + j,
                        replicate=4,
                    ),
                }
            )
            # Caller supplies valid head/chunk origins. Keep tail guards below;
            # q0 + C may exceed G on the final chunk. No address-width cast.
            T.assume(h0 >= 0)
            T.assume(h0 + HB <= H)
            T.assume(q0 >= 0)
            T.assume(q0 < G)
            bh = bz
            # Start K transfer before decoding membership; wait only at its MMA.
            T.tma_copy(
                K[PREFIX + bk * 128 : PREFIX + (bk + 1) * 128, h0 + bh, :],
                data,
                barrier=ready[0],
            )
            T.mbarrier_arrive(ready[0])
            for i, j in T.Parallel(QG, 4):
                words[i, j] = T.if_then_else(
                    bq * QG + i < C and q0 + bq * QG + i < G and bk * 4 + j < W,
                    T.cast(MASK[h0 + bh, q0 + bq * QG + i, bk * 4 + j], "uint32"),
                    T.uint32(4294967295),
                )
            # BF16 1.0 is 0x3f80 (16256); construct exact 0/1 bits without
            # integer-to-float conversion for every membership element.
            for i, j in T.Parallel(QG, 128):
                qi = q0 + bq * QG + i
                ki = bk * 128 + j
                weights[i, j] = T.if_then_else(
                    bq * QG + i < C and qi < G and ki < N - PREFIX,
                    T.reinterpret(
                        T.cast(
                            (1 - ((words[i, j // 32] >> (ki % 32)) & 1))
                            * T.uint32(16256),
                            "uint16",
                        ),
                        "bfloat16",
                    ),
                    0,
                )
            for part in T.serial(2):
                T.mbarrier_wait_parity(ready[0], part % 2)
                T.wgmma_gemm(
                    weights,
                    data,
                    acc,
                    policy=T.GemmWarpPolicy.FullRow,
                    clear_accum=True,
                )
                # Count statistics do not depend on MMA output. Compute them
                # while the first MMA is in flight, then wait before using acc.
                if part == 0:
                    T.clear(counts)
                    for w in T.serial(4):
                        for i in T.Parallel(QG):
                            if (
                                bq * QG + i < C
                                and q0 + bq * QG + i < G
                                and bk * 128 + w * 32 < N - PREFIX
                            ):
                                vb = T.min(32, N - PREFIX - bk * 128 - w * 32)
                                word = ~words[i, w]
                                counts[i] += T.cast(
                                    T.popcount(word & (T.uint32(4294967295) >> (32 - vb))),
                                    "int32",
                                )
                T.wait_wgmma(0)
                if part == 0:
                    # K MMA has finished reading data: reuse it for V while
                    # normalizing and asynchronously storing the K means.
                    T.tma_copy(
                        V[PREFIX + bk * 128 : PREFIX + (bk + 1) * 128, h0 + bh, :],
                        data,
                        barrier=ready[0],
                    )
                    T.mbarrier_arrive(ready[0])
                if part > 0:
                    # The previous store must finish before result is overwritten.
                    # Delay this wait until V MMA has completed.
                    T.tma_store_wait(0)
                    T.sync_threads()
                # sumV removes normalization from aggregation and count from
                # the consumer's PV path. The caller must match SUM_V on both.
                if SUM_V and part == 1:
                    for i, j in T.Parallel(QG, 128):
                        result[i, j] = acc[i, j]
                else:
                    for i, j in T.Parallel(QG, 128):
                        result[i, j] = T.call_extern(
                            "float32",
                            "moments_div_full",
                            acc[i, j],
                            T.cast(T.max(counts[i], 1), "float32"),
                        )
                if part == 0:
                    T.tma_copy(result, KM[bh, bq * QG : bq * QG + QG, bk, :])
                else:
                    T.tma_copy(result, VM[bh, bq * QG : bq * QG + QG, bk, :])
            T.tma_store_wait(0)
            T.sync_threads()
            for i in T.Parallel(QG):
                if bq * QG + i < C and q0 + bq * QG + i < G:
                    COUNT[bh, bq * QG + i, bk] = counts[i]

    return main
