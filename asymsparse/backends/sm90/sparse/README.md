# Compact FlashInfer SM90 backend

Reuses pinned installed FlashInfer 0.6.18 FA3 Q128/K96 attention math;
changes producer routing, static Q/head scheduler and register quotas (104/200).
Bounded128-word decoder consumes compact bitmasks without layer-wide expanded IDs.
Q permutation and NHD→HND conversion are fused. The epilogue writes aligned
16-byte O vectors directly to original-Q NHD order, eliminating the grouped O
allocation and output-unpermutation launch. Packed-Q FP32 log2 LSE is unchanged.
K/V are supplied in NHD (original or caller-clustered order).
Protected first512 Q use dense K in the same kernel; all video Q include prefix K.

`CompactFA3(n,h,mask,counts)(q,k,v,order)` accepts contiguous CUDA BF16
[N,H,128], SM90. Order is an int32 bijection [H,N−512] over video-relative Q
indices; mask is uint32[H,ceil((N−512)/128),ceil((N−512)/32)] with zero invalid
high bits. Counts include prefix512 and must equal actual mask popcounts+512.
Caller owns metadata invariants; model preflight verifies count equivalence.

Offsets and token/head multiplication remain **64-bit**, including fused layout.
Page size1 and contiguous D128 stride are specialized, not generalized paged KV.
Existing scheduler dimensions require N*H<=INT32_MAX; this is distinct from
INT32 element-offset limits (N*H*128), which are not imposed. No GQA/causal or
arbitrary-stride support. Both prefix0 and prefix512 support dynamic sequence lengths, including tails.

The Python wrapper checks supported tensors and device; unsupported inputs raise.
There is no silent fallback on build or correctness errors. FlashInfer source
SHA is pinned; header changes require deliberate revalidation. CUDA13.0/nvcc
sm_90a and installed FlashInfer CUTLASS/CCCL headers are used locally. Build
artifacts are cached under build/coroute-sm90-compact-stable, not committed.

See docs/sm90-promotion for E2E adoption evidence and retained failures under
experiments/profile/h200-gather-pipeline-20261003. Historical experimental kernels remain
under experiments/sm90_bitmask; production imports no experimental implementation.

2026-10-18: direct original-order O promoted after bit-exact boundary and
H3/Wan/LTX checks. One full O allocation saved; sub-percent timing tradeoff
accepted by user. Evidence: experiments/benchmarks/coroute/direct_output/REPORT.md.
