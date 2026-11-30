#ifndef FUSED_FIRST_HIST
#define FUSED_FIRST_HIST 0
#endif
// Adapter around installed FlashInfer's Apache-2.0 radix-select helper.
// Build-local upstream header adds a CTA barrier before group arrival.
// Original and patched header hashes are recorded by native_select.py.
#include <flashinfer/math.cuh>
#include <flashinfer/topk.cuh>
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cstdint>
constexpr int THREADS = 512;
#ifndef FAST_DROP_COUNTS
#define FAST_DROP_COUNTS 0
#endif
#ifndef DROP_TIES
#define DROP_TIES 0
#endif
#ifndef SCORE_BF16
#define SCORE_BF16 0
#endif
#if SCORE_BF16
using Score = uint16_t;
using Ordered = uint16_t;
#else
using Score = float;
using Ordered = unsigned;
#endif
__device__ __forceinline__ Ordered ordered_score(const Score *p, int64_t offset,
                                                 int64_t part_stride) {
#if SCORE_BF16
  // Only stride-zero aliased partials are accepted by the Python contract.
  // Reading x instead of 2*x preserves finite-score rank without conversion.
  unsigned raw = p[offset];
  if ((raw & 0x7fffu) == 0) raw = 0;  // +0 and -0 are equal.
  return Ordered(raw ^ ((raw & 0x8000u) ? 0xffffu : 0x8000u));
#else
  float x = p[offset] + p[offset + part_stride];
  unsigned raw = x == 0.f ? 0u : __float_as_uint(x);
  return raw ^ ((raw & 0x80000000u) ? 0xffffffffu : 0x80000000u);
#endif
}
__device__ __forceinline__ void add_first_bucket(unsigned *histogram, unsigned key) {
#if FUSED_FIRST_HIST == 2
  unsigned bucket = key >> 8;
  unsigned peers = __match_any_sync(__activemask(), bucket);
  if ((threadIdx.x & 31) == __ffs(peers) - 1)
    atomicAdd(histogram + bucket, __popc(peers));
#else
  atomicAdd(histogram + (key >> 8), 1u);
#endif
}
inline size_t shared_bytes(int n) {
  return ((size_t(n) * sizeof(Ordered) + 3) / 4 + 517) * 4;
}
#if SCORE_BF16
// Each warp owns a contiguous K interval. Count ties within the interval,
// scan the 16 warp totals once, then emit words in K order. This preserves
// stable index tie breaks with no row-sized scratch and only one CTA scan.
__device__ __forceinline__ void emit_tied_mask(
    const Ordered *ordered, int n, unsigned pivot, unsigned take,
    unsigned *output) {
  const int tx = threadIdx.x, lane = tx & 31, warp = tx / 32;
  const int words_per_warp = ((n + 31) / 32 + THREADS / 32 - 1) / (THREADS / 32);
  const int start = warp * words_per_warp * 32;
  const int end = min(n, start + words_per_warp * 32);
  unsigned total_ties = 0;
  for (int base = start; base < end; base += 32) {
    int i = base + lane;
    unsigned ties = __ballot_sync(0xffffffffu, i < n && ordered[i] == pivot);
    total_ties += __popc(ties);
  }
  using Scan = cub::BlockScan<unsigned, THREADS>;
  __shared__ typename Scan::TempStorage storage;
  unsigned prefix;
  Scan(storage).ExclusiveSum(lane == 0 ? total_ties : 0, prefix);
  unsigned prior = __shfl_sync(0xffffffffu, prefix, 0);
  const unsigned lane_mask = (1u << lane) - 1u;
  for (int base = start; base < end; base += 32) {
    int i = base + lane;
    unsigned key = i < n ? ordered[i] : 0;
    unsigned ties = __ballot_sync(0xffffffffu, i < n && key == pivot);
    bool keep = i < n && (key > pivot ||
        (key == pivot && prior + __popc(ties & lane_mask) < take));
    unsigned bits = __ballot_sync(0xffffffffu, keep);
    if (lane == 0) output[base / 32] = bits;
    prior += __popc(ties);
  }
}
#endif
__global__ void select_fused(const Score *p, const int *quotas, unsigned *mask,
                             int n, int64_t row_stride, int64_t part_stride, unsigned *actual) {
  const int row = blockIdx.x, tx = threadIdx.x;
  const int quota = min(n, max(0, quotas[row]));
  unsigned *output = mask + int64_t(row) * ((n + 31) / 32);
  if (quota == 0 || quota == n) {
    if (tx == 0) actual[row] = quota;
    for (int word = tx; word < (n + 31) / 32; word += THREADS) {
      unsigned bits = quota ? 0xffffffffu : 0u;
      if (word == n / 32 && (n % 32))
        bits &= (1u << (n % 32)) - 1;
      output[word] = bits;
    }
    return;
  }
  extern __shared__ unsigned buffer[];
  Ordered *ordered = reinterpret_cast<Ordered *>(buffer);
  unsigned *histogram = buffer + (size_t(n) * sizeof(Ordered) + 3) / 4;
  unsigned *suffix = histogram + 256;
  unsigned *scalars = suffix + 256;
#if FUSED_FIRST_HIST && SCORE_BF16 && DROP_TIES
  for (int bin = tx; bin < 256; bin += THREADS) histogram[bin] = 0;
  __syncthreads();
#endif
  for (int i = tx; i < n; i += THREADS) {
    ordered[i] = ordered_score(p, int64_t(row) * row_stride + i, part_stride);
#if FUSED_FIRST_HIST && SCORE_BF16 && DROP_TIES
    add_first_bucket(histogram, ordered[i]);
#endif
  }
  __syncthreads();
  int phase = 0;
  unsigned above = 0, equal = 0;
  unsigned pivot =
      flashinfer::sampling::RadixSelectFromSharedMemory<THREADS, true, Ordered,
                                                        true, (FAST_DROP_COUNTS && DROP_TIES)>(
          ordered, n, quota, histogram, suffix, scalars, nullptr, phase, 1, 0,
          tx, 0, above, equal);
  if (tx == 0) actual[row] = DROP_TIES ? above : quota;
  const unsigned needed = quota - above;
  // Usually no boundary tie needs trimming: no index list, atomics or scan.
  if (DROP_TIES || needed == equal) {
    for (int base = 0; base < n; base += THREADS) {
      int i = base + tx;
      bool keep = i < n && (DROP_TIES ? ordered[i] > pivot : ordered[i] >= pivot);
      unsigned bits = __ballot_sync(0xffffffffu, keep);
      if ((tx & 31) == 0 && i < n)
        output[i / 32] = bits;
    }
  } else {
#if SCORE_BF16
    emit_tied_mask(ordered, n, pivot, needed, output);
#else
    // Exact index-order tie break, bounded scratch for all-equal inputs too.
    using Scan = cub::BlockScan<unsigned, THREADS>;
    __shared__ typename Scan::TempStorage storage;
    unsigned prior = 0;
    for (int base = 0; base < n; base += THREADS) {
      int i = base + tx;
      unsigned key = i < n ? ordered[i] : 0u;
      unsigned tied = i < n && key == pivot;
      unsigned prefix, total;
      Scan(storage).ExclusiveSum(tied, prefix, total);
      bool keep = i < n && (key > pivot || (tied && prior + prefix < needed));
      unsigned bits = __ballot_sync(0xffffffffu, keep);
      if ((tx & 31) == 0 && i < n)
        output[i / 32] = bits;
      prior += total;
      __syncthreads();
    }
#endif
  }
}
extern "C" int launch(const Score *p, const int *quota, unsigned *mask,
                      int rows, int n, int64_t row_stride, int64_t part_stride,
                      unsigned *actual, cudaStream_t stream) {
  size_t shared = shared_bytes(n);
  cudaError_t e = cudaFuncSetAttribute(
      select_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
  if (e != cudaSuccess)
    return int(e);
  select_fused<<<rows, THREADS, shared, stream>>>(p, quota, mask, n, row_stride,
                                                  part_stride, actual);
  return int(cudaGetLastError());
}

using flashinfer::sampling::RadixRowState;
using flashinfer::sampling::AdvanceRadixGroupBarrier;

__global__ void __launch_bounds__(THREADS)
    select_multi(const Score *p, const int *quotas, unsigned *mask, int rows,
                 int n, int64_t row_stride, int64_t part_stride, int parts,
                 int chunk, int groups, RadixRowState *states,
                 unsigned *counts, unsigned *actual) {
  int group = blockIdx.x / parts, part = blockIdx.x % parts, tx = threadIdx.x;
  extern __shared__ unsigned buffer[];
  Ordered *ordered = reinterpret_cast<Ordered *>(buffer);
  unsigned *histogram = buffer + (size_t(chunk) * sizeof(Ordered) + 3) / 4;
  unsigned *suffix = histogram + 256;
  unsigned *scalars = suffix + 256;
  using Scan = cub::BlockScan<unsigned, THREADS>;
  __shared__ typename Scan::TempStorage scan_storage;
  for (int row = group; row < rows; row += groups) {
    int start = part * chunk, length = max(0, min(chunk, n - start));
    int quota = min(n, max(0, quotas[row]));
    unsigned *output = mask + int64_t(row) * ((n + 31) / 32) + start / 32;
    if (quota == 0 || quota == n) {
      if (part == 0 && tx == 0) actual[row] = quota;
      for (int word = tx; word < (length + 31) / 32; word += THREADS) {
        unsigned bits = quota ? 0xffffffffu : 0u;
        if (word == length / 32 && length % 32)
          bits &= (1u << (length % 32)) - 1;
        output[word] = bits;
      }
      continue;
    }
#if FUSED_FIRST_HIST && SCORE_BF16 && DROP_TIES
    for (int bin = tx; bin < 256; bin += THREADS) histogram[bin] = 0;
    __syncthreads();
#endif
    for (int i = tx; i < length; i += THREADS) {
      int64_t offset = int64_t(row) * row_stride + start + i;
      ordered[i] = ordered_score(p, offset, part_stride);
#if FUSED_FIRST_HIST && SCORE_BF16 && DROP_TIES
      add_first_bucket(histogram, ordered[i]);
#endif
    }
    __syncthreads();
    auto *state = states + row;
    int phase = 0;
    unsigned above = 0, equal = 0;
    unsigned pivot =
        flashinfer::sampling::RadixSelectFromSharedMemory<THREADS, false,
                                                          Ordered, true, (FAST_DROP_COUNTS && DROP_TIES)>(
            ordered, length, quota, histogram, suffix, scalars, state, phase,
            parts, part, tx, 0, above, equal);
#if FAST_DROP_COUNTS && DROP_TIES
    // above is global in this mode; no local recount, scratch writes or barrier.
    if (part == 0 && tx == 0) actual[row] = above;
    const unsigned take = 0;
#else
    unsigned *row_counts = counts + int64_t(row) * parts * 2;
    if (tx == 0) {
      row_counts[part * 2] = above;
      row_counts[part * 2 + 1] = equal;
    }
    __syncthreads();
    AdvanceRadixGroupBarrier(state, phase, parts, tx);
    if (tx == 0) {
      unsigned total_above = 0, prior_equal = 0;
      for (int c = 0; c < parts; ++c) {
        total_above += row_counts[c * 2];
        if (c < part)
          prior_equal += row_counts[c * 2 + 1];
      }
      int needed = int(quota) - int(total_above) - int(prior_equal);
      scalars[0] = DROP_TIES ? 0 : min(equal, unsigned(max(0, needed)));
      if (part == 0) actual[row] = DROP_TIES ? total_above : quota;
    }
    __syncthreads();
    unsigned take = scalars[0];
#endif
    if (DROP_TIES || take == 0 || take == equal) {
      for (int base = 0; base < length; base += THREADS) {
        int i = base + tx;
        bool keep = i < length && (ordered[i] > pivot ||
                                   (!DROP_TIES && take == equal && ordered[i] == pivot));
        unsigned bits = __ballot_sync(0xffffffffu, keep);
        if ((tx & 31) == 0 && i < length)
          output[i / 32] = bits;
      }
    } else {
#if SCORE_BF16
      emit_tied_mask(ordered, length, pivot, take, output);
#else
      unsigned prior = 0;
      for (int base = 0; base < length; base += THREADS) {
        int i = base + tx;
        unsigned key = i < length ? ordered[i] : 0;
        unsigned tied = i < length && key == pivot, prefix, total;
        Scan(scan_storage).ExclusiveSum(tied, prefix, total);
        bool keep =
            i < length && (key > pivot || (tied && prior + prefix < take));
        unsigned bits = __ballot_sync(0xffffffffu, keep);
        if ((tx & 31) == 0 && i < length)
          output[i / 32] = bits;
        prior += total;
        __syncthreads();
      }
#endif
    }
    // Shared buffers reused for the next row only after all local readers
    // finish.
    __syncthreads();
  }
}
extern "C" size_t state_size() { return sizeof(RadixRowState); }
extern "C" int launch_multi(const Score *p, const int *quota, unsigned *mask,
                            int rows, int n, int64_t row_stride,
                            int64_t part_stride, int parts, int chunk,
                            void *state, unsigned *counts,
                            unsigned *actual, cudaStream_t stream) {
  size_t shared = shared_bytes(chunk);
  cudaError_t e = cudaFuncSetAttribute(
      select_multi, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
  if (e != cudaSuccess)
    return int(e);
  int device, sms, active;
  if ((e = cudaGetDevice(&device)) != cudaSuccess)
    return int(e);
  if ((e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                  device)) != cudaSuccess)
    return int(e);
  if ((e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
           &active, select_multi, THREADS, shared)) != cudaSuccess)
    return int(e);
  int groups = min(rows, sms * active / parts);
  if (groups < 1)
    return int(cudaErrorInvalidConfiguration);
  if ((e = cudaMemsetAsync(state, 0, size_t(rows) * sizeof(RadixRowState),
                           stream)) != cudaSuccess)
    return int(e);
  void *args[] = {&p,           &quota, &mask,  &rows,   &n,     &row_stride,
                  &part_stride, &parts, &chunk, &groups, &state, &counts, &actual};
  return int(cudaLaunchCooperativeKernel((void *)select_multi,
                                         dim3(groups * parts), dim3(THREADS),
                                         args, shared, stream));
}

// Prepare resource limits outside timed/captured execution.
extern "C" int capacity(int chunk, int *result) {
  size_t shared = shared_bytes(chunk);
  cudaError_t e = cudaFuncSetAttribute(
      select_multi, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
  if (e != cudaSuccess)
    return int(e);
  int device, sms, active;
  if ((e = cudaGetDevice(&device)) != cudaSuccess)
    return int(e);
  if ((e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                  device)) != cudaSuccess)
    return int(e);
  if ((e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
           &active, select_multi, THREADS, shared)) != cudaSuccess)
    return int(e);
  *result = sms * active;
  return 0;
}
