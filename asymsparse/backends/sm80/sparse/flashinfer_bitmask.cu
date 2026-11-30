// Copyright (c) 2023 FlashInfer team. Apache-2.0.
// Adapted SinglePrefillWithKVCacheDevice/load_q/write_o and K/V load layout.
// CoRoute additions: bounded bitmask decoder, fused Q/O mapping, two-row load unroll.
// Source provenance and license: see flashinfer_bitmask-source.json and THIRD_PARTY_LICENSE.
// Apache-2.0; K/V load layout adapted from FlashInfer produce_kv.
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <cstdint>
constexpr int DECODE_WORDS = 128;
struct RouteState {
 int ids[DECODE_WORDS*32+64];
 int scan[5];
 int consumed, available, next_word, words, total;
};
__device__ __forceinline__ void route_init(RouteState* s, const unsigned* mask, int words) {
 int tid=threadIdx.x+32*threadIdx.y, lane=tid%32, warp=tid/32;
 int count=0;
 for(int i=tid;i<words;i+=128) count+=__popc(mask[i]);
 #pragma unroll
 for(int d=16;d;d/=2) count+=__shfl_down_sync(0xffffffff,count,d);
 if(lane==0)s->scan[warp]=count;
 __syncthreads();
 if(tid==0){s->total=512+s->scan[0]+s->scan[1]+s->scan[2]+s->scan[3];s->words=words;s->consumed=0;s->available=0;s->next_word=0;}
 __syncthreads();
}
// Called cooperatively only by the K producer. The V producer reuses the same tile IDs.
__device__ __forceinline__ void route_prepare(RouteState* s,const unsigned* mask,int logical) {
 int tid=threadIdx.x+32*threadIdx.y,lane=tid%32,warp=tid/32;
 if(logical<512 || logical>=s->total)return;
 while(logical-512+64>s->consumed+s->available && s->next_word<s->words){
  int used=logical-512-s->consumed;
  int carry=s->available-used;
  int saved=tid<carry?s->ids[used+tid]:0;
  __syncthreads();
  if(tid<carry)s->ids[tid]=saved;
  int wi=s->next_word+tid;
  unsigned bits=(tid<DECODE_WORDS && wi<s->words)?mask[wi]:0;
  int count=__popc(bits),sum=count;
  #pragma unroll
  for(int d=1;d<32;d*=2){int other=__shfl_up_sync(0xffffffff,sum,d);if(lane>=d)sum+=other;}
  if(lane==31)s->scan[warp]=sum;
  __syncthreads();
  int off=0;
  #pragma unroll
  for(int w=0;w<4;w++)if(w<warp)off+=s->scan[w];
  int pos=carry+off+sum-count;
  while(bits){int bit=__ffs(bits)-1;s->ids[pos++]=512+wi*32+bit;bits&=bits-1;}
  __syncthreads();
  if(tid==0){s->consumed+=used;s->available=carry+s->scan[0]+s->scan[1]+s->scan[2]+s->scan[3];s->next_word+=DECODE_WORDS;}
  __syncthreads();
 }
}
namespace flashinfer {
template<bool produce_v, SharedMemFillMode fill_mode,typename KTraits>
__device__ __forceinline__ void sparse_produce_kv(smem_t<KTraits::SWIZZLE_MODE_KV> smem,
 uint32_t* smem_offset,typename KTraits::DTypeKV** base,uint32_t stride_n,uint32_t logical,
 uint32_t length,dim3 tid,RouteState* route,const unsigned* mask){
 static_assert(KTraits::CTA_TILE_KV==64 && KTraits::NUM_THREADS==128);
 using T=typename KTraits::DTypeKV;
 if constexpr(!produce_v)route_prepare(route,mask,logical);
 constexpr int STRIDE=produce_v?KTraits::UPCAST_STRIDE_V:KTraits::UPCAST_STRIDE_K;
 int local=tid.y*4+tid.x/8;
 #pragma unroll 2
 for(int i=0;i<4;i++){
  uint32_t index=logical+local+i*16;
  bool valid=index<length;
  int physical=index<512?index:(valid?route->ids[index-512-route->consumed]:0);
  T* ptr=*base+int64_t(physical)*stride_n+(tid.x%8)*8;
  #pragma unroll
  for(int j=0;j<2;j++){
   smem.template load_128b_async<fill_mode>(*smem_offset,ptr,valid);
   *smem_offset=smem.template advance_offset_by_column<8>(*smem_offset,j);ptr+=64;
  }
  *smem_offset=smem.template advance_offset_by_row<16,STRIDE>(*smem_offset)-16;
 }
 *smem_offset-=64*STRIDE;
}
}

namespace flashinfer {
template <typename KTraits>
__device__ __forceinline__ void load_q_global_smem_routed(
    uint32_t packed_offset, const uint32_t qo_upper_bound, typename KTraits::DTypeQ* q_ptr_base,
    const uint32_t q_stride_n, const uint32_t q_stride_h, const uint_fastdiv group_size,
    smem_t<KTraits::SWIZZLE_MODE_Q>* q_smem, const dim3 tid = threadIdx, const int* order = nullptr) {
  using DTypeQ = typename KTraits::DTypeQ;
  constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q;
  const uint32_t lane_idx = tid.x, warp_idx_x = get_warp_idx_q<KTraits>(tid.y);

  if (get_warp_idx_kv<KTraits>(tid.z) == 0) {
    uint32_t q_smem_offset_w = q_smem->template get_permuted_offset<UPCAST_STRIDE_Q>(
        warp_idx_x * KTraits::NUM_MMA_Q * 16 + lane_idx / 8, lane_idx % 8);

#pragma unroll
    for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
      for (uint32_t j = 0; j < 2 * 2; ++j) {
        uint32_t q, r;
        group_size.divmod(packed_offset + lane_idx / 8 + mma_q * 16 + j * 4, q, r);
        const uint32_t q_idx = q;
        q = order && q>=512 && q<qo_upper_bound ? 512+order[q-512] : q;
        DTypeQ* q_ptr =
            q_ptr_base + int64_t(q) * q_stride_n + r * q_stride_h + (lane_idx % 8) * upcast_size<DTypeQ>();
#pragma unroll
        for (uint32_t mma_do = 0; mma_do < KTraits::NUM_MMA_D_QK / 4; ++mma_do) {
          // load q fragment from gmem to smem
          q_smem->template load_128b_async<SharedMemFillMode::kNoFill>(q_smem_offset_w, q_ptr,
                                                                       q_idx < qo_upper_bound);
          q_smem_offset_w = q_smem->template advance_offset_by_column<8>(q_smem_offset_w, mma_do);
          q_ptr += 8 * upcast_size<DTypeQ>();
        }
        q_smem_offset_w =
            q_smem->template advance_offset_by_row<4, UPCAST_STRIDE_Q>(q_smem_offset_w) -
            2 * KTraits::NUM_MMA_D_QK;
      }
    }
  }
}

template <typename KTraits>
__device__ __forceinline__ void write_o_reg_gmem_routed(
    float (*o_frag)[KTraits::NUM_MMA_D_VO_TILE][8], smem_t<KTraits::SWIZZLE_MODE_Q>* o_smem,
    typename KTraits::DTypeO* o_ptr_base, const uint32_t o_packed_idx_base,
    const uint32_t qo_upper_bound, const uint32_t o_stride_n, const uint32_t o_stride_h,
    const uint_fastdiv group_size, const dim3 tid = threadIdx, const int* order = nullptr) {
  using DTypeO = typename KTraits::DTypeO;
  constexpr uint32_t UPCAST_STRIDE_O = KTraits::UPCAST_STRIDE_O;
  const uint32_t warp_idx_x = get_warp_idx_q<KTraits>(tid.y);
  const uint32_t lane_idx = tid.x;

  if constexpr (sizeof(DTypeO) == 4) {
#pragma unroll
    for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        uint32_t q, r;
        group_size.divmod(o_packed_idx_base + lane_idx / 4 + mma_q * 16 + j * 8, q, r);
        const uint32_t o_idx = q;
          q = order && q>=512 && q<qo_upper_bound ? 512+order[q-512] : q;
#pragma unroll
        for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_VO_TILE; ++mma_d) {
          if (o_idx < qo_upper_bound) {
            *reinterpret_cast<float2*>(o_ptr_base + int64_t(q) * o_stride_n + r * o_stride_h + mma_d * 16 +
                                       (lane_idx % 4) * 2) =
                *reinterpret_cast<float2*>(&o_frag[mma_q][mma_d][j * 2]);
            *reinterpret_cast<float2*>(o_ptr_base + int64_t(q) * o_stride_n + r * o_stride_h + mma_d * 16 +
                                       8 + (lane_idx % 4) * 2) =
                *reinterpret_cast<float2*>(&o_frag[mma_q][mma_d][4 + j * 2]);
          }
        }
      }
    }
  } else {
    if (get_warp_idx_kv<KTraits>(tid.z) == 0) {
#pragma unroll
      for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
        for (uint32_t mma_d = 0; mma_d < KTraits::NUM_MMA_D_VO_TILE; ++mma_d) {
          uint32_t o_frag_f16[8 / 2];
          vec_cast<DTypeO, float>::cast<8>((DTypeO*)o_frag_f16, o_frag[mma_q][mma_d]);

#ifdef FLASHINFER_STMATRIX_M8N8X4_ENABLED
          uint32_t o_smem_offset_w = o_smem->template get_permuted_offset<UPCAST_STRIDE_O>(
              (warp_idx_x * KTraits::NUM_MMA_Q + mma_q) * 16 + lane_idx % 16,
              mma_d * 2 + lane_idx / 16);
          o_smem->stmatrix_m8n8x4(o_smem_offset_w, o_frag_f16);
#else
          uint32_t o_smem_offset_w = o_smem->template get_permuted_offset<UPCAST_STRIDE_O>(
              (warp_idx_x * KTraits::NUM_MMA_Q + mma_q) * 16 + lane_idx / 4, mma_d * 2);
          ((uint32_t*)(o_smem->base + o_smem_offset_w))[lane_idx % 4] = o_frag_f16[0];
          ((uint32_t*)(o_smem->base + o_smem_offset_w + 8 * UPCAST_STRIDE_O))[lane_idx % 4] =
              o_frag_f16[1];
          ((uint32_t*)(o_smem->base + (o_smem_offset_w ^ 0x1)))[lane_idx % 4] = o_frag_f16[2];
          ((uint32_t*)(o_smem->base + (o_smem_offset_w ^ 0x1) +
                       8 * UPCAST_STRIDE_O))[lane_idx % 4] = o_frag_f16[3];
#endif
        }
      }

      uint32_t o_smem_offset_w = o_smem->template get_permuted_offset<UPCAST_STRIDE_O>(
          warp_idx_x * KTraits::NUM_MMA_Q * 16 + lane_idx / 8, lane_idx % 8);

#pragma unroll
      for (uint32_t mma_q = 0; mma_q < KTraits::NUM_MMA_Q; ++mma_q) {
#pragma unroll
        for (uint32_t j = 0; j < 2 * 2; ++j) {
          uint32_t q, r;
          group_size.divmod(o_packed_idx_base + lane_idx / 8 + mma_q * 16 + j * 4, q, r);
          const uint32_t o_idx = q;
          q = order && q>=512 && q<qo_upper_bound ? 512+order[q-512] : q;
          DTypeO* o_ptr =
              o_ptr_base + int64_t(q) * o_stride_n + r * o_stride_h + (lane_idx % 8) * upcast_size<DTypeO>();
#pragma unroll
          for (uint32_t mma_do = 0; mma_do < KTraits::NUM_MMA_D_VO_TILE / 4; ++mma_do) {
            if (o_idx < qo_upper_bound) {
              o_smem->store_128b(o_smem_offset_w, o_ptr);
            }
            o_ptr += 8 * upcast_size<DTypeO>();
            o_smem_offset_w = o_smem->template advance_offset_by_column<8>(o_smem_offset_w, mma_do);
          }
          o_smem_offset_w =
              o_smem->template advance_offset_by_row<4, UPCAST_STRIDE_O>(o_smem_offset_w) -
              2 * KTraits::NUM_MMA_D_VO_TILE;
        }
      }
    }
  }
}

template <typename KTraits, typename Params, typename SmemStorage>
__device__ __forceinline__ void SparsePrefillDevice(
    const Params params, SmemStorage& smem_storage, const dim3 tid = threadIdx,
    const uint32_t bx = blockIdx.x, const uint32_t chunk_idx = blockIdx.y,
    const uint32_t kv_head_idx = blockIdx.z, const uint32_t num_chunks = gridDim.y,
    const uint32_t num_kv_heads = gridDim.z, RouteState* route = nullptr, const unsigned* mask = nullptr, const int* order = nullptr) {
  using DTypeQ = typename Params::DTypeQ;
#if (__CUDA_ARCH__ < 800)
  if constexpr (std::is_same_v<DTypeQ, nv_bfloat16>) {
    FLASHINFER_RUNTIME_ASSERT("Prefill kernels do not support bf16 on sm75.");
  } else {
#endif
    using DTypeKV = typename Params::DTypeKV;
    using DTypeO = typename Params::DTypeO;
    using DTypeQKAccum = typename KTraits::DTypeQKAccum;
    using AttentionVariant = typename KTraits::AttentionVariant;
    [[maybe_unused]] constexpr uint32_t NUM_MMA_Q = KTraits::NUM_MMA_Q;
    [[maybe_unused]] constexpr uint32_t NUM_MMA_KV = KTraits::NUM_MMA_KV;
    [[maybe_unused]] constexpr uint32_t NUM_MMA_D_QK = KTraits::NUM_MMA_D_QK;
    [[maybe_unused]] constexpr uint32_t NUM_MMA_D_VO = KTraits::NUM_MMA_D_VO;
    [[maybe_unused]] constexpr uint32_t HEAD_DIM_QK = KTraits::HEAD_DIM_QK;
    [[maybe_unused]] constexpr uint32_t HEAD_DIM_VO = KTraits::HEAD_DIM_VO;
    [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_Q = KTraits::UPCAST_STRIDE_Q;
    [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_K = KTraits::UPCAST_STRIDE_K;
    [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_V = KTraits::UPCAST_STRIDE_V;
    [[maybe_unused]] constexpr uint32_t UPCAST_STRIDE_O = KTraits::UPCAST_STRIDE_O;
    [[maybe_unused]] constexpr uint32_t CTA_TILE_Q = KTraits::CTA_TILE_Q;
    [[maybe_unused]] constexpr uint32_t CTA_TILE_KV = KTraits::CTA_TILE_KV;
    [[maybe_unused]] constexpr uint32_t NUM_WARPS_Q = KTraits::NUM_WARPS_Q;
    [[maybe_unused]] constexpr uint32_t NUM_WARPS_KV = KTraits::NUM_WARPS_KV;
    [[maybe_unused]] constexpr SwizzleMode SWIZZLE_MODE_Q = KTraits::SWIZZLE_MODE_Q;
    [[maybe_unused]] constexpr SwizzleMode SWIZZLE_MODE_KV = KTraits::SWIZZLE_MODE_KV;
    [[maybe_unused]] constexpr uint32_t KV_THR_LAYOUT_ROW = KTraits::KV_THR_LAYOUT_ROW;
    [[maybe_unused]] constexpr uint32_t KV_THR_LAYOUT_COL = KTraits::KV_THR_LAYOUT_COL;
    [[maybe_unused]] constexpr MaskMode MASK_MODE = KTraits::MASK_MODE;

    DTypeQ* q = params.q;
    DTypeKV* k = params.k;
    DTypeKV* v = params.v;
    DTypeO* o = params.o;
    float* lse = params.lse;
    const uint32_t qo_len = params.qo_len;
    const uint32_t kv_len = params.kv_len;
    const bool partition_kv = params.partition_kv;
    const uint32_t q_stride_n = params.q_stride_n;
    const uint32_t q_stride_h = params.q_stride_h;
    const uint32_t k_stride_n = params.k_stride_n;
    const uint32_t k_stride_h = params.k_stride_h;
    const uint32_t v_stride_n = params.v_stride_n;
    const uint32_t v_stride_h = params.v_stride_h;
    const uint_fastdiv& group_size = params.group_size;

    uint8_t* maybe_k_cache_sf = nullptr;
    if constexpr (has_maybe_k_cache_sf_v<Params>) {
      maybe_k_cache_sf = params.maybe_k_cache_sf;
    }
    uint8_t* maybe_v_cache_sf = nullptr;
    if constexpr (has_maybe_v_cache_sf_v<Params>) {
      maybe_v_cache_sf = params.maybe_v_cache_sf;
    }

    static_assert(sizeof(DTypeQ) == 2);
    const uint32_t lane_idx = tid.x, warp_idx = get_warp_idx<KTraits>(tid.y, tid.z);
    const uint32_t num_qo_heads = num_kv_heads * group_size;

    const uint32_t max_chunk_size = partition_kv ? ceil_div(kv_len, num_chunks) : kv_len;
    const uint32_t chunk_start = partition_kv ? chunk_idx * max_chunk_size : 0;
    const uint32_t chunk_end =
        partition_kv ? min((chunk_idx + 1) * max_chunk_size, kv_len) : kv_len;
    const uint32_t chunk_size = chunk_end - chunk_start;

    auto block = cg::this_thread_block();
    auto smem = reinterpret_cast<uint8_t*>(&smem_storage);
    AttentionVariant variant(params, /*batch_idx=*/0, smem);
    const uint32_t window_left = variant.window_left;

    DTypeQKAccum s_frag[NUM_MMA_Q][NUM_MMA_KV][8];
    constexpr uint32_t O_FRAG_D = KTraits::USE_SINGLE_PREFILL_SOFTMAX_VO_SPLIT
                                      ? KTraits::NUM_MMA_D_VO_PER_WARP
                                      : KTraits::NUM_MMA_D_VO_TILE;
    alignas(16) float o_frag[NUM_MMA_Q][O_FRAG_D][8];
    [[maybe_unused]] float o_scale[NUM_MMA_Q][2];
    DTypeQKAccum m[NUM_MMA_Q][2];
    float d[NUM_MMA_Q][2];
    constexpr uint32_t LOCAL_ROPE_FREQ_ROWS =
        (KTraits::POS_ENCODING_MODE == PosEncodingMode::kRoPELlama &&
         !KTraits::USE_SHARED_ROPE_FREQ)
            ? (NUM_MMA_D_QK / 2)
            : 1;
    alignas(16) float local_rope_freq[LOCAL_ROPE_FREQ_ROWS][4];
    float(*rope_freq)[4] = local_rope_freq;
    if constexpr (KTraits::POS_ENCODING_MODE == PosEncodingMode::kRoPELlama) {
      const float rope_rcp_scale = params.rope_rcp_scale;
      const float rope_rcp_theta = params.rope_rcp_theta;
      if constexpr (KTraits::USE_SHARED_ROPE_FREQ) {
        init_shared_rope_freq<KTraits>(smem_storage.rope_freq_smem, rope_rcp_scale, rope_rcp_theta,
                                       tid);
        rope_freq = smem_storage.rope_freq_smem[lane_idx % 4];
      } else {
        init_rope_freq<KTraits>(local_rope_freq, rope_rcp_scale, rope_rcp_theta, tid.x);
      }
    }

    // cooperative fetch q fragment from gmem to reg
    const uint32_t qo_packed_idx_base =
        (bx * NUM_WARPS_Q + get_warp_idx_q<KTraits>(tid.y)) * NUM_MMA_Q * 16;
    smem_t<SWIZZLE_MODE_Q> qo_smem(smem_storage.q_smem);
    const uint32_t o_stride_n = num_qo_heads * HEAD_DIM_VO, o_stride_h = HEAD_DIM_VO;
    DTypeQ* q_ptr_base = q + (kv_head_idx * group_size) * q_stride_h;
    DTypeO* o_ptr_base = partition_kv
                             ? o + chunk_idx * o_stride_n + (kv_head_idx * group_size) * o_stride_h
                             : o + (kv_head_idx * group_size) * o_stride_h;

#pragma unroll 1
    for (uint32_t d_tile = 0;
         d_tile < (KTraits::USE_SINGLE_PREFILL_SOFTMAX_VO_SPLIT ? 1u : KTraits::NUM_D_VO_TILES);
         ++d_tile) {
      [[maybe_unused]] const uint32_t d_base = d_tile * KTraits::NUM_MMA_D_VO_TILE;
      if constexpr (KTraits::USE_SINGLE_PREFILL_SOFTMAX_VO_SPLIT) {
#pragma unroll
        for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
#pragma unroll
          for (uint32_t local_d = 0; local_d < KTraits::NUM_MMA_D_VO_PER_WARP; ++local_d) {
#pragma unroll
            for (uint32_t reg = 0; reg < 8; ++reg) o_frag[mma_q][local_d][reg] = 0.f;
          }
#pragma unroll
          for (uint32_t j = 0; j < 2; ++j) {
            m[mma_q][j] = DTypeQKAccum(-math::inf);
            d[mma_q][j] = 0.f;
          }
        }
      } else {
        init_states<KTraits>(variant, o_frag, m, d);
      }
      uint32_t q_smem_offset_r = qo_smem.template get_permuted_offset<UPCAST_STRIDE_Q>(
          get_warp_idx_q<KTraits>(tid.y) * NUM_MMA_Q * 16 + lane_idx % 16, lane_idx / 16);
      load_q_global_smem_routed<KTraits>(qo_packed_idx_base, qo_len, q_ptr_base, q_stride_n, q_stride_h,
                                  group_size, &qo_smem, tid, order);

      cp_async::commit_group();
      if constexpr (KTraits::POS_ENCODING_MODE == PosEncodingMode::kRoPELlama) {
        cp_async::wait_group<0>();
        block.sync();
        q_smem_inplace_apply_rotary<KTraits>(qo_packed_idx_base, qo_len, kv_len, group_size,
                                             &qo_smem, &q_smem_offset_r, rope_freq, tid);
        block.sync();
      }

      // K/V-shared path: V is loaded into k_smem (time-shared); v_smem is a [1] stub.
      smem_t<SWIZZLE_MODE_KV> k_smem(smem_storage.k_smem),
          v_smem(KTraits::USE_KV_SHARED_SMEM ? smem_storage.k_smem : smem_storage.v_smem);

      const uint32_t num_iterations = ceil_div(
          MASK_MODE == MaskMode::kCausal
              ? min(chunk_size, sub_if_greater_or_zero(
                                    kv_len - qo_len + ceil_div(((bx + 1) * CTA_TILE_Q), group_size),
                                    chunk_start))
              : chunk_size,
          CTA_TILE_KV);

      const uint32_t window_iteration =
          ceil_div(sub_if_greater_or_zero(kv_len + ceil_div((bx + 1) * CTA_TILE_Q, group_size),
                                          qo_len + window_left + chunk_start),
                   CTA_TILE_KV);

      const uint32_t mask_iteration =
          (MASK_MODE == MaskMode::kCausal
               ? min(chunk_size,
                     sub_if_greater_or_zero(
                         kv_len + ceil_div((bx * CTA_TILE_Q), group_size) - qo_len, chunk_start))
               : chunk_size) /
          CTA_TILE_KV;

      constexpr uint32_t fp4_pack = is_fp4_type_v<DTypeKV> ? 2 : 1;
      DTypeKV* k_ptr = k + kv_head_idx * k_stride_h;
      DTypeKV* v_ptr = v + kv_head_idx * v_stride_h;

      uint32_t k_smem_offset_r = k_smem.template get_permuted_offset<UPCAST_STRIDE_K>(
                   get_warp_idx_kv<KTraits>(tid.z) * NUM_MMA_KV * 16 + 8 * (lane_idx / 16) +
                       lane_idx % 8,
                   (lane_idx % 16) / 8),
               v_smem_offset_r = v_smem.template get_permuted_offset<UPCAST_STRIDE_V>(
                   get_warp_idx_kv<KTraits>(tid.z) * NUM_MMA_KV * 16 + lane_idx % 16,
                   lane_idx / 16),
               k_smem_offset_w = k_smem.template get_permuted_offset<UPCAST_STRIDE_K>(
                   warp_idx * KV_THR_LAYOUT_ROW + lane_idx / KV_THR_LAYOUT_COL,
                   lane_idx % KV_THR_LAYOUT_COL),
               v_smem_offset_w = v_smem.template get_permuted_offset<UPCAST_STRIDE_V>(
                   warp_idx * KV_THR_LAYOUT_ROW + lane_idx / KV_THR_LAYOUT_COL,
                   lane_idx % KV_THR_LAYOUT_COL);
      // For single prefill, the absolute KV base is just chunk_start (no kv_indptr offset).
      const uint32_t kv_abs_base = chunk_start;
      sparse_produce_kv<false, SharedMemFillMode::kNoFill, KTraits>(k_smem, &k_smem_offset_w, &k_ptr,
                                                             k_stride_n, 0, chunk_size, tid, route, mask);
      produce_kv_sf<false, KTraits>(&smem_storage, maybe_k_cache_sf, kv_abs_base, kv_head_idx,
                                    k_stride_n, k_stride_h, 0, chunk_size, warp_idx, lane_idx);
      cp_async::commit_group();
      if constexpr (!KTraits::USE_KV_SHARED_SMEM) {
        // Shared K/V: don't preload V(0) (it would clobber K(0)); V(0) is loaded
        // inside iter 0 after Q.K^T.
        sparse_produce_kv<true, SharedMemFillMode::kFillZero, KTraits>(v_smem, &v_smem_offset_w, &v_ptr,
                                                                v_stride_n, 0, chunk_size, tid, route, mask);
        produce_kv_sf<true, KTraits>(&smem_storage, maybe_v_cache_sf, kv_abs_base, kv_head_idx,
                                     v_stride_n, v_stride_h, 0, chunk_size, warp_idx, lane_idx);
        cp_async::commit_group();
      }

#pragma unroll 1
      for (uint32_t iter = 0; iter < num_iterations; ++iter) {
        // Shared K/V serializes loads (no K/V prefetch overlap) -> drain fully.
        if constexpr (KTraits::USE_KV_SHARED_SMEM) {
          cp_async::wait_group<0>();
        } else {
          cp_async::wait_group<1>();
        }
        block.sync();

        uint32_t kv_idx_base =
            chunk_start + (iter * NUM_WARPS_KV + get_warp_idx_kv<KTraits>(tid.z)) * NUM_MMA_KV * 16;

        if constexpr (KTraits::POS_ENCODING_MODE == PosEncodingMode::kRoPELlama &&
                      !is_fp4_type_v<DTypeKV>) {
          k_smem_inplace_apply_rotary<KTraits>(chunk_start + iter * CTA_TILE_KV, &k_smem,
                                               &k_smem_offset_r, rope_freq, tid);
          block.sync();
        }

        // compute attention score
        if constexpr (KTraits::POS_ENCODING_MODE == PosEncodingMode::kRoPELlama &&
                      is_fp4_type_v<DTypeKV>) {
          compute_qk_fp4_rope<KTraits>(
              &qo_smem, &q_smem_offset_r, &k_smem, &k_smem_offset_r,
              smem_storage.k_sf_smem_ptr(get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                                         16 * KTraits::NUM_MMA_D_QK),
              lane_idx, kv_idx_base, rope_freq, s_frag);
        } else {
          compute_qk<KTraits>(
              &qo_smem, &q_smem_offset_r, &k_smem, &k_smem_offset_r,
              smem_storage.k_sf_smem_ptr(get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                                         16 * KTraits::NUM_MMA_D_QK),
              lane_idx, s_frag);
        }
        logits_transform<KTraits>(params, variant, /*batch_idx=*/0, qo_packed_idx_base, kv_idx_base,
                                  qo_len, kv_len, chunk_end, group_size, s_frag, tid, kv_head_idx);

        // apply mask
        if (MASK_MODE == MaskMode::kCustom || (iter >= mask_iteration || iter < window_iteration)) {
          logits_mask<KTraits>(params, variant, /*batch_idx=*/0, qo_packed_idx_base, kv_idx_base,
                               qo_len, kv_len, chunk_end, group_size, s_frag, tid, kv_head_idx);
        }

        // compute m,d states in online softmax
        if constexpr (KTraits::USE_SINGLE_PREFILL_SOFTMAX_VO_SPLIT) {
          vosplit_softmax_store_p<KTraits>(variant, s_frag, m, d, o_scale, &smem_storage,
                                           get_warp_idx_kv<KTraits>(tid.z),
                                           get_warp_idx_q<KTraits>(tid.y), lane_idx);
        } else {
          update_mdo_states<KTraits>(variant, s_frag, o_frag, m, d);
        }

        block.sync();
        if constexpr (KTraits::USE_KV_SHARED_SMEM) {
          // Load V(iter) into k_smem (time-shared) now that Q.K^T is done.
          sparse_produce_kv<true, SharedMemFillMode::kFillZero, KTraits>(
              v_smem, &v_smem_offset_w, &v_ptr, v_stride_n, iter * CTA_TILE_KV, chunk_size, tid, route, mask);
          cp_async::commit_group();
          cp_async::wait_group<0>();
        } else {
          sparse_produce_kv<false, SharedMemFillMode::kNoFill, KTraits>(
              k_smem, &k_smem_offset_w, &k_ptr, k_stride_n, (iter + 1) * CTA_TILE_KV, chunk_size,
              tid, route, mask);
          produce_kv_sf<false, KTraits>(&smem_storage, maybe_k_cache_sf, kv_abs_base, kv_head_idx,
                                        k_stride_n, k_stride_h, (iter + 1) * CTA_TILE_KV,
                                        chunk_size, warp_idx, lane_idx);
          cp_async::commit_group();
          cp_async::wait_group<1>();
        }
        block.sync();

        // compute sfm*v
        if constexpr (KTraits::USE_SINGLE_PREFILL_SOFTMAX_VO_SPLIT) {
          const uint32_t warp_vo_base =
              get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_D_VO_PER_WARP;
          vosplit_compute_pv<KTraits>(&smem_storage, o_frag, o_scale, warp_vo_base,
                                      get_warp_idx_q<KTraits>(tid.y), lane_idx);
        } else {
          compute_sfm_v<KTraits>(
              &v_smem, &v_smem_offset_r,
              smem_storage.v_sf_smem_ptr(get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_KV *
                                         16 * KTraits::NUM_MMA_D_VO),
              lane_idx, s_frag, o_frag, d, d_base);
        }

        block.sync();
        if constexpr (KTraits::USE_KV_SHARED_SMEM) {
          // K(iter+1) goes into the shared buffer only after sfm*v consumed V(iter).
          sparse_produce_kv<false, SharedMemFillMode::kNoFill, KTraits>(
              k_smem, &k_smem_offset_w, &k_ptr, k_stride_n, (iter + 1) * CTA_TILE_KV, chunk_size,
              tid, route, mask);
          cp_async::commit_group();
        } else {
          sparse_produce_kv<true, SharedMemFillMode::kFillZero, KTraits>(
              v_smem, &v_smem_offset_w, &v_ptr, v_stride_n, (iter + 1) * CTA_TILE_KV, chunk_size,
              tid, route, mask);
          produce_kv_sf<true, KTraits>(&smem_storage, maybe_v_cache_sf, kv_abs_base, kv_head_idx,
                                       v_stride_n, v_stride_h, (iter + 1) * CTA_TILE_KV, chunk_size,
                                       warp_idx, lane_idx);
          cp_async::commit_group();
        }
      }
      cp_async::wait_group<0>();
      block.sync();

      finalize_m<KTraits>(variant, m);

      if constexpr (KTraits::USE_SINGLE_PREFILL_SOFTMAX_VO_SPLIT) {
        vosplit_write_o<KTraits>(o_frag, d, o_ptr_base, qo_packed_idx_base, qo_len,
                                 partition_kv ? num_chunks * o_stride_n : o_stride_n, o_stride_h,
                                 get_warp_idx_kv<KTraits>(tid.z) * KTraits::NUM_MMA_D_VO_PER_WARP,
                                 group_size, lane_idx);
      } else {
        // threadblock synchronization
        threadblock_sync_mdo_states<KTraits>(o_frag, &smem_storage, m, d, warp_idx, lane_idx, tid);

        // transform output
        transform_output<KTraits, Params>(params, variant, o_frag, m, d, /*batch_idx=*/0, chunk_idx,
                                          qo_packed_idx_base, warp_idx, lane_idx, kv_head_idx,
                                          group_size);

        // write back (o_ptr_base offset to this VO tile's columns: d_base mma * 16 elems)
        write_o_reg_gmem_routed<KTraits>(o_frag, &qo_smem, o_ptr_base + d_base * 16, qo_packed_idx_base,
                                  qo_len,
                                  /*o_stride_n=*/
                                  partition_kv ? num_chunks * o_stride_n : o_stride_n,
                                  /*o_stride_h=*/o_stride_h, group_size, tid, order);
      }

      // write lse (identical across VO tiles; redundant rewrite on later tiles is harmless)
      if constexpr (variant.use_softmax) {
        if (lse != nullptr || partition_kv) {
          if (get_warp_idx_kv<KTraits>(tid.z) == 0) {
#pragma unroll
            for (uint32_t mma_q = 0; mma_q < NUM_MMA_Q; ++mma_q) {
#pragma unroll
              for (uint32_t j = 0; j < 2; ++j) {
                uint32_t q, r;
                group_size.divmod(qo_packed_idx_base + lane_idx / 4 + j * 8 + mma_q * 16, q, r);
                const uint32_t qo_head_idx = kv_head_idx * group_size + r;
                const uint32_t qo_idx = q;
                if (qo_idx < qo_len) {
                  if (partition_kv) {
                    lse[(qo_idx * num_chunks + chunk_idx) * num_qo_heads + qo_head_idx] =
                        math::ptx_log2(d[mma_q][j]) + float(m[mma_q][j]);
                  } else {
                    lse[qo_idx * num_qo_heads + qo_head_idx] =
                        math::ptx_log2(d[mma_q][j]) + float(m[mma_q][j]);
                  }
                }
              }
            }
          }
        }
      }
      block.sync();
    }  // d_tile (split-D over VO) loop
#if (__CUDA_ARCH__ < 800)
  }
#endif
}


}
using namespace flashinfer;
using Params=SinglePrefillParams<nv_bfloat16,nv_bfloat16,nv_bfloat16>;
using KT=KernelTraits<MaskMode::kNone,128,2,4,8,8,4,1,PosEncodingMode::kNone,nv_bfloat16,nv_bfloat16,nv_bfloat16,float,int32_t,DefaultAttention<false,false,false,false>>;
struct Storage {KT::SharedStorage attention;RouteState route;};
__global__ __launch_bounds__(128) void route_attention(Params p,const unsigned* mask,int words,int groups,const int* order){
 extern __shared__ __align__(16) unsigned char shared[];
 auto& s=*reinterpret_cast<Storage*>(shared);
 const unsigned* row=mask+(int64_t(blockIdx.z)*groups+blockIdx.x/1)*words;
 route_init(&s.route,row,words);p.kv_len=s.route.total;
 SparsePrefillDevice<KT>(p,s.attention,threadIdx,blockIdx.x+4,0,blockIdx.z,1,gridDim.z,&s.route,row,order?order+int64_t(blockIdx.z)*(p.qo_len-512):nullptr);
}
__global__ __launch_bounds__(128) void reference_attention(Params p){
 extern __shared__ __align__(16) unsigned char shared[];
 auto& s=*reinterpret_cast<KT::SharedStorage*>(shared);
 SinglePrefillWithKVCacheDevice<KT>(p,s);
}
extern "C" int resources(int* out){cudaFuncSetAttribute(route_attention,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage));cudaFuncAttributes a;cudaFuncGetAttributes(&a,route_attention);out[0]=a.numRegs;out[1]=a.localSizeBytes;out[2]=sizeof(Storage);int blocks=0;cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,route_attention,128,sizeof(Storage));out[3]=blocks;return 0;}

static int launch_fused(void* q,void* k,void* v,void* o,const void* mask,const void* order,int n,int h,int mode,unsigned long long stream,float* lse){
 Params p;p.q=(nv_bfloat16*)q;p.k=(nv_bfloat16*)k;p.v=(nv_bfloat16*)v;p.o=(nv_bfloat16*)o;
 p.lse=lse;
 p.group_size=uint_fastdiv(1);p.qo_len=n;p.kv_len=n;p.num_qo_heads=h;p.num_kv_heads=h;
 p.q_stride_n=p.k_stride_n=p.v_stride_n=h*128;p.q_stride_h=p.k_stride_h=p.v_stride_h=128;
 p.head_dim=128;p.window_left=-1;p.sm_scale=1.f/sqrtf(128.f);p.partition_kv=false;
 auto st=(cudaStream_t)stream;int groups=(n-512+127)/128,words=(n-512+31)/32;
 cudaFuncSetAttribute(reference_attention,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(KT::SharedStorage));
 if(mode==0 || mode==1)reference_attention<<<dim3(mode==0?(n+127)/128:4,1,h),dim3(32,4,1),sizeof(KT::SharedStorage),st>>>(p);
 if(mode==1 || mode==2){cudaFuncSetAttribute(route_attention,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage));route_attention<<<dim3(groups*1,1,h),dim3(32,4,1),sizeof(Storage),st>>>(p,(const unsigned*)mask,words,groups,(const int*)order);}
 return (int)cudaGetLastError();
}

// Optional LSE is log2, NH in packed Q order (O is scattered to original Q).
// Keep the original ABI and identical device kernel for the stable no-LSE path.
extern "C" int run_fused(void* q,void* k,void* v,void* o,const void* mask,const void* order,int n,int h,int mode,unsigned long long stream){
 return launch_fused(q,k,v,o,mask,order,n,h,mode,stream,nullptr);
}
extern "C" int run_fused_lse(void* q,void* k,void* v,void* o,const void* mask,const void* order,int n,int h,int mode,unsigned long long stream,void* lse){
 return launch_fused(q,k,v,o,mask,order,n,h,mode,stream,(float*)lse);
}
