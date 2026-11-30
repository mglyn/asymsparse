"""Original-order vector stores; FA3 math and packed-order LSE are unchanged."""
import hashlib
import json
from pathlib import Path

def epilogue(data):
    DATA=data
    original=(DATA/'include/flashinfer/attention/hopper/epilogue.cuh').read_text()
    expected=json.loads((Path(__file__).parent/'source.json').read_text())['epilogue_sha256']
    assert hashlib.sha256(original.encode()).hexdigest()==expected, 'FlashInfer epilogue changed; revalidate'
    source=original[original.index('template <typename Ktraits>'):original.index('}  // namespace flashinfer')]
    source=source.replace('CollectiveEpilogue','DirectEpilogue')
    source=source.replace('LayoutLseT const layout_LSE;', 'LayoutLseT const layout_LSE;\n    const int* order; int n, h;')
    source=source.replace('args.lse_ptr, args.layout_LSE};', 'args.lse_ptr, args.layout_LSE, args.order, args.n, args.h};')
    old='''    write_O<NUM_COPY_THREADS>(epilogue_params.O_ptr, gmem_tiled_copy_O, epilogue_params.layout_O,
                              select<0, 1>(TileShape_PDV{}), sO, thread_idx, qo_tile_idx,
                              qo_head_idx, qo_indptr, qo_len, write_warp_idx);'''
    assert old in source
    source=source.replace(old, '    scatter_O<false>(epilogue_params, sO, thread_idx, qo_indptr, qo_tile_idx, qo_len);')
    begin=source.index('  // Write 0 to output')
    source=source[:begin]+'''
  template <bool Zero, typename SMemO>
  CUTLASS_DEVICE void scatter_O(Params const& p, SMemO const& sO, int thread_idx,
                                int qo_indptr, int tile, int qo_len) {
    int head=qo_indptr/p.n;
    int begin=qo_indptr-head*p.n+tile*CTA_Q;
    // Each vector remains contiguous and aligned in D; only its row scatters.
    #pragma unroll
    for (int vec=thread_idx; vec<CTA_Q*(HEAD_DIM_VO/8); vec+=NUM_MMA_THREADS) {
      int row=vec/(HEAD_DIM_VO/8), col=(vec%(HEAD_DIM_VO/8))*8;
      if(row<qo_len-tile*CTA_Q) {
        int token=begin+row;
        int original=token<PREFIX ? token : p.order[int64_t(head)*(p.n-PREFIX)+token-PREFIX]+PREFIX;
        int64_t offset=(int64_t(original)*p.h+head)*HEAD_DIM_VO+col;
        if constexpr (Zero) {
          *reinterpret_cast<uint4*>(p.O_ptr+offset)=make_uint4(0,0,0,0);
        } else {
          *reinterpret_cast<uint4*>(p.O_ptr+offset)=*reinterpret_cast<const uint4*>(&sO(row,col));
        }
      }
    }
  }

  template <typename BlockCoord, typename SharedStorage>
  CUTLASS_DEVICE void store_zero(Params const& p, SharedStorage& shared_storage,
                                 int thread_idx, BlockCoord const& block_coord) {
    auto [tile, qh, kh, qi, ki, qlen, klen, batch]=block_coord;
    Tensor sO=make_tensor(make_smem_ptr(shared_storage.smem_o.data()),SmemLayoutO{});
    scatter_O<true>(p,sO,thread_idx,qi,tile,qlen);
    if(p.lse_ptr && thread_idx<qlen-tile*CTA_Q) {
      p.lse_ptr[qi+tile*CTA_Q+thread_idx]=-math::inf;
    }
  }
};
'''
    return '// Derived from FlashInfer epilogue.cuh; original BSD-3-Clause attribution follows.\n'+original[:original.index('#ifndef')]+ '\n#pragma once\n#include <flashinfer/attention/hopper/epilogue.cuh>\nnamespace flashinfer {\n'+source+'\n}\n'
