"""Pinned minimal producer patch; upstream math/kernel stay imported, not copied."""
import ctypes,hashlib,json,subprocess,fcntl
from pathlib import Path
import flashinfer
from asymsparse.paths import cache_root, find_nvcc
from .epilogue import epilogue
ROOT=Path(__file__).resolve().parent
DATA=Path(flashinfer.__file__).resolve().parent/'data'
def build(words=128, unroll=0, producer_regs=104, prefix=512):
 assert isinstance(prefix,int) and prefix>=0 and prefix%128==0
 assert words in (32,64,128)
 include=DATA/'include';hopper=include/'flashinfer/attention/hopper';original=(hopper/'sparse_mainloop.cuh').read_text()
 expected=json.loads((ROOT/'source.json').read_text())['sparse_mainloop_sha256']
 assert hashlib.sha256(original.encode()).hexdigest()==expected,'FlashInfer source changed; revalidate before building'
 source=original.replace('FLASHINFER_ATTENTION_HOPPER_SPARSE_MAINLOOP_CUH_','COROUTE_BITMASK_MAINLOOP_CUH_').replace('SparseCollectiveMainloop','BitmaskCollectiveMainloop')
 needle='IdType const* kv_indices_ptr = mainloop_params.kv_indices + kv_indptr;'
 replacement='''const auto& extra=mainloop_params.additional_params;
    int route_head=batch_idx/extra.groups, route_group=batch_idx%extra.groups;
    bool prefix=route_group<PREFIX/128;
    const unsigned* route_mask=extra.mask+(int64_t(route_head)*(extra.groups-PREFIX/128)+max(0,route_group-PREFIX/128))*extra.words;
    auto& route=shared_storage.route;
    RouteCursor cursor;
    if(!prefix)route_init(cursor,kv_len-PREFIX,extra.words,route_mask);'''
 assert source.count(needle)==1;source=source.replace(needle,replacement)
 needle='int kv_base_idx = kv_tile_idx * CTA_KV;'
 pos=source.index('auto prefetch_kv_offset');where=source.index(needle,pos)
 source=source[:where]+source[where:].replace(needle,needle+'\n      if(!prefix)route_prepare(route,cursor,route_mask,kv_base_idx,kv_len);',1)
 old='IdType page_idx = kv_indices_ptr[page_iter];'
 new='''int token=(prefix || int(page_iter)<PREFIX)?int(page_iter):route.ids[int(page_iter)-PREFIX-cursor.begin];
        IdType page_idx=token*extra.h+route_head;'''
 assert source.count(old)==1;source=source.replace(old,new)
 # This adapter uses page_size=1 and contiguous D128 vectors. Keep offsets
 # and intermediate token/head multiplication in int64 for large shapes.
 source=source.replace('mainloop_params.page_size.divmod(kv_idx_read, page_iter, entry_idx);','page_iter=kv_idx_read; entry_idx=0;')
 source=source.replace('IdType page_idx=token*extra.h+route_head;','int64_t page_idx=int64_t(token)*extra.h+route_head;')
 source=source.replace('my_kv_offset[parity] = page_idx * k_page_stride + entry_idx * k_stride_n;','my_kv_offset[parity] = page_idx * int64_t(128);')
 if unroll:
  target='CUTLASS_PRAGMA_UNROLL\n      for (int i = 0; i < size(dst); ++i)'
  assert source.count(target)==1
  source=source.replace(target,f'#pragma unroll {unroll}\n      for (int i = 0; i < size(dst); ++i)')
 entry_original=(hopper/'prefill_sm90.cuh').read_text()
 entry=entry_original[entry_original.index('template <typename CollectiveMainloop,'):entry_original.index('template <typename KernelTraits, bool LEFT_SLIDING_WINDOW, bool CAUSAL, typename Params>')]
 entry=entry.replace('PrefillWithKVCacheKernel','CoRoutePrefillKernel')
 assert producer_regs in (72,88,104)
 consumer_regs=(64512-128*producer_regs)//256
 entry=entry.replace('warpgroup_reg_dealloc<72>()',f'warpgroup_reg_dealloc<{producer_regs}>()').replace('NUM_WARPS == 12 ? 216 : 144',f'NUM_WARPS == 12 ? {consumer_regs} : 144')
 entry='// Generated from FlashInfer prefill_sm90.cuh; original BSD-3-Clause/Apache notices apply.\nnamespace flashinfer {\n'+entry+'\n}\n'
 # Absolute include roots make generated header location independent.
 import re
 source=re.sub(r'#include "([^"]+)"',lambda m:'#include "'+str((hopper/m[1]).resolve())+'"' if not m[1].startswith(('cute/','cutlass/')) else m[0],source)
 output_epilogue=epilogue(DATA)
 digest=hashlib.sha256(output_epilogue.encode()+source.encode()+entry.encode()+str((words,prefix)).encode()+Path(__file__).read_bytes())
 for p in [ROOT/'kernel.cu',ROOT/'route.cuh']:digest.update(p.read_bytes())
 # Invalidate compiled math when any imported FlashInfer header changes.
 for p in sorted((include/'flashinfer').rglob('*.cuh')):
  digest.update(str(p.relative_to(include)).encode());digest.update(p.read_bytes())
 folder=cache_root()/'sm90-compact-fa3'/digest.hexdigest()[:16];folder.mkdir(parents=True,exist_ok=True)
 (folder/'bitmask_mainloop.cuh').write_text(source)
 (folder/'entry.cuh').write_text(entry)
 (folder/'direct_epilogue.cuh').write_text(output_epilogue)
 so=folder/'kernel.so'
 with (folder/'lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if not so.exists():
   cmd=[find_nvcc(),'-std=c++17','-DNDEBUG','-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED','-O3','--use_fast_math','-lineinfo','-arch=sm_90a','--shared','-Xcompiler','-fPIC','-Xptxas=-v,-warn-spills','--expt-relaxed-constexpr','--expt-extended-lambda',f'-DDECODE_WORDS={words}',f'-DPREFIX={prefix}','-I'+str(DATA/'cccl/libcudacxx/include'),'-I'+str(DATA/'cccl/cub'),'-I'+str(DATA/'cccl/thrust'),'-I'+str(include),'-I'+str(DATA/'cutlass/include'),'-I'+str(DATA/'cutlass/tools/util/include'),'-I'+str(folder),str(ROOT/'kernel.cu'),'-o',str(so)]
   result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
   (folder/'compile.log').write_text(result.stdout)
   (folder/'source.json').write_text(json.dumps(dict(flashinfer=flashinfer.__version__,sparse_sha256=hashlib.sha256(original.encode()).hexdigest(),command=cmd),indent=2))
   if result.returncode:raise RuntimeError(result.stdout[-10000:])
 return so
if __name__=='__main__':
 import os
 print(build(int(os.environ.get('DECODE_WORDS','128')),int(os.environ.get('LOAD_UNROLL','0')),int(os.environ.get('PRODUCER_REGS','104'))))
