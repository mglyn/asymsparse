"""Three routing/compensation modes: time and single-layer extra peak memory."""
import argparse,gc,json,subprocess,time
from pathlib import Path
import torch
from .execution_sweep import fixed_batch_config
from .run import distribution,source_hash
from . import routing
from asymsparse.engine.dispatch import get_backend
from asymsparse.engine.runtime import execute_sparse

@torch.inference_mode()
def point(n):
 torch.manual_seed(217);h=32;d=128
 q,k,v=[torch.randn(n,h,d,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
 backend=get_backend(q,prefix=0);cfg,plan=fixed_batch_config(n,8)
 def make_router():return backend.router(head_batch=8,max_sequence_length=262144,cluster_k=True,mask_k_layout='clustered',prefix=0,score_dtype='bfloat16')
 router=make_router();state=routing.run(router,q,k,.3,memory_plan=plan)
 def call(mode):
  nonlocal state
  if mode=='dense':return backend.dense(q,k,v)
  if mode=='fresh':state=routing.run(router,q,k,.3,memory_plan=plan,previous=state)
  return execute_sparse(q,k,v,state,cfg,use_tail=mode!='reuse_no_comp')
 modes=['fresh','reuse','reuse_no_comp'];names=['dense']+modes
 a=call('reuse');b=call('fresh');assert torch.equal(a,b) and torch.isfinite(a).all()
 c=call('reuse_no_comp');assert torch.isfinite(c).all();del a,b,c
 for _ in range(3):
  for name in names:
   out=call(name);del out
 torch.cuda.synchronize();samples={key:[] for key in names};wall={key:[] for key in names}
 for i in range(12):
  for name in names[i%4:]+names[:i%4]:
   torch.cuda.synchronize();start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
   t=time.perf_counter();start.record();out=call(name);end.record();end.synchronize()
   samples[name].append(start.elapsed_time(end));wall[name].append(1000*(time.perf_counter()-t));del out
 stages={key:dict(cuda=distribution(samples[key]),wall=distribution(wall[key]),samples_cuda_ms=samples[key],samples_wall_ms=wall[key]) for key in names}
 density=float(state['compact_counts'].double().mean()/n)
 del state,router;gc.collect();torch.cuda.empty_cache()
 mem={}
 for mode in modes:
  ms=[]
  for _ in range(3):
   gc.collect();torch.cuda.synchronize();base=torch.cuda.memory_allocated()
   router=make_router();state=routing.run(router,q,k,.3,memory_plan=plan)
   torch.cuda.synchronize();resident=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
   out=call(mode);torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()
   assert torch.isfinite(out).all()
   ms.append(dict(base_allocated_bytes=base,resident_with_route_bytes=resident,peak_allocated_bytes=peak,incremental_peak_bytes=peak-base,route_mask_bytes=state['mask'].numel()*4))
   del out,state,router
  mem[mode]=dict(samples=ms,incremental_peak_bytes=max(x['incremental_peak_bytes'] for x in ms))
 return dict(n=n,heads=h,dim=d,requested_density=.3,actual_density=density,head_batch=8,stages=stages,speedup={m:stages['dense']['cuda']['median_ms']/stages[m]['cuda']['median_ms'] for m in modes},memory=mem,validation='fresh/reuse bitexact; all finite')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();assert not args.out.exists();args.out.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8)
 data=dict(protocol=dict(gpu='NVIDIA H200',dtype='bfloat16',heads=32,dim=128,head_batch=8,temporary_payload_mib=4096,budget=.3,seed=217,warmup=3,repetitions=12,memory_repetitions=3,memory_scope='single layer maxallocated minus readyQKV/initialized caches before route allocation;cachedroute included;preptransients excluded forreuse;outputincluded;warmedgraphs/library/allocator slack excluded',source_sha256=source_hash(),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()),rows=[])
 for n in [32768,65536,131072]:
  print('START',n,flush=True);r=point(n);data['rows'].append(r);args.out.write_text(json.dumps(data,indent=2)+'\n');print('DONE',n,r['speedup'],{m:v['incremental_peak_bytes']/1024**3 for m,v in r['memory'].items()},flush=True);torch.cuda.empty_cache()
if __name__=='__main__':main()
