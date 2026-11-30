"""Single-layer incremental allocated peak, fixed head batches."""
import argparse,gc,json,subprocess,hashlib
from pathlib import Path
import torch
from .execution_sweep import fixed_batch_config
from . import routing
from .run import source_hash
from asymsparse.engine.dispatch import get_backend
from asymsparse.engine.runtime import execute_sparse

@torch.inference_mode()
def point(n, head_batch=32):
 torch.manual_seed(217);torch.set_num_threads(8)
 q,k,v=[torch.randn(n,32,128,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
 backend=get_backend(q,prefix=0);cfg,plan=fixed_batch_config(n,head_batch)
 def run():
  router=backend.router(head_batch=head_batch,max_sequence_length=262144,cluster_k=True,mask_k_layout='clustered',prefix=0,score_dtype='bfloat16')
  state=routing.run(router,q,k,.3,memory_plan=plan)
  out=execute_sparse(q,k,v,state,cfg)
  return state,out
 for _ in range(3):
  state,out=run();torch.cuda.synchronize();del state,out
 gc.collect();torch.cuda.empty_cache()
 samples=[];hashes=[]
 for _ in range(3):
  gc.collect();torch.cuda.synchronize()
  base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
  state,out=run();torch.cuda.synchronize()
  peak=torch.cuda.max_memory_allocated();end=torch.cuda.memory_allocated()
  assert torch.isfinite(out).all()
  hashes.append(hashlib.sha256(out.cpu().view(torch.uint8).numpy().tobytes()).hexdigest())
  stores={}
  for value in state.values():
   if isinstance(value,torch.Tensor):
    st=value.untyped_storage();stores[st.data_ptr()]=st.nbytes()
  samples.append(dict(base_allocated=base,peak_allocated=peak,incremental_peak=peak-base,end_allocated=end,route_storage=sum(stores.values()),mask_bytes=state['mask'].numel()*4))
  del state,out
 assert len(set(hashes))==1
 from asymsparse.backends.sm90.compensation.k1_tail import workspace_plan
 cb,cq,_=workspace_plan(n,32,head_batch,workspace_mb=cfg['compensation_workspace_mb'],prefix=0)
 return dict(n=n,heads=32,dim=128,requested_density=.3,routing_plan=plan.as_dict(),compensation_head_batch=cb,compensation_q_chunk=cq,samples=samples,incremental_peak_bytes=max(x['incremental_peak'] for x in samples),validation='finite and identical output hash across3runs',output_hash=hashes[0])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--fixed-head-batch',type=int,choices=[8,32],default=32);args=ap.parse_args();assert not args.out.exists();args.out.parent.mkdir(parents=True,exist_ok=True)
 data=dict(protocol=dict(gpu='NVIDIA H200',dtype='bfloat16',heads=32,dim=128,head_batch=args.fixed_head_batch,compensation_head_batch=args.fixed_head_batch,compensation_workspace_mib=4096 if args.fixed_head_batch==8 else 32768,temporary_budget_mib=4096 if args.fixed_head_batch==8 else None,warmup=3,repetitions=3,scope='single-layer full fresh routing+sparse+compensation allocated peak minus readyQKV+initialized caches before route allocation; output included; excludes warmed persistent CUDAgraph/library allocations and allocator slack',source_sha256=source_hash(),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()),rows=[])
 for n in [32768,65536,131072]:
  print('MEM START',n,flush=True);r=point(n,args.fixed_head_batch);data['rows'].append(r);args.out.write_text(json.dumps(data,indent=2)+'\n');print('MEM DONE',n,r['incremental_peak_bytes']/1024**3,flush=True);torch.cuda.empty_cache()
if __name__=='__main__':main()
