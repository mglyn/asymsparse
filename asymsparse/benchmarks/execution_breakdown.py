"""Fig4b: full FineRoute versus prepared execution-only block-sparse backends."""
import argparse,json,subprocess
from pathlib import Path
import torch
from .run import measure,profile,source_hash
from . import routing,sparse,compensation
from asymsparse.engine.dispatch import get_backend
from asymsparse.engine.memory import plan_routing,compensation_config
from asymsparse.engine.runtime import execute_sparse

@torch.inference_mode()
def point(n, fixed_head_batch=None):
 import flashinfer
 from cudnn.block_sparse_attention import block_sparse_attention_forward
 torch.manual_seed(217);h=32;d=128;budget=.3
 q,k,v=[torch.randn(n,h,d,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
 backend=get_backend(q,prefix=0)
 cfg=dict(extra_memory_budget_mb=4096,guidance_head_batch=4,guidance_score_dtype='bfloat16')
 plan=plan_routing(tuple(q.shape),0,cfg)
 if fixed_head_batch:
  from .execution_sweep import fixed_batch_config
  cfg,plan=fixed_batch_config(n,fixed_head_batch)
 router=backend.router(head_batch=cfg['guidance_head_batch'],max_sequence_length=262144,cluster_k=True,mask_k_layout='clustered',prefix=0,score_dtype='bfloat16')
 state=routing.run(router,q,k,budget,memory_plan=plan)
 ecfg=compensation_config(cfg,state)
 def route(phase=None):return routing.run(router,q,k,budget,memory_plan=plan,previous=state,phase=phase)
 sk,sv,exact,lse=sparse.run(backend,q,k,v,state)
 scratch=exact.clone()
 def comp(phase=None):return compensation.run(backend,q,sk,sv,scratch,lse,state,ecfg['compensation_head_batch'],ecfg['compensation_workspace_mb'],phase)
 result=comp(); ref=execute_sparse(q,k,v,state,ecfg)
 assert torch.equal(result,ref) and torch.isfinite(ref).all()
 del result,ref
 def full():
  route();return execute_sparse(q,k,v,state,ecfg)
 stages={}
 for name,fn,prep in [('routing',route,lambda:None),('sparse',lambda phase=None:sparse.run(backend,q,k,v,state,phase),lambda:None),('compensation',comp,lambda:scratch.copy_(exact))]:
  stages[name]=measure(fn,3,12,prep)
  stages[name]['subphases']=profile(fn,3,prep)
 stages['full']=measure(full,3,12)
 density=float(state['compact_counts'].double().mean()/n)
 # Baselines receive one identical coarse mask, prepared outside timed execution.
 nb=n//64;ng=n//128;count=round(nb*budget)
 index=torch.rand(h,ng,nb,device='cuda').topk(count,dim=-1).indices.sort(dim=-1).values.to(torch.int32)
 mask=torch.zeros(h,ng,nb,device='cuda',dtype=torch.bool).scatter_(-1,index.long(),True)
 qs=torch.full((h,ng),128,device='cuda',dtype=torch.int32)
 ks=torch.full((h,nb),64,device='cuda',dtype=torch.int32)
 wrapper=flashinfer.VariableBlockSparseAttentionWrapper(torch.empty(128*1024**2,device='cuda',dtype=torch.uint8),backend='fa3')
 wrapper.plan(mask,qs,ks,h,h,d,q_data_type=q.dtype,kv_data_type=q.dtype)
 qh,kh,vh=[x.permute(1,0,2).contiguous() for x in (q,k,v)]
 ix=index.repeat_interleave(2,dim=1)[None].contiguous()
 def fi():return wrapper.run(qh,kh,vh)
 def cd():return block_sparse_attention_forward(qh[None],kh[None],vh[None],ix,sparse_block_size=64,layout='bhsd')['o_tensor'][0]
 a=fi();b=cd();err=float((a.float()-b.float()).norm()/a.float().norm())
 assert torch.isfinite(b).all() and err<.02,err
 baselines={name:measure(fn,3,12) for name,fn in [('FlashInfer FA3',fi),('cuDNN BSA',cd)]}
 winner=min(baselines,key=lambda key:baselines[key]['cuda']['median_ms'])
 return dict(n=n,heads=h,dim=d,requested_density=budget,actual_density=density,baseline_density=count/nb,stages=stages,baselines=baselines,winner=winner,baseline_relative_l2=err,validation='baseline pair relative L2<.02; FineRoute finite and bit-exact engine composition',memory_plan=state.get('memory_plan'))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--lengths',nargs='+',type=int,default=[16384,32768,65536,131072]);ap.add_argument('--fixed-head-batch',type=int,choices=[8,32]);args=ap.parse_args()
 assert not args.out.exists();args.out.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8)
 data=dict(protocol=dict(gpu='NVIDIA H200',dtype='bfloat16',seed=217,warmup=3,repetitions=12,temporary_mib=None if args.fixed_head_batch==32 else 4096,fixed_head_batch=args.fixed_head_batch,scope='synthetic operator cost, not equal accuracy; FineRoute Q128/K1 vs preplanned random Q128/K64 baseline',commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256=source_hash()),rows=[])
 for n in args.lengths:
  print('START',n,flush=True);r=point(n,args.fixed_head_batch);data['rows'].append(r);args.out.write_text(json.dumps(data,indent=2)+'\n');print('DONE',n,r['winner'],{k:v['cuda']['median_ms'] for k,v in r['stages'].items()},flush=True);torch.cuda.empty_cache()
if __name__=='__main__':main()
