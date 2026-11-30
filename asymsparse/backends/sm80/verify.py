"""Reserved-GPU V5 SM80 routing, sparse/LSE and shared compensation gate."""
import argparse
import json
from pathlib import Path
import torch
from . import ops
from asymsparse.engine.runtime import execute_sparse
from asymsparse.backends.tests.test_shared_compensation import gate, SharedCompensationTests

@torch.inference_mode()
def verify():
    torch.manual_seed(217)
    rows = []
    for n,h,budget in [(4099,3,.3),(8193,3,.15),(15426,56,.3)]:
        q,k,v=[torch.randn(n,h,128,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
        router=ops.router(cluster_k=True,mask_k_layout='clustered',grouping_algorithm='v5')
        state=router.refresh(q,k,budget=budget,rebuild_q=True)
        pk,pv=ops.pack_kv(k,v,state['k'])
        out,lse=ops.sparse(n,h,state['mask'],state['compact_counts'])(q,pk,pv,state['q'],return_lse=True)
        ids=torch.arange(n-512,device='cuda')
        errors=[]
        for head in [0,h-1]:
            for group in [0,(n-513)//128]:
                qi=state['q'][head,group*128:min((group+1)*128,n-512)].long()+512
                selected=((state['mask'][head,group].long()[ids//32]>>(ids%32))&1).bool()
                ki=torch.cat([torch.arange(512,device='cuda'),ids[selected]+512])
                logits=q[qi,head].float()@pk[ki,head].float().T/(128**.5)
                ref=logits.softmax(-1)@pv[ki,head].float()
                err=float((out[qi,head].float()-ref).norm()/ref.norm())
                expected=logits.logsumexp(-1)/torch.log(torch.tensor(2.,device='cuda'))
                got=lse[head,512+group*128:512+group*128+len(qi)]
                assert err<.008,(n,head,group,err)
                assert (got-expected).abs().max()<.002
                errors.append(err)
        cfg={'compensation_algorithm':'shared'}
        combined=execute_sparse(q,k,v,state,cfg)
        assert torch.isfinite(combined).all()
        state2=router.refresh(q,k,budget=budget,previous=state,rebuild_q=False)
        assert torch.equal(state['q'],state2['q'])
        row=dict(n=n,h=h,budget=budget,sparse_relative_l2_max=max(errors))
        rows.append(row);print(row,flush=True)
    gate()
    SharedCompensationTests().test_fused_pack_means_and_merge()
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--out')
    args=parser.parse_args()
    result=verify()
    if args.config:
        from asymsparse.models.minimax_h3.prime import prime_from_config
        prime_from_config(args.config)
        print('H3 configured dense/refresh/reuse integration passed', flush=True)
    if args.out:Path(args.out).write_text(json.dumps(result,indent=2)+'\n')
