"""Validate sumV aggregation independently, then compare real-dump chain."""
import os
import unittest
import torch
import triton
from asymsparse.backends.sm90.compensation.moments_wgmma import direct as baseline
def candidate(*args, **kwargs):
    return baseline(*args, SUM_V=True, **kwargs)


@torch.inference_mode()
def check_producer():
    torch.set_num_threads(8)
    torch.manual_seed(218)
    records = []
    for prefix in [0,512]:
        for nv in [1,33,129,8193]:
            n,h = prefix+nv,5
            g,w = triton.cdiv(nv,128),triton.cdiv(nv,32)
            k,v=[torch.randn(n,h,128,device='cuda',dtype=torch.bfloat16) for _ in range(2)]
            mask=torch.randint(-(2**31),2**31-1,(h,g,w),device='cuda',dtype=torch.int32)
            mask[0]=0;mask[1]=-1
            for q0 in sorted(set([0,g//2])):
                cap=min(g-q0,17)
                for h0,hb in [(0,3),(3,2)]:
                    km,vm,rk,rv=[torch.empty((hb,cap,g,128),device='cuda',dtype=k.dtype) for _ in range(4)]
                    count,rc=[torch.empty((hb,cap,g),device='cuda',dtype=torch.int32) for _ in range(2)]
                    baseline(n,h,prefix,hb,CAP=cap)(k,v,mask,rk,rv,rc,h0,q0)
                    candidate(n,h,prefix,hb,CAP=cap)(k,v,mask,km,vm,count,h0,q0)
                    assert torch.equal(km,rk) and torch.equal(count,rc)
                    errors=[]
                    for bh in range(hb):
                        ids=torch.arange(g*128,device='cuda')
                        words=mask[h0+bh,q0:q0+cap][:,torch.clamp(ids//32,max=w-1)]
                        omitted=((words>>(ids%32)[None,:])&1)==0
                        omitted &= (ids<nv)[None,:]
                        weights=omitted.reshape(cap,g,128).permute(1,0,2).double()
                        data=torch.zeros(g*128,128,device='cuda',dtype=torch.float64)
                        data[:nv]=v[prefix:,h0+bh].double()
                        oracle=torch.bmm(weights,data.reshape(g,128,128)).permute(1,0,2)
                        assert torch.equal(count[bh],omitted.reshape(cap,g,128).sum(-1).int())
                        expected=oracle.to(torch.bfloat16)
                        err=((vm[bh].float()-expected.float()).norm()/expected.float().norm().clamp_min(1e-30)).item()
                        assert torch.isfinite(vm[bh]).all() and err<1e-4
                        assert torch.equal(vm[bh][count[bh]==0],torch.zeros_like(vm[bh][count[bh]==0]))
                        errors.append(err)
                    records.append(dict(prefix=prefix,nv=nv,q0=q0,h0=h0,cap=cap,meanK_count_bitexact=True,sumV_vs_rounded_fp64=max(errors)))
    print('producer cases',len(records),'max error',max(x['sumV_vs_rounded_fp64'] for x in records),flush=True)


@unittest.skipUnless(os.environ.get("FINEROUTE_GPU_TESTS") == "1", "requires reserved SM90 GPU")
class SumValueMomentsTests(unittest.TestCase):
    def test_sum_v_against_fp64_and_mean_k(self):
        check_producer()
