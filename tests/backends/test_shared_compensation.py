"""Shared compensation: ragged masks and online merge versus FP64 oracle."""
import os
import unittest
import torch
import triton as tr
from asymsparse.backends.sm90.compensation.shared import compensate as new


@torch.inference_mode()
def gate():
    torch.manual_seed(219)
    results=[]
    for prefix,nv in [(0,1),(0,129),(512,257),(512,8193)]:
        n,h=prefix+nv,3
        g,w=tr.cdiv(nv,128),tr.cdiv(nv,32)
        q,k,v=[torch.randn(n,h,128,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
        base=torch.randn_like(q)
        lse=torch.randn(h,n,device='cuda')+8
        order=torch.stack([torch.randperm(nv,device='cuda',dtype=torch.int32) for _ in range(h)])
        for mode in ['random','full','empty']:
            bits=torch.randint(-(2**31),2**31-1,(h,g,w),device='cuda',dtype=torch.int32)
            if mode=='full':bits.fill_(-1)
            if mode=='empty':bits.zero_()
            # Deliberately leave invalid high bits set: implementation must mask them.
            state=dict(q=order,mask=bits.view(torch.uint32),prefix=prefix,mask_k_layout='clustered')
            out=new(q,k,v,base.clone(),lse,state,head_batch=2,kv_reordered=True)
            ref=base.double().clone()
            ids=torch.arange(nv,device='cuda')
            keep=((bits.long()[:,:,ids//32]>>(ids%32))&1).bool()
            lengths=torch.arange(g,device='cuda').mul(-128).add(nv).clamp(max=128)
            for head in range(h):
                km=torch.stack([x.double().mean(0) for x in k[prefix:,head].split(128)])
                vm=torch.stack([x.double().mean(0) for x in v[prefix:,head].split(128)])
                # The actual kernel rounds representatives to BF16 once.
                km,vm=km.to(torch.bfloat16).double(),vm.to(torch.bfloat16).double()
                for group in range(g):
                    rows=torch.arange(group*128,min((group+1)*128,nv),device='cuda')
                    original=order[head,rows].long()+prefix
                    count=torch.stack([(~x).sum() for x in keep[head,group].split(128)])
                    logits=q[original,head].double()@km.T/(128**.5)+count.double().log()[None]
                    joined=torch.cat([lse[head,rows+prefix,None].double()*torch.log(torch.tensor(2.,device='cuda',dtype=torch.float64)),logits],1)
                    weights=joined.softmax(1)
                    ref[original,head]=weights[:,:1]*base[original,head].double()+weights[:,1:]@vm
            err=float((out.double()-ref).norm()/ref.norm())
            assert err<.006 and torch.isfinite(out).all(),(prefix,nv,mode,err)
            assert torch.equal(out[:prefix],base[:prefix])
            if mode=='full':assert torch.equal(out,base)
            row=dict(prefix=prefix,nv=nv,mode=mode,relative_l2=err)
            print(row,flush=True);results.append(row)
    return results


@unittest.skipUnless(os.environ.get("FINEROUTE_GPU_TESTS")=="1", "requires reserved SM90 GPU")
class SharedCompensationTests(unittest.TestCase):
    def test_fp64_oracle_boundaries(self):
        gate()

    @torch.inference_mode()
    def test_fused_pack_means_and_merge(self):
        from asymsparse.backends.sm90.sparse.kv_layout import pack_kv, pack_kv_with_means
        from asymsparse.backends.sm90.compensation.shared import _means

        torch.manual_seed(217)
        for prefix, nv in [(0, 1), (0, 129), (512, 257), (512, 1025)]:
            n, heads = prefix + nv, 3
            q, k, v = [torch.randn(n, heads, 128, device='cuda', dtype=torch.bfloat16)
                       for _ in range(3)]
            order = torch.stack([torch.randperm(nv, device='cuda', dtype=torch.int32)
                                 for _ in range(heads)])
            pk, pv = pack_kv(k, v, order, prefix=prefix)
            fk, fv, means = pack_kv_with_means(k, v, order, prefix=prefix)
            self.assertTrue(torch.equal(pk, fk) and torch.equal(pv, fv))
            self.assertTrue(torch.equal(fk[:prefix], k[:prefix]))
            groups = tr.cdiv(nv, 128)
            km, vm = [torch.empty_like(x) for x in means]
            _means[(groups, heads)](pk, pv, km, vm, n, heads, groups, prefix, 0, num_warps=4)
            self.assertTrue(torch.equal(km, means[0]) and torch.equal(vm, means[1]))
            mask = torch.randint(-(2**31), 2**31-1, (heads, groups, tr.cdiv(nv, 32)),
                                 device='cuda', dtype=torch.int32).view(torch.uint32)
            state = dict(q=order, mask=mask, prefix=prefix, mask_k_layout='clustered')
            base = torch.randn_like(q)
            lse = torch.randn(heads, n, device='cuda') + 8
            reference = new(q, pk, pv, base.clone(), lse, state, kv_reordered=True)
            actual = new(q, fk, fv, base.clone(), lse, state, kv_reordered=True, means=means)
            self.assertTrue(torch.equal(reference, actual))
            # Supplied means must match this call's shape and dtype.
            with self.assertRaises(ValueError):
                new(q, fk, fv, base.clone(), lse, state, kv_reordered=True,
                    means=(means[0].float(), means[1]))
