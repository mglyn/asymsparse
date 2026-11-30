"""Opt-in SM90 GPU numerical tests. Enable with FINEROUTE_GPU_TESTS=1 on an SM90 GPU."""
import os
import unittest
import torch
from asymsparse.engine.dispatch import get_backend
from asymsparse.backends.sm90.routing.centroid import CentroidRouter
from asymsparse.backends.sm90.routing.native_select import NativeSelector


def unpack(mask, n):
    ids=torch.arange(n,device=mask.device)
    return ((mask.long()[...,ids//32]>>(ids%32))&1).bool()


@unittest.skipUnless(os.environ.get('FINEROUTE_GPU_TESTS')=='1','requires reserved SM90 GPU')
class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(8)
        torch.manual_seed(217)
        torch.backends.cuda.matmul.allow_tf32=False

    @torch.inference_mode()
    def test_direct_output_empty_and_ragged_rows(self):
        """Original-order O and packed-order LSE have different row layouts."""
        from asymsparse.backends.sm90.sparse.adapter import CompactFA3
        n, h = 257, 2
        q, k, v = [torch.randn(n, h, 128, device='cuda', dtype=torch.bfloat16)
                   for _ in range(3)]
        order = torch.stack([torch.randperm(n, device='cuda').int() for _ in range(h)])
        bits = torch.zeros(h, 3, 9, device='cuda', dtype=torch.int64)
        # First and last Q groups attend only to K0; middle group is empty.
        bits[:, 0, 0] = 1
        bits[:, 2, 0] = 1
        mask = bits.to(torch.uint32)
        counts = torch.tensor([[1, 0, 1]] * h, device='cuda', dtype=torch.int32)
        op = CompactFA3(n, h, mask, counts, prefix=0)
        out, lse = op(q, k, v, order, return_lse=True)
        for head in range(h):
            selected = torch.cat((order[head, :128], order[head, 256:])).long()
            empty = order[head, 128:256].long()
            self.assertTrue(torch.equal(out[selected, head], v[0, head].expand(len(selected), -1)))
            self.assertEqual(int(torch.count_nonzero(out[empty, head])), 0)
            # FlashInfer math::inf is the finite sentinel 5e4.
            self.assertTrue((lse[head, 128:256] == -50000).all())
            self.assertTrue(torch.isfinite(lse[head, :128]).all())
            self.assertTrue(torch.isfinite(lse[head, 256:]).all())
        self.assertTrue(torch.equal(out, op(q, k, v, order)))

    @torch.inference_mode()
    def test_joint_graph_strided_capture_and_refresh(self):
        from asymsparse.backends.sm90.routing.cluster_q import cluster_qk, clear_graph_cache

        for prefix in (0, 512):
            q, k = [torch.randn(1025 + prefix, 3, 128, device='cuda',
                                dtype=torch.bfloat16) for _ in range(2)]
            qv, kv = q[prefix:].permute(1, 0, 2), k[prefix:].permute(1, 0, 2)
            clear_graph_cache()
            contiguous = cluster_qk(qv.contiguous(), kv.contiguous())
            clear_graph_cache()
            captured = cluster_qk(qv, kv)
            for got, want in zip(captured, contiguous):
                self.assertTrue(torch.equal(got, want))
            saved = tuple(t.clone() for t in captured)
            q.normal_()
            k.normal_()
            refreshed = cluster_qk(qv, kv)
            contiguous_refresh = cluster_qk(qv.contiguous(), kv.contiguous())
            for got, want in zip(refreshed, contiguous_refresh):
                self.assertTrue(torch.equal(got, want))
            for got, want in zip(captured, saved):
                self.assertTrue(torch.equal(got, want), 'refresh overwrote retained permutation')
        clear_graph_cache()

    @torch.inference_mode()
    def test_borrowed_selector_output_is_not_retained(self):
        import gc
        import weakref
        scores = torch.randn(5, 129, device='cuda', dtype=torch.bfloat16)
        partials = scores[:, None].expand(5, 2, 129)
        quotas = torch.full((5,), 32, device='cuda', dtype=torch.int32)
        output = torch.empty((5, 5), device='cuda', dtype=torch.uint32)
        ref = weakref.ref(output)
        selector = NativeSelector(partials, quotas, output=output,
                                  tie_policy='drop', retain_output=False)
        selector(partials, quotas, output=output)
        del output
        gc.collect()
        self.assertIsNone(ref())
        with self.assertRaisesRegex(ValueError, 'explicit output'):
            selector(partials, quotas)

    def test_signed_ties_and_partial_word(self):
        for n in [137,4099]:
            score=torch.randint(-3,4,(3,n),device='cuda').float()
            quotas=torch.tensor([0,n//3,n],device='cuda',dtype=torch.int32)
            partials=score[:,None,:].expand(3,2,n)
            got=unpack(NativeSelector(partials,quotas)(partials,quotas),n)
            for row in range(3):
                want=torch.zeros(n,device='cuda',dtype=torch.bool)
                want[torch.argsort(score[row],descending=True,stable=True)[:int(quotas[row])]]=True
                self.assertTrue(torch.equal(got[row],want))

    @torch.inference_mode()
    def test_exact_and_compensated_outputs(self):
        for prefix in [0,512]:
            for n in [1024,1040]:
                q,k,v=[torch.randn(n,2,128,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
                backend=get_backend(q,prefix=prefix)
                router=CentroidRouter(cluster_k=True,mask_k_layout='clustered',prefix=prefix)
                for budget in [1., .8 if prefix else .3]:
                    state=router.refresh(q,k,budget=budget,rebuild_q=True)
                    for order in [state['q'],state['k']]:
                        self.assertTrue(torch.equal(order.long().sort(-1).values,torch.arange(n-prefix,device='cuda').expand(2,-1)))
                    sk,sv=backend.pack_kv(k,v,state['k'],prefix=prefix)
                    out,lse=backend.sparse(n,2,state['mask'],state['compact_counts'],prefix=prefix)(q,sk,sv,state['q'],return_lse=True)
                    exact=torch.empty_like(q,dtype=torch.float32);comp=torch.empty_like(exact)
                    for head in range(2):
                        if prefix:
                            logits=q[:prefix,head].float()@sk[:,head].float().T/(128**.5)
                            exact[:prefix,head]=logits.softmax(-1)@sv[:,head].float()
                            comp[:prefix,head]=exact[:prefix,head]
                        tokens=torch.arange(n-prefix,device='cuda')
                        for group in range(state['mask'].shape[1]):
                            ids=state['q'][head,group*128:(group+1)*128].long()+prefix
                            chosen=unpack(state['mask'][head,group],n-prefix)
                            self.assertEqual(int(chosen.sum())+prefix,int(state['compact_counts'][head,group]))
                            selected=torch.cat((torch.ones(prefix,device='cuda',dtype=torch.bool),chosen))
                            logits=q[ids,head].float()@sk[selected,head].float().T/(128**.5)
                            vals=sv[selected,head].float()
                            exact[ids,head]=logits.softmax(-1)@vals
                            keys=[];values=[];counts=[]
                            for b in range(0,n-prefix,128):
                                ix=tokens[b:b+128][~chosen[b:b+128]]+prefix
                                if len(ix):
                                    keys.append(sk[ix,head].float().mean(0).bfloat16().float())
                                    values.append(sv[ix,head].float().mean(0).bfloat16().float());counts.append(len(ix))
                            if keys:
                                approx=q[ids,head].float()@torch.stack(keys).T/(128**.5)+torch.tensor(counts,device='cuda').float().log()
                                comp[ids,head]=torch.cat((logits,approx),-1).softmax(-1)@torch.cat((vals,torch.stack(values)),0)
                            else:comp[ids,head]=exact[ids,head]
                    # Compensation updates its output buffer in place. Preserve the
                    # exact result so both stages are checked independently.
                    exact_out=out.clone()
                    corrected=backend.compensate(q,sk,sv,out,lse,state,kv_reordered=True,workspace_mb=16)
                    self.assertEqual(corrected.data_ptr(),out.data_ptr())
                    for got,want in [(exact_out,exact),(corrected,comp)]:
                        self.assertTrue(bool(got.isfinite().all()))
                        error=float((got.float()-want).norm()/want.norm())
                        self.assertLess(error,.01,(prefix,n,budget,error))

    @torch.inference_mode()
    def test_shared_budget_and_in_place_mask(self):
        from asymsparse.engine.memory import plan_routing, mask_storage_bytes
        from asymsparse.engine.runtime import execute_sparse
        from asymsparse.backends.sm90.compensation.k1_tail import workspace_plan
        for prefix in [0,512]:
            n,h = 4096+prefix,4
            q,k,v = [torch.randn(n,h,128,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
            router = CentroidRouter(cluster_k=True, mask_k_layout='clustered', prefix=prefix)
            state = router.refresh(q,k,budget=.3,rebuild_q=True)
            saved = state['mask'].clone()
            pointer = state['mask'].data_ptr()
            reference = execute_sparse(q,k,v,state,dict(compensation_workspace_mb=16))
            # Routing scratch is internally fixed; user limit applies to compensation.
            cfg = dict(extra_memory_budget_mb=.1, guidance_head_batch=4)
            plan = plan_routing(tuple(q.shape),prefix,cfg,[state],state)
            self.assertEqual(plan.head_batch,4)
            self.assertEqual(plan.q_chunk,32)
            bounded = router.refresh(q,k,budget=.3,previous=state,rebuild_q=False,memory_plan=plan)
            self.assertEqual(bounded['mask'].data_ptr(),pointer)
            self.assertTrue(torch.equal(saved,bounded['mask']))
            self.assertLessEqual(len(router.selectors),2)
            self.assertTrue(all(s.output is None for s in router.selectors.values()))
            actual = execute_sparse(q,k,v,bounded,cfg,resident_mask_bytes=mask_storage_bytes([bounded]))
            self.assertLess(float((actual.float()-reference.float()).norm()/reference.float().norm()),.001)
            from asymsparse.engine.memory import compensation_config
            tail_cfg = compensation_config(cfg,bounded)
            batch,chunk,bytes_used = workspace_plan(n,h,workspace_mb=tail_cfg['compensation_workspace_mb'],prefix=prefix)
            self.assertLessEqual(bytes_used,.1*1024**2)
            self.assertLess(chunk,32)
            # Changing the budget also overwrites the same final storage.
            again = router.refresh(q,k,budget=.5,previous=bounded,memory_plan=plan)
            self.assertEqual(again['mask'].data_ptr(),pointer)

    @torch.inference_mode()
    def test_bf16_cooperative_repeated_ties(self):
        # Multiple histogram writers must finish before the CTA leader signals
        # the inter-CTA barrier. Vary row offsets to stress concentrated bins.
        torch.manual_seed(217)
        rows, n = 65, 75089
        scores = (torch.randn(rows, n, device='cuda') * .2 +
                  torch.arange(rows, device='cuda')[:, None] / 3).bfloat16()
        quotas = torch.full((rows,), n // 7, device='cuda', dtype=torch.int32)
        partials = scores[:, None, :].expand(rows, 2, n)
        selector = NativeSelector(partials, quotas)
        expected = torch.zeros_like(scores, dtype=torch.bool)
        expected.scatter_(1, torch.argsort(scores.float(), descending=True, stable=True)[:, :n//7], True)
        for _ in range(20):
            self.assertTrue(torch.equal(unpack(selector(partials, quotas), n), expected))

    @torch.inference_mode()
    def test_bf16_native_signed_ties_and_direct_output(self):
        for n in [137,4099,40001,75089]:
            scores=(torch.randint(-31,32,(4,n),device='cuda').float()/13).bfloat16()
            scores[1].fill_(-.25)
            scores[2,:8]=torch.tensor([0.,-0.,0.,-0.,1.e-38,-1.e-38,1.e30,-1.e30],device='cuda').bfloat16()
            quotas=torch.tensor([0,n//3,n//2,n],device='cuda',dtype=torch.int32)
            partials=scores[:,None,:].expand(4,2,n)
            target=torch.empty(4,(n+31)//32,device='cuda',dtype=torch.uint32)
            selector=NativeSelector(partials,quotas,output=target)
            self.assertNotEqual(selector.backend,'generic')
            got=selector(partials,quotas,output=target)
            self.assertEqual(got.data_ptr(),target.data_ptr())
            bits=unpack(got,n)
            for row in range(4):
                expected=torch.zeros(n,device='cuda',dtype=torch.bool)
                expected[torch.argsort(scores[row].float(),descending=True,stable=True)[:int(quotas[row])]]=True
                self.assertTrue(torch.equal(bits[row],expected),(n,row))
        with self.assertRaises(ValueError):
            NativeSelector(torch.zeros(4,2,137,device='cuda',dtype=torch.bfloat16),quotas)

    @torch.inference_mode()
    def test_drop_boundary_actual_counts(self):
        for n in [137,4099,40001,75089,262145]:
            x=torch.randint(-31,32,(4,n),device='cuda').bfloat16()
            x[1].fill_(1)
            quotas=torch.tensor([0,n//3,n//2,n],device='cuda',dtype=torch.int32)
            p=x[:,None,:].expand(4,2,n)
            selector=NativeSelector(p,quotas,tie_policy='drop')
            for repeat in range(3):
                bits=unpack(selector(p,quotas),n)
                self.assertTrue(torch.equal(bits.sum(1).int(),selector.actual))
                for row in range(4):
                    quota=int(quotas[row])
                    expected=(torch.ones_like(x[row],dtype=torch.bool) if quota==n else
                              torch.zeros_like(x[row],dtype=torch.bool) if quota==0 else
                              x[row]>torch.sort(x[row],descending=True).values[quota-1])
                    self.assertTrue(torch.equal(bits[row],expected),(n,row))

    @torch.inference_mode()
    def test_drop_routing_sparse_compensation(self):
        from asymsparse.engine.runtime import execute_sparse
        for prefix in [0,512]:
            n,h=4096+prefix,2
            q,k,v=[torch.randn(n,h,128,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
            router=CentroidRouter(cluster_k=True,mask_k_layout='clustered',prefix=prefix,score_dtype='bfloat16')
            state=router.refresh(q,k,budget=.3,rebuild_q=True)
            counts=unpack(state['mask'],n-prefix).sum(-1).int()
            self.assertTrue(torch.equal(state['compact_counts'],counts+prefix))
            self.assertTrue(torch.equal(state['counts'],(counts+127)//128))
            self.assertLessEqual(int(state['pairs']),int(h*n*n*.3))
            out=execute_sparse(q,k,v,state,dict(compensation_workspace_mb=16))
            self.assertTrue(bool(torch.isfinite(out).all()))
            pointer=state['mask'].data_ptr()
            saved=state['mask'].clone()
            state=router.refresh(q,k,budget=.3,previous=state,rebuild_q=False)
            self.assertEqual(pointer,state['mask'].data_ptr())
            self.assertTrue(torch.equal(saved,state['mask']))
            # Uniform keys: every score ties, so zero suffix keys are selected.
            k.zero_()
            state=router.refresh(q,k,budget=.3,previous=state,rebuild_q=False)
            self.assertTrue(bool((state['compact_counts']==prefix).all()))
            out=execute_sparse(q,k,v,state,dict(compensation_workspace_mb=16))
            self.assertTrue(bool(torch.isfinite(out).all()))
            expected=v.float().mean(0).expand_as(out)
            self.assertLess(float((out.float()-expected).abs().max()),.004)

    @torch.inference_mode()
    def test_aligned_key_padding_is_not_selected(self):
        from asymsparse.backends.sm90.sparse.kv_layout import pack_key_suffix
        from asymsparse.engine.memory import plan_routing
        n,h,prefix=4611,2,512
        q=torch.ones(n,h,128,device='cuda',dtype=torch.bfloat16)
        k=-q
        router=CentroidRouter(cluster_k=True,mask_k_layout='clustered',prefix=prefix,score_dtype='bfloat16')
        plan=plan_routing(tuple(q.shape),prefix,dict(extra_memory_budget_mb=1,guidance_score_dtype='bfloat16'))
        for budget in [.3,1.]:
            state=router.refresh(q,k,budget=budget,rebuild_q=True,memory_plan=plan)
            packed=pack_key_suffix(k,state['k'],0,h,prefix=prefix,alignment=8)
            self.assertTrue(bool((packed[:,:n-prefix]==-1).all()))
            self.assertTrue(bool((packed[:,n-prefix:]==0).all()))
            # Negative real scores; zero padded columns would outrank all of
            # them if erroneously exposed to radix selection.
            expected=n if budget==1. else prefix
            self.assertTrue(bool((state['compact_counts']==expected).all()))
            self.assertEqual(state['mask'].shape[-1],(n-prefix+31)//32)

if __name__=='__main__':unittest.main()
