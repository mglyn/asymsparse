"""Selection boundaries and bounded-cache lifetime, independent of clustering."""
import os
import unittest
import torch
from asymsparse.backends.sm90.routing.centroid import CentroidRouter
from asymsparse.backends.sm90.routing.workspace import RoutingMemoryPlan, fixed_routing_plan

@unittest.skipUnless(os.environ.get('FINEROUTE_GPU_TESTS') == '1', 'requires reserved SM90 GPU')
class RoutingWorkspaceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_chunked_rows_ragged_heads_and_repeated_budget(self):
        for prefix in (0,512):
            n,h=8195+prefix,3;m=n-prefix;g=(m+127)//128
            torch.manual_seed(217)
            q,k=[torch.randn(n,h,128,device='cuda',dtype=torch.bfloat16) for _ in range(2)]
            for layout in ('original','clustered'):
                router=CentroidRouter(cluster_k=True,mask_k_layout=layout,prefix=prefix)
                order=torch.arange(m,device='cuda',dtype=torch.int32).flip(0).repeat(h,1)
                state=dict(shape=tuple(q.shape),prefix=prefix,q=order,k=order,
                           mask_k_layout=layout,mask=torch.empty(h,g,(m+31)//32,device='cuda',dtype=torch.uint32))
                plan=RoutingMemoryPlan(512*2**20,state['mask'].nbytes,2,17,2*17*((m+7)//8*8)*2)
                ptr=state['mask'].data_ptr()
                for budget in (.15,.3,1.,.15):
                    full=router.refresh(q,k,budget=budget,previous=state)
                    expected=full['mask'].clone();counts=full['compact_counts'].clone()
                    actual=router.refresh(q,k,budget=budget,previous=state,memory_plan=plan)
                    self.assertTrue(torch.equal(expected,actual['mask']))
                    self.assertTrue(torch.equal(counts,actual['compact_counts']))
                    self.assertEqual(actual['mask'].data_ptr(),ptr)
                    self.assertLessEqual(len(router.selectors),2)
                # New values must not reuse scores; output storage stays fixed.
                q.neg_()
                changed=router.refresh(q,k,budget=.3,previous=state,memory_plan=plan)
                changed_mask=changed['mask'].clone()
                full=router.refresh(q,k,budget=.3,previous=state)
                self.assertTrue(torch.equal(changed_mask,full['mask']))
                self.assertTrue(torch.equal(changed['compact_counts'],full['compact_counts']))
                router.reset();self.assertFalse(router.selectors)

    @torch.inference_mode()
    def test_long_shape_automatically_chunks(self):
        n,h=262144,2;g=n//128
        torch.manual_seed(218)
        q,k=[torch.randn(n,h,128,device='cuda',dtype=torch.bfloat16) for _ in range(2)]
        order=torch.arange(n,device='cuda',dtype=torch.int32).repeat(h,1)
        state=dict(shape=tuple(q.shape),prefix=0,q=order,k=order,mask_k_layout='clustered',
                   mask=torch.empty(h,g,n//32,device='cuda',dtype=torch.uint32))
        router=CentroidRouter(cluster_k=True,mask_k_layout='clustered',prefix=0,max_sequence_length=n)
        plan=fixed_routing_plan(n,h,0)
        self.assertLess(plan.q_chunk,g)
        full_plan=RoutingMemoryPlan(4096*2**20,state['mask'].nbytes,h,g,h*g*n*2)
        full=router.refresh(q,k,budget=.15,previous=state,memory_plan=full_plan)
        expected=full['mask'].clone();counts=full['compact_counts'].clone()
        actual=router.refresh(q,k,budget=.15,previous=state)
        self.assertTrue(torch.equal(expected,actual['mask']))
        self.assertTrue(torch.equal(counts,actual['compact_counts']))
        self.assertLessEqual(actual['memory_plan']['peak_bytes'],512*2**20)
        scratch=sum(t.nbytes for s in router.selectors.values() for name in ('actual','state','counts','output')
                    if isinstance(t:=getattr(s,name,None),torch.Tensor))
        self.assertLessEqual(scratch,plan.selector_bytes)
        router.reset()
