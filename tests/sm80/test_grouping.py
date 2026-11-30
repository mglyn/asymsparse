"""V5 public contract and graph replay ownership; CUDA tests are opt-in."""
import json
import ctypes
import sys
import os
import unittest
from unittest.mock import Mock, patch
import torch
from asymsparse.backends.sm80.routing import grouping
from asymsparse.backends.sm80.routing.centroid import SM80Router as CentroidRouter
from asymsparse.engine.dispatch import create_router
from asymsparse.paths import PACKAGE_ROOT


class V5ContractTests(unittest.TestCase):
    def test_default_recipe_and_dispatch(self):
        cfg = json.loads((PACKAGE_ROOT / 'models/minimax_h3/configs/v5.json').read_text())
        self.assertEqual(cfg['revision'], 'v5')
        self.assertEqual(cfg['grouping_algorithm'], 'v5')
        self.assertEqual(cfg['compensation_algorithm'], 'shared')
        self.assertEqual(cfg['mask_refresh_steps'], [10, 11, 12])
        backend = Mock()
        with patch('asymsparse.engine.dispatch.get_backend', return_value=backend):
            for model in ('minimax_h3', 'wan21', 'ltx25'):
                create_router(model, {}, object())
                self.assertEqual(backend.router.call_args.kwargs['grouping_algorithm'], 'v5')
            create_router('ltx25', {'grouping_algorithm':'mutual'}, object())
            self.assertEqual(backend.router.call_args.kwargs['grouping_algorithm'], 'mutual')

    def test_invalid_contract_fails_explicitly(self):
        with self.assertRaises(ValueError):
            CentroidRouter(grouping_algorithm='unknown')
        with self.assertRaises(ValueError):
            grouping.cluster_qk(torch.zeros(2,129,128), torch.zeros(2,129,128))


@unittest.skipUnless(os.environ.get('FINEROUTE_GPU_TESTS') == '1', 'requires reserved SM80 GPU')
class V5GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(8)
        torch.manual_seed(542)
        torch.backends.cuda.matmul.allow_tf32 = False

    @torch.inference_mode()
    def test_shape_switch_preserves_replay_and_retained_routes(self):
        from asymsparse.backends.sm90.routing import grouping as g90, cluster_q as c90
        loader, paths = ctypes.cdll.LoadLibrary, list(sys.path)
        public = {k:v for k,v in sys.modules.items() if k == 'cluster_attention' or k.startswith('cluster_attention.')}
        old_graphs, old_pools, old_joint = dict(g90.GRAPHS), dict(g90.POOLS), dict(c90._GRAPHS)
        grouping.clear_graph_cache()
        cases=[]
        for n in (127,129,1025,2051):
            q,k=[torch.randn(n,2,128,device='cuda',dtype=torch.bfloat16).permute(1,0,2) for _ in range(2)]
            if n==129: k.zero_()
            reference=grouping.build(q.contiguous(),k.contiguous())
            saved=grouping.cluster_qk(q,k)
            expected=torch.arange(n,device='cuda').expand(2,-1)
            self.assertTrue(all(torch.equal(x.sort().values,expected) for x in saved))
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(saved,reference)))
            cases.append((q,k,reference,saved))
        self.assertEqual(len(grouping.POOLS),1)
        self.assertEqual(len(grouping.GRAPHS),4)
        # Arbitrary shape order; no cold build/capture is allowed after priming.
        with patch.object(grouping,'_JointGraph',side_effect=AssertionError('unexpected capture')):
            for i in (2,0,3,1,3,0):
                q,k,reference,saved=cases[i]
                current=grouping.cluster_qk(q,k)
                self.assertTrue(all(torch.equal(x,y) for x,y in zip(current,reference)))
                self.assertTrue(all(torch.equal(x,y) for x,y in zip(saved,reference)))
            q,k,_,_=cases[-1]
            changed=q+torch.randn_like(q)*.25
            reference=grouping.build(changed.contiguous(),k.contiguous())
            current=grouping.cluster_qk(changed,k)
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(current,reference)))
        grouping.clear_graph_cache()
        self.assertFalse(grouping.GRAPHS)
        self.assertFalse(grouping.POOLS)
        self.assertEqual(ctypes.cdll.LoadLibrary, loader)
        self.assertEqual(sys.path, paths)
        self.assertEqual(public, {k:v for k,v in sys.modules.items() if k == 'cluster_attention' or k.startswith('cluster_attention.')})
        self.assertEqual(g90.GRAPHS, old_graphs)
        self.assertEqual(g90.POOLS, old_pools)
        self.assertEqual(c90._GRAPHS, old_joint)
        for _,_,reference,saved in cases:
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(reference,saved)))

if __name__=='__main__':unittest.main()
