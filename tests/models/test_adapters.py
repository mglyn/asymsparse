"""Model contracts and delegation, without CUDA work."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock
import torch
from asymsparse.models.minimax_h3.guide_v3 import check_geometry
from asymsparse.models.wan21.attention import FineRouteWanAttention
from asymsparse.models.ltx25.attention import FineRouteLTXAttention
from asymsparse.paths import PACKAGE_ROOT

class ModelTests(unittest.TestCase):
    def test_h3_long_nonvideo_boundary(self):
        from asymsparse.engine.dispatch import routing_prefix
        for boundary, prefix in [(441,512),(752,768),(810,896),(1425,1536),(1777,1792),(1950,2048),(2540,2560)]:
            cfg={'capacity_layout':{'grid':[1,16,16],'video_start':boundary,'protected_prefix':prefix}}
            self.assertEqual(routing_prefix('minimax_h3',cfg),prefix)
            op=SimpleNamespace(cfg=cfg,spatial=None)
            check_geometry(op,SimpleNamespace(shape=(boundary+256,56,128)),boundary)
            if boundary>512:
                cfg['capacity_layout']['protected_prefix']=512
                with self.assertRaises(ValueError):check_geometry(op,SimpleNamespace(shape=(boundary+256,56,128)),boundary)

    def test_h3_geometry(self):
        cfg=json.loads((PACKAGE_ROOT/'models/minimax_h3/configs/v5.json').read_text())
        op=SimpleNamespace(cfg=cfg,spatial=None)
        check_geometry(op,SimpleNamespace(shape=(37737,56,128)),441)
        for shape,start in [((37736,56,128),441),((37737,56,128),512)]:
            with self.assertRaises(ValueError):check_geometry(op,SimpleNamespace(shape=shape),start)
        op.spatial=object()
        with self.assertRaises(ValueError):check_geometry(op,SimpleNamespace(shape=(37737,56,128)),441)

    def test_wan_geometry_and_cfg_key(self):
        op=object.__new__(FineRouteWanAttention)
        op.cfg={'capacity_layout':{'grid':[21,60,60]}}
        q=SimpleNamespace(shape=(75600,40,128))
        with patch('asymsparse.models.wan21.attention.attention_call',return_value='out') as call:
            self.assertEqual(op._call_impl(q,q,q,layer=(7,'negative'),step=12,video_start=0),'out')
            self.assertEqual(call.call_args.kwargs['layer'],(7,'negative'))
            self.assertEqual(call.call_args.kwargs['step'],12)
        for shape,start in [((75600,39,128),0),((75600,40,128),1),((75599,40,128),0)]:
            with self.assertRaises(ValueError):op._call_impl(SimpleNamespace(shape=shape),q,q,layer=0,step=12,video_start=start)

    def test_ltx_lazy_router_and_refresh(self):
        router=Mock();router.refresh.return_value={'pairs':12}
        event=Mock()
        q=torch.zeros(1,8,2,128)
        with patch('asymsparse.models.ltx25.attention.create_router',return_value=router) as create, \
             patch('asymsparse.models.ltx25.attention.execute_sparse',return_value=q[0]) as execute, \
             patch('torch.cuda.Event',return_value=event):
            op=FineRouteLTXAttention({'keep':.15})
            create.assert_not_called()  # No hardware guess at construction.
            first=op(q,q,q,3)
            changed=q+1
            op(changed,changed,changed,3)
            self.assertTrue(torch.equal(router.refresh.call_args.args[0],changed[0]))
            self.assertEqual(create.call_count,1)
            self.assertEqual(router.refresh.call_count,2)
            self.assertTrue(router.refresh.call_args.kwargs['rebuild_q'])
            self.assertEqual(router.refresh.call_args.kwargs['budget'],.15)
            self.assertEqual(router.refresh.call_args.kwargs['memory_plan'].limit_bytes,520*8*2)
            self.assertEqual(execute.call_args.args[4]['compensation_workspace_mb'],1024)
            self.assertEqual(first[0].shape,q.shape)
            with self.assertRaises(ValueError):op(q.expand(2,-1,-1,-1),q,q,3)

if __name__=='__main__':unittest.main()
