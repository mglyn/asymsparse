"""Payload budgets, alias counting and rejection before allocating a new mask."""
import unittest
import torch
from asymsparse.engine.memory import (plan_routing, mask_storage_bytes, compensation_config,
                                   WorkspaceBudgetError, limit_bytes)

class MemoryTests(unittest.TestCase):
    def test_aliases_and_in_place_capacity(self):
        mask = torch.zeros(4, 8, 32, dtype=torch.uint32)
        old = dict(mask=mask, shape=(1024,4,128),prefix=0)
        self.assertEqual(mask_storage_bytes([old,dict(mask=mask[:2])]),mask.nbytes)
        p = plan_routing(old['shape'],0,{},previous=old)
        self.assertEqual(p.resident_mask_bytes,mask.nbytes)
        with self.assertRaises(ValueError):
            plan_routing((2048,4,128),0,{},previous=old)

    def test_fixed_routing_is_independent_of_user_budget(self):
        for n,h,prefix in [(37737,56,512),(75600,40,512),(93840,32,0),(262144,32,0),(291600,40,512)]:
            p=plan_routing((n,h,128),prefix,{})
            self.assertEqual(p.limit_bytes,520*h*(n-prefix))
            self.assertLessEqual(p.peak_bytes,p.limit_bytes)
            self.assertGreater(p.q_chunk,0)
            for cap in [.001,128,4096,None]:
                self.assertEqual(p,plan_routing((n,h,128),prefix,dict(extra_memory_budget_mb=cap)))
            fixed=plan_routing((n,h,128),prefix,dict(routing_workspace_mb=512))
            self.assertEqual(fixed.limit_bytes,512*1024**2)
            self.assertLessEqual(fixed.peak_bytes,fixed.limit_bytes)
            if n==262144:self.assertLess(fixed.q_chunk,(n-prefix+127)//128)
            state=dict(shape=(n,h,128),prefix=prefix)
            cfg=compensation_config(dict(extra_memory_budget_mb=4096),state)
            self.assertEqual(cfg['compensation_workspace_mb'],4096)

    def test_321_frame_wan_range_and_full_head_subset_plan(self):
        from asymsparse.backends.sm90.compensation.k1_tail import workspace_plan
        from asymsparse.backends.sm90.dispatch import select_backend
        select_backend((291600,40,128),torch.bfloat16,512)
        with self.assertRaises(ValueError):
            plan_routing((291601,40,128),512,{})
        with self.assertRaises(ValueError):
            select_backend((291601,40,128),torch.bfloat16,512)
        batch,chunk,payload=workspace_plan(291600,40,40,workspace_mb=114688,prefix=512)
        self.assertEqual((batch,chunk),(40,2275))
        self.assertEqual(payload,40*2275*2275*516)
        # The former 8-GiB allowance would silently chunk the longer input.
        self.assertLess(workspace_plan(291600,40,40,workspace_mb=8192,prefix=512)[1],2275)

    def test_cross_layer_capacity_and_bad_limits(self):
        states=[dict(mask=torch.zeros(2,8,32,dtype=torch.uint32)) for _ in range(3)]
        self.assertEqual(mask_storage_bytes(states),3*2048)
        self.assertEqual(plan_routing((1024,2,128),0,{},states),plan_routing((1024,2,128),0,{}))
        for value in [0,-1,float('inf'),float('nan'),True]:
            with self.assertRaises(ValueError):limit_bytes(dict(extra_memory_budget_mb=value))
        self.assertEqual(limit_bytes({}),4096*1024**2)
        self.assertIsNone(limit_bytes(dict(extra_memory_budget_mb=None)))

    def test_bad_routing_cap_and_tiny_shape(self):
        for value in [0,-1,float('inf'),float('nan'),True,'512']:
            with self.assertRaises(ValueError):
                plan_routing((1024,2,128),0,dict(routing_workspace_mb=value))
        with self.assertRaises(ValueError):
            plan_routing((93840,32,128),0,dict(routing_workspace_mb=.001))
        for n in [1,8,129]:
            p=plan_routing((n,1,128),0,{})
            self.assertGreater(p.q_chunk,0)
            self.assertLessEqual(p.peak_bytes,p.limit_bytes)

    def test_score_dtype_changes_payload_size(self):
        for dtype,size in [('float32',4),('bfloat16',2)]:
            p=plan_routing((93840,32,128),0,dict(guidance_score_dtype=dtype))
            self.assertEqual(p.score_bytes,p.head_batch*p.q_chunk*93840*size)
            self.assertLessEqual(p.peak_bytes,p.limit_bytes)

    def test_bf16_padding_is_budgeted(self):
        p=plan_routing((4611,2,128),512,{})
        self.assertEqual(p.score_bytes,p.head_batch*p.q_chunk*4104*2)
        self.assertEqual(p.packed_key_bytes,p.head_batch*4104*128*2)
        self.assertLessEqual(p.peak_bytes,p.limit_bytes)

    def test_auto_compensation_ignores_legacy_head_cap(self):
        from asymsparse.backends.sm90.compensation.k1_tail import workspace_plan
        for n,h,prefix,expected in [(37737,56,512,8),(75600,40,512,8),(93840,32,0,8)]:
            g=(n-prefix+127)//128;w=(n-prefix+31)//32
            resident=h*g*w*4
            cfg=compensation_config(dict(extra_memory_budget_mb=4096,compensation_head_batch=2),dict(shape=(n,h,128),prefix=prefix),resident)
            self.assertIsNone(cfg['compensation_head_batch'])
            batch,cap,payload=workspace_plan(n,h,None,workspace_mb=cfg['compensation_workspace_mb'],prefix=prefix)
            self.assertEqual(batch,expected)
            self.assertEqual(cap,g)
            self.assertLessEqual(payload,4096*1024**2)
        self.assertEqual(compensation_config(dict(compensation_head_batch=2,extra_memory_budget_mb=None),{})['compensation_head_batch'],2)

    def test_auto_compensation_shrinks_then_chunks(self):
        from asymsparse.backends.sm90.compensation.k1_tail import workspace_plan
        n,h,prefix=93840,32,0
        g=(n+127)//128
        row=g*516
        batch,cap,size=workspace_plan(n,h,None,workspace_mb=3*g*row/1024**2,prefix=prefix)
        self.assertEqual((batch,cap),(3,g))
        batch,cap,size=workspace_plan(n,h,None,workspace_mb=17*row/1024**2,prefix=prefix)
        self.assertEqual((batch,cap),(1,17))
        self.assertLessEqual(size,17*row)


class WorkspacePolicyTests(unittest.TestCase):
    def test_shared_compensation_has_linear_all_head_workspace(self):
        from asymsparse.engine.memory import WorkspacePolicy
        from asymsparse.backends.sm90.compensation.shared import workspace_plan
        for n,h,prefix in [(37737,56,512),(75600,40,512),(93840,32,0)]:
            cfg=dict(extra_memory_budget_mb=4096,compensation_algorithm='shared')
            _,execution=WorkspacePolicy(cfg).prepare((n,h,128),prefix)
            self.assertEqual(execution['compensation_head_batch'],h)
            b,g,size=workspace_plan(n,h,workspace_mb=4096,prefix=prefix)
            self.assertEqual(size,h*g*512)
            self.assertLess(size,16*1024**2)
            small=workspace_plan(n,h,workspace_mb=g*512*2/1024**2,prefix=prefix)
            self.assertEqual(small,(h,g,h*g*512))
            _,small_execution=WorkspacePolicy(dict(cfg, extra_memory_budget_mb=.001,
                compensation_head_batch=1)).prepare((n,h,128),prefix)
            self.assertEqual(small_execution['compensation_head_batch'],h)
            self.assertNotIn('compensation_workspace_mb',small_execution)

    def test_fixed_plan_and_config_snapshot(self):
        from asymsparse.engine.memory import WorkspacePolicy
        cfg = dict(extra_memory_budget_mb=4096)
        policy = WorkspacePolicy(cfg)
        cfg['extra_memory_budget_mb'] = 1
        for shape, prefix in [((37737,56,128),512), ((75600,40,128),512), ((93840,32,128),0)]:
            a = policy.prepare(shape, prefix)
            self.assertIs(a, policy.prepare(shape, prefix))
            self.assertEqual(a[0].limit_bytes,520*shape[1]*(shape[0]-prefix))
            self.assertEqual(a[1]['compensation_head_batch'],8)
            self.assertEqual(a[1]['compensation_q_chunk'],(shape[0]-prefix+127)//128)

    def test_disabled_compensation_needs_no_moment_capacity(self):
        from asymsparse.engine.memory import WorkspacePolicy
        policy = WorkspacePolicy(dict(extra_memory_budget_mb=.2,tail_compensation=False))
        route, execution = policy.prepare((93840,32,128),0)
        self.assertGreater(route.q_chunk,1)
        self.assertNotIn('compensation_q_chunk',execution)
