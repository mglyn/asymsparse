"""CPU control-flow regression checks; these do not claim GPU numerical coverage."""
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch, Mock
import torch
from asymsparse.engine import runtime
from asymsparse.engine.dispatch import model_spec

class RuntimeTests(unittest.TestCase):
    def test_schedule_and_transaction(self):
        q = torch.zeros(520, 2, 128)
        calls = []
        class Router:
            def refresh(self, q, k, **kw):
                calls.append(kw)
                if kw['budget'] < .01:
                    raise ValueError('invalid budget')
                return dict(shape=tuple(q.shape), q=q, budget=kw['budget'], pairs=32)
        cfg = dict(extra_memory_budget_mb=None, dense_steps=2, budget=.3, mask_refresh_steps=[4],
                   q_regroup_steps=[5], budget_schedule=[dict(step=6,budget=.4)],
                   compensation_steps=[2,4], tail_compensation=True)
        op = SimpleNamespace(model="minimax_h3", cfg=cfg, plans={}, v3_router=Router(),
            phase=lambda *a:nullcontext(), backend=SimpleNamespace(states={}), layer_calls=[])
        dense = Mock(return_value=q)
        with patch.object(runtime, 'get_backend', return_value=SimpleNamespace(dense=dense)), \
             patch.object(runtime,'execute_sparse',return_value=q) as sparse:
            def run(s, layer=0):
                return runtime.attention_call(op,q,q,q,layer=layer,step=s,video_start=0)
            run(0); run(1)
            self.assertEqual(dense.call_count,2)
            run(2); saved=op.plans[0]
            self.assertTrue(sparse.call_args.kwargs['use_tail'])
            run(3)
            self.assertIs(op.plans[0],saved)
            self.assertFalse(sparse.call_args.kwargs['use_tail'])
            run(4); self.assertEqual(len(calls),2)
            run(5); self.assertTrue(calls[-1]['rebuild_q'])
            run(6); self.assertEqual(calls[-1]['budget'],.4)
            runtime.refresh_routes(op,q,q,layer=0,step=7,budget=.5)
            count=len(calls); run(7)
            self.assertEqual(len(calls),count)  # explicit hook is not repeated
            saved=op.plans[0]
            with self.assertRaises(ValueError):
                runtime.refresh_routes(op,q,q,layer=0,step=8,budget=.001)
            self.assertIs(op.plans[0],saved)
            with self.assertRaises(ValueError):run(6)
            run(8,layer=1); self.assertIs(op.plans[0],saved)

    def test_shared_execution_prefix_and_phases(self):
        q=torch.zeros(8,2,128)
        for prefix in [0,512]:
            for detail in [False,True]:
                for compensated in [False,True]:
                    state=dict(prefix=prefix,mask_k_layout='clustered',k='ko',q='qo',mask='m',compact_counts='c')
                    chain=[]
                    def pack(*args,**kw):
                        self.assertEqual(kw['prefix'],prefix);chain.append('pack');return q,q
                    def factory(*args,**kw):
                        self.assertEqual(kw['prefix'],prefix)
                        def call(*args,**kw):
                            chain.append('exact')
                            self.assertEqual(kw['return_lse'],compensated)
                            self.assertEqual(kw['phase'] is not None,detail)
                            return (q,'lse') if compensated else q
                        return call
                    def tail(*args,**kw):
                        chain.append('tail');self.assertTrue(kw['kv_reordered']);return q
                    backend = SimpleNamespace(pack_kv=pack, sparse=factory, compensate=tail)
                    with patch.object(runtime, 'get_backend', return_value=backend):
                        out=runtime.execute_sparse(q,q,q,state,{"extra_memory_budget_mb":None},use_tail=compensated,detailed=detail)
                    self.assertIs(out,q)
                    self.assertEqual(chain,['pack','exact']+(['tail'] if compensated else []))

    def test_model_contracts(self):
        self.assertEqual(model_spec('ltx25').prefix,0)
        self.assertEqual(model_spec('wan21').max_sequence_length,75600)
        self.assertEqual(model_spec('minimax_h3').prefix,512)
        from asymsparse.engine import get_profile
        with self.assertRaises(ValueError):get_profile(platform='A100')

    def test_precomputed_means_only_for_shared_compensation(self):
        q = torch.zeros(8, 2, 128)
        means = (object(), object())
        for algorithm in ('omitted', 'shared'):
            for use_tail in (False, True):
                state = dict(shape=tuple(q.shape), prefix=0, mask_k_layout='clustered', k='ko', q='qo',
                             mask='mask', compact_counts='counts')
                pack = Mock(return_value=(q, q))
                fused = Mock(return_value=(q, q, means))
                exact = Mock(return_value=(q, 'lse') if use_tail else q)
                tail = Mock(return_value=q)
                backend = SimpleNamespace(pack_kv=pack, pack_kv_with_means=fused,
                                          sparse=Mock(return_value=exact), compensate=tail)
                with patch.object(runtime, 'get_backend', return_value=backend):
                    out = runtime.execute_sparse(q, q, q, state,
                        dict(extra_memory_budget_mb=None, compensation_algorithm=algorithm),
                        use_tail=use_tail)
                self.assertIs(out, q)
                should_fuse = algorithm == 'shared' and use_tail
                self.assertEqual(fused.call_count, int(should_fuse))
                self.assertEqual(pack.call_count, int(not should_fuse))
                self.assertEqual(tail.call_count, int(use_tail))
                if should_fuse:
                    self.assertIs(tail.call_args.kwargs['means'], means)
                elif use_tail:
                    self.assertNotIn('means', tail.call_args.kwargs)
                self.assertNotIn('means', state)  # Representatives are current values.

class DispatchTests(unittest.TestCase):
    def test_supported_and_rejected_contracts(self):
        from asymsparse.engine.dispatch import select_backend, get_backend
        from asymsparse.backends.sm90 import ops as sm90
        import importlib
        # Loading the sparse package must not replace the callable bundle entry.
        importlib.import_module("asymsparse.backends.sm90.sparse")
        self.assertTrue(callable(sm90.sparse))
        for shape, prefix in [((37737,56,128),512),((75600,40,128),512),((93840,32,128),0)]:
            self.assertIs(select_backend((9,0),shape,torch.bfloat16,prefix),sm90)
        self.assertEqual(select_backend((8,0),(15426,56,128),torch.bfloat16).__name__, "asymsparse.backends.sm80.ops")
        for capability, shape, dtype, prefix in [
            ((8,0),(37737,56,128),torch.bfloat16,0),
            ((10,0),(37737,56,128),torch.bfloat16,512),
            ((9,0),(37737,56,64),torch.bfloat16,512),
            ((9,0),(37737,56,128),torch.float32,512),
            ((9,0),(512,56,128),torch.bfloat16,512)]:
            with self.assertRaises(ValueError):select_backend(capability,shape,dtype,prefix)
        with self.assertRaises(ValueError):get_backend(torch.zeros(16,2,128))

    def test_model_registration_is_hardware_independent(self):
        from asymsparse.engine import get_profile, create_attention
        profile=get_profile()
        self.assertFalse(hasattr(profile,'compute_capability'))
        self.assertFalse(hasattr(profile,'platform'))
        self.assertNotIn('H200',profile.attention_module)
        self.assertEqual(create_attention().model,'minimax_h3')

if __name__=='__main__':unittest.main()
