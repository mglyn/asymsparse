from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from asymsparse.engine import runtime
from asymsparse.engine.route_storage import route_storage_mode


def make_op(fresh=True,override=None):
    seen=[]
    class Router:
        def refresh(self,q,k,**kw):
            seen.append(kw['previous'])
            mask=kw['previous']['mask'] if kw['previous'] is not None else object()
            return dict(shape=tuple(q.shape),q=q,mask=mask,budget=kw['budget'],pairs=32)
    cfg=dict(extra_memory_budget_mb=None,dense_steps=2,budget=.5,
        q_regroup_every=1 if fresh else 0,mask_refresh_every=1 if fresh else 0,
        q_regroup_steps=[],mask_refresh_steps=[],tail_compensation=False)
    if override:cfg['route_state_retention']=override
    return SimpleNamespace(model='minimax_h3',cfg=cfg,plans={},v3_router=Router(),
        phase=lambda *a:nullcontext(),backend=SimpleNamespace(states={}),layer_calls=[]),seen


def test_fresh_reuses_storage_across_layers_and_steps():
    q=torch.zeros(520,2,128);op,seen=make_op()
    with patch.object(runtime,'execute_sparse',return_value=q):
        for step in (2,3):
            for layer in range(4):
                runtime.attention_call(op,q,q,q,layer=layer,step=step,video_start=0)
                assert list(op.plans)==[layer]
                assert op.plans[layer]['mask'] is (seen[-1]['mask'] if seen[-1] else op.plans[layer]['mask'])
    assert seen[0] is None and all(x is not None for x in seen[1:])
    assert len({id(x['mask']) for x in seen[1:]})==1
    assert len(op.backend.states)==4  # Lightweight pair-count reporting is preserved.


def test_reuse_keeps_each_layer_and_does_not_refresh():
    q=torch.zeros(520,2,128);op,seen=make_op(fresh=False)
    with patch.object(runtime,'execute_sparse',return_value=q):
        for step in (2,3):
            for layer in range(4):runtime.attention_call(op,q,q,q,layer=layer,step=step,video_start=0)
    assert len(seen)==4 and all(x is None for x in seen)
    assert len(op.plans)==4 and len({id(s['mask']) for s in op.plans.values()})==4


def test_fresh_shape_change_does_not_reuse_wrong_allocation():
    op,seen=make_op()
    with patch.object(runtime,'execute_sparse',side_effect=lambda q,*a,**k:q):
        for layer,n in enumerate((520,528)):
            q=torch.zeros(n,2,128)
            runtime.attention_call(op,q,q,q,layer=layer,step=2,video_start=0)
    assert seen==[None,None] and len(op.plans)==1


def test_explicit_legacy_retention_remains_reproducible():
    q=torch.zeros(520,2,128);op,seen=make_op(override='per_layer')
    with patch.object(runtime,'execute_sparse',return_value=q):
        for layer in range(3):runtime.attention_call(op,q,q,q,layer=layer,step=2,video_start=0)
    assert len(op.plans)==3


def test_reject_shared_workspace_when_routes_can_be_reused():
    with pytest.raises(ValueError):route_storage_mode(dict(route_state_retention='shared_workspace',dense_steps=10,q_regroup_every=0))
    with pytest.raises(ValueError):route_storage_mode(dict(route_state_retention='nonsense'))
