"""Fresh routing plus sparse execution and compensation, including allocations."""
from asymsparse.engine.memory import plan_routing, compensation_config
from asymsparse.engine.runtime import execute_sparse
from . import routing

def run(backend, router, q, k, v, budget, head_batch, workspace_mb, memory_cfg=None):
    cfg = memory_cfg or {}
    plan = plan_routing(tuple(q.shape), router.prefix, cfg)
    state = routing.run(router, q, k, budget, memory_plan=plan)
    cfg = compensation_config(dict(cfg, compensation_workspace_mb=workspace_mb,
                                   compensation_head_batch=head_batch), state)
    return execute_sparse(q, k, v, state, cfg)
