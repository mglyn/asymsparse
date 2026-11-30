"""FineRoute v5: shared routing/execution at every LTX refine step."""
from contextlib import contextmanager
import torch
from asymsparse.engine.dispatch import create_router
from asymsparse.engine.runtime import execute_sparse
from asymsparse.engine.memory import WorkspacePolicy


class FineRouteLTXAttention:
    def __init__(self, config):
        self.config = dict(config)
        self.config.setdefault("grouping_algorithm", "v5")
        self.config.setdefault("compensation_algorithm", "shared")
        self.workspace_policy = WorkspacePolicy(self.config)
        self.router = None
        self.events = []

    def __call__(self, q, k, v, layer):
        if q.shape[0] != 1:
            raise ValueError('One video per engine')
        q, k, v = [x[0].contiguous() for x in (q, k, v)]
        @contextmanager
        def phase(name):
            if not self.config.get('record_phase_events', True):
                yield
                return
            a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            yield
            z.record()
            self.events.append((a, z, name, layer))
        if self.router is None:
            self.router = create_router('ltx25', self.config, q)
        memory_plan, execution_config = self.workspace_policy.prepare(tuple(q.shape), 0)
        extra = {"memory_plan": memory_plan} if memory_plan is not None else {}
        state = self.router.refresh(q, k, budget=self.config.get('keep', .15),
                                    rebuild_q=True, phase=phase, **extra)
        state["workspace_execution_config"] = execution_config
        out = execute_sparse(q, k, v, state, dict(self.config,
            compensation_workspace_mb=self.config.get('compensation_workspace_mb', 1024)),
            phase=phase, detailed=True)
        return out[None], torch.tensor(state['pairs'], device=q.device, dtype=torch.int64)
