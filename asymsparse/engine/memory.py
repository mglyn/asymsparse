"""Bounded backend routing scratch and configurable compensation payload planning.

Persistent masks are separate from both allowances; neither limits total GPU usage.
"""
import math
import torch


DEFAULT_EXTRA_MEMORY_BUDGET_MB = 4096


class WorkspaceBudgetError(ValueError):
    pass


def limit_bytes(cfg):
    value = cfg.get('extra_memory_budget_mb', DEFAULT_EXTRA_MEMORY_BUDGET_MB)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError('extra_memory_budget_mb must be positive and finite, or null')
    return int(value * 1024**2)


def mask_storage_bytes(states):
    """Count actual unique mask storage, including aliases/views only once."""
    storages = {}
    for state in states:
        if state is None:
            continue
        mask = state.get('mask')
        if isinstance(mask, torch.Tensor):
            storage = mask.untyped_storage()
            storages[(str(mask.device), storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


# The SM90 backend owns its routing scratch policy. The legacy public
# name remains importable for diagnostics and archived benchmark plans.
from asymsparse.backends.sm90.routing.workspace import RoutingMemoryPlan, routing_plan


def plan_routing(shape, prefix, cfg, states=(), previous=None):
    dtype = cfg.get('guidance_score_dtype', 'bfloat16')
    if dtype not in ('float32', 'bfloat16'):
        raise ValueError('guidance_score_dtype must be float32 or bfloat16')
    n, heads, _ = shape
    value = cfg.get('routing_workspace_mb')
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                              or not math.isfinite(value) or value <= 0):
        raise ValueError('routing_workspace_mb must be positive and finite, or null for automatic')
    cap = None if value is None else int(value * 1024**2)
    plan = routing_plan(n, heads, prefix, 2 if dtype == 'bfloat16' else 4, cap)
    expected = (heads, (n-prefix+127)//128, (n-prefix+31)//32)
    if previous is not None and tuple(previous['mask'].shape) != expected:
        raise ValueError('Cached mask shape changed; reset the request')
    return plan


def compensation_config(cfg, state, resident_mask_bytes=None):
    """Return the compensation allowance regardless of cached masks."""
    if cfg.get('compensation_algorithm', 'omitted') == 'shared':
        result = dict(cfg, compensation_head_batch=state['shape'][1])
        result.pop('compensation_workspace_mb', None)
        result.pop('compensation_q_chunk', None)
        return result
    limit = limit_bytes(cfg)
    if limit is None:
        return cfg
    available = limit
    groups = (state['shape'][0] - state.get('prefix',512) + 127)//128
    minimum = groups * 516
    if available < minimum:
        raise WorkspaceBudgetError(
            f'Workspace budget {limit} bytes cannot fit one compensation row ({minimum} bytes).')
    if cfg.get('compensation_moments_backend','tensor') == 'reference':
        raise ValueError('Reference compensation is unbounded; use tensor with a shared budget')
    return dict(cfg, compensation_workspace_mb=available / 1024**2,
                compensation_head_batch=None)


class WorkspacePolicy:
    """Configuration fixed at startup; plans fixed when a shape is registered.

    No CUDA allocation occurs during planning. Actual tensors are allocated only
    when their stage executes, so scores and moments do not stay resident together.
    Call prepare(shape, prefix) during initialization when shapes are known.
    """

    def __init__(self, cfg):
        self.config = dict(cfg)
        if self.config.get("compensation_algorithm", "omitted") != "shared":
            limit_bytes(self.config)
        self._plans = {}

    def prepare(self, shape, prefix):
        key = (tuple(shape), prefix)
        if key not in self._plans:
            route = plan_routing(shape, prefix, self.config)
            execution = dict(self.config)
            if self.config.get('tail_compensation', True):
                execution = compensation_config(execution, dict(shape=shape, prefix=prefix))
                if execution.get('compensation_algorithm','omitted') != 'shared' and limit_bytes(execution) is not None:
                    from asymsparse.backends.sm90.compensation.k1_tail import workspace_plan
                    batch, chunk, _ = workspace_plan(
                        shape[0], shape[1], None,
                        q_chunk=execution.get('compensation_q_chunk'),
                        workspace_mb=execution['compensation_workspace_mb'], prefix=prefix)
                    execution.update(compensation_head_batch=batch,
                                     compensation_q_chunk=chunk)
            self._plans[key] = (route, execution)
        return self._plans[key]
