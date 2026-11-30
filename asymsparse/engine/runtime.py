"""Shared SM90 v5 scheduling and sparse execution.

Both use CentroidRouter with deterministic Q/K partitioning by default.
Refresh and compensation schedules are unchanged.
"""

import time
from types import SimpleNamespace

import torch

from .dispatch import create_router, get_backend, routing_prefix
from .route_storage import route_storage_mode
from .memory import DEFAULT_EXTRA_MEMORY_BUDGET_MB, limit_bytes, compensation_config, WorkspacePolicy


def validate_config(cfg):
    cfg.setdefault("extra_memory_budget_mb", DEFAULT_EXTRA_MEMORY_BUDGET_MB)
    limit_bytes(cfg)
    # One V3 algorithm for H3 and Wan. Keep explicit switches for ablations;
    # disabling compensation alone must not also change Q/K grouping.
    for key, value in {
        "grouping_algorithm": "v5",
        "tail_compensation": True,
        "cluster_k": True,
        "compensation_head_batch": 2,
        "compensation_workspace_mb": 128,
        "compensation_moments_backend": "tensor",
        "compensation_algorithm": "shared",
    }.items():
        cfg.setdefault(key, value)
    if cfg["grouping_algorithm"] not in ("v5", "mutual"):
        raise ValueError("grouping_algorithm must be v5 or mutual")
    if "compensation_steps" in cfg:
        steps = cfg["compensation_steps"]
        if (not isinstance(steps, list) or
            any(not isinstance(s, int) or s < cfg["dense_steps"] for s in steps) or
            steps != sorted(set(steps))):
            raise ValueError("compensation_steps must be sorted unique sparse step indices")
    cfg.setdefault("mask_k_layout", "clustered" if cfg["cluster_k"] else "original")
    if cfg["mask_k_layout"] not in ("original", "clustered"):
        raise ValueError("Unknown mask K coordinate system")
    if cfg["mask_k_layout"] == "clustered" and not cfg["cluster_k"]:
        raise ValueError("Clustered mask requires cluster_k=true")
    if cfg['compensation_algorithm'] not in ('omitted', 'shared'):
        raise ValueError('compensation_algorithm must be omitted or shared')
    if cfg['compensation_algorithm'] == 'shared' and cfg['mask_k_layout'] != 'clustered':
        raise ValueError('Shared compensation requires clustered mask layout')
    required = {
        "route_state": "gpu_bitmask",
        "capacity_algorithm": "cluster_q_v1",
        "update_mode": "before_sparse",
        "r_score": "q_centroid_logit_k1",
    }
    for key, value in required.items():
        if cfg.get(key) != value:
            raise ValueError(f"V3 requires {key}={value!r}")
    if not isinstance(cfg["dense_steps"], int) or cfg["dense_steps"] < 0:
        raise ValueError("dense_steps is the exact number of initial dense calls, >=0")
    if cfg.get("guidance_refresh_steps"):
        raise ValueError("V3 uses mask_refresh_steps, not V2 guidance_refresh_steps")
    if cfg.get("cluster_q_refinement_rounds", 0) != 0:
        raise ValueError("V3 uses recursive clustering without swaps")
    for field in ["mask_refresh_every", "q_regroup_every"]:
        value = cfg.get(field, 0)
        if not isinstance(value, int) or value < 0:
            raise ValueError(
                f"{field} must be a nonnegative integer; 0 disables interval refresh"
            )
    for field in ["mask_refresh_steps", "q_regroup_steps"]:
        steps = cfg.get(field, [])
        if any(
            not isinstance(s, int) or s < cfg["dense_steps"] for s in steps
        ) or steps != sorted(set(steps)):
            raise ValueError(f"{field} must be sorted unique sparse step indices")
    changes = cfg.get("budget_schedule", [])
    steps = [x["step"] for x in changes]
    if (
        steps != sorted(set(steps))
        or any(not isinstance(s, int) or s < cfg["dense_steps"] for s in steps)
        or any(not 0 < float(x["budget"]) <= 1 for x in changes)
        or not 0 < float(cfg["budget"]) <= 1
    ):
        raise ValueError(
            "Invalid budget_schedule; entries are increasing sparse step/budget pairs"
        )
    if cfg.get("guidance_head_batch", 4) < 1:
        raise ValueError("guidance_head_batch must be positive")


def budget_at(cfg, step):
    budget = float(cfg["budget"])
    for item in cfg.get("budget_schedule", []):
        if item["step"] > step:
            break
        budget = float(item["budget"])
    return budget


def due(cfg, step, kind):
    interval = cfg.get(kind + "_every", 0)
    return step in cfg.get(kind + "_steps", []) or (
        interval > 0 and (step - cfg["dense_steps"]) % interval == 0
    )


@torch.inference_mode()
def refresh_routes(op, q, k, *, layer, step, budget=None, rebuild_q=False):
    """Explicitly refresh this layer, independently of the configured schedule.

    Caller can insert this before sparse. The existing mask is overwritten;
    failed in-place writes invalidate the old route and require a reset.
    """
    if not hasattr(op, "v3_router"):
        op.v3_router = create_router(op.model, op.cfg, q)
    old = op.plans.get(layer)
    shared_workspace = route_storage_mode(op.cfg) == 'shared_workspace'
    if shared_workspace and old is None and rebuild_q and op.plans:
        candidate = next(iter(op.plans.values()))
        if not candidate.get('valid', True):
            raise RuntimeError('Route was invalidated; reset request before reusing workspace')
        if candidate['shape'] == tuple(q.shape) and candidate['q'].device == q.device:
            old = candidate
    budget = budget_at(op.cfg, step) if budget is None else float(budget)
    if not hasattr(op, "workspace_policy"):
        op.workspace_policy = WorkspacePolicy(op.cfg)
    memory_plan, execution_config = op.workspace_policy.prepare(
        tuple(q.shape), routing_prefix(op.model, op.cfg))
    extra = {"memory_plan": memory_plan} if memory_plan is not None else {}
    state = op.v3_router.refresh(
        q,
        k,
        budget=budget,
        previous=old,
        rebuild_q=rebuild_q,
        phase=lambda name: op.phase(name, step, layer),
        **extra,
    )
    state["workspace_execution_config"] = execution_config
    state.update(
        mask_step=step, q_step=step if old is None or rebuild_q else old["q_step"]
    )
    if op.cfg.get("validate_guidance", False):
        from .validation import audit_mask

        audit_mask(state["mask"], state["counts"], q.shape[0])
    if shared_workspace:
        op.plans.clear()
    op.plans[layer] = state
    return state


def execute_sparse(q, k, v, state, cfg, *, use_tail=True, phase=None, detailed=False, resident_mask_bytes=None):
    """One shared SM90 execution chain; no score/mask policy changes here.

    detailed preserves LTX's inner phase events; H3/Wan keep their historical
    outer sparse_attention event so existing timing remains comparable.
    """
    from contextlib import nullcontext
    if not state.get("valid", True):
        raise RuntimeError("Route was invalidated by a failed in-place refresh; reset request")
    if use_tail:
        prepared = state.get("workspace_execution_config")
        if prepared is None:
            cfg = compensation_config(cfg, state, resident_mask_bytes)
        else:
            cfg = dict(cfg, **{key: prepared[key] for key in (
                "compensation_workspace_mb", "compensation_head_batch",
                "compensation_q_chunk") if key in prepared})
    phase = phase or (lambda name: nullcontext())
    n, h, _ = q.shape
    prefix = state.get("prefix", 512)
    backend = get_backend(q, prefix=prefix)
    reordered = state.get("mask_k_layout", "original") == "clustered"
    sk, sv = k, v
    means = None
    algorithm = cfg.get('compensation_algorithm', 'omitted')
    if reordered and use_tail and algorithm == 'shared':
        with phase("kv_pack_with_means"):
            sk, sv, means = backend.pack_kv_with_means(k, v, state["k"], prefix=prefix)
    elif reordered:
        with phase("kv_pack"):
            sk, sv = backend.pack_kv(k, v, state["k"], prefix=prefix)
    with nullcontext() if detailed else phase("sparse_attention"):
        value = backend.sparse(n, h, state["mask"], state["compact_counts"], prefix=prefix)(
            q, sk, sv, state["q"], return_lse=use_tail,
            phase=phase if detailed else None)
        out = value[0] if use_tail else value
    if use_tail:
        out = backend.compensate(q, sk, sv, out, value[1], state,
            algorithm=algorithm,
            kv_reordered=reordered,
            head_batch=cfg.get("compensation_head_batch", 2),
            moments_backend=cfg.get("compensation_moments_backend", "tensor"),
            q_chunk=cfg.get("compensation_q_chunk"),
            workspace_mb=cfg.get("compensation_workspace_mb", 128), phase=phase,
            **({'means': means} if means is not None else {}))
    return out


@torch.inference_mode()
def attention_call(op, q, k, v, *, layer, step, video_start):
    if not isinstance(step, int) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    n, h, _ = q.shape
    started = time.perf_counter()
    if step < op.cfg["dense_steps"]:
        with op.phase("dense_attention", step, layer):
            out = get_backend(q, prefix=routing_prefix(op.model, op.cfg)).dense(q, k, v)
        pairs = h * n * n
    else:
        old = op.plans.get(layer)
        if old is not None and not old.get("valid", True):
            raise RuntimeError("Route was invalidated by a failed in-place refresh; reset request")
        budget = budget_at(op.cfg, step)
        if old is not None and old["mask_step"] == step:
            budget = old["budget"]  # Honor an explicit pre-sparse refresh/override.
        if old is not None and step < old["mask_step"]:
            raise ValueError("Nonmonotone step: reset before starting a new request")
        rebuild = due(op.cfg, step, "q_regroup")
        # Avoid double refresh when an explicit hook already updated this step.
        refresh = (
            old is None
            or old["budget"] != budget
            or (
                old["mask_step"] != step
                and (rebuild or due(op.cfg, step, "mask_refresh"))
            )
        )
        state = (
            refresh_routes(
                op, q, k, layer=layer, step=step, budget=budget, rebuild_q=rebuild
            )
            if refresh
            else old
        )
        if state["shape"] != tuple(q.shape) or state["q"].device != q.device:
            raise ValueError("Shape/device changed; reset the request")
        use_tail = op.cfg.get("tail_compensation", True) and (
            "compensation_steps" not in op.cfg or step in op.cfg["compensation_steps"])
        out = execute_sparse(q, k, v, state, op.cfg, use_tail=use_tail,
                             phase=lambda name: op.phase(name, step, layer))
        pairs = state["pairs"]
    op.backend.states[layer] = SimpleNamespace(
        n=(n + 127) // 128,
        h=h,
        actual_pairs=(pairs.detach() if torch.is_tensor(pairs) else torch.tensor(pairs, dtype=torch.int64)),
        pair_denominator=h * n * n,
    )
    op.layer_calls.append(
        {
            "step": step,
            "layer": layer,
            "host_wall_ms": (time.perf_counter() - started) * 1000,
        }
    )
    return out
