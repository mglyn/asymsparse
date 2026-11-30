"""High-level public Python API for AsymSparse online sparse attention.

Provides:
- ``asymsparse_attention``: stateless single-call online sparse attention
  (Asymmetric Routing + exact sparse attention + Shared Residual Compensation).
- ``AsymSparseSession``: stateful multi-step denoising session supporting
  both the paper's ``standard`` (per-step route refresh) and ``turbo``
  (route refresh at steps 10, 11, 12 with subsequent reuse) schedules.
- ``preset_config``: factory for the paper's validated H3 / Wan2.1 / LTX-2.5
  presets.
- ``clear_caches``: release cached CUDA graphs on session boundaries.
"""
from __future__ import annotations

from typing import Any

import torch

from asymsparse.engine.dispatch import get_backend
from asymsparse.engine.memory import WorkspacePolicy
from asymsparse.engine.runtime import due, execute_sparse


def preset_config(
    preset: str = "standard",
    *,
    budget: float = 0.15,
    dense_steps: int = 10,
    refresh_steps: list[int] | None = None,
    prefix: int = 512,
    grouping_algorithm: str = "v5",
    compensation_algorithm: str = "shared",
    tail_compensation: bool = True,
    score_dtype: str = "bfloat16",
    extra_memory_budget_mb: int = 4096,
) -> dict[str, Any]:
    """Return a validated AsymSparse configuration dictionary.

    Args:
        preset: ``"standard"`` (refresh every sparse step) or ``"turbo"``
            (refresh at zero-based steps 10, 11, 12 and reuse thereafter).
        budget: Target exact-pair density (default ``0.15`` = 85% sparsity).
        dense_steps: Number of initial dense denoising steps (0-based).
        refresh_steps: Explicit 0-based refresh steps for ``preset="turbo"``.
        prefix: Protected prefix token count (nonnegative multiple of 128).
        grouping_algorithm: ``"v5"`` (paper default) or ``"mutual"``.
        compensation_algorithm: ``"shared"`` (SRC, paper default) or ``"omitted"``.
        tail_compensation: Enable Shared Residual Compensation.
        score_dtype: ``"bfloat16"`` (production default) or ``"float32"``.
        extra_memory_budget_mb: Workspace budget ceiling in MiB.
    """
    if preset not in ("standard", "turbo"):
        raise ValueError("preset must be 'standard' or 'turbo'")
    if not isinstance(prefix, int) or prefix < 0 or prefix % 128 != 0:
        raise ValueError("prefix must be a nonnegative multiple of 128")
    if preset == "standard":
        refresh_every = 1
        steps: list[int] = []
    else:
        refresh_every = 0
        steps = list(refresh_steps) if refresh_steps is not None else [
            dense_steps,
            dense_steps + 1,
            dense_steps + 2,
        ]
    return {
        "dense_steps": dense_steps,
        "budget": float(budget),
        "prefix": prefix,
        "grouping_algorithm": grouping_algorithm,
        "compensation_algorithm": compensation_algorithm,
        "tail_compensation": bool(tail_compensation),
        "cluster_k": True,
        "mask_k_layout": "clustered",
        "guidance_score_dtype": score_dtype,
        "guidance_head_batch": 4,
        "mask_refresh_every": refresh_every,
        "q_regroup_every": refresh_every,
        "mask_refresh_steps": steps,
        "q_regroup_steps": list(steps),
        "budget_schedule": [],
        "extra_memory_budget_mb": extra_memory_budget_mb,
        "compensation_workspace_mb": 128,
        "compensation_head_batch": 2,
        "compensation_moments_backend": "tensor",
        "route_state": "gpu_bitmask",
        "capacity_algorithm": "cluster_q_v1",
        "update_mode": "before_sparse",
        "r_score": "q_centroid_logit_k1",
        "guidance_backend": "coroute_v3",
    }


@torch.inference_mode()
def asymsparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    budget: float = 0.15,
    prefix: int = 512,
    grouping_algorithm: str = "v5",
    compensation: str | None = "shared",
    score_dtype: str = "bfloat16",
    max_sequence_length: int = 262144,
    extra_memory_budget_mb: int = 4096,
) -> torch.Tensor:
    """Stateless online AsymSparse attention on contiguous CUDA BF16 Q/K/V [N, H, 128].

    Builds fresh Asymmetric Routing (Q-group + K-compensation grouping and
    individual-key selection), executes exact sparse attention (SM90 compact FA3
    or SM80 FA2), and merges Shared Residual Compensation in log-sum-exp space.

    For multi-step video diffusion where route reuse (Turbo) or router object
    reuse across layers/steps is desired, use :class:`AsymSparseSession`.
    """
    use_tail = compensation is not None
    comp_algo = compensation or "shared"
    cfg = preset_config(
        "standard",
        budget=budget,
        dense_steps=0,
        prefix=prefix,
        grouping_algorithm=grouping_algorithm,
        compensation_algorithm=comp_algo,
        tail_compensation=use_tail,
        score_dtype=score_dtype,
        extra_memory_budget_mb=extra_memory_budget_mb,
    )
    backend = get_backend(q, prefix=prefix)
    router = backend.router(
        head_batch=cfg["guidance_head_batch"],
        max_sequence_length=max(max_sequence_length, int(q.shape[0])),
        cluster_k=True,
        mask_k_layout="clustered",
        prefix=prefix,
        score_dtype=score_dtype,
        grouping_algorithm=grouping_algorithm,
    )
    policy = WorkspacePolicy(cfg)
    memory_plan, execution_config = policy.prepare(tuple(q.shape), prefix)
    extra = {"memory_plan": memory_plan} if memory_plan is not None else {}
    state = router.refresh(q, k, budget=budget, rebuild_q=True, **extra)
    state["workspace_execution_config"] = execution_config
    return execute_sparse(q, k, v, state, cfg, use_tail=use_tail)


class AsymSparseSession:
    """Stateful multi-step denoising session supporting Standard and Turbo presets.

    Manages per-layer (or per-(layer, cfg_branch)) routing state, initial dense
    steps, refresh schedules, workspace planning, and CUDA-graph-backed grouping.
    Call :meth:`reset` between videos/requests.
    """

    def __init__(
        self,
        preset: str = "standard",
        *,
        budget: float = 0.15,
        dense_steps: int = 10,
        refresh_steps: list[int] | None = None,
        prefix: int = 512,
        grouping_algorithm: str = "v5",
        compensation_algorithm: str = "shared",
        tail_compensation: bool = True,
        score_dtype: str = "bfloat16",
        max_sequence_length: int = 262144,
        extra_memory_budget_mb: int = 4096,
        config: dict[str, Any] | None = None,
    ):
        self.cfg = dict(config) if config is not None else preset_config(
            preset,
            budget=budget,
            dense_steps=dense_steps,
            refresh_steps=refresh_steps,
            prefix=prefix,
            grouping_algorithm=grouping_algorithm,
            compensation_algorithm=compensation_algorithm,
            tail_compensation=tail_compensation,
            score_dtype=score_dtype,
            extra_memory_budget_mb=extra_memory_budget_mb,
        )
        self.prefix = int(self.cfg.get("prefix", prefix))
        self.max_sequence_length = int(max_sequence_length)
        self.workspace_policy = WorkspacePolicy(self.cfg)
        self._router = None
        self._plans: dict[Any, dict[str, Any]] = {}

    def reset(self) -> None:
        """Clear per-request routing state before starting a new generation."""
        self._plans.clear()
        if self._router is not None:
            self._router.reset()

    def _get_router(self, q: torch.Tensor):
        if self._router is None:
            backend = get_backend(q, prefix=self.prefix)
            self._router = backend.router(
                head_batch=self.cfg.get("guidance_head_batch", 4),
                max_sequence_length=max(self.max_sequence_length, int(q.shape[0])),
                cluster_k=True,
                mask_k_layout="clustered",
                prefix=self.prefix,
                score_dtype=self.cfg.get("guidance_score_dtype", "bfloat16"),
                grouping_algorithm=self.cfg.get("grouping_algorithm", "v5"),
            )
        return self._router

    @torch.inference_mode()
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        layer: Any = 0,
        step: int = 0,
        budget: float | None = None,
    ) -> torch.Tensor:
        if not isinstance(step, int) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        if step < self.cfg["dense_steps"]:
            return get_backend(q, prefix=self.prefix).dense(q, k, v)

        target_budget = float(self.cfg["budget"] if budget is None else budget)
        old = self._plans.get(layer)
        if old is not None and not old.get("valid", True):
            raise RuntimeError("Route was invalidated; call session.reset()")
        if old is not None and step < old["mask_step"]:
            raise ValueError("Nonmonotone step; call session.reset() for a new request")

        rebuild = due(self.cfg, step, "q_regroup")
        need_refresh = (
            old is None
            or old["budget"] != target_budget
            or (old["mask_step"] != step and (rebuild or due(self.cfg, step, "mask_refresh")))
        )
        if need_refresh:
            router = self._get_router(q)
            memory_plan, execution_config = self.workspace_policy.prepare(
                tuple(q.shape), self.prefix
            )
            extra = {"memory_plan": memory_plan} if memory_plan is not None else {}
            state = router.refresh(
                q,
                k,
                budget=target_budget,
                previous=old,
                rebuild_q=rebuild,
                **extra,
            )
            state["workspace_execution_config"] = execution_config
            state["mask_step"] = step
            state["q_step"] = step if old is None or rebuild else old["q_step"]
            self._plans[layer] = state
        else:
            state = old

        use_tail = self.cfg.get("tail_compensation", True) and (
            "compensation_steps" not in self.cfg or step in self.cfg["compensation_steps"]
        )
        return execute_sparse(q, k, v, state, self.cfg, use_tail=use_tail)


def clear_caches(device: torch.device | int | str | None = None) -> None:
    """Release cached v5 grouping CUDA graphs on session boundaries."""
    from asymsparse.backends.sm90.routing.grouping import clear_graph_cache as clear_sm90
    from asymsparse.backends.sm80.routing.grouping import clear_graph_cache as clear_sm80

    clear_sm90(device=device)
    clear_sm80(device=device)
