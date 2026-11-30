"""AsymSparse runtime engine: hardware dispatch, scheduling, memory planning, and lifecycle."""
from .dispatch import ModelSpec, create_router, get_backend, model_spec, routing_prefix, select_backend
from .lifecycle import AttentionLifecycle
from .memory import WorkspacePolicy
from .registry import EngineProfile, PROFILES, create_attention, get_profile
from .runtime import attention_call, execute_sparse, refresh_routes, validate_config

__all__ = [
    "AttentionLifecycle",
    "EngineProfile",
    "ModelSpec",
    "PROFILES",
    "WorkspacePolicy",
    "attention_call",
    "create_attention",
    "create_router",
    "execute_sparse",
    "get_backend",
    "get_profile",
    "model_spec",
    "refresh_routes",
    "routing_prefix",
    "select_backend",
    "validate_config",
]
