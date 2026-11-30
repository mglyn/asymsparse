"""H3 geometry adapter for the shared SM90 v5 runtime."""
from math import prod
from asymsparse.models.minimax_h3.capacity_layout import CapacityLayout
from asymsparse.engine.runtime import validate_config, budget_at, due, refresh_routes
from asymsparse.engine.runtime import attention_call as _attention_call
from asymsparse.engine.dispatch import routing_prefix

def check_geometry(op, q, video_start):
    geometry = CapacityLayout.from_config(op.cfg)
    if (
        geometry.prefix != routing_prefix('minimax_h3', op.cfg)
        or geometry.prefix < video_start
        or video_start != geometry.video_start
        or q.shape[0] != video_start + prod(geometry.grid)
        or op.spatial is not None
    ):
        raise ValueError("V3 H3 geometry/prefix mismatch")


def attention_call(op, q, k, v, *, layer, step, video_start):
    check_geometry(op, q, video_start)
    return _attention_call(op, q, k, v, layer=layer, step=step, video_start=video_start)
