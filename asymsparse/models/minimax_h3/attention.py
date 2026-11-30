"""MiniMax-H3 adapter for the shared FineRoute runtime."""
from asymsparse.engine.lifecycle import AttentionLifecycle
from .guide_v3 import validate_config, attention_call, refresh_routes

class FineRouteH3Attention(AttentionLifecycle):
    model = 'minimax_h3'
    max_sequence_length = 65535

    def __init__(self, path):
        super().__init__(path)
        from asymsparse.engine.dispatch import routing_prefix
        self.cfg.setdefault('capacity_layout', {})['protected_prefix'] = routing_prefix(self.model, self.cfg)
        if self.cfg.get("guidance_backend") != "coroute_v3":
            raise ValueError("Use the coroute_v3 runtime; older recipes require checkout f9b0171")
        validate_config(self.cfg)

    def refresh_routes(self, q, k, *, layer, step, budget=None, rebuild_q=False):
        return refresh_routes(self, q, k, layer=layer, step=step, budget=budget, rebuild_q=rebuild_q)

    def _call_impl(self, q, k, v, *, layer, step, video_start):
        return attention_call(self, q, k, v, layer=layer, step=step, video_start=video_start)
