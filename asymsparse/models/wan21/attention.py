"""Wan geometry/CFG adapter for the shared SM90 v5 runtime.

Layer keys supplied by the caller include CFG branch identity. The validated
Wan recipe retains the protected first512 tokens, even though all are video.
"""
import math
from asymsparse.models.minimax_h3.attention import FineRouteH3Attention
from asymsparse.engine.runtime import attention_call

class FineRouteWanAttention(FineRouteH3Attention):
    model = 'wan21'
    max_sequence_length = 75600

    def _call_impl(self, q, k, v, *, layer, step, video_start):
        n, h, d = q.shape
        grid = tuple(self.cfg['capacity_layout']['grid'])
        if (n, h, d, video_start) != (math.prod(grid), 40, 128, 0):
            raise ValueError('Wan requires configured video-only grid, H40/D128')
        if n > self.max_sequence_length:
            raise ValueError('Wan validated length limit is 75600')
        return attention_call(self, q, k, v, layer=layer, step=step, video_start=video_start)
