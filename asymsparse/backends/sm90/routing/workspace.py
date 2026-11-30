"""Bounded routing scratch with a linear default and an optional explicit cap."""
from dataclasses import asdict, dataclass
from functools import lru_cache

# Scores + packed K + two selector plans. Persistent route masks, linear
# Q means/permutations, grouping, BLAS scratch and allocator slack are separate.
ROUTING_WORKSPACE_BYTES = 512 * 1024**2
SELECTOR_BYTES_PER_ROW = 4096


@dataclass(frozen=True)
class RoutingMemoryPlan:
    limit_bytes: int
    resident_mask_bytes: int
    head_batch: int
    q_chunk: int
    score_bytes: int
    packed_key_bytes: int = 0
    selector_bytes: int = 0

    @property
    def peak_bytes(self):
        return self.score_bytes + self.packed_key_bytes + self.selector_bytes

    def as_dict(self):
        return dict(asdict(self), peak_bytes=self.peak_bytes)


@lru_cache(maxsize=256)
def routing_plan(n, heads, prefix, element_bytes=2, workspace_bytes=None):
    """Prefer complete Q rows per head, then chunk Q; bound scratch independently of N².

    BF16 GEMM pads K to eight. Selector cache holds at most two plans; partial
    Q chunks additionally own bounded mask scratch before scattering to output.
    4096 bytes/row covers native radix state, counts and small metadata through
    the supported 291600-token range, checked against actual allocations too.
    """
    m = n - prefix
    if m < 1 or heads < 1 or element_bytes not in (2, 4):
        raise ValueError('Invalid routing shape or score dtype')
    if n > 291600:
        raise ValueError('Fixed SM90 routing workspace supports N <= 291600')
    groups, words = (m + 127)//128, (m + 31)//32
    width = (m + 7)//8*8 if element_bytes == 2 else m
    packed = width * 128 * 2
    # Small single-CTA selectors allocate only counts, no radix row state.
    selector_row = 32 if m <= 16384 else SELECTOR_BYTES_PER_ROW
    minimum = packed + width * element_bytes + 2 * (selector_row + words * 4)
    # Two BF16 feature arrays and two int32 permutations (D=128).
    default = 4 * heads * m * 128 + 8 * heads * m
    limit = max(default, minimum) if workspace_bytes is None else workspace_bytes
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError('Routing workspace bytes must be a positive integer')
    per_row = width * element_bytes + 2 * selector_row
    batch = min(heads, max(1, limit // (packed + groups * per_row)))
    chunk = min(groups, (limit//batch - packed)//per_row)
    scratch_row = selector_row
    if chunk < groups:
        scratch_row += words * 4
        per_row = width * element_bytes + 2 * scratch_row
        chunk = min(groups, (limit//batch - packed)//per_row)
    if chunk < 1:
        raise ValueError('Routing workspace cannot fit packed K and one score row')
    return RoutingMemoryPlan(
        limit, heads * groups * words * 4, batch, chunk,
        batch * chunk * width * element_bytes, batch * packed,
        2 * batch * chunk * scratch_row,
    )


def fixed_routing_plan(n, heads, prefix, element_bytes=2):
    """Archived 512MiB policy for reproducible comparisons."""
    return routing_plan(n, heads, prefix, element_bytes, ROUTING_WORKSPACE_BYTES)
