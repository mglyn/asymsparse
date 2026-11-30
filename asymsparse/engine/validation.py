"""Explicit route audits; never run implicitly in the fast path."""
import torch

def audit_mask(mask, counts, n):
    """Explicit verification only; no mandatory D2H or audit in the fast path."""
    words = mask.to(torch.int64)
    bits = words - ((words >> 1) & 0x55555555)
    bits = (bits & 0x33333333) + ((bits >> 2) & 0x33333333)
    bits = (bits + (bits >> 4)) & 0x0F0F0F0F
    actual = (((bits * 0x01010101) >> 24) & 255).sum(-1)
    if not torch.equal(actual, (counts * 128).clamp(max=n - 512)):
        raise RuntimeError("Route mask popcount differs from scheduled quota")
