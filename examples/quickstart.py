"""Minimal standalone AsymSparse online attention check on SM90 (H100/H200) or SM80 (A100)."""
from __future__ import annotations

import argparse
import torch

from asymsparse import asymsparse_attention
from asymsparse.engine.dispatch import get_backend


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=32768)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--budget", type=float, default=0.15)
    parser.add_argument("--prefix", type=int, default=512)
    args = parser.parse_args()

    torch.manual_seed(0)
    q, k, v = [
        torch.randn(args.seq_len, args.heads, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    ]

    dense = get_backend(q, prefix=args.prefix).dense(q, k, v)
    out = asymsparse_attention(q, k, v, budget=args.budget, prefix=args.prefix)

    rel_l2 = (out.float() - dense.float()).norm() / dense.float().norm().clamp_min(1e-6)
    print(f"Shape: {tuple(q.shape)}, budget={args.budget}, prefix={args.prefix}")
    print(f"Relative L2 vs dense FlashInfer: {rel_l2.item():.4f}")


if __name__ == "__main__":
    main()
