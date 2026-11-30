"""Demonstrates Standard (per-step refresh) and Turbo (reuse) denoising schedules."""
from __future__ import annotations

import argparse
import torch

from asymsparse import AsymSparseSession, clear_caches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("standard", "turbo"), default="turbo")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--dense-steps", type=int, default=10)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16384)
    parser.add_argument("--heads", type=int, default=16)
    args = parser.parse_args()

    session = AsymSparseSession(
        preset=args.preset,
        budget=0.15,
        dense_steps=args.dense_steps,
        prefix=512,
    )
    torch.manual_seed(0)
    for step in range(args.steps):
        for layer in range(args.layers):
            q, k, v = [
                torch.randn(args.seq_len, args.heads, 128, device="cuda", dtype=torch.bfloat16)
                for _ in range(3)
            ]
            out = session(q, k, v, layer=layer, step=step)
            assert out.shape == q.shape
        print(f"Step {step:02d} done ({'dense' if step < args.dense_steps else args.preset})")

    session.reset()
    clear_caches()


if __name__ == "__main__":
    main()
