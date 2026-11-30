# AsymSparse

**AsymSparse: Accelerating Video Generation with Asymmetric Attention Routing and Shared Compensation**

*Guanlin Mu<sup>1</sup>, Jianhan Wu<sup>2</sup>, Xiaoyang Qu<sup>2</sup>, Jianzong Wang<sup>2</sup>, Shuhan Qi<sup>3</sup>, Fuyin Wang<sup>4</sup>, Lingwei Kong<sup>2</sup>, Jun Yu<sup>1</sup>, Jing Xiao<sup>2</sup>*

<sup>1</sup>University of Science and Technology of China &nbsp;·&nbsp; <sup>2</sup>Ping An Technology &nbsp;·&nbsp; <sup>3</sup>Harbin Institute of Technology, Shenzhen &nbsp;·&nbsp; <sup>4</sup>Xiamen University

<p align="center">
  <img src="assets/teaser.png" alt="AsymSparse generated samples comparing dense attention and AsymSparse" width="100%"/>
</p>

## Overview

**AsymSparse** is a training-free online sparse attention framework for video diffusion models that decouples routing granularities across exact computation and residual compensation:

- **Asymmetric Routing (AR):** Combines content-adaptive Query-group sharing (capacity 128, deterministic local principal-direction partitioning in a 32-dim key-covariance response subspace) with **individual-key (K=1) selection** via bit-packed GPU masks.
- **Shared Residual Compensation (SRC):** Organizes keys independently into coarse compensation groups (capacity 128, 16-dim key-self subspace), computes one set of full-group `K/V` means shared across all Query groups, and weights each group by its per-Query-group omitted count `c_gb = |D_b \ E_g|` inside joint log-sum-exp normalization.
- **Unified Online Execution:** Shares `K/V` packing and group statistics across routing, exact sparse attention (compact FlashInfer FA3 on Hopper SM90 / FA2 bitmask on Ampere SM80), and shared compensation.

<p align="center">
  <img src="assets/overview.png" alt="AsymSparse architecture overview" width="100%"/>
</p>

---

## Main Results

Means over 16 paired videos per model on NVIDIA H200 at ~85% target sparsity (`budget=0.15`), with dense-reference fidelity evaluated against FlashInfer FA3:

| Model | Method | Sparsity | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | DiT Attn Time ↓ (s) | Attn Speedup ↑ | E2E Speedup ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MiniMax-H3** (768×1344, 124f) | FA3 (dense) | 0.00% | — | — | — | 164.00 | 1.00× | 1.00× |
| | ClusterAttention | 85.04% | 20.09 | 0.7217 | 0.2216 | 114.02 | 1.44× | 1.24× |
| | **AsymSparse** | 85.22% | **23.57** | **0.8097** | **0.1253** | 87.72 | 1.87× | 1.40× |
| | **AsymSparse-Turbo** | 85.22% | 22.54 | 0.7893 | 0.1516 | **69.56** | **2.36×** | **1.50×** |
| **LTX-2.5** (1088×1920, 361f) | FA3 (dense) | 0.00% | — | — | — | 38.73 | 1.00× | 1.00× |
| | ClusterAttention | 84.70% | 31.10 | 0.9349 | 0.0641 | 17.08 | 2.27× | 1.33× |
| | **AsymSparse** | 85.06% | **34.07** | **0.9631** | **0.0366** | **15.92** | **2.43×** | **1.33×** |
| **Wan2.1-14B** (720×1280, 81f) | FA3 (dense) | 0.00% | — | — | — | 719.13 | 1.00× | 1.00× |
| | ClusterAttention | 84.94% | 24.97 | 0.8668 | 0.0920 | 368.88 | 1.95× | 1.53× |
| | **AsymSparse** | 85.07% | **27.23** | **0.9090** | **0.0617** | 337.23 | 2.13× | 1.57× |
| | **AsymSparse-Turbo** | 85.07% | 24.46 | 0.8542 | 0.1011 | **295.88** | **2.43×** | **1.67×** |

---

## Requirements & Installation

### Validated Environment

- **GPU:** NVIDIA Hopper **SM90** (H100 / H200 — primary backend, FlashInfer FA3 + compact sparse mainloop) or NVIDIA Ampere **SM80** (A100 — FlashInfer FA2 bitmask backend)
- **Tensor contract:** Contiguous CUDA `bfloat16` `Q/K/V` in `NHD` layout `[N, H, 128]`
- **Software stack (paper experiments):** Python 3.12, PyTorch 2.13 / CUDA 13.0 (compatible with CUDA 12/13 toolkits with `nvcc`), Triton ≥ 3.1 (paper uses 3.7.1), `flashinfer-python==0.6.18` (pinned for exact header checksum verification), and optional `tilelang>=0.1.12` (for Hopper SM90 WGMMA compensation moments if enabled)

### Install

```bash
git clone https://github.com/mglyn/asymsparse.git
cd asymsparse
pip install -e .
```

JIT-compiled CUDA kernels are cached under `~/.cache/asymsparse` (override via `ASYMSPARSE_CACHE_DIR`). Make sure `nvcc` is available in `PATH` or set `CUDA_HOME`.

---

## Quickstart

### 1. Stateless Online Attention

```python
import torch
from asymsparse import asymsparse_attention

# Contiguous CUDA BF16 tensors in NHD layout [N, H, 128]
q = torch.randn(32768, 32, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(32768, 32, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn(32768, 32, 128, device="cuda", dtype=torch.bfloat16)

out = asymsparse_attention(q, k, v, budget=0.15, prefix=512)
```

### 2. Multi-Step Denoising Session (`Standard` vs `Turbo`)

```python
from asymsparse import AsymSparseSession, clear_caches

# Standard: 10 dense steps, then refresh Q/K groups & K1 masks every sparse step
# Turbo:    10 dense steps, refresh at steps 10, 11, 12, then reuse routes
session = AsymSparseSession(preset="turbo", budget=0.15, dense_steps=10, prefix=512)

for step in range(50):
    for layer in range(num_layers):
        out = session(q, k, v, layer=layer, step=step)

session.reset()   # Clear per-request route state before the next video
clear_caches()    # Optional: release cached CUDA graphs on session boundaries
```

See runnable scripts in [`examples/quickstart.py`](examples/quickstart.py) and [`examples/video_session.py`](examples/video_session.py), and paper presets under [`configs/`](configs/).

---

## Operator Microbenchmarks & Tests

Run synthetic operator benchmarks (no model weights required) on SM90 or SM80:

```bash
# Single production shape (h3 / wan / ltx)
python -m asymsparse.benchmarks.run --case h3 --budget 0.15

# Full latency breakdown (routing / layout / sparse / shared compensation)
python -m asymsparse.benchmarks.execution_breakdown
```

Run contract & GPU tests:

```bash
pytest tests/
```

---

## Repository Structure

```text
asymsparse/
├── api.py                   # High-level asymsparse_attention & AsymSparseSession API
├── paths.py                 # Cache directory & nvcc discovery
├── engine/                  # Backend dispatch, runtime scheduling, workspace & memory policy
├── backends/
│   ├── interface.py         # Unified backend protocol
│   ├── _clustering/         # Self-contained MIT-licensed clustering primitives
│   ├── sm90/                # Hopper backend: v5 grouping, radix K1 selector, compact FA3, SRC
│   └── sm80/                # Ampere backend: FA2 bitmask sparse + v5 routing & SRC
├── models/                  # Model geometry adapters (MiniMax-H3, Wan2.1, LTX-2.5)
└── benchmarks/              # Synthetic operator microbenchmark suite
configs/                     # Validated Standard & Turbo presets for H3, Wan2.1, and LTX-2.5
examples/                    # Standalone quickstart & multi-step session examples
tests/                       # Contract, memory, runtime, and GPU numerical tests
```

---

## Limitations & Hardware Notes

- **Supported architectures:** Currently validated for **SM90** (Hopper: H100/H200) and **SM80** (Ampere: A100). Other compute capabilities raise an explicit error rather than silently falling back.
- **SM80 constraints:** Currently restricted to `prefix=512` and `N <= 65535`; SM90 supports any 128-aligned `prefix >= 0` and longer sequences (`N <= 262144` tested on LTX-2.5).
- **FlashInfer version pin:** `sm90/sparse/build.py` and `sm80/sparse/flashinfer_bitmask.py` verify the SHA-256 checksum of FlashInfer `0.6.18` headers before compiling custom producer patches.

---

## License & Acknowledgments

AsymSparse is released under the [Apache License 2.0](LICENSE). It adapts MIT-licensed clustering primitives from [ClusterAttention](https://github.com/kaspernordenram/ClusterAttention) and builds on [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (Apache-2.0) and [FlashAttention-3](https://github.com/Dao-AILab/flash-attention) (BSD-3-Clause). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full attribution.

## Citation

```bibtex
@article{mu2026asymsparse,
  title={AsymSparse: Accelerating Video Generation with Asymmetric Attention Routing and Shared Compensation},
  author={Mu, Guanlin and Wu, Jianhan and Qu, Xiaoyang and Wang, Jianzong and Qi, Shuhan and Wang, Fuyin and Kong, Lingwei and Yu, Jun and Xiao, Jing},
  journal={arXiv preprint},
  year={2026}
}
```
