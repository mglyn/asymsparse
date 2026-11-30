# AsymSparse on Ampere (A100 / SM80)

Validated contract: contiguous CUDA `bfloat16` `Q/K/V` in `NHD` layout `[N, H, 128]`, `prefix=512`, `512 < N <= 65535`.

- **Grouping:** v5 logit-32 Q and key-self-16 K features with deterministic capacity-128 local principal-direction partitioning. CUDA graph pools are scoped per device and stream; retained route clones survive shape changes and graph resets.
- **Selection:** BF16 centroid/K1 scoring with bounded workspace, radix selection with whole-boundary-tie dropping, and exported actual selected counts.
- **Dense & Sparse Attention:** FlashInfer FA2 (`flashinfer-python==0.6.18`, SHA-256 header pin in `sparse/flashinfer_bitmask-source.json`), with fused CTA bitmask decoding, Q-order mapping, and optional FP32 log2 LSE output.
- **Compensation:** Shared K128/V128 BF16 means fused with KV packing, online omitted counts, and joint LSE merge.

## Running SM80 Verification & Tests

```bash
# Contract & selector tests (set FINEROUTE_GPU_TESTS=1 on an SM80 GPU for CUDA cases)
pytest tests/sm80/ -v

# Standalone SM80 verification script
python -m asymsparse.backends.sm80.verify \
  --config asymsparse/models/minimax_h3/configs/v5_sm80_480.json \
  --out /tmp/sm80-v5.json
```
