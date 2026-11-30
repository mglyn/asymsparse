# Operator Microbenchmarks

Synthetic-tensor microbenchmarks for AsymSparse routing, exact sparse attention, shared residual compensation, and end-to-end operator execution — no model weights required.

## Quick Run

```bash
# Run a single production shape (h3 / wan / ltx) on SM90 or SM80
python -m asymsparse.benchmarks.run \
  --case h3 --budget 0.15 --out results/h3_s85.json

# Run all production shapes
python -m asymsparse.benchmarks.run \
  --case all --budget 0.15 --out results/all_s85.json

# Stage latency breakdown (routing / layout / sparse / shared compensation)
python -m asymsparse.benchmarks.execution_breakdown
```

Production shapes are defined in `cases/production.json`:
- `h3`: `[37737, 56, 128]`, `prefix=512` (MiniMax-H3 768×1344, 124 frames)
- `wan`: `[75600, 40, 128]`, `prefix=512` (Wan2.1-14B 720×1280, 81 frames)
- `ltx`: `[93840, 32, 128]`, `prefix=0` (LTX-2.5 1088×1920, 361 frames)
