# Hardware backends

Engine consumes `AttentionBackend` from `interface.py`; model adapters do not select hardware kernels.

`sm90/` owns routing (Q/K grouping, scores, K selection), sparse execution (packing and FlashInfer adapter), and compensation (omitted K/V aggregation and output merge). `dispatch.py` checks shape/dtype/layout; existing selector and workspace policies remain inside their operators. V5 grouping is implemented in `sm90/routing/grouping.py` and `principal_partition.py`; selector, sparse and compensation kernels retain their validated implementations.

SM80 implements the same interface with FlashInfer FA2 dense/sparse and reuses the portable v5 grouping, K1 selector, KV pack and shared compensation. Its current validated contract is H3 BF16 NHD128, prefix512, N≤65535. See [SM80 dependencies, configuration and evidence](sm80/README.md).

Operator tests: `tests/`. Run all layers with `python -m asymsparse.tests`; GPU tests require an allocated GPU and `FINEROUTE_GPU_TESTS=1`.
