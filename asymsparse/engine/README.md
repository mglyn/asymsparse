# Model-independent scheduling and hardware dispatch

`registry.py` registers model entry points only. Model adapters own token semantics, shape/layout metadata and model step hooks. Directory names do not encode GPU architectures.

`runtime.py` handles dense/refresh/reuse/compensation policy and calls an operator bundle selected by `dispatch.py`. Selection uses actual tensor compute capability, shape, dtype, NHD layout and protected prefix. Dispatch is cached on metadata, never route tensors. Implemented bundles are `backends/sm90/ops.py` and `backends/sm80/ops.py`; unsupported architectures/contracts raise an error. No performance autotuning or new K1 chunk policy is introduced.

The bundle supplies dense attention, router construction, KV packing, exact sparse attention and compensation. Its components retain their existing shape- and workspace-dependent launch planning. Budgets, refresh schedules and workspace limits remain algorithm configuration, not hardware names in model classes.

The historical `platform='H200'` API/CLI argument is accepted only for command compatibility; it neither selects a model class nor overrides the actual device. Default operation does not require it. Current default model configuration is `models/minimax_h3/configs/v5.json`; model configs remain hardware-independent. V5 uses logit32 Q features and K-self16 features with capacity-128 principal-direction partitions.

LTX creates its router on the first actual input, so dispatch does not guess hardware at model construction. H3/Wan use the same lazy route construction. Dense calls also go through dispatch. Existing model-specific validated length limits remain separate from selecting a backend.

`engine/dispatch.py` selects the hardware family; `backends/sm90/dispatch.py` validates the tensor contract. The shared structural interface is `backends/interface.py`. SM80 supports BF16 NHD128, prefix512, 512<N≤65535; only H3 is validated here.

Routing uses a configurable `routing_workspace_mb` score/packed-K/selector allowance; its automatic default equals two BF16 Q/K feature tensors plus two int32 permutations. `extra_memory_budget_mb: 4096` (4 GiB) controls legacy v3.2 compensation payload only; saved masks are excluded and reported separately. Refresh overwrites existing masks; it does not allocate a rollback copy. See [the exact scope and failure behavior](MEMORY.md).

`compensation_algorithm` selects `shared` (v5 model default) or explicit `omitted` (legacy omitted-subset means).
The shared variant requires clustered masks and reordered K/V. It stores only
two BF16 vectors per K group and head; omitted counts are decoded online in the
consumer. The shared consumer always uses all heads and ignores legacy compensation
workspace/batch limits. This selection is model-independent; route/mask lifetime and
the routing workspace policy are unchanged. A shared configuration also works in
the Wan/LTX adapters through this engine option.

Joint clustering retains its own CUDA Graph inputs and cloned permutation outputs.
Current NHD Q/K views are copied directly into graph inputs with a vectorized
Triton kernel shared by SM80/SM90; other HND strides use `copy_`. The rest of the attention call remains
eager. This does not capture the complete DiT or change route refresh schedules.

For shared compensation, `execute_sparse` calls backend `pack_kv_with_means`
and passes the resulting all-head BF16 representatives to `compensate`. They
are local to the current call, never stored in route state. Legacy omitted
compensation and uncompensated execution retain ordinary K/V packing.

V5 uses per-device/per-stream shared graph intermediate pools and clones returned route orders. Prime every required shape before formal measurement; call `routing.grouping.clear_graph_cache()` only at an explicit session boundary before re-priming. Saved mask/route clones remain valid. Multiple shapes still retain distinct static Q/K graph inputs.
