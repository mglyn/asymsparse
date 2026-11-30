# Routing and compensation workspace

## Routing scratch

SM90 K1 selection accepts `routing_workspace_mb`. Omitted or `null` chooses
an automatic, linear default: **4 H M D + 8 H M bytes**, where M=N-prefix and
D=128. This equals two BF16 feature tensors plus two int32 permutations:
1033.775MiB for H3,1489.478MiB for Wan,1489.160MiB for LTX production shapes.
Very small shapes use the minimum executable scratch if padding/native state
exceeds that formula. A positive MiB value overrides the automatic cap; too-small
explicit limits raise before scoring. For example, `routing_workspace_mb: 512`
reproduces the fixed512MiB production-shape experiment.

`extra_memory_budget_mb` controls legacy v3.2 compensation separately. The default BF16
scorer and native radix selector retain their existing budget/tie-drop semantics.

The backend chooses a head batch that fits complete Q-group rows. If one head's
scores do not fit, it also chunks Q groups. Each score batch is selected and
released before computing the next. Thus no full quadratic score tensor needs
to reside in memory. The planner accepts shapes through N=291600; the enlarged
endpoint is checked for the isolated Wan 720p/321-frame,40-head,prefix512
benchmark. Existing model-recipe limits are unchanged. The bound does not reduce
arithmetic complexity.

The allowance includes padded BF16/FP32 scores, head-batched packed K, and a
conservative bound for two native selector plans. Q chunks select all active
head/Q rows in one call; only when Q is chunked is a bounded temporary mask needed
to scatter into the final mask. Complete Q rows write directly into the final
mask. Selector plans retain neither score tensors nor complete route masks.
Shape/plan changes clear the cache; the cache holds at most two plans. Planning
allocates no CUDA memory, and upstream selector scratch size is checked at runtime.

This is **not a total routing or GPU-memory limit**. Q/K input, grouping/graph
storage, permutations, linear Q means/metadata, BLAS-internal workspace, allocator
slack and persistent output masks are separate. Full-routing peak can exceed
the configured routing cap because clustering has its own linear intermediates.

## Compensation workspace

`extra_memory_budget_mb` still controls compensation payload, defaulting to
**4096 MiB**. Explicit `null` retains legacy compensation planning. The v3.2
omitted-token implementation prefers at most eight heads and shrinks the head/Q
batch when necessary. The v3.3 shared implementation always uses all heads with
linear per-K-group means; it ignores legacy workspace and batching settings.
Its means occupy H × ceil(M/128) × 512 bytes (about 8–11.5 MiB for the three
production shapes). V5 model adapters and the public benchmark default to this shared implementation. Explicit legacy recipes retain omitted-subset compensation.

## Planning and lifetime

All adapters use `WorkspacePolicy.prepare(shape, prefix)` at registration or first
use. Plans are reused across layers and steps; configuration is snapshotted.
Buffers are allocated when their stage runs and can be reused by the CUDA caching
allocator. This is not a preallocated arena or a guarantee of zero allocator calls.
Disabled compensation reserves no moments buffer.

## Persistent masks

Each layer/CFG state owns its bit-packed mask. Refresh overwrites that allocation;
there is no rollback copy or automatic eviction/offload. Persistent masks remain
quadratic and are excluded from both allowances. Changing cached layer count does
not change the routing batch plan. `mask_storage_bytes` counts unique storages;
`RoutingMemoryPlan.resident_mask_bytes` describes one layer. Its `peak_bytes` now
includes the planned scores, packed K and selector scratch, rather than scores
alone. No refresh or compensation schedule is changed.

## Validation

CPU tests cover automatic/explicit routing caps, compensation independence, BF16 alignment, invalid
shapes, mask aliasing, and compensation planning. GPU tests cover ragged Q/K/head
batches, changed inputs and budgets, in-place output, numerical attention, and
262K-token automatic Q chunking. The low-memory selection experiment records
paired H200 H3/Wan/LTX routing timings and memory; these are not model E2E peaks.
Historical memory-budget results retain their original planning rules.

## V5 grouping graphs

Q logit32 and K-self16 share K statistics. Sequential graphs on one device/stream share intermediate pools; static Q/K inputs remain per shape. Returned permutations are cloned so route reuse does not alias later replays. Graph buffers are outside routing/compensation allowances. `routing.grouping.clear_graph_cache()` explicitly releases v5 graphs at session boundaries; re-prime before measurement. No automatic eviction occurs inside formal inference. See [v5 memory validation](../../docs/coroute/v5/REPORT.md).
