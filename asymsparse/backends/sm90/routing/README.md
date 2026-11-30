# SM90 v3.2 routing

公共构造入口：`asymsparse.engine.dispatch.create_router(model, config)`。

`centroid.py`：确定性 Q/K 分组 → Q组均值 → 当前 K1 代理分数 → 精确选择 → 返回独立路由快照。`backends/sm90/cluster_q.py` 与 `stable_partition.py` 负责分组；`native_select.py` 负责原生 radix 选择，`dynamic_select.py` 保留其长shape fallback依赖。

预算/刷新策略由 `engine/runtime.py` 管理，模型前缀与长度范围由 `engine/dispatch.py` 管理。shape 内部分块仍由具体算子决定。16K候选只在 profile 中，默认分发未改变。

旧交换、两趟真实mass统计、v4在线控制及SM80实现请检出 `f9b0171`。
