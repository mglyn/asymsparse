"""Full Q/K regrouping plus current-score K1 selection."""
def run(router, q, k, budget, phase=None, memory_plan=None, previous=None):
    return router.refresh(q, k, budget=budget, rebuild_q=True, phase=phase,
                          memory_plan=memory_plan, previous=previous)
