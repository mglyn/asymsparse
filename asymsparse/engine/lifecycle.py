"""Request-local timing and state shared by the SM90 model adapters."""
import json
import time
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace
import torch

class AttentionLifecycle:
    def __init__(self, path):
        self.cfg = json.loads(Path(path).read_text())
        self.cfg.setdefault('grouping_algorithm', 'v5')
        self.cfg.setdefault('compensation_algorithm', 'shared')
        self.backend = SimpleNamespace(states={}, config=SimpleNamespace(
            early_dense_steps=self.cfg['dense_steps'], refresh_every=1000000))
        from .memory import WorkspacePolicy
        self.workspace_policy = WorkspacePolicy(self.cfg)
        self.spatial = None
        self.plans = {}
        self.events = []
        self.layer_calls = []
        self.guide_memory = []
        self.sparse_memory = []
        torch.backends.cuda.matmul.allow_tf32 = False

    @contextmanager
    def phase(self,name,step,layer):
        measure_memory = step == self.cfg['dense_steps']-1 and self.cfg.get('measure_guide_memory',False)
        if measure_memory:
            torch.cuda.reset_peak_memory_stats()
            memory_before=torch.cuda.memory_allocated()
        a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2));a.record()
        start=time.perf_counter()
        yield
        host_ms=(time.perf_counter()-start)*1000;b.record()
        self.events.append((step,layer,name,a,b,host_ms))
        if measure_memory:
            self.guide_memory.append(dict(step=step,layer=layer,phase=name,
                allocated_before_bytes=memory_before,allocated_after_bytes=torch.cuda.memory_allocated(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved()))

    @torch.inference_mode()
    def __call__(self,q,k,v,*,layer,step,video_start):
        if step >= self.cfg['dense_steps'] and self.cfg.get('measure_sparse_memory',False):
            before=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out=self._call_impl(q,k,v,layer=layer,step=step,video_start=video_start)
            self.sparse_memory.append(dict(step=step,layer=layer,
                allocated_before_bytes=before,allocated_after_bytes=torch.cuda.memory_allocated(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved()))
            return out
        return self._call_impl(q,k,v,layer=layer,step=step,video_start=video_start)

    def finish(self,folder):
        rows=[dict(step=s,layer=l,phase=p,gpu_ms=a.elapsed_time(b),host_enqueue_ms=host) for s,l,p,a,b,host in self.events]
        total={}
        for row in rows:total[row['phase']]=total.get(row['phase'],0)+row['gpu_ms']
        cpu_bytes=sum({x.untyped_storage().data_ptr():x.untyped_storage().nbytes() for st in self.plans.values() for x in st.values() if isinstance(x,torch.Tensor) and x.device.type=='cpu'}.values())
        gpu_bytes=sum({x.untyped_storage().data_ptr():x.untyped_storage().nbytes() for st in self.plans.values() for x in st.values() if isinstance(x,torch.Tensor) and x.device.type=='cuda'}.values())
        Path(folder,'qr64-phases.json').write_text(json.dumps(dict(config=self.cfg,rows=rows,total_ms=total,
            layer_calls=self.layer_calls,cpu_state_bytes=cpu_bytes,gpu_state_bytes=gpu_bytes,
            guide_memory=self.guide_memory,sparse_memory=self.sparse_memory,
            sparse_memory_scope='Per complete sparse attention call, allocated peak includes resident DiT/QKV and current layer temporaries. Extra is peak minus call-entry allocated. No added CUDA synchronization; resetting peaks invalidates request-wide peak comparisons.',
            guide_memory_scope='Optional per-phase PyTorch allocator counters including resident DiT/activations; no extra synchronization. Peak counters reset at each guide phase; request-wide peak is not comparable when enabled.',
            runtime_version=("v5" if self.cfg.get("grouping_algorithm", "v5") == "v5" else "legacy-mutual"),
            grouping_algorithm=self.cfg.get("grouping_algorithm", "v5"),
            implementation=("Shared K/V representatives with online omitted counts."
                            if self.cfg.get('compensation_algorithm','omitted') == 'shared' else
                            "Exact omitted-subset K/V representatives and compensation."),
            timing='CUDA-event phase elapsed on inference stream; includes host starvation/synchronization. Host enqueue durations overlap GPU work and are not additive to GPU durations.'),indent=2)+'\n')

    def reset(self):
        self.plans.clear();self.events.clear();self.layer_calls.clear();self.backend.states.clear();self.guide_memory.clear();self.sparse_memory.clear()
        if hasattr(self, "v3_router"):
            self.v3_router.reset()
