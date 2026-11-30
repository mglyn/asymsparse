"""python -m asymsparse.benchmarks.run --help"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
from asymsparse.engine.dispatch import get_backend
from asymsparse.engine.runtime import execute_sparse
from asymsparse.engine.memory import DEFAULT_EXTRA_MEMORY_BUDGET_MB, plan_routing, compensation_config
from . import routing, sparse, compensation, pipeline


def distribution(values):
    values = sorted(values)
    def quantile(p):
        i = (len(values)-1)*p
        lo = int(i)
        return values[lo] + (values[min(lo+1,len(values)-1)]-values[lo])*(i-lo)
    return dict(median_ms=statistics.median(values), p10_ms=quantile(.1), p90_ms=quantile(.9))


class Phases:
    def __init__(self):
        self.events = []

    @contextmanager
    def __call__(self, name):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        try:
            yield
        finally:
            end.record()
            self.events.append((name,start,end))

    def totals(self):
        torch.cuda.synchronize()
        result = {}
        for name,start,end in self.events:
            result[name] = result.get(name,0.) + start.elapsed_time(end)
        return result


def measure(fn, warmup, repetitions, prepare=lambda: None):
    for _ in range(warmup):
        prepare()
        result = fn()
        del result
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    gpu, wall = [], []
    for _ in range(repetitions):
        prepare()
        torch.cuda.synchronize()
        start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        t = time.perf_counter()
        start.record()
        result = fn()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter()-t)*1000)
        gpu.append(start.elapsed_time(end))
        del result
    peak = torch.cuda.max_memory_allocated()
    return dict(cuda=distribution(gpu), wall=distribution(wall), samples_cuda_ms=gpu,
                samples_wall_ms=wall, resident_allocated_bytes=resident,
                peak_allocated_bytes=peak, incremental_peak_bytes=peak-resident)


def profile(fn, repetitions, prepare=lambda: None):
    samples = {}
    for _ in range(repetitions):
        prepare()
        recorder = Phases()
        result = fn(recorder)
        for name,value in recorder.totals().items():
            samples.setdefault(name,[]).append(value)
        del result
    return {name:distribution(v) for name,v in samples.items()}


@torch.inference_mode()
def run_case(case, args):
    n,h,d = case['shape']
    prefix = case['prefix']
    torch.manual_seed(args.seed)
    q,k,v = [torch.randn(n,h,d,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
    backend = get_backend(q,prefix=prefix)
    router = backend.router(head_batch=args.guidance_heads, max_sequence_length=262144,
                            cluster_k=True, mask_k_layout='clustered', prefix=prefix,score_dtype=args.score_dtype)
    torch.cuda.synchronize()
    setup_start = time.perf_counter()
    memory_cfg = dict(extra_memory_budget_mb=args.extra_memory_budget_mb,
                      routing_workspace_mb=args.routing_workspace_mb,
                      guidance_head_batch=args.guidance_heads,guidance_score_dtype=args.score_dtype,
                      compensation_algorithm=args.compensation_algorithm)
    memory_plan = plan_routing(tuple(q.shape),prefix,memory_cfg)
    state = routing.run(router,q,k,args.budget,memory_plan=memory_plan)
    comp_cfg = compensation_config(dict(memory_cfg,compensation_workspace_mb=args.workspace_mb),state)
    workspace_mb = comp_cfg.get('compensation_workspace_mb')
    if args.extra_memory_budget_mb is not None:
        args.compensation_heads = comp_cfg['compensation_head_batch']
    sk,sv,exact,lse = sparse.run(backend,q,k,v,state)
    scratch = exact.clone()
    compensation.run(backend,q,sk,sv,scratch,lse,state,args.compensation_heads,workspace_mb,algorithm=args.compensation_algorithm)
    reference = execute_sparse(q,k,v,state,dict(memory_cfg,compensation_head_batch=args.compensation_heads,
                                               compensation_workspace_mb=workspace_mb))
    assert torch.isfinite(scratch).all(), 'Non-finite compensated result'
    assert torch.equal(reference,scratch), 'Composition disagrees with engine execution'
    del reference
    torch.cuda.synchronize()
    setup_seconds = time.perf_counter()-setup_start
    reset = lambda: scratch.copy_(exact)
    stages = {
        'routing': (lambda phase=None:routing.run(router,q,k,args.budget,phase,memory_plan=memory_plan,previous=state), lambda:None),
        'sparse': (lambda phase=None:sparse.run(backend,q,k,v,state,phase), lambda:None),
        'compensation': (lambda phase=None:compensation.run(backend,q,sk,sv,scratch,lse,state,
                            args.compensation_heads,workspace_mb,phase,algorithm=args.compensation_algorithm), reset),
    }
    if args.compensation_algorithm == 'shared':
        from asymsparse.backends.sm90.compensation.shared import workspace_plan
    else:
        from asymsparse.backends.sm90.compensation.k1_tail import workspace_plan
    cb, cq, cbytes = workspace_plan(n,h,args.compensation_heads,workspace_mb=workspace_mb,prefix=prefix)
    result = dict(case=case, memory_plan=state.get('memory_plan'), compensation_workspace_mb=workspace_mb, compensation_plan=dict(head_batch=cb,q_chunk=cq,payload_bytes=cbytes), setup_seconds=setup_seconds, validation='finite and bit-exact engine composition', stages={})
    for name,(fn,prepare) in stages.items():
        row = measure(fn,args.warmup,args.repetitions,prepare)
        row['instrumented_subphases'] = profile(fn,args.phase_repetitions,prepare)
        result['stages'][name] = row
        print(f"{case['name']} {name}: {row['cuda']['median_ms']:.3f} ms",flush=True)
    del stages,fn,prepare,reset,state,sk,sv,exact,lse,scratch
    result['stages']['pipeline'] = measure(
        lambda:pipeline.run(backend,router,q,k,v,args.budget,args.compensation_heads,args.workspace_mb,memory_cfg),
        args.warmup,args.repetitions)
    print(f"{case['name']} pipeline: {result['stages']['pipeline']['cuda']['median_ms']:.3f} ms",flush=True)
    return result


def source_hash():
    root=Path(__file__).resolve().parents[1]
    digest=hashlib.sha256()
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix in ('.py','.cu','.cuh'):
            digest.update(str(p.relative_to(root)).encode())
            digest.update(p.read_bytes())
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=['h3','wan','ltx'],default=['h3','wan','ltx'])
    parser.add_argument('--shape',nargs=3,type=int,metavar=('N','H','D'),help='Custom NHD instead of named cases')
    parser.add_argument('--prefix',type=int,choices=[0,512],default=512)
    parser.add_argument('--budget',type=float,default=.15)
    parser.add_argument('--routing-workspace-mb', type=float, default=None,
                        help='K1 scratch MiB; default is two Q/K arrays plus two permutations')
    parser.add_argument('--score-dtype',choices=['float32','bfloat16'],default='bfloat16')
    parser.add_argument('--compensation-algorithm',choices=['omitted','shared'],default='shared')
    parser.add_argument('--guidance-heads',type=int,default=4)
    parser.add_argument('--compensation-heads',type=int,default=2)
    parser.add_argument('--workspace-mb',type=int,default=1024)
    parser.add_argument('--extra-memory-budget-mb',type=float,default=DEFAULT_EXTRA_MEMORY_BUDGET_MB,
                        help='Compensation payload limit; routing has a separate automatic or explicit cap')
    parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--repetitions',type=int,default=20)
    parser.add_argument('--phase-repetitions',type=int,default=5)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--seed',type=int,default=217)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():parser.error('Output already exists; use a fresh path')
    if min(args.repetitions,args.phase_repetitions,args.threads,args.guidance_heads,args.compensation_heads,args.workspace_mb)<1 or args.warmup<0:
        parser.error('Counts must be positive; warmup may be zero')
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32=False
    cases=json.loads((Path(__file__).parent/'cases/production.json').read_text())
    cases=([dict(name='custom',shape=args.shape,prefix=args.prefix)] if args.shape else
           [dict(name=name,**cases[name]) for name in args.models])
    import flashinfer, triton
    try:
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip())
    except (subprocess.CalledProcessError,FileNotFoundError):commit,dirty=None,None
    gpu=torch.cuda.get_device_name()
    # This local machine has an internal H200 alias; other names stay unchanged.
    if gpu == 'NVIDIA L20X':gpu='NVIDIA H200'
    metadata=dict(scope='synthetic production-shape operator microbenchmark; not model E2E or quality',
        gpu=gpu,capability=torch.cuda.get_device_capability(),torch=torch.__version__,cuda=torch.version.cuda,
        flashinfer=flashinfer.__version__,triton=triton.__version__,commit=commit,dirty=dirty,
        source_sha256=source_hash(),command=sys.argv,configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},cases=[])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    for case in cases:
        metadata['cases'].append(run_case(case,args))
        args.out.write_text(json.dumps(metadata,indent=2)+'\n')
        torch.cuda.empty_cache()


if __name__=='__main__':main()
