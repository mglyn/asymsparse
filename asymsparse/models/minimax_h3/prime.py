"""Optional same-worker kernel-only priming, before the timed model request."""
import json
from pathlib import Path
import torch

@torch.inference_mode()
def prime_from_config(path):
    cfg=json.loads(Path(path).read_text())
    if not cfg.get('prime_before_request',False):
        return
    from asymsparse.models.minimax_h3.attention import FineRouteH3Attention
    n,h,d=cfg['prime_shape']
    # Synthetic attention only. Preserve model sampling RNG and discard routes;
    # this never calls the model/denoiser and never primes with future activations.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(43)
        q,k,v=[torch.randn(n,h,d,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
        op=FineRouteH3Attention(path)
        guide=cfg['dense_steps']
        steps=[0,guide,guide+1]
        for refresh in cfg.get('guidance_refresh_steps',[]):
            steps.extend((refresh,refresh+1))
        if cfg.get('guidance_backend')in ('coroute_v3',):
            if 'compensation_steps' in cfg and cfg['compensation_steps']:
                steps.extend((cfg['compensation_steps'][0], cfg['compensation_steps'][-1]+1))
            steps.extend(cfg.get('mask_refresh_steps',[]))
            steps.extend(cfg.get('q_regroup_steps',[]))
            steps.extend(x['step'] for x in cfg.get('budget_schedule',[]))
        for step in sorted(set(steps)):
            # A request-wide mask cap can change the head batch as layers accrue.
            # Benchmark launchers may prime the full layer traversal so each
            # budget-derived specialization exists before measured inference.
            for layer in cfg.get('prime_layers', [25]):
                out=op(q,k,v,step=step,layer=layer,video_start=cfg['capacity_layout']['video_start'])
        torch.cuda.synchronize()
        op.reset()
        del out,op,q,k,v
    torch.cuda.empty_cache()
