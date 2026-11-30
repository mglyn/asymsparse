"""Retain layer state only when routing or grouping is reused across calls."""


def fresh_every_step(cfg):
    if cfg.get('q_regroup_every',0)==1:
        # The shared runtime refreshes support whenever grouping is rebuilt.
        return True
    end=cfg.get('num_inference_steps')
    if not isinstance(end,int):return False
    steps=set(range(cfg['dense_steps'],end))
    return bool(steps) and steps.issubset(cfg.get('q_regroup_steps',[])) and steps.issubset(cfg.get('mask_refresh_steps',[]))


def route_storage_mode(cfg):
    mode=cfg.get('route_state_retention','auto')
    if mode in ('per_layer','all_layers_separate_cfg_branches'):
        return 'per_layer'
    if mode not in ('auto','shared_workspace'):
        raise ValueError(f'Unknown route state retention: {mode}')
    fresh=fresh_every_step(cfg)
    if mode=='shared_workspace' and not fresh:
        raise ValueError('A shared route workspace requires fresh grouping and support every sparse step')
    return 'shared_workspace' if fresh else 'per_layer'
