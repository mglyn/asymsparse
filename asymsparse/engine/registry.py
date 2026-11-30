"""Model entry points. Hardware selection happens later, from actual tensors."""
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from asymsparse.paths import PACKAGE_ROOT


@dataclass(frozen=True)
class EngineProfile:
    model: str
    attention_module: str
    attention_class: str
    config: Path


PROFILES = {
    'minimax_h3': EngineProfile(
        model='minimax_h3',
        attention_module='asymsparse.models.minimax_h3.attention',
        attention_class='FineRouteH3Attention',
        config=PACKAGE_ROOT / 'models/minimax_h3/configs/v5.json',
    ),
}


def get_profile(model='minimax_h3', platform=None):
    # Legacy callers may pass H200; this never chooses a model class or kernel.
    if platform not in (None, 'H200'):
        raise ValueError('Legacy platform selector is retired; backend selection uses actual CUDA tensors')
    try:
        return PROFILES[model]
    except KeyError:
        raise ValueError(f'Unsupported model: {model}; available: {list(PROFILES)}') from None


def create_attention(config=None, *, model='minimax_h3', platform=None):
    profile = get_profile(model, platform)
    cls = getattr(import_module(profile.attention_module), profile.attention_class)
    return cls(config or profile.config)
