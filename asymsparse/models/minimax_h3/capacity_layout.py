"""MiniMax-H3 token semantics for capacity clustering; no CUDA tuning here."""
from dataclasses import dataclass

@dataclass(frozen=True)
class CapacityLayout:
    grid: tuple = (37,18,32)
    brick: tuple = (2,8,8)
    prefix: int = 512
    video_start: int = 441

    @classmethod
    def from_config(cls,cfg):
        spec=cfg.get('capacity_layout',{})
        return cls(tuple(spec.get('grid',(37,18,32))),tuple(spec.get('brick',(2,8,8))),
                   spec.get('protected_prefix',512),spec.get('video_start',441))
