"""SM90 tensor-contract dispatch; existing operator shape policies are unchanged."""
import torch

def select_backend(shape, dtype, prefix=512, layout="NHD"):
    if (layout != 'NHD' or len(shape) != 3 or shape[-1] != 128
            or dtype != torch.bfloat16 or not isinstance(prefix, int) or prefix < 0 or prefix % 128
            or not prefix < shape[0] <= 291600 or shape[1] < 1
            or shape[0] * shape[1] > 2147483647):
        raise ValueError(f'Unsupported SM90 tensor contract: {shape}, {dtype}, {layout}, prefix={prefix}')
    from . import ops
    return ops
