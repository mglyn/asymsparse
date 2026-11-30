import torch

def select_backend(shape, dtype, prefix=512, layout='NHD'):
    if (layout != 'NHD' or len(shape) != 3 or shape[-1] != 128
            or dtype != torch.bfloat16 or prefix != 512
            or not 512 < shape[0] <= 65535 or shape[1] < 1):
        raise ValueError(f'Unsupported SM80 tensor contract: {shape}, {dtype}, {layout}, prefix={prefix}')
    from . import ops
    return ops
