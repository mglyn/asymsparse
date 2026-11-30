"""SM80 FlashInfer FA2 math with bounded K1 bitmask decoding and fused Q mapping.

Compile independently before model inference. Model routing/budget parameters remain
in the model layer; Q128/K64, decode128 words and load-unroll2 are SM80 execution choices.
"""
import ctypes
import fcntl
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import subprocess

import torch
from asymsparse.paths import cache_root, find_nvcc


@lru_cache(maxsize=1)
def extension():
    import flashinfer
    include = Path(flashinfer.__file__).resolve().parent / 'data/include'
    source = Path(__file__).with_suffix('.cu')
    provenance = json.loads(Path(__file__).with_name('flashinfer_bitmask-source.json').read_text())
    prefill = include / 'flashinfer/attention/prefill.cuh'
    if hashlib.sha256(prefill.read_bytes()).hexdigest() != provenance['expected_prefill_sha256']:
        raise RuntimeError('FlashInfer prefill header changed; revalidate AsymSparse SM80 math before updating its source pin')
    nvcc = find_nvcc()
    flags = ['-std=c++17', '-O3', '--use_fast_math', '-lineinfo', '-arch=sm_80',
             '--shared', '-Xcompiler', '-fPIC', '-Xptxas=-v,-warn-spills']
    digest = hashlib.sha256(source.read_bytes())
    for header in sorted((include/'flashinfer').rglob('*.cuh')):
        digest.update(str(header.relative_to(include)).encode());digest.update(header.read_bytes())
    digest.update(subprocess.check_output([nvcc, '--version']));digest.update(repr(flags).encode())
    folder = cache_root() / 'sm80-flashinfer-bitmask' / digest.hexdigest()[:20]
    folder.mkdir(parents=True, exist_ok=True)
    library = folder/'kernel.so'
    with (folder/'compile.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            temporary = folder/'kernel.tmp.so'
            result = subprocess.run([str(nvcc), *flags, '-I'+str(include), str(source), '-o', str(temporary)],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (folder/'compile.log').write_text(result.stdout)
            if result.returncode:
                temporary.unlink(missing_ok=True)
                raise RuntimeError('CoRoute FlashInfer compilation failed:\n'+result.stdout[-6000:])
            temporary.replace(library)
    lib = ctypes.CDLL(str(library))
    fn = lib.run_fused
    fn.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*3 + [ctypes.c_ulonglong]
    fn.restype = ctypes.c_int
    lib.run_fused_lse.argtypes = fn.argtypes + [ctypes.c_void_p]
    lib.run_fused_lse.restype = ctypes.c_int
    return lib, fn


def attention(q, k, v, mask, order, *, return_lse=False):
    """Original-Q O; optional FP32 log2 LSE [H,N] in packed-Q order.

    LSE exports the existing FA2 online state; no extra QK or softmax pass.
    """
    if q.ndim != 3 or q.shape[-1] != 128 or q.shape[0] <= 512:
        raise ValueError('SM80 bitmask requires NHD with D128 and protected prefix512')
    n, h, _ = q.shape
    if any(x.shape != q.shape or x.dtype != torch.bfloat16 or not x.is_contiguous()
           or not x.is_cuda or x.device != q.device for x in (q, k, v)):
        raise ValueError('Q/K/V must be contiguous BF16 CUDA tensors with matching shape/device')
    if mask.shape != (h, (n-512+127)//128, (n-512+31)//32) or mask.dtype != torch.uint32:
        raise ValueError('Expected uint32 K1 bitmask for each head/Q128 group')
    if order.shape != (h, n-512) or order.dtype != torch.int32:
        raise ValueError('Expected int32 per-head video Q permutation')
    if any(not x.is_contiguous() or x.device != q.device for x in (mask, order)):
        raise ValueError('Mask/order must be contiguous and on the Q device')
    with torch.cuda.device(q.device):
        if torch.cuda.get_device_capability(q.device) != (8, 0):
            raise ValueError('This backend is validated for SM80')
        lib, fn = extension()
        out = torch.empty_like(q)
        args = (q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), mask.data_ptr(),
                order.data_ptr(), n, h, 1, torch.cuda.current_stream(q.device).cuda_stream)
        if return_lse:
            lse = torch.empty((n, h), device=q.device, dtype=torch.float32)
            code = lib.run_fused_lse(*args, lse.data_ptr())
        else:
            code = fn(*args)
        if code:
            raise RuntimeError(f'CoRoute FlashInfer CUDA launch error {code}')
    return (out, lse.T.contiguous()) if return_lse else out


def resources():
    lib, _ = extension()
    values = (ctypes.c_int*4)()
    lib.resources(values)
    return dict(zip(('registers', 'local_bytes', 'shared_bytes', 'resident_ctas'), values))
