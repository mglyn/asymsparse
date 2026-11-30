"""Compact SM90 backend; no expanded page indices or host planner."""
from functools import lru_cache
import ctypes
from contextlib import nullcontext
import torch
import numpy as np
from .build import build
from .layout import q_layout

@lru_cache(None)
def extension(words=128,unroll=0,producer_regs=104,prefix=512):
 lib=ctypes.CDLL(str(build(words,unroll,producer_regs,prefix)))
 lib.run.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*2+[ctypes.c_ulonglong];lib.run.restype=ctypes.c_int
 lib.run_lse.argtypes=[ctypes.c_void_p]*8+[ctypes.c_int]*2+[ctypes.c_ulonglong];lib.run_lse.restype=ctypes.c_int
 lib.resources.argtypes=[ctypes.POINTER(ctypes.c_int)];lib.resources.restype=ctypes.c_int
 return lib

def route_counts(mask, prefix=512):
 """Once per refresh; CPU uint32 mask -> compact int32 token counts, prefix included."""
 if mask.device.type!='cpu':raise ValueError('Prepare counts from existing CPU route state')
 lut=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
 count=lut[mask.contiguous().numpy().view(np.uint8)].sum(axis=-1,dtype=np.int32)+prefix
 return torch.from_numpy(count)

class CompactFA3:
 def __init__(self,n,h,mask,counts,words=128,unroll=0,producer_regs=104,prefix=512):
  if not isinstance(prefix,int) or prefix<0 or prefix%128 or n <= prefix or h <= 0 or n*h > 2147483647:
   raise ValueError('Require aligned nonnegative prefix<N and N*H within int32 scheduler dimensions; element offsets stay int64')
  if torch.cuda.get_device_capability(mask.device)!=(9,0):
   raise ValueError('Compact backend requires Hopper SM90')
  self.prefix=prefix
  self.n,self.h,self.mask,self.counts=n,h,mask,counts;self.lib=extension(words,unroll,producer_regs,prefix)
  assert mask.shape==(h,(n-prefix+127)//128,(n-prefix+31)//32) and mask.dtype==torch.uint32
  assert counts.shape==mask.shape[:2] and counts.dtype==torch.int32
  assert mask.is_cuda and counts.device==mask.device and mask.is_contiguous() and counts.is_contiguous()
 def __call__(self,q,k,v,order,return_lse=False,phase=None):
  phase=phase or (lambda name: nullcontext())
  n,h=self.n,self.h
  prefix=self.prefix
  assert all(x.shape==(n,h,128) and x.dtype==torch.bfloat16 and x.is_contiguous() and x.device==self.mask.device for x in (q,k,v))
  assert order.shape==(h,n-prefix) and order.dtype==torch.int32 and order.is_contiguous() and order.device==q.device
  qh=torch.empty((h,n,128),device=q.device,dtype=q.dtype)
  with phase("q_pack"):
   q_layout[((n+31)//32,h)](q,qh,order,n,h,False,PREFIX=prefix)
  out=torch.empty_like(q)
  lse=torch.empty((h,n),device=q.device,dtype=torch.float32) if return_lse else None
  with phase("sparse_fa3_lse"), torch.cuda.device(q.device):
   err=self.lib.run_lse(qh.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),self.mask.data_ptr(),self.counts.data_ptr(),lse.data_ptr() if lse is not None else 0,order.data_ptr(),n,h,torch.cuda.current_stream(q.device).cuda_stream)
  if err:raise RuntimeError(f'Compact FA3 launch CUDA error {err}')
  return (out,lse) if return_lse else out  # log2 LSE in packed-Q [H,N] order
 def resources(self):
  out=(ctypes.c_int*3)();code=self.lib.resources(out)
  if code:raise RuntimeError(code)
  return dict(zip(('registers','local_bytes','shared_bytes'),out))
