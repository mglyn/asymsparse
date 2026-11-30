"""Hopper top-k masks using FlashInfer shared radix and cooperative CTAs.

Construct NativeSelector outside timed/captured regions. Per-row quotas remain
on device; optional BF16 boundary-tie dropping exports actual counts. No host read of scores/quotas. A plan owns scratch and cannot be used
concurrently across streams. Backend/resource decisions are inspectable.
"""

import ctypes
import fcntl
import hashlib
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import torch

from .dynamic_select import Workspace, select


def synchronized_topk_header(text):
    """Publish every CTA writer before its leader announces group arrival.

    The installed helper's arrival notification precedes its CTA barrier.
    Its histogram producers run on multiple threads, so a pre-arrival CTA
    barrier is needed too. Patch a build-local copy, never the installation.
    """
    text, count = re.subn(
        r"(__device__ __forceinline__ void AdvanceRadixGroupBarrier\([\s\S]*?\) \{\n)",
        r"\1  __syncthreads(); // Publish all CTA writers before thread 0 announces arrival.\n",
        text, count=1,
    )
    if count != 1:
        raise RuntimeError("FlashInfer radix barrier changed; review the local synchronization patch")
    # For whole-bin dropping, radix already knows the global strict-greater
    # count: every round subtracts higher buckets from remaining_k.
    signature = "typename OrderedType, bool TRACK_EQ_COUNT>\n__device__ __forceinline__ OrderedType RadixSelectFromSharedMemory("
    if text.count(signature) != 1:
        raise RuntimeError("Review updated FlashInfer radix signature")
    text = text.replace(signature, signature.replace("bool TRACK_EQ_COUNT>",
                        "bool TRACK_EQ_COUNT, bool GLOBAL_GT_ONLY = false>"))
    needle = "  OrderedType ordered_pivot = static_cast<OrderedType>(prefix_cache);"
    if text.count(needle) != 1:
        raise RuntimeError("Review updated FlashInfer radix pivot")
    text = text.replace(needle, needle + """
  if constexpr (GLOBAL_GT_ONLY) {
    out_local_gt_count = k - remaining_k_cache; // Global count in this mode.
    out_local_eq_count = 0;
    return ordered_pivot;
  }
""")
    # Whole-bin drop can build byte0 histogram during the initial load.
    start = text.index("  // NUM_ROUNDS of radix select", text.index("OrderedType RadixSelectFromSharedMemory("))
    begin = text.index("    // Clear local histogram", start)
    end = text.index("    // Multi-CTA: accumulate to global, barrier, read back", begin)
    text = text[:begin] + "    if (!(GLOBAL_GT_ONLY && FUSED_FIRST_HIST && round == 0)) {\n" + text[begin:end] + "    }\n" + text[end:]
    return text


@lru_cache(None)
def _library(bf16=False, drop_ties=False, fast_drop_counts=False, hist_mode=0):
    import flashinfer

    from asymsparse.paths import cache_root, find_nvcc
    source = Path(__file__).parent / "cuda/flashinfer_select.cu"
    data = Path(flashinfer.__file__).resolve().parent / "data"
    files = [
        source,
        data / "include/flashinfer/topk.cuh",
        data / "include/flashinfer/math.cuh",
        data / "include/flashinfer/topk_common.cuh",
    ]
    patched_header = synchronized_topk_header(files[1].read_text())
    digest = hashlib.sha256(str((bf16, drop_ties, fast_drop_counts, hist_mode)).encode()+patched_header.encode()+b"".join(p.read_bytes() for p in files)).hexdigest()
    folder = cache_root() / "native-select" / digest[:16]
    folder.mkdir(parents=True, exist_ok=True)
    binary = folder / "kernel.so"
    with (folder / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.exists():
            overlay = folder / "include/flashinfer"
            overlay.mkdir(parents=True, exist_ok=True)
            (overlay / "topk.cuh").write_text(patched_header)
            command = [
                find_nvcc(),
                "-std=c++17",
                "-O3",
                "-lineinfo",
                "-arch=sm_90a",
                f"-DSCORE_BF16={int(bf16)}",
                f"-DDROP_TIES={int(drop_ties)}",
                f"-DFAST_DROP_COUNTS={int(fast_drop_counts)}",
                f"-DFUSED_FIRST_HIST={int(hist_mode)}",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "-Xptxas=-v,-warn-spills",
            ]
            command += ["-I" + str(folder / "include"), "-I" + str(data / "include/flashinfer")]
            command += [
                "-I" + str(data / p)
                for p in [
                    "include",
                    "cccl/cub",
                    "cccl/libcudacxx/include",
                    "cccl/thrust",
                ]
            ]
            command += [str(source), "-o", str(binary)]
            result = subprocess.run(command, capture_output=True, text=True)
            (folder / "compile.log").write_text(result.stdout + result.stderr)
            (folder / "metadata.json").write_text(
                json.dumps(
                    dict(
                        command=command,
                        flashinfer=flashinfer.__version__,
                        radix_barrier_patch="cta_sync_before_group_arrival_v1",
                        drop_count_shortcut="quota_minus_remaining_k_v1",
                        fused_initial_histogram=hist_mode,
                        patched_header_sha256=hashlib.sha256(patched_header.encode()).hexdigest(),
                        hashes={
                            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in files
                        },
                    ),
                    indent=2,
                )
            )
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
    lib = ctypes.CDLL(str(binary))
    ptr = ctypes.c_void_p
    lib.state_size.restype = ctypes.c_size_t
    lib.capacity.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.capacity.restype = ctypes.c_int
    lib.launch.argtypes = [ptr] * 3 + [ctypes.c_int] * 2 + [ctypes.c_int64] * 2 + [ptr] * 2
    lib.launch.restype = ctypes.c_int
    lib.launch_multi.argtypes = (
        [ptr] * 3
        + [ctypes.c_int] * 2
        + [ctypes.c_int64] * 2
        + [ctypes.c_int] * 2
        + [ptr] * 4
    )
    lib.launch_multi.restype = ctypes.c_int
    return lib, str(binary)


class NativeSelector:
    """FP32 or aliased BF16 [R,2,K] scores -> top-quota uint32 mask.

    Shape is dynamic between plans (no CUDA template per K); quota values may
    change every invocation. Auto chunk policy measured on H200. Unsupported
    FP32 layouts/devices use dynamic_select's validated generic contract.
    BF16 requires native SM90 execution and aliased stride-zero partials.
    tie_policy="drop" excludes the entire boundary bin (except full quotas).
    actual_output exports real selected counts for downstream sparse execution.
    retain_output=False validates the constructor output without retaining it;
    callers must pass output explicitly on every invocation.
    `backend` explicitly reports native-single, native-multi or generic.
    """

    def __init__(self, partials, quotas, *, chunk_target=None, output=None, tie_policy="exact", retain_output=True):
        if not retain_output and output is None:
            raise ValueError("Borrowed output mode requires an output tensor for validation")
        if partials.ndim not in (2, 3) or (
            partials.ndim == 3 and partials.shape[1] != 2
        ):
            raise ValueError("expected [rows,K] or [rows,2,K]")
        if not partials.is_cuda or partials.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("CUDA FP32/BF16 scores required")
        self.dtype = partials.dtype
        if tie_policy not in ("exact", "drop"):
            raise ValueError("tie_policy must be exact or drop")
        if tie_policy == "drop" and self.dtype != torch.bfloat16:
            raise ValueError("drop policy requires BF16")
        self.tie_policy = tie_policy
        self.actual = torch.empty(partials.shape[0], dtype=torch.int32, device=partials.device)
        if self.dtype == torch.bfloat16 and (partials.ndim != 3 or partials.stride(1) != 0):
            raise ValueError("BF16 selection requires stride-zero aliased [rows,2,K] scores")
        self.rows, self.width = partials.shape[0], partials.shape[-1]
        if self.rows < 1 or not 1 <= self.width < 2**31:
            raise ValueError("positive rows and 1<=K<2**31 required")
        if (
            quotas.shape != (self.rows,)
            or quotas.device != partials.device
            or quotas.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("integer quota vector on scores device required")
        self.shape, self.strides, self.device = (
            tuple(partials.shape),
            partials.stride(),
            partials.device,
        )
        self.quota_dtype, self.quota_stride = quotas.dtype, quotas.stride()
        self.backend = "generic"
        self.parts = self.chunk = 0
        eligible = (
            torch.cuda.get_device_capability(self.device)[0] == 9
            and partials.ndim == 3
            and partials.stride(-1) == 1
            and quotas.dtype == torch.int32
            and quotas.is_contiguous()
        )
        if eligible:
            self.lib, self.binary = _library(self.dtype == torch.bfloat16, tie_policy == "drop",
                                             self.dtype == torch.bfloat16 and tie_policy == "drop",
                                             hist_mode=1 if self.dtype == torch.bfloat16 and tie_policy == "drop" else 0)
            if chunk_target is None:
                # Few rows need more CTAs/row; very long rows prefer smaller
                # chunks. Mid-range many-row workloads amortize barriers better.
                chunk_target = 16384 if self.rows < 64 or self.width > 196608 else 32768
                if self.dtype == torch.bfloat16 and tie_policy == "drop":
                    # SM90: four 512-thread CTAs fill its 2048 thread slots.
                    # Leave 4KiB/CTA for 517 histogram/scalar words, driver
                    # shared reservation (1KiB here), and allocation rounding.
                    # Each ordered BF16 key then costs two shared bytes.
                    shared_sm = torch.cuda.get_device_properties(self.device).shared_memory_per_multiprocessor
                    four_cta_chunk = max(32, ((shared_sm // 4 - 4096) // 2 // 32) * 32)
                    chunk_target = min(chunk_target, four_cta_chunk)
            if not isinstance(chunk_target, int) or not 32 <= chunk_target <= 49152:
                raise ValueError("chunk_target must be an integer in [32,49152]")
            self.parts = (self.width + chunk_target - 1) // chunk_target
            self.chunk = ((self.width + self.parts - 1) // self.parts + 31) // 32 * 32
            resident = ctypes.c_int()
            with torch.cuda.device(self.device):
                error = self.lib.capacity(self.chunk, ctypes.byref(resident))
            if not error and self.parts <= resident.value:
                self.backend = "native-single" if self.parts == 1 else "native-multi"
                self.output = output if output is not None else torch.empty(
                    (self.rows, (self.width + 31) // 32),
                    device=self.device,
                    dtype=torch.uint32,
                )
                self._validate_output(self.output)
                if not retain_output:
                    # The caller owns its mask; cached plans retain no view.
                    self.output = None
                if self.parts > 1:
                    self.state = torch.empty(
                        (self.rows * self.lib.state_size(),),
                        device=self.device,
                        dtype=torch.uint8,
                    )
                    self.counts = torch.empty(
                        (self.rows, self.parts, 2),
                        device=self.device,
                        dtype=torch.int32,
                    )
        if self.backend == "generic":
            if not retain_output:
                raise ValueError("Borrowed output mode requires native selection")
            if self.dtype == torch.bfloat16:
                raise ValueError("BF16 selection requires supported native SM90 layout/resources")
            self.workspace = Workspace.allocate(self.rows, self.width, self.device)

    def _validate_output(self, output):
        if (output.shape != (self.rows, (self.width + 31)//32)
                or output.dtype != torch.uint32 or output.device != self.device
                or not output.is_contiguous()):
            raise ValueError("Expected contiguous same-device uint32 output mask")

    def __call__(self, partials, quotas, *, output=None, actual_output=None):
        if (
            tuple(partials.shape) != self.shape
            or partials.stride() != self.strides
            or partials.device != self.device
            or partials.dtype != self.dtype
        ):
            raise ValueError(
                "score shape/stride/device/dtype changed; construct a new plan"
            )
        if (
            quotas.shape != (self.rows,)
            or quotas.device != self.device
            or quotas.dtype != self.quota_dtype
            or quotas.stride() != self.quota_stride
        ):
            raise ValueError(
                "quota shape/stride/device/dtype changed; construct a new plan"
            )
        if self.backend == "generic":
            if output is not None:
                raise ValueError("Direct mask output requires native selection")
            return select(partials, quotas, workspace=self.workspace)
        target = self.output if output is None else output
        if target is None:
            raise ValueError("This selector requires an explicit output on every call")
        self._validate_output(target)
        actual = self.actual if actual_output is None else actual_output
        if (actual.shape != (self.rows,) or actual.dtype != torch.int32
                or actual.device != self.device or not actual.is_contiguous()):
            raise ValueError("Expected contiguous int32 actual-count output")
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream().cuda_stream
            args = [
                partials.data_ptr(),
                quotas.data_ptr(),
                target.data_ptr(),
                self.rows,
                self.width,
                self.strides[0],
                self.strides[1],
            ]
            if self.parts == 1:
                error = self.lib.launch(*args, actual.data_ptr(), stream)
            else:
                error = self.lib.launch_multi(
                    *args,
                    self.parts,
                    self.chunk,
                    self.state.data_ptr(),
                    self.counts.data_ptr(),
                    actual.data_ptr(),
                    stream,
                )
        if error:
            raise RuntimeError(f"native radix CUDA error {error}")
        return target
