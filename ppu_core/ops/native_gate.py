"""Vectorized SwiGLU entry point shared by the serial and pipelined paths."""
import ctypes
from functools import lru_cache

import torch

from .build_ext import ensure_built


@lru_cache(None)
def _entry(device):
    with torch.cuda.device(device):
        fn = ctypes.CDLL(str(ensure_built("gate"))).run_gate
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [ptr, ptr, ptr, integer, integer, integer, ptr]
    fn.restype = integer
    return fn


def _validate(packed, gradient, output, threads):
    rows, width = packed.shape
    half = width // 2
    args = (packed, output) if gradient is None else (packed, gradient, output)
    if (not packed.is_cuda or rows == 0 or width % 16 or threads not in (64, 128, 256)
            or any(t.device != packed.device or t.dtype != torch.bfloat16 or
                   not t.is_contiguous() or t.data_ptr() % 16 for t in args)
            or output.shape != (rows, half if gradient is None else width)
            or (gradient is not None and gradient.shape != (rows, half))):
        raise ValueError("Expected aligned, contiguous BF16 gate operands with matching shapes")


def launch(packed, gradient, output, threads, stream):
    _validate(packed, gradient, output, threads)
    with torch.cuda.device(packed.device):
        status = _entry(packed.device)(packed.data_ptr(), gradient.data_ptr() if gradient is not None else None,
                                      output.data_ptr(), packed.size(0), packed.size(1) // 2, threads, stream.cuda_stream)
    if status:
        raise RuntimeError(f"Native SwiGLU launch failed with CUDA status {status}")


def swiglu(packed, gradient=None):
    rows = packed.reshape(-1, packed.shape[-1])
    half = rows.shape[-1] // 2
    backward = gradient is not None
    out = torch.empty_like(rows) if backward else rows.new_empty((rows.shape[0], half))
    dy = gradient.reshape(-1, half).contiguous() if backward else None
    launch(rows, dy, out, 128 if backward else 64, torch.cuda.current_stream(rows.device))
    return out.view(*packed.shape[:-1], out.shape[-1])
