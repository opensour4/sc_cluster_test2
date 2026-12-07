"""Packed BF16 SwiGLU using exact sigmoid lookup or direct Triton sigmoid."""
from threading import Lock

import torch
import triton
import triton.language as tl
try:
    from triton.language.extra.ppu import libdevice
except ImportError:
    from triton.language.extra.cuda import libdevice


_TABLES = {}
_TABLE_LOCK = Lock()


@triton.jit
def _fill_table(table, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # BF16 exponent bits 102..133 cover [2^-25, 128), with 128 mantissas each.
    magnitude = (102 << 7) + index % 4096
    bits = (magnitude | ((index // 4096) << 15)).to(tl.uint16)
    gate = bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
    tl.store(table + index, tl.div_rn(1.0, 1.0 + libdevice.exp(-gate)))


def _device_table(device):
    stream = torch.cuda.current_stream(device)
    with _TABLE_LOCK:
        entry = _TABLES.get(device)
        if entry is None:
            with torch.cuda.device(device):
                table = torch.empty(8192, dtype=torch.float32, device=device)
                _fill_table[(32,)](table, 256)
                ready = torch.cuda.Event()
                ready.record(stream)
            entry = (table, stream, ready)
            _TABLES[device] = entry
    table, producer, ready = entry
    if stream != producer:
        stream.wait_event(ready)
    return table


@triton.jit
def _gate(x, dy, out, table, N: tl.constexpr, H: tl.constexpr,
          BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = i + (i // H) * H
    valid = i < N
    packed_gate = tl.load(x + pos, valid, 0)
    gate = packed_gate.to(tl.float32)
    value = tl.load(x + pos + H, valid, 0).to(tl.float32)
    if BACKWARD:
        sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-gate))
        silu = gate * sigmoid
        slope = tl.fma(gate, sigmoid * (1.0 - sigmoid), sigmoid)
        grad = tl.load(dy + i, valid, 0).to(tl.float32)
        tl.store(out + pos, slope * grad * value, valid)
        tl.store(out + pos + H, grad * silu, valid)
    else:
        bits = packed_gate.to(tl.uint16, bitcast=True).to(tl.int32)
        magnitude = bits & 32767
        sign = bits >> 15
        index = tl.minimum(4095, tl.maximum(0, magnitude - (102 << 7))) + sign * 4096
        sigmoid = tl.gather(tl.load(table + tl.arange(0, 8192)), index, axis=0)
        # Native FP32 sigmoid rounds to 0.5 below the lower cutoff and saturates
        # above the upper cutoff. A NaN gate propagates through the multiplication.
        sigmoid = tl.where(magnitude < (102 << 7), 0.5,
                           tl.where(magnitude >= (134 << 7), (1 - sign).to(tl.float32), sigmoid))
        tl.store(out + i, (gate * sigmoid) * value, valid)


def swiglu_table(x, dy=None):
    """Apply SwiGLU, or its gradient given dy, to a contiguous packed BF16 tensor."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("SwiGLU expects a contiguous BF16 accelerator input")
    if x.ndim == 0 or x.shape[-1] % 2:
        raise ValueError("The packed input width must be even")
    half = x.shape[-1] // 2
    output_shape = (*x.shape[:-1], half)
    backward = dy is not None
    if backward and (dy.shape != output_shape or dy.device != x.device
                     or dy.dtype != x.dtype or not dy.is_contiguous()):
        raise ValueError("SwiGLU expects a matching contiguous BF16 upstream gradient")
    out = torch.empty_like(x) if backward else x.new_empty(output_shape)
    n = x.numel() // 2
    if n:
        block, warps = (256, 1) if backward else (4096, 4)
        table = x if backward else _device_table(x.device)
        _gate[(triton.cdiv(n, block),)](x, dy if backward else x, out, table, n, half,
                                          backward, block, num_warps=warps)
    return out


@triton.jit
def _sigmoid_gate(X, DY, OUT, N: tl.constexpr, H: tl.constexpr, BACK: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = i + (i // H) * H
    valid = i < N
    gate = tl.load(X + pos, valid, 0).to(tl.float32)
    value = tl.load(X + pos + H, valid, 0).to(tl.float32)
    sig = tl.sigmoid(gate)
    silu = gate * sig
    if BACK:
        grad = tl.load(DY + i, valid, 0).to(tl.float32)
        slope = sig * (1.0 + gate * (1.0 - sig))
        tl.store(OUT + pos, slope * grad * value, valid)
        tl.store(OUT + pos + H, grad * silu, valid)
    else:
        tl.store(OUT + i, silu * value, valid)


def swiglu_sigmoid(x, dy=None):
    half, count = x.size(-1) // 2, x.numel() // 2
    backward = dy is not None
    block = 1024 if backward else 2048
    out = torch.empty_like(x) if backward else x.new_empty((*x.shape[:-1], half))
    _sigmoid_gate[(triton.cdiv(count, block),)](
        x, dy if backward else x, out, count, half, backward, block, num_warps=4)
    return out
