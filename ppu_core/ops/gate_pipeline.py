"""Overlap chunked W12 forward or W3 input gradients with the native BF16 gate."""
from threading import local

import torch

from .native_gate import _entry, _validate

_local = local()


def _streams(producer):
    if not hasattr(_local, "streams"):
        _local.streams = {}
    key = (producer.device, producer.cuda_stream)
    if key not in _local.streams:
        _local.streams[key] = (torch.cuda.Stream(device=producer.device),
                               [torch.cuda.Event() for _ in range(2)],
                               [torch.cuda.Event() for _ in range(2)], torch.cuda.Event())
    return _local.streams[key]


def _project(x, weight, raw, tile, threads):
    rows = x.size(0)
    backward = raw is not None
    half = weight.size(0) if backward else weight.size(0) // 2
    tile = min(tile, rows)
    if not backward:
        raw = x.new_empty((rows, 2 * half))
    dest = x.new_empty((rows, 2 * half if backward else half))
    scratch = x.new_empty((2, tile, half)) if backward else None
    producer = torch.cuda.current_stream(x.device)
    consumer, ready, done, joined = _streams(producer)
    _validate(raw[:tile], scratch[0] if backward else None, dest[:tile], threads)
    if not raw.is_contiguous() or (backward and raw.shape != (rows, 2 * half)):
        raise ValueError("Invalid saved gate layout")
    gate = _entry(x.device)
    wt = weight.T
    raw_ptr, dest_ptr = raw.data_ptr(), dest.data_ptr()
    raw_stride, dest_stride = raw.stride(0) * raw.element_size(), dest.stride(0) * dest.element_size()
    with torch.cuda.device(x.device):
        try:
            for i, start in enumerate(range(0, rows, tile)):
                end = min(rows, start + tile)
                slot = i % 2
                if backward and i >= 2:
                    producer.wait_event(done[slot])
                product = scratch[slot, :end-start] if backward else raw[start:end]
                torch.mm(x[start:end], wt, out=product)
                ready[slot].record(producer)
                consumer.wait_event(ready[slot])
                status = gate(raw_ptr + start * raw_stride, product.data_ptr() if backward else None,
                              dest_ptr + start * dest_stride, end - start, half, threads, consumer.cuda_stream)
                if status:
                    raise RuntimeError(f"Native SwiGLU launch failed with CUDA status {status}")
                if backward:
                    done[slot].record(consumer)
        finally:
            joined.record(consumer)
            producer.wait_event(joined)
    return raw, dest


class _PipelinedMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, down, gate_master, down_master, accumulate):
        plan = gate.profile.gate_pipeline
        rows = x.reshape(-1, x.size(-1))
        raw, act = _project(rows, gate.value, None, plan.fwd_tile, plan.fwd_threads)
        ctx.gate, ctx.down, ctx.accumulate = gate, down, accumulate
        ctx.save_for_backward(x, raw, act, gate.value, down.value)
        return down.product(act).reshape_as(x)

    @staticmethod
    def backward(ctx, dy):
        x, raw, act, _, _ = ctx.saved_tensors
        gate, down = ctx.gate, ctx.down
        plan = gate.profile.gate_pipeline
        dy = dy.reshape(-1, x.size(-1))
        _, draw = _project(dy, down.transposed, raw, plan.bwd_tile, plan.bwd_threads)
        dw3 = down.master_gradient(dy, act, ctx.accumulate)
        dx, dw12 = gate.gradients(draw, x, ctx.accumulate)
        return dx, None, None, dw12, dw3, None


def pipelined_mlp(x, gate, down, accumulate):
    return _PipelinedMLP.apply(x, gate, down, gate.weight, down.weight, accumulate)
