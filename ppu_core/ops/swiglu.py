"""Autograd adapter for packed BF16 gate, up activations."""
from functools import lru_cache

import torch


@lru_cache(None)
def _implementation(kind):
    if kind == "te":
        try:
            import transformer_engine.pytorch
            import transformer_engine_torch as tex
            forward, backward = tex.swiglu, tex.dswiglu
        except (ImportError, OSError, AttributeError) as exc:
            raise RuntimeError("The TE profile requires tex.swiglu and tex.dswiglu") from exc

        def te(x, dy=None):
            rows = x.view(-1, x.shape[-1])
            if dy is not None:
                return backward(dy.reshape(-1, dy.size(-1)), rows, None).view_as(x)
            return forward(rows, None).view(*x.shape[:-1], x.size(-1) // 2)
        return te
    if kind == "native":
        from .native_gate import swiglu
        return swiglu
    from .swiglu_table import swiglu_table, swiglu_sigmoid
    return {"table": swiglu_table, "sigmoid": swiglu_sigmoid}[kind]


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kind):
        ctx.op = _implementation(kind)
        ctx.save_for_backward(x)
        return ctx.op(x)

    @staticmethod
    def backward(ctx, dy):
        return ctx.op(*ctx.saved_tensors, dy.contiguous()), None


def packed_swiglu(x, kind):
    if kind == "torch":
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up
    return _Gate.apply(x, kind)
