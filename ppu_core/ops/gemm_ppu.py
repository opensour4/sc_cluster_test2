"""BF16 dense projections with FP32 master gradients and per-step weight caches."""
from functools import lru_cache
from threading import local

import torch
from torch.nn import functional as F


@lru_cache(None)
def _lt_workspace(device, stream):
    # cuBLASLt workspaces can be reused in stream order.
    return torch.empty(32 * 1024**2, dtype=torch.uint8, device=device)


_scratch = local()


def _partial_storage(like, count):
    # All projections on this autograd thread and stream can reuse one high-water buffer.
    stream = torch.cuda.current_stream(like.device) if like.is_cuda else like.device
    if not hasattr(_scratch, "buffers"):
        _scratch.buffers = {}
    buf = _scratch.buffers.get(stream)
    if buf is None or buf.numel() < count:
        buf = _scratch.buffers[stream] = like.new_empty(count)
    return buf[:count]


def weight_gradient(dy, x, role, profile, *, out, add=False):
    """Write the BF16 operand product into the caller's FP32 master gradient."""
    if out.dtype != torch.float32 or out.shape != (dy.size(1), x.size(1)) or not out.is_contiguous():
        raise ValueError("Expected a contiguous FP32 master gradient with the projection shape")
    parts = getattr(profile.dw_splits, role)
    if profile.dw_backend == "cublaslt":
        from transformer_engine.pytorch.cpp_extensions import general_gemm
        workspace = _lt_workspace(x.device, torch.cuda.current_stream(x.device))
        # TE's column-major NT convention computes B.T @ A in PyTorch layout.
        result = general_gemm(x.contiguous(), dy.contiguous(), workspace, out_dtype=out.dtype,
                              layout="NT", out=out, accumulate=add)[0]
        if result.data_ptr() != out.data_ptr():
            raise RuntimeError("cuBLASLt did not write the supplied gradient")
        return out
    if parts == 1:
        if add:
            return torch.addmm(out, dy.T, x, out_dtype=out.dtype, out=out)
        return torch.mm(dy.T, x, out_dtype=out.dtype, out=out)
    reverse = role in ("w12", "w3")
    left, right = (x, dy) if reverse else (dy, x)
    remainder = x.size(0) % parts
    if remainder:
        left, right = (F.pad(t, (0, 0, 0, parts - remainder)) for t in (left, right))
    left = left.reshape(parts, -1, left.size(1))
    right = right.reshape(parts, -1, right.size(1))
    size = out.numel()
    extra = int(add and not profile.fused_dw_epilogue)
    storage = _partial_storage(out, (parts + extra) * size)
    partials = storage[:parts * size].view(parts, left.size(2), right.size(2))
    torch.bmm(left.transpose(1, 2), right, out_dtype=out.dtype, out=partials)
    if profile.fused_dw_epilogue:
        from .dw_epilogue import reduce_into
        tile = (32, 32, 4) if reverse else (1024 if role == "proj" else 512, 4)
        reduce_into(partials, out, reverse=reverse, add=add, tile=tile)
    else:
        dest = out.T if reverse else out
        if add:
            total = storage[parts * size:].view_as(dest)
            torch.sum(partials, dim=0, out=total)
            dest.add_(total)
        else:
            torch.sum(partials, dim=0, out=dest)
    return out


def _row_product(rows, weight, groups):
    count, width = rows.shape
    padding = -count % groups
    if padding:
        rows = F.pad(rows, (0, 0, 0, padding))
    product = torch.bmm(rows.reshape(groups, -1, width), weight.expand(groups, -1, -1))
    return product.reshape(-1, weight.size(1))[:count]


class CachedWeight:
    """One BF16 cast per update, with the FP32 leaf as the autograd input."""

    def __init__(self, weight):
        if weight.dtype != torch.float32 or not weight.is_contiguous():
            raise ValueError("Expected a contiguous FP32 master weight")
        self.weight = weight
        self.value = weight.detach().bfloat16()

    def grad_buffer(self, accumulate):
        previous = self.weight.grad if accumulate is not None else None
        if previous is None:
            return torch.empty_like(self.weight), False
        return previous.detach(), accumulate

    def finish_gradient(self, out, accumulate):
        if accumulate is not None:
            # Hand the storage back to AccumulateGrad as a defined gradient. It
            # adopts the detached alias and runs the normal DDP reducer post-hook.
            self.weight.grad = None
        return out

    def cast(self, accumulate):
        return _CachedCast.apply(self.weight, self, accumulate)


class _CachedCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, master, cache, accumulate):
        ctx.cache, ctx.accumulate = cache, accumulate
        return cache.value.detach()

    @staticmethod
    def backward(ctx, dy):
        out, add = ctx.cache.grad_buffer(ctx.accumulate)
        if add:
            out.add_(dy)
        else:
            out.copy_(dy)
        return ctx.cache.finish_gradient(out, ctx.accumulate), None, None


class CachedProjection(CachedWeight):
    def __init__(self, role, profile, weight):
        super().__init__(weight)
        self.role, self.profile = role, profile
        self.transposed = self.value.T.contiguous() if profile.transpose_cache else None

    def product(self, x, backward=False):
        rows = x.reshape(-1, x.size(-1))
        if backward:
            weight = self.value if self.transposed is None else self.transposed.T
            op = self.role + ".dx"
        else:
            weight = self.value.T if self.transposed is None or self.role != "w3" else self.transposed
            op = self.role + ".fwd"
        if op in self.profile.row_bmm_ops:
            out = _row_product(rows, weight, self.profile.row_bmm_groups)
        else:
            out = torch.mm(rows, weight)
        return out.reshape(*x.shape[:-1], weight.size(1))

    def master_gradient(self, dy, x, accumulate):
        if not self.weight.requires_grad:
            return None
        # None is ordinary functional autograd. Training supplies False on the first
        # microbatch and True thereafter, including the final DDP backward.
        out, add = self.grad_buffer(accumulate)
        weight_gradient(dy, x, self.role, self.profile, out=out, add=add)
        return self.finish_gradient(out, accumulate)

    def gradients(self, dy, x, accumulate):
        dy = dy.reshape(-1, self.value.size(0))
        dx = self.product(dy, backward=True).reshape_as(x)
        dw = self.master_gradient(dy, x.reshape(-1, x.size(-1)), accumulate)
        return dx, dw

    def __call__(self, x, accumulate=None):
        return _Linear.apply(x, self.weight, self, accumulate)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, master, cache, accumulate):
        ctx.cache, ctx.accumulate = cache, accumulate
        ctx.save_for_backward(x, cache.value)
        return cache.product(x)

    @staticmethod
    def backward(ctx, dy):
        x, _ = ctx.saved_tensors
        dx, dw = ctx.cache.gradients(dy, x, ctx.accumulate)
        return dx, dw, None, None
