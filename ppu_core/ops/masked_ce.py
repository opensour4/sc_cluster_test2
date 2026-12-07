"""Inverse-probability masked cross entropy in permuted gene order."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ce(X, RAW_MASK, RAW_LABEL, RAW_P, PERM, DY, OUT,
        N: tl.constexpr, GENES: tl.constexpr, PADDED: tl.constexpr, PREFIX: tl.constexpr,
        OFFSET: tl.constexpr, MS0: tl.constexpr, MS1: tl.constexpr, LS0: tl.constexpr, LS1: tl.constexpr,
        PS0: tl.constexpr, PS1: tl.constexpr, DS0: tl.constexpr, DS1: tl.constexpr,
        BACKWARD: tl.constexpr, REDUCE_ROWS: tl.constexpr, R: tl.constexpr):
    i = tl.program_id(0) * R + tl.arange(0, R)
    batch = i // PADDED
    gene = i % PADDED
    real = (i < N) & (gene < GENES)
    index = tl.load(PERM + gene, real, 0).to(tl.int32) + PREFIX
    selected = tl.load(RAW_MASK + batch * MS0 + index * MS1, real, 0).to(tl.int1)
    target = tl.load(RAW_LABEL + batch * LS0 + index * LS1, selected, 0).to(tl.int32) - OFFSET
    active = selected & (target != -100)
    p = tl.load(RAW_P + batch * PS0 + index * PS1, active, 1.).to(tl.float32)
    inv_p = 1. / tl.maximum(p, 1.e-30)
    c = tl.arange(0, 64)
    ptr = i[:, None] * 48 + c[None, :]
    x = tl.load(X + ptr, active[:, None] & (c[None, :] < 48), 0.).to(tl.float32)
    x = tl.where(c[None, :] < 48, x, -float("inf"))
    center = x - tl.max(x, axis=1)[:, None]
    log_z = tl.log(tl.sum(tl.exp(center), axis=1))
    if BACKWARD:
        if REDUCE_ROWS:
            dy = tl.load(DY + tl.program_id(0) * DS0).to(tl.float32)
            scale = tl.where(active, dy * inv_p, 0.)
        else:
            dy = tl.load(DY + batch * DS0 + gene * DS1, active, 0.).to(tl.float32)
            scale = dy * inv_p
        prob = tl.exp(center - log_z[:, None])
        grad = scale[:, None] * prob - tl.where(c[None, :] == target[:, None], scale[:, None], 0.)
        tl.store(OUT + ptr, grad, (i[:, None] < N) & (c[None, :] < 48))
    else:
        picked = tl.sum(tl.where(c[None, :] == target[:, None], center, 0.), axis=1)
        loss = tl.where(active, (log_z - picked) * inv_p, 0.)
        if REDUCE_ROWS:
            tl.store(OUT + tl.program_id(0), tl.sum(loss, 0))
        else:
            tl.store(OUT + i, loss, i < N)


def _launch(x, m, t, p, perm, prefix, offset, rows, warps, reduce_rows, dy=None):
    batch, padded, classes = x.shape
    programs = triton.cdiv(batch * padded, rows)
    shape = (programs,) if reduce_rows else (batch, padded)
    if (not x.is_cuda or not x.is_contiguous() or x.dtype != torch.bfloat16 or classes != 48
            or not perm.is_contiguous() or perm.ndim != 1 or perm.numel() > padded or perm.dtype != torch.long
            or m.shape != t.shape or p.shape != t.shape or t.ndim != 2 or t.size(0) != batch
            or t.size(1) < prefix + perm.numel() or m.dtype != torch.bool or t.dtype != torch.long
            or not p.is_floating_point() or any(a.device != x.device for a in (perm, m, t, p))
            or (dy is not None and (dy.shape != shape or dy.device != x.device))):
        raise ValueError("Masked CE requires aligned BF16 patch logits, gene coordinates and token supervision")
    backward = dy is not None
    out = torch.empty_like(x) if backward else x.new_empty(shape, dtype=torch.float32)
    dy = dy if backward else out
    _ce[(programs,)](x, m, t, p, perm, dy, out,
        batch * padded, perm.numel(), padded, prefix, offset, *m.stride(), *t.stride(), *p.stride(),
        dy.stride(0), 0 if reduce_rows else dy.stride(1), backward, reduce_rows, rows,
        num_warps=warps, enable_fp_fusion=False)
    return out


@torch.library.custom_op("sc_count_ce::masked", mutates_args=())
def masked(x: torch.Tensor, m: torch.Tensor, t: torch.Tensor, p: torch.Tensor, perm: torch.Tensor,
           prefix: int, offset: int, rows: int, warps: int, reduce_rows: bool) -> torch.Tensor:
    return _launch(x, m, t, p, perm, prefix, offset, rows, warps, reduce_rows)


@masked.register_fake
def _fake(x, m, t, p, perm, prefix, offset, rows, warps, reduce_rows):
    shape = (triton.cdiv(x.size(0) * x.size(1), rows),) if reduce_rows else x.shape[:2]
    return x.new_empty(shape, dtype=torch.float32)


@torch.library.custom_op("sc_count_ce::masked_grad", mutates_args=())
def masked_grad(x: torch.Tensor, m: torch.Tensor, t: torch.Tensor, p: torch.Tensor, perm: torch.Tensor,
                prefix: int, offset: int, rows: int, warps: int, reduce_rows: bool, dy: torch.Tensor) -> torch.Tensor:
    return _launch(x, m, t, p, perm, prefix, offset, rows, warps, reduce_rows, dy)


@masked_grad.register_fake
def _fake_grad(x, m, t, p, perm, prefix, offset, rows, warps, reduce_rows, dy):
    return torch.empty_like(x)


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:5])
    ctx.settings = tuple(inputs[5:])


def _back(ctx, dy):
    dx = masked_grad(*ctx.saved_tensors, *ctx.settings, dy)
    return (dx,) + (None,) * 9


masked.register_autograd(_back, setup_context=_setup)
