"""Split-half rotary embedding and grouped residual RMS normalization."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_bsh3d_inplace_kernel(QKV, COS, SIN, BS: tl.constexpr, S: tl.constexpr, H: tl.constexpr,
                               D: tl.constexpr, HALF: tl.constexpr, C0: tl.constexpr, C1: tl.constexpr,
                               S0: tl.constexpr, S1: tl.constexpr, INVERSE: tl.constexpr,
                               ROWS: tl.constexpr, COLS: tl.constexpr):
    bs = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    lane = tl.arange(0, COLS)
    h, qk, dim = lane // (2 * HALF), (lane // HALF) % 2, lane % HALF
    offset = bs[:, None] * (H * 3 * D) + ((h * 3 + qk) * D + dim)[None, :]
    valid = (bs[:, None] < BS) & (h[None, :] < H)
    pos = (bs % S)[:, None]
    c = tl.load(COS + pos * C0 + dim[None, :] * C1, mask=valid, other=0).to(tl.float32)
    s = tl.load(SIN + pos * S0 + dim[None, :] * S1, mask=valid, other=0).to(tl.float32)
    if INVERSE:
        s = -s
    a = tl.load(QKV + offset, mask=valid, other=0).to(tl.float32)
    b = tl.load(QKV + offset + HALF, mask=valid, other=0).to(tl.float32)
    tl.store(QKV + offset, a * c - b * s, mask=valid)
    tl.store(QKV + offset + HALF, a * s + b * c, mask=valid)

@triton.jit
def _transpose_row(row, D1: tl.constexpr, D2: tl.constexpr):
    return (row // (D1 * D2) * D2 + row % D2) * D1 + row // D2 % D1

@triton.jit
def _add_rms_fwd_kernel(RES, ADD, GAM, X, Z, RSTD, N: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr,
                        H: tl.constexpr, EPS: tl.constexpr, TRANSPOSE: tl.constexpr,
                        ROWS: tl.constexpr, BLOCK_H: tl.constexpr, HAS_ADD: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_H)
    mask = (rows[:, None] < N) & (cols[None, :] < H)
    idx = rows[:, None] * H + cols[None, :]
    a = tl.load(RES + idx, mask, 0).to(tl.float32)
    if HAS_ADD:
        a += tl.load(ADD + idx, mask, 0).to(tl.float32)
    x = a.to(tl.bfloat16).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x*x, 1) / H + EPS)
    g = tl.load(GAM + cols, cols < H, 0).to(tl.float32)
    dst = _transpose_row(rows, D1, D2) if TRANSPOSE else rows
    idx = dst[:, None] * H + cols[None, :]
    if HAS_ADD or TRANSPOSE:
        tl.store(X + idx, x, mask)
    tl.store(Z + idx, x * rstd[:, None] * g[None, :], mask)
    tl.store(RSTD + dst, rstd, rows < N)

@triton.jit
def _add_rms_bwd_kernel(DZ, DX, X, RSTD, GAM, DPREV, DGP, N: tl.constexpr, D1: tl.constexpr,
                        D2: tl.constexpr, H: tl.constexpr, TRANSPOSE: tl.constexpr,
                        HAS_DXOUT: tl.constexpr, ROWS_PER_CTA: tl.constexpr, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_H)
    gamma = tl.load(GAM + cols, cols < H, 0).to(tl.float32)
    dg = tl.full((BLOCK_H,), 0, tl.float32)
    for i in range(ROWS_PER_CTA):
        row = pid * ROWS_PER_CTA + i
        valid = (row < N) & (cols < H)
        idx = row * H + cols
        rs = tl.load(RSTD + row, row < N, 0)
        xhat = tl.load(X + idx, valid, 0).to(tl.float32) * rs
        dz = tl.load(DZ + idx, valid, 0).to(tl.float32)
        dg += dz * xhat
        u = gamma * dz
        dx = (u - xhat * (tl.sum(u * xhat, 0) / H)) * rs
        if HAS_DXOUT:
            dx += tl.load(DX + idx, valid, 0).to(tl.float32)
        dst = _transpose_row(row, D2, D1) if TRANSPOSE else row
        tl.store(DPREV + dst * H + cols, dx, valid)
    tl.store(DGP + pid * H + cols, dg, cols < H)


def rotate_fresh(qkv, rope, warps, inverse=False):
    """Rotate Q/K in a newly allocated packed projection or its fresh gradient."""
    if rope is None:
        return
    batch, length, heads, _, width = qkv.shape
    cos, sin = rope
    half = width // 2
    if (not qkv.is_contiguous() or cos.shape != sin.shape or cos.shape[0] < length
            or cos.shape[1] != half):
        raise ValueError("Rotary tables do not fit the contiguous QKV projection")
    _rope_bsh3d_inplace_kernel[(triton.cdiv(batch * length, 2),)](
        qkv, cos, sin, batch * length, length, heads, width, half, *cos.stride(), *sin.stride(),
        inverse, 2, triton.next_power_of_2(heads * width), num_warps=warps)


class _AddNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, update, gamma, groups, transpose, profile):
        batch, length, width = residual.shape
        inner = batch // groups
        shape = (groups * length, inner, width) if transpose else residual.shape
        src = residual.contiguous()
        x = src if update is None and not transpose else residual.new_empty(shape)
        normalized = torch.empty_like(x)
        rstd = residual.new_empty(shape[:2], dtype=torch.float32)
        rows = batch * length
        _add_rms_fwd_kernel[(triton.cdiv(rows, 4),)](
            src, update.contiguous() if update is not None else src, gamma, x, normalized, rstd,
            rows, inner, length, width, 1e-5, transpose, 4, triton.next_power_of_2(width),
            update is not None, num_warps=1)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, rstd, gamma)
        ctx.source_shape, ctx.groups, ctx.transpose = residual.shape, groups, transpose
        ctx.has_add, ctx.profile = update is not None, profile
        return x, normalized

    @staticmethod
    def backward(ctx, residual_grad, normalized_grad):
        x, rstd, gamma = ctx.saved_tensors
        batch, length, width = ctx.source_shape
        inner, rows = batch // ctx.groups, batch * length
        if normalized_grad is None:
            dx = residual_grad
            if ctx.transpose:
                dx = dx.reshape(ctx.groups, length, inner, width).transpose(1, 2).reshape(ctx.source_shape)
            dg = None
        else:
            programs = min(rows, ctx.profile.rms_bwd_programs)
            parts = gamma.new_empty((programs, width), dtype=torch.float32)
            dx = x.new_empty(ctx.source_shape)
            dz = normalized_grad.contiguous()
            _add_rms_bwd_kernel[(programs,)](
                dz, residual_grad.contiguous() if residual_grad is not None else dz,
                x, rstd, gamma, dx, parts, rows, inner, length, width, ctx.transpose,
                residual_grad is not None, triton.cdiv(rows, programs), triton.next_power_of_2(width),
                num_warps=ctx.profile.rms_bwd_warps)
            dg = parts.sum(dim=0)
        return dx, dx if ctx.has_add else None, dg, None, None, None


add_norm = _AddNorm.apply
