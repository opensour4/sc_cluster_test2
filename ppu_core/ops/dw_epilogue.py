"""Tail-masked split-K reduction with optional transpose and FP32 accumulation."""
import torch
import triton
import triton.language as tl


@triton.jit
def _merge(P, off, valid, SIZE: tl.constexpr, PARTS: tl.constexpr):
    a = tl.load(P + off, valid, 0.)
    b = tl.load(P + SIZE + off, valid, 0.)
    c = tl.load(P + 2 * SIZE + off, valid, 0.)
    d = tl.load(P + 3 * SIZE + off, valid, 0.)
    for group in tl.static_range(1, PARTS // 4):
        a += tl.load(P + (4 * group) * SIZE + off, valid, 0.)
        b += tl.load(P + (4 * group + 1) * SIZE + off, valid, 0.)
        c += tl.load(P + (4 * group + 2) * SIZE + off, valid, 0.)
        d += tl.load(P + (4 * group + 3) * SIZE + off, valid, 0.)
    # ATen Reduce.cuh folds the trailing incomplete vector across lanes a, b, c in order.
    base = 4 * (PARTS // 4)
    if base < PARTS:
        a += tl.load(P + base * SIZE + off, valid, 0.)
    if base + 1 < PARTS:
        b += tl.load(P + (base + 1) * SIZE + off, valid, 0.)
    if base + 2 < PARTS:
        c += tl.load(P + (base + 2) * SIZE + off, valid, 0.)
    result = ((a + b) + c) + d
    return tl.where(result == 0., 0., result)


@triton.jit
def _direct(P, DEST, SIZE: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr, ADD: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = _merge(P, pos, pos < SIZE, SIZE, PARTS)
    if ADD:
        value += tl.load(DEST + pos, pos < SIZE, 0.)
    tl.store(DEST + pos, value, pos < SIZE)


@triton.jit
def _reverse(P, DEST, M: tl.constexpr, N: tl.constexpr,
             PARTS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, ADD: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    valid = (r[:, None] < N) & (c[None, :] < M)
    src = r[:, None] * M + c[None, :]
    value = tl.trans(_merge(P, src, valid, M * N, PARTS))
    pos = c[:, None] * N + r[None, :]
    if ADD:
        value += tl.load(DEST + pos, tl.trans(valid), 0.)
    tl.store(DEST + pos, value, tl.trans(valid))


def reduce_into(partials, dest, *, reverse, add, tile):
    if partials.ndim != 3 or not partials.is_cuda or partials.dtype != torch.float32 or not partials.is_contiguous():
        raise ValueError("expected contiguous FP32 partials [parts, rows, cols]")
    parts, rows, cols = partials.shape
    m, n = (cols, rows) if reverse else (rows, cols)
    if (parts < 4 or dest.shape != (m, n) or dest.device != partials.device
            or dest.dtype != torch.float32 or not dest.is_contiguous()):
        raise ValueError("invalid FP32 gradient destination")
    if len(tile) != (3 if reverse else 2) or any(v <= 0 or v & (v - 1) for v in tile):
        raise ValueError(f"invalid tile {tile} for reverse={reverse}")
    opts = dict(num_warps=tile[-1], enable_fp_fusion=False)
    if reverse:
        bm, bn, _ = tile
        _reverse[(triton.cdiv(n, bm), triton.cdiv(m, bn))](
            partials, dest, m, n, parts, bm, bn, add, **opts)
    else:
        block, _ = tile
        _direct[(triton.cdiv(m * n, block),)](partials, dest, m * n, parts, block, add, **opts)
