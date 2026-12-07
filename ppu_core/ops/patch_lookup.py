"""Per-slot BF16 embedding lookup with a dense selector weight gradient."""
import torch
import triton
import triton.language as tl

from ..codec import COUNT_SIZE, COUNT_START


@triton.jit
def _codes(C, R, PERM, CC, RC, CELLS: tl.constexpr, GENES: tl.constexpr, PADDED: tl.constexpr,
           CS0: tl.constexpr, CS1: tl.constexpr, RS0: tl.constexpr, RS1: tl.constexpr,
           MASK: tl.constexpr, FIRST: tl.constexpr, COUNTS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cell, slot = i // PADDED, i % PADDED
    valid = (cell < CELLS) & (slot < GENES)
    gene = tl.load(PERM + slot, slot < GENES, 0).to(tl.int32)
    control = tl.load(C + cell * CS0 + gene * CS1, valid, 0).to(tl.int32)
    response = tl.load(R + cell * RS0 + gene * RS1, valid, 0).to(tl.int32)
    tl.store(CC + i, tl.where(valid, control - FIRST, COUNTS), cell < CELLS)
    code = tl.where(response == MASK, COUNTS + 1, response - FIRST)
    tl.store(RC + i, tl.where(valid, code, COUNTS), cell < CELLS)


def patch_codes(controls, response, perm, patches, slots, mask_token):
    shape = (len(controls), patches, slots)
    cc = controls.new_empty(shape, dtype=torch.uint8)
    rc = torch.empty_like(cc)
    _codes[(triton.cdiv(cc.numel(), 256),)](
        controls, response, perm, cc, rc, len(controls), perm.numel(), patches * slots,
        *controls.stride(), *response.stride(), mask_token, COUNT_START, COUNT_SIZE, 256)
    return cc, rc




@triton.jit
def _lookup(CODES, TABLE, OUT, N: tl.constexpr, S: tl.constexpr, C: tl.constexpr,
            H: tl.constexpr, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    valid = (row[:, None] < N) & (col[None, :] < H)
    acc = tl.full((ROWS, WIDTH), 0, tl.float32)
    for slot in tl.static_range(S):
        code = tl.load(CODES + row * S + slot, row < N, 0).to(tl.int32)
        index = (slot * C + code[:, None]) * H + col[None, :]
        acc += tl.load(TABLE + index, valid, 0).to(tl.float32)
    tl.store(OUT + row[:, None] * H + col[None, :], acc, valid)


@triton.jit
def _dense_selector(CODES, OUT, N: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    code = tl.load(CODES + index // C, index < N, 0)
    tl.store(OUT + index, (index % C == code), index < N)


@torch.library.custom_op("sc_patch::lookup_patch", mutates_args=())
def lookup_patch(codes: torch.Tensor, table: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    # table [slot, category, channel] is small, laid out for adjacent channel loads.
    batch, patches, slots = codes.shape
    _, categories, channels = table.shape
    if (not codes.is_cuda or codes.device != table.device or not codes.is_contiguous()
            or codes.dtype != torch.uint8 or not table.is_contiguous() or table.dtype != torch.bfloat16
            or table.size(0) != slots):
        raise ValueError("Patch lookup requires contiguous byte codes and a matching BF16 slot table")
    out = table.new_empty((batch, patches, channels))
    _lookup[(triton.cdiv(batch * patches, rows), triton.cdiv(channels, width))](
        codes, table, out, batch * patches, slots, categories, channels, rows, width,
        num_warps=4)
    return out


@lookup_patch.register_fake
def _lookup_fake(codes, table, rows, width):
    return table.new_empty((*codes.shape[:2], table.shape[-1]))


@torch.library.custom_op("sc_patch::lookup_dw", mutates_args=())
def lookup_dw(codes: torch.Tensor, dout: torch.Tensor, categories: int) -> torch.Tensor:
    batch, patches, slots = codes.shape
    rows = batch * patches
    channels = dout.shape[-1]
    selector = dout.new_empty((rows, slots * categories))
    count = selector.numel()
    _dense_selector[(triton.cdiv(count, 1024),)](codes, selector, count, categories, 1024)
    # Match the BF16 adjoint of the dense selector projection.
    dw = torch.mm(dout.reshape(rows, channels).T, selector)
    return dw.T.reshape(slots, categories, channels).contiguous()


@lookup_dw.register_fake
def _dw_fake(codes, dout, categories):
    return dout.new_empty((codes.shape[-1], categories, dout.shape[-1]))


def _save(ctx, inputs, output):
    codes, table, _, _ = inputs
    ctx.categories = table.size(1)
    ctx.save_for_backward(codes)


def _backward(ctx, dy):
    codes, = ctx.saved_tensors
    return None, lookup_dw(codes, dy, ctx.categories), None, None


lookup_patch.register_autograd(_backward, setup_context=_save)
