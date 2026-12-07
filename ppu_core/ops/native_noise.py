"""Batched Philox draws with the CUDA generator's per-cell subsequence mapping."""
import ctypes
from functools import lru_cache

import torch

from .build_ext import ensure_built


def philox_uniform(seeds, length, counter):
    """First lane of Philox4x32-10 at (counter, 0, position, 0) for each seed."""
    mask = 0xffffffff
    key0, key1 = (seeds & mask)[:, None], ((seeds >> 32) & mask)[:, None]
    c2 = torch.arange(length, device=seeds.device, dtype=torch.long)
    c0, c1, c3 = torch.full_like(c2, counter), torch.zeros_like(c2), torch.zeros_like(c2)
    for _ in range(10):
        p0, p1 = c0 * 0xd2511f53, c2 * 0xcd9e8d57
        c0, c1, c2, c3 = (((p1 >> 32) & mask) ^ c1 ^ key0, p1 & mask,
                           ((p0 >> 32) & mask) ^ c3 ^ key1, p0 & mask)
        key0, key1 = (key0 + 0x9e3779b9) & mask, (key1 + 0xbb67ae85) & mask
    uniform = c0.float() * (2.0 ** -32) + (2.0 ** -33)
    return torch.where(uniform == 1., 0., uniform)


@lru_cache(None)
def _entry(device):
    with torch.cuda.device(device):
        lib = ctypes.CDLL(str(ensure_built("noise")))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.corrupt_counts.argtypes = [ptr] * 8 + [integer] * 6 + [ctypes.c_double] * 3 + [ptr]
    lib.corrupt_counts.restype = integer
    return lib.corrupt_counts


def corrupt_counts(ids, eligible, cell_seeds, set_seeds, group, layout, abc):
    if (not ids.is_cuda or ids.dtype != torch.long or eligible.dtype != torch.bool
            or eligible.shape != ids.shape or ids.size(0) != group * set_seeds.numel()
            or cell_seeds.shape != (ids.size(0),) or not (0 < ids.size(0) <= 65535)
            or any(t.device != ids.device for t in (eligible, cell_seeds, set_seeds))
            or any(t.dtype != torch.long for t in (cell_seeds, set_seeds))):
        raise ValueError("Invalid device, shape or dtype for native count diffusion")
    ids, eligible, cell_seeds, set_seeds = (t.contiguous() for t in (ids, eligible, cell_seeds, set_seeds))
    noisy = torch.empty_like(ids)
    selected = torch.empty_like(eligible)
    probability = torch.empty_like(ids, dtype=torch.float32)
    set_probabilities = torch.empty_like(set_seeds, dtype=torch.float32)
    with torch.cuda.device(ids.device):
        code = _entry(ids.device)(
            *(t.data_ptr() for t in (ids, eligible, cell_seeds, set_seeds, set_probabilities,
                                     noisy, selected, probability)),
            ids.size(0), ids.size(1), group, layout.prefix, layout.seq_length, layout.mask_token, *abc,
            torch.cuda.current_stream(ids.device).cuda_stream)
    if code:
        raise RuntimeError(f"Native Philox diffusion launch failed with CUDA status {code}")
    return noisy, selected, probability
