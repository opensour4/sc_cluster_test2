"""Exercise the production master-gradient handoff with a real two-rank DDP reducer."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from datetime import timedelta
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from ppu_core.ops.gemm_ppu import CachedProjection
from ppu_core.profiles import get_profile


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w12 = torch.nn.Parameter(torch.arange(512, dtype=torch.float32).view(32, 16) / 128)
        self.bias = torch.nn.Parameter(torch.zeros(32))
        self.cache = CachedProjection("w12", get_profile("round0"), self.w12)

    def forward(self, x, accumulate):
        return self.cache(x, accumulate).float() + self.bias


def cpu_kernels():
    # Only the mixed BF16-input/FP32-output GEMM instructions need a CPU equivalent.
    mm, addmm = torch.mm, torch.addmm

    def mixed_mm(a, b, *, out_dtype=None, out=None):
        if out_dtype is None:
            return mm(a, b, out=out)
        assert a.dtype == b.dtype == torch.bfloat16 and out_dtype == out.dtype == torch.float32
        return mm(a.float(), b.float(), out=out)

    def mixed_addmm(c, a, b, *, out_dtype=None, **kwargs):
        if out_dtype is None:
            return addmm(c, a, b, **kwargs)
        assert kwargs["out"].data_ptr() == c.data_ptr() and out_dtype == c.dtype == torch.float32
        return addmm(c, a.float(), b.float(), **kwargs)

    stack = ExitStack()
    stack.enter_context(patch.object(torch, "mm", mixed_mm))
    stack.enter_context(patch.object(torch, "addmm", mixed_addmm))
    return stack


def operands(rank, step, micro):
    x = ((torch.arange(80).view(5, 16) + 3 * micro + rank + step) % 9 - 4).bfloat16()
    dy = ((torch.arange(160).view(5, 32) + micro + 4 * rank + step) % 7 - 2).float()
    return x, dy


def check_updates(rank):
    model = Projection()
    wrapped = DistributedDataParallel(model, gradient_as_bucket_view=True, bucket_cap_mb=0.001)
    reduced = []

    def counted(group, bucket):
        reduced.extend(id(p) for p in bucket.parameters())
        data = bucket.buffer()
        dist.all_reduce(data, group=group)
        data.div_(group.size())
        future = torch.futures.Future()
        future.set_result(data)
        return future

    wrapped.register_comm_hook(wrapped.process_group, counted)
    # This ordinary single-rank layer sees both ranks' examples and uses native autograd.
    single = torch.nn.Linear(16, 32)
    single.load_state_dict(dict(weight=model.w12, bias=model.bias))
    optimizers = [torch.optim.SGD(m.parameters(), lr=1/32, momentum=.25) for m in (model, single)]
    same = lambda a, b: torch.testing.assert_close(a, b, rtol=0, atol=0)
    for step, accum in enumerate((16, 1, 16)):
        reduced.clear()
        single.zero_grad(set_to_none=True)
        # The packed leaf overwrites its previous bucket view on micro zero.
        if model.bias.grad is not None:
            model.bias.grad.zero_()
        local_dw, local_db = torch.zeros_like(model.w12), torch.zeros_like(model.bias)
        for micro in range(accum):
            inputs, grads = zip(*(operands(r, step, micro) for r in range(2)))
            x, dy = inputs[rank], grads[rank]
            local_dw.addmm_(dy.T / accum, x.float())
            local_db.add_(dy.sum(0) / accum)
            single(torch.cat(inputs).float()).backward(torch.cat(grads) / (2 * accum))
            final = micro == accum - 1
            with nullcontext() if final else wrapped.no_sync():
                result = wrapped(x, accumulate=micro > 0)
                before = model.w12.grad.data_ptr() if model.w12.grad is not None else None
                (result * dy).sum().div(accum).backward()
            same(model.w12.grad, single.weight.grad if final else local_dw)
            same(model.bias.grad, single.bias.grad if final else local_db)
            if not final and before is not None:
                assert before == model.w12.grad.data_ptr(), "Local master gradient storage changed"
            expected = [id(p) for p in model.parameters()] if final else []
            assert sorted(reduced) == sorted(expected), (rank, step, micro, reduced)
        for optimizer in optimizers:
            optimizer.step()
        model.cache.value.copy_(model.w12.detach())
        same(model.w12, single.weight)
        same(model.bias, single.bias)


def gloo_rank(rank, store_path):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store_path,
                            timeout=timedelta(seconds=30))
    try:
        with cpu_kernels():
            check_updates(rank)
    finally:
        dist.destroy_process_group()


class MasterGradients(unittest.TestCase):
    def test_accumulated_gradients_ddp_hooks_and_updates(self):
        if sys.platform != "darwin":
            with TemporaryDirectory() as directory:
                path = (Path(directory) / "store").as_uri()
                torch.multiprocessing.spawn(gloo_rank, args=(path,), nprocs=2)
            return
        # The macOS test environment cannot bind a listening socket. PyTorch's
        # threaded process group runs two ranks and collectives with the same DDP reducer.
        from torch.testing._internal.distributed import multi_threaded_pg as pg
        store = dist.HashStore()

        def threaded_rank(rank):
            try:
                dist.init_process_group("threaded", rank=rank, world_size=2, store=store,
                                        timeout=timedelta(seconds=30))
                check_updates(rank)
            except BaseException as exc:
                pg.ProcessLocalGroup.exception_handle(exc)
                raise
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()

        torch._C._distributed_c10d._set_thread_isolation_mode(True)
        multithreading = torch.autograd.is_multithreading_enabled()
        pg._install_threaded_pg()
        try:
            with cpu_kernels(), ThreadPoolExecutor(2) as workers:
                list(workers.map(threaded_rank, range(2)))
        finally:
            pg.ProcessLocalGroup.reset()
            pg._uninstall_threaded_pg()
            torch.autograd.set_multithreading_enabled(multithreading)
            torch._C._distributed_c10d._set_thread_isolation_mode(False)
