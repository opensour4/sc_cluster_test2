"""Time resident GEMMs and HBM copies on isolated and simultaneously active cards."""
import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._common import ROWS, SEED, bind_card, event_ms, visible_cards, write_json
from benchmarks._telemetry import INTERVAL_S, Sampler, window_stats


@dataclass(frozen=True)
class Case:
    name: str
    dtype: str
    layout: str
    mnk: tuple = ()
    nbytes: int = 0


def square(size, layout="NT", dtype="bf16"):
    return Case(f"{dtype}_{size}_{layout.lower()}", dtype, layout, (size,) * 3)


def copies():
    return [Case(f"copy_{mib}mib", "bf16", "copy", nbytes=mib * 2**20) for mib in (1024, 512)]


def simultaneous_cases():
    return [square(8192), square(8192, "NN"), square(12288), square(16384),
            Case("bf16_16384x8192x8192_nt", "bf16", "NT", (16384, 8192, 8192)),
            square(4096), square(8192, dtype="fp16"),
            Case("w12.dx", "bf16", "NT", (ROWS, 640, 5120)),
            Case("w3.fwd", "bf16", "NN", (ROWS, 640, 2560)),
            Case("w12.fwd", "bf16", "NT", (ROWS, 5120, 640)),
            Case("w3.dx", "bf16", "NT", (ROWS, 2560, 640)), *copies()]


def isolated_cases(card):
    controls = [square(8192), square(8192, "NN")]
    if card == 0:
        controls.extend([square(8192, "TN"), square(8192, "TT"), square(8192, dtype="fp32"),
                         *(square(16384, layout) for layout in ("NN", "NT", "TN")), *copies()])
    return controls


def select_cards(count):
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        return visible_cards(count)
    allowed = visible_cards()
    if count > len(allowed):
        raise ValueError("Requested more GPUs than CUDA_VISIBLE_DEVICES exposes")
    selected = allowed[:count]
    if 0 in allowed and 0 not in selected:
        selected[-1] = 0
    return selected


def gemm_tflops(m, n, k, ms):
    return 2 * m * n * k / (ms * 1e9)


def copy_gb_s(nbytes, ms):
    return 2 * nbytes / (ms * 1e6)


def physical_shapes(case):
    m, n, k = case.mnk
    return ((k, m) if case.layout[0] == "T" else (m, k),
            (n, k) if case.layout[1] == "T" else (k, n))


def operation(case, device):
    import torch
    rng = torch.Generator(device=device).manual_seed(SEED)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[case.dtype]

    def tensor(shape):
        return torch.randn(shape, generator=rng, device=device, dtype=dtype)

    if case.nbytes:
        src = tensor((case.nbytes // 2,))
        dst = torch.empty_like(src)

        def check_copy():
            if not torch.equal(src, dst):
                raise ArithmeticError(f"{case.name} failed full copy verification")
            return dict(equal_bytes=case.nbytes)

        return lambda: dst.copy_(src), check_copy, dict(read_bytes=case.nbytes, write_bytes=case.nbytes)

    a, b = map(tensor, physical_shapes(case))
    a = a.T if case.layout[0] == "T" else a
    b = b.T if case.layout[1] == "T" else b
    m, n, _ = case.mnk
    dst = torch.empty((m, n), dtype=dtype, device=device)

    def check_gemm():
        rows = torch.tensor([0, m//3, m//2, m-1], device=device)
        cols = torch.tensor([0, n//3, n//2, n-1], device=device)
        ref = a.index_select(0, rows).cpu().double() @ b.index_select(1, cols).cpu().double()
        sample = dst.index_select(0, rows).index_select(1, cols).cpu().double()
        rel = ((sample - ref).norm() / ref.norm().clamp_min(1e-30)).item()
        tol = {"bf16": .015, "fp16": .005, "fp32": .0001}[case.dtype]
        if not math.isfinite(rel) or rel > tol:
            raise ArithmeticError(f"{case.name} relative error {rel} exceeds {tol}")
        return dict(fp64_sample_elements=sample.numel(), rel_l2=rel, rel_l2_limit=tol)

    return lambda: torch.mm(a, b, out=dst), check_gemm, dict(a_stride=a.stride(), b_stride=b.stride())


@dataclass(frozen=True)
class Protocol:
    warmup: int
    min_iterations: int
    batch: int
    window_ms: float


class Team:
    def __init__(self, rank, barrier, slots):
        self.rank, self.barrier, self.slots = rank, barrier, slots

    def minimum(self, value):
        self.slots[self.rank] = value
        self.barrier.wait()
        value = min(self.slots)
        self.barrier.wait()
        return value


def measure(case, device, protocol, team=None):
    import torch
    run, check, layout = operation(case, device)
    pilot = event_ms(run, protocol.warmup, protocol.batch)
    estimate = team.minimum(pilot) if team else pilot
    covered, iterations, samples, windows = 0., 0, [], []
    while covered < protocol.window_ms or iterations < protocol.min_iterations:
        batches = max(1, math.ceil((protocol.min_iterations - iterations) / protocol.batch),
                      math.ceil(1.15 * (protocol.window_ms - covered) / (estimate * protocol.batch)))
        events = [torch.cuda.Event(enable_timing=True) for _ in range(batches + 1)]
        for event in events:
            event.record()
        torch.cuda.synchronize()
        if team:
            team.barrier.wait()
        start = time.monotonic_ns()
        events[0].record()
        for end_event in events[1:]:
            for _ in range(protocol.batch):
                run()
            end_event.record()
        events[-1].synchronize()
        end = time.monotonic_ns()
        times = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        if not all(math.isfinite(ms) and ms > 0 for ms in times):
            raise ArithmeticError(f"Invalid event interval for {case.name}")
        total = math.fsum(times)
        windows.append([start, end])
        samples.extend(ms / protocol.batch for ms in times)
        iterations += batches * protocol.batch
        estimate = total / (batches * protocol.batch)
        if team:
            common = max(0., (team.minimum(end) + team.minimum(-start)) / 1e6)
            covered += min(team.minimum(total), common)
            estimate = team.minimum(estimate)
        else:
            covered += total
    ms = statistics.median(samples)
    rate = dict(gb_s=copy_gb_s(case.nbytes, ms)) if case.nbytes else dict(tflops=gemm_tflops(*case.mnk, ms))
    return dict(**asdict(case), **layout, **rate, iterations=iterations, check=check(), median_ms=ms,
                event_batch_ms_per_op=samples, covered_ms=covered, windows_ns=windows)


def _worker(rank, cards, protocol, barrier, slots, directory):
    try:
        device, info = bind_card(cards[rank])
        import torch
        from runtime import library_versions
        team = Team(rank, barrier, slots)
        isolated = {}
        with torch.no_grad():
            for owner in range(len(cards)):
                if rank == owner:
                    for case in isolated_cases(cards[rank]):
                        isolated[case.name] = measure(case, device, protocol)
                    torch.cuda.empty_cache()
                barrier.wait()
            simultaneous = {c.name: measure(c, device, protocol, team) for c in simultaneous_cases()}
        write_json(Path(directory) / f"{rank}.json", dict(device=info, library_versions=library_versions(),
                   allow_tf32=torch.backends.cuda.matmul.allow_tf32, isolated=isolated, simultaneous=simultaneous))
    except BaseException:
        barrier.abort()
        raise


def intersect_windows(rows):
    windows = [row["windows_ns"] for row in rows]
    return [(max(a for a, _ in group), min(b for _, b in group)) for group in zip(*windows, strict=True)]


def run(args):
    # Spawn imports torch before entering the rank function.
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", NVIDIA_TF32_OVERRIDE="0",
                      TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0")
    import torch
    from torch import multiprocessing as mp
    cards = select_cards(args.gpus)
    count = torch.cuda.device_count()
    if len(cards) > count:
        raise RuntimeError(f"Requested {len(cards)} GPUs, CUDA exposes {count}")
    ppu = "ZW-M890L" in torch.cuda.get_device_name(0)
    sampler = Sampler(cards, ppu)
    window_ms = max(450 if args.smoke else 1000, 1000 * (2 * sampler.probe_s + 2 * INTERVAL_S))
    protocol = Protocol(1, 4, 1, window_ms) if args.smoke else Protocol(12, 40, 5, window_ms)
    ctx = mp.get_context("spawn")
    barrier, slots = ctx.Barrier(len(cards)), ctx.Array("d", len(cards), lock=False)
    with tempfile.TemporaryDirectory(prefix="sc-roofline-") as folder, sampler:
        mp.spawn(_worker, args=(cards, protocol, barrier, slots, folder), nprocs=len(cards), join=True)
        ranks = [json.loads((Path(folder) / f"{i}.json").read_text()) for i in range(len(cards))]
    cases, all_windows = {}, []
    for case in simultaneous_cases():
        rows = [rank["simultaneous"][case.name] for rank in ranks]
        windows = intersect_windows(rows)
        all_windows.extend(windows)
        telemetry = window_stats(sampler.samples, windows, cards)
        if not telemetry["samples"]:
            raise RuntimeError(f"No complete telemetry sample in the simultaneous {case.name} window")
        metric = "gb_s" if case.nbytes else "tflops"
        rates = [row[metric] for row in rows]
        cases[case.name] = dict(metric=metric, per_card=dict(zip(cards, rates)), system_sum=math.fsum(rates),
                                per_card_mean=statistics.fmean(rates), common_windows_ns=windows, telemetry=telemetry)
    for card, rank in zip(cards, ranks):
        for row in rank["isolated"].values():
            row["telemetry"] = window_stats(sampler.samples, row["windows_ns"], [card])
    return dict(protocol=asdict(protocol), physical_gpus=cards, seed=SEED,
                gpu0_reference=("measured" if 0 in cards else "physical GPU 0 outside selection"),
                simultaneous=cases, cards=dict(zip(cards, ranks)),
                telemetry=dict(**sampler.metadata(), simultaneous=window_stats(sampler.samples, all_windows, cards)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=1, help="Concurrent card count, including physical 0 when visible")
    parser.add_argument("--smoke", action="store_true", help="Use shorter timing windows at the same shapes")
    args = parser.parse_args(argv)
    if args.gpus < 1:
        parser.error("--gpus must be positive")
    write_json(args.output, run(args))


if __name__ == "__main__":
    main()
