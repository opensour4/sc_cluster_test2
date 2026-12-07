"""Measure resident transformer-core wall time and profile a separate forward/backward pass."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._common import LENGTH, SEED, bind_card, vendor_wheels, wheel_roots, write_json


FAMILIES = ("gemm", "swiglu", "flash_attention", "norm_rope", "other")


def kernel_family(name, launch_op=""):
    name = name.lower()
    if any(k in name for k in ("flash", "fmha", "fused_attention", "efficient_attention", "attention_kernel")):
        return "flash_attention"
    if ("swiglu" in name or "silu" in name or "sigmoid_gate" in name or "gated" in name
            or re.search(r"(?:^|\W)_?gate(?:\W|$)", name)):
        return "swiglu"
    if any(k in name for k in ("rms", "rope", "rotary", "layer_norm", "layernorm")):
        return "norm_rope"
    if (any(k in name for k in ("gemm", "gemv", "matmul", "cublas", "cutlass", "split_k", "splitk",
                                "s16816", "s1688", "h16816", "sm90_xmma"))
            or name in ("_direct", "_reverse")):
        return "gemm"
    if launch_op:
        if launch_op in ("aten::mm", "aten::bmm", "aten::addmm", "aten::matmul"):
            return "gemm"
        return kernel_family(launch_op)
    return "other"


def summarize_trace(events):
    external = {e["args"]["External id"]: e["name"] for e in events
                if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})}
    durations = dict.fromkeys(FAMILIES, 0.)
    counts = dict.fromkeys(FAMILIES, 0)
    edges, streams = [], set()
    for e in events:
        if e.get("ph") != "X" or e.get("cat", "").lower() not in ("kernel", "gpu_kernel", "cuda_kernel"):
            continue
        start, duration = e["ts"], e["dur"]
        if not math.isfinite(start) or not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid device kernel timestamps")
        args = e.get("args", {})
        family = kernel_family(e["name"], external.get(args.get("External id"), ""))
        stream = args.get("stream", e.get("tid"))
        streams.add(stream)
        durations[family] += duration
        counts[family] += 1
        edges.extend(((start, 1, family, stream), (start + duration, -1, family, stream)))
    if not edges:
        raise RuntimeError("The profiler exported no device kernel events")
    # Integrate the activity on every stream once, including concurrent gate and GEMM intervals.
    edges.sort(key=lambda edge: edge[0])
    previous = edges[0][0]
    active = 0
    by_stream = {"gemm": Counter(), "swiglu": Counter()}
    busy = concurrent = gate_gemm = 0.
    for stamp, change, family, stream in edges:
        delta = stamp - previous
        if active:
            busy += delta
        if active > 1:
            concurrent += delta
        gemm, gate = by_stream["gemm"], by_stream["swiglu"]
        if gemm and gate and len(gemm.keys() | gate.keys()) > 1:
            gate_gemm += delta
        active += change
        if family in by_stream:
            live = by_stream[family]
            live[stream] += change
            if live[stream] == 0:
                del live[stream]
        previous = stamp
    summed = math.fsum(durations.values())
    return dict(family_gpu_ms={f: us/1000 for f, us in durations.items()}, kernel_counts=counts,
                summed_kernel_ms=summed/1000, profiled_kernel_union_ms=busy/1000,
                profiled_concurrent_kernel_ms=concurrent/1000, profiled_kernel_overlap_savings_ms=(summed-busy)/1000,
                profiled_gemm_swiglu_overlap_ms=gate_gemm/1000, profiled_streams=len(streams))


def run(args):
    device, info = bind_card(args.gpu)
    import torch
    from model_config import settings
    from ppu_core import build_model
    from ppu_core.ops.fused_transformer import run_13layer_blocks
    from ppu_core.profiles import get_profile
    from runtime import library_versions
    profile = get_profile(args.opt_profile)
    provided = args.fa_wheel_dir or os.environ.get("SC_FA_WHEEL_DIR")
    roots = wheel_roots(provided, os.environ)
    sys.path[:] = [p for p in sys.path if not any(Path(p).resolve().is_relative_to(r) for r in roots)]
    wheel_dir = Path(provided).resolve() if provided and vendor_wheels(profile) else None
    os.environ.pop("SC_FA_WHEEL_DIR", None)
    if vendor_wheels(profile) and wheel_dir is None:
        raise ValueError(f"{profile.name} requires --fa-wheel-dir or SC_FA_WHEEL_DIR for the upgraded providers")
    torch.manual_seed(SEED)
    cfg = settings()
    model = build_model(cfg, profile, fa_wheel_dir=wheel_dir).to(device).train()
    rng = torch.Generator(device=device).manual_seed(SEED)
    shape = (args.micro_groups * cfg["cell_set_size"], LENGTH, cfg["n_embd"])
    states = torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng, requires_grad=True)
    dout = torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng)

    def reset():
        model.clear_step_grads()
        states.grad = None

    def pass_once():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = run_13layer_blocks(model, states, accumulate=False)
        out.backward(dout)

    for _ in range(args.warmup):
        reset()
        pass_once()
    torch.cuda.synchronize()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    end.record()
    end.synchronize()
    times = []
    for _ in range(args.repeats):
        reset()
        begin.record()
        pass_once()
        end.record()
        end.synchronize()
        times.append(begin.elapsed_time(end))
    if not all(math.isfinite(ms) and ms > 0 for ms in times):
        raise ArithmeticError("Invalid core wall time")
    reset()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        pass_once()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory(prefix="sc-core-trace-") as directory:
        path = Path(directory) / "trace.json"
        prof.export_chrome_trace(str(path))
        kernels = summarize_trace(json.loads(path.read_bytes())["traceEvents"])
    if (model.fallback_count or states.grad is None or not torch.isfinite(states.grad).all().item()
            or any(p.grad is None for p in model.transformer.h.parameters())):
        raise RuntimeError("Incomplete transformer backward or nonzero fallback count")
    wall = median(times)
    return dict(active_profile=profile.name, device=info, library_versions=library_versions(model.attention_versions),
                seed=SEED, input_shape=list(shape), micro_groups=args.micro_groups, layers=cfg["n_layer"],
                warmup=args.warmup, unprofiled_repeats=len(times), unprofiled_samples_ms=times,
                unprofiled_wall_ms=wall, profiled_passes=1, **kernels,
                summed_kernel_minus_unprofiled_wall_ms=kernels["summed_kernel_ms"]-wall,
                fallback_count=model.fallback_count)


def main(argv=None):
    from model_config import SUPPORTED_MICRO_GROUPS
    from ppu_core.profiles import PROFILES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU index")
    parser.add_argument("--opt-profile", choices=tuple(PROFILES), default="round0")
    parser.add_argument("--fa-wheel-dir", type=Path)
    parser.add_argument("--micro-groups", type=int, choices=SUPPORTED_MICRO_GROUPS, default=2)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.warmup is None:
        args.warmup = 1 if args.smoke else 5
    if args.repeats is None:
        args.repeats = 1 if args.smoke else 10
    if min(args.warmup, args.repeats) < 1:
        parser.error("Supply at least one warmup and timed repeat")
    write_json(args.output, run(args))


if __name__ == "__main__":
    main()
