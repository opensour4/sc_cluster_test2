"""Measure the operator contributions to a 16-microbatch PPU optimizer update."""
import argparse
from dataclasses import asdict
from functools import partial
import math
import os
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._common import (BracketProtocol, CELLS_PER_GROUP, LENGTH, ROWS, SEED, WIDTH,
                                bind_card, compare, event_ms, write_json)


ACCUM = 16
AXES = {"L585": (256, LENGTH, 7), "N128": (1170, CELLS_PER_GROUP, 6)}
SHAPES = {"w12": (5120, WIDTH), "w3": (WIDTH, 2560), "qkv": (1920, WIDTH), "proj": (WIDTH, WIDTH)}
GROUPS = {
    "dw_splitk_fused": ("w12.dw", "w3.dw", "qkv.dw", "proj.dw"),
    "dx_layout_and_row_bmm": ("w12.dx", "qkv.dx", "w3.dx", "w3.fwd", "proj.fwd", "proj.dx"),
    "swiglu_rewrite": ("swiglu.fwd", "swiglu.bwd"),
    "mlp_dual_stream_overlap": ("mlp_overlap.fwd", "mlp_overlap.bwd"),
    "ppu_flash_attn": tuple(f"attn.{axis}.{phase}" for axis in AXES for phase in ("fwd", "bwd")),
}
LEGS = ("A1", "B", "A2")


def rates(a1, b, a2, calls):
    if not all(math.isfinite(x) and x > 0 for x in (a1, b, a2)):
        raise ValueError("Bracket event times must be positive and finite")
    before = (a1 + a2) / 2
    return dict(before_a1_ms=a1, before_a2_ms=a2, before_ms=before, after_ms=b, drift_ms=a2-a1,
                saved_ms_per_call=before-b, saved_ms_per_step=(before-b)*calls*ACCUM, speedup=before/b)


def item(name, group, calls, rounds, check):
    if not check["passed"]:
        raise ArithmeticError(f"{name} failed accuracy verification")
    medians = [median(r[leg] for r in rounds) for leg in LEGS]
    return dict(id=name, group=group, calls_per_micro=calls, calls_per_step=calls*ACCUM,
                **rates(*medians, calls), accuracy=check, rounds_ms_per_call=rounds, fallback_count=0)


def subtotals(rows, shared):
    if [r["id"] for r in shared] != ["rms_bwd"] or shared[0]["calls_per_step"] != 416:
        raise ValueError("Missing shared RMS backward reference")
    if len(rows) != 18 or any(r["fallback_count"] or not r["accuracy"]["passed"] for r in rows + shared):
        raise ValueError("Incomplete or unverified operator measurements")
    groups = {}
    for group, names in GROUPS.items():
        members = [r for r in rows if r["group"] == group]
        if sorted(r["id"] for r in members) != sorted(names):
            raise ValueError(f"Missing or duplicate members in {group}")
        for row in members:
            calls = AXES[row["id"].split(".")[1]][2] if group == "ppu_flash_attn" else 13
            if (row["calls_per_micro"], row["calls_per_step"]) != (calls, calls*ACCUM):
                raise ValueError(f"Invalid call count for {row['id']}")
        groups[group] = dict(items=list(names), saved_ms_per_step=math.fsum(r["saved_ms_per_step"] for r in members))
    return groups, math.fsum(g["saved_ms_per_step"] for g in groups.values())


def validate_operator_profiles():
    from ppu_core.profiles import GatePipeline, SplitK, get_profile
    expected = {
        "round0": dict(swiglu="te", rms_bwd_programs=1024, rms_bwd_warps=4),
        "round3": dict(swiglu="native", transpose_cache=True, fused_dw_epilogue=True, dw_backend="torch",
                       dw_splits=SplitK(w12=5, w3=10, qkv=10, proj=16), row_bmm_groups=65,
                       gate_pipeline=GatePipeline(11520, 64, 37440, 128), rms_bwd_programs=4096, rms_bwd_warps=1),
    }
    for name, fields in expected.items():
        profile = get_profile(name)
        for field, value in fields.items():
            if getattr(profile, field) != value:
                raise RuntimeError(f"{name}.{field} differs from the benchmark protocol")
    if set(get_profile("round3").row_bmm_ops) != {"w3.fwd", "proj.fwd", "proj.dx"}:
        raise RuntimeError("The round3 row-BMM routes differ from the benchmark protocol")


def local_case(name, device):
    import torch
    from ppu_core.ops import gate_pipeline, gemm_ppu, native_gate
    from ppu_core.profiles import get_profile
    base, tuned = get_profile("round0"), get_profile("round3")
    rng = torch.Generator(device=device).manual_seed(SEED)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device=device, generator=rng, dtype=dtype)

    if name == "rms_bwd":
        from ppu_core.ops import rms_rope
        x, dz, extra = (rand(256, LENGTH, WIDTH) for _ in range(3))
        rs = torch.rsqrt(x.float().square().mean(-1) + 1e-5)
        gamma = 1 + .05 * rand(WIDTH, dtype=torch.float32)

        def rms(profile):
            programs = profile.rms_bwd_programs
            dx = torch.empty_like(x)
            parts = gamma.new_empty((programs, WIDTH))
            rms_rope._add_rms_bwd_kernel[(programs,)](
                dz, extra, x, rs, gamma, dx, parts, ROWS, CELLS_PER_GROUP, LENGTH, WIDTH, False, True,
                math.ceil(ROWS/programs), 1 << (WIDTH-1).bit_length(), num_warps=profile.rms_bwd_warps)
            return dx, parts.sum(dim=0)

        return (lambda: rms(base), lambda: rms(tuned), ("dx", "dgamma"),
                dict(shape=list(x.shape), programs=[base.rms_bwd_programs, tuned.rms_bwd_programs],
                     warps=[base.rms_bwd_warps, tuned.rms_bwd_warps], residual_gradient=True))

    role, phase = name.split(".")
    if role in SHAPES:
        n, k = SHAPES[role]
        if phase == "dw":
            dy, x = rand(ROWS, n), rand(ROWS, k)
            before, after = (torch.zeros((n, k), dtype=torch.float32, device=device) for _ in range(2))
            return (partial(gemm_ppu.weight_gradient, dy, x, role, base, out=before),
                    partial(gemm_ppu.weight_gradient, dy, x, role, tuned, out=after), ("dw",),
                    dict(dy=list(dy.shape), x=list(x.shape), splits=getattr(tuned.dw_splits, role),
                         fused_epilogue=tuned.fused_dw_epilogue, assigns_per_update=1, adds_per_update=ACCUM-1))
        backward = phase == "dx"
        x, weight = rand(ROWS, n if backward else k), rand(n, k)
        cache = gemm_ppu.CachedProjection(role, tuned, weight.float())
        return (lambda: torch.mm(x, weight if backward else weight.T),
                lambda: cache.product(x, backward=backward), (phase,),
                dict(x=list(x.shape), weight=list(weight.shape), transpose_cache=backward or role == "w3",
                     row_groups=tuned.row_bmm_groups if name in tuned.row_bmm_ops else 1))
    if role == "swiglu":
        from ppu_core.ops.swiglu import _implementation
        system_gate = _implementation("te")
        packed = rand(ROWS, 5120)
        dy = rand(ROWS, 2560) if phase == "bwd" else None
        return (lambda: system_gate(packed, dy), lambda: native_gate.swiglu(packed, dy),
                ("draw" if dy is not None else "activation",), dict(packed=list(packed.shape)))
    if role != "mlp_overlap":
        raise ValueError(f"Unknown local operator {name}")
    plan = tuned.gate_pipeline
    x = rand(ROWS, WIDTH)
    if phase == "fwd":
        weight = rand(5120, WIDTH)

        def serial():
            packed = torch.mm(x, weight.T)
            return packed, native_gate.swiglu(packed)

        return (serial, lambda: gate_pipeline._project(x, weight, None, plan.fwd_tile, plan.fwd_threads),
                ("packed", "activation"), dict(tile=plan.fwd_tile, threads=plan.fwd_threads, serial_gate="native"))
    weight, raw = rand(2560, WIDTH), rand(ROWS, 5120)
    return (lambda: native_gate.swiglu(raw, torch.mm(x, weight.T)),
            lambda: gate_pipeline._project(x, weight, raw, plan.bwd_tile, plan.bwd_threads)[1],
            ("draw",), dict(tile=plan.bwd_tile, threads=plan.bwd_threads, serial_gate="native"))


def measure_local(name, group, protocol, device):
    before, after, components, config = local_case(name, device)

    def tensors(values):
        return values if isinstance(values, tuple) else (values,)

    def verify_values(fn):
        if name.endswith(".dw"):
            return fn().clone(), fn(add=True)
        return tensors(fn())

    def timed(fn):
        assign = event_ms(fn, protocol.warmup, protocol.inner)
        if not name.endswith(".dw"):
            return assign
        add = event_ms(partial(fn, add=True), protocol.warmup, protocol.inner)
        return (assign + (ACCUM - 1) * add) / ACCUM

    check = compare(verify_values(before), verify_values(after),
                    ("dw_assign", "dw_add") if name.endswith(".dw") else components, 1e-3)
    rounds = [{leg: timed(fn)
               for leg, fn in zip(LEGS, (before, after, before))} for _ in range(protocol.rounds)]
    calls = 26 if name == "rms_bwd" else 13
    return dict(**item(name, group, calls, rounds, check), config=config)


def run(args):
    device, info = bind_card(args.gpu, ppu_only=True)
    import torch
    from runtime import library_versions
    from benchmarks._attention import measure_attention
    validate_operator_profiles()
    protocol = BracketProtocol.for_run(args.smoke)
    rows = []
    with torch.no_grad():
        for group, names in GROUPS.items():
            if group != "ppu_flash_attn":
                for name in names:
                    rows.append(measure_local(name, group, protocol, device))
        shared = [measure_local("rms_bwd", "shared_reference_ops", protocol, device)]
        shared[0]["included_in_total"] = False
    torch.cuda.empty_cache()
    attn, combined, workers = measure_attention(args.gpu, info, args.fa_wheel_dir, args.scratch_dir, protocol)
    rows.extend(attn)
    groups, total = subtotals(rows, shared)
    versions = library_versions()
    versions["attention_by_leg"] = {leg: worker["versions"] for leg, worker in workers.items()}
    return dict(ppu_specific_total_saved_ms_per_step=total, group_subtotals=groups, items=rows,
                attention_combined=combined, shared_reference_ops=shared, device=info,
                library_versions=versions, attention_processes=workers, fallback_count=0,
                protocol=asdict(protocol), grad_accum=ACCUM, seed=SEED)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0, help="Physical PPU index")
    parser.add_argument("--fa-wheel-dir", type=Path, default=os.environ.get("SC_FA_WHEEL_DIR"),
                        help="Directory containing the upgraded fa2/ and fa3/ wheels")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, help="Temporary storage for the shared attention operands")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if not args.fa_wheel_dir or not all((args.fa_wheel_dir / k).is_dir() for k in ("fa2", "fa3")):
        parser.error("Supply fa2/ and fa3/ under --fa-wheel-dir or SC_FA_WHEEL_DIR")
    write_json(args.output, run(args))


if __name__ == "__main__":
    main()
