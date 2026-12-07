"""Run resident training profiles in fresh processes and aggregate their steady-window receipts."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._common import ROOT, clean_environment, vendor_wheels, visible_cards, write_json
from benchmarks._telemetry import Sampler, window_stats


DEFAULT_PROFILES = ("round0", "round1", "round1_sigmoid", "round2", "round3")


def parse_args(argv=None):
    from model_config import SUPPORTED_MICRO_GROUPS
    from ppu_core.profiles import PROFILES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", choices=tuple(PROFILES), default=DEFAULT_PROFILES)
    parser.add_argument("--nproc", type=int, default=1, help="Training processes on this host")
    parser.add_argument("--fa-wheel-dir", type=Path, default=os.environ.get("SC_FA_WHEEL_DIR"))
    parser.add_argument("--micro-groups", type=int, choices=SUPPORTED_MICRO_GROUPS, default=2)
    parser.add_argument("--accum", type=int, default=16)
    parser.add_argument("--resident-batches", type=int, default=16)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--timing-warmup", type=int)
    parser.add_argument("--telemetry", action="store_true", help="Sample SMI during measured training steps")
    parser.add_argument("--smoke", action="store_true", help="Default to three steps with one warmup step")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.steps is None:
        args.steps = 3 if args.smoke else 16
    if args.timing_warmup is None:
        args.timing_warmup = 1 if args.smoke else 4
    if not 0 <= args.timing_warmup < args.steps:
        parser.error("--timing-warmup must leave at least one measured step")
    if min(args.nproc, args.accum, args.resident_batches) < 1:
        parser.error("--nproc, --accum and --resident-batches must be positive")
    if len(set(args.profiles)) != len(args.profiles):
        parser.error("Select each profile once")
    if args.fa_wheel_dir:
        args.fa_wheel_dir = args.fa_wheel_dir.resolve()
    return args


def train_command(args, profile, receipt):
    cmd = [sys.executable]
    if args.nproc > 1:
        cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.nproc}"]
    cmd += [str(ROOT / "train.py"), "--device", "cuda", "--precision", "bf16",
            "--data", str(ROOT / "data" / "dummy.npz"), "--opt-profile", profile.name,
            "--micro-groups", str(args.micro_groups), "--accum", str(args.accum),
            "--resident-batches", str(args.resident_batches), "--steps", str(args.steps),
            "--timing-warmup", str(args.timing_warmup), "--skip-checkpoint", "--skip-validation",
            "--summary-json", str(receipt)]
    if vendor_wheels(profile):
        if not args.fa_wheel_dir or not all((args.fa_wheel_dir / k).is_dir() for k in ("fa2", "fa3")):
            raise ValueError(f"{profile.name} requires upgraded fa2/ and fa3/ under --fa-wheel-dir")
        cmd += ["--fa-wheel-dir", str(args.fa_wheel_dir)]
    return cmd


def steady_window(records, summary, steps, warmup):
    if [r["step"] for r in records] != list(range(1, steps + 1)):
        raise ValueError("Training step log is incomplete or out of order")
    if any(not math.isfinite(r["step_seconds"]) or r["step_seconds"] <= 0 for r in records):
        raise ValueError("Invalid asynchronous step duration")
    start, end = summary["steady_window_ns"]
    count = steps - warmup
    if (end <= start or summary["steady_steps"] != count
            or not math.isclose((end - start) * 1e-9, summary["mean_step_s"] * count, abs_tol=3e-9)):
        raise ValueError("Synchronized timing window and training mean disagree")
    return start, end


def _training(cmd, env):
    records = []
    with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          bufsize=1, text=True) as proc:
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict) and record.get("stage") == "train":
                    records.append(record)
            if proc.wait():
                raise RuntimeError(f"Training process exited with code {proc.returncode}")
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise
    return records


def training_environment(wheel_dir):
    env = clean_environment(wheel_dir)
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                "ROLE_RANK", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return env


def run_profile(args, profile, path, cmd):
    from model_config import PARAMETER_COUNT
    sampler = None
    if args.telemetry:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        import torch
        cards = visible_cards(args.nproc)
        sampler = Sampler(cards, "ZW-M890L" in torch.cuda.get_device_name(0))
    with sampler if sampler is not None else nullcontext():
        records = _training(cmd, training_environment(args.fa_wheel_dir))
    summary = json.loads(path.read_text())
    window = steady_window(records, summary, args.steps, args.timing_warmup)
    if (summary["active_profile"] != profile.name or summary["fallback_count"] != 0
            or summary["parameter_count"] != PARAMETER_COUNT
            or summary["total_steps"] != args.steps
            or summary["hardware"]["world_size"] != args.nproc
            or any(not math.isfinite(summary[k]) or summary[k] <= 0
                   for k in ("mean_step_s", "cells_per_sec", "effective_tflops_per_card"))):
        raise RuntimeError(f"{profile.name} produced an inconsistent training receipt")
    if sampler is not None:
        telemetry = window_stats(sampler.samples, [window], cards)
        if not telemetry["samples"]:
            raise RuntimeError(f"No complete telemetry sample during {profile.name} steady steps")
        summary["telemetry"] = dict(**telemetry, sampler=sampler.metadata(), windows_ns=[window],
                                    window_source="rank_zero_synchronized_window")
    return summary


def main(argv=None):
    from ppu_core.profiles import get_profile
    args = parse_args(argv)
    report = dict(profiles={}, nproc=args.nproc, micro_groups=args.micro_groups, accumulation=args.accum,
                  resident_batches=args.resident_batches, steps=args.steps, timing_warmup=args.timing_warmup,
                  data="data/dummy.npz", profile_order=list(args.profiles), smoke=args.smoke)
    with tempfile.TemporaryDirectory(prefix="sc-profile-runs-") as folder:
        profiles = [get_profile(name) for name in args.profiles]
        paths = [Path(folder) / (p.name + ".json") for p in profiles]
        commands = [train_command(args, p, path) for p, path in zip(profiles, paths)]
        for profile, path, cmd in zip(profiles, paths, commands):
            try:
                report["profiles"][profile.name] = run_profile(args, profile, path, cmd)
            except Exception as exc:
                write_json(args.output, dict(**report, status="failed", failed_profile=profile.name, error=str(exc)))
                raise
    write_json(args.output, dict(**report, status="complete"))


if __name__ == "__main__":
    main()
