"""Train the cluster test model on fixed synthetic counts with one device or torchrun."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from time import perf_counter
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from fixture import load_fixture
from ppu_core import (PowerFunctionEMA, ResponseCrossEntropy, SequenceBatch, build_model,
                      encode_counts, make_diffusion, prepare_step)
from ppu_core.profiles import get_profile
from runtime import (add_device_args, add_profile_args, atomic_output, file_sha256, hardware_info,
                     library_versions, resolve_device, synchronize, timing_summary)
from model_config import (CELLS, DEFAULT_MICRO_GROUPS, SUPPORTED_MICRO_GROUPS, PARAMETER_COUNT,
                          default_accumulation, settings)


def batch_for_draw(data, layout, draw, seed, device, *, validation=False):
    split = "eval" if validation else "train"
    n = layout.group_size
    # The first two test draws cover NT and a perturbation; subsequent training draws use p(NT)=0.1.
    rng = np.random.default_rng([seed, draw, int(validation)])
    nt = len(data["targets"])
    target_idx = int(rng.integers(nt))
    if not validation and (draw == 0 or (draw > 1 and rng.random() < 0.1)):
        target_idx = nt
    target = None if target_idx == nt else data["targets"][target_idx]
    control = data[f"{split}_control"]
    response = data[f"{split}_response"][target_idx]
    b = encode_counts(control[rng.choice(len(control), size=n, replace=False)])
    y = encode_counts(response[rng.choice(len(response), size=n, replace=False)])
    ids = torch.full((n, layout.block_size), layout.eos, dtype=torch.long, device=device)
    ids[:, :layout.prefix] = torch.as_tensor(layout.prefix_tokens(target), device=device)
    body = slice(layout.prefix, layout.seq_length)
    ids[:, body] = torch.as_tensor(y, device=device)
    eligible = torch.zeros_like(ids, dtype=torch.bool)
    eligible[:, body] = True
    groups = torch.full((n,), draw, dtype=torch.long, device=device)
    slots = torch.arange(n, device=device)
    controls = torch.as_tensor(b.astype(np.int64), device=device)
    return SequenceBatch(ids, layout.prefix, layout.seq_length, {
        "control_token_ids": controls, "control_available": torch.ones_like(controls, dtype=torch.bool),
        "eligible_mask": eligible, "set_id": groups, "source_group_id": groups.clone(),
        "cell_slot": slots, "global_cell_draw": groups * n + slots})


def training_batch(data, layout, first_draw, micro_groups, seed, device):
    """Pack whole, independently sampled sets into one model forward."""
    groups = [batch_for_draw(data, layout, first_draw + offset, seed, device)
              for offset in range(micro_groups)]
    if len(groups) == 1:
        return groups[0]
    return SequenceBatch(
        torch.cat([group.token_ids for group in groups], dim=0),
        layout.prefix, layout.seq_length,
        {key: torch.cat([group.metadata[key] for group in groups], dim=0)
         for key in groups[0].metadata},
    )


def measure_batch(batch, world, accumulation, expected_groups):
    """Read group membership and cell counts from the local input to this forward pass."""
    ids = batch.token_ids
    set_ids = batch.metadata["set_id"]
    if ids.ndim != 2 or set_ids.shape != (ids.shape[0],) or ids.device != set_ids.device:
        raise RuntimeError("Expected one set ID per input cell on the training device")
    groups, counts = torch.unique(set_ids, return_counts=True)
    micro_groups, micro_cells = groups.numel(), ids.shape[0]
    if micro_groups != expected_groups or not torch.all(counts == CELLS):
        raise RuntimeError(f"Expected {expected_groups} complete sets of {CELLS} cells per rank; "
                           f"observed {micro_groups} sets and {micro_cells} cells")
    return dict(micro_groups_per_rank=micro_groups, micro_cells_per_rank=micro_cells,
                global_groups_per_update=micro_groups * world * accumulation,
                global_cells_per_update=micro_cells * world * accumulation)


class ResidentBatches:
    def __init__(self, count, data, layout, micro_groups, seed, device, rank, world):
        self.bank = [training_batch(data, layout, (i * world + rank) * micro_groups, micro_groups, seed, device)
                     for i in range(count)]
        self.draw_stride = world * micro_groups
        self.group_size = layout.group_size

    def __getitem__(self, index):
        slot = index % len(self.bank)
        batch = self.bank[slot]
        offset = (index - slot) * self.draw_stride
        if not offset:
            return batch
        # Reuse token storage. Each revisit still gets its own online diffusion draw.
        meta = dict(batch.metadata)
        meta["set_id"] = meta["set_id"] + offset
        meta["source_group_id"] = meta["set_id"]
        meta["global_cell_draw"] = meta["global_cell_draw"] + offset * self.group_size
        return SequenceBatch(batch.token_ids, batch.condition_prefix_length, batch.seq_length, meta)


def forward_loss(model, batch, diffusion, criterion, seed, device, precision, profile="portable", check_values=True,
                 accumulate=None):
    profile = get_profile(profile)
    inputs, context = prepare_step(batch, diffusion, seed, profile.noise_backend, check_values=check_values)
    amp = torch.autocast(device.type, dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    with amp:
        output = model(inputs, patch_order=profile.masked_ce, check_values=check_values, accumulate=accumulate)
        expected_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        if output.logits.device != device or output.logits.dtype != expected_dtype:
            raise RuntimeError(f"Expected {device}/{expected_dtype}, got {output.logits.device}/{output.logits.dtype}")
        loss = criterion.training_loss(context, output) if profile.fused_transformer else criterion.compute(context, output).loss
    return loss


def clip_and_reduce(parameters, loss, world, consolidate):
    if consolidate:
        params = list(parameters)
        norm = torch.nn.utils.get_total_norm([p.grad for p in params if p.grad is not None], foreach=True)
        valid = torch.isfinite(norm) & (norm > 0) & torch.isfinite(loss)
        # Check on the producing stream before clipping or AdamW.
        torch._assert_async(valid, "Nonfinite loss or invalid gradient norm")
        torch.nn.utils.clip_grads_with_norm_(params, 1.0, norm, foreach=True)
        return torch.stack((loss, norm))
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    valid = (torch.isfinite(norm) & (norm > 0) & torch.isfinite(loss)).int()
    if world > 1:
        dist.all_reduce(valid)
        dist.all_reduce(loss)
    mean, count, norm_value = loss.item(), valid.item(), norm.item()
    if count != world or not np.isfinite(mean):
        raise FloatingPointError("Every rank must have finite loss and a finite positive gradient norm")
    return mean / world, norm_value


def log_step(step, metrics, lr, elapsed, batch_sizes):
    loss, grad_norm = metrics
    cells = batch_sizes["global_cells_per_update"]
    print(json.dumps(dict(stage="train", step=step, loss=loss, grad_norm=grad_norm, lr=lr, global_cells=cells,
                          step_seconds=elapsed, cells_per_sec=cells / elapsed, **batch_sizes)), flush=True)


def train(args, device, rank, world, backend):
    torch.manual_seed(args.seed)
    config = settings()
    profile = get_profile(args.opt_profile)
    if profile.fused_transformer and (device.type != "cuda" or args.precision != "bf16"):
        raise ValueError(f"Profile {profile.name} requires a CUDA-compatible device and --precision bf16")
    data = load_fixture(args.data)
    model = build_model(config, profile, fa_wheel_dir=args.fa_wheel_dir)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameter_count != PARAMETER_COUNT:
        raise RuntimeError(f"Expected {PARAMETER_COUNT:,} trainable parameters, got {parameter_count:,}")
    model = model.to(device)
    wrapped = (DistributedDataParallel(model, device_ids=None if device.type == "cpu" else [device.index],
                                       broadcast_buffers=False, gradient_as_bucket_view=profile.fused_transformer)
               if world > 1 else model)
    hardware = hardware_info(device, world)
    layout = model.layout
    diffusion = make_diffusion(layout.group_size)
    criterion = ResponseCrossEntropy(layout)
    fused = args.fused_adamw
    if fused is None and profile.fused_adamw and device.type == "cuda":
        fused = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.1, betas=(0.9, 0.95),
                                  fused=fused)
    ema = PowerFunctionEMA(model=model, enabled=True, stds=[0.05, 0.10])
    ema.register(model)
    initial_head = model.lm_head.weight.detach().clone()
    resident = (ResidentBatches(args.resident_batches, data, layout, args.micro_groups, args.seed, device, rank, world)
                if args.resident_batches else None)
    durations, metrics, learning_rates = [], [], []
    window_start = None
    allocator = getattr(torch, device.type, None)
    track_memory = all(hasattr(allocator, attr) for attr in
                       ("max_memory_allocated", "max_memory_reserved", "reset_peak_memory_stats"))
    for step in range(1, args.steps + 1):
        if step == args.timing_warmup + 1:
            synchronize(device)
            if track_memory:
                allocator.reset_peak_memory_stats(device)
            window_start = perf_counter()
        start = perf_counter()
        model.clear_step_grads()
        lr = 2e-4 * min(step / args.warmup, 1.) if args.warmup else 2e-4
        for group in optimizer.param_groups:
            group["lr"] = lr
        total_loss = torch.zeros((), device=device)
        for micro in range(args.accum):
            index = (step - 1) * args.accum + micro
            first_draw = (index * world + rank) * args.micro_groups
            batch = (resident[index] if resident is not None else
                     training_batch(data, layout, first_draw, args.micro_groups, args.seed, device))
            if index == 0 or not profile.fused_transformer:
                batch_sizes = measure_batch(batch, world, args.accum, args.micro_groups)
            if index == 0:
                print(json.dumps(dict(stage="device", rank=rank, world_size=world, device=str(device),
                                      hardware=hardware["name"], backend=backend, torch=str(torch.__version__),
                                      active_profile=profile.name, parameter_count=parameter_count,
                                      model_settings=config, **batch_sizes)), flush=True)
            sync = wrapped.no_sync() if world > 1 and micro + 1 < args.accum else nullcontext()
            with sync:
                loss = forward_loss(wrapped, batch, diffusion, criterion, args.seed, device, args.precision,
                                    profile, check_values=index == 0 or not profile.fused_transformer,
                                    accumulate=micro > 0 if profile.fused_transformer else None)
                scaled_loss = loss / args.accum
                scaled_loss.backward()
            total_loss.add_(scaled_loss.detach())
        metrics.append(clip_and_reduce(model.parameters(), total_loss, world, profile.consolidated_clip))
        optimizer.step()
        model.refresh_step_caches()
        global_cells = batch_sizes["global_cells_per_update"]
        ema.update(current_num_samples=step * global_cells, batch_size=global_cells, batched=profile.batched_ema)
        durations.append(perf_counter() - start)
        if step == args.steps:
            synchronize(device)
            window_end = perf_counter()
        learning_rates.append(lr)
        if rank == 0 and not profile.consolidated_clip:
            log_step(step, metrics[-1], lr, durations[-1], batch_sizes)
    steady = durations[args.timing_warmup:]
    if profile.consolidated_clip:
        values = torch.stack(metrics, dim=1)
        if world > 1:
            # DDP has already averaged gradients, so every rank has the same norm.
            values[0].div_(world)
            dist.all_reduce(values[0])
            if not torch.isfinite(values[0]).all().item():
                raise FloatingPointError("Nonfinite global training loss")
        if rank == 0:
            metrics = values.T.tolist()
            for step, (row, lr, elapsed) in enumerate(zip(metrics, learning_rates, durations), 1):
                log_step(step, row, lr, elapsed, batch_sizes)
    if rank == 0:
        final_loss, grad_norm = metrics[-1]

    peaks = [0, 0]
    if track_memory and steady:
        peaks = [allocator.max_memory_allocated(device), allocator.max_memory_reserved(device)]
    head = model.lm_head.weight.detach()
    delta = (head - initial_head).abs().max().item()
    if not np.isfinite(delta) or delta <= 0:
        raise RuntimeError("No finite optimizer update detected in the output head")
    maxima = torch.tensor([*peaks, model.fallback_count], device=device, dtype=torch.int64)
    if world > 1:
        reference = head.clone()
        dist.broadcast(reference, src=0)
        different = (head != reference).any().long()
        dist.all_reduce(different)
        if different.item():
            raise RuntimeError("Ranks disagree on the trained output head")
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
    if maxima[-1].item() != 0:
        raise RuntimeError("A fused operation reported a fallback")
    if rank == 0:
        val = None
        if not args.skip_validation:
            model.eval()
            with torch.no_grad():
                validation = batch_for_draw(data, layout, 0, args.seed + 1, device, validation=True)
                val = forward_loss(model, validation, diffusion, criterion, args.seed + 1, device,
                                   args.precision, profile).item()
            if not np.isfinite(val):
                raise FloatingPointError("Nonfinite held-out loss")
        if not args.skip_checkpoint:
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            shadow = {**state, **{k: v.detach().cpu() for k, v in ema.shadow_params[0].items()}}
            result = dict(step=args.steps, data_sha256=file_sha256(args.data), model_settings=config,
                          rank_count=world, device=str(device), precision=args.precision,
                          training_seed=args.seed, accumulation=args.accum, warmup_steps=args.warmup,
                          parameter_count=parameter_count, **batch_sizes, active_profile=profile.name,
                          resident_batches=args.resident_batches, deterministic=args.deterministic,
                          grad_norm=grad_norm, head_update_max=delta, validation_loss=val)
            with atomic_output(args.output) as stream:
                torch.save({**result, "model": state, "ema": shadow}, stream)
            print(json.dumps(dict(stage="checkpoint", **result, output=str(args.output))), flush=True)
        if args.summary_json:
            allocated, reserved, fallbacks = maxima.tolist()
            window = [round(t * 1e9) for t in (window_start, window_end)] if steady else None
            summary = dict(timing_summary(steady, global_cells, world, config,
                                          window_seconds=window_end - window_start if steady else None), **batch_sizes,
                           steady_window_ns=window, parameter_count=parameter_count,
                           timing_warmup=args.timing_warmup, total_steps=args.steps, final_loss=final_loss,
                           validation_loss=val, active_profile=profile.name, profile=asdict(profile),
                           resident_batches=args.resident_batches, deterministic=args.deterministic, fused_adamw=bool(fused),
                           hardware=hardware, library_versions=library_versions(model.attention_versions),
                           peak_allocated_gib=allocated / 2**30 if track_memory and steady else None,
                           peak_reserved_gib=reserved / 2**30 if track_memory and steady else None,
                           fallback_count=fallbacks)
            with atomic_output(args.summary_json) as stream:
                stream.write((json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
    if world > 1:
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_args(parser)
    add_profile_args(parser)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--fused-adamw", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--resident-batches", type=int, default=0, help="Device-resident fixture microbatches")
    parser.add_argument("--timing-warmup", type=int, default=0, help="Exclude the first K steps from timing statistics")
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--skip-checkpoint", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--backend", help="torch.distributed collective backend, e.g. nccl or gloo")
    parser.add_argument("--data", type=Path, default=Path("data/dummy.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/checkpoint.pt"))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--micro-groups", type=int, choices=SUPPORTED_MICRO_GROUPS, default=DEFAULT_MICRO_GROUPS,
                        help="Complete 128-cell sets per rank in each forward")
    parser.add_argument("--accum", type=int, help="Microbatches per rank per update (default: 16 / micro-groups)")
    parser.add_argument("--warmup", type=int, default=1000, help="One-based linear warmup steps")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    if args.accum is None:
        args.accum = default_accumulation(args.micro_groups)
    if min(args.steps, args.accum) < 1 or min(args.warmup, args.seed) < 0:
        parser.error("steps and accum must be positive; warmup and seed must be nonnegative")
    if min(args.resident_batches, args.timing_warmup) < 0:
        parser.error("resident-batches and timing-warmup must be nonnegative")
    outputs = [args.data] + ([] if args.skip_checkpoint else [args.output])
    if args.summary_json and args.summary_json.resolve() in {p.resolve() for p in outputs}:
        parser.error("Summary output must differ from the fixture and checkpoint")
    if not args.skip_checkpoint and args.output.resolve() == args.data.resolve():
        parser.error("Checkpoint output must differ from the fixture")
    if args.deterministic is None:
        args.deterministic = not get_profile(args.opt_profile).fused_transformer
    if args.deterministic and args.device.split(":")[0] == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(args.deterministic)
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    local_rank = int(os.environ["LOCAL_RANK"]) if world > 1 else None
    device = resolve_device(args.device, args.plugin, local_rank)
    backend = None
    if world > 1:
        backend = args.backend or {"cpu": "gloo", "cuda": "nccl"}.get(device.type)
        if not backend:
            parser.error("Specify the vendor collective --backend for this device")
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=5))
    try:
        train(args, device, rank, world, backend)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
