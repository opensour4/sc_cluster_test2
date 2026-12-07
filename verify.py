"""Check fixed-input logits, training loss and output-head gradients against NVIDIA."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path

import numpy as np
import torch

from fixture import load_fixture
from infer import sample_count_tokens
from ppu_core import (COUNT_SIZE, Layout, ModelInput, ResponseCrossEntropy, build_model, encode_counts,
                      make_diffusion, prepare_step)
from ppu_core.interfaces import LossInputContext
from ppu_core.model import load_matching_weights
from ppu_core.profiles import get_profile
from runtime import add_device_args, add_profile_args, file_sha256, resolve_device
from model_config import CELLS, GENES, PARAMETER_COUNT, settings


ROOT = Path(__file__).resolve().parent
SEED = 3407
MASKS_PER_CELL = 32
PROBE_CELLS = (0, 9, 31, 48, 65, 89, 113, 127)
PROBE_SLOTS = (0, 6, 9, 13, 18, 24, 29, 31)
GRAD_COLUMNS = (1, 79, 203, 481)
SHAPES = {"logits": (8, 48), "loss": (), "head_gradient": (48, 4), "head_gradient_norm": ()}

BLOCK_PROBES = ("transformer.h.0.attn.qkv.weight", "transformer.h.0.attn.proj.weight",
                "transformer.h.0.mlp.gate_proj.weight", "transformer.h.0.mlp.up_proj.weight",
                "transformer.h.0.mlp.down_proj.weight", "transformer.h.1.norm_1.weight")


# Bounds are (absolute, relative). The absolute floor handles entries close to zero.
# BF16 reductions and GEMMs have fewer significant bits than the full FP32 path.
TOLERANCES = {
    "fp32": {"logits": (3e-4, 5e-4), "loss": (1e-4, 1e-4),
             "head_gradient": (2e-5, 1e-3), "head_gradient_norm": (2e-4, 5e-4)},
    "bf16": {"logits": (0.035, 0.025), "loss": (0.01, 0.002),
             "head_gradient": (0.0007, 0.035), "head_gradient_norm": (0.003, 0.02)},
}
# Fused BF16 vs portable SDPA spans 13 layers of different FlashAttention/GEMM accumulation order (~1 extra BF16 ULP).
FUSED_BF16_TOLERANCES = {**TOLERANCES["bf16"], "logits": (0.045, 0.025)}


def fixed_case(data, layout, device):
    """Use all cells and genes; every cell has the same fixed mask density."""
    target = int(data["targets"][0])
    if target != 3:
        raise ValueError("Expected dummy target 3")
    b = encode_counts(data["eval_control"])
    y = encode_counts(data["eval_response"][0])
    tokens = np.full((CELLS, layout.block_size), layout.eos, dtype=np.int64)
    tokens[:, :layout.prefix] = layout.prefix_tokens(target)
    tokens[:, layout.prefix:layout.seq_length] = y
    mask = np.zeros_like(tokens, dtype=bool)
    rows = np.arange(CELLS)[:, None]
    genes = (113 * rows + 487 * np.arange(MASKS_PER_CELL)) % GENES
    mask[rows, layout.prefix + genes] = True
    ids = torch.as_tensor(tokens, device=device)
    selected = torch.as_tensor(mask, device=device)
    control = torch.as_tensor(b.astype(np.int64), device=device)
    group = torch.zeros(CELLS, dtype=torch.long, device=device)
    inputs = ModelInput(ids.masked_fill(selected, layout.mask_token), {
        "control_token_ids": control, "control_available": torch.ones_like(control, dtype=torch.bool),
        "set_id": group, "source_group_id": group, "mask_indices": selected,
    })
    probability = selected.float() * (MASKS_PER_CELL / GENES)
    ctx = LossInputContext(ids, layout.prefix, layout.seq_length, selected, probability)
    return inputs, ctx


def initialized_model(config, profile="portable", fa_wheel_dir=None):
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(SEED)
        with torch.device("cpu"):
            return build_model(config, profile, fa_wheel_dir=fa_wheel_dir)
    finally:
        torch.set_num_threads(previous_threads)


def checkpoint_weights(path, weights, data_sha):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint["data_sha256"] != data_sha or checkpoint["model_settings"] != settings():
        raise ValueError("Checkpoint and verification fixture must share the same data and model geometry")
    if checkpoint["parameter_count"] != PARAMETER_COUNT:
        raise ValueError("Checkpoint parameter count differs from the verification model")
    return checkpoint[weights], checkpoint["step"]


def block_probe(model, name):
    """Resolve a portable probe name to a leaf and its logical rows."""
    if model.opt_profile.fused_transformer:
        for half, key in enumerate(("gate_proj", "up_proj")):
            if f".mlp.{key}." in name:
                weight = model.get_parameter(name.replace(key, "w12"))
                width = model.config.intermediate_size
                return weight, slice(half * width, (half + 1) * width)
    return model.get_parameter(name), slice(None)


def measure(data_path, device, precision, opt_profile="portable", *, fa_wheel_dir=None, block_probes=False,
            initial_state=None, weight_seed=SEED):
    """Run the complete model forward and native masked CE, then differentiate the head."""
    profile = get_profile(opt_profile)
    if profile.fused_transformer and (device.type != "cuda" or precision != "bf16"):
        raise ValueError(f"Profile {profile.name} requires a CUDA-compatible device and --precision bf16")
    config = settings()
    if (config["genes"], config["cell_set_size"], config["n_layer"], config["n_embd"],
            config["n_head"], config["intermediate_size"], config["attention_axes"],
            config["attn_module"]) != (18533, 128, 13, 640, 10, 2560, ["L", "N"] * 6 + ["L"], "SDPA"):
        raise ValueError("Calibration requires the complete model architecture")
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(not profile.fused_transformer)
    if initial_state is None:
        model = initialized_model(config, profile, fa_wheel_dir)
    else:
        with torch.device("meta"):
            model = build_model(config, profile, fa_wheel_dir=fa_wheel_dir)
        load_matching_weights(model, initial_state, assign=True)
    count = sum(p.numel() for p in model.parameters())
    if count != PARAMETER_COUNT or count != 123_543_040 or COUNT_SIZE != 48:
        raise ValueError("Unexpected model size or output vocabulary")
    model.requires_grad_(False)
    model.lm_head.weight.requires_grad_(True)
    if block_probes:
        for name in BLOCK_PROBES:
            block_probe(model, name)[0].requires_grad_(True)
    model.to(device).eval()
    if model.lm_head.weight.device != device:
        raise RuntimeError("Model was not moved to the requested device")
    inputs, ctx = fixed_case(load_fixture(data_path), model.layout, device)
    amp = torch.autocast(device.type, dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
    with amp:
        output = model(inputs, patch_order=profile.masked_ce)
        if profile.masked_ce:
            cells, pos = ctx.mask_indices.nonzero(as_tuple=True)
            logits = output.logits[cells, model.gene_inv_perm[pos - model.layout.prefix]]
        else:
            logits = output.logits
        dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        if (logits.device != device or logits.dtype != dtype
                or logits.shape != (CELLS * MASKS_PER_CELL, COUNT_SIZE)):
            raise RuntimeError("Fixed-case logits have unexpected shape, device or precision")
        criterion = ResponseCrossEntropy(model.layout)
        loss = criterion.training_loss(ctx, output) if profile.fused_transformer else criterion.compute(ctx, output).loss
    loss.backward()
    if model.fallback_count != 0:
        raise RuntimeError("Numerical verification encountered a fused operator fallback")
    grad = model.lm_head.weight.grad
    if grad is None or grad.device != device or grad.shape != (48, 640):
        raise RuntimeError("Missing or misplaced output-head gradient")
    for tensor in (logits, loss, grad):
        if not torch.isfinite(tensor).all():
            raise FloatingPointError("Nonfinite fixed-case logits, loss or gradients")
    if not grad.any():
        raise RuntimeError("Fixed-case head gradient is zero")
    probe_rows = [row * MASKS_PER_CELL + slot for row, slot in zip(PROBE_CELLS, PROBE_SLOTS)]
    tensors = {"logits": logits[probe_rows], "loss": loss,
               "head_gradient": grad[:, list(GRAD_COLUMNS)], "head_gradient_norm": grad.norm()}
    values = {name: tensor.detach().float().cpu().tolist() for name, tensor in tensors.items()}
    identity = {"case_version": 1, "fixture_sha256": file_sha256(data_path), "seed": weight_seed,
                "model": config, "parameters": count, "target": 3, "mask_count": int(ctx.mask_indices.sum()),
                "probe_cells": list(PROBE_CELLS), "sorted_mask_slots": list(PROBE_SLOTS),
                "head_gradient_columns": list(GRAD_COLUMNS)}
    if block_probes:
        probes = {}
        for name in BLOCK_PROBES:
            weight, rows = block_probe(model, name)
            gradient = weight.grad
            if gradient is None:
                raise RuntimeError(f"Missing backbone gradient for {name}")
            flat = gradient[rows].detach().float().flatten()
            norm = flat.norm().item()
            if not np.isfinite(norm) or norm <= 0:
                raise FloatingPointError(f"Invalid backbone gradient norm for {name}")
            probes[name] = (norm, flat[::max(1, flat.numel() // 512)][:512].cpu().tolist())
        values["block_gradients"] = probes
    return identity, values


def compare_block_gradients(measured, expected):
    checks = {}
    for name in BLOCK_PROBES:
        norm, sample = measured[name]
        ref_norm, ref_sample = expected[name]
        diff = np.linalg.norm(np.subtract(sample, ref_sample))
        relative = float(diff / max(np.linalg.norm(ref_sample), np.finfo(float).tiny))
        norm_error = abs(norm / ref_norm - 1.)
        checks[name] = {"pass": max(relative, norm_error) <= 0.1, "sample_relative_l2": relative,
                        "relative_norm_error": norm_error, "limit": 0.1}
    return checks


def compare(observed, expected, precision, *, tolerances=None):
    """Check every value with its absolute-plus-relative error bound."""
    if set(observed) != set(SHAPES) or set(expected) != set(SHAPES):
        raise ValueError("Reference and measurement must contain all four numerical checks")
    bounds = TOLERANCES[precision] if tolerances is None else tolerances
    result = {}
    for name, shape in SHAPES.items():
        reference = np.asarray(expected[name], dtype=np.float64)
        measured = np.asarray(observed[name], dtype=np.float64)
        if reference.shape != shape or measured.shape != shape:
            raise ValueError(f"{name}: expected shape {shape}")
        if not np.isfinite(reference).all() or not np.isfinite(measured).all():
            raise ValueError(f"{name}: nonfinite reference or measurement")
        absolute, relative = bounds[name]
        error = np.abs(measured - reference)
        limit = absolute + relative * np.abs(reference)
        ratio = error / limit
        worst = int(ratio.argmax())
        result[name] = {"pass": bool(np.all(ratio <= 1)), "max_abs_error": float(error.max()),
                        "worst_error": float(error.flat[worst]), "allowed_at_worst": float(limit.flat[worst]),
                        "max_error_to_limit": float(ratio.flat[worst])}
    return result


def check_count_sampling(device):
    """Exercise the inference Gumbel-max operation on fixed FP64 draws."""
    logits = torch.zeros((4, COUNT_SIZE), dtype=torch.float64, device=device)
    uniform = torch.full_like(logits, 0.5)
    # First and last classes, a lower-logit class that wins after noise,
    # and two high quantiles that would both round to 1.0 in float32.
    logits[0, 0], logits[1, -1] = 3.0, 3.0
    logits[2, 15], uniform[2, 12] = 1.0, 0.9
    uniform[3, 30], uniform[3, 31] = 1.0 - 2**-30, 1.0 - 2**-45
    expected = [5, 52, 17, 36]
    tokens = sample_count_tokens(logits, uniform)
    if tokens.device != device or tokens.dtype != torch.long:
        raise RuntimeError("Sampled count token IDs have an unexpected device or dtype")
    actual = tokens.cpu().tolist()
    return {"pass": actual == expected, "expected": expected, "observed": actual}


def check_diffusion(data_path, device, backend):
    from train import training_batch
    layout = Layout(CELLS, GENES)
    batch = training_batch(load_fixture(data_path), layout, 0, 2, SEED, device)
    reference, ref_ctx = prepare_step(batch, make_diffusion(CELLS), SEED)
    inputs, ctx = prepare_step(batch, make_diffusion(CELLS), SEED, backend)
    masks_equal = torch.equal(ctx.mask_indices, ref_ctx.mask_indices)
    tokens_equal = torch.equal(inputs.noisy_token_ids, reference.noisy_token_ids)
    error = (ctx.p_mask - ref_ctx.p_mask).abs().max().item()
    return {"pass": masks_equal and tokens_equal and error <= 1e-7, "backend": backend,
            "masks_equal": masks_equal, "noisy_tokens_equal": tokens_equal, "max_probability_error": error}


def check_gate_table(device):
    from ppu_core.ops.swiglu import packed_swiglu
    # Include every finite BF16 gate, both signs, in the model's packed layout.
    magnitude = torch.arange(0x7f80, device=device, dtype=torch.int32)
    bits = torch.cat((magnitude, magnitude | 0x8000)).to(torch.int16)
    gate = torch.nn.functional.pad(bits.view(torch.bfloat16), (0, -len(bits) % 2560)).view(-1, 2560)
    value = torch.linspace(-0.75, 0.75, 2560, device=device).bfloat16().expand_as(gate)
    packed = torch.cat((gate, value), dim=-1).requires_grad_(True)
    expected, observed = (packed_swiglu(packed, kind) for kind in ("te", "table"))
    dy = value.contiguous()
    ref_grad, grad = (torch.autograd.grad(t, packed, dy)[0] for t in (expected, observed))
    forward = torch.equal(expected.view(torch.int16), observed.view(torch.int16))
    backward = torch.equal(ref_grad.view(torch.int16), grad.view(torch.int16))
    return {"pass": forward and backward, "forward_bits_equal": forward, "backward_bits_equal": backward}


def check_master_accumulation(device, profile):
    """Check each native dW route, including add, against exact dyadic gradients."""
    from ppu_core.ops.gemm_ppu import CachedProjection
    rng = torch.Generator().manual_seed(SEED)
    checks = {}
    for role, n, k in (("w12", 128, 32), ("w3", 32, 64), ("qkv", 96, 32), ("proj", 32, 32)):
        weight = torch.nn.Parameter(torch.zeros(n, k, device=device))
        projection = CachedProjection(role, profile, weight)
        expected = torch.zeros(n, k)
        # Start with a dirty buffer, as after an optimizer update with DDP bucket views.
        weight.grad = torch.full_like(weight, -1.)
        ptr = weight.grad.data_ptr()
        match = True
        for micro in range(16):
            x = torch.randint(-3, 4, (160, k), generator=rng).float()
            dy = torch.randint(-3, 4, (160, n), generator=rng).float() / 16
            projection(x.to(device, torch.bfloat16), accumulate=micro > 0).backward(dy.to(device, torch.bfloat16))
            expected.addmm_(dy.T, x)
            match = match and weight.grad.data_ptr() == ptr and torch.equal(weight.grad.cpu(), expected)
        checks[role] = match
    return {"pass": all(checks.values()), "exact_gradients_and_storage": checks, "microbatches": 16}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_args(parser)
    add_profile_args(parser)
    parser.add_argument("--data", type=Path, default=ROOT / "data/dummy.npz")
    parser.add_argument("--checkpoint", type=Path, help="Use trained weights on the same fixed input")
    parser.add_argument("--weights", choices=("model", "ema"), default="model", help="Checkpoint state to verify")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = resolve_device(args.device, args.plugin)
    reference = json.loads((ROOT / "references/numeric.json").read_text())
    data_sha = file_sha256(args.data)
    if data_sha != reference["identity"]["fixture_sha256"]:
        raise ValueError("Fixture SHA-256 differs from the numerical reference")
    profile = get_profile(args.opt_profile)
    if profile.fused_transformer and (device.type != "cuda" or args.precision != "bf16"):
        parser.error("Fused parity verification requires a CUDA-compatible BF16 device")
    initial_state, weight_seed = None, SEED
    if args.checkpoint:
        initial_state, checkpoint_step = checkpoint_weights(args.checkpoint, args.weights, data_sha)
        weight_seed = None
    elif profile.fused_transformer:
        initial_state = initialized_model(settings()).state_dict()
    identity, measured = measure(args.data, device, args.precision, profile, fa_wheel_dir=args.fa_wheel_dir,
                                 block_probes=profile.fused_transformer, initial_state=initial_state,
                                 weight_seed=weight_seed)
    if {**reference["identity"], "seed": weight_seed} != identity:
        raise ValueError("Reference identity differs from the measured case")
    if profile.fused_transformer:
        _, portable = measure(args.data, device, args.precision, block_probes=True, initial_state=initial_state,
                              weight_seed=weight_seed)
        checks = compare_block_gradients(measured.pop("block_gradients"), portable.pop("block_gradients"))
        checks.update(compare(measured, portable, args.precision, tolerances=FUSED_BF16_TOLERANCES))
        checks["online_diffusion"] = check_diffusion(args.data, device, profile.noise_backend)
        checks["master_accumulation"] = check_master_accumulation(device, profile)
        if profile.swiglu == "table":
            checks["swiglu_table"] = check_gate_table(device)
    elif args.checkpoint:
        checks = {"checkpoint_forward_backward": {"pass": measured["loss"] >= 0 and measured["head_gradient_norm"] > 0,
                  "loss": measured["loss"], "head_gradient_norm": measured["head_gradient_norm"]}}
    else:
        checks = compare(measured, reference["values"][args.precision], args.precision)
    checks["count_sampling"] = check_count_sampling(device)
    passed = all(check["pass"] for check in checks.values())
    report = {"stage": "numeric_verification", "pass": passed, "device": str(device),
              "precision": args.precision, "checks": checks}
    if profile.fused_transformer:
        report.update(active_profile=profile.name, reference="portable")
    if args.checkpoint:
        report.update(checkpoint_step=checkpoint_step, weights=args.weights)
    print(json.dumps(report, allow_nan=False), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
