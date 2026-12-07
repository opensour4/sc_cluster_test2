"""CPU contracts for the profile registry, math, checkpoint ABI and benchmark entry points."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import FrozenInstanceError, replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from model_config import dense_model_flops_per_update, settings
from ppu_core import Layout, PowerFunctionEMA, build_model, make_diffusion, prepare_step
from ppu_core.model import CountModel, load_matching_weights
from ppu_core.ops import build_ext
from ppu_core.ops.attention import AttentionDispatcher
from ppu_core.ops.fused_transformer import embed_patches, readout, run_13layer_blocks
from ppu_core.ops.gemm_ppu import CachedProjection, CachedWeight, _row_product, weight_gradient
from ppu_core.ops.native_noise import philox_uniform
from ppu_core.profiles import (PROFILES, AttentionRoutes, GatePipeline, OptimizationProfile, SplitK,
                               describe_profiles, get_profile)
from runtime import timing_summary
import train
import verify
import infer

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {".git", "runs", ".ai-pm"}


def source_files(suffixes):
    for directory, dirs, files in os.walk(ROOT):
        dirs[:] = [name for name in dirs if name not in EXCLUDED]
        for name in files:
            path = Path(directory, name)
            if path.suffix.casefold() in suffixes:
                yield path


def tiny_config(genes=33):
    return dict(genes=genes, cell_set_size=2, n_layer=2, n_embd=8, n_head=2,
                intermediate_size=16, attention_axes=["L", "N"])


def fixture_slice(genes=33):
    from fixture import load_fixture
    data = load_fixture(ROOT / "data/dummy.npz")
    return {k: (v[..., :2, :genes] if k.endswith(("_control", "_response")) else v)
            for k, v in data.items()}


def cpu_mixed_bmm(a, b, *, out_dtype, out):
    # The mixed-output overload is accelerator-only.
    assert a.dtype == b.dtype == torch.bfloat16 and out_dtype == out.dtype == torch.float32
    return torch.ops.aten.bmm.out(a.float(), b.float(), out=out)


class ProfilesAndParity(unittest.TestCase):
    def test_complete_registry(self):
        base = OptimizationProfile("portable")
        r0 = replace(base, name="round0", fused_transformer=True, swiglu="te",
                     attention=AttentionRoutes("fa3", "fa3", "fa3", "fa3"), rms_bwd_programs=1024,
                     rms_bwd_warps=4, rope_warps=4, fused_adamw=True, noise_backend="torch")
        r1 = replace(r0, name="round1", dw_splits=SplitK(w12=5, w3=10, qkv=10),
                     transpose_cache=True, row_bmm_groups=65, row_bmm_ops=("w3.fwd", "proj.fwd", "proj.dx"),
                     rms_bwd_programs=4096, rms_bwd_warps=1, swiglu="table")
        r2 = replace(r1, name="round2", attention=AttentionRoutes("fa3", "fa2", "fa2", "fa2"),
                     swiglu="native", gate_pipeline=GatePipeline(16384, 64, 49920, 128), noise_backend="cuda",
                     patch_lookup=True, masked_ce=True, fused_dw_epilogue=True)
        r3 = replace(r2, name="round3", dw_splits=SplitK(5, 10, 10, 16), rope_warps=1,
                     gate_pipeline=GatePipeline(11520, 64, 37440, 128), batched_ema=True, consolidated_clip=True)
        cuda = replace(r0, name="cuda_ref", attention=AttentionRoutes("fa3", "fa3", "fa2", "fa3"),
                       fa3_provider="xformers", dw_backend="cublaslt", rms_bwd_programs=4096,
                       rope_warps=1, noise_backend="cuda", patch_lookup=True, masked_ce=True, batched_ema=True,
                       consolidated_clip=True)
        profiles = (base, r0, r1, replace(r1, name="round1_sigmoid", swiglu="sigmoid"), r2, r3, cuda)
        self.assertEqual(dict(PROFILES), {p.name: p for p in profiles})
        self.assertEqual(set(json.loads(json.dumps(describe_profiles()))), set(PROFILES))
        self.assertIs(get_profile(r0), r0)
        with self.assertRaises(FrozenInstanceError):
            r3.rope_warps = 4
        with self.assertRaises(ValueError):
            get_profile("unknown")

    def test_full_geometry_and_checkpoint_abi(self):
        with torch.device("meta"):
            baseline = build_model(settings()).state_dict()
            for profile in PROFILES.values():
                with self.subTest(profile=profile.name):
                    model = CountModel(settings(), profile)
                    self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 123_543_040)
                    state = model.state_dict()
                    if profile.fused_transformer:
                        for i in range(13):
                            self.assertEqual(state[f"transformer.h.{i}.mlp.w12.weight"].shape, (5120, 640))
                        self.assertFalse(any("gate_proj" in key or "up_proj" in key for key in state))
                    else:
                        self.assertEqual(list(state), list(baseline))
                    self.assertTrue(all(v.is_meta for v in state.values()))
                    load_matching_weights(model, baseline)
                    self.assertEqual(model.fallback_count, 0)

    def test_checkpoint_values_and_portable_inference(self):
        data = fixture_slice()
        portable = build_model(tiny_config())
        batch = train.batch_for_draw(data, portable.layout, 0, 17, "cpu")
        inputs, _ = prepare_step(batch, make_diffusion(2))
        expected = portable(inputs).logits.detach()
        other = build_model(tiny_config())
        for name in PROFILES:
            with self.subTest(profile=name):
                source = build_model(tiny_config(), name)
                load_matching_weights(source, portable.state_dict())
                load_matching_weights(other, source.state_dict())
                torch.testing.assert_close(other(inputs).logits, expected, rtol=0, atol=0)
                if source.opt_profile.fused_transformer:
                    for key in verify.BLOCK_PROBES:
                        param, rows = verify.block_probe(source, key)
                        torch.testing.assert_close(param[rows], portable.get_parameter(key), rtol=0, atol=0)

    def test_packed_ema_inference_entry_point(self):
        config, data = tiny_config(), fixture_slice()
        portable = build_model(config)
        count = sum(p.numel() for p in portable.parameters())
        source = ROOT / "data/dummy.npz"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            expected = None
            for profile in ("portable", "round3"):
                with torch.device("meta"):
                    model = build_model(config, profile)
                load_matching_weights(model, portable.state_dict(), assign=True)
                model.to("cpu")
                torch.save(dict(step=1, model_settings=config, parameter_count=count, ema=model.state_dict(),
                                data_sha256=train.file_sha256(source)), checkpoint)
                target = root / "counts.npz"
                argv = ["infer.py", "--device", "cpu", "--precision", "fp32", "--steps", "2",
                        "--data", str(source), "--checkpoint", str(checkpoint), "--output", str(target)]
                with (patch.object(infer, "settings", return_value=config), patch.object(infer, "PARAMETER_COUNT", count),
                      patch.object(infer, "load_fixture", return_value=data), patch.object(sys, "argv", argv),
                      redirect_stdout(io.StringIO())):
                    infer.main()
                with np.load(target) as prediction:
                    if expected is None:
                        expected = prediction["counts"]
                    else:
                        np.testing.assert_array_equal(prediction["counts"], expected)

    def test_flops(self):
        full = dense_model_flops_per_update(32768)
        self.assertTrue(math.isclose(full, 10.70583e15, rel_tol=1e-5))
        self.assertEqual(full, 10_705_830_517_145_600)
        self.assertEqual(dense_model_flops_per_update(4096), full / 8)
        self.assertEqual(dense_model_flops_per_update(0), 0)
        cfg = settings()
        cfg["attention_axes"] = ["N"] * 13
        difference = 32768 * 12 * 640 * 585 * 7 * (585 - 128)
        self.assertEqual(full - dense_model_flops_per_update(32768, cfg), difference)
        with self.assertRaises(ValueError):
            dense_model_flops_per_update(-1)

    def test_factorized_input_and_readout(self):
        for genes in (32, 33):
            model = build_model(tiny_config(genes), "round0")
            batch = train.batch_for_draw(fixture_slice(genes), model.layout, 1, 8, "cpu")
            inputs, _ = prepare_step(batch, make_diffusion(2))
            ids, meta = inputs.noisy_token_ids, inputs.metadata
            # Use full precision to isolate layout, selector, tail and gradient math.
            packed = embed_patches(model, ids, meta)
            expected = model._embed_patches(ids, meta)
            prefix = model.layout.prefix
            torch.testing.assert_close(packed[:, prefix:prefix+model.num_patches],
                                       expected[:, prefix:prefix+model.num_patches])
            states = torch.randn_like(expected)
            expanded = model.depatch_expand(states[:, prefix:prefix+model.num_patches]).reshape(2, -1, 8)
            dense = model.lm_head(expanded)
            torch.testing.assert_close(readout(model, states, None, True), dense)
            logits = readout(model, states, None, False)
            self.assertEqual(logits.shape, (*ids.shape, 48))
            torch.testing.assert_close(readout(model, states, meta["mask_indices"], False), logits[meta["mask_indices"]])
            actual_grad = torch.autograd.grad(readout(model, states, None, True).sum(), model.depatch_expand.weight)[0]
            direct_grad = torch.autograd.grad(dense.sum(), model.depatch_expand.weight)[0]
            torch.testing.assert_close(actual_grad, direct_grad, atol=1e-5, rtol=1e-5)

    def test_projection_cache_and_packed_master_grads(self):
        torch.manual_seed(82)
        master = torch.nn.Parameter(torch.randn(32, 8))
        cache = CachedProjection("w12", get_profile("round1"), master)
        self.assertTrue(cache.transposed.is_contiguous())
        torch.testing.assert_close(cache.transposed.T, master.bfloat16(), rtol=0, atol=0)
        x = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(6, 32, dtype=torch.bfloat16)
        with patch.object(torch, "bmm", new=cpu_mixed_bmm):
            cache(x, accumulate=False).backward(dy)
            first = master.grad.data_ptr()
            cache(x, accumulate=True).backward(dy)
            self.assertEqual(master.grad.data_ptr(), first)
            torch.testing.assert_close(master.grad, 2 * (dy.float().T @ x.detach().float()))
            # Standalone autograd.grad must leave an existing master gradient intact.
            old = master.grad.clone()
            (dw,) = torch.autograd.grad(cache(x), master, dy)
            torch.testing.assert_close(dw, old / 2)
            torch.testing.assert_close(old, master.grad, rtol=0, atol=0)
        torch.testing.assert_close(x.grad, 2 * (dy @ cache.value))
        rows, weight = torch.randn(131, 8), torch.randn(8, 7)
        torch.testing.assert_close(_row_product(rows, weight, 65), rows @ weight)

    def test_cached_outer_cast_and_clip(self):
        weight = torch.nn.Parameter(torch.randn(6, 4))
        cache = CachedWeight(weight)
        grad = torch.arange(24, dtype=torch.bfloat16).view(4, 6).T
        weight.grad = torch.full_like(weight, -9.)
        ptr = weight.grad.data_ptr()
        for micro in range(3):
            cache.cast(micro > 0).backward(grad)
            torch.testing.assert_close(weight.grad, (micro + 1) * grad.float(), rtol=0, atol=0)
            self.assertEqual(weight.grad.data_ptr(), ptr)
            self.assertFalse(cache.value.requires_grad)
        previous = weight.grad.clone()
        with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
            train.clip_and_reduce([weight], torch.tensor(float("nan")), 1, True)
        torch.testing.assert_close(weight.grad, previous, rtol=0, atol=0)
        with patch.object(train.dist, "all_reduce", side_effect=AssertionError("per-step metric collective")):
            stats = train.clip_and_reduce([weight], torch.tensor(2.), 2, True)
        torch.testing.assert_close(stats, torch.stack((torch.tensor(2.), previous.norm())))
        self.assertAlmostEqual(weight.grad.norm().item(), 1., places=6)

    def test_step_cached_patch_and_readout_gradients(self):
        model = build_model(tiny_config(), "round0")
        weights = (model.patch_proj.weight, model.depatch_expand.weight, model.lm_head.weight)
        patch_weight, depatch_weight, head_weight = map(CachedWeight, weights)
        batch = train.batch_for_draw(fixture_slice(), model.layout, 0, 17, "cpu")
        inputs, _ = prepare_step(batch, make_diffusion(2))
        ids, meta = inputs.noisy_token_ids, inputs.metadata
        sums = [torch.zeros_like(p) for p in weights]
        for micro in range(3):
            add = micro > 0
            with torch.autocast("cpu", dtype=torch.bfloat16):
                native = readout(model, embed_patches(model, ids, meta), None, True)
                states = embed_patches(model, ids, meta, patch_weight.cast(add))
                cached = readout(model, states, None, True, depatch_weight=depatch_weight.cast(add),
                                 head_weight=head_weight.cast(add))
            torch.testing.assert_close(cached, native, atol=0, rtol=0)
            dy = torch.randn_like(cached)
            grads = torch.autograd.grad(native, weights, dy)
            cached.backward(dy)
            for actual, total, grad in zip(weights, sums, grads):
                total.add_(grad)
                torch.testing.assert_close(actual.grad, total, atol=0, rtol=0)

    def test_sdpa_and_unavailable_backend(self):
        dispatcher = AttentionDispatcher(get_profile("portable"))
        qkv = torch.randn(2, 7, 2, 3, 4, requires_grad=True)
        out = dispatcher(qkv, "N")
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(3))
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        torch.testing.assert_close(out, expected)
        self.assertEqual(torch.autograd.grad(out.sum(), qkv)[0].shape, qkv.shape)
        with patch.dict(os.environ, {"SC_FA_WHEEL_DIR": ""}), patch(
            "ppu_core.ops.attention._load", side_effect=ImportError("unavailable")
        ):
            with self.assertRaisesRegex(RuntimeError, "requires fa3"):
                AttentionDispatcher(get_profile("round0"))
            with self.assertRaisesRegex(RuntimeError, "requires fa2"):
                AttentionDispatcher(get_profile("round2"))
        x = torch.randn(2, 7, 8)
        portable = build_model(tiny_config())
        torch.testing.assert_close(run_13layer_blocks(portable, x), portable.run_13layer_blocks(x))
        with self.assertRaisesRegex(RuntimeError, "CUDA-compatible"):
            run_13layer_blocks(build_model(tiny_config(), "round2"), x)

    def test_split_gradient_orientation_and_tail(self):
        rows = 53
        x = torch.randn(rows, 7).bfloat16()
        dy = torch.randn(rows, 12).bfloat16()
        with patch.object(torch, "bmm", side_effect=cpu_mixed_bmm) as bmm:
            for role, parts in (("w12", 5), ("w3", 10), ("qkv", 10)):
                result = torch.empty(12, 7)
                weight_gradient(dy, x, role, get_profile("round1"), out=result)
                self.assertEqual(bmm.call_args.args[0].shape[0], parts)
                torch.testing.assert_close(result, dy.float().T @ x.float())
                weight_gradient(dy, x, role, get_profile("round1"), out=result, add=True)
                torch.testing.assert_close(result, 2 * (dy.float().T @ x.float()))

    def test_fused_gradient_destinations(self):
        x = torch.arange(40).view(10, 4).bfloat16()
        dy = torch.arange(80).view(10, 8).bfloat16()
        expected = dy.float().T @ x.float()
        dest = torch.full_like(expected, -17)
        calls = []

        def reduce_into(parts, out, *, reverse, add, tile):
            self.assertIs(out, dest)
            total = parts.sum(0)
            total = total.T if reverse else total
            calls.append(add)
            if add:
                out.add_(total)
            else:
                out.copy_(total)

        def general_gemm(a, b, workspace, *, out_dtype, layout, out, accumulate):
            self.assertEqual((layout, out_dtype), ("NT", torch.float32))
            self.assertIs(out, dest)
            calls.append(accumulate)
            return (torch.addmm(out, b.float().T, a.float(), beta=int(accumulate), out=out),)

        modules = {"ppu_core.ops.dw_epilogue": SimpleNamespace(reduce_into=reduce_into),
                   "transformer_engine.pytorch.cpp_extensions": SimpleNamespace(general_gemm=general_gemm)}
        with (patch.dict(sys.modules, modules), patch.object(torch, "bmm", new=cpu_mixed_bmm),
              patch.object(torch.cuda, "current_stream"), patch("ppu_core.ops.gemm_ppu._lt_workspace")):
            for profile in ("round2", "round3", "cuda_ref"):
                for role in ("w12", "qkv"):
                    calls.clear()
                    for micro in range(3):
                        result = weight_gradient(dy, x, role, get_profile(profile), out=dest, add=micro > 0)
                        self.assertIs(result, dest)
                        torch.testing.assert_close(result, (micro + 1) * expected, rtol=0, atol=0)
                    self.assertEqual(calls, [False, True, True])

    def test_device_noise_and_inverse_cdf(self):
        u = torch.linspace(0, 1, 1025)
        reference = make_diffusion(2)._uniform_to_exponential_t(u)
        torch.testing.assert_close(make_diffusion(2).device_times(u), reference, rtol=0, atol=1e-7)
        expected = torch.tensor(0x6627e8d5).float() * 2.**-32 + 2.**-33
        self.assertEqual(philox_uniform(torch.tensor([0]), 1, 0).item(), expected.item())
        layout = Layout(2, 33)
        batch = train.training_batch(fixture_slice(), layout, 3, 2, 13, "cpu")
        batch.metadata["eligible_mask"][:, layout.prefix] = False
        original = batch.token_ids.clone()
        inputs, ctx = prepare_step(batch, make_diffusion(2), 19, "torch")
        other, repeated = prepare_step(batch, make_diffusion(2), 19, "torch")
        self.assertTrue(torch.equal(inputs.noisy_token_ids, other.noisy_token_ids))
        self.assertTrue(torch.equal(ctx.mask_indices, repeated.mask_indices))
        self.assertTrue(torch.equal(ctx.token_ids, original))
        eligible = batch.metadata["eligible_mask"]
        self.assertFalse((ctx.mask_indices & ~eligible).any())
        self.assertFalse(ctx.p_mask[~eligible].any())
        self.assertTrue((inputs.noisy_token_ids[:, layout.prefix] == layout.mask_token).all())
        self.assertTrue(torch.equal(ctx.p_mask[::2], ctx.p_mask[1::2]))
        self.assertFalse(torch.equal(ctx.p_mask[0], ctx.p_mask[2]))
        self.assertFalse(torch.equal(ctx.mask_indices[0], ctx.mask_indices[1]))

    def test_resident_batches_and_batched_ema(self):
        bank = train.ResidentBatches(2, fixture_slice(), Layout(2, 33), 2, 100, "cpu", 1, 3)
        a, b = bank[1], bank[5]
        self.assertEqual(a.token_ids.data_ptr(), b.token_ids.data_ptr())
        torch.testing.assert_close(b.metadata["set_id"], a.metadata["set_id"] + 24)
        torch.testing.assert_close(b.metadata["global_cell_draw"], a.metadata["global_cell_draw"] + 48)
        model = torch.nn.Linear(3, 4)
        loop, batched = (PowerFunctionEMA(model=model, enabled=True, stds=(0.05, 0.1)) for _ in range(2))
        for ema in (loop, batched):
            ema.register(model)
        for step in range(1, 5):
            with torch.no_grad():
                model.weight.add_(step)
            for ema in (loop, batched):
                ema.update(current_num_samples=step * 32, batch_size=32, batched=ema is batched)
        for first, second in zip(loop.shadow_params, batched.shadow_params):
            for key in first:
                torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)

    def test_training_summary_and_warmup(self):
        config = tiny_config()
        count = sum(p.numel() for p in build_model(config).parameters())
        stats = timing_summary([1., 3.], 4096, 2, window_seconds=8.)
        self.assertEqual(stats["mean_step_s"], 4.)
        self.assertEqual(stats["median_step_s"], 2.)
        self.assertAlmostEqual(stats["p90_step_s"], 2.8)
        self.assertEqual(stats["cells_per_sec"], 1024.)
        self.assertEqual(stats["effective_tflops_per_card"], dense_model_flops_per_update(4096) / 8e12)
        self.assertIsNone(timing_summary([], 4096, 1, window_seconds=None)["mean_step_s"])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            argv = ["train.py", "--device", "cpu", "--precision", "fp32", "--steps", "3", "--warmup", "0",
                    "--accum", "2", "--resident-batches", "1", "--timing-warmup", "1",
                    "--skip-checkpoint", "--skip-validation", "--summary-json", str(root / "summary.json"),
                    "--output", str(root / "unused.pt")]
            output = io.StringIO()
            mode = torch.are_deterministic_algorithms_enabled()
            self.addCleanup(torch.use_deterministic_algorithms, mode)
            with (patch.object(sys, "argv", argv), patch.object(train, "settings", return_value=config),
                  patch.object(train, "PARAMETER_COUNT", count), patch.object(train, "CELLS", 2),
                  patch.object(train, "load_fixture", return_value=fixture_slice()),
                  patch.dict(os.environ, {"WORLD_SIZE": "1", "RANK": "0"}), redirect_stdout(output),
                  patch.object(train, "synchronize") as sync,
                  patch.object(train, "perf_counter", side_effect=[0., 1., 2., 3., 4., 5., 8., 12.])):
                train.main()
            run = json.loads((root / "summary.json").read_text())
            steps = [record for record in map(json.loads, output.getvalue().splitlines()) if record["stage"] == "train"]
            self.assertEqual(run["steady_steps"], 2)
            self.assertEqual(sync.call_count, 2)
            self.assertEqual(run["steady_window_ns"], [2_000_000_000, 12_000_000_000])
            self.assertEqual(run["mean_step_s"], 5.)
            self.assertEqual([s["step_seconds"] for s in steps], [1., 1., 3.])
            self.assertEqual(run["final_loss"], steps[-1]["loss"])
            self.assertIsNone(run["validation_loss"])
            self.assertEqual(run["active_profile"], "portable")
            self.assertEqual(run["fallback_count"], 0)
            self.assertTrue(run["deterministic"])
            self.assertEqual(set(p.name for p in root.iterdir()), {"summary.json"})

    def test_checkpoint_and_validation_entry_point(self):
        config = tiny_config()
        count = sum(p.numel() for p in build_model(config).parameters())
        data = fixture_slice()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = torch.are_deterministic_algorithms_enabled()
            self.addCleanup(torch.use_deterministic_algorithms, original)
            argv = ["train.py", "--device", "cpu", "--precision", "fp32", "--steps", "1", "--accum", "1",
                    "--warmup", "0", "--no-deterministic", "--data", str(ROOT / "data/dummy.npz"),
                    "--output", str(root / "weights.pt"), "--summary-json", str(root / "summary.json")]
            with (patch.object(sys, "argv", argv), patch.object(train, "settings", return_value=config),
                  patch.object(train, "PARAMETER_COUNT", count), patch.object(train, "CELLS", 2),
                  patch.object(train, "load_fixture", return_value=data), redirect_stdout(io.StringIO()),
                  patch.dict(os.environ, {"WORLD_SIZE": "1", "RANK": "0"})):
                train.main()
            ckpt = torch.load(root / "weights.pt", weights_only=True, map_location="cpu")
            summary = json.loads((root / "summary.json").read_text())
            self.assertTrue(math.isfinite(ckpt["validation_loss"]))
            self.assertEqual(summary["validation_loss"], ckpt["validation_loss"])
            self.assertFalse(summary["deterministic"])
            self.assertFalse(summary["fused_adamw"])
            with patch.object(verify, "settings", return_value=config), patch.object(verify, "PARAMETER_COUNT", count):
                ema, step = verify.checkpoint_weights(root / "weights.pt", "ema", ckpt["data_sha256"])
                self.assertEqual(step, 1)
                with self.assertRaisesRegex(ValueError, "fixture"):
                    verify.checkpoint_weights(root / "weights.pt", "model", "0" * 64)
            for name in PROFILES:
                model = build_model(config, name)
                load_matching_weights(model, ckpt["model"])
                load_matching_weights(model, ema)


class DistributionChecks(unittest.TestCase):
    def test_wheel_selection_and_hybrid_attention(self):
        # Exercise the SDK calling conventions without loading binary extensions.
        fa3 = """
import torch
def flash_attn_func(q, k, v, softmax_scale, return_attn_probs):
    assert return_attn_probs
    return q + 3, q.new_zeros((q.size(0), q.size(2), q.size(1)))
def _flash_attn_backward(go, q, k, v, out, lse, sq, sk, uq, uk, mq, mk, dq, dk, dv,
                         scale, causal, left, right, softcap, deterministic, margin):
    for d in (dq, dk, dv):
        d.fill_(3)
"""
        fa2 = """
def _flash_attn_forward(q, k, v, *args):
    return q + 2, q.new_zeros((q.size(0), q.size(2), q.size(1))), None, None
def _flash_attn_backward(go, q, k, v, out, lse, dq, dk, dv, *args):
    for d in (dq, dk, dv):
        d.fill_(2)
"""
        fa_keys = ("flash_attn_interface", "flash_attn", "flash_attn.flash_attn_interface")
        saved_modules = {k: sys.modules.get(k) for k in fa_keys}
        try:
            with TemporaryDirectory() as directory, patch.object(sys, "path", list(sys.path)):
                root = Path(directory)
                for name in fa_keys:
                    sys.modules.pop(name, None)
                (root / "fa3").mkdir()
                (root / "fa2").mkdir()
                (root / "fa3/flash_attn_interface.py").write_text(fa3)
                info = root / "fa3/flash_attn_3-3.0.dist-info"
                info.mkdir()
                (info / "METADATA").write_text("Name: flash-attn-3\nVersion: 3.0\n")
                with ZipFile(root / "fa2/test.whl", "w") as archive:
                    archive.writestr("flash_attn-2.8.data/platlib/flash_attn/__init__.py", "")
                    archive.writestr("flash_attn-2.8.data/platlib/flash_attn/flash_attn_interface.py", fa2)
                    archive.writestr("flash_attn-2.8.dist-info/METADATA", "Name: flash-attn\nVersion: 2.8\n")
                with (patch("ppu_core.ops.attention.WHEEL_CACHE", root / "cache"),
                      patch.dict(os.environ, {"SC_FA_WHEEL_DIR": str(root)})):
                    dispatcher = AttentionDispatcher(get_profile("round2"))
                    self.assertEqual(dispatcher.versions, {"fa2": "2.8", "fa3": "3.0"})
                    for axis, forward in (("L", 3), ("N", 2)):
                        x = torch.rand(2, 7, 3, 3, 4, requires_grad=True)
                        y = dispatcher(x, axis)
                        torch.testing.assert_close(y, x.select(3, 0) + forward)
                        torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], torch.full_like(x, 2))
                    routes = AttentionRoutes("fa3", "fa3", "fa2", "fa3")
                    other = AttentionDispatcher(replace(get_profile("round2"), attention=routes))
                    y = other(x, "N")
                    torch.testing.assert_close(y, x.select(3, 0) + 2)
                    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], torch.full_like(x, 3))
        finally:
            for k in fa_keys:
                if saved_modules[k] is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = saved_modules[k]

    def test_cli_help_and_python_compilation(self):
        for script, flags in (("train.py", ("--opt-profile", "--no-deterministic", "--resident-batches",
                                            "--summary-json", "--skip-checkpoint", "--fused-adamw")),
                              ("verify.py", ("--opt-profile", "--fa-wheel-dir", "--checkpoint")),
                              ("ppu_core/ops/build_ext.py", ("--arch", "--nvcc"))):
            result = subprocess.run([sys.executable, script, "--help"], cwd=ROOT, capture_output=True,
                                    text=True, check=True)
            for flag in flags:
                self.assertIn(flag, result.stdout)
        with TemporaryDirectory() as directory:
            env = dict(os.environ, PYTHONPYCACHEPREFIX=directory)
            subprocess.run([sys.executable, "-m", "py_compile", *sorted(source_files({".py"}))],
                           cwd=ROOT, env=env, check=True)

    def test_atomic_builder(self):
        with TemporaryDirectory() as directory, patch.object(build_ext, "ROOT", Path(directory)):
            root = Path(directory)
            (root / "csrc").mkdir()
            source = root / "csrc/gate.cu"
            source.write_text("first")
            def compile_object(command, check):
                self.assertIn("-arch=sm_89", command)
                self.assertIn("--shared", command)
                Path(command[-1]).write_bytes(source.read_bytes())
            with patch.object(build_ext.subprocess, "run", side_effect=compile_object) as compiler:
                def build(_):
                    return build_ext.ensure_built("gate", arch="sm_89", nvcc=sys.executable)
                with ThreadPoolExecutor(max_workers=4) as workers:
                    outputs = list(workers.map(build, range(8)))
                self.assertEqual(compiler.call_count, 1)
                self.assertEqual(set(outputs), {root / "build/sm_89/gate.so"})
                source.write_text("second")
                compiler.side_effect = subprocess.CalledProcessError(1, "nvcc")
                with self.assertRaises(subprocess.CalledProcessError):
                    build(0)
                self.assertEqual(outputs[0].read_text(), "first")
                compiler.side_effect = compile_object
                self.assertEqual(build(0).read_text(), "second")
        for name, major, minor, arch in (("ZW-M890L", 9, 0, "sm_89"), ("NVIDIA L20Z", 9, 0, "sm_90")):
            from types import SimpleNamespace
            props = SimpleNamespace(name=name, major=major, minor=minor)
            with (patch.object(torch.cuda, "is_available", return_value=True),
                  patch.object(torch.cuda, "current_device", return_value=0),
                  patch.object(torch.cuda, "get_device_properties", return_value=props)):
                self.assertEqual(build_ext.detect_arch(), arch)

    def test_public_source_distribution(self):
        # Byte lengths and SHA-256 signatures let the public test reject even
        # embedded substrings without redistributing the excluded vocabulary.
        signatures = {}
        for size, digest in SOURCE_SIGNATURES:
            signatures.setdefault(size, set()).add(bytes.fromhex(digest))
        for path in source_files({".py", ".cu", ".sh", ".txt"}):
            content = (str(path.relative_to(ROOT)) + "\n" + path.read_text()).casefold().encode()
            for size, digests in signatures.items():
                for i in range(len(content) - size + 1):
                    if hashlib.sha256(content[i:i+size]).digest() in digests:
                        self.fail(f"Excluded substring in {path.relative_to(ROOT)} at byte {i}")


SOURCE_SIGNATURES = (
    (3, "8b6b767c3df161e7401893c1f1056156911475cdc3bcbfe29c54865995c03dac"),
    (7, "e99ba6cdc768d247f72a021f90911e52702c635bee3bf368b45b6a9929f6d653"),
    (8, "d7364e0685847aa52906b4a2bd6370dd72fd236e3e2f412c68d4327d35e16f3f"),
    (8, "bd8c027f832c065cb34b4fd5ecdeb69b524a78e594c4a493cab6dc647402d1c5"),
    (6, "38c1db86049130c81c89b220edc3a2f8ad68a6faac2dcad71ce0f06e9e194248"),
    (8, "713ec46512c8f37127281f0e10c5eecb7f41e493c29aaebfc3105e919131cc43"),
    (6, "4906a49adc5c472b34483976104ec1d76992745367cc22d5fbc2a4db8e8e1ed7"),
    (9, "f5aff409ef2db8f37291716d6e974981d625029bb64e2961a7a603e4ea22f469"),
    (6, "bf67663d32fee7506f301e8fd185de16467bc3fed2739275ccbf5bbcfbda167b"),
    (4, "ac93894e13c0a5015089168a375eeba22fcc1eb890bcddec84b8f2f8ae22b6a1"),
    (10, "61fa99a116f2260d67d7b1631e30601bc0d7a96e0c5e9ff647703f110906944c"),
    (14, "8451c3de0e2f8c45be3ad82067d98763eccb31d515bc5343aa51c17980841bc8"),
    (4, "3ff0923b0ce6d39b5a5cf157627f087ccaeb798be9d530c7381f22b8ea7960ac"),
    (4, "a3486f31b1461f9e468a002e9ba429969d12517eed761b76aaeae632301e8741"),
    (4, "edfb88a0fcb8e242b0de11865aa2a07ce1913e91625e2499e3368adc27a19f92"),
    (4, "a74fc791d133f66a49436c17e95a6e881830585c168bf6ffd7a4b22898443338"),
    (3, "f6cde5c6ea6fd97de48ae8e9ca4c68763288bace2eec20e7a6cb5673a7a3e61e"),
    (5, "c1399e5d3f54020b655dc03e1cee1ae07d62dfa5c6689082d63536e4ddaad84b"),
    (5, "0ce50daa73cb815859286ec7269167f8cecc6db371b0d9631a7b50ffd43496d9"),
    (9, "863f2c6efe48dcd4b611b54c987afb739883f0730cba3a1b51703591a2c1d4e9"),
    (14, "d840ec92e110ed2f9867343c61525b26dced5f1455060765087babcb4f7c3657"),
    (7, "91142db0d62a850a85a652366ebad47e2d18554938a1c0e5030fd5f67ed730a4"),
    (8, "4469a7341613164b509dc834af1dba5f577f487381c2b0e436d6aed6860cf470"),
    (15, "785ef3f8fa16b53bf56bcf6ad832bc627228eff19a8643594e6579d0042d8d8e"),
)
