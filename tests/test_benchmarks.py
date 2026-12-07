"""CPU checks for benchmark protocols, accuracy gates and portable entry points."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from benchmarks import _attention, _common, _telemetry
from benchmarks import bench_13layer as core
from benchmarks import bench_ppu_specific_ops as ops
from benchmarks import bench_roofline as roof
from benchmarks import run_profiles as runner
from ppu_core.profiles import PROFILES, get_profile

if __package__:
    from .test_profiles_and_parity import SOURCE_SIGNATURES
else:
    from test_profiles_and_parity import SOURCE_SIGNATURES


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"


class EntryPoints(unittest.TestCase):
    def test_compile_and_cli_help_outside_checkout(self):
        with TemporaryDirectory() as directory:
            sources = [*sorted(BENCH.glob("*.py")), Path(__file__).resolve()]
            env = dict(os.environ, PYTHONPYCACHEPREFIX=directory)
            subprocess.run([sys.executable, "-m", "py_compile", *sources], check=True, env=env, cwd=directory)
            for name in ("bench_13layer", "bench_ppu_specific_ops", "bench_roofline", "run_profiles"):
                with self.subTest(name=name):
                    reply = subprocess.run([sys.executable, BENCH / (name + ".py"), "--help"], check=True,
                                           cwd=directory, text=True, capture_output=True)
                    for flag in ("--output", "--smoke"):
                        self.assertIn(flag, reply.stdout)

    def test_public_benchmark_sources(self):
        signatures = {}
        for length, digest in SOURCE_SIGNATURES:
            signatures.setdefault(length, set()).add(bytes.fromhex(digest))
        paths = [p for p in BENCH.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        for path in [*paths, Path(__file__).resolve()]:
            data = (str(path.relative_to(ROOT)) + "\n" + path.read_text()).casefold().encode()
            for length, forbidden in signatures.items():
                for i in range(len(data)-length+1):
                    if hashlib.sha256(data[i:i+length]).digest() in forbidden:
                        self.fail(f"Excluded substring in {path.name} at byte {i}")


class RooflineAndTelemetry(unittest.TestCase):
    def test_units_and_exact_cases(self):
        self.assertEqual(roof.gemm_tflops(10000, 10000, 5000, 2), 500)
        self.assertEqual(roof.copy_gb_s(2**30, 1), 2147.483648)
        cases = {c.name: c for c in roof.simultaneous_cases()}
        self.assertEqual(set(cases), {"bf16_8192_nt", "bf16_8192_nn", "bf16_12288_nt", "bf16_16384_nt",
                         "bf16_16384x8192x8192_nt", "bf16_4096_nt", "fp16_8192_nt", "w12.dx", "w3.fwd",
                         "w12.fwd", "w3.dx", "copy_1024mib", "copy_512mib"})
        self.assertEqual(cases["w12.dx"].mnk, (149760, 640, 5120))
        self.assertEqual(cases["w3.fwd"].layout, "NN")
        self.assertEqual(cases["copy_512mib"].nbytes, 512 * 2**20)
        controls = {c.name for c in roof.isolated_cases(0)} - {c.name for c in roof.isolated_cases(1)}
        self.assertTrue({"bf16_8192_tn", "bf16_8192_tt", "fp32_8192_nt"} <= controls)

    def test_gemm_operands_and_full_copy_check(self):
        for layout in ("NN", "NT", "TN", "TT"):
            with self.subTest(layout=layout):
                case = roof.Case("sample", "fp32", layout, (13, 15, 17))
                run, check, strides = roof.operation(case, torch.device("cpu"))
                run()
                self.assertLess(check()["rel_l2"], 1e-6)
                self.assertEqual(strides["a_stride"][1] == 1, layout[0] == "N")
                self.assertEqual(strides["b_stride"][1] == 1, layout[1] == "N")
        run, check, byte_counts = roof.operation(roof.Case("copy", "bf16", "copy", nbytes=256), "cpu")
        run()
        self.assertEqual(check()["equal_bytes"], 256)
        self.assertEqual(byte_counts, dict(read_bytes=256, write_bytes=256))

    def test_ppu_dmon_and_nvidia_csv(self):
        ppu = """# gpu  pwr gtemp mtemp sm mem mclk pclk
# Idx  W   C     C     %  %   MHz  MHz
  1    414  63    49    100 2  1593 1725
  0    460  64    51    99  4  1600 1850
"""
        nvidia = "0, 1850 MHz, 460.0 W, 64 C\n1, 1725, 414.0, 63\n"
        self.assertEqual(_telemetry.parse_ppu_dmon(ppu), _telemetry.parse_nvidia_smi(nvidia))
        rows = _telemetry.parse_ppu_dmon("# Idx SClk(MHz) Temp(C) Power(W)\n0 1190 76 509.4")
        self.assertEqual(rows[0], dict(sm_clock_mhz=1190, temperature_c=76, power_w=509.4))
        missing = _telemetry.parse_nvidia_smi("0, 1800, [N/A], 45")
        self.assertFalse(_telemetry._complete(missing, [0]))

    def test_window_intersection_and_sampler_boundaries(self):
        windows = roof.intersect_windows([{"windows_ns": [(1, 100), (140, 192)]},
                                          {"windows_ns": [(10, 110), (150, 200)]}])
        self.assertEqual(windows, [(10, 100), (150, 192)])
        def sample(start, end, power):
            return start, end, {0: dict(power_w=power, sm_clock_mhz=1600, temperature_c=65)}
        samples = [sample(8, 12, 1), sample(12, 15, 300), sample(98, 105, 2),
                   sample(110, 125, 3), sample(150, 192, 500)]
        result = _telemetry.window_stats(samples, windows, [0])
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["per_card"]["0"]["power_w"], dict(min=300, mean=400, max=500))
        self.assertIsNone(_telemetry.window_stats([], windows, [0])["per_card"]["0"]["power_w"])
        with self.assertRaises(ValueError):
            roof.intersect_windows([{"windows_ns": []}, {"windows_ns": [(0, 1)]}])

    def test_physical_card_selection(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "4,0,7"}):
            self.assertEqual(_common.visible_cards(2), [4, 0])
            self.assertEqual(roof.select_cards(1), [0])
            self.assertEqual(roof.select_cards(2), [4, 0])
            with self.assertRaises(ValueError):
                _common.bind_card(1)
            with self.assertRaises(ValueError):
                _common.visible_cards(4)
        with (patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-aaa,GPU-bbb"}),
              patch.object(_common, "smi_executable", return_value="smi"),
              patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(
                  [], 0, stdout="3, GPU-bbb123\n6, GPU-aaa123\n"))):
            self.assertEqual(_common.visible_cards(), [6, 3])


class ProfileAndKernelTiming(unittest.TestCase):
    def test_kernel_names_external_ids_and_overlap(self):
        names = {"void flash::flash_fwd_kernel<cutlass::gemm>": "flash_attention",
                 "fmha_bwd": "flash_attention", "_add_rms_bwd_kernel": "norm_rope",
                 "_rope_bsh3d_inplace_kernel": "norm_rope", "void gate<true>(uint4*)": "swiglu",
                 "_gate": "swiglu", "transformer_engine::swiglu_kernel": "swiglu",
                 "sm90_xmma_gemm": "gemm", "_reverse": "gemm", "vectorized_copy": "other"}
        for name, family in names.items():
            self.assertEqual(core.kernel_family(name), family)
        self.assertEqual(core.kernel_family("unlabelled", "aten::bmm"), "gemm")
        def kernel(name, start, us, stream):
            return dict(name=name, ts=start, dur=us, ph="X", cat="kernel", args={"stream": stream, "External id": 9})
        events = [dict(name="aten::mm", cat="cpu_op", ph="X", ts=0, dur=50000, args={"External id": 9}),
                  kernel("opaque", 0, 2000, 1), kernel("gate<false>", 500, 1000, 2),
                  kernel("_rope", 4000, 300, 1), dict(name="memcpy", cat="gpu_memcpy", ph="X", ts=3000, dur=800)]
        result = core.summarize_trace(events)
        self.assertEqual(set(result["family_gpu_ms"]), set(core.FAMILIES))
        self.assertEqual(result["summed_kernel_ms"], 3.3)
        self.assertEqual(result["profiled_kernel_union_ms"], 2.3)
        self.assertEqual(result["profiled_gemm_swiglu_overlap_ms"], 1)
        self.assertEqual(result["profiled_concurrent_kernel_ms"], 1)
        events.append(kernel("_gate", 750, 500, 3))
        concurrent = core.summarize_trace(events)
        self.assertEqual(concurrent["profiled_concurrent_kernel_ms"], 1)
        self.assertEqual(concurrent["profiled_kernel_overlap_savings_ms"], 1.5)
        with self.assertRaises(RuntimeError):
            core.summarize_trace(events[:1])

    def test_profile_commands_and_clean_process_environments(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for backend in ("fa2", "fa3"):
                (root / backend).mkdir()
            args = runner.parse_args(["--output", "summary.json", "--fa-wheel-dir", str(root)])
            self.assertEqual((args.steps, args.accum, args.timing_warmup, args.resident_batches), (16, 16, 4, 16))
            for name, profile in PROFILES.items():
                cmd = runner.train_command(args, profile, root / "receipt")
                self.assertEqual("--fa-wheel-dir" in cmd, name in ("round2", "round3"))
                self.assertTrue({"--skip-checkpoint", "--skip-validation", str(ROOT / "data/dummy.npz")} <= set(cmd))
                self.assertNotIn("torch.distributed.run", cmd)
            args.nproc = 8
            cmd = runner.train_command(args, get_profile("round0"), root / "receipt")
            self.assertEqual(cmd[1:5], ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8"])
            clean = _common.clean_environment(root, dict(SC_FA_WHEEL_DIR=str(root), PYTHONPATH=f"{root}/fa2:/lib",
                                                         LD_PRELOAD=f"{root}/fa3/ext.so /lib/keep.so",
                                                         LD_LIBRARY_PATH=str(root / "fa2")))
            self.assertEqual(clean["PYTHONPATH"], "/lib")
            self.assertEqual(clean["LD_PRELOAD"], "/lib/keep.so")
            self.assertNotIn("LD_LIBRARY_PATH", clean)
            self.assertNotIn("SC_FA_WHEEL_DIR", clean)
            with patch.dict(os.environ, dict(WORLD_SIZE="8", RANK="2", LOCAL_RANK="2", CUDA_VISIBLE_DEVICES="2,4")):
                env = runner.training_environment(root)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,4")
            self.assertTrue({"WORLD_SIZE", "RANK", "LOCAL_RANK"}.isdisjoint(env))

    def test_steady_window_and_subprocess_aggregation(self):
        records = [dict(step=i, step_seconds=.01) for i in range(1, 4)]
        stats = dict(steady_steps=2, mean_step_s=1., steady_window_ns=[2_000_000_000, 4_000_000_000])
        self.assertEqual(runner.steady_window(records, stats, 3, 1), tuple(stats["steady_window_ns"]))
        with self.assertRaises(ValueError):
            runner.steady_window(records[1:], stats, 3, 1)
        with self.assertRaises(ValueError):
            runner.steady_window(records, {**stats, "mean_step_s": .01}, 3, 1)
        child = """import json, sys
from pathlib import Path
for step in range(1, 4):
    print(json.dumps(dict(stage='train', step=step, step_seconds=.01)), flush=True)
receipt = dict(active_profile=sys.argv[1], steady_steps=2, total_steps=3, fallback_count=0,
               steady_window_ns=[10000000, 30000000], parameter_count=123543040,
               hardware=dict(world_size=1), mean_step_s=.01, cells_per_sec=100, effective_tflops_per_card=2)
Path(sys.argv[2]).write_text(json.dumps(receipt))
"""
        with TemporaryDirectory() as directory:
            output = Path(directory) / "summary.json"
            def cmd(args, profile, path):
                return [sys.executable, "-c", child, profile.name, str(path)]
            with patch.object(runner, "train_command", side_effect=cmd), redirect_stdout(io.StringIO()):
                runner.main(["--output", str(output), "--profiles", "round0", "round1", "--smoke"])
            data = json.loads(output.read_text())
            self.assertEqual((data["status"], data["steps"], data["timing_warmup"]), ("complete", 3, 1))
            self.assertEqual(list(data["profiles"]), ["round0", "round1"])
            self.assertEqual(list(output.parent.iterdir()), [output])


class OperatorBrackets(unittest.TestCase):
    def test_accounting_keeps_shared_reference_out(self):
        ops.validate_operator_profiles()
        rounds = [dict(A1=3, B=2, A2=5), dict(A1=5, B=4, A2=7), dict(A1=4, B=3, A2=6)]
        rows = []
        for group, names in ops.GROUPS.items():
            for name in names:
                calls = ops.AXES[name.split(".")[1]][2] if group == "ppu_flash_attn" else 13
                rows.append(ops.item(name, group, calls, rounds, {"passed": True}))
        shared = [ops.item("rms_bwd", "shared_reference_ops", 26, rounds, {"passed": True})]
        groups, total = ops.subtotals(rows, shared)
        self.assertEqual(groups["ppu_flash_attn"]["saved_ms_per_step"], (7+6)*2*16*2)
        self.assertEqual(total, (14*13+7*2+6*2)*16*2)
        self.assertEqual(shared[0]["calls_per_step"], 416)
        with self.assertRaises(ValueError):
            ops.subtotals(rows[:-1] + rows[:1], shared)
        rows[0]["fallback_count"] = 1
        with self.assertRaises(ValueError):
            ops.subtotals(rows, shared)

    def test_accuracy_includes_packed_components_and_finite_checks(self):
        ref = torch.randn(4, 3, 8).bfloat16()
        same = _common.compare(ref.unbind(1), ref.clone().unbind(1), ("q", "k", "v"), .01)
        self.assertTrue(same["passed"])
        got = ref.clone()
        got[-1, 2, -1] = float("nan")
        with self.assertRaises(ArithmeticError):
            _common.compare(ref.unbind(1), got.unbind(1), ("q", "k", "v"), .01)

    def test_attention_file_inputs_strides_and_gradients(self):
        class Dispatcher:
            routes = get_profile("round3").attention

            def forward(self, backend, q, k, v, scale):
                return q + k + v, q.float().mean(-1).transpose(1, 2)

            def backward(self, backend, dout, qkv, out, lse, scale, deterministic):
                return qkv + dout.unsqueeze(3)

        with (TemporaryDirectory() as directory, patch.dict(ops.AXES, {"L585": (2, 3, 7)}),
              patch.object(torch.cuda, "synchronize")):
            first = _attention.Axis(Dispatcher(), "L585", Path(directory), "cpu", True)
            for _ in range(2):
                replica = _attention.Axis(Dispatcher(), "L585", Path(directory), "cpu", False)
                self.assertEqual(replica.receipt["input_sha256"], first.receipt["input_sha256"])
                self.assertTrue(torch.equal(replica.qkv, first.qkv))
                self.assertTrue(torch.equal(replica.dout, first.dout))
                self.assertEqual(replica.q.stride(), (5760, 1920, 192, 1))
                self.assertEqual(set(replica.receipt["check"]["bwd"]["components"]), {"dq", "dk", "dv"})
            (Path(directory) / "dout").write_bytes(b"short")
            with self.assertRaises(RuntimeError):
                _attention.Axis(Dispatcher(), "L585", Path(directory), "cpu", False)

    def test_binary_identity_uses_content(self):
        system = {"fa3": [dict(name="old.so", sha256="aaa")]}
        upgraded = {"fa3": [dict(name="old.so", sha256="bbb")], "fa2": [dict(name="two.so", sha256="ccc")]}
        legs = dict(A1=system, A2=system, B=upgraded)
        _attention.verify_binaries(legs)
        upgraded["fa2"] = [dict(name="renamed.so", sha256="aaa")]
        with self.assertRaises(RuntimeError):
            _attention.verify_binaries(legs)

    def test_native_library_attribution(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            backend = root / "fa3"
            backend.mkdir()
            binary = backend / "flash_attn_3_cuda.so"
            binary.write_bytes(b"sample library")
            interface = SimpleNamespace(__file__=str(backend / "flash_attn_interface.py"))
            extension = SimpleNamespace(__file__=str(binary))
            dispatch = SimpleNamespace(versions={"fa3": "sample"}, fa3=interface)
            mapping = f"10-20 r-xp 00 01:01 1 {binary}\n"
            with (patch.dict(sys.modules, {"flash_attn_3_cuda": extension}),
                  patch.object(_attention.metadata, "distributions", return_value=[]),
                  patch.object(Path, "read_text", return_value=mapping)):
                libs = _attention.loaded_binaries(dispatch, root, True)
                self.assertEqual(libs["fa3"][0]["sha256"], hashlib.sha256(binary.read_bytes()).hexdigest())
                interface.__file__ = str(root / "different.py")
                with self.assertRaises(RuntimeError):
                    _attention.loaded_binaries(dispatch, root, True)

    def test_every_attention_round_brackets_the_same_phase(self):
        history, releases = [], []
        device = dict(name="sample")
        class Worker:
            def __init__(self, leg, gpu, wheel_dir, protocol):
                self.leg = leg

            def close(self):
                releases.append(self.leg)

            def read(self):
                return dict(device=device, versions={}, pid=ops.LEGS.index(self.leg)+1)

            def call(self, action, **msg):
                if action == "prepare":
                    self.axis = msg["axis"]
                    new = self.leg == "B"
                    route = get_profile("round3" if new else "round0").attention.for_axis(self.axis[0])
                    libs = {"fa3": [{"sha256": "new" if new else "old"}]}
                    if new:
                        libs["fa2"] = [{"sha256": "two"}]
                    return dict(binaries=libs, q_stride=[1], qkv_shape=[1], input_sha256={"qkv": "q", "dout": "d"},
                                route=route, check={p: {"passed": True} for p in ("fwd", "bwd")})
                if action == "time":
                    history.append((self.axis, msg["phase"], self.leg))
                    return 1 if self.leg == "B" else 2
                return True

        with (patch.object(_attention, "Worker", Worker), TemporaryDirectory() as directory,
              patch.dict(ops.AXES, {"L585": (2, 3, 7), "N128": (3, 2, 6)})):
            rows, combined, receipts = _attention.measure_attention(
                0, device, Path(directory), directory, _common.BracketProtocol(1, 2, 3))
        self.assertEqual(history, [(axis, phase, leg) for axis in ("L585", "N128") for phase in ("fwd", "bwd")
                                   for _ in range(2) for leg in ("A1", "B", "A2")])
        self.assertEqual([r["calls_per_step"] for r in rows], [112, 112, 96, 96])
        self.assertEqual(combined["L585"]["saved_ms_per_step"], 224)
        self.assertFalse(combined["N128"]["included_in_total"])
        self.assertEqual(set(releases), set(receipts))


if __name__ == "__main__":
    unittest.main()
