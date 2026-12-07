"""Isolate the three FlashAttention bindings in independently loaded interpreters."""
from contextlib import ExitStack
from functools import lru_cache
from importlib import metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from ._common import ROOT, SEED, BracketProtocol, bind_card, clean_environment, compare, event_ms, wheel_roots
from .bench_ppu_specific_ops import ACCUM, AXES, LEGS, item, rates


PREFIX = "@sc-attention "


@lru_cache(None)
def binary_digest(path):
    from runtime import file_sha256
    return file_sha256(path)


def loaded_binaries(dispatcher, wheel_dir, upgraded):
    from ppu_core.ops.attention import _wheel_path
    mapped = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[5].startswith("/") and ".so" in Path(parts[5]).name:
            mapped.add(Path(parts[5]).resolve())
    excluded = wheel_roots(wheel_dir, os.environ)
    libraries = {}
    for kind in dispatcher.versions:
        dist_name = {"fa2": "flash-attn", "fa3": "flash-attn-3"}[kind]
        module = getattr(dispatcher, kind)
        interface = Path(module.__file__).resolve()
        if upgraded:
            root = _wheel_path(wheel_dir / kind).resolve()
            dist = next((d for d in metadata.distributions(path=[str(root)])
                         if d.metadata["Name"].lower().replace("_", "-") == dist_name), None)
        else:
            try:
                dist = metadata.distribution(dist_name)
            except metadata.PackageNotFoundError:
                dist = None
            package = sys.modules[module.__name__.split(".")[0]]
            if dist is not None:
                root = Path(dist.locate_file("")).resolve()
            elif hasattr(package, "__path__"):
                root = Path(next(iter(package.__path__))).resolve().parent
            else:
                root = interface.parent
        if not interface.is_relative_to(root) or (not upgraded and any(interface.is_relative_to(p) for p in excluded)):
            raise RuntimeError(f"{kind} Python interface came from the wrong installation")
        files = (dist.files or ()) if dist else ()
        declared = {Path(dist.locate_file(f)).resolve() for f in files if ".so" in Path(f).name}
        prefixes = ("flash_attn_3", "flash_attn_3_cuda") if kind == "fa3" else ("flash_attn_2_cuda", "flash_attn_cuda", "flash_attn.")
        extensions = {Path(mod.__file__).resolve() for name, mod in tuple(sys.modules.items())
                      if name.startswith(prefixes) and getattr(mod, "__file__", None) and ".so" in Path(mod.__file__).name}
        owned = mapped & (declared | extensions)
        if not owned or any(not p.is_relative_to(root) for p in owned):
            raise RuntimeError(f"Could not attribute loaded {kind} native code to the selected distribution")
        libraries[kind] = [dict(name=p.name, sha256=binary_digest(p)) for p in sorted(owned)]
    for path in mapped:
        if path.name.startswith(("flash_attn_2_cuda", "flash_attn_3_cuda", "flash_attn_cuda")):
            if any(path.is_relative_to(r) for r in excluded) != upgraded:
                raise RuntimeError("Detected mixed system and upgraded native attention bindings")
    return libraries


def verify_binaries(legs):
    if set(legs["A1"]) != {"fa3"} or legs["A1"] != legs["A2"] or set(legs["B"]) != {"fa2", "fa3"}:
        raise RuntimeError("System brackets or upgraded FlashAttention providers disagree")
    old = {lib["sha256"] for lib in legs["A1"]["fa3"]}
    for kind, libs in legs["B"].items():
        new = {lib["sha256"] for lib in libs}
        if not old or not new or not old.isdisjoint(new):
            raise RuntimeError(f"System FA3 and upgraded {kind} must load distinct native binaries")


def mapped_tensor(path, shape, dtype, device, source=None):
    import torch
    count = math.prod(shape)
    if source is None and path.stat().st_size != count * torch.empty((), dtype=dtype).element_size():
        raise RuntimeError(f"Incorrect file size for shared {path.name}")
    cpu = torch.from_file(str(path), shared=source is not None, size=count, dtype=dtype).view(shape)
    if source is not None:
        cpu.copy_(source)
        return source
    return cpu.to(device)


class Axis:
    def __init__(self, dispatcher, axis, folder, device, reference):
        import torch
        from runtime import file_sha256
        batch, length, _ = AXES[axis]
        rng = torch.Generator(device=device).manual_seed(SEED)

        def operand(name, shape):
            source = torch.randn(shape, generator=rng, dtype=torch.bfloat16, device=device) if reference else None
            return mapped_tensor(folder / name, shape, torch.bfloat16, device, source)

        self.qkv = operand("qkv", (batch, length, 10, 3, 64))
        self.dout = operand("dout", (batch, length, 10, 64))
        self.q, self.k, self.v = self.qkv.unbind(3)
        if self.q.stride() != (length*1920, 1920, 192, 1):
            raise RuntimeError("QKV lost its packed training strides")
        self.dispatcher = dispatcher
        self.route = dispatcher.routes.for_axis(axis[0])
        self.out, self.lse = self.fwd()
        if self.out.dtype != self.dout.dtype or self.lse.dtype != torch.float32:
            raise RuntimeError("Unexpected FlashAttention output or LSE type")
        grad = self.bwd()
        check = {}
        actual = (self.out, self.lse, grad)
        expected = [mapped_tensor(folder / key, v.shape, v.dtype, device, v if reference else None)
                    for key, v in zip(("out", "lse", "dqkv"), actual)]
        if not reference:
            check["fwd"] = compare(expected[:2], actual[:2], ("out", "lse"), .01)
            check["bwd"] = compare(expected[2].unbind(3), grad.unbind(3), ("dq", "dk", "dv"), .01)
        torch.cuda.synchronize()
        self.receipt = dict(check=check, route=self.route, qkv_shape=list(self.qkv.shape), q_stride=list(self.q.stride()),
                            input_sha256={name: file_sha256(folder / name) for name in ("qkv", "dout")})

    def fwd(self):
        return self.dispatcher.forward(self.route[0], self.q, self.k, self.v, 64**-.5)

    def bwd(self):
        return self.dispatcher.backward(self.route[1], self.dout, self.qkv, self.out, self.lse, 64**-.5, False)


def _reply(data):
    print(PREFIX + json.dumps(data, allow_nan=False), flush=True)


def serve(leg, gpu, wheel_dir, protocol):
    excluded = wheel_roots(wheel_dir, os.environ)
    sys.path[:] = [p for p in sys.path if not any(Path(p).resolve().is_relative_to(r) for r in excluded)]
    device, info = bind_card(gpu, ppu_only=True)
    import torch
    from ppu_core.ops.attention import AttentionDispatcher
    from ppu_core.profiles import get_profile
    upgraded = leg == "B"
    dispatcher = AttentionDispatcher(get_profile("round3" if upgraded else "round0"), wheel_dir if upgraded else None)
    _reply(dict(device=info, versions=dispatcher.versions, pid=os.getpid()))
    axis = None
    with torch.no_grad():
        for line in sys.stdin:
            msg = json.loads(line)
            action = msg["action"]
            if action == "prepare":
                axis = Axis(dispatcher, msg["axis"], Path(msg["folder"]), device, leg == "A1")
                _reply(dict(**axis.receipt, binaries=loaded_binaries(dispatcher, wheel_dir, upgraded)))
            elif action == "time" and axis is not None and msg["phase"] in ("fwd", "bwd"):
                _reply(event_ms(getattr(axis, msg["phase"]), protocol.warmup, protocol.inner))
            elif action == "release":
                axis = None
                torch.cuda.empty_cache()
                _reply(True)
            elif action == "stop":
                _reply(True)
                return
            else:
                raise ValueError(f"Unexpected attention worker request {action}")


class Worker:
    def __init__(self, leg, gpu, wheel_dir, protocol):
        self.leg = leg
        cmd = [sys.executable, "-m", "benchmarks._attention", leg, str(gpu), str(wheel_dir),
               str(protocol.warmup), str(protocol.rounds), str(protocol.inner)]
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=clean_environment(wheel_dir), text=True,
                                     bufsize=1, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def read(self):
        for line in self.proc.stdout:
            if line.startswith(PREFIX):
                return json.loads(line[len(PREFIX):])
            print(line, end="", file=sys.stderr)
        raise RuntimeError(f"Attention worker {self.leg} closed its output (exit {self.proc.wait()})")

    def call(self, action, **fields):
        self.proc.stdin.write(json.dumps(dict(action=action, **fields)) + "\n")
        self.proc.stdin.flush()
        return self.read()

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        finally:
            self.proc.stdout.close()


def measure_attention(gpu, device, wheel_dir, scratch_dir, protocol):
    rows, combined, receipts, workers = [], {}, {}, {}
    wheel_dir = wheel_dir.resolve()
    with ExitStack() as stack:
        for leg in LEGS:
            w = workers[leg] = Worker(leg, gpu, wheel_dir, protocol)
            stack.callback(w.close)
            receipt = receipts[leg] = w.read()
            if receipt["device"] != device:
                raise RuntimeError(f"Attention worker {leg} selected a different GPU")
            receipt["axes"] = {}
        if len({p["pid"] for p in receipts.values()}) != len(LEGS):
            raise RuntimeError("Each attention leg requires its own process")
        for axis, (batch, length, calls) in AXES.items():
            with tempfile.TemporaryDirectory(dir=scratch_dir, prefix="sc-attention-") as folder:
                # Packed input and gradient, upstream and output BF16 tensors, and one FP32 LSE.
                required = batch * length * 10 * (2 * 3 * 64 * 2 + 2 * 64 * 2 + 4)
                if shutil.disk_usage(folder).free < required:
                    raise RuntimeError(f"Attention needs {required/2**30:.2f} GiB free under --scratch-dir")
                prepared = {leg: w.call("prepare", axis=axis, folder=folder) for leg, w in workers.items()}
                verify_binaries({leg: p["binaries"] for leg, p in prepared.items()})
                for leg, p in prepared.items():
                    expected = ("fa3", "fa3") if leg != "B" else (("fa3" if axis == "L585" else "fa2"), "fa2")
                    if tuple(p["route"]) != expected:
                        raise RuntimeError(f"Unexpected {axis} attention routing in {leg}")
                for field in ("q_stride", "qkv_shape", "input_sha256"):
                    if any(p[field] != prepared["A1"][field] for p in prepared.values()):
                        raise RuntimeError(f"Attention workers disagree on {field}")
                for leg, p in prepared.items():
                    receipts[leg]["axes"][axis] = {k: v for k, v in p.items() if k != "check"}
                phases = []
                for phase in ("fwd", "bwd"):
                    rounds = [{leg: workers[leg].call("time", phase=phase) for leg in LEGS}
                              for _ in range(protocol.rounds)]
                    row = item(f"attn.{axis}.{phase}", "ppu_flash_attn", calls, rounds, prepared["B"]["check"][phase])
                    row["accuracy_a2_vs_a1"] = prepared["A2"]["check"][phase]
                    phases.append(row)
                rows.extend(phases)
                totals = [math.fsum(r[key] for r in phases) for key in ("before_a1_ms", "after_ms", "before_a2_ms")]
                combined[axis] = dict(**rates(*totals, calls), calls_per_micro=calls, calls_per_step=calls*ACCUM,
                                      aggregation="sum_of_separately_timed_phases", included_in_total=False)
                for w in workers.values():
                    w.call("release")
        for w in workers.values():
            w.call("stop")
    return rows, combined, receipts


if __name__ == "__main__":
    leg, gpu, root, *timing = sys.argv[1:]
    serve(leg, int(gpu), Path(root), BracketProtocol(*map(int, timing)))
