"""Device selection, isolated library environments and CUDA-event measurement."""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SEED = 3407
ROWS, WIDTH, LENGTH, CELLS_PER_GROUP = 149760, 640, 585, 128
PPU_SMI = "/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi"


def write_json(path, data):
    from runtime import atomic_output
    with atomic_output(path) as stream:
        stream.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def smi_executable(ppu):
    if ppu:
        return shutil.which("ppu-smi") or (PPU_SMI if os.access(PPU_SMI, os.X_OK) else None)
    return shutil.which("nvidia-smi")


def visible_cards(count=None):
    """Return physical SMI indices in launcher order, respecting UUID masks."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        if count is None:
            raise ValueError("A card count is required when visibility is unrestricted")
        return list(range(count))
    selectors = [s.strip() for s in mask.split(",")]
    if not selectors or any(s in ("", "-1") for s in selectors):
        raise RuntimeError("CUDA_VISIBLE_DEVICES exposes no physical cards")
    mapping = {}
    if any(not s.isdecimal() for s in selectors):
        for exe in (smi_executable(True), smi_executable(False)):
            if exe:
                query = subprocess.run([exe, "--query-gpu=index,uuid", "--format=csv,noheader"],
                                       capture_output=True, text=True, timeout=10)
                if query.returncode == 0:
                    for line in query.stdout.splitlines():
                        index, uuid = line.strip().split(",", 1)
                        mapping[uuid.strip().lower()] = int(index)
                    break
    cards = []
    for token in selectors:
        if token.isdecimal():
            cards.append(int(token))
        else:
            matches = [i for uuid, i in mapping.items() if uuid.startswith(token.lower())]
            if len(matches) != 1:
                raise RuntimeError(f"Cannot resolve visible card {token!r} to a physical GPU")
            cards.extend(matches)
    if len(set(cards)) != len(cards) or (count is not None and len(cards) < count):
        raise ValueError("GPU count or repeated selector is incompatible with CUDA_VISIBLE_DEVICES")
    return cards[:count]


def bind_card(gpu, *, ppu_only=False):
    if gpu < 0:
        raise ValueError("Physical GPU index must be nonnegative")
    selector = str(gpu)
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        cards = visible_cards()
        if gpu not in cards:
            raise ValueError(f"Physical GPU {gpu} is outside CUDA_VISIBLE_DEVICES")
        selector = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[cards.index(gpu)].strip()
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=selector,
                      NVIDIA_TF32_OVERRIDE="0", TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0")
    import torch
    from runtime import hardware_info
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Physical GPU {gpu} must resolve to one visible CUDA device")
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("Could not disable TF32")
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    info = hardware_info(device, 1)
    if ppu_only and "ZW-M890L" not in info["name"]:
        raise RuntimeError(f"PPU operator benchmark requires ZW-M890L, found {info['name']}")
    info.update(physical_gpu=gpu, visible_selector=selector,
                uuid=str(getattr(torch.cuda.get_device_properties(device), "uuid", "")))
    return device, info


def vendor_wheels(profile):
    return profile.fa3_provider == "vendor" and any(
        "fa2" in profile.attention.for_axis(axis) for axis in ("L", "N"))


def wheel_roots(wheel_dir, env):
    cache = Path(tempfile.gettempdir()) / f"sc-attention-wheels-{os.getuid()}"
    return [Path(p).resolve() for p in (wheel_dir, env.get("SC_FA_WHEEL_DIR"), cache) if p]


def clean_environment(wheel_dir=None, env=None):
    env = dict(os.environ if env is None else env)
    roots = wheel_roots(wheel_dir, env)
    env.pop("SC_FA_WHEEL_DIR", None)
    for key in ("PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD"):
        if key in env:
            paths = env[key].replace(" ", os.pathsep) if key == "LD_PRELOAD" else env[key]
            keep = [p for p in paths.split(os.pathsep) if p and
                    not any(Path(p).resolve().is_relative_to(r) for r in roots)]
            if keep:
                env[key] = os.pathsep.join(keep)
            else:
                env.pop(key)
    env["PYTHONUNBUFFERED"] = "1"
    return env


@dataclass(frozen=True)
class BracketProtocol:
    warmup: int = 5
    rounds: int = 7
    inner: int = 8

    @classmethod
    def for_run(cls, smoke):
        return cls(1, 2, 3) if smoke else cls()


def event_ms(fn, warmup, inner):
    import torch
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start.record()
    for _ in range(inner):
        fn()
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end) / inner
    if not math.isfinite(ms) or ms <= 0:
        raise RuntimeError(f"Invalid CUDA event time {ms}")
    return ms


def compare(expected, actual, names, limit):
    """Check every element while bounding temporary FP32 workspace for packed views."""
    import torch
    components = {}
    for name, ref, got in zip(names, expected, actual, strict=True):
        if (ref.shape, ref.dtype, ref.device) != (got.shape, got.dtype, got.device) or not got.numel():
            raise ValueError(f"{name} output shape, dtype or device differs")
        chunk = max(1, (4 * 1024**2) // (got.numel() // got.size(0)))
        stats = []
        for a, b in zip(ref.split(chunk), got.split(chunk)):
            a = a.float()
            diff = b.float() - a
            stats.append(torch.stack((torch.linalg.vector_norm(diff), torch.linalg.vector_norm(a),
                                      diff.abs().amax())))
        stats = torch.stack(stats).tolist()
        if not all(math.isfinite(v) for row in stats for v in row):
            raise ArithmeticError(f"{name} contains nonfinite values")
        relative = math.sqrt(math.fsum(a*a for a, _, _ in stats) /
                             max(1e-30, math.fsum(b*b for _, b, _ in stats)))
        if relative >= limit:
            raise ArithmeticError(f"{name} relative L2 error {relative} exceeds {limit}")
        components[name] = dict(rel_l2=relative, max_abs=max(c for _, _, c in stats),
                                shape=list(got.shape), dtype=str(got.dtype), elements=got.numel())
    return dict(passed=True, rel_l2_limit=limit, components=components)
