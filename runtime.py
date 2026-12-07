"""Shared CLI, device selection and artifact I/O."""
from __future__ import annotations

import hashlib
import importlib
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def add_device_args(parser):
    parser.add_argument("--device", required=True, help="Registered PyTorch device, e.g. cpu or cuda")
    parser.add_argument("--plugin", help="Vendor module to import before selecting the device")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")


def resolve_device(name, plugin=None, local_rank=None):
    if plugin:
        importlib.import_module(plugin)
    requested = torch.device(name)
    if local_rank is not None and requested.type != "cpu":
        if requested.index is not None:
            raise ValueError("Use a device type without an index with torchrun")
        requested = torch.device(requested.type, local_rank)
    if requested.type == "meta":
        raise ValueError("The test requires physical tensor storage")
    if requested.type != "cpu":
        backend = getattr(torch, requested.type, None)
        if requested.index is not None and hasattr(backend, "set_device"):
            backend.set_device(requested.index)
    probe = torch.ones(1, device=requested)
    if probe.device.type != requested.type or (requested.index is not None and probe.device != requested):
        raise RuntimeError(f"Requested {requested}, tensor was allocated on {probe.device}")
    return probe.device


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as temp:
        try:
            yield temp
            temp.flush()
            temp.close()
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def add_profile_args(parser):
    from ppu_core.profiles import PROFILES, describe_profiles
    descriptions = describe_profiles()
    choices = ", ".join(f"{key} ({item['swiglu']})" for key, item in descriptions.items())
    parser.add_argument("--opt-profile", choices=tuple(PROFILES), default="portable",
                        help=f"Optimization profile and SwiGLU implementation: {choices}")
    parser.add_argument("--fa-wheel-dir", type=Path,
                        help="Directory with fa3/ and fa2/ packages or wheels (also SC_FA_WHEEL_DIR)")


def hardware_info(device, world):
    backend = getattr(torch, device.type, None)
    name = backend.get_device_name(device) if hasattr(backend, "get_device_name") else device.type
    info = dict(name=name, device=str(device), world_size=world)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(capability=[props.major, props.minor], multiprocessors=props.multi_processor_count,
                    memory_gib=props.total_memory / 2**30)
    return info


def library_versions(attention=None):
    from importlib import metadata
    import platform
    result = {"python": platform.python_version(), "torch": str(torch.__version__),
              "cuda": torch.version.cuda}
    for package in ("numpy", "scipy", "triton", "transformer-engine", "flash-attn-3", "flash-attn", "xformers"):
        try:
            result[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            result[package] = None
    if attention is not None:
        result["attention"] = dict(attention)
    return result


def synchronize(device):
    backend = getattr(torch, device.type, None)
    if device.type != "cpu" and hasattr(backend, "synchronize"):
        backend.synchronize(device)


def timing_summary(seconds, global_cells, world, cfg=None, *, window_seconds):
    import numpy as np
    from model_config import dense_model_flops_per_update
    if not seconds:
        return dict(steady_steps=0, mean_step_s=None, median_step_s=None, p90_step_s=None,
                    cells_per_sec=None, effective_tflops_per_card=None, whole_system_tflops=None)
    if not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("Expected a positive synchronized measurement window")
    mean = window_seconds / len(seconds)
    throughput = dense_model_flops_per_update(global_cells, cfg) / mean / 1e12
    return dict(steady_steps=len(seconds), mean_step_s=mean, median_step_s=float(np.median(seconds)),
                p90_step_s=float(np.percentile(seconds, 90)), cells_per_sec=global_cells / mean,
                effective_tflops_per_card=throughput / world, whole_system_tflops=throughput)
