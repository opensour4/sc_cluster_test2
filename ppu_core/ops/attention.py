"""Noncausal attention with an explicit forward and backward provider per axis."""
import fcntl
from functools import partial
import hashlib
import importlib
from importlib import metadata
from importlib.machinery import PathFinder
import inspect
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import torch
from torch.nn import functional as F

WHEEL_CACHE = Path(tempfile.gettempdir()) / f"sc-attention-wheels-{os.getuid()}"


def _wheel_path(folder):
    wheels = sorted(folder.glob("*.whl"))
    if not wheels:
        return folder
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one accelerator wheel in {folder}")
    wheel = wheels[0]
    # Python can import native extensions only from an unpacked wheel.
    with wheel.open("rb") as stream:
        key = hashlib.file_digest(stream, "sha256").hexdigest()
    cache = WHEEL_CACHE.resolve()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = cache / key
    with (cache / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.is_dir():
            with tempfile.TemporaryDirectory(dir=cache) as tmp, zipfile.ZipFile(wheel) as archive:
                staged = Path(tmp) / "wheel"
                archive.extractall(staged)
                for lib in ("purelib", "platlib"):
                    for directory in staged.glob("*.data/" + lib):
                        shutil.copytree(directory, staged, dirs_exist_ok=True)
                staged.rename(target)
    return target


def _load(name, directory=None):
    module = importlib.import_module(name)
    if directory is not None:
        origin = getattr(module, "__file__", None)
        locations = [origin] if origin else getattr(module, "__path__", ())
        if not any(Path(p).resolve().is_relative_to(directory.resolve()) for p in locations):
            raise RuntimeError(f"{name} was loaded outside the selected wheel directory {directory}")
    return module


def _version(distribution, module, directory=None):
    if directory is not None:
        for package in metadata.distributions(path=[str(directory)]):
            if package.metadata["Name"].lower().replace("_", "-") == distribution:
                return package.version
        parent = sys.modules.get(module.__name__.split(".")[0])
        return getattr(module, "__version__", getattr(parent, "__version__", "unreported"))
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return getattr(module, "__version__", "unreported")


class AttentionDispatcher:
    def __init__(self, profile, wheel_dir=None):
        self.routes = profile.attention
        self.provider = profile.fa3_provider
        requested = {b for axis in ("L", "N") for b in self.routes.for_axis(axis)}
        self.versions = {}
        paths = {}
        root = wheel_dir or os.environ.get("SC_FA_WHEEL_DIR")
        if root:
            for backend in sorted(requested & {"fa2", "fa3"}):
                if backend == "fa3" and self.provider == "xformers":
                    continue
                folder = Path(root).resolve() / backend
                if not folder.is_dir():
                    raise RuntimeError(f"Missing requested {backend} wheel directory {folder}")
                path = paths[backend] = _wheel_path(folder)
                if str(path) not in sys.path:
                    sys.path.insert(0, str(path))
            importlib.invalidate_caches()
        for backend in sorted(requested):
            try:
                if backend == "sdpa":
                    self.versions[backend] = str(torch.__version__)
                elif backend == "fa2":
                    self.fa2 = _load("flash_attn.flash_attn_interface", paths.get(backend))
                    if not all(hasattr(self.fa2, fn) for fn in ("_flash_attn_forward", "_flash_attn_backward")):
                        raise AttributeError("missing FA2 training entry points")
                    self.versions[backend] = _version("flash-attn", self.fa2, paths.get(backend))
                elif backend == "fa3" and self.provider == "xformers":
                    self.fa3 = _load("xformers.ops.fmha.flash3")
                    if self.fa3._C_flashattention3 is None:
                        raise RuntimeError("xFormers was built without Hopper FlashAttention")
                    self.versions["fa3"] = self.fa3.FLASH_VERSION
                    self.versions["xformers"] = _version("xformers", self.fa3)
                elif backend == "fa3":
                    self.fa3 = self._vendor_fa3(paths.get(backend))
                    self.versions[backend] = _version("flash-attn-3", self.fa3, paths.get(backend))
                    self._fa3_forward = _vendor_forward(self.fa3)
                    params = _parameters(self.fa3._flash_attn_backward) or {}
                    self._fa3_window = ((-1, -1),) if "window_size" in params else (-1, -1)
                else:
                    raise ValueError(f"Unknown attention backend {backend!r}")
            except (ImportError, OSError, AttributeError, RuntimeError) as exc:
                raise RuntimeError(f"Profile {profile.name} requires {backend} ({self.provider} FA3): {exc}") from exc

    @staticmethod
    def _vendor_fa3(directory):
        # SDK wheels ship either a top-level interface or a package.
        for name in ("flash_attn_interface", "flash_attn_3.flash_attn_interface", "flash_attn_3"):
            if directory and PathFinder.find_spec(name.split(".")[0], [str(directory)]) is None:
                continue
            try:
                module = _load(name, directory)
            except ModuleNotFoundError as exc:
                if exc.name not in (name, name.split(".")[0]):
                    raise
                continue
            if hasattr(module, "flash_attn_func") and hasattr(module, "_flash_attn_backward"):
                return module
        raise ImportError("missing flash-attn-3 training interface")

    def forward(self, backend, q, k, v, scale):
        if backend not in ("fa2", "fa3"):
            raise ValueError(f"Invalid FlashAttention forward route {backend!r}")
        if backend == "fa2":
            result = self.fa2._flash_attn_forward(q, k, v, 0., scale, False, -1, -1, 0., None, False)
        elif self.provider == "xformers":
            length = q.size(1)
            result = torch.ops.xformers_flash3.flash_fwd(q, k, v, None, None, None, None,
                                                       length, length, 0., scale, False)
        else:
            result = self._fa3_forward(q, k, v, softmax_scale=scale)
        if not isinstance(result, (tuple, list)) or len(result) < 2:
            raise RuntimeError(f"{backend} must return the attention output and log-sum-exp")
        out, lse = result[:2]
        if out.shape != q.shape or lse.shape != (q.size(0), q.size(2), q.size(1)):
            raise RuntimeError(f"{backend} returned incompatible output or log-sum-exp layout")
        return out, lse

    def backward(self, backend, dout, qkv, out, lse, scale, deterministic):
        if backend not in ("fa2", "fa3"):
            raise ValueError(f"Invalid FlashAttention backward route {backend!r}")
        q, k, v = qkv.unbind(3)
        packed = torch.empty_like(qkv)
        dq, dk, dv = packed.unbind(3)
        args = (dout.contiguous(), q, k, v, out, lse.contiguous())
        if backend == "fa2":
            self.fa2._flash_attn_backward(*args, dq, dk, dv, 0., scale, False, -1, -1,
                                          0., None, deterministic, None)
        elif self.provider == "xformers":
            self.fa3._C_flashattention3.bwd(*args, dq, dk, dv, None, None, None, None,
                                            q.size(1), q.size(1), scale, False, -1, -1,
                                            0., deterministic, 0)
        else:
            self.fa3._flash_attn_backward(*args, None, None, None, None, None, None,
                                          dq, dk, dv, scale, False, *self._fa3_window, 0., deterministic, 0)
        return packed

    def __call__(self, qkv, axis):
        fwd, bwd = self.routes.for_axis(axis)
        if (fwd, bwd) == ("sdpa", "sdpa"):
            q, k, v = (x.transpose(1, 2) for x in qkv.unbind(3))
            return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        if "sdpa" in (fwd, bwd):
            raise ValueError("SDPA requires its own autograd backward")
        return _FlashAttention.apply(qkv, self, fwd, bwd)


def _parameters(fn):
    try:
        return inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return None


def _vendor_forward(module):
    public = module.flash_attn_func
    params = _parameters(public)
    if params is None or "return_attn_probs" in params or any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return partial(public, return_attn_probs=True)
    if "return_softmax_lse" in params:
        return partial(public, return_softmax_lse=True)
    # Interfaces exposing only the output at the public entry point provide
    # the training LSE through the dense low-level call on the same backend.
    return partial(module._flash_attn_forward, k_new=None, v_new=None, qv=None, out=None,
                   cu_seqlens_q=None, cu_seqlens_k=None, cu_seqlens_k_new=None,
                   seqused_q=None, seqused_k=None, max_seqlen_q=None, max_seqlen_k=None,
                   page_table=None, kv_batch_idx=None, leftpad_k=None, rotary_cos=None,
                   rotary_sin=None, seqlens_rotary=None, q_descale=None, k_descale=None,
                   v_descale=None, causal=False)


class _FlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, dispatcher, fwd, bwd):
        ctx.dispatcher, ctx.bwd = dispatcher, bwd
        ctx.scale = qkv.size(-1) ** -0.5
        ctx.deterministic = torch.are_deterministic_algorithms_enabled()
        out, lse = dispatcher.forward(fwd, *qkv.unbind(3), ctx.scale)
        ctx.save_for_backward(qkv, out, lse)
        return out

    @staticmethod
    def backward(ctx, dout):
        grad = ctx.dispatcher.backward(ctx.bwd, dout, *ctx.saved_tensors,
                                       ctx.scale, ctx.deterministic)
        return grad, None, None, None
