"""Build the native BF16 gate and Philox operators for the selected accelerator."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
KINDS = ("gate", "noise")


def detect_arch():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-compatible device or an explicit --arch is required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return "sm_89" if "ZW-M890L" in props.name else f"sm_{props.major}{props.minor}"


def ensure_built(kind, arch=None, nvcc=None):
    if kind not in KINDS:
        raise ValueError(f"Unknown native operator {kind!r}")
    arch = arch or detect_arch()
    if not re.fullmatch(r"sm_[0-9]{2,3}[a-z]?", arch):
        raise ValueError(f"Invalid CUDA architecture {arch!r}")
    compiler = nvcc
    if compiler is None:
        compiler = (Path(os.environ["CUDA_HOME"]) / "bin/nvcc" if "CUDA_HOME" in os.environ
                    else shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    compiler = shutil.which(str(compiler))
    if not compiler:
        raise RuntimeError("Cannot find nvcc. Set CUDA_HOME or pass --nvcc")
    flags = ["-O3", "-std=c++17", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC"]
    source = ROOT / "csrc" / (kind + ".cu")
    target = ROOT / "build" / arch / (kind + ".so")
    target.parent.mkdir(parents=True, exist_ok=True)
    stamp = target.with_suffix(".sha256")
    compiler_id = (compiler, os.stat(compiler).st_mtime_ns, flags)
    digest = hashlib.sha256(source.read_bytes() + repr(compiler_id).encode()).hexdigest()
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file() and stamp.is_file() and stamp.read_text() == digest:
            return target
        with tempfile.TemporaryDirectory(dir=target.parent) as directory:
            staged = Path(directory) / target.name
            subprocess.run([compiler, *flags, str(source), "-o", str(staged)], check=True)
            staged_stamp = staged.with_suffix(".sha256")
            staged_stamp.write_text(digest)
            os.replace(staged, target)
            os.replace(staged_stamp, stamp)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", nargs="?", choices=(*KINDS, "all"), default="all")
    parser.add_argument("--arch", help="CUDA architecture, e.g. sm_89")
    parser.add_argument("--nvcc", help="Path to the CUDA compiler")
    args = parser.parse_args()
    for kind in KINDS if args.kind == "all" else (args.kind,):
        print(ensure_built(kind, args.arch, args.nvcc))


if __name__ == "__main__":
    main()
