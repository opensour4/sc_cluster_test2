"""Declarative execution plans for the grouped count transformer."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from types import MappingProxyType


@dataclass(frozen=True)
class AttentionRoutes:
    L_fwd: str = "sdpa"
    L_bwd: str = "sdpa"
    N_fwd: str = "sdpa"
    N_bwd: str = "sdpa"

    def for_axis(self, axis):
        if axis not in ("L", "N"):
            raise ValueError(f"Invalid attention axis {axis!r}")
        return getattr(self, axis + "_fwd"), getattr(self, axis + "_bwd")


@dataclass(frozen=True)
class SplitK:
    w12: int = 1
    w3: int = 1
    qkv: int = 1
    proj: int = 1


@dataclass(frozen=True)
class GatePipeline:
    fwd_tile: int
    fwd_threads: int
    bwd_tile: int
    bwd_threads: int


@dataclass(frozen=True)
class OptimizationProfile:
    name: str
    fused_transformer: bool = False
    attention: AttentionRoutes = AttentionRoutes()
    fa3_provider: str = "vendor"
    swiglu: str = "torch"
    rms_bwd_programs: int = 0
    rms_bwd_warps: int = 0
    rope_warps: int = 0
    dw_backend: str = "torch"
    dw_splits: SplitK = SplitK()
    transpose_cache: bool = False
    row_bmm_groups: int = 1
    row_bmm_ops: tuple[str, ...] = ()
    fused_dw_epilogue: bool = False
    gate_pipeline: GatePipeline | None = None
    noise_backend: str = "scipy"
    patch_lookup: bool = False
    masked_ce: bool = False
    batched_ema: bool = False
    consolidated_clip: bool = False
    fused_adamw: bool = False


_portable = OptimizationProfile("portable")
_baseline = replace(_portable, name="round0", fused_transformer=True,
                    attention=AttentionRoutes("fa3", "fa3", "fa3", "fa3"),
                    swiglu="te", rms_bwd_programs=1024, rms_bwd_warps=4, rope_warps=4,
                    noise_backend="torch", fused_adamw=True)
_split = replace(_baseline, name="round1", swiglu="table", dw_splits=SplitK(5, 10, 10),
                 transpose_cache=True, row_bmm_groups=65, row_bmm_ops=("w3.fwd", "proj.fwd", "proj.dx"),
                 rms_bwd_programs=4096, rms_bwd_warps=1)
_overlap = replace(_split, name="round2", swiglu="native", noise_backend="cuda",
                   attention=AttentionRoutes("fa3", "fa2", "fa2", "fa2"),
                   gate_pipeline=GatePipeline(16384, 64, 49920, 128),
                   fused_dw_epilogue=True, patch_lookup=True, masked_ce=True)
_tuned = replace(_overlap, name="round3", dw_splits=replace(_split.dw_splits, proj=16),
                 gate_pipeline=GatePipeline(11520, 64, 37440, 128),
                 rope_warps=1, batched_ema=True, consolidated_clip=True)
_cuda = replace(_baseline, name="cuda_ref", attention=AttentionRoutes("fa3", "fa3", "fa2", "fa3"),
                fa3_provider="xformers", dw_backend="cublaslt", rms_bwd_programs=4096, rms_bwd_warps=4, rope_warps=1,
                noise_backend="cuda", patch_lookup=True, masked_ce=True, batched_ema=True, consolidated_clip=True)
PROFILES = MappingProxyType({p.name: p for p in (
    _portable, _baseline, _split, replace(_split, name="round1_sigmoid", swiglu="sigmoid"),
    _overlap, _tuned, _cuda)})


def get_profile(name):
    if isinstance(name, OptimizationProfile):
        return name
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"Unknown profile {name!r}. Choose from {', '.join(PROFILES)}") from None


def describe_profiles():
    return {name: asdict(profile) for name, profile in PROFILES.items()}
