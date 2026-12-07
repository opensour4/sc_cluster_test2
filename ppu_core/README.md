# ppu_core 模型与算子模块说明

本包承载 123.5M 双轴单细胞计数模型的完整前反向定义与各轮次纯 BF16 算子优化。每个输入包含一组（128 个）细胞的对照计数、带掩码的响应计数和匿名目标标识；18,533 个基因按固定置换切成 580 个 32 基因 patch，加上 5 个前缀 token 组成长度 585 的序列，依次通过 13 层交错的序列轴（L=585）与细胞轴（N=128）Transformer，最后在被掩码位置输出 48 档计数 logits。

## 目录组织

- **基础模型与训练组件**（统一 `123,543,040` 参数；`portable` 保留拆分的 `gate_proj`/`up_proj` 结构，融合配置采用原生合并 `w12` 共 83 个参数张量，并在 checkpoint / 校验边界自动互通）：
  - `model.py`：`CountModel` 统一入口，根据 `OptimizationProfile` 分发至 `portable` 路径或 `ops/fused_transformer.py`，提供 `clear_step_grads()`、`refresh_step_caches()`、`load_matching_weights()` 与 `fallback_count`。
  - `layers.py`：核心网络块定义（`Block` 支持 `packed=True` 原生合并 `w12` 与 `portable` 拆分路径；同时包含纯 PyTorch RMSNorm、split-half RoPE、SwiGLU、SDPA 供基线验收）。
  - `codec.py` / `identities.py` / `interfaces.py`：词表、前缀/基因排布布局与数据结构合同。
  - `diffusion.py`：支持三种加噪后端——`scipy`（原 CPU 路径）、`torch`（设备侧纯 PyTorch）、`cuda`（调用 `ops/native_noise.py` 单核 Philox 采样）。
  - `loss.py`：加权掩码交叉熵，可按配置切换 `ops/masked_ce.py` 精简路径。
  - `ema.py`：幂函数指数移动平均，支持 `torch._foreach_lerp_` 批量更新（`batched_ema=True`）。
- **声明式配置注册表**：
  - `profiles.py`：集中定义 `portable`、`round0`、`round1`、`round1_sigmoid`、`round2`、`round3` 与 `cuda_ref` 七套不可变配置，所有优化开关一目了然。
- **模块化加速算子包（`ops/`）**：
  - `fused_transformer.py`：配置驱动的 13 层纯 BF16 融合前反向核心，管理步级 BF16 权重缓存批量刷新（`torch._foreach_copy_`）与 DDP 桶视图安全的梯度清零，并提供 `run_13layer_blocks()` 供微基准直接计时。
  - `gemm_ppu.py` & `dw_epilogue.py`：直接向 FP32 主梯度存储原地累加的权重梯度路径（兼容 DDP `gradient_as_bucket_view=True`），集成线性层 `dW` 沿长维分段归约（`w12=5`、`w3=10`、`qkv=10`、`proj=16`）、融合求和/转置/累加写出、权重转置缓存与 65 组行分批矩阵乘（`w3.fwd`、`proj.fwd`、`proj.dx`）。
  - `swiglu.py` / `swiglu_table.py` / `native_gate.py` / `gate_pipeline.py`：统一封装 TE SwiGLU、32 KiB 查表（与 TE 逐比特一致）、Triton sigmoid、原生 8×BF16 CUDA 门控（`csrc/gate.cu`）以及 MLP 分块双流并行重叠。
  - `attention.py`：按轴（L / N）与前反向路由 `SDPA` / `FA2` / `FA3`，支持 `--fa-wheel-dir` / `SC_FA_WHEEL_DIR` 隔离加载新版厂商包，缺失后端时显式报错、绝不静默回退。
  - `rms_rope.py`：融合 Triton RMSNorm（前向 + 残差/重排/局部权重梯度单趟反向）与 split-half Triton RoPE。
  - `patch_lookup.py` & `masked_ce.py`：因式分解的 patch 查表嵌入与轻量掩码交叉熵，避免物化完整基因级临时嵌入张量。
  - `native_noise.py` & `build_ext.py` & `csrc/{gate.cu, noise.cu}`：原生 CUDA 扩展源码与进程安全的原子编译工具（PPU 自动选 `-arch=sm_89`，NVIDIA 自动按设备算力编译）。
