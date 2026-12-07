# sc_cluster_test2

在目标加速卡（如 `ZW-M890L` PPU 或 `NVIDIA L20Z`）上完整复现 **123.5M 双轴单细胞计数模型** 的功能验收、多轮纯 BF16 性能优化与硬件算力摸底。全部测试直接使用随仓轻量合成数据（`data/dummy.npz`，**18,533 个基因、每组 128 个细胞、123,543,040 个可训练参数**），零外部私有数据依赖，按本说明配置好对应平台的依赖包并编译本仓原生 CUDA 扩展后即可离线逐项复现。

> **完整性能与优化报告**：[reports/report.html](reports/report.html)（离线交互图表版） · [reports/README.md](reports/README.md)（Markdown 摘要版）

---

## 仓库结构

```text
sc_cluster_test2/
├── train.py                  # 统一训练与测速入口（支持 --opt-profile 切换全部优化配置与单机/多机 torchrun）
├── verify.py                 # 固定输入数值校验（兼容 portable 验收、各融合配置逐层梯度与 16 微批主梯度累加对齐）
├── infer.py / evaluate.py    # 反向采样推理与指标评测（自动兼容 portable 与合并 W12 两种 checkpoint）
├── check_run.py / smoke.sh   # 端到端功能验收脚本（默认执行 portable 验收）
├── model_config.py           # 固定 123,543,040 参数模型规格与逐层精确 FLOPs 口径
├── fixture.py / data/        # 匿名整数基因轴轻量合成数据生成器与随仓 data/dummy.npz
├── ppu_core/                 # 模型核心、声明式优化配置（profiles.py）与模块化算子包（ops/）
│   └── ops/csrc/             # 原生 CUDA 核源码（gate.cu、noise.cu，由 build_ext.py 按目标架构编译）
├── benchmarks/               # 独立基准套件（多配置训练、18 项 PPU 专属算子、13 层剖析、8 卡硬件峰值）
├── reports/                  # 独立自洽的离线 HTML/Markdown 报告与实测 JSON 证据归档
└── tests/                    # CPU 单元测试（模型结构、DDP 原地主梯度累加、算子合同、基准脚本与脱敏扫描）
```

---

## 环境准备与依赖包清单

### 1. 实测软件栈版本

请先准备目标加速卡厂商配套的 PyTorch 镜像/环境，再运行 `python3 -m pip install -r requirements.txt` 安装固定版本的 `numpy` 与 `scipy`（纯 CPU 测试可使用 `requirements-cpu.txt`）。下表为本仓库在双平台上完整跑通的实测环境版本：

| 组件 / 依赖包 | ZW-M890L PPU 实测环境 | NVIDIA L20Z 对照环境 | 说明 |
|---|---|---|---|
| Python | `3.12.3` | `3.12.14` | 需要 Python `≥ 3.10`（实测均为 `3.12`） |
| PyTorch | `2.13.0` | `2.7.1+cu126` | 需使用对应加速卡配套版本 |
| CUDA / 编译器 | CUDA 兼容接口 `13.0`（PPU SDK `nvcc`，`-arch=sm_89`） | `CUDA 12.6`（`nvcc`，`-arch=sm_90`） | 编译 `csrc/gate.cu`、`csrc/noise.cu` 需 `nvcc` 在 `PATH` 或通过 `CUDA_HOME` 指定 |
| Triton | `3.7.0+v0.1.0.ppu2.2.0` | `3.3.1` | 所有融合配置均需 Triton（RMSNorm、RoPE、`dW` 写出、门控） |
| Transformer Engine | `2.18.0+v0.2.0.ppu2.2.0` | `2.5.0` | PPU 仅 `round0` 使用；`round1`–`round3` 不依赖 TE；L20Z `cuda_ref` 用于 SwiGLU 与 cuBLASLt `dW` |
| FlashAttention-3 | 系统 `2.8.2+v0.2.0.ppu2.2.0`；升级包 `3.0.0+v1.0.0.ppu2.2.1` | xFormers 内置 `2.8.0.post2-3-g3ba6f82` | PPU `round0/1` 用系统预装 FA3；`round2/3` 通过 `--fa-wheel-dir` 加载升级包 |
| FlashAttention-2 | 升级包 `2.8.2+v1.0.0.ppu2.2.1` | `2.7.4.post1` | PPU `round2/3` 用于长轴反向与短轴；L20Z 用于短轴前向 |
| xFormers | 不需要（镜像自带 `0.0.30` 未使用） | `0.0.31` | 仅 L20Z `cuda_ref` 使用其 Hopper FA3 接口 |
| NumPy / SciPy | `2.2.6` / `1.17.1` | `2.2.6` / `1.17.1` | 由 `requirements.txt` 固定安装 |
| 硬件遥测 CLI | `ppu-smi`（默认检查 `PATH` 与 `/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi`） | `nvidia-smi` | 开启 `--telemetry` 或运行 `bench_roofline.py` 时必需 |

### 2. 各配置（`--opt-profile`）的精确依赖矩阵

| `--opt-profile` | Triton | TE | FA3 | FA2 | `xformers` | 本仓原生扩展（`build_ext`） | `--fa-wheel-dir` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `portable` | — | — | — | — | — | — | 不需要 |
| `round0` | 必需 | 必需 | 系统 FA3 | — | — | — | 不需要 |
| `round1` / `round1_sigmoid` | 必需 | — | 系统 FA3 | — | — | — | 不需要 |
| `round2` / `round3` | 必需 | — | 升级 FA3 | 升级 FA2 | — | 必需（`gate.so` + `noise.so`） | `benchmarks/*.py` 需指定 |
| `cuda_ref` | 必需 | 必需 | xFormers FA3 | 系统 FA2 | 必需 | 必需（`noise.so`） | 不需要 |

> **升级版 FlashAttention 目录布局（`--fa-wheel-dir` / `SC_FA_WHEEL_DIR`）**：
> PPU 仓库本身不打包闭源二进制 `.so`。复现 `round2`、`round3` 及 18 项算子对比时，请准备一个目录（例如 `/path/to/vendor_wheels`），内部放置 `fa2/` 与 `fa3/` 两个子目录：
> ```text
> /path/to/vendor_wheels/
> ├── fa2/   # 放单个 flash_attn-*.whl 文件，或已解压的 flash_attn 包目录
> └── fa3/   # 放单个 flash_attn_3-*.whl 文件，或已解压的 flash_attn_3 包目录
> ```
> 程序会在进程内按文件哈希加锁解包至临时目录并校验实际加载路径，确保 `round0`/`round1` 严格使用系统旧版 FA3、`round2`/`round3` 严格使用升级包，互不污染。直接调用 `train.py` / `verify.py` 时，如果目标容器系统环境中已直接安装好所需 FA3/FA2，也可省略 `--fa-wheel-dir`。

### 3. 安装依赖、单测与原生扩展编译

```bash
git clone https://github.com/opensour4/sc_cluster_test2.git
cd sc_cluster_test2
python3 -m pip install -r requirements.txt

# 1. 运行 CPU 单元测试（核对模型结构、配置注册表、DDP 原地梯度与基准脚本契约）
python3 -m unittest discover -s tests -v

# 2. 编译本仓原生 CUDA 扩展（PPU 自动选 -arch=sm_89，NVIDIA 自动检测 SM 算力；可用 --arch / --nvcc 显式指定）
python3 -m ppu_core.ops.build_ext all
```

---

## 优化配置矩阵（`--opt-profile`）

全部 7 档配置集中定义在 [ppu_core/profiles.py](ppu_core/profiles.py)，共享完全一致的 `123,543,040` 可训练参数量。`portable` 保留拆分的 `gate_proj` / `up_proj` 权重结构以兼容原始验收；全部 6 档融合配置（`round0`–`round3`、`cuda_ref`）均采用无兼容包袱的原生合并 `W12 (5120×640)` 参数（共 83 个参数张量）与 FP32 主梯度原地累加，并在 `infer.py` / `verify.py` 边界自动与 `portable` 权重互通。训练测速遵循生产态异步推进，仅在稳态窗口起止处同步取均步时：

| `--opt-profile` | 适用平台 | 核心算子与优化内容 | 8 卡实测步时（32,768 细胞） | 单卡有效算力 |
|---|---|---|---:|---:|
| `portable` | 任意设备 / CPU | 纯 PyTorch SDPA、RMSNorm、RoPE、SwiGLU 与 SciPy 加噪（兼容原始 `smoke.sh` 验收） | — | — |
| `round0` | PPU | 纯 BF16 融合骨架基线（原生合并 `W12` + 原地主梯度累加，镜像预装 TE SwiGLU + 旧版 FA3，无 PPU 专属优化） | `8.2906 s` | `161.4 TF` |
| `round1` | PPU | `dW` 长维分段（`w12/w3/qkv`）+ 权重转置缓存 + 65 组行分批 BMM + 融合 RMSNorm + 32 KiB 查表 SwiGLU（逐比特一致） | `7.2125 s` | `185.5 TF` |
| `round1_sigmoid` | PPU | 同 `round1`，SwiGLU 改为 Triton 直接 sigmoid 计算 | `7.1339 s` | `187.6 TF` |
| `round2` | PPU | 手写 8×BF16 原生 SwiGLU（`gate.cu`）+ MLP 双流并行 + 按轴选用新版 FA3/FA2 + 融合噪声（`noise.cu`）、dW 写出与精简查表/损失 | `6.4890 s` | `206.2 TF` |
| `round3` | PPU | 补齐 `proj.dw` 16 段融合归约 + 精调双流分块与 RoPE 线程 + 批量 EMA + 异步设备侧裁剪 | **`6.4560 s`**（单卡 `6.3753 s`） | **`207.3 TF`**（单卡 `209.9 TF`） |
| `cuda_ref` | NVIDIA CUDA | 同构纯 BF16 对照（标准 cuBLASLt、TE SwiGLU、Hopper FA3/FA2、融合噪声、精简查表/损失与批量 EMA） | **`3.2342 s`**（单卡 `3.2062 s`） | **`413.8 TF`**（单卡 `417.4 TF`） |

---

## 复现步骤

### 1. 基础功能验收（保留原有 `smoke.sh` 流程）

默认使用 `portable` 配置，依次执行训练、4 步反向采样推理、指标评测、产物核验与固定输入数值校验；整条命令退出 0 且最后输出 `"pass": true` 即通过验收（可通过环境变量 `PYTHON=python3`、`OPT_PROFILE=round3`、`SC_FA_WHEEL_DIR=...`、`NPROC=8`、`BACKEND=nccl` 覆盖）：

```bash
# 单卡验收
PYTHON=python3 bash smoke.sh cuda

# 8 卡验收
PYTHON=python3 NPROC=8 BACKEND=nccl bash smoke.sh cuda
```

### 2. 融合配置的固定输入数值对齐校验

将任意融合配置与 `portable` 参考在相同初始权重与 `data/dummy.npz` 上逐层核对 logits、损失、输出头梯度、关键层权重梯度与 16 微批原地主梯度精确累加（`round1` 还会遍历全部 65,536 种 BF16 编码检验查表逐比特一致）：

```bash
python3 verify.py --device cuda:0 --precision bf16 --opt-profile round0
python3 verify.py --device cuda:0 --precision bf16 --opt-profile round1
python3 verify.py --device cuda:0 --precision bf16 --opt-profile round3 --fa-wheel-dir /path/to/vendor_wheels
```

### 3. 复现多轮性能训练与专项基准测试

```bash
# 1) 复现 8 卡（32,768 细胞/步）全部 PPU 优化轮次；改 --nproc 1 即为单卡（4,096 细胞/步）
python3 benchmarks/run_profiles.py --profiles round0 round1 round1_sigmoid round2 round3 \
  --nproc 8 --micro-groups 2 --accum 16 --steps 16 --timing-warmup 4 --resident-batches 16 \
  --fa-wheel-dir /path/to/vendor_wheels --telemetry --output runs/ppu_8card.json

# 2) 复现 18 项仅 PPU 专属算子 A1-B-A2 前后对比与总计省时（若 /tmp 空间紧张可加 --scratch-dir）
python3 benchmarks/bench_ppu_specific_ops.py --gpu 0 \
  --fa-wheel-dir /path/to/vendor_wheels --output runs/ppu_specific_ops.json

# 3) 复现单卡 13 层核函数构成（含双流并行重叠统计）
python3 benchmarks/bench_13layer.py --gpu 0 --opt-profile round0 --output runs/ppu_13layer_round0.json
python3 benchmarks/bench_13layer.py --gpu 0 --opt-profile round3 \
  --fa-wheel-dir /path/to/vendor_wheels --output runs/ppu_13layer_round3.json

# 4) 复现 8 卡同时 8192³ 矩阵乘峰值、显存拷贝带宽与 150 ms 遥测（自动适配 ppu-smi / nvidia-smi）
python3 benchmarks/bench_roofline.py --gpus 8 --output runs/roofline.json

# 5) 在 NVIDIA L20Z 等 CUDA 平台上复现同口径对照
python3 benchmarks/run_profiles.py --profiles cuda_ref --nproc 8 --micro-groups 2 --accum 16 \
  --steps 20 --timing-warmup 5 --resident-batches 16 --telemetry --output runs/l20z_8card.json
python3 benchmarks/bench_13layer.py --gpu 0 --opt-profile cuda_ref --output runs/l20z_13layer.json
```

> 所有 `benchmarks/*.py` 均支持 `--smoke` 参数进行短窗口快速冒烟检查。

---

## 常用参数与环境变量速查

| 参数 / 环境变量 | 适用入口 | 默认值 | 说明 |
|---|---|---|---|
| `--opt-profile` / `OPT_PROFILE` | `train.py` / `verify.py` / `smoke.sh` | `portable` | 切换 7 档优化配置，定义见 `ppu_core/profiles.py` |
| `--fa-wheel-dir` / `SC_FA_WHEEL_DIR` | `train.py` / `verify.py` / `benchmarks/*` | 空 | 含 `fa2/` 与 `fa3/` 子目录的升级版 FlashAttention 目录 |
| `--micro-groups` / `--accum` | `train.py` / `run_profiles.py` | `2` / `16`（`train.py` 默认 `16/micro_groups`） | 每卡每微批细胞组数（1 组 = 128 细胞）与梯度累积次数；性能基准固定为 `2 × 16` |
| `--resident-batches` | `train.py` / `run_profiles.py` | `0`（基准脚本 `16`） | 将合成微批常驻设备显存，排除主机数据加载抖动 |
| `--steps` / `--timing-warmup` | `train.py` / `run_profiles.py` | `3`/`0`（基准脚本 `16`/`4`） | 总更新步数与热身步数；均步时严格按热身结束至末步的同步窗口计算 |
| `CUDA_HOME` | `ppu_core.ops.build_ext` | 自动查找 `PATH` | 指定 `nvcc` 所在 CUDA / PPU SDK 根目录 |
| `CUDA_VISIBLE_DEVICES` | 全部脚本 | 全部可见卡 | 支持物理编号或 UUID 前缀，遥测自动映射回对应物理卡 |

---

## 基于本仓库继续迭代

仓库已将模型几何、训练循环、优化开关与底层算子解耦，后续新增优化（如 FP8 路径、新版 `acblasLt` / FlashAttention 验证或自定义内核）建议按以下三步推进：

1. 在 [ppu_core/profiles.py](ppu_core/profiles.py) 中基于 `round3` 或 `cuda_ref` 派生新的 `OptimizationProfile`，避免散落隐式环境变量；
2. 在 [ppu_core/ops/](ppu_core/ops/) 中添加或扩展对应算子模块，严格保持 `fallback_count == 0`（禁止静默回退到慢路径）；
3. 依次用 `python3 verify.py --opt-profile <新配置>` 验证数值对齐，再用 `benchmarks/bench_13layer.py` 与 `benchmarks/run_profiles.py` 产出带遥测的结构化 JSON 对比。

详细模块说明见 [ppu_core/README.md](ppu_core/README.md)，项目许可见 [LICENSE](LICENSE)，第三方声明见 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。
