<h1 align="center">Omni-Runtime</h1>

<h3 align="center">面向多模态大模型（VLM / VLA）的高性能 C++20 多后端本地推理引擎</h3>

<p align="center">
  原生 CUDA（Blackwell SM120/SM121）&amp; OpenCL · NVFP4 / FP8 / Q8_0 · DFlash2 &amp; DSpine 投机解码 · OpenAI API &amp; Web Workbench
</p>

<p align="center">
  <a href="#supported-models">支持模型</a> ·
  <a href="#highlights">核心特性</a> ·
  <a href="#benchmarks">性能基准</a> ·
  <a href="#quick-start">快速开始</a> ·
  <a href="#architecture">工程架构</a> ·
  <a href="#model-conversion-tools">转换工具</a> ·
  <a href="#documentation">技术文档</a>
</p>

---

**Omni-Runtime** 是一个基于 C++20 与 Bazel 构建的自包含多模态大模型（VLM / VLA）推理框架，零外部推理框架依赖。工程内置解耦的四层多后端算子库（`CUDA` + `OpenCL`，可扩展至 `Vulkan` / `Metal` / `ROCm` / `CPU`）、声明式 YAML 算子图、常驻 CUDA Graph 执行管线、多轮前缀缓存（KV / GDN / PLE / QSA / ViT）以及无损投机解码（`DFlash2` / `DSpine`）。

<a id="supported-models"></a>

## 支持模型

以下模型均已完成端到端 GGUF 权重转换、常驻执行图编排、自动化质量与吞吐回归测试，以及 Web/CLI 对话服务适配：

| 模型 | 启动别名 (`--model`) | 权重与量化格式 | 投机解码方案 | 配置文件 | 测试目标 |
| --- | --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** | `qwen4-35b-A3B-nvfp4` | NVFP4 MoE（256 专家，Top-8）· Q8\_0 稠密投影与词头 · FP8 PLE · BF16 视觉编码器 | **DFlash2**（`block=8`，滑动窗口 2048） | [qwen4-35b-A3B-nvfp4.conf](Omni-Runtime/inference/conf/qwen4-35b-A3B-nvfp4.conf) | `//example:qwen4_35B_A3B_nvfp4_inference_test` |
| **Qwen3.8-27B NVFP4** | `qwen3.8-27b-nvfp4` | NVFP4 稠密层与 MLP · BF16 注意力与 GDN · BF16 视觉编码器 | **DSpine**（`block=8`） | [qwen3_8_27B_nvfp4.conf](Omni-Runtime/inference/conf/qwen3_8_27B_nvfp4.conf) | `//example:qwen3.8_27B_nvfp4_inference_test` |
| **Qwen3.8-27B FP8** | `qwen3.8-27b-fp8` | FP8 E4M3FN block-128 · BF16 视觉编码器 | **DSpine**（`block=8`） | [qwen3_8_27B_fp8.conf](Omni-Runtime/inference/conf/qwen3_8_27B_fp8.conf) | `//example:qwen3.8_27B_fp8_inference_test` |
| **Qwen3-VL-8B** | `qwen3-vl-8b` | FP16 全精度 · 原生 ViT | 自投机 / Prefix Cache | [qwen3_vl_8B_f16.conf](Omni-Runtime/inference/conf/qwen3_vl_8B_f16.conf) | `//example:qwen3_vl_inference_test` |
| **Alpamayo2-Edge (2.65B VLA)** | `alpamayo2-edge` | BF16 全精度（27L SigLIP2 + 28L Cosmos3-Edge + 28L Action Expert） | **DFlash2** (`block=8`) · `K=6` Batched CoT · 动态 Expert 整图 CUDA Graph | [alpamayo2_edge.conf](Omni-Runtime/inference/conf/alpamayo2_edge.conf) | `//example:alpamayo2_edge_test` |
| **Pi0.5-LIBERO (3.1B 具身 VLA)** | `pi05-libero` | BF16 全精度（27L SigLIP + 18L PaliGemma + 18L Gemma-300M `adaRMS` Action Expert） | Batched Multi-Cam Vision Graph · 预计算 `adaRMS` 表 · 10-Step Unrolled Expert CUDA Graph | [pi05-libero.conf](Omni-Runtime/inference/conf/pi05-libero.conf) | `//example:pi05_libero_test` |

<a id="highlights"></a>

## 核心特性

- **Blackwell SM120 / SM121 带宽极限算子优化**
  - 自研 NVRTC/CUDA 微内核：支持 SM120 `ld.global.L1::no_allocate.L2::256B.v4.u32` 流式权重加载、纯寄存器位运算 NVFP4 E2M1 解码（零 Local Memory 溢出），以及 SM89+ 硬件指令 `cvt.rn.f16x2.e4m3x2` 缩放因子解码。
  - 加载期多线程在线 `BF16 → Q8_0` 无损打包：Decode/Verify 阶段采用分块流式 `Q8StreamingGemvImpl<BF16, 1..8>`，Prefill 阶段通过 `DequantQ8ToBf16Impl + cuBLASLt` 恢复 BF16 Tensor Core GEMM 算力。
  - **Grouped NVFP4 MoE**：同时覆盖投机验证（`M = 2..8`，64 线程 warp-ballot 去重）与 Prefill（`M > 8`，无 `atomicAdd` 争用的 `(row_group, expert)` 网格排布），Prefill 阶段专家权重访存量最高降低 **16×**。
  - **QSA 稀疏注意力**：Decode 阶段支持 Split-K + 8:1 GQA 共享 KV，Prefill 阶段采用 4-Key Shared Memory 分块向量化（提速 **~7×**）。
- **DFlash2 &amp; DSpine 无损投机解码**
  - 全链路常驻 CUDA Graph：统一捕获草稿生成（`draft_plan_`）、滑动窗口上下文写入（`append_plans_[1..8]`）、多 token 目标验证（`verify_plans_[2..8]`）与三态重放回滚（`replay_plans_[1..7]`）。
  - 异构混合状态无损备份与回滚：精准维护 30 层 Gated DeltaNet（`convolution` + `recurrent`）、Layer 1 Per-Layer Embedding（`ple_history` + 扩张卷积 `ple_conv_state`）及 10 层 QSA 索引器（`qsa_pending_keys/positions`）。
  - `M <= 8` 验证直接路由至寄存器常驻的 `DeltaNetImpl`，规避 `ChunkDeltaNet` 的 64-token 补齐开销，单步立省 **~10 ms**。
- **四层模块化多后端算子库（`Omni-Runtime/kernels`）**
  - **纯 C++20 后端无关 API**（`kernels/api/`）：提供 `KernelWorkspaceArena`、`KernelRegistry`、`DeviceCapabilities` 与 CPU FP32 Golden Reference（`common/cpu/reference_ops.h`），**零 CUDA / OpenCL 头文件依赖**。
  - **O(1) 运行时分发器**（`backends/cuda/` &amp; `backends/opencl/`）：按算子家族拆分为独立 `.cc` 注册单元并行编译，支持 `--define=enable_cuda=false` 纯非 CUDA 环境编译。
  - **10 个独立算子家族 Bazel 子包**（`ops/{attention,linear,moe,norm,ssm,speculative,elementwise,position,memory,vision}/`），每个家族支持独立编译与单测。
- **多轮前缀缓存与对话工作台（Chat Workbench）**
  - 跨轮次自动复用 KV、GDN、PLE、QSA、DFlash2/DSpine 环形缓存及 ViT 图像特征。
  - 内置 OpenAI 兼容 HTTP 服务（`/v1/chat/completions`、`/v1/models`、`/health`、`/v1/cancel`），支持 SSE 流式输出、`<think>` 思考过程折叠、图片上传及 `TTFT / ViT / Prefill tok/s / Decode tok/s / Step / Accept%` 实时指标监控。

<a id="benchmarks"></a>

## 性能基准

测试平台：**NVIDIA DGX Spark（GB10，SM121，128 GiB LPDDR5X 统一内存，理论峰值 273 GB/s，实测有效带宽 ~220 GB/s）**，构建模式为 `bazel clean && ./script/build.sh`（`-c opt`）：

| 模型 | 测试场景 | Prefill 速度 | 无投机 Decode | 投机 Decode | 平均接受长度 ($\tau$) | 质量指标 |
| --- | --- | --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B-NVFP4** | 纯文本 A/B（DFlash2） | — | 54.30 tok/s | **153.58 tok/s** | 5.83 tok/step | WordF1 ≥ 0.85，精确一致 |
| **Qwen4-35B-A3B-NVFP4** | 数学推理（App SSE 流式） | 293.6 tok/s（25 tok） | ~54 tok/s | **122.9–130.4 tok/s** | 4.70–4.88 tok/step | 推理准确连贯 |
| **Qwen4-35B-A3B-NVFP4** | 2766-tok 多模态图像描述 | **826.79 tok/s**（3.35 s） | ~52 tok/s | **62.27–93.74 tok/s** | 2.52–3.88 tok/step | KeywordRecall 5/5（100%） |
| **Qwen3.8-27B-NVFP4** | 2766-tok 多模态图像描述 | 616.27 tok/s（4.49 s） | 11.60 tok/s | **20.15–37.80 tok/s** | 2.73–3.92 tok/step | KeywordRecall 8/8（100%） |
| **Qwen3.8-27B-FP8** | 2766-tok 多模态图像描述 | 719.93 tok/s（3.84 s） | 8.51 tok/s | **16.13–25.56 tok/s** | 2.92–3.62 tok/step | KeywordRecall 8/8（100%） |
| **Qwen3-VL-8B-FP16** | 2766-tok 多模态图像描述 | 3106.88 tok/s（0.89 s） | 14.96 tok/s | **43.17 tok/s**（A/B） | 2.86 tok/step | WordF1 1.00，7/7（100%） |

<a id="quick-start"></a>

## 快速开始

### 环境依赖

- **操作系统**：Linux（`aarch64` / `x86_64`）
- **构建工具**：Bazel（版本见 `.bazelversion`）、支持 C++20 的 GCC / Clang
- **GPU 运行时**：CUDA Toolkit（12.x / 13.x，支持 SM89/SM120/SM121）和/或 OpenCL 运行时
- **Python**：Python 3.10+（用于 Web/CLI 对话应用及 HuggingFace → GGUF 权重转换脚本）

### 1. 编译工程

```bash
cd /path/to/Omni-Runtime
bazel clean
./script/build.sh
```

验证无 CUDA 环境下的纯算子库 API 与 OpenCL 分发器独立编译：

```bash
bazel build --define=enable_cuda=false //Omni-Runtime/kernels:opencl_dispatcher //Omni-Runtime/kernels:kernel_api
```

### 2. 运行测试

```bash
# 后端无关算子库 API 与 CPU Golden Reference 单测（< 1s，无需 GPU）
./script/run_test.sh --target //Omni-Runtime/kernels:kernel_api_test --test-output all

# 单个算子家族独立测试（以 MoE 为例）
./script/run_test.sh --target //Omni-Runtime/kernels/ops/moe:moe_test --test-output all

# 四模型端到端多模态与投机解码回归测试
./script/run_test.sh --target //example:qwen3_vl_inference_test --test-output all
./script/run_test.sh --target //example:qwen3.8_27B_nvfp4_inference_test --test-output all
./script/run_test.sh --target //example:qwen3.8_27B_fp8_inference_test --test-output all
./script/run_test.sh --target //example:qwen4_35B_A3B_nvfp4_inference_test --test-output all
```

### 3. 启动 Web 对话工作台与 OpenAI 兼容 API

```bash
# 启动服务（支持：qwen4-35b-A3B-nvfp4 | qwen3.8-27b-nvfp4 | qwen3.8-27b-fp8 | qwen3-vl-8b）
./script/run_chat.sh --model qwen4-35b-A3B-nvfp4 --port 8080
```

- **Web 聊天界面**：浏览器访问 `http://127.0.0.1:8080/`
- **终端交互 CLI**：`./script/run_chat.sh --cli --port 8080`
- **OpenAI API 调用示例**：

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-A3B-nvfp4",
    "messages": [{"role": "user", "content": "分步计算：19 * 24 等于多少？"}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

<a id="architecture"></a>

## 工程架构

```text
InferenceEngine ──▶ Model::Load / CreateExecutor ──▶ ModelExecutor（YAML 算子图）
                                                            │
                                                            ▼
                                               Backend（CUDA / OpenCL）
                                                            │
                                                            ▼
                                     Omni-Runtime/kernels（四层多后端算子库）
```

```text
Omni-Runtime/
├── Omni-Runtime/
│   ├── backend/            # CudaBackend（CUDA Graph、cuBLASLt、NVRTC JIT）与 OpenCLBackend
│   ├── gguf_serializer/    # 零拷贝 GGUF 解析器与元数据/张量读取器
│   ├── graph/              # Pipeline 与执行图基础设施
│   ├── inference/          # InferenceEngine、模型配置（conf/）、算子图、分词器、权重加载器
│   ├── kernel/             # JIT 编译器核心与运行时缓存
│   ├── kernels/            # 多后端算子库：
│   │   ├── api/            #   Layer 1：纯 C++20 后端无关 API（KernelWorkspaceArena、KernelRegistry）
│   │   ├── common/         #   Layer 2：分后端公共微内核原语（cuda/、opencl/、cpu/ Golden Reference）
│   │   ├── backends/       #   Layer 3：O(1) 运行时分发器（cuda/、opencl/）
│   │   └── ops/            #   Layer 4：10 个算子家族独立 Bazel 子包（attention、linear、moe、norm、ssm 等）
│   ├── memory/             # 设备/主机显存缓冲管理
│   ├── models/             # 模型实现（qwen3_vl、qwen3_5、qwen4、components/qwen_multimodal）
│   └── utils/              # 日志、状态宏与公共工具
├── app/                    # C++ omni_chat_daemon、Python OpenAI HTTP 服务、Web Workbench 与 CLI
├── docs/                   # 架构设计、性能优化与模型适配技术文档
├── example/                # 端到端多模态与投机解码测试套件
├── model/                  # 本地 GGUF 目标模型与草稿模型产物目录
├── script/                 # build.sh、run_test.sh、run_chat.sh 构建/测试/启动脚本
└── tools/                  # HuggingFace → GGUF 模型转换脚本
```

<a id="model-conversion-tools"></a>

## 模型转换工具

支持将 HuggingFace 权重直接转换为 Omni-Runtime GGUF 格式（支持零拷贝 mmap 转换）：

| 脚本 | 用途 |
| --- | --- |
| [tools/convert_qwen4_nvfp4_to_gguf.py](tools/convert_qwen4_nvfp4_to_gguf.py) | 转换 `RadixArk/Qwen4-35B-A3B-NVFP4` → `Qwen4-35B-A3B-NVFP4.gguf` + `mmproj-Qwen4-35B-A3B-F32.gguf` |
| [tools/convert_qwen4_dflash2_to_gguf.py](tools/convert_qwen4_dflash2_to_gguf.py) | 转换 `RadixArk/Qwen4-35B-A3B-Dflash2` → `Qwen4-35B-A3B-Dflash2-BF16.gguf` |
| [tools/convert_qwen3_8_fp8_to_gguf.py](tools/convert_qwen3_8_fp8_to_gguf.py) | 转换 Qwen3.8-27B FP8 权重 → GGUF |
| [tools/convert_dspine_to_gguf.py](tools/convert_dspine_to_gguf.py) | 转换 DSpine 投机草稿模型 → GGUF |
| [tools/convert_pi05_to_gguf.py](tools/convert_pi05_to_gguf.py) | 转换 Pi0.5 Base VLA 模型权重 → GGUF |
| [tools/convert_pi05_libero_to_gguf.py](tools/convert_pi05_libero_to_gguf.py) | 转换 `lerobot/pi05-libero` → 自包含 `pi05-libero-BF16.gguf`（含 `norm_stats` 与 PaliGemma BPE 分词器） |
| [tools/convert_alpamayo2_edge_to_gguf.py](tools/convert_alpamayo2_edge_to_gguf.py) | 转换 `nvidia/Alpamayo2-Edge` → `Alpamayo2-Edge-BF16.gguf`（单文件含 Vision / VLM / Expert / 分词器） |
| [tools/convert_alpamayo2_dflash2_to_gguf.py](tools/convert_alpamayo2_dflash2_to_gguf.py) | 转换 `nvidia/Alpamayo2-Edge-DFlash2` → `Alpamayo2-Edge-DFlash2-BF16.gguf`（81 张量纯 BF16 草稿模型） |

<a id="documentation"></a>

## 技术文档

| 文档 | 内容说明 |
| --- | --- |
| [docs/omni_runtime_architecture_technical_report.md](docs/omni_runtime_architecture_technical_report.md) | 整体系统架构与核心设计技术报告 |
| [docs/kernels_architecture.md](docs/kernels_architecture.md) | 四层多后端算子库架构设计（`api`、`common`、`backends`、`ops`） |
| [docs/qwen4_35b_a3b_nvfp4.md](docs/qwen4_35b_a3b_nvfp4.md) | Qwen4-35B-A3B-NVFP4 权重解析、算子链路、CUDA 优化、Prefill 加速与 DFlash2 投机解码详解 |
| [docs/decode_optimization_and_speculative_decoding.md](docs/decode_optimization_and_speculative_decoding.md) | Decode Roofline 性能优化、FP8/NVFP4/GDN 算子与无损投机解码 |
| [docs/architecture_and_parallel_execution.md](docs/architecture_and_parallel_execution.md) | 模块边界、后端中立 Projection 并行与运行时封装 |
| [docs/multi_turn_and_chat_app.md](docs/multi_turn_and_chat_app.md) | 多轮对话状态复用（KV/GDN/DSpine/ViT Prefix Cache）与聊天应用架构 |
| [docs/qwen3_8_fp8.md](docs/qwen3_8_fp8.md) | Qwen3.8-27B-FP8 全链路优化复盘（Split-K GQA、在线 SoA Q8_0 词头、64L FFN 融合、`128×64` FP8 GEMM、量化去重与冷启动预热） |
| [docs/qwen3_8_nvfp4.md](docs/qwen3_8_nvfp4.md) | Qwen3.8-27B-NVFP4 评估驱动全链路优化复盘（长上下文 GQA 核、常驻 Prefill/Replay 图、BF16 切换与批量 PPL 提速） |
| [docs/build_and_test_guide.md](docs/build_and_test_guide.md) | Bazel 构建、测试目标与回归验证指南 |
| [docs/model_evaluation_guide.md](docs/model_evaluation_guide.md) | 模型效果评估体系、指标详解、Web/CLI 使用指南与 Qwen4-35B-A3B-FP8 优化实战案例 |
| [docs/alpamayo2_edge.md](docs/alpamayo2_edge.md) | NVIDIA Alpamayo2-Edge VLA 架构、算子、智驾推理流程、GB10 性能优化与 Web VLA 评估系统全解 |
| [docs/pi05_libero.md](docs/pi05_libero.md) | Physical Intelligence Pi0.5-LIBERO 具身 VLA 架构、算子公式与 CUDA 源码、Nsight Compute 剖析、推理流程与官方 LIBERO 闭环仿真全解 |
