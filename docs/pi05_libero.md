# Pi0.5-LIBERO 具身智能 VLA 模型部署、算子深度优化与官方 LIBERO 物理闭环仿真技术报告

本文档系统总结 **Physical Intelligence $\pi_{0.5}$ (`pi05-libero`)** 具身操作视觉-语言-动作（Vision-Language-Action, VLA）大模型在 **Omni-Runtime** 原生 C++20/CUDA 推理引擎（验证平台：**NVIDIA DGX Spark / GB10，Blackwell `sm_121`，128 GiB LPDDR5X 统一内存，CUDA 13.0**）上的完整部署、算子开发与优化、端到端推理流程，以及 **Omni-Runtime Web Workbench** 接入官方 **robosuite + LIBERO** 真实物理场景资产的闭环仿真全链路设计。

---

## 目录

1. [一、Pi0.5 与 Pi0.5-LIBERO 模型介绍](#一pi05-与-pi05-libero-模型介绍)
2. [二、Pi0.5-LIBERO 模型完整架构详解](#二pi05-libero-模型完整架构详解)
3. [三、全量算子数学公式、CUDA 源码实现、优化原理与 Nsight Compute 剖析](#三全量算子数学公式cuda-源码实现优化原理与-nsight-compute-剖析)
4. [四、Pi0.5-LIBERO 端到端推理流程详解（输入 → 中间流水线 → 输出）](#四pi05-libero-端到端推理流程详解输入--中间流水线--输出)
5. [五、Omni-Runtime/app 具身闭环仿真设计、官方 LIBERO 接入与全链路详解](#五omni-runtimeapp-具身闭环仿真设计官方-libero-接入与全链路详解)
6. [六、复现与验证命令速查](#六复现与验证命令速查)

---

## 一、Pi0.5 与 Pi0.5-LIBERO 模型介绍

### 1.1 什么是 $\pi_{0.5}$（Pi0.5）模型？
**$\pi_{0.5}$（Pi0.5）** 是由 **Physical Intelligence（$\pi$）** 提出并开源的新一代**开放世界通用具身操作 VLA（Vision-Language-Action）基础模型**，也是其前代流匹配策略模型 $\pi_0$ 的演进版本。在 HuggingFace / LeRobot 生态中，官方发布了预训练基座 `pi05_base` 以及针对典型机器人评测基准微调的 `lerobot/pi05-libero` 等权重。

从模型范式上看，$\pi_{0.5}$ 将**预训练多模态视觉-语言大模型（PaliGemma-3B）**与**基于连续流匹配（Flow Matching）的动作专家（Gemma-300M Action Expert）**深度耦合在同一套 Transformer 注意力机制中，使机器人能够直接根据**多视角实时 RGB 图像 + 机器人本体感知状态（Proprioception）+ 自由自然语言指令**，生成高频、平滑、连续的未来多步机器人动作块（Action Chunk，50 步）。

### 1.2 $\pi_{0.5}$ 是用来做什么的？解决哪些核心问题？

传统机器人控制策略（如纯 BC、ACT、Diffusion Policy 或仅针对单一场景微调的早期 VLA）面临四大痛点，$\pi_{0.5}$ 正是围绕这些问题设计的：

| 具身智能核心痛点 | $\pi_{0.5}$ 的解决机制 | 实际收益 |
| --- | --- | --- |
| **1. 开放世界泛化差（跨场景/新物体/新家庭环境失效）** | 采用**异构协同训练（Co-Training）**：在同一主干上联合训练多本体机器人演示数据、高层语义子任务分解数据、Web 通用 VQA/定位数据与口头语言指导数据 | 在未见过的厨房/桌面布局、新物体类别与复杂空间指代下依然具备强零样本/少样本泛化能力 |
| **2. 连续灵巧动作高频抖动、离散 Token 量化误差大** | 放弃纯离散 Action Token 自回归，采用 **Flow Matching（流匹配）连续动作专家**：从高斯噪声 $x_1 \sim \mathcal{N}(0, I)$ 经 10 步显式欧拉积分生成 50 步连续动作块 | 动作轨迹平滑、支持高频闭环控制（20–50 Hz），能够完成开抽屉、抓碗、双物体连续搬运等精细接触任务 |
| **3. 本体状态与文本语义割裂（$\pi_0$ 独立 `state_proj` 难以跨构型迁移）** | **取消独立 `state_proj` 投影头**，将归一化后的本体状态零填充至 32 维并离散化为 256 个整数桶直接拼入自然语言 Prompt（`Task: ..., State: 128 64 ...;\nAction: `） | 本体状态与语言指令共享统一的 VLM 语义空间，跨不同自由度机械臂更易对齐与扩展 |
| **4. 动作去噪对扩散时间步 $t$ 敏感、条件注入弱** | 在 Action Expert 每一层的 Attention 与 FFN 前后引入 **Adaptive RMSNorm（`adaRMS`）+ 门控残差（`GatedAdd`）**，通过正弦时间编码 + 2 层 SiLU MLP 生成逐通道 `(scale, shift, gate)` 调制信号 | 仅需 10 步欧拉积分即可稳定收敛出高精度动作速度场，推理时延极低 |

### 1.3 什么是 `pi05-libero`？
**`pi05-libero`**（本工程本地权重路径：`/home/wangyh/workspace/MultimodalModels/VLA/pi0.5/pi05-libero`，源自 `lerobot/pi05_libero_finetuned`）是在 **LIBERO**（Lifelong Robot Learning Benchmark，基于 MuJoCo + robosuite 的 **Franka Emika Panda 7-DoF 桌面操作仿真基准**）全套任务上微调得到的 $\pi_{0.5}$ 专用策略权重：
- **输入契约**：2 路 `256×256` RGB 相机（第三人称主视角 `observation.images.image` + 腕部第一视角 `observation.images.image2`，第 3 路 `empty_camera_0` 为空掩码占位）+ **8 维本体状态**（末端 3D 位置 + 3D 轴角姿态 + 双指夹爪位置）+ 自然语言操作指令；
- **输出契约**：**50 步 × 7 维**连续动作块（6-DoF 末端增量位姿 `dx, dy, dz, drx, dry, drz` + 1 维夹爪开合指令 `gripper ∈ [-1, +1]`），内部以 `max_action_dim = 32` 填充对齐，推理后按 `MEAN_STD` 反归一化并截取前 7 维直接驱动 Franka Panda 的 `OSC_POSE` 操作空间控制器。

---

## 二、Pi0.5-LIBERO 模型完整架构详解

### 2.1 整体参数规模与 GGUF 权重分布

原始 `pi05-libero` 的 `model.safetensors` 共含 **813 个张量**。经 [convert_pi05_libero_to_gguf.py](../tools/convert_pi05_libero_to_gguf.py) 离线无损转换（跳过 2 个未使用的 tied `lm_head` 冗余张量，内嵌 PaliGemma 257K BPE 词表与完整 `MEAN_STD`/`QUANTILES` 归一化统计量），导出为单文件自包含 GGUF：**`model/pi05-libero/pi05-libero-BF16.gguf`（811 个张量，6.48 GiB）**。

| 子模块 | 架构基座 | 层数 | 核心超参数 | GGUF 存储精度 | 运行时特点 |
| --- | --- | ---: | --- | --- | --- |
| **1. 视觉编码器** | **SigLIP So400m** | 27 | `hidden=1152`, `16 heads × d=72`, `FFN=4304`, `patch=14`, `224×224 → 256 tokens/cam`, `gelu_pytorch_tanh` | 权重 BF16 / Bias & LN F32 | 转换期 `patch_embd` 预转置为 **HWC `[1152, 588]`**；运行期多相机合批 CUDA Graph |
| **2. 多模态投影器** | Linear Projector | 1 | `Linear(1152 → 2048) + Bias`（无空间 Merger） | 权重 BF16 / Bias F32 | 输出零拷贝直写 `vlm_ws.hidden[0..512)` |
| **3. VLM 语义主干** | **PaliGemma (Gemma-2B)** | 18 | `hidden=2048`, **MQA `8Q/1KV`**, **`head_dim=256`**, `FFN=16384` (**GeGLU**), 1D RoPE `theta=1e4`, `vocab=257152`, **双向非因果注意力** | 权重 BF16 / Norm F32 (`+1.0` 预折叠) | 加载期将 `token_embd` 多线程在线预乘 $\sqrt{2048}$；填充共享 18 层 KV Cache |
| **4. 流匹配动作专家** | **Gemma-300M + adaRMS** | 18 | `hidden=1024`, **共享 VLM 18L KV (`8Q/1KV × d=256`)**, `FFN=4096` (**GeGLU**), `action_horizon=50`, `action_dim=32`, 10 步欧拉积分 | 权重 BF16 / `time_mlp` & `adaRMS` F32 | 初始化期预计算 10 步 `adaRMS` 调制表（~2.2 MiB）；10 步全展开为**单张常驻 CUDA Graph** |

### 2.2 端到端模型架构图

```text
┌───────────────────────────────────────────────────────────────────────────────────────────────┐
│ 输入侧：2 路有效 RGB 相机 (256×256)  +  8 维本体状态 (eef_pos, axis_angle, gripper_qpos)      │
│         + 自然语言任务指令 (Prompt)  +  初始高斯噪声 x_1 ~ N(0, I) [50, 32]                    │
└──────────────────┬───────────────────────────────────────────────┬────────────────────────────┘
                   │ resize_with_pad → 2×[224,224,3]               │ MEAN_STD 归一化 → 补零至 32 维
                   │ (跳过 empty_camera_0 零冗余计算)               │ → 256-bin 离散化拼入文本 Prompt
                   ▼                                               ▼
┌──────────────────────────────────────────┐     ┌──────────────────────────────────────────────┐
│  Stage 1: Batched SigLIP So400m (27L)    │     │  "Task: <task>, State: <32 bins>;\nAction: " │
│  [CUDA Graph: vision_plans[B=2]]         │     │  → PaliGemma BPE Tokenizer (vocab=257,152)   │
│  HwcPatchPreprocess (uint8→BF16, p=14)   │     │  → <bos> + L_text tokens (max 200)           │
│  → Linear(588→1152) + Bias               │     └──────────────────────┬───────────────────────┘
│  → AntialiasPositionEmbedding (16×16)    │                            │
│  → 27× [LayerNorm → parallel Q/K/V       │                            ▼
│         → FlashAttnV4 (16×72, B=2)       │         ┌──────────────────────────────────────────┐
│         → Linear(out) → Add              │         │  Embedding Lookup (预乘 √2048 词表)       │
│         → LayerNorm → Linear(fc1)        │         │  直写 vlm_ws.hidden[512 .. 512+L_text)   │
│         → GeluBias(tanh) → Linear(fc2)   │         └──────────────────┬───────────────────────┘
│         → Add]                           │                            │
│  → post_ln → mm.linear(1152→2048)        │                            │
│  [零拷贝直写 vlm_ws.hidden[0 .. 512)]     │────────────────────────────┘
└──────────────────────────────────────────┘
                                           ▼  紧凑拼接 Prefix: [L_prefix = 512 + L_text, 2048]
┌───────────────────────────────────────────────────────────────────────────────────────────────┐
│  Stage 2: PaliGemma VLM Prefix Backbone (18L, Bidirectional Non-Causal)                       │
│  [CUDA Graph: prefix_plans[(512, L_text)]]                                                    │
│  For layer = 0 .. 17:                                                                         │
│    RmsNorm(1+w) → parallel Q/K/V (2048 → 2048 / 256 / 256)                                    │
│    → MultiAxisRope (1D RoPE, head_dim=256, theta=10000, pos=0..L_prefix-1)                    │
│    → StoreKvCache → 写入共享 18 层 KV Cache [0 .. L_prefix)                                   │
│    → FlashAttnV4 (8Q/1KV, d=256, is_causal=false 双向全注意力) → Linear(o_proj) → Add         │
│    → RmsNorm(1+w) → parallel Gate/Up (2048 → 16384×2) → GeGLU(tanh) → Linear(down) → Add      │
└─────────────────────────────────────────────────────────────┬─────────────────────────────────┘
                                                              │ 共享 18 层只读 Prefix KV Cache
                                                              │ [18L, L_prefix, 256] (BF16)
┌─────────────────────────────────────────────┐               ▼
│ 初始化期离线预计算 (CPU FP32 → GPU BF16)     │  ┌─────────────────────────────────────────────┐
│ t ∈ {1.0, 0.9, ..., 0.1}                    │  │ Stage 3: Gemma-300M Flow-Matching Expert    │
│ Sinusoidal(t, 0.004..4.0s)                  │  │ [全局唯一 10-step Unrolled CUDA Graph!]     │
│ → time_mlp_in(SiLU) → time_mlp_out(SiLU)    │  │ 初值: expert_action = x_1 ~ N(0,I) [50,32]  │
│ → 18L×2 + Output adaRMS Dense (1024→3072)   │  │ For step = 0 .. 9 (展开进同一张 Graph):     │
│ = 常驻调制表 adarms_table (~2.2 MiB)         ├─►│   Linear(action_in, 32→1024) + Bias         │
└─────────────────────────────────────────────┘  │   For layer = 0 .. 17:                      │
                                                 │     AdaRmsNorm(scale, shift)                │
                                                 │     → parallel Q/K/V (1024→2048/256/256)    │
                                                 │     → MultiAxisRope (pos=L_prefix..+50)     │
                                                 │     → StoreKvCache(dynamic cache_position)  │
                                                 │     → FlashAttnV4(8Q/1KV, d=256, non-causal,│
                                                 │                   关注全部 L_prefix+50 KV)  │
                                                 │     → Linear(o_proj) → GatedAdd(attn_gate)  │
                                                 │     → AdaRmsNorm(scale, shift)              │
                                                 │     → parallel Gate/Up (1024→4096×2)        │
                                                 │     → GeGLU(tanh) → Linear(down)            │
                                                 │     → GatedAdd(ffn_gate)                    │
                                                 │   AdaRmsNorm(out) → Linear(action_out,→32)  │
                                                 │   → FlowStep: x ← x + (-0.1) · v_θ(x, t)    │
                                                 └─────────────────────┬───────────────────────┘
                                                                       │ 回传 3.2 KB BF16 [50, 32]
                                                                       ▼
                                                 ┌─────────────────────────────────────────────┐
                                                 │ CPU Post-Processor: MEAN_STD 反归一化        │
                                                 │ 截取前 7 维有效自由度 → Action Chunk [50, 7] │
                                                 └─────────────────────────────────────────────┘
```

### 2.3 可扩展的 `models/pi05` 工程架构设计

为支持后续无缝接入 `pi05-base`、`pi05-droid`、`pi05-aloha` 及其他 $\pi$ 家族变体，[Omni-Runtime/models/pi05/](../Omni-Runtime/models/pi05) 严格采用**元数据驱动 + 只读资产与运行时解耦**的设计：
- [config_define.h](../Omni-Runtime/models/pi05/config_define.h) & [weight_schema.cc](../Omni-Runtime/models/pi05/weight_schema.cc)：从 GGUF KV 元数据动态读取所有维度、`use_adarms`、`state_in_prompt`、`state_norm_mode`/`action_norm_mode`（原生支持 `IDENTITY` / `MEAN_STD` / `QUANTILES` 三种归一化模式）及有效状态/动作维度，**零硬编码机器人自由度**；
- [builtin_models.cc](../Omni-Runtime/models/builtin_models.cc) 已同时注册 `pi05`、`pi05-libero`、`pi05_base`、`pi05_droid`、`pi05_aloha` 等别名；
- [executor.h](../Omni-Runtime/models/pi05/executor.h) 将所有 Workspace、KV 状态及 CUDA Graph 收拢于私有嵌套结构 `ExecutionContext`，析构时严格先销毁执行计划再释放显存，零二级指针、零默认参数。

---

## 三、全量算子数学公式、CUDA 源码实现、优化原理与 Nsight Compute 剖析

### 3.1 `pi05-libero` 全量 16 种算子总览表

解析 [pi05-libero.yaml](../Omni-Runtime/models/pi05/graphs/pi05-libero/pi05-libero.yaml) 可知，整个推理图共使用 **16 种算子**（15 种复用/强化 + 1 种全新双后端算子 `GeGLU`），所有算子均同时具备 **CUDA + OpenCL 双后端实现**并通过一致性单测。

| 算子名称 | 出现阶段 | 典型形状 (`B=2, L_p=669, H=50`) | 来源 / 优化状态 | 源码路径 |
| --- | --- | --- | :---: | --- |
| **`GeGLU`** | `vlm_prefix` (18×), `expert_step` (180×) | `[669, 16384]` / `[50, 4096]` | **全新双后端 + 128-bit 向量化** | [geglu_kernel.cuh](../Omni-Runtime/kernels/ops/elementwise/geglu_kernel/geglu_kernel.cuh) |
| **`AdaRmsNorm`** | `expert_step` (370×) | `[50, 1024]` | **已有 + 单遍寄存器缓存重写** | [adarms_kernel.cuh](../Omni-Runtime/kernels/ops/norm/adarms_kernel/adarms_kernel.cuh) |
| **`GatedAdd`** | `expert_step` (360×) | `[50, 1024]` | **已有 + 行对齐 128-bit 向量化去取模** | [gated_add_kernel.cuh](../Omni-Runtime/kernels/ops/elementwise/gated_add_kernel/gated_add_kernel.cuh) |
| **`FlowStep`** | `expert_step` (10×) | `[50, 32]` | 已有复用 | [flow_step_kernel.cuh](../Omni-Runtime/kernels/ops/elementwise/flow_step_kernel/flow_step_kernel.cuh) |
| **`Attention` (FlashAttnV4)** | `vision` (27×), `vlm_prefix` (18×), `expert` (180×) | `16×72 (B=2)` / `8Q/1KV d=256` | **已有 + 放开非因果 `d=256` SM120 路由** | [flash_attention_v4_kernel.cuh](../Omni-Runtime/kernels/ops/attention/flash_attention_v4_kernel/flash_attention_v4_kernel.cuh) |
| **`Linear` / `parallel`** | 全三阶段 | cuBLASLt / CUTLASS BF16 Tensor Core | **BF16 偏置融合 Epilogue + 非对齐拆分** | [backend_cuda_compute.cc](../Omni-Runtime/backend/backend_cuda_compute.cc) |
| **`HwcPatchPreprocess`** | `vision` (1×) | `[2, 224, 224, 3] → [512, 588]` | 复用（多相机 `batch_count=2, merge=1`） | [hwc_patch_preprocess_kernel.cuh](../Omni-Runtime/kernels/ops/vision/hwc_patch_preprocess_kernel/hwc_patch_preprocess_kernel.cuh) |
| **`AntialiasPositionEmbedding`** | `vision` (1×) | `[512, 1152] + [256, 1152]` | 复用（Shared Memory 滤波缓存） | [antialias_pos_embed_kernel.cuh](../Omni-Runtime/kernels/ops/vision/antialias_pos_embed_kernel/antialias_pos_embed_kernel.cuh) |
| **`LayerNorm`** | `vision` (55×) | `[512, 1152]` | 复用（`LayernormVectorImpl` 向量化） | [layernorm_kernel.cuh](../Omni-Runtime/kernels/ops/norm/layernorm_kernel/layernorm_kernel.cuh) |
| **`RmsNorm`** | `vlm_prefix` (36×) | `[669, 2048]` | 复用（`BfloatRmsNormImpl` + F32 权重） | [layernorm_kernel.cuh](../Omni-Runtime/kernels/ops/norm/layernorm_kernel/layernorm_kernel.cuh) |
| **`GeluBias` / `Bias`** | `vision` (27× / 1×) | `[512, 4304]` / `[512, 1152]` | 复用 | [vision_encoder_kernel.cuh](../Omni-Runtime/kernels/ops/vision/vision_encoder_kernel/vision_encoder_kernel.cuh) |
| **`Embedding`** | `embedding` (1×) | `[L_text] → [L_text, 2048]` | 复用（加载期预乘 $\sqrt{2048}$） | [embedding_kernel.cuh](../Omni-Runtime/kernels/ops/memory/embedding_kernel/embedding_kernel.cuh) |
| **`MultiAxisRope`** | `vlm_prefix` (18×), `expert` (180×) | `d=256`, `temporal=128, h=w=0` | 复用（退化为标准 1D Gemma RoPE） | [mrope_kernel.cuh](../Omni-Runtime/kernels/ops/position/mrope_kernel/mrope_kernel.cuh) |
| **`StoreKvCache`** | `vlm_prefix` (18×), `expert` (180×) | `[T, 256]`（含动态 `cache_position`） | 复用 | [kv_cache_kernel.cuh](../Omni-Runtime/kernels/ops/memory/kv_cache_kernel/kv_cache_kernel.cuh) |
| **`Add`** | `vision` (54×), `vlm_prefix` (36×) | `[512, 1152]` / `[669, 2048]` | 复用 | [add_kernel.cuh](../Omni-Runtime/kernels/ops/elementwise/add_kernel/add_kernel.cuh) |

---

### 3.2 Nsight Compute (`ncu`) 与 Nsight Systems (`nsys`) 实测硬件数据总表

测试平台：**NVIDIA DGX Spark（GB10，SM `12.1`，48 SM，128 GiB LPDDR5X，峰值带宽 ~273 GB/s）**，采集命令分别为：
- **Nsight Compute（单核硬件计数器）**：`sudo ncu --graph-profiling node --metrics gpu__time_duration.sum,sm__throughput...,gpu__compute_memory_throughput...,lts__t_sector_hit_rate.pct,sm__warps_active...,launch__registers_per_thread`
- **Nsight Systems（端到端图内稳态回放）**：`nsys profile --trace=cuda --cuda-graph-trace=node --stats=true ./bazel-bin/example/pi05_libero_test`

> **工程读数说明**：`ncu` 默认每次采样前执行 L2 Cache Flush（冷缓存孤立测量），因此单次 `ncu` 时延高于连续热回放；而 `nsys` 反映 CUDA Graph 连续回放下的真实稳态时延与整网占比。两者结合可同时看清**微观硬件瓶颈（寄存器/SM/内存/L2/占用率）**与**宏观整网收益**。

| CUDA Kernel（SM 12.1 实测） | Grid / Block | `ncu` 单次耗时 (μs) | `nsys` 稳态中位 (μs) | `nsys` 整网占比 | `ncu` SM% | `ncu` Mem% | `ncu` L2 命中% | `ncu` 寄存器/线程 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6` (Vision/VLM GEMM) | `(64,9,1)` / `128` | 140.64 | 42.59 | **58.2%** | 35.16% | **59.97%** | **91.52%** | 88 |
| `BlackwellAttentionImpl<bf16, 256, 32, 2>` (VLM `M=669` / Expert `M=50`) | `(11,8,1)` / `128` | 254.37 | 78.98 | **13.8%** | 25.36% | 25.36% | **94.29%** | 254 |
| `cutlass_80_tensorop_s16816gemm_bf16_64x64_32x6` (Expert MLP/O GEMM) | `(8,2,3)` / `128` | 51.52 | 47.55 | **7.4%** | 9.94% | 16.01% | **99.89%** | 88 |
| `GegluVectorizedImpl<bf16>` (VLM `[669,16384]` / Expert `[50,4096]`) | `(5352,1,1)` / `256` | 240.32 | **1.70** (Expert) | **3.9%** | 11.08% | 13.86% | 33.36% | 40 |
| `cutlass_80_wmma_tensorop_bf16_s161616gemm_32x32_64x2` (Expert Q/K/V) | `(16,8,1)` / `128` | 30.53 | 19.82 | **3.2%** | 22.08% | 22.08% | **98.58%** | 64 |
| `MropeImpl<bf16>` (VLM / Expert 1D RoPE) | `(5352,1,1)` / `256` | 66.24 | 4.19 | 1.2% | **59.25%** | 7.27% | 25.99% | 34 |
| `BfloatRmsNormImpl<bf16>` (VLM `[669, 2048]`) | `(669,1,1)` / `32` | 61.76 | 32.22 | 0.9% | 5.60% | 7.58% | 52.28% | 37 |
| `BlackwellAttentionImpl<bf16, 80, 64, 2>` (Vision 27L `B=2, d=72`) | `(2,16,2)` / `256` | 68.10 | 32.06 | 0.7% | 17.37% | 19.54% | 67.61% | 128 |
| **`AdaRmsNormImpl<bf16>` (Expert 370×)** | `(50,1,1)` / `256` | 11.07 | **2.11** | **0.6%** | 1.82% | 2.16% | 57.30% | 38 |
| **`GatedAddRowVecImpl<bf16>` (Expert 360×)** | `(50,1,1)` / `128` | 8.35 | **1.47** | **0.4%** | 0.67% | 2.73% | 49.92% | 40 |
| `VisionGeluBiasImpl<bf16>` (Vision 27L FFN) | `(8608,1,1)` / `256` | 45.09 | 17.22 | 0.4% | 25.77% | 13.89% | 50.10% | 24 |
| `LayernormVectorImpl<bf16>` (Vision 55×) | `(512,1,1)` / `128` | 21.63 | 7.71 | 0.3% | 15.60% | 13.14% | 31.38% | 26 |
| `StoreKvCacheImpl<bf16>` (VLM + Expert) | `(669,1,1)` / `256` | 12.61 | 1.38 | 0.3% | 16.56% | 8.47% | 28.75% | 42 |
| `AntialiasPositionEmbeddingImpl<bf16>` (Vision 1×) | `(256,2,1)` / `256` | 29.18 | 15.06 | <0.1% | 24.88% | 12.89% | 63.67% | 48 |
| `FlowStepImpl<bf16>` (Expert 10×) | `(7,1,1)` / `256` | 7.17 | **1.06** | <0.1% | 0.08% | 0.44% | 41.64% | 16 |
| `HwcPatchPreprocessImpl<bf16>` (Vision 1×) | `(196,2,1)` / `256` | 9.92 | **4.27** | <0.1% | 17.78% | 25.59% | 56.75% | 34 |

---

### 3.3 核心算子逐一深度剖析（公式 + CUDA 源码 + 优化原理 + Nsight 解读）

#### 算子 1：`GeGLU`（全新双后端算子）
- **源码**：[geglu_kernel.cuh](../Omni-Runtime/kernels/ops/elementwise/geglu_kernel/geglu_kernel.cuh)、[geglu_cuda_runtime.h](../Omni-Runtime/kernels/ops/elementwise/geglu_kernel/geglu_cuda_runtime.h)、[geglu_kernel.cl](../Omni-Runtime/kernels/ops/elementwise/geglu_kernel/geglu_kernel.cl)
- **数学公式**（Gemma / PyTorch `gelu_pytorch_tanh` 门控激活）：
  $$\text{GELU}_{\tanh}(g) = \frac{1}{2}\, g \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(g + 0.044715\, g^3\right)\right)\right), \qquad \text{GeGLU}(g, u) = \text{GELU}_{\tanh}(g) \odot u$$
- **CUDA 源码设计与优化手段**：
  1. **128-bit `uint4` 向量化读写（`GegluVectorizedImpl`）**：在 [geglu_cuda_runtime.h](../Omni-Runtime/kernels/ops/elementwise/geglu_kernel/geglu_cuda_runtime.h) 中动态检查 `gate`/`up`/`output` 指针 16B 对齐，对齐时自动分发 `GegluVectorizedImpl`，单线程每轮迭代以 1 条 `LDG.E.128` 读入 8 个 BF16 `gate` + 1 条 `LDG.E.128` 读入 8 个 BF16 `up`，算出结果后以 1 条 `STG.E.128` 写回 8 个 BF16，同时保留尾部标量分支保证任意长度安全；
  2. **成对硬件解包与 FMA**：使用 `__bfloat1622float2` 与 `__floats2bfloat162_rn` 成对转换，`GeluTanh` 内部采用 `fmaf(0.044715f, x * x * x, x)` 与单精度 `tanhf` 精确对齐 PyTorch；
  3. **In-Place 覆盖复用显存**：YAML 中令 `output: vlm_ffn_gate`（原地覆盖 `gate` 缓冲），省去 22 MiB 中间激活缓冲区。
- **底层原理与 Nsight 收益**：
  - VLM 层单次 `GeGLU` 处理 $669 \times 16384 = 10.96\text{M}$ 个 BF16 元素（读写共 ~65.8 MB），属于纯带宽受限算子。128-bit 向量化将全局内存指令发射数降低 **8×**，L1/L2 Cache Line 合并度 100%，`ncu` 实测仅占 **40 寄存器/线程**、活跃 Warp 占用率高达 **89.81%**；在 Expert（`[50, 4096]`，400 KB 常驻 L2）中 `nsys` 稳态中位仅 **`1.70 μs`**，180 次调用合计仅耗 ~0.3 ms。

#### 算子 2：`AdaRmsNorm`（Action Expert 自适应时间步归一化）
- **源码**：[adarms_kernel.cuh](../Omni-Runtime/kernels/ops/norm/adarms_kernel/adarms_kernel.cuh)、[adarms_cuda_runtime.h](../Omni-Runtime/kernels/ops/norm/adarms_kernel/adarms_cuda_runtime.h)
- **数学公式**：
  $$\text{RMS}(x) = \sqrt{\frac{1}{D}\sum_{d=0}^{D-1} x_d^2 + \epsilon}, \qquad y_{r, d} = \frac{x_{r, d}}{\text{RMS}(x_r)} \cdot (1 + \gamma_d(t)) + \beta_d(t)$$
  其中 $\gamma(t), \beta(t) \in \mathbb{R}^{1024}$ 是时间步 $t$ 经过 `Sinusoidal → TimeMLP → adaRMS Dense` 产生的调制向量（广播到 50 个动作路点行）。
- **两项核心优化与底层原理**：
  1. **Kernel 级优化 — 单遍寄存器缓存（Single-Pass Register Caching）**：
     - 优化前：`AdaRmsNormImpl` 对每行输入做两遍全局内存读取（第 1 遍算平方和、第 2 遍回读 `input` 做归一化调制）。
     - 优化后：在 [adarms_kernel.cuh](../Omni-Runtime/kernels/ops/norm/adarms_kernel/adarms_kernel.cuh) 中针对 `hidden_size <= 4 * blockDim.x`（`pi05-libero` 的 Expert `hidden = 1024 = 4 × 256` 恰好满载！）引入 `float cached[4]` 寄存器数组：每线程只从全局内存读 1 次 `row_in[dim]` 存入 `cached[i]` 并累加 `square_sum`，经过 `BlockReduceSum` 算出 `inverse_rms` 后直接从寄存器 `cached[i]` 完成调制写回，**彻底消除第二次输入读取**！
  2. **架构级优化 — 初始化期全量预计算 10 步 `adaRMS` 调制表（[model.cc](../Omni-Runtime/models/pi05/model.cc)）**：
     - `time_mlp` 与 37 层 `adaRMS Dense(1024→3072)` 的输入**仅依赖标量时间步 $t \in \{1.0, 0.9, \dots, 0.1\}$**，与图像、文本和状态完全无关！
     - 在模型加载期一次性用 FP32 算完 `10 steps × 37 blocks × 3072` 的连续调制表上传至 GPU（仅占 **~2.2 MiB**），推理期直接按偏移切片绑定，**每次 Chunk 推理立省 390 次矩阵乘与核发射**（约省 10–15 ms）！
- **Nsight 收益**：`ncu` 实测单核仅占 **38 寄存器/线程**、L2 命中率 **57.30%**；在 CUDA Graph 稳态回放中（370 次调用全部命中 L2），`nsys` 实测单次中位仅 **`2.11 μs`**，370 次总计仅占整网 **0.6%**（~0.78 ms）！

#### 算子 3：`GatedAdd`（Action Expert 门控残差相加）
- **源码**：[gated_add_kernel.cuh](../Omni-Runtime/kernels/ops/elementwise/gated_add_kernel/gated_add_kernel.cuh)、[gated_add_cuda_runtime.h](../Omni-Runtime/kernels/ops/elementwise/gated_add_kernel/gated_add_cuda_runtime.h)
- **数学公式**：
  $$y_{r, d} = \text{lhs}_{r, d} + \text{rhs}_{r, d} \cdot \alpha_d(t)$$
- **优化手段与底层原理**：
  - 优化前：`GatedAddImpl` 以 1D 扁平索引执行 `index % hidden_size`（每元素 1 次 64-bit 整数取模，GPU 上无原生整数除法指令，会展开成十几条 IMAD/MUH 仿真指令）且逐个标量访问 BF16；
  - 优化后：新增 **`GatedAddRowVecImpl`**，令 `gridDim.x = rows (50)`、`blockDim.x = 128`（每线程处理 1 个 `uint4` = 8 个 BF16，$128 \times 8 = 1024$ 正好覆盖 1 行！），彻底消除整数取模、访存事务数降 **8×**，并用 `__bfloat1622float2` + `fmaf` + `__floats2bfloat162_rn` 完成全向量化。
- **Nsight 收益**：`ncu` 实测 40 寄存器/线程、冷态仅 `8.35 μs`，`nsys` 图内热回放单次仅 **`1.47 μs`**，全网 360 次调用仅占 **0.4%**（~0.53 ms）。

#### 算子 4：`Attention`（Blackwell SM120/SM121 FlashAttentionV4 非因果 `head_dim=256` 扩展）
- **源码**：[flash_attention_v4_kernel.cuh](../Omni-Runtime/kernels/ops/attention/flash_attention_v4_kernel/flash_attention_v4_kernel.cuh)、[attention_impl.cuh](../Omni-Runtime/kernels/ops/attention/flash_attention_v2_kernel/attention_impl.cuh)、[gqa_attention_cuda_runtime.h](../Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/gqa_attention_cuda_runtime.h)
- **数学公式**（分块在线 Softmax 非因果 MQA 注意力）：
  $$O_i = \text{Softmax}\!\left(\frac{Q_i K_{[0:L]}^T}{\sqrt{d}}\right) V_{[0:L]}, \qquad d = 256,\ \text{8Q / 1KV MQA}$$
- **CUDA 设计与部署优化**：
  1. **2-Stage `cp.async` 异步双缓冲 + 原生 BF16 Tensor Core MMA**：`BlackwellAttentionImpl<__nv_bfloat16, 256, 32, 2>` 使用 `cp.async.ca.shared.global`（16B 异步拷贝）将 K/V 分块直接从全局内存流式搬运至动态共享内存（pad `+8` 消除 Bank Conflict），与 `mma.sync.aligned.m16n8k16` 计算流水线重叠，Q 和在线 Softmax 累加器常驻寄存器；
  2. **放开非因果 `head_dim=256` 分发守卫 & 保护多相机批处理**：此前 `gqa_attention_cuda_runtime.h` 仅允许 `is_causal == true` 走 `BlackwellAttentionImpl<256>`，且 `is_vision` 未检查 `batch_count == 1`。修改后，Vision（2 路相机 `batch_count=2, d=72`）、VLM 双向 Prefix（`M=669, d=256, is_causal=false`）和 Expert 共享 KV 注意力（`M=50, d=256, is_causal=false, dynamic cache_position`）全部直通 SM121 FlashAttentionV4。
- **Nsight 剖析与两个“果断回退的负优化”工程复盘**：
  - `ncu` 实测 `BlackwellAttentionImpl<256>` 寄存器占用达 254/thread、L2 命中率高达 **94.29%**，在 `M=50` Expert 上 `Grid=(1, 8, 1)` 仅 8 个 Block（理论存在 SM 欠载空间）。
  - 为压榨极限，我们实验了两种替代方案并用真机数据严格对比：
    - *实验 A（标量共享 KV `MqaNonCausal256Impl`：50 Blocks × 8 Warps）*：虽占满 48 SM 且 KV 读取降 8×，但无 Tensor Core MMA 导致 Expert 耗时从 `53.3 ms` **劣化至 `78.07 ms`**；
    - *实验 B（1-Warp Tensor Core `BlackwellAttentionSmallQImpl`：`kQueries=16, 32 Blocks`）*：Block 数增 4×，但单 Warp `cp.async` 搬运带宽吞吐不如 4-Warp 协同，导致 Expert 耗时 **劣化至 `66.28 ms`**。
  - **结论**：基于实测数据果断回退两个负优化，保留 4-Warp `cp.async` 双缓冲 Tensor Core `BlackwellAttentionImpl`，使 Expert 稳定保持在 **`52.1–53.4 ms`**（整网注意力仅占 `13.8%`）。

#### 算子 5：`Linear` / `ParallelLinear`（BF16 cuBLASLt 融合偏置 Epilogue 与非 8 对齐适配）
- **源码**：[backend_cuda_compute.cc](../Omni-Runtime/backend/backend_cuda_compute.cc)、[pi05-libero.yaml](../Omni-Runtime/models/pi05/graphs/pi05-libero/pi05-libero.yaml)
- **优化手段与原理**：
  - **Vision & Action 偏置统一降为 BF16 走 cuBLASLt 单核 Epilogue 融合**：在 `backend_cuda_compute.cc` 中，`is_float_bias = true` 会额外分配临时 FP32 输出缓冲并多发射一次 `LinearConvertOutputImpl`；将 `vision.blk.*`、`mm.linear`、`expert.action_in/out` 的偏置加载为 BF16（`is_float_bias: false`）后，直接命中 `CUBLASLT_EPILOGUE_BIAS` 单核融合，`ncu` 实测 `cutlass_80_tensorop_bf16` **Memory Throughput 达 59.97%、L2 命中率 91.52%–99.89%**，27 层 2 相机 Vision 全程仅 **`9.66–9.90 ms`**！
  - **SigLIP `patch=14` 非 8 对齐拆分**：`14×14×3 = 588`（不满足 `inner % 8 == 0`），因此对首层 `vision.patch_embd` 精准拆分为 `Linear + Bias`，其余全部 163 处偏置线性层享受全速融合 Epilogue。

#### 算子 6：系统级零拷贝与三张常驻 CUDA Graph 优化
除单核微内核优化外，[Pi05Executor](../Omni-Runtime/models/pi05/executor.cc) 还实施了 4 项架构级提速：
1. **Vision 输出零拷贝直写 `vlm_ws.hidden[0..512)`**：`vision_ws.embedding` 直接作为 `vlm_ws.hidden` 的设备切片视图，省去每次推理的 2.1 MB D2D Scatter 拷贝；
2. **Prefix RoPE 位置常驻初始化**：`vlm_ws.positions = [0, 1, ..., max_prefix-1]` 在 `Init()` 期一次写入 GPU 永久复用，零逐次 H2D 拷贝；
3. **加载期词表预乘 $\sqrt{2048}$**：16 线程并行将 `vlm.token_embd.weight` 离线缩放上传，消除推理期额外的 `EmbeddingScale` 核；
4. **整网仅 3 张常驻 CUDA Graph（其中 10 步 Expert 全展开为单张图）**：将 10 步 × 18 层 = 180 层 Expert 去噪完全展开捕获到同一张 `expert_plans[10]` 中，单次 `cudaGraphLaunch` 跑完整个流匹配去噪并直接绑定 `expert_ws.action` 回读（仅回传 3.2 KB）！

---

## 四、Pi0.5-LIBERO 端到端推理流程详解（输入 → 中间流水线 → 输出）

### 4.1 输入定义（[Pi05ActionRequest](../Omni-Runtime/models/pi05/config_define.h)）

一次 `Pi05Executor::PredictAction()` 调用接收 4 类输入：
1. **多视角 RGB 图像（`cameras`）**：
   - `observation.images.image`：第三人称主视角（`256×256×3` uint8 RGB）；
   - `observation.images.image2`：腕部第一视角（`256×256×3` uint8 RGB）；
   - `observation.images.empty_camera_0`：`is_active = false`（自动跳过，无需零图占位与 2D Pad Mask）。
2. **机器人 8 维本体状态（`state`）**：
   $$s = \big[\underbrace{p_x, p_y, p_z}_{\text{末端 3D 位置 (m)}},\ \underbrace{\omega_x, \omega_y, \omega_z}_{\text{末端 3D 轴角姿态 (rad)}},\ \underbrace{q_{\text{left}}, q_{\text{right}}}_{\text{双指夹爪位置 (m)}}\big] \in \mathbb{R}^8$$
3. **自然语言任务指令（`prompt`）**：如 `"pick up the black bowl between the plate and the ramekin and place it on the plate"`。
4. **流匹配控制参数**：`num_inference_steps = 10`、`seed`（用于生成标准高斯初始噪声 $x_1 \sim \mathcal{N}(0, I) \in \mathbb{R}^{50 \times 32}$，相同 Seed 输出逐位确定性一致）。

### 4.2 端到端五步流水线与张量形状演变

| 阶段 | 执行位置 | 核心操作 | 关键张量形状演变 | GB10 稳态耗时 |
| --- | --- | --- | --- | ---: |
| **Step 0：预处理** | CPU ([processor.cc](../Omni-Runtime/models/pi05/processor.cc)) | ① 双图 `resize_with_pad` 至 `224×224` 并打包连续缓冲；<br>② 状态 `MEAN_STD` 归一化 $\tilde{s}_i = \frac{s_i - \mu_i}{\sigma_i + 10^{-8}}$ → 补零至 32 维 → `np.digitize` 离散化为 256 桶；<br>③ 拼接 `Task: <task>, State: <32 ints>;\nAction: ` → PaliGemma BPE 分词（前缀 `<bos>=2`，截断 `≤200`） | `2×[256,256,3]` → `uint8[2,224,224,3]`<br>`float[8]` → `int32[L_text]` (典型 ~157 tok) | ~3–5 ms |
| **Step 1：Batched Vision** | GPU (`vision_plans[2]`) | 1 次 H2D 上传 2 帧 → `HwcPatchPreprocess` (`(p-127.5)/127.5`, `p=14`) → `Linear+Bias` → `AntialiasPosEmbed` → 27L SigLIP (`FlashAttnV4` `B=2`) → `post_ln` → `mm.linear(1152→2048)` **直写 `vlm_ws.hidden[0..512)`** | `uint8[2,224,224,3]` → `BF16[512, 588]` → `BF16[512, 1152]` → **`BF16[512, 2048]`** | **9.66 ms** |
| **Step 2：VLM Prefix** | GPU (`prefix_plans[(512,L)]`) | 上传 `text_tokens` → `Embedding`（已预乘 $\sqrt{2048}$）直写 `vlm_ws.hidden[512..512+L)` → 18L PaliGemma 双向非因果前向（`RmsNorm` → `QKV` → `1D RoPE` → `StoreKvCache` → `FlashAttnV4` → `GeGLU FFN`） | **`BF16[L_p, 2048]`** → 填充 18 层共享 KV Cache **`18 × 2 × BF16[L_p, 256]`** | **60.45 ms** |
| **Step 3：10-Step Expert** | GPU (`expert_plans[10]`) | 上传初始噪声 `x_1 [50,32]`、`expert_pos = [L_p..L_p+49]`、`cache_position = L_p` → **单次 `cudaGraphLaunch` 连续跑完 10 步 × 18 层**：每步用预计算 `adaRMS` 调制，将 50 路点 K/V 覆写至共享 KV `[L_p..L_p+50)`，非因果关注全部 `L_p+50` KV，输出速度场 $v_\theta$ 并执行 `FlowStep`: $x \leftarrow x - 0.1\, v_\theta$ | `BF16[50, 32]` $\xrightarrow{10\times 18\text{L}}$ **`BF16[50, 32]`**（仅回读 3.2 KB） | **53.43 ms** |
| **Step 4：后处理** | CPU ([processor.cc](../Omni-Runtime/models/pi05/processor.cc)) | 对前 7 维执行 `MEAN_STD` 反归一化：$a_{t,d} = \hat{a}_{t,d}(\sigma_d + 10^{-8}) + \mu_d$，输出 `full_actions [50, 32]` 与 `actions [50, 7]` | `BF16[50, 32]` → **`float32[50, 7]`** | <0.1 ms |

### 4.3 输出定义（[Pi05ActionResult](../Omni-Runtime/models/pi05/config_define.h)）
- **`actions [50, 7]`**：未来 50 个控制步（在 LIBERO 20 Hz 仿真下覆盖未来 2.5 秒）的连续操作空间控制指令：
  - `actions[t][0..2]`：末端笛卡尔位移增量 $(\Delta x, \Delta y, \Delta z)$；
  - `actions[t][3..5]`：末端三维旋转增量 $(\Delta r_x, \Delta r_y, \Delta r_z)$；
  - `actions[t][6]`：夹爪开合指令（robosuite 约定：**`< 0` 为张开 Open，`> 0` 为闭合抓取 Close**）。
- **整网实测端到端延迟**：C++ 单测稳态 **`125.71 ms / chunk`**（含 Python/IPC/PNG I/O 的真实仿真闭环稳态 **`133–140 ms / chunk`**），在官方推荐 `replan = 5` 下等效控制频率 **`35.6 Hz`**（`replan = 10` 下达 **`79.5 Hz`**）。

---

## 五、Omni-Runtime/app 具身闭环仿真设计、官方 LIBERO 接入与全链路详解

### 5.1 为什么采用“三进程隔离”闭环仿真架构？

与自动驾驶 VLA（Alpamayo2-Edge）基于离线录像做**开环**轨迹对比不同，具身操作 VLA（`pi05-libero`）必须在物理引擎中进行**真正的在线闭环（Closed-Loop Rollout）**——机械臂每执行一步动作，都会改变物理世界中的碰撞接触、物体位姿与相机画面。

为了保证主 HTTP 服务零第三方依赖、且 OpenGL/EGL 渲染异常绝不影响 GPU 常驻推理引擎，Omni-Runtime 采用 **三进程解耦架构**：

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  前端：Web Workbench「🤖 具身 (Ctrl+8)」(app/web/index.html + embodied_sim.js)│
│  • 4 大套组 / 40 个官方任务 / 50 组初始布局选择 · 实时双视角 HUD 轮询与 MP4 回放│
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ HTTP REST (/v1/embodied/*)
┌────────────────────────────────────▼───────────────────────────────────────┐
│  控制面：app/omni_server.py + app/embodied_sim.py (EmbodiedSimManager)      │
│  • 异步任务队列 & 取消管理 · 768×384 双视角+轨迹 HUD 合成 · 流式 H.264 MP4 编码│
└──────────────┬──────────────────────────────────────────────┬──────────────┘
               │ stdin/stdout Line-JSON IPC                   │ stdin/stdout Line-JSON IPC
               │ + /dev/shm 零磁盘帧传递                       │ (type: "predict_action")
┌──────────────▼─────────────────────────┐  ┌─────────────────▼──────────────┐
│  物理仿真面：app/sim_worker.py          │  │  GPU 推理面：omni_chat_daemon │
│  (独立隔离 ~/.cache/omni-runtime/       │  │  (常驻 C++20/CUDA 进程)        │
│   sim-venv，MUJOCO_GL=egl)             │  │  • 常驻 6.48 GiB BF16 权重      │
│  • robosuite 1.4.1 + MuJoCo 3.2.7      │  │  • ProcessPredictAction()      │
│  • hf-libero 0.1.6 + 586 个官方 3D 资产 │  │  • Pi05Executor 3 张常驻 Graph │
│  • 40 个官方 BDDL & 50×40 init_states  │  │  • 返回 50×7 动作块 + 耗时遥测  │
└────────────────────────────────────────┘  └────────────────────────────────┘
```

### 5.2 官方 `robosuite + LIBERO` 真实场景资产与接入细节

1. **官方资产组成**：
   - **`robosuite == 1.4.1` + `mujoco == 3.2.7`**：提供 Franka Emika Panda 7-DoF 机械臂动力学模型、`OSC_POSE` 操作空间阻抗控制器以及基于 GPU **EGL** 的无头双相机渲染管线；
   - **`hf-libero == 0.1.6`**：内置全部 **135 个官方 BDDL 场景描述文件**（定义物体布局、物理关系与成功判定谓词）和 **250 个官方 `init_files`**（每任务 50 组确定性初始物理状态）；
   - **586 个官方 3D 网格与 PBR 纹理资产**（`~/.cache/libero/assets`，含厨房灶台、木柜抽屉、微波炉、白红边瓷盘、黑花纹碗、字母汤罐头、番茄酱、红酒瓶、咖啡摩卡壶、篮子等高保真模型），软链至 `sim-venv/.../libero/libero/assets` 实现离线秒启。
2. **决定成功率从 0% 到 100% 的 4 项协议对齐**（实现于 [sim_worker.py](../app/sim_worker.py)）：
   - **10 步物理稳定等待**：每次 `env.reset()` + `env.set_init_state(init_states[trial])` 后，强制执行 10 步 `[0,0,0,0,0,0,-1]`，等待所有桌面物体重力落稳；
   - **双相机 180° 翻转校正**：MuJoCo/robosuite OpenGL 帧缓冲原点在左下角，双相机原始图像倒置，必须执行 `np.ascontiguousarray(img[::-1, ::-1])` 与 OpenPI / LeRobot 训练分布严格一致；
   - **8 维状态精确组装**：提取 `robot0_eef_pos (3)` + `quat2axisangle(robot0_eef_quat) (3)`（四元数 `[x,y,z,w]` 转 3D 轴角）+ `robot0_gripper_qpos (2)`；
   - **GB10 统一内存 EGL 清理补丁 & C++ 浮点下溢防护**：对 `EGLGLContext.__del__` 打补丁防止统一内存 GPU 上双释放崩溃；并在 [omni_chat_daemon.cc](../app/omni_chat_daemon.cc) 将 JSON 浮点解析从 `std::stof` 改为 `std::strtod`，防止 MuJoCo 极小亚正规浮点数（如 `1e-45`）触发 `std::out_of_range`。

### 5.3 官方 LIBERO 四大评测套组与全部 40 个任务的意义详解

LIBERO 将具身操作泛化能力拆分为 **4 个正交评测维度（每套组 10 题，共 40 题）**，已全部接入工作台下拉菜单：

#### 1. `libero_spatial`（10 题 · 推荐上限 220 步）— 空间关系与指代消歧能力
- **核心意义**：场景中同时存在**多个外观完全相同的黑碗**，模型必须真正理解自然语言中的空间方位词（`between`、`next to`、`on`、`in the top drawer`、`from table center`）并结合第三人称全局视野精准定位目标碗，放回瓷盘。
- **全部 10 题**：
  - `#0` `pick up the black bowl between the plate and the ramekin and place it on the plate`
  - `#1` `pick up the black bowl next to the ramekin and place it on the plate`
  - `#2` `pick up the black bowl from table center and place it on the plate`
  - `#3` `pick up the black bowl on the cookie box and place it on the plate`
  - `#4` `pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate`
  - `#5` `pick up the black bowl on the ramekin and place it on the plate`
  - `#6` `pick up the black bowl next to the cookie box and place it on the plate`
  - `#7` `pick up the black bowl on the stove and place it on the plate`
  - `#8` `pick up the black bowl next to the plate and place it on the plate`
  - `#9` `pick up the black bowl on the wooden cabinet and place it on the plate`

#### 2. `libero_object`（10 题 · 推荐上限 280 步）— 跨物体类别识别与几何自适应抓取
- **核心意义**：杂乱桌面上混放着多种不同形状、尺寸和质地的日常商品（圆柱罐头、扁盒、瓶装酱料、牛奶盒），考验 VLA 的**细粒度语义物体识别**以及根据不同物体几何轮廓动态调整夹爪姿态与抓取宽度的能力。
- **全部 10 题**：`#0 alphabet soup`、`#1 cream cheese`、`#2 salad dressing`、`#3 bbq sauce`、`#4 ketchup`、`#5 tomato sauce`、`#6 butter`、`#7 milk`、`#8 chocolate pudding`、`#9 orange juice`（均要求 `pick up the <object> and place it in the basket`）。

#### 3. `libero_goal`（10 题 · 推荐上限 300 步）— 多样化动作技能与铰接体操作
- **核心意义**：同一场景下给出截然不同的**操作意图与物理技能**——不再只是简单抓取搬运，还涵盖**拉抽屉、推盘子、旋转炉灶开关、立放酒瓶到置物架、开抽屉再放入物体**等强接触动力学与铰接物体（Articulated Object）操作。
- **全部 10 题**：
  - `#0 open the middle drawer of the cabinet` · `#1 put the bowl on the stove` · `#2 put the wine bottle on top of the cabinet` · `#3 open the top drawer and put the bowl inside` · `#4 put the bowl on top of the cabinet` · `#5 push the plate to the front of the stove` · `#6 put the cream cheese in the bowl` · `#7 turn on the stove` · `#8 put the bowl on the plate` · `#9 put the wine bottle on the rack`

#### 4. `libero_10` / LIBERO-Long（10 题 · 推荐上限 520 步）— 长程多阶段组合任务
- **核心意义**：最具挑战性的长视野任务集，每题包含 **2 个以上的连续子目标**（如同时搬运两个不同物体进篮子、先开炉灶再把摩卡壶放到炉灶上、放入抽屉后再关抽屉、放杯子进微波炉再关门），强考验 VLA 的**长程状态记忆、阶段切换与抗误差累积能力**。
- **全部 10 题**：
  - `#0 put both the alphabet soup and the tomato sauce in the basket`
  - `#1 put both the cream cheese box and the butter in the basket`
  - `#2 turn on the stove and put the moka pot on it`
  - `#3 put the black bowl in the bottom drawer of the cabinet and close it`
  - `#4 put the white mug on the left plate and put the yellow and white mug on the right plate`
  - `#5 pick up the book and place it in the back compartment of the caddy`
  - `#6 put the white mug on the plate and put the chocolate pudding to the right of the plate`
  - `#7 put both the alphabet soup and the cream cheese box in the basket`
  - `#8 put both moka pots on the stove`
  - `#9 put the yellow and white mug in the microwave and close it`

---

### 5.4 Web 仿真界面各部分含义逐块详解（结合 `SUCCESS @81` 实机截图）

结合工作台运行 `libero_spatial:0` 达成 **`SUCCESS @81`** 的真实界面截图，各区域含义如下：

1. **顶部全局状态栏**：
   - 模型选择框 `pi05-libero`（`架构: pi05 · 后端: cuda`）+ 右上角绿色徽章 **`官方 LIBERO + MuJoCo 3.2.7 EGL (40 任务)`**，确认常驻 C++ GPU 引擎与官方仿真环境均已就绪。
2. **仿真参数控制区**：
   - **`运行模式`**：支持 `单任务实时闭环演练`（当前）、`单套组 10 任务全量评测`、`全 4 套组批量闭环跑分 (12 题)`；
   - **`官方套组` + `仿真任务`**：当前选中 `libero_spatial (10)` 套组的 `#0 pick up the black bowl between the plate and the ramekin and place it on the plate`；
   - **`初始布局 # = 0`**：选用官方 50 组 `init_states` 中的第 0 组桌面初始位姿；
   - **`最大步数 = 220`**（按套组自动联动）、**`重规划步长 = 5`**（每执行 5 步重推理一次动作块）、**`扩散步数 = 10`**、**`Seed = 42`**；
   - **`语言指令`框**：留空时自动取 BDDL 官方指令，也可临时修改做指令泛化/对抗实验。
3. **实时双视角闭环 HUD 画布（三栏）与运行日志**：
   - **顶栏状态条**：左侧显示任务指令，右侧在任务完成瞬间由蓝色 `STEP t/220` 切换为亮绿色 **`SUCCESS @81`**（表示第 81 步即达成官方 BDDL 目标谓词 `On(black_bowl, plate)`！）。
   - **左栏 `Camera 1: Third-Person (agentview)`**：官方真实厨房木桌场景，清晰可见 Franka Emika Panda 7-DoF 白色机械臂已将黑花纹碗稳稳放入左侧白色红边瓷盘中，右侧为木柜、饼干盒与炉灶。
   - **中栏 `Camera 2: Wrist (eye_in_hand)`**：夹爪第一视角特写，清晰可见双指夹爪正松开/定位在黑色花纹碗边缘，下方紧贴红白条纹瓷盘，说明双相机视角与空间坐标完全对齐。
   - **右栏 `XY EEF Trail & Pi0.5 Plan` + `Gripper` 进度条**：
     - **蓝色折线（Actual Trail）**：机械臂末端在 81 步中从右下起点向左上方探近黑碗、抓起、再向右平移至瓷盘上方的完整 S 型实际物理轨迹；
     - **绿色折线与圆点（Pi0.5 Plan）**：最后一次推理预测的未来微调释放轨迹；
     - **黄色圆点**：当前机械臂末端位置；
     - **底部橙色进度条 `Gripper: GRASP/CLOSED (0.9 cm)`**：实时反映两指夹爪间距（张开约 `7.8 cm` 为绿色 `OPEN`，抓握闭合 `< 5.5 cm` 切换为橙色 `GRASP/CLOSED`）。
   - **底栏遥测条**：`Chunk Infer: 130.6 ms | EEF: (+0.04, +0.17, +0.93) m`，实时展示最近一次动作块推理耗时与末端 3D 坐标。
   - **右侧日志面板**：按时间戳输出任务启动、`SUCCESS! 在第 81 步成功完成官方 LIBERO 任务！` 与汇总吞吐。
4. **三张核心 KPI 卡片**：
   - **`官方 LIBERO 任务成功率`**：`1/1 (100.0%)`（`libero_spatial: 1/1`）；
   - **`单次 Chunk GPU 推理`**：`140.4 ms`（`Vision 9.6 · VLM 60.9 · Expert 52.9 ms`）；
   - **`等效闭环控制频率`**：`35.6 Hz`（`replan=5 · diff_steps=10 · trial=#0`）。
5. **底部 MP4 录像回放区**：
   - 完整录制 20fps 双视角 + 轨迹 HUD 闭环过程（并在成功瞬间保持 14 帧绿标展示），支持浏览器内循环播放与一键下载 `.mp4`。

---

### 5.5 单次仿真任务全链路数据流细节（从物理世界 → 模型推理 → 机械臂动作展示）

下面按时间顺序精确追踪一个仿真任务（以 `libero_spatial:0` 为例）中**每一步数据是如何产生、流转、推理并驱动机械臂运动的**：

```text
[1] 浏览器点击 "▶ 启动闭环仿真"
    POST /v1/embodied/jobs {mode, task_id:"libero_spatial:0", init_state_idx:0, replan_steps:5, ...}
      │
      ▼
[2] EmbodiedSimManager._run_job() 启动独立后台线程：
    • 在 /dev/shm/omni_<job_id>/ 建立内存盘临时帧目录（零 SSD I/O）
    • 启动隔离进程 sim_worker.py (sim-venv, MUJOCO_GL=egl)
    • 启动流式编码子进程 _StreamingMp4Writer (PyAV libx264, 768×384 @ 20fps)
      │
      ▼
[3] 场景初始化 (reset)：
    EmbodiedSimManager ──stdin JSON──► sim_worker.py: {"type":"reset", "task_id":"libero_spatial:0", "init_state_idx":0}
      • OffScreenRenderEnv 加载官方 BDDL 与 3D 资产 → env.seed() → env.reset()
      • torch.load 读取官方 init_files → env.set_init_state(init_states[0])
      • 执行 10 步物理稳定等待：env.step([0,0,0,0,0,0,-1])
      • EGL 渲染 256×256 双相机 → [::-1, ::-1] 翻转 180° → 写入 /dev/shm/.../agentview.png & wrist.png
      • 读取 8 维状态 [eef_pos(3), quat2axisangle(eef_quat)(3), gripper_qpos(2)]
    sim_worker.py ──stdout JSON──► EmbodiedSimManager (含图片路径、state[8]、eef_xyz、gripper_width_m)
      │
      ▼
[4] 闭环主循环 (step = 0 .. ep_max_steps - 1)：
    ┌─► 判断本地动作队列 action_queue 是否为空（每执行 replan_steps=5 步触发一次重规划）：
    │   │
    │   ├─ [队列为空 → 触发本地 C++ Pi0.5 GPU 推理]
    │   │    EmbodiedSimManager 调用 daemon.predict_action(prompt, cameras=[agentview, wrist], state, steps=10)
    │   │      ──stdin JSON──► omni_chat_daemon.cc::ProcessPredictAction()
    │   │        → Pi05Executor::PredictAction()
    │   │           ① ImagePreprocessor::LoadImage 从 /dev/shm 读取两张 PNG → resize_with_pad(224×224)
    │   │           ② MEAN_STD 归一化 8 维状态 → 补零至 32 维 → 256-bin 离散化拼 Prompt → PaliGemma BPE 分词
    │   │           ③ CUDA Graph 1 (vision_plans[2]): 27L SigLIP + mm.linear (9.6 ms)
    │   │           ④ CUDA Graph 2 (prefix_plans): 18L PaliGemma 双向 Prefix 写入 18L 共享 KV (60.5 ms)
    │   │           ⑤ CUDA Graph 3 (expert_plans[10]): 10 步 × 18L Gemma-300M adaRMS 流匹配去噪 (53.4 ms)
    │   │           ⑥ MEAN_STD 反归一化并截取前 7 维 → actions[50][7]
    │   │      ──stdout JSON ("type":"action_done")──► EmbodiedSimManager
    │   │    将 actions[0 : replan_steps] (前 5 步 7-DoF 动作) 压入 action_queue
    │   │
    │   ├─ [弹出队首 1 步动作 → 驱动物理引擎]
    │   │    act = action_queue.popleft()  # [dx, dy, dz, drx, dry, drz, gripper]
    │   │    EmbodiedSimManager ──stdin JSON──► sim_worker.py: {"type":"step", "action": act}
    │   │      • robosuite OSC_POSE 操作空间阻抗控制器将 6-DoF 增量位姿转为 7 关节力矩
    │   │      • 夹爪控制器按 act[6] (<0 张开 / >0 闭合) 驱动 Panda 双指
    │   │      • MuJoCo 执行刚体动力学与接触摩擦积分，更新机械臂与黑碗/瓷盘物理位姿
    │   │      • EGL 渲染最新双视角图像写回 /dev/shm，调用 env.check_success() 检查 BDDL 目标谓词
    │   │    sim_worker.py ──stdout JSON──► 返回最新 obs (含 is_success)
    │   │
    │   ├─ [可视化合成、实时推流与录像]
    │   │    • _compose_dashboard_frame() 将双视角 PNG + XY 实际蓝轨 + 未来绿轨 + 夹爪条合成为 768×384 帧
    │   │    • 写入 _StreamingMp4Writer stdin → PyAV 实时编码 H.264 MP4（恒定内存）
    │   │    • 每 3 步或成功帧写入 <job_id>_live.jpg，前端 embodied_sim.js 每 550ms 轮询刷新画面与进度条
    │   │
    │   └─ 若 is_success == True：追加 14 帧绿标成功画面 → 提前结束本 Episode，汇总 KPI 与 MP4 URL！
```

### 5.6 全 4 大套组真机闭环验收数据汇总（DGX Spark / GB10）

在 `omni_server.py` + `omni_chat_daemon` + 官方 LIBERO 全链路下横跨全部 4 大套组实测结果：

| 官方任务 ID | 套组 | 任务指令 | 结果 | 完成步数 | 平均 Chunk 推理 |
| --- | --- | --- | :---: | ---: | ---: |
| `libero_spatial:0` | `libero_spatial` | pick up the black bowl between the plate and the ramekin and place it on the plate | **SUCCESS** | **81 / 220** | 159.2 ms（含首帧图捕获） |
| `libero_object:0` | `libero_object` | pick up the alphabet soup and place it in the basket | **SUCCESS** | **151 / 280** | **133.1 ms** |
| `libero_goal:0` | `libero_goal` | open the middle drawer of the cabinet | **SUCCESS** | **133 / 300** | **134.4 ms** |
| `libero_10:0` | `libero_10`（长程双物） | put both the alphabet soup and the tomato sauce in the basket | **SUCCESS** | **239 / 520** | **135.8 ms** |
| **合计** | **4 套组** | **端到端总耗时 39.75 s，MP4 1.71 MB** | **4/4 (100.0%)** | — | **稳态 ~134 ms (`35.6 Hz` @ `replan=5`)** |

---

## 六、复现与验证命令速查

```bash
# 1. 离线转换 HuggingFace/LeRobot pi05-libero 权重为单文件自包含 BF16 GGUF
source /home/wangyh/workspace/MultimodalModels/.venv/bin/activate
python tools/convert_pi05_libero_to_gguf.py

# 2. 全量清理编译与 Pi0.5-LIBERO 端到端 C++ 测试（输出 output/pi05_libero_trajectory.avi）
cd ~/workspace/Omni-Runtime
bazel clean
./script/build.sh
./script/run_test.sh --target //example:pi05_libero_test --test-output all

# 3. 算子双后端（CUDA + OpenCL）单测与纯非 CUDA 编译验证
./script/run_test.sh --target //Omni-Runtime/kernels/ops/elementwise:elementwise_test --test-output errors
./script/run_test.sh --target //Omni-Runtime/kernels/ops/norm:norm_test --test-output errors
./script/run_test.sh --target //Omni-Runtime/kernels/ops/attention:attention_test --test-output errors
bazel build --define=enable_cuda=false //Omni-Runtime/kernels:opencl_dispatcher //Omni-Runtime/kernels:kernel_api

# 4. 启动 Web Workbench 与官方 LIBERO 物理闭环仿真（访问 http://127.0.0.1:8081/ -> 左侧「🤖 具身」）
./script/run_chat.sh --model pi05-libero --port 8081
```
