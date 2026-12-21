# Alpamayo2-Edge 模型部署、性能优化与评估系统技术指南

本文档系统记录 **NVIDIA Alpamayo2-Edge**（2.65B BF16 推理型自动驾驶 VLA 模型）在 **Omni-Runtime** 推理框架（验证平台：NVIDIA DGX Spark / GB10，SM121，128 GiB LPDDR5X 统一内存，CUDA 13.0）上的完整支持方案，覆盖以下八个核心主题：

1. [Alpamayo2-Edge 模型架构](#一alpamayo2-edge-模型架构)
2. [模型涉及的全量算子清单（含 4 个新增双后端算子）](#二alpamayo2-edge-模型涉及的全量算子)
3. [结合实例详解输入与输出含义](#三结合实例详解输入与输出含义)
4. [端到端推理流程与智能驾驶场景应用方式](#四端到端推理流程与智能驾驶场景应用方式)
5. [Omni-Runtime 工程中一步步完成模型部署的全过程](#五omni-runtime-工程中一步步完成模型部署的全过程)
6. [部署过程中的核心性能优化手段、源码原理与实测收益](#六部署过程中的核心性能优化手段源码原理与实测收益)
7. [NVIDIA 官方性能指标评估体系](#七nvidia-官方-alpamayo2-edge-性能指标评估体系)
8. [Omni-Runtime VLA 评估系统搭建详解、数据集剖析、参数释义与 App 实战](#八omni-runtime-vla-评估系统搭建详解数据集剖析参数释义与-app-实战)

---

## 一、Alpamayo2-Edge 模型架构

**NVIDIA Alpamayo2-Edge** 是面向端侧/车端（如 NVIDIA DRIVE AGX Thor / GB10）设计的 **2.65B 参数推理型视觉-语言-动作（Vision-Language-Action, VLA）大模型**。它以 **Cosmos3-Edge**（基于 Nemotron 风格主干）作为多模态推理基座，并耦合一个轻量级的 **流匹配动作专家（Flow-Matching Action Expert）**，在一次推理中同时输出 **驾驶因果思维链（Chain-of-Causation, CoT）** 与 **未来 6.4 秒 64 路点 3D 轨迹**，同时保持通用驾驶场景自由视觉问答（VQA）能力。

### 1.1 整体参数规模与权重分布

原始 HuggingFace checkpoint（`nvidia/Alpamayo2-Edge`）全部为 **BF16** 精度，共 **907 个张量**；经 [convert_alpamayo2_edge_to_gguf.py](../tools/convert_alpamayo2_edge_to_gguf.py) 无损导出为单文件 `Alpamayo2-Edge-BF16.gguf`（**4.95 GiB**，同时包含 Vision、Projector、VLM、Action Expert 与 GPT-2 BPE 分词器/动作空间元数据）：

| 子模块 | 参数量 | 层数 | 核心结构与关键超参数 | 权重精度 |
| --- | ---: | ---: | --- | --- |
| **SigLIP2 视觉编码器** | ~0.41 B | 27 | `hidden=1152`, 16 heads × `head_dim=72`, `FFN=4304`, `patch_size=16`, `num_patches=256 (16×16)`, `gelu_pytorch_tanh` | BF16 |
| **Pre-Shuffle 2×2 PatchMerger** | ~0.08 B | 2 | 先对每个 `1152` 维 patch 做 `LayerNorm`，再 `2×2` 拼接为 `4608 → 11520 (Exact GELU) → 2048` | BF16 |
| **Cosmos3-Edge 语言主干（VLM）** | ~1.96 B | 28 | `hidden=2048`, GQA `16Q/8KV`, `head_dim=128`, `FFN=9216` (**ReLU² 非门控两矩阵 MLP**), 3D 交错 M-RoPE `[24,20,20]`, `rope_theta=1e8`, `vocab=135168`, `max_ctx=131072` | BF16 |
| **Flow-Matching Action Expert** | ~0.20 B | 28 | `PerWaypointActionInProjV2` (`num_fourier_feats=20`, `max_freq=100.0`) + 28L 窄隐层 Transformer (`hidden=512`, `FFN=3840`, `ReLU²`, **共享 VLM 28 层 KV Cache `16Q/8KV×128`**, 非因果注意力) + `Linear(512→2)` | BF16 |
| **合计** | **2.65 B** | — | **907 个张量，GGUF 文件体积 4.95 GiB，运行时峰值显存 6.28 GiB** | **BF16** |

### 1.2 端到端数据流架构图

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ 输入侧：6 相机 22 帧 RGB 图像  +  20 帧自车历史位姿 (t=-1.9s..0s)  +  自然语言导航指令   │
└──────────────┬─────────────────────────────────────────┬───────────────────────────────┘
               │ (逐帧 SmartResize + 2x2 Block-Major)     │ (DeltaTrajectoryTokenizer)
               ▼                                         ▼
┌────────────────────────────────────┐    ┌──────────────────────────────────────────────┐
│  1. SigLIP2 Vision Encoder (27L)   │    │ 文本 + 57 离散历史轨迹 Token + <|image_pad|> │
│  HwcPatchPreprocess (uint8→BF16)   │    │ + 3D Interleaved M-RoPE position_ids [3, L]  │
│  → Linear(768→1152) + Bias         │    └──────────────────────┬───────────────────────┘
│  → AntialiasPositionEmbedding      │                           │
│  → 27× [LN→QKV MHA(16×72)→Add      │                           ▼
│         →LN→FFN(1152→4304→1152)→Add]│             ┌────────────────────────────┐
│  → post_ln → mm.norm (Pre-Shuffle) │             │ token_embd.weight Lookup   │
│  → 2×2 Merge: 4608→11520→2048      │────────────▶│ + Scatter 22 帧视觉嵌入     │
└────────────────────────────────────┘             └─────────────┬──────────────┘
                                                                 │
                                                                 ▼
                                         ┌───────────────────────────────────────────────┐
                                         │  2. Cosmos3-Edge VLM Backbone (28L, Causal)   │
                                         │  RmsNorm → GQA(16Q/8KV, d=128) + M-RoPE       │
                                         │  → ResidualRmsNorm → ReLU² MLP(2048→9216→2048)│
                                         │  (1) Prefill: 填充 28 层 KV Cache [0, L_p)     │
                                         │  (2) CoT Decode: 掩码轨迹词表，生成因果推理    │
                                         │      直到产出 <|traj_future_start|>(135084)   │
                                         │      并将其提交写入 KV Cache [0, L_prefix)     │
                                         └───────────────┬───────────────────┬───────────┘
                                                         │ CoT 文本输出       │ 共享 28 层 KV Cache
                                                         ▼                   │ (长度 L_prefix)
                                               "Chain-of-Causation"          ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  3. Flow-Matching Action Expert (28L, Non-Causal, 10 步欧拉积分 t = 0.0 → 1.0, dt=0.1)  │
│  初值 x_0 ~ N(0, I) * diffusion_temperature, 形状 [64, 2]                              │
│  每步 t:                                                                               │
│    FourierActionEmbed(x_t, t) [64, 60] → PerWaypointActionInProjV2 MLP [64, 512]       │
│    → 28× [RmsNorm → Q/K/V(512→2048/1024/1024) → M-RoPE → 追加写 KV[L_prefix..+64)       │
│           → Non-Causal GQA Attention(对全部 L_prefix+64 个 KV) → ResidualRmsNorm        │
│           → ReLU² MLP(512→3840→512) → Add]                                             │
│    → RmsNorm → Linear(512→2)+Bias 得到速度场 v_θ(x_t, t)                                │
│    → FlowStep: x_{t+dt} = x_t + dt * v_θ(x_t, t)                                       │
└────────────────────────────────────────────┬───────────────────────────────────────────┘
                                             │ 64 步归一化动作 (a_k, κ_k) [64, 2]
                                             ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  4. UnicycleAccelCurvatureCourseActionSpace (CPU FP64 精密运动学积分)                   │
│  Tikhonov 二阶平滑求解初速 v_0 & 航迹偏置 course_0 → 反归一化 (a_k, κ_k)                 │
│  → 梯形积分位置 (x_k, y_k, z_0) + slip_gradient(0.0025) 侧偏角修正车身偏航矩阵 R_k      │
└────────────────────────────────────────────┬───────────────────────────────────────────┘
                                             ▼
                        64 个未来 3D 路点 (t = 0.1s ~ 6.4s, Δt = 0.1s)
```

### 1.3 四大核心架构特性详解

#### 1. SigLIP2 视觉编码器与 Pre-Shuffle 2×2 PatchMerger
与 Qwen-VL 系列先拼 2×2 再做归一化不同，`Cosmos3EdgePatchMerger` 在 [alpamayo.yaml](../Omni-Runtime/models/alpamayo/graphs/alpamayo2_edge/alpamayo.yaml) 中采用 **Pre-Shuffle LayerNorm**：
- 输入 RGB 图像在 `HwcPatchPreprocess` 阶段即被直接组织为 **2×2 Block-Major HWC** 排列（相邻的 $2\times 2$ 个 $16\times 16$ patch 在显存中连续存放），单 patch 维度为 $16 \times 16 \times 3 = 768$。
- 经过 `v.patch_embd`（`768 → 1152`）后，通过 `AntialiasPositionEmbedding` 将 `16×16` 位置编码表做抗锯齿双线性插值并按 block-major 顺序直接加到每个 patch。
- 经 27 层非因果 MHA（16 heads × `head_dim=72`）和 `v.post_ln` 后，先以 **每 patch `1152` 维**执行 `mm.norm`（`LayerNorm`），再因为显存已是 2×2 block-major 排布，**零拷贝**直接把连续 4 行视作 `merged_tokens = v_tokens / 4` 行、`merged_hidden = 4608` 维输入 `mm.0`（`4608 → 11520`）→ 精确 GELU → `mm.2`（`11520 → 2048`）。

#### 2. Cosmos3-Edge 语言主干（Nemotron 风格 ReLU² + 轨迹扩展词表）
- **Squared-ReLU（`ReLU²`）两矩阵 MLP**：与常见 LLaMA/Qwen 的三矩阵 SwiGLU（`gate_proj` + `up_proj` + `down_proj`）不同，Alpamayo2-Edge 的 VLM（28 层）与 Action Expert（28 层）全部使用非门控两矩阵结构：
  $$\text{MLP}(x) = W_{\text{down}}\cdot \left(\max(0, W_{\text{up}} x)\right)^2$$
  在保证稀疏激活表达力的同时，MLP 权重访存与矩阵乘减少 1/3，极适合车端与端侧带宽受限设备。
- **3D 交错 M-RoPE**：`mrope_section = [24, 20, 20]`（$24+20+20 = 64 = \text{head\_dim}/2$），基频 `rope_theta = 100,000,000`，支持文本 1D 位置与多相机 2D 空间网格位置统一编码。
- **混合语义-轨迹扩展词表（`vocab_size = 135,168`）**：
  - `0..131,071`：GPT-2 字节级 BPE 文本词表及多模态控制 token（`bos=1`, `eos=11`, `image_token=19`, `vision_start=20`, `vision_end=21`）；
  - `131,072..132,071`：1,000 个离散历史位姿增量 bin（`history_id0 = 131072`）；
  - `132,072..135,071`：3,000 个离散未来动作 bin（`future_id0 = 132072`，用于训练协同监督，**推理 CoT 阶段被强制掩码**）；
  - 轨迹结构锚点：`history_start=135077`, `history_end=135079`, `future_start=135084`（触发动作专家的关键锚点）, `future_end=135086`, `history_pad=135087`, `future_pad=135088`。

#### 3. 共享 KV Cache 的非因果 Flow-Matching Action Expert
- **异构隐层 + 同构注意力几何**：Action Expert 隐藏维仅 `512`（为 VLM `2048` 的 1/4），但层数（`28`）、注意力头数（`16Q / 8KV`）与单头维（`head_dim = 128`）与 VLM **完全一致**（[weight_schema.cc](../Omni-Runtime/models/alpamayo/weight_schema.cc) 启动时强校验该约束）。
- **KV Cache 零拷贝共享**：Action Expert 直接读取 VLM 在 Prefill + CoT 阶段写入的 `[0, prefix_length)` KV Cache，并将自身 64 个路点 token 经 M-RoPE 旋转后的 K/V 写入紧随其后的 `[prefix_length, prefix_length + 64)` 槽位，然后以 `is_causal = false` 执行全双向注意力——既能无损关注全部 22 帧视觉与 CoT 因果推理，又能让 64 个未来路点相互全局协同去噪。
- **PerWaypointActionInProjV2 傅里叶输入编码**：对每个路点当前的 2 维动作 $(a_i, \kappa_i)$ 与标量时间 $t$（共 3 通道）分别用 10 个对数等比频率 $f_j \in [1, 100]$ 编码为 20 维 $\sqrt{2}[\sin(2\pi f_j v), \cos(2\pi f_j v)]$，拼成 60 维特征，再经 3 层线性投影（`60→512→512→512`，中间穿插 `SiLU` 与 `RmsNorm`，末端接 `LayerNorm`）进入 28 层 Transformer。

#### 4. Unicycle Course-Heading 运动学动作空间
由 [action_space.cc](../Omni-Runtime/models/alpamayo/action_space.cc) 实现，精准对齐官方 `UnicycleAccelCurvatureCourseActionSpace`：
1. **初速 $v_0$ 的 Tikhonov 二阶平滑求解**：对 20 帧历史位姿解耦偏航角并构建正规方程，最小化梯形速度积分残差 + 二阶差分平滑项（`v_lambda = 1e-6`, `v_ridge = 1e-4`），取出 $t=0$ 时刻平滑速度 $v_0$，抗 GPS/定位高频抖动。
2. **航迹角偏置 `course_rad`**：由最后两帧历史位移与车身偏航计算后轴运动方向与车身纵轴夹角（超 `0.05 rad` 归零，车速在 `[0.5, 1.0] m/s` 间线性渐隐，低速防止除零抖动）。
3. **反归一化与运动学积分**（$\Delta t = 0.1\text{ s}$，$i = 0 \dots 63$）：
   $$a_i = \hat{a}_i \cdot 0.68104267 + 0.029026947 \quad (\text{物理边界 } [-9.8, 9.8]\ \text{m/s}^2)$$
   $$\kappa_i = \hat{\kappa}_i \cdot 0.02614828 + 0.0002692168 \quad (\text{物理边界 } [-0.33, 0.33]\ \text{m}^{-1})$$
   $$v_{i+1} = v_i + a_i \Delta t, \qquad \theta_{i+1} = \theta_i + \kappa_i v_i \Delta t + \frac{1}{2}\kappa_i a_i \Delta t^2$$
   $$x_{i+1} = x_i + \frac{\Delta t}{2}\left(v_i\cos\theta_i + v_{i+1}\cos\theta_{i+1}\right), \qquad y_{i+1} = y_i + \frac{\Delta t}{2}\left(v_i\sin\theta_i + v_{i+1}\sin\theta_{i+1}\right)$$
4. **后轴侧偏角修正车身朝向**：通过中心差分求角速度 $\dot{\theta}_i$ 与侧向加速度 $a_{\text{lat},i} = v_i \dot{\theta}_i$，按 `slip_gradient = 0.0025 rad/(m/s²)` 修正输出旋转矩阵的偏航角 $\psi_i = \theta_i - \theta_0 + 0.0025 \cdot (a_{\text{lat},i} - a_{\text{lat},0})$，$z$ 保持 $t_0$ 高度不变。

---

## 二、Alpamayo2-Edge 模型涉及的全量算子

解析 [alpamayo.yaml](../Omni-Runtime/models/alpamayo/graphs/alpamayo2_edge/alpamayo.yaml) 可知，整个模型计算图（`vision` + `embedding` + `language` + `batched_language` + `expert` 五段）共使用 **22 种独立算子**（其中 **16 种直接复用** Omni-Runtime 现有四层多后端算子库，**6 种为 Alpamayo2-Edge 专项新增**的 CUDA/OpenCL 双后端高性能算子），外加 **4 处 `parallel` 并行 QKV 投影块**（Vision、Language、Batched Language 与 Expert 层）。

### 2.1 全量 22 种 YAML 算子总览表

| 算子类别 | YAML `op` 名称 | 出现阶段（YAML 声明次数） | 典型张量形状 / 运算定义 | 来源 | 算子实现位置 |
| --- | --- | --- | --- | :---: | --- |
| **视觉前端** | `HwcPatchPreprocess` | `vision` (1) | `uint8[B,H,W,3]` → `BF16[B·N_p, 768]`，支持多帧 `batch_count` + 2×2 block-major + `(p-127.5)/127.5` | **新增** | [hwc_patch_preprocess_kernel/](../Omni-Runtime/kernels/ops/vision/hwc_patch_preprocess_kernel) |
| **视觉前端** | `AntialiasPositionEmbedding` | `vision` (1) | `[B·N_p, 1152]` + 抗锯齿双线性插值 `[256, 1152]` → `[B·N_p, 1152]`（支持多帧 `batch_count`） | **新增** | [antialias_pos_embed_kernel/](../Omni-Runtime/kernels/ops/vision/antialias_pos_embed_kernel) |
| **词表嵌入** | `Embedding` | `embedding` (1), `batched_language` (1) | `int32[T]` 查表 `token_embd[135168, 2048]` → `BF16[T, 2048]` | 复用 | [embedding_kernel/](../Omni-Runtime/kernels/ops/memory/embedding_kernel) |
| **草稿特征采集** | `DSpineTapCopy` | `language` (1) | 按 `when: is_tapped` 在第 `[1,7,13,19,25]` 层输出后采集特征供 `Alpamayo2-Edge-DFlash2` 使用 | 复用 | [dspine_kernel/](../Omni-Runtime/kernels/ops/speculative/dspine_kernel) |
| **归一化** | `LayerNorm` | `vision` (4), `expert` (1) | 标准均值方差归一化 + 仿射缩放/偏置（$\epsilon=10^{-6}/10^{-5}$） | 复用 | [layernorm_kernel/](../Omni-Runtime/kernels/ops/norm/layernorm_kernel) |
| **归一化** | `RmsNorm` | `language` (2), `batched_language` (2), `expert` (4) | 均方根归一化 $x / \sqrt{\text{mean}(x^2)+\epsilon}\odot w$ | 复用 | [layernorm_kernel/](../Omni-Runtime/kernels/ops/norm/layernorm_kernel) |
| **归一化融合** | `ResidualRmsNorm` | `language` (1), `batched_language` (1), `expert` (1) | 融合残差加与 RMSNorm：`h ← x + res; out ← RMSNorm(h)` | 复用 | [layernorm_kernel/](../Omni-Runtime/kernels/ops/norm/layernorm_kernel) |
| **线性投影** | `Linear` | `vision` (10), `language` (7), `batched_language` (7), `expert` (9) | $Y = X W^T (+ b)$；Prefill/批处理走 cuBLASLt，Decode 走 SM120 Blackwell GEMV | 复用+特化 | [matmul_kernel/](../Omni-Runtime/kernels/ops/linear/matmul_kernel) |
| **并行投影** | `parallel` (`Linear`×3) | `vision` (1), `language` (1), `batched_language` (1), `expert` (1) | 融合同输入 `Q/K/V` 三路并行投影（Decode 走 `ParallelGemvImpl`，多行 BF16 展开走 cuBLASLt） | 复用+特化 | [matmul_cuda_runtime.h](../Omni-Runtime/kernels/ops/linear/matmul_kernel/matmul_cuda_runtime.h) |
| **偏置加法** | `Bias` | `expert` (2) | `expert.in.0.bias` (`[64,512]`) 与 `expert.out.bias` (`[64,2]`) 逐行加偏置 | 复用 | [vision_encoder_kernel/](../Omni-Runtime/kernels/ops/vision/vision_encoder_kernel) |
| **元素级加法** | `Add` | `vision` (2), `language` (1), `batched_language` (1), `expert` (1) | 残差相加 `output = lhs + rhs` | 复用 | [add_kernel/](../Omni-Runtime/kernels/ops/elementwise/add_kernel) |
| **位置编码** | `MultiAxisRope` | `language` (1), `batched_language` (1), `expert` (1) | 3D 交错 M-RoPE `[24, 20, 20]`，`rope_theta = 1e8` | 复用 | [mrope_kernel/](../Omni-Runtime/kernels/ops/position/mrope_kernel) |
| **缓存写入** | `StoreKvCache` | `language` (1), `expert` (1) | 将旋转后的 K/V 写入 28 层 KV Cache（支持设备端动态 `cache_position` 指针） | 复用 | [kv_cache_kernel/](../Omni-Runtime/kernels/ops/memory/kv_cache_kernel) |
| **注意力** | `Attention` | `vision` (1), `language` (1), `expert` (1) | Vision 多帧非因果 MHA (`d=72`, `batch_count`)；VLM 因果 GQA；Expert 动态 `cache_position` 非因果共享 KV GQA | 复用+增强 | [gqa_attention_kernel/](../Omni-Runtime/kernels/ops/attention/gqa_attention_kernel) & [flash_attention_v4_kernel/](../Omni-Runtime/kernels/ops/attention/flash_attention_v4_kernel) |
| **共享前缀批注意力** | `BatchedPrefixAttention` | `batched_language` (1) | 写入各候选独立后缀 KV 并对 `[shared_prefix + suffix[b]]` 执行 4-warp 向量化在线 Softmax GQA | **新增** | [batched_prefix_attention_kernel/](../Omni-Runtime/kernels/ops/attention/batched_prefix_attention_kernel) |
| **视觉激活** | `GeluBias` | `vision` (2) | ViT FFN 使用 tanh 近似 GELU (`is_approximate=true`)；Projector 使用精确 erf GELU (`false`) | 复用 | [vision_encoder_kernel/](../Omni-Runtime/kernels/ops/vision/vision_encoder_kernel) |
| **MLP 激活** | `Relu2` | `language` (1), `batched_language` (1), `expert` (1) | Squared ReLU：$y = \max(x, 0)^2$，用于全部 56 层 VLM/Expert MLP | **新增** | [relu2_kernel/](../Omni-Runtime/kernels/ops/elementwise/relu2_kernel) |
| **专家输入激活** | `HyperConnectionSiluScale` | `expert` (2) | `scale_factor=1.0` 时等价于原地 `SiLU(x) = x · σ(x)`（用于 `PerWaypointActionInProjV2`） | 复用 | [hyper_connection_kernel/](../Omni-Runtime/kernels/ops/norm/hyper_connection_kernel) |
| **流匹配特征** | `FourierActionEmbed` | `expert` (1) | `[64, 2] + scalar t` → `[64, 60]` 对数频率正余弦特征编码 | **新增** | [fourier_action_embed_kernel/](../Omni-Runtime/kernels/ops/elementwise/fourier_action_embed_kernel) |
| **流匹配积分** | `FlowStep` | `expert` (1) | 原地欧拉步：`state ← state + dt * velocity`（`dt = 1/steps`） | 复用 | [flow_step_kernel/](../Omni-Runtime/kernels/ops/elementwise/flow_step_kernel) |
| **GPU 掩码 Top-P 采样** | `MaskedTopPSample` | `batched_language` (1) | GPU 端原地屏蔽轨迹词表/EOS、Top-64 Nucleus Top-P + Philox PRNG 采样并步进 `positions`/`suffix_step` | **新增** | [masked_top_p_sample_kernel/](../Omni-Runtime/kernels/ops/elementwise/masked_top_p_sample_kernel) |
| **采样与步进** | `Argmax` / `AdvanceSequence` | `language` (各 1) | 135,168 维 logits GPU 端 Argmax；Decode 阶段设备端原地递增位置与 KV 游标 | 复用 | [argmax_kernel/](../Omni-Runtime/kernels/ops/elementwise/argmax_kernel) & [kv_cache_kernel/](../Omni-Runtime/kernels/ops/memory/kv_cache_kernel) |

*(注：`Alpamayo2-Edge-DFlash2` 5 层草稿模型另复用了 [speculative/](../Omni-Runtime/kernels/ops/speculative) 家族中的 `DSpineFillBlockIds`、`DSpineContextRopeCache`、`DFlashGroupedConv`、`DSpineDraftAttention` 与 `DFlash2CandidateSelect` 算子。)*

### 2.2 六个新增双后端算子设计要点

所有新增算子均严格按照四层算子库模板（参考 [adarms_kernel/](../Omni-Runtime/kernels/ops/norm/adarms_kernel)）构建，提供 CUDA + OpenCL 双后端实现并完成三层注册：

1. **`HwcPatchPreprocess`**（[hwc_patch_preprocess_kernel.cuh](../Omni-Runtime/kernels/ops/vision/hwc_patch_preprocess_kernel/hwc_patch_preprocess_kernel.cuh)）
   - **背景**：SigLIP2 期望每个 patch 内像素呈 `HWC` 排布且按 `2×2` 合并块（block-major）组织，归一化公式为 $(p - 127.5) / 127.5$（即 `rescale=1/255, mean=0.5, std=0.5`）。
   - **做法**：单次 GPU 遍历把 `uint8[B, H, W, 3]`（通过 `blockIdx.y` 支持多帧批处理）直接重排并归一化为 `BF16[B * grid_h * grid_w, 768]`，省去后续 Merger 前的显存重排（Pre-Shuffle 零拷贝衔接）。
2. **`AntialiasPositionEmbedding`**（[antialias_pos_embed_kernel.cuh](../Omni-Runtime/kernels/ops/vision/antialias_pos_embed_kernel/antialias_pos_embed_kernel.cuh)）
   - **背景**：Cosmos3-Edge 视觉编码器使用 PyTorch `F.interpolate(..., mode='bilinear', align_corners=False, antialias=True)` 动态缩放 `16×16` 位置编码表。
   - **做法**：精准复现 PyTorch 抗锯齿三角核支撑域 `support = max(scale, 1.0)`、`inv_scale = min(1/scale, 1.0)` 与归一化权重，在同一 kernel 中直接按 block-major 与多帧 `blockIdx.y` 融合 `input + rounded_pos`。
3. **`Relu2`**（[relu2_kernel.cuh](../Omni-Runtime/kernels/ops/elementwise/relu2_kernel/relu2_kernel.cuh)）
   - **背景**：Nemotron / Cosmos3-Edge 全部 28 层 VLM + 28 层 Expert 均使用 $y = \max(x, 0)^2$ 替代 SwiGLU。
   - **做法**：提供 `Relu2VectorizedImpl` 128-bit `uint4` 向量化实现（每线程一次访存处理 8 个 BF16/FP16 或 4 个 FP32）。
4. **`FourierActionEmbed`**（[fourier_action_embed_kernel.cuh](../Omni-Runtime/kernels/ops/elementwise/fourier_action_embed_kernel/fourier_action_embed_kernel.cuh)）
   - **背景**：避免每步扩散回 CPU 计算傅里叶特征打断整图 CUDA Graph 捕获。
   - **做法**：在 GPU 上利用 `__sincosf` 将 `action[64, 2]` 和标量 `timestep` 直接编码为 `output[64, 60]`，让全部 10 步扩散（280 层）全程驻留设备端。
5. **`BatchedPrefixAttention`**（[batched_prefix_attention_kernel.cuh](../Omni-Runtime/kernels/ops/attention/batched_prefix_attention_kernel/batched_prefix_attention_kernel.cuh)）
   - **背景**：`K = 6` 多候选 CoT 解码共享 ~3,000 token 只读前缀 KV，若按 `batch = 1` 串行解码会把 3.92 GB VLM 权重重复读 6 遍。
   - **做法**：先由 `StoreSuffixKvImpl` 将 6 条候选的新 K/V 写入各自独立短后缀槽 `[K, max_suffix, kv_size]`，再由 4-warp `BatchedPrefixAttentionImpl` 动态读取设备端 `*prefix_length_ptr` 和 `*suffix_step`，一次完成对共享前缀 + 独立后缀的在线 Softmax GQA。
6. **`MaskedTopPSample`**（[masked_top_p_sample_kernel.cuh](../Omni-Runtime/kernels/ops/elementwise/masked_top_p_sample_kernel/masked_top_p_sample_kernel.cuh)）
   - **背景**：随机多候选采样时把 `[K, 135168]` BF16 logits 拷回 CPU 掩码和排序会引入显著 D2H 与 CPU 延迟。
   - **做法**：单 CTA 256 线程在 GPU 原地屏蔽 `eos` 与 4,000 个离散轨迹 Token，完成全局 `sum_exp` + Top-64 Nucleus Top-P + 无状态哈希 PRNG 采样，并在同一 kernel 内原地递增 `positions` 与 `suffix_step`，每步仅需回传 `K × 4` 字节 Token ID。

---

## 三、结合实例详解输入与输出含义

本节以 [alpamayo2_edge_test.cc](../example/alpamayo2_edge_test.cc) 中的 **8.0 m/s 匀速直道巡航实例**（以及 [vla_eval.py](../app/vla_eval.py) 中的 `builtin_right_turn_30m` 弯道实例）为例，逐项拆解 Alpamayo2-Edge 的输入数据结构与输出物理含义。

### 3.1 输入 1：六相机 22 帧多视角时序图像（`camera_frames`）

轨迹预测模式下，模型在查询时刻 $t_0$ 接收 **6 个车身相机、共 22 帧 RGB 图像**，不同相机按重要程度分配不同的历史采样帧数与分辨率像素预算（见 [executor.cc](../Omni-Runtime/models/alpamayo/executor.cc) 与 [processor.cc](../Omni-Runtime/models/alpamayo/processor.cc)）：

| `camera_id` | 相机名称（Prompt 标签） | 典型安装偏航角 | 采样时间戳（相对 $t_0$） | 帧数 | 像素预算 `[min, max]` | `512×320` 经 `SmartResize` 后 | 单帧合并 Token 数 | 小计 Token |
| :---: | --- | ---: | --- | :---: | --- | :---: | ---: | ---: |
| `0` | `Front left camera` | `+60°` (`+1.05 rad`) | `-1.0s, -0.1s, 0.0s` | 3 | `[81920, 98304]`（半预算） | `384×224` (`24×14` patches) | `12×7 = 84` | 252 |
| `1` | `Front camera`（前广角） | `0°` | `-2.0s, -1.0s, -0.5s, -0.1s, 0.0s` | 5 | `[163840, 196608]`（全预算） | `512×320` (`32×20` patches) | `16×10 = 160` | 800 |
| `2` | `Front right camera` | `-60°` (`-1.05 rad`) | `-1.0s, -0.1s, 0.0s` | 3 | `[81920, 98304]`（半预算） | `384×224` (`24×14` patches) | `12×7 = 84` | 252 |
| `3` | `Rear left camera` | `+135°` (`+2.35 rad`) | `-1.0s, -0.1s, 0.0s` | 3 | `[81920, 98304]`（半预算） | `384×224` (`24×14` patches) | `12×7 = 84` | 252 |
| `5` | `Rear right camera` | `-135°` (`-2.35 rad`) | `-1.0s, -0.1s, 0.0s` | 3 | `[81920, 98304]`（半预算） | `384×224` (`24×14` patches) | `12×7 = 84` | 252 |
| `6` | `Front telephoto camera`（前长焦） | `0°` | `-2.0s, -1.0s, -0.5s, -0.1s, 0.0s` | 5 | `[163840, 196608]`（全预算） | `512×320` (`32×20` patches) | `16×10 = 160` | 800 |
| **合计** | **6 个环视+前向长焦相机** | — | 覆盖过去 2.0 秒动态环境 | **22** | 主前视 2× 周视 | 仅 **2 种**分辨率 | — | **2,608** |

> **关键设计理解**：
> - 前广角（`1`）和前长焦（`6`）决定远方红绿灯、前车加减速和路口拓扑，因此分配 **5 帧** + **全像素预算**（160 tok/帧）；四个侧/后相机负责盲区与切入车辆检测，分配 **3 帧** + **半像素预算**（84 tok/帧）。
> - `SmartResize` 按 `factor = patch_size × spatial_merge_size = 16 × 2 = 32` 对齐宽高，保证 2×2 Merger 无余数截断。

### 3.2 输入 2：20 帧历史自车位姿（`ego_history_poses`）与离散编码

- **坐标系定义**：右手自车坐标系（Ego Frame at $t_0$）——原点位于查询时刻 $t_0$ 的**后轴中心**，`+X` 指向车头前方、`+Y` 指向车身左侧、`+Z` 竖直向上。
- **数据格式**：20 个 [AlpamayoEgoPose](../Omni-Runtime/models/alpamayo/config_define.h)（对应 $t = -1.9\text{ s}, -1.8\text{ s}, \dots, 0.0\text{ s}$，固定间隔 $0.1\text{ s}$），每个包含三维平移 `xyz_m = [x, y, z]`（单位：米）与行主序 $3\times 3$ 旋转矩阵 `rotation`。
- **8.0 m/s 匀速直行实例**：
  - 第 0 帧（$t=-1.9\text{ s}$）：`xyz = [-15.2, 0.0, 0.0]`, `rot = I_3`
  - 第 18 帧（$t=-0.1\text{ s}$）：`xyz = [-0.8, 0.0, 0.0]`, `rot = I_3`
  - 第 19 帧（$t=0.0\text{ s}$）：`xyz = [0.0, 0.0, 0.0]`, `rot = I_3`
- **历史轨迹离散化（[DeltaTrajectoryTokenizer::EncodeHistory](../Omni-Runtime/models/alpamayo/action_space.cc)）**：
  - 计算相邻两帧的 19 组三维位移增量 $(\Delta x_k, \Delta y_k, \Delta z_k)$，按量程 `x,y ∈ [-4, 4] m`、`z ∈ [-10, 10] m` 线性映射到 `0..999` 共 1,000 个 bin，加上偏移 `history_id0 = 131072`，共产生 **$19 \times 3 = 57$ 个离散历史轨迹 Token**。
  - 在 `8.0 m/s` 直行实例中，每步 $(\Delta x, \Delta y, \Delta z) = (0.8, 0.0, 0.0)\text{ m}$：
    - $\Delta x = 0.8\text{ m} \Rightarrow \text{norm} = \frac{0.8 - (-4.0)}{8.0} = 0.6 \Rightarrow \text{bin} = \text{lround}(0.6 \times 999) = 599 \Rightarrow \text{token\_id} = 131671$
    - $\Delta y = 0.0\text{ m} \Rightarrow \text{norm} = 0.5 \Rightarrow \text{bin} = \text{lround}(499.5) = 500 \Rightarrow \text{token\_id} = 131572$
    - $\Delta z = 0.0\text{ m} \Rightarrow \text{norm} = 0.5 \Rightarrow \text{bin} = 500 \Rightarrow \text{token\_id} = 131572$
  - 因此 57 个历史轨迹 token 重复为 `[131671, 131572, 131572, ...]`，直接嵌入语言模型序列。

### 3.3 输入 3：导航指令、完整 Prompt 模板与 VQA 模式差异

在 [AlpamayoProcessor::PrepareTrajectoryPrompt](../Omni-Runtime/models/alpamayo/processor.cc) 中，上述 22 帧图像、57 个历史轨迹 token 与自然语言导航指令（如 `"Keep going straight"` 或 `"Turn right in 30m"`）被拼装为如下标准对话序列：

```text
<|im_start|>system
You are a driving assistant that generates safe and accurate actions.<|im_end|>
<|im_start|>user
Front left camera: <t=-1.0s><|vision_start|><|image_pad|>×84<|vision_end|><t=-0.1s>...<t=0.0s>...
Front camera: <t=-2.0s><|vision_start|><|image_pad|>×160<|vision_end|>...<t=0.0s>...
Front right camera: ...
Rear left camera: ...
Rear right camera: ...
Front telephoto camera: ...
<|traj_history_start|>[57 个 history_id0+bin token]<|traj_history_end|>
Navigation input is: Keep going straight
Your task: output the chain-of-thought reasoning of the driving process, then output the future trajectory.<|im_end|>
<|im_start|>assistant
<think></think>
```

- **为什么轨迹预测末尾必须预填 `<think></think>`？** 官方 checkpoint 的聊天模板默认开启思考模式，而 Alpamayo2-Edge 在驾驶轨迹任务上训练时约定：**先闭合空的 `<think></think>`，再紧接着直接输出 Chain-of-Causation 驾驶推理文本**。
- **与自由 VQA 模式（[PrepareGenerationPrompt](../Omni-Runtime/models/alpamayo/processor.cc)）的区别**：自由看图问答（如测试 `demo.jpeg` + `"Describe this scene briefly."`）**不**插入 `<|traj_history_*|>` 与导航文本，也不强行追加 `<think></think>`（模型可自行生成 `<think></think>A woman is sitting on sand`），官方多相机 VQA 支持 6 相机各 4 帧，Omni-Runtime 的 Web 对话页也支持单图直接问答。
- **3D M-RoPE 位置编码（[BuildMultimodalPositions](../Omni-Runtime/models/alpamayo/processor.cc)）**：每个纯文本/历史轨迹 token 三轴相同 $(p, p, p)$ 递增 `1`；每帧图像展开的 $H_m \times W_m$ 个 `<|image_pad|>` 赋予时间轴固定 $p$、空间轴 $(p + r, p + c)$，随后光标推进 $\max(H_m, W_m)$。

### 3.4 输出详解：CoT 推理、原始动作与 64 个 3D 路点

以上述 `8.0 m/s` 直行实例在 DGX Spark 上的实测输出（[AlpamayoTrajectoryResult](../Omni-Runtime/models/alpamayo/config_define.h)）为例：

| 输出字段 | 类型与维度 | 实例实测值 | 物理与业务含义 |
| --- | --- | --- | --- |
| `reasoning_text` | `std::string` | `<NOMINAL>` | 驾驶因果思维链（Chain-of-Causation）。`<NOMINAL>` 为官方训练词表中的正常畅通行驶标记；遇到前车减速、行人横穿、施工变道等长尾场景时会输出具体英文因果决策解释（如 `"Lead vehicle braking ahead, decelerate smoothly to maintain safe headway."`） |
| `initial_speed_mps` | `float` (m/s) | `8.00 m/s` | 由 20 帧历史位姿经 Tikhonov 平滑求解出的 $t_0$ 初速 $v_0$ |
| `initial_course_rad` | `float` (rad) | `0.0000 rad` | $t_0$ 时刻后轴航迹角与车身偏航角的初始夹角 |
| `sampled_actions` | `float[128]` (`64×2`) | 归一化 $(\hat{a}_k, \hat{\kappa}_k)$ | Action Expert 10 步欧拉流匹配直接去噪得到的 64 步归一化加速度与曲率；反归一化后对应每 0.1s 一步的纵向加速度 $a_k\ (\text{m/s}^2)$ 与路径曲率 $\kappa_k\ (\text{m}^{-1})$ |
| `predicted_waypoints` | `AlpamayoEgoPose[64]` | `t=0.1s: (0.80, 0.00, 0.00)` … `t=6.4s: (47.99, 1.04, 0.00)` | 未来 $0.1\text{ s} \sim 6.4\text{ s}$（步长 $0.1\text{ s}$）自车坐标系下的 64 个 3D 位姿，含位置 `(x, y, z)`（米）与经 `slip_gradient` 侧偏角修正的 $3\times 3$ 旋转矩阵（仅含绕 Z 轴偏航角 $\psi_k$） |

在弯道实例 `builtin_right_turn_30m`（$v_0 = 6.5\text{ m/s}$，$\kappa = -0.012\ \text{m}^{-1}$）中，最优候选轨迹在 $t = 1\text{ s}$ 误差仅 `0.037 m`、$t = 3\text{ s}$ 误差 `0.245 m`、前 5 秒平均位移误差 `minADE@5s = 0.356 m`，与恒曲率右转车道中心线紧密贴合。

---

## 四、端到端推理流程与智能驾驶场景应用方式

### 4.1 六阶段端到端推理流程

在 [AlpamayoExecutor::PredictTrajectoryMultiSample](../Omni-Runtime/models/alpamayo/executor.cc) 中，一次完整的 VLA 推理被组织为严格的六阶段流水线：

1. **阶段 1：多相机视觉预处理与编码（`EncodeImages`）**
   - 加载 22 帧 RGB 图像（支持 `image_path` 磁盘加载或内存 `rgb_pixels` 零 IO 直传）；
   - 按相机 ID 分配像素预算并调用 `SmartResize` 计算 32-对齐分辨率，若尺寸不同执行 CPU `ResizeRgbBicubic`；
   - 按 `(resized_width, resized_height)` 命中缓存的 Vision CUDA Graph（`GetOrBuildVisionPlan`），逐帧执行 `HwcPatchPreprocess → patch_embd → AntialiasPositionEmbedding → 27L SigLIP2 → 2×2 PatchMerger`，将 22 帧输出拼接为连续显存张量 `concatenated_embeddings [2608, 2048]`。
2. **阶段 2：多模态 Prompt 组装与嵌入融合（`PrepareTrajectoryPrompt` + `embedding_graph`）**
   - 将 20 帧历史位姿编码为 57 个离散历史轨迹 token，替换 `<|traj_history|>` 占位符，并将每个 `<|image_pad|>` 展开为对应帧的 `merged_tokens` 个占位符；
   - 构建 `[3, L_prompt]` 3D M-RoPE 位置数组；
   - 在 GPU 上执行 `token_embd` 查表后，按 `image_spans` 通过设备端 D2D `CopyFromBuffer` 将 22 帧视觉特征精确 Scatter 覆写到对应的 `<|image_pad|>` 隐藏状态区间。
3. **阶段 3：共享多模态 VLM Prefill（`RunPrefill`）**
   - 28 层 Cosmos3-Edge VLM 一次性处理全部 `~3,000` 个多模态 Token，将 K/V 写入 28 层 KV Cache `[0, prompt_len)`，输出首个采样 token 与 `prompt_end_logits` 快照（供多候选复用）。
4. **阶段 4：轨迹词表掩码的 CoT 自回归解码（`RunDecodeStep` + `mask_trajectory_logits`）**
   - 每次生成新 token 前，在 `logits` 中将 `eos_id`（`11`）、1,000 个历史轨迹 token（`131072..132071`）与 3,000 个未来离散轨迹 token（`132072..135071`）全部置为 $-\infty$，迫使模型仅产出自然语言 CoT 推理并在思考结束时自然预测 **`<|traj_future_start|>`（`135084`）**；
   - 当生成 `135084`（或达到 `max_cot_tokens` 上限强制注入 `135084`）时，再多执行一步 `RunDecodeStep` 将该锚点 token 正式提交入 28 层 KV Cache，使 KV Cache 有效长度推进至 `prefix_length`（涵盖完整视觉 + 历史位姿 + 导航 + CoT + 锚点）。
5. **阶段 5：10 步 GPU 流匹配动作专家去噪（`RunExpertDiffusion`）**
   - 构造 64 个路点的 3D M-RoPE 位置 `expert_rope_start + 0..63`；
   - 按 `seed` 采样初始高斯噪声 $x_0 \sim \mathcal{N}(0, I) \cdot \text{diffusion\_temperature}$（形状 `[64, 2]`）上传至 `expert_workspaces.action`；
   - 回放缓存的整图 Expert CUDA Graph（将 `step = 0..9`, $t = 0.0, 0.1, \dots, 0.9$, $\Delta t = 0.1$ 共 280 层串接在单个 ExecutionPlan 中），读回 128 个去噪动作值 $x_1$。
6. **阶段 6：Unicycle Course-Heading 运动学积分（`UnicycleActionSpace::ActionToTrajectory`）**
   - 在 CPU 以 `double`（FP64）精度求解 $v_0$ 与 `course_rad`，反归一化 64 步 $(a_k, \kappa_k)$ 并积分出最终 64 个 3D 路点与偏航旋转矩阵。

### 4.2 智能驾驶场景中的工程使用方法

在实际自动驾驶系统或闭环仿真中，**切忌把开环单次 6.4 秒预测直接从头跑到尾**，标准工程落地方案包含以下四个关键环节：

#### 1. 车端闭环滚动重规划（Receding-Horizon Planning，2~10 Hz）
- **为什么必须滚动重规划？** Unicycle 运动学经过双重积分，微小加速度/曲率偏差会随时间呈 $O(t^2)$ 累积（例如 $\Delta a = 0.2\ \text{m/s}^2$ 在 6.4s 末可累积 $\frac{1}{2}\Delta a \cdot t^2 \approx 4.1\text{ m}$），但在前 `0.1~1.0s` 内误差仅厘米级（实测 `1s ADE ≈ 0.03~0.08 m`）。
- **闭环接入方式**：每 `100~500 ms`（对应 `2~10 Hz` 控制周期）从车端环形缓冲池拉取最新的 6 相机 22 帧同步图像、定位模块（IMU+GNSS+轮速计融合）输出的最近 20 帧自车位姿（转换到当前 $t_0$ 自车系）以及高德/导航引擎下发的下一路口文本指令，执行一次 Alpamayo2-Edge 推理，**仅将前 0.5~1.5 秒高置信度轨迹段下发给下游 MPC / LQR 纵横向跟踪控制器**，下一个周期立即用新观测重新规划。

```text
[6 相机环视同步缓存] ─┐
[定位 20 帧滑动窗口] ─┼─▶ Omni-Runtime Alpamayo2-Edge (2~10 Hz)
[导航引擎文本指令]   ─┘          │
                                 ├─▶ CoT 因果推理 ──▶ 座舱 HUD 可视化 / 影子模式日志 / 事故归因
                                 └─▶ K=6 候选 64 路点轨迹
                                           │
                                           ▼
                       [下游安全护栏 Safety Shield]
                       • 物理边界校验 (|a|≤9.8, |κ|≤0.33, 侧向加速度 & Jerk)
                       • OCC / 激光雷达障碍物包络碰撞检测
                       • 高精地图 / 车道线约束打分 → 选出最优安全轨迹
                                           │
                                           ▼
                       [MPC / LQR 纵横向控制器] ──▶ 线控底盘 (油门/刹车/转向)
```

#### 2. 多候选采样（`K=6`）+ 下游安全护栏（Safety Shield）
- 真实驾驶场景存在天然多模态决策（如路口黄灯“通过 vs 刹停”、前方慢车“跟车 vs 变道”）。借助 Omni-Runtime 的共享 Prefill `PredictTrajectoryMultiSample`（`K=6`, `temperature=0.6`, `top_p=0.98`），可在一次视觉+Prefill 开销下同时输出 6 条多样化候选轨迹及其对应因果解释，交由确定性安全护栏结合激光雷达/OCC 占据栅格筛选零碰撞、舒适度最优的一条执行。

#### 3. 自由视觉问答（VQA）与人机共驾交互
- 在不触发 Action Expert 的情况下，可直接调用 `InferenceEngine::Generate`（或 OpenAI `/v1/chat/completions`）询问当前路况风险、交通标志含义、施工区域通行建议等。

#### 4. 对接 NVIDIA AlpaSim 闭环仿真
- 启动 `./script/run_chat.sh --model alpamayo2-edge --port 8080` 后，Omni-Runtime 会常驻暴露 `POST /v1/vla/predict_trajectory` HTTP 接口；AlpaSim 仿真器的远程策略客户端可在每个仿真步将 NuRec 渲染出的 6 相机帧、历史位姿和导航指令 POST 给该接口，直接完成零冷启动闭环仿真评测。

---

## 五、Omni-Runtime 工程中一步步完成模型部署的全过程

下面按实际工程开发顺序，完整复盘在 Omni-Runtime 中从零集成 Alpamayo2-Edge 的 6 个步骤。

### Step 1：离线 HuggingFace → 单文件 GGUF 权重转换
- **新增脚本**：[tools/convert_alpamayo2_edge_to_gguf.py](../tools/convert_alpamayo2_edge_to_gguf.py)
- **核心设计**：
  - 零 PyTorch 依赖（仅 `numpy` + `gguf` + Python 标准库），通过 `mmap` 零拷贝读取 safetensors 分片，支持 `BF16` 原始直通与 `F32 → BF16` 就近偶数舍入；
  - 将 Vision（27 层 + Patch/Pos/Merger）、Language（28 层 + `token_embd` + `output_norm` + `output`）与 Expert（`PerWaypointActionInProjV2` + 28 层 + `output_norm` + `out`）共计 **907 / 907** 个张量无损写入单文件 `model/Alpamayo2-Edge/Alpamayo2-Edge-BF16.gguf`（4.95 GiB），同时写入完整架构元数据、动作空间统计参数、轨迹特殊 Token ID 及 GPT-2 字节级 BPE 分词器与 `chat_template.jinja`（全部 added tokens 标记为 `CONTROL` / `USER_DEFINED` 防止被 BPE 拆分）；
  - 新增 [model/Alpamayo2-Edge/BUILD.bazel](../model/Alpamayo2-Edge/BUILD.bazel) 暴露 Bazel `filegroup` 供构建和测试依赖。
- **执行命令**：
  ```bash
  source /home/wangyh/workspace/MultimodalModels/.venv/bin/activate
  python3 tools/convert_alpamayo2_edge_to_gguf.py
  ```

### Step 2：算子缺口梳理与 4 个双后端算子实现及全链路注册
1. **按家族落盘 4 个新算子目录**（遵循 `adarms_kernel` 5 文件规范）：
   - `Omni-Runtime/kernels/ops/elementwise/relu2_kernel/`
   - `Omni-Runtime/kernels/ops/elementwise/fourier_action_embed_kernel/`
   - `Omni-Runtime/kernels/ops/vision/antialias_pos_embed_kernel/`
   - `Omni-Runtime/kernels/ops/vision/hwc_patch_preprocess_kernel/`
2. **三层全链路注册**：
   - 在 [backend_compute_define.h](../Omni-Runtime/backend/backend_compute_define.h) 中声明 4 个新算子的后端无关参数结构体并加入 `ComputeNode` 的 `std::variant`；
   - 在 CUDA 分发器 [kernels/backends/cuda/register_misc.cc](../Omni-Runtime/kernels/backends/cuda/register_misc.cc) 与 OpenCL 分发器 [kernels/backends/opencl/register_misc.cc](../Omni-Runtime/kernels/backends/opencl/register_misc.cc) 中完成 O(1) 注册；
   - 在声明式算子图解析器 [operator_graph.cc](../Omni-Runtime/inference/inference_graph/operator_graph.cc) 中增加对应 YAML `op` 解析分支；
   - 在 [matmul_cuda_runtime.h](../Omni-Runtime/kernels/ops/linear/matmul_kernel/matmul_cuda_runtime.h) 中为 SM120 Blackwell GEMV 增加 `inner = 2048 / 3840 / 9216` 编译期特化。
3. **双端算子单测验证**：运行 `elementwise_test`、`vision_test`、`registry_test`、`operator_graph_test` 验证 CUDA + OpenCL 在 FP32/FP16/BF16 下与 CPU Golden Reference 数值一致。

### Step 3：面向 Alpamayo 家族的可扩展模型层架构设计
为兼容后续接入 `Alpamayo2-Super`、`Alpamayo-1.5-10B` 等同家族模型，在 [Omni-Runtime/models/alpamayo/](../Omni-Runtime/models/alpamayo) 采用 **“家族共用内核 + GGUF 元数据 / YAML 变体驱动”** 架构：

| 模块文件 | 核心职责与扩展点 |
| --- | --- |
| [config_define.h](../Omni-Runtime/models/alpamayo/config_define.h) | 定义 `AlpamayoVariant`（预留 `kAlpamayo2Edge` / `kAlpamayo2Super` / `kAlpamayo15`）、`AlpamayoActivation`（`kRelu2` / `kSwiGlu`）、`AlpamayoActionSpaceConfig`（`use_course_heading` 切换）以及 `AlpamayoTrajectoryRequest/Result` |
| [graphs/alpamayo2_edge/alpamayo.yaml](../Omni-Runtime/models/alpamayo/graphs/alpamayo2_edge/alpamayo.yaml) | 后端无关四段声明式算子图（`vision` / `embedding` / `language` / `expert`） |
| [weight_schema.h](../Omni-Runtime/models/alpamayo/weight_schema.h) / [.cc](../Omni-Runtime/models/alpamayo/weight_schema.cc) | 解析全部 `alpamayo.*` GGUF 元数据，校验 VLM 与 Expert 的 KV 几何一致性及全部 907 个张量维度 |
| [action_space.h](../Omni-Runtime/models/alpamayo/action_space.h) / [.cc](../Omni-Runtime/models/alpamayo/action_space.cc) | 实现 `DeltaTrajectoryTokenizer` 与 `UnicycleActionSpace`（高斯消元求解 Tikhonov 线性系统 + 侧偏角运动学积分） |
| [processor.h](../Omni-Runtime/models/alpamayo/processor.h) / [.cc](../Omni-Runtime/models/alpamayo/processor.cc) | 实现 `SmartResize`、相机相对时间戳 `<t=*.1fs>` 对话构造、VQA 模板与 3D M-RoPE 位置生成 |
| [model.h](../Omni-Runtime/models/alpamayo/model.h) / [.cc](../Omni-Runtime/models/alpamayo/model.cc) | GGUF 权重加载、`WeightLoader` BF16 直载与 `AlpamayoExecutor` 工厂创建 |
| [executor.h](../Omni-Runtime/models/alpamayo/executor.h) / [graph_binding.cc](../Omni-Runtime/models/alpamayo/graph_binding.cc) / [executor.cc](../Omni-Runtime/models/alpamayo/executor.cc) | KV Cache & 三套 Workspace 分配、三层 CUDA Graph 编译缓存、`ExecuteGeneration`（VQA）、`ExecuteLogitsEval` 与 `PredictTrajectoryMultiSample`（共享 Prefill 多候选 VLA） |

随后在 [builtin_models.cc](../Omni-Runtime/models/builtin_models.cc) 注册 `alpamayo` 模型工厂，并扩展 [model_define.h](../Omni-Runtime/models/model_define.h) 与 [inference_engine.cc](../Omni-Runtime/inference/engine/inference_engine.cc) 统一承载文本/VQA 生成与动作预测能力。

### Step 4：推理配置与常驻 App 服务接入
- 新增配置文件 [alpamayo2_edge.conf](../Omni-Runtime/inference/conf/alpamayo2_edge.conf)（`compute_dtype=bfloat16`, `max_context_tokens=8192`, `gpu_layer_count=28`）；
- 在 [omni_server.py](../app/omni_server.py)、[run_chat.sh](../script/run_chat.sh) 与 [run_test.sh](../script/run_test.sh) 中注册 `alpamayo2-edge` 模型别名；
- 在 [omni_chat_daemon.cc](../app/omni_chat_daemon.cc) 握手消息中上报 `"supports_actions": true`，新增 `"type": "predict_trajectory"` 命令打通零冷启动多候选轨迹推理。

### Step 5：端到端集成测试与轨迹标注视频验证（含踩坑复盘）
- 新增 [example/alpamayo2_edge_test.cc](../example/alpamayo2_edge_test.cc)（3 个测试用例）与零外部依赖纯 C++20 渲染/编码器 [example/trajectory_video_writer.h](../example/trajectory_video_writer.h)：
  1. `VerifiesArchitectureMetadataAndAppVqaGeneration`：核验全部架构元数据并测试真实图片 `demo.jpeg` 的流式 VQA（实测输出 `<think></think>A woman is sitting on sand`，与 PyTorch 原生 `Cosmos3Edge` **逐 Token 100% 一致**）；
  2. `PredictsSixCameraTrajectoryAndWritesAnnotatedVideo`：构造官方 6 相机 22 帧 + 20 帧 8.0 m/s 历史位姿场景，验证完整 VLA 推理、初速 `v0` 与 64 路点物理合法性，并渲染 64 帧（640×360 @ 10 FPS，6.4s）带 3D 针孔投影轨迹与右上角 BEV 小地图的 AVI 视频；
  3. `RejectsInvalidRequests`：校验空请求、空指针与不存在图片路径的安全拦截。
- **工程问题排查与修复记录**：
  - **AVI 黑屏问题**：初版输出 24-bit 未压缩 `DIB ` (`BGR`) 原始 AVI（42.19 MiB），导致 Ubuntu GNOME Videos/Wayland GStreamer 渲染全黑；在 [trajectory_video_writer.h](../example/trajectory_video_writer.h) 中升级为纯 C++20 **Baseline YCbCr 4:2:0 Motion-JPEG (`MJPG`) AVI 编码器**，体积骤降至 **1.63 MiB**，原生解码为 `I420` 兼容全部桌面播放器。
  - **输出路径规范化**：移除硬编码绝对路径，统一使用相对路径 `output/alpamayo2_edge_trajectory.avi`（按 `BUILD_WORKSPACE_DIRECTORY` / `TEST_UNDECLARED_OUTPUTS_DIR` 解析）并将 `/output/` 加入 [.gitignore](../.gitignore)。

### Step 6：全量编译与回归验证命令
```bash
cd /home/wangyh/workspace/Omni-Runtime
bazel clean
./script/build.sh
./script/run_test.sh --target //example:alpamayo2_edge_test --test-output all
./script/run_test.sh --target //Omni-Runtime/kernels/ops/elementwise:elementwise_test --test-output all
./script/run_test.sh --target //Omni-Runtime/kernels/ops/vision:vision_test --test-output all
```

---

## 六、部署过程中的核心性能优化手段、源码原理与实测收益

在 **NVIDIA DGX Spark（GB10，SM121，128 GiB LPDDR5X 统一内存，理论峰值带宽 273 GB/s，实测有效带宽 ~220–232 GB/s）** 上，Alpamayo2-Edge 在**纯 BF16 精度（未做任何低比特权重量化）** 下同时面临四类截然不同的系统瓶颈：
1. **CPU 预处理瓶颈**：真实 6 相机 22 张 `1920×1080` JPEG 单线程解码 + 双三次缩放耗时高达 `~310–355 ms`；
2. **计算与同步瓶颈**：22 帧 27 层 SigLIP2 视觉编码与 ~3,000-token 多模态 Prefill；
3. **显存带宽受限瓶颈**：1-token CoT 自回归解码受限于 `3.92 GB` VLM BF16 权重读取，Roofline 理论极限约 `~59–68 tok/s`，`K = 6` 串行采样会被放大 6 倍；
4. **Host Launch 与 CUDA Graph 重捕获瓶颈**：10 步 × 28 层 Action Expert 包含 ~4,000 个小算子，若随 CoT 长度变化反复重建 CUDA Graph，每次重捕获引入 `200~400 ms` 尖峰延迟。

Omni-Runtime 针对上述全链路瓶颈，在不改变 BF16 权重精度的前提下实施了 **两大阶段共 11 项源码级优化**，将真实 5 场景 `K = 6` 端到端 P50 / P95 从 **`3,669 / 4,637 ms` 压降至 `2,062 / 2,233 ms`**（**`2.08×` P95 提速**），单候选 `K = 1` 车端实时模式进入 **`754 ms / 1.33 Hz`**（CoT 吞吐 **`202.6–205.4 tok/s`**）。

---

### 6.1 动态设备端 `cache_position` 消除 Action Expert CUDA Graph 重捕获（直降 P95 1.0–2.4 s）

**源码位置**：
- [flash_attention_v4_kernel.cuh](../Omni-Runtime/kernels/ops/attention/flash_attention_v4_kernel/flash_attention_v4_kernel.cuh)（`BlackwellAttentionImpl`）
- [mma_attention_runtime.h](../Omni-Runtime/kernels/ops/attention/flash_attention_v2_kernel/mma_attention_runtime.h) & [gqa_attention_cuda_runtime.h](../Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/gqa_attention_cuda_runtime.h)
- [alpamayo.yaml](../Omni-Runtime/models/alpamayo/graphs/alpamayo2_edge/alpamayo.yaml)（`expert` 段）& [executor.cc](../Omni-Runtime/models/alpamayo/executor.cc)（`RunExpertDiffusion`）

**优化前痛点**：
- 初版将 10 步 × 28 层 = **280 层 Action Expert**（~4,000 个计算节点）捕获为单张整图 CUDA Graph 时，把 VLM 前缀长度 `prefix_length` 作为编译期常量参数写死了 `StoreKvCache.start_position` 与 `Attention.cached_token_count`，导致缓存键必须是 `(prefix_length, steps)`；
- 在 `K = 6` 随机采样（`temperature = 0.6`）或跨场景评测中，每条候选生成的 CoT 长度各不相同（如 6 tok vs 19 tok vs 24 tok），每次遇到新的 `prefix_length` 都会触发一整张 ~4,000 节点 CUDA Graph 重捕获，实测在 5 场景真实路采中制造了 `+1.0 ~ 2.9 s` 的额外 P95 尖峰。

**源码实现原理**：
1. 在 SM120 `BlackwellAttentionImpl`（及 `MmaAttentionImpl`）内核入口新增 `const int32_t *const cache_position` 参数，由 GPU 在运行时直接解引用设备指针确定实际有效前缀与缓存上限：
   ```cpp
   const int32_t position = cache_position != nullptr ? *cache_position : start_position;
   const int32_t count = cache_position != nullptr ? position + query_tokens : cached_tokens;
   ```
2. 在 [gqa_attention_cuda_runtime.h](../Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/gqa_attention_cuda_runtime.h) 中放行带 `cache_position` 的 `FlashAttentionV4` 路由（避免降级回 `HalfAttentionImpl`），在 [attention_define.h](../Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/attention_define.h) 中允许非因果多 token 注意力（`query_token_count = 64`, `is_causal = false`）使用设备端 `cache_position`；
3. 在 [alpamayo.yaml](../Omni-Runtime/models/alpamayo/graphs/alpamayo2_edge/alpamayo.yaml) 中将 Expert 全部 28 层的 `StoreKvCache` 与 `Attention` 均绑定到 `expert_cache_position`（设备缓冲 `expert_workspaces.cache_position`）；[RunExpertDiffusion](../Omni-Runtime/models/alpamayo/executor.cc) 每次执行前只需 4 字节 `CopyFromHost(&prefix_length, 4)`，`context_->expert_plans` 仅按扩散步数 `steps` 哈希索引——**整个服务进程生命周期全局只捕获 1 次 280 层 Expert CUDA Graph**。

**实测收益**：
- 5 个真实 NCore 场景 `K = 6` 端到端 **P95 延迟从 `4,637 ms` 骤降至 `2,233 ms`（`2.08×` 提速）**；
- 首场景 `ncore_000da9de` 的 `+2.93 s` 重捕获黑洞彻底清零，所有候选稳态回放均为 `106–110 ms`。

---

### 6.2 基于 `Omni-Runtime/graph` 的 8 线程常驻 22 帧图像并行解码与缩放

**源码位置**：
- [executor.cc](../Omni-Runtime/models/alpamayo/executor.cc)（`VisionPreprocessParam`、`VisionPreprocessShardNode`、`InitVisionPreprocessPipeline`、`EncodeImages`）
- 底层图调度框架：[pipeline.h](../Omni-Runtime/graph/pipeline/pipeline.h)

**优化前痛点**：
- 真实 6 相机 NCore 场景输入的是 22 张 `1920 × 1080` 压缩 JPEG；原 [EncodeImages](../Omni-Runtime/models/alpamayo/executor.cc) 用单线程 `for` 循环串行调用 `ImagePreprocessor::LoadImage` + `ResizeRgbBicubic`（4×4 邻域双三次缩放至 `576×320` / `416×224`），在 CPU 侧引入 **`~310–355 ms`** 的隐形端到端延迟。

**源码实现原理**：
- 不另起裸线程池，而是完全复用工程原生 DAG 引擎 `Omni-Runtime/graph`：
  1. 在 [InitVisionPreprocessPipeline](../Omni-Runtime/models/alpamayo/executor.cc) 中（`Init()` 阶段仅执行一次）通过 `graph::PipelineFactory::Create()` 创建 8 线程常驻 `Pipeline`，注册共享参数 `VisionPreprocessParam : public graph::Param`（含 `frames`、`prepared` 输出数组及原子线程安全错误记录器 `RecordError`）；
  2. 注册 8 个无依赖的 `VisionPreprocessShardNode(shard_idx, 8)` 并行节点；每个节点按轮询步长 `for (size_t i = shard_index_; i < frames.size(); i += 8)` 处理帧，将 10 帧大分辨率前视与 12 帧小分辨率周视**均匀打散到 8 个 CPU 核心**，避免按相机分节点造成的木桶效应；
  3. 每次推理调用 `EncodeImages` 时仅写入指针并调用 `vision_preprocess_pipeline->Run()`，零线程创建、零图重建开销；析构时调用 `Destroy()` 安全回收资源。

**实测收益**：
- 22 张 1080p 真实 JPEG 解码 + 双三次 `SmartResize` 的 CPU 预处理耗时从单线程 `~310–355 ms` 降至 **`~40–50 ms`**，每场景端到端稳省 **`~260–300 ms`**。

---

### 6.3 同分辨率分组合并 Batched GPU Vision（22 次 Host 同步降至 2 次）

**源码位置**：
- [hwc_patch_preprocess_kernel.cuh](../Omni-Runtime/kernels/ops/vision/hwc_patch_preprocess_kernel/hwc_patch_preprocess_kernel.cuh) & [antialias_pos_embed_kernel.cuh](../Omni-Runtime/kernels/ops/vision/antialias_pos_embed_kernel/antialias_pos_embed_kernel.cuh)
- [flash_attention_v4_kernel.cuh](../Omni-Runtime/kernels/ops/attention/flash_attention_v4_kernel/flash_attention_v4_kernel.cuh) & [mma_attention_runtime.h](../Omni-Runtime/kernels/ops/attention/flash_attention_v2_kernel/mma_attention_runtime.h)
- [executor.cc](../Omni-Runtime/models/alpamayo/executor.cc)（`EncodeImages`、`GetOrBuildVisionPlan`）& [graph_binding.cc](../Omni-Runtime/models/alpamayo/graph_binding.cc)（`BuildVisionBindings`）

**优化前痛点**：
- 原版对 22 帧逐帧上传源图像、逐帧 `plan->Run(..., &sync_sentinel)` 并执行 22 次 CPU-GPU 强同步，同时每帧仅 `batch = 1`，27 层 SigLIP2 的 `Linear`（`rows = 336` 或 `640`）未能充分喂饱 Blackwell Tensor Core，且每帧 27 层权重被重复读了 22 遍。

**源码实现原理**：
1. **三个视觉专属/注意力内核原生扩展多帧批次维 `batch_count`**：
   - `HwcPatchPreprocessImpl` 与 `AntialiasPositionEmbeddingImpl` 利用 `gridDim.y = batch_count`（`blockIdx.y`），一次 launch 并行预处理和插值同一分辨率组的全部 $B$ 帧；
   - `BlackwellAttentionImpl` 利用 `gridDim.z = batch_count`（`blockIdx.z`）偏移 `query/key/value/output`，保持每帧 `v_frame_tokens` 独立非因果自注意力互不串扰；
   - 其余 `LayerNorm`、`Linear`、`GeluBias`、`Add` 天然逐行独立，直接以 `rows = B × v_frame_tokens` 合并进入单次大矩阵 cuBLASLt Tensor Core GEMM（`rows` 从 `336/640` 扩大至 **`4,032 / 6,400`**）。
2. **`ResolutionGroup` 自动归组与缓存**：[EncodeImages](../Omni-Runtime/models/alpamayo/executor.cc) 自动将 22 帧归为 **2 组**（10 帧前视 + 12 帧周视），以 `VisionPlanKey(width, height, batch_count)` 缓存两张 Batched Vision CUDA Graph，仅执行 **2 次** H2D 拷贝与 **2 次** GPU 图回放，最后按原相机顺序执行 D2D Scatter。

**实测收益**：
- 22 帧 Vision GPU 同步次数从 **22 次降至 2 次**；
- `//example:alpamayo2_edge_test`（`512×320`/`384×224`）22 帧 Vision 耗时从初版 **`272.22 ms` 降至 `226.90 ms`**（提速 **16.6%**）；真实 1080p 缩放后（`576×320`/`416×224`，更高像素）稳定在 `~260 ms` 并彻底消除了逐帧同步空泡。

---

### 6.4 `Alpamayo2-Edge-DFlash2` 纯 BF16 无损投机解码（`K = 1` CoT 提速 3.4×）

**源码位置**：
- 离线转换脚本：[tools/convert_alpamayo2_dflash2_to_gguf.py](../tools/convert_alpamayo2_dflash2_to_gguf.py) → `model/Alpamayo2-Edge-DFlash2/Alpamayo2-Edge-DFlash2-BF16.gguf`（81/81 张量，853.4 MiB）
- 草稿模型与执行器：[dflash2_drafter.h](../Omni-Runtime/models/alpamayo/dflash2_drafter.h) & [dflash2_drafter.cc](../Omni-Runtime/models/alpamayo/dflash2_drafter.cc)
- 模型接入与投机验证循环：[model.cc](../Omni-Runtime/models/alpamayo/model.cc)、[alpamayo2_edge.conf](../Omni-Runtime/inference/conf/alpamayo2_edge.conf)（`draft_block_size=8`）、[executor.cc](../Omni-Runtime/models/alpamayo/executor.cc)（`RunVerifyStep`、`CommitVerifyStep`、`RunSpeculativeCotDecode`）

**优化前痛点**：
- 车端实时滚动规划（`K = 1`, `temperature = 0`）下，28 层 VLM 单步 Decode 必须读取 `3.92 GB` BF16 权重，物理带宽上限锁死在 `~59–63 tok/s`，遇到 20 token 行人/路口复杂 CoT 需耗 `~330–350 ms`。

**源码实现原理**：
1. **目标隐藏态特征采集（Target Feature Tapping）**：在 [alpamayo.yaml](../Omni-Runtime/models/alpamayo/graphs/alpamayo2_edge/alpamayo.yaml) 的 `language` 循环头部挂载 `DSpineTapCopy`（`when: is_tapped`）；[AlpamayoDFlash2Model::FindTapIndex](../Omni-Runtime/models/alpamayo/dflash2_drafter.cc) 在目标层 `layer = target_layer_ids[i] + 1`（即第 `1, 7, 13, 19, 25` 层输出）将 5 路 `[T, 2048]` 隐藏态拼接写入 `tapped_hidden [T, 10240]`。Prefill 及每次 Verify Commit 后经 `AlpamayoDFlash2Drafter::AppendContext`（`dflash2.fc 10240→2048` + `hidden_norm` + 5 层 K/V 投影与 RoPE）写入草稿 KV 缓存（自动处理官方 `sliding_window=null → context_capacity`）。
2. **单张常驻草稿 CUDA Graph（`PrepareDraftPlan`）**：
   - 将 `[anchor_token, MASK_999 × 7]` 共 8 个槽位共享目标模型 `token_embd.weight` 查表后，流经 5 层 BF16 DFlash2 Transformer（每层含 `DFlashGroupedConv` 双向分组卷积 + `DSpineDraftAttention` + SwiGLU FFN），再共享目标模型 `output.weight`（`lm_head`）与 `DFlash2CandidateSelect`（rank=256 前后继码本 Top-16 贪婪路径选择），一次 GPU 图回放仅耗几毫秒即并行提出 7 个草稿 Token。
3. **无损目标验证与轨迹锚点直通提交（`RunSpeculativeCotDecode`）**：
   - 过滤掉草稿中的禁用轨迹区间，若草稿包含 `<|traj_future_start|>`（`135084`）则在锚点处截断；
   - 调用常驻验证图 `verify_plans[count]`（`BuildLanguageBindings(count, false, true)`）单次读取 `3.92 GB` 目标权重并行验证全部 `count` 个 Token；
   - 从左向右逐位比对（命中禁用轨迹词时仅按需回读对应行 `logits` 掩码重选），接受全部匹配前缀 + 1 个目标修正 Bonus Token；**特别地，当 `<|traj_future_start|>` 在草稿中被验证命中时，其 K/V 已由本次验证图直接写入共享 KV Cache，`CommitVerifyStep(accepted_drafts + 1, tr.future_start)` 直接交棒给 Action Expert，省去额外一步锚点 Decode**。
   - 在通用 VQA（`ExecuteGeneration`）路径中同样无缝复用 `AutoregressiveRunner::RunSpeculativeWithDrafter`。

**实测收益**：
- **100% 数学无损**（与原贪婪输出逐 Token 精确一致，轨迹终点 `(47.99, 1.03, 0.00)` 无漂移）；
- `//example:alpamayo2_edge_test` CoT Decode 从 `59.34 tok/s`（`101.11 ms`）跃升至 **`205.38 tok/s`（`29.21 ms`，`3.46×` 提速）**；
- 5 个真实 NCore 场景 `K = 1` CoT Decode P50 达 **`202.6 tok/s`（`3.42×` 提速）**，端到端延迟降至 **`754–760 ms`（`1.33 Hz`）**，稳定突破 1 Hz 车端实时线。

---

### 6.5 共享只读前缀 `K` 候选 Batched CoT Decode + GPU 端 `MaskedTopPSample`（`K = 6` 提速 ~3×）

**源码位置**：
- 新算子：[batched_prefix_attention_kernel.cuh](../Omni-Runtime/kernels/ops/attention/batched_prefix_attention_kernel/batched_prefix_attention_kernel.cuh)、[masked_top_p_sample_kernel.cuh](../Omni-Runtime/kernels/ops/elementwise/masked_top_p_sample_kernel/masked_top_p_sample_kernel.cuh)
- 算子图与绑定：[alpamayo.yaml](../Omni-Runtime/models/alpamayo/graphs/alpamayo2_edge/alpamayo.yaml)（`batched_language` 段）、[graph_binding.cc](../Omni-Runtime/models/alpamayo/graph_binding.cc)（`BuildBatchedLanguageBindings` / `BindBatchedLanguageLayer`）
- 调度执行：[executor.cc](../Omni-Runtime/models/alpamayo/executor.cc)（`EnsureBatchedCotWorkspaces`、`GetOrBuildBatchedCotPlan`、`RunBatchedCotDecode`、`CopyCandidateSuffixToSharedCache`、`PredictTrajectoryMultiSample`）

**优化前痛点**：
- 虽然之前已实现“共享 Prefill”（Vision 和 Prefill 只跑 1 次），但 `K = 6` 条候选的 CoT Decode 仍是 `for (sample_idx = 0..5)` **串行跑 6 遍 `batch = 1` Decode**，导致 `3.92 GB` VLM 权重被反复读了 **6 遍**（长 CoT 场景 6 条解码就占 `~2.1 s`）；
- 同时 `temperature = 0.6` 随机采样每步都要把 `135,168 × 2 B = 270 KB` BF16 `logits` 同步 D2H 拷到 CPU 转换、掩码并排序，6 候选 × 20 步额外浪费 `~120–180 ms`。

**架构与源码原理**：
```text
共享只读前缀 KV Cache [28L, prompt_len, 1024]  (Prefill 写入一次，6 候选共同只读)
                          │
     ┌────────────────────┴────────────────────┐
     ▼ (batched_cot_plans[K] 单张常驻 CUDA Graph，单步同时算 K=6 行!)
  [Embedding(K) → 28×(RmsNorm → parallel QKV(K) → M-RoPE(K)
                       → BatchedPrefixAttention(写 suffix_kv[b][step] + 4-warp 查 prefix+suffix[b])
                       → ResidualRmsNorm → ReLU² MLP(K))
   → RmsNorm → lm_head(K, 135168)
   → MaskedTopPSample(GPU 原地屏蔽+Top-64 Nucleus Top-P+Philox PRNG+递增 positions/suffix_step)]
     │  (每步仅回传 K × 4 = 24 字节 token IDs!)
     ▼ (全部 K 条候选到达 <|traj_future_start|> 后)
  逐候选 CopyCandidateSuffixToSharedCache (微秒级 D2D 拷贝 ~10~30 槽后缀 → 共享 KV[prompt_len..])
     │
     ▼
  复用全局唯一动态 Expert CUDA Graph (10 步流匹配 → 64 路点)
```

1. **零重复读取前缀 KV 与权重**：`K = 6` 行合批通过 28 层 `Linear` 和 `lm_head`，一次权重读取产出 6 条候选的下一步；每条候选仅需开辟极小的私有后缀缓存 `suffix_key/value_cache [28L, K, max_cot+2, 1024]`（`K = 6, max_cot = 128` 时仅 ~44 MiB）；
2. **4-Warp 向量化 `BatchedPrefixAttentionImpl`**：每 `(batch, q_head)` 启动 1 个 128 线程 CTA，4 个 warp 以步长 4 并行扫描 `[0 .. prefix_len + suffix_step]`（`head_dim = 128` 走 64-bit `uint2` 一次加载 4 个 BF16），共享内存归并 4 warp 在线 Softmax；**`prefix_length` 与 `suffix_step` 均从设备指针读取**，因此 `batched_cot_plans[K]` 只需为每个 `K` 捕获 **1 次** 即可通用于任意长度场景；
3. **GPU 原地 `MaskedTopPSampleImpl`**：Pass 1 规约求掩码后 `global_max`；Pass 2 在 `temperature > 0` 时累加精确掩码 `sum_exp` 并每线程留存 Top-2 形成 512 候选池，抽取精确 Top-64 Nucleus 按 `top_p` 截断，并用确定性无状态哈希 `HashUniform01(seed, step, row)` 独立抽样 6 条候选，同时原地递增 `batched_positions` 与 `batched_suffix_step`。

**实测收益**：
- 5 个真实 NCore 场景 `K = 6` 下，**CoT Decode 吞吐从 `59.3 tok/s` 跃升至 `176.8 tok/s`（`2.98×` 提速）**；
- 复杂长 CoT 场景（如 `ncore_004c2001`、`ncore_09c56476`）端到端墙钟时间从 `3,669 / 4,465 ms` 压降至 **`2,092 / 2,266 ms`**（单场景立省 **1.6–2.2 秒**），且 `K = 6` 真实路采精度保持 `minADE_6@5s = 0.543 m`、越界率 `0.0%`。

---

### 6.6 Action Expert `parallel` QKV 融合与扩散步数消融评估

**源码位置**：
- [alpamayo.yaml](../Omni-Runtime/models/alpamayo/graphs/alpamayo2_edge/alpamayo.yaml)（`expert` 段 `parallel` 块）
- [backend_cuda_compute.cc](../Omni-Runtime/backend/backend_cuda_compute.cc)（`CudaBackend::CreateExecutionPlan`）

**实现原理**：
- 将 `expert` 28 层中原本串行声明的 `attn_q`、`attn_k`、`attn_v` 统一合并为 `parallel` 投影块，并在 `CudaBackend::CreateExecutionPlan` 中放宽 `ParallelLinear` 对 BF16/FP32 `rows > 8` 的校验限制（与普通 `Linear` 保持一致，在图编译期展开为 cuBLASLt 连续发射）；
- 同时在 5 个真实 NCore 场景（`K = 6`）上对欧拉流匹配步数 `diffusion_steps` 做了系统精度-时延消融，证明 **6~8 步**可在几乎无损精度下把 Expert 延迟再压低 **19%–39%**：

| 扩散步数 (`diffusion_steps`) | Expert P50 (ms) | E2E P50 / P95 (ms) | 真实路采 `minADE_6@5s` | 相对 10 步精度差 | 动作越界率 |
| :---: | ---: | ---: | ---: | ---: | :---: |
| **`10`（官方默认）** | `109.4 ms` | `2,092 / 2,233 ms` | **`0.5429 m`** | 基线 | `0.0%` |
| **`8`（高性价比推荐）** | **`88.3 ms`** (-19.3%) | `1,944 / 2,386 ms` | **`0.5523 m`** | `+0.0094 m` (+9 mm) | `0.0%` |
| **`6`（高速模式）** | **`66.7 ms`** (-39.0%) | `1,862 / 2,206 ms` | **`0.5691 m`** | `+0.0262 m` (+26 mm) | `0.0%` |
| **`4`（极限模式）** | **`45.0 ms`** (-58.9%) | `1,672 / 2,008 ms` | `0.5976 m` | `+0.0547 m` (+55 mm) | `0.0%` |

---

### 6.7 底层微内核与内存带宽极致优化（基础层）

除上述 6 项系统级/架构级优化外，底层算子与运行时还组合实施了以下基础优化：

1. **SM120/SM121 Blackwell GEMV 编译期特化与 `ParallelGemv` 融合**（[matmul_cuda_runtime.h](../Omni-Runtime/kernels/ops/linear/matmul_kernel/matmul_cuda_runtime.h)）
   - 在 `BlackwellGemvKernelRuntime<T, kInner>` 中针对 Alpamayo2-Edge 专属隐藏维添加 `inner = 2048 / 3840 / 9216` 编译期特化，并对 `inner = 2048` 启用三路 `Q/K/V` 融合 `ParallelGemvImpl`，单 token 非投机 VQA Decode 达 **67.9–68.8 tok/s**，逼近 GB10 LPDDR5X 理论 Roofline 上限。
2. **SM120 `FlashAttentionV4` Tensor Core 注意力**（[flash_attention_v4_kernel.cuh](../Omni-Runtime/kernels/ops/attention/flash_attention_v4_kernel/flash_attention_v4_kernel.cuh)）
   - 通过 `cp.async` 异步搬运与 Tensor Core 分块在线 Softmax 统一加速 Vision（`d=72`）、VLM Prefill（`d=128`）与 Expert（`d=128`），多模态 Prefill 稳态吞吐达 **14,300–14,800 tok/s**（~3,000 tok 仅 ~201–227 ms）。
3. **128-bit `uint4` 向量化 `Relu2VectorizedImpl`**（[relu2_kernel.cuh](../Omni-Runtime/kernels/ops/elementwise/relu2_kernel/relu2_kernel.cuh)）
   - 全部 56 层 VLM/Expert MLP 激活使用 `uint4` 单指令每线程读写 8 个 BF16（访存事务数理论降 **8×**）。
4. **共享内存滤波缓存与 SFU 单指令傅里叶编码**
   - `AntialiasPositionEmbeddingImpl`（[antialias_pos_embed_kernel.cuh](../Omni-Runtime/kernels/ops/vision/antialias_pos_embed_kernel/antialias_pos_embed_kernel.cuh)）每 patch CTA 仅由 `threadIdx.x == 0` 计算一次 1D 抗锯齿权重并缓存在 `__shared__`，256 线程合并访存 1,152 通道（坐标计算量理论降 **1,152×**）；
   - `FourierActionEmbedImpl`（[fourier_action_embed_kernel.cuh](../Omni-Runtime/kernels/ops/elementwise/fourier_action_embed_kernel/fourier_action_embed_kernel.cuh)）通过单条 SFU 指令 `__sincosf` 同时生成正余弦对并全程驻留 GPU。
5. **相机优先级像素预算与 8K 原生上下文显存保护**
   - [EncodeImages](../Omni-Runtime/models/alpamayo/executor.cc) 仅对前广角（`1`）和前长焦（`6`）分配全预算 `[163840, 196608]`，4 个周视相机使用半预算 `[81920, 98304]`，将 12 帧周视视觉 token 削减 47.5%；
   - [omni_server.py](../app/omni_server.py) 的 `OmniDaemonClient.max_context_tokens` 对 `alpamayo*` 强制遵循配置文件原生的 `max_context_tokens = 8192`（避免被长文本 VLM 的 `100K` 档位覆盖导致 KV Cache 膨胀至 20.30 GiB），将运行时显存精准控制在 **`6.28 GiB`**（加载 853 MiB DFlash2 草稿模型与 5 层环缓存后为 **`7.44 GiB`**，仍比官方 H100 PyTorch 无投机基线 `12.06 GiB` 节省 **38%**）。

---

### 6.8 DGX Spark (GB10, SM121) 优化前后全维度实测性能总表

| 测试场景（纯 BF16 权重） | 显存占用 | Vision (22帧) | Prefill 吞吐 | CoT Decode 吞吐 | Expert (10步) | 端到端 P50 / P95 | 相对优化前收益 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **优化前：`//example:alpamayo2_edge_test` (`K=1`)** | 6.28 GiB | 272.22 ms | 14,514 tok/s | 59.34 tok/s (101.1 ms) | 102.20 ms | 925–996 ms | 基线 |
| **优化后：`//example:alpamayo2_edge_test` (`K=1` + DFlash2)** | 7.44 GiB | **226.90 ms** | **14,670 tok/s** | **205.38 tok/s (29.2 ms)** | 104.16 ms | — | **CoT `3.46×` · Vision `-16.6%`** |
| **优化前：5 真实 NCore 场景 (`K=6`, 10步, 旧 100K 档)** | 20.30 GiB | 271.4 ms | 14,488 tok/s | 60.7 tok/s | 106.3 ms | 4,325 / 4,798 ms | 初始基线 |
| **中段优化：5 真实 NCore 场景 (`K=6`, 10步, 修复 8K 显存)** | **6.28 GiB** | 268.8 ms | 14,489 tok/s | 59.3 tok/s | 107.2 ms | 3,669 / 4,637 ms | 显存 **-14.0 GiB (-69%)** |
| **全量优化后：5 真实 NCore 场景 (`K=6` Batched + 动态图, 10步)** | 7.44 GiB | **259.8–262.0 ms** | 14,328 tok/s | **176.8 tok/s** | 109.4 ms | **2,062–2,092 / 2,233 ms** | **CoT `2.98×` · P50 `1.78×` · P95 `2.08×`** |
| **全量优化后：5 真实 NCore 场景 (`K=6`, 6步高速消融)** | 7.44 GiB | 263.4 ms | 14,204 tok/s | **175.9 tok/s** | **66.7 ms** | **1,862 / 2,206 ms** | **P50 `1.97×`**（`minADE@5s = 0.569 m`） |
| **全量优化后：5 真实 NCore 场景 (`K=1` DFlash2 车端模式)** | 7.44 GiB | 261.9 ms | 14,390 tok/s | **202.6 tok/s** | 110.3 ms | **754–760 / 852 ms (`1.33 Hz`)** | **CoT `3.42×` · 稳定突破 1 Hz 实时线** |

---

## 七、NVIDIA 官方 Alpamayo2-Edge 性能指标评估体系

根据 NVIDIA 官方 Model Card（`nvidia/Alpamayo2-Edge` `README.md`），官方从 **开环轨迹精度、闭环仿真安全里程、因果驾驶推理、多维驾驶视觉问答** 以及 **硬件推理显存** 五个维度对 Alpamayo2-Edge 进行全面评估：

### 7.1 四大官方能力评估维度与基线成绩

| 评估维度 | 官方数据集 / 仿真器 | 样本规模与评测配置 | 核心指标 | 官方成绩 |
| --- | --- | --- | --- | :---: |
| **1. 开环轨迹预测（Open-Loop）** | `nvidia/PhysicalAI-Autonomous-Vehicles` | 1,392 个真实 6 相机多视角驾驶样本；默认采样 `K=6` 条候选（每条独立 CoT + 10 步欧拉流匹配） | **`minADE_6 @ 5s`**（前 5 秒 50 个路点的 6 候选最优平均二维欧氏误差） | **`0.52 m`** |
| **2. 闭环仿真安全（Closed-Loop）** | `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec` + **AlpaSim** | 875 个 3DGS 神经重建真实场景，每场景运行 3 次独立 rollout（连续滚动重规划） | **无责事故里程**（km driven per at-fault incident，含冲出道路 off-road 或有责碰撞 at-fault collision） | **`15.15 ± 0.04 km`** |
| **3. 因果驾驶推理（Reasoning）** | **LingoQA** | 公开自动驾驶因果问答集 | **Lingo-Judge Score** | **`75.2`** |
| **4. 驾驶视觉问答（Driving VQA）** | 7 大公开基准（见下表） | 自由问答 Prompt（无 `<think></think>` 预填，6 相机各 4 帧） | 准确率 / RMSE / 榜单分 | 见 7.2 节 |

其中核心开环指标 $\text{minADE}_K @ T$ 的严格定义为：对每个样本采样 $K$ 条预测轨迹 $\{\hat{\mathbf{p}}^{(k)}_{1:N_T}\}_{k=1}^K$（5 秒对应 $N_T = 50$ 步），取距离 Ground-Truth 轨迹 $\mathbf{p}^*_{1:N_T}$ 平均二维 L2 误差最小者再对全部样本求均值：

$$\text{minADE}_K @ 5\text{s} = \frac{1}{|D|}\sum_{d \in D} \min_{k \in \{1,\dots,K\}} \left(\frac{1}{50}\sum_{t=1}^{50} \left\|\hat{\mathbf{p}}^{(k)}_{d,t} - \mathbf{p}^*_{d,t}\right\|_2\right)$$

### 7.2 官方驾驶 VQA 基准成绩明细

| 公开基准 | 评测侧重点 | 官方得分 |
| --- | --- | :---: |
| **Ego3D（Accuracy）** | 自车视角 3D 空间理解准确率 | `84.94` |
| **Ego3D（RMSE, m ↓）** | 3D 距离估计均方根误差（越低越好） | `5.97 m` |
| **VLADBench** | 自动驾驶视觉-语言综合评测 | `69.94` |
| **SURDS** | 驾驶场景空间与语义理解 | `86.50` |
| **WaymoQA（Safety-Critical）** | 安全关键长尾场景问答 | `71.09` |
| **WaymoQA（All）** | Waymo 全量驾驶问答 | `75.77` |
| **nuReasoning（Choice Acc）** | nuScenes 因果推理选择题准确率 | `78.58` |
| **nuReasoning（Numeric）** | nuScenes 数值推理 | `48.67` |
| **KITScenes（Scene）** | 静态驾驶场景识别 | `89.46` |
| **KITScenes（Motion）** | 动态交通参与者运动理解 | `70.00` |
| **AUTOPILOT-VQA** | Kaggle 私有榜分数 × 100 | `55.71` |

### 7.3 官方推理硬件与显存基准
- **测试平台**：1 × NVIDIA H100 80GB HBM3（PyTorch 2.8.0 + Transformers 5.17.0 + FlashAttention 2.8.3）。
- **测试负载**：1 个 PhysicalAI-AV 样本，22 张图像（3,236 prompt tokens），BF16，batch size = 1，`K = 6` 条候选轨迹（各带独立 CoT 与 10 步流匹配）。
- **实测显存**：进程峰值显存 **12.06 GiB**（PyTorch 峰值分配 `8.40 GiB`，峰值预留 `11.38 GiB`）；官方建议至少 **16 GB** 显存。

---

## 八、Omni-Runtime VLA 评估系统搭建详解、数据集剖析、参数释义与 App 实战

Omni-Runtime 将 Alpamayo 类自动驾驶 VLA 模型的开环轨迹评测、ModelScope `PhysicalAI-Autonomous-Vehicles-NCore` 真实路采按需拉取、分段性能画像与真实街景轨迹可视化回放**原生集成进了统一 Web Workbench（`app/`）**，同时保持与既有 VLM/LLM 评估体系（见 [model_evaluation_guide.md](./model_evaluation_guide.md)）的完全隔离、零互相干扰。

### 8.1 五层解耦系统架构与核心源码拆解

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 5: Web Workbench 前端 (app/web/index.html + eval.js + app.js)         │
│ • 顶部选 alpamayo* 模型自动切 VLA 专属预设并隐藏无关 LLM PPL/NIAH 项         │
│ • ModelScope NCore 真实场景下拉 (~17MB/场景) + t0 切片 + 真实/合成徽标区分   │
│ • KPI 卡片 + 逐场景明细表 + 真实街景 WebP/WebM 回放 + 左右同帧同步 Canvas 弹窗│
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ HTTP REST (/v1/eval/*, /v1/vla/*)
┌────────────────────────────────────▼───────────────────────────────────────┐
│ Layer 4: HTTP 网关 (app/omni_server.py)                                     │
│ • GET  /v1/eval/vla/clips                    列出本地与 ModelScope NCore 清单│
│ • POST /v1/eval/vla/download                 异步 Range 抽帧拉取 NCore 场景  │
│ • GET  /v1/eval/runs/<id>/videos/<f>[?frame=] 支持 Range(206)/HEAD/单帧同步  │
│ • POST /v1/vla/predict_trajectory            单样本多候选推理(可对接 AlpaSim) │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼───────────────────────────────────────┐
│ Layer 3: 异步任务调度与模型隔离 (app/eval_service.py)                        │
│ • get_model_category(): alpamayo* → "vla", 其余 Qwen* → "vlm"               │
│ • 独立预设 alpamayo_vla / alpamayo_vla_vqa，评估 vlm 时强制屏蔽 VLA 开关     │
│ • 接入 compute_overall() / build_evaluation_summary() / Markdown 报告导出   │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼───────────────────────────────────────┐
│ Layer 2: 单文件 VLA 评估引擎 (app/vla_eval.py，纯 stdlib + PIL 零新增依赖)   │
│ • RemoteItarReader         : HTTP Range + XZ/CBOR 解析 .zarr.itar 精准抽帧   │
│ • VlaClipStore             : NCore 22 输入+64 回放帧并发拉取 & SE(3) SLERP   │
│ • CameraProjector          : 统一支持 NCore f-theta 广角外参投影与 Pinhole   │
│ • render_vla_overlay_media : 64 帧真实 1080p/合成底图贴地投影 → WebP + WebM  │
│ • run_vla_openloop_eval    : 多场景调度、真实/总指标拆分与 P50/P95 分段计时   │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ Stdin/Stdout JSONL (常驻零冷启动)
┌────────────────────────────────────▼───────────────────────────────────────┐
│ Layer 1: C++ 常驻推理守护进程 (app/omni_chat_daemon.cc + AlpamayoExecutor)   │
│ • ready 握手携带 "supports_actions": true                                   │
│ • ProcessPredictTrajectory(): 调度 PredictTrajectoryMultiSample (共享Prefill)│
└────────────────────────────────────────────────────────────────────────────┘
```

关键源码协作细节：
1. **常驻零重启与多候选复用**（[omni_chat_daemon.cc](../app/omni_chat_daemon.cc)）：`ProcessPredictTrajectory` 接收 JSONL 命令 `"type": "predict_trajectory"`，通过 `dynamic_cast<AlpamayoExecutor*>` 直接复用内存中已加载的 4.95 GiB 权重执行 `PredictTrajectoryMultiSample`（将 `num_samples` 限制在 `[1, 16]`），一次性返回全部 `K` 条候选的 `reasoning_text`、`waypoints[64][3]`、`sampled_actions[128]` 与精确分阶段耗时；对非 Alpamayo 模型安全返回错误，完全不影响既有 `generate` 与 `eval_logits`。
2. **VLM vs VLA 预设彻底隔离**（[eval_service.py](../app/eval_service.py)）：[get_model_category](../app/eval_service.py) 将 `alpamayo*` 划分为 `vla`，其余多模态大语言模型（Qwen3-VL / Qwen3.8 / Qwen4）划分为 `vlm`。选择 VLA 模型时仅展示 2 个专属预设：
   - **`alpamayo_vla`**（默认）：`智能驾驶 VLA 标准全面评估 (NCore 真实路采 + 性能)`
   - **`alpamayo_vla_vqa`**：`智能驾驶 VLA + 视觉问答联合评估`（在 VLA 开环轨迹评测基础上叠加 `RealWorldQA`、`MMStar` 与视觉鲁棒性检查）
3. **全浏览器兼容的双轨可视化与左右同帧同步回放**（[vla_eval.py](../app/vla_eval.py) + [omni_server.py](../app/omni_server.py)）：
   - 后端 `_send_file` 完整实现 RFC 7233 HTTP `Range`（`206 Partial Content`、`Content-Range`、`Accept-Ranges: bytes`）与 `do_HEAD`；
   - 针对 VS Code 内置浏览器（Electron Webview）裁剪 VP8 `<video>` 解码器的问题，[render_vla_overlay_media](../app/vla_eval.py) 同步产出 **64 帧动态 WebP 动画（`.webp`）** 与 **GStreamer VP8 `.webm` 视频**；同时 `/v1/eval/runs/<id>/videos/<stem>.webp?frame=<0..63>` 通过 `extract_webp_frame_jpeg` 零冗余磁盘文件按需提取任意单帧 JPEG（配 `Cache-Control: public, max-age=3600`），使交互弹窗拖动进度条/单步时左右画面 **100% 锁定同一帧**；
   - `CameraProjector` 同时支持 NCore `ftheta` 广角多项式 + `T_cam_rig` 4×4 外参刚体变换与内置场景针孔模型，3D 近平面 `z_near = 0.8 m` 线段裁剪、绝对 0.5s 路点锚定与天空区 `10 m` 网格 BEV 兼顾真实街景与合成道路。

### 8.2 评估数据集细节详解（三类数据源）

所有评估数据统一缓存在 `~/.cache/omni-runtime/eval_data/alpamayo_vla/` 下，避免污染源码仓库：

```text
~/.cache/omni-runtime/eval_data/alpamayo_vla/
└── clips/<clip_id>/                            # 标准化开环评估场景目录
    ├── meta.json                               # 场景元数据（22 帧、20 历史位姿、64 GT、导航、f-theta/针孔标定）
    ├── inputs/                                 # 22 张输入相机帧 (cam{id}_{idx}.jpg)
    └── front_rollout/                          # 真实路采前视 64 帧 1080p 回放视频帧 (frame_000.jpg..063.jpg)
```

#### 数据源 1：ModelScope `nv-community/PhysicalAI-Autonomous-Vehicles-NCore` 真实 6 相机路采（推荐主力）
- **数据来源**：NVIDIA 官方从 `nvidia/PhysicalAI-Autonomous-Vehicles` 精选转换的 ~1,100 个 20 秒真实驾驶场景（NCore V4 格式），包含离线精确标定的 6 相机 `ftheta` 内外参、10 Hz 离线自车 6-DoF 轨迹和原生 1920×1080 30 Hz 真实 JPEG 图像，国内 ModelScope 直连零额外鉴权门槛。
- **远程 `.itar` HTTP Range 精准抽帧（下载量减少 ~60×）**：
  - NCore 每个场景完整 6 相机归档约 ~1.0 GB，[RemoteItarReader](../app/vla_eval.py) 直接通过 HTTP `Range` 读取每个 `.zarr.itar` 末尾 512 字节 `itar` v1 索引头和 ~13 KB XZ+CBOR 偏移表，仅拉取 `dynamic_poses`、`static_poses`、`front_wide` 内参（跳过 8 MB `cuboids` 与 ~1 GB LiDAR）以及精准时间戳匹配的 **22 张输入 JPEG + 64 张前视回放 JPEG**；
  - 实测单个完整真实场景（如 `000da9de-0ee5-465a-9a2d-e7e91d3016bb`）仅下载 **~16.7 MiB**、耗时 **~15 秒**，通过 SE(3) 线性平移 + 四元数 SLERP 插值锚定至 $t_0$ 自车系并自动由 GT 运动学推导 `nav_text`（如 `"Turn right ahead"`）；
  - 实测 Alpamayo2-Edge 在真实右转场景 `ncore_000da9de` 上取得 **`minADE_6@1s = 0.015 m`、`@3s = 0.175 m`、`@5s = 0.327 m`**，3D 轨迹经 `ftheta` 投影后精准贴合真实街景路面。

#### 数据源 2：内置 3 个确定性运动学驾驶场景（开箱零下载冒烟）
由 [VlaClipStore::ensure_builtin_clips](../app/vla_eval.py)（`BUILTIN_SCENE_VERSION = 2`）懒生成，使用 [_road_centerline](../app/vla_eval.py) 精确恒曲率圆弧公式确保历史（$s \le 0$）与未来（$s > 0$）在 $t=0$ 处曲率完全连续：

| `clip_id` | 标题 | 导航指令 `nav_text` | 初速 $v_0$ | 真实加速度 $a$ | 真实曲率 $\kappa$ | 实测 `minADE_6@5s` 参考 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `builtin_straight_cruise` | 内置直道巡航 (8 m/s) | `"Keep going straight"` | `8.0 m/s` | `0.0 m/s²` | `0.0 m⁻¹` | ~`0.23 m` |
| `builtin_right_turn_30m` | 内置缓右弯巡航 (6.5 m/s) | `"Follow the gentle right curve"` | `6.5 m/s` | `-0.1 m/s²` | `-0.012 m⁻¹` | ~`0.36 m` |
| `builtin_urban_decel` | 内置直道缓减速 (8.5→5.6 m/s) | `"Slow down and keep going straight"` | `8.5 m/s` | `-0.45 m/s²` | `0.0 m⁻¹` | ~`1.12 m` |

> 说明：Web 界面与 Markdown 报告用 **`真实路采`** / **`合成`** 徽标明确区分两类场景，并独立汇报 `real_min_ade_5s_m` 便于直接与官方 0.52 m 基线对标。

#### 数据源 3：本地标准化真实路采数据包（自定义接入）
任何来源（如官方 `physical-ai-av` Python SDK 导出、nuScenes 转换或自采 6 相机路测包）只需按以下 `meta.json` 格式放入 `~/.cache/omni-runtime/eval_data/alpamayo_vla/clips/<自定义场景名>/`，在 Web 端点击 `↻ 刷新记录` 即可自动识别评测与真实背景视频叠加：

```json
{
  "clip_id": "real_intersection_right_001",
  "title": "山景城路口右转 (PhysicalAI-AV)",
  "source": "physicalai_av",
  "t0_us": 4000000,
  "nav_text": "Turn right in 30m",
  "camera_frames": [
    {"camera_id": 0, "timestamp_us": 3000000, "image_path": "inputs/cam0_0.jpg"},
    {"camera_id": 1, "timestamp_us": 2000000, "image_path": "inputs/cam1_0.jpg"}
  ],
  "ego_history_poses": [
    {"xyz": [-15.2, 0.0, 0.0], "rot": [1,0,0, 0,1,0, 0,0,1]}
  ],
  "ego_future_gt_poses": [
    {"xyz": [0.8, 0.0, 0.0], "rot": [1,0,0, 0,1,0, 0,0,1]}
  ],
  "front_cam_calib": {
    "focal_x_px": 460.0, "focal_y_px": 460.0,
    "center_x_px": 320.0, "center_y_px": 180.0, "height_m": 1.55
  }
}
```
> 若同时在目录下提供 `front_rollout/frame_000.jpg` … `frame_063.jpg`，[render_vla_overlay_media](../app/vla_eval.py) 会自动以真实路采视频帧作为背景叠加蓝/绿/青 3D 轨迹。

### 8.3 评估系统全部参数与指标含义详解

#### A. 输入配置参数（[eval_service.py](../app/eval_service.py) 校验规则与调优建议）

| 参数名（API / 配置键） | Web 界面控件 | 默认值 | 源码允许范围 | 含义与调优建议 |
| --- | --- | :---: | :---: | --- |
| `enable_vla_openloop` | `启用 VLA 轨迹开环评测` | `true`（VLA 预设） | `bool` | 控制是否运行 6 相机开环轨迹评测；评估非 `alpamayo*` 模型时后端强制设为 `false` |
| `vla_clip_ids` | 场景多选 Chips | `[]`（空=全部本地场景） | `string[]` | 指定参与本次评估的 `clip_id` 列表；为空时自动运行 `clips/` 下全部已就绪场景 |
| `vla_num_samples` | `候选轨迹数 K` | `6` | `1 ~ 12`（Daemon 上限 16） | 每个场景共享 Prefill 后独立采样的候选轨迹数。`K=6` 对齐官方 `minADE_6` 标准；快速回归可设 `K=1` 或 `K=3` |
| `vla_diffusion_steps` | `扩散步数` | `10` | `1 ~ 50` | Action Expert 欧拉流匹配去噪步数（$\Delta t = 1/\text{steps}$）。官方默认 `10` 步（GB10 耗时 ~100 ms）；步数增减呈线性延迟变化 |
| `vla_temperature` | `CoT 温度` | `0.6` | `0.0 ~ 1.5` | CoT 自回归采样温度。`0.6` 对齐官方随机多候选评测；设为 `0.0` 时 CoT 退化为确定性贪婪解码（但不同候选的扩散初始高斯噪声种子 `seed + sample_idx` 仍不同） |
| `vla_top_p` | `Top-P` | `0.98` | `0.05 ~ 1.0` | CoT 核采样累积概率阈值，仅在 `vla_temperature > 0` 时生效，官方默认 `0.98` |
| `vla_max_cot_tokens` | API 可配 | `128` | `16 ~ 512` | 单条候选允许生成的最大 CoT 推理 token 数；超限后引擎自动将 `<|traj_future_start|>` 锚点写入 KV Cache 并继续扩散 |
| `vla_render_video` | API 可配 | `true` | `bool` | 是否为每个场景生成 64 帧动态 WebP 预览与 VP8 WebM 轨迹对比视频；大批量纯数值跑分时可设为 `false` 进一步提速 |

#### B. 输出评估指标与诊断分级（[vla_eval.py](../app/vla_eval.py) & [eval_service.py](../app/eval_service.py)）

| 输出字段 | 源码实际计算逻辑（精确说明） | 判读标准 |
| --- | --- | --- |
| `min_ade_5s_m` | 对每个场景的 $K$ 条候选分别计算前 50 步（5s）二维 L2 均值 `ade_5s_m`，选出误差最小的候选下标 `best_idx`，再对所有场景求均值 | **核心精度指标**（越低越好）；后端自动诊断阈值：`≤ 1.2 m` 且越界率 `< 1%` 判为 **良好 (`ok`)**，`1.2 ~ 3.0 m` 判为 **告警 (`warn`)**，`> 3.0 m` 判为 **严重偏离 (`err`)** |
| `min_ade_1s_m` / `min_ade_3s_m` / `min_ade_6_4s_m` | **注意**：取上述按 `5s` 选出的同一条最优候选 `best_idx` 在 `1s (10步)`、`3s (30步)`、`6.4s (64步)` 内的平均 L2 位移误差（并非对各时刻分别独立取最小值） | 反映最优轨迹近/中/远期误差随时间增长趋势（受双重积分规律呈 `1s << 3s < 5s < 6.4s`） |
| `min_fde_5s_m` / `min_fde_6_4s_m` | 同理，取 `best_idx` 最优候选在第 50 步（5.0s 末）与第 64 步（6.4s 末）的二维终点 L2 误差 | 衡量远期终点偏移 |
| `mean_ade_5s_m` | 全部 $K$ 条候选的 `ade_5s_m` 算术均值 | 与 `min_ade_5s_m` 对比可观察采样分布的发散程度 |
| `action_oob_rate` | 将每条候选 64 步动作反归一化后，统计 $|a| > 9.8\ \text{m/s}^2$ 或 $|\kappa| > 0.33\ \text{m}^{-1}$ 的步数占比并在 $K$ 条候选间取均值 | 物理合法性红线，健康值应为 **`0.0%`** |
| `cot_anchor_rate` | 所有候选中有有效 CoT token 输出（`cot_tokens > 0`）的比例 | 健康值 **`100%`** |
| `vision_p50_ms` / `prefill_p50_ms` / `prefill_tps_p50` | 各场景首候选（唯一执行一次）的 22 帧视觉耗时 P50、Prefill 耗时 P50 与 Prefill 吞吐 P50 | 衡量前端感知与多模态预填充效率 |
| `decode_tps_p50` / `expert_p50_ms` / `expert_p95_ms` | 全部候选的 CoT Decode 吞吐 P50 与 10 步 Expert 扩散耗时 P50 / P95 | 衡量带宽利用率与 Expert CUDA Graph 稳定性 |
| `e2e_p50_ms` / `e2e_p95_ms` / `control_hz_p50` | 单场景跑完整个 `predict_fn`（含全部 `K` 条候选与通信）的墙钟耗时 P50/P95 及折算频率 `1000 / e2e_p50_ms` | 评估端到端规划周期；注意 `K=6` 时的 `control_hz_p50` 为 6 候选吞吐频率，`K=1` 更接近单候选车端控制频率 |
| `peak_gpu_memory_gb` | C++ 引擎上报的权重 + KV Cache + Workspaces 峰值显存（GiB） | GB10 实测稳定为 **`6.28 GiB`** |

#### C. 可视化交互回放面板（左右同帧同步）
- 点击评估明细表右侧缩略图或 **`🔍 逐帧回放`** 按钮会弹出交互式分析模态框（[index.html](../app/web/index.html) & [eval.js](../app/web/eval.js)）：
  - **左侧**：通过 `/v1/eval/runs/<run_id>/videos/<stem>.webp?frame=<step>` 按需提取当前帧真实前视 3D 轨迹叠加图（含蓝色 GT、绿色最优预测与半透明廊道、每 0.5s 锚定橙白圆点、青色其余候选、右上角 10m 网格 BEV 与动态 HUD），下方提供 `↗ 原图打开 WebP` 与 `⬇ 下载 WebM 视频`；
  - **右侧**：HTML5 `<canvas>` 实时交互式 **BEV 鸟瞰图 + 64 帧瞬时误差曲线 `err(t)`**，支持 `⏸ 暂停/播放`、`◀ -0.1s` / `+0.1s ▶` 单步步进及 `0.0s ~ 6.3s` 进度条拖动，且**左右画面严格锁定在同一 `step` 帧**。

---

### 8.4 在 Omni-Runtime App 中进行 Alpamayo2-Edge 评估实战

#### 方式一：Web 工作台可视化评估（推荐）

1. **启动常驻服务**：
   ```bash
   cd /home/wangyh/workspace/Omni-Runtime
   ./script/run_chat.sh --model alpamayo2-edge --port 8080
   ```
   服务就绪后在浏览器打开 `http://127.0.0.1:8080/`，确认顶部状态栏显示 `架构: alpamayo · 后端: cuda · ● 就绪`。

2. **进入模型评估工作台**：
   - 点击左侧导航栏第 6 个 **`🎯 评估`** 图标（或快捷键 `Ctrl+6`）；
   - 目标评估模型自动选中 `alpamayo2-edge`，评估模式预设自动切换为 **`智能驾驶 VLA 标准全面评估 (NCore 真实路采 + 性能)`**（无关的 VLM PPL/NIAH 预设自动隐藏）。

3. **（可选）按需拉取 ModelScope NCore 真实路采场景或微调参数**：
   - 点击展开 **`▸ 自定义评估项与参数`**；
   - 按需调整 `候选轨迹数 K`（默认 `6`）、`扩散步数`（默认 `10`）、`CoT 温度`（默认 `0.6`）、`Top-P`（默认 `0.98`）；
   - 在下拉框选择一个 ModelScope NCore 真实场景 UUID，可选设置切片时刻 `t0 (s)`（范围 `2.5 ~ 13.0 s`，默认 `4.0 s`），点击 **`⬇ 按需拉取真实场景`**（约 ~17 MB、15 秒完成），新场景会自动带绿色 **`真实`** 标记出现在下方多选 Chips 中。

4. **一键运行与实时监控**：
   - 点击蓝色 **`▶ 开始评估`** 按钮，可在日志区实时观察逐场景的 `minADE@5s`、`FDE@5s`、`Vision`、`Expert` 与总耗时。

5. **查看报告、逐帧排查与导出对比**：
   - **顶部诊断结论与 KPI 卡片**：优先突出显示真实路采 `minADE_6@5s`、E2E P50、10 步 Expert P50、Vision/Prefill/Decode 分段吞吐与显存；
   - **逐场景回放表格**（默认按 `minADE@5s` 降序排列，Bad Case 置顶）：展示真实街景轨迹叠加动态预览、CoT 推理文本与动作越界率，点击 **`🔍 逐帧回放`** 同步拖动前视画面与 BEV 误差曲线；
   - **报告导出与历史对比**：点击 **`⬇ 导出报告 (.md)`** 保存完整 Markdown 评估报告；在底部历史评估列表中勾选多次运行可一键横向对比。

#### 方式二：通过 HTTP REST API 自动化批测 / 接入闭环仿真

1. **查询本地已就绪场景与 ModelScope NCore 可拉取清单**：
   ```bash
   curl -s http://127.0.0.1:8080/v1/eval/vla/clips | python3 -m json.tool
   ```

2. **触发 ModelScope NCore 单个真实场景 Range 按需抽帧导入**：
   ```bash
   curl -s -X POST http://127.0.0.1:8080/v1/eval/vla/download \
     -H "Content-Type: application/json" \
     -d '{"clip_id": "000da9de-0ee5-465a-9a2d-e7e91d3016bb", "t0_s": 4.0}'
   ```

3. **提交异步 VLA 评估任务并轮询结果**：
   ```bash
   RUN_ID=$(curl -s -X POST http://127.0.0.1:8080/v1/eval/runs \
     -H "Content-Type: application/json" \
     -d '{
       "model": "alpamayo2-edge",
       "preset": "alpamayo_vla",
       "vla_num_samples": 6,
       "vla_diffusion_steps": 10,
       "vla_temperature": 0.6,
       "vla_top_p": 0.98,
       "vla_render_video": true
     }' | python3 -c "import sys,json; print(json.load(sys.stdin)['run']['id'])")

   # 查询结构化评估结果 / 导出 Markdown 报告
   curl -s "http://127.0.0.1:8080/v1/eval/runs/${RUN_ID}" | python3 -m json.tool
   curl -s "http://127.0.0.1:8080/v1/eval/runs/${RUN_ID}/export" -o "${RUN_ID}.md"
   ```

4. **直接调用单样本多候选轨迹预测 API（Python / AlpaSim 策略服务示例）**：
   ```python
   import json
   import urllib.request

   payload = {
       "navigation_text": "Follow the gentle right curve",
       "camera_frames": [
           {"camera_id": 1, "timestamp_us": 2000000, "image_path": "/path/to/cam1_0.jpg"},
           # ... 其余 21 帧（完整 6 相机 22 帧）
       ],
       "ego_history_poses": [
           {"xyz": [-12.3, -0.91, 0.0], "rot": [0.989, 0.147, 0, -0.147, 0.989, 0, 0, 0, 1]},
           # ... 共 20 帧（t = -1.9s ~ 0.0s）
       ],
       "num_samples": 6,
       "max_cot_tokens": 128,
       "diffusion_steps": 10,
       "temperature": 0.6,
       "top_p": 0.98,
       "seed": 42,
   }

   req = urllib.request.Request(
       "http://127.0.0.1:8080/v1/vla/predict_trajectory",
       data=json.dumps(payload).encode("utf-8"),
       headers={"Content-Type": "application/json"},
       method="POST",
   )
   with urllib.request.urlopen(req, timeout=30.0) as resp:
       result = json.loads(resp.read().decode("utf-8"))

   print("Backend:", result["backend"], "VRAM(GiB):", result["gpu_memory_bytes"] / 1024**3)
   for i, cand in enumerate(result["candidates"]):
       end_xyz = cand["waypoints"][-1]
       print(
           f"Cand {i}: CoT={cand['reasoning_text']!r}, "
           f"v0={cand['initial_speed_mps']:.2f} m/s, "
           f"end=({end_xyz[0]:.2f}, {end_xyz[1]:.2f}), "
           f"expert={cand['expert_diffusion_time_ms']:.1f} ms"
       )
   ```
