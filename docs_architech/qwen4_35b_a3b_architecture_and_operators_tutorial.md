# Qwen4-35B-A3B 模型架构、MoE 原理、全量算子与 GDN+QSA 混合注意力完全指南

> **适用模型**：`Qwen/Qwen4-35B-A3B`（BF16）、`Qwen/Qwen4-35B-A3B-FP8`（官方 FP8 128×128 块量化）、`RadixArk/Qwen4-35B-A3B-NVFP4`（ModelOpt NVFP4 混合精度量化）  
> **工程底座**：[Omni-Runtime](../README.md) 原生 C++20 / CUDA (Blackwell SM120/SM121) & OpenCL 多模态推理引擎  
> **核心阅读目标**：让初学者能够从零看懂新一代稀疏多模态大模型的“为什么这样设计”，同时让推理引擎开发者直接拿到**精确到每个字段的配置含义、每个算子的数学公式、PyTorch 参考实现与 Omni-Runtime 真实 C++ CUDA Kernel 源码**。

---

## 目录

- [一、认识 Qwen4-35B-A3B：35B 容量、3B 激活与全量配置详解](#一认识-qwen4-35b-a3b35b-容量3b-激活与全量配置详解)
  - [1.1 模型定位、核心亮点与官方能力基准](#11-模型定位核心亮点与官方能力基准)
  - [1.2 精确参数量账本与部署成本揭秘（35B / 3B / 20.5B PLE / 2B MTP）](#12-精确参数量账本与部署成本揭秘35b--3b--205b-ple--2b-mtp)
  - [1.3 HuggingFace 模型库全量参数 JSON 逐字段拆解](#13-huggingface-模型库全量参数-json-逐字段拆解)
- [二、深入理解 MoE、全景架构、端到端推理流程与 HyperConnection / PLE-nGram](#二深入理解-moe全景架构端到端推理流程与-hyperconnection--ple-ngram)
  - [2.1 什么是 MoE 模型？核心原理、Qwen4 路由全链路与跨模型对比](#21-什么是-moe-模型核心原理qwen4-路由全链路与跨模型对比)
  - [2.2 Qwen4-35B-A3B 端到端全景架构、五处隐藏 Norm 与计算精度边界](#22-qwen4-35b-a3b-端到端全景架构五处隐藏-norm-与计算精度边界)
  - [2.3 从输入到逐个输出 Token：Qwen4-35B-A3B 完整推理流程详解（Prefill → Decode）](#23-从输入到逐个输出-tokenqwen4-35b-a3b-完整推理流程详解prefill--decode)
  - [2.4 4 路超连接（Hyper-Connections / GatedResidual）与对标 DeepSeek-V4.1 mHC](#24-4-路超连接hyper-connections--gatedresidual与对标-deepseek-v41-mhc)
  - [2.5 零门槛彻底搞懂 Qwen4-35B-A3B 的 PLE 与 n-gram 表（大白话手算 → Prefill/Decode 实例 → 官方公式 → 全链路源码）](#25-零门槛彻底搞懂-qwen4-35b-a3b-的-ple-与-n-gram-表大白话手算--prefilldecode-实例--官方公式--全链路源码)
- [三、Qwen4-35B-A3B 全量算子手册（公式 + PyTorch + C++ CUDA 实现）](#三qwen4-35b-a3b-全量算子手册公式--pytorch--c-cuda-实现)
  - [3.1 全模型计算图与 30+ 算子全景地图](#31-全模型计算图与-30-算子全景地图)
  - [3.2 视觉编码器（ViT + PatchMerger）算子族](#32-视觉编码器vit--patchmerger算子族)
  - [3.3 词表嵌入、线性投影与全 GPU 采样算子族](#33-词表嵌入线性投影与全-gpu-采样算子族)
  - [3.4 4-Way HyperConnection（门控残差流）算子族](#34-4-way-hyperconnection门控残差流算子族)
  - [3.5 Layer 1 PLE（20.5B FP8 N-gram 查表）算子族](#35-layer-1-ple205b-fp8-n-gram-查表算子族)
  - [3.6 MoE 混合专家（Router + NVFP4 / FP8 + Shared Expert）算子族](#36-moe-混合专家router--nvfp4--fp8--shared-expert算子族)
  - [3.7 注意力基础辅助算子与投机解码（DFlash2）算子族](#37-注意力基础辅助算子与投机解码dflash2算子族)
- [四、深度专题：Gated DeltaNet、Qwen Sparse Attention 与 3:1 混合设计](#四深度专题gated-deltanetqwen-sparse-attention-与-31-混合设计)
  - [4.1 Gated DeltaNet（GDN）：数学推导、双模式算法与双端源码](#41-gated-deltanetgdn数学推导双模式算法与双端源码)
  - [4.2 Qwen Sparse Attention（QSA）：无权重索引器、两阶段稀疏注意力与双端源码](#42-qwen-sparse-attentionqsa无权重索引器两阶段稀疏注意力与双端源码)
  - [4.3 3:1 混合设计深度剖析：为什么既不全用 GDN 也不全用 QSA？](#43-31-混合设计深度剖析为什么既不全用-gdn-也不全用-qsa)
- [五、在 Omni-Runtime 中实战部署与验证 Qwen4-35B-A3B](#五在-omni-runtime-中实战部署与验证-qwen4-35b-a3b)

---

## 一、认识 Qwen4-35B-A3B：35B 容量、3B 激活与全量配置详解

### 1.1 模型定位、核心亮点与官方能力基准

**Qwen4-35B-A3B** 是通义千问新一代 **Qwen4 开源系列**的代表性模型（遵循 **Apache 2.0** 开源协议），延续了旗舰模型 `Qwen4-Max` 与预览架构 `Qwen3.8-Flash-Next` 的前沿设计，专为**高效本地部署、超长上下文推理、原生多模态理解与长程 Agent（智能体）工作流**打造。

它的名字 **`Qwen4-35B-A3B`** 直观揭示了最核心的工程哲学：
- **`35B`（总核心参数量 350 亿）**：决定模型的“知识储备上限”和“思考深度”；
- **`A3B`（Active ~3B，单 Token 激活约 30 亿参数）**：决定每次生成 1 个词时的“计算量”与“显存带宽搬运量”——只有大约 30 亿参数真正参与计算，推理速度堪比小模型，智力却对齐甚至超越大体积稠密模型！

概括来说，Qwen4-35B-A3B 带来了四大划时代突破：
1. **原生 1,048,576（1M）超长上下文 + 极低显存膨胀**：通过 **3:1 混合注意力（30 层 Gated DeltaNet + 10 层 Qwen Sparse Attention）**，在 100 万 Token 长度下将 KV Cache 显存从传统 MHA 的 640 GiB 暴降至约 **20 GiB**，且每步只需对精选 2048 个 Token 做精确注意。
2. **原生多模态（文本 + 高清图像 + 视频）**：内置 27 层 BF16 ViT 视觉编码器与 2×2 空间归并器（PatchMerger），支持任意分辨率动态切块与 3D 交错 M-RoPE 位置编码，无缝胜任文档 OCR、图表分析、前端 UI 视觉编程和长视频理解。
3. **零额外算力的 20.5B N-gram 查表记忆（PLE）**：在第 2 层语言主干外挂了一张 1.6 亿行 × 128 维的 FP8 N-gram 词组哈希表，不增加矩阵乘法算力，却能极大丰富长尾知识与高频搭配表达；在显存紧张的消费级显卡（如 32GB RTX 5090）上，还可以把这张表完全卸载到主机内存（RAM）或 NVMe SSD 中按需读取。
4. **更凝练的可控深度思考（Reasoning Effort）与原生工具调用**：默认开启思考模式，支持 `xhigh` / `high`（默认）/ `low` / `off` 四档思考深度，且原生支持多轮 `preserve_thinking` 与 token 级控制符隔离（用户文本里的 `<think>` 或 `<tool_call>` 不会被误判为控制指令）。

下图展示了 Qwen 官方模型卡发布的 **Qwen4-35B-A3B** 与更大体积的 `Qwen3.8-Flash-Next`、稠密模型 `Qwen3.8-27B` 以及 `Inkling2 Mini` 在 12 项高难度工程/智能体/多模态基准上的对比：

![Qwen4-35B-A3B 官方评测对比图](./images/qwen4_official_benchmark_score.png)
*图 1-1：Qwen 官方发布的 Qwen4-35B-A3B 评测对比图（来源：[Qwen/Qwen4-35B-A3B Model Card](https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png)）。可以看到，Qwen4-35B-A3B 在软件工程（DeepSWE v1.1 `61.8`、NL2Repo `51.7`）、任务自动化（AutomationBench-AA `57.9`）、专业医疗推理（HealthBench Professional `47.4`）、图表理解（Chartography `27.8`）和视频理解（VideoIndex `52.9`）上全面领先或追平体积约 3 倍的 Qwen3.8-Flash-Next，并大幅领先参数全激活的稠密模型 Qwen3.8-27B（如 Terminal Bench 4.1 上 `21.2` vs `5.6`，APEX Agents v1.1 上 `59.0` vs `47.5`）。*

---

### 1.2 精确参数量账本与部署成本揭秘（35B / 3B / 20.5B PLE / 2B MTP）

初次接触 Qwen4-35B-A3B 的同学常会疑惑：**“既然叫 35B，为什么 BF16 权重文件有 106 GiB，NVFP4 量化后还有 44 GiB？”**

答案就在精确的参数量账本里。根据 HuggingFace 原始 `config.json` 与张量形状精确核算，完整模型由 **4 块性质截然不同的参数**组成：

| 参数归属模块 | 精确参数量 | 单 Token 是否参与矩阵计算 | 备注与工程含义 |
| --- | ---: | :---: | --- |
| **Token Embedding (`token_embd`)** | `0.509 B` | 仅查 1 行 | `[248320, 2048]` BF16 |
| **LM Head (`lm_head`)** | `0.509 B` | 是（全量参与） | `[248320, 2048]`，Omni-Runtime 加载期转 `Q8_0` 省近一半带宽 |
| **40 层 4-way HyperConnection + Final HC** | `0.339 B` | 是（全量参与） | 每层含 Attn HC + MLP HC 两组低秩门控残差 |
| **30 层 Gated DeltaNet 线性注意力** | `1.012 B` | 是（全量参与） | 单层 `33.72 M`（QKV 8192 + z 4096 + out 4096 + α/β/conv） |
| **10 层 Qwen Sparse Attention + Indexer** | `0.286 B` | 是（全量参与） | 单层 `28.57 M`（含 4Q/1K 索引器投影） |
| **40 层 MoE Router + 门控共享专家** | `0.147 B` | 是（全量参与） | 保持 BF16 高精度，保证路由和通用语法稳定 |
| **40 层 MoE 256 个路由专家（全量）** | **`32.212 B`** | **仅激活 8/256（`1.007 B`）** | 占核心参数 **91.9%**，是 NVFP4 / FP8 量化的主战场！ |
| **Layer 1 PLE 投影与卷积（不含大表）** | `0.021 B` | 是（全量参与） | `key_proj`、`value_proj`、`conv1d` 及 3 组 Norm |
| **核心语言模型小计（官方标称 35B）** | **`35.038 B`** | **单 Token 激活 `~3.32 B`** | **仅激活 9.5% 核心参数（官方简称 A3B）** |
| **27 层 ViT 视觉编码器 + Merger** | `0.447 B` | 仅处理图像/视频时运行 | BF16，存为 `mmproj-Qwen4-35B-A3B-F32.gguf` |
| **Layer 1 PLE N-gram 嵌入式大表** | **`20.480 B`** | **纯查表（仅读 16×128 维）** | `[160,003,584, 128]`，FP8 占 **19.07 GiB**，几乎零 FLOPs |
| **原生 MTP（Multi-Token Prediction）层** | `~1.63–2.0 B` | 仅开启 NEXTN 投机时运行 | 1 层完整 QSA+MoE；Omni-Runtime 改用更轻量的 **DFlash2-FP8 (0.5 GiB)** |

#### 部署成本与实测速度对比：为什么 MoE + 低比特量化能降维打击稠密模型？

在内存带宽受限的本地设备（如 **NVIDIA DGX Spark / GB10**，128 GiB LPDDR5X 统一内存，理论带宽 273 GB/s）或消费级独显（如 **RTX 5090 32GB**、**RTX PRO 6000 96GB**）上，自回归 Decode 的速度由**“每生成 1 个词需要从显存读取多少 GB 权重”**直接决定：

| 模型 / 量化版本 | 磁盘权重总大小（含 PLE） | 单 Token 解码权重读取量 | 最低单卡部署门槛 | DGX Spark (GB10) Omni-Runtime 实测 Decode |
| --- | ---: | ---: | --- | --- |
| `Qwen3.8-27B-FP8`（稠密对照） | ~34 GiB | ~30.0 GB / tok | 48 GB+ 显存 | 8.51 tok/s（无投机）→ 16.1–25.6 tok/s（DSpine） |
| `Qwen3.8-27B-NVFP4`（稠密对照） | ~20 GiB | ~17.5 GB / tok | 24 GB+ 显存 | 11.60 tok/s（无投机）→ 20.2–37.8 tok/s（DSpine） |
| `Qwen4-35B-A3B`（BF16 原始） | ~106 GiB（含 38G PLE） | ~7.4 GB / tok | 96–128 GB（或 PLE 放 SSD） | — |
| **`Qwen4-35B-A3B-FP8`** | **~56 GiB**（含 19G PLE） | **~5.2 GB / tok** | 48–64 GB（PLE 放内存则 ~38G） | **52.1 tok/s**（无投机）→ **94.5–127.0 tok/s**（DFlash2） |
| **`Qwen4-35B-A3B-NVFP4`** | **~44 GiB**（含 19G PLE） | **~4.66 GB / tok**（含 Q8 词头） | **32 GB RTX 5090**（PLE 放内存，显存仅 ~28G） | **54.3 tok/s**（无投机）→ **153.58 tok/s**（DFlash2 纯文本） |

> **一句话总结红利**：与 27B 稠密模型相比，Qwen4-35B-A3B 核心参数多了 30%（且外挂 20.5B N-gram 词表）、智能度大幅反超，但单步显存读取量反而只有稠密模型的 **1/4 到 1/6**，在 DGX Spark 上配合 DFlash2 投机解码跑出 **153.6 tok/s**（无投机也高达 54.3 tok/s），真正实现了**“更低部署成本 + 更高智能输出 + 4~6 倍推理提速”**！

---

### 1.3 HuggingFace 模型库全量参数 JSON 逐字段拆解

以下参数直接提取自本地真实 HuggingFace 仓库 `Qwen4-35B-A3B-FP8/config.json`、`RadixArk/Qwen4-35B-A3B-NVFP4/config.json`、`generation_config.json` 与 `preprocessor_config.json`，**逐一解释每个字段的工程含义与计算关系**。

#### A. 顶层结构与多模态特殊 Token ID

```json
{
  "architectures": ["Qwen4MoeForConditionalGeneration"],
  "model_type": "qwen4_moe",
  "language_model_only": false,
  "tie_word_embeddings": false,
  "vision_start_token_id": 248053,
  "vision_end_token_id": 248054,
  "image_token_id": 248056,
  "video_token_id": 248057
}
```

| 字段 | 值 | 含义解析 |
| --- | --- | --- |
| `architectures` / `model_type` | `Qwen4MoeForConditionalGeneration` / `qwen4_moe` | 表明这是带视觉编码器的 Qwen4 MoE 条件生成模型（区分于无 MoE/PLE 的稠密版 `qwen4`）。 |
| `tie_word_embeddings` | `false` | 输入词嵌入 `embed_tokens` 与输出词头 `lm_head` **不共享权重**，各自独立占 `248320×2048`（约 509M 参数）。 |
| `vision_start/end_token_id` | `248053` / `248054` | `<|vision_start|>` 与 `<|vision_end|>`，界定视觉特征序列在词序列中的起止边界。 |
| `image_token_id` / `video_token_id` | `248056` / `248057` | `<|image_pad|>` 与 `<|video_pad|>` 占位符 ID，Embedding 阶段会被 ViT 输出的 2048 维视觉向量覆盖替换。 |

#### B. 语言主干配置（`text_config`）逐项精讲

为了便于新手消化，我们将 `text_config` 的 40+ 个字段按**六大子系统**归类：

##### 1) 基础骨架与分词
| 参数名 | 值 | 精确含义 |
| --- | --- | --- |
| `hidden_size` | `2048` | 主干隐状态维度 $D = 2048$（注：因为有 4 路 HyperConnection，层间残差公路实际宽度为 $4 \times 2048 = 8192$）。 |
| `num_hidden_layers` | `40` | 语言模型共 40 个 Decoder Layer（编号 `0..39`）。 |
| `vocab_size` | `248320` | 词表大小（对齐填充至 256/512 倍数，便于 GPU 矩阵乘对齐），基于 `tiktoken` GPT-2 字节级 BPE。 |
| `max_position_embeddings` | `1048576` | 原生支持的最大上下文长度（$2^{20} = 1\text{M}$ tokens）。 |
| `hidden_act` | `"silu"` | FFN 激活函数为 SiLU（Swish）：$\text{SiLU}(x) = x \cdot \sigma(x)$。 |
| `rms_norm_eps` | `1e-6` | 所有 RMSNorm 防止除零的平滑常数 $\epsilon = 10^{-6}$。 |
| `bos_token_id` / `eos_token_id` | `248044` | `<|endoftext|>`（实际对话中生成结束还会检查 `248046` `<|im_end|>`，见 `generation_config.json`）。 |
| `output_gate_type` | `"sigmoid"` | 注意力（GDN 与 QSA）输出均采用 **Sigmoid 门控**（`output = attn_out * sigmoid(gate)`），与 Qwen3.5/3.8 部分变体一致。 |

##### 2) MoE 混合专家配置
| 参数名 | 值 | 精确含义 |
| --- | --- | --- |
| `num_experts` | `256` | 每层配备 256 个细粒度路由专家（40 层共 10,240 个独立专家 FFN）。 |
| `num_experts_per_tok` | `8` | 每个 Token 在每层仅激活概率最高的 **Top-8** 个路由专家。 |
| `moe_intermediate_size` | `512` | 每个路由专家的 SwiGLU 中间维仅为 `512`（极其细粒度：单专家参数仅 $3 \times 2048 \times 512 = 3.15\text{M}$）。 |
| `shared_expert_intermediate_size` | `512` | 每层额外配备 1 个常驻**共享专家**（中间维同样为 `512`），并通过 `shared_expert_gate`（`2048→1`）做动态标量门控。 |
| `router_aux_loss_coef` | `0.001` | 训练期负载均衡辅助损失系数，防止路由塌缩到少数几个热门专家（推理期不生效）。 |

##### 3) 4-Way HyperConnection（门控多路残差）配置
| 参数名 | 值 | 精确含义 |
| --- | --- | --- |
| `hc_count` | `4` | 将传统单路残差扩展为 **4 条独立残差流**，每层状态形状为 `[T, 4, 2048]`（展平为 `[T, 8192]`）。 |
| `hc_lowrank` | `256` | 计算 4 路混合门控权重时的低秩瓶颈维度：`8192 → 256 (SiLU) → 8192 (Sigmoid)`，大幅压缩门控参数量。 |

##### 4) 3:1 混合注意力 & Gated DeltaNet（GDN）配置
| 参数名 | 值 | 精确含义 |
| --- | --- | --- |
| `full_attention_interval` | `4` | 每 4 层安排 1 层全注意力（QSA），其余 3 层为线性注意力（GDN）。 |
| `layer_types` | 40 项数组 | 严格按 `["linear_attention", "linear_attention", "linear_attention", "full_attention"] × 10` 交替排布（即 Layer `3, 7, 11, 15, 19, 23, 27, 31, 35, 39` 为 QSA，其余 30 层为 GDN）。 |
| `linear_num_key_heads` | `16` | GDN 中 Query 和 Key 的注意力头数（$H_{qk} = 16$）。 |
| `linear_num_value_heads` | `32` | GDN 中 Value、状态矩阵和门控 $z,\alpha,\beta$ 的头数（$H_v = 32$，每 1 个 Q/K 头对应 2 个 V 头）。 |
| `linear_key_head_dim` / `linear_value_head_dim` | `128` / `128` | GDN 每个头的维度 $d_k = d_v = 128$，因此单层每个 V 头的状态矩阵为 $128 \times 128$，单层 32 头 FP32 状态恒定占 `2.0 MiB`。 |
| `linear_conv_kernel_dim` | `4` | GDN QKV 分支前的深度可分离因果一维卷积核宽度 $k = 4$（维护 3 步历史缓冲）。 |
| `mamba_ssm_dtype` | `"float32"` | 推荐以 FP32 精度保存循环状态 $S_t$，避免超长序列累积衰减误差。 |

##### 5) Qwen Sparse Attention（QSA）与 Partial 3D M-RoPE 配置
| 参数名 | 值 | 精确含义 |
| --- | --- | --- |
| `num_attention_heads` / `num_key_value_heads` | `16` / `2` | QSA 主注意力采用 **8:1 GQA**（16 个 Q 头共享 2 个 KV 头），KV Cache 显存直接缩减 8 倍。 |
| `head_dim` | `256` | QSA 每个注意力头维度高达 `256`（比常见 128 宽一倍，单头表达力更强）。 |
| `partial_rotary_factor` | `0.25` | 仅对每头前 **25% 维度**（$256 \times 0.25 = 64$ 维）施加 RoPE 旋转，后 192 维保持纯内容语义，利于超长外推。 |
| `rope_parameters` | `mrope_interleaved: true`, `mrope_section: [11, 11, 10]`, `rope_theta: 10000000` | 3D 交错多模态旋转位置编码：32 对旋转分量（64 维）交错分配给 **时间 $T$（11 对）、高度 $H$（11 对）、宽度 $W$（10 对）**，$11+11+10=32$；高频基数 $\theta = 10^7$ 支撑 1M 长程分辨。 |
| `indexer_n_heads` / `indexer_kv_heads` | `4` / `1` | QSA 稀疏索引器采用极轻量的 **4Q / 1K MQA** 结构（无额外融合权重参数）。 |
| `indexer_head_dim` | `128` | 索引器 Q/K 向量维度为 `128`。 |
| `indexer_compress_ratio` | `4` | 每连续 **4 个 Token** 均值池化压缩为 **1 个索引块（Block）**，将选块打分计算量压缩 4 倍。 |
| `indexer_budget` | `2048` | 每个 Query 参与 Stage-2 精确注意力的最大 Token 预算为 **2048 tokens**（对应 $2048 / 4 = 512$ 个压缩块）。 |

##### 6) Layer 1 PLE N-gram 查表 & MTP 配置
| 参数名 | 值 | 精确含义 |
| --- | --- | --- |
| `ple_layer_ids` | `[2]` | **注意：HF 配置为 1-based 编号！** `[2]` 对应 0-based 的 **`Layer 1`**（即第 2 个 Decoder Layer 入口，在转换脚本 [convert_qwen4_nvfp4_to_gguf.py](../tools/convert_qwen4_nvfp4_to_gguf.py) 中减 1 存为 `[1]`）。 |
| `ngram_size` / `heads_per_ngram` | `3` / `8` | 提取 **Bigram（2-gram）与 Trigram（3-gram）** 共 `3 - 1 = 2` 种长度，每种配 `8` 个独立哈希头，合计 `16` 个哈希头。 |
| `ple_embed_dim` | `2048` | 16 个哈希头拼接总维度 `2048`（因此每头维度 = $2048 / 16 = 128$）。 |
| `ngram_vocab_size_base` / `split_ngram_parts` | `10,000,000` / `128` | 每头约 1,000 万行素数哈希桶，16 头合计 **160,003,584 行 × 128 维 = 20.48B 参数**；在 HF checkpoint 中均匀切分为 128 个分片，在 Omni-Runtime GGUF 中合并为单张连续 FP8 表（19.07 GiB）。 |
| `ple_conv_kernel_size` | `4` | PLE 输出门控后的扩张因果卷积核大小 $k = 4$，扩张率默认等于 `ngram_size = 3`（历史缓冲长度 $(4-1)\times 3 = 9$）。 |
| `mtp` (`mtp_num_hidden_layers`) | `1`（`full_attention`） | 模型内置 1 层 Multi-Token Prediction 原生投机层（用于 NEXTN 投机）；Omni-Runtime 采用独立的 5 层 **DFlash2-FP8** 草稿器（见下表）。 |

#### C. 视觉编码器配置（`vision_config` & `preprocessor_config.json`）

```json
"vision_config": {
  "depth": 27,
  "hidden_size": 1152,
  "intermediate_size": 4304,
  "num_heads": 16,
  "patch_size": 16,
  "temporal_patch_size": 2,
  "spatial_merge_size": 2,
  "num_position_embeddings": 2304,
  "out_hidden_size": 2048,
  "hidden_act": "gelu_pytorch_tanh",
  "deepstack_visual_indexes": []
}
```

- **切块与时空对齐**：每张静态图先在时间轴复制为 2 帧（匹配 `temporal_patch_size = 2`，与视频帧对处理统一），空间按 `16×16` 像素切块，通过 `PairedPatchEmbedding` 映射到 `1152` 维；
- **位置编码插值**：`num_position_embeddings = 2304 = 48 × 48`（基网格为 `48×48`），任意分辨率图片通过 2D 双线性插值对齐到实际 `(grid_h, grid_w)`；
- **27 层 ViT 主干**：16 个注意力头，单头维 `1152 / 16 = 72`，FFN 中间维 `4304`（tanh 近似 GELU）；注意 `deepstack_visual_indexes: []`，说明 Qwen4 不像 Qwen3-VL 那样向中间语言层做 DeepStack 注入，而是全部在输入端融合；
- **2×2 空间压缩（PatchMerger）**：每 `2×2 = 4` 个相邻 patch 拼成一个 `4 × 1152 = 4608` 维向量，经 `4608 → 4608 (GELU) → 2048` 投影成 **1 个视觉 Token**（即每 `32×32` 像素压缩为 1 个进入语言模型的视觉 Token）；
- **图像动态分辨率约束**（`preprocessor_config.json`）：最短总像素 `65,536`（约 64 视觉 Token），最长总像素 `16,777,216`（约 16,384 视觉 Token），归一化均值/标准差均为 `[0.5, 0.5, 0.5]`（即 `(pixel - 127.5) / 127.5`）。

#### D. 量化配置深度对比：FP8 vs NVFP4（Omni-Runtime 两大主力部署版）

| 对比维度 | `Qwen/Qwen4-35B-A3B-FP8` | `RadixArk/Qwen4-35B-A3B-NVFP4` |
| --- | --- | --- |
| **量化工具与方法** | 官方动态块量化 `quant_method: "fp8"` | NVIDIA ModelOpt `v0.48.0` `MIXED_PRECISION`（512 样本 `local_hessian` 校准） |
| **256 路由专家权重格式** | **FP8 E4M3FN**，按 **`128 × 128`** 二维分块存储 F32 `weight_scale_inv` | **NVFP4 E2M1（4-bit）**，每 **16 元素** 1 个 FP8 E4M3 局部 scale + 每张量 1 个 F32 全局 `weight_scale_2` |
| **20.5B PLE N-gram 大表** | **FP8 E4M3FN** + 1 个全局 F32 scale（19.07 GiB） | **FP8 E4M3FN** + 1 个全局 F32 scale（19.07 GiB） |
| **保持 BF16 原始精度的模块** | 全部注意力（GDN/QSA/Indexer）、HyperConnection、Router、Shared Expert、Embed、LM Head、Vision ViT、MTP（列入 `modules_to_not_convert` 白名单） | 完全相同（1,258 个敏感张量逐字节保持原始 BF16，KV Cache 均不量化） |
| **Omni-Runtime GGUF 落盘格式** | 专家与 PLE 存为扩展类型 `FP8_E4M3` (type `43`)，文件 ~54.4 GiB + mmproj 1.7 GiB | 专家无损重打包为 `NVFP4` (type `40`，每 64 值 36 字节 = 4B E4M3 + 32B E2M1)，文件 ~41.2 GiB + mmproj 1.7 GiB |
| **Omni-Runtime 加载期在线优化** | 多线程将 `lm_head` 及关键大稠密投影在线转为 **`Q8_0`**，Prefill 阶段按需反量化走 cuBLASLt Tensor Core，Decode 走流式 Q8 GEMV | 同左，单步解码读取量压至 **4.66 GB/tok**，且 GSM8K 98.5%（BF16 99.0%）、AIME25 88.33%（与 BF16 持平） |

#### E. 推荐采样与思考控制参数（`generation_config.json`）

- **Thinking Mode（默认开启，`reasoning_effort="high"`）**：`temperature=1.0`，`top_p=0.95`，`top_k=20`，`presence_penalty=0.0`；
- **Non-Thinking Mode（`reasoning_effort="off"`）**：`temperature=0.7`，`top_p=0.80`，`top_k=20`，`presence_penalty=1.5`；
- **工程确定性回归测试**：Omni-Runtime 默认 `.conf` 使用贪婪解码 `temperature=0, top_k=1, top_p=1, do_sample=false`，而在 Web Workbench 对话页可通过抽屉随时切换 `Temperature / Top-P / Top-K / Presence Penalty / Effort Level` 并启用全 GPU 无偏投机采样。

---

## 二、深入理解 MoE、全景架构、端到端推理流程与 HyperConnection / PLE-nGram

> **本章阅读约定（统一全篇与所有架构图）**：
> - **形状符号**：**圆角长方形**表示单个算子或融合算子模块；**倾斜平行四边形**表示流动的数据张量（Hidden States），例如 `[B, S, 2048]`；
> - **维度字母**：
>   - `B`：并发请求数（Batch Size，本地单用户对话时 `B = 1`）；
>   - `S`：本次前向传入的 Token 长度（**Prefill 阶段** `S = Prompt 长度`，**Decode 阶段** `S = 1`，**DFlash2 投机验证阶段** `S = 2..8`）；
>   - `T`：包含历史 KV Cache 在内的序列累计总长度（Prefill 时 `T = S`，Decode 每吐出一个词 `T` 加 1）；
>   - `N = B × S`：展平后的总 Token 数。

---

### 2.1 什么是 MoE 模型？核心原理、Qwen4 路由全链路与跨模型对比

#### 1) 先用两句话看懂：MoE 改了 Transformer 的哪一部分？为什么这样改？

标准的 Transformer 每一层只有两大块：**Attention（负责词与词之间交换信息）** 和 **FFN 前馈网络（负责储存世界知识与非线性加工，占总参数量 70%～90%+）**。

- 在**传统稠密模型（Dense Transformer）**里，每一层只有一个巨大的 FFN。每生成 1 个词——不管是复杂的高数证明、CUDA 核函数，还是一个简单的逗号“，”——GPU 都必须把整张巨型 FFN 矩阵从显存搬出来全算一遍，**总参数量（智力上限）和单步计算量（速度/成本）被死死绑在了一起**。
- **混合专家模型（Mixture-of-Experts, MoE）**做了一件极其聪明的事：**保留 Attention 不动，把单一巨型 FFN 拆成 $N$ 个结构完全相同的小型 FFN（称为“专家” Experts），并在前面放一个极轻量的“分诊台”（Router / Gating Network）**。每个 Token 到达这里时，Router 只花极微小的算力打个分，**只挑出最匹配当前 Token 的 $K$ 个专家干活，其余 $N-K$ 个专家完全休眠（既不读取权重、也不做计算）**！

打个生活类比：稠密模型像“1 位全能博士包办所有科室”，每看一个病人都要翻遍所有医学典籍；MoE 像“现代化三甲医院”——门口 1 个智能分诊台（Router），院内 256 位专科教授（路由专家）+ 1 位全科住院总（共享专家），每个病人进来只叫最对口的 8 位专科教授联合会诊 + 全科住院总兜底，其余 248 位教授原地待命。

#### 2) 开源 MoE 的三代演进：为什么 Qwen4 选择“256 细粒度专家 Top-8 + 门控共享专家”？

1. **早期稀疏 MoE（GShard / Switch Transformer）与粗粒度 MoE（Mixtral 8×7B）**：每层只有 8 个大专家、每次选 Top-2。如 **DeepSeekMoE（arXiv:2401.06066）** 所揭示的，粗粒度 MoE 存在两大痛点：
   - **知识混杂**：仅 8 个大专家，每个专家被迫塞进大量不相关的知识，任意选 2 个的组合只有 $\binom{8}{2} = 28$ 种，专精程度有限；
   - **知识冗余**：标点、语法、连接词等通用常识每个 Token 都要用，被迫在 8 个专家里各自重复背诵一遍，严重浪费参数容量。
2. **现代细粒度 + 共享专家 MoE（DeepSeekMoE / DeepSeek-V3 / Qwen4-35B-A3B）**：
   - **细粒度专家分割**：把每个专家的 SwiGLU 中间宽度砍细到 **`512`**（仅为 `hidden_size=2048` 的 1/4），每层扩展到 **`256` 个路由专家**，每次选 **Top-8**。专家组合灵活度直接暴涨到：
     $$\binom{256}{8} = \frac{256!}{8!\,248!} \approx \mathbf{4.10 \times 10^{14}} \text{ 种协作组合！}$$
   - **门控共享专家隔离（Qwen 系核心特色）**：单独留出 **1 个恒激活的 `Shared Expert`**（中间维同样为 `512`，保持 BF16 精度）专门吸收高频通用语言知识，让 256 个路由专家专注垂直专长；更进一步，Qwen4 在共享专家输出上额外加了一扇逐 Token 的 **Sigmoid 标量门 `sigmoid(w · x)`**——当路由专家已经把专业术语吃透时自动关小共享门，遇到高频虚词或不确定词时放大共享门兜底！

![Qwen4-35B-A3B 混合专家核心原理与单层算子数据流](./images/moe_evolution_and_concept.svg)
*图 2-1：上半部直观对比传统稠密 Dense FFN 与 Qwen4 稀疏 MoE 的激活差异；下半部给出 Qwen4 单层 MoE 的精确算子链路与每一步张量 Shape 变化。*

#### 3) 一步步看清图 2-1 下半部：Qwen4 单层 MoE 的精确算子流水线

在 Qwen4-35B-A3B 中，**全部 40 层都是 MoE，没有任何一层是稠密 FFN**。数据流严格按以下 6 步推进：
1. **输入展平**：从 `MLP-HC 读出` 收到隐状态 `[B, S, 2048]`，先展平为 `[N, 2048]`（$N = B \times S$）。
2. **Router 极简路由打分**：经无偏置 `Linear(2048 → 256)` 得到 256 个专家原始分 `[N, 256]`，在 **FP32** 下做 `Softmax` 得到概率分布 $p$（防止 BF16 下溢或排序翻转）。
3. **Top-8 挑选与重归一化**：取概率最大的 8 个专家编号 `ids [N, 8]` 及对应权重 `w [N, 8]`，并将这 8 个权重除以它们的和（**Renormalize**），使 $\sum_{k=1}^{8} w_{t,k} = 1$。
4. **按专家分组执行 SwiGLU**：每个专家权重形状为 `gate_up: [256, 1024, 2048]`（拆为 `gate[512]` 与 `up[512]`）和 `down: [256, 2048, 512]`。推理引擎将落入同一专家的 Token 分组，计算 $\text{Down}(\text{SiLU}(\text{Gate}(x)) \odot \text{Up}(x))$。
5. **加权 `index_add_` 汇总**：将每个专家的输出乘以对应的路由权重 $w_{t,k}$，通过 `index_add_` 累加回原 Token 位置得到 `routed_out [N, 2048]`（*源码精度注记*：主流实现中 `index_add_` 在 BF16 下累加，8 路连续加法存在轻微 BF16 舍入，属于业内通用的带宽/精度权衡）。
6. **并行门控共享专家融合**：并行分支中，所有 Token 都经过 `Shared Expert`（`2048→512→2048`）与 `Linear(2048→1) → Sigmoid` 得到门控值 $g_s \in (0, 1)$，最后合并并 Reshape 回 `[B, S, 2048]`：
   $$y = \sum_{k=1}^{8} w_k \cdot \text{Expert}_{e_k}(x) + \sigma(W_s x) \cdot \text{SharedExpert}(x)$$

#### 4) 参数量、计算量与主流 MoE 模型横向大对标

- **单层 MoE 账本**：路由专家 `805.3M` + 共享专家 `3.15M` + Router & 共享门 `0.52M` = **`809.0M / 层`**；× 40 层 = **`32.36B`**（占 35.04B 核心主干的 **92.4%**！BF16 仅专家就占 64.7 GB，这也是 NVFP4/FP8 重点量化路由专家的原因）。
- **单 Token 计算开销**：Router `0.52M` + 8 个路由专家 `25.17M` + 共享专家 `3.15M` = **`28.84M MACs / 层`**（Router 仅占 1.8%，几乎零分诊成本）。
- **负载均衡机制**：训练期配合 `router_aux_loss_coef = 0.001` 的辅助损失 $\mathcal{L}_{\text{aux}} = \alpha N \sum_{i=1}^{N} f_i P_i$（其中 $f_i$ 为专家 $i$ 实际分配比例，$P_i$ 为平均路由概率）防止路由塌缩到少数热点专家。

| 模型 | 路由专家数 / Top-K | 激活比例 | 路由激活函数 | 均衡/路由技巧（Bias / 分组 / 缩放） | 共享专家机制 |
| --- | :---: | :---: | :---: | --- | --- |
| **Qwen3-235B-A22B** | 128 / Top-8 | 6.3% | Softmax | 无 Bias / 无分组 / 无缩放 | 无共享专家 |
| **DeepSeek-V3.2** | 256 / Top-8 | 3.1% | Sigmoid | Correction Bias + 8 路分组路由 + `×2.5` 缩放 | 直接相加（无门控） |
| **DeepSeek-V4.1** | 384 / Top-6 | 1.6% | SqrtSoftplus | Correction Bias + 无分组 + `×1.5` 缩放 | 直接相加（无门控） |
| **Qwen3.8-Flash-Next** | 512 / Top-10 | 2.0% | Softmax | 无 Bias / 无分组 / 无缩放 | **逐 Token Sigmoid 门控** |
| **Qwen4-35B-A3B** | **256 / Top-8** | **3.1%** | **Softmax** | **极简路由（无 Bias / 无分组 / 无缩放 + aux=0.001）** | **逐 Token Sigmoid 门控** |

> **选型洞察**：相比 DeepSeek 系列层层叠加的 Sigmoid 路由、动态校正偏置和分组限流，Qwen4 采取了**“极简路由器 + 256 细粒度专家 + 门控共享专家”**路线——实现更干净、CUDA 路由核（`MoeTopkRouter`）仅需 3.8 µs，且依托共享专家与细粒度切分天然降低路由不均风险。

---

### 2.2 Qwen4-35B-A3B 端到端全景架构、五处隐藏 Norm 与计算精度边界

理解了 MoE 模块后，我们用**从左到右的单主线算子数据流图**俯瞰整个 **Qwen4-35B-A3B** 的完整骨架（严格对齐 `config.json`、`modeling_qwen4_moe.py` 与 Omni-Runtime YAML）：

![Qwen4-35B-A3B 端到端算子全景架构图](./images/qwen4_35b_a3b_full_architecture.svg)
*图 2-2：Qwen4-35B-A3B 端到端算子全景架构图。长方形为算子模块，平行四边形为携带精确 Shape 的张量，顶部虚线展示 27L ViT 视觉特征与仅在 Layer 1 触发的 PLE n-gram 注入入口。*

阅读图 2-2 时，请重点抓住三个极其容易被初学者忽略的**全局架构特征**：

#### 特征 1：彻底取消了独立 RMSNorm 层（全部折叠进 5 个模块内部）
如果你去翻 Qwen4 源码，会惊讶地发现**根本找不到传统 Transformer 的 `input_layernorm`、`post_attention_layernorm` 和出口 `final_norm`**！Qwen4 把全网归一化精准折叠进了以下 **5 处**：
1. **超连接 `hc_norm`**：每个子层前及出口混合器里的分组零中心 RMSNorm（取代了传统的 Pre-LN 和 Final-LN）；
2. **全注意力 `q_norm / k_norm`**：QSA 主分支 256 维零中心 RMSNorm；
3. **QSA 索引器 `q_layernorm / k_layernorm`**：128 维零中心 RMSNorm；
4. **线性注意力 `RMSNormGated`**：GDN 输出前的标准 RMSNorm（**注意：唯一不加 `+1.0` 的 Norm**）+ Sigmoid 门控；
5. **PLE 三组 `norm_*`**：`norm_key`、`norm_query`、`norm_conv`（4 路分组零中心 RMSNorm）。

*(注：所谓“零中心 Gemma RMSNorm”，即权重 `w` 在 checkpoint 中以 `0` 为中心初始化，计算时乘 `(1 + w)`；Omni-Runtime 在 GGUF 转换脚本中已将 `+1.0` 预折叠进权重，唯有 GDN 的 `ssm_norm` 保持标准不加 1.0。)*

#### 特征 2：全算子 BF16 / FP32 计算精度边界（引擎实现排雷指南）
写 C++ CUDA 推理引擎时，**哪里能用 BF16、哪里必须升 FP32** 直接决定模型会不会输出乱码或 NaN。与标准 Llama 相比，Qwen4 **多了 4 个 FP32 数值敏感点**（GDN 衰减 `g`、GDN 递归状态 `S`、QSA 块打分/池化、PLE 三组 Norm），**少了 2 个设计**（无 logit softcap，无独立 post-norm）：

| 算子 / 阶段 | 输入精度 | 内部计算 / 状态精度 | 输出精度 | 工程稳定性说明 |
| --- | :---: | :---: | :---: | --- |
| `hc_norm` / `q_norm` / `k_norm` / PLE 3×Norm | BF16 | **FP32** | BF16 | 平方均值与 `rsqrt` 必须 FP32，防止方差溢出 |
| HC `down / up + silu / sigmoid` | BF16 | BF16（CUDA 寄存器 FMA FP32） | BF16 | Decode 融合核消除 8192 维中间写回 |
| `q / k / v / o` 投影 & 专家 GEMM & `lm_head` | BF16（或低比特权重） | **FP32 累加** | BF16 | NVFP4/FP8/Q8 反量化点积均在 FP32 累加 |
| Partial 3D M-RoPE | BF16 | **cos/sin 在 FP32 生成** | BF16 | 仅旋转前 64/256 维，$\theta = 10^7$ |
| **QSA 索引器（4:1 池化 + ReLU 打分 + Top-K）** | BF16 | **FP32** | 索引 `int32/int64` | 避免 BF16 精度不足导致 Top-512 块排序错乱 |
| **GDN 衰减门 `g` & 递归状态 `S`** | BF16 | **强保 FP32** | **FP32** | **防雷**：低精度算 `exp(A_log)` 易溢出成 `-inf` 致全盘 NaN！ |
| `RMSNormGated`（GDN 输出门控） | BF16 | **Norm FP32 + Gate FP32** | BF16 | 门控已从 Qwen3.6 的 SiLU 升级为非负 Sigmoid |
| MoE 路由 `Softmax` | BF16 | **FP32** | 权重 BF16 / FP32 | 保证 256 路归一化与 Top-8 稳定 |

#### 特征 3：精确核对后的 1M 上下文状态显存实账
| 状态项 | 每 Token 占用 | 1M (1,048,576) 上下文总占用 | 备注 |
| --- | :---: | ---: | --- |
| **10 层 QSA KV Cache**（2 KV 头 × 256 维 × K/V × BF16） | `20 KiB / tok` | **`20.00 GiB`** | 比 40 层全注意力直接省掉 **60 GiB**！ |
| **30 层 GDN 递归状态**（`[B, 32, 128, 128]` FP32） | **与长度无关** | **`60.00 MiB`** | 单层仅 `2 MiB`，长度从 1K 涨到 1M 显存零增长 |
| **卷积与历史状态**（30L GDN Conv + L1 PLE Conv + n-gram 历史） | **与长度无关** | **`~3.1 MiB`** | GDN 30×8192×3 F32 (`2.81 MiB`) + PLE 8192×9 F32 (`0.28 MiB`) |
| **10 层 QSA 压缩索引 Key 缓存**（每 4 tok 存 1 个 128D 向量） | `640 B (BF16)` / `320 B (FP8)` | **`640 MiB` (BF16) / `320 MiB` (FP8)** | 10 层合计（Omni-Runtime F32 缓存为 `1.25 GiB`；单层 BF16 为 `64 MiB`） |

---

### 2.3 从输入到逐个输出 Token：Qwen4-35B-A3B 完整推理流程详解（Prefill → Decode）

为了彻底看懂 Qwen4-35B-A3B 的真实运行过程，我们不再笼统概括，而是像**单步调试器**一样，使用本地 `RadixArk/Qwen4-35B-A3B-NVFP4` 真实 `tiktoken.model` 分词 ID 与 Omni-Runtime 真实张量 Shape，完整追踪一条请求——**用户输入 `“请用 CUDA 写矩阵乘法”`**——从原始字符串进入模型，到经历 **Prefill（预填充）** 吐出第 1 个词，再经 **Decode（自回归循环）** 一个接一个输出完整回答（以及可选的 **DFlash2 块扩散投机加速**）的每一步细节与精确维度变化！

![Qwen4-35B-A3B 完整端到端推理流程：Prefill 到 Decode 自回归循环](./images/qwen4_moe_working_example.svg)
*图 2-3：Qwen4-35B-A3B 完整端到端推理流程图——上半部展示 Prefill 一次性处理 `S = 14` 个 Prompt Token 并构建 4 类驻留缓存；中部展示 Decode 阶段逐个生成 Token（`S = 1, T = 15, 16, ...`）的自回归闭环；底部展示三种实际工程批处理工况。*

---

#### 2.3.1 第 0 步：输入组装、真实分词与（可选）多模态视觉编码

在数据进入 40 层语言主干之前，前端预处理模块（Omni-Runtime [processor.cc](../Omni-Runtime/models/components/qwen_multimodal/processor.cc) & [chat_template.cc](../Omni-Runtime/inference/tokenizer/chat_template.cc)）会完成三件事：

1. **ChatML 对话模板包装与真实 `tiktoken` 分词**：  
   用户输入 `“请用 CUDA 写矩阵乘法”` 先被包装为标准对话文本：
   ```text
   <|im_start|>user\n请用 CUDA 写矩阵乘法<|im_end|>\n<|im_start|>assistant\n
   ```
   经本地真实 `tiktoken.model` 编码，精确产出 **`S = 14` 个 Token**（单并发 `B = 1`，输入张量 **`input_ids: int32 [1, 14]`**）：

   | 位置 `pos` | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
   | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
   | **文本片段** | `<\|im_start\|>` | `user` | `\n` | `请用` | ` CUDA` | ` ` | `写` | `矩阵` | `乘法` | `<\|im_end\|>` | `\n` | `<\|im_start\|>` | `assistant` | `\n` |
   | **真实 Token ID** | `248045` | `846` | `198` | `139054` | `52965` | `220` | `96674` | `110976` | `124158` | `248046` | `198` | `248045` | `74455` | `198` |

2. **构造 3D M-RoPE 位置坐标 `positions: int32 [3, 14]`**：  
   因为 Qwen4 原生支持图像/视频，所有 Token 统一携带 `(T 时间, H 高度, W 宽度)` 三轴位置坐标。纯文本模式下三轴坐标完全相同：
   ```text
   positions[0] (T轴): [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
   positions[1] (H轴): [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
   positions[2] (W轴): [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
   ```
   同时初始化设备端缓存写入指针 `cache_position = 0`、PLE 历史缓冲 `ple_history = [248044, 248044]`（双 `<|endoftext|>`），以及清零全部 GDN 递归/卷积状态与 PLE 卷积状态。

3. **【可选多模态分支】如果用户同时上传了一张 `640 × 480` 的图片**：  
   模板中会先插入 `<|vision_start|>(248053) <|image_pad|>(248056) <|vision_end|>(248054)`，图片经 27 层 ViT 逐级压缩维度：
   ```text
   原始图像 RGB uint8 [480, 640, 3]
     ──► ImagePatchPreprocess (16×16 切块 + 归一化) ──► vision_patches BF16 [1200, 3, 16, 16]   (30×40=1200 patches)
     ──► PairedPatchEmbedding (768→1152) + GridPositionEmbedding (48×48插值 + 2×2块重排) ──► [1200, 1152]
     ──► 27 × ViT Block (LN → QKV[1200,3456] → 2D RoPE → MHA 16H×72D → FFN 4304 GELU)  ──► [1200, 1152]
     ──► 2×2 Spatial PatchMerger: 零拷贝视作 [300, 4608] → Linear(4608→4608)+GELU → Linear(4608→2048)
     ──► image_embedding BF16 [300, 2048]
   ```
   随后序列中的 1 个 `<|image_pad|>` 被展开成 `300` 个连续的 `248056`（总长度变为 `S = 14 + 2 + 300 = 316`），并为这 300 个视觉位置填入 2D `(row, col)` 网格坐标（详见 `processor.cc`）。进入语言主干的流程与纯文本完全一致，下文以纯文本 **`S = 14`** 为例继续单步追踪。

---

#### 2.3.2 阶段一 · Prefill（`S = 14, T = 14`）：完整追踪第一个 3:1 周期（Layer 0 → Layer 3）

Prefill 阶段一次性把全部 `14` 个 Token 并行送入 GPU，目标有两个：**① 填满 4 类历史状态缓存；② 计算最后一个位置的语义表示以产出第 1 个回答词**。下面我们用**两张逐算子高清流程图**走完完整的第一个 3:1 周期（`Layer 0 → Layer 1 → Layer 2 → Layer 3`）：

##### Step 1 & Step 2 · 入口词嵌入、4 流扩展与 `Layer 0`（标准 GDN 线性注意力层 + MoE）

![Prefill Step 1 入口词嵌入与 Step 2 Layer 0 完整 GDN + MoE 维度流](./images/prefill_step1_and_layer0_gdn.svg)
*图 2-4：Prefill 追踪（上）——从 `input_ids [1, 14]` 经过 Embedding 与 4 路残差流扩展，完整流经 `Layer 0` 的 Attn-HC 读出、Gated DeltaNet 线性注意力（含 2 份持久化状态落盘）、Attn-HC 回写与 256 专家 MoE。*

对照图 2-4 抓住 4 个核心维度变化要点：
1. **Step 1 入口扩流**：`input_ids [1, 14]` 查词表得 `hidden [1, 14, 2048]`（若带图片，此时将 ViT 视觉切片 `[300, 2048]` 覆写到 `<|image_pad|>` 位置），随后复制 4 份得到 **`hc_hidden [1, 14, 4, 2048]`**（展平为 `[1, 14, 8192]`）；刚进入 Layer 0 时 4 条流相同，随逐层注入权重不同迅速分化。
2. **Attn-HC 读出与回写（紫色模块）**：读出先做 4 组独立 `GroupedRmsNorm` 产生 **`hc_normed [1, 14, 8192]`**（注意图中虚线：**这份 `hc_normed` 会留存到 GDN 结束后用来算 4 路注入权重**），再经低秩瓶颈 `8192 → 256 (SiLU/4) → 8192` 做 4 路加权均值输出 **`block_input [1, 14, 2048]`**；GDN 算完 `projected [1, 14, 2048]` 后，由 `inject [1, 14, 4]` 乘 `2·σ(·/4)` 独立加回 4 条流（**写回时不混流**）。
3. **Gated DeltaNet 线性注意力（绿色模块）**：`block_input` 并行投出 `qkv [1, 14, 8192]`、`z [1, 14, 4096]`、`alpha/beta [1, 14, 32]`；经 `CausalConv1d(k=4)` 落盘 **`conv_state [8192, 3]`**（96 KiB），再经 `GatedDeltaNet`（Chunk=64 并行）将全部 14 个词的信息压缩落盘进恒定 **`recurrent_state FP32 [32, 128, 128]`（2 MiB）**；最后过标准 `RmsNorm(128)`（不加 +1）+ `SigmoidGate(z)` + `ssm_out (4096→2048)` 输出。
4. **MoE 混合专家（底部蓝色模块）**：经 `MLP-HC 读出` 得 `[1, 14, 2048]`，Router 为每个词挑出 Top-8 路由专家（中间 SwiGLU 维度 `[14, 8, 512]`），加上常驻 BF16 `Shared Expert × σ(sh_gate_logit [14, 1])`，最后经 `MLP-HC 回写` 回到 `hc_hidden [1, 14, 4, 2048]`，**`Layer 0` 完成**！

---

##### Step 3 & Step 4 · `Layer 1`（独有 20.48B PLE 注入）与 `Layer 3`（首个 QSA 稀疏全注意力层）

![Prefill Step 3 Layer 1 PLE 注入与 Step 4 Layer 3 首个 QSA 稀疏全注意力维度流](./images/prefill_layer1_ple_and_layer3_qsa.svg)
*图 2-5：Prefill 追踪（下）——上半部展示全网唯一挂载在 `Layer 1` 入口的 20.48B FP8 PLE 查表与扩张卷积；下半部展示 `Layer 3` 首个 QSA 层的 8:1 GQA 主分支与 4:1 无权重压缩索引器并行维度流。*

对照图 2-5 抓住这两层的核心细节：
1. **Step 3 · `Layer 1` 独有 PLE 注入（顶部粉色区块）**：
   - 在 `Layer 1` 的 Attn-HC 之前，先把 `input_ids [14]` 拼上初始 `ple_history [2] = [248044, 248044]`，经 16 头素数哈希查 19.07 GiB FP8 大表得 **`ple_embd [14, 2048]`**，并立即将 **`ple_history`** 原地更新为末尾 2 词 **`[74455("assistant"), 198("\n")]`**（原理手算详见 [2.5 节](#25-零门槛彻底搞懂-qwen4-35b-a3b-的-ple-与-n-gram-表大白话手算--prefilldecode-实例--官方公式--全链路源码)）；
   - `ple_embd` 投影出 4 路匹配键 `K [14, 4, 2048]` 与共享值 `V [14, 2048]`，与归一化后的当前 4 路残差流 `Q [14, 4, 2048]` 一起进入 `PleGateValue` 产出 `ple_gated [14, 8192]`；
   - 经 `norm_conv` 与 `DilatedCausalConv1dAdd (k=4, d=3)`，落盘 **`ple_conv_state [8192, 9]`**（288 KiB），以双重残差 `H' = H + ple_gated + SiLU(Conv)` 更新 `hc_hidden [1, 14, 8192]`；随后 `Layer 1` 和 `Layer 2` 继续走与 Layer 0 相同的 GDN + MoE。
2. **Step 4 · `Layer 3` 首个 QSA 稀疏全注意力层（底部蓝色区块）**：
   - **分支 A（8:1 GQA 主分支）**：`attn_q` 投出 `[14, 8192]`，由 `SplitGatedQuery` 一分为二拆出 **`Q [14, 16, 256]`** 和直通末端的 **`attention_gate [14, 16, 256]`**；`attn_k/v` 投出仅 2 个 KV 头 **`K, V [14, 2, 256]`**；过 256 维 QK-RMSNorm 和仅旋转前 64 维的 `Partial M-RoPE [11,11,10]` 后，写入 **`key_cache / value_cache [0:14, 2, 256]`**；
   - **分支 B（4:1 压缩索引器）**：`qsa_qk` 投出 `[14, 640]`，`QsaIndexCompress` 拆出 `index_q [14, 4, 128]`，并将索引 K 每 4 个词做均值池化 + Norm + 组首 M-RoPE：**位置 `0..11` 刚好凑满 3 块写入 `compressed_k [0:3, 128]`，余下位置 `12, 13`（`14 % 4 = 2`）暂存进 `pending_keys [0:2, 128]`**，等待 Decode 凑满 4 格！
   - **融合输出**：当前 `T = 14 ≤ 2048`，`QsaSparseAttention` 零开销跳过 Stage-1 直接做因果 8:1 GQA（长文 `T > 2048` 时则由 Stage-1 选出 `≤ 512` 块、将 KV 算量锁死在 `≤ 2048` 词），输出 `[14, 4096]` 经 `SigmoidGate(gate)` 与 `o_proj (4096→2048)` 得 `projected [1, 14, 2048]`，再经 HC 回写 + MoE，**首个 3:1 周期（Layer 0～3）完整闭合**！

##### Step 5 · 走完剩余 36 层与长文分块机制
- `Layer 4..39` 严格重复 9 轮 `[3×GDN → 1×QSA]`（若开启 DFlash2，还会顺手在 Layer `20, 24, 28, 32, 36` 的 `block_input` 处经 `DSpineTapCopy` 采出 5 层特征 `tapped_hidden [14, 5, 2048]`）；
- **长 Prompt 分块（`S > 512`）**：如果用户输入长达 20,000 个词，Omni-Runtime 不会一次把 20K 撑爆显存工作区，而是按 `kPrefillBatchTokens = 512` 切成多个 512 块，复用同一张常驻 **`prefill_plan_512`** CUDA Graph 循环推进——第 1 块写好的 `ple_history`、GDN `conv/recurrent_state`、QSA `KV Cache / pending_keys` 由第 2 块无缝承接！

---

#### 2.3.3 Prefill 出口：为什么只切最后 1 个位置？第 1 个 Token `y₁` 如何诞生？

走出第 40 层（`Layer 39`）后，我们手上有全部 14 个位置的最终 4 路隐状态 **`hc_hidden [1, 14, 8192]`**。因为自回归模型中每个位置 $i$ 预测的都是下一个词 $i+1$，所以**读完整个 Prompt 后预测回答第 1 个词，只需切出最后一个位置（下标 `13`，对应 `"\n"`）送进词头**，绝不对前面 13 个位置浪费算力计算 248K 词表！

![Prefill 末位切片出口与 Decode Step 1～2 动态缓存演进图](./images/prefill_exit_and_decode_step.svg)
*图 2-6：上半部展示 Prefill 末位切片 `[1, 14, 8192] → [1, 1, 8192]` 经 Final HC Mixer 与在线 Q8_0 LM Head 诞生第 1 个词 `y₁ = "<think>" (248068)`；下半部直观对比 Decode Step 1 (`pos=14`) 与 Step 2 (`pos=15`) 的缓存演进。*

对照图 2-6 上半部可以看到：
- 切出的 `last_hc_hidden [1, 1, 8192]` 先经过 `Final HC Mixer`（`use_combine = False`，**兼作全网唯一的最终归一化层**）压成 `final_hidden [1, 1, 2048]`；
- 再乘以 Omni-Runtime 加载期在线打包好的 `Q8_0` 词头 `output.weight [248320, 2048]`（体积从 970 MiB 降至 540 MiB），得到 **`logits [1, 1, 248320]`**；
- 经过采样器（`Argmax` 或全 GPU `MaskedTopPSample`）选出第 1 个回答词 **`y₁ = 248068`（`<think>`）**——至此 **TTFT（首字延迟）计时结束**！
- 此时显存中已定格 4 类完整历史状态：`used_token_count = 14`，`cache_position = 14`，`ple_history = [74455, 198]`，10 层 QSA 各有 `3` 个完整压缩块与 `2` 格 `pending_keys`。

---

#### 2.3.4 阶段二 · Decode 自回归循环（`S = 1`）：逐词追踪 Step 1 (`T=15`) 与 Step 2 (`T=16`)

进入 Decode 后，**之前的 14 个 Prompt Token 彻底封存进缓存，永远不再重算！** 引擎把 `y₁ = 248068` 放进设备缓冲 `sample[0]`，反复运行同一张常驻 CUDA Graph（`decode_plan`），每步 `S = 1`：

##### ▶ Decode 第 1 步（输入 `y₁ = "<think>" (248068)`，`positions = [14, 14, 14]`，`cache_position = 14`，有效总长 `T: 14 → 15`）
1. **入口**：`sample [1]` → `Embedding` → `[1, 2048]` → `HyperConnectionExpand` → **`hc_hidden [1, 8192]`**（注意：所有激活张量的序列维全部从 `14` 缩成了 **`1`**！）。
2. **`Layer 1` PLE（传送带式查表）**：
   - 把 `ple_history = [74455("assistant"), 198("\n")]` 拼上新词 `248068("<think>")`，GPU 仅启动 `1×16 = 16` 个 Block 随机抓 **2 KB** FP8 数据得 `ple_embd [1, 2048]`；
   - 算完门控后从 `ple_conv_state [8192, 9]` 取 `t-9, t-6, t-3` 与当前 `t` 做 1 步卷积；
   - 更新状态：`ple_history` 左移 1 格变为 **`[198("\n"), 248068("<think>")]`**，`ple_conv_state` 左移 1 格。
3. **30 层 GDN（零历史扫描，$O(1)$ 恒定速度）**：
   - `block_input [1, 2048]` 走 SM120 流式 GEMV（`L1::no_allocate.L2::256B`）得 `qkv [1, 8192]`、`z [1, 4096]`、`alpha/beta [1, 32]`；
   - `CausalConv1d` 读 `conv_state [8192, 3]` 滚动 1 步；
   - 寄存器常驻核 `DeltaNetImpl` 对固定 `recurrent_state [32, 128, 128]` 做 1 步递推得 `delta [1, 4096]` → `RmsNorm → SigmoidGate → out_proj` → `projected [1, 2048]`。
4. **10 层 QSA（增量追加 1 个 KV + 暂存第 3 格索引）**：
   - 算出 `Q [1, 16, 256]`、`K/V [1, 2, 256]`，由 `StoreKvCache` 追加写入 **`key_cache / value_cache[14]`**（历史 KV 有效范围变为 `[0:15, 2, 256]`）；
   - `QsaIndexCompress` 计算槽位 `14 % 4 = 2`，把当前索引 K 存入 `qsa_pending_keys[2]`（第 3 格，尚未凑满 4 格）；
   - `QsaDecodeSplitImpl`（Split-K 16 分区 + 8:1 GQA 共享 KV）用 `Q [1, 16, 256]` 注意力扫描 `[0:15, 2, 256]`（长文 `T > 2048` 时则仅扫描 Stage-1 选出的 `[≤2048, 2, 256]`！）→ `SigmoidGate → o_proj` → `projected [1, 2048]`。
5. **40 层 MoE（单词仅唤醒 8 专家）**：
   - `block_input [1, 2048]` → Router 选出 `expert_ids [1, 8]` → 仅读取 8 个路由专家（NVFP4 每层 14.2 MiB，40 层共 0.57 GB）+ 1 个共享专家 → `projected [1, 2048]`。
6. **出口采样与设备端指针自增**：
   - `Final HC Mixer [1, 8192] → [1, 2048]` → `LM Head (Q8_0)` → `logits [1, 248320]` → 采样出第 2 个词 **`y₂ = 97887`（`"需求"`）**，写回 `sample[0]` 并解码为 UTF-8 实时推送给用户！
   - `AdvanceSequence` 在 GPU 端直接执行 `positions += 1`（变 `[15, 15, 15]`）和 `cache_position += 1`（变 `15`），**无需 Host 重绑任何地址**。

##### ▶ Decode 第 2 步（输入 `y₂ = "需求" (97887)`，`cache_position = 15`，有效总长 `T: 15 → 16`）
- 流程与第 1 步完全一致，重点观察 **QSA 索引块在 `pos = 15` 处的“凑满触发”**：
  - `15 % 4 == 3`（刚好填满第 4 格！）→ `QsaIndexCompress` 立即对 `qsa_pending_keys[0..3]`（对应位置 `12, 13, 14, 15`）求 4 词均值池化 → 零中心 K-Norm → 用组首位置 `12`（`pending_positions[0]`）做 64 维 M-RoPE → **写入第 4 个压缩块 `qsa_compressed_k[3, 128]`**！
- 步末产出 `y₃ = 96847`（`"分析"`），`ple_history` 滑变为 `[248068("<think>"), 97887("需求")]`……

##### ▶ 循环终止判定
重复上述 Decode 循环：`"<think>" → "需求" → "分析" → … → "</think>"(248069) → "__"(548) → "global"(9461) → "__"(548) → …`，直到满足以下任一条件立即结束：
1. 采样到终止符 **`<|im_end|>` (`248046`)** 或 **`<|endoftext|>` (`248044`)**；
2. 命中请求指定的 `stop_sequences` 或到达 `max_new_tokens` 上限；
3. 收到前端 `/v1/cancel` 原子取消信号（思考模式下若触达 `thinking_budget_tokens`，服务端还会自动补闭合 `</think>\n` 并借 Prefix Cache 续写正文）。

---

#### 2.3.5 全链路张量 Shape 与缓存变化总览表（Prefill vs Decode vs Verify）

下面这张表把 3 种运行模式下所有关键张量的精确维度并排对照，方便随时查阅（单并发 `B = 1`，省略前导 `1`）：

| 所在阶段 / 算子 | 张量名 | Prefill（`S = 14`, `T = 14`） | Decode 第 1 步（`S = 1`, `T = 15`） | DFlash2 Verify（`S = 8`） | 随总长度 `T` 如何变化？ |
| --- | --- | :---: | :---: | :---: | --- |
| **输入** | `token_input` / `positions` | `[14]` / `[3, 14]` | `[1]` / `[3, 1]` | `[8]` / `[3, 8]` | 仅取决于本次批宽 `S` |
| **嵌入与 4 流** | `hidden` → `hc_hidden` | `[14, 2048]` → `[14, 8192]` | `[1, 2048]` → `[1, 8192]` | `[8, 2048]` → `[8, 8192]` | 与 `T` 无关 |
| **HC Mix/Combine** | `hc_down` / `block_input` / `hc_inject` | `[14, 256]` / `[14, 2048]` / `[14, 4]` | `[1, 256]` / `[1, 2048]` / `[1, 4]` | `[8, 256]` / `[8, 2048]` / `[8, 4]` | 与 `T` 无关 |
| **L1 PLE 查表** | `ple_embd` / `ple_gated` | `[14, 2048]` / `[14, 8192]` | `[1, 2048]` / `[1, 8192]` | `[8, 2048]` / `[8, 8192]` | 与 `T` 无关（每次读 2KB/词） |
| **L1 PLE 状态** | 💾 `ple_history` / `ple_conv_state` | `[2]` / `[8192, 9]` | `[2]` / `[8192, 9]` | `[2]` / `[8192, 9]` | **恒定不变（$O(1)$）** |
| **30L GDN 激活** | `qkv` / `z` / `alpha,beta` / `delta` | `[14, 8192]` / `[14, 4096]` / `[14, 32]` | `[1, 8192]` / `[1, 4096]` / `[1, 32]` | `[8, 8192]` / `[8, 4096]` / `[8, 32]` | 与 `T` 无关 |
| **30L GDN 状态** | 💾 `conv_state` / `recurrent_state` | `[8192, 3]` / `[32, 128, 128]` | `[8192, 3]` / `[32, 128, 128]` | `[8192, 3]` / `[32, 128, 128]` | **恒定不变（60 MiB，$O(1)$）** |
| **10L QSA 激活** | `Q` / `K,V` / `qsa_index_q` | `[14,16,256]`/`[14,2,256]`/`[14,4,128]` | `[1,16,256]`/`[1,2,256]`/`[1,4,128]` | `[8,16,256]`/`[8,2,256]`/`[8,4,128]` | 与 `T` 无关 |
| **10L QSA 缓存** | 💾 `key/value_cache`（有效区） | `[14, 2, 256]` | `[15, 2, 256]`（每步 `+1`） | `[T+8, 2, 256]` | **线性增长（但仅 10 层 2 KV）** |
| **10L QSA 索引** | 💾 `compressed_k` / `pending_keys` | `[3, 128]` / `[4, 128]`(占2格) | `[3, 128]` / `[4, 128]`(占3格) | `[⌊(T+8)/4⌋, 128]` | 每满 4 步 `+1` 块；计算锁死 `≤512` 块 |
| **40L MoE** | `moe_logits` / `ids` / `inter` | `[14,256]` / `[14,8]` / `[14,8,512]` | `[1,256]` / `[1,8]` / `[1,8,512]` | `[8,256]` / `[8,8]` / `[8,8,512]` | 与 `T` 无关 |
| **出口词头** | `final_hidden` → `logits` → `sample` | **`[1, 2048]`** → `[1, 248320]` → `[1]` | `[1, 2048]` → `[1, 248320]` → `[1]` | **`[8, 2048]`** → `[8, 248320]` → `[8]` | Prefill 只切末位；Verify 全算 `S` 行 |

---

#### 2.3.6 进阶闭环：DFlash2 块扩散投机验证（`S = 8`）如何嵌入 Decode 循环？

单步 Decode（`S = 1`）每生成 1 个词就要搬运 ~4.66 GB 权重，GPU 计算单元大量空闲。在 Omni-Runtime 中开启 **DFlash2** 后，Decode 循环无缝升级为“**起草 7 词 → 主模型一次验证 8 词 → 提交/回滚**”四步闭环：

1. **特征采集（Tap）**：主模型跑完上一步时，已在 Layer `20, 24, 28, 32, 36` 的 `block_input` 处采集了 5 层隐特征 `tapped_hidden [S_acc, 5, 2048]`，经 `fc` 融合后追加写入 DFlash2 自己的 2048 滑窗 KV 缓存；
2. **并行起草（Draft）**：5 层 DFlash2-FP8 草稿模型（仅 ~0.5 GiB）以当前确认词 `y_k` + 7 个 `<|MASK|>(248077)` 构成长度 `8` 的块，一次前向并行猜出未来 7 个草稿词 `[d₁, d₂, …, d₇]`；
3. **单次并行验证（Verify，`S = 8`）**：
   - 先 1 次大块 D2D 拷贝把整块 `recurrent_state_arena`（含 30L GDN + L1 PLE + 10L QSA pending）备份到 `backup_recurrent_state_arena`；
   - 把 `[y_k, d₁, …, d₇]` 拼成 `tokens [8]` 喂给常驻 **`verify_plans[8]`**：GDN 在寄存器内连算 8 步只写回 1 次状态，MoE 经 64 线程 Warp-Ballot 去重分组复用专家权重，出口一次性算出全部 8 行的 **`logits [8, 248320]`**，并采样出 8 个目标模型预测 `[p₀, p₁, …, p₇]`（随机采样时走全 GPU 无偏拒绝采样）；
4. **比对提交与零权重回滚（Commit / Replay）**：
   - 从左到右比对草稿与目标：`d₁ == p₀ ?`、`d₂ == p₁ ?` …… 假设前 `5` 个草稿全部猜中、第 6 个不匹配，则**这一步直接产出 `5 + 1 = 6` 个严格无损的 Token** `[p₀, p₁, p₂, p₃, p₄, p₅]`！
   - 若接受步数 `a < 8`，先 1 次 D2D 还原 `backup_recurrent_state_arena`，再跑常驻 **`replay_plans[a]`**（直接用 Verify 留存的 `verify_qkv / verify_ple_conv_in / verify_qsa_qk` 重放前 `a` 步状态，**零矩阵权重读取**），最后经 `AdvancePleHistory` 精准推进 `ple_history` 并将 `cache_position` 与 `positions` 加上 `a`！
   - **实测效果**：在 DGX Spark (GB10) 上，纯文本 Decode 速度从无投机的 **54.30 tok/s** 一举飙升至 **153.58 tok/s**（平均每步推进 $\tau = 5.83$ 个词）！

---

### 2.4 4 路超连接（Hyper-Connections / GatedResidual）与对标 DeepSeek-V4.1 mHC

#### 1) 为什么要把 1 条残差流拆成 4 条？
传统 Transformer 从第 0 层到第 40 层始终只有**一条** 2048 维残差主干 `x = x + Block(Norm(x))`。深层网络里，所有注意力、语法、推理与事实信息被迫不断叠加进同一条通道，极易引发**梯度消失与表示坍塌（Representation Collapse）**（见 *Hyper-Connections*, arXiv:2409.19606）。

Qwen4 的解法是设置 **`hc_count = 4, hc_lowrank = 256`**，用 **`GatedResidual`** 统一取代了传统残差与 Pre-LN：
1. **读出与混流（Mix：4 → 1）**：先把 4 条流 `[B, S, 4, 2048]` 各自独立做零中心分组归一化（`hc_norm`），再经低秩瓶颈 `down [8192→256] → SiLU(·/4) → up [256→8192] → Sigmoid` 产出 **8192 个逐元素门控权重**，最后对 4 条归一化流做**加权平均（`mean` 而非 `sum`，防止幅值随流数膨胀）**得到 1 条 `[B, S, 2048]` 送入子层。
2. **回写与独立注入（Combine：1 → 4）**：子层算完 `[B, S, 2048]` 后，利用读出阶段缓存的归一化状态过 `block_inject_weight [8192→4]` 再乘 **`2 × sigmoid(·/4)`**（取值范围 `(0, 2)`，初始化为 1 附近），独立加回各条残差流：$H_c \leftarrow H_c + \gamma_c \cdot y$（**写回时不跨流混合**）。
3. **出口混合器**：40 层结束后运行一个 `use_combine = False` 的 `GatedResidual`，只读出不注入，直接把 `[B, S, 8192]` 压回 `[B, S, 2048]` 送入 `lm_head`。

#### 2) 深度横向对标：Qwen4 GatedResidual vs DeepSeek-V4.1 mHC

两者都将残差流数设为 `N = 4`，但设计哲学**几乎完全相反**：

| 对比维度 | DeepSeek-V4.1 mHC（Manifold-Constrained HC） | Qwen4-35B-A3B GatedResidual |
| --- | --- | --- |
| **归一化与混流顺序** | **先混流、后归一**（`hc_pre` 混成 1 条再进 RMSNorm） | **先分组零中心归一、再混流**（`hc_norm` 内置在读出前） |
| **流间混合发生时机** | **写回时混流**（`hc_post` 用 `4×4` 矩阵互混 4 条流） | **读出时混流**（写回仅做逐流缩放加法，各流互不干扰） |
| **混合自由度（每 Token）** | 仅 **24 个**标量混合系数（加权求和） | **8,192 个**逐元素门控权重（低秩瓶颈 256，加权均值） |
| **稳定性约束手段** | **20 轮 Sinkhorn 迭代**强制混合矩阵双随机守恒 | 取消 Sinkhorn，改用 `Sigmoid` 有界门 + `mean` 控幅 |
| **单实例 / 全模型 HC 参数** | `491,547` (FP32) / 共 `42.27M` | `4,235,264` (BF16) / 共 **`343M`**（约 **8.6×**） |
| **工程权衡总结** | 参数极省、理论守恒强，但 20 轮迭代算子复杂 | 用多出 0.3B 参数换取 **340× 表达自由度**与极简高效 CUDA 融合核 |

---

### 2.5 零门槛彻底搞懂 Qwen4-35B-A3B 的 PLE 与 n-gram 表（大白话手算 → Prefill/Decode 实例 → 官方公式 → 全链路源码）

很多初学者在打开 `Qwen4-35B-A3B` 的 `config.json` 或权重文件时，都会被第 2 层（`ple_layer_ids: [2]`）外挂的那张 **20.48B 参数、全模型体积最大的单个张量（原版 BF16 占 41 GB，FP8 / NVFP4 版压缩为 19.07 GiB）** 搞得一头雾水：*什么是“哈希”？为什么要有“16 头”和“128 维”？表里到底存了什么？Prefill 和 Decode 阶段分别是怎么查这张表的？*

本节采用**由浅入深的渐进式写法**：**先扔掉专业黑话，用生活类比和小数字手算把底层直觉彻底打通**；再用同一段对话逐词演示 **Prefill 和 Decode 阶段怎么接力查表**；最后给出**官方 5 步精确公式、真实权重实测数值与 Omni-Runtime NVFP4 全链路工程源码**。

![Qwen4-35B-A3B Layer 1 PLE 与 20.48B n-gram 查表记忆机制全景流程图](./images/qwen4_ple_ngram_architecture.svg)
*图 2-7：Qwen4-35B-A3B Layer 1 PLE 与 20.48B n-gram 查表机制完整流程（涵盖 2/3-gram 窗口构造、跨 EOS 截断、16 头素数哈希、4 路感知门控及 `dilation=3` 扩张因果卷积）。*

---

#### 2.5.1 先用大白话搞懂：n-gram 表是什么？为什么叫 PLE？

一句话本质：**Qwen4-35B-A3B 的 n-gram 表就是一张挂载在语言主干第 2 层入口的“超大号可训练短语词向量表（`nn.Embedding`）”，是普通 Token Embedding 的多词组合升级版。**

对比一下普通词表和 n-gram 表，瞬间就能懂：
- **普通 Token Embedding（1-gram）**：模型入口处，每次只认**单个孤立 Token**。
  - 例如在 Qwen4 的 `tiktoken.model` 中，`"苹果"` 是 ID `99203`，`"手机"` 是 ID `97430`。单看 `"苹果"`，普通词表查出来的向量在 `"买了一部苹果手机"` 和 `"咬了一口苹果真甜"` 中**完全一模一样**——传统 Transformer 不得不消耗前几层宝贵的 Attention 与 MoE 算力，才能把相邻词拼出短语语义。
- **PLE n-gram 表（Per-Layer Embedding，2-gram + 3-gram）**：
  - **n-gram（N 元词组）**：把**当前词 + 前面 1～2 个历史词**绑在一起当成一个整体去查表，比如 2-gram `("苹果", "手机")`、`("学习", "框架")`，3-gram `("深度", "学习", "框架")`、`("CUDA", "矩阵", "乘法")`；
  - **PLE（Per-Layer Embedding）**：把这张 20.48B 的超大短语向量表挂载到**第 2 个解码器层（HF 1-based `ple_layer_ids: [2]`，即 0-based `Layer 1`）**入口，每处理 1 个 Token 只需做 **16 次极快的数组下标查表**（不涉及矩阵乘法，不计入 3B 激活算力），直接把短语背后的百科知识注入 4 路残差流！
  - **为什么不挂在 Layer 0 而挂在 Layer 1？** 因为查出来的短语向量不是盲目硬加进去的，而是需要拿**当前 4 路残差流 $H$ 作为 Query 去打分过滤**（`PleGateValue`）。先让 Layer 0 跑完 1 轮 GDN 线性注意力和 MoE，$H$ 已经吸收了上下文语境，此时在 Layer 1 入口再做门控，就能精准判断“这里的‘苹果’到底是水果还是手机品牌”。

---

#### 2.5.2 零基础拆解两大核心概念：“哈希公式”与“16 头 × 128 维”

##### 1) 为什么必须用“哈希”？逐符号拆解哈希公式！

普通词表只有 `248,320` 个词，给每个词留一行轻而易举（词 ID 是 `99581`，就去拿第 `99581` 行）。  
但如果我们想给 **“连续 3 个词的组合（3-gram）”** 建表，麻烦就大了：
- 全部可能的 3 词组合总数 = $248,320 \times 248,320 \times 248,320 \approx \mathbf{1.5 \times 10^{16}}$（**1.5 亿亿种**）！全世界的内存加起来都存不下 1.5 亿亿行；而且现实语言中 99.9999% 的胡乱拼接（如 `"马桶 微分 火星"`）根本不会出现。
- **解决办法**：我们只开约 **1,000 万个抽屉（行号 `0` 到 `10,000,018`）**，设计一道**简单的算术题**，把任意 2 个或 3 个词的 ID 扔进去一算，直接吐出一个 **`0` 到 `10,000,018` 之间的整数**当作抽屉号！  
  👉 **这道“把任意词组压缩成固定范围行号”的算术题，就叫“哈希（Hash）”！**

如果随便写 `(A + B + C) % 10000000` 会有两大毛病：① `"狗 咬 人"` 和 `"人 咬 狗"` 加起来相等（分不清词序）；② 三个 24.8 万以内的数相加最大才 74 万，全挤在最前面 74 万个抽屉里（严重扎堆）。

因此 Qwen4 采用了只需 **3 种基础运算（乘、异或、取余）** 的哈希公式（设 `A` 为前前个词、`B` 为前一个词、`C` 为当前词）：

```text
2-gram（只看 B 和 C）：  mix = (C × m0)  ^  (B × m1)
3-gram（看 A、B、C）：   mix = (C × m0)  ^  (B × m1)  ^  (A × m2)

最终抽屉号：             slot = mix % 抽屉总数
```

逐个符号看它在干什么：
1. **`× m0 / m1 / m2`（乘以 3 个固定超大奇数）**：相当于给“当前词 / 前 1 词 / 前 2 词”贴上不同的位置密码——既彻底区分了 `"狗 咬 人"` 与 `"人 咬 狗"` 的顺序，又把结果打散成 64 位天文数字，均匀铺满全部 1,000 万个抽屉；
2. **`^`（按位异或 XOR）**：把两个数写成二进制，**同一位“相同变 0，不同变 1”**（例如 `5 ^ 3`：`0101 ^ 0011 = 0110 = 6`）。GPU 上仅需 1 个时钟周期、无进位拖累，只要改动任意 1 个词的 ID，算出的 64 位结果就会彻底大变样；
3. **`%`（小学除法取余数 / 求模）**：不管 `mix` 有十几位，对抽屉总数（例如 `10,000,019`）取余数，结果**铁定落在 `[0, 10,000,018]` 之间**，保证是一个合法行号！（C++ 有符号取余若得负数，则 `+ 抽屉总数` 掰回正数。）

> **用小数字手算体验一次**：假设只有 `101` 个抽屉，`m0=13, m1=29`：
> - 词组 `("学习"=10, "框架"=20)`：`20×13 = 260 (100000100₂)`、`10×29 = 290 (100100010₂)` → 异或 `260 ^ 290 = 38` → `38 % 101 = 38`（去翻**第 38 号抽屉**）；
> - 颠倒顺序 `("框架"=20, "学习"=10)`：`10×13 = 130`、`20×29 = 580` → 异或 `130 ^ 580 = 710` → `710 % 101 = 3`（去翻**第 3 号抽屉**，完美区分顺序！）。

##### 2) 为什么要有“16 头”？每头为什么是“128 维”？（16 栋不同房间数的酒店类比）

只有 1,000 万个抽屉却要装几千万个常见词组，难免会出现两个无关词组碰巧算出同一个余数、挤进同一行（**哈希冲突 / 撞车**）。**“16 头 × 128 维”正是为了同时破解撞车和兼顾 2-gram / 3-gram：**

Qwen4 的语言主干需要一个 **`2048` 维**的短语向量。
- **笨办法（1 个头 × 2048 维）**：只建 1 栋 `1,000 万` 间房的大酒店，每间房存 2048 个小数。一旦 `"深度学习"` 和 `"红烧茄子"` 撞进同一间房，2048 个数**100% 全串味**！
- **Qwen4 的聪明办法（16 个头 × 128 维）**：把 2048 维竖着切成 **16 份**，每份 **`2048 ÷ 16 = 128` 维**！建 **16 栋房间数各不相同（全部是互不相等的质数！）的小酒店**：
  - **前 8 栋（Head 0 ～ Head 7）专门存 2-gram**：房间数依次为 `10,000,019`、`10,000,079`、…、`10,000,189`，每间房存 `128` 个数；
  - **后 8 栋（Head 8 ～ Head 15）专门存 3-gram**：房间数依次为 `10,000,223`、`10,000,229`、…、`10,000,339`，每间房存 `128` 个数。
- **防撞车奇迹**：哪怕 `"深度学习"` 和 `"红烧茄子"` 运气极差在 **Head 0**（模 `10,000,019`）撞进了同一间房，到了 **Head 1**（模 `10,000,079`）及后面 14 个质数头时，余数立刻分道扬镳！最终从 16 栋楼里各抓 1 行（`16 × 128 = 2048` 维）拼起来，**最多只有 1/16 受一点点干扰，其余 15/16 全是纯净记忆**！

为了方便 GPU 管理，这 16 栋楼在内存里**首尾摞成了一整张大表**（总行数 $\approx 16 \times 1000\text{ 万} \approx \mathbf{1.6\text{ 亿行}}$，512 对齐后为 `160,003,584` 行 × `128` 维 = **20.48B 参数**）。因此查第 `h` 个头时，最后要 **`+ offset[h]`**——就是跳过前面 `h` 栋楼的总房间数，直接定位到大表的绝对行号！

---

#### 2.5.3 表里存了什么内容？数据形态、语义含义与训练来源

##### 1) 打破误区：表里不存汉字也不存 Key，只存“纯浮点矩阵 + 4 个小配置数组”

精确读取本地 **`RadixArk/Qwen4-35B-A3B-NVFP4`** 权重文件，PLE 表对应的全部张量如下：

| HF Checkpoint 张量名（`model.language_model.layers.1.ple.ple_embedding.*`） | Omni-Runtime GGUF 张量名 | 数据类型 | 精确形状 | 真实内容与体积 |
| --- | --- | :---: | --- | --- |
| `ngram_embedding.shard_{0..127}.weight` | `blk.1.ple.ngram_embd.weight` | `FP8 E4M3FN`（原版 `BF16`） | HF：128 份 × `[1,250,028, 128]`<br>GGUF 合并：`[160,003,584, 128]` | **核心数据本体**：1.6 亿行 × 128 维纯浮点数；FP8 占 **`19.07 GiB`**（原版 BF16 占 `41 GB`） |
| `ngram_embedding.weight_scale` | `blk.1.ple.ngram_embd.scale` | `FP32` | `[1]` | 实测值为 **`0.005126953125`**（$= 21/4096$）；查出 FP8 字节后统一乘该标量还原真实浮点值 |
| `layer_multipliers` | `blk.1.ple.multipliers` | `INT64` | `[3]` | 实测值为 **`[23703573157769, 20109073645365, 8052911324071]`**（3 个固定 64 位大奇数乘子） |
| `ngram_heads_vocab_sizes` | `blk.1.ple.vocab_sizes` | `INT64` | `[16]` | 16 个递增素数 **`[10000019, 10000079, ..., 10000189, 10000223, ..., 10000339]`** |
| `ngram_heads_offsets` | `blk.1.ple.offsets` | `INT64` | `[16]` | 每个哈希头在 1.6 亿行大表中的起始行偏移 **`[0, 10000019, 20000098, ..., 80000960, ..., 150002747]`** |

内存里的物理排布就像一张首尾相接的 16 段长条浮点矩阵（每行 128 个数）：

```text
物理行号 (row_id)      │ 所属哈希头子表         │ 表内实测数据：128 个 FP8 字节 × 0.00512695 → 真实浮点数向量
───────────────────────┼────────────────────────┼─────────────────────────────────────────────────────────────────
0 ~ 10,000,018         │ Head 0  (2-gram #0)    │ ...
  └─ row 951,740       │   shard_0[951740]      │ [ 0.16406,  0.24609, -0.18457, -0.12305, -0.09229, -0.11279, ...]
10,000,019 ~ .097      │ Head 1  (2-gram #1)    │ ...
  └─ row 14,926,727    │   shard_11[1176419]    │ [ 0.24609,  0.09229,  0.03589, -0.02051,  0.32812,  0.22559, ...]
... (Head 2 ~ Head 7 同理，共 8 个 2-gram 素数子表) ...
80,000,960 ~ .182      │ Head 8  (3-gram #0)    │ ...
  └─ row 86,835,035    │   shard_69[583103]     │ [-0.24609,  0.24609,  0.45117, -0.18457,  0.06665, -0.05127, ...]
... (Head 9 ~ Head 15 为其余 7 个 3-gram 素数子表) ...
160,003,086 ~ .583     │ 末尾 498 行对齐填充     │ [ 0.00000,  0.00000,  0.00000,  0.00000, ...] (512 & 128-shard对齐)
```

##### 2) 这些浮点数有什么含义？这张表是怎么得到的？

- **语义含义**：表里每 16 行拼出的 2048 维浮点数，是模型在万亿语料中自发学出的**“短语隐式语义偏移量（Semantic Delta）”**——没有人工贴标签，但会在特征空间里把 `"苹果 + 手机"` 推向消费电子/品牌方向、把 `"一口 + 苹果"` 推向水果/食物方向、把 `"CUDA + 矩阵 + 乘法"` 推向 GPU 核函数编程知识方向，把 3B 激活主干从“背词组”中解放出来。
- **如何得到（4 步诞生）**：
  1. **建空壳与固定规则**：按 `config.json` 用 `nextprime` 生成 16 个质数表长、按 512 对齐得到 `160,003,584 × 128` 空表，并用 `SplitMix64`（`seed=1234`）生成 3 个固定奇数乘子；
  2. **随机初始化**：20.48B 表内浮点数全部随机初始化；末端的扩张卷积权重 `conv1d.weight` **初始化为全 0**，保证训练初期平滑接入；
  3. **预训练端到端“稀疏梯度更新”**：和普通 `nn.Embedding` 一样直接跟主干一起做 Next-Token Prediction；每次反向传播**只更新本次前向查到的那 16 行**，其余 1.6 亿行不动。高频短语经历百万次打磨后自然沉淀为高密度短语知识；
  4. **128 分片与 FP8 量化**：按 `split_ngram_parts=128` 切分落盘；官方 FP8 与 NVFP4 版将其对称量化为 `FP8 E4M3FN + 1 个 FP32 weight_scale`（41 GB → **19.07 GiB**）。

---

#### 2.5.4 完整对话实例：Prefill 阶段 vs Decode 阶段到底如何一步步使用 PLE 表？

这是理解 PLE 运行机制最关键的一节！我们用一段完整对话从头走到尾：
- **用户输入（Prompt，5 个词）**：`["我", "喜欢", "深度", "学习", "框架"]`
- **模型依次生成的回答**：`"它"` → `"很"` → `"好用"`

推理开始前，GPU 显存里维护着 **2 个极小的历史“小账本”**：
1. **`ple_history`（仅 2 个整数 = 8 字节！）**：专门记住**上一轮最后处理的 2 个词的 ID**。新对话启动时全填结束符 `[EOS, EOS]`（`[248044, 248044]`）；
2. **`ple_conv_state`（存最近 9 步的卷积输入 = 288 KiB）**：专门给 `dilation=3` 扩张卷积取 `t-3, t-6, t-9` 历史用，新对话启动时全为 `0`。

##### 阶段 A：Prefill 阶段（一次性并行吃进 5 个词，`token_count = 5`）

1. **拼上小账本，组成 7 格长条**：
   ```text
   下标：    0      1      2      3       4       5       6
   内容： [ EOS,   EOS,  "我", "喜欢", "深度", "学习", "框架" ]
          └─ ple_history ─┘ └───────── 本次输入的 5 个词 ─────────┘
   ```
2. **GPU 并行启动 `5个词 × 16个头 = 80` 个线程块同时查表**：每个词回头看自己左边 1～2 格，一次产出 **`ple_embd [5, 2048]`**：

   | 当前词 | Head 0～7 用到的 2-gram | Head 8～15 用到的 3-gram | 说明 |
   | :---: | --- | --- | --- |
   | 第 0 词 `"我"` | `(EOS, "我")` | `(EOS, EOS, "我")` | 句首无前文，用 EOS 补齐 |
   | 第 1 词 `"喜欢"` | `("我", "喜欢")` | `(EOS, "我", "喜欢")` | 仅 1 个前词，第 2 格补 EOS |
   | 第 2 词 `"深度"` | `("喜欢", "深度")` | `("我", "喜欢", "深度")` | 完整 2-gram + 3-gram |
   | 第 3 词 `"学习"` | `("深度", "学习")` | `("喜欢", "深度", "学习")` | 完整 2-gram + 3-gram |
   | 第 4 词 `"框架"` | `("学习", "框架")` | `("深度", "学习", "框架")` | 完整 2-gram + 3-gram |

3. **5 个词并行过门控 + 扩张卷积**，注入 Layer 1 的 4 路残差流；
4. **立刻更新小账本，留好接力棒**：
   - `ple_history`：`[EOS, EOS]` → **`["学习", "框架"]`**（永远只保留长条最后 2 个词！）；
   - `ple_conv_state`：保留最后 9 步卷积输入。
   - *(长 Prompt 分块说明：当输入超过 512 词时，Omni-Runtime 按每块 512 词分块 Prefill——第 1 块结束后把第 `510, 511` 号词存进 `ple_history`，第 2 块开头第 `512` 号词拼上 `ple_history` 就能无缝接上第 1 块，数学上与整段一次跑 100% 等价！)*

Prefill 走完 40 层后，模型生成第 1 个回答词：**`"它"`**。

##### 阶段 B：Decode 阶段（每次只来 1 个新词，`token_count = 1`，传送带式接力）

**▶ Decode 第 1 步（输入只有 1 个词 `["它"]`）**：
1. **取出小账本拼成 3 格窗口**：`[ "学习", "框架",  "它" ]`；
2. **GPU 仅启动 `1个词 × 16个头 = 16` 个线程块查表**：
   - Head 0～7 查 2-gram **`("框架", "它")`** 的 8 行；
   - Head 8～15 查 3-gram **`("学习", "框架", "它")`** 的 8 行；
   - 拼出 **`ple_embd [1, 2048]`**（整步仅从 19.07 GiB 大表里随机抓了 **2 KB** 数据！）；
3. **单步门控与卷积**：算完当前步 `t` 的门控特征后，直接从 `ple_conv_state` 里取 `t-9, t-6, t-3` 加上当前 `t` 完成 1 步卷积；
4. **传送带左移 1 格更新小账本**：`ple_history` 从 `["学习", "框架"]` 滑变为 **`["框架", "它"]`**，`ple_conv_state` 同步左移 1 格；走完 40 层产出下一个词 **`"很"`**。

**▶ Decode 第 2 步（输入只有 1 个词 `["很"]`）**：
- 拼上小账本得 `[ "框架", "它", "很" ]` → 查 `("它", "很")` 和 `("框架", "它", "很")` → `ple_history` 滑变为 `["它", "很"]` → 产出 **`"好用"`**……周而复始，直到生成 `<|im_end|>`！

##### 阶段 C：DFlash2 投机验证（一次验证 `M = 2..8` 个词）
- 查表方式与 Prefill **完全相同**（把 `ple_history[2]` 拼上 `M` 个待验证词，并行启动 `M × 16` 个块查表）；
- 若 8 个词中仅接受了前 `a` 个（如 `a = 3`），引擎直接把 `ple_history` 精准推进到第 3 个词的位置，并从备份恢复 `ple_conv_state` 仅重放前 3 步卷积——保证和单步 Decode 严格等价！

---

#### 2.5.5 官方 5 步精确数学公式与本地真实权重实测

理解了上面的直觉和接力流程后，再看官方 `modeling_qwen4_moe.py` 的 5 步严格数学定义就一目了然了：

1. **公式 1 · 跨 EOS 截断窗口构造**（对第 $h \in [0, 15]$ 头，$n_h = \lfloor h / 8 \rfloor + 2$，向左遇 `eos = 248044` 立刻截断填 `eos`，防跨文档污染）：
   $$\tilde{x}_{t, s} = \begin{cases} x_t, & s = 0 \\ \text{eos}, & \exists\, r \in [1, s]\text{ 使 } x_{t-r} = \text{eos} \text{ 或越界} \\ x_{t-s}, & \text{否则} \end{cases}$$
2. **公式 2 · 64 位滚动乘法异或哈希 + 素数取模 + 偏移**：
   $$\text{mix}_{t, h} = \bigoplus_{s=0}^{n_h - 1} \Big( (\tilde{x}_{t, s} \cdot m_s) \bmod 2^{64} \Big), \qquad \text{row}_{t, h} = \big(\text{to\_int64}(\text{mix}_{t, h}) \bmod_{\ge 0} V_h\big) + \text{offset}_h$$
3. **公式 3 · FP8 反量化查表与 16 头拼接**：
   $$e_t = \operatorname{Concat}_{h=0}^{15}\!\Big(\operatorname{DequantFP8}\big(E[\text{row}_{t,h}, :]\big) \cdot \alpha_{\text{scale}}\Big) \in \mathbb{R}^{2048}$$
4. **公式 4 · 4 路上下文感知门控（`PleGateValue`）**：将 $e_t$ 投成 $K_t \in \mathbb{R}^{4\times 2048}$ 与 $V_t \in \mathbb{R}^{2048}$，与当前残差流 $Q_t = H_t$ 分组归一后逐流求点积并过带符号平方根 Sigmoid：
   $$s_{t, c} = \frac{\langle \hat{K}_{t,c},\, \hat{Q}_{t,c} \rangle}{\sqrt{2048}}, \qquad g_{t, c} = \sigma\!\Big(\operatorname{sign}(s_{t,c})\sqrt{\max(|s_{t,c}|, 10^{-6})}\Big), \qquad r_{t, c, d} = g_{t, c} \cdot V_{t, d}$$
5. **公式 5 · `k=4, dilation=3` 扩张因果深度卷积 + 双重残差注入**（采样 `{t, t-3, t-6, t-9}` 串联 4 个不重叠 3-gram，覆盖 12 词跨度）：
   $$c_{t, ch} = \sum_{k=0}^{3} w_{ch, k} \cdot \hat{r}_{t - (3 - k)\cdot 3,\, ch}, \qquad H'_{t, ch} = H_{t, ch} + r_{t, ch} + \operatorname{SiLU}(c_{t, ch})$$

##### 本地 `RadixArk/Qwen4-35B-A3B-NVFP4` 真实短语全过程代入演算（以 `“深度 学习 框架”` 为例）

下面严格按**公式 1 → 公式 2 → 公式 3**，把真实权重里的每一个数字代入算清楚，看明白 **`mix2` / `mix3` 是怎么算出来的，以及怎么从 16 个头里取出 `16 × 128 = 2048` 维数据**：

**Step 1 · 代入公式 1：准备 3 个真实词 ID 与 3 个固定乘子**
- 从 `tiktoken.model` 查得当前位置 $t$ 及前 2 词的真实 ID：
  $$\tilde{x}_{t, 0} = \text{“框架”} = 103994, \qquad \tilde{x}_{t, 1} = \text{“学习”} = 96472, \qquad \tilde{x}_{t, 2} = \text{“深度”} = 99581$$
  （均不等于 `eos = 248044`，无需截断。）
- 从权重 `blk.1.ple.multipliers` 读取 3 个固定 64 位奇数乘子：
  $$m_0 = 23703573157769, \qquad m_1 = 20109073645365, \qquad m_2 = 8052911324071$$

**Step 2 · 代入公式 2（前半段）：逐项计算 2-gram 哈希值 `mix2` 与 3-gram 哈希值 `mix3`**
1. 先把 3 个位置分别乘以各自乘子（`uint64`）：
   - $p_0 = \tilde{x}_{t,0} \times m_0 = 103994 \times 23703573157769 = 2465029386969029386$（十六进制 `0x22358B2ACB301B0A`）
   - $p_1 = \tilde{x}_{t,1} \times m_1 = 96472 \times 20109073645365 = 1939962552715652280$（十六进制 `0x1AEC21A9D02D2CB8`）
   - $p_2 = \tilde{x}_{t,2} \times m_2 = 99581 \times 8052911324071 = 801916962562314251$（十六进制 `0x0B20FB3A8CE3100B`）
2. **求 2-gram 哈希值 `mix2`**（对应 `("学习", "框架")`，$n_h = 2$，**供 Head 0 ～ Head 7 共 8 个头复用**）：
   ```text
     p0   = 0x 2235 8B2A CB30 1B0A
   ^ p1   = 0x 1AEC 21A9 D02D 2CB8
   ──────────────────────────────────────────────────────────
     mix2 = 0x 38D9 AA83 1B1D 37B2  =  4,096,492,816,142,514,098
   ```
3. **求 3-gram 哈希值 `mix3`**（对应 `("深度", "学习", "框架")`，$n_h = 3$，**供 Head 8 ～ Head 15 共 8 个头复用**）：
   ```text
     mix2 = 0x 38D9 AA83 1B1D 37B2
   ^ p2   = 0x 0B20 FB3A 8CE3 100B
   ──────────────────────────────────────────────────────────
     mix3 = 0x 33F9 51B9 97FE 27B9  =  3,745,114,422,696,093,625
   ```

**Step 3 · 代入公式 2（后半段）：把 2 个哈希值变成 16 个绝对行号 `row_h = (mix % V_h) + offset_h`**
- 关键点：**前 8 个头都代入同一个 `mix2`，后 8 个头都代入同一个 `mix3`**，但每个头除以的质数桶长 $V_h$ 不同，因此立刻分裂出 16 个互不相关的余数 `rem`，再加上各自子表的起始偏移 `offset_h`，就精准定位到大表 `[160,003,584 × 128]` 中的 16 行！例如：
  - **Head 0（2-gram）**：`(4096492816142514098 % 10,000,019) + 0 = 951,740 + 0 = 951,740`
  - **Head 1（2-gram）**：`(4096492816142514098 % 10,000,079) + 10,000,019 = 4,926,708 + 10,000,019 = 14,926,727`
  - **Head 8（3-gram）**：`(3745114422696093625 % 10,000,223) + 80,000,960 = 6,834,075 + 80,000,960 = 86,835,035`
- 全部 **16 个头** 的精确查表结果汇总如下（每行对应大表里的 **128 个 FP8 字节**）：

| 头编号 `h` | 代入的哈希值 | 素数桶长 $V_h$ | 取模余数 `rem` | 起始偏移 `offset_h` | 绝对行号 `row_h = rem + offset_h` | 填入 `ple_embd` 切片（各 128 维） | 实测反量化前 3 维数值 |
| :---: | :---: | ---: | ---: | ---: | ---: | :---: | --- |
| **Head 0** | `mix2` (2-gram) | `10,000,019` | `951,740` | `0` | **`951,740`** | `ple_embd[0 : 128]` | `[0.16406, 0.24609, -0.18457]` |
| **Head 1** | `mix2` (2-gram) | `10,000,079` | `4,926,708` | `10,000,019` | **`14,926,727`** | `ple_embd[128 : 256]` | `[0.24609, 0.09229, 0.03589]` |
| **Head 2** | `mix2` (2-gram) | `10,000,103` | `1,100,288` | `20,000,098` | **`21,100,386`** | `ple_embd[256 : 384]` | `[0.07690, 0.00897, 0.22559]` |
| **Head 3** | `mix2` (2-gram) | `10,000,121` | `9,199,141` | `30,000,201` | **`39,199,342`** | `ple_embd[384 : 512]` | `[0.36914, -0.10254, -0.08203]` |
| **Head 4** | `mix2` (2-gram) | `10,000,139` | `3,842,146` | `40,000,322` | **`43,842,468`** | `ple_embd[512 : 640]` | `[-0.18457, -0.02307, -0.30762]` |
| **Head 5** | `mix2` (2-gram) | `10,000,141` | `8,218,858` | `50,000,461` | **`58,219,319`** | `ple_embd[640 : 768]` | `[-0.01666, 0.24609, 0.20508]` |
| **Head 6** | `mix2` (2-gram) | `10,000,169` | `3,900,896` | `60,000,602` | **`63,901,498`** | `ple_embd[768 : 896]` | `[0.32812, 0.45117, -0.18457]` |
| **Head 7** | `mix2` (2-gram) | `10,000,189` | `1,569,577` | `70,000,771` | **`71,570,348`** | `ple_embd[896 : 1024]` | `[-0.04614, 0.20508, -0.09229]` |
| **Head 8** | `mix3` (3-gram) | `10,000,223` | `6,834,075` | `80,000,960` | **`86,835,035`** | `ple_embd[1024 : 1152]` | `[-0.24609, 0.24609, 0.45117]` |
| **Head 9** | `mix3` (3-gram) | `10,000,229` | `9,744,588` | `90,001,183` | **`99,745,771`** | `ple_embd[1152 : 1280]` | `[-0.20508, -0.04102, 0.18457]` |
| **Head 10** | `mix3` (3-gram) | `10,000,247` | `4,653,570` | `100,001,412` | **`104,654,982`** | `ple_embd[1280 : 1408]` | `[-0.16406, -0.20508, -0.03076]` |
| **Head 11** | `mix3` (3-gram) | `10,000,253` | `8,349,268` | `110,001,659` | **`118,350,927`** | `ple_embd[1408 : 1536]` | `[0.07178, 0.22559, 0.28711]` |
| **Head 12** | `mix3` (3-gram) | `10,000,261` | `804,089` | `120,001,912` | **`120,806,001`** | `ple_embd[1536 : 1664]` | `[-0.14355, 0.08203, 0.57422]` |
| **Head 13** | `mix3` (3-gram) | `10,000,271` | `5,613,661` | `130,002,173` | **`135,615,834`** | `ple_embd[1664 : 1792]` | `[-0.14355, -0.02563, -0.22559]` |
| **Head 14** | `mix3` (3-gram) | `10,000,303` | `7,334,077` | `140,002,444` | **`147,336,521`** | `ple_embd[1792 : 1920]` | `[-0.26660, -0.10254, 0.10254]` |
| **Head 15** | `mix3` (3-gram) | `10,000,339` | `941,307` | `150,002,747` | **`150,944,054`** | `ple_embd[1920 : 2048]` | `[-0.00577, -0.11279, 0.22559]` |

**Step 4 · 代入公式 3：FP8 逐字节反量化，并拼成完整的 `16 × 128 = 2048` 维向量 `ple_embd`**
- 拿到 `row_h` 后，从大表读取连续 `128` 个 FP8 E4M3FN 字节，每个字节 `d ∈ [0..127]` 按 $(-1)^s \cdot (1 + \text{man}/8) \cdot 2^{\text{exp}-7}$ 解码后乘以全局 `weight_scale = 0.005126953125`：
  - 例 1：Head 0（`row = 951,740`）第 `0` 个字节是 `96`（二进制 `0 1100 000`：`sign=0, exp=12, man=0`）→ FP8 值 $= +(1 + 0/8) \times 2^{12-7} = +32.0$ → 乘以 `scale` $= 32.0 \times 0.005126953125 = \mathbf{0.1640625}$；
  - 例 2：Head 0 第 `2` 个字节是 `225`（二进制 `1 1100 001`：`sign=1, exp=12, man=1`）→ FP8 值 $= -(1 + 1/8) \times 2^{12-7} = -36.0$ → 乘以 `scale` $= -36.0 \times 0.005126953125 = \mathbf{-0.1845703}$！
- 最后，GPU 上 16 个 Thread Block（每 Block 128 条线程）各自把解出的 128 个浮点值写入输出缓冲的 `output[h * 128 + d]`，**直接零拷贝拼成 2048 维的 `ple_embd`**：
  ```text
  ple_embd [2048]:
  ┌──────────────┬──────────────┬─────┬──────────────┬──────────────┬─────┬──────────────┐
  │ Head 0 (128) │ Head 1 (128) │ ... │ Head 7 (128) │ Head 8 (128) │ ... │ Head 15 (128)│
  │  [0 .. 127]  │ [128 .. 255] │     │ [896 .. 1023]│[1024 .. 1151]│     │[1920 .. 2047]│
  └──────────────┴──────────────┴─────┴──────────────┴──────────────┴─────┴──────────────┘
  ◄─────────── 前 1024 维：来自 2-gram (mix2) ───────────►◄── 后 1024 维：来自 3-gram (mix3) ──►
  ```
  紧接着这 2048 维 `ple_embd` 就会代入公式 4（`key_proj / value_proj → PleGateValue`）和公式 5（`DilatedCausalConv1dAdd`），注入 Layer 1 的 4 路残差流！

---

#### 2.5.6 结合 Omni-Runtime `Qwen4-35B-A3B-NVFP4` 全链路源码剖析 n-gram 表的工程落地

在 Omni-Runtime（NVIDIA DGX Spark / GB10, 128 GiB 统一内存）中，整张 **19.07 GiB FP8 大表合并为单块连续显存张量**，并与常驻 CUDA Graph、DFlash2 无损投机回滚、多轮 Prefix Cache 深度打通，全链路分 6 个环节：

1. **离线合并 128 分片与 `1-based → 0-based` 转换**（[convert_qwen4_nvfp4_to_gguf.py](../tools/convert_qwen4_nvfp4_to_gguf.py)）：将 HF `ple_layer_ids: [2]` 减 1 存为 `[1]`；通过 `mmap` 零损拼接 128 个 `F8_E4M3` 分片为单张 `(160003584, 128)` 张量写入 `blk.1.ple.ngram_embd.weight`（`GGUF_TYPE_FP8_E4M3 = 43`）；`norm_key / norm_query / norm_conv` 预折叠 `+1.0` 转 FP32。
2. **启动校验与原编码上传**（[weight_schema.cc](../Omni-Runtime/models/qwen4/weight_schema.cc) & [model.cc](../Omni-Runtime/models/qwen4/model.cc)）：`ValidateWeights()` 强校验 Layer 1 全部 **11 个 PLE 张量**的名称、维度与 dtype；`LoadWeights()` 通过 `loader.LoadEncoded` 直接上传 19.07 GiB FP8 字节（不展开 BF16，立省 ~20 GiB 显存）。
3. **显存分配与连续状态池 `recurrent_state_arena`**（[runtime.cc](../Omni-Runtime/models/qwen4/runtime.cc)）：分配 8 字节 `ple_history`（初始化为 `[248044, 248044]`）与前向工作区；把 288 KiB 的 `ple_conv_state` 与 30 层 GDN、10 层 QSA 状态一起以 256B 对齐打包进连续显存池 `recurrent_state_arena`（1 次大块 D2D 即可完成整网备份/恢复/快照）；另分配 `verify_ple_conv_in`（128 KiB）专供投机重放。
4. **YAML 8 算子编排与 Verify 双模式绑定**（[qwen4-35b-A3B-nvfp4.yaml](../Omni-Runtime/models/qwen4/graphs/qwen4-35b-A3B-nvfp4/qwen4-35b-A3B-nvfp4.yaml) & [graph_binding.cc](../Omni-Runtime/models/qwen4/graph_binding.cc)）：
   ```text
   PleNgramLookup(token_input, ple_history, multipliers, offsets, vocab_sizes, ngram_embd.weight, scale) → ple_embd
     ├─► Linear(ple.key.weight)   → ple_key   → GroupedRmsNorm(ple.norm_key)   → ple_key_normed   ─┐
     ├─► Linear(ple.value.weight) → ple_value ──────────────────────────────────────────────────────┼─► PleGateValue → ple_gated
     └─► hc_hidden ───────────────────────────► GroupedRmsNorm(ple.norm_query) → ple_query_normed ─┘         │
                                                                                                              ▼
                                         hc_hidden ◄── DilatedCausalConv1dAdd(k=4, d=3, ple_conv_state) ◄── GroupedRmsNorm(ple.norm_conv)
   ```
   当 `BindLayer` 处于 `is_verify == true` 时，自动将 `ple_gated_normed` 重定向到 `state.verify_ple_conv_in`，留存 2～8 步卷积输入。
5. **五大运行路径的状态同步与无损回滚**（[executor.cc](../Omni-Runtime/models/qwen4/executor.cc)）：Host 侧维护 `state_.ple_history_host[2]` 镜像，经统一函数 `AdvancePleHistory(consumed_tokens, count)` 严格对齐 5 条路径：

   | 运行路径 | `ple_history`（2 词历史）同步方式 | `ple_conv_state`（9 步卷积态）同步方式 | 源码位置 |
   | --- | --- | --- | --- |
   | **① 分块 Prefill（512 tok/块）** | 每块执行后调 `AdvancePleHistory(prompt + first, count)` | 核内 `DilatedCausalConv1dAddImpl` 自动滚动更新 | `executor.cc:Prefill` |
   | **② 单步 Decode（`M = 1`）** | `decode_plan` 后对消耗的 `pending_token_id` 调 `AdvancePleHistory(&consumed, 1)` | 核内原地推进 1 步（常驻 CUDA Graph 内零 Host 干预） | `executor.cc:RunDecodeStep` |
   | **③ DFlash2 Verify（`M = 2..8`）** | 先 `BackupRecurrentStates()` 备份 Arena；Verify 核内先推至第 `M` 步 | 更新至第 `M` 步，卷积输入留存在 `verify_ple_conv_in` | `executor.cc:RunVerifyStep` |
   | **④ 投机部分接受回滚（`a < M`）** | `CommitVerifyStep` 基于未污染的 Host 镜像覆写推进 `a` 步至 GPU | 1 次 D2D 恢复 `backup_arena` + 常驻 `replay_plans[a]` 重算卷积，**零查表/零投影权重读** | `executor.cc:CommitVerifyStep` |
   | **⑤ 多轮 Prefix Cache** | `SavePrefixCheckpoint` 直接拷贝 Host 镜像（零 D2H）；恢复时写回 GPU | 随 `recurrent_state_arena` 整块 D2D 快照与恢复 | `executor.cc:Save/RestorePrefixCheckpoint` |

6. **CUDA 双核发射与 SM121 硬件 FP8 反量化**（[ple_cuda_runtime.h](../Omni-Runtime/kernels/ops/ssm/ple_kernel/ple_cuda_runtime.h) & [ple_kernel.cuh](../Omni-Runtime/kernels/ops/ssm/ple_kernel/ple_kernel.cuh)）：
   - `PleNgramLookupImpl` 以 `Grid=(token_count × 16), Block=(128)` 发射，每 Block 负责 1 个 `(token, head)`，128 条线程一一对应 128 维 FP8 字节，调用 SM89+/SM121 硬件 PTX 指令 **`cvt.rn.f16x2.e4m3x2`** 在寄存器直接反量化；
   - 同流紧接发射单线程微核 `PleNgramUpdateHistoryImpl` 原地滚动更新设备端 `ple_history[2]`。（完整源码见 [3.5 节](#35-layer-1-ple205b-fp8-n-gram-查表算子族)。）

---

#### 2.5.7 一分钟速查表 & 三模型横向对标

| 新手常见困惑 | 一句话大白话总结 |
| --- | --- |
| **PLE 表里存的什么？** | 预训练学出的 **1.6 亿行 × 128 维纯浮点数矩阵**（FP8 仅 19.07 GiB），记录海量 2 词/3 词短语的隐式语义偏移。 |
| **为什么用哈希？** | 3 词组合高达 1.5 亿亿种建不了表，用 `((词×大奇数) ^ ...) % 质数` 把任意词组直接算成 `0~1000万` 的合法行号。 |
| **为什么是 16 头 × 128 维？** | 把 2048 维切成 **8 个 2-gram 头 + 8 个 3-gram 头**，每头 128 维、配**不同质数行数**；单头撞车时其余 15 头不撞，拼出干净 2048 维。 |
| **Prefill 怎么用？** | 把 `ple_history[2]` 拼在 Prompt 前面，GPU 并行启动 `S×16` 个块一次查完，末尾把最后 2 个词存进 `ple_history`。 |
| **Decode 怎么用？** | 每步只来 1 个新词，拿出 `ple_history[2]` 拼成 3 词窗口，启动 `16` 个块抓 2 KB 查表，再把 `ple_history` 像传送带一样左移 1 格！ |

| 对比维度 | Qwen3.8-Flash-Next PLE | **Qwen4-35B-A3B PLE** | DeepSeek-V4.1 Engram |
| --- | :---: | :---: | :---: |
| **n-gram 阶数与总头数** | 2/3-gram（每阶 8 头，共 16 头） | **2/3-gram（每阶 8 头，共 16 头）** | 2/3/4-gram（每阶 8 头，共 24 头） |
| **单头基准行数 / 单头维度** | `20,000,000` / `160` 维 | **`10,000,000` / `128` 维** | `~160M` / `256` 维 |
| **物理合并大表形状** | `[320,001,536, 160]`（128 对齐） | **`[160,003,584, 128]`（512 对齐）** | 3.84B 行/层 × 2 层 |
| **总参数量与注入层** | `51.20B` / Layer 2（1 层） | **`20.48B` / Layer 2（1 层）** | ~197B / Layer 2 & Layer 15（2 层） |
| **存储体积（BF16 / FP8）** | `95.37 GiB` / `47.68 GiB` | **`41 GB` / `19.07 GiB`** | 原生 FP8 `~197 GB` |
| **词表预处理与门控** | 原始 ID；`σ(sign(s)√\|s\|)` | **原始 ID；`σ(sign(s)√\|s\|)`** | 词表等价压缩（129K→99K）；上下文门控 |
| **时序卷积补偿** | `k=4, dilation=3` 扩张因果卷积 | **`k=4, dilation=3` 扩张因果卷积（零初始化）** | 无额外卷积（靠 4-gram 超大表硬覆盖） |

---
## 三、Qwen4-35B-A3B 全量算子手册（公式 + PyTorch + C++ CUDA 实现）

### 3.1 全模型计算图与 30+ 算子全景地图

解析 Omni-Runtime 中 [qwen4-35b-A3B-nvfp4.yaml](../Omni-Runtime/models/qwen4/graphs/qwen4-35b-A3B-nvfp4/qwen4-35b-A3B-nvfp4.yaml) 与 [qwen4-35b-A3B-fp8.yaml](../Omni-Runtime/models/qwen4/graphs/qwen4-35b-A3B-fp8/qwen4-35b-A3B-fp8.yaml)（加上 GPU 随机采样与 DFlash2 投机链路），整个 Qwen4-35B-A3B 共调用 **34 种独立算子**，分为 **7 大功能家族**。下表是完整算子地图：

| 算子家族 | 算子名称（YAML `op`） | 出现阶段 | 典型形状 / 核心作用 | Omni-Runtime CUDA 源码路径 |
| --- | --- | --- | --- | --- |
| **① 视觉编码器** | `ImagePatchPreprocess` | `vision` | `uint8[H,W,3] → BF16[N_p, 3, 16, 16]` 双三次缩放 + 归一化 | `kernels/ops/vision/image_kernel/preprocess.cuh` |
| | `PairedPatchEmbedding` | `vision` | 双时间帧 Conv3D 投影 `768 → 1152` + Bias | `kernels/ops/vision/vision_encoder_kernel/vision_encoder_kernel.cuh` |
| | `GridPositionEmbedding` | `vision` | `48×48` 基表 2D 双线性插值加到 `1152` 维 patch | `kernels/ops/vision/vision_encoder_kernel/vision_encoder_kernel.cuh` |
| | `LayerNorm` | `vision` (×55) | 均值方差归一化 `hidden=1152` | `kernels/ops/norm/layernorm_kernel/layernorm_kernel.cuh` |
| | `GridQkvRope` | `vision` (×27) | 拆分 Q/K/V 并施加 2D 网格空间 RoPE | `kernels/ops/vision/vision_encoder_kernel/vision_encoder_kernel.cuh` |
| | `Attention` (Vision MHA) | `vision` (×27) | 非因果 16H×72D 多头自注意力（SM121 FA4） | `kernels/ops/attention/flash_attention_v4_kernel/` |
| | `GeluBias` | `vision` (×28) | tanh 近似 GELU（ViT FFN 4304 & Merger 4608） | `kernels/ops/vision/vision_encoder_kernel/vision_encoder_kernel.cuh` |
| | `Add` | `vision` (×54) | 残差张量逐元素相加 | `kernels/ops/elementwise/add_kernel/add_kernel.cuh` |
| **② 嵌入、投影与采样** | `QuantizedEmbedding` | `embedding` | `int32[T] → BF16[T, 2048]` 词表查表 | `kernels/ops/memory/embedding_kernel/embedding_kernel.cuh` |
| | `Linear` | 全网 | `Y = X Wᵀ (+ b)`；Prefill 走 cuBLASLt，Decode 走 SM120 GEMV | `kernels/ops/linear/matmul_kernel/matmul_kernel.cuh` |
| | `QuantizedLinear` | `language` / `sampling` | Q8_0 / NVFP4 量化线性层（含在线 Q8 `lm_head`） | `kernels/ops/linear/quantized_kernel/quantized_kernel.cuh` |
| | `Argmax` | `sampling` | 贪婪解码：`[M, 248320] → int32[M]` | `kernels/ops/elementwise/argmax_kernel/argmax_kernel.cuh` |
| | `MaskedTopPSample` | `sampling` (随机) | 全 GPU 温度/Top-K/Top-P/PresencePenalty + 无偏投机拒绝采样 | `kernels/ops/elementwise/masked_top_p_sample_kernel/` |
| | `AdvanceSequence` | `decode` | 设备端原地递增 `positions[3]` 与 `cache_position` | `kernels/ops/memory/kv_cache_kernel/kv_cache_kernel.cuh` |
| **③ HyperConnection** | `HyperConnectionExpand` | `language` 入口 | 单流复制扩展为 4 路：`[T, 2048] → [T, 8192]` | `kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh` |
| | `GroupedRmsNorm` | 每层 ×2 + PLE + Final | 4 路分组独立 Gemma RMSNorm（预加 +1.0） | `kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh` |
| | `HyperConnectionSiluScale` | 每层 ×2 + Final | 低秩投影后 `SiLU(x / 4)`（Decode 自动与 Down 融合） | `kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh` |
| | `HyperConnectionMixReduce` | 每层 ×2 + Final | `1/4 · Σ σ(w_c) · normed_c`（Decode 与 Up 融合） | `kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh` |
| | `HyperConnectionCombine` | 每层 ×2 | `H_c += 2·σ(inject_c / 4) · block_out` | `kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh` |
| **④ Layer 1 PLE** | `PleNgramLookup` | `layer == 1` | 16 头 Bigram/Trigram 哈希 + 19.07 GiB FP8 查表 | `kernels/ops/ssm/ple_kernel/ple_kernel.cuh` |
| | `PleGateValue` | `layer == 1` | 带符号平方根点积门控广播乘 `value` | `kernels/ops/ssm/ple_kernel/ple_kernel.cuh` |
| | `DilatedCausalConv1dAdd` | `layer == 1` | `k=4, d=3` 扩张因果深度卷积 + SiLU + 残差加回 | `kernels/ops/ssm/ple_kernel/ple_kernel.cuh` |
| **⑤ MoE 混合专家** | `MoeTopkRouter` | 每层 (×40) | `[T, 256]` Softmax + Warp 并行 Top-8 + Renormalize | `kernels/ops/moe/moe_kernel/moe_kernel.cuh` |
| | `MoeNvfp4Ffn` | NVFP4 每层 (×40) | 256 专家 Top-8 NVFP4 SwiGLU + 路由加权累加 | `kernels/ops/moe/moe_kernel/moe_kernel.cuh` |
| | `MoeFp8Ffn` | FP8 每层 (×40) | 256 专家 Top-8 FP8(128×128) SwiGLU + 路由加权累加 | `kernels/ops/moe/moe_fp8_kernel/moe_fp8_kernel.cuh` |
| | `SwiGLU` | Shared Expert (×40) | `SiLU(gate) ⊙ up`（Decode 与 Gate/Up 融合） | `kernels/ops/elementwise/swiglu_kernel/swiglu_kernel.cuh` |
| | `SharedExpertGateAdd` | 每层 (×40) | `routed + σ(gate_logit) · shared` | `kernels/ops/moe/moe_kernel/moe_kernel.cuh` |
| **⑥ 注意力核心与辅助** | `CausalConv1d` | GDN 层 (×30) | `k=4` 深度因果 1D 卷积 + SiLU（8192 通道） | `kernels/ops/ssm/delta_net_kernel/delta_net_kernel.cuh` |
| | **`GatedDeltaNet`** | **GDN 层 (×30)** | **门控 Delta 线性注意力（第四章专节详解）** | `kernels/ops/ssm/delta_net_kernel/delta_net_kernel.cuh` |
| | `RmsNorm` | GDN/QSA 层 | 标准 RMSNorm（GDN `ssm_norm`）与 Gemma QK Norm | `kernels/ops/norm/layernorm_kernel/layernorm_kernel.cuh` |
| | `SigmoidGate` | GDN & QSA (×40) | `output = input ⊙ σ(gate)` | `kernels/ops/ssm/delta_net_kernel/delta_net_kernel.cuh` |
| | `SplitGatedQuery` | QSA 层 (×10) | 将 `[T, 16, 512]` 拆分为 `Q[T,16,256]` 与 `Gate[T,16,256]` | `kernels/ops/attention/gated_attention_kernel/gated_attention_kernel.cuh` |
| | `PartialMultiAxisRope` | QSA 层 (×10) | 仅旋转前 64/256 维的 3D 交错 M-RoPE `[11,11,10]` | `kernels/ops/ssm/delta_net_kernel/delta_net_kernel.cuh` |
| | `StoreKvCache` | QSA 层 (×10) | 动态设备端位置写入 KV Cache | `kernels/ops/memory/kv_cache_kernel/kv_cache_kernel.cuh` |
| | **`QsaIndexCompress` & `QsaSparseAttention`** | **QSA 层 (×10)** | **4:1 压缩索引器 + 两阶段 Top-512 稀疏 GQA（第四章详解）** | `kernels/ops/attention/qsa_kernel/qsa_kernel.cuh` |
| **⑦ DFlash2 投机** | `DSpineTapCopy` / `DFlashGroupedConv` / `DFlash2CandidateSelect` | 投机草稿路径 | 5 层特征采集 / 分组动态因果卷积 / 248K 词表 Top-16 剪枝筛选 | `kernels/ops/speculative/dflash2_kernel/dflash2_kernel.cuh` |

> **说明**：下文中所有 C++ CUDA 代码均直接提炼自 Omni-Runtime 真实内核源码，为了教程易读性省略了部分非关键分支宏，并注明对应的源文件路径；所有 PyTorch 代码均可独立运行验证数学语义。

---

### 3.2 视觉编码器（ViT + PatchMerger）算子族

#### 1) `ImagePatchPreprocess`（双三次缩放、归一化与 Patch 重排）
- **公式**：对缩放后的 RGB 像素 $I(y,x,c) \in [0, 255]$ 按 `16×16` 块切分，并按 `image_mean=0.5, image_std=0.5` 归一化：
  $$P[p, c, r, s] = \frac{I_{\text{bicubic}}(y_p + r, x_p + s, c) - 127.5}{127.5} \in [-1, 1]$$
- **PyTorch 实现**：
```python
import torch
import torch.nn.functional as F

def image_patch_preprocess(rgb_uint8: torch.Tensor, target_h: int, target_w: int, patch_size: int = 16):
    # rgb_uint8: [H, W, 3] -> [1, 3, H, W]
    x = rgb_uint8.permute(2, 0, 1).unsqueeze(0).float()
    x = F.interpolate(x, size=(target_h, target_w), mode="bicubic", align_corners=False, antialias=True)
    x = (x.clamp(0, 255) - 127.5) / 127.5  # [1, 3, target_h, target_w]
    gh, gw = target_h // patch_size, target_w // patch_size
    # 重排为 [N_patches, 3, patch_size, patch_size]
    patches = x[0].view(3, gh, patch_size, gw, patch_size).permute(1, 3, 0, 2, 4).reshape(gh * gw, 3, patch_size, patch_size)
    return patches.to(torch.bfloat16)
```
- **C++ CUDA 实现**（摘自 `kernels/ops/vision/image_kernel/preprocess.cuh`）：
```cpp
__device__ inline double CubicWeight(const double d) {
  const double x = fabs(d);
  if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
  return x < 2.0 ? ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0 : 0.0;
}

template <typename T>
__global__ void ResizePatchPreprocessImpl(const uint8_t *src, int in_w, int in_h,
                                          int out_w, int out_h, int patch_size, T *dst) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= out_w * out_h) return;
  const int row = idx / out_w, col = idx % out_w;
  const int patch = (row / patch_size) * (out_w / patch_size) + (col / patch_size);
  const int local = (row % patch_size) * patch_size + (col % patch_size);
  const int area = patch_size * patch_size;
  for (int c = 0; c < 3; ++c) {
    // 水平 + 垂直分离式 Pillow-aligned Bicubic 滤波得到 [0, 255] 像素值 val
    float val = BicubicSample2D(src, in_h, in_w, out_h, out_w, row, col, c);
    dst[(int64_t)patch * 3 * area + c * area + local] = FromFloat<T>((val - 127.5f) / 127.5f);
  }
}
```

#### 2) `PairedPatchEmbedding`（双帧时空 Patch 线性嵌入）
- **公式**：静态图像复制为 2 个相同时间帧，因此 `Conv3D(3, 1152, kernel=(2,16,16))` 等价于将两个时间帧卷积核权重相加后做点积：
  $$E[p, o] = \sum_{j=0}^{767} P[p, j] \cdot \left(W^{(0)}[o, j] + W^{(1)}[o, j]\right) + b[o], \quad o \in [0, 1152)$$
- **PyTorch 实现**：
```python
def paired_patch_embedding(patches: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, bias: torch.Tensor):
    # patches: [N_p, 768], w0/w1: [1152, 768], bias: [1152]
    return F.linear(patches.flatten(1), w0 + w1, bias)  # [N_p, 1152]
```
- **C++ CUDA 实现**（摘自 `kernels/ops/vision/vision_encoder_kernel/vision_encoder_kernel.cuh`）：
```cpp
template <typename T>
__global__ void VisionPatchEmbedPairImpl(const T *input, const T *w0, const T *w1, const T *bias,
                                         int patches, int patch_values, int out_ch, T *output) {
  const int out_idx = blockIdx.x;
  if (out_idx >= patches * out_ch) return;
  const int p = out_idx / out_ch, oc = out_idx % out_ch;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < patch_values; i += blockDim.x) {
    float w = ToFloat(w0[(int64_t)oc * patch_values + i]) + ToFloat(w1[(int64_t)oc * patch_values + i]);
    sum = fmaf(ToFloat(input[(int64_t)p * patch_values + i]), w, sum);
  }
  __shared__ float warp_buf[32];
  sum = BlockReduceSum(sum, warp_buf);
  if (threadIdx.x == 0) output[out_idx] = FromFloat<T>(sum + ToFloat(bias[oc]));
}
```

#### 3) `GridPositionEmbedding`（2D 网格双线性插值位置编码 + 2×2 Block 重排）
- **公式**：将 `48×48` 基位置编码表 $E_{\text{pos}} \in \mathbb{R}^{48 \times 48 \times 1152}$ 双线性插值到当前图像网格 `(grid_h, grid_w)`，并按 `2×2` Merge 空间块顺序叠加：
  $$u = \frac{r \cdot (G_0 - 1)}{G_h - 1}, \quad v = \frac{c \cdot (G_0 - 1)}{G_w - 1}, \quad H_{\text{vis}}[k, d] = E[\pi(k), d] + \text{Bilinear}(E_{\text{pos}}, u, v, d)$$
- **PyTorch 实现**：
```python
def grid_position_embedding(patch_emb: torch.Tensor, pos_table: torch.Tensor, gh: int, gw: int, merge: int = 2):
    # pos_table: [2304, 1152] -> [1, 1152, 48, 48]
    g0 = int(pos_table.shape[0] ** 0.5)
    pos_2d = pos_table.view(g0, g0, -1).permute(2, 0, 1).unsqueeze(0).float()
    interp = F.interpolate(pos_2d, size=(gh, gw), mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
    # 按 2x2 merge block 顺序重排，方便末端直接零拷贝 reshape 成 [gh*gw//4, 4608]
    h = (patch_emb.view(gh, gw, -1).float() + interp)
    h = h.view(gh // merge, merge, gw // merge, merge, -1).permute(0, 2, 1, 3, 4).reshape(gh * gw, -1)
    return h.to(patch_emb.dtype)
```
- **C++ CUDA 实现**（摘自 `vision_encoder_kernel.cuh` 的 `VisionPositionValue` & `VisionMergedPatchIndex`）：
```cpp
__device__ inline float BilinearPos(const __nv_bfloat16 *pos_emb, int g0, int H,
                                    int gh, int gw, int pr, int pc, int d) {
  float sy = gh == 1 ? 0.0f : (float)pr * (g0 - 1) / (float)(gh - 1);
  float sx = gw == 1 ? 0.0f : (float)pc * (g0 - 1) / (float)(gw - 1);
  int y0 = (int)floorf(sy), x0 = (int)floorf(sx);
  int y1 = min(y0 + 1, g0 - 1), x1 = min(x0 + 1, g0 - 1);
  float fy = sy - y0, fx = sx - x0;
  auto at = [&](int y, int x) { return __bfloat162float(pos_emb[((int64_t)y * g0 + x) * H + d]); };
  return (1 - fy) * ((1 - fx) * at(y0, x0) + fx * at(y0, x1)) +
         fy       * ((1 - fx) * at(y1, x0) + fx * at(y1, x1));
}
```

#### 4) `LayerNorm`、`GridQkvRope`、`Attention (Vision MHA)`、`GeluBias`、`Add`
- **`LayerNorm` 公式**：$y_i = \gamma_i \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_i$，Omni-Runtime 在 `layernorm_kernel.cuh` 中使用 **Welford 在线并行归约**（`MergeLayerMoments`）避免大数吃小数。
- **`GeluBias`（tanh 近似 GELU）公式**：$\text{GELU}_{\text{tanh}}(x) = \frac{1}{2}x\left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}(x + 0.044715 x^3)\right)\right)$。
- **`GridQkvRope` + `Attention (Vision MHA)`**：对 16 个视觉头（每头 `head_dim = 72`）的前 36 维用 `row` 坐标旋转、后 36 维用 `col` 坐标旋转，随后执行非因果全注意力 $\text{Softmax}(Q K^\top / \sqrt{72}) V$。在 SM121 上当 `v_tokens > 512` 时，Omni-Runtime 自动路由至双缓冲 Tensor Core 的 `FlashAttentionV4KernelRuntime<BFloat16>`（提速近 **3×**）。
- **PyTorch 实现（完整单层 ViT Block）**：
```python
def vit_block_forward(x, ln1_w, ln1_b, qkv_w, qkv_b, o_w, o_b, ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b, cos, sin):
    # x: [N_p, 1152], num_heads=16, head_dim=72
    h = F.layer_norm(x, (1152,), ln1_w, ln1_b, eps=1e-6)
    qkv = F.linear(h, qkv_w, qkv_b).view(-1, 3, 16, 72)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    # 2D Grid RoPE (对每头前半与后半做复数旋转)
    def apply_2d_rope(t, c, s):
        t0, t1 = t[..., :36], t[..., 36:]
        return torch.cat([t0 * c - t1 * s, t1 * c + t0 * s], dim=-1)
    q, k = apply_2d_rope(q, cos, sin), apply_2d_rope(k, cos, sin)
    attn = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=False)
    x = x + F.linear(attn.transpose(0, 1).reshape(-1, 1152), o_w, o_b)  # Add
    h2 = F.layer_norm(x, (1152,), ln2_w, ln2_b, eps=1e-6)
    ffn = F.linear(F.gelu(F.linear(h2, fc1_w, fc1_b), approximate="tanh"), fc2_w, fc2_b)
    return x + ffn  # Add
```
- **C++ CUDA 核心内核**（`LayerNorm`、`GeluBias`、`Add` 摘自对应 `.cuh`）：
```cpp
// LayerNorm: Welford 并行矩合并 + 归一化 (layernorm_kernel.cuh)
template <typename T>
__global__ void LayernormVectorImpl(const T *in, const T *w, const T *b, int rows, int H, float eps, T *out) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const uint64_t base = (uint64_t)row * H;
  float2 moments = VectorLayerMoments(in + base, H);  // x=mean, y=var (Warp+Shared Welford)
  float inv_std = rsqrtf(moments.y + eps);
  for (int d = threadIdx.x; d < H; d += blockDim.x)
    out[base + d] = FromFloat<T>(ToFloat(w[d]) * (ToFloat(in[base + d]) - moments.x) * inv_std + ToFloat(b[d]));
}

// Fast tanh-approx GELU (vision_encoder_kernel.cuh)
__device__ inline float VisionGgmlGelu(float x) {
  float theta = 0.7978845608f * x * (1.0f + 0.044715f * x * x);
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(theta));
  return 0.5f * x * (1.0f + t);
}

// Add (add_kernel.cuh)
template <typename T>
__global__ void AddImpl(const T *lhs, const T *rhs, uint64_t count, T *out) {
  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (uint64_t)gridDim.x * blockDim.x)
    out[i] = FromFloat<T>(ToFloat(lhs[i]) + ToFloat(rhs[i]));
}
```

---

### 3.3 词表嵌入、线性投影与全 GPU 采样算子族

#### 1) `QuantizedEmbedding`（词表查表）
- **公式**：$H[t, d] = W_{\text{emb}}[\text{ids}[t], d]$，$W_{\text{emb}} \in \mathbb{R}^{248320 \times 2048}$。
- **PyTorch 实现**：`hidden = F.embedding(token_ids, token_embd_weight)`
- **C++ CUDA 实现**（摘自 `embedding_kernel.cuh`）：
```cpp
template <typename T>
__global__ void EmbeddingImpl(const int32_t *indices, const T *weight, int tokens, int H, T *output) {
  int t = blockIdx.x;
  if (t >= tokens) return;
  int64_t src = (int64_t)indices[t] * H, dst = (int64_t)t * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) output[dst + d] = weight[src + d];
}
```

#### 2) `Linear` & `QuantizedLinear`（SM120 流式 GEMV 与在线 Q8_0 量化投影）
- **公式**：$Y = X W^\top + b$。
  - Prefill（$M > 8$）：BF16 直接走 cuBLASLt Tensor Core GEMM；在线打包为 `Q8_0` 的大权重（如 `lm_head`、GDN `qkv/z/out`、QSA `q/o`）先经 `DequantQ8ToBf16Impl` 反量化再进 cuBLASLt；
  - Decode / Verify（$M \in [1..8]$）：走 Blackwell SM120 专属 **`ld.global.L1::no_allocate.L2::256B.v4.u32`** 流式权重加载（不污染 L1 激活缓存）+ **Multi-Row 权重复用**（读一次权重同时点积 `kRows` 行激活）！
- **PyTorch 实现**：
```python
def linear_or_q8_linear(x: torch.Tensor, w: torch.Tensor, bias=None):
    return F.linear(x, w, bias)  # PyTorch 数学等价形式；Q8_0 为每 32 元素对称量化 w ≈ scale_fp16 * int8
```
- **C++ CUDA 实现**（摘自 `kernels/ops/linear/matmul_kernel/matmul_kernel.cuh`）：
```cpp
template <bool kStreaming>
__device__ __forceinline__ uint4 LoadGemvWeight(const void *addr) {
#if __CUDA_ARCH__ >= 1200
  if constexpr (kStreaming) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(addr));
    return v;
  }
#endif
  return *static_cast<const uint4 *>(addr);
}

// Multi-Row 权重复用 BF16 GEMV：8 warp/block，每 warp 负责 1 列，一次读权重同时算 kRows 行！
template <int32_t kRows>
__global__ __launch_bounds__(256) void MultiRowLinearGemvImpl(
    const __nv_bfloat16 *input, const __nv_bfloat16 *weight, int inner, int cols, __nv_bfloat16 *output) {
  const int lane = threadIdx.x & 31, col = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (col >= cols) return;
  const __nv_bfloat16 *w_row = weight + (int64_t)col * inner;
  float sums[kRows] = {};
  for (int off = lane * 8; off < inner; off += 256) {
    uint4 pw = LoadGemvWeight<true>(w_row + off);
    const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(&pw);
    float2 wf[4] = {__bfloat1622float2(w2[0]), __bfloat1622float2(w2[1]),
                    __bfloat1622float2(w2[2]), __bfloat1622float2(w2[3])};
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      uint4 px = *reinterpret_cast<const uint4 *>(input + (int64_t)r * inner + off);
      const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&px);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 xf = __bfloat1622float2(x2[p]);
        sums[r] = fmaf(xf.x, wf[p].x, fmaf(xf.y, wf[p].y, sums[r]));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    float tot = WarpReduceSum(sums[r]);
    if (lane == 0) output[(int64_t)r * cols + col] = __float2bfloat16_rn(tot);
  }
}
```

#### 3) `Argmax`、`MaskedTopPSample`（全 GPU 无偏投机采样）与 `AdvanceSequence`
- **数学公式**：
  - 贪心 `Argmax`：$\hat{y}_r = \arg\max_{v \in [0, V)} z_{r,v}$；
  - `MaskedTopPSample`（带 `presence_penalty` $\lambda$、温度 $T$、Top-K / Top-P 与无偏投机拒绝采样）：
    $$z'_{r,v} = \frac{z_{r,v} - \lambda \cdot \mathbb{1}[v \in \mathcal{P}_r]}{T}, \qquad p_r = \text{TopP}(\text{TopK}(\text{Softmax}(z'_r)))$$
    当验证草稿 Token $d_r$ 时，以概率 $p_r(d_r)$ 直接接受 $d_r$；若拒绝，则从残差分布 $p'_r(v) = \frac{p_r(v)\mathbb{1}[v \neq d_r]}{1 - p_r(d_r)}$ 中采样，保证边际输出分布严格等于 $p_r$！
- **PyTorch 实现**：
```python
def masked_top_p_sample(logits, temperature=0.6, top_k=20, top_p=0.95,
                        presence_penalty=0.0, present_mask=None, draft_token=None):
    z = logits.float().clone()
    if presence_penalty > 0 and present_mask is not None:
        z[present_mask] -= presence_penalty
    if temperature <= 0:
        return int(torch.argmax(z).item())
    probs = F.softmax(z / temperature, dim=-1)
    top_vals, top_idx = torch.topk(probs, k=min(top_k if top_k > 0 else 128, z.numel()))
    cum = torch.cumsum(top_vals, dim=-1)
    keep = (cum - top_vals) < top_p
    keep[0] = True
    p_kept = top_vals[keep] / top_vals[keep].sum()
    idx_kept = top_idx[keep]
    if draft_token is not None:
        match = (idx_kept == draft_token)
        p_draft = p_kept[match].sum().item() if match.any() else 0.0
        if torch.rand(()).item() < p_draft:
            return int(draft_token)
        # 从残差分布 p(v) * I[v != d] / (1 - p(d)) 采样
        res_p = torch.where(match, torch.zeros_like(p_kept), p_kept)
        if res_p.sum() > 0:
            return int(idx_kept[torch.multinomial(res_p / res_p.sum(), 1)].item())
    return int(idx_kept[torch.multinomial(p_kept, 1)].item())
```
- **C++ CUDA 核心结构**（摘自 `masked_top_p_sample_kernel.cuh` & `kv_cache_kernel.cuh`）：
```cpp
// Pass 1 求 masked max (greedy_id) -> Pass 2 256 线程各自保留 top-2 组成 512 候选池
// -> 256 线程并行提取 top_k (≤128) 并按 top_p 截断 -> 无偏拒绝采样（仅回传 4B token id）
// 注意：为消除 rows>1 时的跨 Block PRNG 竞态，采样核只读 *suffix_step，紧跟同流发射递增核：
template <typename T>
__global__ void AdvanceSequenceImpl(int32_t *positions, int32_t *cache_position) {
  if (threadIdx.x == 0) { ++positions[0]; ++positions[1]; ++positions[2]; ++*cache_position; }
}
```

---

### 3.4 4-Way HyperConnection（门控残差流）算子族

Qwen4 的每层 Attention 和 MoE 前后各有一套 **HyperConnection Mix + Combine**，共涉及 5 个原子算子（Decode 阶段自动融合为 2 个高带宽融合核）。设流数 $C=4$、隐维 $D=2048$、总宽 $C\cdot D=8192$、瓶颈秩 $R=256$：

#### 1) 五个算子的完整数学公式
1. **`HyperConnectionExpand`**：$H^{(0)}_{t,c,d} = x_{t,d}, \quad c \in \{0,1,2,3\}$
2. **`GroupedRmsNorm`**（每条流独立做 Gemma RMSNorm，权重在 GGUF 中已预加 `+1.0`）：
   $$\hat{H}_{t,c,d} = \frac{H_{t,c,d}}{\sqrt{\frac{1}{D}\sum_{i=0}^{D-1} H_{t,c,i}^2 + \epsilon}} \cdot (1 + w_{c,d})$$
3. **`HyperConnectionSiluScale`**：对低秩投影 $z_t = \hat{H}_t W_{\text{down}}^\top \in \mathbb{R}^{256}$ 缩放并激活：$a_t = \text{SiLU}(z_t / C)$
4. **`HyperConnectionMixReduce`**：经 $u_t = a_t W_{\text{up}}^\top \in \mathbb{R}^{4 \times 2048}$ 后做 Sigmoid 门控加权均值，得到子层输入：
   $$x^{\text{in}}_{t,d} = \frac{1}{C} \sum_{c=0}^{C-1} \sigma(u_{t,c,d}) \cdot \hat{H}_{t,c,d}$$
5. **`HyperConnectionCombine`**：子层算完得到 $y_t \in \mathbb{R}^{2048}$，由 $\text{inject}_t = \hat{H}_t W_{\text{inject}}^\top \in \mathbb{R}^{4}$ 产生 4 路动态注入系数 $\gamma_{t,c} \in (0, 2)$：
   $$H'_{t,c,d} = H_{t,c,d} + \left(2 \cdot \sigma\!\left(\frac{\text{inject}_{t,c}}{C}\right)\right) \cdot y_{t,d}$$

#### 2) PyTorch 参考实现（对照 SGLang `GatedResidual`）
```python
class Qwen4HyperConnection(torch.nn.Module):
    def __init__(self, hidden_size=2048, hc_count=4, lowrank=256, eps=1e-6):
        super().__init__()
        self.C, self.D, self.eps = hc_count, hidden_size, eps
        self.hc_norm_w = torch.nn.Parameter(torch.zeros(hc_count * hidden_size))
        self.down = torch.nn.Linear(hc_count * hidden_size, lowrank, bias=False)
        self.up   = torch.nn.Linear(lowrank, hc_count * hidden_size, bias=False)
        self.inject = torch.nn.Linear(hc_count * hidden_size, hc_count, bias=False)

    def grouped_rmsnorm(self, h):  # h: [T, C*D]
        g = h.float().view(-1, self.C, self.D)
        inv = torch.rsqrt(g.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((g * inv).flatten(-2) * (1.0 + self.hc_norm_w.float())).to(h.dtype)

    def mix(self, h):
        h_norm = self.grouped_rmsnorm(h)                        # GroupedRmsNorm
        a = F.silu(self.down(h_norm) / self.C)                  # Linear + HyperConnectionSiluScale
        u = torch.sigmoid(self.up(a)).view(-1, self.C, self.D)  # Linear + Sigmoid
        block_in = (u * h_norm.view(-1, self.C, self.D)).mean(dim=-2)  # HyperConnectionMixReduce
        return block_in, h_norm

    def combine(self, h, h_norm, block_out):
        gamma = 2.0 * torch.sigmoid(self.inject(h_norm) / self.C)      # [T, C]
        out = h.view(-1, self.C, self.D) + block_out.unsqueeze(-2) * gamma.unsqueeze(-1)
        return out.flatten(-2)                                         # HyperConnectionCombine
```

#### 3) C++ CUDA 实现（摘自 `kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh`）
```cpp
// 融合核：Decode 阶段将 Linear(hc_up: 256->8192) + Sigmoid + 4路均值融合为单核，
// 彻底消除 8192 维中间缓冲区 hc_up 的显存读写往返！Grid=((2048+7)/8), Block=(32, 8)
template <typename T>
__global__ __launch_bounds__(256) void FusedHcUpMixReduceImpl(
    const T *hc_down, const T *up_w, const T *hc_normed, int lowrank, int hc_count, int H, T *out) {
  const int lane = threadIdx.x, warp = threadIdx.y, d = blockIdx.x * 8 + warp;
  if (d >= H) return;
  float mix_sum = 0.0f;
  for (int c = 0; c < hc_count; ++c) {
    const int up_row = c * H + d;
    const T *w_row = up_w + (int64_t)up_row * lowrank;
    float dot = 0.0f;
    for (int col = lane * 8; col < lowrank; col += 256) {
      uint4 px = *reinterpret_cast<const uint4 *>(hc_down + col);
      uint4 pw = LoadHcStreamingU128(w_row + col);  // SM120 L1::no_allocate.L2::256B
      const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&px);
      const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(&pw);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 xf = __bfloat1622float2(x2[p]), wf = __bfloat1622float2(w2[p]);
        dot = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, dot));
      }
    }
    dot = WarpReduceSum(dot);
    if (lane == 0) mix_sum = fmaf(__fdividef(1.0f, 1.0f + __expf(-dot)), ToFloat(hc_normed[up_row]), mix_sum);
  }
  if (lane == 0) out[d] = FromFloat<T>(mix_sum / (float)hc_count);
}

// HyperConnectionCombine: 4 路动态残差注入
template <typename T>
__global__ void HyperConnectionCombineImpl(const T *res, const T *block_out, const T *inject,
                                           int tokens, int hc_count, int H, T *out) {
  uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (uint64_t)tokens * hc_count * H) return;
  int d = idx % H;
  uint64_t stream_row = idx / H;
  int tok = stream_row / hc_count;
  float gamma = 2.0f / (1.0f + __expf(-ToFloat(inject[stream_row]) / (float)hc_count));
  out[idx] = FromFloat<T>(fmaf(ToFloat(block_out[(uint64_t)tok * H + d]), gamma, ToFloat(res[idx])));
}
```

---
### 3.5 Layer 1 PLE（20.5B FP8 N-gram 查表）算子族

在进入第 2 个语言层（`layer == 1`）之前，Qwen4 执行 **PLE（Per-Layer Embedding）**，把海量局部词组知识以近乎零计算成本注入 4 路残差流 `hc_hidden [T, 8192]`。

#### 1) 三个核心算子的数学公式
1. **`PleNgramLookup`**（16 头多尺度 N-gram 哈希查表）：
   对第 $h \in [0, 15]$ 个哈希头（前 8 头为 2-gram $n_h = 2$，后 8 头为 3-gram $n_h = 3$），读取以当前 Token $x_t$ 结尾的长度 $n_h$ 窗口（遇 `<|endoftext|>` 自动向左截断并用 EOS 填充），计算 64 位乘法异或哈希：
   $$\text{hash}_{t,h} = \bigoplus_{s=0}^{n_h - 1} \left(\text{tok}_{t-s} \cdot m_s\right), \qquad \text{row}_{t,h} = \left(\text{hash}_{t,h} \bmod V_h\right) + \text{offset}_h$$
   直接索引 19.07 GiB FP8 表并乘以全局标量 `weight_scale`，拼出 $e_t \in \mathbb{R}^{16 \times 128 = 2048}$。
2. **`PleGateValue`**（带符号平方根点积门控）：
   将 $e_t$ 投影出 `key` $k_t \in \mathbb{R}^{4 \times 2048}$ 与 `value` $v_t \in \mathbb{R}^{2048}$，对 $k_t$ 和当前残差流 $q_t = H_t$ 做 `GroupedRmsNorm` 后逐流求缩放点积：
   $$s_{t,c} = \frac{\langle \hat{k}_{t,c}, \hat{q}_{t,c} \rangle}{\sqrt{D}}, \qquad g_{t,c} = \sigma\!\left(\operatorname{sign}(s_{t,c})\sqrt{\max(|s_{t,c}|, 10^{-6})}\right), \qquad r_{t,c,d} = g_{t,c} \cdot v_{t,d}$$
   *直觉*：$\operatorname{sign}(s)\sqrt{|s|}$ 温和压缩极端点积幅值，使门控既不轻易饱和，又保留正负方向敏感性。
3. **`DilatedCausalConv1dAdd`**（扩张因果深度卷积 `kernel_size=4, dilation=3` + SiLU + 残差加回）：
   对 `GroupedRmsNorm(r)` 的 8192 通道做扩张率 $d_{\text{dil}} = 3$ 的深度因果卷积（覆盖 $t, t-3, t-6, t-9$，正好跨越 3-gram 边界！）：
   $$c_{t,ch} = \sum_{k=0}^{3} w_{ch,k} \cdot \hat{r}_{t - (3-k)\cdot 3, ch}, \qquad H'_{t,ch} = H_{t,ch} + r_{t,ch} + \text{SiLU}(c_{t,ch})$$

#### 2) PyTorch 实现
```python
def ple_layer_forward(token_ids, history, hc_hidden, multipliers, offsets, vocab_sizes,
                      fp8_table, weight_scale, key_proj, val_proj, norm_k, norm_q, norm_c, conv_w, eos_id=248044):
    # 1. PleNgramLookup (16 heads: 8 bigram + 8 trigram)
    seq = torch.cat([history, token_ids], dim=0).to(torch.int64)  # history: [2]
    T = token_ids.shape[0]
    heads_out = []
    for h in range(16):
        n_len = (h // 8) + 2
        t0 = seq[2 : 2 + T]
        mix = t0 * multipliers[0]
        hit_eos = torch.zeros(T, dtype=torch.bool, device=seq.device)
        for s in range(1, n_len):
            prev = seq[2 - s : 2 - s + T]
            prev = torch.where(hit_eos, torch.full_like(prev, eos_id), prev)
            hit_eos = hit_eos | (prev == eos_id)
            mix = mix ^ (prev * multipliers[s])
        row_id = torch.remainder(mix, vocab_sizes[h]) + offsets[h]
        heads_out.append(fp8_table[row_id].float() * weight_scale)  # [T, 128]
    ple_emb = torch.cat(heads_out, dim=-1).to(hc_hidden.dtype)      # [T, 2048]

    # 2. Projection + GroupedRmsNorm + PleGateValue
    k = norm_k(key_proj(ple_emb)).view(T, 4, 2048)
    q = norm_q(hc_hidden).view(T, 4, 2048)
    v = val_proj(ple_emb)                                           # [T, 2048]
    s = (k.float() * q.float()).sum(dim=-1) / (2048.0 ** 0.5)       # [T, 4]
    g = torch.sigmoid(torch.copysign(torch.sqrt(s.abs().clamp(min=1e-6)), s))
    ple_gated = (g.unsqueeze(-1) * v.float().unsqueeze(1)).flatten(-2).to(hc_hidden.dtype)

    # 3. DilatedCausalConv1dAdd (kernel_size=4, dilation=3, groups=8192)
    x_norm = norm_c(ple_gated).transpose(0, 1).unsqueeze(0)         # [1, 8192, T]
    x_pad = F.pad(x_norm, (9, 0))                                   # (4 - 1) * 3 = 9
    conv_out = F.conv1d(x_pad, conv_w, dilation=3, groups=8192)[0].transpose(0, 1)
    return hc_hidden + ple_gated + F.silu(conv_out)
```

#### 3) C++ CUDA 实现（摘自 `kernels/ops/ssm/ple_kernel/ple_kernel.cuh`）
```cpp
// SM89+/SM121 硬件指令直接解码 FP8 E4M3 字节（零共享内存查表）
__device__ inline float DecodeFp8E4M3(uint8_t code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t packed = 0U;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(packed) : "h"(static_cast<uint16_t>(code)));
  return __half2float(__ushort_as_half(static_cast<uint16_t>(packed)));
#endif
}

// PleNgramLookupImpl: Grid=(T*16), Block=(128)，每 Block 独立完成 1 个 (token, head) 的哈希与 128D 访存
template <typename T>
__global__ void PleNgramLookupImpl(
    const int32_t *token_ids, const int32_t *history, const int64_t *multipliers,
    const int64_t *offsets, const int64_t *vocab_sizes, const uint8_t *table,
    const float *weight_scale, int tokens, int ngram_size, int heads_per_ngram,
    int head_dim, int eos_id, uint64_t vocab_rows, T *output) {
  const int total_heads = (ngram_size - 1) * heads_per_ngram;
  const int bid = blockIdx.x;
  if (bid >= tokens * total_heads) return;
  const int tok = bid / total_heads, head = bid % total_heads;
  const int n_len = (head / heads_per_ngram) + 2, hist_len = ngram_size - 1;
  auto read_seq = [&](int p) -> int64_t {
    return p < 0 ? eos_id : (p < hist_len ? history[p] : token_ids[p - hist_len]);
  };
  uint64_t mix = (uint64_t)read_seq(hist_len + tok) * (uint64_t)multipliers[0];
  bool hit_eos = false;
  for (int s = 1; s < n_len; ++s) {
    int64_t prev = eos_id;
    if (!hit_eos) { prev = read_seq(hist_len + tok - s); if (prev == eos_id) hit_eos = true; }
    mix ^= (uint64_t)prev * (uint64_t)multipliers[s];
  }
  int64_t v_size = vocab_sizes[head], rem = (int64_t)mix % v_size;
  if (rem < 0) rem += v_size;
  int64_t row_id = rem + offsets[head];
  float scale = weight_scale[0];
  uint64_t out_base = ((uint64_t)tok * total_heads + head) * head_dim;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
    output[out_base + d] = FromFloat<T>(DecodeFp8E4M3(table[(uint64_t)row_id * head_dim + d]) * scale);
}

// PleGateValueImpl: 带符号平方根点积门控
template <typename T>
__global__ void PleGateValueImpl(const T *key, const T *query, const T *val,
                                 int tokens, int hc_count, int H, T *out) {
  int br = blockIdx.x;
  if (br >= tokens * hc_count) return;
  int tok = br / hc_count;
  uint64_t kq_base = (uint64_t)br * H, v_base = (uint64_t)tok * H;
  float dot = 0.0f;
  for (int d = threadIdx.x; d < H; d += blockDim.x)
    dot = fmaf(ToFloat(key[kq_base + d]), ToFloat(query[kq_base + d]), dot);
  __shared__ float warp_buf[32];
  dot = BlockReduceSum(dot, warp_buf);
  float s = dot * rsqrtf((float)H);
  float gate = 1.0f / (1.0f + __expf(-copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s)));
  for (int d = threadIdx.x; d < H; d += blockDim.x)
    out[kq_base + d] = FromFloat<T>(gate * ToFloat(val[v_base + d]));
}
```

---

### 3.6 MoE 混合专家（Router + NVFP4 / FP8 + Shared Expert）算子族

#### 1) 完整数学公式
- **`MoeTopkRouter`**：$p_t = \text{Softmax}(\ell_t)$，$\{e_{t,1..8}\} = \text{TopK}(p_t, 8)$，$w_{t,k} = \frac{p_{t,e_{t,k}}}{\sum_{j=1}^8 p_{t,e_{t,j}}}$；
- **`MoeNvfp4Ffn` / `MoeFp8Ffn`**：$y_t^{\text{routed}} = \sum_{k=1}^{8} w_{t,k} \cdot W_{\text{down}}^{(e_{t,k})} \left(\text{SiLU}(W_{\text{gate}}^{(e_{t,k})} x_t) \odot (W_{\text{up}}^{(e_{t,k})} x_t)\right)$；
- **`SwiGLU`**（用于 Shared Expert）：$\text{SwiGLU}(g, u) = \frac{g}{1 + e^{-g}} \odot u$；
- **`SharedExpertGateAdd`**：$y_t = y_t^{\text{routed}} + \sigma(\text{logit}_t) \cdot y_t^{\text{shared}}$。

#### 2) PyTorch 参考实现（涵盖 Router + Routed Experts + Shared Expert）
```python
def qwen4_moe_block_forward(x, router_w, sh_gate_w, sh_gate_proj, sh_up_proj, sh_down_proj,
                            experts_gate, experts_up, experts_down, top_k=8):
    # x: [T, 2048]
    T, D = x.shape
    # 1. MoeTopkRouter
    probs = F.softmax(F.linear(x, router_w).float(), dim=-1)      # [T, 256]
    top_w, top_ids = torch.topk(probs, k=top_k, dim=-1)           # [T, 8]
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)               # Renormalize

    # 2. Routed Experts (演示逻辑；实际部署按专家 ID 分组批处理或使用 NVFP4/FP8 融合核)
    routed_out = torch.zeros_like(x, dtype=torch.float32)
    for t in range(T):
        for k in range(top_k):
            e = int(top_ids[t, k].item())
            g = F.linear(x[t], experts_gate[e])                   # [512]
            u = F.linear(x[t], experts_up[e])                     # [512]
            inter = F.silu(g.float()) * u.float()                 # SwiGLU
            routed_out[t] += top_w[t, k] * F.linear(inter.to(x.dtype), experts_down[e]).float()

    # 3. Shared Expert + SharedExpertGateAdd
    sh_inter = F.silu(F.linear(x, sh_gate_proj).float()) * F.linear(x, sh_up_proj).float()
    sh_out = F.linear(sh_inter.to(x.dtype), sh_down_proj).float()
    sh_gate = torch.sigmoid(F.linear(x, sh_gate_w).float())       # [T, 1]
    return (routed_out + sh_gate * sh_out).to(x.dtype)
```

#### 3) C++ CUDA 实现（摘自 `moe_kernel.cuh`、`moe_fp8_kernel.cuh` 与 `swiglu_kernel.cuh`）
```cpp
// 1. MoeTopkRouterImpl: Block 并行 Softmax + Warp-0 32 线程并行 Top-8 选择 (3.8 µs vs 串行 13.4 µs)
template <typename T>
__global__ void MoeTopkRouterImpl(const T *logits, int tokens, int num_experts, int top_k,
                                  bool renorm, int32_t *expert_ids, float *expert_weights) {
  int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tok >= tokens) return;
  __shared__ float probs[512], scratch[32];
  float lmax = -1e38f;
  for (int e = tid; e < num_experts; e += blockDim.x) {
    float v = ToFloat(logits[(uint64_t)tok * num_experts + e]);
    probs[e] = v; lmax = fmaxf(lmax, v);
  }
  float row_max = BlockReduceMax(lmax, scratch);
  float lsum = 0.0f;
  for (int e = tid; e < num_experts; e += blockDim.x) {
    float p = __expf(probs[e] - row_max); probs[e] = p; lsum += p;
  }
  float inv_sum = 1.0f / BlockReduceSum(lsum, scratch);
  for (int e = tid; e < num_experts; e += blockDim.x) probs[e] *= inv_sum;
  __syncthreads();
  if (warp == 0) {
    uint64_t out_base = (uint64_t)tok * top_k;
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      float bp = -1.0f; int be = 0;
      for (int e = lane; e < num_experts; e += 32)
        if (probs[e] > bp) { bp = probs[e]; be = e; }
      for (int off = 16; off > 0; off >>= 1) {
        float op = __shfl_xor_sync(0xFFFFFFFFU, bp, off);
        int oe = __shfl_xor_sync(0xFFFFFFFFU, be, off);
        if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
      }
      if (lane == 0) { expert_ids[out_base + k] = be; expert_weights[out_base + k] = bp; wsum += bp; probs[be] = -1.0f; }
      __syncwarp();
    }
    if (lane == 0 && renorm && wsum > 0.0f)
      for (int k = 0; k < top_k; ++k) expert_weights[out_base + k] /= wsum;
  }
}

// 2. NVFP4 单行 16-element 子块点积 + 128-bit SM120 合并流式加载 (moe_kernel.cuh)
// 每个 36B 块：[0..3] = 4x FP8 E4M3 scale，[4..35] = 4 组 8B packed E2M1 (byte j 含 elem j 与 j+8)
__device__ __forceinline__ float DotNvfp4SmemSubBlockRegs(const uint8_t *blk, int sub,
                                                          float4 x0, float4 x1, float4 x2, float4 x3) {
  float scale = cuda_primitives::DecodeFp8E4M3ScaleHalf(blk[sub]);  // 硬件 cvt.rn.f16x2.e4m3x2
  const uint32_t *wp = reinterpret_cast<const uint32_t *>(blk + 4 + sub * 8);
  uint32_t w0 = wp[0], w1 = wp[1];
  float acc = 0.0f;
  // 纯寄存器位运算解码 E2M1 (0xC8643210 查找表，零 Local Memory 溢出！)
  acc = fmaf(x0.x, Fp4Lut2x(w0),       acc); acc = fmaf(x2.x, Fp4Lut2x(w0 >> 4),  acc);
  acc = fmaf(x0.y, Fp4Lut2x(w0 >> 8),  acc); acc = fmaf(x2.y, Fp4Lut2x(w0 >> 12), acc);
  acc = fmaf(x0.z, Fp4Lut2x(w0 >> 16), acc); acc = fmaf(x2.z, Fp4Lut2x(w0 >> 20), acc);
  acc = fmaf(x0.w, Fp4Lut2x(w0 >> 24), acc); acc = fmaf(x2.w, Fp4Lut2x(w0 >> 28), acc);
  acc = fmaf(x1.x, Fp4Lut2x(w1),       acc); acc = fmaf(x3.x, Fp4Lut2x(w1 >> 4),  acc);
  acc = fmaf(x1.y, Fp4Lut2x(w1 >> 8),  acc); acc = fmaf(x3.y, Fp4Lut2x(w1 >> 12), acc);
  acc = fmaf(x1.z, Fp4Lut2x(w1 >> 16), acc); acc = fmaf(x3.z, Fp4Lut2x(w1 >> 20), acc);
  acc = fmaf(x1.w, Fp4Lut2x(w1 >> 24), acc); acc = fmaf(x3.w, Fp4Lut2x(w1 >> 28), acc);
  return acc * scale;
}

// 3. FP8 128x128 块量化专家核心内层解码 (moe_fp8_kernel.cuh)
// 每 8 个 lane 协作处理 1 个 128-element 缩放块（每 lane 16B FP8 -> 硬件解码 16 float + scale_inv）
// Prefill 大批量时直接调用 SM89+ FP8 Tensor Core: mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32!

// 4. SharedExpertGateAddImpl (moe_kernel.cuh)
template <typename T>
__global__ void SharedExpertGateAddImpl(const T *routed, const T *shared, const T *gate_logit,
                                        int tokens, int H, T *out) {
  uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (uint64_t)tokens * H) return;
  float gate = 1.0f / (1.0f + __expf(-ToFloat(gate_logit[idx / H])));
  out[idx] = FromFloat<T>(fmaf(gate, ToFloat(shared[idx]), ToFloat(routed[idx])));
}
```

---

### 3.7 注意力基础辅助算子与投机解码（DFlash2）算子族

以下 6 个辅助算子支撑 GDN 与 QSA（两大主算子本身在第四章详细展开），最后 3 个算子支撑 DFlash2 块扩散投机加速：

1. **`RmsNorm`**（标准 RMSNorm 用于 GDN `ssm_norm`，权重**不加 1.0**；Gemma 预加 `+1.0` 权重用于 QSA `q_norm / k_norm`）：
   $$y_d = \frac{x_d}{\sqrt{\frac{1}{H}\sum_{i=0}^{H-1} x_i^2 + \epsilon}} \cdot w_d$$
2. **`SplitGatedQuery`**（QSA 专用）：`attn_q` 输出形状为 `[T, 16, 512]`，前 256 维是 Query、后 256 维是输出门控 `attention_gate`：
   $$Q[t,h,d] = QG[t,h,d], \qquad G[t,h,d] = QG[t,h,d + 256]$$
3. **`PartialMultiAxisRope`**（部分维度 3D 交错 M-RoPE）：QSA 每头 256 维中仅对前 `rotary_dim = 64` 维（32 对）旋转，后 192 维原样透传；第 $p \in [0, 31]$ 对的坐标轴由交错规则决定（`mrope_section = [11, 11, 10]`）：
   $$\text{axis}(p) = \begin{cases} 1\ (H), & p \bmod 3 = 1 \text{ 且 } p < 33 \\ 2\ (W), & p \bmod 3 = 2 \text{ 且 } p < 30 \\ 0\ (T), & \text{其余情况} \end{cases}, \qquad \theta_p = \text{pos}_{\text{axis}(p), t} \cdot 10000000^{-2p/64}$$
4. **`StoreKvCache`**：按设备端指针 `*cache_position + t` 将旋转后的 `K[T, 2, 256]` 和 `V[T, 2, 256]` 写入 KV Cache，保证 CUDA Graph 常驻无需重新捕获。
5. **`SigmoidGate`**：$y_i = x_i \cdot \frac{1}{1 + e^{-g_i}}$（同时用于 GDN 和 QSA 的输出门控）。
6. **`CausalConv1d`**（GDN 专用）：对 `qkv [T, 8192]` 的每个通道独立做核宽 `k=4` 的深度因果卷积并接 SiLU，同时更新 `state [8192, 3]`。
7. **DFlash2 投机解码算子**：
   - `DSpineTapCopy`：在 Layer `20, 24, 28, 32, 36` 的 `block_input` 处无损采集第 `[19, 23, 27, 31, 35]` 层隐特征；
   - `DFlashGroupedConv`：5 层草稿模型内执行的分组动态因果 2-tap 卷积 $y_{t,d} = \sum_{\tau=0}^{1}(w_{\text{base}}[\tau,d] + \text{coeff}[t,\tau,\lfloor d/16\rfloor])\,x_{t-\tau,d}$；
   - `DFlash2CandidateSelect`：先按 256 列分块求 `chunk_max` 剪枝 248K 词表，再精准提取 Top-16 候选并由轻量低秩选择器（`rank=256`）一次选出长度为 7 的高质量草稿块！

- **PyTorch 联合实现（`SplitGatedQuery` + `PartialMultiAxisRope` + `CausalConv1d` + `SigmoidGate`）**：
```python
def partial_interleaved_mrope(x, position_ids, rotary_dim=64, sections=(11, 11, 10), theta=1e7):
    # x: [T, H, 256], position_ids: [3, T] (T/H/W)
    T, H, D = x.shape
    half = rotary_dim // 2  # 32
    pair = torch.arange(half, device=x.device)
    axis = torch.zeros(half, dtype=torch.long, device=x.device)
    axis[(pair % 3 == 1) & (pair < 3 * sections[1])] = 1
    axis[(pair % 3 == 2) & (pair < 3 * sections[2])] = 2
    inv_freq = theta ** (-2.0 * pair.float() / rotary_dim)        # [32]
    pos = position_ids[axis].transpose(0, 1).float()              # [T, 32]
    angles = (pos * inv_freq).unsqueeze(1)                        # [T, 1, 32]
    c, s = torch.cos(angles), torch.sin(angles)
    x0, x1, x_pass = x[..., :half].float(), x[..., half:rotary_dim].float(), x[..., rotary_dim:]
    rot = torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1).to(x.dtype)
    return torch.cat([rot, x_pass], dim=-1)

def causal_conv1d_silu(x, weight, state):
    # x: [T, C], weight: [C, 4], state: [C, 3]
    x_cat = torch.cat([state.transpose(0, 1), x.float()], dim=0)  # [T+3, C]
    new_state = x_cat[-3:].transpose(0, 1).contiguous()
    y = F.conv1d(x_cat.transpose(0, 1).unsqueeze(0), weight.unsqueeze(1), groups=x.shape[1])[0].transpose(0, 1)
    return F.silu(y).to(x.dtype), new_state
```
- **C++ CUDA 核心片段**（摘自 `gated_attention_kernel.cuh` & `delta_net_kernel.cuh`）：
```cpp
// SplitGatedQueryImpl: 拆分 [T, 16, 512] -> query[T, 16, 256] + gate[T, 16, 256]
template <typename T>
__global__ void SplitGatedQueryImpl(const T *qg, int tokens, int heads, int d_head, T *q, T *gate) {
  int64_t total = (int64_t)tokens * heads * d_head;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
    int d = i % d_head; int64_t src = (i / d_head) * 2 * d_head + d;
    q[i] = qg[src]; gate[i] = qg[src + d_head];
  }
}

// CausalConvImpl: 每线程独占 1 个通道，历史 state[3] 常驻寄存器，完成卷积 + SiLU + 状态原地更新
template <typename T>
__global__ void CausalConvImpl(const T *in, const float *w, float *state, int tokens, int C, int K, T *out) {
  int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= C) return;
  float hist[3] = {state[ch * 3], state[ch * 3 + 1], state[ch * 3 + 2]};
  for (int t = 0; t < tokens; ++t) {
    uint64_t idx = (uint64_t)t * C + ch;
    float cur = ToFloat(in[idx]);
    float sum = fmaf(cur, w[ch * K + 3], fmaf(hist[2], w[ch * K + 2], fmaf(hist[1], w[ch * K + 1], hist[0] * w[ch * K])));
    out[idx] = FromFloat<T>(sum / (1.0f + expf(-sum)));
    hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = cur;
  }
  state[ch * 3] = hist[0]; state[ch * 3 + 1] = hist[1]; state[ch * 3 + 2] = hist[2];
}
```

---
## 四、深度专题：Gated DeltaNet、Qwen Sparse Attention 与 3:1 混合设计

如果说 **256 专家 MoE** 解决了“大模型推理算力和带宽太贵”的问题，那么 **Gated DeltaNet（GDN）+ Qwen Sparse Attention（QSA）的 3:1 混合注意力设计**，则一举攻克了“原生 100 万（1M）超长上下文下 KV Cache 显存爆炸与 $O(L^2)$ 算力雪崩”的世界级难题！

![Gated DeltaNet + Qwen Sparse Attention 3:1 混合注意力全景图](./images/qwen4_gdn_qsa_hybrid_architecture.svg)
*图 4-1：Qwen4-35B-A3B 的 Gated DeltaNet（左）、Qwen Sparse Attention（右）内部机理，以及 40 层 3:1 编排节拍与 1M 上下文显存实账对比（底）。*

---

### 4.1 Gated DeltaNet（GDN）：数学推导、双模式算法与双端源码

#### 1) 从“笨拙累加”到“门控精准擦写”的理论演进（论文 arXiv:2412.06464）

传统 Softmax Attention 每生成一个新词都要回头翻看全部历史 $K_{1..t}, V_{1..t}$，显存和时间都是 $O(L)$ / $O(L^2)$。**线性注意力（Linear Attention）** 的核心想法是：把历史所有键值对压缩进一块**固定大小的状态矩阵** $S_t \in \mathbb{R}^{d_v \times d_k}$（在 Qwen4 中每个 V 头都是固定的 $128 \times 128$ 矩阵！）。但它经历了四代进化才真正实用：

1. **初代 Linear Attention**：
   $$S_t = S_{t-1} + v_t k_t^\top, \qquad o_t = S_t q_t$$
   *缺陷*：$128 \times 128$ 矩阵最多只能无冲突存放 128 组正交键值对；一味累加很快就“写爆碰撞”，旧垃圾占满内存。
2. **Mamba2（全局衰减门控）**：
   $$S_t = \alpha_t S_{t-1} + v_t k_t^\top, \qquad \alpha_t \in (0, 1)$$
   *改进与缺陷*：引入遗忘门 $\alpha_t$，在切换话题时可以设 $\alpha_t \to 0$ 一键清空旧记忆；但它对所有旧记忆**一视同仁地等比例衰减**，无法“只修改某一条过时信息而保留其他重要事实”。
3. **DeltaNet（在线学习 Delta 纠错规则）**：
   把状态矩阵 $S$ 看成一块“在线关联记忆（Fast Weight）”，每来一对新 $(k_t, v_t)$，先读出当前记忆中 $k_t$ 对应的旧值 $v_t^{\text{old}} = S_{t-1} k_t$，再以学习率 $\beta_t \in (0, 1)$ 做一步梯度下降最小化误差 $\mathcal{L}(S) = \frac{1}{2}\|S k_t - v_t\|^2$：
   $$S_t = S_{t-1} - \beta_t (S_{t-1} k_t - v_t) k_t^\top = S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$$
   *改进与缺陷*：能极其精准地“擦掉 $k_t$ 对应的旧值、写入新值”（关联召回极强）；但每次只能改 1 个方向，遇到上下文大切换时无法快速清屏！
4. **Gated DeltaNet（集大成者：门控遗忘 + Delta 精准更新）**：
   将 Mamba2 的全局衰减 $\alpha_t$ 与 DeltaNet 的精准覆盖 $\beta_t$ 优雅合二为一：
   $$\boxed{S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top, \qquad o_t = \frac{1}{\sqrt{d_k}} S_t q_t}$$
   - 需要**快速清空过时上下文**时：模型让 $\alpha_t \to 0$；
   - 需要**精准修改某条记忆而不伤及无辜**时：模型让 $\alpha_t \to 1$，退化为纯 Delta 规则；
   - 从优化视角看，这正是**带自适应权重衰减（Weight Decay）的测试时在线 SGD**！

#### 2) Qwen4-35B-A3B 中 GDN 层的完整前向公式

在 Qwen4 的 30 个 GDN 层（$H_{qk}=16, H_v=32, d_k=d_v=128$）中，给定输入 $x_t \in \mathbb{R}^{2048}$：
1. **多路线性投影**：
   - `qkv` $\in \mathbb{R}^{8192}$（$Q: 2048, K: 2048, V: 4096$，转换期按 V-head 交错重排），`z` $\in \mathbb{R}^{4096}$，$\alpha_{\text{raw}}, \beta_{\text{raw}} \in \mathbb{R}^{32}$；
2. **局部短程混合（`CausalConv1d` + `SiLU`）**：
   - 对 8192 通道做核宽 `k=4` 的深度因果卷积并过 SiLU，切分出 $q_t, k_t \in \mathbb{R}^{16\times 128}$ 与 $v_t \in \mathbb{R}^{32 \times 128}$；
3. **L2 归一化与头映射**：
   - 第 $h \in [0, 31]$ 个 V 头复用的 Q/K 头编号为 $h_{qk} = h \bmod 16$（每对 V 头共享 1 组 Q/K）；
   - $\hat{q}_{t,h} = \frac{q_{t,h_{qk}}}{\|q_{t,h_{qk}}\|_2 + \epsilon} \cdot \frac{1}{\sqrt{128}}$，$\hat{k}_{t,h} = \frac{k_{t,h_{qk}}}{\|k_{t,h_{qk}}\|_2 + \epsilon}$；
4. **对数衰减系数与写入门控**：
   $$g_{t,h} = -\exp(A_{\log}[h]) \cdot \operatorname{softplus}(\alpha_{\text{raw}}[t,h] + b_{\text{dt}}[h]) \le 0, \qquad \alpha_{t,h} = \exp(g_{t,h}) \in (0, 1], \qquad \beta_{t,h} = \sigma(\beta_{\text{raw}}[t,h])$$
5. **状态递推（Decode）与 Chunkwise WY/UT 并行（Prefill）**：
   - **Decode / Verify（`M ≤ 8`）**：按步展开为等价的高效三行递推：
     $$\text{proj} = S_{t-1} \hat{k}_t, \qquad \delta_t = \beta_t (v_t - \alpha_t \cdot \text{proj}), \qquad S_t = \alpha_t S_{t-1} + \delta_t \hat{k}_t^\top, \qquad o_t = S_t \hat{q}_t$$
   - **Prefill（`M > 8`，64-token 分块 WY/UT 并行）**：将长序列切成 $C=64$ 的块，利用 Householder 乘积的 WY 表示与 UT 变换，在块内构造下三角线性方程组 $T_{[c]} = [I + \operatorname{strictLower}(\operatorname{diag}(\beta) K K^\top \odot \Gamma)]^{-1}\operatorname{diag}(\beta)$ 求解 $W_{[c]} = T_{[c]} K_{[c]},\, U_{[c]} = T_{[c]} V_{[c]}$，从而将整个 64-token 块的状态传播与输出全部转化为 **GPU Tensor Core 友好的大矩阵乘**！
6. **门控输出**：
   - 对 $o_t \in \mathbb{R}^{32 \times 128}$ 做**标准 RMSNorm**（注意：此处 `ssm_norm.weight` **不加 1.0**！），再乘以 Sigmoid 门控 `SigmoidGate(z)`，最后经 `out_proj`（`4096 → 2048`）输出。

#### 3) Gated DeltaNet PyTorch 参考实现（递推版 + Chunkwise 并行原理版）

```python
import math
import torch
import torch.nn.functional as F

def qwen4_gdn_recurrent(qkv_conv, alpha, beta, z, A_log, dt_bias, ssm_norm_w, out_proj_w,
                        state, num_k_heads=16, num_v_heads=32, head_dim=128, eps=1e-6):
    """
    qkv_conv: [T, 8192] (CausalConv1d + SiLU 后)
    alpha, beta: [T, 32]   |  z: [T, 4096]
    state: [32, 128, 128] (FP32, 原地更新)
    """
    T = qkv_conv.shape[0]
    k_dim = num_k_heads * head_dim  # 2048
    Q = qkv_conv[:, :k_dim].view(T, num_k_heads, head_dim).float()
    K = qkv_conv[:, k_dim : 2 * k_dim].view(T, num_k_heads, head_dim).float()
    V = qkv_conv[:, 2 * k_dim :].view(T, num_v_heads, head_dim).float()

    S = state.float().clone()                                      # [32, d_v=128, d_k=128]
    outputs = []
    head_idx = torch.arange(num_v_heads, device=Q.device) % num_k_heads

    for t in range(T):
        # 1. L2 Norm + Query scale (1 / sqrt(128))
        q = Q[t, head_idx]                                         # [32, 128]
        k = K[t, head_idx]                                         # [32, 128]
        v = V[t]                                                   # [32, 128]
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + eps) * (1.0 / math.sqrt(head_dim))
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + eps)

        # 2. 衰减门 alpha_decay 与 写入门 beta_u
        g = -torch.exp(A_log.float()) * F.softplus(alpha[t].float() + dt_bias.float())  # [32]
        decay = torch.exp(g).view(num_v_heads, 1, 1)               # [32, 1, 1]
        u = torch.sigmoid(beta[t].float()).view(num_v_heads, 1)    # [32, 1]

        # 3. Gated Delta Rule 核心三步：衰减 -> 计算旧值残差 delta -> 外积覆写 -> 查询
        proj = torch.einsum("hvd,hd->hv", S, k)                    # S_{t-1} · k_t  [32, 128]
        delta = (v - decay.squeeze(-1) * proj) * u                 # β_t (v_t - α_t S_{t-1} k_t)
        S = decay * S + torch.einsum("hv,hd->hvd", delta, k)       # α_t S_{t-1} + δ_t k_t^T
        o = torch.einsum("hvd,hd->hv", S, q)                       # S_t · q_t  [32, 128]
        outputs.append(o)

    out = torch.stack(outputs, dim=0)                              # [T, 32, 128]
    # 4. 标准 RMSNorm (不加 1.0) + SigmoidGate(z) + out_proj
    inv_rms = torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = (out * inv_rms * ssm_norm_w.float()).reshape(T, -1)
    out = out * torch.sigmoid(z.float())
    return F.linear(out.to(qkv_conv.dtype), out_proj_w), S
```

#### 4) Omni-Runtime C++ CUDA 实现剖析（摘自 `kernels/ops/ssm/delta_net_kernel/delta_net_kernel.cuh`）

Omni-Runtime 的 **`DeltaNetImpl`** 是一项极具代表性的寄存器常驻 CUDA 优化：
- **高并发网格排布**：启动 `Grid = (32 V-heads, 128 / 4 = 32)` 共 **1,024 个 Thread Block**（完全填满 GPU SM），每 Block 4 Warp，**每 Warp 负责状态矩阵 `S[head]` 的 1 列（128 个 float），32 个 Lane 各在寄存器 `matrix[0][0..3]` 中常驻 4 个 float**；
- **Speculative Verify `M = 2..8` 零状态反复写回**：在循环 `for (t = 0; t < tokens; ++t)` 之外只读 1 次全局显存、写回 1 次全局显存，中间全部 8 步递推完全在 **GPU 寄存器 + `__shfl_xor_sync`** 内完成，单步立省 ~10 ms！

```cpp
// Omni-Runtime 真实高速内核（delta_net_kernel.cuh）：寄存器常驻 1..8 步递推
template <typename T, int32_t kColumns, int32_t kIsChunkedNorm>
__global__ void DeltaNetImpl(const T *qkv, const T *alpha, const T *beta,
                             const float *decay_weight, const float *time_bias,
                             float *state, int tokens, int key_heads, int value_heads,
                             int head_size, float eps, bool is_log_decay, T *output) {
  const int head = blockIdx.x, lane = threadIdx.x & 31;
  const int first_col = (blockIdx.y * 4 + (threadIdx.x >> 5)) * kColumns;
  const int key_head = head % key_heads, key_size = key_heads * head_size;
  const int channels = 2 * key_size + value_heads * head_size;

  // Step 1: 仅在循环外将状态列加载进寄存器 matrix[kColumns][4]
  float matrix[kColumns][4] = {};
#pragma unroll
  for (int c = 0; c < kColumns; ++c)
    for (int j = 0; j < 4; ++j)
      matrix[c][j] = state[((uint64_t)head * head_size + first_col + c) * head_size + j * 32 + lane];

  // Step 2: 连续处理 tokens (M=1..8) 个时间步，全程零全局状态访存！
  for (int t = 0; t < tokens; ++t) {
    float q[4], k[4];
    for (int j = 0; j < 4; ++j) {
      uint64_t idx = (uint64_t)t * channels + key_head * head_size + j * 32 + lane;
      q[j] = ToFloat(qkv[idx]); k[j] = ToFloat(qkv[idx + key_size]);
    }
    float q_sc = rsqrtf(NormSquareSum(q) + eps) * rsqrtf((float)head_size);
    float k_sc = rsqrtf(NormSquareSum(k) + eps);
    for (int j = 0; j < 4; ++j) { q[j] *= q_sc; k[j] *= k_sc; }

    uint64_t gi = (uint64_t)t * value_heads + head;
    float biased = ToFloat(alpha[gi]) + time_bias[head];
    float sp = biased > 20.0f ? biased : __logf(1.0f + __expf(biased));
    float decay = __expf((is_log_decay ? -__expf(decay_weight[head]) : decay_weight[head]) * sp);
    float upd = __fdividef(1.0f, 1.0f + __expf(-ToFloat(beta[gi])));

#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      int col = first_col + c;
      float proj = 0.0f;
      for (int j = 0; j < 4; ++j) proj = fmaf(matrix[c][j], k[j], proj);
      proj = DeltaWarpSum(proj);  // Warp 内 __shfl_xor_sync 规约
      float val = ToFloat(qkv[(uint64_t)t * channels + 2 * key_size + head * head_size + col]);
      float delta = fmaf(-decay, proj, val) * upd;
      float res = 0.0f;
      for (int j = 0; j < 4; ++j) {
        matrix[c][j] = fmaf(decay, matrix[c][j], k[j] * delta);
        res = fmaf(matrix[c][j], q[j], res);
      }
      res = DeltaWarpSum(res);
      if (lane == 0) output[(uint64_t)t * value_heads * head_size + head * head_size + col] = FromFloat<T>(res);
    }
  }
  // Step 3: 循环结束后统一写回更新后的状态列
#pragma unroll
  for (int c = 0; c < kColumns; ++c)
    for (int j = 0; j < 4; ++j)
      state[((uint64_t)head * head_size + first_col + c) * head_size + j * 32 + lane] = matrix[c][j];
}
```
> **Prefill 长序列加速**：`delta_net_kernel.cuh` 中同时实现了完整的 64-token 分块 WY/UT 管线（`PrepareChunkImpl` → `TransformChunkImpl` 块内累积衰减前缀和 → `SolveChunkImpl` 64×64 下三角求解 → `SubtractChunkImpl` → `FinishChunkImpl`），兼顾长文高吞吐与数值精确对齐。

#### 5) 跨代演进对比（Qwen3.6 → Qwen3.8 → Qwen4）与数值防雷

| 特性 | Qwen3.6-27B | Qwen3.8-Flash-Next | **Qwen4-35B-A3B** |
| --- | :---: | :---: | :---: |
| **V:K 头比** | 3:1（外部显式 `repeat_interleave`） | 3:1 | **2:1（32V : 16K，内核隐式映射）** |
| **单层 FP32 递归状态** | `3.0 MiB` | `3.0 MiB` | **`2.0 MiB`**（30 层共 60 MiB） |
| **输出门控激活函数** | SiLU（允许负值，可能符号翻转） | 可配置 Sigmoid | **强制 Sigmoid（非负衰减，递归更稳）** |
| **投机解码状态回滚槽** | 无 | 无 | **支持中间状态保留与回滚** |
| **关键数值排雷** | `g = -exp(A_log)·softplus(α+b)` 低精度算 `exp(A_log)` 易溢出 `-inf` 致 NaN，必须强保 **FP32**！ | 同左 | 同左（且 `ssm_norm` 为标准 RMSNorm 不加 `+1.0`） |

---

### 4.2 Qwen Sparse Attention（QSA）：无权重索引器、两阶段稀疏注意力与双端源码

#### 1) 为什么需要 QSA？以及 QSA 的精妙两阶段设计

在 10 个全注意力层（Layer `3, 7, 11, ..., 39`）上，即便已经使用了 **8:1 GQA**（16 Q heads 共享 2 KV heads，`head_dim = 256`）来大幅压缩 KV Cache 体积，但如果面对 100 万 Token 上下文仍做稠密全扫描，单层每步就要读取数百 MB KV、计算量高达 $O(L^2)$。

**Qwen Sparse Attention（QSA）** 用一个极其轻巧、**无额外融合权重的 4Q/1K 压缩索引器（Weight-Free Indexer）** 把注意力拆分为两阶段：

##### Stage-1：4:1 压缩索引与并行 Top-512 选块（`QsaIndexCompress` + `QsaSelectBlocks`）
1. **轻量投影**：`index_qk_proj` 将 `block_input [T, 2048]` 投影为 `640` 维 = **4 个 Index Query 头（`4×128`）+ 1 个 Index Key 头（`1×128`）**；
2. **Query 侧**：对 4 个 Index Q 头做 Gemma RMSNorm + 64 维 Partial 3D M-RoPE，得到 $q^{\text{idx}}_{t, h} \in \mathbb{R}^{128}$；
3. **Key 侧 4:1 块压缩**：维护长度 `compress_ratio = 4` 的环形暂存槽 `pending_keys[4, 128]`；每集齐 4 个连续 Token（第 `4b, 4b+1, 4b+2, 4b+3` 位置），计算均值池化：
   $$\bar{k}_b = \frac{1}{4}\sum_{r=0}^{3} k^{\text{idx}}_{4b+r} \xrightarrow{\text{Gemma RMSNorm}} \xrightarrow{\text{Partial M-RoPE (组首位置 } 4b \text{)}} k^{\text{comp}}_b \in \mathbb{R}^{128}$$
   存入 `compressed_k_cache[b]`（体积仅为原 KV Cache 的 $1/32$，在 SGLang 中还可进一步压成 FP8！）；
4. **无权重块相关性打分**：当当前可见历史长度 `key_limit > 2048`（预算 `indexer_budget`）时，计算当前 Query 与所有历史压缩块 $b$ 的相关性得分：
   $$\boxed{\text{Score}(q_t, b) = \frac{1}{\sqrt{128}} \sum_{h=0}^{3} \operatorname{ReLU}\!\left(\langle q^{\text{idx}}_{t,h},\, k^{\text{comp}}_b \rangle\right)}$$
   *为什么用 `ReLU` 累加而不做 Softmax？* 因为 `ReLU` 稀疏过滤掉负相关噪声头、只累加正激活信号，且无需跨序列归约，**在 GPU 上单遍流式扫描即可算完，计算极快**！
5. **预算分配（512 个块 = 2048 Token）**：
   - **Sink 锚点块**：永久保留最开头的 `4` 个块（前 16 个 Token，稳定全局 Attention Sink）；
   - **Local 局部窗口**：永久保留最近的 `256` 个块（最近 1024 个 Token，保局部流畅性）；
   - **Top-K 远距关键块**：从中间历史区 `[4 .. num_blocks - 256)` 中按 `Score(q_t, b)` 选出最高的 **`252` 个块**（共 1008 个远距核心 Token）；
   - 再加上末尾尚未凑满 4 个的 `0..3` 个残余 Token——总计恒定不超过 `2048` Token！

##### Stage-2：精选稀疏 GQA 注意力 + 输出门控（`QsaSparseAttention` + `SigmoidGate`）
- 将选中的 512 个块号按升序展开为精确的原始 KV 位置 `k_pos = selected_blocks[idx / 4] * 4 + (idx % 4)`，执行标准 8:1 GQA 在线 Softmax 注意力（16 Q / 2 KV, `head_dim = 256`）；
- 若当前序列长度 `<= 2048`，直接跳过 Stage-1 零开销走稠密注意！
- 最后乘以 `Sigmoid(attention_gate)` 并经 `o_proj (4096 → 2048)` 输出。

#### 2) QSA 完整 PyTorch 参考实现

```python
def qwen4_qsa_forward(q_main, k_cache, v_cache, attn_gate, o_proj_w,
                      index_q, compressed_k_cache,
                      budget=2048, compress_ratio=4):
    """
    q_main: [1, 16, 256] (已过 Q-Norm & Partial M-RoPE)
    k_cache, v_cache: [L, 2, 256]
    index_q: [4, 128] (已过 Q-Norm & Partial M-RoPE)
    compressed_k_cache: [L // 4, 128] (已过 MeanPool4 + K-Norm + Partial M-RoPE)
    """
    L = k_cache.shape[0]
    if L <= budget:
        active_pos = torch.arange(L, device=q_main.device)
    else:
        num_blocks = L // compress_ratio
        tail_tokens = L - num_blocks * compress_ratio
        budget_blocks = min(num_blocks, (budget - tail_tokens) // compress_ratio)  # <= 512
        sink_blocks = min(4, budget_blocks // 16)                                  # 4
        local_blocks = min(256, max(1, budget_blocks // 2))                        # 256
        local_begin = max(sink_blocks, num_blocks - local_blocks)
        topk_hist = max(0, budget_blocks - sink_blocks - (num_blocks - local_begin))

        # Stage-1: Weight-free 4Q/1K 打分: sum_h ReLU(q_h · k_b) / sqrt(128)
        hist_k = compressed_k_cache[sink_blocks:local_begin].float()               # [H_blk, 128]
        dots = torch.einsum("hd,bd->bh", index_q.float(), hist_k)                  # [H_blk, 4]
        scores = F.relu(dots).sum(dim=-1) / (128.0 ** 0.5)                         # [H_blk]
        top_rel = torch.topk(scores, k=topk_hist, largest=True).indices + sink_blocks

        sel_blocks = torch.cat([
            torch.arange(0, sink_blocks, device=q_main.device),
            torch.sort(top_rel).values,
            torch.arange(local_begin, num_blocks, device=q_main.device),
        ])
        # 展开块号为原始 Token 索引 + 末尾残余 Token
        offsets = torch.arange(compress_ratio, device=q_main.device)
        comp_pos = (sel_blocks.unsqueeze(-1) * compress_ratio + offsets).reshape(-1)
        tail_pos = torch.arange(num_blocks * compress_ratio, L, device=q_main.device)
        active_pos = torch.cat([comp_pos, tail_pos])                               # 长度 <= 2048

    # Stage-2: 8:1 GQA 稀疏注意力 (16 Q heads 共享 2 KV heads, d=256)
    k_sel = k_cache[active_pos].repeat_interleave(8, dim=1)                        # [<=2048, 16, 256]
    v_sel = v_cache[active_pos].repeat_interleave(8, dim=1)                        # [<=2048, 16, 256]
    attn_out = F.scaled_dot_product_attention(
        q_main.transpose(0, 1).unsqueeze(0),         # [1, 16, 1, 256]
        k_sel.transpose(0, 1).unsqueeze(0),          # [1, 16, <=2048, 256]
        v_sel.transpose(0, 1).unsqueeze(0),
        is_causal=False,
    ).squeeze(0).transpose(0, 1).reshape(1, 4096)
    # SigmoidGate + o_proj
    gated = attn_out * torch.sigmoid(attn_gate.reshape(1, 4096).float()).to(attn_out.dtype)
    return F.linear(gated, o_proj_w)
```

#### 3) Omni-Runtime C++ CUDA 实现剖析（摘自 `kernels/ops/attention/qsa_kernel/qsa_kernel.cuh`）

Omni-Runtime 对 QSA 进行了三项决定性的 GPU 级工程优化：
1. **Stage-1 单遍 `float4` 向量化打分 + 256 线程并行二分 Top-K 选块（`QsaSelectBlocksImpl`）**：
   - 将内层循环反转，每条 `compressed_k_cache[b]` 仅以 128-bit `float4` **读 1 遍**，同时点积全部 4 个 Index Q 头（内存带宽降 **4×**）；投机验证 `M=2..8` 时更启用 `QsaBatchScoreBlocksImpl`，8 个 Query 共享同一遍 K 扫描（带宽再降 **8×**）！
   - 用 **20 轮并行二分搜索**定位精确阈值 `lo`，再用 256 线程 **`__ballot_sync` + `__popc(mask & lower_mask)`** 并行压缩写出严格升序的 `selected_blocks`，彻底消灭单线程串行扫描！
2. **Stage-2 Decode Split-K + 8:1 GQA 共享 KV + `kTileK=4` 批量预取（`QsaDecodeSplitImpl`）**：
   - 启动 `Grid = (2 KV_heads, 16 partitions, M)`、`Block = (32 lanes, 8 Q_heads)`；
   - 同一 Block 内的 8 个 Warp 对应同一 KV Head 的 8 个 Q Head，每轮循环 **4 个 Warp 协同 `uint4` 读 4 条 K、4 个 Warp 协同 `uint4` 读 4 条 V** 到 Shared Memory（`k_tile[4][32]` / `v_tile[4][32]`），8 个 Q Head 共享这份 KV（**KV 显存带宽直降 8 倍，且 `__syncthreads()` 同步次数砍掉 4 倍**），最终由 `QsaDecodeMergeImpl` 合并 16 个分片的 `(max, sum_exp, o_acc)`！

```cpp
// Stage-1 核心：float4 单遍读 K 同步算 4 个 Index Q Head + 20 轮并行二分 + __ballot_sync 压缩输出
for (int b = sink_blocks + tid; b < local_begin; b += 256) {
  const float4 *kv4 = reinterpret_cast<const float4 *>(compressed_k_cache + (uint64_t)b * 128);
  float dots[4] = {};
  for (int d4 = 0; d4 < 32; ++d4) {
    float4 kv = kv4[d4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      float4 qv = q_smem4[h * 32 + d4];
      dots[h] = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, fmaf(qv.w, kv.w, dots[h]))));
    }
  }
  float total = fmaxf(0.f, dots[0]*idx_scale) + fmaxf(0.f, dots[1]*idx_scale)
              + fmaxf(0.f, dots[2]*idx_scale) + fmaxf(0.f, dots[3]*idx_scale);
  scores[b] = total; local_min = fminf(local_min, total); local_max = fmaxf(local_max, total);
}

// Stage-2 核心：逻辑索引映射 + 8:1 GQA 共享 k_tile[4][32]/v_tile[4][32] 在线 Softmax
__device__ __forceinline__ int32_t QsaMapLogicalKeyPos(
    int idx, int sel_cnt, int ratio, int tail_base, int dense_start, const int32_t *sel_blocks) {
  if (sel_cnt <= 0 || sel_blocks == nullptr) return dense_start + idx;
  int comp_toks = sel_cnt * ratio;
  return idx < comp_toks ? (sel_blocks[idx / ratio] * ratio + (idx % ratio)) : (tail_base + idx - comp_toks);
}
// 在 QsaDecodeSplitImpl 内：sub_head 0..3 加载 k_tile[0..3], sub_head 4..7 加载 v_tile[0..3]
// 随后 8 个 Q Head 各自用寄存器 q_reg[8] 与 k_tile/v_tile 做 Warp __shfl_xor_sync 点积并更新 online softmax！
```

#### 4) 稀疏注意力横向对标：Qwen4 QSA vs DeepSeek-V3.2 DSA vs GLM-5.3 k-pool

| 对比维度 | DeepSeek-V3.2 DSA | GLM-5.3 k-pool | **Qwen4-35B-A3B QSA** |
| --- | :---: | :---: | :---: |
| **稀疏选择粒度** | 逐 Token 选择（1:1） | 4:1 块选择 | **4:1 块选择（512 块 = 2048 tok + 0～3 尾词）** |
| **索引器头数 × 维度** | 64 头 × 128 维 | 块池化索引 | **仅 4 Q 头 / 1 K 头 × 128 维（无融合权重）** |
| **块内池化与位置编码** | 无池化 | 可学习 `softmax(gate + APE)` 加权池化 | **等权均值池化 → 零中心 Norm → 组首第 0 位置 M-RoPE** |
| **单层索引器参数 / 部署层数** | `13.96M` / 全 61 层 | 中等 | **`1.31M` / 仅 10 层（索引打分算力仅 DSA 的 1/64！）** |

---

### 4.3 3:1 混合设计深度剖析：为什么既不全用 GDN 也不全用 QSA？

初学者读到这里一定会问一个直击灵魂的问题：**“既然 GDN 显存恒定 $O(1)$、速度那么快，为什么不 40 层全用 GDN？既然 QSA 已经把注意力稀疏到了 2048 预算，为什么不 40 层全用 QSA？”**

#### 直观类比：速记员（GDN） + 精准图书管理员（QSA）
- **如果 40 层全用 GDN（只有速记员）**：不管你给它看 1 页纸还是 1,000 页代码库，每层速记员手里只有一张固定大小的笔记卡（`32 × 128 × 128` 矩阵）。它能极快地记住整体主旨、代码风格和逻辑走向，但如果你突然问它：“第 347 页第 12 行的密钥字符串是什么？”，固定容量的笔记卡早就把精确字符压缩模糊了——这就是线性注意力天生的**精确检索（Associative Recall / NIAH）瓶颈**。
- **如果 40 层全用 QSA（只有图书管理员）**：虽然每步只看 2048 个精选 Token，但第一，40 层全部存完整 KV Cache 在 1M 上下文下仍要吃掉 **80 GiB** 显存（4 倍于 10 层）；第二，离散 Top-K 选块可能遗漏那些分散在全文各处、单块得分不高但汇总起来至关重要的**全局弥散语境**（例如整本书的情感基调、累计状态变化）。
- **Qwen4 的 3:1 黄金混合设计（`10 × [3 × GDN → 1 × QSA]`）**：
  - **连续 3 层 GDN**：以几乎为零的状态显存（30 层合计仅 **62.81 MiB**，与上下文是 8K 还是 1M 无关！），高频、平滑地提炼局部句法与全局连续语义流，把隐状态打磨得高度聚焦；
  - **每隔 3 层插 1 层 QSA**：用 GDN 刚刚提炼好的高质量 Query，借助 4Q/1K 索引器跨越数十万 Token 精准翻回原文定位关键段落（Needle-in-a-Haystack），把逐字精确的事实直接注回 4 路 HyperConnection 残差高速公路！

#### 定量对比：8K / 128K / 1M 上下文显存与特性硬核实账

按 Qwen4 维度（40 层，16 Q / 2 KV，`head_dim=256`，BF16 KV Cache）精确计算：

| 架构方案 | 8K 上下文状态显存 | 128K 上下文状态显存 | **1M (1,048,576) 状态显存** | 单步 Decode 注意力复杂度 | 精确大海捞针 (NIAH) | 全局连贯摘要 |
| --- | ---: | ---: | ---: | :---: | :---: | :---: |
| **传统 40L MHA (16H)** | 5.00 GiB | 80.00 GiB | **640.00 GiB**（彻底 OOM） | $O(L)$ 全扫 | ★★★★★ | ★★★★★ |
| **纯 40L GQA (2KV)** | 0.62 GiB | 10.00 GiB | **80.00 GiB** | $O(L)$ 全扫（1M 极慢） | ★★★★★ | ★★★★★ |
| **纯 40L GDN（无 KV）** | 0.08 GiB | 0.08 GiB | **0.08 GiB**（恒定） | $O(1)$ 恒定 | ★★☆☆☆（易遗忘精确细节） | ★★★★☆ |
| **Qwen4 3:1 (30 GDN + 10 QSA)** | **0.23 GiB** | **2.72 GiB** | **20.37 GiB**（FP8 索引） | **$O(1)$ + 稀疏 2048 预算** | **★★★★★** | **★★★★★** |

*注：1M 下 Qwen4 显存明细 = 10 层 QSA KV Cache `20.00 GiB` + 10 层压缩索引 Cache（FP8 `0.31 GiB` / F32 `1.25 GiB`）+ 30 层 GDN 循环与卷积状态 `62.81 MiB` + Layer 1 PLE 卷积状态 `0.28 MiB` —— 比传统 40L MHA 暴降 **31.4 倍**！*

#### 实战场景推演：100,000 Token 代码库中如何精准回答一个问题？

假设你把一个 100K Token 的 C++ 工程喂给 Qwen4-35B-A3B，并提问：**“第 18,420 Token 处 `KernelWorkspaceArena::AcquireWorkspace` 在什么条件下会释放旧显存？会导致什么 Bug？”**
1. **Prefill 阶段**：
   - `Layer 0, 1(+PLE), 2`（GDN）流式扫描 100K 代码，把整个仓库的模块命名空间、类继承关系压缩进固定 `128×128` 矩阵状态，并借 Layer 1 的 20B PLE 快速识别 `AcquireWorkspace`、`cuMemFree` 等代码短语；
   - `Layer 3`（QSA）把 100K 代码的完整 KV 存入缓存，同时每 4 个 Token 压成 1 个索引块（共 25,000 个压缩块）。
2. **Decode 回答阶段**：
   - 问题经 `Layer 0..2`（GDN）初步理解提问意图；
   - 到达 **`Layer 3`（QSA）**：4Q/1K 索引器用提问向量扫描 25,000 个压缩块，立刻发现第 `4605` 号块（对应第 18,420 Token 的 `cuMemFree` 函数体）`ReLU` 点积得分飙升！Stage-1 选出 Sink 4 块 + 含 `4605` 号块在内的 252 个高分历史块 + 最近 256 块；Stage-2 精准读取函数源码原文，通过 4 路 HyperConnection 注入残差流；
   - 随后 `Layer 4..6`（GDN）与 `Layer 7`（QSA）交替精炼推理，在 10 轮“3 GDN + 1 QSA”循环接力后，模型既掌握了整库架构脉络，又一字不差地指出了 `required_bytes > capacity_bytes` 时调用 `cuMemFree` 引发 CUDA Graph 悬空指针的根本原因！

#### 工程级细节：混合架构如何做无损投机回滚与多轮 Prefix Cache？

与纯 Transformer 只需回退 `kv_len` 指针不同，Qwen4 的 30 层 GDN 状态、Layer 1 PLE 历史与 10 层 QSA `pending_keys` 都是**原地覆写（in-place）**的。为此 Omni-Runtime 在 [models/qwen4/runtime.cc](../Omni-Runtime/models/qwen4/runtime.cc) 中把全部 **73 块异构状态**（30×2 GDN + 1 PLE + 10×2 QSA）统一打包进一块 **256B 对齐的连续设备显存池 `recurrent_state_arena`**（及等大备份池 `backup_recurrent_state_arena`）：
- **DFlash2 投机验证部分接受回滚**：验证前 1 次大块 D2D 拷贝备份整块 `arena`；若 8 个草稿接受了 `a < 8` 个，则 1 次 D2D 恢复备份并执行常驻 `replay_plans[a]` 零权重重放前 `a` 步状态，保证数学严格无损；
- **多轮对话 Prefix Cache**：自动在 6 槽 `PrefixCheckpoint` 池中快照 `arena` + `ple_history` + `DFlash2` 滑窗状态，跨轮追问秒级复用！

---

## 五、在 Omni-Runtime 中实战部署与验证 Qwen4-35B-A3B

在 Omni-Runtime 工程中，`Qwen4-35B-A3B-NVFP4` 与 `Qwen4-35B-A3B-FP8` 均已完成全链路部署、CUDA Graph 优化与 Web 端对话/评估闭环。常用命令速查如下：

```bash
cd /home/wangyh/workspace/Omni-Runtime

# 1. 全量编译引擎与测试目标（-c opt）
./script/build.sh

# 2. 运行 NVFP4 与 FP8 端到端质量、多模态与 DFlash2 投机回归测试
./script/run_test.sh --target //example:qwen4_35B_A3B_nvfp4_inference_test --test-output all
./script/run_test.sh --target //example:qwen4_35B_A3B_fp8_inference_test --test-output all

# 3. 启动 Web Workbench 对话工作台 + 实时监控 + 5 维模型评估（默认 http://127.0.0.1:8080/）
./script/run_chat.sh --model qwen4-35b-A3B-nvfp4 --port 8080
# 或启动 FP8 版本（网页端顶部下拉框也支持随时热切换两个版本）：
./script/run_chat.sh --model qwen4-35b-A3B-fp8 --port 8080

# 4. 离线 C++ WikiText-2 PPL 与 NVFP4 vs FP8 逐位置 KLD 量化保真度对比
./script/run_eval.sh ppl \
  --models qwen4-35b-A3B-fp8 qwen4-35b-A3B-nvfp4 \
  --ref-model qwen4-35b-A3B-fp8 \
  --context-size 512 --stride 256 --max-windows 16
```

### 参考资料与源码索引

1. **官方模型与部署文档**：
   - `Qwen/Qwen4-35B-A3B` & `Qwen/Qwen4-35B-A3B-FP8` Model Card；`RadixArk/Qwen4-35B-A3B-NVFP4` ModelOpt 混合精度量化卡
   - SGLang Official Cookbook: [Qwen4-35B-A3B Deployment Guide](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B)
2. **核心学术论文**：
   - **Fine-Grained MoE + Shared Expert**：*DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models* ([arXiv:2401.06066](https://arxiv.org/abs/2401.06066))
   - **Gated DeltaNet**：*Gated Delta Networks: Improving Mamba2 with Delta Rule* ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464))
   - **Hyper-Connections**：*Hyper-Connections* ([arXiv:2409.19606](https://arxiv.org/abs/2409.19606))
3. **Omni-Runtime 工程对应源码**：
   - 模型配置与转换：[qwen4-35b-A3B-nvfp4.conf](../Omni-Runtime/inference/conf/qwen4-35b-A3B-nvfp4.conf)、[qwen4-35b-A3B-fp8.conf](../Omni-Runtime/inference/conf/qwen4-35b-A3B-fp8.conf)、[convert_qwen4_nvfp4_to_gguf.py](../tools/convert_qwen4_nvfp4_to_gguf.py)、[convert_qwen4_fp8_to_gguf.py](../tools/convert_qwen4_fp8_to_gguf.py)
   - YAML 算子图与执行器：[qwen4-35b-A3B-nvfp4.yaml](../Omni-Runtime/models/qwen4/graphs/qwen4-35b-A3B-nvfp4/qwen4-35b-A3B-nvfp4.yaml)、[qwen4-35b-A3B-fp8.yaml](../Omni-Runtime/models/qwen4/graphs/qwen4-35b-A3B-fp8/qwen4-35b-A3B-fp8.yaml)、[models/qwen4/executor.cc](../Omni-Runtime/models/qwen4/executor.cc)、[models/qwen4/dflash2_drafter.cc](../Omni-Runtime/models/qwen4/dflash2_drafter.cc)
   - 核心 CUDA 算子内核：[delta_net_kernel.cuh](../Omni-Runtime/kernels/ops/ssm/delta_net_kernel/delta_net_kernel.cuh)、[qsa_kernel.cuh](../Omni-Runtime/kernels/ops/attention/qsa_kernel/qsa_kernel.cuh)、[moe_kernel.cuh](../Omni-Runtime/kernels/ops/moe/moe_kernel/moe_kernel.cuh)、[moe_fp8_kernel.cuh](../Omni-Runtime/kernels/ops/moe/moe_fp8_kernel/moe_fp8_kernel.cuh)、[hyper_connection_kernel.cuh](../Omni-Runtime/kernels/ops/norm/hyper_connection_kernel/hyper_connection_kernel.cuh)、[ple_kernel.cuh](../Omni-Runtime/kernels/ops/ssm/ple_kernel/ple_kernel.cuh)

