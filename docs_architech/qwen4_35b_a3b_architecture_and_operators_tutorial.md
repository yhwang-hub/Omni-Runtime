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
- [二、深入理解 MoE 混合专家与 Qwen4-35B-A3B 全景架构](#二深入理解-moe-混合专家与-qwen4-35b-a3b-全景架构)
  - [2.1 什么是 MoE 模型？从生活类比到开源架构演进](#21-什么是-moe-模型从生活类比到开源架构演进)
  - [2.2 Qwen4-35B-A3B 端到端全景架构图与五大核心创新](#22-qwen4-35b-a3b-端到端全景架构图与五大核心创新)
  - [2.3 结合实例全流程拆解 Qwen4 MoE 如何工作（覆盖全部场景）](#23-结合实例全流程拆解-qwen4-moe-如何工作覆盖全部场景)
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

## 二、深入理解 MoE 混合专家与 Qwen4-35B-A3B 全景架构

### 2.1 什么是 MoE 模型？从生活类比到开源架构演进

#### 一个通俗的生活类比：从“全能天才”到“三甲医院多学科会诊”
- **传统稠密模型（Dense Transformer）** 就像请来一位**全能博士**：不管是写 Python 代码、解高等数学、翻译古诗词还是看 CT 影像，每写一个字，他都要把大脑里学过的所有知识（全部 35B 参数）全部过一遍。参数越大越聪明，但出字越慢、电费和显卡成本越高。
- **混合专家模型（Mixture-of-Experts, MoE）** 就像一座**现代化大型三甲医院**：
  - 医院里常驻 **256 位专科教授（Routed Experts）**（神经科、心内科、骨科、代码科、数论科……）以及 **1 位经验丰富的全科住院总（Shared Expert）**；
  - 门口有一位反应极快的**智能分诊台（Router / Gating Network）**；
  - 每当一个新词（Token）进来，分诊台只需要花极微小的算力看一眼，立刻打分挑出最对口的 **8 位专科教授**联合会诊，同时全科住院总全程参与兜底，其余 **248 位无关教授安心休息（不加载权重、不做任何计算）**；
  - 最后按照分诊台给这 8 位教授的权重加权汇总意见，加上全科住院总的意见，输出最终判断！

这样一来，**“模型总参数量（知识天花板）”与“单次推理计算量（速度与成本）”彻底解耦**！

#### 开源 MoE 的三代架构演进（结合核心论文）

回顾开源大模型社区的 MoE 演进，主要经历了三个关键阶段：
1. **第一代：稀疏门控 MoE 奠基**（Shazeer et al., 2017；GShard, 2020；Switch Transformer, 2021）：首次在 Transformer 中用多个并行 FFN 替换标准 FFN，每次选 Top-1 或 Top-2 专家，并提出负载均衡辅助损失（Auxiliary Loss）解决路由塌缩。
2. **第二代：粗粒度 MoE 商业化落地**（Mixtral 8×7B, 2023）：每层 8 个大 FFN 专家、每次选 Top-2。虽然大幅提速，但正如 **DeepSeekMoE（arXiv:2401.06066）** 论文深入剖析的，粗粒度 MoE 面临两大顽疾：
   - **知识混杂（Knowledge Hybridity）**：只有 8 个大专家，每个专家被迫同时塞进多种风马牛不相及的知识，且任意选 2 个的组合总数只有 $\binom{8}{2} = 28$ 种，缺乏精细分工；
   - **知识冗余（Knowledge Redundancy）**：标点、语法、连接词等通用常识每个 Token 都需要，导致 8 个专家各自重复背诵了一遍通用知识，浪费宝贵参数。
3. **第三代：细粒度专家分割 + 共享专家隔离**（DeepSeekMoE → DeepSeek-V3 → Qwen2/3-MoE → **Qwen4-35B-A3B**）：
   - **细粒度分割（Fine-Grained Expert Segmentation）**：保持总参数和总计算量不变，把每个大专家切成更小的微专家（Qwen4 单专家中间维仅 `512`，每层共 **256 个**），每次激活 **Top-8**。组合灵活度发生指数级爆炸：
     $$\binom{256}{8} = \frac{256!}{8!\,248!} \approx \mathbf{4.10 \times 10^{14}} \text{ 种专家协作组合！}$$
   - **门控共享专家隔离（Gated Shared Expert Isolation）**：单独划出 1 个恒激活的 `Shared Expert` 专门吸收高频通用语言规律，让 256 个路由专家卸下包袱、专注高度垂直的专业知识；Qwen4 进一步给共享专家加了输入依赖的 Sigmoid 标量门控 $\sigma(W_s x)$，让模型能根据当前 Token 是“虚词”还是“专业术语”动态调节共享专家的话语权！

![从稠密模型到 Qwen4 细粒度 MoE 架构演进图](./images/moe_evolution_and_concept.svg)
*图 2-1：传统稠密 FFN、传统粗粒度 MoE 与 Qwen4-35B-A3B 细粒度 + 门控共享专家 MoE 的结构与红利对比。*

---

### 2.2 Qwen4-35B-A3B 端到端全景架构图与五大核心创新

理解了 MoE 之后，我们把视角拉远，俯瞰 **Qwen4-35B-A3B** 的完整端到端架构。它绝不仅仅是一个“把 FFN 换成 MoE”的常规 Transformer，而是**五大架构创新深度耦合的结晶**：

![Qwen4-35B-A3B 端到端全景架构图](./images/qwen4_35b_a3b_full_architecture.svg)
*图 2-2：Qwen4-35B-A3B 端到端全景架构图（严格对齐 `config.json` 与 Omni-Runtime `qwen4-35b-A3B-nvfp4.yaml` / `qwen4-35b-A3B-fp8.yaml` 真实算子链路）。*

请沿着图 2-2 中从左到右的数据流，记住这 **5 个关键设计**：

1. **多模态统一前端（27L ViT + 2×2 PatchMerger）**：图像和视频被切为 `16×16×2` 时空块，经过 27 层 1152 维 Vision Transformer 提取高级视觉特征，再通过 `2×2` 空间归并压缩成 `2048` 维视觉 Token，直接注入文本序列的 `<|image_pad|>` 占位位置，与文本 Token 共用同一套 40 层主干。
2. **4-Way HyperConnection（4 路门控残差高速公路）**：传统 Transformer 只有 1 条维度为 $D=2048$ 的残差主干 `x = x + Block(Norm(x))`，深层容易出现梯度消失与表示坍塌（见 Hyper-Connections 论文 arXiv:2409.19606）。Qwen4 在进入第 0 层前通过 `HyperConnectionExpand` 把隐状态拓宽为 **4 条独立残差通道 `[T, 4, 2048]`（共 8192 维）**：
   - 每个子层（Attention 或 MoE）开始前，先用低秩门控 `Mix` 将 4 条通道按当前 Token 动态加权聚合成 1 路 `[T, 2048]` 输入子层；
   - 子层算完输出 `[T, 2048]` 后，再用 `Combine` 学习 4 个标量系数 $\gamma_c \in (0, 2)$ 分别注回 4 条残差通道；
   - 直到 40 层全部结束，再由 `Final HyperConnection Mixer` 收拢回 `[1, 2048]` 送入 `lm_head`！
3. **仅在 Layer 1 挂载的 20.5B FP8 PLE N-gram 查表记忆库**：在进入第 2 层（`layer == 1`）前，用当前 Token 及其前 1~2 个历史 Token 组成 **Bigram 和 Trigram 窗口**，经 16 组素数乘法 XOR 哈希直接去 19.07 GiB FP8 大表中查出 16×128 = 2048 维词组知识向量，通过带符号平方根点积门控 `PleGateValue` 和 `dilation=3` 扩张因果卷积融合进 4 路残差流。它在几乎不增加计算量的前提下，相当于给 3B 激活模型外挂了一本“超级词组百科全书”。
4. **3:1 混合注意力主干（`10 × (3 × GDN + 1 × QSA)`）**：每 4 层为 1 个周期，前 3 层用 **Gated DeltaNet** 以 $O(1)$ 恒定内存做全局压缩记忆，第 4 层用 **Qwen Sparse Attention** 从海量历史中精准检索 2048 个最关键 Token 做精确注意（第四章将彻底剖析）。
5. **256 专家 Top-8 细粒度 MoE + DFlash2/MTP 无损投机加速**：全部 40 层均采用 MoE FFN，并支持通过内置 1 层 MTP 或外挂 5 层 **DFlash2** 块扩散草稿器（采集 Layer `19, 23, 27, 31, 35` 五层特征，单次并行起草 7 个 Token），在保持数学等价的前提下再获 **2~3×** 解码提速！

---

### 2.3 结合实例全流程拆解 Qwen4 MoE 如何工作（覆盖全部场景）

下面我们通过**一个贯穿始终的具体实例**，把 Qwen4-35B-A3B 的 MoE 从数学计算到硬件工程的**所有运行情况**一次讲透。

![Qwen4 MoE 动态路由与三大工况工作流程图](./images/qwen4_moe_working_example.svg)
*图 2-3：以真实句子 `"请用 CUDA 编写 矩阵乘法 的 高效 核函数"` 为例，拆解 Qwen4 单层 MoE 的路由分发、共享专家门控及 Decode / Verify / Prefill 三种工程运行工况。*

#### 情况 1：单层 MoE 完整前向数值推演（Token 级动态分工）

假设模型正在处理句子 **`"请用 CUDA 编写 矩阵乘法 的 高效 核函数"`**，经过某层的 `MLP HyperConnection Mix` 后，每个 Token 得到了维度为 `2048` 的输入向量 $x_t \in \mathbb{R}^{2048}$。我们追踪其中 3 个性质迥异的 Token：
- **Token A (`"CUDA"`)**：强底层系统 / GPU 编程语义；
- **Token B (`"矩阵"`)**：强线性代数 / 数值算法语义；
- **Token C (`"的"`)**：高频中文语法连接虚词。

**Step 1：路由器打分与 Softmax 归一化**  
Router 本质上就是一个极轻量的无偏置线性层 $W_{\text{router}} \in \mathbb{R}^{256 \times 2048}$（仅 0.52M 参数）：
$$\ell_t = x_t W_{\text{router}}^\top \in \mathbb{R}^{256}, \qquad p_{t,i} = \frac{\exp(\ell_{t,i} - \max_j \ell_{t,j})}{\sum_{j=0}^{255} \exp(\ell_{t,j} - \max_m \ell_{t,m})}$$
同时并行计算共享专家门控标量（`ffn_gate_inp_shexp`：$W_s \in \mathbb{R}^{1 \times 2048}$）：
$$g_t^{\text{shared}} = \sigma(x_t W_s^\top) \in (0, 1)$$

**Step 2：Top-8 专家挑选与概率重归一化（`is_renormalize = true`）**  
从 256 个概率中选出最大的 8 个索引 $\mathcal{T}_t = \text{TopK}(p_t, 8)$，并让这 8 个权重之和重新等于 `1.0`：
$$w_{t,k} = \frac{p_{t, e_{t,k}}}{\sum_{m=1}^{8} p_{t, e_{t,m}}}, \qquad k = 1, \dots, 8$$
*具体数值示例*：
- **Token A (`"CUDA"`)** 选出 8 位专家：`[E17, E42, E88, E103, ...]`，原始 8 项概率之和为 `0.61`，重归一化后权重变为 `[0.24, 0.19, 0.14, 0.11, ...]`（总和精确为 `1.00`）；共享门控 $g_A^{\text{shared}} = 0.31$（主要依赖专科路由专家）；
- **Token B (`"矩阵"`)** 选出 `[E42, E91, E204, E12, ...]`；注意 **`E42`（数值/算法专长）同时被 Token A 和 Token B 命中**！
- **Token C (`"的"`)** 选出 8 个通用语境路由专家，但它的共享门控 $g_C^{\text{shared}} = \mathbf{0.89}$，说明模型自动把大部分语法处理交给了常驻 BF16 `Shared Expert`！

**Step 3：稀疏路由专家计算（SwiGLU）+ 门控共享专家融合**  
对每个被选中的路由专家 $e \in \mathcal{T}_t$（每个专家拥有独立的 $W_{\text{gate}}^{(e)}, W_{\text{up}}^{(e)} \in \mathbb{R}^{512 \times 2048}$ 和 $W_{\text{down}}^{(e)} \in \mathbb{R}^{2048 \times 512}$）：
$$\text{Expert}_e(x_t) = W_{\text{down}}^{(e)} \Big(\text{SiLU}(W_{\text{gate}}^{(e)} x_t) \odot (W_{\text{up}}^{(e)} x_t)\Big)$$
最终单层 MoE 输出为：
$$y_t = \underbrace{\sum_{k=1}^{8} w_{t,k} \cdot \text{Expert}_{e_{t,k}}(x_t)}_{\text{8 个专科路由专家加权会诊}} + \underbrace{\sigma(x_t W_s^\top) \cdot \text{SharedExpert}(x_t)}_{\text{1 个门控全科共享专家兜底}}$$
其余 **248 个未被选中的专家完全不参与读取和运算**。

#### 情况 2：训练期如何避免“专家坍塌”（负载均衡原理）
如果训练初期不做约束，Router 很容易陷入“马太效应”：少数几个专家因为初始随机权重稍好，被越选越多、越训越强，最终 95% 的 Token 都挤进 10 个专家，剩下 246 个专家彻底废掉（即 **Routing Collapse / 专家坍塌**）。  
Qwen4 在 `config.json` 中配置了 **`router_aux_loss_coef = 0.001`**，其经典辅助负载均衡损失为：
$$\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i \cdot P_i$$
其中 $N=256$，$f_i$ 是当前 Batch 内被分配到专家 $i$ 的 Token 实际比例，$P_i$ 是 Router 给专家 $i$ 的平均预测概率。当所有专家被均匀使用时（$f_i = P_i = 1/N$），该乘积和取得最小值 $1$；一旦某个专家过度拥堵，惩罚项就会把梯度推向其他专家，从而逼迫 256 个专家各自形成清晰的专业分工。

#### 情况 3：推理部署中的三种真实硬件工况（为什么 MoE 在 Prefill 和 Decode 表现完全不同？）

在实际部署（如 Omni-Runtime 的 CUDA 引擎）中，**Token 批量大小 $M$ 的不同会彻底改变 MoE 的性能瓶颈与算子实现**：

| 运行工况 | 单次输入 Token 数 $M$ | `(token, top_k)` 对总数 | 单层期望命中唯一专家数 | 专家权重复用率 | 瓶颈特征 & Omni-Runtime 专属优化 |
| --- | :---: | ---: | :---: | :---: | --- |
| **A. 单步自回归 Decode** | `M = 1` | `8` | 固定 `8` 个 | **1.0×**（无复用） | **极端显存带宽受限**：单层读取 NVFP4 仅 `8 × 1.77 MiB = 14.2 MiB`（40 层共 0.57 GB）。走 `MoeNvfp4GateUpSwiGLUImpl` + `MoeNvfp4DownAccumImpl`（SM120 128-bit 流式加载 + Warp 双缓冲预取，零 `atomicAdd`）。 |
| **B. DFlash2 投机验证** | `M = 2..8` | `16..64` | `M=8` 时约 `42..56` 个 | **1.15~1.5×** | **轻度去重复用**：先用 64 线程 `MoeBuildGroupMetaImpl`（仅耗时 ~2 µs）经 `__ballot_sync` 构建 L2 常驻分组表，把命中同一专家的草稿 Token 合并成组一次读权重！*工程细节*：当 64 对恰好落入 64 个互异专家时，必须显式由 `tid==0` 写入 `group_offsets[64]=64` 哨兵防止越界。 |
| **C. 长文 Prefill 分块** | `M = 512` | `4,096` | 几乎全部 `256` 个 | **最高 16.0×** | **计算与带宽双赢**：512 个 Token 共触发 4,096 次专家调用，均摊到 256 个专家，**每个专家平均连续服务 16 个 Token**！Omni-Runtime 先按专家 ID 重排 Token，再由 `MoeNvfp4PrefillGateUpImpl` / `MoeNvfp4PrefillDownImpl` 将每个专家权重**只读 1 遍**解包到寄存器，连续与该专家的 16 个 Token 做点积，**专家显存访存量暴降 16 倍**！ |

> **给初学者的关键洞见**：这就是为什么在 Qwen4-35B-A3B 这类 256 专家 MoE 上，当投机解码接受率极低时（例如知识问答随机猜不中），盲目开大验证窗口 `M=8` 反而可能出现“负加速”——因为 `M=8` 需要读 ~50 个专家的权重（是 `M=1` 读 8 个专家的 6 倍多），如果接受的词太少就亏本了！因此 Omni-Runtime 在 `AutoregressiveRunner` 中引入了基于 EMA 接受率的**自适应动态草稿长度（2/3/4/5/7 + 短冷却探针）**。

#### 情况 4：NVFP4 vs FP8 路由专家量化解码实例对比

同样是计算第 `e` 号专家中某一行 `2048` 维权重与激活向量 $x$ 的点积，两个版本的存储与反量化方式截然不同：
- **NVFP4 版本（`Qwen4-35B-A3B-NVFP4`）**：
  - `2048` 个元素被切成 `32` 个 64-元素块，每块仅占 **36 字节**：前 4 字节是 4 个 **FP8 E4M3 局部缩放因子**（每 16 元素共用 1 个），后 32 字节是 64 个 **4-bit E2M1 浮点码**（离散取值集合为 $\pm\{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0\}$）；整行仅 **1,152 字节**（相比 BF16 4,096 字节压缩 **3.56×**）；
  - 还原公式：$w_j = \text{E2M1}(q_j) \times \text{E4M3}(\text{scale}_{\lfloor j/16 \rfloor}) \times \text{weight\_scale\_2}^{(e)}$。
- **FP8 版本（`Qwen4-35B-A3B-FP8`）**：
  - `2048` 个元素以原生态 **1 字节 FP8 E4M3FN** 存放（整行 **2,048 字节**，比 BF16 压缩 **2.0×**），并且每 `128 × 128` 矩阵子块共享 1 个 FP32 缩放因子 `weight_scale_inv[e, row // 128, col // 128]`；
  - 还原公式：$w_{r,c} = \text{E4M3FN}(q_{r,c}) \times \text{scale\_inv}^{(e)}_{\lfloor r/128 \rfloor, \lfloor c/128 \rfloor}$。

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

