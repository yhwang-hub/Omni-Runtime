# Qwen4-35B-A3B-NVFP4 模型适配与极致优化技术文档

本文档全面记录 **RadixArk/Qwen4-35B-A3B-NVFP4** 在 Omni-Runtime 推理框架（NVIDIA DGX Spark / GB10, SM121, 128 GiB 统一内存）上的端到端适配与无投机解码性能优化工作，涵盖：

1. 全模型（Global + 27 层 Vision + 40 层 Language + MTP）逐层权重数据类型与显存/带宽分布分析；
2. 完整前向算子链路拆解（Vision / Embedding / PLE / HyperConnection / GDN / QSA / MoE / Sampling）；
3. 结合源码的核心算子数学运算逻辑与 CUDA Kernel 设计实现；
4. Omni-Runtime 工程全链路适配清单（工具链、算子层、后端图编译、模型层、配置与 App）；
5. 结合源码与 Nsight Systems（`nsys`）实测剖析，详述无投机解码下如何将 decode 吞吐从初版 **19.3–28.0 tok/s** 优化至逼近 GB10 有效带宽理论上限的 **42.14–43.56 tok/s**。

---

## 一、Qwen4-35B-A3B-NVFP4 权重数据类型逐层分析

`RadixArk/Qwen4-35B-A3B-NVFP4` 由 NVIDIA ModelOpt `0.48.0` 以 `MIXED_PRECISION` 模式导出，共包含 **11 个 safetensors 分片、124,267 个张量、约 44.3 GiB** 原始权重。其核心精度策略为：

- **Routed MoE Experts（40 层 × 256 专家 × 3 投影）**：**NVFP4**（`U8` 打包 E2M1 权重 + `F8_E4M3` 每 16 元素局部 scale + `F32` 张量级 `weight_scale_2`），在 Omni-Runtime GGUF 中无损重打包为 `GGUFTensorType::NVFP4`（type `40`，每 64 元素 36 字节 = 4B E4M3 scales + 32B packed E2M1）。
- **PLE N-gram Embedding 表（仅 Layer 1）**：**FP8 E4M3FN**（128 个分片合并为 `[160,003,584, 128]`，共 **19.07 GiB**，配 1 个 `F32` 全局 `weight_scale`），在 GGUF 中无损保存为扩展类型 `GGUFTensorType::FP8_E4M3`（type `43`）。
- **其余全部稠密投影、Attention、GDN、HyperConnection、Shared Expert、Vision ViT、`embed_tokens`、`lm_head`**：原始 checkpoint 均为 **BF16**；归一化权重（Gemma +1.0 预折叠，除 `linear_attn.norm` 外）、`conv1d`、`A_log`、`dt_bias` 导出为 **F32**；PLE 哈希参数为 **I64**。
- **运行时 `lm_head` 优化**：[model.cc](../Omni-Runtime/models/qwen4/model.cc) 在加载阶段多线程将 970 MiB BF16 `output.weight` 在线打包为 540 MiB `Q8_0`（不修改磁盘 GGUF），单 token 解码少读 477 MiB。

### 1.1 全局与输出层权重

| 模块 | HuggingFace 张量名 | HF Dtype | 形状 | 原始大小 | GGUF 张量名 | GGUF / 运行时 Dtype |
|---|---|---|---|---:|---|---|
| Embedding | `model.language_model.embed_tokens.weight` | BF16 | `[248320, 2048]` | 970.00 MiB | `token_embd.weight` | BF16 |
| Final HC Norm | `model.language_model.hyper_connection_mixer.hc_norm.weight` | BF16 | `[8192]` | 0.02 MiB | `output_hc.norm.weight` | F32 (+1.0) |
| Final HC Down | `model.language_model.hyper_connection_mixer.input_mix_weight_down.weight` | BF16 | `[256, 8192]` | 4.00 MiB | `output_hc.down.weight` | BF16 |
| Final HC Up | `model.language_model.hyper_connection_mixer.input_mix_weight_up.weight` | BF16 | `[8192, 256]` | 4.00 MiB | `output_hc.up.weight` | BF16 |
| LM Head | `lm_head.weight` | BF16 | `[248320, 2048]` | 970.00 MiB | `output.weight` | GGUF BF16 → 运行时 Q8_0 (540 MiB) |

### 1.2 视觉编码器权重（Vision ViT：Block 0 ~ Block 26，共 27 层 + Patch/Merger）

视觉编码器全部 27 层结构完全一致，原始均为 BF16，导出至 `mmproj-Qwen4-35B-A3B-F32.gguf`（F32）并在 [model.cc](../Omni-Runtime/models/qwen4/model.cc) 加载时统一转为 BF16 与 `compute_dtype` 对齐：

| 层范围 | HuggingFace 张量名 | HF Dtype | 形状 | 单层/项大小 | GGUF 映射名 |
|---|---|---|---|---:|---|
| 输入 | `model.visual.patch_embed.proj.weight` | BF16 | `[1152, 3, 2, 16, 16]` | 3.38 MiB | `v.patch_embd.weight` & `.1` |
| 输入 | `model.visual.patch_embed.proj.bias` | BF16 | `[1152]` | 0.002 MiB | `v.patch_embd.bias` |
| 输入 | `model.visual.pos_embed.weight` | BF16 | `[2304, 1152]` | 5.06 MiB | `v.position_embd.weight` |
| **Blocks 0..26** | `blocks.{0..26}.norm1.{weight,bias}` | BF16 | `[1152]` | 0.004 MiB | `v.blk.{0..26}.ln1.{weight,bias}` |
| **Blocks 0..26** | `blocks.{0..26}.attn.qkv.{weight,bias}` | BF16 | `[3456, 1152]` / `[3456]` | 7.60 MiB | `v.blk.{0..26}.attn_qkv.{weight,bias}` |
| **Blocks 0..26** | `blocks.{0..26}.attn.proj.{weight,bias}` | BF16 | `[1152, 1152]` / `[1152]` | 2.53 MiB | `v.blk.{0..26}.attn_out.{weight,bias}` |
| **Blocks 0..26** | `blocks.{0..26}.norm2.{weight,bias}` | BF16 | `[1152]` | 0.004 MiB | `v.blk.{0..26}.ln2.{weight,bias}` |
| **Blocks 0..26** | `blocks.{0..26}.mlp.linear_fc1.{weight,bias}` | BF16 | `[4304, 1152]` / `[4304]` | 9.47 MiB | `v.blk.{0..26}.ffn_up.{weight,bias}` |
| **Blocks 0..26** | `blocks.{0..26}.mlp.linear_fc2.{weight,bias}` | BF16 | `[1152, 4304]` / `[1152]` | 9.46 MiB | `v.blk.{0..26}.ffn_down.{weight,bias}` |
| Merger | `model.visual.merger.norm.{weight,bias}` | BF16 | `[1152]` | 0.004 MiB | `v.post_ln.{weight,bias}` |
| Merger | `model.visual.merger.linear_fc1.{weight,bias}` | BF16 | `[4608, 4608]` / `[4608]` | 40.51 MiB | `mm.0.{weight,bias}` |
| Merger | `model.visual.merger.linear_fc2.{weight,bias}` | BF16 | `[2048, 4608]` / `[2048]` | 18.00 MiB | `mm.2.{weight,bias}` |

### 1.3 语言模型单层内部张量结构（3 种层模板）

40 层语言模型按 `full_attention_interval = 4` 交替排布：**30 层 GDN 线性注意力** + **10 层 QSA 稀疏全注意力**，且 **Layer 1** 额外挂载 **PLE（Per-Layer Embedding）**。

#### A. 所有 40 层共有的 HyperConnection 与 MoE 子模块

| 子模块 | HuggingFace 张量名 | HF Dtype | 形状 | GGUF 张量名 | GGUF Dtype |
|---|---|---|---|---|---|
| Attn HC | `attn_hyper_connection.hc_norm.weight` | BF16 | `[8192]` | `blk.{L}.attn_hc.norm.weight` | F32 (+1.0) |
| Attn HC | `attn_hyper_connection.input_mix_weight_down.weight` | BF16 | `[256, 8192]` | `blk.{L}.attn_hc.down.weight` | BF16 |
| Attn HC | `attn_hyper_connection.input_mix_weight_up.weight` | BF16 | `[8192, 256]` | `blk.{L}.attn_hc.up.weight` | BF16 |
| Attn HC | `attn_hyper_connection.block_inject_weight.weight` | BF16 | `[4, 8192]` | `blk.{L}.attn_hc.inject.weight` | BF16 |
| MLP HC | `mlp_hyper_connection.{hc_norm,down,up,inject}` | BF16 | 同 Attn HC | `blk.{L}.mlp_hc.{norm,down,up,inject}` | F32 / BF16 |
| MoE Router | `mlp.gate.weight` | BF16 | `[256, 2048]` | `blk.{L}.ffn_gate_inp.weight` | BF16 |
| Shared Expert | `mlp.shared_expert.{gate,up,down}_proj.weight` | BF16 | `[512,2048]` / `[2048,512]` | `blk.{L}.ffn_{gate,up,down}_shexp.weight` | BF16 |
| Shared Gate | `mlp.shared_expert_gate.weight` | BF16 | `[1, 2048]` | `blk.{L}.ffn_gate_inp_shexp.weight` | BF16 |
| Routed Gate (×256) | `mlp.experts.{0..255}.gate_proj.{weight,weight_scale,weight_scale_2}` | U8 / F8_E4M3 / F32 | `[512,1024]` / `[512,128]` / `[]` | `blk.{L}.ffn_gate_exps.{weight,scale}` | NVFP4 `[256,512,2048]` / F32 `[256]` |
| Routed Up (×256) | `mlp.experts.{0..255}.up_proj.{weight,weight_scale,weight_scale_2}` | U8 / F8_E4M3 / F32 | `[512,1024]` / `[512,128]` / `[]` | `blk.{L}.ffn_up_exps.{weight,scale}` | NVFP4 `[256,512,2048]` / F32 `[256]` |
| Routed Down (×256) | `mlp.experts.{0..255}.down_proj.{weight,weight_scale,weight_scale_2}` | U8 / F8_E4M3 / F32 | `[2048,256]` / `[2048,32]` / `[]` | `blk.{L}.ffn_down_exps.{weight,scale}` | NVFP4 `[256,2048,512]` / F32 `[256]` |

#### B. GDN 线性注意力子模块（30 层）

| HuggingFace 张量名 | HF Dtype | 形状 | GGUF 张量名 | GGUF Dtype | 说明 |
|---|---|---|---|---|---|
| `linear_attn.in_proj_qkv.weight` | BF16 | `[8192, 2048]` | `blk.{L}.attn_qkv.weight` | BF16 | V-head tiled 重排 |
| `linear_attn.in_proj_z.weight` | BF16 | `[4096, 2048]` | `blk.{L}.attn_gate.weight` | BF16 | Sigmoid 门控 |
| `linear_attn.in_proj_a.weight` | BF16 | `[32, 2048]` | `blk.{L}.ssm_alpha.weight` | BF16 | V-head 重排 |
| `linear_attn.in_proj_b.weight` | BF16 | `[32, 2048]` | `blk.{L}.ssm_beta.weight` | BF16 | V-head 重排 |
| `linear_attn.conv1d.weight` | BF16 | `[8192, 1, 4]` | `blk.{L}.ssm_conv1d.weight` | F32 `[8192, 4]` | V-head 重排 |
| `linear_attn.A_log` / `dt_bias` | BF16 | `[32]` | `blk.{L}.ssm_a_log` / `ssm_dt.bias` | F32 `[32]` | 衰减率与偏置 |
| `linear_attn.norm.weight` | BF16 | `[128]` | `blk.{L}.ssm_norm.weight` | F32 `[128]` | **标准 RMSNorm（不加 1.0）** |
| `linear_attn.out_proj.weight` | BF16 | `[2048, 4096]` | `blk.{L}.ssm_out.weight` | BF16 | 输入轴 V-head 重排 |

#### C. QSA 稀疏全注意力子模块（10 层）

| HuggingFace 张量名 | HF Dtype | 形状 | GGUF 张量名 | GGUF Dtype |
|---|---|---|---|---|
| `self_attn.q_proj.weight` | BF16 | `[8192, 2048]` | `blk.{L}.attn_q.weight` | BF16 (Q + Gate) |
| `self_attn.{k,v}_proj.weight` | BF16 | `[512, 2048]` | `blk.{L}.attn_{k,v}.weight` | BF16 |
| `self_attn.o_proj.weight` | BF16 | `[2048, 4096]` | `blk.{L}.attn_output.weight` | BF16 |
| `self_attn.{q,k}_norm.weight` | BF16 | `[256]` | `blk.{L}.attn_{q,k}_norm.weight` | F32 (+1.0) |
| `self_attn.indexer.index_qk_proj.weight` | BF16 | `[640, 2048]` | `blk.{L}.qsa_qk.weight` | BF16 (4Q+1K × 128) |
| `self_attn.indexer.{q,k}_layernorm.weight` | BF16 | `[128]` | `blk.{L}.qsa_{q,k}_norm.weight` | F32 (+1.0) |

#### D. PLE N-gram 子模块（仅 Layer 1）

| HuggingFace 张量名 | HF Dtype | 形状 | GGUF 张量名 | GGUF Dtype |
|---|---|---|---|---|
| `ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` | F8_E4M3 | 128 × `[1250028, 128]` | `blk.1.ple.ngram_embd.weight` | FP8_E4M3 `[160003584, 128]` (19.07 GiB) |
| `ple.ple_embedding.ngram_embedding.weight_scale` | F32 | `[1]` | `blk.1.ple.ngram_embd.scale` | F32 `[1]` |
| `ple.ple_embedding.{layer_multipliers,ngram_heads_offsets,ngram_heads_vocab_sizes}` | I64 | `[3]` / `[16]` / `[16]` | `blk.1.ple.{multipliers,offsets,vocab_sizes}` | I64 |
| `ple.{key_proj,value_proj}.weight` | BF16 | `[8192,2048]` / `[2048,2048]` | `blk.1.ple.{key,value}.weight` | BF16 |
| `ple.{norm_key,norm_query,norm_conv}.weight` | BF16 | `[8192]` | `blk.1.ple.{norm_key,norm_query,norm_conv}.weight` | F32 (+1.0) |
| `ple.conv1d.weight` | BF16 | `[8192, 1, 4]` | `blk.1.ple.conv1d.weight` | F32 `[8192, 4]` |

### 1.4 语言模型 Layer 0 ~ Layer 39 逐层权重总表

下表列出全部 **40 层语言模型** 每一层的注意力类型、是否含 PLE、各数据类型张量数与字节大小（含原始 checkpoint 的 `input_scale` 占位）：

| Layer | 注意力类型 | PLE | BF16 张量 (MB) | NVFP4 `U8` (MB) | NVFP4 `F8_E4M3` (MB) | `F32` Scales | `I64` | 单层总大小 (MB) |
|---:|---|:---:|---:|---:|---:|---:|---:|---:|
| **0** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **1** | `linear_attention` (GDN) | **Yes** | 28 (127.6) | 768 (384.0) | **896 (19579.7)** | 1537 | 3 | **20091.3** |
| **2** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **3** | `full_attention` (QSA) | No | 22 (77.7) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 509.7 |
| **4** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **5** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **6** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **7** | `full_attention` (QSA) | No | 22 (77.7) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 509.7 |
| **8** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **9** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **10** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **11** | `full_attention` (QSA) | No | 22 (77.7) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 509.7 |
| **12** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **13** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **14** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **15** | `full_attention` (QSA) | No | 22 (77.7) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 509.7 |
| **16** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **17** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **18** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **19** | `full_attention` (QSA) | No | 22 (77.7) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 509.7 |
| **20** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **21** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **22** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **23** | `full_attention` (QSA) | No | 22 (77.7) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 509.7 |
| **24** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **25** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **26** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **27** | `full_attention` (QSA) | No | 22 (77.7) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 509.7 |
| **28** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **29** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **30** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **31** | `full_attention` (QSA) | No | 22 (77.7) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 509.7 |
| **32** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **33** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **34** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **35** | `full_attention` (QSA) | No | 22 (77.7) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 509.7 |
| **36** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **37** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **38** | `linear_attention` (GDN) | No | 22 (87.5) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 519.5 |
| **39** | `full_attention` (QSA) | No | 22 (77.7) | 768 (384.0) | 768 (48.0) | 1536 | 0 | 509.7 |

> **注**：原始 checkpoint 还包含 1 层 **MTP（Multi-Token Prediction）** 投机草稿层（31 个 BF16 张量，共 ~1.63 GiB，含 256 专家的 BF16 `gate_up_proj`/`down_proj` 及完整 QSA + HC），本次无投机解码部署导出 GGUF 时跳过 `mtp.*`。

---

## 二、Qwen4-35B-A3B-NVFP4 算子链路分析

完整计算图定义在 [qwen4-35b-A3B-nvfp4.yaml](../Omni-Runtime/models/qwen4/graphs/qwen4-35b-A3B-nvfp4/qwen4-35b-A3B-nvfp4.yaml)，由 `vision`、`embedding`、`language`、`sampling`、`decode` 五个 section 组成。

```text
[Image] ─► ImagePatchPreprocess ─► PairedPatchEmbedding ─► GridPositionEmbedding
        ─► 27 × (LayerNorm ─► Linear(qkv) ─► GridQkvRope ─► Attention ─► Linear(out) ─► Add
                 ─► LayerNorm ─► Linear(fc1) ─► GeluBias ─► Linear(fc2) ─► Add)
        ─► LayerNorm ─► Linear(mm.0) ─► GeluBias ─► Linear(mm.2) ─► image_embedding

[Token IDs] ─► QuantizedEmbedding ─► hidden [T, 2048] (多模态时注入 image_embedding)
            ─► HyperConnectionExpand ─► hc_hidden [T, 4 × 2048 = 8192]

For layer = 0 .. 39:
  ├─ [If layer == 1 (PLE)]:
  │    PleNgramLookup(FP8 20B) ─► Linear(key) & Linear(value)
  │    ─► GroupedRmsNorm(key) & GroupedRmsNorm(query=hc_hidden)
  │    ─► PleGateValue ─► GroupedRmsNorm(conv) ─► DilatedCausalConv1dAdd(dilation=3) ─► hc_hidden +=
  │
  ├─ [Attn HyperConnection Mix]:
  │    GroupedRmsNorm(hc_hidden) ─► Linear(down,8192→256) ─► HyperConnectionSiluScale(1/4)
  │    ─► Linear(up,256→8192) ─► HyperConnectionMixReduce ─► block_input [T, 2048]
  │
  ├─ [If is_recurrent (30 GDN Layers)]:
  │    Linear(qkv,z,alpha,beta) ─► CausalConv1d(k=4) ─► GatedDeltaNet(is_chunked,is_log_decay)
  │    ─► RmsNorm(head=128) ─► SigmoidGate(z) ─► Linear(ssm_out) ─► projected [T, 2048]
  │
  ├─ [If is_full_attention (10 QSA Layers)]:
  │    Linear(q,k,v) ─► SplitGatedQuery ─► RmsNorm(q,k) ─► PartialMultiAxisRope(64/256)
  │    ─► StoreKvCache ─► Linear(qsa_qk) ─► QsaIndexCompress(ratio=4)
  │    ─► QsaSparseAttention(budget=2048) ─► SigmoidGate(attention_gate) ─► Linear(o_proj) ─► projected
  │
  ├─ [Attn HyperConnection Combine]:
  │    Linear(inject,8192→4) ─► HyperConnectionCombine ─► hc_hidden
  │
  ├─ [MLP HyperConnection Mix]: (同 Attn HC Mix) ─► block_input [T, 2048]
  │
  ├─ [MoE + Shared Expert]:
  │    Linear(router,2048→256) & Linear(sh_gate_logit,2048→1)
  │    ─► MoeTopkRouter(top8,renorm) ─► MoeNvfp4Ffn(Gate+Up+SwiGLU → Down+WeightedAccum)
  │    ─► Shared Expert: Linear(gate) & Linear(up) ─► SwiGLU ─► Linear(down)
  │    ─► SharedExpertGateAdd(routed + sigmoid(logit) * shared) ─► projected [T, 2048]
  │
  └─ [MLP HyperConnection Combine]: (同 Attn HC Combine) ─► hc_hidden

[Sampling]:
  last_hc_hidden [1, 8192] ─► Final HC Mix ─► final_hidden [1, 2048]
  ─► QuantizedLinear(output.weight, Q8_0) ─► logits [1, 248320] ─► Argmax ─► sample

[Decode]: AdvanceSequence(positions, cache_position)
```

### 2.1 复用算子 vs 新增算子总览

| 类别 | 算子名称 | 所属目录 | 复用 / 新增 |
|---|---|---|---|
| Vision | `ImagePatchPreprocess`、`PairedPatchEmbedding`、`GridPositionEmbedding`、`LayerNorm`、`GridQkvRope`、`Attention`、`GeluBias`、`Add` | 既有 `kernels/*` | 复用 |
| 基础 | `QuantizedEmbedding`、`Linear`、`QuantizedLinear`、`RmsNorm`、`SwiGLU`、`Argmax`、`AdvanceSequence` | 既有 `kernels/*` | 复用（并强化 CUDA 实现） |
| GDN / Attn | `CausalConv1d`、`GatedDeltaNet`、`SigmoidGate`、`SplitGatedQuery`、`PartialMultiAxisRope`、`StoreKvCache` | 既有 `kernels/*` | 复用（注：Qwen4 GDN 门控为 `SigmoidGate`） |
| **HyperConnection** | `HyperConnectionExpand`、`GroupedRmsNorm`、`HyperConnectionSiluScale`、`HyperConnectionMixReduce`、`HyperConnectionCombine` | [hyper_connection_kernel/](../Omni-Runtime/kernels/hyper_connection_kernel) | **新增（CUDA + OpenCL + 单测）** |
| **PLE** | `PleNgramLookup`、`PleGateValue`、`DilatedCausalConv1dAdd` | [ple_kernel/](../Omni-Runtime/kernels/ple_kernel) | **新增（CUDA + OpenCL + 单测）** |
| **MoE** | `MoeTopkRouter`、`MoeNvfp4Ffn`、`SharedExpertGateAdd` | [moe_kernel/](../Omni-Runtime/kernels/moe_kernel) | **新增（CUDA + OpenCL + 单测）** |
| **QSA** | `QsaIndexCompress`、`QsaSparseAttention` | [qsa_kernel/](../Omni-Runtime/kernels/qsa_kernel) | **新增（CUDA + OpenCL + 单测）** |

---

## 三、核心新增算子的运算逻辑与 CUDA 实现详解

所有新增算子均严格遵循 [adarms_kernel/](../Omni-Runtime/kernels/adarms_kernel) 的 5 文件规范（`*.cuh`、`*.cl`、`*_cuda_runtime.h`、`*_opencl_runtime.h`、`*_kernel_runtime_test.cc`），并通过 `kernels_tests` 的 CUDA/OpenCL 双后端一致性验证。

### 3.1 HyperConnection（4-way Gated Residual）算子族

源码：[hyper_connection_kernel.cuh](../Omni-Runtime/kernels/hyper_connection_kernel/hyper_connection_kernel.cuh)、[hyper_connection_cuda_runtime.h](../Omni-Runtime/kernels/hyper_connection_kernel/hyper_connection_cuda_runtime.h)

- **运算逻辑**：Qwen4 将单一残差流扩展为 $C=4$ 条独立流 $H \in \mathbb{R}^{T \times C \times D}$（$D=2048, C \cdot D=8192$）：
  1. `HyperConnectionExpand`：将初始词向量复制为 $C$ 路。
  2. `GroupedRmsNorm`：对每条流独立做 RMSNorm 并乘以预加 1.0 的 Gemma 权重：$\hat{H}_{t,c,d} = \frac{H_{t,c,d}}{\sqrt{\frac{1}{D}\sum_{i} H_{t,c,i}^2 + \epsilon}} \cdot (1 + w_{c,d})$。
  3. **Mix**：$u = \text{SiLU}((\hat{H} W_{\text{down}}) / C) W_{\text{up}}$，$x_{\text{in}}[t,d] = \frac{1}{C}\sum_{c=0}^{C-1} \sigma(u_{t,c,d}) \cdot \hat{H}_{t,c,d}$。
  4. **Combine**：$\gamma_{t,c} = 2 \cdot \sigma((\hat{H} W_{\text{inject}})_{t,c} / C)$，$H'_{t,c,d} = H_{t,c,d} + \gamma_{t,c} \cdot y_{t,d}$。
- **CUDA 设计**：
  - `GroupedRmsNormVecImpl`：每个 block（256 线程）负责一个 `(row, group)`，使用 `uint4` 128-bit 向量化加载 BF16 并配合 `__bfloat1622float2` 与 `BlockReduceSum` 完成归约，再以 `__floats2bfloat162_rn` 写回。
  - 针对 decode 场景专门编写了融合核 `FusedHcDownSiluImpl`（单 block 256 线程算 1 行 `down` + 缩放 SiLU）和 `FusedHcUpMixReduceImpl`（8 warp/block，寄存器内完成 `up` 投影 + sigmoid + 4 路加权均值，**完全消除 8192 维 `hc_up` 中间缓冲区的显存读写**）。

### 3.2 PLE（20B FP8 N-gram Per-Layer Embedding）算子族

源码：[ple_kernel.cuh](../Omni-Runtime/kernels/ple_kernel/ple_kernel.cuh)、[ple_cuda_runtime.h](../Omni-Runtime/kernels/ple_kernel/ple_cuda_runtime.h)

- **运算逻辑**（位于 Layer 1 输入前）：
  1. `PleNgramLookup`：维护长度 `ngram_size - 1 = 2` 的历史 token 缓冲 `ple_history`。对每个 token 的 2-gram 与 3-gram 窗口（遇到 `<|endoftext|>` 自动截断为 EOS 填充），用 `layer_multipliers` 计算 XOR 乘积哈希并按每头质数表长 `vocab_sizes[h]` 取模加 `offsets[h]`，直接索引 19.07 GiB 的 FP8 E4M3FN 查表并乘以 `weight_scale`，拼接 16 个 128 维 head 得到 2048 维 `ple_embd`，最后由 `PleNgramUpdateHistoryImpl` 原地推进历史窗口。
  2. `PleGateValue`：对归一化后的 `key` 与 `query`（即 `hc_hidden`）逐路求缩放点积 $s_{t,c} = \frac{\langle k_{t,c}, q_{t,c} \rangle}{\sqrt{D}}$，再计算带符号平方根门控 $g_{t,c} = \sigma(\text{sign}(s_{t,c}) \sqrt{\max(|s_{t,c}|, 10^{-6})})$ 并广播乘以 `value`。
  3. `DilatedCausalConv1dAdd`：对 8192 通道执行 `kernel_size=4, dilation=3` 的扩张因果深度卷积（历史状态长度 `(4-1)*3 = 9`），经 SiLU 激活后与 `ple_gated` 残差一并累加回 `hc_hidden` 并更新卷积状态。
- **CUDA 设计**：
  - `DecodeFp8E4M3` 在 SM89+ 上直接内联 PTX 指令 `cvt.rn.f16x2.e4m3x2` 硬件反量化 FP8 字节，零查表开销。
  - `PleNgramLookupImpl` 以 `Grid = (token_count * 16, 1, 1), Block = (128, 1, 1)` 发射，每个 block 独立完成一个 `(token, head)` 的哈希与 128 维连续访存。
  - `DilatedCausalConv1dAddImpl` 每线程独占 1 个通道，权重与环形历史全部常驻寄存器（`w_reg[8]`、`next_state[16]`），单次访存完成卷积 + SiLU + 残差写回。

### 3.3 NVFP4 MoE（256 专家 Top-8 + Gated Shared Expert）算子族

源码：[moe_kernel.cuh](../Omni-Runtime/kernels/moe_kernel/moe_kernel.cuh)、[moe_cuda_runtime.h](../Omni-Runtime/kernels/moe_kernel/moe_cuda_runtime.h)

- **运算逻辑**：
  1. `MoeTopkRouter`：对 `[T, 256]` 路由 logits 做数值稳定 Softmax，选出 Top-8 专家 ID 与权重并做 `renormalize` 归一化。
  2. `MoeNvfp4Ffn`：对每个 token 的 8 个激活专家执行 `down(SiLU(gate(x)) * up(x))` 并按路由权重求和。NVFP4 权重每 64 元素占 36 字节（`[0..3]` 为 4 个 FP8 E4M3 局部 scale，`[4..35]` 为 4 组 8 字节打包的 E2M1 4-bit 码），最终再乘以每专家 F32 `weight_scale_2`。
  3. `SharedExpertGateAdd`：计算 `routed + sigmoid(gate_logit) * shared`。
- **CUDA 设计**：
  - `MoeTopkRouterImpl`：block 级并行 max/sum 归约 + **Warp-0 32 线程并行 Top-K 归约**（`__shfl_xor_sync`），相比串行 thread-0 扫描提速 **3.5×**（13.4 µs → 3.8 µs）。
  - `MoeNvfp4GateUpSwiGLUImpl`（Phase 1）：`Grid = (T * 8, 512 / 8)`，`Block = (32, 8)`（8 warp/block）。每个 warp 负责 1 个输出行（1152B = 72 × `uint4`），先用 32 线程 **100% 合并的 128-bit streaming 指令** `ld.global.L1::no_allocate.L2::256B.v4.u32` 将整行 NVFP4 权重暂存到 per-warp shared memory `smem_row[8][72]`，再由 32 个 lane（每 lane 负责 1 个 16 元素 sub-block）解码 E4M3 scale（硬件 `cvt.rn.f16x2.e4m3x2`）与 E2M1 位域，累加后直接做寄存器内 SwiGLU 写出。
  - `MoeNvfp4DownAccumImpl`（Phase 2）：`Grid = (T, 2048 / 8)`，`Block = (32, 8)`。对 8 个激活专家采用 **per-warp 双缓冲（`smem_down[2][8][18]`）**，在计算当前专家 `k` 的同时异步预取下一专家 `k+1` 的 288 字节（18 × `uint4`）权重行，并在寄存器中完成 8 专家路由加权累加，**零 `atomicAdd`**。

### 3.4 QSA 稀疏注意力算子族

源码：[qsa_kernel.cuh](../Omni-Runtime/kernels/qsa_kernel/qsa_kernel.cuh)、[qsa_cuda_runtime.h](../Omni-Runtime/kernels/qsa_kernel/qsa_cuda_runtime.h)

- **运算逻辑**：
  1. `QsaIndexCompress`：对 `index_qk`（4 个 Q head + 1 个 K head，dim=128）中的 Q 做 Gemma RMSNorm + Partial MRoPE（`rotary_dim=64`, interleaved sections `[11, 11, 10]`），对 K 每 `compress_ratio=4` 个 token 做均值池化 → Gemma RMSNorm → Partial MRoPE 后写入 `compressed_k_cache`。
  2. `QsaSparseAttention`：16 Q heads / 2 KV heads（8:1 GQA）、`head_dim=256`，窗口上限 `indexer_budget=2048`。
- **CUDA 设计**：
  - Prefill 走通用 `QsaSparseAttentionImpl`。
  - **Decode 专用双阶段 Split-K + GQA 共享核**：`QsaDecodeSplitImpl` 以 `Grid = (2 KV heads, 24 partitions) = 48 blocks`（精确打满 GB10 的 48 个 SM）、`Block = (32 lanes, 8 Q heads)` 发射。每个 block 内的 8 个 warp 对应同一 KV head 的 8 个 Q head；每个 lane 将 8 个 Q 分量常驻寄存器 `q_reg[8]`；循环遍历分片内 KV token 时，仅由 `sub_head == 0` 和 `sub_head == 1` 两个 warp 用 `uint4` 128-bit 向量化加载一次 K 和 V 到 `k_smem[256]` / `v_smem[256]`，供全部 8 个 Q head 复用（**KV 显存带宽立降 8 倍**）；最后由 `QsaDecodeMergeImpl` 合并 24 个分片的 `(max, sum_exp, o_acc)` 完成精确 online softmax。

---

## 四、Omni-Runtime 工程全链路适配清单

| 工程模块 | 修改 / 新增文件 | 核心工作 |
|---|---|---|
| **模型转换工具** | [tools/convert_qwen4_nvfp4_to_gguf.py](../tools/convert_qwen4_nvfp4_to_gguf.py) | 零拷贝 mmap 读取 11 分片；bit-exact 重打包 ModelOpt NVFP4 → GGUF type 40；合并 128 个 FP8 PLE 分片；GDN V-head 重排；从 `tiktoken.model` 重建 247,556 条 GPT-2 BPE merges；导出 `Qwen4-35B-A3B-NVFP4.gguf`（42 GiB）与 `mmproj-Qwen4-35B-A3B-F32.gguf`（1.7 GiB）。 |
| **算子定义与图编译** | [backend_compute_define.h](../Omni-Runtime/backend/backend_compute_define.h)、[execution_graph.cc](../Omni-Runtime/backend/execution_graph.cc)、[operator_graph.cc](../Omni-Runtime/inference/inference_graph/operator_graph.cc) | 注册 13 个新算子结构体、依赖读写视图收集规则与 YAML 字段反射绑定。 |
| **CUDA / OpenCL 算子** | [hyper_connection_kernel/](../Omni-Runtime/kernels/hyper_connection_kernel)、[ple_kernel/](../Omni-Runtime/kernels/ple_kernel)、[moe_kernel/](../Omni-Runtime/kernels/moe_kernel)、[qsa_kernel/](../Omni-Runtime/kernels/qsa_kernel)、[cuda_compute_runtime.h](../Omni-Runtime/kernels/cuda_compute_runtime.h)、[opencl_compute_runtime.h](../Omni-Runtime/kernels/opencl_compute_runtime.h) | 按 `adarms_kernel` 规范编写全部 CUDA / OpenCL 算子与双后端单测；强化 [matmul_kernel.cuh](../Omni-Runtime/kernels/matmul_kernel/matmul_kernel.cuh) 与 [quantized_kernel.cuh](../Omni-Runtime/kernels/quantized_kernel/quantized_kernel.cuh)。 |
| **CUDA 后端融合调度** | [backend_cuda_compute.cc](../Omni-Runtime/backend/backend_cuda_compute.cc) | 放开 BF16 `rows == 1` 走 Blackwell Streaming GEMV；新增 BF16 `Linear+Linear+SwiGLU`、`Linear+HyperConnectionSiluScale`、`Linear+HyperConnectionMixReduce` 自动图模式融合。 |
| **Qwen4 模型实现** | [models/qwen4/](../Omni-Runtime/models/qwen4)（`BUILD.bazel`、`config_define.h`、`weight_schema.{h,cc}`、`model.{h,cc}`、`executor.{h,cc}`、`runtime.cc`、`graph_binding.cc`、`qwen4-35b-A3B-nvfp4.yaml`）、[builtin_models.cc](../Omni-Runtime/models/builtin_models.cc) | 完成 Qwen4 元数据与 1136 张量校验、Vision BF16 转换、在线 `Q8_0` `lm_head` 多线程打包、GDN/QSA/PLE 状态管理、CUDA Graph 驻留 decode 计划构建及 `Qwen4Model` 注册。 |
| **配置、测试与 App** | [qwen4-35b-A3B-nvfp4.conf](../Omni-Runtime/inference/conf/qwen4-35b-A3B-nvfp4.conf)、[qwen4_35B_A3B_nvfp4_inference_test.cc](../example/qwen4_35B_A3B_nvfp4_inference_test.cc)、[omni_server.py](../app/omni_server.py)、[run_chat.sh](../script/run_chat.sh) | 新增模型配置与端到端多模态/取消重置/非法输入测试用例，并在 Web/CLI App 中注册 `qwen4-35b-A3B-nvfp4`。 |

---

## 五、性能瓶颈剖析与 23 tok/s → 42+ tok/s 优化原理详解

### 5.1 硬件带宽屋顶线（Roofline）分析

DGX Spark（NVIDIA GB10）配备 256-bit LPDDR5X 统一内存，理论峰值带宽 **273 GB/s**，实测可持续有效带宽 **~220–230 GB/s**。

Qwen4-35B-A3B-NVFP4 每解码 1 个 token 的最小权重读取量为 **~5.14 GB**（在线 `Q8_0` `lm_head` 后降至 **~4.66 GB**）：
- 30 层 GDN（BF16）：2.02 GB（43%）
- 40 层 4-way HyperConnection（BF16）：0.67 GB（14%）
- 10 层 QSA + Indexer（BF16）：0.57 GB（12%）
- 40 层 MoE Top-8 NVFP4 专家：0.57 GB（12%）
- `lm_head`：原 BF16 1.02 GB → 在线 `Q8_0` **0.54 GB**（12%）
- 40 层 MoE Router + Shared Expert（BF16）：0.29 GB（6%）

因此，在 **无投机解码（`tau = 1.0`）** 条件下：
- BF16 `lm_head` 时的有效带宽理论极限：`220 / 5.14 ≈ 42.8 tok/s`；
- `Q8_0` `lm_head` 时的有效带宽理论极限：`220 / 4.66 ≈ 47.2 tok/s`（考虑小 kernel launch 与状态读写后工程极限约 **42–45 tok/s**）。

### 5.2 逐阶段实测演进路线（从初版 19.3 / 28.0 tok/s 到 42.14 / 43.56 tok/s）

| 优化阶段 | 2766-tok 多模态 Decode | 纯文本 Decode | 单步延迟 | 核心收益来源 |
|---|---:|---:|---:|---|
| **Baseline（初版正确性跑通）** | **19.29 tok/s** | **28.00 tok/s** | 51.8 / 35.7 ms | QSA 无 Split-K、BF16 走 cuBLASLt、MoE 逐字节读 |
| **Stage 1：QSA Split-K + GQA 共享 + MoE 向量化** | **30.78 tok/s** (+60%) | **31.23 tok/s** | 32.5 / 32.0 ms | 消除 2766-tok 16.5 ms/tok 注意力掉速 |
| **Stage 2：BF16 Decode 全量切换 Blackwell Streaming GEMV** | ~37.5 tok/s | **38.01 tok/s** (+22%) | 26.3 ms | 绕开 cuBLASLt `gemvx`，单步省 **5.7 ms** |
| **Stage 3：Small-N GEMV + HC 融合 + 128-bit 合并 MoE + Warp Top-K** | ~39.5 tok/s | **40.09 tok/s** (+5.5%) | 24.9 ms | 消除小 N 空转、8192 中间写回与非合并访存 |
| **Stage 4：在线 `Q8_0` `lm_head` + Streaming Q8 GEMV** | **42.14 tok/s** (+118%) | **43.56 tok/s** (+56%) | **23.7 / 23.0 ms** | 减少 477 MB/tok 流量，单步再省 **2.1 ms** |

### 5.3 六大核心优化手段与底层原理（结合源码）

#### 优化 1：QSA Decode Split-K + GQA 8:1 共享 KV（多模态 19.3 → 30.8 tok/s）
- **原问题**：初版 `QsaSparseAttentionImpl` 以 `Grid = (1, 16)` 发射，仅占用 GB10 48 SM 中的 16 个（2/3 SM 空转），且 8 个 Q head 各自重复读取同一份 KV Cache（8× 带宽浪费），每扫描 1 个 KV token 触发 1 次 `BlockReduceSum`（10 层 × 2048 步 = 20,480 次 `__syncthreads()`）。
- **优化原理**：[qsa_kernel.cuh](../Omni-Runtime/kernels/qsa_kernel/qsa_kernel.cuh) 中的 `QsaDecodeSplitImpl` 改为 `Grid = (2, 24) = 48 blocks`、`Block = (32, 8)`。24 路 Split-K 沿序列维并行切分 2048 窗口（每 block 仅扫 ~85 token）；8 个 Q head 放在同一 block 内共享 `k_smem`/`v_smem` 并以 `uint4` 加载；点积改用寄存器级 `__shfl_xor_sync` 归约。经 `nsys` 验证，10 层 QSA 总耗时从 **~16.5 ms/tok** 骤降至 **~0.3 ms/tok**。

#### 优化 2：BF16 Decode 绕开 cuBLASLt，全量走 SM120 Blackwell Streaming GEMV（31.2 → 38.0 tok/s）
- **原问题**：`nsys` 剖析暴露出 75% 的 GPU 时间花在 cuBLASLt 的 `internal::gemvx::kernel` 和 `cutlass_80_wmma_tensorop_bf16` 上——原因在于 [backend_cuda_compute.cc](../Omni-Runtime/backend/backend_cuda_compute.cc) 原先有 `if ((rows == 1 && type != ScalarType::kBFloat16))` 限制，导致所有 BF16 GEMV 被迫走通用 cuBLASLt，在 GB10 上带宽利用率仅 ~168 GB/s（`lm_head` 单次高达 5.83 ms）。
- **优化原理**：
  1. 在 [backend_cuda_compute.cc](../Omni-Runtime/backend/backend_cuda_compute.cc) 中放开 `rows == 1` 的 BF16 走 `LinearMatmulKernelRuntime`；
  2. 在 [matmul_kernel.cuh](../Omni-Runtime/kernels/matmul_kernel/matmul_kernel.cuh) 中使用 Blackwell SM120 专属 PTX 指令 `ld.global.L1::no_allocate.L2::256B.v4.u32`（`L1::no_allocate` 防止一次性流式权重污染 L1 缓存导致激活被踢出，`L2::256B` 触发 256 字节大粒度预取）配合 `__bfloat1622float2` 双元素硬件转换；
  3. 在 [matmul_cuda_runtime.h](../Omni-Runtime/kernels/matmul_kernel/matmul_cuda_runtime.h) 中为 Qwen4 关键内维 `inner ∈ {256, 512, 2048, 4096, 8192, 12288}` 添加编译期模板特化，并将 block 调整为 128 线程（4 warp/block）提升调度弹性。结果 `lm_head` 从 5.83 ms 降至 4.33 ms，整网带宽利用率跃升至 **~215 GB/s**。

#### 优化 3：Small-N GEMV 单行 256-thread 归约（消除 SM 欠饱和）
- **原问题**：Qwen4 含大量小输出维投影：`hc_down`（`8192→256`）、`moe_gate`（`2048→256`）、`ssm_alpha/beta`（`2048→32`）、`hc_inject`（`8192→4`）、`sh_gate_logit`（`2048→1`）。若按每 block 处理 8 行，`columns=32` 仅发射 4 个 block，GB10 上 44 个 SM 空转。
- **优化原理**：[matmul_kernel.cuh](../Omni-Runtime/kernels/matmul_kernel/matmul_kernel.cuh) 新增 `BlackwellSmallNGemvImpl`：当 `inner >= 2048 && columns <= 256` 时，改为 **1 block（256 线程 = 8 warp）协作计算 1 个输出行**，并行度提升 8 倍，`hc_down` 等 `inner=8192` 投影耗时下降 **~27%**（74.8 ms → 54.5 ms / 32 tokens）。

#### 优化 4：HyperConnection & Shared Expert 运行时图融合（减少 ~200 次 kernel 发射）
- **原理**：在 [backend_cuda_compute.cc](../Omni-Runtime/backend/backend_cuda_compute.cc) 的 `CudaExecutionPlan::Initialize` 捕获阶段自动匹配并融合：
  - `Linear(hc_down) + HyperConnectionSiluScale` → `FusedHcDownSiluImpl`（消除 81 次 `SiluScale` 发射）；
  - `Linear(hc_up) + HyperConnectionMixReduce` → `FusedHcUpMixReduceImpl`（消除 81 次 `MixReduce` 发射以及 8192 维 `hc_up` 的全部全局显存写回与重读）；
  - `Linear(sh_gate) + Linear(sh_up) + SwiGLU` → `LinearGateUpSwiGluImpl`（40 层 Shared Expert 三合一，输入 `block_input` 只读一次）；
  - 并在 [qwen4-35b-A3B-nvfp4.yaml](../Omni-Runtime/models/qwen4/graphs/qwen4-35b-A3B-nvfp4/qwen4-35b-A3B-nvfp4.yaml) 中将 `ffn_gate_inp` 与 `ffn_gate_inp_shexp` 相邻排布，触发 `CanFork` 在 CUDA Graph 中并行执行。

#### 优化 5：NVFP4 MoE 128-bit 合并加载 + 双缓冲预取 + 零 Local-Memory 溢出
- **原问题**：36-byte NVFP4 block 不是 2 的幂次，线程按 block 跨步直读全局显存会产生大量非合并缓存行分裂；另外若在设备端用 `constexpr float kLut[16]` 查表，NVRTC 在动态索引下会退化为 **Local Memory 溢出**（实测曾导致 decode 掉至 10.7 tok/s）。
- **优化原理**：
  1. [moe_kernel.cuh](../Omni-Runtime/kernels/moe_kernel/moe_kernel.cuh) 坚持使用纯寄存器位运算 `Fp4Value2x`（`(0xC8643210U >> ((code & 7U) * 4U)) & 15U`）彻底杜绝 local memory 访问；
  2. `MoeNvfp4GateUpSwiGLUImpl` 与 `MoeNvfp4DownAccumImpl` 将整行权重（1152B = 72×`uint4` / 288B = 18×`uint4`）以 **32 线程 100% 合并的 `ld.global.L1::no_allocate.L2::256B.v4.u32`** 搬运至 per-warp shared memory，再由各 lane 无冲突读取 36-byte block；
  3. Phase 2 对 8 个激活专家引入双缓冲 `smem_down[2][8][18]` 隐藏下一专家加载延迟；
  4. `MoeTopkRouterImpl` 改为 Warp-0 32 线程并行归约。三项合计将 MoE 耗时再压缩 **~25%**。

#### 优化 6：在线 `Q8_0` `lm_head` 打包 + Blackwell Streaming Q8 GEMV（40.1 → 43.56 tok/s）
- **原问题**：248,320 词表的 BF16 `lm_head` 单张量重达 970 MiB，占整个 35B MoE 模型单 token 访存量的 **20%**，单次耗时 4.33 ms。
- **优化原理**：
  1. [model.cc](../Omni-Runtime/models/qwen4/model.cc) 加载时以 16 线程并行将 `output.weight` 按每 32 元素一组量化为 `Q8_0`（34B/32 元素，相对误差 < 0.4%，对 greedy argmax 几乎零影响），体积由 1.02 GB 降至 **540 MB**，磁盘 GGUF 保持原始 BF16 不变；
  2. [quantized_kernel.cuh](../Omni-Runtime/kernels/quantized_kernel/quantized_kernel.cuh) 新增 `Q8StreamingGemvImpl`，采用 per-warp `smem_row[4][136]`（2176B = 136×`uint4`）+ `ld.global.L1::no_allocate.L2::256B.v4.u32` 合并流式加载，将 `lm_head` 单次耗时从 **4.33 ms** 降至 **~2.2 ms**，推动最终实测达到 **42.14 tok/s（2766-tok 多模态）** 与 **43.56 tok/s（纯文本 App）**。

---

## 六、DFlash2 投机解码方案适配与 >100 tok/s 深度剖析

在无投机解码达到 DGX Spark（GB10）有效带宽极限（42.1–43.6 tok/s）的基础上，我们进一步在 Omni-Runtime 中接入了 `RadixArk/Qwen4-35B-A3B-Dflash2` 草稿模型，实现了 **单并发 107–134 tok/s** 的实测解码吞吐（相比基线最高提升 **3.13×**，超越 SGLang 官方 DGX Spark 参考值 104.1 tok/s）。

### 6.1 DFlash2 方案的核心原理

传统自回归草稿模型（如 EAGLE / MTP）需要串行运行 $K$ 次前向才能提出 $K$ 个草稿 token，且每次草稿都需要独立访存。**DFlash2（Diffusion-Flash Block Drafting v2）** 采用 **并行块级扩散草稿 + 词表候选晶格重排（Candidate Selector）** 架构，仅需 **1 次前向** 即可并行生成 $B-1 = 7$ 个高质量草稿 token：

1. **多尺度目标特征注入（Auxiliary Target Feature Taps）**：
   - 在目标模型（Qwen4-35B-A3B）前向过程中，截取第 `[19, 23, 27, 31, 35]` 层的输出隐藏状态（在 SGLang/Qwen4 实现中等价于第 `[20, 24, 28, 32, 36]` 层 `attn_hyper_connection.mix` 之后的 `block_input`），沿特征维拼接为 $[N, 5 \times 2048 = 10240]$。
   - 通过 `fc.weight [2048, 10240]` + `hidden_norm` 投影到草稿模型的隐藏空间，并仅投影 K/V 写入 5 层滑动窗口（`sliding_window = 2048`）KV Ring Cache。
2. **块级并行扩散骨干（5-Layer Causal GQA + Grouped Dynamic Conv）**：
   - 构造长度为 `block_size = 8` 的输入块 `[anchor_token, <|MASK|>, <|MASK|>, ..., <|MASK|>]`（`mask_token_id = 248077`），复用目标模型的 `embed_tokens`。
   - 经 5 层轻量化 Transformer（16Q/2KV、`head_dim=128`、FFN `6144`、总权重仅 753.9 MiB）。
   - **DFlash2 核心创新 1 — `DFlashGroupedConv`**：在每层 Attention 和 MLP 的前后包裹一对**输入依赖的分组动态 2-tap 因果深度卷积**（`group_size=16, num_groups=128, taps=2`）。`kernel_projection` 一次性生成 `[B, 2, 2, 128]` 系数，`prepare (side=0)` 在子层输入处融合相邻槽位上下文，`finish (side=1)` 在子层输出处再次平滑相邻槽位表征，大幅增强并行 `<|MASK|>` 槽位间的局部序列一致性。
3. **DFlash2 核心创新 2 — `CandidateSelector` 词表转换晶格（Lattice Walk）**：
   - 将 7 个 `<|MASK|>` 槽位的最终隐藏态 $H_{\text{draft}}[1..7]$ 送入目标模型的 `lm_head`（已在线打包为 540 MB `Q8_0`），得到一元 logits 并提取每槽位 Top-16 候选 `(cand_ids, unary_vals)`。
   - 利用 `hidden_projection [256, 2048]` 将 $H_{\text{draft}}$ 投影至低秩空间 $h_e \in \mathbb{R}^{256}$，再通过前后继词表码本 `predecessor_codebook` ($A \in \mathbb{R}^{V \times 256}$) 和 `successor_codebook` ($B \in \mathbb{R}^{V \times 256}$) 对相邻槽位转移打分：
     $$\text{score}(e, p \to c) = \text{unary}[e, c] + \langle A[p] \odot h_e,\; B[c] \rangle$$
   - 在贪心解码模式下，从 `anchor_token` 出发顺序沿 $e = 0 \dots 6$ 取每步最高分候选，得到连贯的 7-token 草稿序列（解决并行解码常见的重复词与语法断裂问题）。
4. **单步并行验证与无损回滚（Target Block Verification）**：
   - 将 `[anchor, d_0, ..., d_6]` 共 8 个 token 一次性送入 Qwen4 目标模型前向，一次产出 8 个目标预测 token；从左到右逐一比对，接受全部匹配前缀 + 1 个目标修正 bonus token（单步产出 $\tau \in [1, 8]$ 个 token），并将未接受尾部对应的 GDN / PLE / QSA 状态无损回滚至 `accepted_step_count`。

### 6.2 Omni-Runtime 工程中的 DFlash2 适配方案

| 模块 | 新增 / 修改文件 | 关键实现 |
|---|---|---|
| **GGUF 转换脚本** | [tools/convert_qwen4_dflash2_to_gguf.py](../tools/convert_qwen4_dflash2_to_gguf.py)、[model/Qwen4-35B-A3B-Dflash2/BUILD.bazel](../model/Qwen4-35B-A3B-Dflash2/BUILD.bazel) | 零拷贝 mmap 无损导出 81 个张量与 17 项 `dflash2.*` 元数据至 `Qwen4-35B-A3B-Dflash2-BF16.gguf`（753.9 MiB，0.80s 完成）。 |
| **DFlash2 专属算子** | [dflash2_kernel/](../Omni-Runtime/kernels/dflash2_kernel)（5 文件规范） | 新增 `DFlashGroupedConv`（CUDA + OpenCL + 双后端单测）与 3 阶段零同步 `DFlash2CandidateSelect`（`DFlash2ChunkMaxImpl` → `DFlash2SelectTop16Impl` → `DFlash2GreedyWalkImpl`）；复用 `DSpineTapCopy`、`DSpineFillBlockIds`、`DSpineContextRopeCache`、`DSpineDraftAttention`。 |
| **草稿模型与执行器** | [dflash2_drafter.h](../Omni-Runtime/models/qwen4/dflash2_drafter.h)、[dflash2_drafter.cc](../Omni-Runtime/models/qwen4/dflash2_drafter.cc) | `DFlash2Model` 加载 GGUF 与 `FindTapIndex`（含 `+1` 偏移）；`DFlash2Drafter` 管理 5 层滑动窗口 KV Ring，将整个 5 层草稿 + `Q8_0` `lm_head` + `CandidateSelect` 捕获为单个常驻 CUDA Graph `draft_plan_`。 |
| **目标模型验证与回滚** | [model.{h,cc}](../Omni-Runtime/models/qwen4/model.cc)、[executor.{h,cc}](../Omni-Runtime/models/qwen4/executor.cc)、[runtime.cc](../Omni-Runtime/models/qwen4/runtime.cc)、[graph_binding.cc](../Omni-Runtime/models/qwen4/graph_binding.cc)、[qwen4-35b-A3B-nvfp4.yaml](../Omni-Runtime/models/qwen4/graphs/qwen4-35b-A3B-nvfp4/qwen4-35b-A3B-nvfp4.yaml) | 支持 `verify_plans[2..8]` 常驻验证图；在 `attn_hc.mix` 后挂载 `DSpineTapCopy`；实现 GDN（30 层 `convolution` + `recurrent`）、PLE（`ple_history` + `ple_conv_state`）、QSA（`qsa_pending_keys/positions`）全状态备份与精准重放回滚；接入 `AutoregressiveRunner::RunSpeculativeWithDrafter`。 |
| **配置与测试** | [qwen4-35b-A3B-nvfp4.conf](../Omni-Runtime/inference/conf/qwen4-35b-A3B-nvfp4.conf)、[qwen4_35B_A3B_nvfp4_inference_test.cc](../example/qwen4_35B_A3B_nvfp4_inference_test.cc) | 配置 `draft_model_path` 与 `draft_block_size=8`，新增 `VerifiesSpeculativeConsistencyAndSpeedup` A/B 对比测试。 |

### 6.3 结合源码解析 DFlash2 如何为 Qwen4 Decode 提速至 100+ tok/s

投机解码的净吞吐公式为：
$$\text{TPS}_{\text{spec}} = \frac{\tau}{T_{\text{draft}}(B=8) + T_{\text{verify}}(M=8)}$$
在 GB10（~220 GB/s 有效带宽）上，要让 $\text{TPS}_{\text{spec}} > 100\text{ tok/s}$，核心在于**最大化多 token 批处理的权重复用（使 $T_{\text{verify}}(8)$ 远小于 $8 \times T_{\text{decode}}(1)$）**，同时将 $T_{\text{draft}}(8)$ 压至 ~5 ms 以内：

1. **多行权重一次读取（`MultiRowLinearGemvImpl<BF16, 2..8>` & `MultiRowSmallNGemvImpl`）**：
   - 在 [backend_cuda_compute.cc](../Omni-Runtime/backend/backend_cuda_compute.cc) 中将 `is_small_verify_16bit` 放开至 `ScalarType::kBFloat16`，并在 [matmul_kernel.cuh](../Omni-Runtime/kernels/matmul_kernel/matmul_kernel.cuh) 中用 `__bfloat1622float2` 向量化 `MultiRowLinearGemvImpl`、`MultiRowSmallNGemvImpl` 与 `LinearGateUpSwiGluImpl`。
   - **提速原理**：无论 `M = 1` 还是 `M = 8`，全部 3.55 GB 稠密 BF16 权重（GDN / QSA / HC / Router / Shared Expert）及 DFlash2 的 470 MB 权重都**只从 LPDDR5X 读取 1 次**，在寄存器中同时与 8 行激活做外积，使 8 个 token 的稠密投影总耗时仅 ~16 ms（摊薄后仅 **2.0 ms/token**）。
2. **多行流式 `Q8_0` LM Head（`Q8StreamingGemvImpl<BF16, kRows>`）**：
   - 在 [quantized_kernel.cuh](../Omni-Runtime/kernels/quantized_kernel/quantized_kernel.cuh) 和 [quantized_cuda_runtime.h](../Omni-Runtime/kernels/quantized_kernel/quantized_cuda_runtime.h) 中将 `Q8StreamingGemvImpl` 模板化扩展至 `kRows = 1..8`。
   - **提速原理**：每行 2176B `Q8_0` 权重通过 `ld.global.L1::no_allocate.L2::256B.v4.u32` 一次性搬入 `smem_row[4][136]` 后同时计算 `M = 7`（草稿 logits，仅 **2.7 ms**）或 `M = 8`（目标验证 logits，仅 **3.1 ms**），相比逐行执行节省超过 **15 ms/step**。
3. **GDN 寄存器常驻验证（`DeltaNetImpl` 替代 `ChunkDeltaNet`）**：
   - 在 [backend_cuda_compute.cc](../Omni-Runtime/backend/backend_cuda_compute.cc) 中将 `ChunkDeltaNet` 切换阈值从 `token_count > 1` 提升至 `token_count > 8`，让 `M = 2..8` 验证与回滚直接走单核 `DeltaNetImpl<BF16, 1, 1>`，单步立省 **~10.0 ms**。
4. **QSA 多 token Split-K 验证（`QsaDecodeSplitImpl` 3D Grid）**：
   - 在 [qsa_kernel.cuh](../Omni-Runtime/kernels/qsa_kernel/qsa_kernel.cuh) 中将 `QsaDecodeSplitImpl` 的 Grid 扩展为 `(kv_heads=2, partitions=8, query_token_count=M)`，使 8-token 验证在 2766-token 上下文下仍保持 GQA 8:1 KV 共享与 Split-K 并行。
5. **常驻 CUDA Graph 草稿 + 零同步 `DFlash2CandidateSelect`**：
   - `DFlash2Drafter::PrepareDraftPlan` 将整个草稿流程（含 `DFlashGroupedConv`、`DSpineDraftAttention`、`Q8_0` `lm_head`、`DFlash2GreedyWalkImpl`）打包为单张 CUDA Graph，单步草稿仅 **5.6–7.4 ms**，仅读回 28 字节（`7 × int32`）。

**实测吞吐汇总（DGX Spark / GB10，含二次深度优化）**：

| 评测任务 | 初始无投机 | Q8_0 稠密化无投机 | DFlash2（初版） | DFlash2（深度优化后） | 关键延迟对比 |
|---|---:|---:|---:|---:|---|
| **A/B 重复序列测试** | 42.72 tok/s | **54.80 tok/s** | 136.33 tok/s (`tau=5.83`) | **135.12 tok/s** (`tau=5.00`) | 单步 `46.3 → 40.6 ms` |
| **2766-tok 多模态图像描述** | 42.14 tok/s | **~52 tok/s** | 57.30 tok/s (`tau=2.66`) | **60.91 tok/s** (`tau=2.48`) | `draft 7.43→6.25 ms`, `verify 38.92→34.30 ms` |
| **多模态 UI 截图（`tau=3.32`）** | ~42 tok/s | **~52 tok/s** | 70.70 tok/s | **~82+ tok/s** | `T_step` 降 5.7 ms/step |

> **二次深度优化清单（`verify 38.92→34.30 ms`, `draft 7.43→6.25 ms`, `baseline 42.7→54.8 tok/s`）**：
> 1. **40 层大稠密 BF16 投影 + DFlash2 5 层投影在线 `Q8_0` 打包**：抽离多线程 `PackBf16ToQ8_0`（[model.cc](../Omni-Runtime/models/qwen4/model.cc)、[dflash2_drafter.cc](../Omni-Runtime/models/qwen4/dflash2_drafter.cc)），将 `attn_qkv`、`attn_gate`、`ssm_out`、`attn_q`、`attn_output`、`ffn_{gate,up,down}_shexp` 与 DFlash2 5 层大投影无损打包为 `Q8_0`，显存带宽减半（3.48 GB → 1.85 GB + 470 MB → 250 MB）；同时将 `Q8StreamingGemvImpl`（[quantized_kernel.cuh](../Omni-Runtime/kernels/quantized_kernel/quantized_kernel.cuh)）升级为任意 `inner % 256 == 0` 分块 128-bit streaming + `__bfloat1622float2` 向量化实现。
> 2. **64 线程并行 Grouped NVFP4 MoE**：在 [moe_kernel.cuh](../Omni-Runtime/kernels/moe_kernel/moe_kernel.cuh) 中新增 `MoeBuildGroupMetaImpl`（2 个 warp 并行 ballot 去重，~2 us/层）与 `MoeNvfp4GroupedGateUpSwiGLUImpl`（唯一专家权重只流式读取 1 次并跨命中 token 复用），Phase 2 保留高并行度 + L2 命中的 `MoeNvfp4DownAccumImpl` 以保持 100% 数值一致性。
> 3. **常驻 CUDA Graph 化 `AppendContext` 与 `ReplayRecurrentStates`**：为 DFlash2 捕获 `append_plans_[1..8]`、为 Qwen4 捕获 `replay_plans_[1..7]`（30 层 GDN + Layer 1 PLE + 10 层 QSA 共 71 个重放算子合为单次图启动），并向量化 `DraftSlidingAttentionImpl`（`uint2` + `__bfloat1622float2`）。

### 6.4 适配 DFlash2 过程中遇到的关键问题与解决方案

1. **问题 1：目标特征层号差 1 位（Off-by-One）导致接受长度腰斩（`tau` 仅 2.12 / 3.18）**
   - **现象**：初版接入 DFlash2 后虽然能运行，但在 verbatim 重复任务上 `tau` 仅 3.18（预期应接近 6.0），多模态描述仅 2.12。
   - **根因**：SGLang 与 SpecForge 训练约定 `target_layer_ids = [19, 23, 27, 31, 35]` 表示第 $k$ 层的**输出**隐藏态；而在 Qwen4 的 `_prepare_attn_stage` 中捕获点位于 `attn_hyper_connection.mix` 之后（即下一层的输入），因此上游 `set_dflash_layers_to_capture` 实际绑定的是 `[layer_id + 1 for layer_id in layer_ids] = [20, 24, 28, 32, 36]`。初版直接按 `target_layer_ids` 匹配导致全部 5 路特征错位了一层。
   - **解决**：在 [dflash2_drafter.cc](../Omni-Runtime/models/qwen4/dflash2_drafter.cc) 的 `DFlash2Model::FindTapIndex` 中改为 `config_.target_layer_ids[idx] + 1 == target_layer`，修复后 A/B 任务 `tau` 立即从 `3.18` 跃升至 **`5.83 tok/step`**（与官方 GSM8K 5.800 吻合）。

2. **问题 2：`ChunkDeltaNet` 在 `M = 2..8` 验证与回滚时引发 10.4 ms/step 严重退化**
   - **现象**：`nsys` 剖析显示 `M = 8` 验证耗时高达 46.5 ms/step，其中 30 层 GDN 竟占用了 **10.4 ms/step**（`SolveChunkImpl` + `PrepareChunkImpl` + 6 次 cuBLAS SGEMM × 30 层）。
   - **根因**：[backend_cuda_compute.cc](../Omni-Runtime/backend/backend_cuda_compute.cc) 原先以 `args.token_count > 1` 触发 `ChunkDeltaNet`，将仅 8 个（甚至回滚重放的 2 个）token 强制补齐为 64-token 块并启动 10 个独立 kernel。
   - **解决**：将 `ChunkDeltaNet` 触发条件收紧为 `args.token_count > 8`，使 `M = 1..8` 全部走单核寄存器常驻的 `DeltaNetImpl<BF16, 1, 1>`，单步立省 ~10 ms，且令 `M = 8` 验证与 `M = 1` 解码数值路径更一致。

3. **问题 3：Qwen4 混合三态（GDN + PLE + QSA）的无损回滚**
   - **现象**：与 Qwen3.8 只有 GDN 状态不同，Qwen4 在 `accepted_step_count < verify_count` 时同时污染了 30 层 GDN 卷积/循环状态、Layer 1 的 PLE 历史窗口 `ple_history` 与扩张卷积状态 `ple_conv_state`（dilation=3, state_len=9）、以及 10 层 QSA 索引器的 `qsa_pending_keys/positions`。
   - **解决**：在 [executor.cc](../Omni-Runtime/models/qwen4/executor.cc) 中实现统一的 `BackupRecurrentStates` 与 `ReplayRecurrentStates`：verify 阶段将 `qkv/alpha/beta`、`ple_gated_normed`、`qsa_qk` 定向写入每层独立 verify 缓冲区；部分接受时自动恢复备份并仅对前 `accepted_step_count` 个已接受 token 重放状态更新，同时在 host 精确维护 `ple_history_host_` 同步至设备，确保零状态漂移。

4. **问题 4：多行 BF16 与 `Q8_0` 验证路径的带宽瓶颈与小 N 空转**
   - **现象**：初版 `M = 8` 验证时 `MultiRowLinearGemvImpl` 对 `columns <= 256` 仅启动 1–32 个 block（GB10 48 SM 严重空转），且 `Q8StreamingGemvImpl` 仅支持 `rows == 1`。
   - **解决**：新增 `MultiRowSmallNGemvImpl`（单行 256-thread 协作归约）、全面以 `__bfloat1622float2` 向量化多行 BF16 GEMV 与 `LinearGateUpSwiGluImpl`，并将 `Q8StreamingGemvImpl` 泛化为 `kRows = 1..8` 多行复用权重，最终将 `T_draft + T_verify` 压至 **~44 ms/step**，全面达成 **> 100 tok/s** 目标。

> **Prefill 大幅提速优化（2766-token 多模态 `362.0 → 809.44 tok/s`，耗时 `7640 → 3417 ms`，提速 2.24×）**：
> 1. **`Q8_0` Prefill 走 `DequantQ8ToBf16Impl` + cuBLASLt Tensor Core GEMM**（[quantized_kernel.cuh](../Omni-Runtime/kernels/quantized_kernel/quantized_kernel.cuh)、[backend_cuda_compute.cc](../Omni-Runtime/backend/backend_cuda_compute.cc)）：`rows > 8` 时先用高速 warp 反量化核将 `Q8_0` 解码至复用 BF16 缓冲，再调 `cublasGemmEx` BF16 Tensor Core，使 40 层大稠密投影 Prefill 从 `1890 ms` 骤降至 `~282 ms`（**6.7× 提速**）。
> 2. **Prefill Grouped NVFP4 MoE + 无冲突 Grid 维度重排**（[moe_kernel.cuh](../Omni-Runtime/kernels/moe_kernel/moe_kernel.cuh)、[moe_cuda_runtime.h](../Omni-Runtime/kernels/moe_kernel/moe_cuda_runtime.h)）：对 `token_count > 8` 的 512-token chunk 按 `expert_id` 计数、前缀和、重排，每个专家的 NVFP4 `gate/up/down` 权重每 chunk 只读取 1 次（访存立减 ~16×）；将 Grid 排布为 `(row_group, expert_count, 1)` 消除 48-SM `atomicAdd` 争用并共享专家输入 L2，同时在 `MoeNvfp4PrefillDownImpl` 循环外单次解码 `fw0..fw3`，MoE Prefill 从 `~4112 ms` 降至 `~2200 ms`。
> 3. **QSA Prefill 8:1 GQA 共享 KV + 4-Key Tiling 向量化**（[qsa_kernel.cuh](../Omni-Runtime/kernels/qsa_kernel/qsa_kernel.cuh)、[qsa_cuda_runtime.h](../Omni-Runtime/kernels/qsa_kernel/qsa_cuda_runtime.h)）：新增 `QsaPrefillGqaImpl`，8 个 query head 共享 1 次 128-bit `uint4` KV 加载与 4-key shared memory tile，并用 warp shuffle 替代 `BlockReduceSum`，10 层 QSA Prefill 从 `1104 ms` 降至 `~150 ms`（**~7× 提速**）。

---

## 七、构建、验证与启动方式

```bash
cd ~/workspace/Omni-Runtime
bazel clean
./script/build.sh

# 全套模型回归与 Qwen4 端到端测试
./script/run_test.sh --target //example:qwen3_vl_inference_test --test-output all
./script/run_test.sh --target //example:qwen3.8_27B_nvfp4_inference_test --test-output all
./script/run_test.sh --target //example:qwen3.8_27B_fp8_inference_test --test-output all
./script/run_test.sh --target //example:qwen4_35B_A3B_nvfp4_inference_test --test-output all

# 启动 Web / OpenAI API 对话服务
./script/run_chat.sh --model qwen4-35b-A3B-nvfp4 --port 8080
```
