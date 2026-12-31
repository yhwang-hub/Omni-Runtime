# Omni-Runtime 架构与模型深度教程文档工程（`docs_architech`）

欢迎来到 **Omni-Runtime** 新一代系统化技术文档工程。本目录旨在以**“原理直观易懂 + 参数精确对齐 + 公式与源码（PyTorch / C++ CUDA）一一对照 + 图文并茂”**的高标准，重建面向模型架构学习者与底层推理引擎工程师的系列教程。

## 已上线文档

| 分类 | 文档 | 核心内容 |
| --- | --- | --- |
| **模型架构与算子深度教程** | [Qwen4-35B-A3B 模型架构、MoE 原理、全量算子与 GDN+QSA 混合注意力完全指南](./qwen4_35b_a3b_architecture_and_operators_tutorial.md) | 覆盖 `Qwen4-35B-A3B-NVFP4` 与 `Qwen4-35B-A3B-FP8` 双部署路径：HuggingFace 全量配置拆解、MoE 演进与实例工作流、30+ 全量算子公式与 PyTorch/CUDA 双端源码实现、Gated DeltaNet + Qwen Sparse Attention 3:1 混合注意力深度剖析。 |

## 配套高清架构图资产（`images/`）

- [qwen4_official_benchmark_score.png](./images/qwen4_official_benchmark_score.png) — Qwen 官方发布的 Qwen4-35B-A3B 多维度 Benchmark 对比图
- [moe_evolution_and_concept.svg](./images/moe_evolution_and_concept.svg) — Dense vs Qwen4 稀疏 MoE 直观对比与单层 MoE 完整算子/张量 Shape 数据流图
- [qwen4_35b_a3b_full_architecture.svg](./images/qwen4_35b_a3b_full_architecture.svg) — Qwen4-35B-A3B 横向端到端算子全景架构图（ViT + 40L 3:1 GDN/QSA + 4-way HC + Layer 1 PLE + 256-Expert MoE + 5 处隐藏 Norm 与精度注释）
- [qwen4_moe_working_example.svg](./images/qwen4_moe_working_example.svg) — Qwen4-35B-A3B 从用户输入 Prompt（Prefill）到自回归逐个输出 Token（Decode）及 DFlash2 投机验证的完整端到端推理流程图
- [prefill_step1_and_layer0_gdn.svg](./images/prefill_step1_and_layer0_gdn.svg) — Prefill 追踪（上）：Step 1 入口词嵌入/4 流扩展与 Step 2 `Layer 0` 完整 Attn-HC + GDN 线性注意力 + MoE 维度流图
- [prefill_layer1_ple_and_layer3_qsa.svg](./images/prefill_layer1_ple_and_layer3_qsa.svg) — Prefill 追踪（下）：Step 3 `Layer 1` 独有 20.48B PLE 注入与 Step 4 `Layer 3` 首个 QSA 稀疏全注意力层维度流图
- [prefill_exit_and_decode_step.svg](./images/prefill_exit_and_decode_step.svg) — Prefill 末位切片出口（首词 `y₁` 诞生）与 Decode Step 1～2 动态缓存演进示意图
- [qwen4_ple_ngram_architecture.svg](./images/qwen4_ple_ngram_architecture.svg) — Layer 1 PLE 与 20.48B n-gram 查表记忆机制全景流程图（2/3-gram 窗口、跨 EOS 截断、16 头素数哈希、4 路门控与 `dilation=3` 扩张因果卷积）
- [qwen4_gdn_qsa_hybrid_architecture.svg](./images/qwen4_gdn_qsa_hybrid_architecture.svg) — Gated DeltaNet + Qwen Sparse Attention 原理与 3:1 混合节奏及 1M 上下文显存实账对比图

## 文档工程建设路线图

1. **已部署模型深度教程系列**
   - [x] **Qwen4-35B-A3B（NVFP4 / FP8）**：混合注意力稀疏 MoE 多模态旗舰架构
   - [ ] **Alpamayo2-Edge（2.65B VLA）**：SigLIP2 + Cosmos3-Edge + Flow-Matching Action Expert 自动驾驶规划架构
   - [ ] **Qwen3.8-27B（NVFP4 / FP8）**：64 层 GDN + GQA 稠密混合架构与 DSpine 投机解码
   - [ ] **Qwen3-VL-8B（FP16）**：纯 GQA 视觉语言基座与 DeepStack 特征注入
2. **引擎与多后端算子库系列**（规划中）：四层多后端算子库、声明式 YAML 图编译与常驻 CUDA Graph、投机解码与混合 Prefix Cache、Web Workbench 与 5 维质量/性能评估体系。
