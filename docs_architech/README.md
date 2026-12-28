# Omni-Runtime 架构与模型深度教程文档工程（`docs_architech`）

欢迎来到 **Omni-Runtime** 新一代系统化技术文档工程。本目录旨在以**“原理直观易懂 + 参数精确对齐 + 公式与源码（PyTorch / C++ CUDA）一一对照 + 图文并茂”**的高标准，重建面向模型架构学习者与底层推理引擎工程师的系列教程。

## 已上线文档

| 分类 | 文档 | 核心内容 |
| --- | --- | --- |
| **模型架构与算子深度教程** | [Qwen4-35B-A3B 模型架构、MoE 原理、全量算子与 GDN+QSA 混合注意力完全指南](./qwen4_35b_a3b_architecture_and_operators_tutorial.md) | 覆盖 `Qwen4-35B-A3B-NVFP4` 与 `Qwen4-35B-A3B-FP8` 双部署路径：HuggingFace 全量配置拆解、MoE 演进与实例工作流、30+ 全量算子公式与 PyTorch/CUDA 双端源码实现、Gated DeltaNet + Qwen Sparse Attention 3:1 混合注意力深度剖析。 |

## 配套高清架构图资产（`images/`）

- [qwen4_official_benchmark_score.png](./images/qwen4_official_benchmark_score.png) — Qwen 官方发布的 Qwen4-35B-A3B 多维度 Benchmark 对比图
- [moe_evolution_and_concept.svg](./images/moe_evolution_and_concept.svg) — 从稠密模型到粗粒度 MoE 再到 Qwen4 细粒度 + 门控共享专家 MoE 的架构演进图
- [qwen4_35b_a3b_full_architecture.svg](./images/qwen4_35b_a3b_full_architecture.svg) — Qwen4-35B-A3B 端到端全景架构图（ViT + 4-way HyperConnection + PLE + 3:1 GDN/QSA + 256-Expert MoE + DFlash2/MTP）
- [qwen4_moe_working_example.svg](./images/qwen4_moe_working_example.svg) — 结合多语义 Token 实例的 Qwen4 MoE 动态路由与三大部署工况（Decode / Verify / Prefill）剖析图
- [qwen4_gdn_qsa_hybrid_architecture.svg](./images/qwen4_gdn_qsa_hybrid_architecture.svg) — Gated DeltaNet + Qwen Sparse Attention 原理与 3:1 混合节奏及 1M 上下文显存实账对比图

## 文档工程建设路线图

1. **已部署模型深度教程系列**
   - [x] **Qwen4-35B-A3B（NVFP4 / FP8）**：混合注意力稀疏 MoE 多模态旗舰架构
   - [ ] **Alpamayo2-Edge（2.65B VLA）**：SigLIP2 + Cosmos3-Edge + Flow-Matching Action Expert 自动驾驶规划架构
   - [ ] **Qwen3.8-27B（NVFP4 / FP8）**：64 层 GDN + GQA 稠密混合架构与 DSpine 投机解码
   - [ ] **Qwen3-VL-8B（FP16）**：纯 GQA 视觉语言基座与 DeepStack 特征注入
2. **引擎与多后端算子库系列**（规划中）：四层多后端算子库、声明式 YAML 图编译与常驻 CUDA Graph、投机解码与混合 Prefix Cache、Web Workbench 与 5 维质量/性能评估体系。
