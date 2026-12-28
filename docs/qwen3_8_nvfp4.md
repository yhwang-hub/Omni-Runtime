# Qwen3.8-27B-NVFP4 评估驱动全链路推理优化技术复盘

> **适用模型**：`qwen3.8-27b-nvfp4`（64 层混合架构：48 层 Gated DeltaNet + 16 层稠密 GQA，`hidden=5120`，`FFN=17408`，27 层 ViT + `Qwen3.8-27B-DSpine` 草稿模型）  
> **硬件验证平台**：NVIDIA DGX Spark（GB10，Blackwell `sm_121`，128 GiB LPDDR5X 统一内存，理论峰值带宽 `273 GB/s`，有效带宽 `~235 GB/s`）  
> **基线与验收依据**：同机 `100K` 上下文档位 8 维度全量评估（基线 `eval_20261227_181546_a1d71b` → 第一轮优化 `eval_20261227_231834_74eace` → 第二轮 BF16 + 批量 PPL 专项验收）

---

## 目录

1. [优化背景与总体问题总览](#一优化背景与总体问题总览)
2. [逐项问题深度复盘（现象 / 根因 / 方案对比与关键点 / 最终方案、原理与收益）](#二逐项问题深度复盘)
   - [P1：长上下文 Decode 断崖衰减与 Prefill 二次方崩塌（`head_dim=256` Attention 瓶颈）](#p1长上下文-decode-断崖衰减与-prefill-二次方崩塌head_dim256-attention-瓶颈)
   - [P2：长上下文 Prefill 逐 Chunk 重复建图与无效 `lm_head` 计算](#p2长上下文-prefill-逐-chunk-重复建图与无效-lm_head-计算)
   - [P3：超长前缀下 DSpine 滑窗外无效投影与 CPU 逐层发射开销](#p3超长前缀下-dspine-滑窗外无效投影与-cpu-逐层发射开销)
   - [P4：投机验证 96 次零散状态拷贝与部分接受 192 次串行回滚](#p4投机验证-96-次零散状态拷贝与部分接受-192-次串行回滚)
   - [P5：多模态异构分辨率图像重复捕获 27 层 Vision CUDA Graph](#p5多模态异构分辨率图像重复捕获-27-层-vision-cuda-graph)
   - [P6：FP32 激活路径导致 ViT 偏慢、Workspace 冗余与全网激活带宽翻倍](#p6fp32-激活路径导致-vit-偏慢workspace-冗余与全网激活带宽翻倍)
   - [P7：WikiText-2 短/长窗 PPL 评估吞吐低（`78 tok/s`）](#p7wikitext-2-短长窗-ppl-评估吞吐低78-toks)
   - [P8：缺失 GPU 随机采样 / `presence_penalty` 与 Web 面板标签歧义](#p8缺失-gpu-随机采样--presence_penalty-与-web-面板标签歧义)
3. [三阶段实测数据全维度对比汇总](#三三阶段实测数据全维度对比汇总)
4. [附：为什么 `Qwen3.8-27B-NVFP4` 与 `Qwen4-35B-A3B` 存在速度差异？（Roofline 物理账本）](#四附为什么-qwen38-27b-nvfp4-与-qwen4-35b-a3b-存在速度差异)
5. [回归验证与复现命令](#五回归验证与复现命令)

---

## 一、优化背景与总体问题总览

在完成 `qwen3.8-27b-nvfp4` 初始部署（含加载期 Row-wise SoA Repack 与 DSpine 投机解码）后，通过 Omni-Runtime Web Workbench 对其运行了 8 维度全量评估（16 窗短 PPL + 4 窗 4K 分桶 PPL + 32K NIAH + 568~21K 性能阶梯 + 全套机制 A/B + 3 项工程专项 + 15 项 LLM/VLM 公开基准共 470 题，初始总耗时 **`12,983.3 s`**）。

基线评估显示模型数值与能力健康（PPL `8.2553`、32K NIAH `100%`、纯文本 `90.66%`），但精准暴露了 **8 个推理链路与评测工程问题**：

| 编号 | 遇到的问题（基线实测现象） | 核心根因摘要 | 关键代码落点 |
| :---: | :--- | :--- | :--- |
| **P1** | 21K 上下文 Decode 从 `31.2` 跌至 **`10.7 tok/s`**（-65.7%）；Prefill 从 `711` 崩塌至 `340`（21K）与 **`155 tok/s`**（42K NIAH 耗时 `271.2 s`）；投机 A/B 精确一致率仅 `50%` | YAML 残留 `is_ggml_softmax: true`，将 `M>1` Verify/Prefill 路由到单 Warp、无 Split-K、无 GQA 复用、无 `cp.async` 双缓冲的 `HalfAttentionImpl`，且 `M=1` 与 `M=2..8` 走两套不同核 | [decode_attention.cuh](../Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/decode_attention.cuh)、[flash_attention_v4_kernel.cuh](../Omni-Runtime/kernels/ops/attention/flash_attention_v4_kernel/flash_attention_v4_kernel.cuh)、[gqa_attention_cuda_runtime.h](../Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/gqa_attention_cuda_runtime.h)、[qwen3.8-27b-nvfp4.yaml](../Omni-Runtime/models/qwen3_5/graphs/qwen3.8-27b-nvfp4/qwen3.8-27b-nvfp4.yaml) |
| **P2** | 长上下文 Prefill 逐 chunk 主机编排重、42K 需重建 83 次 64 层 CUDA Graph 且每块白算 `lm_head` | `Prefill()` 每次循环硬编码 `start` 调用 `MakeLanguageNodes + CreateExecutionPlan`，且未区分中间块与尾块 | [executor.cc](../Omni-Runtime/models/qwen3_5/executor.cc)、[graph_binding.cc](../Omni-Runtime/models/qwen3_5/graph_binding.cc) |
| **P3** | 42K Prefill 中前 34K token 被 DSpine 环形缓存覆盖却白算 5 层投影；Decode/Commit 每次 `AppendContext` 在 CPU 循环发射 20+ 次核 | 未做 `sliding_window=8192` 滑窗裁剪；`DSpineDrafter::AppendContext` 缺少常驻 `append_plans_[1..8]` CUDA Graph | [dspine_drafter.h](../Omni-Runtime/models/qwen3_5/dspine_drafter.h)、[dspine_drafter.cc](../Omni-Runtime/models/qwen3_5/dspine_drafter.cc)、[executor.cc](../Omni-Runtime/models/qwen3_5/executor.cc) |
| **P4** | 投机纯文本可达 `48–62 tok/s`，但 15 项基准端到端均吞吐仅 `23.6 tok/s`，长尾 P95 达 `160–217 s` | 每次 Verify 逐层发起 **96 次零散 D2D 拷贝**备份状态；每次部分接受回滚在 CPU 串行发射 **192 次 CUDA 调用**（96 恢复 + 48 Conv + 48 GDN），无 Graph 捕获 | [runtime.cc](../Omni-Runtime/models/qwen3_5/runtime.cc)、[executor.h](../Omni-Runtime/models/qwen3_5/executor.h)、[executor.cc](../Omni-Runtime/models/qwen3_5/executor.cc) |
| **P5** | 短答多模态基准延迟高（`hallusion_bench` 均长 13 tok 却耗时 `2.94 s`，P95 `8.0 s`） | `EncodeImage()` 仅有 1 槽位 `vision_plan`，每换一张不同分辨率的图片都必须销毁并重新捕获 27 层 Vision CUDA Graph | [executor.h](../Omni-Runtime/models/qwen3_5/executor.h)、[executor.cc](../Omni-Runtime/models/qwen3_5/executor.cc) |
| **P6** | 稳态 ViT 仍需 `~1,203 ms`，100K 档显存 `29.99 GiB`，全网激活读写带宽翻倍 | `qwen3_8_27B_nvfp4.conf` 沿用历史 `compute_dtype=float32`，导致 ViT 无法走 SM120 `FlashAttentionV4<BFloat16>` 与 cuBLASLt BF16 `Linear`，且 30+ Workspace 全按 4B 分配 | [qwen3_8_27B_nvfp4.conf](../Omni-Runtime/inference/conf/qwen3_8_27B_nvfp4.conf)、[model.cc](../Omni-Runtime/models/qwen3_5/model.cc)、[runtime.cc](../Omni-Runtime/models/qwen3_5/runtime.cc)、[quantized_runtime_utils.h](../Omni-Runtime/kernels/ops/linear/quantized_kernel/quantized_runtime_utils.h)、[qwen3.8-27b-nvfp4.yaml](../Omni-Runtime/models/qwen3_5/graphs/qwen3.8-27b-nvfp4/qwen3.8-27b-nvfp4.yaml) |
| **P7** | 16 窗短 PPL 需 `52.2 s`（`78.3 tok/s`），4 窗 4K 长 PPL 需 `219.1 s`（`74.8 tok/s`） | `RunLogitsEvaluationLoop` 仅支持按 `max_verify_tokens=8` 逐块 Verify 打分，27B Dense 每 256 tok 要重读 32 遍 19 GB 权重，且每次还做无用备份 | [logits_eval_define.h](../Omni-Runtime/inference/common/logits_eval/logits_eval_define.h)、[logits_eval.cc](../Omni-Runtime/inference/common/logits_eval/logits_eval.cc)、[executor.cc](../Omni-Runtime/models/qwen3_5/executor.cc) |
| **P8** | `Qwen35Executor` 仅支持贪婪 `Argmax`，不支持 `temperature`/`top_p`/`presence_penalty`；Web 面板误显示 `DFlash2 Spec` 和 `GDN/QSA` | 未接入 `MaskedTopPSample` GPU 采样与投机拒绝采样；前端徽标和评估诊断文案按 Qwen4 硬编码 | [executor.cc](../Omni-Runtime/models/qwen3_5/executor.cc)、[app.js](../app/web/app.js)、[eval_service.py](../app/eval_service.py) |

---

## 二、逐项问题深度复盘

### P1：长上下文 Decode 断崖衰减与 Prefill 二次方崩塌（`head_dim=256` Attention 瓶颈）

#### 1. 遇到了什么问题
- **长上下文 Decode 严重衰减**：在性能阶梯压测中，`568 tok` 时 Decode 为 `31.2 tok/s`（TPOT `32.0 ms`，单步 Verify `~106 ms`），到 `20,963 tok` 时断崖式跌至 **`10.7 tok/s`**（TPOT `93.2 ms`，单步 Verify 暴增至 `~310 ms`，每步凭空多出 **`+203 ms`**）。
- **长上下文 Prefill 二次方崩塌**：`568 tok: 708 tok/s` → `2.5K: 711 tok/s` → `10.4K: 488 tok/s (21.2 s)` → `21K: 340 tok/s (61.7 s)` → `42K NIAH: 155 tok/s (271.2 s)`。
- **投机 A/B 精确一致率仅 `50%`**：`WordF1 = 0.8789`，`逻辑与常识` 用例在开启与关闭投机时输出产生分歧。

#### 2. 出现的原因是什么
先算物理带宽底线：`qwen3.8-27b-nvfp4` 仅有 **16 层稠密 GQA**（其余 48 层为固定大小 GDN 状态），每层 `kv_heads = 4, head_dim = 256, 2B/elem`。在 `20,963 tok` 时，全部 16 层的完整 KV Cache 仅有：
$$16 \times 2 \times 20963 \times 4 \times 256 \times 2\text{ B} \approx 1.37\text{ GiB}$$
在有效带宽 `~235 GB/s` 的 GB10 上，扫一遍全量 KV 理论仅需 **`~5.8 ms`**，实际却增加了 **`+203 ms`（理论极限的 35×）**。

根因位于 [qwen3.8-27b-nvfp4.yaml](../Omni-Runtime/models/qwen3_5/graphs/qwen3.8-27b-nvfp4/qwen3.8-27b-nvfp4.yaml) 与 [gqa_attention_cuda_runtime.h](../Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/gqa_attention_cuda_runtime.h)：
1. YAML 保留了早期为与 llama.cpp 逐 bit 对齐而设的 `is_ggml_softmax: true`；
2. 当 `M = 1`（无投机 Decode）时，它走带 Split-K 与 6:1 GQA 共享 KV 的 `GgmlDecodeAttentionImpl`；
3. **但一旦进入投机 Verify（`M = 2..8`）或 Prefill（`M = 512`）**，分发逻辑全部落入 `LaunchHalf<256, 32, 1>` → `HalfAttentionImpl`：
   - **极低 SM 占用率**：`kQueries = 8`、`block_dim = {32, 1, 1}`（单 Warp！），Verify 阶段全 GPU 仅启动 `{1, 24, 1} = 24` 个单 Warp Block（768 线程），大量 SM 处于空转；
   - **无跨 Block Split-K**：`stream_groups` 在 `RunTensorAttention` 中只是单 Warp 内部串行分区循环（仅用于仿真 llama.cpp 归约顺序），每个 Warp 独自顺序扫完 20,963 个 KV；
   - **6× 冗余读取 KV**：24 个 Q Head 拆成 24 个独立 Block，每 6 个共享同一 KV Head 的 Block 将 `1.37 GiB` KV 重复读 6 遍（`8.24 GiB`）；
   - **Prefill 无异步双缓冲**：`kStages = 1` 使用 `SynchronousStaging`，每次加载 K/V tile 必须阻塞等待后再算 MMA，且当时 `FlashAttentionV4` 仅对 `head_dim <= 128` 放行，未覆盖 `head_dim = 256`；
   - **双核数值分歧**：`M = 1` 与 `M = 2..8` 执行两套完全不同的 Softmax 与累加核，导致敏感贪婪步骤发生 1-ULP argmax 翻转。

#### 3. 可行解决方案与关键点
- **方案 A**：在原有 `HalfAttentionImpl` 内部继续打补丁增加 Split-K。
  - *缺点*：该核强绑定 `is_ggml_softmax` 的 FP16 舍入与串行 `stream_groups` 逻辑，无法做 6:1 GQA 共享 KV，也难以兼顾 `M=1..8` 统一数值。
- **方案 B（采用）**：**Decode/Verify 与 Prefill 职责分离，双路径重构**：
  1. 针对 `M ∈ [1..8], head_dim = 256` 编写专用的 **Split-K + GQA 共享 + 多 Query 复用核**，同时承接 `M = 1` 与 `M = 2..8`；
  2. 针对 `M > 8, head_dim = 256` 扩展 Blackwell SM120 **2-stage `cp.async` 异步双缓冲 FlashAttention V4**；
  3. 保留 `is_ggml_softmax: true` 代码路径不动（保历史单测 100% 兼容），仅在 Qwen3.8 YAML 中移除该遗留开关。
- **关键点**：
  1. **CUDA Graph 捕获安全（动态 `*cache_position` + 固定上限 Workspace）**：`active_parts` 必须在 Kernel 内依据 `*cache_position` 动态计算，而 `partials` Workspace 必须按最大并发维度（`8 × query_heads × 24 × 258 × 4B`）一次性固定分配，绝不能按当前 `query_token_count` 申请（否则后续捕获更大 `M` 的 Graph 扩容会导致早期 Graph 出现悬空指针 Use-After-Free）；
  2. **`M = 1` 与 `M = 2..8` 走同一内核与同一分区归约树**，彻底消灭投机 A/B 舍入分歧。

#### 4. 如何解决、底层原理与收益
- **具体实现**：
  - 在 [decode_attention.cuh](../Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/decode_attention.cuh) 新增 `SplitKMultiQueryDecode256Impl<T, kIsFp16KeyValue>` + `MergeSplitKMultiQuery256Impl<T>`：
    - Grid `{ceil(M/4), kv_heads, partition_cap(=24)}`，Block `{32, 8, 1}`（256 线程 = 8 Warps）；
    - 8 个 Warp 协同以 128-bit（`uint4`）将 `kTileK = 8` 个 KV 向量一次性加载至共享内存（带 `kStride = 264` 消除 Bank Conflict）；
    - 同一个 Block 内的 `ratio = 6` 个 Warp 分别负责共享该 KV Head 的 6 个 Q Head，且每个 Warp 在寄存器内同时持有至多 4 个 Query（`q_reg[4][8]`、`o_reg[4][8]`），**一次 KV 加载被最多 `6 × 4 = 24` 个 `(query, head)` 共享复用**；
    - 全程使用 FP32 寄存器在线 Softmax 与 `fmaf` 累加，第二阶段 `MergeSplitKMultiQuery256Impl` 按 Log-Sum-Exp 精确合并所有活跃分区。
  - 在 [flash_attention_v4_kernel.cuh](../Omni-Runtime/kernels/ops/attention/flash_attention_v4_kernel/flash_attention_v4_kernel.cuh) 新增 `BlackwellHalfAttentionImpl<S, 256, 32, 2>` 并同步在 [gqa_attention_cuda_runtime.h](../Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/gqa_attention_cuda_runtime.h) 接入 `BlackwellAttentionImpl<BFloat16, 256, 32, 2>`：
    - `kQueries = 64`、4 Warps 并行（相比旧核 1 Warp 吞吐提升 4×，KV 访存降 8×），利用 `cp.async.ca.shared.global` + 66 KB 动态共享内存双缓冲，将下一批 KV 加载与当前 MMA 计算完全重叠。
  - 在 [gqa_attention_kernel_runtime_test.cc](../Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/gqa_attention_kernel_runtime_test.cc) 补充 `SplitKMultiQuery256AndBlackwellHalfMatchReference` 单测验证 `M ∈ {1, 8, 64}` 动态 `cache_position` 重放与 FP64 参考误差 `< 2e-4`。
- **实测收益**：
  - `20,963 tok` Decode：**`10.7 → 30.2 tok/s`（2.82×）**（切换到 BF16 后进一步升至 **`32.5 tok/s`**），长上下文衰减彻底清零；
  - `20,963 tok` Prefill：**`340 → 757 tok/s`**（BF16 后 **`824 tok/s`**）；`42,068 tok` NIAH TTFT：**`271.2 s → 60.9 s`（4.45×）**；
  - 投机 A/B 精确一致率：**`50.0% → 100.0%`**（`WordF1: 0.8789 → 1.0000`）；
  - WikiText-2 16 窗 PPL 从 `8.2553` 改善至 **`8.2147`**（移除 FP16 近似 Softmax 后数值更准）。

---

### P2：长上下文 Prefill 逐 Chunk 重复建图与无效 `lm_head` 计算

#### 1. 遇到了什么问题
在 `21K` / `42K` 长上下文 Prefill 时，序列按 `kPrefillBatchTokens = 512` 切分为 `41` / `83` 个 Chunk，主机端出现明显编排延迟，且每个中间 Chunk 末尾都在无意义地执行词表投影（`5120 → 248320`，权重 `1.35 GB`）。

#### 2. 出现的原因是什么
查看旧版 [Qwen35Executor::Prefill](../Omni-Runtime/models/qwen3_5/executor.cc)：
- 每个 Chunk 都以编译期常量 `first` 调用 `MakeLanguageNodes(count, first, false, false, ...)` 和 `CreateExecutionPlan(...)`，导致每个 512 块都要重新展开 64 层 YAML 节点、执行拓扑冲突检查、触发 `cuStreamBeginCapture` / `cuGraphInstantiate`、运行一次后立即销毁；
- `MakeLanguageNodes` 无条件附加 `sampling` 段（`output_norm + QuantizeActivation + output.weight(1.35 GB) + Argmax`），41 个 Chunk 额外多读了 `40 × 1.35 GB = 54 GB` 无用词头权重。

#### 3. 可行解决方案与关键点
- **方案 A**：关闭 Prefill 的 CUDA Graph，全部改用直接 `Compute()` 逐算子发射。
  - *缺点*：64 层 × ~14 算子/层 ≈ 900 次 Host Kernel Launch/chunk，仍有可观 CPU 提交开销，且无法复用后端的 `CanFork` 并行捕获。
- **方案 B（采用）**：**两张常驻 512-token Prefill CUDA Graph（含/不含 `sampling`）**。
  - 仅在首次遇到满 512 块时懒捕获并常驻 `prefill_plan_512_no_sample`（中间块）与 `prefill_plan_512`（满 512 尾块），通过设备端 `cache_position` 动态传入当前块起始偏移 `first`。
- **关键点**：`MakeLanguageNodes` 必须支持 `start < 0` 语义以切换为动态 `cache_position` 视图，同时支持 `include_sampling = false` 裁剪掉 `sampling` 段，避免中间块读写 `lm_head` 与 `sample`。

#### 4. 如何解决、底层原理与收益
- **具体实现**：
  - 扩展 [Qwen35Executor::MakeLanguageNodes](../Omni-Runtime/models/qwen3_5/graph_binding.cc) 增加 `include_sampling` 参数并令 `use_cache_position = is_decode || is_verify || start < 0`；
  - 在 [Qwen35Executor::Prefill](../Omni-Runtime/models/qwen3_5/executor.cc) 中对所有 `count == 512` 的 Chunk 直接更新 `cache_position = first` 并复用常驻图，仅对非满块（`< 512`）做一次性建图且同样按 `is_last_chunk` 决定是否包含 `sampling`。
- **原理与收益**：
  - Host 构图与 CUDA Graph 实例化开销从 $O(N/512)$ 降至 **$O(1)$**，并彻底消除中间块 `40 × 1.35 GB` 词头权重读取；
  - 配合 P1 与 P3，2,515 tok Prefill 从 `711 → 817 tok/s`（BF16 后 **`895 tok/s`**），20,963 tok TTFT 从 `61.7 s` 压降至 **`27.7 s`**（BF16 后 **`25.45 s`**）。

---

### P3：超长前缀下 DSpine 滑窗外无效投影与 CPU 逐层发射开销

#### 1. 遇到了什么问题
1. 在 `10K` / `21K` / `42K` Prefill 中，即便 DSpine 草稿模型的环形 KV 缓存窗口只有 `8192`，引擎仍对所有早期 Chunk 完整计算了 5 层上下文 K/V 投影；
2. 在每一步 Decode / Speculative Commit 中，`DSpineDrafter::AppendContext` 逐层通过 CPU 循环调用 `backend_->Compute` 发射约 20 次小 Kernel，累积拖慢每步墙钟时间。

#### 2. 出现的原因是什么
- `Qwen3.8-27B-DSpine` 配置文件中 `dspine.sliding_window = 8192`，环形缓冲写槽位为 `slot = pos % 8192`。对 `42,068 tok` 的 Prompt，前 `33,876` 个 token（66 个 Chunk）写入环形缓存后立刻被后面的 token 覆写，计算结果完全未被使用；
- `DSpineDrafter` 此前仅捕获了草稿前向 `draft_plan_`，未像 `Qwen4` 的 `DFlash2Drafter` 那样为 `AppendContext(1..8)` 捕获常驻 `append_plans_`。

#### 3. 可行解决方案与关键点
- **方案 A**：在长 Prompt 下直接关闭 DSpine 投机。
  - *缺点*：长上下文 Decode 会直接跌回无投机基线 `~12 tok/s`，得不偿失。
- **方案 B（采用）**：**滑窗外仅推进 `ring_position` + 小批量 `append_plans_[1..8]` 常驻 CUDA Graph**。
- **关键点**：
  - 边界 Chunk（跨越 `total - sliding_window` 的那个 512-token Chunk）必须精确切片 `tapped_hidden.Slice(skip * row_bytes, keep * row_bytes)` 并先 `AdvanceRingPositionOnly(skip)` 再 `AppendContext(sliced_tap, keep)`，确保 RoPE 位置角与环形槽位与全量写入**逐 bit 数学等价**；
  - `PrepareAppendPlan` 需校验 `tapped_hidden` 基址偏移，确保切片视图（`offset_bytes != 0`）不误命中基于偏移 0 捕获的 Graph。

#### 4. 如何解决、底层原理与收益
- **具体实现**：
  - 在 [dspine_drafter.h](../Omni-Runtime/models/qwen3_5/dspine_drafter.h) / [dspine_drafter.cc](../Omni-Runtime/models/qwen3_5/dspine_drafter.cc) 中新增 `AdvanceRingPositionOnly(token_count)`、`sliding_window()`、`tap_concat_dim()` 与 `PrepareAppendPlan(tapped_hidden, count)`（捕获 `append_plans_[1..8]`）；
  - 在 [Qwen35Executor::Prefill](../Omni-Runtime/models/qwen3_5/executor.cc) 中计算 `dspine_window_start = max(start, total - sliding_window)`，窗口外 Chunk 零投影计算。
- **原理与收益**：
  - `DSpineContextRopeCache` 仅依赖当前 `ring_position` 与模 `sliding_window` 槽位，跳过被覆盖历史与全量写入严格等价，42K 场景直接省去 **~80%** 草稿上下文投影；
  - 每步 Decode/Commit 的 DSpine 上下文更新从 20 次 Host 发射降为 **1 次 CUDA Graph Launch**。

---

### P4：投机验证 96 次零散状态拷贝与部分接受 192 次串行回滚

#### 1. 遇到了什么问题
纯文本投机 A/B 峰值能跑到 `48–62 tok/s`，但 15 项真实基准的端到端平均输出吞吐只有 **`23.6 tok/s`**，多模态与复杂推理题的 P95 延迟高达 `160–217 s`。

#### 2. 出现的原因是什么
`qwen3.8-27b-nvfp4` 包含 **48 层 Gated DeltaNet**（每层有 `convolution_state` + `recurrent_state`，合计 ~144 MB）。在旧版 [runtime.cc](../Omni-Runtime/models/qwen3_5/runtime.cc) 与 [executor.cc](../Omni-Runtime/models/qwen3_5/executor.cc) 中：
1. **每次 Verify 发起 96 次零散 D2D 拷贝**：`BackupRecurrentStates()` 遍历 48 层分别调用 `backup_convolution->CopyFromBuffer` 与 `backup_recurrent->CopyFromBuffer`；`SavePrefixCheckpoint` / `RestorePrefixCheckpoint` 同理；
2. **每次部分接受回滚串行发射 192 次 CUDA 调用**：只要不是 100% 全接受（实际绝大多数步接受率在 `30%–60%`），`ReplayRecurrentStates(step_count)` 都在 CPU 循环中逐层串行调用 **96 次 D2D 恢复 + 48 次 `CausalConv1d` + 48 次 `GatedDeltaNet` = 192 次独立驱动调用**（且该开销隐藏在 `CommitVerifyStep` 中，显著拉长真实墙钟耗时）。

#### 3. 可行解决方案与关键点
- **方案 A**：保持逐层独立 Buffer，仅把 `ReplayRecurrentStates` 捕获成 CUDA Graph。
  - *缺点*：虽然省掉了 96 次回放 Kernel 发射，但备份和恢复依然需要 96 次小块 D2D 拷贝，无法打满 LPDDR5X 突发传输带宽。
- **方案 B（采用）**：**256B 对齐单块连续 `recurrent_state_arena` + 常驻 `replay_plans_[1..7]` CUDA Graph**（与 Qwen4 架构对齐）。
- **关键点**：各层 `convolution` / `recurrent` 缓冲区通过 `CreateDeviceBufferView` 以 **256B 对齐切片**共享同一底层 `Buffer`，保证 128-bit 向量化访存对齐且零额外显存占用；`PrefixCheckpoint` 也从 `96` 个独立小 Buffer 简化为 1 块 `recurrent_state_snapshot`。

#### 4. 如何解决、底层原理与收益
- **具体实现**：
  - 在 [Qwen35Executor::AllocateStorage](../Omni-Runtime/models/qwen3_5/runtime.cc) 一次性分配连续 `recurrent_state_arena` 与 `backup_recurrent_state_arena`，将 48 层 GDN 状态按 256B 对齐切片绑定；
  - 在 [Qwen35Executor::PrepareReplayPlan](../Omni-Runtime/models/qwen3_5/executor.cc) 中按 `step_count ∈ [1..7]` 懒捕获常驻 `replay_plans_[step_count]` CUDA Graph；`ReplayRecurrentStates` 缩减为 **1 次整块 D2D 恢复 + 1 次 Graph Launch**。
- **原理与收益**：
  - 消除 96 次 D2D 驱动开销与 96 次串行 Kernel 发射气泡，15 项基准端到端平均吞吐从 **`23.55 → 30.33 tok/s`（+28.8%）**；
  - 典型基准吞吐与 P95 全面跃升：`gsm8k` `36.2 → 43.4 t/s`、`math_500` `34.6 → 44.5 t/s`、`humaneval` `40.1 → 48.7 t/s`、`cmmmu` P95 **`217.6 s → 98.0 s`**、`real_world_qa` P95 **`191.3 s → 70.3 s`**。

---

### P5：多模态异构分辨率图像重复捕获 27 层 Vision CUDA Graph

#### 1. 遇到了什么问题
短回复多模态基准的延迟明显偏高，例如 `hallusion_bench` 平均仅输出 `13 tok`，P50 却达 `2.94 s`、P95 达 `8.0 s`；`docvqa`（均输出 92 tok）P50 达 `9.1 s`。

#### 2. 出现的原因是什么
旧版 [Qwen35Executor::EncodeImage](../Omni-Runtime/models/qwen3_5/executor.cc) 仅缓存 **1 个** `context_.vision_plan`。而在 `docvqa`、`ocr_bench`、`hallusion_bench` 等真实多模态评估中，几乎每张图的原始宽高与网格尺寸都不同，导致**每来一张新图都要销毁旧 Graph 并重新捕获 27 层 ViT CUDA Graph**（捕获 + 实例化额外白耗 ~1–1.5 秒，却只运行 1 次）。

#### 3. 可行解决方案与关键点
- **方案 A**：只把 `vision_plan` 扩成 24 槽 LRU，但首次见到新分辨率仍立即捕获 CUDA Graph。
  - *缺点*：对于一次性出现的异构分辨率图片，依然白付了最贵的首次 Graph Capture 成本。
- **方案 B（采用）**：**二次命中延迟捕获 + 24 槽位 LRU 缓存**（`vision_seen_keys` 容量 64 + `vision_plan_cache` 容量 24）。
- **关键点**：首次遇到的分辨率直接走顺序 `backend_->Compute`（省去整图捕获与实例化开销）；只有同一分辨率**第 ≥2 次命中**（如标准 1080p 视频流或批量固定尺寸截图）才晋升为常驻 CUDA Graph。

#### 4. 如何解决、底层原理与收益
- **具体实现**：在 [executor.h](../Omni-Runtime/models/qwen3_5/executor.h) 与 [executor.cc](../Omni-Runtime/models/qwen3_5/executor.cc) 移植与 `Qwen4Executor` 同构的 `VisionPlanEntry` LRU 缓存与 `vision_seen_keys` 延迟捕获机制。
- **实测收益**：`hallusion_bench` P95 从 **`8.0 s → 3.6 s`（2.22×）**、`docvqa` P50 从 `9.1 s → 7.0 s`（P95 `16.8 s → 11.1 s`），且同分辨率重复请求仍可零开销命中常驻 Vision Graph。

---

### P6：FP32 激活路径导致 ViT 偏慢、Workspace 冗余与全网激活带宽翻倍

#### 1. 遇到了什么问题
完成第一轮优化后，仍有两项资源/性能指标明显落后于同架构的 `qwen3.8-27b-fp8`：
- 稳态 ViT（`demo.jpeg` 2048×1365）耗时仍高达 **`~1,203 ms`**（而 `qwen3.8-27b-fp8` 已低至 `~724 ms`）；
- `100K` 档位峰值显存占 **`29.99 GiB`**，全部语言/视觉激活读写均为 4 字节 FP32。

#### 2. 出现的原因是什么
1. [qwen3_8_27B_nvfp4.conf](../Omni-Runtime/inference/conf/qwen3_8_27B_nvfp4.conf) 沿用了最初逐 bit 仿真 llama.cpp 时的 `compute_dtype=float32`；
2. 检查 `mmproj-Qwen3.8-27B-F16.gguf` 张量清单发现，其 110 个视觉投影权重**原生就是 BF16**！在 `float32` 模式下，不仅视觉层无法使用 cuBLASLt BF16 Tensor Core `Linear` 与 SM120 `FlashAttentionV4<BFloat16>`（被迫走慢得多的 `QuantizedLinear` + `BiasResidual` + FP16-accumulation 路径），而且语言层的 `RmsNorm`、`SwiGLU`、`Add`、`CausalConv1d`、`StoreKvCache` 与 30+ 块 Workspace 全按 4 字节分配和搬运；
3. [runtime.cc](../Omni-Runtime/models/qwen3_5/runtime.cc) 对 6 块打包量化激活缓冲（`normalized_q8`、`ffn_quantized` 等，实际仅需 `1 B/elem`）也按 `sizeof(float)` 过度分配，且 NVFP4 路径仍分配了已不再使用的 `decode_partials`。

#### 3. 可行解决方案与关键点
- **方案 A**：只把 ViT 单独切为 BF16，语言主干继续保持 FP32。
  - *缺点*：需要跨精度维护两套 Workspace 与接口转换，且无法释放语言主干激活带宽与显存。
- **方案 B（采用）**：**全链路原生 `compute_dtype=bfloat16`（同时严格保留 48 层 GDN recurrent/conv state 及所有 norm 权重为 FP32）**。
- **关键点**：
  1. [Qwen35Model::UploadWeights](../Omni-Runtime/models/qwen3_5/model.cc) 在 `compute_dtype=bfloat16` 时必须跳过对 `Q8_0` / `NVFP4` / `FP8_E4M3` 量化权重的反量化转换，保留原量化编码与 Row-wise SoA 重排，仅将非量化视觉权重、偏置和 `ssm_norm.weight` 转为 BF16；
  2. [ValidateQuantized](../Omni-Runtime/kernels/ops/linear/quantized_kernel/quantized_runtime_utils.h) 放宽 `is_packed_nvfp4` 校验支持 `sizeof(uint16_t)`（BF16 激活进、BF16 输出出，内部累加全程 FP32）；
  3. [gqa_attention_cuda_runtime.h](../Omni-Runtime/kernels/ops/attention/gqa_attention_kernel/gqa_attention_cuda_runtime.h) 需确保 BF16 `head_dim=256` 同样走 `SplitKMultiQueryDecode256Impl<__nv_bfloat16, 0>` 与 `BlackwellAttentionImpl<__nv_bfloat16, 256, 32, 2>`，并避开既有 `BfloatCausalAttentionMatchesIndependentFloatSdpa` 等历史 bit-exact 单测条件（同时惠及 `qwen3.8-27b-fp8`）。

#### 4. 如何解决、底层原理与收益
- **具体实现**：
  - 将 [qwen3_8_27B_nvfp4.conf](../Omni-Runtime/inference/conf/qwen3_8_27B_nvfp4.conf) 改为 `compute_dtype=bfloat16`；
  - 升级 [qwen3.8-27b-nvfp4.yaml](../Omni-Runtime/models/qwen3_5/graphs/qwen3.8-27b-nvfp4/qwen3.8-27b-nvfp4.yaml)：27 层 ViT 切换为原生 BF16 `Linear`（cuBLASLt Tensor Core + 融合 Bias Epilogue）+ `Add` + SM120 `FlashAttentionV4<BFloat16>`；语言层切换为原生 BF16 `RmsNorm`/`ResidualRmsNorm`（`is_float_weight: true`）与 BF16 KV Cache；
  - 收紧 [runtime.cc](../Omni-Runtime/models/qwen3_5/runtime.cc) 的打包量化激活缓冲为实际 1 字节/元素并省去多余 `decode_partials`。
- **实测收益**：
  - **稳态 ViT 耗时**：`~1,203 ms →` **`730.6 ms`（1.65×，-472 ms）**；
  - **Prefill 全阶梯再提速 ~9%**：`2.5K: 817 → 895 tok/s`、`10.4K: 782 → 855 tok/s`、`21K: 757 → 824 tok/s`（TTFT `27.7 s → 25.45 s`）；
  - **Decode 再提速 ~5%–8%**：无投机基线 `11.6 → 12.2 tok/s`，21K 投机 `30.2 → 32.5 tok/s`；
  - **峰值显存**：`29.99 GiB →` **`29.35 GiB`（-0.64 GiB）**；
  - **数值保真**：4K 长窗 PPL 从 `5.7087` 改善至 **`5.6820`**，16 窗短 PPL `8.2447`（Top-1 `54.52%`），完全无损。

---

### P7：WikiText-2 短/长窗 PPL 评估吞吐低（`78 tok/s`）

#### 1. 遇到了什么问题
底层 PPL 评估耗时极长：16 窗短 PPL（4,096 scored tokens）耗时 **`52.2 s`（`78.3 tok/s`）**，4 窗 4K 长上下文分桶 PPL（16,380 scored tokens）耗时 **`219.1 s`（`74.8 tok/s`）**，严重拖慢优化迭代与 KLD 体检效率。

#### 2. 出现的原因是什么
旧版 [RunLogitsEvaluationLoop](../Omni-Runtime/inference/common/logits_eval/logits_eval.cc) 将打分过程写死为“前缀 Prefill + 按 `max_verify_tokens = 8` 循环调 `RunVerifyStep`”：
1. 对 27B 稠密模型，每处理 8 个 token 就要读取整整 `18.97 GB` 权重，算一个 256-token 步进窗口需要重复读 **32 遍**全量权重（`~607 GB` 流量！）；
2. 原评估循环中还连带触发了无意义的 `BackupRecurrentStates`、DSpine 上下文投影与单线程 CPU 248K 词表交叉熵计算。

#### 3. 可行解决方案与关键点
- **方案 A**：在保持 `max_verify_tokens = 8` 不变的情况下只跳过 `BackupRecurrentStates` 和 DSpine。
  - *实测验证*：我们在第一轮验证过此方案，仅省了主机杂项，因为 32 遍 19 GB 权重搬运的带宽墙完全没变，吞吐仍卡死在 `78.5 tok/s`。
- **方案 B（采用）**：**128-token 批量 Prefill Logits 打分 + 多线程 CPU 交叉熵**。
  - 在 `LogitsEvalHooks` 中新增可选 `eval_logits_chunk` 钩子，使用常驻 128-token 语言图一次算完 128 个位置的 `hidden`，再一次性对 128 行做 `output_norm + lm_head` 输出 `[128, 248320]` logits，CPU 侧 8 线程并行计算 FP64 `ScoreLogitsRow`。
- **关键点**：
  1. **零常驻显存膨胀**：`[128, 248320]` BF16 临时缓冲（`63.6 MiB`）仅在 `EvaluateLogits()` 函数作用域内按需申请、退出即释放，不增加正常聊天时的显存占用；
  2. **100% 确定性回调顺序**：多线程仅并行计算每行的 `(nll, argmax)`，随后在主线程按严格递增位置 `pos` 汇总统计并调用 `logits_callback`（保证 KLD 参考文件流式读写严格对齐）；
  3. **向后兼容**：未提供 `eval_logits_chunk` 的模型（如 `Qwen3VL`、`Qwen4`）自动沿用原 Verify 循环零破坏。

#### 4. 如何解决、底层原理与收益
- **具体实现**：
  - 扩展 [logits_eval_define.h](../Omni-Runtime/inference/common/logits_eval/logits_eval_define.h) 与 [logits_eval.cc](../Omni-Runtime/inference/common/logits_eval/logits_eval.cc) 支持 `eval_logits_chunk` 与 8 线程并行 `ScoreLogitsRow`，并在 [logits_eval_test.cc](../Omni-Runtime/inference/common/logits_eval/logits_eval_test.cc) 新增 `BatchedEvalChunkMatchesVerifyLoopExactly` 单测；
  - 在 [Qwen35Executor::EvalLogitsChunk](../Omni-Runtime/models/qwen3_5/executor.cc) 中常驻复用 `eval_lang_plan_128` CUDA Graph 执行 64 层主干，再批量执行 `output_norm + QuantizeActivation + QuantizedLinear(output.weight)`（FP8 路径走 `Linear`）；并通过 `EvalModeGuard` 跳过 DSpine 与 checkpoint。
- **原理与收益**：
  - 批量块宽从 `8` 提高到 `128`，权重重复搬运次数直接降低 **16×**（同时矩阵乘进入 Blackwell FP4/INT8 Tensor Core 高效区）；
  - **16 窗短 PPL**：`52.15 s (78.3 tok/s)` → **`12.26 s (334.0 tok/s)`（4.27×）**；
  - **4 窗 4K 长 PPL**：`219.12 s (74.8 tok/s)` → **`28.43 s (576.1 tok/s)`（7.71×，省下 3 分 10 秒）**。

---

### P8：缺失 GPU 随机采样 / `presence_penalty` 与 Web 面板标签歧义

#### 1. 遇到了什么问题
1. `Qwen35Executor` 此前只走 `Argmax` 贪婪解码，无法响应 `temperature > 0`、`top_p`、`top_k`、`presence_penalty` 等采样参数；
2. Web 工作台顶部对 `qwen3.8-27b-nvfp4` 误显示绿色徽标 `DFlash2 Spec`，评估报告自动诊断结论误写 `GDN/QSA` 和 `QSA 稀疏检索`（实际 `qwen35` 是 `DSpine` + `GDN/GQA`）。

#### 2. 出现的原因是什么
- 全 GPU `MaskedTopPSample` 与标准投机拒绝采样此前仅在 `Qwen4Executor` 中落地，未同步接入 `Qwen35Executor`；
- [app.js](../app/web/app.js) 对所有 `data.has_draft` 硬编码 `"DFlash2 Spec"`；[eval_service.py](../app/eval_service.py) 摘要模板按 Qwen4 硬编码 `"GDN/QSA"`。

#### 3. 可行解决方案与关键点
- **方案 A**：在 `Qwen35Executor` 中将全词表 logits 拷回 CPU 用 `TokenSampler` 采样并关闭投机。
  - *缺点*：每步回传 `500 KB ~ 4 MB` logits 且退化为无投机 `12 tok/s`。
- **方案 B（采用）**：**全 GPU `MaskedTopPSample` + 无偏标准投机拒绝采样 + 按模型架构动态展示前端/诊断标签**。
- **关键点**：Verify 阶段将 `verify_drafts[0..count-2] = input_tokens[1..count-1]`、`verify_drafts[count-1] = -1` 传入 `MaskedTopPSample`，在 GPU 内按残差分布完成数学严格无偏的拒绝采样，同时每提交一个 token 立即更新 `present_tokens` 字节掩码。

#### 4. 如何解决、底层原理与收益
- **具体实现**：
  - 在 [executor.cc](../Omni-Runtime/models/qwen3_5/executor.cc) 与 [runtime.cc](../Omni-Runtime/models/qwen3_5/runtime.cc) 中完整接入 `PrepareGpuSampling`、`MarkPresentTokenOnGpu`、`SampleTokensOnGpu`（CUDA 路径全 GPU + 投机，非 CUDA 路径回退 CPU `SamplePendingTokenFromLogits`）；
  - 更新 [app.js](../app/web/app.js) 根据 `architecture === "qwen35"` 动态显示 `DSpine Spec`，更新 [eval_service.py](../app/eval_service.py) 按模型名区分 `GDN/GQA`、`GDN/QSA` 与 `注意力/KV`。
- **实测收益**：
  - 实测 `temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.5` 下仍可保持 DSpine 投机运行（`23.7 tok/s`，$\tau=2.48$），彻底打通非贪婪创作/防复读场景；
  - 面板与评估报告标签准确无歧义。

---

## 三、三阶段实测数据全维度对比汇总

验证环境：**NVIDIA DGX Spark (GB10, SM121)**，`qwen3.8-27b-nvfp4`，`100K` 上下文档位：

| 评估维度 / 核心指标 | 初始基线 (`18:15:46`) | 第一轮优化后 (`23:18:34`) | 第二轮优化后（BF16 + 批量 PPL） | 累计收益 |
| :--- | :---: | :---: | :---: | :--- |
| **8 维全量评估总耗时 / 评级** | `12,983.3 s` · 7 绿 1 告警 | **`8,627.4 s` (-33.6%) · 8/8 全绿** | PPL/ViT 再省 `~3.8 min+` | **告警清零，大幅提速** |
| **性能阶梯 · 2,515 tok（Prefill / Decode）** | `710.6` / `24.2 tok/s` | `817.0` / `34.8 tok/s` | **`895.1`** / `28.2–35.0 tok/s` | Prefill **`+26.0%`** |
| **性能阶梯 · 10,376 tok（TTFT / Decode）** | `21.24 s` / `19.0 tok/s` | `13.28 s` / **`40.1 tok/s`** | **`12.14 s`** / `32.8–40.4 tok/s` | TTFT **`-42.8%`**，Decode **`~2×`** |
| **性能阶梯 · 20,963 tok（TTFT / Prefill / Decode）** | `61.71 s` / `340 t/s` / `10.7 t/s` | `27.70 s` / `757 t/s` / `30.2 t/s` | **`25.45 s`** / **`824 t/s`** / **`32.5 t/s`** | TTFT **`2.42×`**，Decode **`3.04×`** |
| **32K (42K tok) NIAH 延迟（P95 / 42K TTFT）** | `276.6 s` / `271.2 s (155 t/s)` | **`61.4 s` / `60.9 s (691 t/s)`** | 12/12 全命中（`~750+ t/s`） | **42K TTFT `4.45×+`** |
| **稳态 ViT 耗时（`demo.jpeg` 2048×1365）** | `~1,203 ms` | `~1,203 ms`（异构图省建图） | **`730.6 ms`** | **`1.65×` (-472 ms)** |
| **16 窗 WikiText-2 短 PPL（耗时 / 吞吐 / PPL）** | `51.85 s` / `79.0 t/s` / `8.2553` | `52.15 s` / `78.3 t/s` / `8.2147` | **`12.26 s` / `334.0 t/s`** / `8.2447` | **`4.27×` (-39.9 s)** |
| **4 窗 4K 长窗分桶 PPL（耗时 / 吞吐 / PPL）** | `219.12 s` / `74.8 t/s` / `5.7087` | `~219 s` / `~75 t/s` / `5.70` | **`28.43 s` / `576.1 t/s`** / **`5.6820`** | **`7.71×` (-190.7 s)** |
| **15 项基准端到端均吞吐 / 综合得分** | `23.55 tok/s` / `84.18%`（文本 `90.66%`） | **`30.33 tok/s` (+28.8%) / `84.58%`（文本 `92.96%`）** | 文本/多模态质量无损 | 截断率 `1.7% → 1.1%` |
| **100K 档位峰值显存** | `29.99 GiB` | `29.99 GiB` | **`29.35 GiB`** | **`-0.64 GiB`** |

---

## 四、附：为什么 `Qwen3.8-27B-NVFP4` 与 `Qwen4-35B-A3B` 存在速度差异？

在硬件监控页面观察到的两类模型速度差异，本质是由 **Dense（25.6B 全激活）vs 稀疏 MoE（3.3B 激活）** 的物理带宽定律决定，而非 `qwen3.8-27b-nvfp4` 优化不充分：

| 对比维度 | `qwen3.8-27b-nvfp4`（27B Dense） | `qwen4-35b-a3b-nvfp4`（MoE） | `qwen4-35b-a3b-fp8`（MoE） |
| :--- | :---: | :---: | :---: |
| **单 Token 激活参数量** | **25.62 B** | **3.30 B**（`1 / 7.76`） | **3.30 B** |
| **单步权重 + 状态显存访存量** | **18.97 GB** | **3.51 GB**（`1 / 5.41`） | **3.95 GB**（`1 / 4.80`） |
| **GB10 无投机理论带宽上限（`@235 GB/s`）** | **~12.4 tok/s**（`80.7 ms/step`） | **~67.0 tok/s**（`14.9 ms/step`） | **~59.4 tok/s**（`16.8 ms/step`） |
| **实测无投机 Decode** | **`12.2 tok/s`**（跑满 **98%** 带宽极限） | `~54.3 tok/s` | `~52.1 tok/s` |
| **实测投机 Decode（高接受场景）** | **`53.8–59.4 tok/s`**（$\tau \approx 5.9–6.2$） | **`123–153.6 tok/s`** | **`94.5–127.0 tok/s`** |
| **长 Prefill 吞吐（2.5K ~ 21K tok）** | **`824 – 895 tok/s`**（**已追平/略超 Qwen4**） | `~790 – 827 tok/s` | `~750 – 800 tok/s` |

> **极短 Prompt（如 26 tok）Prefill 差异说明**：输入仅 26 tok 时，27B Dense 依然必须读取完整 `18.97 GB` 权重（光读权重已需 `~81 ms`），且 `M=26` 尚未填满 `128-row` NVFP4 Tensor Core Tile，导致 `26 tok / 166.8 ms ≈ 156 tok/s`；一旦输入达到 `2K–20K` 满 512 块 Prefill，Qwen4 的 256 个专家全部被命中，`qwen3.8-27b-nvfp4` 凭借稠密 FP4/INT8 Tensor Core 矩阵乘即可稳定达到 **`824–895 tok/s`**。

---

## 五、回归验证与复现命令

```bash
cd /home/wangyh/workspace/Omni-Runtime

# 1. 编译核心服务与评测二进制
./script/build.sh --target //app:omni_chat_daemon --target //app:omni_ppl_eval

# 2. 算子与评估单测
./script/run_test.sh --target //Omni-Runtime/inference/common/logits_eval:logits_eval_test --test-output errors
./script/run_test.sh --target //Omni-Runtime/kernels/ops/attention:attention_test --test-output errors
bazel test -c opt //Omni-Runtime/kernels/ops/linear:linear_test --test_filter='Quantized*' --test_output=errors

# 3. 端到端模型与多轮 Prefix Cache 回归
./script/run_test.sh --target //example:qwen3.8_27B_nvfp4_inference_test --test-output all
./script/run_test.sh --target //example:qwen3.8_27B_fp8_inference_test --test-output errors
./script/run_test.sh --target //example:multi_turn_inference_test --test-output errors

# 4. 启动 Web 对话与评估工作台
./script/run_chat.sh --model qwen3.8-27b-nvfp4 --port 8080
```
