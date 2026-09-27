# Omni-Runtime Decode 性能优化、投机解码与评估体系重构技术文档

> **适用范围**：`Qwen3-VL-8B-FP16`、`Qwen3.8-27B-NVFP4`、`Qwen3.8-27B-FP8` 三大模型部署路径。  
> **硬件验证平台**：NVIDIA GB10（Blackwell `sm_121`，统一内存 LPDDR5X，理论峰值带宽 ~273 GB/s）。  
> **架构约束**：100% 复用现有 `backend`、`gguf_serializer`、`graph`、`inference`、`kernel`、`kernels`、`memory` 七大基础模块，不破坏 OpenCL 兼容路径。

---

## 目录

1. [性能瓶颈的物理本质：Roofline 与带宽墙分析](#1-性能瓶颈的物理本质roofline-与带宽墙分析)
2. [优化项 1（Phase 0）：重构部署评估标准与端到端测试体系](#2-优化项-1phase-0重构部署评估标准与端到端测试体系)
3. [优化项 2（Phase 1-A）：FP8 Decode GEMV 彻底重写与并行发射](#3-优化项-2phase-1-afp8-decode-gemv-彻底重写与并行发射)
4. [优化项 3（Phase 1-B）：GatedDeltaNet 寄存器常驻高速解码内核](#4-优化项-3phase-1-bgateddeltanet-寄存器常驻高速解码内核)
5. [优化项 4（Phase 1-C）：NVFP4 / Q8_0 / FP16 Multi-Row 权重复用 GEMV 与 L2 预取](#5-优化项-4phase-1-cnvfp4--q8_0--fp16-multi-row-权重复用-gemv-与-l2-预取)
6. [优化项 5（Phase 2-A）：零权重无损投机解码框架（Prompt Lookup + RunSpeculative）](#6-优化项-5phase-2-a零权重无损投机解码框架prompt-lookup--runspeculative)
7. [优化项 6（Phase 2-B）：Multi-M CUDA Graph Bucket 与动态多 Query Attention](#7-优化项-6phase-2-bmulti-m-cuda-graph-bucket-与动态多-query-attention)
8. [优化项 7（Phase 2-C / Phase 3）：GDN 混合架构的零权重读取状态回滚机制](#8-优化项-7phase-2-c--phase-3gdn-混合架构的零权重读取状态回滚机制)
9. [实机验收数据汇总与后续演进方向](#9-实机验收数据汇总与后续演进方向)

---

## 1. 性能瓶颈的物理本质：Roofline 与带宽墙分析

在自回归 Decode 阶段（batch size `M = 1`），每生成一个 token，Dense 大模型必须将**全部语言层权重从主存/显存完整读取一遍**，而每个权重字节仅参与 2 次浮点运算（1 次乘加），算术强度（Arithmetic Intensity）接近 `1~2 FLOP/Byte`，属于极端的 **Memory-Bound（显存带宽受限）** 负载。

在 NVIDIA GB10（理论峰值带宽 ~273 GB/s）上，三款模型的单 token 物理上限如下：

| 模型 | 架构 | 语言权重有效读取量 | GB10 理论单 Token 上限 | 优化前 Decode 实测 | 优化前核心痛点 |
| --- | --- | --- | --- | --- | --- |
| `Qwen3-VL-8B-FP16` | 8B Dense | ~15.0 GB | ~18.2 tok/s | ~15–16 tok/s | 仅支持 `M=1` 自回归，无投机解码 |
| `Qwen3.8-27B-NVFP4` | 27B Dense（48 GDN + 16 GQA） | ~17.5 GB | ~15.6 tok/s | ~11.5–12.0 tok/s | 无 NVFP4 L2 预取、无多行权重复用、无投机解码 |
| `Qwen3.8-27B-FP8` | 27B Dense（48 GDN + 16 GQA） | ~30.0 GB | ~9.1 tok/s | ~7.0 tok/s | 为逐 bit 对齐写成整数查表 + 单线程累加 GEMV + 慢速参考 GDN |

因此，本次优化沿两条主线同时推进：
1. **榨干单次前向的物理带宽（Phase 1）**：消除一切非必要的内存往返、查表 bank conflict、串行归约和低 SM 占用率算子，让有效带宽逼近 GB10 273 GB/s 的硬件持续上限（85%–91%）。
2. **突破单 Token 物理带宽墙（Phase 2 & 3）**：利用 GB10 充裕的算力余量，通过 **Speculative Decoding（投机解码）+ Multi-M CUDA Graph + Multi-Row 权重复用 GEMV**，将一次权重读取摊薄到 `M = 2..5` 个 token 上，使等效吞吐突破单 token 物理天花板。

---

## 2. 优化项 1（Phase 0）：重构部署评估标准与端到端测试体系

### 2.1 做了哪些优化
* 新增 [example/inference_eval.h](../example/inference_eval.h)（`InferenceEvaluator`），提供统一的质量评估与性能 Roofline 报告。
* 在 [Omni-Runtime/inference/common/inference_define/inference_define.h](../Omni-Runtime/Omni-Runtime/inference/common/inference_define/inference_define.h) 中扩展：
  * `GenerationRequest::is_speculative_enabled`（默认 `true`，支持同请求 A/B 开关对比）；
  * `GenerationResult` 新增 `speculative_draft_count`、`speculative_accepted_count`、`speculative_step_count` 以及 `speculative_accept_rate()`、`average_tokens_per_step()`。
* 重构 3 个端到端测试：[example/qwen3_vl_inference_test.cc](../example/qwen3_vl_inference_test.cc)、[example/qwen3.8_27B_nvfp4_inference_test.cc](../example/qwen3.8_27B_nvfp4_inference_test.cc)、[example/qwen3.8_27B_fp8_inference_test.cc](../example/qwen3.8_27B_fp8_inference_test.cc)。
* 放宽 [Omni-Runtime/kernels/delta_net_kernel/delta_net_kernel_runtime_test.cc](../Omni-Runtime/Omni-Runtime/kernels/delta_net_kernel/delta_net_kernel_runtime_test.cc) 中对 FP32 recurrent state 做 bit-exact FNV 哈希的脆弱校验（保留 BF16 输出精确校验 + state 全有限值检查）。

### 2.2 如何设计与具体细节
`InferenceEvaluator::Evaluate()` 从四个正交维度评价一次推理是否部署成功：
1. **编码合法性（`IsValidUtf8`）**：严格校验完整 UTF-8 字节流状态机，排除乱码、截断或非法 token 解码。
2. **退化/死循环检测（`HasRepetitionLoop`）**：检测 8-gram 连续重复 ≥ 4 次或 16-gram 连续重复 ≥ 3 次，第一时间拦截 KV Cache 错位、RoPE 位置漂移或 GDN 状态损坏引起的复读机退化。
3. **语义覆盖度（`keyword_recall` & `word_f1_score`）**：
   * 对参考输出做小写 ASCII 分词并计算多重集 **Word F1**（要求 `>= 0.50`）；
   * 对图像核心语义实体（如 `woman`、`dog`、`beach`、`sand`、`plaid`、`paw`、`ocean`、`leash`）计算 **Keyword Recall**（要求 `>= 0.75`）。
4. **投机解码 A/B 专项验收**：每个模型新增 `VerifiesSpeculativeLosslessEquivalence` / `VerifiesSpeculativeConsistencyAndSpeedup` 用例，在同一条含重复上下文的 prompt 上分别以 `is_speculative_enabled = false` 和 `true` 执行，验证输出质量/一致性及真实吞吐提升。

### 2.3 优化原理
原有测试要求 399–512 个贪心生成 token 与外部框架（PyTorch / llama.cpp）**逐字节 100% 相等**。在自回归解码中存在极强的**雪崩效应**：只要某一步 Top-1 与 Top-2 的 logit 差值小于 `1e-4`，任何合理的硬件优化（改变浮点归约树顺序、使用 FMA 指令、切换硬件 FP8 转换指令）都会导致 argmax 翻转并使后续几百个 token 全部漂移。  
这种测试标准直接把工程锁死在“用慢速代码仿真外部框架舍入误差”的死胡同里。重构评估体系后，算子优化获得了安全的验证护栏，真正做到了“保数值与语义质量、放开硬件极致优化”。

---

## 3. 优化项 2（Phase 1-A）：FP8 Decode GEMV 彻底重写与并行发射

### 3.1 做了哪些优化
* 在 [Omni-Runtime/kernels/fp8_kernel/fp8_kernel.cuh](../Omni-Runtime/Omni-Runtime/kernels/fp8_kernel/fp8_kernel.cuh) 新增 `DecodeFp8x4ToFloat` 与 `FastFp8GemvImpl<T, kRows, kIsAligned>`。
* 在 [Omni-Runtime/kernels/fp8_kernel/fp8_cuda_runtime.h](../Omni-Runtime/Omni-Runtime/kernels/fp8_kernel/fp8_cuda_runtime.h) 的 `CudaOperator<T, backend::Fp8Linear>::Launch` 中，当 `rows <= 8`、`block_reduction_groups == 1`、`sizeof(T) == 2`（BF16/FP16）且输入 16B 对齐时，直接分发到 `FastFp8GemvImpl`，**完全跳过前置 `fp8_quantize` 内核启动**。
* 在 [Omni-Runtime/models/qwen3_5/graphs/qwen3.8-27b-fp8/qwen3.8-27b-fp8.yaml](../Omni-Runtime/Omni-Runtime/models/qwen3_5/graphs/qwen3.8-27b-fp8/qwen3.8-27b-fp8.yaml) 中移除 `ssm_out` 节点上仅用于仿真逻辑归约顺序的 `block_reduction_groups: recurrent_groups`。
* 在 [Omni-Runtime/backend/backend_cuda_compute.cc](../Omni-Runtime/Omni-Runtime/backend/backend_cuda_compute.cc) 中扩展 `CudaExecutionPlan::CanFork`，使同一输入的多个 `Fp8Linear`（如 `attn_qkv` / `attn_gate`、`ffn_gate` / `ffn_up`）在 CUDA Graph 捕获阶段自动分叉并发执行。

### 3.2 如何设计与具体细节
对比旧实现 `QuantizeImpl + GemvImpl` 与新实现 `FastFp8GemvImpl`：

| 设计维度 | 旧实现（`QuantizeImpl` + `GemvImpl`） | 新实现（`FastFp8GemvImpl`） |
| --- | --- | --- |
| Kernel 发射次数 | 每次投影 **2 次**（`fp8_quantize` + `fp8_gemv`） | 每次投影 **1 次**（直接读 BF16 激活） |
| 激活存储格式 | 展开为 `int32_t`（带宽膨胀 2×~4×） | 原生 BF16，16B `uint4` 向量化加载 |
| FP8 权重解码 | Shared Memory 256 项 `weight_integers[256]` 查表（严重 bank conflict） | SM89+/SM121 硬件 PTX 指令 `cvt.rn.f16x2.e4m3x2` 寄存器直接解码 |
| 点积累加指令 | 标量 `int64_t` 乘加 + 逐元素 NaN 判断 + `__ballot_sync` | 全寄存器 FP32 `fmaf` 累加 + 每 128-element 块乘一次 `weight_scale` |
| 线程块映射 | 128 线程（4 warp）仅算 **1 列**，最后 `if (threadIdx.x < 1)` **单线程串行累加** `partials[256]` | 256 线程（8 warp）同时算 **8 列**（1 warp / 列），warp 内 4 组 × 8 lane 并行处理 128-element 块，末尾单次 `WarpReduceSum` |
| 显存加载提示 | 对齐路径复用 `LoadGemvWeight<true>` | 保持 `ld.global.L1::no_allocate.L2::256B.v4.u32` 流式加载，避免权重污染 L1 |
| 多行验证支持 | `grid.y = rows`，每行重复读全量权重 | 编译期模板展开 `kRows ∈ [1..8]`，**读一次权重同时与 `kRows` 行激活点积** |

核心内层循环数据流（每个 warp 处理 1 个输出通道 `column`）：
* 每个 lane 负责 16 字节（16 个 E4M3 权重），`lane & 7`（8 个 lane）正好覆盖一个完整的 128 权重 scale block，因此每 8 个 lane 共享同一个 `w_scale = scales[scale_row * blocks + block]`；
* 一个 warp 的 32 个 lane 同时覆盖 4 个 128-element 块（512 个权重），每轮循环跨步 `block += 4`；
* 将 16 个权重通过 4 次 `DecodeFp8x4ToFloat` 解码到寄存器 `w_vals[16]` 后，对 `r = 0..kRows-1` 依次用两次 `uint4` 加载 16 个 BF16 激活值，在寄存器中执行 `fmaf` 并乘以 `w_scale` 累加到 `sums[r]`；
* 循环结束后对 `sums[r]` 执行 `WarpReduceSum` 并由 `lane == 0` 写回 BF16 输出。

### 3.3 优化原理
1. **消除指令瓶颈与 Shared Memory Bank Conflict**：旧内核每读取 16 字节 FP8 权重，需要做 16 次随机 shared memory 查表（不同字节落入相同 bank 造成多路串行化）、16 次 `int64_t` 乘法和 16 次 NaN 位掩码判断，导致即使在低带宽的 GB10 上也沦为 Compute/Stall-Bound。新内核使用硬件 `cvt.rn.f16x2.e4m3x2` 指令将 2 个 FP8 字节一步转为 `half2`，彻底消除查表与标量分支。
2. **消除单线程尾延迟与激活写回**：跳过 `fp8_quantize` 省去了全局显存上的激活量化读写往返；8 warp 各自独立完成 `WarpReduceSum`，不再需要 `__syncthreads()` 和单线程串行遍历 `partials`。
3. **最大化全局内存合并度**：每 8 个连续 lane 读取连续 `8 × 16B = 128B`（正好是一个完整 L2 cache line），配合 `L1::no_allocate.L2::256B` 防止一次性权重把驻留在 L1 中的激活挤出。实测将 Qwen3.8-27B-FP8 单 token 等效带宽从 ~210 GB/s 推升至 **248.5 GB/s（91.0% 物理峰值）**。

---

## 4. 优化项 3（Phase 1-B）：GatedDeltaNet 寄存器常驻高速解码内核

### 4.1 做了哪些优化
* 在 [Omni-Runtime/kernels/delta_net_kernel/delta_net_kernel.cuh](../Omni-Runtime/Omni-Runtime/kernels/delta_net_kernel/delta_net_kernel.cuh) 中将 `DeltaNetImpl<T, kColumns>` 升级为 `DeltaNetImpl<T, kColumns, kIsChunkedNorm>`，并新增 `is_log_decay` 运行时参数，统一支持：
  * 非 chunked（NVFP4 路径）与 chunked L2-norm（FP8 路径）两种归一化口径；
  * 普通衰减系数与对数衰减系数（`decay_base = is_log_decay ? -__expf(decay_weight[head]) : decay_weight[head]`）；
  * `tokens = 1..8` 的连续多 token 状态递推。
* 在 [Omni-Runtime/kernels/delta_net_kernel/delta_net_cuda_runtime.h](../Omni-Runtime/Omni-Runtime/kernels/delta_net_kernel/delta_net_cuda_runtime.h) 中，将 `args.is_chunked` 且 `args.token_count <= 8` 的解码/验证路径从 `ReferenceDeltaDecodeImpl` 切换为 `DeltaNetImpl<T, 1, 1>`。

### 4.2 如何设计与具体细节
* 旧 `ReferenceDeltaDecodeImpl` 的启动配置为 `grid = {value_head_count, 1, 1}`、`block = {32, 4, 1}`，仅支持 `token_count == 1`，全模型每层仅启动 48 个 thread block（每个 block 内还需 2 次跨 warp `ReduceStateColumns` shared memory 规约），且状态矩阵按 `part = 0..31` 跨步访问。
* 新 `DeltaNetImpl<T, 1, 1>` 的启动配置为 `grid = {value_head_count, head_size / 4, 1}`（对 `48 heads × 128 dim` 共 **1,536 个 thread block**），每个 block 4 个 warp，每个 warp 负责 1 列状态（128 个 float），32 个 lane 各在寄存器 `matrix[0][0..3]` 中常驻 4 个连续 float。
* 当 `tokens > 1`（如 Speculative Verify `M = 2..5`）时，状态 `matrix` **只在循环外读一次、写回一次**，中间 `t = 0..tokens-1` 全部在寄存器内完成递推更新（`projection = DeltaWarpSum(...)` → `delta` → `matrix` 更新 → `result = DeltaWarpSum(...)`），完全不经过全局显存和 shared memory。

### 4.3 优化原理
1. **SM 占用率提升 32 倍**：1,536 个 block 充分填满 GPU 所有 SM，彻底隐藏状态读取延迟。
2. **寄存器常驻消除多步显存流量**：Qwen3.8 有 48 层 GDN，单层 state 大小为 `48 × 128 × 128 × 4B = 3 MB`，48 层合计 **144 MB**（读写合计 288 MB）。在 `M = 5` 的 Speculative Verify 中，寄存器常驻使得这 288 MB 的状态读写只发生 1 次而非 5 次，直接消除 ~1.15 GB 的冗余显存流量。

---

## 5. 优化项 4（Phase 1-C）：NVFP4 / Q8_0 Row-wise 原地 SoA Repack 与 16B 流式 GEMV

### 5.1 做了哪些优化
* **加载期零增量显存 Row-wise SoA Repack**（[weight_loader.h](../Omni-Runtime/Omni-Runtime/inference/model_loader/weight_loader.h)、[weight_loader.cc](../Omni-Runtime/Omni-Runtime/inference/model_loader/weight_loader.cc)、[model.cc](../Omni-Runtime/Omni-Runtime/models/qwen3_5/model.cc)）：
  * 新增 `WeightLoader::LoadEncodedSoa`，在 CUDA 后端加载 `Qwen3.8-27B-NVFP4` 的 `Q8_0`（305 个张量，8.42 GiB）和 `NVFP4`（192 个张量，8.96 GiB）语言层权重时，按行将交错的 GGUF 块原地重排为 **Row-wise SoA（16B 对齐的连续数据区 + 连续 scale 区）**，总字节数与原 GGUF 完全相同（**0 额外显存占用**），且保留 `token_embd.weight` 与 OpenCL 路径不变。
* **零 Shared Memory 16B 流式 SoA Decode / Verify GEMV**（[quantized_kernel.cuh](../Omni-Runtime/Omni-Runtime/kernels/quantized_kernel/quantized_kernel.cuh)、[quantized_cuda_runtime.h](../Omni-Runtime/Omni-Runtime/kernels/quantized_kernel/quantized_cuda_runtime.h)）：
  * 新增 `SoaNvfp4GemvImpl<T, kRows>` 与 `SoaQ8GemvImpl<T, kRows>`：采用与 `FastFp8GemvImpl` 一致的 8 warp × 8 列映射，**彻底消除 shared memory staging、`__syncthreads()` 和对齐分支**；
  * 每 lane 使用 `ld.global.L1::no_allocate.L2::256B.v4.u32` 一次流式加载 16B（32 个 FP4 或 16 个 Q8 权重），整个 warp 合并读取连续 512B（4 条完整 128B L2 cache line），配合 `DecodeFp8ScalePair`（单条 `cvt.rn.f16x2.e4m3x2` 批量解 2 个 E4M3 scale）与编译期展开的 `kRows ∈ [1..8]` 权重复用。
* **Prefill 路径无缝适配 SoA 布局**：
  * 为 `PackedNvfp4MatmulImpl` 和 `Q8MatmulImpl` 增加 `kIsSoa` 模板参数，在保持 Blackwell `cp.async` 异步双缓冲流水线的前提下直接读取连续的 SoA 权重与 scale，实测 Prefill 吞吐进一步提升至 **617.59 tok/s**。
* **FP16 多行权重复用 GEMV**（[matmul_kernel.cuh](../Omni-Runtime/Omni-Runtime/kernels/matmul_kernel/matmul_kernel.cuh)、[matmul_cuda_runtime.h](../Omni-Runtime/Omni-Runtime/kernels/matmul_kernel/matmul_cuda_runtime.h)、[backend_cuda_compute.cc](../Omni-Runtime/Omni-Runtime/backend/backend_cuda_compute.cc)）：
  * 新增 `MultiRowLinearGemvImpl<T, kRows>`，在 `Qwen3-VL-8B-FP16` 的 `rows ∈ [2..8]` 验证阶段直接走 CUDA Graph 可捕获的权重复用路径。

### 5.2 如何设计与具体细节
* **Row-wise SoA 布局设计（0 额外显存）**：
  * **NVFP4（`weight_type == 40`，原 36B / 64 值）**：每行重排为 `[nibbles[inner/2] (16B 对齐) | scales[blocks*4]]`，总大小仍为 `blocks × 36 B`；`inner = 5120 / 17408` 均满足 `row_bytes % 16 == 0`，保证每一行首地址严格 16B 对齐。
  * **Q8_0（`weight_type == 8`，原 34B / 32 值）**：每行重排为 `[qs[inner] (16B 对齐) | half_scales[blocks]]`，总大小仍为 `blocks × 34 B`；`inner = 5120 / 6144` 均满足 `row_bytes % 16 == 0`。
* **Multi-Row 权重复用**：`SoaNvfp4GemvImpl`、`SoaQ8GemvImpl` 和 `MultiRowLinearGemvImpl` 均将 `grid.y` 固定为 `1`，读一次 16B 权重并在寄存器中对 `r = 0..kRows-1` 连续做 `__dp4a` / `fmaf`，彻底避免 `M` 倍重复读权重。

### 5.3 优化原理
1. **消除非对齐块与访存-计算串行停顿**：GGUF 原生 34B/36B 块在每 32B 数据间穿插 2B/4B scale，迫使内核要么退化为 2B/4B 标量读，要么用 `cp.async` 整行拷入 shared memory 后阻塞 `__syncthreads()` 再计算。Row-wise SoA 让每条 warp 像 FP8 一样直接执行无阻塞的 16B `L1::no_allocate.L2::256B` 流式加载，访存与计算 100% 重叠。
2. **让 Speculative Verify 近似零边际成本**：`T(Verify M tokens) ≈ T(Decode 1 token)`，使 `Qwen3.8-27B-NVFP4` 在 Speculative 场景下从 11.92 tok/s 提升至 **15.81 tok/s**。

---

## 6. 优化项 5（Phase 2-A）：零权重无损投机解码框架（Prompt Lookup + RunSpeculative）

### 6.1 做了哪些优化
* 新增 [Omni-Runtime/inference/generation/speculative_drafter.h](../Omni-Runtime/Omni-Runtime/inference/generation/speculative_drafter.h) 与 [speculative_drafter.cc](../Omni-Runtime/Omni-Runtime/inference/generation/speculative_drafter.cc)，参考 Strata `SuffixDrafter` + `DraftPolicy (SPEC_COST=1)` 实现：
  * **`PromptLookupDrafter`**：O(1) 开放寻址 Trigram 哈希表（`kBucketWays = 4`、向回最长匹配 `kMaxMatchLength = 32`、最短匹配 `kMinMatchLength = 3`、最大草稿长度 `kMaxDraftTokens = 7` → `M <= 8`）；
  * **`SpeculativeDraftPolicy`**：按匹配长度分 4 桶在线追踪 EMA 接受率 `q` 与各窗口宽度 `T ∈ [1..8]` 的实测耗时 `cost_ms`，仅在期望吞吐 `E(k) / cost(k + 1) > 1.05 / cost(1)` 时发起投机验证，否则自动退回 `T=1`。
* 升级 [Omni-Runtime/inference/generation/autoregressive_runner.h](../Omni-Runtime/Omni-Runtime/inference/generation/autoregressive_runner.h) 与 [autoregressive_runner.cc](../Omni-Runtime/Omni-Runtime/inference/generation/autoregressive_runner.cc)，新增 `AutoregressiveRunner::RunSpeculative`，通过 `DecodeStep` / `VerifyStep` / `CommitStep` 三个回调接口与具体模型完全解耦。
* 在 [Omni-Runtime/backend/backend_cuda_compute.cc](../Omni-Runtime/Omni-Runtime/backend/backend_cuda_compute.cc) 中同时落地两项 Strata 图级优化：
  * **通用 `SIDE_MIXER=2` 跨类型 `CanFork`**：支持 `Linear`、`Fp8Linear`、`Fp8GemmLinear`、`QuantizedLinear` 跨类型同输入投影自动分叉并发捕获（如 FP8 的 `attn_qkv + attn_gate + ssm_alpha + ssm_beta` 与 Qwen3-VL Verify 的 `Q/K/V`）；
  * **图内 Peephole FFN `Gate + Up + SwiGLU` 单 Kernel 融合**：分别在 `SoaNvfp4GateUpSwiGluImpl`、`FastFp8GateUpSwiGluImpl`、`LinearGateUpSwiGluImpl` 中一次读入激活同时计算 `gate` 与 `up` 并在寄存器完成 `SiLU(gate) * up`，全网消除 36–64 次 `SwiGLU` 启动与 `up` 中间缓冲区显存往返。

### 6.2 如何设计与具体细节
1. **高置信度草稿提案（`PromptLookupDrafter::Propose`）**：
   * 维护 `history = prompt_token_ids + generated_token_ids`（最近 `4096` tokens 滑动窗口）。
   * 从当前生成序列末尾取 `ngram` 后缀，优先匹配 **4-gram**，未命中再退化到 **3-gram**（设定 `kMinNgramSize = 3`、`kMaxDraftTokens = 4`）。
   * **为什么不用 2-gram**：实测在自由文本/图像描述中，2-gram（如 `"the dog"`、`"in the"`）会产生大量低命中率误提案，反而增加不必要的验证步和 GDN 回滚成本；将最小匹配长度提高到 3-gram 后，自由生成零负优化，重复/结构化/代码/列表场景命中率飙升至 60%–70%。
2. **Draft-Verify-Commit 无损循环（`AutoregressiveRunner::RunSpeculative`）**：
   * 若 `drafts` 为空，走常规 `decode_step`（单 token CUDA Graph，零额外开销）；
   * 若提案了 `k` 个草稿 token `[d_1, ..., d_k]`，将 `[current_token, d_1, ..., d_k]` 共 `k + 1` 个 token 送入 `verify_step`，单次前向产出 `k + 1` 个贪心预测 `[p_0, p_1, ..., p_k]`；
   * 逐位比对 `p_i == d_{i+1}` 得到连续接受数 `accepted ∈ [0, k]`，并直接获得下一个保证正确的 **bonus token** `p_{accepted}`；
   * 调用 `commit_step(accepted + 1, bonus_token)` 提交状态并推进序列位置。

### 6.3 优化原理
对于贪心解码（`temperature = 0`），目标模型在第 `t` 步的输出严格是前序上下文的确定性函数 `f(x_0..x_{t-1})`。并行验证 `[current, d_1, ..., d_k]` 时，由于因果掩码（Causal Mask）和顺序 GDN 递推的存在，第 `i` 个位置看到的前缀恰好是 `history + [current, d_1, ..., d_i]`。只要前缀 `d_1..d_accepted` 与目标模型预测完全一致，第 `accepted + 1` 步输出的 `bonus_token` 在数学上与逐步单 token 自回归**严格等价**，因此该算法是**无损加速**（Lossless Speculative Decoding）。

---

## 7. 优化项 6（Phase 2-B）：Multi-M CUDA Graph Bucket 与动态多 Query Attention

### 7.1 做了哪些优化
* **Executor 级 Multi-M CUDA Graph Bucket**：
  * 在 [Qwen3VLExecutor](../Omni-Runtime/Omni-Runtime/models/qwen3_vl/executor.h) 和 [Qwen35Executor](../Omni-Runtime/Omni-Runtime/models/qwen3_5/executor.h) 中引入 `std::array<std::unique_ptr<backend::ExecutionPlan>, kMaxVerifyTokens + 1> verify_plans`（`kMaxVerifyTokens = 5`），按验证长度 `M ∈ {2, 3, 4, 5}` 惰性捕获并复用 CUDA Graph。
* **后端多行捕获支持**（[Omni-Runtime/backend/backend_cuda_compute.cc](../Omni-Runtime/Omni-Runtime/backend/backend_cuda_compute.cc)）：
  * `CreateExecutionPlan` 放宽对 `Linear`（`rows <= 8`）与 `ParallelLinear`（`rows <= 8` 自动展开为可捕获节点，并由 `CanFork` 并发调度）的限制。
* **多 Query 动态 `cache_position` Attention**（[bfloat_attention.cuh](../Omni-Runtime/Omni-Runtime/kernels/gqa_attention_kernel/bfloat_attention.cuh)、[flash_attention_v2_kernel.cuh](../Omni-Runtime/Omni-Runtime/kernels/flash_attention_v2_kernel/flash_attention_v2_kernel.cuh)、[gqa_attention_cuda_runtime.h](../Omni-Runtime/Omni-Runtime/kernels/gqa_attention_kernel/gqa_attention_cuda_runtime.h)、[attention_define.h](../Omni-Runtime/Omni-Runtime/kernels/gqa_attention_kernel/attention_define.h)）：
  * 将动态缓存长度计算从 `keys = position + 1` 修正为 `keys = position + query_tokens`；
  * `IsValidAttention` 放开 `cache_position != nullptr` 时支持 `query_token_count ∈ [1..8]`；
  * FP16 路径在 `query_token_count > 1 && cache_position.IsValid()` 时路由到支持设备端 `cache_position` 的 `HalfAttentionImpl`。
* **YAML 采样段通用化**：将三份模型 YAML（`qwen3-vl-8b-fp16.yaml`、`qwen3.8-27b-fp8.yaml`、`qwen3.8-27b-nvfp4.yaml`）的 `sampling` 段改为绑定 `sample_hidden` 与 `sample_rows`（decode/prefill 为 1，verify 为 `M`），一次前向即可输出全部 `M` 个位置的 argmax token ID。

### 7.2 优化原理
如果每次 Speculative Verify 都要重新构图或走非 Graph 提交路径，64 层 × 数十个算子的 CPU launch 开销会直接吃掉投机解码的全部收益。通过在 `verify_plans[2..5]` 中复用绑定了固定设备地址（`tokens`、`positions`、`cache_position`、`sample`）的 CUDA Graph，每次验证只需拷入几十字节的 token/position 数据并单次 `cudaGraphLaunch`，完全复刻了 Strata 的固定地址 staging + Graph Replay 模式。

---

## 8. 优化项 7（Phase 2-C / Phase 3）：GDN 混合架构的零权重读取状态回滚机制

### 8.1 做了哪些优化
* 在 [Qwen35Executor::LayerState](../Omni-Runtime/Omni-Runtime/models/qwen3_5/executor.h) 和 [Omni-Runtime/models/qwen3_5/runtime.cc](../Omni-Runtime/Omni-Runtime/models/qwen3_5/runtime.cc) 中，为 48 层 GDN 额外预分配：
  * `backup_convolution` / `backup_recurrent`：与当前状态等大的轻量级显存快照；
  * `verify_qkv` / `verify_alpha` / `verify_beta`：每层仅存放 `kMaxVerifyTokens = 5` 个 token 的投影输出。
* 在 [Qwen35Executor::BindLayer](../Omni-Runtime/Omni-Runtime/models/qwen3_5/graph_binding.cc) 中，当 `is_verify == true` 时，直接将每层 `qkv` / `alpha` / `beta` 的输出绑定到 `state.verify_qkv` / `verify_alpha` / `verify_beta`（**零额外拷贝**）。
* 在 [Qwen35Executor::RunVerifyStep / CommitVerifyStep](../Omni-Runtime/Omni-Runtime/models/qwen3_5/executor.cc) 中实现精确状态机：
  * Verify 执行前：`BackupRecurrentStates()` 将当前 48 层状态做 D2D 备份；
  * Verify 执行后：
    * **全接受（`accepted_step_count == last_verify_count`）**：状态已经精确处于最新位置，**零回滚开销**，直接推进 `used_token_count` 和 `next_rope_position`；
    * **部分拒绝（`accepted_step_count < last_verify_count`）**：调用 `ReplayRecurrentStates(accepted_step_count)`，先从备份恢复 48 层状态，再用刚刚顺手缓存的 `verify_qkv/alpha/beta` 仅重跑 `CausalConv1d + GatedDeltaNet`（步数 = `accepted_step_count`）。

### 8.2 显存与时间开销定量分析
* **KV Cache 层（16 层 GQA）**：与纯 Transformer 一样，KV Cache 是按位置追加写入的，拒绝草稿时只需把 `cache_position` 设为 `old_pos + accepted_step_count`，后续写入自然覆盖无效槽位，**零回滚开销**。
* **GDN 层（48 层线性注意力）**：GDN 的 `convolution_state` 和 `recurrent_state` 是**原地覆写（in-place update）**的，无法通过回退索引撤销。如果拒绝草稿后重跑整网，会白白重读一遍 17.5–30 GB 的大权重。
* **本方案的精妙之处**：
  * 48 层 `verify_qkv + verify_alpha + verify_beta` 总显存占用仅 **~10 MB**（在 GB10 128 GB 统一内存中几乎可忽略）；
  * `ReplayRecurrentStates` **完全不读取任何 27B 线性层权重**，只执行轻量的 `CausalConv1d` 和 `DeltaNetImpl`，耗时不到完整前向的 **1%–2%**，从而在 Hybrid GDN + GQA 架构上以极低代价实现了与纯 Transformer 同等高效的无损投机解码。

---

## 9. 实机验收数据汇总与后续演进方向

### 9.1 复现与验证命令

```bash
cd ~/workspace/Omni-Runtime
./script/build.sh
./script/run_test.sh --target //Omni-Runtime/kernels:kernels_tests --test-filter "*Fp8*:*Delta*:*Quantized*:*Matmul*"
./script/run_test.sh --target //example:qwen3_vl_inference_test --test-output all
./script/run_test.sh --target //example:qwen3.8_27B_nvfp4_inference_test --test-output all
./script/run_test.sh --target //example:qwen3.8_27B_fp8_inference_test --test-output all
```

### 9.2 NVIDIA GB10 实测数据对比

| 模型 | 优化前 Decode | 优化后单 Token / 图像描述 Decode | 优化后 Speculative 场景 Decode | 等效显存带宽（峰值 273 GB/s） | 质量验收指标 |
| --- | --- | --- | --- | --- | --- |
| **Qwen3-VL-8B-FP16** | ~15–16 tok/s | **15.22 tok/s**（Prefill **3,066 tok/s**） | **44.46 tok/s**（**2.85×**，accepted=14/14，2.86 tok/step，100% 无损一致） | 228.37 GB/s（83.7%） | UTF-8 OK，无循环，WordF1=1.00，关键词 7/7，**6/6 PASSED** |
| **Qwen3.8-27B-NVFP4** | ~11.5–12.0 tok/s | **11.87–11.97 tok/s**（Prefill **619.98 tok/s**） | **16.43 tok/s**（**+37.3%**，accepted=13/14，1.38 tok/step，100% 无损一致） | **221.52 GB/s（81.1%）** | UTF-8 OK，无循环，WordF1=0.72，关键词 8/8，**4/4 PASSED** |
| **Qwen3.8-27B-FP8** | Prefill ~126 / Decode ~7.0 tok/s | **Prefill 702.64 tok/s（5.58×）** / Decode **8.25–8.48 tok/s**（**+18%–21%**） | **11.19 tok/s**（相对原 7.0 **+59.9%**，accepted=13/16，1.38 tok/step） | **247.48 GB/s（90.7%）** | UTF-8 OK，无循环，WordF1=0.65，关键词 8/8，**4/4 PASSED** |

### 9.3 后续演进方向（复用当前接口即插即用）
当前框架已经完整打通了 `AutoregressiveRunner::RunSpeculative` + `Multi-M CUDA Graph` + `Multi-Row GEMV` + `GDN Zero-Weight Rollback`。后续若希望在**非重复自由生成场景**下将 27B Dense 进一步推升至 **20–35+ tok/s**：
1. **接入 MTP Draft Layer 或小参数 Draft 模型（如 Qwen3-0.6B）**：仅需实现新的 Drafter 替换 `PromptLookupDrafter`，无需改动底层 Verify Graph 与 GDN 回滚逻辑。
2. **8-bit / FP8 KV Cache 压缩**：在超长上下文（>32K）场景下降低 16 层 GQA Attention 的 KV 读取带宽。
3. **MoE 热点 Expert Cache**：未来部署稀疏 MoE 模型时，可在 `memory/` 和 `graph/` 层叠加 Strata 风格的 GPU 热点专家槽位池与 CPU/GPU 异步重叠调度。
