# Omni-Runtime 多轮对话状态复用与聊天应用（Web + TUI + OpenAI API）技术文档

> **适用范围**：`Qwen3-VL-8B-FP16`、`Qwen3.8-27B-NVFP4`、`Qwen3.8-27B-FP8` 三大模型部署路径。  
> **硬件验证平台**：NVIDIA GB10（Blackwell `sm_121`，128 GB 统一内存）。  
> **核心成果**：
> * **ViT 视觉编码器提速**：`Qwen3.8-27B-FP8` ViT 耗时从 `2,104 ms` 降至 **`724.37 ms`（2.90× 加速）**，`Qwen3.8-27B-NVFP4` ViT 耗时从 `2,104 ms` 降至 **`1,135.90 ms`（1.85× 加速）**，并新增同分辨率 `VisionPlanKey` CUDA Graph 缓存；
> * **多轮 Prefix Cache 提速**：图文追问场景下，`Qwen3-VL-8B` TTFT 提速 **11.59×**（`1,497.6 ms → 129.3 ms`），`Qwen3.8-27B-NVFP4`（GDN + GQA + DSpine）TTFT 提速 **30.58×**（`6,593.6 ms → 215.6 ms`）；
> * **完整聊天应用与双生态 API**：落地常驻 C++ 守护进程、零依赖 OpenAI (`/v1/chat/completions`) + Anthropic (`/v1/messages`) 双协议 HTTP/SSE 服务、带 Markdown/代码一键复制/拖放粘贴图片/LocalStorage 持久化的 Web 聊天界面与终端 CLI。

---

## 目录

1. [总体三层解耦架构](#1-总体三层解耦架构)
2. [ViT 视觉编码器 Tensor Core 加速与 Graph 缓存](#2-vit-视觉编码器-tensor-core-加速与-graph-缓存)
3. [Stage 1：多轮对话协议与 Hybrid Prefix State Cache 设计](#3-stage-1多轮对话协议与-hybrid-prefix-state-cache-设计)
4. [Stage 2：常驻 C++ 引擎守护进程与 OpenAI / Anthropic HTTP/SSE 服务](#4-stage-2常驻-c-引擎守护进程与-openai--anthropic-httpsse-服务)
5. [Stage 3：Web 聊天应用与终端交互 CLI](#5-stage-3web-聊天应用与终端交互-cli)
6. [实机测试验收与启动指南](#6-实机测试验收与启动指南)

---

## 1. 总体三层解耦架构

参考 Strata 与生产级推理引擎的分层思想，Omni-Runtime 将**计算数据面**、**协议控制面**与**交互表现面**彻底解耦：

```text
┌──────────────────────────────────────────────────────────────────────┐
│  Layer 3: 交互前端 & 外部 Agent 生态                                  │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────────────┐  │
│  │ app/omni_chat  │  │ app/web/       │  │ Codex / Claude Code /  │  │
│  │ (终端流式/传图) │  │ index.html     │  │ OpenCode / Open WebUI  │  │
│  └───────┬────────┘  └───────┬────────┘  └───────────┬────────────┘  │
└──────────┼───────────────────┼───────────────────────┼───────────────┘
           └───────────────────┼───────────────────────┘
                               ▼  HTTP / SSE (/v1/chat/completions)
┌──────────────────────────────────────────────────────────────────────┐
│  Layer 2: 协议与会话控制面（app/omni_server.py，纯 Python 标准库）     │
│  • OpenAI 兼容 /v1/chat/completions（流式 SSE + 非流式 JSON）          │
│  • 多模态 base64/file:// 图片确定性落盘复用                           │
│  • 实时增量 <think>...</think> 拆分（reasoning_content / content）     │
│  • 客户端断开自动触发 /v1/cancel 原子取消                             │
└──────────────────────────────────┬───────────────────────────────────┘
                                   ▼  Line-Delimited JSON IPC (stdin/stdout)
┌──────────────────────────────────────────────────────────────────────┐
│  Layer 1: 常驻 C++ 推理引擎（//app:omni_chat_daemon）                 │
│  • 单次加载权重常驻 GPU，后台 reader 线程支持毫秒级原子取消           │
│  • Qwen3-VL: KV Cache 增量 Prefill + ViT Embedding 缓存               │
│  • Qwen3.8:  Hybrid KV + GDN/DSpine Checkpoint Pool + ViT 缓存       │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 2. ViT 视觉编码器 Tensor Core 加速与 Graph 缓存

以标准测试图 `demo.jpeg`（2048×1365，`11,008` patches，27 层，16 heads，`head_dim = 72`）为例，完整视觉自注意力的计算量高达 **~15.1 TFLOPs**，优化前 `Qwen3.8-27B-FP8` 与 `Qwen3.8-27B-NVFP4` 的 ViT 均耗时 **~2,100 ms**。

### 2.1 三项核心优化
1. **FP8 ViT 路由至 Blackwell SM121 FlashAttention v4**：
   * 在 [gqa_attention_cuda_runtime.h](../Omni-Runtime/Omni-Runtime/kernels/gqa_attention_kernel/gqa_attention_cuda_runtime.h) 中，当设备具备 SM120/SM121 且 `query_token_count > 512` 时，将 `BFloat16` 视觉自注意力（`head_dim = 72, is_causal = false`）从 3× 慢的 TF32×3 `BfloatAttentionImpl` 切换至原生 Tensor Core + 2-stage `cp.async` 双缓冲的 `FlashAttentionV4KernelRuntime<BFloat16>`（同时保留 `<= 512` 兼容原有精确单测）。
   * **实测效果**：`Qwen3.8-27B-FP8` ViT 耗时从 `2,104.07 ms` 降至 **`724.37 ms`（2.90× 加速）**，输出 WordF1 反升至 `0.78`（关键词 8/8）。
2. **NVFP4 ViT 去除标量 `VisionHalfAttention`，启用 FP16 Tensor Core MMA**：
   * 在 [qwen3.8-27b-nvfp4.yaml](../Omni-Runtime/Omni-Runtime/models/qwen3_5/graphs/qwen3.8-27b-nvfp4/qwen3.8-27b-nvfp4.yaml) 中移除视觉注意力节点上仅用于仿真 llama.cpp FP16 累加器的 `is_fp16_accumulation: true`，并在 [gqa_attention_cuda_runtime.h](../Omni-Runtime/Omni-Runtime/kernels/gqa_attention_kernel/gqa_attention_cuda_runtime.h) 中放开 `is_fp16_attention + is_fp16_key_value` 组合，使 NVFP4 ViT 直接走 FP16 Tensor Core MMA `LaunchHalf<80, 64, 0>`。
   * **实测效果**：`Qwen3.8-27B-NVFP4` ViT 耗时从 `2,103.65 ms` 降至 **`1,135.90 ms`（1.85× 加速）**，输出 WordF1 `0.75`（关键词 8/8）。
3. **同分辨率 Vision CUDA Graph 缓存（`VisionPlanKey`）**：
   * 在 [Qwen35Executor](../Omni-Runtime/Omni-Runtime/models/qwen3_5/executor.h) 中缓存 `(input_width_pixels, input_height_pixels, grid_height, grid_width) → ExecutionPlan`，连续处理同分辨率新图片时彻底跳过 27 层视觉计算图重建与 CUDA Graph 捕获开销。

---

## 3. Stage 1：多轮对话协议与 Hybrid Prefix State Cache 设计

### 2.1 多轮消息与停止词协议
* 在 [inference_define.h](../Omni-Runtime/Omni-Runtime/inference/common/inference_define/inference_define.h) 中扩展：
  * 新增 `ChatMessage`（`role`、`content`、`has_image`）；
  * `GenerationRequest` 新增 `messages`、`enable_prefix_cache`、`stop_sequences`（当 `messages` 为空时自动回退至单轮 `prompt`，100% 向后兼容）；
  * `GenerationResult` 新增 `cached_prefix_token_count` 与 `is_vision_cache_hit`，使缓存命中直接可观测。
* 在 [chat_template.h](../Omni-Runtime/Omni-Runtime/inference/tokenizer/chat_template.h) / [chat_template.cc](../Omni-Runtime/Omni-Runtime/inference/tokenizer/chat_template.cc) 中新增 `BuildConversationPrompt`，在 [processor.cc](../Omni-Runtime/Omni-Runtime/models/components/qwen_multimodal/processor.cc) 中完成多轮 ChatML 渲染与多模态占位符展开。
* 在 [autoregressive_runner.cc](../Omni-Runtime/Omni-Runtime/inference/generation/autoregressive_runner.cc) 中支持任意 `stop_sequences` 流式检测与及时终止。

### 2.2 Qwen3-VL-8B（纯 GQA）：零额外显存 KV Prefix Cache + ViT 缓存
* **严格不变量**：在 [Qwen3VLExecutor](../Omni-Runtime/Omni-Runtime/models/qwen3_vl/executor.cc) 中维护 `state_.cached_tokens`，在 `RunPrefill`、`RunDecodeStep` 与 `CommitVerifyStep` 中与 `state_.used_token_count` 严格同步，确保 `state_.cached_tokens.size() == state_.used_token_count` 恒成立。
* **最长公共前缀增量 Prefill**：新请求到达时计算 `prefix_match = LCP(state_.cached_tokens, prompt.tokens)`（上限 `count - 1`，且若跨越图像区间则要求 `image_path` 一致并保持图像完整性），仅对 `delta = count - prefix_match` 个新增 token 执行 `embedding_graph` 与 `language_graph`，并在 `prefix_match > image_offset` 时自动关闭 DeepStack 注入。
* **ViT Embedding 复用**：当 `request.image_path == state_.cached_image_path` 时直接复用已驻留的 `vision_workspaces.embedding` 与 `deepstack`，`vision_time_ms = 0.0`。

### 2.3 Qwen3.8-27B（Hybrid GDN + GQA + DSpine）：Checkpoint Pool 状态复用
不同于纯 Transformer，Qwen3.8 的 48 层 GatedDeltaNet 状态是**原地覆写（in-place update）**的，且 DSpine 拥有独立的滑动窗口 KV Ring。为此在 [Qwen35Executor](../Omni-Runtime/Omni-Runtime/models/qwen3_5/executor.cc) 与 [DSpineDrafter](../Omni-Runtime/Omni-Runtime/models/qwen3_5/dspine_drafter.cc) 中设计了**三级状态复用策略**：

1. **Tier 1 — 实时零拷贝续跑（Live Continuation）**：若当前活跃 `state_.cached_tokens` 是新请求 `prompt.tokens` 的严格前缀（例如保留 `<think>` 的连续多轮对话），GPU 上的 16 层 KV Cache、48 层 GDN 状态与 DSpine Ring 已经精确停在 `L` 处，**0 拷贝直接增量 Prefill `[L, N)`**。
2. **Tier 2 — Hybrid Checkpoint Pool 恢复（最多 4 槽位）**：每次包含图像或长前缀（`>= 64` tokens）的 Prefill 完成后，自动将 48 层 `convolution_state` + `recurrent_state` 及 `DSpineDrafter::StateSnapshot` 存入 `state_.checkpoints`。即使下一轮剥离了上一轮的 `<think>...</think>` 块导致轮尾前缀变化，引擎也会自动命中 **Post-Image Checkpoint**，跳过 2 秒 ViT 与 2,752 个图像 token 的 Prefill，仅增量重算剥离后的短回答与新问题。
3. **Tier 3 — 自动回退全量复位**：当切换全新对话或 `enable_prefix_cache = false` 时执行完整 `ResetState()`。

---

## 4. Stage 2：常驻 C++ 引擎守护进程与 OpenAI / Anthropic HTTP/SSE 服务

* **C++ 守护进程**（[app/omni_chat_daemon.cc](../app/omni_chat_daemon.cc)、[app/BUILD.bazel](../app/BUILD.bazel)）：
  * 模型权重只加载一次常驻 GPU；默认 `max_new_tokens = 2048` 并启用 `auto_clamp_max_new_tokens`（自动按 `max_context_tokens - prompt_tokens` 裁剪，防止多轮越界报错）；
  * 主线程串行执行 `InferenceEngine::Generate`，独立后台 `ReadLoop` 线程持续监听 `stdin`，收到 `{"type":"cancel","id":"..."}` 时通过 `std::atomic<bool> is_cancel_requested_` 毫秒级中断当前生成；
  * 零第三方 JSON 库依赖，内建精简安全的 `MiniJsonParser` 与 `EscapeJson`，并在 `done` 事件中准确上报 `is_truncated`。
* **OpenAI + Anthropic 双协议 HTTP/SSE 服务**（[app/omni_server.py](../app/omni_server.py)）：
  * 基于 Python 3 标准库 `ThreadingHTTPServer` 实现，零 `pip` 依赖；
  * `ThinkStreamSplitter` 实时流式拆分 `<think>...</think>` 到 `delta.reasoning_content` 与 `delta.content`；
  * 对 base64 图片按 SHA-256 哈希确定性落盘，确保同一张图片在多轮请求中稳定命中 ViT 与 Prefix Cache；
  * 暴露标准接口：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（OpenAI）、`POST /v1/messages`（Anthropic Messages API，支持流式与非流式，可直接对接 Claude Code 等客户端）、`POST /v1/cancel`、`GET /`。

---

## 5. Stage 3：Web 聊天应用与终端交互 CLI

* **Web 聊天应用**（[app/web/index.html](../app/web/index.html)）：
  * 随 `omni_server.py` 直接托管于 `http://127.0.0.1:8080/`，零外部 CDN 依赖，完全离线可用；
  * **Markdown & 代码块渲染**：内置轻量 Markdown 解析器（标题、加粗/斜体、列表、行内代码与围栏代码块语言标头 + **一键复制按钮**）；
  * **便捷多模态交互**：支持点击上传、**拖拽图片到窗口**、以及 **`Ctrl+V` 剪贴板直接粘贴图片**；
  * **会话持久化与控制**：`localStorage` 自动持久化多会话记录、单会话删除、最后一条回复一键**重新生成**、顶部实时**上下文用量进度条**（`used / 8192 tok`）；
  * **实时推理控制与监控**：可折叠 `<think>` 思考过程、一键停止、Prefix Cache / Speculative / 历史 `<think>` 剥离开关、默认 `Max Tokens = 2048` 及触达上限时的黄色截断提示。
* **终端聊天 CLI**（[app/omni_chat.py](../app/omni_chat.py)）：
  * 支持流式输出、灰显 `<think>`、默认 `max_tokens = 2048`、截断提示、`Ctrl+C` 仅中断当前生成而不退出程序，内置命令 `/image <path>`、`/new`、`/cache on|off`、`/spec on|off`、`/quit`。

---

## 6. 实机测试验收与启动指南

### 6.1 ViT 视觉编码器加速实测对比（NVIDIA GB10，`demo.jpeg` 2048×1365）

| 模型 | 优化前 ViT 耗时 | 优化后 ViT 耗时 | 加速比 | 质量验收 |
| --- | ---: | ---: | ---: | --- |
| **Qwen3.8-27B-FP8** | 2,104.07 ms | **724.37 ms** | **2.90×** | WordF1=0.78，关键词 8/8（100%），**4/4 PASSED** |
| **Qwen3.8-27B-NVFP4** | 2,103.65 ms | **1,135.90 ms** | **1.85×** | WordF1=0.75，关键词 8/8（100%），**4/4 PASSED** |

### 6.2 多轮 Prefix Cache 实机测试结果（NVIDIA GB10）

运行命令：
```bash
./script/run_test.sh --target //example:multi_turn_inference_test --test-output all
```

| 模型 | 测试场景 | Turn 1 / Uncached TTFT | Turn 2 Cached TTFT | 缓存命中详情 | TTFT 加速比 |
| --- | --- | ---: | ---: | --- | ---: |
| **Qwen3-VL-8B-FP16** | 图文 2 轮连续追问 | 1,497.60 ms（VIT 593.1 + Prefill 904.5） | **129.25 ms**（VIT 0.0 + Delta 129.3） | ViT Hit + **2,830 tok** 复用（仅算 20 tok） | **11.59×** |
| **Qwen3.8-27B-NVFP4** | 图文 2 轮追问（含 `<think>` 剥离 + GDN/DSpine Checkpoint 恢复） | 6,593.60 ms（VIT 2,103.7 + Prefill 4,490.0） | **215.59 ms**（VIT 0.0 + Delta 215.6） | ViT Hit + **2,769 tok** 复用（仅算 57 tok） | **30.58×** |

### 5.2 一键启动聊天服务与 CLI

```bash
# 1. 启动服务 + Web 聊天界面（默认 http://127.0.0.1:8080/）
./script/run_chat.sh --model qwen3.8-27b-nvfp4 --port 8080
# 也支持：--model qwen3-vl-8b 或 --model qwen3.8-27b-fp8

# 2. 另开终端启动交互式 CLI
./script/run_chat.sh --cli --port 8080
```
