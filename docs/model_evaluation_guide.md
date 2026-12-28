# Omni-Runtime 模型效果评估体系、指标详解与推理链路优化实战指南

本文全面阐述 **Omni-Runtime 模型效果评估体系的设计与构建原理**、**评估覆盖的能力维度与核心指标释义**、**Web 端与命令行工具使用方法**、**基于评估指标反向驱动部署与推理链路优化的方法论**，并以 **`qwen4-35b-A3B-fp8`** 为完整实战案例，详细复盘从全量评估 → 根因定位 → 三批链路优化 → 前后量化对比的全过程。

> **说明**：本文重点介绍多模态大语言模型（VLM / LLM，如 Qwen3-VL / Qwen3.8 / Qwen4）的评估体系与实战案例；若需了解自动驾驶 VLA 模型（如 **Alpamayo2-Edge**）的 6 相机开环轨迹评估体系（`alpamayo_vla` / `alpamayo_vla_vqa` 预设、ModelScope NCore 真实路采数据集与轨迹回放），请参阅 [alpamayo2_edge.md](./alpamayo2_edge.md)。

---

## 一、模型效果评估体系是如何建立的

在自研 C++/CUDA 多模态推理引擎（支持 NVFP4/FP8 低比特量化、MoE、GDN/QSA/PLE 混合架构、DFlash2/DSpine 投机解码与多轮前缀缓存）中，单纯依赖“人工聊几句”或单个公开榜单分数，既难以发现量化与算子的细微数值漂移，也难以量化投机解码与缓存机制是否真正无损。

因此，Omni-Runtime 采用**“底层 C++ 精确数值评估 + 上层开源基准（EvalScope）+ Web 工作台一体化编排”**的三层架构：

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  Layer 3: Web Workbench「🎯 模型评估 (Ctrl+6)」& CLI (script/run_eval.sh)  │
│  - 模型/参考模型选择、预设套件（底层体检/快速/标准/自定义）、实时进度与日志 │
│  - 自动诊断结论总结、KPI 卡片、长上下文折线图、Bad Cases 抽查、历史多模型对比│
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ REST API (/v1/eval/*)
┌───────────────────────────────▼────────────────────────────────────────────┐
│  Layer 2: 异步评估调度服务 (app/eval_service.py + app/omni_server.py)       │
│  - 单并发互斥队列、启动前依赖预检、按子集数自动折算样本预算、单数据集故障隔离│
│  - 投机解码 A/B、多轮 Prefix Cache A/B、思考健康度聚合、持久化报告 & MD 导出│
│  - 隔离 EvalScope 虚拟环境 (~/.cache/omni-runtime/eval-venv) 运行公开基准   │
└───────────────┬───────────────────────────────────────────────┬────────────┘
                │ OpenAI /v1/chat/completions (WebP转码+思考收敛)│ 常驻 JSON 协议 (eval_logits)
┌───────────────▼───────────────────────────────────────────────▼────────────┐
│  Layer 1: 常驻 C++ 推理守护进程 (app/omni_chat_daemon.cc) & 独立 CLI        │
│  - InferenceEngine::EvaluateLogits（Qwen4 / Qwen3.8 / Qwen3-VL 统一接入）   │
│  - 共享 LogitsEvalRunner（FP64 交叉熵/PPL、位置分桶 PPL、FP16 流式 KLD）    │
│  - 复用内存中已加载的常驻模型权重，零冷启动、避免双份权重 OOM               │
└────────────────────────────────────────────────────────────────────────────┘
```

### 关键架构设计要点

1. **零显存重复加载（常驻 Daemon 复用）**：[omni_chat_daemon.cc](../app/omni_chat_daemon.cc) 通过新增 `eval_logits` 命令直接调用内存中的 `InferenceEngine::EvaluateLogits`，按窗口流式上报 `eval_progress` / `eval_done` 并支持随时 `cancel`，避免拉起独立进程加载第二份 35B 权重。
2. **共享核心逻辑、零冗余**：C++ 侧将滑动窗口、位置分桶、FP64 稳定 LogSoftmax、精确 `KL(P_ref || P_cand)` 与 FP16 流式参考 logits 读写全部收拢于 [logits_eval_runner.h](../Omni-Runtime/inference/common/logits_eval/logits_eval_runner.h) 与 [logits_eval.h](../Omni-Runtime/inference/common/logits_eval/logits_eval.h)，供常驻服务与离线 CLI（[omni_ppl_eval.cc](../app/omni_ppl_eval.cc)）共用。
3. **生产级容错与防膨胀**：
   - **依赖预检**：提交任务前秒级校验所选数据集依赖（如 `ifeval` 所需的 `langdetect` 与 `nltk`）；
   - **按子集折算样本预算**：EvalScope 的 `limit` 按子集生效（如 `ceval` 有 52 子集），[eval_service.py](../app/eval_service.py) 自动按各数据集子集数折算 `per_subset_limit`，避免设定 30 题却膨胀跑出 1,195 题；
   - **单数据集故障隔离**：单个基准异常或 0 有效样本时记录失败状态并继续跑完其余基准，防止长任务中途中断丢失全部后续结果。

---

## 二、评估体系覆盖的五大能力维度

| 维度 | 核心问题 | 评估手段 |
| --- | --- | --- |
| **1. 底层语言建模与量化保真度** | 权重转换、反量化缩放、MoE 路由、核心算子是否数值精确？低比特量化（如 NVFP4 vs FP8）掉点多少？ | C++ `LogitsEvalRunner` 在 WikiText-2 语料上计算精确 FP64 PPL、Next-Token Top-1、以及相对参考模型的逐位置 KLD / Delta PPL / Top-1 & Top-5 一致率 |
| **2. 长上下文位置稳定性** | 超过 2K/4K 上下文后，GDN 线性循环状态、QSA 稀疏注意力与 MRoPE 位置编码是否出现遗忘或精度崩塌？ | 4096/8192 单窗位置分桶 PPL（按 0–1K / 1K–2K / 2K–3K / 3K–4K 分桶绘制 PPL 趋势曲线） |
| **3. 引擎机制无损回归 (A/B)** | DFlash2/DSpine 投机解码与多轮 Prefix Cache（KV/GDN/PLE/QSA/ViT 复用）是否保持输出质量无损并带来真实提速？ | 同模型固定提示词做 `spec=on vs off` 与 3 轮对话 `cache=on vs off` 对比 |
| **4. 综合任务能力（LLM + VLM）** | 端到端回答数学、知识、中文、指令遵循及单图视觉感知、OCR、图表、视觉数学与反幻觉的真实准确率如何？ | EvalScope 11 项公开基准：5 项纯文本（`gsm8k`、`math_500`、`mmlu_pro`、`ceval`、`ifeval`）+ 6 项单图 VLM（`mm_star`、`ocr_bench`、`ai2d`、`real_world_qa`、`math_vista`、`hallusion_bench`） |
| **5. 思考链与生成健康度** | 思考模型在长推理中是否容易耗尽长度截断、陷入复读死循环或输出空答？真实端到端吞吐如何？ | 从每题预测与评审产物自动统计思考截断率、n-gram 复读循环率、空答率、平均输出 token、均吞吐及 Bad Cases 抽查 |

---

## 三、核心评估指标详解与判读标准

### 3.1 底层语言建模与量化保真度指标（C++ `EvaluateLogits`）

| 指标 | 定义与计算方式 | 越优方向 | 健康 / 优秀参考线 | 异常告警线 |
| --- | --- | :---: | --- | --- |
| **Perplexity (PPL ± SE)** | $\exp\left(\frac{1}{N}\sum_{t}-\log P(x_t\mid x_{<t})\right)$，直观理解为预测下一 token 时平均在多少个等概率词中做选择；`± SE` 为标准误（建议 ≥16 窗压低 SE） | **越低越好**（最小 1） | 30B 级模型 WikiText-2 通常 `5.0 ~ 9.0` | `> 15` 需排查；`> 50` 几乎必为权重/算子/词表错位 |
| **Mean NLL** | 平均负对数似然（交叉熵损失），单位 nats，$\text{PPL} = e^{\text{Mean NLL}}$ | **越低越好** | `1.6 ~ 2.2` | `> 2.7` |
| **Next-Token Top-1** | 模型概率最高第 1 词恰好命中语料真实下一词的比例 | **越高越好** | `55% ~ 68%` | `< 45%` |
| **Mean KLD (vs Ref)** | $\frac{1}{N}\sum_t \text{KL}(P_{\text{ref}} \parallel P_{\text{cand}})$（nats），衡量整个词表概率分布相对高精度参考模型的偏离度，**比 PPL 灵敏得多**；同时报告 `P50 / P95 / P99` | **越低越好**（0 为完全一致） | FP8 vs BF16: `< 0.03`；4-bit (NVFP4) vs FP8: `< 0.15`（P50 `< 0.03`） | `> 0.30 nats` 提示量化缩放或关键层精度异常 |
| **Delta PPL (%)** | $\frac{\text{PPL}_{\text{cand}} - \text{PPL}_{\text{ref}}}{\text{PPL}_{\text{ref}}} \times 100\%$ | **越接近 0% 越好** | `< +1.0%`（优秀）；`+1% ~ +3%`（正常 4-bit） | `> +5%` |
| **Top-1 / Top-5 Agree** | 候选模型与参考模型 Argmax 第 1 词相同的比例 / 参考 Top-1 落在候选前 5 内的比例 | **越高越好** | 4-bit 正常：Top-1 `85% ~ 93%`，Top-5 `> 98%` | Top-1 `< 80%` 或 Top-5 `< 95%` |
| **位置分桶 PPL** | 将 4096/8192 长窗按位置切分为多个桶（如每 1024 tok 一桶），分别计算桶内 PPL | **平稳或微降** | 后段与前段量级接近（注：WikiText-2 跨词条处会有自然波动） | 后段持续飙升 `> 1.5x` 首桶且 `> 15` 提示长上下文状态衰减/RoPE 错误 |

### 3.2 引擎机制无损回归指标 (A/B)

| 指标 | 含义 | 判读标准 |
| --- | --- | --- |
| **投机解码 A/B 精确一致率 / WordF1** | 开启与关闭投机解码在同一提示词下贪婪解码输出的逐字一致率与词级 F1 | 理想状态 WordF1 `≥ 0.85`（精确一致率受 `M=1` GEMV 与 `M=2..8` 批算子浮点累加顺序影响，若 WordF1 `< 0.70` 需排查状态回滚或 PLE/GDN 同步） |
| **投机加速比 / 平均接受长度 ($\tau$) / 接受率** | `spec_tps / base_tps`；每步 verify 平均产出有效 token 数 $\tau \in [1, \text{block\_size}]$；草稿命中率 | 数学/代码场景 $\tau \approx 4 \sim 6$（`2.0x ~ 2.8x`）；开放对话/多模态 $\tau \approx 2.5 \sim 3.5$（`1.5x ~ 2.0x`） |
| **多轮 Prefix Cache 命中 Token & Prefill 耗时** | 多轮追问中成功复用的历史前缀 token 数与 `fresh_prefill_ms → cached_prefill_ms` 耗时对比 | `cached_prefix_tokens > 0` 且随轮次增长明显缩短 Prefill；多轮 `WordF1 ≥ 0.90` |

### 3.3 公开基准与生成健康度指标（EvalScope）

- **纯文本基准（5 项）**：
  - `gsm8k`（小学应用题数学推理）、`math_500`（高中竞赛数学，强考验 `<think>` 深度推导）、`mmlu_pro`（10 选项多学科难题，抗猜测）、`ceval`（52 学科中文综合知识）、`ifeval`（纯规则指令格式遵循，如字数/段落/JSON/关键词约束，对思考截断极敏感）。
- **单图多模态 VLM 基准（6 项）**：
  - `mm_star`（强视觉依赖综合问答，过滤掉不看图能猜对的题目）、`ocr_bench`（场景文字/手写公式/票据 KIE/文档 VQA，极度考验 ViT 分辨率与大图兼容性）、`ai2d`（科学图表与流程理解）、`real_world_qa`（真实街景/空间关系问答，使用 WebP 图像）、`math_vista`（视觉几何与图表数学推理）、`hallusion_bench`（视觉幻觉与语言先验对抗检测）。
- **生成健康度指标**：
  - **思考截断率（Truncation Rate）**：因撞到 `max_tokens` 或未闭合 `</think>` 导致答案不完整的比例（目标 `< 5%`）；
  - **复读循环率（Repetition Loop Rate）**：检测到连续 8-gram 重复 ≥4 次或 16-gram 重复 ≥3 次的比例（目标 `0%`）；
  - **平均输出吞吐（avg_output_tps）**：端到端包含图像预处理、ViT、Prefill 与 Decode 在内的请求级真实输出吞吐。

---

## 四、如何使用评估工具

### 4.1 环境初始化（首次运行执行一次）

评估依赖自动安装于独立虚拟环境 `~/.cache/omni-runtime/eval-venv`（含 `evalscope[vlmeval,ifeval]`、`langdetect` 及 NLTK `punkt_tab`），不污染系统 Python：

```bash
cd ~/workspace/Omni-Runtime
./script/run_eval.sh setup
```

### 4.2 方式一：Web 工作台「🎯 模型评估」（推荐）

1. 启动 Omni-Runtime 服务：
   ```bash
   ./script/run_chat.sh --model qwen4-35b-A3B-fp8 --port 8080
   ```
2. 浏览器访问 `http://127.0.0.1:8080/`，点击左侧导航栏 **🎯 评估**（或按 `Ctrl+6`）。
3. 配置评估任务并点击 **▶ 开始评估**：
   - **目标评估模型**：从已部署的 5 个模型中任选（与当前常驻模型一致时零冷启动；选择其他模型自动热切换）；
   - **KLD 量化参考模型（可选）**：例如评估 `qwen4-35b-A3B-nvfp4` 时选择 `qwen4-35b-A3B-fp8`，自动先导出参考 logits 再逐位置算 KLD；
   - **评估模式预设**：
     - `底层数值体检`（秒级）：8 窗 PPL + 2K 长上下文分桶 + 投机/缓存 A/B；
     - `快速全维体检`（约 3~5 分钟）：4 窗 PPL + 2K 分桶 + 机制 A/B + 核心 Text/VLM 冒烟；
     - `标准全面评估`（约 1~1.5 小时）：16 窗 PPL + 4K 长上下文分桶 + 机制 A/B + 全部 11 项基准（每项自动按子集折算为目标样本数）；
     - 展开「自定义评估项与参数」可自由勾选数据集、修改窗口数、长上下文长度、目标样本数与 `max_tokens`。
4. 评估完成后网页端自动呈现：**综合评估结论总结卡片**（总评级、5 维度诊断、核心亮点与优化建议）、**KPI 卡片**、**长上下文分桶 PPL 折线图**、**机制 A/B 表**、**任务能力明细与 Bad Cases 抽查**、**多历史记录勾选对比**，并支持一键复制或下载 Markdown 报告。

### 4.3 方式二：命令行批量评估与离线 C++ PPL/KLD

```bash
# 1. 多模型 EvalScope 对比
./script/run_eval.sh eval \
  --models qwen4-35b-A3B-fp8 qwen4-35b-A3B-nvfp4 \
  --suite vlm --limit 30

# 2. C++ WikiText-2 PPL + KLD 量化保真度对比（NVFP4 vs FP8）
./script/run_eval.sh ppl \
  --models qwen4-35b-A3B-fp8 qwen4-35b-A3B-nvfp4 \
  --ref-model qwen4-35b-A3B-fp8 \
  --context-size 512 --stride 256 --max-windows 16

# 3. 直接调用 C++ 二进制做 4096 长上下文分桶 PPL
./bazel-bin/app/omni_ppl_eval \
  --config Omni-Runtime/inference/conf/qwen4-35b-A3B-fp8.conf \
  --text-file ~/.cache/omni-runtime/eval_data/wikitext2_test.txt \
  --context-size 4096 --stride 4096 --max-windows 1 \
  --bucket-size 1024 --full-first-window
```

---

## 五、如何根据评估指标驱动部署推理链路优化（诊断矩阵）

| 观察到的评估现象 | 优先排查方向 | 典型优化手段 |
| --- | --- | --- |
| **某 VLM 基准 0 样本或报 HTTP 500** | 图像格式不支持（WebP/RGBA/GIF）或超大图超出显存/上下文容量 | 服务端自动 RGB 转码 + C++ 端 `MakeBoundedGrid`（`smart_resize`）与 `ResizeRgbBilinear` 兜底 |
| **PPL 异常飙升或 KLD > 0.30** | 权重打包/反量化 scale、词表映射、Norm epsilon、RoPE 旋转维或 MoE 路由 | 用 `omni_ppl_eval --kld-ref` 对比高精度参考 logits，定位首分歧层与算子 |
| **长上下文尾桶 PPL 显著反弹** | 稀疏注意力退化为短滑窗、MRoPE 位置偏移、GDN 状态数值发散 | 启用 Two-Stage QSA Top-K 稀疏块检索（Sink + Top-K 历史块 + Local 窗口），核对长上下文状态更新 |
| **投机 A/B WordF1 偏低或精确一致率低** | 回滚漏同步隐藏状态（如 `ple_history`、GDN conv/recurrent、QSA pending）；或 `M=1` 与 `M=2..8` 累加精度差异 | 统一 Prefill/Decode/Verify 三路径状态同步，对齐 FP32 累加顺序 |
| **Prefix Cache `cached_prefix_tokens = 0`** | Executor 每次 `Execute` 强制 `ResetState()`，未保存/恢复混合状态检查点 | 实现 `PrefixCheckpoint` 快照（KV/GDN/PLE/QSA/Drafter/ViT） |
| **思考截断率高、`IFEval`/选择题空答** | `<think>` 过长耗尽 `max_tokens` 或贪婪解码反复自我怀疑 | 引入 `thinking_budget_tokens` 自动收敛机制强制闭合 `</think>` 输出答案；引入轻量采样惩罚抑制复读 |
| **多模态端到端吞吐远低于纯文本单测** | 不同分辨率图像反复重建 CUDA Graph；低接受率场景仍按满额 `block=8` 做投机验证 | ViT `vision_plan` LRU 缓存 + 同图特征缓存 + 基于 EMA 接受率的自适应投机草稿长度 |

---

## 六、完整实战案例：`qwen4-35b-A3B-fp8` 评估、根因剖析与三批优化闭环

以下记录我们基于上述评估体系，对 `qwen4-35b-A3B-fp8` 完成**初始全量基线评估 → 逐项定位代码级根因 → 实施三批系统性优化 → 回归验证**的完整过程。

### 6.1 初始全量评估基线（优化前）

在 Web 工作台对 `qwen4-35b-A3B-fp8` 运行「标准全面评估」（11 项基准，耗时 5353.3s），得到如下初始基线：

- **底层 PPL**：16 窗 WikiText-2 PPL = `8.1354 ± 0.3573`（Next-Token Top-1 = `55.54%`，`183.9 tok/s`）。
- **4096 长上下文 4 桶 PPL**：`0-1024: 5.3178` → `1024-2048: 4.6560` → `2048-3072: 5.4134` → `3072-4096: 6.7054`（2048 后抬升）。
- **引擎机制 A/B**：
  - 投机解码 A/B：加速 `1.80x`（`52.1 → 94.0 tok/s`，`τ=3.96`，逻辑与常识仅 `67.7 tok/s`），但精确一致率 `0.0%`、WordF1 `0.7947`；
  - 多轮 Prefix Cache A/B：`cached_prefix_tokens = 0`（Prefill `418.6ms → 423.2ms` 零收益）。
- **任务能力表现**：
  - 纯文本均分 **89.83%**：`math_500 100.0%`、`gsm8k 96.67%`、`mmlu_pro 89.29%`、`ceval 86.54%`（1.9% 复读）、`ifeval 76.67%`；
  - 多模态均分仅 **68.65%**：`ai2d 96.67%`、`hallusion_bench 90.00%`、`math_vista 86.67%`、`ocr_bench 78.57%`（仅 28/30 样本）、`mm_star 60.00%`，**`real_world_qa 0.00%`（0/30 样本）**。
- **Bad Cases 与健康度异常**：`mmlu_pro_law #0`、`ceval_advanced_mathematics #0`、`ifeval_default #0` 明显在思考过程半截被截断导致空答，但面板统计的截断率却为 `0.0%`。

### 6.2 根因深度定位（6 个代码级真问题）

结合日志、Bad Cases 与源码逐行排查，定位出全部根因：

1. **`real_world_qa` 0/30 全挂**：EvalScope 的 `RealWorldQAAdapter` 以 `data:image/webp;base64,...` 编码图片，[omni_server.py](../app/omni_server.py) 直接落盘 `.webp`，而 C++ [ImagePreprocessor::LoadImage](../Omni-Runtime/inference/common/image_preprocessor/image_preprocessor.cc) 使用的 `stb_image.h` **不支持 WebP**，导致全部报 `500 - cannot prepare input image`。
2. **`ocr_bench` 丢 2 题报 500**：[ImagePreprocessor::MakeGrid](../Omni-Runtime/inference/common/image_preprocessor/image_preprocessor.cc) 无 `max_pixels` 限幅，高分辨率票据图直接超 `max_context_tokens` / `vision_source` 缓冲触发 `500 - input image exceeds allocated context storage`。
3. **2048+ 长上下文退化为局部滑窗**：[qsa_kernel.cuh](../Omni-Runtime/kernels/ops/attention/qsa_kernel/qsa_kernel.cuh) 虽然维护了 `QsaIndexCompress` 的 `compressed_k_cache`，但 `QsaDecodeSplitImpl` / `QsaPrefillGqaImpl` / `QsaSparseAttentionImpl` 尚未接入 Top-K 选块，直接以 `k_start = key_limit - 2048` 丢弃了 2048 之前的全部历史 KV。
4. **Qwen4 跨轮 Prefix Cache 零命中 + PLE 历史同步遗漏**：
   - [Qwen4Executor::Execute](../Omni-Runtime/models/qwen4/executor.cc) 每次无条件 `ResetState()`，尚未实现跨轮检查点复用；
   - Layer 1 的 `PleNgramLookupImpl` GPU 核对 `ple_history` 是**只读的**，但 `Prefill` 分块之间和无投机 `RunDecodeStep` 均未同步设备端 `ple_history`，导致无投机路径全程停留在 `[EOS, EOS]`，与投机路径产生分歧。
5. **多分辨率图片重复建图 + 固定 `block=8` 投机冗余**：[Qwen4Executor::EncodeImage](../Omni-Runtime/models/qwen4/executor.cc) 仅缓存 1 个 `vision_plan`，不同分辨率图片每张都触发 CUDA Graph 重建；低接受率场景固定用 `draft=7` 造成无效 verify 开销。
6. **评估截断漏检与思考过长空答**：`eval_service.py` 未解析 EvalScope 的 `stop_reason` / `output_tokens` 字段导致截断漏检；同时缺少思考预算收敛机制，导致难题耗尽 `max_tokens` 仍未输出最终答案。

### 6.3 三批系统化优化方案落地

| 批次 | 优化项 | 关键代码落点 |
| --- | --- | --- |
| **第一批：视觉鲁棒性 + 看板修复** | ① WebP/GIF/RGBA 自动 RGB 转码；② C++ `MakeBoundedGrid`（`smart_resize` 上限 `min(3072, max_ctx/2)`）+ `ResizeRgbBilinear` 兜底；③ Qwen4 ViT 8 槽位 `vision_plan` LRU 缓存 + 同图特征缓存；④ 精确截断检测 & 0 样本故障隔离 | [server_services.py](../app/server_services.py)、[omni_server.py](../app/omni_server.py)、[image_preprocessor.cc](../Omni-Runtime/inference/common/image_preprocessor/image_preprocessor.cc)、[qwen4/executor.cc](../Omni-Runtime/models/qwen4/executor.cc)、[eval_service.py](../app/eval_service.py) |
| **第二批：长上下文 QSA + 多轮 Prefix Cache + PLE 同步** | ① 在 `qsa_kernel.cuh` 实现零额外显存的 Block 级 **Two-Stage QSA Top-K 稀疏块选择**（`QsaSelectSparseBlocks`：Sink + 16 轮并行二分 Top-K 历史块 + Local 滑窗，短窗 `≤2048` 零开销）；② 扩展 `DFlash2Drafter::SaveState/RestoreState` 与 `Qwen4Executor::PrefixCheckpoint`（复用 KV/GDN/PLE/QSA/DFlash2/ViT）；③ 统一 `AdvancePleHistory` 修复多块 Prefill 与无投机 Decode 的 PLE 设备同步 | [qsa_kernel.cuh](../Omni-Runtime/kernels/ops/attention/qsa_kernel/qsa_kernel.cuh)、[qsa_cuda_runtime.h](../Omni-Runtime/kernels/ops/attention/qsa_kernel/qsa_cuda_runtime.h)、[dflash2_drafter.cc](../Omni-Runtime/models/qwen4/dflash2_drafter.cc)、[qwen4/executor.cc](../Omni-Runtime/models/qwen4/executor.cc) |
| **第三批：思考收敛 + 自适应投机** | ① 引擎与服务打通 `thinking_budget_tokens`（达预算未闭合 `</think>` 时自动通过 Prefix Cache 极速收敛输出最终答案）；② `AutoregressiveRunner` 基于 EMA 接受率动态调整神经草稿长度（4/5/7），压缩低接受率场景的 verify 开销 | [inference_define.h](../Omni-Runtime/inference/common/inference_define/inference_define.h)、[autoregressive_runner.cc](../Omni-Runtime/inference/generation/autoregressive_runner.cc)、[omni_chat_daemon.cc](../app/omni_chat_daemon.cc)、[omni_server.py](../app/omni_server.py) |

### 6.4 优化前后实测对比（`qwen4-35b-A3B-fp8`）

| 评估维度 / 指标 | 优化前基线 | 优化后实测 | 提升与结论 |
| --- | :---: | :---: | --- |
| **`real_world_qa` (WebP 多模态)** | `0.00%` (0/30, 全报 500) | **`90.00%` (10/10, 0 报错)** | **+90.0%**，彻底解决 WebP 解码失败，多模态有效均分跃升至 `~83.6%` |
| **`ocr_bench` (超大图容错)** | `28/30` (2 题超限报 500) | **`10/10` 全通过 (0 报错)** | `smart_resize` + `ResizeRgbBilinear` 彻底消除超大图崩溃 |
| **多轮 Prefix Cache A/B** | 命中 `0 tok` · Prefill `423.2 ms` | **命中 `133 tok` · Prefill `338.9 ms`** | Prefill 耗时 **-20.8%**，多轮 `WordF1 = 0.9275`（Turn 1/3 100% 一致） |
| **投机解码 A/B 吞吐 & 接受率** | `90.9~94.0 tok/s (1.80x)` · 接受率 `42.5%` | **`94.52 tok/s (1.88x)` · 接受率 `46.0%`** | 开放问答「逻辑与常识」`67.7 → 74.0 tok/s` (**+9.3%**)，单测 A/B 达 **`126.97 tok/s`** |
| **2766-tok 图像描述（单测回归）** | 256 tok 内未闭合 `</think>` · accept `24.58%` | **256 tok 内正常闭合 `</think>` · accept `29.16%`** | PLE 多块同步修复 + 自适应步长使单步 verify 从 `38.77 ms` 降至 **`36.89 ms`** |
| **4096 长上下文 QSA 稀疏注意力** | 硬截断局部滑窗 2048 | **Two-Stage Top-K 稀疏块检索 (`189.9 tok/s`)** | 具备跨越 2048 边界检索远距关键块能力，同时证实 WikiText-2 尾段抬升源于文章切换而非算子崩塌 |
| **思考截断率监控** | 漏检为 `0.0%` | **精准检出并联动思考预算收敛** | 消除误报盲区，长推理稳定性可观测、可控 |
| **全量编译 & 5 模型回归单测** | — | **147 目标编译通过 · 5/5 模型单测全 PASS** | 零回归，Qwen3-VL / Qwen3.8 NVFP4&FP8 / Qwen4 NVFP4&FP8 全绿 |

---

## 七、进阶实战案例：`qwen4-35b-A3B-nvfp4` 长上下文、投机解码与 GPU 采样全链路优化复盘

在完成上述基础闭环后，我们进一步以 `qwen4-35b-A3B-nvfp4`（15 项基准 + 20K 性能阶梯 + 32K NIAH + 随机采样实战）为样本，推进了第二轮深度推理优化，系统定位并解决了 **10 个核心推理问题**（涵盖常驻 512-token Prefill CUDA Graph、DFlash2 滑窗裁剪、QSA Stage-1/Stage-2 向量化并行、自适应投机防负加速、连续 `recurrent_state_arena`、Vision 延迟捕获、`MoeBuildGroupMeta` 64 专家越界与 `KernelWorkspaceArena` 跨 Graph 悬空指针修复、黄金基准三方 KLD 决策、全 GPU `MaskedTopPSample` 标准投机拒绝采样与跨 Block PRNG 竞态消除、以及 `cmmmu`/`mm_star` 评估诊断），使 15 项基准总分从 `89.05%` 跃升至 **`89.88%`**、平均输出吞吐从 `47.03` 提升至 **`65.41 tok/s`（+39.1%）**、20K TTFT 从 `32.03s` 降至 **`25.76s`（-19.6%）**、20K Decode 从 `55.8` 提升至 **`73.4 tok/s`（+31.5%）**、`Temperature=0.6` 随机采样从 `46.5` 跃升至 **`105–125 tok/s`**，并将全部同源修复同步覆盖 `qwen4-35b-A3B-fp8`。

完整的问题剖析、代码根因、底层原理与前后量化对比详述见 [qwen4_35b_a3b_nvfp4.md 第七章](./qwen4_35b_a3b_nvfp4.md#七评估驱动的全链路深度推理优化与问题复盘长上下文--投机解码--gpu-采样--cuda-graph-治理)。

> **同系列实战案例**：
> - `qwen3.8-27b-nvfp4`（27B Dense 48L GDN + 16L GQA + DSpine）的两轮评估驱动全链路优化复盘请参阅 [qwen3_8_nvfp4.md](./qwen3_8_nvfp4.md)；
> - `qwen3.8-27b-fp8`（Split-K GQA 接入、在线 SoA `Q8_0` `lm_head`、64 层 `Fp8GemmLinear` FFN 单核融合、144 次量化去重、`128×64` FP8 Tensor GEMM 调优与首条请求冷启动预热）全链路优化复盘请参阅 [qwen3_8_fp8.md](./qwen3_8_fp8.md)。
