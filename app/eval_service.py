#!/usr/bin/env python3
"""Unified Model Evaluation Service for Omni-Runtime Web Workbench.

Provides:
- EvalManager: async job orchestration, progress/log streaming, persistent reports
- Resident C++ daemon PPL / long-context position-bucket PPL / KLD quantization fidelity
- Native engine lossless A/B checks (Speculative decoding & Multi-turn Prefix Cache)
- EvalScope worker mode (--worker) for Text + Single-Image VLM benchmarks, thinking health
  metrics (truncation rate, repetition loop rate), and Bad Case extraction.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import datetime
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import eval_suites
import vla_eval


DEFAULT_VENV_DIR = Path(os.environ.get("OMNI_EVAL_VENV", str(Path.home() / ".cache" / "omni-runtime" / "eval-venv")))
DEFAULT_WIKITEXT_PATH = Path.home() / ".cache" / "omni-runtime" / "eval_data" / "wikitext2_test.txt"
DEFAULT_EVAL_STORE = Path.home() / ".cache" / "omni-runtime" / "app_data" / "evaluations"

TEXT_BENCHMARKS: List[Dict[str, str]] = [
    {"id": "gsm8k", "name": "GSM8K", "category": "数学推理"},
    {"id": "math_500", "name": "MATH-500", "category": "竞赛数学"},
    {"id": "mmlu_pro", "name": "MMLU-Pro", "category": "综合知识"},
    {"id": "ceval", "name": "C-Eval", "category": "中文知识"},
    {"id": "ifeval", "name": "IFEval", "category": "指令遵循"},
    {"id": "humaneval", "name": "HumanEval", "category": "代码生成"},
]

VLM_BENCHMARKS: List[Dict[str, str]] = [
    {"id": "mm_star", "name": "MMStar", "category": "视觉综合"},
    {"id": "ocr_bench", "name": "OCRBench", "category": "细粒度 OCR"},
    {"id": "ai2d", "name": "AI2D", "category": "图表理解"},
    {"id": "real_world_qa", "name": "RealWorldQA", "category": "真实场景"},
    {"id": "math_vista", "name": "MathVista", "category": "视觉数学"},
    {"id": "hallusion_bench", "name": "HallusionBench", "category": "视觉幻觉"},
    {"id": "docvqa", "name": "DocVQA", "category": "文档理解"},
    {"id": "chartqa", "name": "ChartQA", "category": "图表数据"},
    {"id": "cmmmu", "name": "CMMMU", "category": "中文多模态"},
]

# EvalScope applies `limit` per subset; we normalize target total samples per dataset using these subset counts.
DATASET_SUBSET_COUNTS: Dict[str, int] = {
    "gsm8k": 1,
    "math_500": 5,
    "mmlu_pro": 14,
    "ceval": 52,
    "ifeval": 1,
    "humaneval": 1,
    "mm_star": 6,
    "ocr_bench": 10,
    "ai2d": 1,
    "real_world_qa": 1,
    "math_vista": 1,
    "hallusion_bench": 1,
    "docvqa": 1,
    "chartqa": 2,
    "cmmmu": 30,
}

DATASET_EXTRA_MODULES: Dict[str, Tuple[str, List[str]]] = {
    "ifeval": ("evalscope[ifeval]", ["langdetect", "nltk"]),
}


def compute_per_subset_limit(dataset: str, target_total_limit: int) -> int:
    """Converts a per-dataset target sample budget into EvalScope's per-subset limit."""
    subsets = DATASET_SUBSET_COUNTS.get(dataset, 1)
    if subsets <= 1:
        return max(1, target_total_limit)
    return max(1, int(round(target_total_limit / subsets)))

def get_model_category(model_key: str) -> str:
    """Classifies a registered model alias into 'vla' (autonomous-driving VLA) or 'vlm' (multimodal LLM)."""
    key = (model_key or "").strip().lower()
    if key.startswith("alpamayo"):
        return "vla"
    return "vlm"


EVAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "ppl_only": {
        "category": "vlm",
        "name": "底层数值体检 (PPL / 长上下文 / KLD)",
        "description": "秒级运行 WikiText-2 短窗 PPL、长上下文位置分桶 PPL、可选 KLD 量化对比与机制 A/B。",
        "enable_ppl": True,
        "ppl_windows": 8,
        "enable_long_ppl": True,
        "long_context_size": 4096,
        "long_bucket_size": 1024,
        "enable_spec_ab": True,
        "enable_cache_ab": True,
        "enable_thinking_ab": False,
        "enable_niah": False,
        "niah_lengths": [4096, 8192, 16384],
        "niah_depths": [10, 50, 90],
        "enable_perf_ladder": False,
        "perf_lengths": [512, 2048, 8192, 16384],
        "enable_tool_json": False,
        "enable_multiturn": False,
        "enable_vision_robust": False,
        "golden_set_id": "",
        "text_datasets": [],
        "vlm_datasets": [],
        "limit": 5,
        "max_tokens": 2048,
        "eval_enable_thinking": True,
        "eval_temperature": 0.0,
        "eval_top_p": 1.0,
        "eval_presence_penalty": 0.0,
    },
    "long_perf": {
        "category": "vlm",
        "name": "长上下文与引擎专项 (NIAH / 性能阶梯 / Agent)",
        "description": "专注验证 QSA 长上下文大海捞针热力图 (4K~32K)、TTFT/TPOT 性能阶梯、思考 A/B、工具调用/JSON、多轮记忆与视觉鲁棒性。",
        "enable_ppl": False,
        "ppl_windows": 8,
        "enable_long_ppl": True,
        "long_context_size": 8192,
        "long_bucket_size": 2048,
        "enable_spec_ab": True,
        "enable_cache_ab": True,
        "enable_thinking_ab": True,
        "enable_niah": True,
        "niah_lengths": [4096, 8192, 16384, 32768],
        "niah_depths": [10, 50, 90],
        "enable_perf_ladder": True,
        "perf_lengths": [512, 2048, 8192, 16384],
        "enable_tool_json": True,
        "enable_multiturn": True,
        "enable_vision_robust": True,
        "golden_set_id": "default_smoke",
        "text_datasets": [],
        "vlm_datasets": [],
        "limit": 5,
        "max_tokens": 2048,
        "eval_enable_thinking": True,
        "eval_temperature": 0.0,
        "eval_top_p": 1.0,
        "eval_presence_penalty": 0.0,
    },
    "quick": {
        "category": "vlm",
        "name": "多模态大语言模型快速体检 (~4-6 分钟)",
        "description": "覆盖 PPL + 长上下文 + 机制/思考 A/B + 8K 大海捞针 + 性能阶梯 + 工具/JSON + 代码与核心纯文本/VLM 冒烟。",
        "enable_ppl": True,
        "ppl_windows": 4,
        "enable_long_ppl": True,
        "long_context_size": 2048,
        "long_bucket_size": 512,
        "enable_spec_ab": True,
        "enable_cache_ab": True,
        "enable_thinking_ab": True,
        "enable_niah": True,
        "niah_lengths": [4096, 8192],
        "niah_depths": [10, 50, 90],
        "enable_perf_ladder": True,
        "perf_lengths": [512, 2048, 8192],
        "enable_tool_json": True,
        "enable_multiturn": True,
        "enable_vision_robust": True,
        "golden_set_id": "",
        "text_datasets": ["gsm8k", "ifeval", "humaneval"],
        "vlm_datasets": ["mm_star", "ocr_bench"],
        "limit": 3,
        "max_tokens": 3072,
        "eval_enable_thinking": True,
        "eval_temperature": 0.0,
        "eval_top_p": 1.0,
        "eval_presence_penalty": 0.0,
    },
    "standard": {
        "category": "vlm",
        "name": "多模态大语言模型标准全面评估 (全维度基线)",
        "description": "专为多模态大语言模型设计的全量基准：16 窗 PPL + 4K 分桶 + 32K 大海捞针 + 性能阶梯 + 全套 A/B + 工具/多轮/视觉鲁棒 + 全量纯文本(6 项)与多模态 VLM(9 项)数据集。",
        "enable_ppl": True,
        "ppl_windows": 16,
        "enable_long_ppl": True,
        "long_context_size": 4096,
        "long_bucket_size": 1024,
        "enable_spec_ab": True,
        "enable_cache_ab": True,
        "enable_thinking_ab": True,
        "enable_niah": True,
        "niah_lengths": [4096, 8192, 16384, 32768],
        "niah_depths": [10, 50, 90],
        "enable_perf_ladder": True,
        "perf_lengths": [512, 2048, 8192, 16384],
        "enable_tool_json": True,
        "enable_multiturn": True,
        "enable_vision_robust": True,
        "golden_set_id": "",
        "text_datasets": ["gsm8k", "math_500", "mmlu_pro", "ceval", "ifeval", "humaneval"],
        "vlm_datasets": [
            "mm_star",
            "ocr_bench",
            "ai2d",
            "real_world_qa",
            "math_vista",
            "hallusion_bench",
            "docvqa",
            "chartqa",
            "cmmmu",
        ],
        "limit": 30,
        "max_tokens": 4096,
        "eval_enable_thinking": True,
        "eval_temperature": 0.0,
        "eval_top_p": 1.0,
        "eval_presence_penalty": 0.0,
    },
    "alpamayo_vla": {
        "category": "vla",
        "name": "智能驾驶 VLA 标准全面评估 (NCore 真实路采 + 性能)",
        "description": "专为 Alpamayo 类智能驾驶 VLA 模型设计：基于 ModelScope PhysicalAI-AV-NCore 真实 6 相机路采场景与内置场景运行开环轨迹预测（minADE_6@5s / FDE / 动作边界）、分段时延画像与真实视频轨迹回放。",
        "enable_ppl": False,
        "ppl_windows": 4,
        "enable_long_ppl": False,
        "long_context_size": 2048,
        "long_bucket_size": 512,
        "enable_spec_ab": False,
        "enable_cache_ab": False,
        "enable_thinking_ab": False,
        "enable_niah": False,
        "niah_lengths": [4096],
        "niah_depths": [50],
        "enable_perf_ladder": False,
        "perf_lengths": [512, 2048],
        "enable_tool_json": False,
        "enable_multiturn": False,
        "enable_vision_robust": False,
        "enable_vla_openloop": True,
        "vla_clip_ids": [],
        "vla_num_samples": 6,
        "vla_diffusion_steps": 10,
        "vla_temperature": 0.6,
        "vla_top_p": 0.98,
        "vla_max_cot_tokens": 128,
        "vla_render_video": True,
        "golden_set_id": "",
        "text_datasets": [],
        "vlm_datasets": [],
        "limit": 3,
        "max_tokens": 512,
        "eval_enable_thinking": False,
        "eval_temperature": 0.0,
        "eval_top_p": 1.0,
        "eval_presence_penalty": 0.0,
    },
    "alpamayo_vla_vqa": {
        "category": "vla",
        "name": "智能驾驶 VLA + 视觉问答联合评估",
        "description": "在 ModelScope NCore 真实 6 相机开环轨迹评测（K=6 候选）的基础上，叠加 RealWorldQA / MMStar 驾驶视觉理解与视觉边界鲁棒性检查。",
        "enable_ppl": False,
        "ppl_windows": 4,
        "enable_long_ppl": False,
        "long_context_size": 2048,
        "long_bucket_size": 512,
        "enable_spec_ab": False,
        "enable_cache_ab": False,
        "enable_thinking_ab": False,
        "enable_niah": False,
        "niah_lengths": [4096],
        "niah_depths": [50],
        "enable_perf_ladder": False,
        "perf_lengths": [512, 2048],
        "enable_tool_json": False,
        "enable_multiturn": False,
        "enable_vision_robust": True,
        "enable_vla_openloop": True,
        "vla_clip_ids": [],
        "vla_num_samples": 6,
        "vla_diffusion_steps": 10,
        "vla_temperature": 0.6,
        "vla_top_p": 0.98,
        "vla_max_cot_tokens": 128,
        "vla_render_video": True,
        "golden_set_id": "",
        "text_datasets": [],
        "vlm_datasets": ["real_world_qa", "mm_star"],
        "limit": 5,
        "max_tokens": 512,
        "eval_enable_thinking": False,
        "eval_temperature": 0.0,
        "eval_top_p": 1.0,
        "eval_presence_penalty": 0.0,
    },
}

SPEC_AB_PROMPTS: List[Tuple[str, str]] = [
    ("数学推理", "分步计算：一个长方形长为 19 米、宽为 24 米，它的面积和周长各是多少？"),
    ("逻辑与常识", "用三点简明概括 TCP 与 UDP 协议的核心区别。"),
]

CACHE_AB_TURNS: List[str] = [
    "请记住以下设定：项目代号为 Atlas-7，主频为 2400MHz，采用 4-bit 量化方案。请简短确认。",
    "刚才提到的项目代号和主频分别是什么？请用一句话回答。",
    "基于前面的设定，如果将该量化位宽翻倍，会变成多少 bit？只回答数字和单位。",
]


def _word_f1(candidate: str, reference: str) -> float:
    cand_tokens = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", candidate.lower())
    ref_tokens = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", reference.lower())
    if not cand_tokens and not ref_tokens:
        return 1.0
    if not cand_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(cand_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    prec = common / len(cand_tokens)
    rec = common / len(ref_tokens)
    return 2.0 * prec * rec / (prec + rec)


def has_repetition_loop(text: str) -> bool:
    """Detects degenerate n-gram repetition loops matching C++ InferenceEvaluator semantics."""
    tokens = re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]|[^\s\w]", text)
    for ngram_size, max_repeats in ((8, 4), (16, 3)):
        total = len(tokens)
        if total < ngram_size * max_repeats:
            continue
        for start in range(0, total - ngram_size * max_repeats + 1):
            pattern = tokens[start : start + ngram_size]
            repeats = 1
            pos = start + ngram_size
            while pos + ngram_size <= total and tokens[pos : pos + ngram_size] == pattern:
                repeats += 1
                pos += ngram_size
                if repeats >= max_repeats:
                    return True
    return False


def _strip_think_for_compare(text: str) -> str:
    idx = text.find("</think>")
    if idx != -1:
        return text[idx + len("</think>") :].strip()
    return text.strip()


def _venv_python() -> Optional[Path]:
    candidate = DEFAULT_VENV_DIR / "bin" / "python"
    return candidate if candidate.is_file() else None


def _has_evalscope() -> bool:
    py = _venv_python()
    if py is None:
        return False
    try:
        res = subprocess.run(
            [str(py), "-c", "import evalscope"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        return res.returncode == 0
    except Exception:
        return False


def _check_dataset_dependencies(datasets: List[str]) -> Optional[str]:
    """Preflight checks optional Python packages required by selected EvalScope datasets."""
    if not datasets:
        return None
    py = _venv_python()
    if py is None or not _has_evalscope():
        return (
            f"EvalScope environment not ready at {DEFAULT_VENV_DIR}. "
            "Run './script/run_eval.sh setup' first."
        )
    required: Dict[str, str] = {}
    for ds in datasets:
        spec = DATASET_EXTRA_MODULES.get(ds)
        if spec:
            extra_name, mods = spec
            for mod in mods:
                required[mod] = extra_name
    if not required:
        return None
    check_code = (
        "import importlib.util, json; "
        f"mods = {list(required.keys())!r}; "
        "print(json.dumps([m for m in mods if importlib.util.find_spec(m) is None]))"
    )
    try:
        out = subprocess.check_output([str(py), "-c", check_code], text=True, timeout=15).strip()
        missing = json.loads(out) if out else []
    except Exception as exc:
        return f"依赖预检执行失败: {exc}"
    if missing:
        extras = sorted({required[m] for m in missing})
        return (
            f"所选数据集缺少依赖包 {', '.join(missing)}（需要 {', '.join(extras)}）。"
            "请运行 './script/run_eval.sh setup' 或在 eval-venv 中补齐依赖后重试。"
        )
    return None


def _resolve_corpus_path(project_root: Path, log_fn: Callable[[str], None]) -> Tuple[Path, str]:
    if DEFAULT_WIKITEXT_PATH.is_file() and DEFAULT_WIKITEXT_PATH.stat().st_size > 1000:
        return DEFAULT_WIKITEXT_PATH, "wikitext-2-raw-v1 (test)"
    py = _venv_python()
    if py is not None:
        log_fn("缓存中未找到 WikiText-2 语料，尝试自动下载 wikitext-2-raw-v1 (test)...")
        dl_code = (
            "import os; from pathlib import Path; from datasets import load_dataset; "
            "os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com'); "
            f"out = Path({str(DEFAULT_WIKITEXT_PATH)!r}); out.parent.mkdir(parents=True, exist_ok=True); "
            "ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test'); "
            "out.write_text('\\n'.join(r['text'] for r in ds if r.get('text') is not None), encoding='utf-8')"
        )
        try:
            subprocess.run([str(py), "-c", dl_code], check=True, timeout=120, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if DEFAULT_WIKITEXT_PATH.is_file() and DEFAULT_WIKITEXT_PATH.stat().st_size > 1000:
                return DEFAULT_WIKITEXT_PATH, "wikitext-2-raw-v1 (test)"
        except Exception as exc:
            log_fn(f"下载 WikiText-2 失败 ({exc})，将回退至本地技术文档语料。")
    fallback = project_root / "docs" / "omni_runtime_architecture_technical_report.md"
    if fallback.is_file():
        return fallback, fallback.name
    return project_root / "README.md", "README.md"


def compute_overall(results: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregates completed PPL, benchmark, health, and mechanism A/B metrics."""
    overall: Dict[str, Any] = {}
    ppl = results.get("ppl")
    if ppl:
        overall["ppl"] = ppl.get("perplexity")
        overall["next_token_top1"] = ppl.get("top1_accuracy")
        if ppl.get("has_kld"):
            overall["mean_kld_nats"] = ppl.get("mean_kld_nats")
            overall["delta_ppl_pct"] = ppl.get("delta_ppl_pct")
            overall["kld_top1_agreement"] = ppl.get("top1_agreement")
    benches: List[Dict[str, Any]] = results.get("benchmarks") or []
    ok_benches = [b for b in benches if b.get("status", "ok") != "failed"]
    failed_names = [b.get("dataset", "?") for b in benches if b.get("status") == "failed"]
    if failed_names:
        overall["failed_datasets"] = failed_names
    text_scores = [
        b["score"]
        for b in ok_benches
        if b.get("group") == "纯文本" and isinstance(b.get("score"), (int, float))
    ]
    vlm_scores = [
        b["score"]
        for b in ok_benches
        if b.get("group") == "多模态" and isinstance(b.get("score"), (int, float))
    ]
    if text_scores:
        overall["text_avg_score"] = sum(text_scores) / len(text_scores)
    if vlm_scores:
        overall["vlm_avg_score"] = sum(vlm_scores) / len(vlm_scores)
    all_scores = text_scores + vlm_scores
    if all_scores:
        overall["overall_score"] = sum(all_scores) / len(all_scores)
    total_n = sum(int(b.get("n_samples", 0)) for b in ok_benches)
    if total_n > 0:
        overall["truncation_rate"] = (
            sum(int(b.get("truncated_count", 0)) for b in ok_benches) / total_n
        )
        overall["repetition_loop_rate"] = (
            sum(int(b.get("loop_count", 0)) for b in ok_benches) / total_n
        )
        overall["empty_answer_rate"] = (
            sum(int(b.get("empty_count", 0)) for b in ok_benches) / total_n
        )
        tps_vals = [float(b.get("avg_output_tps", 0.0)) for b in ok_benches if b.get("avg_output_tps")]
        if tps_vals:
            overall["avg_output_tps"] = sum(tps_vals) / len(tps_vals)
    mech = results.get("mechanism_ab") or {}
    if mech.get("speculative"):
        overall["spec_exact_rate"] = mech["speculative"]["exact_match_rate"]
        overall["spec_speedup"] = mech["speculative"]["speedup"]
    if mech.get("prefix_cache"):
        overall["cache_exact_rate"] = mech["prefix_cache"]["exact_match_rate"]
    if mech.get("thinking"):
        overall["thinking_speedup"] = mech["thinking"]["latency_speedup"]
    niah = results.get("niah")
    if isinstance(niah, dict) and niah.get("total_cells"):
        overall["niah_recall"] = niah.get("recall")
    perf = results.get("perf_ladder")
    if isinstance(perf, dict) and perf.get("points"):
        overall["short_ttft_ms"] = perf.get("short_ttft_ms")
        overall["long_ttft_ms"] = perf.get("long_ttft_ms")
        overall["peak_gpu_memory_gb"] = perf.get("peak_gpu_memory_gb")
        overall["ladder_min_decode_tps"] = perf.get("min_decode_tps")
    native_suites: List[Dict[str, Any]] = results.get("native_suites") or []
    ok_native = [s for s in native_suites if s.get("status", "ok") != "failed" and isinstance(s.get("score"), (int, float))]
    if ok_native:
        overall["native_avg_score"] = sum(float(s["score"]) for s in ok_native) / len(ok_native)
    for s in ok_native:
        sname = s.get("name")
        if sname == "tool_json":
            overall["tool_json_score"] = s.get("score")
        elif sname == "multiturn":
            overall["multiturn_score"] = s.get("score")
        elif sname == "vision_robust":
            overall["vision_robust_score"] = s.get("score")
        elif sname == "golden_set":
            overall["golden_set_score"] = s.get("score")
    vla = results.get("vla_openloop")
    if isinstance(vla, dict) and vla.get("num_clips"):
        overall["vla_min_ade_5s_m"] = vla.get("min_ade_5s_m")
        overall["vla_real_min_ade_5s_m"] = vla.get("real_min_ade_5s_m")
        overall["vla_real_num_clips"] = vla.get("real_num_clips", 0)
        overall["vla_min_fde_5s_m"] = vla.get("min_fde_5s_m")
        overall["vla_e2e_p50_ms"] = vla.get("e2e_p50_ms")
        overall["vla_control_hz"] = vla.get("control_hz_p50")
        overall["vla_expert_p50_ms"] = vla.get("expert_p50_ms")
        if vla.get("peak_gpu_memory_gb") is not None:
            overall["peak_gpu_memory_gb"] = vla.get("peak_gpu_memory_gb")
    return overall


def build_evaluation_summary(run: Dict[str, Any]) -> Dict[str, Any]:
    """Synthesizes human-readable verdict, per-dimension diagnoses, highlights, and advisories."""
    status = run.get("status", "")
    cfg = run.get("config") or {}
    res = run.get("results") or {}
    model_name_lower = str(run.get("model") or cfg.get("model") or "").lower()
    is_qsa_model = "qwen4" in model_name_lower
    attn_label = "GDN/QSA" if is_qsa_model else ("GDN/GQA" if "qwen3.8" in model_name_lower else "注意力/KV")
    retrieval_label = "QSA 稀疏检索" if is_qsa_model else "长上下文注意力检索"
    overall = (
        compute_overall(res)
        if status == "running" or not res.get("overall")
        else (res.get("overall") or {})
    )
    ppl = res.get("ppl")
    long_ppl = res.get("long_context_ppl")
    mech = res.get("mechanism_ab") or {}
    benchmarks: List[Dict[str, Any]] = res.get("benchmarks") or []

    dimensions: List[Dict[str, str]] = []
    highlights: List[str] = []
    warnings: List[str] = []
    severe_issues = 0
    minor_issues = 0

    # 1. Language modeling & quantization fidelity (PPL / KLD)
    if ppl:
        ppl_val = float(ppl.get("perplexity", 0.0))
        top1 = float(ppl.get("top1_accuracy", 0.0)) * 100.0
        wins = int(ppl.get("windows", 0))
        if ppl_val <= 0.0 or ppl_val > 25.0:
            lvl = "err"
            severe_issues += 1
            verdict = f"PPL 异常偏高 ({ppl_val:.2f})，需重点排查权重转换、缩放因子或算子精度。"
            warnings.append(verdict)
        elif ppl_val <= 9.0:
            lvl = "ok"
            verdict = f"语言建模健康（PPL={ppl_val:.4f}，Next-Token Top-1={top1:.2f}%，吞吐 {ppl.get('scored_tok_per_sec', 0.0):.1f} tok/s）。"
            highlights.append(f"基础语言建模表现稳健（PPL {ppl_val:.4f}，Top-1 {top1:.2f}%）")
        else:
            lvl = "warn"
            minor_issues += 1
            verdict = f"PPL 偏高 ({ppl_val:.4f})，建议扩大窗口或与更高精度参考模型做 KLD 对照。"
            warnings.append(verdict)

        if ppl.get("has_kld"):
            kld = float(ppl.get("mean_kld_nats", 0.0))
            dppl = float(ppl.get("delta_ppl_pct", 0.0))
            t1a = float(ppl.get("top1_agreement", 0.0)) * 100.0
            t5a = float(ppl.get("top5_agreement", 0.0)) * 100.0
            if kld <= 0.05 and abs(dppl) <= 1.0:
                kld_note = f"相对 {cfg.get('ref_model', '参考模型')} 几乎无损（KLD={kld:.5f} nats，Delta PPL={dppl:+.2f}%，Top-1 一致 {t1a:.1f}%）。"
                highlights.append(f"量化保真度优秀（Mean KLD {kld:.5f} nats，Top-5 一致 {t5a:.1f}%）")
            elif kld <= 0.15 and dppl <= 3.0:
                kld_note = f"处于正常 4-bit 量化保真区间（KLD={kld:.5f} nats，Delta PPL={dppl:+.2f}%，Top-1/Top-5 一致 {t1a:.1f}%/{t5a:.1f}%）。"
                highlights.append(f"量化损失可控（Delta PPL {dppl:+.2f}%，Top-5 一致 {t5a:.1f}%）")
            else:
                lvl = "err" if kld > 0.30 or dppl > 5.0 else "warn"
                if lvl == "err":
                    severe_issues += 1
                else:
                    minor_issues += 1
                kld_note = f"相对 {cfg.get('ref_model', '参考模型')} 偏离较大（KLD={kld:.5f} nats，Delta PPL={dppl:+.2f}%，Top-1 一致 {t1a:.1f}%），建议核查量化缩放与关键层精度。"
                warnings.append(kld_note)
            verdict = f"{verdict} {kld_note}"

        if wins > 0 and wins <= 4:
            warnings.append(f"当前 PPL 仅采样 {wins} 个窗口（标准误 ±{ppl.get('perplexity_se', 0.0):.2f}），作为正式发布基线建议增至 16 窗以上。")
        dimensions.append({"name": "底层语言建模 / 量化", "level": lvl, "detail": verdict})

    # 2. Long-context bucket stability
    buckets = (long_ppl or {}).get("position_buckets") or []
    if len(buckets) >= 2:
        first_ppl = float(buckets[0]["perplexity"])
        last_ppl = float(buckets[-1]["perplexity"])
        min_ppl = min(float(b["perplexity"]) for b in buckets)
        ctx = int(long_ppl.get("context_size_tokens", 0))
        if last_ppl > first_ppl * 1.5 and last_ppl > 15.0:
            lvl = "err"
            severe_issues += 1
            detail = f"{ctx}-token 尾段 PPL ({last_ppl:.2f}) 显著高于首段 ({first_ppl:.2f})，存在长上下文状态衰减或位置编码异常风险。"
            warnings.append(detail)
        elif last_ppl <= first_ppl * 1.15:
            lvl = "ok"
            detail = f"{ctx}-token 长上下文状态平稳（首桶 {first_ppl:.2f} → 最低 {min_ppl:.2f} → 尾桶 {last_ppl:.2f}），未见明显 {attn_label} 遗忘或精度崩塌。"
            highlights.append(f"{ctx}-token 长上下文位置 PPL 平稳（首桶 {first_ppl:.2f} → 尾桶 {last_ppl:.2f}）")
        else:
            lvl = "warn"
            minor_issues += 1
            detail = f"{ctx}-token 尾桶 PPL ({last_ppl:.2f}) 略高于首桶 ({first_ppl:.2f})，建议用 4K/8K 多窗口进一步复测。"
            warnings.append(detail)
        dimensions.append({"name": "长上下文稳定性", "level": lvl, "detail": detail})

    # 3. Engine mechanism A/B (Speculative + Prefix Cache + Thinking)
    if mech.get("speculative") or mech.get("prefix_cache") or mech.get("thinking"):
        parts: List[str] = []
        lvl = "ok"
        sp = mech.get("speculative")
        if sp:
            f1 = float(sp.get("avg_word_f1", 0.0))
            spd = float(sp.get("speedup", 1.0))
            tau = float(sp.get("avg_tau", 1.0))
            if f1 >= 0.85 and spd >= 1.2:
                parts.append(f"投机解码提速 {spd:.2f}x（τ={tau:.2f}），语义高度一致（WordF1={f1:.4f}）")
                highlights.append(f"投机解码加速 {spd:.2f}x（{sp['base_tps']:.1f} → {sp['spec_tps']:.1f} tok/s，τ={tau:.2f}）")
            elif f1 >= 0.70:
                lvl = "warn"
                minor_issues += 1
                parts.append(f"投机解码提速 {spd:.2f}x（τ={tau:.2f}），但存在少量数值/措辞分歧（精确一致 {sp['exact_match_rate'] * 100:.0f}%，WordF1={f1:.4f}）")
                warnings.append(f"投机解码 A/B 存在轻微输出分歧（WordF1={f1:.4f}，精确一致 {sp['exact_match_rate'] * 100:.0f}%），通常源于 Verify 批算子与单步 Decode 浮点舍入差异。")
            else:
                lvl = "err"
                severe_issues += 1
                parts.append(f"投机解码一致性偏低（WordF1={f1:.4f}），需检查草稿验证或状态回滚逻辑")
                warnings.append(f"投机解码 A/B 一致性偏低（WordF1={f1:.4f}），请重点核查状态回滚。")
        pc = mech.get("prefix_cache")
        if pc:
            f1 = float(pc.get("avg_word_f1", 0.0))
            cached_toks = int(pc.get("cached_prefix_tokens", 0))
            if cached_toks == 0:
                if lvl == "ok":
                    lvl = "warn"
                parts.append(f"多轮 Prefix Cache 未产生缓存命中（cached_tokens=0，WordF1={f1:.4f}）")
                warnings.append("多轮 Prefix Cache 测试中 cached_prefix_tokens=0（该模型架构当前未启用跨轮前缀复用，可作为后续优化方向）。")
            elif f1 >= 0.90:
                parts.append(f"多轮 Prefix Cache 命中 {cached_toks} tok 且输出高度一致（WordF1={f1:.4f}）")
                highlights.append(f"多轮 Prefix Cache 有效命中 {cached_toks} tok（WordF1={f1:.4f}）")
            else:
                lvl = "warn"
                minor_issues += 1
                parts.append(f"多轮 Prefix Cache 命中 {cached_toks} tok，但回复一致性偏低（WordF1={f1:.4f}）")
                warnings.append(f"多轮 Prefix Cache A/B 一致性偏低（WordF1={f1:.4f}），建议检查多轮状态恢复。")
        if mech.get("thinking"):
            th = mech["thinking"]
            parts.append(
                f"思考模式 A/B：ON 准确率 {th['think_accuracy'] * 100:.0f}%({th['avg_think_tokens']:.0f} tok) vs "
                f"OFF {th['fast_accuracy'] * 100:.0f}%({th['avg_fast_tokens']:.0f} tok，直出提速 {th['latency_speedup']:.2f}x)"
            )
            if th["latency_speedup"] >= 1.5 and th["fast_accuracy"] >= th["think_accuracy"]:
                highlights.append(f"直出模式 (enable_thinking=False) 在保持准确率的同时提速 {th['latency_speedup']:.2f}x")
        dimensions.append({"name": "引擎机制无损回归", "level": lvl, "detail": "；".join(parts) + "。"})

    # 3.5 Long-context NIAH retrieval heatmap
    niah = res.get("niah")
    if isinstance(niah, dict) and niah.get("total_cells"):
        rec = float(niah.get("recall", 0.0))
        max_len = max(niah.get("lengths") or [0])
        if rec >= 0.90:
            nlvl = "ok"
            ndetail = f"长上下文大海捞针召回率 {rec * 100:.1f}%（{niah['passed_cells']}/{niah['total_cells']}，最高 {max_len} tok），{retrieval_label}稳定。"
            highlights.append(f"大海捞针 (最高 {max_len} tok) 召回率 {rec * 100:.1f}%")
        elif rec >= 0.70:
            nlvl = "warn"
            minor_issues += 1
            ndetail = f"长上下文大海捞针召回率 {rec * 100:.1f}%（{niah['passed_cells']}/{niah['total_cells']}，最高 {max_len} tok），部分深位/超长格点漏检，建议查看热力图。"
            warnings.append(ndetail)
        else:
            nlvl = "err"
            severe_issues += 1
            ndetail = f"长上下文大海捞针召回率偏低（{rec * 100:.1f}%，最高 {max_len} tok），请检查 {retrieval_label} 或 RoPE 位置编码。"
            warnings.append(ndetail)
        dimensions.append({"name": "长上下文大海捞针 (NIAH)", "level": nlvl, "detail": ndetail})

    # 3.6 Context-length performance ladder
    perf = res.get("perf_ladder")
    if isinstance(perf, dict) and perf.get("points"):
        pts = perf["points"]
        p0, p_last = pts[0], pts[-1]
        pdetail = (
            f"覆盖 {p0['prompt_tokens']}→{p_last['prompt_tokens']} tok：TTFT {p0['ttft_ms']:.0f}ms→{p_last['ttft_ms']:.0f}ms，"
            f"最高 Prefill {perf.get('max_prefill_tps', 0.0):.0f} tok/s，Decode {p0['decode_tps']:.1f}→{p_last['decode_tps']:.1f} tok/s"
            f"（峰值显存 {perf.get('peak_gpu_memory_gb', 0.0):.2f} GiB）。"
        )
        plvl = "ok" if p_last["decode_tps"] >= p0["decode_tps"] * 0.55 else "warn"
        if plvl == "warn":
            minor_issues += 1
            warnings.append(f"长上下文 Decode 吞吐随长度衰减明显（{p0['decode_tps']:.1f} → {p_last['decode_tps']:.1f} tok/s），建议关注 {attn_label} KV 带宽占用。")
        else:
            highlights.append(f"性能阶梯稳健：最高 Prefill {perf.get('max_prefill_tps', 0.0):.0f} tok/s，峰值显存 {perf.get('peak_gpu_memory_gb', 0.0):.2f} GiB")
        dimensions.append({"name": "性能阶梯与资源画像", "level": plvl, "detail": pdetail})

    # 3.7 Native engineering capability suites (Tool/JSON, Multi-Turn, Vision Robustness, Golden Set)
    native_suites: List[Dict[str, Any]] = res.get("native_suites") or []
    if native_suites:
        ok_native = [s for s in native_suites if s.get("status", "ok") != "failed" and isinstance(s.get("score"), (int, float))]
        if ok_native:
            avg_nat = sum(float(s["score"]) for s in ok_native) / len(ok_native)
            segs = [f"{s.get('title', s.get('name'))} {s['score'] * 100:.1f}%" for s in ok_native]
            if avg_nat >= 0.85:
                slvl = "ok"
                highlights.append(f"工程专项套件均分 {avg_nat * 100:.1f}%（{' · '.join(segs)}）")
            elif avg_nat >= 0.65:
                slvl = "warn"
                minor_issues += 1
                warnings.append(f"部分工程专项套件存在失分（{'；'.join(segs)}），建议查看对应 Bad Cases。")
            else:
                slvl = "err"
                severe_issues += 1
                warnings.append(f"工程专项套件得分偏低（均分 {avg_nat * 100:.1f}%：{'；'.join(segs)}）。")
            dimensions.append({"name": "工具/多轮/视觉鲁棒专项", "level": slvl, "detail": "；".join(segs) + "。"})

    # 3.8 Alpamayo VLA open-loop driving trajectory evaluation
    vla = res.get("vla_openloop")
    if isinstance(vla, dict) and vla.get("num_clips"):
        ade5 = vla.get("min_ade_5s_m")
        fde5 = vla.get("min_fde_5s_m")
        e2e = float(vla.get("e2e_p50_ms", 0.0))
        hz = float(vla.get("control_hz_p50", 0.0))
        oob = float(vla.get("action_oob_rate", 0.0)) * 100.0
        if isinstance(ade5, (int, float)):
            if ade5 <= 1.2 and oob < 1.0:
                vlvl = "ok"
                highlights.append(
                    f"VLA 轨迹精度良好（minADE_{vla.get('num_samples', 1)}@5s={ade5:.3f}m，E2E P50={e2e:.0f}ms / {hz:.2f}Hz）"
                )
            elif ade5 <= 3.0:
                vlvl = "warn"
                minor_issues += 1
                warnings.append(f"VLA 轨迹误差偏大（minADE@5s={ade5:.3f}m，动作越界率 {oob:.1f}%），建议查看下方轨迹回放视频。")
            else:
                vlvl = "err"
                severe_issues += 1
                warnings.append(f"VLA 轨迹偏离显著（minADE@5s={ade5:.3f}m），请核查相机标定、历史位姿坐标系或扩散采样参数。")
            vdetail = (
                f"完成 {vla['num_clips']} 个场景 × K={vla.get('num_samples', 1)} 候选评测："
                f"minADE@5s={ade5:.3f}m，minFDE@5s={fde5 if fde5 is not None else 0.0:.3f}m，"
                f"动作越界率 {oob:.1f}%；Vision P50={vla.get('vision_p50_ms', 0.0):.1f}ms，"
                f"Expert(10步) P50={vla.get('expert_p50_ms', 0.0):.1f}ms，"
                f"端到端 P50={e2e:.1f}ms ({hz:.2f} Hz)，显存 {vla.get('peak_gpu_memory_gb', 0.0):.2f} GiB。"
            )
        else:
            vlvl = "ok"
            vdetail = (
                f"完成 {vla['num_clips']} 个无 GT 场景推理：端到端 P50={e2e:.1f}ms ({hz:.2f} Hz)，"
                f"Expert P50={vla.get('expert_p50_ms', 0.0):.1f}ms。"
            )
        dimensions.append({"name": "VLA 自动驾驶轨迹规划", "level": vlvl, "detail": vdetail})

    # 4. Task benchmarks (Text & VLM)
    if benchmarks:
        ok_benches = [
            b for b in benchmarks
            if b.get("status", "ok") != "failed" and isinstance(b.get("score"), (int, float))
        ]
        failed_benches = [b for b in benchmarks if b.get("status") == "failed"]
        if failed_benches:
            names = ", ".join(b.get("dataset", "?") for b in failed_benches)
            minor_issues += len(failed_benches)
            warnings.append(f"有 {len(failed_benches)} 项基准执行失败（{names}），其余基准已继续完成，可在下方明细查看报错。")

        if ok_benches:
            text_avg = overall.get("text_avg_score")
            vlm_avg = overall.get("vlm_avg_score")
            ov_score = overall.get("overall_score", 0.0)
            best = max(ok_benches, key=lambda b: float(b.get("score", 0.0)))
            worst = min(ok_benches, key=lambda b: float(b.get("score", 0.0)))
            total_n = sum(int(b.get("n_samples", 0)) for b in ok_benches)
            if ov_score >= 0.75:
                lvl = "warn" if failed_benches else "ok"
                highlights.append(f"任务综合均分达到 {ov_score * 100:.2f}%（最优项 {best['dataset']} {best['score'] * 100:.1f}%）")
            elif ov_score >= 0.50:
                lvl = "warn"
                minor_issues += 1
            else:
                lvl = "err"
                severe_issues += 1
                warnings.append(f"任务综合得分偏低（{ov_score * 100:.2f}%），请点开 {worst['dataset']} Bad Cases 核查失分原因。")

            seg = []
            if text_avg is not None:
                seg.append(f"纯文本均分 {text_avg * 100:.2f}%")
            if vlm_avg is not None:
                seg.append(f"多模态均分 {vlm_avg * 100:.2f}%")
            seg_part = f"{'，'.join(seg)}；" if seg else ""
            extrema = (
                f"最高 {best['dataset']} ({best['score'] * 100:.1f}%)，最低 {worst['dataset']} ({worst['score'] * 100:.1f}%)"
                if len(ok_benches) > 1
                else f"当前项 {best['dataset']} ({best['score'] * 100:.1f}%)"
            )
            detail = (
                f"共完成 {len(ok_benches)}/{len(benchmarks)} 项基准（{total_n} 样本）：{seg_part}{extrema}。"
            )
            if status != "running" and total_n < 30:
                warnings.append(f"当前任务基准总样本量仅 {total_n} 条（冒烟规模），正式对比模型优劣建议将 limit 提升至 30~100。")
            dimensions.append({"name": "任务能力表现", "level": lvl, "detail": detail})

            # 5. Thinking & generation health
            trunc = float(overall.get("truncation_rate", 0.0))
            loop = float(overall.get("repetition_loop_rate", 0.0))
            tps = float(overall.get("avg_output_tps", 0.0))
            if loop > 0.05 or trunc > 0.25:
                hlvl = "err"
                severe_issues += 1
                hdetail = f"生成健康度告警：思考截断率 {trunc * 100:.1f}%，复读循环率 {loop * 100:.1f}%，建议增大 max_tokens 或检查采样/量化稳定性。"
                warnings.append(hdetail)
            elif trunc > 0.05 or loop > 0.0:
                hlvl = "warn"
                minor_issues += 1
                hdetail = f"少量样本出现截断或复读（截断率 {trunc * 100:.1f}%，复读率 {loop * 100:.1f}%），平均输出吞吐 {tps:.1f} tok/s。"
                if trunc > 0.05:
                    warnings.append(f"有 {trunc * 100:.1f}% 样本达到 max_tokens 上限，长推理场景建议开启思考预算收敛或调大 max_tokens。")
                if loop > 0.0:
                    warnings.append(f"有 {loop * 100:.1f}% 样本出现复读循环，建议结合轻量采样（temperature/presence_penalty）抑制重复。")
            else:
                hlvl = "ok"
                hdetail = f"生成稳定性极佳：思考截断率 {trunc * 100:.1f}%、复读循环率 {loop * 100:.1f}%，平均输出吞吐 {tps:.1f} tok/s。"
                highlights.append(
                    f"思考链稳定性优秀（截断 {trunc * 100:.1f}%、复读 {loop * 100:.1f}%，均吞吐 {tps:.1f} tok/s）"
                )
            dimensions.append({"name": "思考与生成健康度", "level": hlvl, "detail": hdetail})
        else:
            severe_issues += 1
            dimensions.append({"name": "任务能力表现", "level": "err", "detail": "所有所选任务基准均执行失败，请检查日志与依赖。"})

    if status == "failed":
        grade, grade_level = "评估失败", "err"
        headline = f"评估执行异常中断：{run.get('error') or '请查看运行日志排查原因。'}"
    elif status == "cancelled":
        grade, grade_level = "已中止（部分结果）", "warn"
        headline = "评估被手动中止，以下结论仅基于已完成子项汇总。"
    elif status == "running":
        grade, grade_level = "评估进行中 · 阶段性预览", "info"
        pct_val = (run.get("progress") or {}).get("percent")
        pct_note = f"（当前进度 {pct_val:.0f}%）" if isinstance(pct_val, (int, float)) else ""
        if not dimensions:
            headline = f"模型 {run.get('model')} 评估进行中{pct_note}，正在执行首阶段评测…"
        elif severe_issues > 0:
            headline = (
                f"模型 {run.get('model')} 评估进行中{pct_note}，已完成维度检测到 {severe_issues} 项风险，"
                "最终综合评级将在全部阶段结束后汇总。"
            )
        elif minor_issues > 0:
            headline = (
                f"模型 {run.get('model')} 评估进行中{pct_note}，已完成维度整体健康（有 {minor_issues} 项待关注），"
                "最终综合评级将在全部阶段结束后汇总。"
            )
        else:
            headline = (
                f"模型 {run.get('model')} 评估进行中{pct_note}，已完成 {len(dimensions)} 个维度表现正常，"
                "最终综合评级将在全部阶段结束后汇总。"
            )
    elif not dimensions:
        grade, grade_level = "等待结果", "warn"
        headline = "暂无已完成指标可供总结。"
    elif severe_issues > 0:
        grade, grade_level = "存在异常 · 需排查", "err"
        headline = f"模型 {run.get('model')} 在 {severe_issues} 个核心维度存在明显异常，建议先根据下方风险项定位根因后再上线。"
    elif minor_issues > 0:
        grade, grade_level = "良好 · 可继续优化", "warn"
        headline = f"模型 {run.get('model')} 整体推理链路健康可用，有 {minor_issues} 个细项值得关注或扩大样本进一步验证。"
    else:
        grade, grade_level = "优秀 · 表现稳健", "ok"
        headline = f"模型 {run.get('model')} 在已测的 {len(dimensions)} 个维度全部表现健康，数值精度、任务效果与生成稳定性均达标。"

    return {
        "grade": grade,
        "grade_level": grade_level,
        "headline": headline,
        "dimensions": dimensions,
        "highlights": highlights,
        "warnings": warnings,
    }


def render_markdown_report(run: Dict[str, Any]) -> str:
    """Formats an evaluation run record as a clean Markdown report."""
    cfg = run.get("config", {})
    res = run.get("results", {})
    summary = build_evaluation_summary(run)
    lines = [
        f"# Omni-Runtime 模型评估报告：{run.get('model', '-')}",
        "",
        f"- **综合结论**: **{summary['grade']}** — {summary['headline']}",
        f"- **评估 ID**: `{run.get('id', '-')}`",
        f"- **状态**: `{run.get('status', '-')}`",
        f"- **开始时间**: {run.get('started_at_str', '-')}",
        f"- **总耗时**: {run.get('duration_sec', 0.0):.1f} s",
        f"- **预设模式**: `{cfg.get('preset', 'custom')}`",
        f"- **上下文档位**: `{cfg.get('context_tier', '-')}` (`max_context_tokens={cfg.get('max_context_tokens', '-')}`)",
        f"- **评测推理策略**: `enable_thinking={cfg.get('eval_enable_thinking', True)}` · `temp={cfg.get('eval_temperature', 0.0)}` · `top_p={cfg.get('eval_top_p', 1.0)}` · `presence_penalty={cfg.get('eval_presence_penalty', 0.0)}`",
    ]
    if cfg.get("ref_model"):
        lines.append(f"- **参考量化模型 (KLD)**: `{cfg['ref_model']}`")
    lines.append("")

    if summary["dimensions"]:
        lines += ["## 评估结论总结", ""]
        icon_map = {"ok": "✅", "warn": "⚠️", "err": "❌"}
        for d in summary["dimensions"]:
            lines.append(f"- {icon_map.get(d['level'], '•')} **{d['name']}**：{d['detail']}")
        if summary["warnings"]:
            lines += ["", "### 关注项与建议", ""]
            for w in summary["warnings"]:
                lines.append(f"- {w}")
        lines.append("")

    overall = res.get("overall", {})
    if overall:
        lines += [
            "## 综合摘要",
            "",
            "| 指标 | 数值 |",
            "| --- | ---: |",
        ]
        if overall.get("text_avg_score") is not None:
            lines.append(f"| 纯文本均分 | {overall['text_avg_score'] * 100:.2f}% |")
        if overall.get("vlm_avg_score") is not None:
            lines.append(f"| 多模态 VLM 均分 | {overall['vlm_avg_score'] * 100:.2f}% |")
        if overall.get("ppl") is not None:
            lines.append(f"| 困惑度 (PPL) | {overall['ppl']:.4f} |")
        if overall.get("mean_kld_nats") is not None:
            lines.append(f"| Mean KLD (vs Ref) | {overall['mean_kld_nats']:.5f} nats |")
        if overall.get("truncation_rate") is not None:
            lines.append(f"| 思考截断率 | {overall['truncation_rate'] * 100:.2f}% |")
        if overall.get("repetition_loop_rate") is not None:
            lines.append(f"| 复读循环率 | {overall['repetition_loop_rate'] * 100:.2f}% |")
        if overall.get("niah_recall") is not None:
            lines.append(f"| 大海捞针 (NIAH) 召回率 | {overall['niah_recall'] * 100:.2f}% |")
        if overall.get("tool_json_score") is not None:
            lines.append(f"| 工具调用 / JSON Schema | {overall['tool_json_score'] * 100:.2f}% |")
        if overall.get("multiturn_score") is not None:
            lines.append(f"| 多轮记忆与约束保持 | {overall['multiturn_score'] * 100:.2f}% |")
        if overall.get("vision_robust_score") is not None:
            lines.append(f"| 视觉边界鲁棒性 | {overall['vision_robust_score'] * 100:.2f}% |")
        if overall.get("golden_set_score") is not None:
            lines.append(f"| 自定义回归集 (Golden Set) | {overall['golden_set_score'] * 100:.2f}% |")
        if overall.get("peak_gpu_memory_gb") is not None:
            lines.append(f"| 峰值显存 | {overall['peak_gpu_memory_gb']:.2f} GiB |")
        if overall.get("vla_min_ade_5s_m") is not None:
            lines.append(f"| VLA minADE@5s | {overall['vla_min_ade_5s_m']:.4f} m |")
        if overall.get("vla_min_fde_5s_m") is not None:
            lines.append(f"| VLA minFDE@5s | {overall['vla_min_fde_5s_m']:.4f} m |")
        if overall.get("vla_e2e_p50_ms") is not None:
            lines.append(
                f"| VLA 端到端 P50 | {overall['vla_e2e_p50_ms']:.1f} ms ({overall.get('vla_control_hz', 0.0):.2f} Hz) |"
            )
        lines.append("")

    vla = res.get("vla_openloop")
    if isinstance(vla, dict) and vla.get("clips"):
        real_n = int(vla.get("real_num_clips") or 0)
        real_part = (
            f" · **真实路采 ({real_n} 场景) minADE@5s** `{vla['real_min_ade_5s_m']:.3f} m`"
            if real_n > 0 and isinstance(vla.get("real_min_ade_5s_m"), (int, float))
            else ""
        )
        lines += [
            f"## Alpamayo VLA 开环轨迹评测 (K={vla.get('num_samples', 1)}, {vla.get('diffusion_steps', 10)} 步扩散)",
            "",
            f"- **性能画像 (P50)**: Vision(22帧) `{vla.get('vision_p50_ms', 0.0):.1f} ms` · Prefill `{vla.get('prefill_tps_p50', 0.0):.0f} tok/s` · CoT Decode `{vla.get('decode_tps_p50', 0.0):.1f} tok/s` · Expert `{vla.get('expert_p50_ms', 0.0):.1f} ms` · E2E `{vla.get('e2e_p50_ms', 0.0):.1f} ms ({vla.get('control_hz_p50', 0.0):.2f} Hz)` · 显存 `{vla.get('peak_gpu_memory_gb', 0.0):.2f} GiB`{real_part}",
            "",
            "| 场景 | 类型 | 导航指令 | minADE@1s (m) | minADE@3s (m) | minADE@5s (m) | minFDE@5s (m) | 越界率 | 总耗时 (ms) | CoT 摘要 |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for c in vla["clips"]:
            fmt_m = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else "-"
            cot_short = str(c.get("reasoning_text", "")).replace("\n", " ")[:48]
            kind = "真实路采" if c.get("has_real_video") else "合成"
            lines.append(
                f"| {c.get('clip_id')} | {kind} | {c.get('nav_text', '-')} | {fmt_m(c.get('min_ade_1s_m'))} | "
                f"{fmt_m(c.get('min_ade_3s_m'))} | {fmt_m(c.get('min_ade_5s_m'))} | {fmt_m(c.get('min_fde_5s_m'))} | "
                f"{float(c.get('action_oob_rate', 0.0)) * 100:.1f}% | {float(c.get('total_wall_ms', 0.0)):.1f} | {cot_short} |"
            )
        lines.append("")

    ppl = res.get("ppl")
    if ppl:
        lines += [
            "## 底层语言建模与量化保真度 (PPL / KLD)",
            "",
            f"- 语料：`{ppl.get('corpus_label', '-')}` · 窗口：`{ppl.get('windows', 0)}` (context={ppl.get('context_size_tokens')}, stride={ppl.get('stride_tokens')}) · 评分 token：`{ppl.get('scored_tokens', 0)}`",
            f"- **Perplexity**: `{ppl.get('perplexity', 0.0):.4f} ± {ppl.get('perplexity_se', 0.0):.4f}` · **Next-Token Top-1**: `{ppl.get('top1_accuracy', 0.0) * 100:.2f}%` · 吞吐：`{ppl.get('scored_tok_per_sec', 0.0):.1f} tok/s`",
        ]
        if ppl.get("has_kld"):
            lines.append(
                f"- **KLD (vs `{cfg.get('ref_model')}`)**: Mean `{ppl.get('mean_kld_nats', 0.0):.5f}` nats (P50 `{ppl.get('kld_p50_nats', 0.0):.5f}`, P95 `{ppl.get('kld_p95_nats', 0.0):.5f}`) · Delta PPL `{ppl.get('delta_ppl_pct', 0.0):+.2f}%` · Top-1 Agree `{ppl.get('top1_agreement', 0.0) * 100:.2f}%` · Top-5 Agree `{ppl.get('top5_agreement', 0.0) * 100:.2f}%`"
            )
        lines.append("")

    long_ppl = res.get("long_context_ppl")
    if long_ppl and long_ppl.get("position_buckets"):
        lines += [
            "## 长上下文位置分桶 PPL",
            "",
            "| 位置区间 (tokens) | 评分 Token 数 | Perplexity | Next-Token Top-1 |",
            "| --- | ---: | ---: | ---: |",
        ]
        for b in long_ppl["position_buckets"]:
            lines.append(
                f"| {b['start']} - {b['end']} | {b['scored_tokens']} | {b['perplexity']:.4f} | {b['top1_accuracy'] * 100:.2f}% |"
            )
        lines.append("")

    mech = res.get("mechanism_ab") or {}
    if mech:
        lines += ["## 引擎机制无损回归 (A/B)", ""]
        if mech.get("speculative"):
            sp = mech["speculative"]
            lines.append(
                f"- **投机解码 A/B**: 精确一致率 `{sp['exact_match_rate'] * 100:.1f}%` · 平均 WordF1 `{sp['avg_word_f1']:.4f}` · Decode 加速 `{sp['speedup']:.2f}x` ({sp['base_tps']:.1f} → {sp['spec_tps']:.1f} tok/s, τ={sp['avg_tau']:.2f})"
            )
        if mech.get("prefix_cache"):
            pc = mech["prefix_cache"]
            lines.append(
                f"- **多轮 Prefix Cache A/B**: 精确一致率 `{pc['exact_match_rate'] * 100:.1f}%` · 平均 WordF1 `{pc['avg_word_f1']:.4f}` · 命中缓存 Token `{pc['cached_prefix_tokens']}`"
            )
        if mech.get("thinking"):
            th = mech["thinking"]
            lines.append(
                f"- **思考模式 ON/OFF A/B**: ON 准确率 `{th['think_accuracy'] * 100:.1f}%` (均 {th['avg_think_tokens']:.1f} tok) vs OFF `{th['fast_accuracy'] * 100:.1f}%` (均 {th['avg_fast_tokens']:.1f} tok，直出提速 `{th['latency_speedup']:.2f}x`)"
            )
        lines.append("")

    niah = res.get("niah")
    if isinstance(niah, dict) and niah.get("cells"):
        depths = niah.get("depths") or []
        header = "| 上下文长度 (tok) | " + " | ".join(f"深度 {d}%" for d in depths) + " | 长度召回率 |"
        sep = "| --- | " + " | ".join("---:" for _ in depths) + " | ---: |"
        lines += [
            f"## 长上下文大海捞针 (NIAH) — 总召回 {niah.get('recall', 0.0) * 100:.1f}% ({niah.get('passed_cells', 0)}/{niah.get('total_cells', 0)})",
            "",
            header,
            sep,
        ]
        cell_map = {(c["target_length"], c["depth_pct"]): c for c in niah["cells"]}
        for length in niah.get("lengths") or []:
            row = [f"{length}"]
            for d in depths:
                c = cell_map.get((length, d))
                row.append("✅" if (c and c.get("passed")) else "❌")
            row.append(f"{(niah.get('by_length') or {}).get(str(length), 0.0) * 100:.0f}%")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    perf = res.get("perf_ladder")
    if isinstance(perf, dict) and perf.get("points"):
        lines += [
            "## 性能阶梯压测 (TTFT / Prefill / Decode TPOT / 显存)",
            "",
            "| Prompt Token | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | TPOT (ms) | 投机 τ | 峰值显存 (GiB) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for p in perf["points"]:
            lines.append(
                f"| {p['prompt_tokens']} | {p['ttft_ms']:.1f} | {p['prefill_tps']:.1f} | {p['decode_tps']:.1f} | "
                f"{p['tpot_ms']:.2f} | {p['avg_tau']:.2f} | {p['gpu_memory_gb']:.2f} |"
            )
        lines.append("")

    native_suites = res.get("native_suites") or []
    if native_suites:
        lines += [
            "## 工程专项能力套件（工具调用 / 多轮 / 视觉鲁棒 / 业务回归）",
            "",
            "| 套件 | 得分 (95% CI) | 通过/总数 | P50 延迟 (s) | P95 延迟 (s) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for s in native_suites:
            if s.get("status") == "failed":
                lines.append(f"| {s.get('title', s.get('name'))} | 失败 | 0/0 | - | - |")
                continue
            ci = s.get("ci95") or {}
            hw = ci.get("half_width", 0.0) * 100.0
            lines.append(
                f"| {s.get('title', s.get('name'))} | {s['score'] * 100:.1f}% (±{hw:.1f}%) | "
                f"{s.get('passed', 0)}/{s.get('n_samples', 0)} | {s.get('latency_p50_sec', 0.0):.2f} | {s.get('latency_p95_sec', 0.0):.2f} |"
            )
        lines.append("")

    benchmarks = res.get("benchmarks") or []
    if benchmarks:
        lines += [
            "## 任务能力评测明细 (EvalScope)",
            "",
            "| 类别 | 数据集 | 得分 (95% CI) | 样本数 | 截断率 | 复读率 | 平均输出 tok | 吞吐 (tok/s) | P50/P95 延迟 (s) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for b in benchmarks:
            if b.get("status") == "failed":
                lines.append(
                    f"| {b.get('group', '-')} | {b.get('dataset', '-')} | 失败 | 0 | - | - | - | - | - |"
                )
                continue
            ci = b.get("ci95") or eval_suites.wilson_ci95(float(b.get("score") or 0.0), int(b.get("n_samples") or 0))
            sc = (
                f"{b['score'] * 100:.2f}% (±{ci['half_width'] * 100:.1f}%)"
                if isinstance(b.get("score"), (int, float))
                else "N/A"
            )
            p50 = b.get("latency_p50_sec") or b.get("avg_latency_sec", 0.0)
            p95 = b.get("latency_p95_sec") or b.get("avg_latency_sec", 0.0)
            lines.append(
                f"| {b.get('group', '-')} | {b.get('dataset', '-')} | {sc} | {b.get('n_samples', 0)} | "
                f"{b.get('truncation_rate', 0.0) * 100:.1f}% | {b.get('repetition_loop_rate', 0.0) * 100:.1f}% | "
                f"{b.get('avg_output_tokens', 0.0):.0f} | {b.get('avg_output_tps', 0.0):.1f} | {p50:.1f}/{p95:.1f} |"
            )
        lines.append("")

    return "\n".join(lines)


class EvalManager:
    """Coordinates single-concurrency model evaluation jobs inside omni_server.py."""

    def __init__(
        self,
        daemon: Any,
        server_port: int,
        server_host: str = "127.0.0.1",
        store_dir: Optional[Path] = None,
    ) -> None:
        self._daemon = daemon
        self._server_host = "127.0.0.1" if server_host in ("0.0.0.0", "::", "") else server_host
        self._server_port = server_port
        self._store_dir = store_dir or DEFAULT_EVAL_STORE
        self._store_dir.mkdir(parents=True, exist_ok=True)
        self._golden_store = eval_suites.GoldenSetStore()
        self._vla_store = vla_eval.VlaClipStore()
        self._lock = threading.Lock()
        self._runs: Dict[str, Dict[str, Any]] = {}
        self._active_run_id: Optional[str] = None
        self._cancel_event = threading.Event()
        self._active_daemon_req_id: Optional[str] = None
        self._active_subproc: Optional[subprocess.Popen[str]] = None
        self._evalscope_ready_cache: Optional[bool] = None
        self._load_persisted_runs()

    def _load_persisted_runs(self) -> None:
        for path in sorted(self._store_dir.glob("*.json"), reverse=True)[:50]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("id"):
                    if data.get("status") == "running":
                        data["status"] = "cancelled"
                        data["error"] = "Interrupted by server restart"
                    self._runs[data["id"]] = data
            except Exception:
                continue

    def _persist_run(self, run: Dict[str, Any]) -> None:
        target = self._store_dir / f"{run['id']}.json"
        tmp = self._store_dir / f".{run['id']}.json.tmp"
        tmp.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)

    def list_golden_sets(self) -> List[Dict[str, Any]]:
        return self._golden_store.list_sets()

    def get_golden_set(self, set_id: str) -> Optional[Dict[str, Any]]:
        return self._golden_store.get_set(set_id)

    def save_golden_set(self, set_id: str, name: str, cases_raw: Any) -> Dict[str, Any]:
        return self._golden_store.save_set(set_id, name, cases_raw)

    def delete_golden_set(self, set_id: str) -> bool:
        return self._golden_store.delete_set(set_id)

    def list_vla_clips(self) -> Dict[str, Any]:
        ncore_list = self._vla_store.list_modelscope_ncore_clips()
        return {
            "local_clips": self._vla_store.list_local_clips(),
            "modelscope_ncore": ncore_list,
            "modelscope_nurec": ncore_list,
            "modelscope_repo": vla_eval.MODELSCOPE_NCORE_REPO,
            "download_status": self._vla_store.download_status(),
            "clips_dir": str(self._vla_store.clips_dir),
        }

    def start_vla_download(
        self, clip_id: str, t0_s: float = 4.0, nav_text: str = ""
    ) -> Dict[str, Any]:
        return self._vla_store.start_modelscope_download(clip_id, t0_s=t0_s, nav_text=nav_text)

    def resolve_run_video(self, run_id: str, filename: str) -> Optional[Path]:
        safe_run = re.sub(r"[^a-zA-Z0-9_-]", "", run_id)
        safe_file = Path(filename).name
        if not safe_run or not safe_file or not safe_file.endswith((".webp", ".webm")):
            return None
        vdir = (self._store_dir / f"{safe_run}_videos").resolve()
        candidate = (vdir / safe_file).resolve()
        if candidate.parent != vdir or not candidate.is_file():
            return None
        return candidate

    def get_presets(self) -> Dict[str, Any]:
        if self._evalscope_ready_cache is None:
            self._evalscope_ready_cache = _has_evalscope()
        model_info = getattr(self._daemon, "model_info", {}) or {}
        avail_models = self._daemon.available_models()
        return {
            "models": avail_models,
            "model_categories": {m: get_model_category(m) for m in avail_models},
            "active_model": self._daemon.model_alias,
            "architecture": model_info.get("model", ""),
            "supports_actions": bool(model_info.get("supports_actions", False)),
            "context_tier": model_info.get("context_tier", "low"),
            "max_context_tokens": int(model_info.get("max_context_tokens", 100000)),
            "presets": EVAL_PRESETS,
            "text_benchmarks": TEXT_BENCHMARKS,
            "vlm_benchmarks": VLM_BENCHMARKS,
            "golden_sets": self._golden_store.list_sets(),
            "vla_local_clips": self._vla_store.list_local_clips(),
            "env": {
                "evalscope_ready": self._evalscope_ready_cache,
                "venv_dir": str(DEFAULT_VENV_DIR),
                "wikitext_cached": DEFAULT_WIKITEXT_PATH.is_file(),
            },
            "active_run_id": self._active_run_id,
        }

    def list_runs(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._runs.values())
        items.sort(key=lambda r: float(r.get("started_at", 0.0)), reverse=True)
        compact: List[Dict[str, Any]] = []
        for r in items[:50]:
            compact.append(
                {
                    "id": r["id"],
                    "model": r["model"],
                    "status": r["status"],
                    "started_at": r.get("started_at", 0.0),
                    "started_at_str": r.get("started_at_str", ""),
                    "duration_sec": round(
                        (r.get("finished_at") or time.time()) - r.get("started_at", time.time()), 1
                    )
                    if r["status"] == "running"
                    else r.get("duration_sec", 0.0),
                    "config": r.get("config", {}),
                    "progress": r.get("progress", {}),
                    "overall": (
                        compute_overall(r.get("results") or {})
                        if r["status"] == "running"
                        else (r.get("results") or {}).get("overall", {})
                    ),
                    "error": r.get("error", ""),
                }
            )
        return compact

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            copy = json.loads(json.dumps(run))
        if copy["status"] == "running":
            copy["duration_sec"] = round(time.time() - copy.get("started_at", time.time()), 1)
            res = copy.setdefault("results", {})
            res["overall"] = compute_overall(res)
        copy["summary"] = build_evaluation_summary(copy)
        return copy

    def delete_run(self, run_id: str) -> bool:
        with self._lock:
            if self._active_run_id == run_id:
                raise ValueError("Cannot delete a running evaluation; cancel it first.")
            removed = self._runs.pop(run_id, None) is not None
        path = self._store_dir / f"{run_id}.json"
        if path.is_file():
            path.unlink()
            removed = True
        vdir = self._store_dir / f"{run_id}_videos"
        if vdir.is_dir():
            shutil.rmtree(vdir, ignore_errors=True)
        return removed

    def cancel_run(self, run_id: str) -> bool:
        with self._lock:
            if self._active_run_id != run_id:
                return False
            self._cancel_event.set()
            req_id = self._active_daemon_req_id
            proc = self._active_subproc
        if req_id:
            self._daemon.send_cancel(req_id)
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
        return True

    def start_run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        model_key = str(payload.get("model") or self._daemon.model_alias).strip()
        avail = self._daemon.available_models()
        if model_key not in avail:
            raise ValueError(f"Unsupported model: {model_key}")
        ref_model = str(payload.get("ref_model") or "").strip()
        if ref_model and ref_model not in avail:
            raise ValueError(f"Unsupported ref_model: {ref_model}")
        if ref_model == model_key:
            ref_model = ""

        model_cat = get_model_category(model_key)
        default_preset = "alpamayo_vla" if model_cat == "vla" else "quick"
        preset_key = str(payload.get("preset") or default_preset).strip()
        base_cfg = dict(EVAL_PRESETS.get(preset_key, EVAL_PRESETS[default_preset]))
        model_info = getattr(self._daemon, "model_info", {}) or {}

        def _parse_int_list(raw_val: Any, fallback: List[int], lo: int, hi: int) -> List[int]:
            if isinstance(raw_val, str):
                parts = [p.strip() for p in re.split(r"[,，\s]+", raw_val) if p.strip()]
                nums = [int(p) for p in parts if p.isdigit()]
            elif isinstance(raw_val, list):
                nums = [int(x) for x in raw_val if str(x).strip().isdigit()]
            else:
                nums = list(fallback)
            cleaned = sorted({max(lo, min(hi, x)) for x in nums})
            return cleaned or list(fallback)

        golden_set_id = str(payload.get("golden_set_id", base_cfg.get("golden_set_id", "")) or "").strip()
        if golden_set_id and self._golden_store.get_set(golden_set_id) is None:
            raise ValueError(f"Unknown golden_set_id: {golden_set_id}")

        long_ctx = max(
            512, min(65536, int(payload.get("long_context_size", base_cfg["long_context_size"])))
        )
        config = {
            "preset": preset_key,
            "ref_model": ref_model,
            "context_tier": str(model_info.get("context_tier", "low")),
            "max_context_tokens": int(model_info.get("max_context_tokens", 100000)),
            "enable_ppl": bool(payload.get("enable_ppl", base_cfg["enable_ppl"])),
            "ppl_windows": max(1, min(64, int(payload.get("ppl_windows", base_cfg["ppl_windows"])))),
            "enable_long_ppl": bool(payload.get("enable_long_ppl", base_cfg["enable_long_ppl"])),
            "long_context_size": long_ctx,
            "long_bucket_size": max(
                256,
                min(
                    16384,
                    int(payload.get("long_bucket_size", max(256, long_ctx // 4))),
                ),
            ),
            "enable_spec_ab": bool(payload.get("enable_spec_ab", base_cfg["enable_spec_ab"])),
            "enable_cache_ab": bool(payload.get("enable_cache_ab", base_cfg["enable_cache_ab"])),
            "enable_thinking_ab": bool(
                payload.get("enable_thinking_ab", base_cfg.get("enable_thinking_ab", False))
            ),
            "enable_niah": bool(payload.get("enable_niah", base_cfg.get("enable_niah", False))),
            "niah_lengths": _parse_int_list(
                payload.get("niah_lengths"),
                list(base_cfg.get("niah_lengths", [4096, 8192, 16384])),
                1024,
                1000000,
            ),
            "niah_depths": _parse_int_list(
                payload.get("niah_depths"),
                list(base_cfg.get("niah_depths", [10, 50, 90])),
                0,
                100,
            ),
            "enable_perf_ladder": bool(
                payload.get("enable_perf_ladder", base_cfg.get("enable_perf_ladder", False))
            ),
            "perf_lengths": _parse_int_list(
                payload.get("perf_lengths"),
                list(base_cfg.get("perf_lengths", [512, 2048, 8192, 16384])),
                256,
                500000,
            ),
            "enable_tool_json": bool(
                payload.get("enable_tool_json", base_cfg.get("enable_tool_json", False))
            ),
            "enable_multiturn": bool(
                payload.get("enable_multiturn", base_cfg.get("enable_multiturn", False))
            ),
            "enable_vision_robust": bool(
                payload.get("enable_vision_robust", base_cfg.get("enable_vision_robust", False))
            ),
            "enable_vla_openloop": (
                model_cat == "vla"
                and bool(payload.get("enable_vla_openloop", base_cfg.get("enable_vla_openloop", False)))
            ),
            "vla_clip_ids": (
                list(
                    payload["vla_clip_ids"]
                    if "vla_clip_ids" in payload and payload["vla_clip_ids"] is not None
                    else base_cfg.get("vla_clip_ids", [])
                )
                if model_cat == "vla"
                else []
            ),
            "vla_num_samples": max(
                1, min(12, int(payload.get("vla_num_samples", base_cfg.get("vla_num_samples", 6))))
            ),
            "vla_diffusion_steps": max(
                1,
                min(50, int(payload.get("vla_diffusion_steps", base_cfg.get("vla_diffusion_steps", 10)))),
            ),
            "vla_temperature": max(
                0.0, min(1.5, float(payload.get("vla_temperature", base_cfg.get("vla_temperature", 0.6))))
            ),
            "vla_top_p": max(
                0.05, min(1.0, float(payload.get("vla_top_p", base_cfg.get("vla_top_p", 0.98))))
            ),
            "vla_max_cot_tokens": max(
                16,
                min(512, int(payload.get("vla_max_cot_tokens", base_cfg.get("vla_max_cot_tokens", 128)))),
            ),
            "vla_render_video": bool(
                payload.get("vla_render_video", base_cfg.get("vla_render_video", True))
            ),
            "golden_set_id": golden_set_id,
            "eval_enable_thinking": bool(
                payload.get("eval_enable_thinking", base_cfg.get("eval_enable_thinking", True))
            ),
            "eval_temperature": max(
                0.0, min(1.5, float(payload.get("eval_temperature", base_cfg.get("eval_temperature", 0.0))))
            ),
            "eval_top_p": max(
                0.05, min(1.0, float(payload.get("eval_top_p", base_cfg.get("eval_top_p", 1.0))))
            ),
            "eval_presence_penalty": max(
                0.0,
                min(
                    2.0,
                    float(payload.get("eval_presence_penalty", base_cfg.get("eval_presence_penalty", 0.0))),
                ),
            ),
            "text_datasets": list(
                payload["text_datasets"]
                if "text_datasets" in payload and payload["text_datasets"] is not None
                else base_cfg["text_datasets"]
            ),
            "vlm_datasets": list(
                payload["vlm_datasets"]
                if "vlm_datasets" in payload and payload["vlm_datasets"] is not None
                else base_cfg["vlm_datasets"]
            ),
            "limit": max(1, min(500, int(payload.get("limit", base_cfg["limit"])))),
            "max_tokens": max(256, min(8192, int(payload.get("max_tokens", base_cfg["max_tokens"])))),
        }

        dep_err = _check_dataset_dependencies(config["text_datasets"] + config["vlm_datasets"])
        if dep_err is not None:
            raise RuntimeError(dep_err)

        with self._lock:
            if self._active_run_id is not None:
                raise RuntimeError(f"Another evaluation is already running: {self._active_run_id}")
            run_id = f"eval_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            now = time.time()
            run: Dict[str, Any] = {
                "id": run_id,
                "model": model_key,
                "status": "running",
                "started_at": now,
                "started_at_str": datetime.datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"),
                "finished_at": None,
                "duration_sec": 0.0,
                "config": config,
                "progress": {"stage": "初始化", "pct": 0, "message": "准备启动评估..."},
                "logs": [],
                "results": {
                    "ppl": None,
                    "long_context_ppl": None,
                    "niah": None,
                    "perf_ladder": None,
                    "mechanism_ab": {},
                    "native_suites": [],
                    "vla_openloop": None,
                    "benchmarks": [],
                    "overall": {},
                },
                "error": "",
            }
            self._runs[run_id] = run
            self._active_run_id = run_id
            self._cancel_event.clear()
            self._persist_run(run)

        worker = threading.Thread(target=self._execute_run, args=(run_id,), daemon=True)
        worker.start()
        return self.get_run(run_id) or run

    def _log(self, run_id: str, msg: str) -> None:
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        with self._lock:
            run = self._runs.get(run_id)
            if run is not None:
                logs: List[str] = run["logs"]
                logs.append(line)
                if len(logs) > 150:
                    del logs[: len(logs) - 150]

    def _set_progress(self, run_id: str, stage: str, pct: int, message: str) -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is not None:
                run["progress"] = {
                    "stage": stage,
                    "pct": max(0, min(100, int(pct))),
                    "message": message,
                }
                self._persist_run(run)

    def _run_daemon_generate(
        self,
        messages: List[Dict[str, Any]],
        max_new_tokens: int,
        is_speculative: bool,
        enable_prefix_cache: bool,
        enable_thinking: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
        presence_penalty: float = 0.0,
        image_path: str = "",
        thinking_budget_tokens: int = 0,
    ) -> Tuple[str, Dict[str, Any]]:
        req_id = f"evalgen-{uuid.uuid4().hex[:10]}"
        cmd = {
            "type": "generate",
            "id": req_id,
            "messages": messages,
            "image_path": image_path,
            "max_new_tokens": max_new_tokens,
            "thinking_budget_tokens": thinking_budget_tokens,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": 0,
            "presence_penalty": float(presence_penalty),
            "seed": 42 if (temperature > 0.0 or presence_penalty > 0.0) else 0,
            "enable_thinking": bool(enable_thinking),
            "is_speculative_enabled": is_speculative,
            "enable_prefix_cache": enable_prefix_cache,
            "auto_clamp_max_new_tokens": True,
            "stop_sequences": [],
        }
        chunks: List[str] = []
        done_event: Dict[str, Any] = {}
        with self._lock:
            self._active_daemon_req_id = req_id
        try:
            for ev in self._daemon.generate(req_id, cmd):
                etype = ev.get("type")
                if etype == "token":
                    chunks.append(ev.get("text", ""))
                elif etype == "done":
                    done_event = ev
                elif etype == "error":
                    raise RuntimeError(ev.get("message", "daemon generation failed"))
        finally:
            with self._lock:
                self._active_daemon_req_id = None
        return "".join(chunks), done_event

    def _run_daemon_predict_trajectory(self, run_id: str, command: Dict[str, Any]) -> Dict[str, Any]:
        req_id = f"evalvla-{uuid.uuid4().hex[:10]}"
        payload = dict(command)
        payload["type"] = "predict_trajectory"
        payload["id"] = req_id
        done_event: Dict[str, Any] = {}
        with self._lock:
            self._active_daemon_req_id = req_id
        try:
            for ev in self._daemon.generate(req_id, payload):
                etype = ev.get("type")
                if etype == "trajectory_done":
                    done_event = ev
                elif etype == "error":
                    raise RuntimeError(ev.get("message", "daemon predict_trajectory failed"))
        finally:
            with self._lock:
                self._active_daemon_req_id = None
        return done_event

    def _run_daemon_eval_logits(
        self,
        run_id: str,
        stage_label: str,
        command: Dict[str, Any],
        on_window: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        req_id = f"evallgt-{uuid.uuid4().hex[:10]}"
        payload = dict(command)
        payload["type"] = "eval_logits"
        payload["id"] = req_id
        done_event: Dict[str, Any] = {}
        with self._lock:
            self._active_daemon_req_id = req_id
        try:
            for ev in self._daemon.generate(req_id, payload):
                etype = ev.get("type")
                if etype == "eval_progress":
                    self._log(
                        run_id,
                        f"{stage_label} 窗口 {ev['window_index']}/{ev['total_windows']}: "
                        f"PPL={ev['running_ppl']:.4f}, Top1={ev['window_top1'] * 100:.2f}%"
                        + (
                            f", KLD={ev['running_kld_nats']:.5f}"
                            if ev.get("has_kld")
                            else ""
                        ),
                    )
                    if on_window is not None:
                        on_window(ev)
                elif etype == "eval_done":
                    done_event = ev
                elif etype == "error":
                    raise RuntimeError(ev.get("message", "daemon eval_logits failed"))
        finally:
            with self._lock:
                self._active_daemon_req_id = None
        return done_event

    def _execute_run(self, run_id: str) -> None:
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"omni_{run_id}_"))
        try:
            run = self._runs[run_id]
            model_key: str = run["model"]
            cfg: Dict[str, Any] = run["config"]
            ref_model: str = cfg.get("ref_model", "")

            # Compute total step budget for smooth progress bar.
            all_eval_datasets: List[Tuple[str, str]] = (
                [("纯文本", d) for d in cfg["text_datasets"]]
                + [("多模态", d) for d in cfg["vlm_datasets"]]
            )
            total_steps = (
                1  # model switch/check
                + (2 if (cfg["enable_ppl"] and ref_model) else (1 if cfg["enable_ppl"] else 0))
                + (1 if cfg["enable_long_ppl"] else 0)
                + (1 if cfg.get("enable_niah") else 0)
                + (1 if cfg.get("enable_perf_ladder") else 0)
                + (1 if cfg["enable_spec_ab"] else 0)
                + (1 if cfg["enable_cache_ab"] else 0)
                + (1 if cfg.get("enable_thinking_ab") else 0)
                + (1 if cfg.get("enable_tool_json") else 0)
                + (1 if cfg.get("enable_multiturn") else 0)
                + (1 if cfg.get("enable_vision_robust") else 0)
                + (1 if cfg.get("enable_vla_openloop") else 0)
                + (1 if cfg.get("golden_set_id") else 0)
                + len(all_eval_datasets)
            )
            done_steps = 0

            def _pct(extra: float = 0.0) -> int:
                return int(round(100.0 * (done_steps + extra) / max(1, total_steps)))

            def _check_cancel() -> None:
                if self._cancel_event.is_set():
                    raise InterruptedError("Evaluation cancelled by user")

            corpus_path: Optional[Path] = None
            corpus_label = ""
            if cfg["enable_ppl"] or cfg["enable_long_ppl"]:
                corpus_path, corpus_label = _resolve_corpus_path(
                    self._daemon.project_root, lambda m: self._log(run_id, m)
                )

            # 1. Optional reference logits dump for KLD before switching to target model.
            ref_logits_path = ""
            if cfg["enable_ppl"] and ref_model and corpus_path is not None:
                _check_cancel()
                self._set_progress(run_id, "参考模型导出 Logits", _pct(), f"切换至参考模型 {ref_model}...")
                self._log(run_id, f"切换至参考模型 {ref_model} 导出 KLD 基准 logits...")
                self._daemon.switch_model(ref_model)
                ref_logits_path = str(tmp_dir / f"{ref_model}_ref.bin")
                self._run_daemon_eval_logits(
                    run_id,
                    f"参考({ref_model})",
                    {
                        "text_file": str(corpus_path),
                        "dump_logits_path": ref_logits_path,
                        "context_size_tokens": 512,
                        "stride_tokens": 256,
                        "max_windows": cfg["ppl_windows"],
                        "bucket_size_tokens": 0,
                        "is_full_first_window": False,
                    },
                )
                done_steps += 1

            # 2. Switch to target model.
            _check_cancel()
            self._set_progress(run_id, "加载目标模型", _pct(), f"确认/切换至 {model_key}...")
            if self._daemon.model_alias != model_key:
                self._log(run_id, f"热切换常驻推理引擎至 {model_key}...")
                self._daemon.switch_model(model_key)
            else:
                self._log(run_id, f"复用当前已加载常驻模型 {model_key}（零冷启动耗时）")
            model_info = self._daemon.model_info
            with self._lock:
                run["config"]["context_tier"] = str(model_info.get("context_tier", run["config"].get("context_tier", "low")))
                run["config"]["max_context_tokens"] = int(model_info.get("max_context_tokens", run["config"].get("max_context_tokens", 100000)))
                self._persist_run(run)
            done_steps += 1

            # 3. Short-window PPL (+ KLD if ref_logits_path).
            if cfg["enable_ppl"] and corpus_path is not None:
                _check_cancel()
                self._set_progress(
                    run_id,
                    "短窗 PPL / KLD",
                    _pct(),
                    f"正在评估 {corpus_label} ({cfg['ppl_windows']} 窗口)...",
                )
                ppl_cmd: Dict[str, Any] = {
                    "context_size_tokens": 512,
                    "stride_tokens": 256,
                    "max_windows": cfg["ppl_windows"],
                    "bucket_size_tokens": 0,
                    "is_full_first_window": False,
                }
                if ref_logits_path:
                    ppl_cmd["kld_ref_path"] = ref_logits_path
                else:
                    ppl_cmd["text_file"] = str(corpus_path)
                ppl_res = self._run_daemon_eval_logits(run_id, "短窗PPL", ppl_cmd)
                if ppl_res.get("is_cancelled"):
                    raise InterruptedError("Evaluation cancelled by user")
                ppl_res["corpus_label"] = corpus_label
                with self._lock:
                    run["results"]["ppl"] = ppl_res
                    self._persist_run(run)
                done_steps += 1

            # 4. Long-context position-bucketed PPL.
            if cfg["enable_long_ppl"] and corpus_path is not None:
                _check_cancel()
                max_ctx = int(model_info.get("max_context_tokens", 8192))
                long_ctx = min(cfg["long_context_size"], max_ctx)
                bucket = min(cfg["long_bucket_size"], long_ctx)
                long_windows = 4 if long_ctx <= 4096 else 2
                self._set_progress(
                    run_id,
                    "长上下文分桶 PPL",
                    _pct(),
                    f"评估 {long_ctx}-token 长上下文位置稳定性 ({long_windows} 窗, 桶宽 {bucket})...",
                )
                long_res = self._run_daemon_eval_logits(
                    run_id,
                    f"长上下文({long_ctx})",
                    {
                        "text_file": str(corpus_path),
                        "context_size_tokens": long_ctx,
                        "stride_tokens": long_ctx,
                        "max_windows": long_windows,
                        "bucket_size_tokens": bucket,
                        "is_full_first_window": True,
                    },
                )
                if long_res.get("is_cancelled"):
                    raise InterruptedError("Evaluation cancelled by user")
                long_res["corpus_label"] = corpus_label
                with self._lock:
                    run["results"]["long_context_ppl"] = long_res
                    self._persist_run(run)
                done_steps += 1

            # 5. Speculative decoding lossless A/B.
            if cfg["enable_spec_ab"]:
                _check_cancel()
                if model_info.get("has_draft"):
                    self._set_progress(run_id, "投机解码无损 A/B", _pct(), "对比开启与关闭投机解码的输出一致性与加速比...")
                    spec_ab = self._run_speculative_ab(run_id)
                    with self._lock:
                        run["results"]["mechanism_ab"]["speculative"] = spec_ab
                        self._persist_run(run)
                else:
                    self._log(run_id, f"模型 {model_key} 未配置独立草稿模型，跳过投机解码 A/B。")
                done_steps += 1

            # 6. Multi-turn Prefix Cache lossless A/B.
            if cfg["enable_cache_ab"]:
                _check_cancel()
                self._set_progress(run_id, "多轮 Prefix Cache A/B", _pct(), "对比开启与关闭多轮前缀缓存的输出一致性...")
                cache_ab = self._run_prefix_cache_ab(run_id)
                with self._lock:
                    run["results"]["mechanism_ab"]["prefix_cache"] = cache_ab
                    self._persist_run(run)
                done_steps += 1

            # 6.2 Thinking ON/OFF A/B.
            if cfg.get("enable_thinking_ab"):
                _check_cancel()
                self._set_progress(run_id, "思考模式 ON/OFF A/B", _pct(), "对比深度思考与直出模式的准确率、Token 成本与耗时...")
                try:
                    th_ab = eval_suites.run_thinking_ab(
                        self._run_daemon_generate,
                        lambda m: self._log(run_id, m),
                        _check_cancel,
                    )
                    with self._lock:
                        run["results"]["mechanism_ab"]["thinking"] = th_ab
                        self._persist_run(run)
                except InterruptedError:
                    raise
                except Exception as exc:
                    self._log(run_id, f"思考模式 A/B 执行失败，已跳过: {exc}")
                done_steps += 1

            # 6.3 Long-context Needle-in-a-Haystack (NIAH) heatmap.
            max_ctx = int(model_info.get("max_context_tokens", 100000))
            if cfg.get("enable_niah"):
                _check_cancel()
                self._set_progress(
                    run_id,
                    "长上下文大海捞针 (NIAH)",
                    _pct(),
                    f"评测长度 {cfg['niah_lengths']} × 深度 {cfg['niah_depths']}% 检索召回热力图...",
                )
                try:
                    niah_res = eval_suites.run_niah_suite(
                        self._run_daemon_generate,
                        max_ctx,
                        cfg["niah_lengths"],
                        cfg["niah_depths"],
                        lambda m: self._log(run_id, m),
                        _check_cancel,
                    )
                    with self._lock:
                        run["results"]["niah"] = niah_res
                        self._persist_run(run)
                except InterruptedError:
                    raise
                except Exception as exc:
                    self._log(run_id, f"长上下文大海捞针 (NIAH) 执行失败，已跳过: {exc}")
                done_steps += 1

            # 6.4 Context-length Performance Ladder (TTFT / Prefill / Decode TPOT / VRAM).
            if cfg.get("enable_perf_ladder"):
                _check_cancel()
                self._set_progress(
                    run_id,
                    "性能阶梯压测 (TTFT/TPOT)",
                    _pct(),
                    f"评测长度阶梯 {cfg['perf_lengths']} 下的首字延迟、解码吞吐与显存占用...",
                )
                try:
                    perf_res = eval_suites.run_perf_ladder(
                        self._run_daemon_generate,
                        max_ctx,
                        cfg["perf_lengths"],
                        64,
                        lambda m: self._log(run_id, m),
                        _check_cancel,
                    )
                    with self._lock:
                        run["results"]["perf_ladder"] = perf_res
                        self._persist_run(run)
                except InterruptedError:
                    raise
                except Exception as exc:
                    self._log(run_id, f"性能阶梯压测执行失败，已跳过: {exc}")
                done_steps += 1

            def _record_native_suite(suite_name: str, title: str, fn: Callable[[], Dict[str, Any]]) -> None:
                try:
                    sres = fn()
                    sres["status"] = "ok"
                    with self._lock:
                        run["results"].setdefault("native_suites", []).append(sres)
                        self._persist_run(run)
                except InterruptedError:
                    raise
                except Exception as exc:
                    with self._lock:
                        run["results"].setdefault("native_suites", []).append(
                            {
                                "name": suite_name,
                                "title": title,
                                "status": "failed",
                                "error": str(exc),
                                "score": None,
                                "n_samples": 0,
                                "passed": 0,
                                "bad_cases": [],
                            }
                        )
                        self._persist_run(run)
                    self._log(run_id, f"专项套件 {title} 执行失败，已隔离: {exc}")

            # 6.5 Tool Calling & JSON Schema Compliance.
            if cfg.get("enable_tool_json"):
                _check_cancel()
                self._set_progress(run_id, "工具调用与 JSON Schema", _pct(), "校验严格 JSON 合法率、Schema 类型与函数参数抽取...")
                _record_native_suite(
                    "tool_json",
                    "工具调用与 JSON Schema",
                    lambda: eval_suites.run_tool_json_suite(
                        self._run_daemon_generate,
                        cfg["eval_enable_thinking"],
                        cfg["eval_temperature"],
                        cfg["eval_top_p"],
                        cfg["eval_presence_penalty"],
                        lambda m: self._log(run_id, m),
                        _check_cancel,
                    ),
                )
                done_steps += 1

            # 6.6 Multi-Turn Memory & Instruction Retention.
            if cfg.get("enable_multiturn"):
                _check_cancel()
                self._set_progress(run_id, "多轮记忆与指令保持", _pct(), "运行多轮状态修正、跨轮指代与格式约束保持测试...")
                _record_native_suite(
                    "multiturn",
                    "多轮记忆与指令保持",
                    lambda: eval_suites.run_multiturn_suite(
                        self._run_daemon_generate,
                        cfg["eval_enable_thinking"],
                        cfg["eval_temperature"],
                        cfg["eval_top_p"],
                        cfg["eval_presence_penalty"],
                        lambda m: self._log(run_id, m),
                        _check_cancel,
                    ),
                )
                done_steps += 1

            # 6.7 Visual Boundary Robustness.
            if cfg.get("enable_vision_robust"):
                _check_cancel()
                if model_info.get("supports_images", True):
                    self._set_progress(run_id, "视觉边界鲁棒性", _pct(), "测试超大分辨率 Bicubic、极端长宽比、WebP/RGBA 与 ViT 缓存...")
                    _record_native_suite(
                        "vision_robust",
                        "视觉边界鲁棒性",
                        lambda: eval_suites.run_vision_robust_suite(
                            self._run_daemon_generate,
                            tmp_dir,
                            lambda m: self._log(run_id, m),
                            _check_cancel,
                        ),
                    )
                else:
                    self._log(run_id, f"模型 {model_key} 不支持图像输入，跳过视觉边界鲁棒性测试。")
                done_steps += 1

            # 6.75 Alpamayo VLA Open-Loop Trajectory Evaluation.
            if cfg.get("enable_vla_openloop"):
                _check_cancel()
                if model_info.get("supports_actions", False):
                    self._set_progress(
                        run_id,
                        "VLA 自动驾驶轨迹评测",
                        _pct(),
                        f"运行开环 6 相机轨迹评测 (K={cfg['vla_num_samples']}, {cfg['vla_diffusion_steps']} 步扩散)...",
                    )
                    videos_dir = self._store_dir / f"{run_id}_videos"
                    vla_res = vla_eval.run_vla_openloop_eval(
                        predict_fn=lambda cmd: self._run_daemon_predict_trajectory(run_id, cmd),
                        clip_store=self._vla_store,
                        clip_ids=cfg.get("vla_clip_ids") or [],
                        num_samples=cfg["vla_num_samples"],
                        diffusion_steps=cfg["vla_diffusion_steps"],
                        temperature=cfg["vla_temperature"],
                        top_p=cfg["vla_top_p"],
                        max_cot_tokens=cfg["vla_max_cot_tokens"],
                        render_video=cfg["vla_render_video"],
                        videos_dir=videos_dir,
                        log_fn=lambda m: self._log(run_id, m),
                        cancel_fn=_check_cancel,
                        on_clip_done=lambda i, n: self._set_progress(
                            run_id,
                            "VLA 自动驾驶轨迹评测",
                            _pct(i / max(1, n)),
                            f"已完成 {i}/{n} 个驾驶场景...",
                        ),
                    )
                    with self._lock:
                        run["results"]["vla_openloop"] = vla_res
                        self._persist_run(run)
                else:
                    self._log(run_id, f"模型 {model_key} 非 Alpamayo VLA 架构，跳过 VLA 轨迹评测。")
                done_steps += 1

            # 6.8 Custom Golden Set regression.
            if cfg.get("golden_set_id"):
                _check_cancel()
                gset = self._golden_store.get_set(cfg["golden_set_id"])
                if gset is not None:
                    self._set_progress(
                        run_id,
                        f"自定义回归集: {gset.get('name', gset['id'])}",
                        _pct(),
                        f"运行 {len(gset.get('cases') or [])} 条业务回归用例...",
                    )
                    _record_native_suite(
                        "golden_set",
                        f"自定义回归集 ({gset.get('name', gset['id'])})",
                        lambda: eval_suites.run_golden_set(
                            gset,
                            self._run_daemon_generate,
                            cfg["max_tokens"],
                            cfg["eval_enable_thinking"],
                            cfg["eval_temperature"],
                            cfg["eval_top_p"],
                            cfg["eval_presence_penalty"],
                            lambda m: self._log(run_id, m),
                            _check_cancel,
                        ),
                    )
                done_steps += 1

            # 7. EvalScope Text & Single-Image VLM benchmarks (fault-isolated per dataset).
            for group_label, ds_name in all_eval_datasets:
                _check_cancel()
                per_subset_limit = compute_per_subset_limit(ds_name, cfg["limit"])
                subset_cnt = DATASET_SUBSET_COUNTS.get(ds_name, 1)
                self._set_progress(
                    run_id,
                    f"{group_label}基准: {ds_name}",
                    _pct(),
                    f"运行 EvalScope 数据集 {ds_name} (目标≤{cfg['limit']}题，{subset_cnt}子集×{per_subset_limit})...",
                )
                self._log(
                    run_id,
                    f"开始运行 EvalScope [{group_label}] {ds_name} "
                    f"(target_limit={cfg['limit']}, per_subset_limit={per_subset_limit}, subsets={subset_cnt})...",
                )
                try:
                    ds_result = self._run_evalscope_dataset(
                        run_id=run_id,
                        model_key=model_key,
                        dataset=ds_name,
                        group_label=group_label,
                        limit=per_subset_limit,
                        max_tokens=cfg["max_tokens"],
                        work_dir=tmp_dir / f"es_{ds_name}",
                        enable_thinking=cfg["eval_enable_thinking"],
                        temperature=cfg["eval_temperature"],
                        top_p=cfg["eval_top_p"],
                        presence_penalty=cfg["eval_presence_penalty"],
                    )
                    ds_result["status"] = "ok"
                    with self._lock:
                        run["results"]["benchmarks"].append(ds_result)
                        self._persist_run(run)
                    self._log(
                        run_id,
                        f"完成 {ds_name}: score={ds_result['score'] * 100:.2f}% "
                        f"(n={ds_result['n_samples']}, trunc={ds_result['truncation_rate'] * 100:.1f}%, "
                        f"loop={ds_result['repetition_loop_rate'] * 100:.1f}%, tps={ds_result['avg_output_tps']:.1f})",
                    )
                except InterruptedError:
                    raise
                except Exception as ds_exc:
                    failed_entry = {
                        "dataset": ds_name,
                        "group": group_label,
                        "status": "failed",
                        "error": str(ds_exc),
                        "score": None,
                        "n_samples": 0,
                        "truncated_count": 0,
                        "loop_count": 0,
                        "empty_count": 0,
                        "truncation_rate": 0.0,
                        "repetition_loop_rate": 0.0,
                        "empty_answer_rate": 0.0,
                        "avg_output_tokens": 0.0,
                        "avg_output_tps": 0.0,
                        "avg_latency_sec": 0.0,
                        "bad_cases": [],
                    }
                    with self._lock:
                        run["results"]["benchmarks"].append(failed_entry)
                        self._persist_run(run)
                    self._log(run_id, f"数据集 {ds_name} 执行失败，已隔离并继续后续评测: {ds_exc}")
                done_steps += 1

            # 8. Aggregate overall summary metrics.
            with self._lock:
                run["results"]["overall"] = self._compute_overall(run["results"])
                run["status"] = "completed"
                run["finished_at"] = time.time()
                run["duration_sec"] = round(run["finished_at"] - run["started_at"], 1)
                run["progress"] = {"stage": "已完成", "pct": 100, "message": "全部评估指标已完成汇总"}
                self._persist_run(run)
            self._log(run_id, f"模型 {model_key} 评估全部完成！总耗时 {run['duration_sec']:.1f}s")
        except InterruptedError as exc:
            self._log(run_id, f"评估已取消: {exc}")
            with self._lock:
                run = self._runs[run_id]
                run["results"]["overall"] = self._compute_overall(run["results"])
                run["status"] = "cancelled"
                run["finished_at"] = time.time()
                run["duration_sec"] = round(run["finished_at"] - run["started_at"], 1)
                run["progress"] = {"stage": "已取消", "pct": run["progress"].get("pct", 0), "message": str(exc)}
                self._persist_run(run)
        except Exception as exc:
            self._log(run_id, f"评估失败: {exc}")
            with self._lock:
                run = self._runs[run_id]
                run["results"]["overall"] = self._compute_overall(run["results"])
                run["status"] = "failed"
                run["error"] = str(exc)
                run["finished_at"] = time.time()
                run["duration_sec"] = round(run["finished_at"] - run["started_at"], 1)
                run["progress"] = {"stage": "失败", "pct": run["progress"].get("pct", 0), "message": str(exc)}
                self._persist_run(run)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            with self._lock:
                self._active_run_id = None
                self._active_subproc = None
                self._active_daemon_req_id = None

    def _run_speculative_ab(self, run_id: str) -> Dict[str, Any]:
        cases: List[Dict[str, Any]] = []
        exact_hits = 0
        f1_sum = 0.0
        base_tps_list: List[float] = []
        spec_tps_list: List[float] = []
        tau_list: List[float] = []
        accept_list: List[float] = []
        for label, prompt in SPEC_AB_PROMPTS:
            if self._cancel_event.is_set():
                raise InterruptedError("Evaluation cancelled by user")
            msgs = [{"role": "user", "content": prompt, "has_image": False}]
            spec_text, spec_stats = self._run_daemon_generate(msgs, 1024, True, False)
            base_text, base_stats = self._run_daemon_generate(msgs, 1024, False, False)
            a = _strip_think_for_compare(spec_text)
            b = _strip_think_for_compare(base_text)
            is_exact = (spec_text.strip() == base_text.strip()) or (a == b)
            f1 = _word_f1(a, b)
            if is_exact:
                exact_hits += 1
            f1_sum += f1
            s_tps = float(spec_stats.get("decode_tps", 0.0))
            b_tps = float(base_stats.get("decode_tps", 0.0))
            if s_tps > 0:
                spec_tps_list.append(s_tps)
            if b_tps > 0:
                base_tps_list.append(b_tps)
            tau_list.append(float(spec_stats.get("avg_tok_per_step", 1.0)))
            accept_list.append(float(spec_stats.get("spec_accept_rate", 0.0)))
            cases.append(
                {
                    "label": label,
                    "is_exact": is_exact,
                    "word_f1": round(f1, 4),
                    "base_tps": round(b_tps, 2),
                    "spec_tps": round(s_tps, 2),
                    "tau": round(float(spec_stats.get("avg_tok_per_step", 1.0)), 2),
                }
            )
            self._log(
                run_id,
                f"投机 A/B [{label}]: exact={is_exact}, F1={f1:.4f}, {b_tps:.1f} -> {s_tps:.1f} tok/s",
            )
        avg_base = sum(base_tps_list) / max(1, len(base_tps_list))
        avg_spec = sum(spec_tps_list) / max(1, len(spec_tps_list))
        return {
            "total_cases": len(cases),
            "exact_match_rate": exact_hits / max(1, len(cases)),
            "avg_word_f1": f1_sum / max(1, len(cases)),
            "base_tps": round(avg_base, 2),
            "spec_tps": round(avg_spec, 2),
            "speedup": round(avg_spec / avg_base, 2) if avg_base > 0 else 1.0,
            "avg_tau": round(sum(tau_list) / max(1, len(tau_list)), 2),
            "avg_accept_rate": sum(accept_list) / max(1, len(accept_list)),
            "cases": cases,
        }

    def _run_prefix_cache_ab(self, run_id: str) -> Dict[str, Any]:
        def _run_conversation(enable_cache: bool) -> Tuple[List[str], int, float]:
            history: List[Dict[str, Any]] = []
            answers: List[str] = []
            cached_toks = 0
            prefill_ms = 0.0
            for turn_text in CACHE_AB_TURNS:
                if self._cancel_event.is_set():
                    raise InterruptedError("Evaluation cancelled by user")
                history.append({"role": "user", "content": turn_text, "has_image": False})
                reply, stats = self._run_daemon_generate(history, 256, True, enable_cache)
                clean = _strip_think_for_compare(reply)
                answers.append(clean)
                history.append({"role": "assistant", "content": clean, "has_image": False})
                cached_toks += int(stats.get("cached_prefix_tokens", 0))
                prefill_ms += float(stats.get("prefill_time_ms", 0.0))
            return answers, cached_toks, prefill_ms

        cached_ans, cached_toks, cached_prefill_ms = _run_conversation(True)
        fresh_ans, _, fresh_prefill_ms = _run_conversation(False)
        exact_hits = 0
        f1_sum = 0.0
        turns: List[Dict[str, Any]] = []
        for idx, (ca, fa) in enumerate(zip(cached_ans, fresh_ans), start=1):
            is_exact = ca == fa
            f1 = _word_f1(ca, fa)
            if is_exact:
                exact_hits += 1
            f1_sum += f1
            turns.append({"turn": idx, "is_exact": is_exact, "word_f1": round(f1, 4)})
        self._log(
            run_id,
            f"多轮 Prefix Cache A/B: exact={exact_hits}/{len(turns)}, "
            f"F1={f1_sum / max(1, len(turns)):.4f}, cached_tok={cached_toks}",
        )
        return {
            "total_turns": len(turns),
            "exact_match_rate": exact_hits / max(1, len(turns)),
            "avg_word_f1": f1_sum / max(1, len(turns)),
            "cached_prefix_tokens": cached_toks,
            "cached_prefill_ms": round(cached_prefill_ms, 1),
            "fresh_prefill_ms": round(fresh_prefill_ms, 1),
            "turns": turns,
        }

    def _run_evalscope_dataset(
        self,
        run_id: str,
        model_key: str,
        dataset: str,
        group_label: str,
        limit: int,
        max_tokens: int,
        work_dir: Path,
        enable_thinking: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
        presence_penalty: float = 0.0,
    ) -> Dict[str, Any]:
        py = _venv_python()
        if py is None:
            raise RuntimeError(f"EvalScope virtualenv not found at {DEFAULT_VENV_DIR}")
        out_json = work_dir / "result.json"
        work_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(py),
            str(Path(__file__).resolve()),
            "--worker",
            "--model",
            model_key,
            "--dataset",
            dataset,
            "--group",
            group_label,
            "--api-url",
            f"http://{self._server_host}:{self._server_port}/v1",
            "--limit",
            str(limit),
            "--max-tokens",
            str(max_tokens),
            "--temperature",
            str(temperature),
            "--top-p",
            str(top_p),
            "--presence-penalty",
            str(presence_penalty),
            "--enable-thinking",
            "1" if enable_thinking else "0",
            "--work-dir",
            str(work_dir),
            "--out-json",
            str(out_json),
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with self._lock:
            self._active_subproc = proc
        tail_lines: Deque[str] = deque(maxlen=20)
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", raw).strip()
            if not line:
                continue
            tail_lines.append(line)
            if any(k in line for k in ("INFO:", "ERROR", "Predicting", "Reviewing", "Report")):
                self._log(run_id, f"[EvalScope/{dataset}] {line[-140:]}")
        rc = proc.wait()
        with self._lock:
            self._active_subproc = None
        if self._cancel_event.is_set():
            raise InterruptedError("Evaluation cancelled by user")
        if rc != 0 or not out_json.is_file():
            err_tail = " | ".join(list(tail_lines)[-4:])
            raise RuntimeError(f"EvalScope dataset '{dataset}' failed (exit={rc}): {err_tail}")
        return json.loads(out_json.read_text(encoding="utf-8"))

    @staticmethod
    def _compute_overall(results: Dict[str, Any]) -> Dict[str, Any]:
        return compute_overall(results)


def _inspect_evalscope_artifacts(
    work_dir: Path, max_tokens: int
) -> Tuple[int, int, int, int, List[Dict[str, Any]]]:
    """Scans EvalScope review/prediction JSONLs for health metrics and Bad Cases."""
    total_samples = 0
    truncated_count = 0
    loop_count = 0
    empty_count = 0
    bad_cases: List[Dict[str, Any]] = []

    pred_finish_map: Dict[Tuple[str, str], Tuple[str, int]] = {}
    for pf in work_dir.glob("predictions/**/*.jsonl"):
        subset_stem = pf.stem
        for line in pf.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            sid = str(rec.get("index", rec.get("id", "")))
            model_out = rec.get("model_output") if isinstance(rec.get("model_output"), dict) else {}
            choices = rec.get("choices") or model_out.get("choices") or []
            finish = str(
                rec.get("stop_reason")
                or model_out.get("stop_reason")
                or (choices[0].get("finish_reason", "") if choices and isinstance(choices[0], dict) else "")
            )
            usage = rec.get("usage") or model_out.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            pred_finish_map[(subset_stem, sid)] = (finish, comp_toks)
            pred_finish_map[("", sid)] = (finish, comp_toks)

    for rf in sorted(work_dir.glob("reviews/**/*.jsonl")):
        subset = rf.stem
        for line in rf.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            total_samples += 1
            ss = rec.get("sample_score") or {}
            score_obj = ss.get("score") or {}
            val_obj = score_obj.get("value")
            if isinstance(val_obj, dict) and val_obj:
                numeric = next(iter(val_obj.values()))
            else:
                numeric = val_obj
            is_correct = bool(isinstance(numeric, (int, float)) and numeric >= 0.999)
            pred_text = str(score_obj.get("prediction") or "")
            extracted = str(score_obj.get("extracted_prediction") or "")
            target = str(rec.get("target") or "")
            sid = str(rec.get("index", rec.get("id", "")))
            finish_reason, comp_toks = pred_finish_map.get(
                (subset, sid), pred_finish_map.get(("", sid), ("", 0))
            )
            is_trunc = (
                finish_reason in ("length", "max_tokens")
                or (comp_toks >= max_tokens - 2 and max_tokens > 0)
                or ("<think>" in pred_text and "</think>" not in pred_text)
            )
            is_loop = has_repetition_loop(pred_text)
            is_empty = not extracted.strip() and not pred_text.strip()
            if is_trunc:
                truncated_count += 1
            if is_loop:
                loop_count += 1
            if is_empty:
                empty_count += 1
            if (not is_correct or is_trunc or is_loop) and len(bad_cases) < 12:
                bad_cases.append(
                    {
                        "subset": subset,
                        "index": sid,
                        "target": target[:120],
                        "extracted": extracted[:120],
                        "is_truncated": is_trunc,
                        "is_loop": is_loop,
                        "prediction_tail": pred_text[-280:] if pred_text else "",
                    }
                )
    return total_samples, truncated_count, loop_count, empty_count, bad_cases


def _run_worker_cli(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="Internal EvalScope single-dataset worker")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--enable-thinking", type=int, default=1)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)

    os.environ.setdefault("MODELSCOPE_REPO_TREE_PAGE_TIMEOUT_SECONDS", "120")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    from evalscope.config import TaskConfig
    from evalscope.run import run_task

    work_dir = Path(args.work_dir)
    enable_thinking = bool(args.enable_thinking)
    extra_body: Dict[str, Any] = {
        "enable_speculative": True,
        "enable_prefix_cache": False,
        "split_thinking": True,
        "enable_thinking": enable_thinking,
        "thinking_budget": int(args.max_tokens * 0.72) if enable_thinking else 0,
    }
    if args.presence_penalty > 0.0:
        extra_body["presence_penalty"] = float(args.presence_penalty)
    gen_cfg: Dict[str, Any] = {
        "max_tokens": args.max_tokens,
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "timeout": 600.0,
        "retries": 2,
        "extra_body": extra_body,
    }
    dataset_args: Dict[str, Any] = {}
    if args.dataset == "cmmmu":
        # CMMMU's extractor counts occurrences of (A)-(D) and numbers across the full final reply;
        # keep reasoning inside <think> and emit only the concise final answer to prevent false negatives.
        dataset_args["cmmmu"] = {
            "system_prompt": (
                "请将推理和排除过程放在思考阶段，最终回答请只输出简洁的最终答案本身，不要在正文中重复其他错误选项字母或冗长中间步骤："
                "选择题只输出正确选项字母（如 B 或 AC）；判断题只输出“对”或“错”；填空题只输出最终结果（数字不要加空格或千分位分隔符，如 16000）。"
            )
        }
    task_cfg = TaskConfig(
        model=args.model,
        model_id=args.model,
        api_url=args.api_url,
        api_key="EMPTY",
        eval_type="openai_api",
        datasets=[args.dataset],
        dataset_args=dataset_args,
        dataset_hub="modelscope",
        eval_batch_size=1,
        limit=args.limit,
        generation_config=gen_cfg,
        work_dir=str(work_dir),
        no_timestamp=True,
        collect_perf=True,
        ignore_errors=True,
        seed=42,
    )
    res_map = run_task(task_cfg)
    rep = res_map.get(args.dataset) if isinstance(res_map, dict) else None
    rep_dict = rep.model_dump() if hasattr(rep, "model_dump") else (rep if isinstance(rep, dict) else {})
    metrics = rep_dict.get("metrics") or []
    score = metrics[0].get("score") if metrics else None
    perf_summary = (rep_dict.get("perf_metrics") or {}).get("summary") or {}
    n_samples = int(perf_summary.get("n_samples", 0))
    avg_tps = float((perf_summary.get("throughput") or {}).get("avg_output_tps", 0.0))
    lat_obj = perf_summary.get("latency") or {}
    avg_lat = float(lat_obj.get("mean", 0.0))
    p50_lat = float(lat_obj.get("p50") or lat_obj.get("median") or avg_lat)
    p95_lat = float(lat_obj.get("p95") or lat_obj.get("max") or avg_lat)
    avg_out_toks = float(((perf_summary.get("usage") or {}).get("output_tokens") or {}).get("mean", 0.0))

    rev_n, trunc_n, loop_n, empty_n, bad_cases = _inspect_evalscope_artifacts(work_dir, args.max_tokens)
    effective_n = rev_n or n_samples
    if effective_n == 0:
        raise RuntimeError(f"Dataset '{args.dataset}' produced 0 valid scored samples")
    denom = max(1, effective_n)
    score_val = float(score) if isinstance(score, (int, float)) else 0.0
    output = {
        "dataset": args.dataset,
        "group": args.group,
        "score": score_val,
        "ci95": eval_suites.wilson_ci95(score_val, effective_n),
        "n_samples": effective_n,
        "truncated_count": trunc_n,
        "loop_count": loop_n,
        "empty_count": empty_n,
        "truncation_rate": trunc_n / denom,
        "repetition_loop_rate": loop_n / denom,
        "empty_answer_rate": empty_n / denom,
        "avg_output_tokens": avg_out_toks,
        "avg_output_tps": avg_tps,
        "avg_latency_sec": avg_lat,
        "latency_p50_sec": round(p50_lat, 2),
        "latency_p95_sec": round(p95_lat, 2),
        "bad_cases": bad_cases,
    }
    Path(args.out_json).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_worker_cli(sys.argv[1:]))
