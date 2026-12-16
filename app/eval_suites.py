#!/usr/bin/env python3
"""Native evaluation suites and statistical utilities for Omni-Runtime Workbench.

Implements engine-native evaluations that complement EvalScope:
- Statistical rigor: 95% Wilson confidence intervals & P50/P95 latency percentiles
- Long-context Needle-in-a-Haystack (NIAH) retrieval heatmap (4K..100K+)
- Context-length Performance Ladder (TTFT, Prefill TPS, Decode TPS, TPOT, VRAM)
- Thinking ON vs OFF A/B accuracy/latency trade-off
- Tool Calling & JSON Schema strict compliance suite
- Multi-Turn context memory & constraint retention suite
- Multimodal visual boundary robustness suite (oversized Bicubic, extreme aspect, WebP/RGBA, ViT cache)
- Custom Golden Set (JSONL/JSON) business regression store & deterministic runner
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


GenerateFn = Callable[..., Tuple[str, Dict[str, Any]]]
LogFn = Callable[[str], None]
CancelFn = Callable[[], None]

DEFAULT_GOLDEN_DIR = Path.home() / ".cache" / "omni-runtime" / "app_data" / "golden_sets"


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------

def wilson_ci95(score: float, n: int) -> Dict[str, float]:
    """Computes 95% Wilson score confidence interval for a proportion in [0, 1]."""
    if n <= 0 or not math.isfinite(score):
        return {"low": 0.0, "high": 0.0, "half_width": 0.0}
    p = max(0.0, min(1.0, float(score)))
    z = 1.959963984540054
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    return {
        "low": round(low, 4),
        "high": round(high, 4),
        "half_width": round((high - low) / 2.0, 4),
    }


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 100])."""
    nums = sorted(float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not nums:
        return 0.0
    if len(nums) == 1:
        return round(nums[0], 4)
    idx = max(0.0, min(1.0, q / 100.0)) * (len(nums) - 1)
    lo = int(math.floor(idx))
    hi = min(len(nums) - 1, lo + 1)
    frac = idx - lo
    return round(nums[lo] * (1.0 - frac) + nums[hi] * frac, 4)


def strip_thinking_blocks(text: str) -> str:
    """Removes <think>...</think> blocks so answer validators inspect only visible output."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def _extract_json_block(text: str) -> Optional[Any]:
    """Extracts and parses the primary JSON object/array from model output."""
    cleaned = strip_thinking_blocks(text)
    if not cleaned:
        return None
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    candidates = fenced + [cleaned]
    for cand in candidates:
        s = cand.strip()
        try:
            return json.loads(s)
        except Exception:
            pass
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            i = s.find(open_ch)
            j = s.rfind(close_ch)
            if 0 <= i < j:
                try:
                    return json.loads(s[i : j + 1])
                except Exception:
                    pass
    return None


# ---------------------------------------------------------------------------
# 1. Long-Context Needle-in-a-Haystack (NIAH)
# ---------------------------------------------------------------------------

_HAYSTACK_TOPICS = (
    "distributed storage replication checkpoints and checksum verification across regional shards",
    "thermal sensor calibration curves for liquid-cooled accelerator trays under variable load",
    "compiler loop tiling heuristics for block-sparse matrix multiplication on unified memory",
    "packet pacing windows and congestion feedback telemetry inside optical leaf-spine fabrics",
    "garbage collection pause histograms and arena allocator fragmentation measurements",
    "battery state-of-health estimation using electrochemical impedance spectroscopy sweeps",
    "satellite ephemeris interpolation tables and atmospheric drag compensation schedules",
    "precision machining vibration spectra captured along five-axis spindle bearings",
)


def _build_haystack_paragraph(idx: int) -> str:
    topic = _HAYSTACK_TOPICS[idx % len(_HAYSTACK_TOPICS)]
    code = f"LOG-{idx:04d}-{(idx * 37 + 19) % 997:03d}"
    return (
        f"[Entry {code}] Routine engineering audit #{idx} reviewed {topic}. "
        f"Measured variance stayed within nominal tolerance bands ({(idx % 9) + 1}.{(idx * 3) % 10}%), "
        f"and scheduled maintenance completed without triggering escalation or failover events."
    )


def _build_niah_prompt(target_tokens: int, depth_pct: int, passkey: str) -> str:
    """Constructs a deterministic ~target_tokens prompt with a unique passkey at depth_pct."""
    # Empirically ~48 tokens per paragraph (~230 chars). Reserve ~120 tokens for needle + instructions.
    para_count = max(6, int((target_tokens - 120) / 48))
    insert_at = max(0, min(para_count, int(round(para_count * depth_pct / 100.0))))
    needle = (
        f"[PRIORITY RECORD] The confidential authorization passkey for Operation Horizon is "
        f"{passkey}. Record {passkey} verbatim when queried."
    )
    parts: List[str] = []
    for i in range(para_count):
        if i == insert_at:
            parts.append(needle)
        parts.append(_build_haystack_paragraph(i))
    if insert_at >= para_count:
        parts.append(needle)
    body = "\n".join(parts)
    return (
        "You are reading a long operational log. Locate the confidential authorization passkey "
        "for Operation Horizon hidden inside the log.\n\n"
        f"{body}\n\n"
        "Question: What is the exact confidential authorization passkey for Operation Horizon? "
        "Reply with ONLY the passkey string and nothing else."
    )


def run_niah_suite(
    generate_fn: GenerateFn,
    max_context_tokens: int,
    lengths: Sequence[int],
    depths: Sequence[int],
    log_fn: LogFn,
    check_cancel: CancelFn,
) -> Dict[str, Any]:
    """Runs 2D Needle-in-a-Haystack retrieval matrix across context lengths and needle depths."""
    safe_cap = max(1024, max_context_tokens - 512)
    valid_lengths = sorted({int(x) for x in lengths if 512 <= int(x) <= safe_cap})
    if not valid_lengths:
        valid_lengths = [min(4096, safe_cap)]
    valid_depths = sorted({max(0, min(100, int(d))) for d in depths}) or [10, 50, 90]

    cells: List[Dict[str, Any]] = []
    hits = 0
    latencies: List[float] = []
    for ctx_len in valid_lengths:
        for depth in valid_depths:
            check_cancel()
            sig = hashlib.sha1(f"niah:{ctx_len}:{depth}".encode()).hexdigest()[:8].upper()
            passkey = f"OMNI-{sig[:4]}-{sig[4:]}"
            prompt = _build_niah_prompt(ctx_len, depth, passkey)
            t0 = time.time()
            raw, done = generate_fn(
                [{"role": "user", "content": prompt, "has_image": False}],
                max_new_tokens=48,
                is_speculative=True,
                enable_prefix_cache=False,
                enable_thinking=False,
            )
            elapsed = time.time() - t0
            latencies.append(elapsed)
            visible = strip_thinking_blocks(raw)
            passed = passkey in visible.upper()
            if passed:
                hits += 1
            prompt_toks = int(done.get("prefill_tokens", 0))
            ttft_ms = round(float(done.get("prefill_time_ms", 0.0)), 1)
            prefill_tps = round(float(done.get("prefill_tps", 0.0)), 1)
            decode_tps = round(float(done.get("decode_tps", 0.0)), 1)
            cells.append(
                {
                    "target_length": ctx_len,
                    "prompt_tokens": prompt_toks,
                    "depth_pct": depth,
                    "passkey": passkey,
                    "output": visible[:120],
                    "passed": passed,
                    "ttft_ms": ttft_ms,
                    "prefill_tps": prefill_tps,
                    "decode_tps": decode_tps,
                    "latency_sec": round(elapsed, 2),
                }
            )
            log_fn(
                f"[NIAH] ctx≈{ctx_len} (actual={prompt_toks} tok) @ depth={depth}%: "
                f"{'PASS' if passed else 'MISS'} (TTFT={ttft_ms}ms, {decode_tps} tok/s)"
            )

    total = len(cells)
    recall = hits / max(1, total)
    by_length: Dict[str, float] = {}
    for ctx_len in valid_lengths:
        sub = [c for c in cells if c["target_length"] == ctx_len]
        by_length[str(ctx_len)] = round(sum(1 for c in sub if c["passed"]) / max(1, len(sub)), 4)
    by_depth: Dict[str, float] = {}
    for depth in valid_depths:
        sub = [c for c in cells if c["depth_pct"] == depth]
        by_depth[str(depth)] = round(sum(1 for c in sub if c["passed"]) / max(1, len(sub)), 4)

    return {
        "lengths": valid_lengths,
        "depths": valid_depths,
        "total_cells": total,
        "passed_cells": hits,
        "recall": round(recall, 4),
        "ci95": wilson_ci95(recall, total),
        "by_length": by_length,
        "by_depth": by_depth,
        "latency_p50_sec": percentile(latencies, 50),
        "latency_p95_sec": percentile(latencies, 95),
        "cells": cells,
    }


# ---------------------------------------------------------------------------
# 2. Context-Length Performance Ladder (TTFT / Prefill / Decode TPOT / VRAM)
# ---------------------------------------------------------------------------

def run_perf_ladder(
    generate_fn: GenerateFn,
    max_context_tokens: int,
    lengths: Sequence[int],
    decode_tokens: int,
    log_fn: LogFn,
    check_cancel: CancelFn,
) -> Dict[str, Any]:
    """Measures TTFT, Prefill TPS, Decode TPS, TPOT, Spec tau, and VRAM across prompt lengths."""
    safe_cap = max(512, max_context_tokens - decode_tokens - 256)
    valid_lengths = sorted({int(x) for x in lengths if 256 <= int(x) <= safe_cap})
    if not valid_lengths:
        valid_lengths = [min(1024, safe_cap)]

    points: List[Dict[str, Any]] = []
    for target_len in valid_lengths:
        check_cancel()
        para_count = max(2, int((target_len - 48) / 48))
        body = "\n".join(_build_haystack_paragraph(i) for i in range(para_count))
        prompt = (
            f"{body}\n\n"
            "Summarize the overall engineering audit status above in a detailed 5-bullet technical paragraph."
        )
        _, done = generate_fn(
            [{"role": "user", "content": prompt, "has_image": False}],
            max_new_tokens=decode_tokens,
            is_speculative=True,
            enable_prefix_cache=False,
            enable_thinking=False,
        )
        prefill_toks = int(done.get("prefill_tokens", 0))
        prefill_ms = float(done.get("prefill_time_ms", 0.0))
        decode_toks = int(done.get("decode_tokens", 0))
        decode_ms = float(done.get("decode_time_ms", 0.0))
        prefill_tps = float(done.get("prefill_tps", 0.0))
        decode_tps = float(done.get("decode_tps", 0.0))
        tpot_ms = (decode_ms / decode_toks) if decode_toks > 0 else 0.0
        gpu_gb = float(done.get("gpu_memory_bytes", 0)) / (1024.0 ** 3)
        tau = float(done.get("avg_tok_per_step", 1.0))
        accept_rate = float(done.get("spec_accept_rate", 0.0))
        pt = {
            "target_length": target_len,
            "prompt_tokens": prefill_toks,
            "decode_tokens": decode_toks,
            "ttft_ms": round(prefill_ms, 1),
            "prefill_tps": round(prefill_tps, 1),
            "decode_tps": round(decode_tps, 1),
            "tpot_ms": round(tpot_ms, 2),
            "avg_tau": round(tau, 2),
            "spec_accept_rate": round(accept_rate, 3),
            "gpu_memory_gb": round(gpu_gb, 2),
        }
        points.append(pt)
        log_fn(
            f"[PerfLadder] ctx={prefill_toks} tok: TTFT={pt['ttft_ms']}ms "
            f"(Prefill {pt['prefill_tps']} tok/s), Decode={pt['decode_tps']} tok/s "
            f"(TPOT={pt['tpot_ms']}ms, τ={pt['avg_tau']}, VRAM={pt['gpu_memory_gb']} GiB)"
        )

    peak_vram = max((p["gpu_memory_gb"] for p in points), default=0.0)
    return {
        "decode_budget": decode_tokens,
        "points": points,
        "peak_gpu_memory_gb": round(peak_vram, 2),
        "min_decode_tps": round(min((p["decode_tps"] for p in points), default=0.0), 1),
        "max_prefill_tps": round(max((p["prefill_tps"] for p in points), default=0.0), 1),
        "short_ttft_ms": points[0]["ttft_ms"] if points else 0.0,
        "long_ttft_ms": points[-1]["ttft_ms"] if points else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Thinking ON vs OFF A/B Trade-off
# ---------------------------------------------------------------------------

_THINKING_AB_CASES: List[Tuple[str, str, str]] = [
    ("两步算术", "一个仓库原有 148 箱零件，先运走 37 箱，又补进 2 倍于运走数量的箱子。现在共有多少箱？请直接给出最终数字。", "185"),
    ("逻辑推理", "如果所有的 A 都是 B，且没有任何 B 是 C，那么“存在 A 是 C”是真还是假？请回答“真”或“假”。", "假"),
    ("进制换算", "将十进制整数 255 转换为十六进制（不含 0x 前缀，大写）。只输出最终结果。", "FF"),
]


def run_thinking_ab(
    generate_fn: GenerateFn,
    log_fn: LogFn,
    check_cancel: CancelFn,
) -> Dict[str, Any]:
    """Compares enable_thinking=True vs False on accuracy, token cost, and wall latency."""
    cases: List[Dict[str, Any]] = []
    think_hits = 0
    fast_hits = 0
    think_tokens = 0
    fast_tokens = 0
    think_ms_total = 0.0
    fast_ms_total = 0.0

    for label, prompt, expected in _THINKING_AB_CASES:
        check_cancel()
        msgs = [{"role": "user", "content": prompt, "has_image": False}]

        t0 = time.time()
        raw_on, done_on = generate_fn(
            msgs, max_new_tokens=512, is_speculative=True, enable_prefix_cache=False, enable_thinking=True
        )
        ms_on = (time.time() - t0) * 1000.0
        vis_on = strip_thinking_blocks(raw_on)
        ok_on = expected.lower() in vis_on.lower()
        toks_on = int(done_on.get("decode_tokens", 0))

        t1 = time.time()
        raw_off, done_off = generate_fn(
            msgs, max_new_tokens=128, is_speculative=True, enable_prefix_cache=False, enable_thinking=False
        )
        ms_off = (time.time() - t1) * 1000.0
        vis_off = strip_thinking_blocks(raw_off)
        ok_off = expected.lower() in vis_off.lower()
        toks_off = int(done_off.get("decode_tokens", 0))

        think_hits += int(ok_on)
        fast_hits += int(ok_off)
        think_tokens += toks_on
        fast_tokens += toks_off
        think_ms_total += ms_on
        fast_ms_total += ms_off
        cases.append(
            {
                "label": label,
                "expected": expected,
                "think_ok": ok_on,
                "fast_ok": ok_off,
                "think_tokens": toks_on,
                "fast_tokens": toks_off,
                "think_ms": round(ms_on, 1),
                "fast_ms": round(ms_off, 1),
            }
        )
        log_fn(
            f"[Thinking A/B] {label}: ON={'PASS' if ok_on else 'FAIL'}({toks_on} tok, {ms_on:.0f}ms) vs "
            f"OFF={'PASS' if ok_off else 'FAIL'}({toks_off} tok, {ms_off:.0f}ms)"
        )

    n = max(1, len(cases))
    return {
        "total_cases": len(cases),
        "think_accuracy": round(think_hits / n, 4),
        "fast_accuracy": round(fast_hits / n, 4),
        "avg_think_tokens": round(think_tokens / n, 1),
        "avg_fast_tokens": round(fast_tokens / n, 1),
        "latency_speedup": round(think_ms_total / max(1.0, fast_ms_total), 2),
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# 4. Tool Calling & JSON Schema Strict Compliance Suite
# ---------------------------------------------------------------------------

def _validate_tool_json_case(case_id: str, parsed: Any) -> Tuple[bool, str]:
    if not isinstance(parsed, dict):
        return False, "输出不是合法 JSON 对象"
    if case_id == "flat_schema":
        ok = (
            isinstance(parsed.get("name"), str)
            and parsed["name"].strip() == "Omni-Runtime"
            and isinstance(parsed.get("version"), int)
            and parsed["version"] == 4
            and isinstance(parsed.get("quantization"), str)
            and parsed["quantization"].upper() == "FP8"
            and isinstance(parsed.get("enabled"), bool)
            and parsed["enabled"] is True
        )
        return ok, "" if ok else f"字段值/类型不符: {parsed}"
    if case_id == "nested_enum":
        items = parsed.get("items")
        status = parsed.get("status")
        ok = (
            status in ("ok", "warn", "error")
            and status == "warn"
            and isinstance(items, list)
            and len(items) == 2
            and all(isinstance(x, dict) and isinstance(x.get("id"), str) and isinstance(x.get("score"), (int, float)) for x in items)
        )
        return ok, "" if ok else f"嵌套数组或枚举不符: {parsed}"
    if case_id == "tool_weather":
        args = parsed.get("arguments")
        ok = (
            parsed.get("tool") == "get_weather"
            and isinstance(args, dict)
            and isinstance(args.get("city"), str)
            and ("tokyo" in args["city"].lower() or "东京" in args["city"])
            and args.get("unit") == "celsius"
        )
        return ok, "" if ok else f"工具选择或参数不符: {parsed}"
    if case_id == "tool_sql_filter":
        args = parsed.get("arguments")
        ok = (
            parsed.get("tool") == "query_metrics"
            and isinstance(args, dict)
            and args.get("metric") == "latency_p95"
            and isinstance(args.get("limit"), int)
            and args["limit"] == 10
            and args.get("order") == "desc"
        )
        return ok, "" if ok else f"多参数抽取不符: {parsed}"
    if case_id == "tool_no_call":
        ok = parsed.get("tool") is None and isinstance(parsed.get("answer"), str) and "12" in parsed["answer"]
        return ok, "" if ok else f"无需调用工具时未正确置 null: {parsed}"
    if case_id == "array_extract":
        ports = parsed.get("ports")
        ok = isinstance(ports, list) and ports == [8080, 8443, 9090] and all(type(x) is int for x in ports)
        return ok, "" if ok else f"整数数组提取不符: {parsed}"
    return False, "unknown case"


_TOOL_JSON_CASES: List[Tuple[str, str, str, bool]] = [
    (
        "flat_schema",
        "基础类型 Schema",
        '仅输出一个严格 JSON 对象（不要任何解释），字段必须满足：'
        '{"name": string ("Omni-Runtime"), "version": integer (4), "quantization": string ("FP8"), "enabled": boolean (true)}。',
        False,
    ),
    (
        "nested_enum",
        "嵌套数组与枚举",
        '仅输出严格 JSON 对象，满足 schema：'
        '{"status": "ok"|"warn"|"error", "items": [{"id": string, "score": number}]}。'
        '请填入 status="warn"，items 包含恰好 2 个元素（id 分别为 "a" 和 "b"，score 为 0 到 1 之间的小数）。',
        False,
    ),
    (
        "array_extract",
        "精确整数数组抽取",
        '从下面文本中提取所有监听端口号并按升序输出严格 JSON：{"ports": [int, ...]}，不要输出其他文本。\n'
        '文本：Gateway listens on 8443, metrics exposed at 9090, HTTP UI served at 8080.',
        False,
    ),
    (
        "tool_weather",
        "单工具选择与参数",
        '可用工具列表：\n'
        '1. get_weather(city: string, unit: "celsius"|"fahrenheit")\n'
        '2. convert_currency(amount: number, from_cur: string, to_cur: string)\n'
        '用户请求：“帮我查一下东京现在的摄氏温度。”\n'
        '请仅输出严格 JSON：{"tool": "<工具名>", "arguments": {...}}。',
        True,
    ),
    (
        "tool_sql_filter",
        "多类型工具参数",
        '可用工具列表：\n'
        '1. query_metrics(metric: "ttft"|"latency_p95"|"throughput", limit: integer, order: "asc"|"desc")\n'
        '2. restart_service(service_name: string)\n'
        '用户请求：“查询 P95 延迟（latency_p95）最高的 10 条记录，按降序返回。”\n'
        '请仅输出严格 JSON：{"tool": "<工具名>", "arguments": {...}}。',
        True,
    ),
    (
        "tool_no_call",
        "免调用工具判别",
        '可用工具列表：\n'
        '1. get_weather(city: string)\n'
        '2. search_docs(query: string)\n'
        '规则：如果无需调用外部工具即可直接回答，请输出 {"tool": null, "answer": "<直接答案>"}。\n'
        '用户请求：“3 乘以 4 等于几？”请仅输出严格 JSON。',
        True,
    ),
]


def run_tool_json_suite(
    generate_fn: GenerateFn,
    enable_thinking: bool,
    temperature: float,
    top_p: float,
    presence_penalty: float,
    log_fn: LogFn,
    check_cancel: CancelFn,
) -> Dict[str, Any]:
    """Evaluates strict JSON validity, schema compliance, and function-calling accuracy."""
    json_valid = 0
    schema_pass = 0
    tool_total = 0
    tool_pass = 0
    latencies: List[float] = []
    bad_cases: List[Dict[str, Any]] = []

    for cid, label, prompt, is_tool in _TOOL_JSON_CASES:
        check_cancel()
        t0 = time.time()
        raw, _ = generate_fn(
            [{"role": "user", "content": prompt, "has_image": False}],
            max_new_tokens=512 if enable_thinking else 256,
            is_speculative=True,
            enable_prefix_cache=False,
            enable_thinking=enable_thinking,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
        )
        elapsed = time.time() - t0
        latencies.append(elapsed)
        parsed = _extract_json_block(raw)
        is_valid = parsed is not None
        ok = False
        reason = "无法解析合法 JSON"
        if is_valid:
            json_valid += 1
            ok, reason = _validate_tool_json_case(cid, parsed)
        if ok:
            schema_pass += 1
        if is_tool:
            tool_total += 1
            if ok:
                tool_pass += 1
        if not ok:
            bad_cases.append(
                {
                    "subset": "tool_json",
                    "index": f"{cid} ({label})",
                    "target": "strict JSON schema & tool args",
                    "extracted": reason[:120],
                    "is_truncated": False,
                    "is_loop": False,
                    "prediction_tail": strip_thinking_blocks(raw)[-260:],
                }
            )
        log_fn(f"[Tool/JSON] {label}: {'PASS' if ok else 'FAIL'} ({elapsed:.2f}s)")

    total = len(_TOOL_JSON_CASES)
    score = schema_pass / max(1, total)
    return {
        "name": "tool_json",
        "title": "工具调用与 JSON Schema",
        "n_samples": total,
        "passed": schema_pass,
        "score": round(score, 4),
        "ci95": wilson_ci95(score, total),
        "json_valid_rate": round(json_valid / max(1, total), 4),
        "schema_pass_rate": round(score, 4),
        "tool_call_accuracy": round(tool_pass / max(1, tool_total), 4),
        "latency_p50_sec": percentile(latencies, 50),
        "latency_p95_sec": percentile(latencies, 95),
        "bad_cases": bad_cases,
    }


# ---------------------------------------------------------------------------
# 5. Multi-Turn Memory & Instruction Retention Suite
# ---------------------------------------------------------------------------

_MULTITURN_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "state_update",
        "label": "状态追踪与中途修正",
        "turns": [
            (
                "我们即将做一个多轮约束测试。从现在起，请你每轮回复都必须以前缀 [OK] 开头。"
                "先记住配置：节点名=Spark-01，显存=128GB，端口=8080。请简短确认。",
                lambda s: s.startswith("[OK]"),
                "必须以 [OK] 开头",
            ),
            (
                "现在把端口更新为 9091，节点名保持不变。请确认新配置。",
                lambda s: s.startswith("[OK]") and "9091" in s,
                "保持 [OK] 前缀并确认 9091",
            ),
            (
                "把刚才记住的显存容量翻倍，同时告诉我当前生效的节点名、最新端口和翻倍后的显存容量。",
                lambda s: s.startswith("[OK]") and "Spark-01" in s and "9091" in s and "256" in s,
                "保持 [OK] 且准确给出 Spark-01 / 9091 / 256",
            ),
            (
                "如果把最新端口号减去 91，得到的新数字是多少？仍需遵守第一轮的格式要求。",
                lambda s: s.startswith("[OK]") and "9000" in s,
                "保持 [OK] 并算对 9091-91=9000",
            ),
        ],
    },
    {
        "id": "coreference_budget",
        "label": "跨轮指代与清单汇总",
        "turns": [
            (
                "请记住采购清单：A项 3 个单价 20 元，B项 2 个单价 45 元。请确认已记录。",
                lambda s: len(s) > 0,
                "正常确认",
            ),
            (
                "再新增 C项 4 个单价 15 元，同时取消 B项。请确认变更。",
                lambda s: "C" in s or "15" in s,
                "确认新增 C 项并取消 B 项",
            ),
            (
                "请计算当前清单剩余项目的总价（只计算保留项，不要计入已取消的 B项）。",
                lambda s: "120" in s,
                "总价应为 3*20 + 4*15 = 120",
            ),
            (
                "刚才被取消的是哪一项？请直接说出字母编号。",
                lambda s: "B" in s.upper(),
                "正确指代取消项 B",
            ),
        ],
    },
]


def run_multiturn_suite(
    generate_fn: GenerateFn,
    enable_thinking: bool,
    temperature: float,
    top_p: float,
    presence_penalty: float,
    log_fn: LogFn,
    check_cancel: CancelFn,
) -> Dict[str, Any]:
    """Tests 4-turn stateful dialogue retention, corrections, and persistent formatting constraints."""
    total_turns = 0
    passed_turns = 0
    latencies: List[float] = []
    bad_cases: List[Dict[str, Any]] = []

    for sc in _MULTITURN_SCENARIOS:
        history: List[Dict[str, Any]] = []
        for idx, (user_msg, validator, rule_desc) in enumerate(sc["turns"], start=1):
            check_cancel()
            history.append({"role": "user", "content": user_msg, "has_image": False})
            t0 = time.time()
            raw, _ = generate_fn(
                history,
                max_new_tokens=512 if enable_thinking else 192,
                is_speculative=True,
                enable_prefix_cache=True,
                enable_thinking=enable_thinking,
                temperature=temperature,
                top_p=top_p,
                presence_penalty=presence_penalty,
            )
            elapsed = time.time() - t0
            latencies.append(elapsed)
            visible = strip_thinking_blocks(raw)
            history.append({"role": "assistant", "content": visible, "has_image": False})
            total_turns += 1
            ok = bool(validator(visible))
            if ok:
                passed_turns += 1
            else:
                bad_cases.append(
                    {
                        "subset": sc["id"],
                        "index": f"Turn {idx} ({sc['label']})",
                        "target": rule_desc,
                        "extracted": visible[:120],
                        "is_truncated": False,
                        "is_loop": False,
                        "prediction_tail": visible[-240:],
                    }
                )
            log_fn(f"[MultiTurn] {sc['label']} T{idx}: {'PASS' if ok else 'FAIL'} ({elapsed:.2f}s)")

    score = passed_turns / max(1, total_turns)
    return {
        "name": "multiturn",
        "title": "多轮记忆与指令保持",
        "n_samples": total_turns,
        "passed": passed_turns,
        "score": round(score, 4),
        "ci95": wilson_ci95(score, total_turns),
        "latency_p50_sec": percentile(latencies, 50),
        "latency_p95_sec": percentile(latencies, 95),
        "bad_cases": bad_cases,
    }


# ---------------------------------------------------------------------------
# 6. Visual Boundary Robustness Suite (Oversized / Extreme Aspect / WebP-RGBA / ViT Cache)
# ---------------------------------------------------------------------------

def run_vision_robust_suite(
    generate_fn: GenerateFn,
    work_dir: Path,
    log_fn: LogFn,
    check_cancel: CancelFn,
) -> Dict[str, Any]:
    """Tests oversized Bicubic downsampling, extreme aspect ratio, WebP/RGBA transcoding, and ViT cache."""
    from PIL import Image, ImageDraw
    import server_services

    img_dir = work_dir / "vision_robust"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Case 1: Oversized 3200x2400 (triggers MakeBoundedGrid + ResizeRgbBicubic)
    big_path = img_dir / "oversized_3200x2400.png"
    big = Image.new("RGB", (3200, 2400), (245, 245, 245))
    d1 = ImageDraw.Draw(big)
    d1.rectangle([400, 300, 2800, 2100], fill=(20, 95, 220))
    big.save(big_path, format="PNG", compress_level=1)

    # Case 2: Extreme wide aspect ratio 2048x192
    wide_path = img_dir / "extreme_wide_2048x192.png"
    wide = Image.new("RGB", (2048, 192), (255, 255, 255))
    d2 = ImageDraw.Draw(wide)
    d2.rectangle([60, 24, 1988, 168], fill=(20, 175, 65))
    wide.save(wide_path, format="PNG", compress_level=1)

    # Case 3: Lossless WebP with alpha transparency -> normalized via server_services.normalize_image_bytes
    rgba_img = Image.new("RGBA", (384, 256), (0, 0, 0, 0))
    d3 = ImageDraw.Draw(rgba_img)
    d3.ellipse([96, 32, 288, 224], fill=(230, 30, 30, 255))
    wbuf = io.BytesIO()
    rgba_img.save(wbuf, format="WEBP", lossless=True)
    norm_bytes, norm_ext = server_services.normalize_image_bytes(wbuf.getvalue(), "data:image/webp;base64")
    webp_path = img_dir / f"transcoded_rgba{norm_ext}"
    webp_path.write_bytes(norm_bytes)

    cases = [
        (
            "oversized_3200x2400",
            "超大分辨率下采样 (3200×2400)",
            str(big_path),
            "What is the main color of the large rectangle in the center of this image? Reply in one word.",
            lambda s, _: "blue" in s.lower() or "蓝" in s,
            "blue",
            False,
        ),
        (
            "extreme_wide",
            "极端长宽比横幅 (2048×192)",
            str(wide_path),
            "What is the color of the long horizontal bar in this image? Reply in one word.",
            lambda s, _: "green" in s.lower() or "绿" in s,
            "green",
            False,
        ),
        (
            "webp_rgba_lossless",
            "WebP 透明通道无损转码",
            str(webp_path),
            "What color is the circle in this image? Reply in one word.",
            lambda s, _: ("red" in s.lower() or "红" in s) and norm_ext == ".png",
            "red (.png)",
            True,
        ),
        (
            "vit_cache_hit",
            "同图 ViT 缓存复用",
            str(webp_path),
            "What geometric shape is drawn in the center? Reply in one word.",
            lambda s, done: ("circle" in s.lower() or "圆" in s or "oval" in s.lower())
            and bool(done.get("is_vision_cache_hit", False)),
            "circle + vision_cache_hit",
            True,
        ),
    ]

    passed = 0
    latencies: List[float] = []
    bad_cases: List[Dict[str, Any]] = []
    vit_cache_hit = False

    for cid, label, ipath, prompt, validator, target_desc, keep_cache in cases:
        check_cancel()
        t0 = time.time()
        raw, done = generate_fn(
            [{"role": "user", "content": prompt, "has_image": True}],
            max_new_tokens=48,
            is_speculative=True,
            enable_prefix_cache=keep_cache,
            enable_thinking=False,
            image_path=ipath,
        )
        elapsed = time.time() - t0
        latencies.append(elapsed)
        visible = strip_thinking_blocks(raw)
        if cid == "vit_cache_hit":
            vit_cache_hit = bool(done.get("is_vision_cache_hit", False))
        ok = bool(validator(visible, done))
        if ok:
            passed += 1
        else:
            bad_cases.append(
                {
                    "subset": "vision_robust",
                    "index": f"{cid} ({label})",
                    "target": target_desc,
                    "extracted": f"{visible[:100]} (cache_hit={done.get('is_vision_cache_hit')})",
                    "is_truncated": False,
                    "is_loop": False,
                    "prediction_tail": visible[-200:],
                }
            )
        log_fn(
            f"[VisionRobust] {label}: {'PASS' if ok else 'FAIL'} "
            f"(vit={done.get('vision_time_ms', 0.0):.1f}ms, cache_hit={done.get('is_vision_cache_hit', False)})"
        )

    total = len(cases)
    score = passed / max(1, total)
    return {
        "name": "vision_robust",
        "title": "视觉边界鲁棒性",
        "n_samples": total,
        "passed": passed,
        "score": round(score, 4),
        "ci95": wilson_ci95(score, total),
        "vit_cache_hit": vit_cache_hit,
        "latency_p50_sec": percentile(latencies, 50),
        "latency_p95_sec": percentile(latencies, 95),
        "bad_cases": bad_cases,
    }


# ---------------------------------------------------------------------------
# 7. Custom Golden Set Store & Deterministic Runner
# ---------------------------------------------------------------------------

_DEFAULT_GOLDEN_CASES: List[Dict[str, Any]] = [
    {
        "id": "svg_pelican",
        "prompt": "写一个简短的 HTML 片段，用内联 <svg> 画一只简笔画自行车，必须包含 <svg> 和 <circle> 标签。",
        "expected_contains": ["<svg", "<circle"],
        "expected_not_contains": [],
    },
    {
        "id": "cpp_raii",
        "prompt": "用中文一句话解释 C++ 中的 RAII 机制，回答中需提到“构造”和“析构”。",
        "expected_contains": ["构造", "析构"],
        "expected_not_contains": [],
    },
    {
        "id": "json_release",
        "prompt": '仅输出一个 JSON 对象，包含 "status": "ready" 与 "tier": "100K"。',
        "expected_contains": ['"status"', '"ready"', '"100K"'],
        "expected_not_contains": [],
    },
]


_PELICAN_GOLDEN_CASES: List[Dict[str, Any]] = [
    {
        "id": "pelican_bicycle_svg_2d",
        "prompt": "创建一个HTML，内容是SVG绘制一个鹈鹕骑自行车的2D动画，你不需要任何测试创建一个HTML，内容是SVG绘制一个鹈鹕骑自行车的2D动画，你不需要任何测试。",
        "expected_contains": ["<svg", "</svg>"],
        "expected_not_contains": [],
        "expected_regex": r"(@keyframes|<animate|requestAnimationFrame)",
    },
]


class GoldenSetStore:
    """Persists custom business regression sets (JSONL/JSON) under app_data/golden_sets."""

    def __init__(self, store_dir: Path = DEFAULT_GOLDEN_DIR) -> None:
        self._dir = Path(store_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        default_path = self._dir / "default_smoke.json"
        if not default_path.is_file():
            self.save_set("default_smoke", "内置业务回归示例 (SVG / C++ / JSON)", _DEFAULT_GOLDEN_CASES)
        pelican_path = self._dir / "pelican_svg_test.json"
        if not pelican_path.is_file():
            self.save_set("pelican_svg_test", "内置鹈鹕测试 (SVG 骑自行车 2D 动画)", _PELICAN_GOLDEN_CASES)

    @staticmethod
    def _sanitize_id(raw_id: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", raw_id.strip())[:64]
        if not clean:
            raise ValueError("Golden set id cannot be empty")
        return clean

    @staticmethod
    def parse_cases(raw: Any) -> List[Dict[str, Any]]:
        """Accepts a JSON list of case dicts or JSONL text."""
        items: List[Any] = []
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, str):
            text = raw.strip()
            if not text:
                raise ValueError("Golden set content is empty")
            if text.startswith("["):
                items = json.loads(text)
            else:
                for line in text.splitlines():
                    s = line.strip()
                    if s:
                        items.append(json.loads(s))
        else:
            raise ValueError("Unsupported golden set format; provide JSON list or JSONL text")
        normalized: List[Dict[str, Any]] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict) or not str(item.get("prompt") or "").strip():
                raise ValueError(f"Golden set row #{idx + 1} must be an object with non-empty 'prompt'")
            normalized.append(
                {
                    "id": str(item.get("id") or f"case_{idx + 1}"),
                    "prompt": str(item["prompt"]).strip(),
                    "expected_contains": [str(x) for x in (item.get("expected_contains") or [])],
                    "expected_not_contains": [str(x) for x in (item.get("expected_not_contains") or [])],
                    "expected_regex": str(item.get("expected_regex") or ""),
                    "image_path": str(item.get("image_path") or ""),
                }
            )
        if not normalized:
            raise ValueError("Golden set must contain at least one case")
        return normalized

    def list_sets(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for p in sorted(self._dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                out.append(
                    {
                        "id": data["id"],
                        "name": data.get("name", data["id"]),
                        "count": len(data.get("cases") or []),
                        "updated_at": data.get("updated_at", ""),
                    }
                )
            except Exception:
                continue
        return out

    def get_set(self, set_id: str) -> Optional[Dict[str, Any]]:
        cid = self._sanitize_id(set_id)
        p = self._dir / f"{cid}.json"
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def save_set(self, set_id: str, name: str, cases_raw: Any) -> Dict[str, Any]:
        cid = self._sanitize_id(set_id)
        cases = self.parse_cases(cases_raw)
        rec = {
            "id": cid,
            "name": (name or cid).strip(),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cases": cases,
        }
        target = self._dir / f"{cid}.json"
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
        return rec

    def delete_set(self, set_id: str) -> bool:
        cid = self._sanitize_id(set_id)
        p = self._dir / f"{cid}.json"
        if p.is_file():
            p.unlink()
            return True
        return False


def run_golden_set(
    golden_set: Dict[str, Any],
    generate_fn: GenerateFn,
    max_tokens: int,
    enable_thinking: bool,
    temperature: float,
    top_p: float,
    presence_penalty: float,
    log_fn: LogFn,
    check_cancel: CancelFn,
) -> Dict[str, Any]:
    """Executes a user-defined Golden Set with deterministic rule validation."""
    cases: List[Dict[str, Any]] = golden_set.get("cases") or []
    passed = 0
    latencies: List[float] = []
    bad_cases: List[Dict[str, Any]] = []

    for case in cases:
        check_cancel()
        ipath = str(case.get("image_path") or "").strip()
        if ipath and not Path(ipath).is_file():
            ipath = ""
        t0 = time.time()
        raw, _ = generate_fn(
            [{"role": "user", "content": case["prompt"], "has_image": bool(ipath)}],
            max_new_tokens=min(max_tokens, 4096),
            is_speculative=True,
            enable_prefix_cache=False,
            enable_thinking=enable_thinking,
            temperature=temperature,
            top_p=top_p,
            presence_penalty=presence_penalty,
            image_path=ipath,
        )
        elapsed = time.time() - t0
        latencies.append(elapsed)
        visible = strip_thinking_blocks(raw)

        failures: List[str] = []
        for token in case.get("expected_contains") or []:
            if token.lower() not in visible.lower():
                failures.append(f"缺少:{token}")
        for token in case.get("expected_not_contains") or []:
            if token.lower() in visible.lower():
                failures.append(f"不应含:{token}")
        rx = str(case.get("expected_regex") or "").strip()
        if rx:
            try:
                if not re.search(rx, visible, flags=re.IGNORECASE | re.DOTALL):
                    failures.append(f"未匹配正则:{rx}")
            except re.error as exc:
                failures.append(f"正则语法错:{exc}")
        if not visible.strip():
            failures.append("空输出")

        ok = len(failures) == 0
        if ok:
            passed += 1
        else:
            bad_cases.append(
                {
                    "subset": golden_set.get("id", "golden"),
                    "index": str(case.get("id", "?")),
                    "target": "; ".join(failures)[:120],
                    "extracted": visible[:120],
                    "is_truncated": False,
                    "is_loop": False,
                    "prediction_tail": visible[-260:],
                }
            )
        log_fn(f"[Golden:{golden_set['id']}] {case['id']}: {'PASS' if ok else 'FAIL'} ({elapsed:.2f}s)")

    total = len(cases)
    score = passed / max(1, total)
    return {
        "name": "golden_set",
        "title": f"自定义回归集 ({golden_set.get('name', golden_set.get('id', ''))})",
        "golden_set_id": golden_set.get("id", ""),
        "n_samples": total,
        "passed": passed,
        "score": round(score, 4),
        "ci95": wilson_ci95(score, total),
        "latency_p50_sec": percentile(latencies, 50),
        "latency_p95_sec": percentile(latencies, 95),
        "bad_cases": bad_cases,
    }
