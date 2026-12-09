#!/usr/bin/env python3
"""Unified Model Evaluation Runner for Omni-Runtime.

Combines:
1. EvalScope (LLM + single-image VLM benchmarks, speculative A/B, multi-model comparison)
2. C++ omni_ppl_eval (sliding-window WikiText-2 / custom corpus Perplexity & KLD/Top-1/Top-5)
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_CONFIGS: Dict[str, str] = {
    "qwen3-vl-8b": "Omni-Runtime/inference/conf/qwen3_vl_8B_f16.conf",
    "qwen3.8-27b-nvfp4": "Omni-Runtime/inference/conf/qwen3_8_27B_nvfp4.conf",
    "qwen3.8-27b-fp8": "Omni-Runtime/inference/conf/qwen3_8_27B_fp8.conf",
    "qwen4-35b-A3B-nvfp4": "Omni-Runtime/inference/conf/qwen4-35b-A3B-nvfp4.conf",
    "qwen4-35b-A3B-fp8": "Omni-Runtime/inference/conf/qwen4-35b-A3B-fp8.conf",
}

PRESET_SUITES: Dict[str, List[str]] = {
    "smoke": ["gsm8k", "mm_star"],
    "text": ["gsm8k", "math_500", "mmlu_pro", "ceval", "ifeval"],
    "vlm": ["mm_star", "ocr_bench", "ai2d", "real_world_qa", "math_vista"],
    "all": [
        "gsm8k",
        "math_500",
        "mmlu_pro",
        "ceval",
        "ifeval",
        "mm_star",
        "ocr_bench",
        "ai2d",
        "real_world_qa",
        "math_vista",
    ],
}

DEFAULT_WIKITEXT_PATH = Path.home() / ".cache" / "omni-runtime" / "eval_data" / "wikitext2_test.txt"
DEFAULT_OUTPUT_ROOT = Path.home() / ".cache" / "omni-runtime" / "eval_outputs"


def _http_json(
    url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 10.0
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class ManagedOmniServer:
    """Starts and cleanly shuts down app/omni_server.py for local benchmark evaluation."""

    def __init__(
        self,
        model_key: str,
        host: str = "127.0.0.1",
        port: int = 8089,
        daemon_bin: Optional[Path] = None,
        disable_speculative: bool = False,
        disable_prefix_cache: bool = True,
        log_path: Optional[Path] = None,
    ) -> None:
        if model_key not in MODEL_CONFIGS:
            raise ValueError(f"Unsupported model: {model_key}. Choices: {list(MODEL_CONFIGS)}")
        self.model_key = model_key
        self.host = host
        self.port = port
        self.daemon_bin = daemon_bin or (PROJECT_ROOT / "bazel-bin" / "app" / "omni_chat_daemon")
        self.conf_path = PROJECT_ROOT / MODEL_CONFIGS[model_key]
        self.disable_speculative = disable_speculative
        self.disable_prefix_cache = disable_prefix_cache
        self.log_path = log_path
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._log_file = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def api_url(self) -> str:
        return f"{self.base_url}/v1"

    def start(self, startup_timeout: float = 360.0) -> Dict[str, Any]:
        if not self.daemon_bin.is_file():
            raise FileNotFoundError(
                f"omni_chat_daemon not found at {self.daemon_bin}. Run ./script/build.sh --target //app:omni_chat_daemon first."
            )
        if not self.conf_path.is_file():
            raise FileNotFoundError(f"Model config not found: {self.conf_path}")

        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "app" / "omni_server.py"),
            "--daemon",
            str(self.daemon_bin),
            "--config",
            str(self.conf_path),
            "--model-name",
            self.model_key,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--cwd",
            str(PROJECT_ROOT),
            "--ephemeral-images",
        ]
        if self.disable_speculative:
            cmd.append("--disable-speculative")
        if self.disable_prefix_cache:
            cmd.append("--disable-prefix-cache")

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(self.log_path, "wb")
            stdout_dst = self._log_file
            stderr_dst = subprocess.STDOUT
        else:
            stdout_dst = subprocess.PIPE
            stderr_dst = subprocess.STDOUT

        self._proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=stdout_dst, stderr=stderr_dst)
        deadline = time.time() + startup_timeout
        while time.time() < deadline:
            if self._proc.poll() is not None:
                msg = f"omni_server exited prematurely with code {self._proc.returncode}"
                if self.log_path is not None:
                    msg += f" (see {self.log_path})"
                raise RuntimeError(msg)
            try:
                health = _http_json(f"{self.base_url}/health", timeout=3.0)
                if health.get("status") == "ok":
                    return health
            except Exception:
                pass
            time.sleep(1.0)
        self.stop()
        raise TimeoutError(f"Timed out waiting for omni_server ({self.model_key}) on {self.base_url}")

    def switch_model(self, model_key: str, timeout: float = 360.0) -> Dict[str, Any]:
        if model_key not in MODEL_CONFIGS:
            raise ValueError(f"Unsupported model: {model_key}")
        health = _http_json(
            f"{self.base_url}/v1/models/switch",
            payload={"model": model_key},
            timeout=timeout,
        )
        self.model_key = model_key
        return health

    def stop(self) -> None:
        if self._proc is not None:
            try:
                self._proc.send_signal(signal.SIGINT)
                self._proc.wait(timeout=10.0)
            except Exception:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=5.0)
                except Exception:
                    self._proc.kill()
            finally:
                self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            finally:
                self._log_file = None


def _extract_report_summary(report: Any) -> Dict[str, Any]:
    """Normalizes EvalScope Report object or dict into a compact summary dict."""
    if hasattr(report, "model_dump"):
        data = report.model_dump()
    elif isinstance(report, dict):
        data = report
    else:
        return {"raw": str(report)}

    metrics = data.get("metrics") or []
    primary_score = None
    primary_metric = ""
    if metrics:
        m0 = metrics[0]
        primary_metric = str(m0.get("name", ""))
        primary_score = m0.get("score")
    perf = data.get("perf_metrics") or {}
    return {
        "dataset": data.get("dataset_name") or data.get("name", ""),
        "model": data.get("model_name", ""),
        "metric": primary_metric,
        "score": primary_score,
        "perf": perf,
    }


def _render_eval_markdown(records: List[Dict[str, Any]]) -> str:
    if not records:
        return "No evaluation results recorded.\n"
    datasets: List[str] = []
    for rec in records:
        ds = rec["dataset"]
        if ds not in datasets:
            datasets.append(ds)
    run_labels: List[str] = []
    grid: Dict[Tuple[str, str], str] = {}
    for rec in records:
        label = rec["run_label"]
        if label not in run_labels:
            run_labels.append(label)
        score = rec.get("score")
        val = f"{score * 100:.2f}%" if isinstance(score, (int, float)) and score <= 1.0 else (
            f"{score:.4f}" if isinstance(score, (int, float)) else "N/A"
        )
        grid[(label, rec["dataset"])] = val

    header = "| Run / Model | " + " | ".join(datasets) + " |"
    sep = "| --- | " + " | ".join(["---:"] * len(datasets)) + " |"
    lines = [header, sep]
    for label in run_labels:
        row = [label] + [grid.get((label, ds), "-") for ds in datasets]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def run_evalscope_cmd(args: argparse.Namespace) -> int:
    os.environ.setdefault("MODELSCOPE_REPO_TREE_PAGE_TIMEOUT_SECONDS", "120")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from evalscope.config import TaskConfig
    from evalscope.run import run_task

    datasets: List[str] = []
    if args.datasets:
        datasets = list(args.datasets)
    else:
        datasets = list(PRESET_SUITES[args.suite])

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.work_dir).expanduser() if args.work_dir else (DEFAULT_OUTPUT_ROOT / f"eval_{timestamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    run_plan: List[Tuple[str, str, bool]] = []
    for model_key in args.models:
        if args.speculative_ab:
            run_plan.append((f"{model_key} (spec=on)", model_key, True))
            run_plan.append((f"{model_key} (spec=off)", model_key, False))
        else:
            run_plan.append((model_key, model_key, not args.disable_speculative))

    server: Optional[ManagedOmniServer] = None
    external_api_url = args.api_url.rstrip("/") if args.api_url else ""
    summary_records: List[Dict[str, Any]] = []

    try:
        for idx, (run_label, model_key, spec_enabled) in enumerate(run_plan):
            if external_api_url:
                api_url = external_api_url if external_api_url.endswith("/v1") else f"{external_api_url}/v1"
                base_url = api_url[:-3] if api_url.endswith("/v1") else api_url
                if args.auto_switch_model:
                    print(f"[eval-omni] Switching external server {base_url} -> {model_key} ...", flush=True)
                    _http_json(f"{base_url}/v1/models/switch", payload={"model": model_key}, timeout=360.0)
            else:
                if server is None:
                    print(f"[eval-omni] Starting local omni_server for {model_key} on port {args.port} ...", flush=True)
                    server = ManagedOmniServer(
                        model_key=model_key,
                        host=args.host,
                        port=args.port,
                        disable_speculative=False,
                        disable_prefix_cache=not args.enable_prefix_cache,
                        log_path=out_dir / "omni_server.log",
                    )
                    health = server.start(startup_timeout=args.startup_timeout)
                    print(f"[eval-omni] Server ready: {health}", flush=True)
                elif server.model_key != model_key:
                    print(f"[eval-omni] Hot-switching model {server.model_key} -> {model_key} ...", flush=True)
                    health = server.switch_model(model_key, timeout=args.startup_timeout)
                    print(f"[eval-omni] Switched: {health}", flush=True)
                api_url = server.api_url

            safe_slug = run_label.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "-")
            run_work_dir = out_dir / safe_slug
            gen_cfg: Dict[str, Any] = {
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "timeout": float(args.timeout),
                "retries": args.retries,
                "extra_body": {
                    "enable_speculative": spec_enabled,
                    "enable_prefix_cache": args.enable_prefix_cache,
                    "split_thinking": not args.keep_think_tags,
                },
            }
            task_cfg = TaskConfig(
                model=model_key,
                model_id=safe_slug,
                api_url=api_url,
                api_key=args.api_key,
                eval_type="openai_api",
                datasets=datasets,
                dataset_hub=args.dataset_hub,
                eval_batch_size=args.batch_size,
                limit=args.limit,
                generation_config=gen_cfg,
                work_dir=str(run_work_dir),
                no_timestamp=True,
                collect_perf=True,
                ignore_errors=args.ignore_errors,
                seed=args.seed,
            )
            print(
                f"\n[eval-omni] ({idx + 1}/{len(run_plan)}) Running EvalScope: "
                f"run='{run_label}', datasets={datasets}, limit={args.limit}, max_tokens={args.max_tokens}",
                flush=True,
            )
            result_map = run_task(task_cfg)
            if isinstance(result_map, dict):
                for ds_name, rep in result_map.items():
                    rec = _extract_report_summary(rep)
                    rec["dataset"] = rec.get("dataset") or ds_name
                    rec["run_label"] = run_label
                    rec["speculative"] = spec_enabled
                    summary_records.append(rec)
    finally:
        if server is not None:
            print("[eval-omni] Stopping local omni_server ...", flush=True)
            server.stop()

    md_table = _render_eval_markdown(summary_records)
    (out_dir / "summary.json").write_text(
        json.dumps(summary_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(md_table, encoding="utf-8")
    print("\n================ EvalScope Summary ================\n" + md_table)
    print(f"[eval-omni] Artifacts saved under: {out_dir}")
    return 0


def _ensure_wikitext_corpus(path: Path) -> Path:
    if path.is_file() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[eval-omni] Downloading WikiText-2 raw test split to {path} ...", flush=True)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n".join(row["text"] for row in ds if row.get("text") is not None)
    path.write_text(text, encoding="utf-8")
    return path


def run_ppl_cmd(args: argparse.Namespace) -> int:
    ppl_bin = Path(args.ppl_bin) if args.ppl_bin else (PROJECT_ROOT / "bazel-bin" / "app" / "omni_ppl_eval")
    if not ppl_bin.is_file():
        raise FileNotFoundError(
            f"omni_ppl_eval not found at {ppl_bin}. Build it with: ./script/build.sh --target //app:omni_ppl_eval"
        )

    corpus_path = _ensure_wikitext_corpus(Path(args.text_file).expanduser())
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.work_dir).expanduser() if args.work_dir else (DEFAULT_OUTPUT_ROOT / f"ppl_{timestamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    models = list(args.models)
    ref_model = args.ref_model
    if ref_model and ref_model not in models:
        models.insert(0, ref_model)
    elif ref_model and models[0] != ref_model:
        models.remove(ref_model)
        models.insert(0, ref_model)

    ref_logits_file: Optional[Path] = None
    tmp_dir: Optional[Path] = None
    if ref_model:
        if args.keep_ref_logits:
            ref_logits_file = out_dir / f"{ref_model}_ref_logits.bin"
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix="omni_ppl_ref_"))
            ref_logits_file = tmp_dir / f"{ref_model}_ref_logits.bin"

    results: List[Dict[str, Any]] = []
    try:
        for model_key in models:
            if model_key not in MODEL_CONFIGS:
                raise ValueError(f"Unsupported model: {model_key}")
            conf_path = PROJECT_ROOT / MODEL_CONFIGS[model_key]
            json_out = out_dir / f"{model_key}_ppl.json"
            cmd = [
                str(ppl_bin),
                "--config",
                str(conf_path),
                "--context-size",
                str(args.context_size),
                "--stride",
                str(args.stride),
                "--max-windows",
                str(args.max_windows),
                "--json-out",
                str(json_out),
            ]
            if ref_model and model_key == ref_model:
                cmd += ["--text-file", str(corpus_path), "--dump-logits", str(ref_logits_file)]
            elif ref_model and ref_logits_file is not None:
                cmd += ["--kld-ref", str(ref_logits_file)]
            else:
                cmd += ["--text-file", str(corpus_path)]

            print(f"\n[eval-omni] Running omni_ppl_eval for {model_key} ...", flush=True)
            subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
            data = json.loads(json_out.read_text(encoding="utf-8"))
            data["model"] = model_key
            results.append(data)
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    header = "| Model | Scored Tok | Perplexity | Next-Tok Top1 | Mean KLD (nats) | Delta PPL | Top-1 Agree | Top-5 Agree | Tok/s |"
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    rows = [header, sep]
    for r in results:
        ppl_str = f"{r['perplexity']:.4f} ± {r['perplexity_se']:.4f}"
        top1_str = f"{r['top1_accuracy'] * 100:.2f}%"
        if "mean_kld" in r:
            kld_str = f"{r['mean_kld']:.5f}"
            dppl_str = f"{r['delta_ppl_pct']:+.2f}%"
            t1a_str = f"{r['top1_agreement'] * 100:.2f}%"
            t5a_str = f"{r['top5_agreement'] * 100:.2f}%"
        else:
            kld_str = "ref" if r["model"] == ref_model else "-"
            dppl_str = "0.00%" if r["model"] == ref_model else "-"
            t1a_str = "100.00%" if r["model"] == ref_model else "-"
            t5a_str = "100.00%" if r["model"] == ref_model else "-"
        rows.append(
            f"| {r['model']} | {r['scored_tokens']} | {ppl_str} | {top1_str} | "
            f"{kld_str} | {dppl_str} | {t1a_str} | {t5a_str} | {r['scored_tok_per_sec']:.1f} |"
        )
    table = "\n".join(rows) + "\n"
    (out_dir / "ppl_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "ppl_summary.md").write_text(table, encoding="utf-8")
    print("\n================ PPL / KLD Comparison ================\n" + table)
    print(f"[eval-omni] Artifacts saved under: {out_dir}")
    return 0


def run_compare_cmd(args: argparse.Namespace) -> int:
    records: List[Dict[str, Any]] = []
    for p in args.paths:
        path = Path(p).expanduser()
        summary_file = path / "summary.json" if path.is_dir() else path
        if not summary_file.is_file():
            raise FileNotFoundError(f"Summary file not found: {summary_file}")
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            records.extend(data)
    print(_render_eval_markdown(records))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Omni-Runtime Model Evaluation Toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Run EvalScope LLM/VLM benchmarks against Omni-Runtime")
    p_eval.add_argument(
        "--models",
        nargs="+",
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="One or more model aliases to evaluate",
    )
    p_eval.add_argument(
        "--suite",
        default="smoke",
        choices=list(PRESET_SUITES.keys()),
        help="Preset dataset suite (ignored when --datasets is given)",
    )
    p_eval.add_argument("--datasets", nargs="+", help="Explicit EvalScope dataset names")
    p_eval.add_argument("--limit", type=int, default=None, help="Max samples per dataset")
    p_eval.add_argument("--max-tokens", type=int, default=4096, help="Max generation tokens")
    p_eval.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p_eval.add_argument("--batch-size", type=int, default=1, help="Eval batch size (keep 1 for serial daemon)")
    p_eval.add_argument("--timeout", type=int, default=600, help="Per-request HTTP timeout (seconds)")
    p_eval.add_argument("--retries", type=int, default=2, help="Per-request retry count")
    p_eval.add_argument("--startup-timeout", type=float, default=360.0, help="Server startup timeout (s)")
    p_eval.add_argument("--seed", type=int, default=42, help="Random seed")
    p_eval.add_argument("--dataset-hub", default="modelscope", choices=["modelscope", "huggingface"])
    p_eval.add_argument("--api-url", default="", help="Use an already-running OpenAI-compatible server URL")
    p_eval.add_argument("--api-key", default="EMPTY", help="API key for OpenAI-compatible endpoint")
    p_eval.add_argument("--auto-switch-model", action="store_true", help="Call /v1/models/switch on external server")
    p_eval.add_argument("--host", default="127.0.0.1", help="Local managed server bind host")
    p_eval.add_argument("--port", type=int, default=8089, help="Local managed server bind port")
    p_eval.add_argument("--disable-speculative", action="store_true", help="Disable speculative decoding")
    p_eval.add_argument("--speculative-ab", action="store_true", help="Run each model with spec=on and spec=off")
    p_eval.add_argument("--enable-prefix-cache", action="store_true", help="Enable prefix cache during eval")
    p_eval.add_argument("--keep-think-tags", action="store_true", help="Keep raw <think> tags in content")
    p_eval.add_argument("--ignore-errors", action="store_true", help="Continue on per-sample errors")
    p_eval.add_argument("--work-dir", default="", help="Output directory for reports and logs")

    p_ppl = sub.add_parser("ppl", help="Run C++ omni_ppl_eval for WikiText-2 PPL & KLD quantization comparison")
    p_ppl.add_argument(
        "--models",
        nargs="+",
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="One or more models to evaluate",
    )
    p_ppl.add_argument(
        "--ref-model",
        default="",
        choices=[""] + list(MODEL_CONFIGS.keys()),
        help="Reference model whose FP16 logits are dumped to compute KLD/Top-1/Top-5 for other models",
    )
    p_ppl.add_argument("--text-file", default=str(DEFAULT_WIKITEXT_PATH), help="UTF-8 evaluation corpus path")
    p_ppl.add_argument("--context-size", type=int, default=512, help="Sliding window size in tokens")
    p_ppl.add_argument("--stride", type=int, default=256, help="Sliding window stride in tokens")
    p_ppl.add_argument("--max-windows", type=int, default=0, help="Max windows (0 = entire corpus)")
    p_ppl.add_argument("--keep-ref-logits", action="store_true", help="Keep dumped reference logits file")
    p_ppl.add_argument("--ppl-bin", default="", help="Path to omni_ppl_eval binary")
    p_ppl.add_argument("--work-dir", default="", help="Output directory for PPL/KLD JSON and Markdown reports")

    p_cmp = sub.add_parser("compare", help="Merge and print Markdown comparison table from summary.json files")
    p_cmp.add_argument("paths", nargs="+", help="One or more eval output directories or summary.json paths")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "eval":
        return run_evalscope_cmd(args)
    if args.command == "ppl":
        return run_ppl_cmd(args)
    if args.command == "compare":
        return run_compare_cmd(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
