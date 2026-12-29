#!/usr/bin/env python3
"""OpenAI-compatible HTTP/SSE server and Web Chat host for Omni-Runtime."""

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vla_eval
from embodied_sim import EmbodiedSimManager
from vla_studio import VlaStudioManager
from eval_service import EvalManager, render_markdown_report
from server_services import (
    HardwareMonitor,
    ModelCatalog,
    SessionStore,
    ToolManager,
    normalize_image_bytes,
    parse_conf_file,
)


class ThinkStreamSplitter:
    """Incrementally splits <think>...</think> blocks into reasoning_content and content."""

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, chunk: str) -> List[Tuple[str, str]]:
        """Returns list of (field_name, text) tuples."""
        self._buf += chunk
        emitted: List[Tuple[str, str]] = []
        while self._buf:
            if not self._in_think:
                idx = self._buf.find(self.OPEN_TAG)
                if idx != -1:
                    if idx > 0:
                        emitted.append(("content", self._buf[:idx]))
                    self._buf = self._buf[idx + len(self.OPEN_TAG) :]
                    self._in_think = True
                    continue
                keep = self._partial_suffix_len(self._buf, self.OPEN_TAG)
                if len(self._buf) > keep:
                    emitted.append(("content", self._buf[: len(self._buf) - keep]))
                    self._buf = self._buf[len(self._buf) - keep :]
                break
            else:
                idx = self._buf.find(self.CLOSE_TAG)
                if idx != -1:
                    if idx > 0:
                        emitted.append(("reasoning_content", self._buf[:idx]))
                    self._buf = self._buf[idx + len(self.CLOSE_TAG) :]
                    self._in_think = False
                    continue
                keep = self._partial_suffix_len(self._buf, self.CLOSE_TAG)
                if len(self._buf) > keep:
                    emitted.append(("reasoning_content", self._buf[: len(self._buf) - keep]))
                    self._buf = self._buf[len(self._buf) - keep :]
                break
        return emitted

    def flush(self) -> List[Tuple[str, str]]:
        if not self._buf:
            return []
        field = "reasoning_content" if self._in_think else "content"
        out = [(field, self._buf)]
        self._buf = ""
        return out

    @staticmethod
    def _partial_suffix_len(text: str, tag: str) -> int:
        max_len = min(len(text), len(tag) - 1)
        for length in range(max_len, 0, -1):
            if text.endswith(tag[:length]):
                return length
        return 0


MODEL_CONFIGS: Dict[str, str] = {
    "qwen3-vl-8b": "Omni-Runtime/inference/conf/qwen3_vl_8B_f16.conf",
    "qwen3.8-27b-nvfp4": "Omni-Runtime/inference/conf/qwen3_8_27B_nvfp4.conf",
    "qwen3.8-27b-fp8": "Omni-Runtime/inference/conf/qwen3_8_27B_fp8.conf",
    "qwen4-35b-A3B-nvfp4": "Omni-Runtime/inference/conf/qwen4-35b-A3B-nvfp4.conf",
    "qwen4-35b-A3B-fp8": "Omni-Runtime/inference/conf/qwen4-35b-A3B-fp8.conf",
    "alpamayo2-edge": "Omni-Runtime/inference/conf/alpamayo2_edge.conf",
    "pi05-libero": "Omni-Runtime/inference/conf/pi05-libero.conf",
}

CONTEXT_TIERS: Dict[str, Dict[str, Any]] = {
    "low": {"id": "low", "label": "低 100K", "short_label": "100K", "tokens": 100000},
    "medium": {"id": "medium", "label": "中 200K", "short_label": "200K", "tokens": 200000},
    "high": {"id": "high", "label": "高 1M", "short_label": "1M", "tokens": 1000000},
}
DEFAULT_CONTEXT_TIER = "low"


class OmniDaemonClient:
    """Manages a single resident omni_chat_daemon process with hot model and context-tier switching."""

    def __init__(
        self,
        daemon_bin: str,
        config_path: str,
        model_alias: str,
        cwd: str,
        context_tier: str = DEFAULT_CONTEXT_TIER,
    ) -> None:
        if context_tier not in CONTEXT_TIERS:
            raise ValueError(f"Unsupported context tier: {context_tier}")
        self._daemon_bin = daemon_bin
        self._config_path = config_path
        self._model_alias = model_alias
        self._cwd = cwd
        self._context_tier = context_tier
        self._proc: Optional[subprocess.Popen[str]] = None
        self._write_lock = threading.Lock()
        self._req_lock = threading.Lock()
        self._queues: Dict[str, queue.Queue[Dict[str, Any]]] = {}
        self._ready_event = threading.Event()
        self._ready_info: Dict[str, Any] = {}
        self._startup_error = ""
        self._image_cache_dir = Path(tempfile.mkdtemp(prefix="omni_chat_images_"))

    @property
    def model_alias(self) -> str:
        return self._model_alias

    @property
    def context_tier(self) -> str:
        return self._context_tier

    @property
    def max_context_tokens(self) -> int:
        alias = self._model_alias.strip().lower()
        if alias.startswith("alpamayo") or alias.startswith("pi05"):
            conf_kv = parse_conf_file(Path(self._config_path))
            return max(1024, int(conf_kv.get("max_context_tokens", "8192")))
        return int(CONTEXT_TIERS[self._context_tier]["tokens"])

    def available_models(self) -> List[str]:
        models: List[str] = []
        for name, rel_conf in MODEL_CONFIGS.items():
            if (Path(self._cwd) / rel_conf).is_file():
                models.append(name)
        if self._model_alias not in models:
            models.insert(0, self._model_alias)
        return models

    def _restart_locked(
        self,
        target_model: str,
        conf_path: str,
        target_tier: str,
    ) -> Dict[str, Any]:
        prev_model = self._model_alias
        prev_conf = self._config_path
        prev_tier = self._context_tier
        self.stop()
        self._config_path = conf_path
        self._model_alias = target_model
        self._context_tier = target_tier
        self._ready_event = threading.Event()
        self._ready_info = {}
        self._startup_error = ""
        try:
            self.start()
            return self.model_info
        except Exception as exc:
            self.stop()
            self._config_path = prev_conf
            self._model_alias = prev_model
            self._context_tier = prev_tier
            self._ready_event = threading.Event()
            self._ready_info = {}
            self._startup_error = ""
            try:
                self.start()
            except Exception:
                pass
            raise RuntimeError(
                f"切换至 {target_model} ({CONTEXT_TIERS[target_tier]['label']}) 失败（已回滚至 {prev_model} / {CONTEXT_TIERS[prev_tier]['label']}）: {exc}"
            ) from exc

    def switch_model(self, target_model: str, target_tier: Optional[str] = None) -> Dict[str, Any]:
        if target_model not in MODEL_CONFIGS:
            raise ValueError(f"Unsupported model: {target_model}")
        tier = target_tier or self._context_tier
        if tier not in CONTEXT_TIERS:
            raise ValueError(f"Unsupported context tier: {tier}")
        conf_path = str((Path(self._cwd) / MODEL_CONFIGS[target_model]).resolve())
        if not Path(conf_path).is_file():
            raise FileNotFoundError(f"Model config not found: {conf_path}")
        with self._req_lock:
            if (
                target_model == self._model_alias
                and tier == self._context_tier
                and self._proc is not None
                and self._proc.poll() is None
            ):
                return self.model_info
            return self._restart_locked(target_model, conf_path, tier)

    def switch_context_tier(self, target_tier: str) -> Dict[str, Any]:
        if target_tier not in CONTEXT_TIERS:
            raise ValueError(f"Unsupported context tier: {target_tier}. Choices: {list(CONTEXT_TIERS)}")
        with self._req_lock:
            if target_tier == self._context_tier and self._proc is not None and self._proc.poll() is None:
                return self.model_info
            return self._restart_locked(self._model_alias, self._config_path, target_tier)

    def start(self) -> None:
        cmd = [
            self._daemon_bin,
            "--config",
            self._config_path,
            "--max-context-tokens",
            str(self.max_context_tokens),
        ]
        self._proc = subprocess.Popen(
            cmd,
            cwd=self._cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        reader = threading.Thread(target=self._read_stdout, daemon=True)
        reader.start()
        if not self._ready_event.wait(timeout=300.0):
            raise RuntimeError("Timed out waiting for omni_chat_daemon ready event")
        if self._startup_error:
            raise RuntimeError(self._startup_error)

    @property
    def model_info(self) -> Dict[str, Any]:
        info = dict(self._ready_info)
        conf_kv = parse_conf_file(Path(self._config_path))
        info["context_tier"] = self._context_tier
        info["max_context_tokens"] = self.max_context_tokens
        info["has_draft"] = bool(conf_kv.get("draft_model_path", ""))
        info["draft_block_size"] = int(conf_kv.get("draft_block_size", "0"))
        info["compute_dtype"] = conf_kv.get("compute_dtype", "auto")
        return info

    @property
    def project_root(self) -> Path:
        return Path(self._cwd)

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for raw_line in self._proc.stdout:
            line = raw_line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            etype = event.get("type")
            if etype == "ready":
                self._ready_info = event
                self._ready_event.set()
                continue
            req_id = event.get("id", "")
            q = self._queues.get(req_id)
            if q is not None:
                q.put(event)
        if not self._ready_event.is_set():
            self._startup_error = "omni_chat_daemon exited before ready"
            self._ready_event.set()
        for q in list(self._queues.values()):
            q.put({"type": "error", "message": "daemon process exited"})

    def resolve_image(
        self,
        image_url: str,
        session_store: Optional[SessionStore] = None,
        ephemeral: bool = False,
    ) -> str:
        """Converts data:image/...;base64,..., /v1/uploads/..., or file:// URL to a local path."""
        if image_url.startswith("/v1/uploads/") and session_store is not None:
            resolved = session_store.resolve_upload_path(image_url)
            if resolved is not None:
                return str(resolved)
        if image_url.startswith("data:"):
            if session_store is not None and not ephemeral:
                _, path = session_store.save_data_url(image_url)
                return str(path)
            header, _, b64_data = image_url.partition(",")
            raw, ext = normalize_image_bytes(base64.b64decode(b64_data), header)
            digest = hashlib.sha256(raw).hexdigest()[:24]
            path = self._image_cache_dir / f"{digest}{ext}"
            if not path.exists():
                path.write_bytes(raw)
            return str(path)
        if image_url.startswith("file://"):
            local = Path(image_url[len("file://") :])
            if local.is_file() and local.suffix.lower() in (".webp", ".gif", ".bmp", ".tiff"):
                raw, ext = normalize_image_bytes(local.read_bytes(), local.suffix)
                digest = hashlib.sha256(raw).hexdigest()[:24]
                path = self._image_cache_dir / f"{digest}{ext}"
                if not path.exists():
                    path.write_bytes(raw)
                return str(path)
            return str(local)
        return image_url

    def send_cancel(self, req_id: str) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        payload = json.dumps({"type": "cancel", "id": req_id}) + "\n"
        with self._write_lock:
            try:
                self._proc.stdin.write(payload)
                self._proc.stdin.flush()
            except BrokenPipeError:
                pass

    def generate(self, req_id: str, command: Dict[str, Any]):
        """Generator yielding token/done/error events for a single request."""
        q: queue.Queue[Dict[str, Any]] = queue.Queue()
        with self._req_lock:
            self._queues[req_id] = q
            try:
                assert self._proc is not None and self._proc.stdin is not None
                payload = json.dumps(command, ensure_ascii=False) + "\n"
                with self._write_lock:
                    self._proc.stdin.write(payload)
                    self._proc.stdin.flush()
                while True:
                    event = q.get()
                    yield event
                    if event.get("type") in ("done", "eval_done", "trajectory_done", "action_done", "error"):
                        break
            finally:
                self._queues.pop(req_id, None)

    def predict_action(
        self,
        prompt: str,
        cameras: List[Dict[str, Any]],
        state: List[float],
        num_inference_steps: int = 10,
        seed: int = 42,
    ) -> Dict[str, Any]:
        req_id = f"pi05-{uuid.uuid4().hex[:10]}"
        cmd = {
            "type": "predict_action",
            "id": req_id,
            "prompt": prompt,
            "cameras": cameras,
            "state": state,
            "num_inference_steps": int(num_inference_steps),
            "seed": int(seed),
        }
        done_ev: Dict[str, Any] = {}
        for ev in self.generate(req_id, cmd):
            if ev.get("type") == "action_done":
                done_ev = ev
            elif ev.get("type") == "error":
                raise RuntimeError(ev.get("message", "Pi0.5 action prediction failed"))
        return done_ev

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                with self._write_lock:
                    self._proc.stdin.write(json.dumps({"type": "quit"}) + "\n")
                    self._proc.stdin.flush()
            self._proc.wait(timeout=5.0)
        except Exception:
            self._proc.kill()
        finally:
            self._proc = None

    def cleanup(self) -> None:
        self.stop()
        shutil.rmtree(self._image_cache_dir, ignore_errors=True)


def parse_openai_messages(
    daemon: OmniDaemonClient,
    raw_messages: List[Dict[str, Any]],
    strip_thinking: bool,
    session_store: Optional[SessionStore] = None,
    ephemeral_images: bool = False,
) -> Tuple[List[Dict[str, Any]], str]:
    parsed: List[Dict[str, Any]] = []
    image_path = ""
    for msg in raw_messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        has_image = False
        text_parts: List[str] = []
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    text_parts.append(str(part.get("text", "")))
                elif ptype == "image_url":
                    url_obj = part.get("image_url", {})
                    url = url_obj.get("url", "") if isinstance(url_obj, dict) else str(url_obj)
                    if url:
                        image_path = daemon.resolve_image(
                            url, session_store, ephemeral=ephemeral_images
                        )
                        has_image = True
        text = "".join(text_parts)
        if strip_thinking and role == "assistant":
            close_idx = text.find("</think>")
            if close_idx != -1:
                text = text[close_idx + len("</think>") :].lstrip("\r\n ")
        parsed.append({"role": role, "content": text, "has_image": has_image})
    return parsed, image_path


def make_handler(
    daemon: OmniDaemonClient,
    web_root: Path,
    session_store: SessionStore,
    monitor: HardwareMonitor,
    catalog: ModelCatalog,
    tools: ToolManager,
    eval_manager: EvalManager,
    vla_studio: VlaStudioManager,
    embodied_sim: EmbodiedSimManager,
    default_speculative: bool = True,
    default_prefix_cache: bool = True,
    ephemeral_images: bool = False,
):
    def _health_payload() -> Dict[str, Any]:
        info = daemon.model_info
        return {
            "status": "ok",
            "model": daemon.model_alias,
            "available_models": daemon.available_models(),
            "architecture": info.get("model", ""),
            "backend": info.get("backend", ""),
            "supports_images": info.get("supports_images", False),
            "supports_actions": info.get("supports_actions", False),
            "context_tier": info.get("context_tier", DEFAULT_CONTEXT_TIER),
            "context_tiers": list(CONTEXT_TIERS.values()),
            "max_context_tokens": info.get("max_context_tokens", CONTEXT_TIERS[DEFAULT_CONTEXT_TIER]["tokens"]),
            "has_draft": info.get("has_draft", False),
            "draft_block_size": info.get("draft_block_size", 0),
            "compute_dtype": info.get("compute_dtype", "auto"),
            "uptime_sec": round(monitor.uptime_sec, 1),
            "eval_active_run_id": eval_manager.get_presets().get("active_run_id"),
            "studio_active_job_id": vla_studio.active_job_id,
        }

    class OmniRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[omni-server] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, status: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(
            self,
            file_path: Path,
            content_type: Optional[str] = None,
            head_only: bool = False,
        ) -> None:
            total_size = file_path.stat().st_size
            ctype = content_type or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"

            range_hdr = self.headers.get("Range")
            start = 0
            end = total_size - 1
            status = 200
            if range_hdr and range_hdr.startswith("bytes=") and total_size > 0:
                spec = range_hdr[len("bytes=") :].split(",", 1)[0].strip()
                if "-" in spec:
                    s_part, _, e_part = spec.partition("-")
                    try:
                        if s_part == "":
                            suffix_len = int(e_part)
                            start = max(0, total_size - suffix_len)
                            end = total_size - 1
                        else:
                            start = int(s_part)
                            end = int(e_part) if e_part else (total_size - 1)
                    except ValueError:
                        start, end = 0, total_size - 1
                    if start < 0 or start >= total_size or end < start:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{total_size}")
                        self.send_header("Content-Length", "0")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()
                        return
                    end = min(end, total_size - 1)
                    status = 206

            length = max(0, end - start + 1) if total_size > 0 else 0
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-cache")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            if head_only or length == 0:
                return
            try:
                with open(file_path, "rb") as fp:
                    fp.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fp.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_HEAD(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path.startswith("/v1/eval/runs/") and "/videos/" in path:
                suffix = path[len("/v1/eval/runs/") :]
                run_id, _, filename = suffix.partition("/videos/")
                video_file = eval_manager.resolve_run_video(run_id, filename)
                if video_file is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                ctype = "image/webp" if video_file.suffix == ".webp" else "video/webm"
                self._send_file(video_file, content_type=ctype, head_only=True)
                return
            if path.startswith("/v1/vla/studio/media/"):
                suffix = path[len("/v1/vla/studio/media/") :]
                job_id, _, rel_path = suffix.partition("/")
                media_file = vla_studio.resolve_media(job_id, rel_path)
                if media_file is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                ctype = (
                    "video/mp4" if media_file.suffix == ".mp4"
                    else "video/webm" if media_file.suffix == ".webm"
                    else "image/jpeg" if media_file.suffix == ".jpg"
                    else "image/webp"
                )
                self._send_file(media_file, content_type=ctype, head_only=True)
                return
            if path.startswith("/v1/uploads/"):
                upload_file = session_store.resolve_upload_path(path)
                if upload_file is not None:
                    self._send_file(upload_file, head_only=True)
                    return
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_DELETE(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path.startswith("/v1/sessions/"):
                sid = path[len("/v1/sessions/") :]
                ok = session_store.delete_session(sid)
                self._send_json(200, {"deleted": ok, "id": sid})
                return
            if path.startswith("/v1/vla/studio/jobs/"):
                job_id = path[len("/v1/vla/studio/jobs/") :]
                try:
                    ok = vla_studio.delete_job(job_id)
                    self._send_json(200, {"deleted": ok, "id": job_id})
                except Exception as exc:
                    self._send_json(409, {"error": {"message": str(exc)}})
                return
            if path.startswith("/v1/eval/runs/"):
                run_id = path[len("/v1/eval/runs/") :]
                try:
                    ok = eval_manager.delete_run(run_id)
                    self._send_json(200, {"deleted": ok, "id": run_id})
                except Exception as exc:
                    self._send_json(409, {"error": {"message": str(exc)}})
                return
            if path.startswith("/v1/eval/golden-sets/"):
                set_id = path[len("/v1/eval/golden-sets/") :]
                try:
                    ok = eval_manager.delete_golden_set(set_id)
                    self._send_json(200, {"deleted": ok, "id": set_id})
                except Exception as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path == "/health":
                self._send_json(200, _health_payload())
                return
            if path == "/v1/models":
                now = int(time.time())
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": name,
                                "object": "model",
                                "created": now,
                                "owned_by": "omni-runtime",
                                "active": name == daemon.model_alias,
                            }
                            for name in daemon.available_models()
                        ],
                    },
                )
                return
            if path == "/v1/monitor":
                self._send_json(200, monitor.snapshot(daemon.model_alias, daemon.model_info))
                return
            if path == "/v1/models/catalog":
                snap = monitor.snapshot(daemon.model_alias, daemon.model_info)
                ram_mib = float(snap.get("hardware", {}).get("ram_total_mib", 0.0))
                self._send_json(200, catalog.list_catalog(daemon.model_alias, ram_mib))
                return
            if path == "/v1/sessions":
                self._send_json(200, {"sessions": session_store.list_sessions()})
                return
            if path == "/v1/tools":
                self._send_json(200, tools.get_config())
                return
            if path == "/v1/vla/studio/catalog":
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                page = int((qs.get("page") or ["1"])[0])
                page_size = int((qs.get("page_size") or ["24"])[0])
                q = str((qs.get("q") or [""])[0])
                refresh = str((qs.get("refresh") or ["0"])[0]).lower() in ("1", "true", "yes")
                self._send_json(200, vla_studio.query_catalog(page=page, page_size=page_size, query_str=q, force_refresh=refresh))
                return
            if path == "/v1/embodied/catalog":
                self._send_json(200, embodied_sim.get_catalog())
                return
            if path == "/v1/embodied/jobs":
                self._send_json(200, {"jobs": embodied_sim.list_jobs()})
                return
            if path.startswith("/v1/embodied/jobs/"):
                job_id = path[len("/v1/embodied/jobs/") :]
                job = embodied_sim.get_job(job_id)
                if job is None:
                    self._send_json(404, {"error": {"message": "Embodied sim job not found"}})
                    return
                self._send_json(200, {"job": job})
                return
            if path.startswith("/v1/embodied/media/"):
                fname = path[len("/v1/embodied/media/") :]
                mfile = embodied_sim.resolve_media(fname)
                if mfile is None:
                    self._send_json(404, {"error": {"message": "Embodied media not found"}})
                    return
                ctype = "video/mp4" if mfile.suffix == ".mp4" else "image/jpeg"
                self._send_file(mfile, content_type=ctype)
                return
            if path == "/v1/vla/studio/jobs":
                self._send_json(200, {"jobs": vla_studio.list_jobs(), "active_job_id": vla_studio.active_job_id})
                return
            if path.startswith("/v1/vla/studio/jobs/"):
                job_id = path[len("/v1/vla/studio/jobs/") :]
                job = vla_studio.get_job(job_id)
                if job is None:
                    self._send_json(404, {"error": {"message": "VLA studio job not found"}})
                    return
                self._send_json(200, {"job": job})
                return
            if path.startswith("/v1/vla/studio/media/"):
                suffix = path[len("/v1/vla/studio/media/") :]
                job_id, _, rel_path = suffix.partition("/")
                media_file = vla_studio.resolve_media(job_id, rel_path)
                if media_file is None:
                    self._send_json(404, {"error": {"message": "VLA studio media not found"}})
                    return
                ctype = (
                    "video/mp4" if media_file.suffix == ".mp4"
                    else "video/webm" if media_file.suffix == ".webm"
                    else "image/jpeg" if media_file.suffix == ".jpg"
                    else "image/webp"
                )
                self._send_file(media_file, content_type=ctype)
                return
            if path == "/v1/eval/presets":
                self._send_json(200, eval_manager.get_presets())
                return
            if path == "/v1/eval/vla/clips":
                self._send_json(200, eval_manager.list_vla_clips())
                return
            if path == "/v1/eval/golden-sets":
                self._send_json(200, {"golden_sets": eval_manager.list_golden_sets()})
                return
            if path.startswith("/v1/eval/golden-sets/"):
                set_id = path[len("/v1/eval/golden-sets/") :]
                gset = eval_manager.get_golden_set(set_id)
                if gset is None:
                    self._send_json(404, {"error": {"message": "Golden set not found"}})
                    return
                self._send_json(200, {"golden_set": gset})
                return
            if path == "/v1/eval/runs":
                self._send_json(200, {"runs": eval_manager.list_runs()})
                return
            if path.startswith("/v1/eval/runs/"):
                suffix = path[len("/v1/eval/runs/") :]
                if "/videos/" in suffix:
                    run_id, _, filename = suffix.partition("/videos/")
                    video_file = eval_manager.resolve_run_video(run_id, filename)
                    if video_file is None:
                        self._send_json(404, {"error": {"message": "Evaluation video not found"}})
                        return
                    qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                    if "frame" in qs and video_file.suffix == ".webp":
                        try:
                            frame_idx = int(qs["frame"][0])
                        except ValueError:
                            frame_idx = 0
                        jpg = vla_eval.extract_webp_frame_jpeg(video_file, frame_idx)
                        if jpg is None:
                            self._send_json(404, {"error": {"message": "Frame extraction failed"}})
                            return
                        try:
                            self.send_response(200)
                            self.send_header("Content-Type", "image/jpeg")
                            self.send_header("Content-Length", str(len(jpg)))
                            self.send_header("Cache-Control", "public, max-age=3600")
                            self.send_header("Access-Control-Allow-Origin", "*")
                            self.end_headers()
                            self.wfile.write(jpg)
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                        return
                    ctype = "image/webp" if video_file.suffix == ".webp" else "video/webm"
                    self._send_file(video_file, content_type=ctype)
                    return
                if suffix.endswith("/export"):
                    run_id = suffix[: -len("/export")]
                    run = eval_manager.get_run(run_id)
                    if run is None:
                        self._send_json(404, {"error": {"message": "Evaluation run not found"}})
                        return
                    md = render_markdown_report(run).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/markdown; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{run_id}.md"')
                    self.send_header("Content-Length", str(len(md)))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(md)
                    return
                run = eval_manager.get_run(suffix)
                if run is None:
                    self._send_json(404, {"error": {"message": "Evaluation run not found"}})
                    return
                self._send_json(200, {"run": run})
                return
            if path.startswith("/v1/uploads/"):
                upload_file = session_store.resolve_upload_path(path)
                if upload_file is not None:
                    self._send_file(upload_file)
                    return
                self._send_json(404, {"error": {"message": "Upload not found"}})
                return
            static_name = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
            if "/" not in static_name and "\\" not in static_name:
                candidate = (web_root / static_name).resolve()
                if candidate.parent == web_root.resolve() and candidate.is_file():
                    self._send_file(candidate)
                    return
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

        def do_POST(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            if path == "/v1/cancel":
                req_id = str(body.get("request_id", ""))
                daemon.send_cancel(req_id)
                self._send_json(200, {"status": "cancel_requested", "request_id": req_id})
                return

            if path == "/v1/models/switch":
                if eval_manager.get_presets().get("active_run_id") or vla_studio.active_job_id:
                    self._send_json(
                        409,
                        {"error": {"message": "当前有评估或智驾规划任务正在运行，请先等待完成或取消后再切换模型"}},
                    )
                    return
                target_model = str(body.get("model", "")).strip()
                target_tier = str(body.get("context_tier", "")).strip() or None
                try:
                    daemon.switch_model(target_model, target_tier=target_tier)
                    self._send_json(200, _health_payload())
                except Exception as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                return

            if path == "/v1/context/tier":
                if eval_manager.get_presets().get("active_run_id") or vla_studio.active_job_id:
                    self._send_json(
                        409,
                        {"error": {"message": "当前有评估或智驾规划任务正在运行，请先等待完成或取消后再切换上下文档位"}},
                    )
                    return
                target_tier = str(body.get("tier", "")).strip()
                try:
                    daemon.switch_context_tier(target_tier)
                    self._send_json(200, _health_payload())
                except Exception as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                return

            if path == "/v1/eval/runs":
                if vla_studio.active_job_id:
                    self._send_json(409, {"error": {"message": "智驾规划任务正在运行中，请先等待完成或取消"}})
                    return
                try:
                    run = eval_manager.start_run(body)
                    self._send_json(200, {"run": run})
                except Exception as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                return

            if path == "/v1/vla/studio/jobs":
                try:
                    job = vla_studio.start_job(body)
                    self._send_json(200, {"job": job})
                except Exception as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                return

            if path.startswith("/v1/vla/studio/jobs/") and path.endswith("/cancel"):
                job_id = path[len("/v1/vla/studio/jobs/") : -len("/cancel")]
                ok = vla_studio.cancel_job(job_id)
                self._send_json(200, {"cancelled": ok, "id": job_id})
                return

            if path == "/v1/eval/vla/download":
                try:
                    status = eval_manager.start_vla_download(
                        str(body.get("clip_id") or ""),
                        t0_s=float(body.get("t0_s", 4.0)),
                        nav_text=str(body.get("nav_text") or ""),
                    )
                    self._send_json(200, {"download_status": status})
                except Exception as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                return

            if path == "/v1/vla/predict_trajectory":
                req_id = f"vla-{uuid.uuid4().hex[:10]}"
                cmd = dict(body)
                cmd["type"] = "predict_trajectory"
                cmd["id"] = req_id
                try:
                    done_ev: Dict[str, Any] = {}
                    for ev in daemon.generate(req_id, cmd):
                        if ev.get("type") == "trajectory_done":
                            done_ev = ev
                        elif ev.get("type") == "error":
                            raise RuntimeError(ev.get("message", "trajectory prediction failed"))
                    self._send_json(200, done_ev)
                except Exception as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                return

            if path == "/v1/embodied/jobs":
                try:
                    job = embodied_sim.start_job(body)
                    self._send_json(200, {"job": job})
                except Exception as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                return

            if path.startswith("/v1/embodied/jobs/") and path.endswith("/cancel"):
                job_id = path[len("/v1/embodied/jobs/") : -len("/cancel")]
                ok = embodied_sim.cancel_job(job_id)
                self._send_json(200, {"cancelled": ok, "id": job_id})
                return

            if path == "/v1/embodied/predict_action":
                try:
                    done_ev = daemon.predict_action(
                        prompt=str(body.get("prompt", "")),
                        cameras=list(body.get("cameras") or []),
                        state=list(body.get("state") or []),
                        num_inference_steps=int(body.get("num_inference_steps", 10)),
                        seed=int(body.get("seed", 42)),
                    )
                    self._send_json(200, done_ev)
                except Exception as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                return

            if path == "/v1/eval/golden-sets":
                try:
                    saved = eval_manager.save_golden_set(
                        str(body.get("id") or ""),
                        str(body.get("name") or ""),
                        body.get("cases"),
                    )
                    self._send_json(200, {"golden_set": saved, "golden_sets": eval_manager.list_golden_sets()})
                except Exception as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                return

            if path.startswith("/v1/eval/runs/") and path.endswith("/cancel"):
                run_id = path[len("/v1/eval/runs/") : -len("/cancel")]
                ok = eval_manager.cancel_run(run_id)
                self._send_json(200, {"cancelled": ok, "id": run_id})
                return

            if path == "/v1/sessions":
                try:
                    saved = session_store.save_session(body)
                    self._send_json(200, {"session": saved})
                except Exception as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                return

            if path == "/v1/tools":
                updated = tools.update_config(body)
                self._send_json(200, updated)
                return

            if path == "/v1/tools/web_search":
                try:
                    hits = tools.run_web_search(str(body.get("query", "")))
                    self._send_json(200, {"results": hits})
                except Exception as exc:
                    self._send_json(502, {"error": {"message": str(exc)}})
                return

            if path == "/v1/messages":
                self._handle_anthropic_messages(body)
                return

            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unsupported endpoint: {path}"}})
                return

            raw_messages = body.get("messages", [])
            if not isinstance(raw_messages, list) or not raw_messages:
                self._send_json(400, {"error": {"message": "messages must be a non-empty list"}})
                return

            req_id = str(body.get("request_id") or f"chatcmpl-{uuid.uuid4().hex[:12]}")
            is_stream = bool(body.get("stream", False))
            raw_max_tokens = body.get("max_completion_tokens")
            if raw_max_tokens is None:
                raw_max_tokens = body.get("max_tokens")
            max_tokens = int(raw_max_tokens) if raw_max_tokens is not None else 2048
            raw_thinking_budget = body.get("thinking_budget")
            thinking_budget = int(raw_thinking_budget) if raw_thinking_budget is not None else 0
            temperature = float(body.get("temperature") or 0.0)
            top_p = float(body.get("top_p") if body.get("top_p") is not None else 1.0)
            top_k = int(body.get("top_k") or 0)
            presence_penalty = float(body.get("presence_penalty") or 0.0)
            raw_seed = body.get("seed")
            seed = int(raw_seed) if raw_seed is not None and int(raw_seed) > 0 else 0
            chat_tmpl_kwargs = body.get("chat_template_kwargs") or {}
            if "enable_thinking" in body:
                enable_thinking = bool(body.get("enable_thinking"))
            elif isinstance(chat_tmpl_kwargs, dict) and "enable_thinking" in chat_tmpl_kwargs:
                enable_thinking = bool(chat_tmpl_kwargs.get("enable_thinking"))
            else:
                enable_thinking = True
            is_speculative = bool(body.get("enable_speculative", default_speculative))
            enable_cache = bool(body.get("enable_prefix_cache", default_prefix_cache))
            strip_thinking = bool(body.get("strip_thinking_history", False))
            split_thinking = bool(body.get("split_thinking", True))
            enable_tools = bool(body.get("enable_tools", False))
            stop_raw = body.get("stop", [])
            stop_sequences = [stop_raw] if isinstance(stop_raw, str) else list(stop_raw or [])

            messages, image_path = parse_openai_messages(
                daemon,
                raw_messages,
                strip_thinking,
                session_store,
                ephemeral_images=ephemeral_images,
            )
            if enable_tools and messages:
                last_user = next(
                    (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
                )
                tool_ctx = tools.build_tool_context(last_user)
                if tool_ctx:
                    if messages[0]["role"] == "system":
                        messages[0]["content"] = (messages[0]["content"] + "\n\n" + tool_ctx).strip()
                    else:
                        messages.insert(0, {"role": "system", "content": tool_ctx, "has_image": False})
            command = {
                "type": "generate",
                "id": req_id,
                "messages": messages,
                "assistant_prefill": str(body.get("assistant_prefill") or ""),
                "image_path": image_path,
                "max_new_tokens": max_tokens,
                "thinking_budget_tokens": thinking_budget,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "presence_penalty": presence_penalty,
                "seed": seed,
                "enable_thinking": enable_thinking,
                "is_speculative_enabled": is_speculative,
                "enable_prefix_cache": enable_cache,
                "auto_clamp_max_new_tokens": True,
                "stop_sequences": stop_sequences,
            }

            if is_stream:
                self._handle_stream(req_id, command, split_thinking=split_thinking)
            else:
                self._handle_non_stream(req_id, command, split_thinking=split_thinking)

        def _handle_stream(
            self, req_id: str, command: Dict[str, Any], split_thinking: bool = True
        ) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            model_alias = daemon.model_alias
            created = int(time.time())
            splitter = ThinkStreamSplitter() if split_thinking else None
            reasoning_parts: List[str] = []
            content_parts: List[str] = []
            active_id = req_id

            def _emit_delta(field: str, text: str) -> None:
                chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_alias,
                    "choices": [{"index": 0, "delta": {field: text}, "finish_reason": None}],
                }
                self.wfile.write(
                    f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                )
                self.wfile.flush()

            try:
                final_event: Optional[Dict[str, Any]] = None
                for event in daemon.generate(req_id, command):
                    etype = event.get("type")
                    if etype == "token":
                        raw_text = event.get("text", "")
                        emitted = splitter.feed(raw_text) if splitter is not None else [("content", raw_text)]
                        for field, text in emitted:
                            if field == "reasoning_content":
                                reasoning_parts.append(text)
                            else:
                                content_parts.append(text)
                            _emit_delta(field, text)
                    elif etype == "done":
                        flushed = splitter.flush() if splitter is not None else []
                        for field, text in flushed:
                            if field == "reasoning_content":
                                reasoning_parts.append(text)
                            else:
                                content_parts.append(text)
                            _emit_delta(field, text)
                        final_event = dict(event)
                    elif etype == "error":
                        err = {"error": {"message": event.get("message", "inference error")}}
                        self.wfile.write(
                            f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")
                        )
                        self.wfile.flush()
                        return

                # If thinking budget was reached before </think>, gracefully close thinking and
                # stream the final answer directly using Prefix Cache continuation.
                if (
                    final_event is not None
                    and final_event.get("is_thinking_budget_reached")
                    and not final_event.get("is_cancelled")
                    and not "".join(content_parts).strip()
                ):
                    reasoning_text = "".join(reasoning_parts)
                    if split_thinking:
                        _emit_delta(
                            "reasoning_content",
                            "\n[已达思考预算上限，自动收敛思考并生成最终回答...]",
                        )
                    rem_tokens = max(
                        256,
                        int(command.get("max_new_tokens", 2048))
                        - int(final_event.get("decode_tokens", 0)),
                    )
                    conv_cmd = dict(command)
                    conv_id = f"{req_id}-conv"
                    active_id = conv_id
                    conv_cmd["id"] = conv_id
                    conv_cmd["assistant_prefill"] = (
                        f"<think>{reasoning_text}\n"
                        "Okay, I have thought enough and will now provide the concise final answer.\n"
                        "</think>\n"
                    )
                    conv_cmd["max_new_tokens"] = rem_tokens
                    conv_cmd["thinking_budget_tokens"] = 0
                    conv_cmd["enable_prefix_cache"] = True
                    conv_splitter = ThinkStreamSplitter() if split_thinking else None
                    conv_event: Optional[Dict[str, Any]] = None
                    for ev in daemon.generate(conv_id, conv_cmd):
                        et = ev.get("type")
                        if et == "token":
                            raw_t = ev.get("text", "")
                            emitted = (
                                conv_splitter.feed(raw_t)
                                if conv_splitter is not None
                                else [("content", raw_t)]
                            )
                            for field, text in emitted:
                                _emit_delta(field, text)
                        elif et == "done":
                            flushed = conv_splitter.flush() if conv_splitter is not None else []
                            for field, text in flushed:
                                _emit_delta(field, text)
                            conv_event = dict(ev)
                        elif et == "error":
                            err = {"error": {"message": ev.get("message", "inference error")}}
                            self.wfile.write(
                                f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")
                            )
                            self.wfile.flush()
                            return
                    if conv_event is not None:
                        total_dec = int(final_event.get("decode_tokens", 0)) + int(
                            conv_event.get("decode_tokens", 0)
                        )
                        total_dec_ms = float(final_event.get("decode_time_ms", 0.0)) + float(
                            conv_event.get("decode_time_ms", 0.0)
                        )
                        final_event["decode_tokens"] = total_dec
                        final_event["decode_time_ms"] = total_dec_ms
                        final_event["decode_tps"] = (
                            total_dec / (total_dec_ms / 1000.0) if total_dec_ms > 0.0 else 0.0
                        )
                        final_event["is_truncated"] = bool(conv_event.get("is_truncated", False))
                        final_event["is_cancelled"] = bool(conv_event.get("is_cancelled", False))

                if final_event is not None:
                    is_truncated = bool(final_event.get("is_truncated", False))
                    monitor.record_request(model_alias, final_event)
                    final_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_alias,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": "length" if is_truncated else "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": final_event.get("prefill_tokens", 0)
                            + final_event.get("cached_prefix_tokens", 0),
                            "completion_tokens": final_event.get("decode_tokens", 0) + 1,
                            "total_tokens": final_event.get("prefill_tokens", 0)
                            + final_event.get("cached_prefix_tokens", 0)
                            + final_event.get("decode_tokens", 0)
                            + 1,
                        },
                        "omni_stats": {
                            "prefill_tokens": final_event.get("prefill_tokens", 0),
                            "cached_prefix_tokens": final_event.get("cached_prefix_tokens", 0),
                            "decode_tokens": final_event.get("decode_tokens", 0),
                            "vision_time_ms": final_event.get("vision_time_ms", 0.0),
                            "prefill_time_ms": final_event.get("prefill_time_ms", 0.0),
                            "decode_time_ms": final_event.get("decode_time_ms", 0.0),
                            "prefill_tps": final_event.get("prefill_tps", 0.0),
                            "decode_tps": final_event.get("decode_tps", 0.0),
                            "spec_accept_rate": final_event.get("spec_accept_rate", 0.0),
                            "avg_tok_per_step": final_event.get("avg_tok_per_step", 1.0),
                            "is_vision_cache_hit": final_event.get("is_vision_cache_hit", False),
                            "is_truncated": is_truncated,
                            "is_cancelled": final_event.get("is_cancelled", False),
                        },
                    }
                    self.wfile.write(
                        f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                daemon.send_cancel(active_id)

        def _handle_non_stream(
            self, req_id: str, command: Dict[str, Any], split_thinking: bool = True
        ) -> None:
            model_alias = daemon.model_alias
            splitter = ThinkStreamSplitter() if split_thinking else None
            content_parts: List[str] = []
            reasoning_parts: List[str] = []
            stats: Dict[str, Any] = {}
            for event in daemon.generate(req_id, command):
                etype = event.get("type")
                if etype == "token":
                    raw_text = event.get("text", "")
                    emitted = splitter.feed(raw_text) if splitter is not None else [("content", raw_text)]
                    for field, text in emitted:
                        if field == "reasoning_content":
                            reasoning_parts.append(text)
                        else:
                            content_parts.append(text)
                elif etype == "done":
                    flushed = splitter.flush() if splitter is not None else []
                    for field, text in flushed:
                        if field == "reasoning_content":
                            reasoning_parts.append(text)
                        else:
                            content_parts.append(text)
                    stats = event
                    monitor.record_request(model_alias, event)
                elif etype == "error":
                    self._send_json(500, {"error": {"message": event.get("message", "error")}})
                    return
            content_text = "".join(content_parts)
            reasoning_text = "".join(reasoning_parts)
            # When thinking budget is hit before </think>, continue directly after </think>\n
            # via assistant_prefill so the model cannot re-open a second <think> block.
            if stats.get("is_thinking_budget_reached") and not content_text.strip():
                rem_tokens = max(
                    256,
                    int(command.get("max_new_tokens", 2048)) - int(stats.get("decode_tokens", 0)),
                )
                conv_cmd = dict(command)
                conv_cmd["id"] = f"{req_id}-conv"
                conv_cmd["assistant_prefill"] = (
                    f"<think>{reasoning_text}\n"
                    "Okay, I have thought enough and will now provide the concise final answer.\n"
                    "</think>\n"
                )
                conv_cmd["max_new_tokens"] = rem_tokens
                conv_cmd["thinking_budget_tokens"] = 0
                conv_cmd["enable_prefix_cache"] = True
                conv_splitter = ThinkStreamSplitter() if split_thinking else None
                conv_content: List[str] = []
                for ev in daemon.generate(conv_cmd["id"], conv_cmd):
                    et = ev.get("type")
                    if et == "token":
                        raw_t = ev.get("text", "")
                        em = conv_splitter.feed(raw_t) if conv_splitter is not None else [("content", raw_t)]
                        for fld, txt in em:
                            if fld != "reasoning_content":
                                conv_content.append(txt)
                    elif et == "done":
                        fl = conv_splitter.flush() if conv_splitter is not None else []
                        for fld, txt in fl:
                            if fld != "reasoning_content":
                                conv_content.append(txt)
                        stats["decode_tokens"] = int(stats.get("decode_tokens", 0)) + int(ev.get("decode_tokens", 0)) + 1
                        stats["decode_time_ms"] = float(stats.get("decode_time_ms", 0.0)) + float(ev.get("decode_time_ms", 0.0))
                        stats["is_truncated"] = bool(ev.get("is_truncated", False))
                raw_conv = "".join(conv_content)
                close_idx = raw_conv.rfind("</think>")
                if close_idx != -1:
                    reasoning_text = (reasoning_text + "\n" + raw_conv[:close_idx]).strip()
                    raw_conv = raw_conv[close_idx + len("</think>") :].lstrip("\r\n ")
                if raw_conv.strip():
                    content_text = raw_conv
            # Fall back to reasoning text if generation truncated inside <think> before producing an answer.
            if not content_text.strip() and reasoning_text:
                content_text = reasoning_text
            message: Dict[str, Any] = {
                "role": "assistant",
                "content": content_text,
            }
            if reasoning_text:
                message["reasoning_content"] = reasoning_text
            prompt_tokens = stats.get("prefill_tokens", 0) + stats.get("cached_prefix_tokens", 0)
            completion_tokens = stats.get("decode_tokens", 0) + 1
            is_truncated = bool(stats.get("is_truncated", False))
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_alias,
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": "length" if is_truncated else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                    "omni_stats": stats,
                },
            )

        def _handle_anthropic_messages(self, body: Dict[str, Any]) -> None:
            model_alias = daemon.model_alias
            raw_messages = body.get("messages", [])
            if not isinstance(raw_messages, list) or not raw_messages:
                self._send_json(400, {"error": {"message": "messages must be a non-empty list"}})
                return
            openai_messages: List[Dict[str, Any]] = []
            system_text = body.get("system", "")
            if isinstance(system_text, str) and system_text:
                openai_messages.append({"role": "system", "content": system_text})
            for msg in raw_messages:
                role = str(msg.get("role", "user"))
                content = msg.get("content", "")
                if isinstance(content, str):
                    openai_messages.append({"role": role, "content": content})
                elif isinstance(content, list):
                    parts: List[Dict[str, Any]] = []
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        if part.get("type") == "text":
                            parts.append({"type": "text", "text": str(part.get("text", ""))})
                        elif part.get("type") == "image":
                            src = part.get("source", {})
                            if src.get("type") == "base64" and src.get("data"):
                                mime = src.get("media_type", "image/jpeg")
                                parts.append(
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": f"data:{mime};base64,{src['data']}"},
                                    }
                                )
                    openai_messages.append({"role": role, "content": parts})

            req_id = f"msg_{uuid.uuid4().hex[:16]}"
            max_tokens = int(body.get("max_tokens", 2048))
            is_stream = bool(body.get("stream", False))
            stop_sequences = list(body.get("stop_sequences") or [])
            messages, image_path = parse_openai_messages(daemon, openai_messages, False)
            command = {
                "type": "generate",
                "id": req_id,
                "messages": messages,
                "image_path": image_path,
                "max_new_tokens": max_tokens,
                "is_speculative_enabled": True,
                "enable_prefix_cache": True,
                "auto_clamp_max_new_tokens": True,
                "stop_sequences": stop_sequences,
            }
            if is_stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                start_evt = {
                    "type": "message_start",
                    "message": {
                        "id": req_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": model_alias,
                    },
                }
                self.wfile.write(
                    f"event: message_start\ndata: {json.dumps(start_evt, ensure_ascii=False)}\n\n".encode(
                        "utf-8"
                    )
                )
                self.wfile.write(
                    b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
                )
                self.wfile.flush()
                try:
                    for event in daemon.generate(req_id, command):
                        etype = event.get("type")
                        if etype == "token":
                            delta = {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {"type": "text_delta", "text": event.get("text", "")},
                            }
                            self.wfile.write(
                                f"event: content_block_delta\ndata: {json.dumps(delta, ensure_ascii=False)}\n\n".encode(
                                    "utf-8"
                                )
                            )
                            self.wfile.flush()
                        elif etype == "done":
                            stop_reason = "max_tokens" if event.get("is_truncated") else "end_turn"
                            self.wfile.write(
                                b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                            )
                            msg_delta = {
                                "type": "message_delta",
                                "delta": {"stop_reason": stop_reason},
                                "usage": {"output_tokens": event.get("decode_tokens", 0) + 1},
                            }
                            self.wfile.write(
                                f"event: message_delta\ndata: {json.dumps(msg_delta, ensure_ascii=False)}\n\n".encode(
                                    "utf-8"
                                )
                            )
                            self.wfile.write(
                                b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                            )
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    daemon.send_cancel(req_id)
                return

            chunks: List[str] = []
            stats: Dict[str, Any] = {}
            for event in daemon.generate(req_id, command):
                etype = event.get("type")
                if etype == "token":
                    chunks.append(event.get("text", ""))
                elif etype == "done":
                    stats = event
                elif etype == "error":
                    self._send_json(500, {"error": {"message": event.get("message", "error")}})
                    return
            stop_reason = "max_tokens" if stats.get("is_truncated") else "end_turn"
            self._send_json(
                200,
                {
                    "id": req_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_alias,
                    "content": [{"type": "text", "text": "".join(chunks)}],
                    "stop_reason": stop_reason,
                    "usage": {
                        "input_tokens": stats.get("prefill_tokens", 0)
                        + stats.get("cached_prefix_tokens", 0),
                        "output_tokens": stats.get("decode_tokens", 0) + 1,
                    },
                },
            )

    return OmniRequestHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Omni-Runtime OpenAI HTTP/SSE Chat Server")
    parser.add_argument("--daemon", required=True, help="Path to omni_chat_daemon binary")
    parser.add_argument("--config", required=True, help="Path to model .conf file")
    parser.add_argument("--model-name", default="omni-model", help="Served model display name")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8080, help="Bind port")
    parser.add_argument(
        "--context-tier",
        default=DEFAULT_CONTEXT_TIER,
        choices=list(CONTEXT_TIERS.keys()),
        help="Context capacity tier: low (100K), medium (200K), high (1M)",
    )
    parser.add_argument("--cwd", default=os.getcwd(), help="Working directory for daemon")
    parser.add_argument(
        "--disable-speculative",
        action="store_true",
        help="Disable speculative decoding by default unless overridden per request",
    )
    parser.add_argument(
        "--disable-prefix-cache",
        action="store_true",
        help="Disable prefix cache by default unless overridden per request",
    )
    parser.add_argument(
        "--ephemeral-images",
        action="store_true",
        help="Store inline base64 images in a temporary cache instead of persistent uploads/",
    )
    args = parser.parse_args()

    web_root = Path(__file__).resolve().parent / "web"
    daemon = OmniDaemonClient(
        args.daemon,
        args.config,
        args.model_name,
        args.cwd,
        context_tier=args.context_tier,
    )
    session_store = SessionStore()
    monitor = HardwareMonitor()
    catalog = ModelCatalog(daemon.project_root, MODEL_CONFIGS)
    tools = ToolManager()
    eval_manager = EvalManager(daemon, server_port=args.port, server_host=args.host)
    vla_studio = VlaStudioManager(
        daemon,
        eval_manager._vla_store,
        is_other_busy=lambda: bool(eval_manager.get_presets().get("active_run_id")),
    )
    embodied_sim = EmbodiedSimManager(daemon)
    print(f"[omni-server] Loading model from {args.config} ...", flush=True)
    daemon.start()
    print(f"[omni-server] Model ready: {daemon.model_info}", flush=True)

    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            daemon,
            web_root,
            session_store,
            monitor,
            catalog,
            tools,
            eval_manager,
            vla_studio,
            embodied_sim,
            default_speculative=not args.disable_speculative,
            default_prefix_cache=not args.disable_prefix_cache,
            ephemeral_images=args.ephemeral_images,
        ),
    )
    print(f"[omni-server] Web Chat UI:  http://{args.host}:{args.port}/", flush=True)
    print(f"[omni-server] OpenAI API:   http://{args.host}:{args.port}/v1/chat/completions", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[omni-server] Shutting down...", flush=True)
    finally:
        server.server_close()
        daemon.cleanup()


if __name__ == "__main__":
    main()
