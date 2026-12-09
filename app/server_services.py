#!/usr/bin/env python3
"""Modular backend services for Omni-Runtime Web Workbench:
- SessionStore: persistent server-side sessions + uploaded image storage
- HardwareMonitor: real-time GPU/memory telemetry + inference request history
- ModelCatalog: .conf metadata + local GGUF scanner + memory fit estimation
- ToolManager: persisted user rules, built-in tools (web search / calc / time), and MCP configs
"""

from collections import deque
import base64
import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Deque, Dict, List, Optional, Tuple


def parse_conf_file(conf_path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not conf_path.is_file():
        return values
    for raw in conf_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        values[key.strip()] = val.strip()
    return values


def normalize_image_bytes(raw: bytes, header: str = "") -> Tuple[bytes, str]:
    """Transcodes WebP/GIF/BMP or non-RGB images to standard RGB JPEG/PNG for C++ stb_image."""
    low = header.lower()
    is_native = (
        (raw[:2] == b"\xff\xd8" and "webp" not in low)
        or (raw[:8] == b"\x89PNG\r\n\x1a\n" and "webp" not in low)
    )
    if is_native:
        return raw, ".png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                bg = Image.new("RGB", img.size, (255, 255, 255))
                rgba = img.convert("RGBA")
                bg.paste(rgba, mask=rgba.split()[3])
                rgb = bg
            else:
                rgb = img.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="PNG", compress_level=1)
            return buf.getvalue(), ".png"
    except Exception:
        ext = ".png" if "png" in low else ".jpg"
        return raw, ext


class SessionStore:
    """Persists chat sessions and uploaded images under ~/.cache/omni-runtime/app_data."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        root = base_dir or (Path.home() / ".cache" / "omni-runtime" / "app_data")
        self._sessions_dir = root / "sessions"
        self._uploads_dir = root / "uploads"
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        self._uploads_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def uploads_dir(self) -> Path:
        return self._uploads_dir

    def save_data_url(self, data_url: str) -> Tuple[str, Path]:
        """Stores a data:image/...;base64,... URL on disk and returns (/v1/uploads/<name>, path)."""
        header, _, b64_data = data_url.partition(",")
        raw, ext = normalize_image_bytes(base64.b64decode(b64_data), header)
        digest = hashlib.sha256(raw).hexdigest()[:24]
        filename = f"{digest}{ext}"
        path = self._uploads_dir / filename
        if not path.exists():
            path.write_bytes(raw)
        return f"/v1/uploads/{filename}", path

    def resolve_upload_path(self, url_path: str) -> Optional[Path]:
        if not url_path.startswith("/v1/uploads/"):
            return None
        name = Path(url_path[len("/v1/uploads/") :]).name
        if not name or "/" in name or "\\" in name:
            return None
        candidate = (self._uploads_dir / name).resolve()
        if candidate.parent != self._uploads_dir.resolve() or not candidate.is_file():
            return None
        return candidate

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            items: List[Dict[str, Any]] = []
            for f in self._sessions_dir.glob("*.json"):
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and data.get("id"):
                        items.append(data)
                except Exception:
                    continue
            items.sort(key=lambda s: float(s.get("updated_at", 0.0)), reverse=True)
            return items[:50]

    def save_session(self, session: Dict[str, Any]) -> Dict[str, Any]:
        sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(session.get("id", "")))
        if not sid:
            raise ValueError("Invalid session id")
        # Persist any inline data:image URLs to disk so session JSON stays fast and images survive reload.
        cleaned_messages: List[Dict[str, Any]] = []
        for msg in session.get("messages", []):
            if not isinstance(msg, dict):
                continue
            item = dict(msg)
            img = item.get("imageDataUrl")
            if isinstance(img, str) and img.startswith("data:image/"):
                url_path, _ = self.save_data_url(img)
                item["imageDataUrl"] = url_path
            imgs = item.get("images")
            if isinstance(imgs, list):
                new_imgs = []
                for entry in imgs:
                    if isinstance(entry, str) and entry.startswith("data:image/"):
                        u, _ = self.save_data_url(entry)
                        new_imgs.append(u)
                    elif isinstance(entry, str):
                        new_imgs.append(entry)
                item["images"] = new_imgs
            cleaned_messages.append(item)
        payload = {
            "id": sid,
            "title": str(session.get("title", "新对话"))[:80],
            "updated_at": float(session.get("updated_at") or time.time()),
            "messages": cleaned_messages,
        }
        with self._lock:
            (self._sessions_dir / f"{sid}.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
        return payload

    def delete_session(self, session_id: str) -> bool:
        sid = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)
        if not sid:
            return False
        with self._lock:
            target = self._sessions_dir / f"{sid}.json"
            if target.is_file():
                target.unlink()
                return True
        return False


class HardwareMonitor:
    """Samples GPU/RAM telemetry with a 1.5s cache and records recent inference request metrics."""

    def __init__(self) -> None:
        self._start_time = time.time()
        self._lock = threading.Lock()
        self._requests: Deque[Dict[str, Any]] = deque(maxlen=40)
        self._totals = {
            "request_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        self._hw_cache_ts = 0.0
        self._hw_cache: Dict[str, Any] = {}

    @property
    def uptime_sec(self) -> float:
        return time.time() - self._start_time

    def record_request(self, model: str, stats: Dict[str, Any]) -> None:
        prefill_toks = int(stats.get("prefill_tokens", 0))
        cached_toks = int(stats.get("cached_prefix_tokens", 0))
        decode_toks = int(stats.get("decode_tokens", 0)) + 1
        entry = {
            "ts": round(time.time(), 2),
            "model": model,
            "prefill_tokens": prefill_toks,
            "cached_prefix_tokens": cached_toks,
            "decode_tokens": decode_toks,
            "vision_time_ms": float(stats.get("vision_time_ms", 0.0)),
            "prefill_time_ms": float(stats.get("prefill_time_ms", 0.0)),
            "decode_time_ms": float(stats.get("decode_time_ms", 0.0)),
            "ttft_ms": round(
                float(stats.get("vision_time_ms", 0.0)) + float(stats.get("prefill_time_ms", 0.0)),
                1,
            ),
            "prefill_tps": float(stats.get("prefill_tps", 0.0)),
            "decode_tps": float(stats.get("decode_tps", 0.0)),
            "avg_tok_per_step": float(stats.get("avg_tok_per_step", 1.0)),
            "spec_accept_rate": float(stats.get("spec_accept_rate", 0.0)),
            "gpu_memory_bytes": int(stats.get("gpu_memory_bytes", 0)),
        }
        with self._lock:
            self._requests.append(entry)
            self._totals["request_count"] += 1
            self._totals["prompt_tokens"] += prefill_toks + cached_toks
            self._totals["completion_tokens"] += decode_toks

    def _probe_hardware(self) -> Dict[str, Any]:
        now = time.time()
        if now - self._hw_cache_ts < 1.5 and self._hw_cache:
            return self._hw_cache

        ram_total_mib = 0.0
        ram_used_mib = 0.0
        try:
            meminfo: Dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    meminfo[parts[0].strip()] = int(parts[1].strip().split()[0])
            total_kb = meminfo.get("MemTotal", 0)
            avail_kb = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
            ram_total_mib = round(total_kb / 1024.0, 1)
            ram_used_mib = round(max(0, total_kb - avail_kb) / 1024.0, 1)
        except Exception:
            pass

        gpu = {
            "name": "Unknown GPU",
            "util_pct": None,
            "vram_used_mib": None,
            "vram_total_mib": None,
            "temp_c": None,
            "power_w": None,
            "is_unified_memory": False,
        }
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                text=True,
            ).strip()
            if out:
                cols = [c.strip() for c in out.splitlines()[0].split(",")]
                if len(cols) >= 6:
                    gpu["name"] = cols[0]

                    def _flt(s: str) -> Optional[float]:
                        try:
                            return round(float(s), 1)
                        except ValueError:
                            return None

                    gpu["util_pct"] = _flt(cols[1])
                    gpu["vram_used_mib"] = _flt(cols[2])
                    gpu["vram_total_mib"] = _flt(cols[3])
                    gpu["temp_c"] = _flt(cols[4])
                    gpu["power_w"] = _flt(cols[5])
                    if gpu["vram_total_mib"] is None and ram_total_mib > 0:
                        gpu["is_unified_memory"] = True
                        gpu["vram_used_mib"] = ram_used_mib
                        gpu["vram_total_mib"] = ram_total_mib
        except Exception:
            pass

        result = {
            "gpu": gpu,
            "ram_used_mib": ram_used_mib,
            "ram_total_mib": ram_total_mib,
        }
        self._hw_cache = result
        self._hw_cache_ts = now
        return result

    def snapshot(self, active_model: str, model_info: Dict[str, Any]) -> Dict[str, Any]:
        hw = self._probe_hardware()
        with self._lock:
            reqs = list(self._requests)
            totals = dict(self._totals)
        decode_vals = [r["decode_tps"] for r in reqs if r["decode_tps"] > 0]
        prefill_vals = [r["prefill_tps"] for r in reqs if r["prefill_tps"] > 0]
        return {
            "uptime_sec": round(self.uptime_sec, 1),
            "active_model": active_model,
            "architecture": model_info.get("model", ""),
            "backend": model_info.get("backend", ""),
            "hardware": hw,
            "totals": {
                **totals,
                "avg_decode_tps": round(sum(decode_vals) / len(decode_vals), 2)
                if decode_vals
                else 0.0,
                "avg_prefill_tps": round(sum(prefill_vals) / len(prefill_vals), 2)
                if prefill_vals
                else 0.0,
            },
            "recent_requests": reqs,
        }


class ModelCatalog:
    """Inspects configured models (.conf) and local model/ GGUF files with memory fit ratings."""

    def __init__(self, project_root: Path, model_configs: Dict[str, str]) -> None:
        self._root = project_root
        self._model_configs = model_configs

    @staticmethod
    def _file_size_gib(path: Path) -> float:
        try:
            return round(path.stat().st_size / (1024.0**3), 2) if path.is_file() else 0.0
        except OSError:
            return 0.0

    def list_catalog(self, active_model: str, ram_total_mib: float) -> Dict[str, Any]:
        total_gib = ram_total_mib / 1024.0 if ram_total_mib > 0 else 128.0
        configured: List[Dict[str, Any]] = []
        tracked_files = set()
        for alias, rel_conf in self._model_configs.items():
            conf_path = self._root / rel_conf
            if not conf_path.is_file():
                continue
            kv = parse_conf_file(conf_path)
            model_rel = kv.get("model_path", "")
            mmproj_rel = kv.get("mmproj_path", "")
            draft_rel = kv.get("draft_model_path", "")
            model_file = self._root / model_rel if model_rel else Path()
            mmproj_file = self._root / mmproj_rel if mmproj_rel else Path()
            draft_file = self._root / draft_rel if draft_rel else Path()
            for p in (model_file, mmproj_file, draft_file):
                if p.is_file():
                    tracked_files.add(p.resolve())
            model_gib = self._file_size_gib(model_file)
            mmproj_gib = self._file_size_gib(mmproj_file)
            draft_gib = self._file_size_gib(draft_file)
            est_mem_gib = round((model_gib + mmproj_gib + draft_gib) * 1.12, 2)
            fit = "excellent" if est_mem_gib <= total_gib * 0.65 else (
                "tight" if est_mem_gib <= total_gib * 0.90 else "oversize"
            )
            configured.append(
                {
                    "id": alias,
                    "active": alias == active_model,
                    "conf_path": rel_conf,
                    "model_path": model_rel,
                    "mmproj_path": mmproj_rel,
                    "draft_model_path": draft_rel,
                    "compute_dtype": kv.get("compute_dtype", "auto"),
                    "max_context_tokens": int(kv.get("max_context_tokens", "8192")),
                    "draft_block_size": int(kv.get("draft_block_size", "0")),
                    "supports_images": bool(mmproj_rel),
                    "has_draft": bool(draft_rel),
                    "model_size_gib": model_gib,
                    "mmproj_size_gib": mmproj_gib,
                    "draft_size_gib": draft_gib,
                    "estimated_memory_gib": est_mem_gib,
                    "memory_fit": fit,
                    "is_ready": model_file.is_file(),
                }
            )

        extra_ggufs: List[Dict[str, Any]] = []
        model_dir = self._root / "model"
        if model_dir.is_dir():
            for gguf in sorted(model_dir.rglob("*.gguf")):
                if gguf.resolve() in tracked_files:
                    continue
                extra_ggufs.append(
                    {
                        "name": gguf.name,
                        "path": str(gguf.relative_to(self._root)),
                        "size_gib": self._file_size_gib(gguf),
                    }
                )
        return {
            "system_memory_gib": round(total_gib, 1),
            "configured_models": configured,
            "local_gguf_files": extra_ggufs,
        }


class ToolManager:
    """Persists user rules, built-in tool switches, and MCP server entries."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        root = base_dir or (Path.home() / ".cache" / "omni-runtime" / "app_data")
        root.mkdir(parents=True, exist_ok=True)
        self._config_file = root / "tools_config.json"
        self._lock = threading.Lock()
        self._state = self._load()

    def _default_state(self) -> Dict[str, Any]:
        return {
            "system_prompt": "",
            "builtin_tools": {
                "datetime": True,
                "calculator": True,
                "web_search": False,
            },
            "mcp_servers": [],
        }

    def _load(self) -> Dict[str, Any]:
        if self._config_file.is_file():
            try:
                data = json.loads(self._config_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    merged = self._default_state()
                    merged.update(data)
                    return merged
            except Exception:
                pass
        return self._default_state()

    def get_config(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))

    def update_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if "system_prompt" in patch:
                self._state["system_prompt"] = str(patch["system_prompt"])
            if isinstance(patch.get("builtin_tools"), dict):
                for k in ("datetime", "calculator", "web_search"):
                    if k in patch["builtin_tools"]:
                        self._state["builtin_tools"][k] = bool(patch["builtin_tools"][k])
            if isinstance(patch.get("mcp_servers"), list):
                cleaned: List[Dict[str, Any]] = []
                for srv in patch["mcp_servers"]:
                    if not isinstance(srv, dict):
                        continue
                    name = str(srv.get("name", "")).strip()
                    endpoint = str(srv.get("endpoint", "")).strip()
                    if name and endpoint:
                        cleaned.append(
                            {
                                "name": name[:64],
                                "transport": str(srv.get("transport", "stdio"))[:16],
                                "endpoint": endpoint[:256],
                                "enabled": bool(srv.get("enabled", True)),
                            }
                        )
                self._state["mcp_servers"] = cleaned
            self._config_file.write_text(
                json.dumps(self._state, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return json.loads(json.dumps(self._state))

    @staticmethod
    def run_web_search(query: str) -> List[Dict[str, str]]:
        q = query.strip()
        if not q:
            return []
        url = (
            "https://api.duckduckgo.com/?q="
            + urllib.parse.quote(q)
            + "&format=json&no_html=1&skip_disambig=1"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Omni-Runtime/1.0"})
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        results: List[Dict[str, str]] = []
        if data.get("AbstractText"):
            results.append(
                {
                    "title": str(data.get("Heading", q)),
                    "snippet": str(data["AbstractText"]),
                    "url": str(data.get("AbstractURL", "")),
                }
            )
        for topic in data.get("RelatedTopics", [])[:5]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append(
                    {
                        "title": str(topic.get("Text", ""))[:60],
                        "snippet": str(topic.get("Text", "")),
                        "url": str(topic.get("FirstURL", "")),
                    }
                )
        return results

    def build_tool_context(self, user_text: str) -> str:
        """Optionally builds concise tool context (current time / safe math / web search)."""
        cfg = self.get_config()
        tools = cfg.get("builtin_tools", {})
        notes: List[str] = []
        if tools.get("datetime"):
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            notes.append(f"[Tool:datetime] Current local time: {now_str}")
        if tools.get("calculator"):
            # Safe arithmetic expression detector (only digits and +-*/().)
            m = re.search(r"(?:calc|计算)\s*[:：]?\s*([0-9+\-*/().\s]{3,64})", user_text, re.I)
            if m:
                expr = m.group(1).strip()
                if re.fullmatch(r"[0-9+\-*/().\s]+", expr):
                    try:
                        val = eval(expr, {"__builtins__": {}}, {"math": math})
                        notes.append(f"[Tool:calculator] {expr} = {val}")
                    except Exception:
                        pass
        if tools.get("web_search") and len(user_text.strip()) >= 4:
            try:
                hits = self.run_web_search(user_text[:120])
                if hits:
                    summary = " | ".join(f"{h['title']}: {h['snippet'][:180]}" for h in hits[:3])
                    notes.append(f"[Tool:web_search] {summary}")
            except Exception:
                pass
        return "\n".join(notes)
