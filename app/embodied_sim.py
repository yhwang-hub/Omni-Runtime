#!/usr/bin/env python3
"""Official LIBERO Embodied VLA Closed-Loop Simulation Manager for Omni-Runtime Web Workbench.

Orchestrates isolated official LIBERO (robosuite + MuJoCo EGL) subprocesses (`sim_worker.py`
in ~/.cache/omni-runtime/sim-venv) coupled in real-time closed-loop with the resident C++
`omni_chat_daemon` (`predict_action` -> Pi0.5 CUDA Graph), rendering dual-camera + 3D EEF
trajectory + gripper telemetry HUD previews and streaming H.264 MP4 recordings.
"""

from __future__ import annotations

from collections import deque
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import Any, Deque, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw


DEFAULT_SIM_STORE = Path.home() / ".cache" / "omni-runtime" / "app_data" / "embodied_sim"
DEFAULT_SIM_VENV_PYTHON = (
    Path(os.environ.get("OMNI_SIM_VENV", str(Path.home() / ".cache" / "omni-runtime" / "sim-venv")))
    / "bin"
    / "python"
)

_PYAV_ENCODER_SCRIPT = r"""
import sys, av, numpy as np
out_path, w, h, fps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
frame_bytes = w * h * 3
container = av.open(out_path, mode="w", options={"movflags": "faststart"})
stream = container.add_stream("libx264", rate=fps)
stream.width = w
stream.height = h
stream.pix_fmt = "yuv420p"
stream.options = {"preset": "veryfast", "crf": "21"}
stdin = sys.stdin.buffer
while True:
    buf = stdin.read(frame_bytes)
    if len(buf) < frame_bytes:
        break
    arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3))
    vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
    for pkt in stream.encode(vf):
        container.mux(pkt)
for pkt in stream.encode():
    container.mux(pkt)
container.close()
""".strip()

SUITE_MAX_STEPS: Dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


class _SimCancelled(Exception):
    pass


class _StreamingMp4Writer:
    def __init__(self, out_path: Path, width: int, height: int, fps: int) -> None:
        self._proc: Optional[subprocess.Popen[bytes]] = None
        py = DEFAULT_SIM_VENV_PYTHON if DEFAULT_SIM_VENV_PYTHON.is_file() else Path(sys.executable)
        try:
            self._proc = subprocess.Popen(
                [str(py), "-c", _PYAV_ENCODER_SCRIPT, str(out_path), str(width), str(height), str(fps)],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            self._proc = None

    def write(self, img: Image.Image) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        try:
            self._proc.stdin.write(img.convert("RGB").tobytes())
        except Exception:
            pass

    def close(self) -> bool:
        if self._proc is None:
            return False
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.wait(timeout=15)
            return self._proc.returncode == 0
        except Exception:
            return False


class _SimWorkerClient:
    """Line-JSON IPC wrapper over an isolated official LIBERO sim_worker.py process."""

    def __init__(self, worker_script: Path, frame_dir: Path) -> None:
        py = DEFAULT_SIM_VENV_PYTHON if DEFAULT_SIM_VENV_PYTHON.is_file() else Path(sys.executable)
        env = dict(os.environ)
        env["MUJOCO_GL"] = "egl"
        env["MUJOCO_EGL_DEVICE_ID"] = "0"
        env["PYOPENGL_PLATFORM"] = "egl"
        self._proc = subprocess.Popen(
            [str(py), str(worker_script), str(frame_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.ready_info = self._read_json()

    def _read_json(self) -> Dict[str, Any]:
        assert self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"LIBERO sim_worker exited unexpectedly: {err.strip()[-400:]}")
            s = line.strip()
            if not s.startswith("{"):
                continue
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                continue

    def send(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        data = self._read_json()
        if not data.get("ok", False):
            raise RuntimeError(str(data.get("error", "sim_worker command failed")))
        return data

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.write(json.dumps({"type": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=3)
        except Exception:
            self._proc.kill()


def _compose_dashboard_frame(
    agent_path: Path,
    wrist_path: Path,
    prompt: str,
    step: int,
    max_steps: int,
    eef_trail: List[List[float]],
    predicted_chunk: List[List[float]],
    obs: Dict[str, Any],
    infer_ms: float,
    success: bool,
) -> Image.Image:
    """Renders a 768x384 official LIBERO dual-camera + 3D EEF trajectory + telemetry HUD."""
    canvas = Image.new("RGB", (768, 384), (13, 18, 28))
    draw = ImageDraw.Draw(canvas)

    try:
        img_a = Image.open(agent_path).convert("RGB").resize((256, 256))
        img_w = Image.open(wrist_path).convert("RGB").resize((256, 256))
    except Exception:
        img_a = Image.new("RGB", (256, 256), (30, 36, 48))
        img_w = Image.new("RGB", (256, 256), (30, 36, 48))

    canvas.paste(img_a, (12, 46))
    canvas.paste(img_w, (276, 46))

    # Top header bar.
    status_color = (34, 214, 132) if success else (66, 158, 250)
    status_txt = f"SUCCESS @{step}" if success else f"STEP {step}/{max_steps}"
    draw.rectangle([0, 0, 768, 36], fill=(18, 25, 38))
    draw.text((12, 11), f"LIBERO | {prompt[:66]}", fill=(232, 240, 252))
    draw.rectangle([636, 6, 756, 30], fill=status_color)
    draw.text((646, 11), status_txt, fill=(10, 14, 22))

    draw.text((14, 308), "Camera 1: Third-Person (agentview)", fill=(166, 184, 210))
    draw.text((278, 308), "Camera 2: Wrist (eye_in_hand)", fill=(166, 184, 210))

    # Right panel: auto-scaled XY EEF actual trail + Pi0.5 predicted chunk trajectory.
    px0, py0, pw, ph = 544, 46, 212, 212
    draw.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(18, 24, 36), outline=(72, 92, 122))
    draw.text((px0 + 8, py0 + 6), "XY EEF Trail & Pi0.5 Plan", fill=(185, 205, 230))

    plan_xyz: List[Tuple[float, float]] = []
    if eef_trail and predicted_chunk:
        cx, cy = eef_trail[-1][0], eef_trail[-1][1]
        plan_xyz.append((cx, cy))
        for row in predicted_chunk[:25]:
            cx += float(row[0]) * 0.05
            cy += float(row[1]) * 0.05
            plan_xyz.append((cx, cy))

    xs = [p[0] for p in eef_trail[-160:]] + [p[0] for p in plan_xyz]
    ys = [p[1] for p in eef_trail[-160:]] + [p[1] for p in plan_xyz]
    if xs and ys:
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        mid_x = 0.5 * (min_x + max_x)
        mid_y = 0.5 * (min_y + max_y)
        half = max(0.18, 0.65 * max(max_x - min_x, max_y - min_y))
    else:
        mid_x, mid_y, half = -0.05, 0.0, 0.25

    def map_xy(x: float, y: float) -> Tuple[int, int]:
        nx = (x - (mid_x - half)) / (2.0 * half)
        ny = (y - (mid_y - half)) / (2.0 * half)
        u = px0 + int(max(10, min(pw - 10, 10 + nx * (pw - 20))))
        v = py0 + ph - int(max(10, min(ph - 26, 10 + ny * (ph - 36))))
        return u, v

    if len(eef_trail) >= 2:
        pts = [map_xy(p[0], p[1]) for p in eef_trail[-160:]]
        draw.line(pts, fill=(75, 175, 255), width=2)

    if len(plan_xyz) >= 2:
        ppts = [map_xy(x, y) for x, y in plan_xyz]
        draw.line(ppts, fill=(40, 235, 160), width=2)
        for idx in range(0, len(ppts), 5):
            pu, pv = ppts[idx]
            draw.ellipse([pu - 3, pv - 3, pu + 3, pv + 3], fill=(40, 255, 180))

    if eef_trail:
        eu, ev = map_xy(eef_trail[-1][0], eef_trail[-1][1])
        draw.ellipse([eu - 5, ev - 5, eu + 5, ev + 5], fill=(255, 240, 60), outline=(20, 20, 20))

    # Gripper open/closed indicator bar under XY plot.
    gw = float(obs.get("gripper_width_m", 0.0))
    grip_frac = max(0.0, min(1.0, gw / 0.08))
    gx0, gy0, gw_px = 544, 268, 212
    draw.rectangle([gx0, gy0, gx0 + gw_px, gy0 + 34], fill=(18, 24, 36), outline=(58, 76, 104))
    grip_label = "GRASP/CLOSED" if gw < 0.055 else "OPEN"
    draw.text((gx0 + 8, gy0 + 4), f"Gripper: {grip_label} ({gw*100:.1f} cm)", fill=(205, 220, 240))
    draw.rectangle([gx0 + 8, gy0 + 21, gx0 + gw_px - 8, gy0 + 29], fill=(32, 42, 58))
    bar_w = int((gw_px - 16) * grip_frac)
    bar_col = (245, 130, 55) if gw < 0.055 else (56, 216, 148)
    draw.rectangle([gx0 + 8, gy0 + 21, gx0 + 8 + bar_w, gy0 + 29], fill=bar_col)

    # Bottom telemetry bar.
    draw.rectangle([12, 330, 756, 374], fill=(18, 25, 38), outline=(52, 68, 92))
    eef = obs.get("eef_xyz") or [0.0, 0.0, 0.0]
    draw.text(
        (22, 345),
        f"Chunk Infer: {infer_ms:.1f} ms | EEF: ({eef[0]:+.2f}, {eef[1]:+.2f}, {eef[2]:+.2f}) m | Blue=Actual Trail  Green=Pi0.5 Plan  Yellow=EEF",
        fill=(210, 224, 242),
    )
    return canvas


class EmbodiedSimManager:
    """Async job orchestrator for official LIBERO + Pi0.5 closed-loop simulation."""

    def __init__(self, daemon: Any, store_dir: Optional[Path] = None) -> None:
        self._daemon = daemon
        self._store_dir = store_dir or DEFAULT_SIM_STORE
        self._media_dir = self._store_dir / "media"
        self._jobs_dir = self._store_dir / "jobs"
        self._media_dir.mkdir(parents=True, exist_ok=True)
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        self._worker_script = Path(__file__).resolve().parent / "sim_worker.py"
        self._lock = threading.Lock()
        self._active_job: Optional[Dict[str, Any]] = None
        self._cancel_event = threading.Event()
        self._history: List[Dict[str, Any]] = self._load_history()
        self._catalog_cache: Optional[Dict[str, Any]] = None

    def _load_history(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for f in sorted(self._jobs_dir.glob("*.json"), reverse=True)[:40]:
            try:
                items.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                continue
        items.sort(key=lambda x: float(x.get("created_at", 0.0)), reverse=True)
        return items

    def _save_job(self, job: Dict[str, Any]) -> None:
        jid = str(job["id"])
        (self._jobs_dir / f"{jid}.json").write_text(
            json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _load_libero_catalog(self) -> Dict[str, Any]:
        if self._catalog_cache is not None:
            return self._catalog_cache
        if not DEFAULT_SIM_VENV_PYTHON.is_file():
            return {"backend": "missing", "mujoco_version": "", "suites": [], "tasks": []}
        try:
            env = dict(os.environ)
            env["MUJOCO_GL"] = "egl"
            env["PYOPENGL_PLATFORM"] = "egl"
            proc = subprocess.run(
                [str(DEFAULT_SIM_VENV_PYTHON), str(self._worker_script), "--catalog"],
                capture_output=True,
                text=True,
                timeout=25,
                env=env,
            )
            if proc.returncode == 0:
                lines = [l.strip() for l in proc.stdout.splitlines() if l.strip().startswith("{")]
                if lines:
                    self._catalog_cache = json.loads(lines[-1])
                    return self._catalog_cache
        except Exception:
            pass
        return {"backend": "unavailable", "mujoco_version": "", "suites": [], "tasks": []}

    def get_catalog(self) -> Dict[str, Any]:
        cat = self._load_libero_catalog()
        tasks = cat.get("tasks") or []
        return {
            "sim_env_ready": DEFAULT_SIM_VENV_PYTHON.is_file() and len(tasks) > 0,
            "sim_backend": cat.get("backend", "unavailable"),
            "mujoco_version": cat.get("mujoco_version", ""),
            "sim_python": str(DEFAULT_SIM_VENV_PYTHON),
            "active_model": self._daemon.model_alias,
            "is_pi05_active": self._daemon.model_alias.strip().lower().startswith("pi05"),
            "suites": cat.get("suites") or [],
            "tasks": tasks,
        }

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = list(self._history)
            if self._active_job is not None:
                active_id = self._active_job["id"]
                jobs = [self._active_job] + [j for j in jobs if j.get("id") != active_id]
            return jobs[:30]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._active_job is not None and self._active_job["id"] == job_id:
                return dict(self._active_job)
            for j in self._history:
                if j.get("id") == job_id:
                    return dict(j)
        return None

    def resolve_media(self, filename: str) -> Optional[Path]:
        clean = Path(filename).name
        if not clean or "/" in clean or "\\" in clean:
            return None
        cand = (self._media_dir / clean).resolve()
        if cand.parent != self._media_dir.resolve() or not cand.is_file():
            return None
        return cand

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            if self._active_job is not None and self._active_job["id"] == job_id:
                self._cancel_event.set()
                return True
        return False

    def start_job(self, params: Dict[str, Any]) -> Dict[str, Any]:
        cat = self._load_libero_catalog()
        all_tasks: List[Dict[str, Any]] = list(cat.get("tasks") or [])
        if not all_tasks:
            raise RuntimeError("官方 LIBERO 仿真环境未就绪，请检查 ~/.cache/omni-runtime/sim-venv")

        with self._lock:
            if self._active_job is not None and self._active_job.get("status") == "running":
                raise RuntimeError("已有具身仿真任务正在运行，请等待完成或先取消。")
            if not self._daemon.model_alias.strip().lower().startswith("pi05"):
                raise RuntimeError("当前活跃模型不是 Pi0.5 模型，请先热切换至 pi05-libero。")

            mode = str(params.get("mode", "single_rollout"))
            suite_filter = str(params.get("suite", "libero_spatial"))
            if params.get("task_ids"):
                task_ids = [str(x) for x in params["task_ids"]]
            elif mode == "suite_eval":
                task_ids = [t["id"] for t in all_tasks if t["suite"] == suite_filter]
                if not task_ids:
                    task_ids = [all_tasks[0]["id"]]
            elif mode == "batch_eval":
                per_suite = max(1, min(10, int(params.get("tasks_per_suite", 3))))
                task_ids = []
                for s in (cat.get("suites") or []):
                    task_ids.extend([t["id"] for t in all_tasks if t["suite"] == s][:per_suite])
            else:
                task_ids = [str(params.get("task_id", all_tasks[0]["id"]))]

            max_steps_override = int(params.get("max_steps", 0))
            replan_steps = max(1, min(50, int(params.get("replan_steps", 5))))
            diffusion_steps = max(1, min(50, int(params.get("diffusion_steps", 10))))
            init_state_idx = max(0, min(49, int(params.get("init_state_idx", 0))))
            seed = int(params.get("seed", 42))
            prompt_override = str(params.get("prompt_override", "")).strip()

            job_id = f"libero_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            job: Dict[str, Any] = {
                "id": job_id,
                "mode": mode,
                "suite": suite_filter,
                "model": self._daemon.model_alias,
                "task_ids": task_ids,
                "max_steps": max_steps_override,
                "replan_steps": replan_steps,
                "diffusion_steps": diffusion_steps,
                "init_state_idx": init_state_idx,
                "seed": seed,
                "prompt_override": prompt_override,
                "status": "running",
                "stage": "initializing",
                "message": "正在启动官方 LIBERO (robosuite + MuJoCo EGL) 环境...",
                "progress_pct": 0.0,
                "created_at": time.time(),
                "finished_at": None,
                "elapsed_s": 0.0,
                "preview_url": "",
                "video_url": "",
                "logs": [],
                "episodes": [],
                "summary": {},
            }
            self._active_job = job
            self._cancel_event.clear()

        thread = threading.Thread(target=self._run_job, args=(job_id, all_tasks), daemon=True)
        thread.start()
        return dict(job)

    def _log(self, msg: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        with self._lock:
            if self._active_job is not None:
                self._active_job["logs"].append(f"[{ts}] {msg}")
                if len(self._active_job["logs"]) > 250:
                    self._active_job["logs"] = self._active_job["logs"][-250:]

    def _update(self, **kwargs: Any) -> None:
        with self._lock:
            if self._active_job is not None:
                self._active_job.update(kwargs)

    def _run_job(self, job_id: str, all_tasks: List[Dict[str, Any]]) -> None:
        t0 = time.time()
        shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
        frame_dir = shm_base / f"omni_{job_id}"
        frame_dir.mkdir(parents=True, exist_ok=True)
        worker: Optional[_SimWorkerClient] = None
        mp4_writer: Optional[_StreamingMp4Writer] = None

        task_map = {t["id"]: t for t in all_tasks}

        try:
            job_snap = self.get_job(job_id)
            assert job_snap is not None
            task_ids: List[str] = list(job_snap["task_ids"])
            max_steps_override: int = int(job_snap["max_steps"])
            replan_steps: int = int(job_snap["replan_steps"])
            diffusion_steps: int = int(job_snap["diffusion_steps"])
            init_state_idx: int = int(job_snap["init_state_idx"])
            seed: int = int(job_snap["seed"])
            prompt_override: str = str(job_snap["prompt_override"])

            worker = _SimWorkerClient(self._worker_script, frame_dir)
            sim_backend = str(worker.ready_info.get("backend", "official_libero"))
            self._log(
                f"官方 LIBERO 仿真进程已就绪 (backend={sim_backend}, "
                f"mujoco={worker.ready_info.get('mujoco_version')}, "
                f"tasks={worker.ready_info.get('task_count')})"
            )

            video_name = f"{job_id}.mp4"
            preview_name = f"{job_id}_live.jpg"
            mp4_writer = _StreamingMp4Writer(self._media_dir / video_name, 768, 384, 20)

            episodes: List[Dict[str, Any]] = []
            episode_budgets = [
                max_steps_override
                if max_steps_override > 0
                else int(task_map.get(tid, {}).get("recommended_max_steps", 220))
                for tid in task_ids
            ]
            total_steps_budget = max(1, sum(episode_budgets))
            done_steps = 0

            for ep_idx, tid in enumerate(task_ids):
                if self._cancel_event.is_set():
                    raise _SimCancelled()
                task_meta = task_map.get(tid) or all_tasks[0]
                ep_max_steps = episode_budgets[ep_idx]
                prompt = prompt_override or str(task_meta["prompt"])
                self._log(
                    f"Episode {ep_idx + 1}/{len(task_ids)} [{tid} | trial={init_state_idx} | max={ep_max_steps}]: {prompt}"
                )
                self._update(
                    stage=f"episode_{ep_idx + 1}/{len(task_ids)}",
                    message=f"正在加载官方 LIBERO 场景 {tid} ...",
                )

                obs = worker.send(
                    {
                        "type": "reset",
                        "task_id": tid,
                        "seed": seed + ep_idx,
                        "init_state_idx": init_state_idx,
                    }
                )
                eef_trail: List[List[float]] = [list(obs["eef_xyz"])]
                action_queue: Deque[List[float]] = deque()
                last_chunk: List[List[float]] = []
                infer_times: List[float] = []
                vision_times: List[float] = []
                prefill_times: List[float] = []
                expert_times: List[float] = []
                is_success = False
                steps_taken = 0
                last_infer_ms = 0.0

                for step in range(ep_max_steps):
                    if self._cancel_event.is_set():
                        raise _SimCancelled()
                    if not action_queue:
                        res = self._daemon.predict_action(
                            prompt=prompt,
                            cameras=[
                                {"name": "observation.images.image", "path": obs["agentview_path"], "is_active": True},
                                {"name": "observation.images.image2", "path": obs["wrist_path"], "is_active": True},
                            ],
                            state=obs["state"],
                            num_inference_steps=diffusion_steps,
                            seed=seed + ep_idx * 1000 + step,
                        )
                        chunk = res.get("actions") or []
                        if not chunk:
                            raise RuntimeError("Pi0.5 daemon returned empty action chunk")
                        last_chunk = chunk
                        last_infer_ms = float(res.get("total_time_ms", 0.0))
                        infer_times.append(last_infer_ms)
                        vision_times.append(float(res.get("vision_time_ms", 0.0)))
                        prefill_times.append(float(res.get("prefill_time_ms", 0.0)))
                        expert_times.append(float(res.get("expert_time_ms", 0.0)))
                        for row in chunk[:replan_steps]:
                            action_queue.append(row)

                    act = action_queue.popleft()
                    obs = worker.send({"type": "step", "action": act})
                    eef_trail.append(list(obs["eef_xyz"]))
                    steps_taken = step + 1
                    done_steps += 1
                    is_success = bool(obs.get("is_success", False))

                    frame = _compose_dashboard_frame(
                        Path(obs["agentview_path"]),
                        Path(obs["wrist_path"]),
                        prompt,
                        steps_taken,
                        ep_max_steps,
                        eef_trail,
                        last_chunk,
                        obs,
                        last_infer_ms,
                        is_success,
                    )
                    mp4_writer.write(frame)

                    if step % 3 == 0 or is_success or step == ep_max_steps - 1:
                        frame.save(self._media_dir / preview_name, format="JPEG", quality=84)
                        pct = min(99.0, 100.0 * done_steps / total_steps_budget)
                        self._update(
                            progress_pct=round(pct, 1),
                            preview_url=f"/v1/embodied/media/{preview_name}?t={int(time.time() * 1000)}",
                            elapsed_s=round(time.time() - t0, 2),
                            message=f"[{ep_idx + 1}/{len(task_ids)}] {tid} Step {steps_taken}/{ep_max_steps} | Chunk {last_infer_ms:.1f}ms | {'SUCCESS!' if is_success else 'Running'}",
                        )

                    if is_success:
                        for _ in range(14):
                            mp4_writer.write(frame)
                        self._log(f"  -> SUCCESS! 在第 {steps_taken} 步成功完成官方 LIBERO 任务！")
                        done_steps += ep_max_steps - steps_taken
                        break

                ep_summary = {
                    "task_id": tid,
                    "suite": task_meta["suite"],
                    "name": task_meta["name"],
                    "prompt": prompt,
                    "init_state_idx": init_state_idx,
                    "steps": steps_taken,
                    "max_steps": ep_max_steps,
                    "is_success": is_success,
                    "chunks_inferred": len(infer_times),
                    "avg_infer_ms": round(sum(infer_times) / max(1, len(infer_times)), 2),
                    "avg_vision_ms": round(sum(vision_times) / max(1, len(vision_times)), 2),
                    "avg_prefill_ms": round(sum(prefill_times) / max(1, len(prefill_times)), 2),
                    "avg_expert_ms": round(sum(expert_times) / max(1, len(expert_times)), 2),
                }
                episodes.append(ep_summary)
                self._log(
                    f"  完成 {tid}: steps={steps_taken}/{ep_max_steps}, success={is_success}, "
                    f"avg_chunk={ep_summary['avg_infer_ms']}ms"
                )

            mp4_ok = mp4_writer.close()
            mp4_writer = None
            success_count = sum(1 for e in episodes if e["is_success"])
            avg_chunk = sum(e["avg_infer_ms"] for e in episodes) / max(1, len(episodes))
            avg_vis = sum(e["avg_vision_ms"] for e in episodes) / max(1, len(episodes))
            avg_pre = sum(e["avg_prefill_ms"] for e in episodes) / max(1, len(episodes))
            avg_exp = sum(e["avg_expert_ms"] for e in episodes) / max(1, len(episodes))
            control_hz = round(replan_steps * 1000.0 / max(1.0, avg_chunk), 1)
            per_suite: Dict[str, Dict[str, Any]] = {}
            for e in episodes:
                s = e["suite"]
                rec = per_suite.setdefault(s, {"total": 0, "success": 0})
                rec["total"] += 1
                rec["success"] += int(e["is_success"])
            for s, rec in per_suite.items():
                rec["rate"] = round(rec["success"] / max(1, rec["total"]), 4)

            summary = {
                "sim_backend": sim_backend,
                "episode_count": len(episodes),
                "success_count": success_count,
                "success_rate": round(success_count / max(1, len(episodes)), 4),
                "per_suite": per_suite,
                "avg_chunk_ms": round(avg_chunk, 2),
                "avg_vision_ms": round(avg_vis, 2),
                "avg_prefill_ms": round(avg_pre, 2),
                "avg_expert_ms": round(avg_exp, 2),
                "effective_control_hz": control_hz,
            }
            self._update(
                status="completed",
                stage="done",
                message=f"官方 LIBERO 闭环仿真完成：成功 {success_count}/{len(episodes)} ({100.0 * summary['success_rate']:.1f}%)",
                progress_pct=100.0,
                finished_at=time.time(),
                elapsed_s=round(time.time() - t0, 2),
                video_url=f"/v1/embodied/media/{video_name}" if mp4_ok else "",
                episodes=episodes,
                summary=summary,
            )
            self._log(
                f"全部仿真完成：Success {success_count}/{len(episodes)} ({100.0 * summary['success_rate']:.1f}%), "
                f"AvgChunk={avg_chunk:.1f}ms, Control={control_hz}Hz"
            )
        except _SimCancelled:
            self._log("用户已取消具身仿真任务。")
            self._update(
                status="cancelled",
                stage="cancelled",
                message="已取消",
                finished_at=time.time(),
                elapsed_s=round(time.time() - t0, 2),
            )
        except Exception as exc:
            self._log(f"[ERROR] {exc}")
            self._update(
                status="failed",
                stage="error",
                message=str(exc),
                finished_at=time.time(),
                elapsed_s=round(time.time() - t0, 2),
            )
        finally:
            if mp4_writer is not None:
                mp4_writer.close()
            if worker is not None:
                worker.close()
            shutil.rmtree(frame_dir, ignore_errors=True)
            with self._lock:
                if self._active_job is not None:
                    finished = dict(self._active_job)
                    self._save_job(finished)
                    self._history = [finished] + [
                        j for j in self._history if j.get("id") != finished["id"]
                    ]
                    self._history = self._history[:40]
                    self._active_job = None
