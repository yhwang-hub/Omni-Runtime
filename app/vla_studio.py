#!/usr/bin/env python3
"""Alpamayo VLA Rolling-Horizon Studio & Large-Scale NCore Batch Evaluation Manager.

Provides a dedicated, zero-redundancy backend module for the Web Workbench '🚗 智驾' view:
- FullNCoreCatalog     : paginates & caches all 1,147 ModelScope NCore real driving clip UUIDs
- RollingClipFetcher   : deduplicated HTTP Range extraction for full 18s 6-camera rolling clips (~50 MB)
- StreamingVideoEncoder: constant-RAM streaming H.264 MP4 (PyAV) with GStreamer VP8 WebM fallback
- VlaStudioManager     : async job orchestration for single_rolling, multi_showreel, and batch_eval
"""

from __future__ import annotations

import bisect
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

from PIL import Image, ImageDraw

import eval_suites
import vla_eval

DEFAULT_STUDIO_STORE = Path.home() / ".cache" / "omni-runtime" / "app_data" / "vla_studio"
DEFAULT_EVAL_VENV_PYTHON = (
    Path(os.environ.get("OMNI_EVAL_VENV", str(Path.home() / ".cache" / "omni-runtime" / "eval-venv")))
    / "bin"
    / "python"
)

_PYAV_PIPE_SCRIPT = r"""
import sys, av, numpy as np
out_path, w, h, fps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
frame_bytes = w * h * 3
container = av.open(out_path, mode="w", options={"movflags": "faststart"})
stream = container.add_stream("libx264", rate=fps)
stream.width = w
stream.height = h
stream.pix_fmt = "yuv420p"
stream.options = {"preset": "veryfast", "crf": "22"}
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


class _JobCancelled(Exception):
    pass


# ---------------------------------------------------------------------------
# Full 1,147-Clip ModelScope NCore Catalog (Paginated + Disk Cached)
# ---------------------------------------------------------------------------

class FullNCoreCatalog:
    """Indexes all clips in ModelScope nv-community/PhysicalAI-Autonomous-Vehicles-NCore."""

    def __init__(self, base_dir: Path) -> None:
        self._cache_file = base_dir / "ncore_catalog.json"
        self._rolling_dir = base_dir / "rolling"
        self._clips_dir = base_dir / "clips"
        self._rolling_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._uuids: Optional[List[str]] = None

    @property
    def rolling_dir(self) -> Path:
        return self._rolling_dir

    def get_all_uuids(self, force_refresh: bool = False) -> List[str]:
        with self._lock:
            if self._uuids is not None and not force_refresh:
                return list(self._uuids)
            if not force_refresh and self._cache_file.is_file():
                try:
                    cached = json.loads(self._cache_file.read_text(encoding="utf-8"))
                    age_s = time.time() - float(cached.get("updated_at", 0))
                    ids = cached.get("uuids") or []
                    if ids and age_s < 7 * 86400:
                        self._uuids = [str(x) for x in ids]
                        return list(self._uuids)
                except Exception:
                    pass

        fetched: List[str] = []
        try:
            for page in range(1, 20):
                url = (
                    f"https://www.modelscope.cn/api/v1/datasets/{vla_eval.MODELSCOPE_NCORE_REPO}"
                    f"/repo/tree?Revision=master&Root=clips&PageSize=100&PageNumber={page}"
                )
                req = urllib.request.Request(url, headers={"User-Agent": "Omni-Runtime/1.0"})
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                files = (payload.get("Data") or {}).get("Files") or []
                page_ids = [str(f["Name"]) for f in files if f.get("Type") == "tree" and f.get("Name")]
                fetched.extend(page_ids)
                if len(page_ids) < 100:
                    break
        except Exception:
            pass

        if not fetched:
            fetched = list(vla_eval.DEFAULT_NCORE_CLIP_IDS)
        else:
            try:
                self._cache_file.parent.mkdir(parents=True, exist_ok=True)
                self._cache_file.write_text(
                    json.dumps({"updated_at": time.time(), "uuids": fetched}, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass

        with self._lock:
            self._uuids = fetched
            return list(fetched)

    def _cached_rolling_set(self) -> Set[str]:
        out: Set[str] = set()
        for p in self._rolling_dir.glob("*/meta.json"):
            out.add(p.parent.name)
        return out

    def _cached_openloop_set(self) -> Set[str]:
        out: Set[str] = set()
        for p in self._clips_dir.glob("ncore_*/meta.json"):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
                if m.get("source_clip_uuid"):
                    out.add(str(m["source_clip_uuid"]))
            except Exception:
                continue
        return out

    def query(
        self, page: int = 1, page_size: int = 24, query_str: str = "", force_refresh: bool = False
    ) -> Dict[str, Any]:
        all_ids = self.get_all_uuids(force_refresh=force_refresh)
        q = query_str.strip().lower()
        filtered = [cid for cid in all_ids if not q or q in cid.lower()]
        rolling_set = self._cached_rolling_set()
        openloop_set = self._cached_openloop_set()
        # Sort cached clips to the top when no query is active for instant access.
        if not q:
            filtered.sort(key=lambda c: (0 if c in rolling_set else (1 if c in openloop_set else 2), c))
        ps = max(10, min(100, int(page_size)))
        total = len(filtered)
        total_pages = max(1, (total + ps - 1) // ps)
        pg = max(1, min(total_pages, int(page)))
        slice_ids = filtered[(pg - 1) * ps : pg * ps]
        return {
            "repo": vla_eval.MODELSCOPE_NCORE_REPO,
            "total": total,
            "total_all": len(all_ids),
            "cached_rolling_count": len(rolling_set),
            "page": pg,
            "page_size": ps,
            "total_pages": total_pages,
            "items": [
                {
                    "clip_id": cid,
                    "short_id": cid[:8],
                    "rolling_cached": cid in rolling_set,
                    "openloop_cached": cid in openloop_set,
                }
                for cid in slice_ids
            ],
        }


# ---------------------------------------------------------------------------
# Deduplicated Rolling-Horizon HTTP Range Fetcher (~50 MB per full 18s clip)
# ---------------------------------------------------------------------------

def _nearest_ts(ts_sorted: Sequence[int], target: int) -> int:
    idx = bisect.bisect_left(ts_sorted, target)
    if idx <= 0:
        return ts_sorted[0]
    if idx >= len(ts_sorted):
        return ts_sorted[-1]
    before, after = ts_sorted[idx - 1], ts_sorted[idx]
    return before if abs(target - before) <= abs(after - target) else after


def prepare_rolling_clip(
    clip_uuid: str,
    rolling_root: Path,
    replan_hz: float,
    log_fn: Callable[[str], None],
    cancel_fn: Callable[[], None],
) -> Dict[str, Any]:
    """Fetches & caches poses, f-theta calib, 10Hz front frames, and deduplicated 6-cam rolling frames."""
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", clip_uuid)
    cdir = rolling_root / safe
    frames_dir = cdir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cdir / "meta.json"

    file_prefix = f"{vla_eval.MODELSCOPE_NCORE_FILE_BASE}/{safe}/pai_{safe}"

    # 1. Load or fetch lightweight pose + f-theta calibration metadata (~170 KB).
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        dyn_ts = [int(t) for t in meta["dyn_timestamps_us"]]
        dyn_poses = meta["dyn_poses"]
        cam_ts_all = {int(k): [int(t) for t in v] for k, v in meta["cam_timestamps_us"].items()}
        need_remote_indices = False
    else:
        cancel_fn()
        log_fn(f"[{safe[:8]}] 读取 NCore 位姿、标定与 6 相机远程索引...")
        base_reader = vla_eval.RemoteItarReader(f"{file_prefix}.ncore4.zarr.itar")
        dp = json.loads(base_reader.read_entry("poses/default/dynamic_poses/.zattrs").decode("utf-8"))
        sp = json.loads(base_reader.read_entry("poses/default/static_poses/.zattrs").decode("utf-8"))
        fw_intr = json.loads(
            base_reader.read_entry("intrinsics/default/cameras/camera_front_wide_120fov/.zattrs").decode("utf-8")
        )
        rig_dyn = dp.get("('rig', 'world')") or {}
        dyn_ts = [int(t) for t in (rig_dyn.get("timestamps_us") or [])]
        dyn_poses = rig_dyn.get("poses") or []
        if len(dyn_poses) < 40:
            raise RuntimeError(f"NCore clip {safe[:8]} has insufficient dynamic poses ({len(dyn_poses)})")

        t_rig_cam = (sp.get("('camera_front_wide_120fov', 'rig')") or {}).get("pose")
        if not t_rig_cam:
            raise RuntimeError(f"Missing front_wide extrinsics in {safe[:8]}")
        cam_params = fw_intr.get("camera_model_parameters") or {}
        orig_res = cam_params.get("resolution") or [1920, 1080]
        front_cam_calib = {
            "model": str(fw_intr.get("camera_model_type") or "ftheta"),
            "orig_width": int(orig_res[0]),
            "orig_height": int(orig_res[1]),
            "principal_point": [float(v) for v in (cam_params.get("principal_point") or [960.0, 540.0])],
            "angle_to_pixeldist_poly": [float(v) for v in (cam_params.get("angle_to_pixeldist_poly") or [0.0, 950.0])],
            "linear_cde": [float(v) for v in (cam_params.get("linear_cde") or [1.0, 0.0, 0.0])],
            "max_angle": float(cam_params.get("max_angle", 1.35)),
            "wheel_z_offset_m": -0.35,
            "T_rig_cam": [[float(v) for v in row] for row in t_rig_cam],
            "T_cam_rig": [[float(v) for v in row] for row in vla_eval._mat4_inv(t_rig_cam)],
        }
        cam_ts_all = {}
        meta = {
            "clip_uuid": safe,
            "dyn_timestamps_us": dyn_ts,
            "dyn_poses": dyn_poses,
            "front_cam_calib": front_cam_calib,
            "cam_timestamps_us": {},
        }
        need_remote_indices = True

    # 2. Compute rolling window [start_us .. end_us] @ 10Hz and replan timestamps.
    start_us = dyn_ts[0] + 2_100_000
    end_us = dyn_ts[-1] - 200_000
    if end_us - start_us < 3_000_000:
        raise RuntimeError(f"NCore clip {safe[:8]} duration too short for rolling planning")
    replan_interval_steps = max(1, int(round(10.0 / max(0.25, min(2.0, replan_hz)))))
    total_video_steps = int((end_us - start_us) // 100_000) + 1
    replan_steps = list(range(0, total_video_steps, replan_interval_steps))

    cam_readers: Dict[int, Tuple[vla_eval.RemoteItarReader, Dict[int, str]]] = {}

    def _ensure_readers() -> None:
        if cam_readers:
            return
        def _open(entry: Tuple[int, str, Tuple[int, ...], float, float]) -> Tuple[int, vla_eval.RemoteItarReader, List[int], Dict[int, str]]:
            cid, cname = entry[0], entry[1]
            reader = vla_eval.RemoteItarReader(f"{file_prefix}.ncore4-{cname}.zarr.itar")
            ts_map: Dict[int, str] = {}
            prefix = f"cameras/{cname}/frames/"
            for k in reader.entries:
                if k.startswith(prefix) and k.endswith("/image/0"):
                    ts_str = k[len(prefix) : -len("/image/0")]
                    if ts_str.isdigit():
                        ts_map[int(ts_str)] = k
            return cid, reader, sorted(ts_map.keys()), ts_map

        with ThreadPoolExecutor(max_workers=6) as pool:
            for cid, reader, ts_sorted, ts_map in pool.map(_open, vla_eval.CAMERA_SCHEDULES):
                cam_readers[cid] = (reader, ts_map)
                cam_ts_all[cid] = ts_sorted

    if need_remote_indices:
        _ensure_readers()
        meta["cam_timestamps_us"] = {str(k): v for k, v in cam_ts_all.items()}
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # 3. Collect deduplicated (cam_id, ts_us) required for ALL replan windows + ALL 10Hz front frames.
    needed: Set[Tuple[int, int]] = set()
    video_frame_ts: List[int] = []
    for s in range(total_video_steps):
        ts_fw = _nearest_ts(cam_ts_all[1], start_us + s * 100_000)
        video_frame_ts.append(ts_fw)
        needed.add((1, ts_fw))
    for s in replan_steps:
        tk_us = start_us + s * 100_000
        for cam_id, _, offsets, _, _ in vla_eval.CAMERA_SCHEDULES:
            for off_us in offsets:
                needed.add((cam_id, _nearest_ts(cam_ts_all[cam_id], tk_us + off_us)))

    missing = [
        (cid, ts) for (cid, ts) in sorted(needed) if not (frames_dir / f"c{cid}_{ts}.jpg").is_file()
    ]
    if missing:
        cancel_fn()
        _ensure_readers()
        log_fn(f"[{safe[:8]}] 去重后需 Range 拉取 {len(missing)}/{len(needed)} 张真实 6 相机帧...")
        fetched_bytes = 0
        done = 0

        def _dl(item: Tuple[int, int]) -> int:
            cancel_fn()
            cid, ts = item
            reader, ts_map = cam_readers[cid]
            raw = reader.read_entry(ts_map[ts])
            (frames_dir / f"c{cid}_{ts}.jpg").write_bytes(raw)
            return len(raw)

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_dl, item) for item in missing]
            for fut in as_completed(futs):
                fetched_bytes += fut.result()
                done += 1
                if done == len(missing) or done % 30 == 0:
                    log_fn(
                        f"[{safe[:8]}] 拉取进度 {done}/{len(missing)} 帧 ({fetched_bytes / (1024 * 1024):.1f} MiB)"
                    )
    else:
        log_fn(f"[{safe[:8]}] 命中本地 18s 完整 6 相机缓存 ({len(needed)} 帧，零下载)")

    meta["_dir"] = str(cdir)
    meta["_start_us"] = start_us
    meta["_total_video_steps"] = total_video_steps
    meta["_replan_interval_steps"] = replan_interval_steps
    meta["_replan_steps"] = replan_steps
    meta["_video_frame_ts"] = video_frame_ts
    meta["_cam_ts_all"] = cam_ts_all
    return meta


# ---------------------------------------------------------------------------
# Constant-RAM Streaming Video Encoder (H.264 MP4 via PyAV, WebM fallback)
# ---------------------------------------------------------------------------

class StreamingVideoEncoder:
    """Streams RGB frames over stdin into H.264 MP4 (PyAV) or VP8 WebM (GStreamer) with O(1) RAM."""

    def __init__(self, out_dir: Path, stem: str, width: int, height: int, fps: int = 10) -> None:
        self._width = width
        self._height = height
        self._fps = fps
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._frames_written = 0

        if DEFAULT_EVAL_VENV_PYTHON.is_file():
            self._output_path = out_dir / f"{stem}.mp4"
            self._media_type = "video/mp4"
            cmd = [
                str(DEFAULT_EVAL_VENV_PYTHON), "-c", _PYAV_PIPE_SCRIPT,
                str(self._output_path), str(width), str(height), str(fps),
            ]
        else:
            self._output_path = out_dir / f"{stem}.webm"
            self._media_type = "video/webm"
            cmd = [
                "gst-launch-1.0", "-q", "fdsrc", "!",
                "rawvideoparse", f"width={width}", f"height={height}", "format=rgb", f"framerate={fps}/1", "!",
                "videoconvert", "!", "vp8enc", "deadline=1", "cpu-used=8", "target-bitrate=2400000", "!",
                "webmmux", "!", "filesink", f"location={self._output_path}",
            ]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )

    @property
    def output_path(self) -> Path:
        return self._output_path

    @property
    def frames_written(self) -> int:
        return self._frames_written

    def write_frame(self, img: Image.Image) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        if img.size != (self._width, self._height):
            img = img.resize((self._width, self._height), Image.Resampling.BILINEAR)
        if img.mode != "RGB":
            img = img.convert("RGB")
        self._proc.stdin.write(img.tobytes())
        self._frames_written += 1

    def close(self) -> bool:
        if self._proc is None:
            return False
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
                self._proc.stdin = None
            err = self._proc.stderr.read() if self._proc.stderr is not None else b""
            self._proc.wait(timeout=45.0)
            ok = self._proc.returncode == 0 and self._output_path.is_file() and self._output_path.stat().st_size > 1024
            if not ok and err:
                raise RuntimeError(err.decode("utf-8", errors="ignore")[-300:])
            return ok
        finally:
            self._proc = None

    def abort(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5.0)
            except Exception:
                self._proc.kill()
            self._proc = None


# ---------------------------------------------------------------------------
# High-Definition Rolling-Horizon Frame, Transition Card & Summary Card Renderer
# ---------------------------------------------------------------------------

def _transform_pts_3d(
    mat4: Sequence[Sequence[float]], pts: Sequence[Sequence[float]]
) -> List[Tuple[float, float, float]]:
    out: List[Tuple[float, float, float]] = []
    for p in pts:
        x, y, z = float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0
        out.append((
            mat4[0][0] * x + mat4[0][1] * y + mat4[0][2] * z + mat4[0][3],
            mat4[1][0] * x + mat4[1][1] * y + mat4[1][2] * z + mat4[1][3],
            mat4[2][0] * x + mat4[2][1] * y + mat4[2][2] * z + mat4[2][3],
        ))
    return out


def _render_title_card(
    width: int, height: int, scene_idx: int, total_scenes: int, clip_uuid: str, nav_text: str, v0_mps: float
) -> Image.Image:
    img = Image.new("RGB", (width, height), (12, 18, 30))
    draw = ImageDraw.Draw(img)
    f_big = vla_eval._load_hud_font(max(20, int(height * 0.052)))
    f_mid = vla_eval._load_hud_font(max(14, int(height * 0.032)))
    f_sm = vla_eval._load_hud_font(max(12, int(height * 0.025)))
    draw.rectangle([36, height // 2 - 78, width - 36, height // 2 + 78], fill=(18, 28, 46), outline=(59, 130, 246), width=2)
    draw.text((64, height // 2 - 58), f"SCENE {scene_idx + 1:02d} / {total_scenes:02d}  ·  NCore {clip_uuid[:8]}", fill=(240, 246, 255), font=f_big)
    draw.text((64, height // 2 - 8), f"Initial Navigation: {nav_text}   |   v0 = {v0_mps * 3.6:.1f} km/h ({v0_mps:.1f} m/s)", fill=(147, 197, 253), font=f_mid)
    draw.text((64, height // 2 + 34), "Alpamayo2-Edge · Receding-Horizon 6-Camera Real-World Rolling Planning", fill=(148, 163, 184), font=f_sm)
    return img


def _render_summary_card(
    width: int, height: int, summary: Dict[str, Any]
) -> Image.Image:
    img = Image.new("RGB", (width, height), (11, 17, 28))
    draw = ImageDraw.Draw(img)
    f_big = vla_eval._load_hud_font(max(20, int(height * 0.05)))
    f_mid = vla_eval._load_hud_font(max(14, int(height * 0.031)))
    draw.rectangle([36, 48, width - 36, height - 48], fill=(17, 26, 43), outline=(35, 240, 150), width=2)
    draw.text((64, 76), "Alpamayo2-Edge · Rolling Planning Summary", fill=(35, 245, 150), font=f_big)
    lines = [
        f"Real NCore Scenes : {summary.get('num_scenes', 0)}   |   Total Distance : {summary.get('total_distance_m', 0.0):.1f} m",
        f"Replan Cycles     : {summary.get('total_replans', 0)} ({summary.get('replan_hz', 1.0):.1f} Hz)   |   CoT Reasoning Rate : {summary.get('cot_active_rate', 0.0) * 100:.1f}%",
        f"Rolling ADE @1s   : {summary.get('mean_ade_1s_m', 0.0):.3f} m   |   @3s : {summary.get('mean_ade_3s_m', 0.0):.3f} m   |   @5s : {summary.get('mean_ade_5s_m', 0.0):.3f} m",
        f"Action OOB Rate   : {summary.get('action_oob_rate', 0.0) * 100:.2f}%   |   Avg Replan Latency : {summary.get('avg_replan_ms', 0.0):.0f} ms",
    ]
    y = 148
    for ln in lines:
        draw.text((64, y), ln, fill=(232, 240, 252), font=f_mid)
        y += max(36, int(height * 0.095))
    return img


def _render_rolling_frame(
    bg_path: Path,
    width: int,
    height: int,
    projector: vla_eval.CameraProjector,
    t_rig_tf_from_tk: Sequence[Sequence[float]],
    hist_tk: Sequence[Sequence[float]],
    gt_tk: Sequence[Sequence[float]],
    best_pred_tk: Sequence[Sequence[float]],
    other_cands_tk: Sequence[Sequence[Sequence[float]]],
    rel_step_in_plan: int,
    scene_label: str,
    scene_time_s: float,
    total_scene_s: float,
    speed_mps: float,
    nav_text: str,
    cot_text: str,
    cycle_ade_5s: Optional[float],
    inst_err_m: Optional[float],
    global_tag: str,
) -> Image.Image:
    frame = Image.open(bg_path).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(frame, "RGBA")

    def _gt_z(idx: int) -> Optional[float]:
        if not gt_tk:
            return None
        return float(gt_tk[min(idx, len(gt_tk) - 1)][2])

    def _draw_3d(
        pts: Sequence[Sequence[float]],
        start_idx: int,
        color: Tuple[int, int, int, int],
        lw: int,
        use_gt_z: bool,
    ) -> None:
        cam_pts = [
            projector.to_cam_point(
                p, t_rig_tf_from_tk, 0.0, 0.0, 0.0,
                ground_z_override=_gt_z(start_idx + ri) if use_gt_z else None,
            )
            for ri, p in enumerate(pts)
        ]
        for i in range(len(cam_pts) - 1):
            seg = vla_eval._clip_cam_segment_3d(cam_pts[i], cam_pts[i + 1], z_near=0.8)
            if not seg:
                continue
            p0 = projector.project_cam_point(*seg[0])
            p1 = projector.project_cam_point(*seg[1])
            if p0 and p1:
                draw.line([p0, p1], fill=color, width=lw)

    slice_start = max(0, rel_step_in_plan - 1)
    if len(gt_tk) > slice_start + 1:
        _draw_3d(gt_tk[slice_start:], slice_start, (65, 165, 255, 235), max(4, width // 160), False)
    for cand in other_cands_tk:
        if len(cand) > slice_start + 1:
            _draw_3d(cand[slice_start:], slice_start, (80, 230, 240, 120), 2, True)
    if len(best_pred_tk) > slice_start + 1:
        _draw_3d(best_pred_tk[slice_start:], slice_start, (16, 185, 105, 115), max(10, width // 72), True)
        _draw_3d(best_pred_tk[slice_start:], slice_start, (35, 245, 150, 255), max(4, width // 170), True)
        for ri, p in enumerate(best_pred_tk[rel_step_in_plan:]):
            abs_i = rel_step_in_plan + ri
            if (abs_i + 1) % 5 != 0:
                continue
            xc, yc, zc = projector.to_cam_point(p, t_rig_tf_from_tk, 0.0, 0.0, 0.0, ground_z_override=_gt_z(abs_i))
            if zc < 1.0:
                continue
            px = projector.project_cam_point(xc, yc, zc)
            if px and 0 <= px[0] < width and 0 <= px[1] < height:
                u, v = int(round(px[0])), int(round(px[1]))
                r = 4 if width <= 640 else 5
                draw.ellipse([u - r, v - r, u + r, v + r], fill=(255, 105, 30, 255), outline=(255, 255, 255, 255))

    # Rolling Ego-Centric BEV (top-right, above horizon)
    bev_size = int(min(width * 0.22, height * 0.42))
    bev_x0 = width - bev_size - 12
    bev_y0 = 10
    draw.rectangle([bev_x0, bev_y0, bev_x0 + bev_size, bev_y0 + bev_size], fill=(12, 18, 30, 222), outline=(180, 198, 222, 240))
    hist_cur = _transform_pts_3d(t_rig_tf_from_tk, hist_tk)
    gt_cur = _transform_pts_3d(t_rig_tf_from_tk, gt_tk)
    pred_cur = _transform_pts_3d(t_rig_tf_from_tk, best_pred_tk)

    bev_range_fwd = max(25.0, min(65.0, max([p[0] for p in pred_cur + gt_cur] + [25.0]) + 5.0))
    bev_range_back = 10.0
    bev_half_lat = max(12.0, min(30.0, max([abs(p[1]) for p in pred_cur + gt_cur] + [10.0]) + 4.0))
    pad = 12
    usable = bev_size - 2 * pad
    px_per_m = min(usable / (bev_range_fwd + bev_range_back), usable / (2.0 * bev_half_lat))
    orig_u = bev_x0 + bev_size * 0.5
    orig_v = bev_y0 + bev_size - pad - bev_range_back * px_per_m

    def _bev(lx: float, ly: float) -> Tuple[int, int]:
        u = max(bev_x0 + 2, min(bev_x0 + bev_size - 3, int(round(orig_u - ly * px_per_m))))
        v = max(bev_y0 + 2, min(bev_y0 + bev_size - 3, int(round(orig_v - lx * px_per_m))))
        return (u, v)

    f_bev = vla_eval._load_hud_font(10)
    for gx in range(0, int(bev_range_fwd) + 1, 10):
        _, gv = _bev(float(gx), 0.0)
        if bev_y0 + 8 < gv < bev_y0 + bev_size - 6:
            draw.line([(bev_x0 + 3, gv), (bev_x0 + bev_size - 3, gv)], fill=(58, 74, 102, 120), width=1)
            if gx > 0:
                draw.text((bev_x0 + 5, gv - 11), f"{gx}m", fill=(145, 165, 195, 210), font=f_bev)
    for gy in (-20, -10, 0, 10, 20):
        gu, _ = _bev(0.0, float(gy))
        if bev_x0 + 6 < gu < bev_x0 + bev_size - 6:
            draw.line([(gu, bev_y0 + 3), (gu, bev_y0 + bev_size - 3)], fill=(58, 74, 102, 95), width=1)

    if len(hist_cur) >= 2:
        draw.line([_bev(p[0], p[1]) for p in hist_cur], fill=(125, 160, 225, 200), width=2)
    if len(gt_cur) >= 2:
        draw.line([_bev(p[0], p[1]) for p in gt_cur], fill=(65, 165, 255, 255), width=3)
    if len(pred_cur) >= 2:
        draw.line([_bev(p[0], p[1]) for p in pred_cur], fill=(35, 245, 150, 255), width=3)
    eu, ev = _bev(0.0, 0.0)
    draw.ellipse([eu - 4, ev - 4, eu + 4, ev + 4], fill=(255, 235, 65, 255), outline=(20, 35, 25, 255))

    # Top-left HUD
    f_hud = vla_eval._load_hud_font(14 if width >= 800 else 12)
    hud_r = bev_x0 - 12
    hud_h = 58 if width >= 800 else 50
    draw.rectangle([10, 10, hud_r, 10 + hud_h], fill=(12, 18, 30, 215), outline=(72, 92, 125, 195))
    err_s = f"err={inst_err_m:.2f}m" if inst_err_m is not None else "err=-"
    ade_s = f"ADE@5s={cycle_ade_5s:.2f}m" if cycle_ade_5s is not None else ""
    l1 = f"{scene_label} | t={scene_time_s:.1f}s/{total_scene_s:.1f}s | {speed_mps * 3.6:.1f} km/h | {err_s} {ade_s}".strip()
    draw.text((18, 16), l1, fill=(242, 247, 255, 255), font=f_hud)
    l2 = f"Nav: {nav_text}   {global_tag}".strip()
    draw.text((18, 38 if width >= 800 else 33), l2, fill=(176, 196, 224, 255), font=f_hud)

    # Bottom CoT Reasoning Subtitle Banner
    cot_clean = " ".join((cot_text or "<NOMINAL>").strip().split())
    is_active_cot = cot_clean and cot_clean != "<NOMINAL>"
    bar_h = 38 if width >= 800 else 32
    y_bar = height - bar_h - 10
    border_col = (35, 245, 150, 230) if is_active_cot else (80, 98, 128, 180)
    draw.rectangle([10, y_bar, width - 10, height - 10], fill=(10, 16, 28, 220), outline=border_col, width=2 if is_active_cot else 1)
    tag_col = (35, 245, 150, 255) if is_active_cot else (148, 163, 184, 255)
    prefix = "CoT Reasoning: " if is_active_cot else "CoT Status: "
    draw.text((18, y_bar + (10 if width >= 800 else 8)), prefix + cot_clean[:108], fill=tag_col if is_active_cot else (210, 222, 238, 255), font=f_hud)
    return frame


# ---------------------------------------------------------------------------
# Async Studio Manager (Single Rolling / Multi-Scene Showreel / Batch Eval)
# ---------------------------------------------------------------------------

class VlaStudioManager:
    """Orchestrates rolling-horizon long-video synthesis and large-scale NCore batch evaluation."""

    def __init__(
        self,
        daemon: Any,
        vla_store: vla_eval.VlaClipStore,
        is_other_busy: Callable[[], bool],
        store_dir: Optional[Path] = None,
    ) -> None:
        self._daemon = daemon
        self._vla_store = vla_store
        self._is_other_busy = is_other_busy
        self._store_dir = store_dir or DEFAULT_STUDIO_STORE
        self._store_dir.mkdir(parents=True, exist_ok=True)
        self._catalog = FullNCoreCatalog(vla_store.clips_dir.parent)
        self._lock = threading.Lock()
        self._active_job_id: Optional[str] = None
        self._cancel_event = threading.Event()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._load_existing_jobs()

    @property
    def active_job_id(self) -> Optional[str]:
        with self._lock:
            return self._active_job_id

    def _load_existing_jobs(self) -> None:
        for jp in sorted(self._store_dir.glob("*/job.json"), reverse=True):
            try:
                job = json.loads(jp.read_text(encoding="utf-8"))
                if job.get("status") == "running":
                    job["status"] = "failed"
                    job["error"] = "服务重启导致任务中断"
                self._jobs[job["id"]] = job
            except Exception:
                continue

    def _save_job(self, job: Dict[str, Any]) -> None:
        jdir = self._store_dir / job["id"]
        jdir.mkdir(parents=True, exist_ok=True)
        snap = dict(job)
        if isinstance(snap.get("logs"), deque):
            snap["logs"] = list(snap["logs"])
        (jdir / "job.json").write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")

    def query_catalog(
        self, page: int = 1, page_size: int = 24, query_str: str = "", force_refresh: bool = False
    ) -> Dict[str, Any]:
        return self._catalog.query(page=page, page_size=page_size, query_str=query_str, force_refresh=force_refresh)

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = []
            for j in sorted(self._jobs.values(), key=lambda x: x.get("created_at", 0), reverse=True):
                items.append({
                    "id": j["id"],
                    "mode": j["mode"],
                    "model": j["model"],
                    "status": j["status"],
                    "created_at_str": j.get("created_at_str", ""),
                    "duration_sec": j.get("duration_sec", 0.0),
                    "progress": j.get("progress", {}),
                    "video_file": j.get("video_file", ""),
                    "summary": j.get("summary", {}),
                    "num_clips": len(j.get("config", {}).get("clip_ids", [])),
                })
            return items

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(job_id)
            if j is None:
                return None
            out = dict(j)
            if isinstance(out.get("logs"), deque):
                out["logs"] = list(out["logs"])
            return out

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            if self._active_job_id != job_id:
                return False
            self._cancel_event.set()
            return True

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            if self._active_job_id == job_id:
                raise RuntimeError("不能删除正在运行中的任务，请先取消")
            if job_id not in self._jobs:
                return False
            self._jobs.pop(job_id, None)
        jdir = (self._store_dir / re.sub(r"[^a-zA-Z0-9_-]", "", job_id)).resolve()
        if jdir.parent == self._store_dir.resolve() and jdir.is_dir():
            shutil.rmtree(jdir, ignore_errors=True)
        return True

    def resolve_media(self, job_id: str, rel_path: str) -> Optional[Path]:
        safe_job = re.sub(r"[^a-zA-Z0-9_-]", "", job_id)
        if not safe_job or ".." in rel_path or rel_path.startswith("/"):
            return None
        jdir = (self._store_dir / safe_job).resolve()
        target = (jdir / rel_path).resolve()
        try:
            target.relative_to(jdir)
        except ValueError:
            return None
        if not target.is_file() or target.suffix not in (".mp4", ".webm", ".jpg", ".webp"):
            return None
        return target

    def _predict_trajectory(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        req_id = f"studio-{uuid.uuid4().hex[:10]}"
        cmd = dict(payload)
        cmd["type"] = "predict_trajectory"
        cmd["id"] = req_id
        done_ev: Dict[str, Any] = {}
        for ev in self._daemon.generate(req_id, cmd):
            if ev.get("type") == "trajectory_done":
                done_ev = ev
            elif ev.get("type") == "error":
                raise RuntimeError(ev.get("message", "trajectory prediction failed"))
        if not done_ev:
            raise RuntimeError("Empty response from omni_chat_daemon")
        return done_ev

    def start_job(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self._daemon.model_alias.strip().lower().startswith("alpamayo"):
            raise RuntimeError("当前活跃模型不是 Alpamayo VLA 模型，请先点击「一键切换至 alpamayo2-edge」")
        if self._is_other_busy():
            raise RuntimeError("当前有模型评估任务正在运行，请等待完成后再启动智驾规划任务")

        mode = str(payload.get("mode") or "single_rolling")
        if mode not in ("single_rolling", "multi_showreel", "batch_eval"):
            raise ValueError(f"Unsupported studio mode: {mode}")

        raw_ids = [re.sub(r"[^a-zA-Z0-9_-]", "", str(x)) for x in (payload.get("clip_ids") or []) if str(x).strip()]
        sample_count = max(1, min(200, int(payload.get("sample_count", 1 if mode == "single_rolling" else (5 if mode == "multi_showreel" else 20)))))
        if not raw_ids:
            all_ids = self._catalog.get_all_uuids()
            rng = random.Random(int(payload.get("seed", 42)))
            if sample_count >= len(all_ids):
                raw_ids = list(all_ids)
            else:
                raw_ids = rng.sample(all_ids, sample_count)
        if mode == "single_rolling":
            raw_ids = raw_ids[:1]

        res_str = str(payload.get("resolution") or "960x540")
        width, height = (640, 360) if res_str == "640x360" else (960, 540)
        cfg = {
            "mode": mode,
            "clip_ids": raw_ids,
            "replan_hz": max(0.5, min(2.0, float(payload.get("replan_hz", 1.0)))),
            "width": width,
            "height": height,
            "num_samples": max(1, min(12, int(payload.get("num_samples", 1 if mode != "batch_eval" else 6)))),
            "diffusion_steps": max(1, min(50, int(payload.get("diffusion_steps", 10)))),
            "temperature": max(0.0, min(1.5, float(payload.get("temperature", 0.0 if mode != "batch_eval" else 0.6)))),
            "top_p": max(0.05, min(1.0, float(payload.get("top_p", 0.98)))),
            "max_cot_tokens": max(16, min(256, int(payload.get("max_cot_tokens", 128)))),
            "t0_s": max(2.5, min(13.0, float(payload.get("t0_s", 4.0)))),
            "badcase_video_top_n": max(0, min(5, int(payload.get("badcase_video_top_n", 0)))),
        }

        now = time.time()
        job_id = f"vla_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job: Dict[str, Any] = {
            "id": job_id,
            "mode": mode,
            "model": self._daemon.model_alias,
            "status": "running",
            "created_at": now,
            "created_at_str": datetime.datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec": 0.0,
            "config": cfg,
            "progress": {"pct": 1, "stage": "初始化任务", "message": f"准备处理 {len(raw_ids)} 个真实 NCore 场景..."},
            "latest_preview": "",
            "video_file": "",
            "events": [],
            "batch_clips": [],
            "maneuver_breakdown": [],
            "summary": {},
            "logs": deque(maxlen=300),
            "error": "",
        }
        with self._lock:
            if self._active_job_id is not None:
                raise RuntimeError(f"已有智驾任务 {self._active_job_id} 正在运行")
            self._active_job_id = job_id
            self._cancel_event.clear()
            self._jobs[job_id] = job
            self._save_job(job)

        threading.Thread(target=self._run_worker, args=(job_id,), daemon=True).start()
        return self.get_job(job_id) or job

    def _run_worker(self, job_id: str) -> None:
        t_start = time.monotonic()
        jdir = self._store_dir / job_id
        kf_dir = jdir / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)

        def _check_cancel() -> None:
            if self._cancel_event.is_set():
                raise _JobCancelled()

        def _log(msg: str) -> None:
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            with self._lock:
                self._jobs[job_id]["logs"].append(f"[{ts}] {msg}")

        def _prog(pct: int, stage: str, msg: str, preview: Optional[str] = None) -> None:
            with self._lock:
                j = self._jobs[job_id]
                j["progress"] = {"pct": max(0, min(100, int(pct))), "stage": stage, "message": msg}
                if preview is not None:
                    j["latest_preview"] = preview

        try:
            cfg = self._jobs[job_id]["config"]
            if cfg["mode"] == "batch_eval":
                self._execute_batch_eval(job_id, jdir, cfg, _log, _prog, _check_cancel)
            else:
                self._execute_rolling_video(job_id, jdir, kf_dir, cfg, _log, _prog, _check_cancel)

            with self._lock:
                j = self._jobs[job_id]
                j["status"] = "completed"
                j["duration_sec"] = round(time.monotonic() - t_start, 1)
                j["progress"] = {"pct": 100, "stage": "已完成", "message": "任务执行成功"}
                self._save_job(j)
        except _JobCancelled:
            with self._lock:
                j = self._jobs[job_id]
                j["status"] = "cancelled"
                j["duration_sec"] = round(time.monotonic() - t_start, 1)
                j["progress"] = {"pct": j["progress"].get("pct", 0), "stage": "已取消", "message": "用户取消任务"}
                self._save_job(j)
        except Exception as exc:
            _log(f"ERROR: {exc}")
            with self._lock:
                j = self._jobs[job_id]
                j["status"] = "failed"
                j["error"] = str(exc)
                j["duration_sec"] = round(time.monotonic() - t_start, 1)
                j["progress"] = {"pct": j["progress"].get("pct", 0), "stage": "执行失败", "message": str(exc)[:160]}
                self._save_job(j)
        finally:
            with self._lock:
                self._active_job_id = None

    def _execute_rolling_video(
        self,
        job_id: str,
        jdir: Path,
        kf_dir: Path,
        cfg: Dict[str, Any],
        log_fn: Callable[[str], None],
        prog_fn: Callable[[int, str, str, Optional[str]], None],
        cancel_fn: Callable[[], None],
    ) -> None:
        clip_ids: List[str] = cfg["clip_ids"]
        width, height, fps = int(cfg["width"]), int(cfg["height"]), 10
        replan_hz = float(cfg["replan_hz"])
        encoder = StreamingVideoEncoder(jdir, "rolling_plan", width, height, fps=fps)

        all_ade_1s: List[float] = []
        all_ade_3s: List[float] = []
        all_ade_5s: List[float] = []
        all_oob: List[float] = []
        all_replan_ms: List[float] = []
        cot_active_count = 0
        total_replans = 0
        total_distance_m = 0.0
        completed_scenes = 0
        events: List[Dict[str, Any]] = []
        video_cursor_frames = 0

        try:
            for s_idx, cid in enumerate(clip_ids):
                cancel_fn()
                base_pct = int(95 * s_idx / max(1, len(clip_ids)))
                prog_fn(base_pct, f"拉取场景 {s_idx + 1}/{len(clip_ids)}", f"Range 抽帧真实场景 {cid[:8]}...", None)
                try:
                    meta = prepare_rolling_clip(cid, self._catalog.rolling_dir, replan_hz, log_fn, cancel_fn)
                except _JobCancelled:
                    raise
                except Exception as exc:
                    if len(clip_ids) == 1:
                        raise
                    log_fn(f"[WARN] 跳过异常场景 {cid[:8]}: {exc}")
                    continue
                completed_scenes += 1

                cdir = Path(meta["_dir"])
                frames_dir = cdir / "frames"
                dyn_ts: List[int] = meta["dyn_timestamps_us"]
                dyn_poses = meta["dyn_poses"]
                start_us: int = meta["_start_us"]
                total_steps: int = meta["_total_video_steps"]
                replan_interval: int = meta["_replan_interval_steps"]
                video_frame_ts: List[int] = meta["_video_frame_ts"]
                cam_ts_all: Dict[int, List[int]] = meta["_cam_ts_all"]
                projector = vla_eval.CameraProjector(meta["front_cam_calib"], width, height)
                total_scene_s = (total_steps - 1) * 0.1

                # Compute total scene distance and initial nav for transition card
                scene_poses_world = [vla_eval._interp_se3(dyn_ts, dyn_poses, start_us + i * 100_000) for i in range(total_steps)]
                for i in range(1, len(scene_poses_world)):
                    p0, p1 = scene_poses_world[i - 1], scene_poses_world[i]
                    total_distance_m += math.hypot(p1[0][3] - p0[0][3], p1[1][3] - p0[1][3])

                if len(clip_ids) > 1:
                    t0_inv = vla_eval._mat4_inv(scene_poses_world[0])
                    init_hist = [
                        vla_eval._mat4_to_ego_pose(vla_eval._mat4_mul(t0_inv, vla_eval._interp_se3(dyn_ts, dyn_poses, start_us - (19 - k) * 100_000)))
                        for k in range(20)
                    ]
                    init_fut = [
                        vla_eval._mat4_to_ego_pose(vla_eval._mat4_mul(t0_inv, vla_eval._interp_se3(dyn_ts, dyn_poses, start_us + (k + 1) * 100_000)))
                        for k in range(min(64, total_steps - 1))
                    ]
                    init_nav = vla_eval._infer_nav_text_from_gt(init_hist, init_fut)
                    init_v0 = math.hypot(init_hist[-1]["xyz"][0] - init_hist[-2]["xyz"][0], init_hist[-1]["xyz"][1] - init_hist[-2]["xyz"][1]) / 0.1
                    card = _render_title_card(width, height, s_idx, len(clip_ids), cid, init_nav, init_v0)
                    for _ in range(12):  # 1.2s transition card
                        encoder.write_frame(card)
                        video_cursor_frames += 1

                # Rolling-horizon loop across all replan intervals
                for r_start in range(0, total_steps, replan_interval):
                    cancel_fn()
                    tk_us = start_us + r_start * 100_000
                    tk_inv = vla_eval._mat4_inv(scene_poses_world[r_start])

                    hist_poses = [
                        vla_eval._mat4_to_ego_pose(vla_eval._mat4_mul(tk_inv, vla_eval._interp_se3(dyn_ts, dyn_poses, tk_us - (19 - k) * 100_000)))
                        for k in range(20)
                    ]
                    max_gt_steps = min(64, max(1, int((dyn_ts[-1] - tk_us) // 100_000)))
                    gt_poses = [
                        vla_eval._mat4_to_ego_pose(vla_eval._mat4_mul(tk_inv, vla_eval._interp_se3(dyn_ts, dyn_poses, tk_us + (k + 1) * 100_000)))
                        for k in range(max_gt_steps)
                    ]
                    nav_text = vla_eval._infer_nav_text_from_gt(hist_poses, gt_poses)

                    cam_frames: List[Dict[str, Any]] = []
                    for cam_id, _, offsets, _, _ in vla_eval.CAMERA_SCHEDULES:
                        for off_us in offsets:
                            mts = _nearest_ts(cam_ts_all[cam_id], tk_us + off_us)
                            cam_frames.append({
                                "camera_id": cam_id,
                                "timestamp_us": mts,
                                "image_path": str(frames_dir / f"c{cam_id}_{mts}.jpg"),
                            })

                    t_inf = time.monotonic()
                    resp = self._predict_trajectory({
                        "navigation_text": nav_text,
                        "camera_frames": cam_frames,
                        "ego_history_poses": hist_poses,
                        "num_samples": cfg["num_samples"],
                        "max_cot_tokens": cfg["max_cot_tokens"],
                        "diffusion_steps": cfg["diffusion_steps"],
                        "temperature": cfg["temperature"],
                        "top_p": cfg["top_p"],
                        "seed": 42 + total_replans,
                    })
                    inf_ms = (time.monotonic() - t_inf) * 1000.0
                    cands = resp.get("candidates") or []
                    if not cands:
                        raise RuntimeError("Empty candidates returned during rolling planning")

                    # Pick lowest-ADE candidate if K>1, else candidate 0
                    best_idx = 0
                    best_cm = vla_eval.compute_candidate_metrics(cands[0].get("waypoints") or [], gt_poses, cands[0].get("sampled_actions") or [])
                    for ci in range(1, len(cands)):
                        cm = vla_eval.compute_candidate_metrics(cands[ci].get("waypoints") or [], gt_poses, cands[ci].get("sampled_actions") or [])
                        if cm.get("ade_5s_m") is not None and (best_cm.get("ade_5s_m") is None or cm["ade_5s_m"] < best_cm["ade_5s_m"]):
                            best_idx, best_cm = ci, cm

                    best_cand = cands[best_idx]
                    best_wps = best_cand.get("waypoints") or []
                    other_wps = [c.get("waypoints") or [] for i, c in enumerate(cands) if i != best_idx]
                    cot_text = (best_cand.get("reasoning_text") or "").strip() or "<NOMINAL>"
                    v0_mps = float(best_cand.get("initial_speed_mps", 0.0))

                    total_replans += 1
                    all_replan_ms.append(inf_ms)
                    all_oob.append(float(best_cm.get("action_oob_rate", 0.0)))
                    if cot_text != "<NOMINAL>":
                        cot_active_count += 1
                    if max_gt_steps >= 10 and best_cm.get("ade_1s_m") is not None:
                        all_ade_1s.append(float(best_cm["ade_1s_m"]))
                    if max_gt_steps >= 30 and best_cm.get("ade_3s_m") is not None:
                        all_ade_3s.append(float(best_cm["ade_3s_m"]))
                    if max_gt_steps >= 50 and best_cm.get("ade_5s_m") is not None:
                        all_ade_5s.append(float(best_cm["ade_5s_m"]))

                    hist_xyz = [p["xyz"] for p in hist_poses]
                    gt_xyz = [p["xyz"] for p in gt_poses]
                    global_tag = (
                        f"Scene {s_idx + 1}/{len(clip_ids)} · Global ADE@5s={sum(all_ade_5s) / len(all_ade_5s):.2f}m"
                        if all_ade_5s else f"Scene {s_idx + 1}/{len(clip_ids)}"
                    )

                    # Render & stream all 10Hz frames until next replan point
                    r_end = min(total_steps, r_start + replan_interval)
                    ev_video_sec = round(video_cursor_frames / float(fps), 2)
                    kf_rel = f"keyframes/ev_{len(events):04d}.jpg"
                    for f_step in range(r_start, r_end):
                        rel = f_step - r_start
                        t_tf_from_tk = vla_eval._mat4_inv(vla_eval._mat4_mul(tk_inv, scene_poses_world[f_step]))
                        if f_step > 0:
                            p_prev, p_cur = scene_poses_world[f_step - 1], scene_poses_world[f_step]
                            cur_spd = math.hypot(p_cur[0][3] - p_prev[0][3], p_cur[1][3] - p_prev[1][3]) / 0.1
                        else:
                            cur_spd = v0_mps
                        inst_err = (
                            vla_eval._l2_xy(best_wps[rel], gt_xyz[rel])
                            if rel < len(best_wps) and rel < len(gt_xyz)
                            else None
                        )
                        img = _render_rolling_frame(
                            bg_path=frames_dir / f"c1_{video_frame_ts[f_step]}.jpg",
                            width=width,
                            height=height,
                            projector=projector,
                            t_rig_tf_from_tk=t_tf_from_tk,
                            hist_tk=hist_xyz,
                            gt_tk=gt_xyz,
                            best_pred_tk=best_wps,
                            other_cands_tk=other_wps,
                            rel_step_in_plan=rel,
                            scene_label=f"NCore {cid[:8]}",
                            scene_time_s=f_step * 0.1,
                            total_scene_s=total_scene_s,
                            speed_mps=cur_spd,
                            nav_text=nav_text,
                            cot_text=cot_text,
                            cycle_ade_5s=best_cm.get("ade_5s_m") if max_gt_steps >= 50 else None,
                            inst_err_m=inst_err,
                            global_tag=global_tag,
                        )
                        encoder.write_frame(img)
                        video_cursor_frames += 1
                        if f_step == r_start:
                            img.save(jdir / kf_rel, format="JPEG", quality=82)

                    events.append({
                        "event_idx": len(events),
                        "clip_id": cid[:8],
                        "clip_uuid": cid,
                        "scene_time_s": round(r_start * 0.1, 1),
                        "video_time_s": ev_video_sec,
                        "nav_text": nav_text,
                        "cot_text": cot_text,
                        "is_active_cot": cot_text != "<NOMINAL>",
                        "speed_mps": round(v0_mps, 2),
                        "ade_1s_m": best_cm.get("ade_1s_m") if max_gt_steps >= 10 else None,
                        "ade_3s_m": best_cm.get("ade_3s_m") if max_gt_steps >= 30 else None,
                        "ade_5s_m": best_cm.get("ade_5s_m") if max_gt_steps >= 50 else None,
                        "infer_ms": round(inf_ms, 1),
                        "keyframe": kf_rel,
                    })
                    pct = int(95 * (s_idx + (r_end / max(1, total_steps))) / max(1, len(clip_ids)))
                    prog_fn(
                        pct,
                        f"滚动规划 场景 {s_idx + 1}/{len(clip_ids)} ({r_start * 0.1:.1f}s/{total_scene_s:.1f}s)",
                        f"{cid[:8]} · {cot_text[:48]} ({inf_ms:.0f} ms)",
                        kf_rel,
                    )
                    with self._lock:
                        self._jobs[job_id]["events"] = list(events)

                log_fn(f"[{cid[:8]}] 完成 {total_scene_s:.1f}s 连续滚动规划（累计 {video_cursor_frames / fps:.1f}s 视频）")

            if completed_scenes == 0 or total_replans == 0:
                raise RuntimeError("所有选中场景均拉取或规划失败，未能生成视频")

            summary = {
                "num_scenes": completed_scenes,
                "total_replans": total_replans,
                "replan_hz": replan_hz,
                "video_duration_s": round((video_cursor_frames + 30) / float(fps), 1),
                "total_distance_m": round(total_distance_m, 1),
                "mean_ade_1s_m": round(sum(all_ade_1s) / len(all_ade_1s), 4) if all_ade_1s else 0.0,
                "mean_ade_3s_m": round(sum(all_ade_3s) / len(all_ade_3s), 4) if all_ade_3s else 0.0,
                "mean_ade_5s_m": round(sum(all_ade_5s) / len(all_ade_5s), 4) if all_ade_5s else 0.0,
                "action_oob_rate": round(sum(all_oob) / max(1, len(all_oob)), 4),
                "cot_active_rate": round(cot_active_count / max(1, total_replans), 4),
                "avg_replan_ms": round(sum(all_replan_ms) / max(1, len(all_replan_ms)), 1),
            }
            # Append 3.0s summary outro card
            outro = _render_summary_card(width, height, summary)
            for _ in range(30):
                encoder.write_frame(outro)

            prog_fn(98, "封装长视频", f"完成 H.264/WebM 封装 ({encoder.frames_written} 帧)...", None)
            ok = encoder.close()
            if not ok:
                raise RuntimeError("视频编码器未能生成有效输出文件")
            summary["video_size_mb"] = round(encoder.output_path.stat().st_size / (1024 * 1024), 2)
            with self._lock:
                j = self._jobs[job_id]
                j["video_file"] = encoder.output_path.name
                j["summary"] = summary
                j["events"] = events
            log_fn(
                f"长视频生成完毕: {encoder.output_path.name} ({summary['video_duration_s']}s, "
                f"{summary['video_size_mb']} MiB, ADE@5s={summary['mean_ade_5s_m']:.3f}m)"
            )
        except Exception:
            encoder.abort()
            raise

    def _execute_batch_eval(
        self,
        job_id: str,
        jdir: Path,
        cfg: Dict[str, Any],
        log_fn: Callable[[str], None],
        prog_fn: Callable[[int, str, str, Optional[str]], None],
        cancel_fn: Callable[[], None],
    ) -> None:
        clip_ids: List[str] = cfg["clip_ids"]
        t0_s = float(cfg["t0_s"])
        rows: List[Dict[str, Any]] = []
        by_maneuver: Dict[str, List[float]] = defaultdict(list)

        for idx, cid in enumerate(clip_ids):
            cancel_fn()
            pct = int(95 * idx / max(1, len(clip_ids)))
            prog_fn(pct, f"批量评测 {idx + 1}/{len(clip_ids)}", f"拉取并推理真实场景 {cid[:8]}...", None)
            t_tag = "" if abs(t0_s - 4.0) < 0.05 else f"_t{t0_s:.1f}s".replace(".", "p")
            local_name = f"ncore_{cid[:8]}{t_tag}"
            try:
                if not (self._vla_store.clips_dir / local_name / "meta.json").is_file():
                    self._vla_store._import_ncore_clip(
                        cid, t0_s, "", lambda _p, _m: None, include_rollout=False
                    )
                meta = self._vla_store.load_clip(local_name)
                t_inf = time.monotonic()
                resp = self._predict_trajectory({
                    "navigation_text": meta.get("nav_text", "Keep going straight"),
                    "camera_frames": meta["camera_frames"],
                    "ego_history_poses": meta["ego_history_poses"],
                    "num_samples": cfg["num_samples"],
                    "max_cot_tokens": cfg["max_cot_tokens"],
                    "diffusion_steps": cfg["diffusion_steps"],
                    "temperature": cfg["temperature"],
                    "top_p": cfg["top_p"],
                    "seed": 42 + idx * 100,
                })
                wall_ms = (time.monotonic() - t_inf) * 1000.0
                cands = resp.get("candidates") or []
                gt_poses = meta.get("ego_future_gt_poses") or []
                best_idx = 0
                best_cm = vla_eval.compute_candidate_metrics(cands[0].get("waypoints") or [], gt_poses, cands[0].get("sampled_actions") or [])
                for ci in range(1, len(cands)):
                    cm = vla_eval.compute_candidate_metrics(cands[ci].get("waypoints") or [], gt_poses, cands[ci].get("sampled_actions") or [])
                    if cm.get("ade_5s_m") is not None and (best_cm.get("ade_5s_m") is None or cm["ade_5s_m"] < best_cm["ade_5s_m"]):
                        best_idx, best_cm = ci, cm
                nav = str(meta.get("nav_text") or "Keep going straight")
                if best_cm.get("ade_5s_m") is not None:
                    by_maneuver[nav].append(float(best_cm["ade_5s_m"]))
                row = {
                    "clip_uuid": cid,
                    "clip_id": local_name,
                    "nav_text": nav,
                    "min_ade_1s_m": best_cm.get("ade_1s_m"),
                    "min_ade_3s_m": best_cm.get("ade_3s_m"),
                    "min_ade_5s_m": best_cm.get("ade_5s_m"),
                    "min_fde_5s_m": best_cm.get("fde_5s_m"),
                    "action_oob_rate": best_cm.get("action_oob_rate", 0.0),
                    "cot_text": (cands[best_idx].get("reasoning_text") or "").strip() or "<NOMINAL>",
                    "wall_ms": round(wall_ms, 1),
                }
                rows.append(row)
                log_fn(
                    f"[{idx + 1}/{len(clip_ids)}] {cid[:8]} ({nav}): "
                    f"minADE@5s={row['min_ade_5s_m']}m, FDE@5s={row['min_fde_5s_m']}m, {wall_ms:.0f}ms"
                )
                with self._lock:
                    self._jobs[job_id]["batch_clips"] = sorted(
                        rows, key=lambda r: float(r["min_ade_5s_m"] or -1.0), reverse=True
                    )
            except _JobCancelled:
                raise
            except Exception as exc:
                log_fn(f"[WARN] 场景 {cid[:8]} 评测跳过: {exc}")
                continue
        if not rows:
            raise RuntimeError("所有批量评测场景均失败，请检查网络连接")

        ade1 = [r["min_ade_1s_m"] for r in rows if isinstance(r.get("min_ade_1s_m"), (int, float))]
        ade3 = [r["min_ade_3s_m"] for r in rows if isinstance(r.get("min_ade_3s_m"), (int, float))]
        ade5 = [r["min_ade_5s_m"] for r in rows if isinstance(r.get("min_ade_5s_m"), (int, float))]
        fde5 = [r["min_fde_5s_m"] for r in rows if isinstance(r.get("min_fde_5s_m"), (int, float))]
        walls = [r["wall_ms"] for r in rows]
        std5 = math.sqrt(sum((v - sum(ade5) / len(ade5)) ** 2 for v in ade5) / max(1, len(ade5))) if ade5 else 0.0
        ci95 = 1.96 * std5 / math.sqrt(max(1, len(ade5))) if ade5 else 0.0

        breakdown = [
            {
                "maneuver": k,
                "count": len(vals),
                "mean_ade_5s_m": round(sum(vals) / len(vals), 4),
                "p50_ade_5s_m": round(eval_suites.percentile(vals, 50), 4),
                "p95_ade_5s_m": round(eval_suites.percentile(vals, 95), 4),
            }
            for k, vals in sorted(by_maneuver.items(), key=lambda kv: -len(kv[1]))
        ]
        summary = {
            "num_scenes": len(rows),
            "num_samples": cfg["num_samples"],
            "mean_ade_1s_m": round(sum(ade1) / len(ade1), 4) if ade1 else 0.0,
            "mean_ade_3s_m": round(sum(ade3) / len(ade3), 4) if ade3 else 0.0,
            "mean_ade_5s_m": round(sum(ade5) / len(ade5), 4) if ade5 else 0.0,
            "ade_5s_ci95_m": round(ci95, 4),
            "mean_fde_5s_m": round(sum(fde5) / len(fde5), 4) if fde5 else 0.0,
            "action_oob_rate": round(sum(r["action_oob_rate"] for r in rows) / max(1, len(rows)), 4),
            "cot_active_rate": round(sum(1 for r in rows if r["cot_text"] != "<NOMINAL>") / max(1, len(rows)), 4),
            "e2e_p50_ms": round(eval_suites.percentile(walls, 50), 1),
        }
        with self._lock:
            j = self._jobs[job_id]
            j["summary"] = summary
            j["maneuver_breakdown"] = breakdown
            j["batch_clips"] = sorted(rows, key=lambda r: float(r["min_ade_5s_m"] or -1.0), reverse=True)
        log_fn(
            f"大批量验证完成 ({len(rows)} 场景, K={cfg['num_samples']}): "
            f"minADE@5s={summary['mean_ade_5s_m']:.3f} ± {ci95:.3f} m"
        )
