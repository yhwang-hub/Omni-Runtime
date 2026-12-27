#!/usr/bin/env python3
"""Alpamayo-family VLA evaluation suite, ModelScope NCore real-driving importer, and overlay renderer.

Uses pure Python stdlib (+ Pillow + GStreamer) with HTTP Range + .itar CBOR index extraction to fetch
only the required 22 input frames + 64 front rollout frames + offline calibration/poses (~17.5 MB/clip)
from ModelScope nv-community/PhysicalAI-Autonomous-Vehicles-NCore without downloading 1 GB+ archives.
"""

from __future__ import annotations

import bisect
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import lzma
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import threading
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

import eval_suites

DEFAULT_VLA_DATA_DIR = Path.home() / ".cache" / "omni-runtime" / "eval_data" / "alpamayo_vla"
BUILTIN_SCENE_VERSION = 2
NCORE_SCENE_VERSION = 3
MODELSCOPE_NCORE_REPO = "nv-community/PhysicalAI-Autonomous-Vehicles-NCore"
MODELSCOPE_NCORE_TREE_API = (
    f"https://www.modelscope.cn/api/v1/datasets/{MODELSCOPE_NCORE_REPO}/repo/tree"
    "?Revision=master&Root=clips&PageSize=100&PageNumber=1"
)
MODELSCOPE_NCORE_FILE_BASE = (
    f"https://www.modelscope.cn/api/v1/datasets/{MODELSCOPE_NCORE_REPO}/repo"
    "?Revision=master&FilePath=clips"
)

# Official Alpamayo2-Edge 6-camera, 22-frame capture schedule:
# (camera_id, ncore_cam_name, relative offsets_us, synth_focal_px, synth_yaw_rad).
CAMERA_SCHEDULES: Tuple[Tuple[int, str, Tuple[int, ...], float, float], ...] = (
    (0, "camera_cross_left_120fov", (-1000000, -100000, 0), 360.0, 1.05),
    (1, "camera_front_wide_120fov", (-2000000, -1000000, -500000, -100000, 0), 360.0, 0.0),
    (2, "camera_cross_right_120fov", (-1000000, -100000, 0), 360.0, -1.05),
    (3, "camera_rear_left_70fov", (-1000000, -100000, 0), 360.0, 2.35),
    (5, "camera_rear_right_70fov", (-1000000, -100000, 0), 360.0, -2.35),
    (6, "camera_front_tele_30fov", (-2000000, -1000000, -500000, -100000, 0), 780.0, 0.0),
)

# Curated offline fallback clip UUIDs from ModelScope NCore.
DEFAULT_NCORE_CLIP_IDS: Tuple[str, ...] = (
    "000da9de-0ee5-465a-9a2d-e7e91d3016bb",
    "004c2001-5fc3-43b1-a4d8-bfb0bbb9fdc6",
    "007e4b12-d993-44af-9357-25edc7a474f8",
    "0095f4a5-36fe-46c3-9080-837ea6d5f3ae",
    "00b769dd-b4fa-4d88-ba4e-e6a230ff0c66",
)

# Built-in kinematic driving scenarios for zero-download smoke/regression validation.
BUILTIN_SCENARIOS: Tuple[Dict[str, Any], ...] = (
    {
        "clip_id": "builtin_straight_cruise",
        "title": "内置直道巡航 (8 m/s)",
        "nav_text": "Keep going straight",
        "speed_mps": 8.0,
        "accel_mps2": 0.0,
        "curvature_inv_m": 0.0,
    },
    {
        "clip_id": "builtin_right_turn_30m",
        "title": "内置缓右弯巡航 (6.5 m/s)",
        "nav_text": "Follow the gentle right curve",
        "speed_mps": 6.5,
        "accel_mps2": -0.1,
        "curvature_inv_m": -0.012,
    },
    {
        "clip_id": "builtin_urban_decel",
        "title": "内置直道缓减速 (8.5→5.6 m/s)",
        "nav_text": "Slow down and keep going straight",
        "speed_mps": 8.5,
        "accel_mps2": -0.45,
        "curvature_inv_m": 0.0,
    },
)

PredictTrajectoryFn = Callable[[Dict[str, Any]], Dict[str, Any]]
LogFn = Callable[[str], None]
CancelFn = Callable[[], None]


# ---------------------------------------------------------------------------
# Minimal Pure-Stdlib Remote .itar (Indexed Tar + XZ/CBOR) HTTP Range Reader
# ---------------------------------------------------------------------------

def _cbor_decode(buf: bytes, pos: int = 0) -> Tuple[Any, int]:
    b = buf[pos]
    pos += 1
    mt = b >> 5
    ai = b & 31
    if ai < 24:
        val = ai
    elif ai == 24:
        val = buf[pos]
        pos += 1
    elif ai == 25:
        val = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
    elif ai == 26:
        val = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
    elif ai == 27:
        val = struct.unpack_from(">Q", buf, pos)[0]
        pos += 8
    else:
        raise ValueError(f"Unsupported CBOR additional info: {ai}")
    if mt == 0:
        return val, pos
    if mt == 1:
        return -1 - val, pos
    if mt == 2:
        return buf[pos : pos + val], pos + val
    if mt == 3:
        return buf[pos : pos + val].decode("utf-8"), pos + val
    if mt == 4:
        arr = []
        for _ in range(val):
            item, pos = _cbor_decode(buf, pos)
            arr.append(item)
        return arr, pos
    if mt == 5:
        obj = {}
        for _ in range(val):
            k, pos = _cbor_decode(buf, pos)
            v, pos = _cbor_decode(buf, pos)
            obj[k] = v
        return obj, pos
    raise ValueError(f"Unsupported CBOR major type: {mt}")


def _http_range_get(url: str, start: int, end: int, timeout: float = 25.0) -> Tuple[bytes, int]:
    """Fetches inclusive byte range [start, end] with retries; returns (bytes, total_size or -1)."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Omni-Runtime/1.0", "Range": f"bytes={start}-{end}"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                cr = resp.headers.get("Content-Range") or ""
                total = int(cr.split("/")[-1]) if "/" in cr else -1
                return resp.read(), total
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(0.8 * attempt)
    raise RuntimeError(f"HTTP Range request failed for {url}: {last_exc}")


def _http_full_get(url: str, timeout: float = 30.0) -> bytes:
    """Fallback full GET for small non-LFS files whose gateway omits HTTP Content-Range."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Omni-Runtime/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(0.8 * attempt)
    raise RuntimeError(f"HTTP GET failed for {url}: {last_exc}")


class RemoteItarReader:
    """Reads individual entries from a remote .zarr.itar via HTTP Range (with non-LFS GET fallback)."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._buffer: Optional[bytes] = None
        _, total = _http_range_get(url, 0, 0)
        if total < 512:
            # Small non-LFS files on ModelScope Git gateway return 200 without Content-Range.
            self._buffer = _http_full_get(url)
            total = len(self._buffer)
        if total < 512:
            raise ValueError(f"Invalid remote .itar size ({total} B): {url}")
        ftr = self._read_slice(total - 512, total - 1)
        idx_pos = ftr.rfind(b"itar")
        if idx_pos < 0 or idx_pos + 24 > len(ftr):
            raise ValueError(f"Missing .itar footer magic in {url}")
        _, ver, index_offset, index_size = struct.unpack_from("<4sIQQ", ftr, idx_pos)
        if ver != 1 or index_size == 0 or index_offset + index_size > total:
            raise ValueError(f"Unsupported .itar index header (v={ver}, off={index_offset}, sz={index_size})")
        idx_raw = self._read_slice(index_offset, index_offset + index_size - 1)
        parsed, _ = _cbor_decode(lzma.decompress(idx_raw))
        self._index: Dict[str, Tuple[int, int]] = {
            str(k): (int(o), int(s))
            for k, o, s in zip(parsed["items"], parsed["offset_datas"], parsed["sizes"])
        }

    def _read_slice(self, start: int, end: int) -> bytes:
        if self._buffer is not None:
            return self._buffer[start : end + 1]
        data, _ = _http_range_get(self._url, start, end)
        return data

    @property
    def entries(self) -> Dict[str, Tuple[int, int]]:
        return self._index

    def read_entry(self, name: str) -> bytes:
        offset, size = self._index[name]
        if size <= 0:
            return b""
        return self._read_slice(offset, offset + size - 1)


# ---------------------------------------------------------------------------
# SE(3) Rigid Transform & Quaternion SLERP Helpers (Pure Stdlib)
# ---------------------------------------------------------------------------

def _mat4_inv(m: Sequence[Sequence[float]]) -> List[List[float]]:
    """Exact inverse of an SE(3) 4x4 rigid transform [R | t; 0 | 1]."""
    rt = [[float(m[c][r]) for c in range(3)] for r in range(3)]
    tx = -(rt[0][0] * m[0][3] + rt[0][1] * m[1][3] + rt[0][2] * m[2][3])
    ty = -(rt[1][0] * m[0][3] + rt[1][1] * m[1][3] + rt[1][2] * m[2][3])
    tz = -(rt[2][0] * m[0][3] + rt[2][1] * m[1][3] + rt[2][2] * m[2][3])
    return [
        [rt[0][0], rt[0][1], rt[0][2], tx],
        [rt[1][0], rt[1][1], rt[1][2], ty],
        [rt[2][0], rt[2][1], rt[2][2], tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat4_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> List[List[float]]:
    return [
        [sum(float(a[r][k]) * float(b[k][c]) for k in range(4)) for c in range(4)]
        for r in range(4)
    ]


def _mat3_to_quat(m: Sequence[Sequence[float]]) -> Tuple[float, float, float, float]:
    r00, r01, r02 = float(m[0][0]), float(m[0][1]), float(m[0][2])
    r10, r11, r12 = float(m[1][0]), float(m[1][1]), float(m[1][2])
    r20, r21, r22 = float(m[2][0]), float(m[2][1]), float(m[2][2])
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        qw, qx, qy, qz = (r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        qw, qx, qy, qz = (r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        qw, qx, qy, qz = (r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
    return (qw / norm, qx / norm, qy / norm, qz / norm)


def _quat_to_mat3(q: Tuple[float, float, float, float]) -> List[List[float]]:
    w, x, y, z = q
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _slerp(
    q0: Tuple[float, float, float, float], q1: Tuple[float, float, float, float], alpha: float
) -> Tuple[float, float, float, float]:
    dot = sum(a * b for a, b in zip(q0, q1))
    if dot < 0.0:
        q1 = (-q1[0], -q1[1], -q1[2], -q1[3])
        dot = -dot
    if dot > 0.9995:
        res = tuple(a + alpha * (b - a) for a, b in zip(q0, q1))
        n = math.sqrt(sum(v * v for v in res)) or 1.0
        return (res[0] / n, res[1] / n, res[2] / n, res[3] / n)
    theta = math.acos(max(-1.0, min(1.0, dot)))
    sin_t = math.sin(theta)
    w0 = math.sin((1.0 - alpha) * theta) / sin_t
    w1 = math.sin(alpha * theta) / sin_t
    return (
        w0 * q0[0] + w1 * q1[0],
        w0 * q0[1] + w1 * q1[1],
        w0 * q0[2] + w1 * q1[2],
        w0 * q0[3] + w1 * q1[3],
    )


def _interp_se3(
    timestamps_us: Sequence[int], poses: Sequence[Sequence[Sequence[float]]], target_us: int
) -> List[List[float]]:
    """Interpolates SE(3) rigid pose at target_us using linear translation + quaternion SLERP."""
    if target_us <= timestamps_us[0]:
        return [[float(v) for v in row] for row in poses[0]]
    if target_us >= timestamps_us[-1]:
        return [[float(v) for v in row] for row in poses[-1]]
    hi = bisect.bisect_left(timestamps_us, target_us)
    lo = max(0, hi - 1)
    t0, t1 = timestamps_us[lo], timestamps_us[hi]
    alpha = (target_us - t0) / max(1, t1 - t0)
    p0, p1 = poses[lo], poses[hi]
    r = _quat_to_mat3(_slerp(_mat3_to_quat(p0), _mat3_to_quat(p1), alpha))
    tx = (1.0 - alpha) * float(p0[0][3]) + alpha * float(p1[0][3])
    ty = (1.0 - alpha) * float(p0[1][3]) + alpha * float(p1[1][3])
    tz = (1.0 - alpha) * float(p0[2][3]) + alpha * float(p1[2][3])
    return [
        [r[0][0], r[0][1], r[0][2], tx],
        [r[1][0], r[1][1], r[1][2], ty],
        [r[2][0], r[2][1], r[2][2], tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat4_to_ego_pose(m: Sequence[Sequence[float]]) -> Dict[str, Any]:
    return {
        "xyz": [round(float(m[0][3]), 5), round(float(m[1][3]), 5), round(float(m[2][3]), 5)],
        "rot": [round(float(m[r][c]), 6) for r in range(3) for c in range(3)],
    }


def _ego_pose_to_mat4(pose: Dict[str, Any]) -> List[List[float]]:
    xyz = pose.get("xyz") or [0.0, 0.0, 0.0]
    rot = pose.get("rot") or [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    return [
        [float(rot[0]), float(rot[1]), float(rot[2]), float(xyz[0])],
        [float(rot[3]), float(rot[4]), float(rot[5]), float(xyz[1])],
        [float(rot[6]), float(rot[7]), float(rot[8]), float(xyz[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _infer_nav_text_from_gt(
    history_poses: Sequence[Dict[str, Any]], future_gt_poses: Sequence[Dict[str, Any]]
) -> str:
    """Derives a clean driving navigation instruction from 6.4s ground-truth ego motion."""
    if len(future_gt_poses) < 10 or len(history_poses) < 2:
        return "Keep going straight"
    end_xyz = future_gt_poses[-1]["xyz"]
    end_rot = future_gt_poses[-1]["rot"]
    dist_m = math.hypot(float(end_xyz[0]), float(end_xyz[1]))
    yaw_delta = math.atan2(float(end_rot[3]), float(end_rot[0]))
    v0 = math.hypot(
        float(history_poses[-1]["xyz"][0]) - float(history_poses[-2]["xyz"][0]),
        float(history_poses[-1]["xyz"][1]) - float(history_poses[-2]["xyz"][1]),
    ) / 0.1
    v_end = math.hypot(
        float(future_gt_poses[-1]["xyz"][0]) - float(future_gt_poses[-2]["xyz"][0]),
        float(future_gt_poses[-1]["xyz"][1]) - float(future_gt_poses[-2]["xyz"][1]),
    ) / 0.1
    if dist_m < 2.0 and v0 < 1.0:
        return "Stay stopped and wait"
    if yaw_delta > 0.35:
        return "Turn left ahead"
    if yaw_delta < -0.35:
        return "Turn right ahead"
    if float(end_xyz[1]) > 2.2:
        return "Change lane to the left"
    if float(end_xyz[1]) < -2.2:
        return "Change lane to the right"
    if v_end < v0 - 3.0:
        return "Slow down and keep going straight"
    return "Keep going straight"


# ---------------------------------------------------------------------------
# Unified 3D -> 2D Camera Projector (NCore f-theta wide-angle + Pinhole fallback)
# ---------------------------------------------------------------------------

class CameraProjector:
    """Projects t0 ego-frame 3D trajectories onto either real f-theta calibrated frames or synthetic views."""

    def __init__(self, calib: Dict[str, Any], out_width: int, out_height: int) -> None:
        self._model = str(calib.get("model") or "pinhole")
        self._out_w = float(out_width)
        self._out_h = float(out_height)
        self._is_ftheta = self._model == "ftheta" and bool(calib.get("T_cam_rig"))
        if self._is_ftheta:
            self._t_cam_rig = [[float(v) for v in row] for row in calib["T_cam_rig"]]
            self._orig_w = float(calib.get("orig_width", 1920.0))
            self._orig_h = float(calib.get("orig_height", 1080.0))
            pp = calib.get("principal_point") or [self._orig_w * 0.5, self._orig_h * 0.5]
            self._cx = float(pp[0])
            self._cy = float(pp[1])
            self._poly = [float(c) for c in (calib.get("angle_to_pixeldist_poly") or [0.0, 950.0])]
            cde = calib.get("linear_cde") or [1.0, 0.0, 0.0]
            self._c, self._d, self._e = float(cde[0]), float(cde[1]), float(cde[2])
            self._max_angle = float(calib.get("max_angle", 1.35))
            self._wheel_z_offset = float(calib.get("wheel_z_offset_m", -0.35))
        else:
            self._fx = float(calib.get("focal_x_px", 460.0))
            self._fy = float(calib.get("focal_y_px", 460.0))
            self._cx = float(calib.get("center_x_px", out_width * 0.5))
            self._cy = float(calib.get("center_y_px", out_height * 0.5))
            self._cam_h = float(calib.get("height_m", 1.55))

    def to_cam_point(
        self,
        pt_xyz: Sequence[float],
        ego_mat4_inv: Sequence[Sequence[float]],
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        ground_z_override: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        if self._is_ftheta:
            px = float(pt_xyz[0])
            py = float(pt_xyz[1])
            pz = (ground_z_override if ground_z_override is not None else float(pt_xyz[2])) + self._wheel_z_offset
            # p_rig_t = T_rig_t_from_t0 * p_t0
            rx = ego_mat4_inv[0][0] * px + ego_mat4_inv[0][1] * py + ego_mat4_inv[0][2] * pz + ego_mat4_inv[0][3]
            ry = ego_mat4_inv[1][0] * px + ego_mat4_inv[1][1] * py + ego_mat4_inv[1][2] * pz + ego_mat4_inv[1][3]
            rz = ego_mat4_inv[2][0] * px + ego_mat4_inv[2][1] * py + ego_mat4_inv[2][2] * pz + ego_mat4_inv[2][3]
            t = self._t_cam_rig
            xc = t[0][0] * rx + t[0][1] * ry + t[0][2] * rz + t[0][3]
            yc = t[1][0] * rx + t[1][1] * ry + t[1][2] * rz + t[1][3]
            zc = t[2][0] * rx + t[2][1] * ry + t[2][2] * rz + t[2][3]
            return (xc, yc, zc)
        cos_e = math.cos(ego_yaw)
        sin_e = math.sin(ego_yaw)
        dx = float(pt_xyz[0]) - ego_x
        dy = float(pt_xyz[1]) - ego_y
        z_cam = cos_e * dx + sin_e * dy
        x_cam = -(-sin_e * dx + cos_e * dy)
        return (x_cam, self._cam_h, z_cam)

    def project_cam_point(self, xc: float, yc: float, zc: float) -> Optional[Tuple[float, float]]:
        if zc <= 0.1:
            return None
        if self._is_ftheta:
            rho = math.hypot(xc, yc)
            theta = math.atan2(rho, zc)
            if theta > self._max_angle:
                return None
            # Horner evaluation of angle_to_pixeldist_poly
            r = 0.0
            for coeff in reversed(self._poly):
                r = r * theta + coeff
            if rho > 1e-9:
                dx = r * (xc / rho)
                dy = r * (yc / rho)
            else:
                dx, dy = 0.0, 0.0
            u_orig = self._cx + self._c * dx + self._d * dy
            v_orig = self._cy + self._e * dx + dy
            return (u_orig * (self._out_w / self._orig_w), v_orig * (self._out_h / self._orig_h))
        return (self._fx * (xc / zc) + self._cx, self._fy * (yc / zc) + self._cy)


def _clip_cam_segment_3d(
    p0: Tuple[float, float, float], p1: Tuple[float, float, float], z_near: float = 0.8
) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    x0, y0, z0 = p0
    x1, y1, z1 = p1
    if z0 < z_near and z1 < z_near:
        return None
    if z0 < z_near:
        t = (z_near - z0) / (z1 - z0)
        x0, y0, z0 = x0 + t * (x1 - x0), y0 + t * (y1 - y0), z_near
    elif z1 < z_near:
        t = (z_near - z0) / (z1 - z0)
        x1, y1, z1 = x0 + t * (x1 - x0), y0 + t * (y1 - y0), z_near
    return ((x0, y0, z0), (x1, y1, z1))


def _load_hud_font(size: int) -> Any:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def _yaw_rot(yaw_rad: float) -> List[float]:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    return [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]


def _integrate_constant_control(
    v0_mps: float, accel_mps2: float, curvature_inv_m: float, n_steps: int, dt_s: float = 0.1
) -> List[Dict[str, Any]]:
    poses: List[Dict[str, Any]] = []
    x = 0.0
    y = 0.0
    theta = 0.0
    v = v0_mps
    for _ in range(n_steps):
        v_next = max(0.0, v + accel_mps2 * dt_s)
        theta_next = theta + curvature_inv_m * (v * dt_s + 0.5 * accel_mps2 * dt_s * dt_s)
        x += 0.5 * dt_s * (v * math.cos(theta) + v_next * math.cos(theta_next))
        y += 0.5 * dt_s * (v * math.sin(theta) + v_next * math.sin(theta_next))
        v = v_next
        theta = theta_next
        poses.append({"xyz": [round(x, 5), round(y, 5), 0.0], "rot": _yaw_rot(theta)})
    return poses


def _road_centerline(arc_s_m: float, curvature_inv_m: float) -> Tuple[float, float, float]:
    """Exact world-frame road centerline pose (x, y, heading_rad) at arc length arc_s_m.
    Smoothly continuous across both s <= 0 (history) and s > 0 (future) with zero curvature jump."""
    if abs(curvature_inv_m) < 1e-7:
        return (arc_s_m, 0.0, 0.0)
    theta = curvature_inv_m * arc_s_m
    x = math.sin(theta) / curvature_inv_m
    y = (1.0 - math.cos(theta)) / curvature_inv_m
    return (x, y, theta)


def _clip_cam_segment(
    p0: Tuple[float, float], p1: Tuple[float, float], z_near: float = 0.8
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Clips a ground-plane camera-space segment (x_cam, z_cam) to z_cam >= z_near."""
    x0, z0 = p0
    x1, z1 = p1
    if z0 < z_near and z1 < z_near:
        return None
    if z0 < z_near:
        t = (z_near - z0) / (z1 - z0)
        x0 = x0 + t * (x1 - x0)
        z0 = z_near
    elif z1 < z_near:
        t = (z_near - z0) / (z1 - z0)
        x1 = x0 + t * (x1 - x0)
        z1 = z_near
    return ((x0, z0), (x1, z1))


def _render_road_image(
    width: int,
    height: int,
    focal_px: float,
    cam_yaw_rad: float,
    cam_x_m: float,
    cam_y_m: float = 0.0,
    curvature_inv_m: float = 0.0,
    road_s_anchor_m: float = 0.0,
) -> Image.Image:
    """Renders a world-consistent multi-lane road viewed from camera pose (cam_x_m, cam_y_m, cam_yaw_rad)."""
    img = Image.new("RGB", (width, height), (120, 165, 225))
    draw = ImageDraw.Draw(img)
    horizon_y = height // 2
    cx = width * 0.5
    cam_h = 1.55

    for py in range(0, horizon_y, 2):
        frac = py / max(1, horizon_y)
        col = (int(92 + 95 * frac), int(142 + 78 * frac), int(214 + 30 * frac))
        draw.rectangle([0, py, width, py + 2], fill=col)
    draw.rectangle([0, horizon_y, width, height], fill=(74, 108, 72))

    cos_y = math.cos(cam_yaw_rad)
    sin_y = math.sin(cam_yaw_rad)

    def _world_to_cam(wx: float, wy: float) -> Tuple[float, float]:
        dx = wx - cam_x_m
        dy = wy - cam_y_m
        z_cam = cos_y * dx + sin_y * dy
        x_cam = -(-sin_y * dx + cos_y * dy)
        return (x_cam, z_cam)

    def _cam_to_px(x_cam: float, z_cam: float) -> Tuple[float, float]:
        return (focal_px * (x_cam / z_cam) + cx, focal_px * (cam_h / z_cam) + horizon_y)

    def _road_cam(s_m: float, lateral_left_m: float) -> Tuple[float, float]:
        rx, ry, heading = _road_centerline(s_m, curvature_inv_m)
        nx = -math.sin(heading)
        ny = math.cos(heading)
        return _world_to_cam(rx + lateral_left_m * nx, ry + lateral_left_m * ny)

    # Render asphalt slices along exact road arc length (near-plane clipped so bottom edge never gaps).
    s_samples = [road_s_anchor_m + off for off in range(110, -44, -2)]
    for i in range(len(s_samples) - 1):
        s0 = s_samples[i]
        s1 = s_samples[i + 1]
        left_seg = _clip_cam_segment(_road_cam(s0, 5.4), _road_cam(s1, 5.4), z_near=0.8)
        right_seg = _clip_cam_segment(_road_cam(s0, -5.4), _road_cam(s1, -5.4), z_near=0.8)
        if left_seg and right_seg:
            p_fl = _cam_to_px(*left_seg[0])
            p_nl = _cam_to_px(*left_seg[1])
            p_fr = _cam_to_px(*right_seg[0])
            p_nr = _cam_to_px(*right_seg[1])
            dist = abs(s0 - road_s_anchor_m)
            shade = int(58 + 20 * max(0.0, 1.0 - dist / 120.0))
            draw.polygon([p_fl, p_fr, p_nr, p_nl], fill=(shade, shade + 3, shade + 8))
            draw.line([p_fl, p_nl], fill=(235, 235, 235), width=2)
            draw.line([p_fr, p_nr], fill=(235, 235, 235), width=2)

    # Dashed yellow lane dividers clipped smoothly against near plane (zero bottom popping/flicker).
    base_s = math.floor((road_s_anchor_m - 40.0) / 8.0) * 8.0
    for k in range(24):
        s0 = base_s + k * 8.0
        s1 = s0 + 3.0
        for lane_y in (-1.85, 1.85):
            seg = _clip_cam_segment(_road_cam(s0, lane_y), _road_cam(s1, lane_y), z_near=0.8)
            if seg:
                draw.line([_cam_to_px(*seg[0]), _cam_to_px(*seg[1])], fill=(240, 212, 85), width=3)
    return img


class VlaClipStore:
    """Manages local standardized VLA clips and on-demand ModelScope NCore real-driving imports."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self._base_dir = base_dir or DEFAULT_VLA_DATA_DIR
        self._clips_dir = self._base_dir / "clips"
        self._clips_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._download_state: Dict[str, Any] = {
            "active": False,
            "clip_id": "",
            "pct": 0,
            "message": "",
            "error": "",
        }
        self._remote_cache: Optional[List[str]] = None

    @property
    def clips_dir(self) -> Path:
        return self._clips_dir

    def download_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._download_state)

    def ensure_builtin_clips(self) -> List[Path]:
        """Lazily generates deterministic 6-camera/22-frame built-in clips if absent or outdated."""
        ready: List[Path] = []
        for sc in BUILTIN_SCENARIOS:
            cdir = self._clips_dir / sc["clip_id"]
            meta_path = cdir / "meta.json"
            if meta_path.is_file():
                try:
                    existing = json.loads(meta_path.read_text(encoding="utf-8"))
                    if int(existing.get("scene_version", 0)) >= BUILTIN_SCENE_VERSION:
                        ready.append(cdir)
                        continue
                except Exception:
                    pass
            inputs_dir = cdir / "inputs"
            inputs_dir.mkdir(parents=True, exist_ok=True)
            v0 = float(sc["speed_mps"])
            accel = float(sc["accel_mps2"])
            kappa = float(sc["curvature_inv_m"])
            history: List[Dict[str, Any]] = []
            for i in range(20):
                s_hist = -0.1 * (19 - i) * v0
                hx, hy, h_yaw = _road_centerline(s_hist, kappa)
                history.append({"xyz": [round(hx, 5), round(hy, 5), 0.0], "rot": _yaw_rot(h_yaw)})
            future_gt = _integrate_constant_control(v0, accel, kappa, 64, 0.1)
            t0_us = 4000000
            frames: List[Dict[str, Any]] = []
            for cam_id, _, offsets, focal_px, yaw_rad in CAMERA_SCHEDULES:
                for idx, off_us in enumerate(offsets):
                    rel_file = f"inputs/cam{cam_id}_{idx}.jpg"
                    s_off = (off_us / 1_000_000.0) * v0
                    cx_m, cy_m, c_hdg = _road_centerline(s_off, kappa)
                    img = _render_road_image(
                        512, 320, focal_px, c_hdg + yaw_rad, cx_m, cy_m, kappa, s_off
                    )
                    img.save(cdir / rel_file, format="JPEG", quality=92)
                    frames.append(
                        {
                            "camera_id": cam_id,
                            "timestamp_us": t0_us + off_us,
                            "image_path": rel_file,
                        }
                    )
            meta = {
                "scene_version": BUILTIN_SCENE_VERSION,
                "clip_id": sc["clip_id"],
                "title": sc["title"],
                "source": "builtin_kinematic",
                "has_real_video": False,
                "t0_us": t0_us,
                "nav_text": sc["nav_text"],
                "camera_frames": frames,
                "ego_history_poses": history,
                "ego_future_gt_poses": future_gt,
                "front_cam_calib": {
                    "model": "pinhole",
                    "focal_x_px": 460.0,
                    "focal_y_px": 460.0,
                    "center_x_px": 320.0,
                    "center_y_px": 180.0,
                    "height_m": 1.55,
                    "curvature_hint": kappa,
                },
            }
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            ready.append(cdir)
        return ready

    def list_local_clips(self) -> List[Dict[str, Any]]:
        self.ensure_builtin_clips()
        clips: List[Dict[str, Any]] = []
        for meta_path in sorted(self._clips_dir.glob("*/meta.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                cdir = meta_path.parent
                has_real = bool(meta.get("has_real_video")) or (cdir / "front_rollout" / "frame_000.jpg").is_file()
                clips.append(
                    {
                        "clip_id": meta.get("clip_id", cdir.name),
                        "title": meta.get("title") or meta.get("clip_id", cdir.name),
                        "source": meta.get("source", "local"),
                        "has_real_video": has_real,
                        "nav_text": meta.get("nav_text", ""),
                        "num_frames": len(meta.get("camera_frames", [])),
                        "has_gt": len(meta.get("ego_future_gt_poses", [])) >= 50,
                        "path": str(cdir),
                    }
                )
            except Exception:
                continue
        # Show real driving clips first so users immediately see imported real scenes.
        clips.sort(key=lambda c: (0 if c["has_real_video"] else 1, c["clip_id"]))
        return clips

    def list_modelscope_ncore_clips(self) -> List[Dict[str, Any]]:
        """Lists real driving clip UUIDs from ModelScope NCore dataset with offline fallback."""
        if self._remote_cache is None:
            try:
                req = urllib.request.Request(
                    MODELSCOPE_NCORE_TREE_API, headers={"User-Agent": "Omni-Runtime/1.0"}
                )
                with urllib.request.urlopen(req, timeout=6.0) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                files = (payload.get("Data") or {}).get("Files") or []
                ids = [str(f["Name"]) for f in files if f.get("Type") == "tree" and f.get("Name")]
                self._remote_cache = ids[:60] if ids else list(DEFAULT_NCORE_CLIP_IDS)
            except Exception:
                self._remote_cache = list(DEFAULT_NCORE_CLIP_IDS)

        ready_uuids = set()
        for meta_path in self._clips_dir.glob("ncore_*/meta.json"):
            try:
                m = json.loads(meta_path.read_text(encoding="utf-8"))
                if m.get("source_clip_uuid"):
                    ready_uuids.add(str(m["source_clip_uuid"]))
            except Exception:
                continue

        return [
            {
                "clip_id": cid,
                "repo": MODELSCOPE_NCORE_REPO,
                "clip_ready": cid in ready_uuids or (self._clips_dir / f"ncore_{cid[:8]}" / "meta.json").is_file(),
            }
            for cid in self._remote_cache
        ]

    def load_clip(self, clip_id: str) -> Dict[str, Any]:
        safe = re.sub(r"[^a-zA-Z0-9_.-]", "", clip_id)
        cdir = self._clips_dir / safe
        meta_path = cdir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"VLA clip not found: {safe}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        resolved_frames: List[Dict[str, Any]] = []
        for fr in meta.get("camera_frames", []):
            item = dict(fr)
            p = Path(str(item.get("image_path", "")))
            if not p.is_absolute():
                p = (cdir / p).resolve()
            item["image_path"] = str(p)
            resolved_frames.append(item)
        meta["camera_frames"] = resolved_frames
        meta["_clip_dir"] = str(cdir)
        meta["has_real_video"] = bool(meta.get("has_real_video")) or (cdir / "front_rollout" / "frame_000.jpg").is_file()
        return meta

    def start_modelscope_download(
        self, clip_id: str, t0_s: float = 4.0, nav_text: str = ""
    ) -> Dict[str, Any]:
        """Asynchronously imports a single real driving clip from ModelScope NCore via HTTP Range."""
        safe = re.sub(r"[^a-zA-Z0-9_-]", "", clip_id)
        if not safe:
            raise ValueError("Invalid clip_id")
        clamped_t0 = max(2.5, min(13.0, float(t0_s)))
        with self._lock:
            if self._download_state["active"]:
                raise RuntimeError(f"Another download is in progress: {self._download_state['clip_id']}")
            self._download_state = {
                "active": True,
                "clip_id": safe,
                "pct": 2,
                "message": f"正在读取 NCore 场景 {safe[:8]} 位姿与相机标定索引...",
                "error": "",
            }

        def _set_progress(pct: int, msg: str) -> None:
            with self._lock:
                self._download_state["pct"] = pct
                self._download_state["message"] = msg

        def _worker() -> None:
            try:
                out_dir = self._import_ncore_clip(safe, clamped_t0, nav_text.strip(), _set_progress)
                with self._lock:
                    self._download_state = {
                        "active": False,
                        "clip_id": safe,
                        "pct": 100,
                        "message": f"已导入真实路采场景 {out_dir.name} (t0={clamped_t0:.1f}s)",
                        "error": "",
                    }
            except Exception as exc:
                with self._lock:
                    self._download_state = {
                        "active": False,
                        "clip_id": safe,
                        "pct": 0,
                        "message": "NCore 场景导入失败",
                        "error": str(exc),
                    }

        threading.Thread(target=_worker, daemon=True).start()
        return self.download_status()

    def _import_ncore_clip(
        self,
        clip_uuid: str,
        t0_s: float,
        nav_override: str,
        progress_cb: Callable[[int, str], None],
        include_rollout: bool = True,
    ) -> Path:
        """Selectively fetches poses, f-theta calibration, 22 input JPEGs, and 64 front rollout JPEGs."""
        file_prefix = f"{MODELSCOPE_NCORE_FILE_BASE}/{clip_uuid}/pai_{clip_uuid}"

        # 1. Read poses & camera calibration (~170 KB via HTTP Range, skipping 8 MB cuboids).
        base_reader = RemoteItarReader(f"{file_prefix}.ncore4.zarr.itar")
        dp = json.loads(base_reader.read_entry("poses/default/dynamic_poses/.zattrs").decode("utf-8"))
        sp = json.loads(base_reader.read_entry("poses/default/static_poses/.zattrs").decode("utf-8"))
        fw_intr = json.loads(
            base_reader.read_entry("intrinsics/default/cameras/camera_front_wide_120fov/.zattrs").decode("utf-8")
        )

        rig_dyn = dp.get("('rig', 'world')")
        if not rig_dyn or len(rig_dyn.get("poses") or []) < 20:
            raise RuntimeError("Missing ('rig', 'world') dynamic poses in NCore clip")
        dyn_ts = [int(t) for t in rig_dyn["timestamps_us"]]
        dyn_poses = rig_dyn["poses"]

        t0_us = int(round(t0_s * 1_000_000))
        min_t0 = dyn_ts[0] + 2_100_000
        max_t0 = dyn_ts[-1] - 6_500_000
        if max_t0 < min_t0:
            raise RuntimeError("NCore clip duration is shorter than required 8.6s window")
        t0_us = max(min_t0, min(max_t0, t0_us))

        t_world_rig_t0_inv = _mat4_inv(_interp_se3(dyn_ts, dyn_poses, t0_us))
        history_poses = [
            _mat4_to_ego_pose(_mat4_mul(t_world_rig_t0_inv, _interp_se3(dyn_ts, dyn_poses, t0_us - (19 - i) * 100_000)))
            for i in range(20)
        ]
        future_gt_poses = [
            _mat4_to_ego_pose(_mat4_mul(t_world_rig_t0_inv, _interp_se3(dyn_ts, dyn_poses, t0_us + (i + 1) * 100_000)))
            for i in range(64)
        ]
        nav_text = nav_override if (nav_override and nav_override.lower() != "auto") else _infer_nav_text_from_gt(history_poses, future_gt_poses)

        fw_static = sp.get("('camera_front_wide_120fov', 'rig')") or {}
        t_rig_cam = fw_static.get("pose")
        if not t_rig_cam:
            raise RuntimeError("Missing front_wide static extrinsic pose in NCore clip")
        t_cam_rig = _mat4_inv(t_rig_cam)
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
            "T_cam_rig": [[float(v) for v in row] for row in t_cam_rig],
        }

        progress_cb(12, f"正在解析 6 相机帧索引 ({clip_uuid[:8]})...")

        # 2. Fetch the 6 lightweight (~13 KB each) camera .itar indices in parallel.
        cam_readers: Dict[int, Tuple[RemoteItarReader, List[int], Dict[int, str]]] = {}

        def _open_cam(entry: Tuple[int, str, Tuple[int, ...], float, float]) -> Tuple[int, RemoteItarReader, List[int], Dict[int, str]]:
            cid, cname = entry[0], entry[1]
            reader = RemoteItarReader(f"{file_prefix}.ncore4-{cname}.zarr.itar")
            ts_to_key: Dict[int, str] = {}
            prefix = f"cameras/{cname}/frames/"
            for k in reader.entries:
                if k.startswith(prefix) and k.endswith("/image/0"):
                    ts_str = k[len(prefix) : -len("/image/0")]
                    if ts_str.isdigit():
                        ts_to_key[int(ts_str)] = k
            if not ts_to_key:
                raise RuntimeError(f"No JPEG frames found in {cname}")
            return cid, reader, sorted(ts_to_key.keys()), ts_to_key

        with ThreadPoolExecutor(max_workers=6) as pool:
            for cid, reader, ts_sorted, ts_map in pool.map(_open_cam, CAMERA_SCHEDULES):
                cam_readers[cid] = (reader, ts_sorted, ts_map)

        def _nearest_ts(ts_sorted: Sequence[int], target: int) -> int:
            idx = bisect.bisect_left(ts_sorted, target)
            if idx <= 0:
                return ts_sorted[0]
            if idx >= len(ts_sorted):
                return ts_sorted[-1]
            before, after = ts_sorted[idx - 1], ts_sorted[idx]
            return before if abs(target - before) <= abs(after - target) else after

        t_tag = "" if abs(t0_us / 1_000_000.0 - 4.0) < 0.05 else f"_t{t0_us / 1_000_000.0:.1f}s".replace(".", "p")
        clip_name = f"ncore_{clip_uuid[:8]}{t_tag}"
        cdir = self._clips_dir / clip_name
        (cdir / "inputs").mkdir(parents=True, exist_ok=True)
        (cdir / "front_rollout").mkdir(parents=True, exist_ok=True)

        # 3. Build exact fetch plan: 22 multi-camera input JPEGs + 64 front_wide rollout JPEGs.
        fetch_tasks: List[Tuple[RemoteItarReader, str, Path]] = []
        camera_frames: List[Dict[str, Any]] = []
        for cam_id, _, offsets, _, _ in CAMERA_SCHEDULES:
            reader, ts_sorted, ts_map = cam_readers[cam_id]
            for idx, off_us in enumerate(offsets):
                matched_ts = _nearest_ts(ts_sorted, t0_us + off_us)
                rel_file = f"inputs/cam{cam_id}_{idx}.jpg"
                fetch_tasks.append((reader, ts_map[matched_ts], cdir / rel_file))
                camera_frames.append(
                    {"camera_id": cam_id, "timestamp_us": matched_ts, "image_path": rel_file}
                )

        fw_reader, fw_ts_sorted, fw_ts_map = cam_readers[1]
        rollout_timestamps_us: List[int] = []
        if include_rollout:
            for step in range(64):
                matched_ts = _nearest_ts(fw_ts_sorted, t0_us + (step + 1) * 100_000)
                rollout_timestamps_us.append(matched_ts)
                fetch_tasks.append((fw_reader, fw_ts_map[matched_ts], cdir / f"front_rollout/frame_{step:03d}.jpg"))

        # 4. Download the 86 exact JPEG byte ranges concurrently (~17.5 MB total).
        total_bytes = 0
        done_count = 0
        total_tasks = len(fetch_tasks)

        def _fetch_one(task: Tuple[RemoteItarReader, str, Path]) -> int:
            reader, key, dst = task
            raw = reader.read_entry(key)
            dst.write_bytes(raw)
            return len(raw)

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_fetch_one, t) for t in fetch_tasks]
            for fut in as_completed(futs):
                total_bytes += fut.result()
                done_count += 1
                if done_count == total_tasks or done_count % 6 == 0:
                    pct = 15 + int(82 * done_count / total_tasks)
                    progress_cb(
                        pct,
                        f"拉取真实相机帧 {done_count}/{total_tasks} ({total_bytes / (1024 * 1024):.1f} MiB)...",
                    )

        meta = {
            "scene_version": NCORE_SCENE_VERSION,
            "clip_id": clip_name,
            "source_clip_uuid": clip_uuid,
            "title": f"NCore 真实路采 {clip_uuid[:8]} (t={t0_us / 1_000_000.0:.1f}s)",
            "source": "modelscope_ncore",
            "has_real_video": include_rollout,
            "t0_us": t0_us,
            "nav_text": nav_text,
            "camera_frames": camera_frames,
            "ego_history_poses": history_poses,
            "ego_future_gt_poses": future_gt_poses,
            "rollout_timestamps_us": rollout_timestamps_us,
            "front_cam_calib": front_cam_calib,
        }
        (cdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return cdir

    def ensure_ncore_rollout(
        self, clip_meta: Dict[str, Any], log_fn: Optional[LogFn] = None
    ) -> bool:
        """Backfills the 64 front_wide rollout JPEGs for a batch-imported NCore clip on demand."""
        cdir = Path(str(clip_meta.get("_clip_dir", "")))
        rollout_dir = cdir / "front_rollout"
        if (rollout_dir / "frame_000.jpg").is_file():
            clip_meta["has_real_video"] = True
            return True
        if clip_meta.get("source") != "modelscope_ncore":
            return False
        clip_uuid = str(clip_meta.get("source_clip_uuid") or "")
        t0_us = int(clip_meta.get("t0_us") or 0)
        if not clip_uuid or t0_us <= 0:
            return False

        cname = "camera_front_wide_120fov"
        url = f"{MODELSCOPE_NCORE_FILE_BASE}/{clip_uuid}/pai_{clip_uuid}.ncore4-{cname}.zarr.itar"
        if log_fn is not None:
            log_fn(
                f"[VLA] 场景 {clip_meta.get('clip_id', clip_uuid[:8])} 缺少真实前视回放帧，"
                "正在按需补拉 64 帧 front_rollout..."
            )
        reader = RemoteItarReader(url)
        prefix = f"cameras/{cname}/frames/"
        ts_to_key: Dict[int, str] = {}
        for k in reader.entries:
            if k.startswith(prefix) and k.endswith("/image/0"):
                ts_str = k[len(prefix) : -len("/image/0")]
                if ts_str.isdigit():
                    ts_to_key[int(ts_str)] = k
        if not ts_to_key:
            return False
        ts_sorted = sorted(ts_to_key.keys())

        def _nearest_ts(target: int) -> int:
            idx = bisect.bisect_left(ts_sorted, target)
            if idx <= 0:
                return ts_sorted[0]
            if idx >= len(ts_sorted):
                return ts_sorted[-1]
            before, after = ts_sorted[idx - 1], ts_sorted[idx]
            return before if abs(target - before) <= abs(after - target) else after

        rollout_dir.mkdir(parents=True, exist_ok=True)
        tasks: List[Tuple[str, Path]] = []
        rollout_ts: List[int] = []
        for step in range(64):
            matched_ts = _nearest_ts(t0_us + (step + 1) * 100_000)
            rollout_ts.append(matched_ts)
            tasks.append((ts_to_key[matched_ts], rollout_dir / f"frame_{step:03d}.jpg"))

        def _fetch_one(item: Tuple[str, Path]) -> int:
            key, dst = item
            raw = reader.read_entry(key)
            dst.write_bytes(raw)
            return len(raw)

        total_bytes = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            for sz in pool.map(_fetch_one, tasks):
                total_bytes += sz

        clip_meta["has_real_video"] = True
        clip_meta["rollout_timestamps_us"] = rollout_ts
        meta_path = cdir / "meta.json"
        if meta_path.is_file():
            disk_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            disk_meta["has_real_video"] = True
            disk_meta["rollout_timestamps_us"] = rollout_ts
            meta_path.write_text(json.dumps(disk_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if log_fn is not None:
            log_fn(
                f"[VLA] 已补齐 {clip_meta.get('clip_id', clip_uuid[:8])} 的 64 帧真实前视回放 "
                f"({total_bytes / (1024 * 1024):.1f} MiB)"
            )
        return True


# ---------------------------------------------------------------------------
# Trajectory Metrics
# ---------------------------------------------------------------------------

def _l2_xy(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def compute_candidate_metrics(
    pred_waypoints: Sequence[Sequence[float]],
    gt_poses: Sequence[Dict[str, Any]],
    sampled_actions: Sequence[float],
) -> Dict[str, Any]:
    """Computes open-loop ADE/FDE at 1s/3s/5s/6.4s and physical action-bound diagnostics."""
    n = min(len(pred_waypoints), len(gt_poses))
    dists = [_l2_xy(pred_waypoints[i], gt_poses[i]["xyz"]) for i in range(n)]

    def _ade(steps: int) -> Optional[float]:
        k = min(steps, n)
        return round(sum(dists[:k]) / k, 4) if k > 0 else None

    def _fde(steps: int) -> Optional[float]:
        k = min(steps, n)
        return round(dists[k - 1], 4) if k > 0 else None

    # Action denormalization check (Alpamayo2-Edge Unicycle bounds: accel in [-9.8, 9.8], kappa in [-0.33, 0.33]).
    accel_mean, accel_std = 0.029026947, 0.68104267
    kappa_mean, kappa_std = 0.0002692168, 0.02614828
    oob_steps = 0
    total_action_steps = len(sampled_actions) // 2
    for i in range(total_action_steps):
        a_val = float(sampled_actions[i * 2]) * accel_std + accel_mean
        k_val = float(sampled_actions[i * 2 + 1]) * kappa_std + kappa_mean
        if abs(a_val) > 9.8 or abs(k_val) > 0.33:
            oob_steps += 1

    return {
        "ade_1s_m": _ade(10),
        "ade_3s_m": _ade(30),
        "ade_5s_m": _ade(50),
        "ade_6_4s_m": _ade(64),
        "fde_5s_m": _fde(50),
        "fde_6_4s_m": _fde(64),
        "action_oob_rate": round(oob_steps / max(1, total_action_steps), 4),
    }


# ---------------------------------------------------------------------------
# Browser-Playable WebM Trajectory Overlay Video Renderer
# ---------------------------------------------------------------------------

def render_vla_overlay_media(
    webp_path: Path,
    webm_path: Path,
    clip_meta: Dict[str, Any],
    candidates: Sequence[Dict[str, Any]],
    best_idx: int,
    min_ade_5s_m: Optional[float],
) -> Tuple[bool, bool]:
    """Renders 64-frame (6.4s @ 10 FPS) GT + predicted trajectory overlay as Animated WebP (universal
    in-browser/VS Code Electron playback) and optional VP8 WebM video for download."""
    if not candidates:
        return False, False
    best_wps = candidates[best_idx].get("waypoints") or []
    if not best_wps:
        return False, False
    gt_poses = clip_meta.get("ego_future_gt_poses") or []
    hist_poses = clip_meta.get("ego_history_poses") or []
    calib = clip_meta.get("front_cam_calib") or {}
    fx = float(calib.get("focal_x_px", 460.0))
    kappa_hint = float(calib.get("curvature_hint", 0.0))
    width, height, fps = 640, 360, 10
    clip_dir = Path(clip_meta.get("_clip_dir", ""))
    rollout_dir = clip_dir / "front_rollout"
    has_real_rollout = (rollout_dir / "frame_000.jpg").is_file()
    static_t0_path = clip_dir / "inputs" / "cam1_4.jpg"
    has_static_real_t0 = (
        not has_real_rollout
        and str(calib.get("model") or "") == "ftheta"
        and static_t0_path.is_file()
    )
    has_real_bg = has_real_rollout or has_static_real_t0
    static_t0_img = (
        Image.open(static_t0_path).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        if has_static_real_t0
        else None
    )
    # Never pair real f-theta calibration with a synthetic straight road background.
    proj_calib = (
        calib
        if has_real_bg
        else {
            "model": "pinhole",
            "focal_x_px": fx,
            "focal_y_px": fx,
            "center_x_px": width * 0.5,
            "center_y_px": height * 0.5,
            "height_m": float(calib.get("height_m", 1.55)),
        }
    )
    projector = CameraProjector(proj_calib, width, height)
    webp_path.parent.mkdir(parents=True, exist_ok=True)

    # Compute BEV bounds covering ALL history poses (negative X), GT, and every candidate (zero clipping).
    all_x: List[float] = [0.0]
    all_y: List[float] = [0.0]
    for hp in hist_poses:
        all_x.append(float(hp["xyz"][0]))
        all_y.append(float(hp["xyz"][1]))
    for gp in gt_poses:
        all_x.append(float(gp["xyz"][0]))
        all_y.append(float(gp["xyz"][1]))
    for c in candidates:
        for wp in c.get("waypoints") or []:
            all_x.append(float(wp[0]))
            all_y.append(float(wp[1]))

    min_x = min(min(all_x) - 2.0, -5.0)
    max_x = max(max(all_x) + 4.0, 25.0)
    max_abs_y = max(max(abs(y) for y in all_y) + 4.0, 10.0)

    # Place BEV compactly in the sky region (y = 8..164, strictly above horizon y = 180).
    bev_size = 156
    bev_x0 = width - bev_size - 10
    bev_y0 = 8
    pad_px = 14
    usable = bev_size - 2 * pad_px
    px_per_m = min(usable / max(1.0, max_x - min_x), usable / max(1.0, 2.0 * max_abs_y))
    orig_u = bev_x0 + bev_size * 0.5
    orig_v = bev_y0 + bev_size - pad_px + min_x * px_per_m

    hud_font = _load_hud_font(12)
    bev_font = _load_hud_font(10)

    def _to_bev(wx: float, wy: float) -> Tuple[int, int]:
        u = max(bev_x0 + 2, min(bev_x0 + bev_size - 3, int(round(orig_u - wy * px_per_m))))
        v = max(bev_y0 + 2, min(bev_y0 + bev_size - 3, int(round(orig_v - wx * px_per_m))))
        return (u, v)

    def _ground_z(abs_idx: int) -> Optional[float]:
        if not has_real_bg or not gt_poses:
            return None
        return float(gt_poses[min(abs_idx, len(gt_poses) - 1)]["xyz"][2])

    def _draw_clipped_3d_polyline(
        draw_ctx: Any,
        pts: Sequence[Sequence[float]],
        start_abs_idx: int,
        ego_mat4_inv: Sequence[Sequence[float]],
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        color: Tuple[int, int, int, int],
        line_width: int,
        use_gt_ground_z: bool = False,
    ) -> None:
        cam_pts: List[Tuple[float, float, float]] = [
            projector.to_cam_point(
                p,
                ego_mat4_inv,
                ego_x,
                ego_y,
                ego_yaw,
                ground_z_override=_ground_z(start_abs_idx + rel_i) if use_gt_ground_z else None,
            )
            for rel_i, p in enumerate(pts)
        ]
        for i in range(len(cam_pts) - 1):
            seg = _clip_cam_segment_3d(cam_pts[i], cam_pts[i + 1], z_near=0.8)
            if not seg:
                continue
            p0 = projector.project_cam_point(*seg[0])
            p1 = projector.project_cam_point(*seg[1])
            if p0 and p1:
                draw_ctx.line([p0, p1], fill=color, width=line_width)

    def _project_world_anchored_dots(
        pts: Sequence[Sequence[float]],
        start_abs_idx: int,
        ego_mat4_inv: Sequence[Sequence[float]],
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
    ) -> List[Tuple[int, int, int]]:
        out: List[Tuple[int, int, int]] = []
        for rel_i, p in enumerate(pts):
            abs_i = start_abs_idx + rel_i
            if (abs_i + 1) % 5 != 0:
                continue
            xc, yc, zc = projector.to_cam_point(
                p, ego_mat4_inv, ego_x, ego_y, ego_yaw, ground_z_override=_ground_z(abs_i)
            )
            if zc < 1.0:
                continue
            px = projector.project_cam_point(xc, yc, zc)
            if not px:
                continue
            u, v = int(round(px[0])), int(round(px[1]))
            if 0 <= u < width and 0 <= v < height:
                out.append((abs_i, u, v))
        return out

    # Precompute rollout camera poses (SE(3) inverse + planar yaw + arc length).
    n_steps = len(best_wps)
    cam_poses: List[Tuple[List[List[float]], float, float, float, float]] = []
    arc_s = 0.0
    prev_x = 0.0
    prev_y = 0.0
    for s_idx in range(n_steps):
        if s_idx < len(gt_poses):
            pose_dict = gt_poses[s_idx]
            ex = float(pose_dict["xyz"][0])
            ey = float(pose_dict["xyz"][1])
            rot = pose_dict.get("rot") or [1, 0, 0, 0, 1, 0, 0, 0, 1]
            eyaw = math.atan2(float(rot[3]), float(rot[0]))
            mat_inv = _mat4_inv(_ego_pose_to_mat4(pose_dict))
        else:
            ex = float(best_wps[s_idx][0])
            ey = float(best_wps[s_idx][1])
            if s_idx + 1 < n_steps:
                eyaw = math.atan2(float(best_wps[s_idx + 1][1]) - ey, float(best_wps[s_idx + 1][0]) - ex)
            elif s_idx > 0:
                eyaw = math.atan2(ey - float(best_wps[s_idx - 1][1]), ex - float(best_wps[s_idx - 1][0]))
            else:
                eyaw = 0.0
            mat_inv = _mat4_inv(_ego_pose_to_mat4({"xyz": [ex, ey, 0.0], "rot": _yaw_rot(eyaw)}))
        arc_s += math.hypot(ex - prev_x, ey - prev_y)
        prev_x, prev_y = ex, ey
        cam_poses.append((mat_inv, ex, ey, eyaw, arc_s))

    # Real recorded rollout plays all 64 frames continuously; static t0 holds camera at t0 origin.
    identity_mat4 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    max_cam_step = n_steps - 1 if has_real_rollout else max(0, n_steps - 12)
    frames: List[Image.Image] = []
    for step in range(n_steps):
        if has_static_real_t0 and static_t0_img is not None:
            cam_step = 0
            ego_mat4_inv, ego_x, ego_y, ego_yaw, rollout_arc_s = (identity_mat4, 0.0, 0.0, 0.0, 0.0)
            frame = static_t0_img.copy()
        else:
            cam_step = min(step, max_cam_step)
            ego_mat4_inv, ego_x, ego_y, ego_yaw, rollout_arc_s = cam_poses[cam_step]
            real_frame = rollout_dir / f"frame_{cam_step:03d}.jpg"
            if real_frame.is_file():
                frame = Image.open(real_frame).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
            else:
                frame = _render_road_image(
                    width, height, fx, ego_yaw, ego_x, ego_y, kappa_hint, rollout_arc_s
                )
        draw = ImageDraw.Draw(frame, "RGBA")

        # 1. Near-plane clipped 3D trajectories (start at cam_step - 1 so lines anchor to vehicle hood).
        slice_start = max(0, cam_step - 1)
        if gt_poses:
            _draw_clipped_3d_polyline(
                draw,
                [p["xyz"] for p in gt_poses[slice_start:]],
                slice_start,
                ego_mat4_inv,
                ego_x,
                ego_y,
                ego_yaw,
                (65, 165, 255, 240),
                5 if has_real_bg else 4,
                use_gt_ground_z=False,
            )
        for idx, cand in enumerate(candidates):
            if idx == best_idx:
                continue
            _draw_clipped_3d_polyline(
                draw,
                (cand.get("waypoints") or [])[slice_start:],
                slice_start,
                ego_mat4_inv,
                ego_x,
                ego_y,
                ego_yaw,
                (80, 230, 240, 130),
                2,
                use_gt_ground_z=has_real_bg,
            )
        # Soft outer glow + crisp center line so predicted path stands out cleanly over bright real asphalt.
        if has_real_bg:
            _draw_clipped_3d_polyline(
                draw,
                best_wps[slice_start:],
                slice_start,
                ego_mat4_inv,
                ego_x,
                ego_y,
                ego_yaw,
                (16, 180, 100, 110),
                10,
                use_gt_ground_z=True,
            )
        _draw_clipped_3d_polyline(
            draw,
            best_wps[slice_start:],
            slice_start,
            ego_mat4_inv,
            ego_x,
            ego_y,
            ego_yaw,
            (35, 245, 150, 255),
            4,
            use_gt_ground_z=has_real_bg,
        )
        # World-anchored 0.5s milestone markers (never jump/flicker as camera advances).
        for _, u, v in _project_world_anchored_dots(
            best_wps[cam_step:], cam_step, ego_mat4_inv, ego_x, ego_y, ego_yaw
        ):
            draw.ellipse([u - 4, v - 4, u + 4, v + 4], fill=(255, 105, 30, 255), outline=(255, 255, 255, 255))
        if has_static_real_t0:
            xc, yc, zc = projector.to_cam_point(
                best_wps[step], ego_mat4_inv, ego_x, ego_y, ego_yaw, ground_z_override=_ground_z(step)
            )
            if zc >= 1.0:
                cur_px = projector.project_cam_point(xc, yc, zc)
                if cur_px and 0 <= cur_px[0] < width and 0 <= cur_px[1] < height:
                    cu, cv = int(round(cur_px[0])), int(round(cur_px[1]))
                    draw.ellipse(
                        [cu - 6, cv - 6, cu + 6, cv + 6],
                        fill=(255, 235, 65, 255),
                        outline=(20, 40, 25, 255),
                    )

        # 2. Upgraded BEV inset (full history + 10m metric grid + dual synchronized GT & Pred markers).
        draw.rectangle(
            [bev_x0, bev_y0, bev_x0 + bev_size, bev_y0 + bev_size],
            fill=(14, 20, 32, 220),
            outline=(190, 202, 220, 255),
        )
        # Subtle 10m longitudinal & lateral metric grid.
        for gx_m in range(0, int(max_x) + 1, 10):
            _, gv = _to_bev(float(gx_m), 0.0)
            if bev_y0 + 8 < gv < bev_y0 + bev_size - 8:
                draw.line([(bev_x0 + 3, gv), (bev_x0 + bev_size - 3, gv)], fill=(55, 70, 95, 120), width=1)
                if gx_m > 0:
                    draw.text((bev_x0 + 5, gv - 11), f"{gx_m}m", fill=(140, 160, 190, 210), font=bev_font)
        for gy_m in (-20, -10, 0, 10, 20):
            gu, _ = _to_bev(0.0, float(gy_m))
            if bev_x0 + 6 < gu < bev_x0 + bev_size - 6:
                draw.line([(gu, bev_y0 + 3), (gu, bev_y0 + bev_size - 3)], fill=(55, 70, 95, 100), width=1)

        if len(hist_poses) >= 2:
            draw.line([_to_bev(p["xyz"][0], p["xyz"][1]) for p in hist_poses], fill=(125, 160, 225, 210), width=2)
        if len(gt_poses) >= 2:
            draw.line([_to_bev(p["xyz"][0], p["xyz"][1]) for p in gt_poses], fill=(75, 165, 255, 255), width=3)
        for idx, cand in enumerate(candidates):
            if idx == best_idx:
                continue
            wps = cand.get("waypoints") or []
            if len(wps) >= 2:
                draw.line([_to_bev(w[0], w[1]) for w in wps], fill=(80, 230, 240, 120), width=1)
        if len(best_wps) >= 2:
            draw.line([_to_bev(w[0], w[1]) for w in best_wps], fill=(35, 240, 150, 255), width=3)

        # Synchronized t-step GT vs Pred markers + error connector in BEV.
        pred_cur = best_wps[step]
        pu, pv = _to_bev(float(pred_cur[0]), float(pred_cur[1]))
        inst_err_m: Optional[float] = None
        if step < len(gt_poses):
            gt_cur = gt_poses[step]["xyz"]
            gu, gv = _to_bev(float(gt_cur[0]), float(gt_cur[1]))
            inst_err_m = _l2_xy(pred_cur, gt_cur)
            if inst_err_m > 0.2:
                draw.line([(gu, gv), (pu, pv)], fill=(255, 90, 90, 230), width=2)
            draw.ellipse([gu - 4, gv - 4, gu + 4, gv + 4], fill=(75, 165, 255, 255), outline=(255, 255, 255, 255))
        draw.ellipse([pu - 4, pv - 4, pu + 4, pv + 4], fill=(255, 235, 65, 255), outline=(20, 40, 25, 255))

        # 3. Crisp 2-line dynamic HUD with color-coded legend swatches.
        hud_right = bev_x0 - 10
        draw.rectangle([8, 8, hud_right, 52], fill=(12, 17, 28, 210), outline=(70, 88, 118, 190))
        err_part = f"err(t)={inst_err_m:.2f}m" if inst_err_m is not None else "No GT"
        ade_part = f"minADE@5s={min_ade_5s_m:.2f}m" if min_ade_5s_m is not None else ""
        line1 = f"{clip_meta.get('clip_id', '')} | t={step * 0.1:.1f}s/6.4s | {err_part} {ade_part}".strip()
        draw.text((14, 12), line1, fill=(242, 246, 255, 255), font=hud_font)

        nav_short = str(clip_meta.get("nav_text", ""))[:32]
        draw.text((14, 31), f"Nav: {nav_short}", fill=(185, 200, 224, 255), font=hud_font)
        # Legend swatches aligned to right side of HUD bar.
        lx = hud_right - 178
        for col_rgba, label in (
            ((75, 165, 255, 255), "GT"),
            ((35, 240, 150, 255), "Pred"),
            ((80, 230, 240, 200), "Cand"),
        ):
            draw.rectangle([lx, 34, lx + 9, 43], fill=col_rgba)
            draw.text((lx + 12, 31), label, fill=(225, 232, 245, 255), font=hud_font)
            lx += 58 if label != "GT" else 42
        frames.append(frame)

    webp_ok = False
    try:
        frames[0].save(
            webp_path,
            format="WEBP",
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / fps),
            loop=0,
            quality=82,
            method=0,
        )
        webp_ok = webp_path.is_file() and webp_path.stat().st_size > 1024
    except Exception:
        webp_ok = False

    webm_ok = False
    gst_cmd = [
        "gst-launch-1.0", "-q", "fdsrc", "!",
        "rawvideoparse", f"width={width}", f"height={height}", "format=rgb", f"framerate={fps}/1", "!",
        "videoconvert", "!", "vp8enc", "deadline=1", "cpu-used=8", "target-bitrate=1200000", "!",
        "webmmux", "!", "filesink", f"location={webm_path}",
    ]
    try:
        proc = subprocess.Popen(
            gst_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait(timeout=30.0)
        webm_ok = proc.returncode == 0 and webm_path.is_file() and webm_path.stat().st_size > 1024
    except Exception:
        webm_ok = False

    return webp_ok, webm_ok


def extract_webp_frame_jpeg(webp_path: Path, frame_idx: int) -> Optional[bytes]:
    """Extracts a single frame from a rendered animated WebP as JPEG for synchronized scrubbing."""
    import io

    if not webp_path.is_file() or webp_path.suffix != ".webp":
        return None
    try:
        with Image.open(webp_path) as im:
            n_frames = max(1, int(getattr(im, "n_frames", 1)))
            im.seek(max(0, min(n_frames - 1, frame_idx)))
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="JPEG", quality=86)
            return buf.getvalue()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# End-to-End VLA Open-Loop Evaluation Runner
# ---------------------------------------------------------------------------

def run_vla_openloop_eval(
    predict_fn: PredictTrajectoryFn,
    clip_store: VlaClipStore,
    clip_ids: Sequence[str],
    num_samples: int,
    diffusion_steps: int,
    temperature: float,
    top_p: float,
    max_cot_tokens: int,
    render_video: bool,
    videos_dir: Path,
    log_fn: LogFn,
    cancel_fn: CancelFn,
    on_clip_done: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """Runs multi-clip open-loop VLA trajectory evaluation and returns structured metrics."""
    available = clip_store.list_local_clips()
    if clip_ids:
        selected = [cid for cid in clip_ids]
    else:
        selected = [c["clip_id"] for c in available]
    if not selected:
        raise RuntimeError("No local VLA evaluation clips available")

    clip_results: List[Dict[str, Any]] = []
    vision_ms_all: List[float] = []
    prefill_ms_all: List[float] = []
    prefill_tps_all: List[float] = []
    decode_tps_all: List[float] = []
    expert_ms_all: List[float] = []
    e2e_ms_all: List[float] = []
    peak_vram_gb = 0.0
    anchor_hits = 0
    total_candidates = 0

    for idx, cid in enumerate(selected):
        cancel_fn()
        meta = clip_store.load_clip(cid)
        log_fn(
            f"[VLA {idx + 1}/{len(selected)}] 评测场景 {cid} "
            f"(nav='{meta.get('nav_text', '')}', K={num_samples}, steps={diffusion_steps})..."
        )
        t_wall = time.monotonic()
        resp = predict_fn(
            {
                "navigation_text": meta.get("nav_text", "Keep going straight"),
                "camera_frames": meta["camera_frames"],
                "ego_history_poses": meta["ego_history_poses"],
                "num_samples": num_samples,
                "max_cot_tokens": max_cot_tokens,
                "diffusion_steps": diffusion_steps,
                "temperature": temperature,
                "top_p": top_p,
                "seed": 42 + idx * 100,
            }
        )
        wall_ms = (time.monotonic() - t_wall) * 1000.0
        candidates = resp.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Empty trajectory candidates for clip {cid}")

        vram_gb = float(resp.get("gpu_memory_bytes", 0)) / (1024.0 ** 3)
        peak_vram_gb = max(peak_vram_gb, vram_gb)
        gt_poses = meta.get("ego_future_gt_poses") or []

        cand_metrics: List[Dict[str, Any]] = []
        best_idx = 0
        best_ade_5s: Optional[float] = None
        for c_idx, cand in enumerate(candidates):
            total_candidates += 1
            if int(cand.get("cot_tokens", 0)) > 0:
                anchor_hits += 1
            cm = compute_candidate_metrics(
                cand.get("waypoints") or [], gt_poses, cand.get("sampled_actions") or []
            )
            cand_metrics.append(cm)
            ade5 = cm.get("ade_5s_m")
            if ade5 is not None and (best_ade_5s is None or ade5 < best_ade_5s):
                best_ade_5s = ade5
                best_idx = c_idx

            if c_idx == 0:
                v_ms = float(cand.get("vision_time_ms", 0.0))
                p_ms = float(cand.get("prefill_time_ms", 0.0))
                p_tok = int(cand.get("prefill_tokens", 0))
                vision_ms_all.append(v_ms)
                prefill_ms_all.append(p_ms)
                if p_ms > 0.0 and p_tok > 0:
                    prefill_tps_all.append(1000.0 * p_tok / p_ms)
            d_ms = float(cand.get("cot_decode_time_ms", 0.0))
            d_tok = int(cand.get("cot_tokens", 0))
            if d_ms > 0.0 and d_tok > 0:
                decode_tps_all.append(1000.0 * d_tok / d_ms)
            expert_ms_all.append(float(cand.get("expert_diffusion_time_ms", 0.0)))

        e2e_ms_all.append(wall_ms)
        best_cm = cand_metrics[best_idx]
        best_cand = candidates[best_idx]
        preview_file = ""
        video_file = ""
        if render_video:
            if meta.get("source") == "modelscope_ncore" and not meta.get("has_real_video"):
                try:
                    clip_store.ensure_ncore_rollout(meta, log_fn=log_fn)
                except Exception as exc:
                    log_fn(
                        f"[VLA] 补拉 {cid} 真实前视回放失败 ({exc})，将回退到静态 t0 真实照片渲染"
                    )
            stem = re.sub(r"[^a-zA-Z0-9_.-]", "_", cid)
            webp_ok, webm_ok = render_vla_overlay_media(
                videos_dir / f"{stem}.webp",
                videos_dir / f"{stem}.webm",
                meta,
                candidates,
                best_idx,
                best_ade_5s,
            )
            if webp_ok:
                preview_file = f"{stem}.webp"
            if webm_ok:
                video_file = f"{stem}.webm"

        first_cand = candidates[0]
        hist_xy = [[round(float(p["xyz"][0]), 3), round(float(p["xyz"][1]), 3)] for p in meta.get("ego_history_poses") or []]
        gt_xy = [[round(float(p["xyz"][0]), 3), round(float(p["xyz"][1]), 3)] for p in gt_poses]
        best_xy = [[round(float(w[0]), 3), round(float(w[1]), 3)] for w in (best_cand.get("waypoints") or [])]
        cand_xy = [
            [[round(float(w[0]), 3), round(float(w[1]), 3)] for w in (c.get("waypoints") or [])]
            for c in candidates
        ]
        step_errs = [
            round(_l2_xy(best_xy[i], gt_xy[i]), 3) for i in range(min(len(best_xy), len(gt_xy)))
        ]
        clip_results.append(
            {
                "clip_id": cid,
                "title": meta.get("title", cid),
                "source": meta.get("source", "local"),
                "has_real_video": bool(meta.get("has_real_video", False)),
                "nav_text": meta.get("nav_text", ""),
                "num_samples": len(candidates),
                "best_candidate_idx": best_idx,
                "reasoning_text": best_cand.get("reasoning_text", ""),
                "initial_speed_mps": round(float(first_cand.get("initial_speed_mps", 0.0)), 2),
                "final_waypoint_xyz": (best_cand.get("waypoints") or [[0, 0, 0]])[-1],
                "min_ade_1s_m": best_cm.get("ade_1s_m"),
                "min_ade_3s_m": best_cm.get("ade_3s_m"),
                "min_ade_5s_m": best_cm.get("ade_5s_m"),
                "min_ade_6_4s_m": best_cm.get("ade_6_4s_m"),
                "min_fde_5s_m": best_cm.get("fde_5s_m"),
                "min_fde_6_4s_m": best_cm.get("fde_6_4s_m"),
                "mean_ade_5s_m": round(
                    sum(m["ade_5s_m"] for m in cand_metrics if m["ade_5s_m"] is not None)
                    / max(1, sum(1 for m in cand_metrics if m["ade_5s_m"] is not None)),
                    4,
                )
                if any(m["ade_5s_m"] is not None for m in cand_metrics)
                else None,
                "action_oob_rate": round(
                    sum(m["action_oob_rate"] for m in cand_metrics) / max(1, len(cand_metrics)), 4
                ),
                "vision_time_ms": round(float(first_cand.get("vision_time_ms", 0.0)), 2),
                "prefill_time_ms": round(float(first_cand.get("prefill_time_ms", 0.0)), 2),
                "cot_decode_time_ms": round(float(best_cand.get("cot_decode_time_ms", 0.0)), 2),
                "expert_diffusion_time_ms": round(
                    float(best_cand.get("expert_diffusion_time_ms", 0.0)), 2
                ),
                "total_wall_ms": round(wall_ms, 2),
                "preview_file": preview_file,
                "video_file": video_file,
                "replay": {
                    "history_xy": hist_xy,
                    "gt_xy": gt_xy,
                    "best_xy": best_xy,
                    "candidates_xy": cand_xy,
                    "step_errors_m": step_errs,
                },
            }
        )
        log_fn(
            f"[VLA {idx + 1}/{len(selected)}] {cid} 完成: minADE@5s="
            f"{best_cm.get('ade_5s_m')}m, FDE@5s={best_cm.get('fde_5s_m')}m, "
            f"Vision={first_cand.get('vision_time_ms', 0):.1f}ms, "
            f"Expert={best_cand.get('expert_diffusion_time_ms', 0):.1f}ms, "
            f"Total={wall_ms:.1f}ms"
        )
        if on_clip_done is not None:
            on_clip_done(idx + 1, len(selected))

    def _mean_opt(key: str, rows: Sequence[Dict[str, Any]] = clip_results) -> Optional[float]:
        vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else None

    real_rows = [r for r in clip_results if r.get("has_real_video")]
    e2e_p50 = eval_suites.percentile(e2e_ms_all, 50)
    return {
        "num_clips": len(clip_results),
        "real_num_clips": len(real_rows),
        "real_min_ade_5s_m": _mean_opt("min_ade_5s_m", real_rows),
        "real_min_fde_5s_m": _mean_opt("min_fde_5s_m", real_rows),
        "num_samples": num_samples,
        "diffusion_steps": diffusion_steps,
        "temperature": temperature,
        "top_p": top_p,
        "min_ade_1s_m": _mean_opt("min_ade_1s_m"),
        "min_ade_3s_m": _mean_opt("min_ade_3s_m"),
        "min_ade_5s_m": _mean_opt("min_ade_5s_m"),
        "min_ade_6_4s_m": _mean_opt("min_ade_6_4s_m"),
        "mean_ade_5s_m": _mean_opt("mean_ade_5s_m"),
        "min_fde_5s_m": _mean_opt("min_fde_5s_m"),
        "min_fde_6_4s_m": _mean_opt("min_fde_6_4s_m"),
        "action_oob_rate": _mean_opt("action_oob_rate") or 0.0,
        "cot_anchor_rate": round(anchor_hits / max(1, total_candidates), 4),
        "vision_p50_ms": round(eval_suites.percentile(vision_ms_all, 50), 2),
        "prefill_p50_ms": round(eval_suites.percentile(prefill_ms_all, 50), 2),
        "prefill_tps_p50": round(eval_suites.percentile(prefill_tps_all, 50), 1),
        "decode_tps_p50": round(eval_suites.percentile(decode_tps_all, 50), 1),
        "expert_p50_ms": round(eval_suites.percentile(expert_ms_all, 50), 2),
        "expert_p95_ms": round(eval_suites.percentile(expert_ms_all, 95), 2),
        "e2e_p50_ms": round(e2e_p50, 2),
        "e2e_p95_ms": round(eval_suites.percentile(e2e_ms_all, 95), 2),
        "control_hz_p50": round(1000.0 / e2e_p50, 2) if e2e_p50 > 0.0 else 0.0,
        "peak_gpu_memory_gb": round(peak_vram_gb, 2),
        "clips": sorted(
            clip_results,
            key=lambda r: float(r["min_ade_5s_m"]) if r.get("min_ade_5s_m") is not None else -1.0,
            reverse=True,
        ),
    }
