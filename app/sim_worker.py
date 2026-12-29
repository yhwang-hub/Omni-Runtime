#!/usr/bin/env python3
"""Official LIBERO (robosuite + MuJoCo EGL) closed-loop simulation worker for Pi0.5 VLA.

Runs inside ~/.cache/omni-runtime/sim-venv with MUJOCO_GL=egl and speaks
line-delimited JSON over stdin/stdout to keep omni_server.py dependency-free
and process-isolated from OpenGL/EGL contexts.

Implements the exact OpenPI / LeRobot LIBERO evaluation protocol:
  - Official BDDL tasks & bundled init_states across all 4 suites (40 tasks)
  - 10 initial settle wait steps with dummy action [0, 0, 0, 0, 0, 0, -1]
  - 180-degree camera orientation correction ([::-1, ::-1]) for agentview & eye_in_hand
  - 8-DoF proprioceptive state: [eef_pos(3), quat2axisangle(eef_quat)(3), gripper_qpos(2)]
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import mujoco
import numpy as np
from PIL import Image


SUITES_ORDER = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
WAIT_STEPS = 10
DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


def _patch_egl_cleanup() -> None:
    """Prevent EGL context double-free issues on unified-memory NVIDIA GPUs (GB10/Thor)."""
    try:
        import robosuite.renderers.context.egl_context as _egl

        _egl.EGLGLContext.free = lambda self: None
        _egl.EGLGLContext.__del__ = lambda self: None
    except Exception:
        pass
    try:
        import robosuite.utils.binding_utils as _bu

        _bu.MjRenderContext.__del__ = lambda self: None
    except Exception:
        pass


def _quat_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).copy()
    q[3] = np.clip(q[3], -1.0, 1.0)
    den = math.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (q[:3] * 2.0 * math.acos(q[3]) / den).astype(np.float32)


def _ensure_libero_assets_config() -> None:
    """Ensure ~/.libero/config.yaml points assets to the cached official LIBERO assets."""
    try:
        import yaml

        cfg_path = Path.home() / ".libero" / "config.yaml"
        cache_assets = Path.home() / ".cache" / "libero" / "assets"
        if cfg_path.is_file() and cache_assets.is_dir():
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if not cfg.get("assets") or not Path(str(cfg["assets"])).is_dir():
                cfg["assets"] = str(cache_assets)
                cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    except Exception:
        pass


class OfficialLiberoSim:
    """Drives real official LIBERO OffScreenRenderEnv across all 4 suites (40 tasks)."""

    def __init__(self, frame_dir: Path, resolution: int = 256) -> None:
        _patch_egl_cleanup()
        _ensure_libero_assets_config()
        import torch
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self._torch = torch
        self._benchmark = benchmark
        self._get_libero_path = get_libero_path
        self._OffScreenRenderEnv = OffScreenRenderEnv
        self._frame_dir = frame_dir
        self._frame_dir.mkdir(parents=True, exist_ok=True)
        self._resolution = resolution

        self._suites: Dict[str, Any] = {}
        self._tasks: List[Dict[str, Any]] = []
        bdict = benchmark.get_benchmark_dict()
        for suite_name in SUITES_ORDER:
            if suite_name not in bdict:
                continue
            suite_obj = bdict[suite_name]()
            self._suites[suite_name] = suite_obj
            for tid in range(suite_obj.n_tasks):
                task = suite_obj.get_task(tid)
                self._tasks.append(
                    {
                        "id": f"{suite_name}:{tid}",
                        "suite": suite_name,
                        "task_index": tid,
                        "name": f"#{tid} {task.language}",
                        "prompt": str(task.language),
                        "recommended_max_steps": SUITE_MAX_STEPS.get(suite_name, 280),
                    }
                )

        self._env: Optional[Any] = None
        self._active_key: Optional[str] = None
        self._active_init_states: Optional[Any] = None
        self._step_idx = 0

    @property
    def tasks(self) -> List[Dict[str, Any]]:
        return self._tasks

    def _load_init_states(self, suite_obj: Any, task_index: int) -> Any:
        task = suite_obj.get_task(task_index)
        init_path = (
            Path(self._get_libero_path("init_states"))
            / task.problem_folder
            / task.init_states_file
        )
        return self._torch.load(init_path, weights_only=False)

    def _parse_task_id(self, task_id: str) -> tuple[str, int]:
        if ":" in task_id:
            s, idx = task_id.split(":", 1)
            if s in self._suites:
                return s, max(0, min(self._suites[s].n_tasks - 1, int(idx)))
        for s in SUITES_ORDER:
            if task_id.startswith(s + "_"):
                tail = task_id[len(s) + 1 :]
                if tail.isdigit() and s in self._suites:
                    return s, max(0, min(self._suites[s].n_tasks - 1, int(tail)))
        return SUITES_ORDER[0], 0

    def reset(self, task_id: str, seed: int = 0, init_state_idx: int = 0) -> Dict[str, Any]:
        suite_name, task_index = self._parse_task_id(task_id)
        key = f"{suite_name}:{task_index}"
        suite_obj = self._suites[suite_name]
        task = suite_obj.get_task(task_index)

        if self._env is None or self._active_key != key:
            if self._env is not None:
                try:
                    self._env.close()
                except Exception:
                    pass
                self._env = None
            bddl_path = (
                Path(self._get_libero_path("bddl_files"))
                / task.problem_folder
                / task.bddl_file
            )
            self._env = self._OffScreenRenderEnv(
                bddl_file_name=str(bddl_path),
                camera_heights=self._resolution,
                camera_widths=self._resolution,
            )
            self._active_key = key
            self._active_init_states = self._load_init_states(suite_obj, task_index)

        self._env.seed(seed)
        self._env.reset()
        num_inits = len(self._active_init_states)
        init_state = self._active_init_states[int(init_state_idx) % max(1, num_inits)]
        obs = self._env.set_init_state(init_state)

        for _ in range(WAIT_STEPS):
            obs, _, _, _ = self._env.step(DUMMY_ACTION)

        self._step_idx = 0
        return self._format_obs(obs, reward=0.0, done=False, task_prompt=str(task.language))

    def step(self, action: List[float]) -> Dict[str, Any]:
        if self._env is None:
            raise RuntimeError("LIBERO environment must be reset before step()")
        act = [float(x) for x in action[:7]]
        if len(act) < 7:
            act.extend([0.0] * (7 - len(act)))
        obs, reward, done, _info = self._env.step(act)
        self._step_idx += 1
        return self._format_obs(obs, reward=float(reward), done=bool(done))

    def _format_obs(
        self,
        obs: Dict[str, Any],
        reward: float,
        done: bool,
        task_prompt: str = "",
    ) -> Dict[str, Any]:
        img_agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        img_wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])

        agent_path = self._frame_dir / "agentview.png"
        wrist_path = self._frame_dir / "wrist.png"
        Image.fromarray(img_agent).save(agent_path, format="PNG", compress_level=1)
        Image.fromarray(img_wrist).save(wrist_path, format="PNG", compress_level=1)

        eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3)
        eef_aa = _quat_to_axis_angle(obs["robot0_eef_quat"])
        gripper_qpos = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2)
        state = np.concatenate([eef_pos, eef_aa, gripper_qpos]).astype(float).tolist()

        gripper_width_m = float(abs(gripper_qpos[0]) + abs(gripper_qpos[1]))
        is_success = bool(done or reward > 0.0)
        if not is_success and self._env is not None:
            try:
                is_success = bool(self._env.check_success())
            except Exception:
                pass

        return {
            "ok": True,
            "backend": "official_libero",
            "step": self._step_idx,
            "task_prompt": task_prompt,
            "agentview_path": str(agent_path),
            "wrist_path": str(wrist_path),
            "state": state,
            "eef_xyz": [round(float(x), 4) for x in eef_pos],
            "gripper_width_m": round(gripper_width_m, 4),
            "reward": round(float(reward), 4),
            "is_success": is_success,
        }

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--catalog":
        _ensure_libero_assets_config()
        from libero.libero import benchmark

        bdict = benchmark.get_benchmark_dict()
        tasks: List[Dict[str, Any]] = []
        for s in SUITES_ORDER:
            if s not in bdict:
                continue
            so = bdict[s]()
            for tid in range(so.n_tasks):
                t = so.get_task(tid)
                tasks.append(
                    {
                        "id": f"{s}:{tid}",
                        "suite": s,
                        "task_index": tid,
                        "name": f"#{tid} {t.language}",
                        "prompt": str(t.language),
                        "recommended_max_steps": SUITE_MAX_STEPS.get(s, 280),
                    }
                )
        print(
            json.dumps(
                {
                    "backend": "official_libero",
                    "mujoco_version": mujoco.__version__,
                    "suites": list(SUITES_ORDER),
                    "tasks": tasks,
                }
            ),
            flush=True,
        )
        return 0

    frame_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/omni_sim_frames")
    sim = OfficialLiberoSim(frame_dir=frame_dir)
    print(
        json.dumps(
            {
                "type": "ready",
                "backend": "official_libero",
                "mujoco_version": mujoco.__version__,
                "task_count": len(sim.tasks),
            }
        ),
        flush=True,
    )

    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                cmd = json.loads(line)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": f"invalid json: {exc}"}), flush=True)
                continue
            ctype = cmd.get("type", "")
            if ctype == "quit":
                break
            try:
                if ctype == "reset":
                    out = sim.reset(
                        task_id=str(cmd.get("task_id", "libero_spatial:0")),
                        seed=int(cmd.get("seed", 0)),
                        init_state_idx=int(cmd.get("init_state_idx", 0)),
                    )
                    print(json.dumps(out), flush=True)
                elif ctype == "step":
                    out = sim.step(action=list(cmd.get("action") or [0.0] * 7))
                    print(json.dumps(out), flush=True)
                else:
                    print(json.dumps({"ok": False, "error": f"unknown cmd: {ctype}"}), flush=True)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
    finally:
        sim.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
