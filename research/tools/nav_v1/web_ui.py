# -*- coding: utf-8 -*-
"""V1 双系统视觉导航小脑独立测试 Web UI（默认 ``http://127.0.0.1:18210``）。

零第三方 Web 框架依赖（纯标准库 ``ThreadingHTTPServer``），与 ``g5_test_ui.py``（18200）完全解耦：
- 左侧实时显示 OpenVR 双面板 HUD（RGB + ``bbox_2d`` 框 + 转向箭头 + 4m 双目极坐标避障雷达）；
- 右侧提供：单帧试探（不动身只测 VLM+3D 测距）、四个自终止原语（``Turn`` / ``Look At`` / ``Approach`` /
  ``Scan For``）、``Dry-Run / LIVE`` 安全门、红色急停 ``E-STOP``、抬头回正、``Warmup``、参数热调与历史日志。

启动方式：
    .venv\\Scripts\\python.exe -m research.tools.nav_v1.web_ui --open
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse
import webbrowser

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.tools.nav_v1.controller import ActionCommand, ControllerConfig, NavOutcome
from research.tools.nav_v1.grounder import GrounderConfig
from research.tools.nav_v1.live_runner import LiveNavV1
from research.tools.nav_v1.replay import RecordingFrame, render_replay_frame_hud
from research.tools.nav_v1.stereo_geometry import (
    compute_clearance_profile,
    compute_stereo_points_sgbm,
    project_bbox_to_3d,
)


DEFAULT_UI_HOST = "127.0.0.1"
DEFAULT_UI_PORT = 18210


def _make_placeholder_jpeg(text: str = "OpenVR Stereo Preview Not Connected") -> bytes:
    img = np.full((314, 874, 3), (20, 22, 28), dtype=np.uint8)
    cv2.putText(img, text, (160, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (165, 175, 195), 2, cv2.LINE_AA)
    cv2.putText(
        img,
        "Click [Connect OpenVR] after SteamVR + VRChat are running.",
        (170, 188),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (110, 120, 140),
        1,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


class NavV1AppState:
    """封装 ``LiveNavV1``、空闲双目雷达预览线程与异步技能执行线程。"""

    def __init__(
        self,
        *,
        server_url: str = "http://127.0.0.1:18110",
        model: str = "qwen35-2b-Q4_K_M",
        margin_threshold: float = 1.0,
        x_bias_px_448: float = -12.0,
        stop_dist_m: float = 0.90,
        osc_listen_port: int | None = 9001,
        out_dir: str | Path = ".tmp/nav_v1_live",
        auto_connect_camera: bool = False,
        runner: LiveNavV1 | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._hud_jpeg: bytes = _make_placeholder_jpeg()
        self._hud_seq: int = 0
        self._telemetry: dict[str, Any] = {}
        self._history: deque[dict[str, Any]] = deque(maxlen=30)

        self._camera_error: str | None = None
        self._warming_up: bool = False
        self._last_warmup_ms: float | None = None
        self._serverz_healthy: bool = False
        self._health_checked_at: float = 0.0
        self._health_checking: bool = False

        self._task_running: bool = False
        self._task_skill: str | None = None
        self._task_obj: str = ""
        self._task_started_at: float | None = None
        self._last_outcome: dict[str, Any] | None = None
        self._last_error: str | None = None
        self._cancel_event = threading.Event()
        self._task_thread: threading.Thread | None = None

        self._stop_preview = threading.Event()
        self._preview_thread: threading.Thread | None = None

        if runner is not None:
            self.runner = runner
            self.runner._on_hud_frame = self._on_hud_frame
        else:
            self.runner = LiveNavV1(
                grounder_cfg=GrounderConfig(
                    base_url=server_url,
                    model=model,
                    margin_threshold=margin_threshold,
                    x_bias_px_448=x_bias_px_448,
                ),
                controller_cfg=ControllerConfig(stop_dist_m=stop_dist_m),
                dry_run=True,
                osc_listen_port=osc_listen_port,
                out_dir=out_dir,
                on_hud_frame=self._on_hud_frame,
            )

        # 启动安全桥（默认 dry_run=True，零发包）和只读 OSC 速度监听
        try:
            self.runner.open(need_camera=False, warmup_vlm=False)
        except Exception as exc:
            self._last_error = f"bridge_init: {type(exc).__name__}: {exc}"

        if auto_connect_camera:
            self.connect_camera()

    def _on_hud_frame(self, panel_bgr: np.ndarray, telemetry: dict[str, Any]) -> None:
        ok, buf = cv2.imencode(".jpg", panel_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if not ok:
            return
        with self._lock:
            self._hud_jpeg = buf.tobytes()
            self._hud_seq += 1
            self._telemetry = dict(telemetry)

    def _record_history(self, kind: str, detail: dict[str, Any]) -> None:
        entry = {"time": time.strftime("%H:%M:%S"), "kind": kind, **detail}
        with self._lock:
            self._history.appendleft(entry)

    def connect_camera(self) -> dict[str, Any]:
        with self._lock:
            if self._task_running:
                return {"ok": False, "reason": "task_running"}
        try:
            self.runner.open(need_camera=True, warmup_vlm=False)
            with self._lock:
                self._camera_error = None
            self._start_preview_loop()
            self._record_history("camera", {"ok": True, "reason": "openvr_stereo_connected"})
            return {"ok": True, "camera_open": True}
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self._camera_error = err
            self._record_history("camera", {"ok": False, "reason": err})
            return {"ok": False, "camera_open": False, "error": err}

    def _start_preview_loop(self) -> None:
        if self._preview_thread is not None and self._preview_thread.is_alive():
            return
        self._stop_preview.clear()
        self._preview_thread = threading.Thread(
            target=self._preview_worker, name="nav-v1-ui-preview", daemon=True
        )
        self._preview_thread.start()

    def _preview_worker(self) -> None:
        while not self._stop_preview.is_set():
            with self._lock:
                busy = self._task_running
            if not busy and self.runner.camera_open:
                try:
                    self.runner.capture_preview_hud()
                except Exception as exc:
                    with self._lock:
                        self._camera_error = f"preview: {type(exc).__name__}: {exc}"
                    time.sleep(0.5)
                    continue
            self._stop_preview.wait(timeout=0.18)

    def warmup(self) -> dict[str, Any]:
        with self._lock:
            if self._warming_up or self._task_running:
                return {"ok": False, "reason": "busy"}
            self._warming_up = True
        try:
            if not self.runner.grounder.health():
                return {"ok": False, "reason": "serverz_unreachable"}
            ms = self.runner.grounder.warmup()
            with self._lock:
                self._last_warmup_ms = round(ms, 1)
            self._record_history("warmup", {"ok": True, "ms": round(ms, 1)})
            return {"ok": True, "warmup_ms": round(ms, 1)}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            with self._lock:
                self._warming_up = False

    def probe_once(self, obj: str) -> dict[str, Any]:
        """单帧试探：不动角色，只跑一次 VLM + 双目 3D 测距并把框与雷达画到 HUD。"""
        obj_s = str(obj).strip()
        if not obj_s:
            return {"ok": False, "reason": "empty_obj"}
        with self._lock:
            if self._task_running:
                return {"ok": False, "reason": "task_running"}
            self._task_running = True
            self._task_skill = "probe"
            self._task_obj = obj_s
        try:
            if not self.runner.camera_open:
                return {"ok": False, "reason": "camera_not_open"}
            if not self.runner.grounder.health():
                return {"ok": False, "reason": "serverz_unreachable"}
            intr = self.runner._capture.intrinsics
            assert intr is not None
            left_rgb, right_rgb = self.runner._capture.read()
            pitch_up = self.runner._current_pitch_up_deg()
            t0 = time.perf_counter()
            pts_cam = compute_stereo_points_sgbm(
                left_rgb, right_rgb, intr, self.runner.geo_cfg, matcher=self.runner._matcher, step=2
            )
            g_res = self.runner.grounder.locate(left_rgb, obj_s, intr)
            t3d = (
                project_bbox_to_3d(
                    g_res.bbox_norm, pts_cam, intr, self.runner.geo_cfg, pitch_up_deg=pitch_up
                )
                if g_res.visible
                else None
            )
            clearance = compute_clearance_profile(
                pts_cam, self.runner.geo_cfg, pitch_up_deg=pitch_up, exclude_target=t3d
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            rf = RecordingFrame(
                kf_idx=0, timestamp_s=time.monotonic(), left_rgb=left_rgb, right_rgb=right_rgb,
                pts_cam_track=pts_cam, intrinsics=intr, world_scale=self.runner.geo_cfg.world_scale,
                eye_height_m=self.runner.geo_cfg.default_eye_height_m, yaw_ccw_deg=0.0,
                pitch_up_deg=pitch_up, pos_xy_track=(0.0, 0.0), osc_speed_mps=None,
            )
            cmd = ActionCommand(
                stop=True,
                mode="probe",
                steer_heading_deg=float(g_res.bearing_ccw_deg or 0.0),
            )
            panel = render_replay_frame_hud(
                rf, g_res, t3d, clearance, cmd, None,
                tracked_bearing_deg=g_res.bearing_ccw_deg,
                is_vlm_keyframe=True,
                geo_cfg=self.runner.geo_cfg,
            )
            tele = {
                "mode": "probe",
                "obj": obj_s,
                "vlm_visible": g_res.visible,
                "vlm_raw_visible": g_res.raw_visible,
                "vlm_margin": None if g_res.margin is None else round(g_res.margin, 3),
                "vlm_wall_ms": round(g_res.wall_ms, 1),
                "dist_m": None if (t3d is None or t3d.dist_m is None) else round(t3d.dist_m, 3),
                "bearing_deg": None if g_res.bearing_ccw_deg is None else round(g_res.bearing_ccw_deg, 2),
                "front_clear_m": clearance.front_clear_m,
                "left_clear_m": clearance.left_clear_m,
                "right_clear_m": clearance.right_clear_m,
                "total_ms": round(total_ms, 1),
            }
            self._on_hud_frame(panel, tele)
            self._record_history("probe", tele)
            return {"ok": True, **tele}
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            self._record_history("probe_error", {"obj": obj_s, "error": err})
            return {"ok": False, "error": err}
        finally:
            with self._lock:
                self._task_running = False
                self._task_skill = None

    def start_skill(self, payload: dict[str, Any]) -> dict[str, Any]:
        skill = str(payload.get("skill") or "").strip().lower()
        if skill not in ("turn", "look_at", "approach", "scan_for"):
            return {"ok": False, "reason": f"unknown_skill: {skill}"}

        obj = str(payload.get("obj") or "").strip()
        if skill != "turn" and not obj:
            return {"ok": False, "reason": "obj_required"}

        with self._lock:
            if self._task_running:
                return {"ok": False, "reason": "task_already_running"}
            self._task_running = True
            self._task_skill = skill
            self._task_obj = obj
            self._task_started_at = time.time()
            self._last_error = None
            self._cancel_event.clear()

        def _worker() -> None:
            outcome: NavOutcome | None = None
            err: str | None = None
            try:
                if skill == "turn":
                    deg = float(payload.get("deg", 45.0))
                    outcome = self.runner.turn(deg, cancel_event=self._cancel_event)
                elif skill == "look_at":
                    timeout_s = float(payload.get("timeout_s", 12.0))
                    outcome = self.runner.look_at(obj, timeout_s=timeout_s, cancel_event=self._cancel_event)
                elif skill == "approach":
                    stop_m = float(payload.get("stop_dist_m", self.runner.ctrl_cfg.stop_dist_m))
                    timeout_s = float(payload.get("timeout_s", 30.0))
                    outcome = self.runner.approach(
                        obj, stop_dist_m=stop_m, timeout_s=timeout_s, cancel_event=self._cancel_event
                    )
                elif skill == "scan_for":
                    step_deg = float(payload.get("step_deg", 45.0))
                    max_deg = float(payload.get("max_deg", 360.0))
                    outcome = self.runner.scan_for(
                        obj, step_deg=step_deg, max_deg=max_deg, cancel_event=self._cancel_event
                    )
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
            finally:
                out_dict = asdict(outcome) if outcome is not None else None
                with self._lock:
                    self._task_running = False
                    self._task_skill = None
                    self._last_outcome = out_dict
                    self._last_error = err
                self._record_history(
                    skill,
                    {
                        "obj": obj,
                        "status": outcome.status if outcome else "error",
                        "reason": outcome.reason if outcome else err,
                        "dist_m": outcome.dist_m if outcome else None,
                    },
                )

        self._task_thread = threading.Thread(target=_worker, name=f"nav-v1-skill-{skill}", daemon=True)
        self._task_thread.start()
        return {"ok": True, "started": skill, "obj": obj}

    def cancel_task(self) -> dict[str, Any]:
        self._cancel_event.set()
        if self.runner._bridge is not None:
            try:
                self.runner._bridge.halt("ui_cancel")
            except Exception:
                pass
        self._record_history("cancel", {"ok": True})
        return {"ok": True}

    def estop(self) -> dict[str, Any]:
        self._cancel_event.set()
        self.runner.emergency_stop()
        self._record_history("estop", {"locked": True})
        return {"ok": True, "estop": True}

    def resume(self) -> dict[str, Any]:
        self.runner.resume()
        self._record_history("resume", {"locked": False})
        return {"ok": True, "estop": False}

    def set_dry_run(self, dry_run: bool) -> dict[str, Any]:
        self.runner.set_dry_run(bool(dry_run))
        self._record_history("dry_run", {"dry_run": bool(dry_run)})
        return {"ok": True, "dry_run": bool(dry_run)}

    def reset_pitch(self) -> dict[str, Any]:
        res = self.runner.reset_pitch()
        self._record_history("reset_pitch", res)
        return res

    def _trigger_health_refresh(self, *, force: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            if self._health_checking:
                return
            if not force and (now - self._health_checked_at) < 1.5:
                return
            self._health_checking = True
            grounder = self.runner.grounder

        def _probe() -> None:
            ok = False
            try:
                ok = grounder.health(timeout_s=0.4)
            except Exception:
                ok = False
            with self._lock:
                self._serverz_healthy = ok
                self._health_checked_at = time.monotonic()
                self._health_checking = False

        threading.Thread(target=_probe, name="nav-v1-health", daemon=True).start()

    def update_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        in_sz = payload.get("input_size")
        parsed_sz: tuple[int, int] | None = None
        if isinstance(in_sz, (list, tuple)) and len(in_sz) == 2:
            parsed_sz = (int(in_sz[0]), int(in_sz[1]))
        elif isinstance(in_sz, str) and "x" in in_sz.lower():
            parts = in_sz.lower().split("x", 1)
            parsed_sz = (int(parts[0]), int(parts[1]))
        self.runner.update_config(
            base_url=payload.get("base_url"),
            model=payload.get("model"),
            margin_threshold=payload.get("margin_threshold"),
            x_bias_px_448=payload.get("x_bias_px_448"),
            stop_dist_m=payload.get("stop_dist_m"),
            input_size=parsed_sz,
        )
        self._trigger_health_refresh(force=True)
        return {"ok": True, "config": self.current_config()}

    def current_config(self) -> dict[str, Any]:
        gc = self.runner.grounder.cfg
        return {
            "base_url": gc.base_url,
            "model": gc.model,
            "input_size": list(gc.input_size),
            "margin_threshold": gc.margin_threshold,
            "x_bias_px_448": gc.x_bias_px_448,
            "stop_dist_m": self.runner.ctrl_cfg.stop_dist_m,
        }

    def get_hud_jpeg(self) -> bytes:
        with self._lock:
            return self._hud_jpeg

    def status(self) -> dict[str, Any]:
        self._trigger_health_refresh()
        with self._lock:
            task_snap = {
                "running": self._task_running,
                "skill": self._task_skill,
                "obj": self._task_obj,
                "started_at": self._task_started_at,
                "last_outcome": self._last_outcome,
                "last_error": self._last_error,
            }
            vlm_ok = self._serverz_healthy
            cam_err = self._camera_error
            warming = self._warming_up
            warm_ms = self._last_warmup_ms
            tele = dict(self._telemetry)
            seq = self._hud_seq
            hist = list(self._history)
        b_st = self.runner.bridge_status()
        osc_st = self.runner.osc_status()
        return {
            "serverz_healthy": vlm_ok,
            "camera_open": self.runner.camera_open,
            "camera_error": cam_err,
            "warming_up": warming,
            "last_warmup_ms": warm_ms,
            "dry_run": bool(b_st.get("dry_run", self.runner.dry_run)),
            "estop": bool(b_st.get("estop", False)),
            "euler_deg": b_st.get("euler_deg", {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}),
            "osc": osc_st,
            "config": self.current_config(),
            "task": task_snap,
            "telemetry": tele,
            "hud_seq": seq,
            "history": hist,
        }

    def close(self) -> None:
        self._cancel_event.set()
        self._stop_preview.set()
        if self._preview_thread is not None:
            self._preview_thread.join(timeout=2.0)
        self.runner.close()


_INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Nav V1 · 零训练双系统小脑测试台</title>
<style>
  :root {
    --bg: #0f1218; --card: #171c26; --border: #273042;
    --text: #e6ecf5; --muted: #8a97ad; --accent: #3b82f6;
    --green: #22c55e; --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", system-ui, sans-serif; background: var(--bg); color: var(--text); }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 18px; background: #131822; border-bottom: 1px solid var(--border);
  }
  header h1 { margin: 0; font-size: 16px; font-weight: 600; letter-spacing: 0.3px; }
  .badges { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .badge {
    font-size: 12px; padding: 3px 9px; border-radius: 999px;
    background: #222a38; color: var(--muted); border: 1px solid var(--border);
  }
  .badge.ok { background: rgba(34,197,94,0.16); color: #86efac; border-color: rgba(34,197,94,0.4); }
  .badge.warn { background: rgba(245,158,11,0.16); color: #fcd34d; border-color: rgba(245,158,11,0.4); }
  .badge.err { background: rgba(239,68,68,0.18); color: #fca5a5; border-color: rgba(239,68,68,0.5); }

  main { display: grid; grid-template-columns: 1.55fr 1fr; gap: 14px; padding: 14px; max-width: 1520px; margin: 0 auto; }
  @media (max-width: 1080px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-bottom: 12px; }
  .card h2 { margin: 0 0 10px; font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }

  .hud-wrap { background: #0a0d12; border-radius: 8px; overflow: hidden; border: 1px solid var(--border); }
  .hud-wrap img { display: block; width: 100%; height: auto; }

  .grid-metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 10px; }
  .metric { background: #111620; border: 1px solid var(--border); border-radius: 7px; padding: 7px 9px; }
  .metric .k { font-size: 11px; color: var(--muted); }
  .metric .v { font-size: 15px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }

  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
  input[type=text], input[type=number] {
    background: #0f141d; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 7px 9px; font-size: 13px; outline: none;
  }
  input:focus { border-color: var(--accent); }
  .grow { flex: 1; min-width: 140px; }
  .num { width: 82px; }
  label.sm { font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 3px; }

  button {
    cursor: pointer; border: 1px solid var(--border); border-radius: 7px;
    padding: 7px 12px; font-size: 13px; font-weight: 500;
    background: #232b3b; color: var(--text); transition: filter 0.12s;
  }
  button:hover { filter: brightness(1.15); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  button.primary { background: var(--accent); border-color: #60a5fa; color: #fff; }
  button.green { background: #16a34a; border-color: #4ade80; color: #fff; }
  button.amber { background: #b45309; border-color: #f59e0b; color: #fff; }
  button.estop {
    background: #dc2626; border-color: #f87171; color: #fff;
    font-weight: 700; font-size: 14px; padding: 9px 18px;
  }

  .outcome-box {
    background: #10151f; border: 1px solid var(--border); border-radius: 7px;
    padding: 8px 10px; font-size: 12.5px; font-family: Consolas, monospace;
    white-space: pre-wrap; color: #cbd5e1; max-height: 120px; overflow-y: auto;
  }
  .hist { max-height: 190px; overflow-y: auto; font-size: 12px; font-family: Consolas, monospace; }
  .hist-row { padding: 4px 0; border-bottom: 1px solid #1f2736; color: #cbd5e1; }
  .hist-row span.t { color: var(--muted); margin-right: 6px; }
</style>
</head>
<body>
<header>
  <h1>Nav V1 · 零训练双系统小脑测试台（Qwen3.5 bbox_2d + 双目 3D 避障）</h1>
  <div class="badges">
    <span id="b-vlm" class="badge">VLM: --</span>
    <span id="b-cam" class="badge">OpenVR: --</span>
    <span id="b-osc" class="badge">OSC 9001: --</span>
    <span id="b-mode" class="badge warn">DRY-RUN</span>
    <span id="b-estop" class="badge ok">SAFE</span>
  </div>
</header>

<main>
  <section>
    <div class="card">
      <div class="row" style="justify-content:space-between; margin-bottom:8px;">
        <h2 style="margin:0;">实时双面板 HUD（左：RGB + bbox + 转向箭头 · 右：4m 俯视极坐标雷达）</h2>
        <div class="row" style="margin:0;">
          <button onclick="api('/api/connect_camera')">连接 OpenVR 双目</button>
          <button onclick="doWarmup()" id="btn-warm">Warmup 首帧</button>
        </div>
      </div>
      <div class="hud-wrap">
        <img id="hud-img" src="/api/hud.jpg" alt="HUD" />
      </div>
      <div class="grid-metrics">
        <div class="metric"><div class="k">3D 目标距离</div><div class="v" id="m-dist">--</div></div>
        <div class="metric"><div class="k">VLM 置信度 margin</div><div class="v" id="m-margin">--</div></div>
        <div class="metric"><div class="k">正前 / 左 / 右 净空</div><div class="v" id="m-clear">--</div></div>
        <div class="metric"><div class="k">VLM / SGBM 耗时</div><div class="v" id="m-lat">--</div></div>
        <div class="metric"><div class="k">目标方位 / 避障航向</div><div class="v" id="m-ang">--</div></div>
        <div class="metric"><div class="k">油门 / 状态模式</div><div class="v" id="m-mode">--</div></div>
        <div class="metric"><div class="k">HMD Yaw / Pitch</div><div class="v" id="m-hmd">--</div></div>
        <div class="metric"><div class="k">OSC 本体速度</div><div class="v" id="m-osc">--</div></div>
      </div>
    </div>

    <div class="card">
      <h2>最近执行结果 / 事件日志</h2>
      <div id="outcome-box" class="outcome-box">等待指令…</div>
      <div id="hist-list" class="hist" style="margin-top:8px;"></div>
    </div>
  </section>

  <section>
    <div class="card">
      <h2>安全闸门</h2>
      <div class="row">
        <button class="estop" onclick="api('/api/estop')">⛔ 急停 E-STOP</button>
        <button class="amber" onclick="api('/api/cancel')">中止当前任务</button>
        <button onclick="api('/api/resume')">解除 E-STOP</button>
        <button onclick="api('/api/reset_pitch')">抬头回正 0°</button>
      </div>
      <div class="row" style="margin-bottom:0;">
        <button id="btn-dry" onclick="setDryRun(true)">切回 DRY-RUN（零发包）</button>
        <button id="btn-live" class="green" onclick="setDryRun(false)">切到 LIVE（驱动 VRChat）</button>
      </div>
    </div>

    <div class="card">
      <h2>自终止小脑原语（模拟高层 LLM 下发）</h2>
      <div class="row">
        <input id="in-obj" class="grow" type="text" value="wooden worktable" placeholder="英文目标描述，如 white tent / sofa / wooden worktable" />
        <button onclick="doProbe()">单帧试探</button>
      </div>
      <div class="row">
        <label class="sm">停靠距离 (m)<input id="in-stopm" class="num" type="number" step="0.1" value="0.9" /></label>
        <label class="sm">超时 (s)<input id="in-timeout" class="num" type="number" step="1" value="25" /></label>
        <label class="sm">扫描步角 (°)<input id="in-scan" class="num" type="number" step="5" value="45" /></label>
      </div>
      <div class="row">
        <button class="primary" onclick="runSkill('look_at')">👁 Look At（居中）</button>
        <button class="green" onclick="runSkill('approach')">🚶 Approach（避障走近停靠）</button>
        <button onclick="runSkill('scan_for')">🔄 Scan For（360° 寻找）</button>
      </div>
      <div class="row" style="margin-bottom:0; padding-top:6px; border-top:1px solid var(--border);">
        <span style="font-size:12px; color:var(--muted);">纯确定性转向 Turn：</span>
        <button onclick="runTurn(45)">↶ 左转 45°</button>
        <button onclick="runTurn(15)">↶ 左 15°</button>
        <button onclick="runTurn(-15)">↷ 右 15°</button>
        <button onclick="runTurn(-45)">↷ 右转 45°</button>
        <button onclick="runTurn(180)">↩ 转身 180°</button>
      </div>
    </div>

    <div class="card">
      <h2>VLM 参数热调</h2>
      <div class="row">
        <label class="sm grow">serverz 地址<input id="cfg-url" type="text" value="http://127.0.0.1:18110" /></label>
        <label class="sm grow">模型名<input id="cfg-model" type="text" value="qwen35-2b-Q4_K_M" /></label>
      </div>
      <div class="row">
        <label class="sm">VLM 分辨率
          <select id="cfg-size" style="background:#0f141d;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px 9px;font-size:13px;">
            <option value="448x256">448×256（快）</option>
            <option value="640x360">640×360（均衡）</option>
            <option value="720x405">720×405（清晰/OCR）</option>
          </select>
        </label>
        <label class="sm">margin 拒答阈值<input id="cfg-margin" class="num" type="number" step="0.1" value="1.0" /></label>
        <label class="sm">X 偏置补偿 (px)<input id="cfg-bias" class="num" type="number" step="1" value="-12" /></label>
        <button class="primary" style="margin-top:14px;" onclick="saveConfig()">应用配置</button>
      </div>
      <div class="row" style="margin-bottom:0;">
        <span style="font-size:12px; color:var(--muted);">快速预设：</span>
        <button onclick="preset('2b')">2B 默认 (m≥1.0, bias=-12)</button>
        <button onclick="preset('4b')">4B 精密 (m≥2.0, bias=0)</button>
      </div>
    </div>
  </section>
</main>

<script>
let lastHudSeq = -1;
let cfgLoaded = false;

async function api(path, body = {}) {
  const r = await fetch(path, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  });
  const d = await r.json();
  pollStatus();
  return d;
}

async function doWarmup() {
  const btn = document.getElementById('btn-warm');
  btn.disabled = true; btn.textContent = '预热中 (~25s)...';
  try { await api('/api/warmup'); } finally { btn.disabled = false; btn.textContent = 'Warmup 首帧'; }
}

async function doProbe() {
  const obj = document.getElementById('in-obj').value.trim();
  const res = await api('/api/probe', { obj });
  document.getElementById('outcome-box').textContent = JSON.stringify(res, null, 2);
}

async function runSkill(skill) {
  const obj = document.getElementById('in-obj').value.trim();
  const stop_dist_m = parseFloat(document.getElementById('in-stopm').value) || 0.9;
  const timeout_s = parseFloat(document.getElementById('in-timeout').value) || 25;
  const step_deg = parseFloat(document.getElementById('in-scan').value) || 45;
  await api('/api/skill', { skill, obj, stop_dist_m, timeout_s, step_deg });
}

async function runTurn(deg) {
  await api('/api/skill', { skill: 'turn', deg });
}

async function setDryRun(v) {
  await api('/api/dry_run', { dry_run: v });
}

async function saveConfig() {
  await api('/api/config', {
    base_url: document.getElementById('cfg-url').value.trim(),
    model: document.getElementById('cfg-model').value.trim(),
    input_size: document.getElementById('cfg-size').value,
    margin_threshold: parseFloat(document.getElementById('cfg-margin').value),
    x_bias_px_448: parseFloat(document.getElementById('cfg-bias').value),
    stop_dist_m: parseFloat(document.getElementById('in-stopm').value),
  });
}

function preset(p) {
  if (p === '2b') {
    document.getElementById('cfg-model').value = 'qwen35-2b-Q4_K_M';
    document.getElementById('cfg-margin').value = '1.0';
    document.getElementById('cfg-bias').value = '-12';
  } else {
    document.getElementById('cfg-model').value = 'qwen35-4b-Q4_K_M';
    document.getElementById('cfg-margin').value = '2.0';
    document.getElementById('cfg-bias').value = '0';
  }
  saveConfig();
}

function setBadge(id, text, cls) {
  const el = document.getElementById(id);
  el.textContent = text;
  el.className = 'badge ' + (cls || '');
}

async function pollStatus() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();

    setBadge('b-vlm', s.serverz_healthy ? 'VLM: 在线' : 'VLM: 离线', s.serverz_healthy ? 'ok' : 'err');
    setBadge('b-cam', s.camera_open ? 'OpenVR: 双目已连' : 'OpenVR: 未连接', s.camera_open ? 'ok' : 'warn');
    const oscTxt = s.osc.available
      ? (s.osc.feedback_confirmed ? 'OSC 9001: 速度就绪' : 'OSC 9001: 监听中')
      : ('OSC: ' + (s.osc.reason || '关'));
    setBadge('b-osc', oscTxt, s.osc.feedback_confirmed ? 'ok' : (s.osc.available ? 'warn' : ''));
    setBadge('b-mode', s.dry_run ? 'DRY-RUN（干跑）' : 'LIVE（实机下发）', s.dry_run ? 'warn' : 'ok');
    setBadge('b-estop', s.estop ? '⛔ E-STOP 锁死' : (s.task.running ? ('运行: ' + s.task.skill) : '空闲'), s.estop ? 'err' : (s.task.running ? 'warn' : 'ok'));

    if (!cfgLoaded && s.config) {
      cfgLoaded = true;
      document.getElementById('cfg-url').value = s.config.base_url;
      document.getElementById('cfg-model').value = s.config.model;
      if (s.config.input_size && s.config.input_size.length === 2) {
        document.getElementById('cfg-size').value = s.config.input_size[0] + 'x' + s.config.input_size[1];
      }
      document.getElementById('cfg-margin').value = s.config.margin_threshold;
      document.getElementById('cfg-bias').value = s.config.x_bias_px_448;
      document.getElementById('in-stopm').value = s.config.stop_dist_m;
    }

    const t = s.telemetry || {};
    document.getElementById('m-dist').textContent = t.dist_m != null ? (t.dist_m.toFixed(2) + ' m') : '--';
    document.getElementById('m-margin').textContent = t.vlm_margin != null ? ((t.vlm_visible ? '✓ ' : '✗ ') + t.vlm_margin.toFixed(2)) : '--';
    document.getElementById('m-clear').textContent = t.front_clear_m != null ? `${t.front_clear_m} / ${t.left_clear_m} / ${t.right_clear_m}m` : '--';
    document.getElementById('m-lat').textContent = `${t.vlm_wall_ms ?? '--'} / ${t.sgbm_ms ?? '--'} ms`;
    document.getElementById('m-ang').textContent = `${t.bearing_deg ?? '--'}° / ${t.steer_deg ?? '--'}°`;
    document.getElementById('m-mode').textContent = `${t.forward ?? '--'} · ${t.mode ?? '--'}`;
    const eu = s.euler_deg || {};
    document.getElementById('m-hmd').textContent = `${(eu.yaw_deg ?? 0).toFixed(1)}° / ${(eu.pitch_deg ?? 0).toFixed(1)}°`;
    document.getElementById('m-osc').textContent = s.osc.speed_mps != null ? (s.osc.speed_mps.toFixed(2) + ' m/s') : '--';

    if (s.task.last_outcome || s.task.last_error || s.camera_error) {
      document.getElementById('outcome-box').textContent = JSON.stringify(
        { last_outcome: s.task.last_outcome, last_error: s.task.last_error, camera_error: s.camera_error }, null, 2
      );
    }

    const hEl = document.getElementById('hist-list');
    hEl.innerHTML = (s.history || []).map(h =>
      `<div class="hist-row"><span class="t">${h.time}</span><b>${h.kind}</b> ${JSON.stringify(h)}</div>`
    ).join('');

    if (s.hud_seq !== lastHudSeq) {
      lastHudSeq = s.hud_seq;
      document.getElementById('hud-img').src = '/api/hud.jpg?seq=' + s.hud_seq;
    }
  } catch (e) {}
}

setInterval(pollStatus, 250);
pollStatus();
</script>
</body>
</html>
"""


def make_handler(state: NavV1AppState) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length") or "0")
            if n <= 0:
                return {}
            raw = self.rfile.read(n).decode("utf-8", errors="ignore")
            try:
                obj = json.loads(raw)
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                return {}

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                raw = _INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/status":
                self._send_json(state.status())
                return
            if path == "/api/hud.jpg":
                raw = state.get_hud_jpeg()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json({"error": "not_found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            body = self._read_json()
            if path == "/api/connect_camera":
                self._send_json(state.connect_camera())
            elif path == "/api/warmup":
                self._send_json(state.warmup())
            elif path == "/api/probe":
                self._send_json(state.probe_once(str(body.get("obj") or "")))
            elif path == "/api/skill":
                self._send_json(state.start_skill(body))
            elif path == "/api/cancel":
                self._send_json(state.cancel_task())
            elif path == "/api/estop":
                self._send_json(state.estop())
            elif path == "/api/resume":
                self._send_json(state.resume())
            elif path == "/api/dry_run":
                self._send_json(state.set_dry_run(bool(body.get("dry_run", True))))
            elif path == "/api/reset_pitch":
                self._send_json(state.reset_pitch())
            elif path == "/api/config":
                self._send_json(state.update_config(body))
            else:
                self._send_json({"error": "not_found"}, HTTPStatus.NOT_FOUND)

    return _Handler


def create_server(
    state: NavV1AppState,
    *,
    host: str = DEFAULT_UI_HOST,
    port: int = DEFAULT_UI_PORT,
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, int(port)), make_handler(state))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Nav V1 零训练双系统测试 Web UI")
    ap.add_argument("--host", default=DEFAULT_UI_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_UI_PORT)
    ap.add_argument("--server-url", default="http://127.0.0.1:18110")
    ap.add_argument("--model", default="qwen35-2b-Q4_K_M")
    ap.add_argument("--margin-thresh", type=float, default=1.0)
    ap.add_argument("--x-bias-px", type=float, default=-12.0)
    ap.add_argument("--stop-dist", type=float, default=0.90)
    ap.add_argument("--osc-listen-port", type=int, default=9001, help="0=禁用 OSC 速度监听")
    ap.add_argument("--auto-connect", action="store_true", help="启动时自动连接 OpenVR 双目")
    ap.add_argument("--open", action="store_true", help="自动打开浏览器")
    args = ap.parse_args(argv)

    state = NavV1AppState(
        server_url=args.server_url,
        model=args.model,
        margin_threshold=args.margin_thresh,
        x_bias_px_448=args.x_bias_px,
        stop_dist_m=args.stop_dist,
        osc_listen_port=args.osc_listen_port,
        auto_connect_camera=args.auto_connect,
    )
    httpd = create_server(state, host=args.host, port=args.port)
    url = f"http://{args.host}:{httpd.server_address[1]}/"
    print(f"[nav_v1.web_ui] listening at {url} (dry_run=True by default)", flush=True)
    if args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        httpd.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        httpd.server_close()
        state.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
