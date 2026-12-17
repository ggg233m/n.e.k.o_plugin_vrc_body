# -*- coding: utf-8 -*-
"""VRChat 真机 V1 异步双系统执行入口（OpenVR 双目 + Qwen3.5-2B + ``g5_output_bridge`` + OSC 堵转监听）。

异步双系统解耦设计：
- **System 2 后台线程（~2.7 Hz）**：持续消费最新左目 RGB，调用本地 ``serverz.exe``（Qwen3.5-2B 截停版
  + 首 token ``logprobs`` 拒答闸门），并将最新 ``bbox_2d`` 投影到对应时刻的双目点云得到 ``Target3D``。
- **System 1 前台控制环（~12–15 Hz，底层 HMD 通道由 ``OutputBridge`` 内部 60Hz 插值重发）**：
  每次收到自身下发的 ``(dyaw, dpitch)`` 即刻做几何角重投影，结合实时 CPU SGBM 双目净空扇区与
  VRChat OSC ``VelocityX/Z`` 回传速度执行 VFH+ 避障、精确减速刹车、丢失回找与自终止——全程不阻塞等待 VLM。

安全默认：
- ``dry_run=True`` 是默认值（**零 UDP 发包**）；CLI 需显式传 ``--live``，UI 需手动切到 LIVE。
- 任何退出路径（正常终止 / Ctrl-C / E-STOP / 异常）均在 ``finally`` 中 ``bridge.halt()``。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import threading
import time
import types
from typing import Any, Callable

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _ensure_root_pkg() -> None:
    if "neko_anyadance_body" not in sys.modules:
        pkg = types.ModuleType("neko_anyadance_body")
        pkg.__path__ = [str(_REPO_ROOT)]  # type: ignore[attr-defined]
        sys.modules["neko_anyadance_body"] = pkg


from research.tools.nav_v1.controller import (
    ActionCommand,
    ControllerConfig,
    NavController,
    NavOutcome,
    plan_turn_steps,
)
from research.tools.nav_v1.grounder import (
    CameraIntrinsics,
    GrounderConfig,
    GroundingResult,
    QwenBBoxGrounder,
)
from research.tools.nav_v1.replay import (
    RecordingFrame,
    make_contact_sheet,
    render_replay_frame_hud,
)
from research.tools.nav_v1.stereo_geometry import (
    ClearanceProfile,
    StereoGeometryConfig,
    Target3D,
    compute_clearance_profile,
    compute_stereo_points_sgbm,
    project_bbox_to_3d,
)


class OscVelocityMonitor:
    """只读监听 VRChat OSC 回传（默认 UDP 9001）获取 ``VelocityX/Z`` 本体速度。

    若 9001 端口已被主后端占用或无法绑定，优雅降级为不可用（返回 ``None``，不报错、不误判堵转）。
    """

    def __init__(self, listen_host: str = "127.0.0.1", listen_port: int = 9001) -> None:
        self.listen_host = str(listen_host)
        self.listen_port = int(listen_port)
        self._bridge: Any = None
        self.available: bool = False
        self.reason: str = "not_started"

    def start(self) -> bool:
        if self._bridge is not None:
            return self.available
        try:
            _ensure_root_pkg()
            from neko_anyadance_body.config import VrchatOscConfig
            from neko_anyadance_body.osc import VrchatOscBridge

            cfg = VrchatOscConfig(
                enabled=True,
                listen_host=self.listen_host,
                listen_port=self.listen_port,
                send_host="127.0.0.1",
                send_port=9000,
                allowed_sender="127.0.0.1",
            )
            br = VrchatOscBridge(cfg)
            br.start()
            snap = br.snapshot(include_parameters=False)
            listener_ok = (
                bool(snap.get("receiver_listening", False))
                and bool(snap.get("thread_alive", False))
                and not snap.get("last_error")
            )
            if not listener_ok:
                err = snap.get("last_error") or "osc_listener_failed"
                try:
                    br.stop(timeout=1.0)
                except Exception:
                    pass
                self.available = False
                self.reason = str(err)
                return False
            self._bridge = br
            self.available = True
            self.reason = "listening"
            return True
        except Exception as exc:
            self.available = False
            self.reason = f"{type(exc).__name__}: {exc}"
            return False

    def read_speed_mps(self, *, max_age_ms: int = 800) -> float | None:
        """返回水平速度（m/s）；未证实当前 Avatar 支持 VelocityX/Z 或未监听时返回 None。"""
        br = self._bridge
        if br is None or not self.available:
            return None
        try:
            fb = br.motion_feedback(max_age_ms=max_age_ms)
        except Exception:
            return None
        if not fb.get("horizontal_feedback_confirmed"):
            return None
        if fb.get("available") and fb.get("horizontal_speed_mps") is not None:
            return float(fb["horizontal_speed_mps"])
        # 已证实该 Avatar 会回传 VelocityX/Z，静默超过 max_age_ms 表示静止
        return 0.0

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "available": self.available,
            "listen_port": self.listen_port,
            "reason": self.reason,
            "speed_mps": None,
            "feedback_confirmed": False,
        }
        br = self._bridge
        if br is not None and self.available:
            try:
                fb = br.motion_feedback(max_age_ms=800)
                out["feedback_confirmed"] = bool(fb.get("horizontal_feedback_confirmed"))
                out["speed_mps"] = self.read_speed_mps(max_age_ms=800)
                out["link_age_ms"] = fb.get("link_age_ms")
            except Exception:
                pass
        return out

    def stop(self) -> None:
        br = self._bridge
        self._bridge = None
        self.available = False
        if br is not None:
            try:
                br.stop(timeout=1.5)
            except Exception:
                pass


class OpenVRStereoCapture:
    """复用 ``backend/openvr_mirror.py`` 同步抓取左右眼 RGB 与真实投影内参。"""

    def __init__(self, stereo_size: tuple[int, int] = (720, 405)) -> None:
        self.stereo_size = (int(stereo_size[0]), int(stereo_size[1]))
        self._openvr: Any = None
        self._system: Any = None
        self._device: Any = None
        self._context: Any = None
        self._left_eye: Any = None
        self._right_eye: Any = None
        self.intrinsics: CameraIntrinsics | None = None
        self.last_error: str | None = None

    @property
    def is_open(self) -> bool:
        return self._left_eye is not None and self._right_eye is not None

    def open(self) -> CameraIntrinsics:
        import openvr
        from backend.openvr_mirror import (
            MirrorEye,
            create_device,
            projection_intrinsics,
        )

        self._openvr = openvr
        openvr.init(openvr.VRApplication_Background)
        self._system = openvr.VRSystem()
        compositor = openvr.VRCompositor()
        self._device, self._context = create_device()
        self._left_eye = MirrorEye(
            compositor, self._device, self._context, openvr.Eye_Left, gpu_downscale=self.stereo_size
        )
        self._right_eye = MirrorEye(
            compositor, self._device, self._context, openvr.Eye_Right, gpu_downscale=self.stereo_size
        )
        src_w = int(self._left_eye.desc["Width"])
        src_h = int(self._left_eye.desc["Height"])
        fx, fy, cx, cy = projection_intrinsics(
            self._system, openvr.Eye_Left, self.stereo_size, (src_w, src_h)
        )
        self.intrinsics = CameraIntrinsics(
            width=self.stereo_size[0],
            height=self.stereo_size[1],
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
        )
        self.last_error = None
        return self.intrinsics

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        from backend.openvr_mirror import read_stereo

        if self._left_eye is None or self._right_eye is None:
            raise RuntimeError("OpenVRStereoCapture is not open")
        left_rgb, right_rgb = read_stereo(self._left_eye, self._right_eye, self.stereo_size)
        if left_rgb is None or right_rgb is None:
            raise RuntimeError("read_stereo returned None")
        return left_rgb, right_rgb

    def close(self) -> None:
        for eye in (self._left_eye, self._right_eye):
            if eye is not None:
                try:
                    eye.close()
                except Exception:
                    pass
        self._left_eye = None
        self._right_eye = None
        if self._openvr is not None:
            try:
                self._openvr.shutdown()
            except Exception:
                pass
            self._openvr = None


class AsyncVlmWorker:
    """后台异步 System 2 线程：始终消费最新一帧，不积压队列。"""

    def __init__(
        self,
        grounder: QwenBBoxGrounder,
        obj: str,
        geo_cfg: StereoGeometryConfig,
    ) -> None:
        self._grounder = grounder
        self._obj = obj
        self._geo_cfg = geo_cfg
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = threading.Event()
        self._pending: tuple[np.ndarray, np.ndarray, CameraIntrinsics, float, float, float] | None = None
        self._latest: tuple[int, GroundingResult, Target3D | None, float, float, float] | None = None
        self._seq = 0
        self._thread = threading.Thread(target=self._run, name="nav-v1-vlm", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(
        self,
        left_rgb: np.ndarray,
        pts_cam: np.ndarray,
        intrinsics: CameraIntrinsics,
        yaw_ccw_deg: float,
        pitch_up_deg: float,
        captured_s: float,
    ) -> None:
        with self._lock:
            self._pending = (left_rgb, pts_cam, intrinsics, yaw_ccw_deg, pitch_up_deg, captured_s)
        self._event.set()

    def poll_latest(
        self, last_seq: int
    ) -> tuple[int, GroundingResult, Target3D | None, float, float, float] | None:
        with self._lock:
            if self._latest is None or self._latest[0] <= last_seq:
                return None
            return self._latest

    def stop(self) -> None:
        self._stop.set()
        self._event.set()
        self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._event.wait(timeout=0.1)
            self._event.clear()
            if self._stop.is_set():
                break
            with self._lock:
                job = self._pending
                self._pending = None
            if job is None:
                continue
            left_rgb, pts_cam, intr, cap_yaw_deg, cap_pitch_deg, cap_s = job
            g_res = self._grounder.locate(left_rgb, self._obj, intr)
            t3d = (
                project_bbox_to_3d(
                    g_res.bbox_norm,
                    pts_cam,
                    intr,
                    self._geo_cfg,
                    pitch_up_deg=cap_pitch_deg,
                )
                if g_res.visible
                else None
            )
            with self._lock:
                self._seq += 1
                self._latest = (self._seq, g_res, t3d, cap_yaw_deg, cap_pitch_deg, cap_s)


class LiveNavV1:
    """封装 ``turn`` / ``look_at`` / ``approach`` / ``scan_for`` 四个真机自终止原语 + HUD/OSC 遥测。"""

    def __init__(
        self,
        *,
        grounder_cfg: GrounderConfig | None = None,
        geo_cfg: StereoGeometryConfig | None = None,
        controller_cfg: ControllerConfig | None = None,
        dry_run: bool = True,
        stereo_size: tuple[int, int] = (720, 405),
        loop_hz: float = 12.0,
        hold_ms: int = 220,
        smooth_ms: int = 90,
        osc_listen_port: int | None = 9001,
        out_dir: str | Path | None = None,
        on_hud_frame: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
    ) -> None:
        self.grounder = QwenBBoxGrounder(grounder_cfg)
        self.geo_cfg = geo_cfg or StereoGeometryConfig()
        self.ctrl_cfg = controller_cfg or ControllerConfig()
        self.dry_run = bool(dry_run)
        self.loop_hz = max(2.0, float(loop_hz))
        self.hold_ms = int(hold_ms)
        self.smooth_ms = int(smooth_ms)
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self._on_hud_frame = on_hud_frame
        self._capture = OpenVRStereoCapture(stereo_size=stereo_size)
        self._osc_mon = (
            OscVelocityMonitor(listen_port=osc_listen_port)
            if osc_listen_port is not None and osc_listen_port > 0
            else None
        )
        self._bridge: Any = None
        self._matcher: Any = None
        self._lock = threading.Lock()
        self._last_hud_bgr: np.ndarray | None = None
        self._last_telemetry: dict[str, Any] = {}

    @property
    def camera_open(self) -> bool:
        return self._capture.is_open

    def open(self, *, need_camera: bool = True, warmup_vlm: bool = True) -> None:
        from research.tools.g5_output_bridge import OutputBridge

        if self._bridge is None:
            self._bridge = OutputBridge(
                mode="direct",
                dry_run=self.dry_run,
                smooth_ms=self.smooth_ms,
                watchdog_timeout_s=1.5,
            )
        if self._osc_mon is not None:
            self._osc_mon.start()
        if need_camera and not self._capture.is_open:
            intr = self._capture.open()
            from backend.nav_mapping import disparity_range_px, make_sgbm

            self._matcher = make_sgbm(disparity_range_px(intr.fx))
            if warmup_vlm and self.grounder.health():
                left_rgb, _ = self._capture.read()
                self.grounder.warmup(left_rgb)

    def close(self) -> None:
        if self._osc_mon is not None:
            self._osc_mon.stop()
        if self._bridge is not None:
            try:
                self._bridge.halt("nav_v1_close")
            except Exception:
                pass
            try:
                self._bridge.close()
            except Exception:
                pass
            self._bridge = None
        self._capture.close()

    def set_dry_run(self, dry_run: bool) -> None:
        self.dry_run = bool(dry_run)
        if self._bridge is not None:
            self._bridge.set_dry_run(self.dry_run)

    def emergency_stop(self) -> None:
        if self._bridge is not None:
            self._bridge.emergency_stop()

    def resume(self) -> None:
        if self._bridge is not None:
            self._bridge.resume()

    def reset_pitch(self) -> dict[str, Any]:
        if self._bridge is None:
            return {"ok": False, "reason": "bridge_not_open"}
        return self._bridge.reset_pitch()

    def bridge_status(self) -> dict[str, Any]:
        if self._bridge is None:
            return {"open": False, "dry_run": self.dry_run, "estop": False}
        st = self._bridge.status()
        st["open"] = True
        st["euler_deg"] = self._current_euler_deg()
        return st

    def osc_status(self) -> dict[str, Any]:
        if self._osc_mon is None:
            return {"available": False, "reason": "disabled"}
        return self._osc_mon.status()

    def update_config(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        margin_threshold: float | None = None,
        x_bias_px_448: float | None = None,
        stop_dist_m: float | None = None,
        input_size: tuple[int, int] | None = None,
    ) -> None:
        gc = self.grounder.cfg
        new_gc = GrounderConfig(
            base_url=base_url if base_url is not None else gc.base_url,
            model=model if model is not None else gc.model,
            input_size=tuple(int(v) for v in input_size) if input_size is not None else gc.input_size,
            jpeg_quality=gc.jpeg_quality,
            timeout_s=gc.timeout_s,
            max_tokens=gc.max_tokens,
            stop_sequences=gc.stop_sequences,
            use_logprobs=gc.use_logprobs,
            top_logprobs=gc.top_logprobs,
            margin_threshold=float(margin_threshold) if margin_threshold is not None else gc.margin_threshold,
            x_bias_px_448=float(x_bias_px_448) if x_bias_px_448 is not None else gc.x_bias_px_448,
        )
        self.grounder = QwenBBoxGrounder(new_gc)
        if stop_dist_m is not None:
            self.ctrl_cfg = ControllerConfig(**{**asdict(self.ctrl_cfg), "stop_dist_m": float(stop_dist_m)})

    def _current_euler_deg(self) -> dict[str, float]:
        """返回无万向节翻转的 (yaw_deg, pitch_deg, roll_deg)。

        ⚠️ 不能直接用 ``sink.head_euler_deg()``：其四元数欧拉角分解在 ``|yaw| > 90°`` 时会
        发生万向节翻转，把 ``pitch_deg`` 突然跳成 ``180°``、``yaw_deg`` 折返到 ``180°-yaw``，
        导致 ``approach`` 把头猛压进地板且延迟补偿偏差 ±120°。直接读取 ``_interpolated_angles_rad()``
        即可获得精确连续的当前插值偏航/俯仰角。
        """
        if self._bridge is None:
            return {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
        sink = getattr(self._bridge, "_sink", None)
        if sink is not None and hasattr(sink, "_interpolated_angles_rad"):
            try:
                import math

                y_rad, p_rad = sink._interpolated_angles_rad()
                return {
                    "yaw_deg": round(math.degrees(float(y_rad)), 3),
                    "pitch_deg": round(math.degrees(float(p_rad)), 3),
                    "roll_deg": 0.0,
                }
            except Exception:
                pass
        if sink is not None and hasattr(sink, "head_euler_deg"):
            try:
                return dict(sink.head_euler_deg())
            except Exception:
                pass
        return {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}

    def _current_target_yaw_pitch_deg(self) -> tuple[float, float]:
        """返回 bridge 内部已下发的目标 (yaw_ccw_deg, pitch_up_deg)（不含平滑斜坡滞后）。"""
        if self._bridge is None:
            return 0.0, 0.0
        sink = getattr(self._bridge, "_sink", None)
        if sink is not None and hasattr(sink, "yaw_rad") and hasattr(sink, "pitch_rad"):
            import math
            return math.degrees(float(sink.yaw_rad)), math.degrees(float(sink.pitch_rad))
        eu = self._current_euler_deg()
        return float(eu.get("yaw_deg", 0.0)), float(eu.get("pitch_deg", 0.0))

    def _current_pitch_up_deg(self) -> float:
        return float(self._current_euler_deg().get("pitch_deg", 0.0))

    def _send_cmd(self, cmd: ActionCommand) -> dict[str, Any]:
        assert self._bridge is not None
        return self._bridge.send(cmd.to_bridge_action(), hold_ms=self.hold_ms)

    def _publish_hud(self, panel_bgr: np.ndarray, telemetry: dict[str, Any]) -> None:
        with self._lock:
            self._last_hud_bgr = panel_bgr
            self._last_telemetry = dict(telemetry)
        if self._on_hud_frame is not None:
            try:
                self._on_hud_frame(panel_bgr, telemetry)
            except Exception:
                pass

    def capture_preview_hud(self) -> tuple[np.ndarray, dict[str, Any]] | None:
        """空闲态抓一帧 OpenVR 双目 + 4m SGBM 障碍雷达，供测试 UI 实时预览。"""
        if not self._capture.is_open or self._capture.intrinsics is None:
            return None
        intr = self._capture.intrinsics
        t0 = time.perf_counter()
        left_rgb, right_rgb = self._capture.read()
        pitch_up = self._current_pitch_up_deg()
        pts_cam = compute_stereo_points_sgbm(
            left_rgb, right_rgb, intr, self.geo_cfg, matcher=self._matcher, step=2
        )
        clearance = compute_clearance_profile(pts_cam, self.geo_cfg, pitch_up_deg=pitch_up)
        sgbm_ms = (time.perf_counter() - t0) * 1000.0
        osc_spd = self._osc_mon.read_speed_mps() if self._osc_mon is not None else None
        rf = RecordingFrame(
            kf_idx=0,
            timestamp_s=time.monotonic(),
            left_rgb=left_rgb,
            right_rgb=right_rgb,
            pts_cam_track=pts_cam,
            intrinsics=intr,
            world_scale=self.geo_cfg.world_scale,
            eye_height_m=self.geo_cfg.default_eye_height_m,
            yaw_ccw_deg=float(self._current_euler_deg().get("yaw_deg", 0.0)),
            pitch_up_deg=pitch_up,
            pos_xy_track=(0.0, 0.0),
            osc_speed_mps=osc_spd,
        )
        cmd = ActionCommand(stop=True, mode="preview")
        panel = render_replay_frame_hud(
            rf, None, None, clearance, cmd, None, is_vlm_keyframe=False, geo_cfg=self.geo_cfg
        )
        tele = {
            "mode": "preview",
            "sgbm_ms": round(sgbm_ms, 1),
            "front_clear_m": clearance.front_clear_m,
            "left_clear_m": clearance.left_clear_m,
            "right_clear_m": clearance.right_clear_m,
            "floor_z_world_m": clearance.floor_z_world_m,
            "osc_speed_mps": None if osc_spd is None else round(osc_spd, 3),
            "pitch_up_deg": round(pitch_up, 2),
        }
        self._publish_hud(panel, tele)
        return panel, tele

    def turn(
        self,
        delta_yaw_ccw_deg: float,
        *,
        max_step_deg: float = 15.0,
        cancel_event: threading.Event | None = None,
    ) -> NavOutcome:
        """精确确定性转向（正=左转，负=右转），零 VLM 调用。"""
        cmds = plan_turn_steps(delta_yaw_ccw_deg, max_step_deg=max_step_deg)
        executed = 0
        for cmd in cmds:
            if cancel_event is not None and cancel_event.is_set():
                if self._bridge is not None:
                    self._bridge.halt("turn_cancelled")
                return NavOutcome(status="cancelled", obj="", reason="cancelled_by_user", steps=executed)
            self._send_cmd(cmd)
            executed += 1
            if not cmd.stop:
                time.sleep(max(0.08, self.smooth_ms / 1000.0))
        return NavOutcome(
            status="turned",
            obj="",
            reason=f"turned {delta_yaw_ccw_deg:+.1f} deg",
            steps=executed,
        )

    def _run_closed_loop(
        self,
        obj: str,
        *,
        mode: str,
        timeout_s: float = 25.0,
        stop_dist_m: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> NavOutcome:
        if not self.grounder.health():
            return NavOutcome(status="blocked", obj=obj, reason="serverz_unhealthy")
        if not self._capture.is_open or self._capture.intrinsics is None:
            return NavOutcome(status="blocked", obj=obj, reason="openvr_camera_not_open")

        cfg = (
            ControllerConfig(**{**asdict(self.ctrl_cfg), "stop_dist_m": float(stop_dist_m)})
            if stop_dist_m is not None
            else self.ctrl_cfg
        )
        ctrl = NavController(obj=obj, config=cfg)
        worker = AsyncVlmWorker(self.grounder, obj, self.geo_cfg)
        worker.start()

        t_start = time.monotonic()
        t_prev = t_start
        period_s = 1.0 / self.loop_hz
        last_vlm_seq = 0
        latest_g: GroundingResult | None = None
        latest_t3d: Target3D | None = None
        intr = self._capture.intrinsics
        saved_panels: list[np.ndarray] = []
        frame_idx = 0

        try:
            while (time.monotonic() - t_start) < timeout_s:
                if cancel_event is not None and cancel_event.is_set():
                    self._bridge.halt("cancelled")
                    return NavOutcome(status="cancelled", obj=obj, reason="cancelled_by_user", steps=frame_idx)

                t_loop = time.monotonic()
                dt_s = max(0.02, min(0.35, t_loop - t_prev)) if frame_idx > 0 else period_s
                t_prev = t_loop

                # 抓帧同时记录此刻实际渲染的 HMD 姿态，用于异步 VLM 返回后的延迟补偿
                cap_euler = self._current_euler_deg()
                cap_yaw_deg = float(cap_euler.get("yaw_deg", 0.0))
                cap_pitch_deg = float(cap_euler.get("pitch_deg", 0.0))
                left_rgb, right_rgb = self._capture.read()
                osc_spd = self._osc_mon.read_speed_mps() if self._osc_mon is not None else None

                t_geo0 = time.perf_counter()
                pts_cam = compute_stereo_points_sgbm(
                    left_rgb,
                    right_rgb,
                    intr,
                    self.geo_cfg,
                    matcher=self._matcher,
                    step=2,
                )
                worker.submit(left_rgb, pts_cam, intr, cap_yaw_deg, cap_pitch_deg, t_loop)

                polled = worker.poll_latest(last_vlm_seq)
                got_new_vlm = polled is not None
                if polled is not None:
                    last_vlm_seq, latest_g, latest_t3d, vlm_cap_yaw, vlm_cap_pitch, _cap_s = polled
                    # Smith Predictor 延迟补偿：扣掉从该帧抓拍到当前已经发出的 HMD 转向增量
                    cur_tgt_yaw, cur_tgt_pitch = self._current_target_yaw_pitch_deg()
                    dyaw_since_cap = ((cur_tgt_yaw - vlm_cap_yaw + 180.0) % 360.0) - 180.0
                    dpitch_since_cap = cur_tgt_pitch - vlm_cap_pitch
                    ctrl.update_observation(
                        latest_g,
                        latest_t3d,
                        now_s=t_loop,
                        ego_delta_yaw_since_capture_deg=dyaw_since_cap,
                        ego_delta_pitch_since_capture_deg=dpitch_since_cap,
                    )

                clearance: ClearanceProfile = compute_clearance_profile(
                    pts_cam,
                    self.geo_cfg,
                    pitch_up_deg=cap_pitch_deg,
                    exclude_target=latest_t3d,
                )
                sgbm_ms = (time.perf_counter() - t_geo0) * 1000.0

                if mode == "look_at":
                    cmd, outcome = ctrl.step_look_at(now_s=t_loop, dt_s=dt_s)
                else:
                    cmd, outcome = ctrl.step_approach(
                        clearance,
                        now_s=t_loop,
                        dt_s=dt_s,
                        current_pitch_up_deg=cap_pitch_deg,
                        osc_speed_mps=osc_spd,
                    )

                self._send_cmd(cmd)
                if not cmd.stop and (abs(cmd.delta_yaw_ccw_deg) > 1e-3 or abs(cmd.delta_pitch_up_deg) > 1e-3):
                    ctrl.apply_ego_rotation(cmd.delta_yaw_ccw_deg, cmd.delta_pitch_up_deg)

                # 生成 HUD 供 UI 直播 & 关键帧留档
                rf = RecordingFrame(
                    kf_idx=frame_idx,
                    timestamp_s=t_loop,
                    left_rgb=left_rgb,
                    right_rgb=right_rgb,
                    pts_cam_track=pts_cam,
                    intrinsics=intr,
                    world_scale=self.geo_cfg.world_scale,
                    eye_height_m=self.geo_cfg.default_eye_height_m,
                    yaw_ccw_deg=cap_yaw_deg,
                    pitch_up_deg=cap_pitch_deg,
                    pos_xy_track=(0.0, 0.0),
                    osc_speed_mps=osc_spd,
                )
                panel = render_replay_frame_hud(
                    rf,
                    latest_g,
                    latest_t3d,
                    clearance,
                    cmd,
                    outcome,
                    tracked_bearing_deg=ctrl.target.bearing_ccw_deg if ctrl.target.seen_count > 0 else None,
                    is_vlm_keyframe=got_new_vlm,
                    geo_cfg=self.geo_cfg,
                )
                tele = {
                    "mode": cmd.mode,
                    "skill": mode,
                    "obj": obj,
                    "step": frame_idx,
                    "vlm_visible": None if latest_g is None else latest_g.visible,
                    "vlm_margin": None if (latest_g is None or latest_g.margin is None) else round(latest_g.margin, 3),
                    "vlm_wall_ms": None if latest_g is None else round(latest_g.wall_ms, 1),
                    "sgbm_ms": round(sgbm_ms, 1),
                    "dist_m": None if ctrl.target.dist_m is None else round(ctrl.target.dist_m, 3),
                    "bearing_deg": round(ctrl.target.bearing_ccw_deg, 2) if ctrl.target.seen_count else None,
                    "steer_deg": round(cmd.steer_heading_deg, 2),
                    "forward": round(cmd.forward_axis, 3),
                    "front_clear_m": clearance.front_clear_m,
                    "left_clear_m": clearance.left_clear_m,
                    "right_clear_m": clearance.right_clear_m,
                    "osc_speed_mps": None if osc_spd is None else round(osc_spd, 3),
                    "outcome": None if outcome is None else outcome.status,
                }
                self._publish_hud(panel, tele)
                if self.out_dir is not None and (got_new_vlm or outcome is not None or frame_idx == 0):
                    if len(saved_panels) < 24:
                        saved_panels.append(panel)

                frame_idx += 1
                if outcome is not None:
                    self._bridge.halt(f"outcome:{outcome.status}")
                    return outcome

                sleep_s = period_s - (time.monotonic() - t_loop)
                if sleep_s > 0.002:
                    time.sleep(sleep_s)

            self._bridge.halt("timeout")
            return NavOutcome(
                status="timeout",
                obj=obj,
                reason=f"{mode} timed out after {timeout_s:.1f}s",
                bearing_ccw_deg=round(ctrl.target.bearing_ccw_deg, 2) if ctrl.target.seen_count else None,
                dist_m=None if ctrl.target.dist_m is None else round(ctrl.target.dist_m, 3),
                margin=ctrl.target.margin,
                steps=frame_idx,
            )
        finally:
            worker.stop()
            if self._bridge is not None:
                self._bridge.halt("loop_exit")
            if self.out_dir is not None and saved_panels:
                try:
                    self.out_dir.mkdir(parents=True, exist_ok=True)
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    sheet = make_contact_sheet(saved_panels, cols=2)
                    cv2.imwrite(
                        str(self.out_dir / f"live_{mode}_{ts}.jpg"),
                        sheet,
                        [cv2.IMWRITE_JPEG_QUALITY, 90],
                    )
                except Exception:
                    pass

    def look_at(
        self,
        obj: str,
        *,
        timeout_s: float = 12.0,
        cancel_event: threading.Event | None = None,
    ) -> NavOutcome:
        return self._run_closed_loop(obj, mode="look_at", timeout_s=timeout_s, cancel_event=cancel_event)

    def approach(
        self,
        obj: str,
        *,
        stop_dist_m: float = 0.90,
        timeout_s: float = 30.0,
        cancel_event: threading.Event | None = None,
    ) -> NavOutcome:
        return self._run_closed_loop(
            obj, mode="approach", timeout_s=timeout_s, stop_dist_m=stop_dist_m, cancel_event=cancel_event
        )

    def scan_for(
        self,
        obj: str,
        *,
        step_deg: float = 45.0,
        max_deg: float = 360.0,
        cancel_event: threading.Event | None = None,
    ) -> NavOutcome:
        """原地分步扫描 360° 寻找视野外目标，一旦 ``margin >= thresh`` 立刻居中返回。"""
        if not self._capture.is_open or self._capture.intrinsics is None:
            return NavOutcome(status="blocked", obj=obj, reason="openvr_camera_not_open")
        intr = self._capture.intrinsics
        turned = 0.0
        steps = 0
        while turned < max_deg + 1e-3:
            if cancel_event is not None and cancel_event.is_set():
                return NavOutcome(status="cancelled", obj=obj, reason="cancelled_by_user", steps=steps)
            left_rgb, right_rgb = self._capture.read()
            g_res = self.grounder.locate(left_rgb, obj, intr)
            steps += 1
            # 顺手刷新一帧 HUD，让 UI 看到扫描过程
            try:
                pts = compute_stereo_points_sgbm(left_rgb, right_rgb, intr, self.geo_cfg, matcher=self._matcher, step=2)
                clr = compute_clearance_profile(pts, self.geo_cfg, pitch_up_deg=self._current_pitch_up_deg())
                rf = RecordingFrame(
                    kf_idx=steps, timestamp_s=time.monotonic(), left_rgb=left_rgb, right_rgb=right_rgb,
                    pts_cam_track=pts, intrinsics=intr, world_scale=self.geo_cfg.world_scale,
                    eye_height_m=self.geo_cfg.default_eye_height_m, yaw_ccw_deg=0.0,
                    pitch_up_deg=self._current_pitch_up_deg(), pos_xy_track=(0.0, 0.0), osc_speed_mps=None,
                )
                panel = render_replay_frame_hud(
                    rf, g_res, None, clr, ActionCommand(delta_yaw_ccw_deg=step_deg, mode="scan"), None,
                    is_vlm_keyframe=True, geo_cfg=self.geo_cfg,
                )
                self._publish_hud(panel, {"mode": "scan", "obj": obj, "step": steps, "vlm_visible": g_res.visible, "vlm_margin": g_res.margin})
            except Exception:
                pass
            if g_res.visible:
                return self.look_at(obj, timeout_s=8.0, cancel_event=cancel_event)
            if turned + abs(step_deg) > max_deg + 1e-3:
                break
            self.turn(step_deg, cancel_event=cancel_event)
            turned += abs(step_deg)
            time.sleep(0.15)
        return NavOutcome(
            status="not_found",
            obj=obj,
            reason=f"scanned {turned:.0f} deg without seeing target",
            steps=steps,
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="VRChat 真机 V1 双系统控制器")
    ap.add_argument("action", choices=("turn", "look-at", "approach", "scan-for"))
    ap.add_argument("--obj", default="", help="目标物体英文描述")
    ap.add_argument("--deg", type=float, default=45.0, help="turn 模式的转角（度，左正右负）")
    ap.add_argument("--stop-m", type=float, default=0.90, help="approach 停止距离（世界米）")
    ap.add_argument("--timeout", type=float, default=25.0)
    ap.add_argument("--url", default="http://127.0.0.1:18110")
    ap.add_argument("--model", default="qwen35-2b-Q4_K_M")
    ap.add_argument("--margin-thresh", type=float, default=1.0)
    ap.add_argument("--x-bias-px", type=float, default=-12.0)
    ap.add_argument("--osc-listen-port", type=int, default=9001, help="0=禁用 OSC 速度监听")
    ap.add_argument("--out", default=".tmp/nav_v1_live", help="保存真机 HUD 联系表目录")
    ap.add_argument("--live", action="store_true", help="显式开启真实 UDP 下发（默认 dry_run）")
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args(argv)

    runner = LiveNavV1(
        grounder_cfg=GrounderConfig(
            base_url=args.url,
            model=args.model,
            margin_threshold=args.margin_thresh,
            x_bias_px_448=args.x_bias_px,
        ),
        dry_run=not args.live,
        osc_listen_port=args.osc_listen_port,
        out_dir=args.out,
    )
    need_cam = args.action != "turn"
    try:
        runner.open(need_camera=need_cam, warmup_vlm=not args.no_warmup)
        if args.action == "turn":
            out = runner.turn(args.deg)
        elif args.action == "look-at":
            out = runner.look_at(args.obj, timeout_s=args.timeout)
        elif args.action == "approach":
            out = runner.approach(args.obj, stop_dist_m=args.stop_m, timeout_s=args.timeout)
        else:
            out = runner.scan_for(args.obj)
        print(json.dumps(asdict(out), ensure_ascii=False, indent=2))
        return 0
    finally:
        runner.close()


if __name__ == "__main__":
    raise SystemExit(main())
