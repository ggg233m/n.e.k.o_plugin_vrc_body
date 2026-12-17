# -*- coding: utf-8 -*-
"""System 1: 60Hz 确定性局部避障与自终止原语控制器（纯 Python / 零 IO 依赖）。

与 ``g5_output_bridge.OutputBridge.send()`` 严格对齐的符号约定：
- ``delta_yaw_ccw_deg > 0``：向左转（CCW），对应 ``correction_deg = +delta_yaw_ccw_deg``；
- ``delta_pitch_up_deg > 0``：向上抬头，对应 G5 的 ``pitch_deg = -delta_pitch_up_deg``
  （``OutputBridge`` 内部再取一次负还原为 ``hmd_pitch_deg = +delta_pitch_up_deg``）。
- ``forward_axis ∈ [0, 1]``：前进油门；``strafe_axis ∈ [-1, 1]``：右正左负横移。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from .grounder import GroundingResult
from .stereo_geometry import ClearanceProfile, Target3D


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


@dataclass(frozen=True)
class ControllerConfig:
    """System 1 局部规划、避障与停靠参数。"""

    # ---- LookAt 居中（全部按 deg/s 角速度限幅，与循环帧率 2Hz/15Hz/60Hz 完全无关） ----
    center_yaw_tol_deg: float = 6.0
    center_pitch_tol_deg: float = 8.0
    kp_yaw_rate: float = 1.6          # 1/s：偏 20° 时角速度约 32 deg/s
    kp_pitch_rate: float = 1.2        # 1/s
    max_yaw_rate_dps: float = 55.0    # 最大转向角速度（deg/s），绝不再出现 200°/s 陀螺仪
    max_pitch_rate_dps: float = 35.0
    max_yaw_step_deg: float = 18.0    # 单拍绝对上限（保护大 dt 回放）
    max_pitch_step_deg: float = 10.0
    pitch_limit_deg: float = 35.0
    enable_pitch_tracking: bool = True
    approach_level_pitch: bool = True  # approach 期间自动把抬头角平缓回正到 0°，避免仰头看天

    # ---- Approach 速度与到达 ----
    stop_dist_m: float = 0.90
    slowdown_dist_m: float = 2.10
    max_forward_axis: float = 0.65
    min_creep_forward_axis: float = 0.18
    hard_turn_deg: float = 28.0
    hard_front_stop_m: float = 0.48   # 物理安全底线：正前净空 <= 0.48m 时严禁前进
    arrival_bearing_tol_deg: float = 24.0
    arrival_confirm_frames: int = 2
    # 无双目深度或镜面/玻璃穿透时的近墙+大框到达判据
    fallback_arrival_box_h: float = 0.55
    fallback_arrival_box_area: float = 0.35
    fallback_max_bg_area: float = 0.78
    mirror_close_front_m: float = 0.70  # 正前已贴墙 <=0.70m 且目标框占满半屏 → 判到达

    # ---- 极坐标 VFH+ 避障 ----
    min_passable_clear_m: float = 0.65
    safe_clear_m: float = 1.65
    avoid_w_goal: float = 1.0
    avoid_w_smooth: float = 0.55
    avoid_w_obs: float = 42.0
    all_blocked_clear_m: float = 0.55

    # ---- 丢失与 OSC 堵转自终止 ----
    lost_max_obs: int = 4
    lost_scan_rate_dps: float = 28.0  # 丢失回找角速度（deg/s，15Hz 下每拍仅 ~1.9°）
    lost_scan_step_deg: float = 14.0  # 单拍绝对上限（供大 dt 回放）
    obs_stale_timeout_s: float = 1.8
    stall_speed_mps: float = 0.08
    stall_recover_s: float = 1.2
    stall_abort_s: float = 3.0


@dataclass
class TrackedTarget:
    """跨帧跟踪中的目标状态（车体相对极坐标，随自身 HMD 旋转在 60Hz 实时重投影）。"""

    obj: str
    bearing_ccw_deg: float = 0.0
    elev_up_deg: float = 0.0
    dist_m: float | None = None
    raw_dist_m: float | None = None
    box_w_frac: float = 0.0
    box_h_frac: float = 0.0
    box_area_frac: float = 0.0
    margin: float | None = None
    last_seen_s: float = -1.0
    seen_count: int = 0
    lost_streak: int = 0
    last_known_side: float = 1.0  # +1 左, -1 右（丢失时朝最后可见方向回找）


@dataclass(frozen=True)
class ActionCommand:
    """单拍控制指令（可直转 ``OutputBridge.send()``）。"""

    delta_yaw_ccw_deg: float = 0.0
    delta_pitch_up_deg: float = 0.0
    forward_axis: float = 0.0
    strafe_axis: float = 0.0
    backward: bool = False
    stop: bool = False
    mode: str = "idle"
    steer_heading_deg: float = 0.0
    steer_clear_m: float = 0.0
    reason: str = ""

    def to_bridge_action(self) -> dict[str, Any]:
        """转为 ``g5_output_bridge.OutputBridge.send()`` 接受的标准字典。

        符号核对（``g5_output_bridge.py`` L36-54）：
        - ``correction_deg`` 正值 = 左转（CCW），与 ``delta_yaw_ccw_deg`` 同号；
        - ``pitch_deg`` 正值 = 低头（G5 口径），故传入 ``-delta_pitch_up_deg``。
        """
        return {
            "correction_deg": round(float(self.delta_yaw_ccw_deg), 3),
            "yaw_deg": round(float(-self.delta_yaw_ccw_deg), 3),
            "pitch_deg": round(float(-self.delta_pitch_up_deg), 3),
            "forward_axis": round(_clamp(self.forward_axis, 0.0, 1.0), 4),
            "strafe_axis": round(_clamp(self.strafe_axis, -1.0, 1.0), 4),
            "backward": bool(self.backward),
            "stop": bool(self.stop),
        }


@dataclass(frozen=True)
class NavOutcome:
    """自终止原语的返回契约（供高层 LLM / CLI / 回放验收）。"""

    status: str  # centered | arrived | blocked | lost | not_found | turned | timeout
    obj: str
    reason: str
    bearing_ccw_deg: float | None = None
    elev_up_deg: float | None = None
    dist_m: float | None = None
    margin: float | None = None
    steps: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class NavController:
    """V1 System 1 确定性控制器。"""

    def __init__(self, obj: str, config: ControllerConfig | None = None) -> None:
        self.cfg = config or ControllerConfig()
        self.target = TrackedTarget(obj=obj)
        self._prev_steer_deg: float = 0.0
        self._arrival_streak: int = 0
        self._obs_seq: int = 0
        self._last_arrival_obs_seq: int = -1
        self._stall_since_s: float | None = None
        self._last_cmd_forward: float = 0.0
        self._step_count: int = 0

    def reset(self, obj: str | None = None) -> None:
        self.target = TrackedTarget(obj=obj if obj is not None else self.target.obj)
        self._prev_steer_deg = 0.0
        self._arrival_streak = 0
        self._obs_seq = 0
        self._last_arrival_obs_seq = -1
        self._stall_since_s = None
        self._last_cmd_forward = 0.0
        self._step_count = 0

    def apply_ego_rotation(
        self,
        delta_yaw_ccw_deg: float,
        delta_pitch_up_deg: float = 0.0,
    ) -> None:
        """60Hz 帧间几何重投影：自身左转 ``+Δyaw``，静止目标相对视角右移 ``-Δyaw``。"""
        if self.target.seen_count <= 0:
            return
        self.target.bearing_ccw_deg = _clamp(
            self.target.bearing_ccw_deg - float(delta_yaw_ccw_deg), -180.0, 180.0
        )
        self.target.elev_up_deg = _clamp(
            self.target.elev_up_deg - float(delta_pitch_up_deg), -85.0, 85.0
        )

    def update_observation(
        self,
        grounding: GroundingResult,
        target_3d: Target3D | None,
        now_s: float,
        *,
        ego_delta_yaw_since_capture_deg: float = 0.0,
        ego_delta_pitch_since_capture_deg: float = 0.0,
    ) -> None:
        """接入一次 System 2（VLM + 双目 3D）观测。

        ``ego_delta_yaw_since_capture_deg`` / ``ego_delta_pitch_since_capture_deg`` 为该帧图像
        抓拍时刻 ``t_cap`` 到当前时刻之间自身已经转过的角度（左正右负 / 抬头正），用于消除异步
        VLM 380ms 推理延迟造成的过冲与左右摆头（Smith Predictor 延迟补偿）。
        """
        t = self.target
        self._obs_seq += 1
        t.margin = grounding.margin
        if grounding.visible and grounding.bearing_ccw_deg is not None:
            comp_bearing = _clamp(
                float(grounding.bearing_ccw_deg) - float(ego_delta_yaw_since_capture_deg),
                -180.0,
                180.0,
            )
            comp_elev = _clamp(
                float(grounding.elev_up_deg or 0.0) - float(ego_delta_pitch_since_capture_deg),
                -85.0,
                85.0,
            )
            t.bearing_ccw_deg = comp_bearing
            t.elev_up_deg = comp_elev
            t.box_w_frac = float(grounding.box_w_frac)
            t.box_h_frac = float(grounding.box_h_frac)
            t.box_area_frac = float(grounding.box_area_frac)
            if target_3d is not None and target_3d.valid and target_3d.dist_m is not None:
                d_new = float(target_3d.dist_m)
                t.raw_dist_m = d_new
                if t.dist_m is None or (now_s - t.last_seen_s) > 1.2:
                    t.dist_m = d_new
                elif d_new < t.dist_m:
                    # 靠近/刹车侧高响应（0.85），防止 EMA 滞后撞进目标
                    t.dist_m = 0.85 * d_new + 0.15 * t.dist_m
                else:
                    t.dist_m = 0.65 * d_new + 0.35 * t.dist_m
            else:
                t.raw_dist_m = None
            t.last_seen_s = float(now_s)
            t.seen_count += 1
            t.lost_streak = 0
            if abs(t.bearing_ccw_deg) >= 3.0:
                t.last_known_side = 1.0 if t.bearing_ccw_deg > 0 else -1.0
        else:
            t.lost_streak += 1
            self._arrival_streak = 0

    def choose_avoidance_heading(
        self,
        goal_bearing_deg: float,
        clearance: ClearanceProfile | None,
        target_dist_m: float | None = None,
    ) -> tuple[float, float, bool, str]:
        """在极坐标净空扇区中选择最优避障航向。

        返回 ``(steer_ccw_deg, steer_clear_m, all_front_blocked, mode)``。
        """
        c = self.cfg
        if clearance is None or not clearance.angles_deg:
            return goal_bearing_deg, c.safe_clear_m, False, "direct_no_depth"

        angles = clearance.angles_deg
        clears = clearance.inflated_dist_m

        # 距离目标本身很近时，允许进入贴近走廊（避免把最后 1m 的目标区当墙躲）
        eff_min_clear = c.min_passable_clear_m
        if target_dist_m is not None and target_dist_m < 1.5:
            eff_min_clear = min(eff_min_clear, max(0.35, target_dist_m - 0.15))

        front_clears = [d for a, d in zip(angles, clears) if abs(a) <= 30.0]
        all_front_blocked = bool(front_clears) and max(front_clears) < c.all_blocked_clear_m

        best_ang = goal_bearing_deg
        best_clear = clears[0]
        best_cost = float("inf")
        goal_clamped = _clamp(goal_bearing_deg, angles[0], angles[-1])

        for ang, dist in zip(angles, clears):
            # 目标贴合代价 + 时序平滑代价（防止左右来回鬼畜震荡）
            c_goal = c.avoid_w_goal * abs(ang - goal_clamped)
            c_smooth = c.avoid_w_smooth * abs(ang - self._prev_steer_deg)
            if dist >= c.safe_clear_m:
                c_obs = 0.0
            elif dist >= eff_min_clear:
                ratio = (c.safe_clear_m - dist) / max(1e-3, c.safe_clear_m - eff_min_clear)
                c_obs = c.avoid_w_obs * (ratio * ratio)
            else:
                # 不可通行扇区施加重罚，但仍按剩余净空拉开差距以挑最宽缺口
                c_obs = c.avoid_w_obs * 4.0 + (eff_min_clear - dist) * 120.0
            total = c_goal + c_smooth + c_obs
            if total < best_cost:
                best_cost = total
                best_ang = ang
                best_clear = dist

        # 目标方向本身很通畅且与最优扇区接近时，直接精确指向 goal（不受 10° 扇区离散量化限制）
        goal_idx = min(range(len(angles)), key=lambda i: abs(angles[i] - goal_clamped))
        goal_clear = clears[goal_idx]
        if abs(best_ang - goal_clamped) <= 10.0 and goal_clear >= max(eff_min_clear + 0.15, best_clear - 0.15):
            steer_deg = goal_bearing_deg
            steer_clear = goal_clear
            mode = "direct"
        else:
            steer_deg = best_ang
            steer_clear = best_clear
            if all_front_blocked:
                mode = "rotate_clear"
            elif steer_deg > goal_clamped + 4.0:
                mode = "avoid_left"
            elif steer_deg < goal_clamped - 4.0:
                mode = "avoid_right"
            else:
                mode = "direct"

        self._prev_steer_deg = _clamp(steer_deg, angles[0], angles[-1])
        return steer_deg, steer_clear, all_front_blocked, mode

    def _yaw_step(self, error_deg: float, dt_s: float) -> float:
        dt = _clamp(dt_s, 0.02, 0.40)
        rate = _clamp(error_deg * self.cfg.kp_yaw_rate, -self.cfg.max_yaw_rate_dps, self.cfg.max_yaw_rate_dps)
        step = rate * dt
        # 单拍绝不超过误差本身（阻尼无过冲），也不超绝对步长上限
        if error_deg >= 0:
            step = min(step, error_deg)
        else:
            step = max(step, error_deg)
        return _clamp(step, -self.cfg.max_yaw_step_deg, self.cfg.max_yaw_step_deg)

    def _pitch_step(self, error_deg: float, dt_s: float) -> float:
        dt = _clamp(dt_s, 0.02, 0.40)
        rate = _clamp(error_deg * self.cfg.kp_pitch_rate, -self.cfg.max_pitch_rate_dps, self.cfg.max_pitch_rate_dps)
        step = rate * dt
        if error_deg >= 0:
            step = min(step, error_deg)
        else:
            step = max(step, error_deg)
        return _clamp(step, -self.cfg.max_pitch_step_deg, self.cfg.max_pitch_step_deg)

    def step_look_at(self, now_s: float, *, dt_s: float = 0.35) -> tuple[ActionCommand, NavOutcome | None]:
        """``look_at(obj)`` 单拍决策：只转动视角把目标居中，不前进。"""
        self._step_count += 1
        c = self.cfg
        t = self.target

        if t.lost_streak >= c.lost_max_obs:
            cmd = ActionCommand(stop=True, mode="not_found", reason="lost_streak_exceeded")
            return cmd, NavOutcome(
                status="not_found",
                obj=t.obj,
                reason=f"target invisible for {t.lost_streak} consecutive observations",
                margin=t.margin,
                steps=self._step_count,
            )

        if t.seen_count <= 0 or (now_s - t.last_seen_s) > c.obs_stale_timeout_s:
            return ActionCommand(stop=True, mode="wait_obs", reason="waiting_for_vlm"), None

        yaw_ok = abs(t.bearing_ccw_deg) <= c.center_yaw_tol_deg
        pitch_ok = (not c.enable_pitch_tracking) or (abs(t.elev_up_deg) <= c.center_pitch_tol_deg)
        if yaw_ok and pitch_ok and t.lost_streak == 0:
            cmd = ActionCommand(stop=True, mode="centered", reason="target_centered")
            return cmd, NavOutcome(
                status="centered",
                obj=t.obj,
                reason="within_center_tolerance",
                bearing_ccw_deg=round(t.bearing_ccw_deg, 2),
                elev_up_deg=round(t.elev_up_deg, 2),
                dist_m=None if t.dist_m is None else round(t.dist_m, 3),
                margin=t.margin,
                steps=self._step_count,
            )

        dyaw = self._yaw_step(t.bearing_ccw_deg, dt_s)
        dpitch = self._pitch_step(t.elev_up_deg, dt_s) if c.enable_pitch_tracking else 0.0
        cmd = ActionCommand(
            delta_yaw_ccw_deg=dyaw,
            delta_pitch_up_deg=dpitch,
            forward_axis=0.0,
            mode="look_at",
            steer_heading_deg=t.bearing_ccw_deg,
            reason=f"align yaw={t.bearing_ccw_deg:+.1f}deg pitch={t.elev_up_deg:+.1f}deg",
        )
        return cmd, None

    def _is_arrived_now(self, clearance: ClearanceProfile | None) -> tuple[bool, str]:
        c = self.cfg
        t = self.target
        if t.seen_count <= 0 or t.lost_streak > 0:
            return False, ""
        aligned = abs(t.bearing_ccw_deg) <= c.arrival_bearing_tol_deg
        if not aligned:
            return False, ""
        # 1) 主判据：双目 3D 水平距离到位（优先看即时 raw_dist_m，已由连续 confirmation 帧防单帧抖动）
        d_check = t.raw_dist_m if t.raw_dist_m is not None else t.dist_m
        if d_check is not None and d_check <= c.stop_dist_m:
            return True, f"stereo_dist={d_check:.2f}m<={c.stop_dist_m:.2f}m"
        front_c = clearance.front_clear_m if clearance is not None else 9.9
        # 2) 镜面/玻璃/贴墙大目标判据：物理正前净空已贴近 <=0.70m 且目标框覆盖半屏以上
        #    （解决 Avatar Mirror 等镜面物体双目穿透看成虚像 3.3m 却已顶脸的问题）
        if front_c <= min(c.mirror_close_front_m, c.stop_dist_m):
            if t.box_h_frac >= 0.45 or t.box_w_frac >= 0.45 or t.box_area_frac >= 0.30:
                return True, f"close_surface(front={front_c:.2f}m,h={t.box_h_frac:.2f},w={t.box_w_frac:.2f})"
        # 3) 保底判据（双目缺失/暗光稀疏时）：大框且非全屏背景 + 正前净空近
        is_bg = t.box_area_frac > c.fallback_max_bg_area
        if not is_bg and front_c <= max(1.05, c.stop_dist_m + 0.20):
            if t.box_h_frac >= c.fallback_arrival_box_h or t.box_area_frac >= c.fallback_arrival_box_area:
                return True, f"bbox_close(h={t.box_h_frac:.2f},area={t.box_area_frac:.2f},front={front_c:.2f}m)"
        return False, ""

    def step_approach(
        self,
        clearance: ClearanceProfile | None,
        now_s: float,
        *,
        dt_s: float = 0.35,
        current_pitch_up_deg: float = 0.0,
        osc_speed_mps: float | None = None,
    ) -> tuple[ActionCommand, NavOutcome | None]:
        """``approach(obj, stop_dist_m)`` 单拍决策：双目避障 + 到达刹车 + 丢失/堵转自终止。"""
        self._step_count += 1
        c = self.cfg
        t = self.target
        dt = _clamp(dt_s, 0.02, 0.40)
        # approach 期间若开启自动回平，平缓把抬头角拉回 0°，避免仰头看天
        level_dpitch = (
            self._pitch_step(-float(current_pitch_up_deg), dt)
            if (c.approach_level_pitch and abs(current_pitch_up_deg) > 2.0)
            else 0.0
        )

        # 1) 连续丢失 → 自终止 lost
        if t.lost_streak >= c.lost_max_obs:
            self._last_cmd_forward = 0.0
            cmd = ActionCommand(stop=True, mode="lost", reason="lost_target")
            return cmd, NavOutcome(
                status="lost",
                obj=t.obj,
                reason=f"target invisible for {t.lost_streak} consecutive observations",
                dist_m=None if t.dist_m is None else round(t.dist_m, 3),
                margin=t.margin,
                steps=self._step_count,
            )

        # 2) 短暂丢失（1..lost_max_obs-1）→ 停走并按 dt 限速朝最后可见侧缓慢回找（绝不高速自转）
        if t.lost_streak > 0:
            self._arrival_streak = 0
            self._stall_since_s = None
            self._last_cmd_forward = 0.0
            scan_step = min(c.lost_scan_step_deg, c.lost_scan_rate_dps * dt)
            scan_yaw = t.last_known_side * scan_step
            return (
                ActionCommand(
                    delta_yaw_ccw_deg=scan_yaw,
                    delta_pitch_up_deg=level_dpitch,
                    forward_axis=0.0,
                    mode="reacquire",
                    steer_heading_deg=scan_yaw,
                    reason=f"reacquire_scan(lost={t.lost_streak}, step={scan_yaw:+.1f}deg)",
                ),
                None,
            )

        if t.seen_count <= 0 or (now_s - t.last_seen_s) > c.obs_stale_timeout_s:
            self._last_cmd_forward = 0.0
            return ActionCommand(stop=True, mode="wait_obs", reason="waiting_for_vlm"), None

        # 3) 到达判定（需连续 confirmation 次**独立 VLM 观测**确认，防 15Hz 同一帧连计两次误停）
        arrived_now, arr_reason = self._is_arrived_now(clearance)
        if arrived_now:
            if self._obs_seq != self._last_arrival_obs_seq:
                self._arrival_streak += 1
                self._last_arrival_obs_seq = self._obs_seq
        else:
            self._arrival_streak = 0
            self._last_arrival_obs_seq = -1

        if self._arrival_streak >= c.arrival_confirm_frames:
            self._last_cmd_forward = 0.0
            cmd = ActionCommand(stop=True, mode="arrived", reason=arr_reason)
            return cmd, NavOutcome(
                status="arrived",
                obj=t.obj,
                reason=arr_reason,
                bearing_ccw_deg=round(t.bearing_ccw_deg, 2),
                elev_up_deg=round(t.elev_up_deg, 2),
                dist_m=None if t.dist_m is None else round(t.dist_m, 3),
                margin=t.margin,
                steps=self._step_count,
            )

        # 4) OSC 速度堵转检测（只在真有前进或脱困命令且有 OSC 遥测时生效；脱困期间不重置堵转计时）
        if osc_speed_mps is not None and (self._last_cmd_forward >= 0.30 or self._stall_since_s is not None):
            if osc_speed_mps < c.stall_speed_mps:
                if self._stall_since_s is None:
                    self._stall_since_s = now_s
            else:
                self._stall_since_s = None
        else:
            self._stall_since_s = None

        if self._stall_since_s is not None:
            stalled_s = now_s - self._stall_since_s
            if t.dist_m is not None and t.dist_m <= c.stop_dist_m + 0.35 and abs(t.bearing_ccw_deg) <= 25.0:
                self._last_cmd_forward = 0.0
                cmd = ActionCommand(stop=True, mode="arrived", reason="stall_at_target")
                return cmd, NavOutcome(
                    status="arrived",
                    obj=t.obj,
                    reason=f"contact_stop_near_target(dist={t.dist_m:.2f}m)",
                    bearing_ccw_deg=round(t.bearing_ccw_deg, 2),
                    dist_m=round(t.dist_m, 3),
                    margin=t.margin,
                    steps=self._step_count,
                )
            if stalled_s >= c.stall_abort_s:
                self._last_cmd_forward = 0.0
                cmd = ActionCommand(stop=True, mode="blocked", reason="osc_stall_abort")
                return cmd, NavOutcome(
                    status="blocked",
                    obj=t.obj,
                    reason=f"osc speed < {c.stall_speed_mps}m/s for {stalled_s:.2f}s",
                    bearing_ccw_deg=round(t.bearing_ccw_deg, 2),
                    dist_m=None if t.dist_m is None else round(t.dist_m, 3),
                    margin=t.margin,
                    steps=self._step_count,
                )
            if stalled_s >= c.stall_recover_s:
                side_left = True
                if clearance is not None:
                    side_left = clearance.left_clear_m >= clearance.right_clear_m
                strafe = -0.50 if side_left else 0.50
                dyaw = (1.0 if side_left else -1.0) * min(10.0, c.lost_scan_rate_dps * dt)
                self._last_cmd_forward = 0.0
                return (
                    ActionCommand(
                        delta_yaw_ccw_deg=dyaw,
                        delta_pitch_up_deg=level_dpitch,
                        forward_axis=0.0,
                        strafe_axis=strafe,
                        mode="stall_recover",
                        steer_heading_deg=dyaw,
                        reason=f"stall_recover({'left' if side_left else 'right'}, {stalled_s:.1f}s)",
                    ),
                    None,
                )

        # 5) 极坐标 VFH+ 避障选向
        steer_deg, steer_clear_m, all_blocked, mode = self.choose_avoidance_heading(
            t.bearing_ccw_deg, clearance, target_dist_m=t.dist_m
        )

        dyaw = self._yaw_step(steer_deg, dt)
        if c.approach_level_pitch:
            dpitch = level_dpitch
        elif c.enable_pitch_tracking:
            dpitch = self._pitch_step(t.elev_up_deg * 0.5, dt)
        else:
            dpitch = 0.0

        # 6) 速度调制：硬近墙禁行 + 大转弯原地先转 + 障碍减速 + 到达平滑刹车
        front_c = clearance.front_clear_m if clearance is not None else c.safe_clear_m
        if all_blocked or front_c <= c.hard_front_stop_m or abs(steer_deg) >= c.hard_turn_deg:
            fwd = 0.0
        else:
            align_scale = max(0.25, math.cos(math.radians(steer_deg)))
            eff_clear = min(steer_clear_m, front_c + 0.25)
            if eff_clear <= c.hard_front_stop_m:
                clear_scale = 0.0
            elif eff_clear >= c.safe_clear_m:
                clear_scale = 1.0
            else:
                clear_scale = (eff_clear - c.hard_front_stop_m) / max(1e-3, c.safe_clear_m - c.hard_front_stop_m)

            if t.dist_m is not None:
                if t.dist_m <= c.stop_dist_m:
                    dist_scale = 0.0
                elif t.dist_m >= c.slowdown_dist_m:
                    dist_scale = 1.0
                else:
                    dist_scale = max(
                        c.min_creep_forward_axis / max(1e-3, c.max_forward_axis),
                        (t.dist_m - c.stop_dist_m) / max(1e-3, c.slowdown_dist_m - c.stop_dist_m),
                    )
            else:
                dist_scale = 0.70  # 无双目距离时保守降速

            fwd = c.max_forward_axis * align_scale * clear_scale * dist_scale
            if 0.0 < fwd < c.min_creep_forward_axis and clear_scale > 0.15 and dist_scale > 0.0:
                fwd = c.min_creep_forward_axis

        self._last_cmd_forward = fwd
        cmd = ActionCommand(
            delta_yaw_ccw_deg=dyaw,
            delta_pitch_up_deg=dpitch,
            forward_axis=fwd,
            mode=mode,
            steer_heading_deg=steer_deg,
            steer_clear_m=steer_clear_m,
            reason=f"{mode} goal={t.bearing_ccw_deg:+.1f} steer={steer_deg:+.1f} clear={steer_clear_m:.2f}m dist={t.dist_m}",
        )
        return cmd, None


def plan_turn_steps(
    delta_yaw_ccw_deg: float,
    max_step_deg: float = 15.0,
) -> list[ActionCommand]:
    """``turn(deg)`` 确定性拆步器：将任意转角拆成平滑单步 ``ActionCommand``（零 VLM 调用）。"""
    rem = float(delta_yaw_ccw_deg)
    step_lim = max(1.0, abs(float(max_step_deg)))
    cmds: list[ActionCommand] = []
    while abs(rem) > 0.25:
        d = _clamp(rem, -step_lim, step_lim)
        cmds.append(
            ActionCommand(
                delta_yaw_ccw_deg=d,
                forward_axis=0.0,
                mode="turn",
                steer_heading_deg=d,
                reason=f"turn rem={rem:+.1f}deg",
            )
        )
        rem -= d
    cmds.append(ActionCommand(stop=True, mode="turned", reason="turn_complete"))
    return cmds
