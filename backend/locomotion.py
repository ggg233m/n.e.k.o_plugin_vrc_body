# -*- coding: utf-8 -*-
"""Offline-replayable locomotion controller for NavMesh goto / goto_relative + ARDY.

Design principles (2026-12-27 plan):
- Navigation owns traversable boundaries and latest stopping distance; ARDY owns
  natural gait cadence, foot selection, arm swing, and settling posture.
- Pure, deterministic per-tick decision logic: zero network, model, map-lock, or
  driver access inside this module.
- Internal units: world meters (m), world m/s, radians / rad/s.
  Forward `+`, Right `+`, Left-turn (CCW) `+`.
  (Model-source skeleton meters and SLAM track meters are never mixed here.)
- Control clock: ``perf_counter`` domain (timestamps from other clocks must be
  converted at module boundaries before entering snapshots).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping, Sequence

# ---- VRChat axis <-> world speed conversion (shared single source of truth) ----

VRC_AXIS_DEADZONE: float = 0.10
VRC_AXIS_ZERO_SPEED_MPS: float = 0.04
VRC_DEFAULT_FWD_MAX_MPS: float = 4.0
VRC_DEFAULT_RIGHT_MAX_MPS: float = 3.0

NAV_INTENT_TTL_S: float = 0.40
NAV_AXIS_TTL_S: float = 0.12
CRUISE_MIN_FORWARD_AXIS: float = 0.28
CRUISE_FLOOR_MIN_REMAIN_M: float = 0.80

LocomotionMode = Literal["legacy", "shadow", "unified"]
VALID_LOCOMOTION_MODES: tuple[str, ...] = ("legacy", "shadow", "unified")


def wrap_rad(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def wrap_deg(angle: float) -> float:
    return (float(angle) + 180.0) % 360.0 - 180.0


def vrc_axis_to_speed_mps(
    axis: float,
    max_speed_mps: float,
    deadzone: float = VRC_AXIS_DEADZONE,
) -> float:
    """Convert VRChat analog stick axis ``[-1, 1]`` into desired world m/s."""
    mag = abs(float(axis))
    if mag <= deadzone or max_speed_mps <= 1e-6:
        return 0.0
    eff = min(1.0, (mag - deadzone) / max(1e-6, 1.0 - deadzone))
    return math.copysign(eff * float(max_speed_mps), axis)


def vrc_speed_mps_to_axis(
    speed_mps: float,
    max_speed_mps: float,
    deadzone: float = VRC_AXIS_DEADZONE,
) -> float:
    """Convert world speed (m/s) into deadzone-compensated VRChat stick axis ``[-1, 1]``."""
    mag = abs(float(speed_mps))
    if mag < VRC_AXIS_ZERO_SPEED_MPS or max_speed_mps <= 1e-6:
        return 0.0
    eff = min(1.0, mag / float(max_speed_mps))
    axis_mag = deadzone + (1.0 - deadzone) * eff
    return math.copysign(min(1.0, axis_mag), speed_mps)


# ---- Physical stopping distance model & start-stop calibrator ----


@dataclass
class StopModelParams:
    """Calibrated command-to-game physical stopping model (world meters & seconds).

    ``d_stop = v * L + v^2 / (2 * a) + safety_margin``
    where ``L`` is physical command-to-VRChat-velocity latency (NOT model inference time)
    and ``a`` is reliably achievable deceleration, calibrated separately for forward and lateral.
    """

    latency_fwd_s: float = 0.12
    decel_fwd_mps2: float = 2.80
    latency_lat_s: float = 0.12
    decel_lat_mps2: float = 2.80
    safety_margin_m: float = 0.10
    goal_overshoot_cap_m: float = 0.08


def stopping_distance_m(
    speed_mps: float,
    latency_s: float,
    decel_mps2: float,
    safety_margin_m: float = 0.05,
) -> float:
    """Compute physical stopping distance ``v * L + v^2 / (2a) + safety_margin``."""
    v = max(0.0, abs(float(speed_mps)))
    if v < VRC_AXIS_ZERO_SPEED_MPS:
        return 0.0
    lat = max(0.0, float(latency_s))
    dec = max(0.25, float(decel_mps2))
    margin = max(0.0, float(safety_margin_m))
    return v * lat + (v * v) / (2.0 * dec) + margin


def max_safe_speed_for_distance(
    budget_m: float,
    latency_s: float,
    decel_mps2: float,
    safety_margin_m: float = 0.05,
) -> float:
    """Invert ``v * L + v^2 / (2a) + margin <= budget_m`` for maximum safe speed (world m/s)."""
    d_eff = float(budget_m) - max(0.0, float(safety_margin_m))
    if d_eff <= 1e-6:
        return 0.0
    lat = max(0.0, float(latency_s))
    dec = max(0.25, float(decel_mps2))
    disc = (dec * lat) ** 2 + 2.0 * dec * d_eff
    v = -dec * lat + math.sqrt(max(0.0, disc))
    return max(0.0, v)


class StopModelCalibrator:
    """Separate forward/lateral start-stop calibrator for ``(L, a)``."""

    def __init__(self, initial: StopModelParams | None = None, *, window: int = 12) -> None:
        self.params = StopModelParams(
            latency_fwd_s=(initial.latency_fwd_s if initial else 0.12),
            decel_fwd_mps2=(initial.decel_fwd_mps2 if initial else 2.80),
            latency_lat_s=(initial.latency_lat_s if initial else 0.12),
            decel_lat_mps2=(initial.decel_lat_mps2 if initial else 2.80),
            safety_margin_m=(initial.safety_margin_m if initial else 0.10),
            goal_overshoot_cap_m=(initial.goal_overshoot_cap_m if initial else 0.08),
        )
        self._fwd_lat: deque[float] = deque(maxlen=max(3, int(window)))
        self._fwd_dec: deque[float] = deque(maxlen=max(3, int(window)))
        self._lat_lat: deque[float] = deque(maxlen=max(3, int(window)))
        self._lat_dec: deque[float] = deque(maxlen=max(3, int(window)))

    @staticmethod
    def _median(vals: Sequence[float], default: float) -> float:
        if not vals:
            return default
        s = sorted(vals)
        n = len(s)
        mid = n // 2
        return float(s[mid]) if (n % 2 == 1) else 0.5 * (s[mid - 1] + s[mid])

    def record_stop_event(
        self,
        *,
        axis: Literal["forward", "lateral"],
        latency_s: float | None = None,
        decel_mps2: float | None = None,
    ) -> StopModelParams:
        """Ingest one observed physical stop measurement (latency & deceleration)."""
        if axis == "forward":
            lat_buf, dec_buf = self._fwd_lat, self._fwd_dec
        else:
            lat_buf, dec_buf = self._lat_lat, self._lat_dec
        if latency_s is not None and math.isfinite(latency_s):
            # Keep a conservative lower floor (0.08 s) so single discrete OSC packets never hallucinate zero-latency brakes.
            lat_buf.append(max(0.08, min(0.35, float(latency_s))))
        if decel_mps2 is not None and math.isfinite(decel_mps2) and decel_mps2 > 0.2:
            # Cap optimistic deceleration conservatively at 3.6 m/s^2 so one discrete OSC drop cannot disable braking margin.
            dec_buf.append(max(0.80, min(3.60, float(decel_mps2))))
        self.params.latency_fwd_s = self._median(self._fwd_lat, self.params.latency_fwd_s)
        self.params.decel_fwd_mps2 = self._median(self._fwd_dec, self.params.decel_fwd_mps2)
        self.params.latency_lat_s = self._median(self._lat_lat, self.params.latency_lat_s)
        self.params.decel_lat_mps2 = self._median(self._lat_dec, self.params.decel_lat_mps2)
        return self.params

    def calibrate_from_trace(
        self,
        *,
        axis: Literal["forward", "lateral"],
        stop_cmd_at_s: float,
        samples: Sequence[tuple[float, float]],
    ) -> StopModelParams:
        """Estimate physical ``(L, a)`` from ``[(t_s, abs_speed_mps), ...]`` after stop command."""
        pts = [(float(t), abs(float(v))) for t, v in samples if math.isfinite(t) and math.isfinite(v)]
        if len(pts) < 2:
            return self.params
        pts.sort(key=lambda x: x[0])
        v0_candidates = [v for t, v in pts if t <= stop_cmd_at_s + 0.03]
        v0 = v0_candidates[-1] if v0_candidates else pts[0][1]
        if v0 < 0.45:
            return self.params
        drop_thresh = v0 * 0.90
        t_onset: float | None = None
        t_zero: float | None = None
        for t, v in pts:
            if t < stop_cmd_at_s:
                continue
            if t_onset is None and v <= drop_thresh:
                t_onset = t
            if t_onset is not None and v <= 0.08:
                t_zero = t
                break
        lat_est = (t_onset - stop_cmd_at_s) if t_onset is not None else None
        dec_est = None
        if t_onset is not None and t_zero is not None and (t_zero - t_onset) >= 0.08:
            dec_est = (v0 - 0.04) / (t_zero - t_onset)
        return self.record_stop_event(axis=axis, latency_s=lat_est, decel_mps2=dec_est)


# ---- Snapshots & decision contracts ----


@dataclass(frozen=True)
class NavLocomotionSnapshot:
    """Consistent 10 Hz navigation snapshot consumed at 50 Hz by ``LocomotionController``."""

    snapshot_at_s: float
    valid_until_s: float
    running: bool = False
    goal_id: int = 0
    goal_kind: str = "idle"  # goto | goto_relative | explore | route | landmark | follow | idle
    path_id: int = 0
    mode: str = "idle"
    state: str = "idle"
    reason: str = ""
    goal_xy_m: tuple[float, float] | None = None
    points_local: tuple[tuple[float, float], ...] = ()
    goal_local: tuple[float, float] | None = None
    remaining_path_m: float | None = None
    direct_goal_dist_m: float | None = None
    desired_forward_axis: float = 0.0
    desired_speed_mps: float = 0.0
    lookahead_err_rad: float | None = None
    requested_turn_rate_rps: float = 0.0
    avoid_turn_rate_rps: float = 0.0
    avoid_bias_ema: float = 0.0
    clearance_m: tuple[float, float, float] = (9.9, 9.9, 9.9)  # (center, left, right) world m
    near_obstacle: bool = False
    steep_drop: bool = False
    falling: bool = False
    drive_enabled: bool = True
    drive_block: str | None = None
    translation_allowed: bool = False
    stop_reason: str | None = None
    pose_xy_m: tuple[float, float] | None = None
    pose_theta_rad: float | None = None
    pose_at_s: float | None = None
    pose_stale: bool = True
    stereo_stale: bool = True
    map_yaw_rev: int = 0
    map_shift_rev: int = 0
    odometry_m: float | None = None
    grounded: bool | None = None
    airborne: bool = False
    in_goal_tol: bool = False
    goal_tol_m: float = 0.30
    turning_in_place: bool = False
    turn_enter_err_rad: float | None = None
    path_waypoints_usable: bool = False
    path_waypoints_block_reason: str | None = None
    short_step_allowed: bool = False
    short_step_block_reason: str | None = None
    safety_read_error: str | None = None
    map_speed_cap_mps: float | None = None  # 地图滞后时的前进上限，独立于步态的巡航峰值

    def is_plain_goto(self) -> bool:
        return self.mode == "goto" and self.goal_kind in ("goto", "goto_relative") and self.goal_id > 0

    def is_unified_nav(self) -> bool:
        """统一运动控制器接管的导航模式：普通 goto / goto_relative 与自主 explore。"""
        return self.is_plain_goto() or (
            self.mode == "explore" and self.goal_kind == "explore" and self.goal_id > 0
        )

    def is_expired(self, now_s: float) -> bool:
        return float(now_s) > float(self.valid_until_s)

    def can_translate(self) -> bool:
        """导航必须在本拍明确请求前进，残留步态本身不能授权平移。"""
        return bool(
            self.translation_allowed and self.state == "following"
            and self.desired_forward_axis > 0.0 and not self.turning_in_place
            and not self.in_goal_tol
        )

    def recovery_turn_rate_rps(self) -> float:
        """只识别导航明确下发的原地脱困或扫视，不能把普通过弯指令带过近障急停。"""
        if self.in_goal_tol or self.desired_forward_axis != 0.0:
            return 0.0
        if not (
            (self.state == "turning" and self.reason == "local_obstacle_turn")
            or (self.state in ("stopped", "turning") and self.reason == "avoid_pivot")
            or self.state == "stalled_scan"
        ):
            return 0.0
        rate = self.avoid_turn_rate_rps
        return rate if math.isfinite(rate) else 0.0

    def effective_remaining_m(self) -> float | None:
        vals = [
            float(v)
            for v in (self.remaining_path_m, self.direct_goal_dist_m)
            if v is not None and math.isfinite(float(v))
        ]
        if not vals:
            return None
        if self.in_goal_tol:
            return max(0.0, min(vals))
        # 路径末点被截短或横向偏离导致 remaining_path_m 提前归零（<0.20 m）但仍未进入 goal_tol_m 时，
        # 按三角不等式回退到直距，防止停距帽提前归零引发永久 clamp_brake 锁死（原地干走）。
        if (
            self.remaining_path_m is not None
            and self.direct_goal_dist_m is not None
            and math.isfinite(float(self.remaining_path_m))
            and math.isfinite(float(self.direct_goal_dist_m))
            and float(self.remaining_path_m) < 0.20
            and float(self.direct_goal_dist_m) > self.goal_tol_m
        ):
            return max(0.0, float(self.direct_goal_dist_m))
        return max(0.0, vals[0])


@dataclass(frozen=True)
class ArdyMotionSample:
    """Current ARDY motion proposal sampled at 50 Hz."""

    active: bool = False
    regime: str = "idle"  # idle | walking | turning | expressive | stale
    v_fwd_mps: float = 0.0
    v_right_mps: float = 0.0
    yaw_delta_rad: float = 0.0
    upcoming_yaw_rad: float = 0.0
    has_generated_turn_chunk: bool = False
    path_chase_active: bool = False
    goal_approach_active: bool = False
    is_braking_or_walking: bool = False
    chunk_goal_id: int = 0
    chunk_path_id: int = 0
    chunk_valid: bool = True
    awaiting_walk_start: bool = False
    chunk_seq: int = 0


@dataclass(frozen=True)
class MotionFeedbackSample:
    """VRChat OSC velocity / grounded feedback (all timestamps in perf_counter seconds)."""

    available: bool = False
    reason: str | None = None
    horizontal_feedback_confirmed: bool = False
    horizontal_speed_mps: float | None = None
    vertical_speed_mps: float | None = None
    velocity_x: float | None = None
    velocity_z: float | None = None
    grounded: bool | None = None
    last_explicit_zero_vel_at_s: float | None = None


@dataclass(frozen=True)
class SchedulerHeadingSample:
    """BodyScheduler virtual HMD yaw snapshot (diagnostics + in-flight dedup only)."""

    available: bool = False
    yaw_deg: float = 0.0
    target_yaw_deg: float = 0.0
    turning: bool = False
    turn_speed_dps: float = 0.0

    @property
    def pending_deg(self) -> float:
        if not self.available or not self.turning:
            return 0.0
        return wrap_deg(self.target_yaw_deg - self.yaw_deg)


@dataclass(frozen=True)
class LocomotionDecision:
    """Single-tick output from ``LocomotionController.step``."""

    now_s: float
    goal_id: int
    phase: str
    approved_v_fwd_mps: float
    approved_v_right_mps: float
    axis_vertical: float
    axis_horizontal: float
    axis_ttl_s: float
    turn_correction_deg: float = 0.0
    turn_speed_dps: float | None = None
    halt_turn: bool = False
    hard_stop: bool = False
    intervention: str = "idle"
    reasons: tuple[str, ...] = ()
    arrival_confirmed: bool = False
    arrival_unconfirmed: bool = False
    arrival_unconfirmed_reason: str | None = None
    turn_no_progress: bool = False
    turn_diagnostic: dict[str, Any] | None = None
    recommended_cruise_speed_mps: float | None = None
    remaining_budget_m: float | None = None
    first_tol_to_settled_m: float | None = None
    first_tol_odometry_m: float | None = None
    first_tol_map_correction_m: float | None = None
    left_goal_tolerance: bool = False
    approved_vel_scale: float = 1.0
    approved_yaw_scale: float = 1.0


# ---- Two-stage arrival confirmation tracker ----


@dataclass
class ArrivalConfirmationResult:
    status: Literal["inactive", "arriving", "arrived", "unconfirmed", "left_tolerance"]
    reason: str | None = None
    low_speed_elapsed_s: float = 0.0
    first_tol_to_settled_m: float | None = None
    first_tol_odometry_m: float | None = None
    first_tol_map_correction_m: float | None = None


class ArrivalConfirmationTracker:
    """Split arrival into entering tolerance (``arriving``) and confirmed settled (``arrived``).

    Confirmation requires ALL of:
    1. Both translation axes are zero;
    2. Effective horizontal speed < 0.08 m/s continuously for >= 200 ms
       (change-driven quiet OSC allowed ONLY when cross-verified by an explicit
       post-stop zero-speed sample + continuous fresh stable poses; missing data
       is NEVER treated as zero speed);
    3. Current position remains within ``goal_tol_m``;
    4. Grounded (not falling / not airborne / grounded is True).
    """

    SPEED_THRESH_MPS: float = 0.08
    SETTLE_HOLD_S: float = 0.20
    UNCONFIRMED_TIMEOUT_S: float = 2.50
    POSE_STABLE_SPAN_M: float = 0.025
    POSE_MIN_STABLE_WINDOW_S: float = 0.16

    def __init__(self, *, unconfirmed_timeout_s: float = 2.50) -> None:
        self.unconfirmed_timeout_s = max(0.5, float(unconfirmed_timeout_s))
        self.reset()

    def reset(self) -> None:
        self.goal_id: int = 0
        self.active: bool = False
        self.first_tol_at_s: float | None = None
        self.first_tol_xy_m: tuple[float, float] | None = None
        self._settle_attempt_since_s: float | None = None
        self.travel_after_tol_m: float = 0.0
        self.odometry_after_tol_m: float = 0.0
        self._odometry_complete = True
        self.map_correction_after_tol_m: float = 0.0
        self._last_pose_at_s: float | None = None
        self._last_pose_xy_m: tuple[float, float] | None = None
        self._last_odom_m: float | None = None
        self._last_map_shift_rev: int | None = None
        self._axes_zero_since_s: float | None = None
        self._low_speed_since_s: float | None = None
        self._pose_ring: deque[tuple[float, float, float]] = deque(maxlen=64)  # (pose_at_s, x, y)
        self.confirmed: bool = False
        self.unconfirmed: bool = False
        self.unconfirmed_reason: str | None = None

    def _stats_kwargs(self) -> dict[str, float | None]:
        return {
            "first_tol_to_settled_m": round(self.travel_after_tol_m, 4),
            "first_tol_odometry_m": (
                None if self._last_odom_m is None or not self._odometry_complete
                else round(self.odometry_after_tol_m, 4)
            ),
            "first_tol_map_correction_m": round(self.map_correction_after_tol_m, 4),
        }

    def _ingest_pose_sample(
        self,
        *,
        pose_xy_m: tuple[float, float] | None,
        pose_at_s: float | None,
        pose_stale: bool,
        odometry_m: float | None,
        map_shift_rev: int,
        record_ring: bool,
    ) -> float | None:
        """更新位姿与里程样本，剥离回环定位修正跳变以免夸大停后位移或误报 pose_moving。"""
        if (
            pose_stale
            or pose_xy_m is None
            or pose_at_s is None
            or (self._last_pose_at_s is not None and pose_at_s <= self._last_pose_at_s + 1e-6)
        ):
            return None
        odom_val: float | None = (
            float(odometry_m)
            if (odometry_m is not None and math.isfinite(float(odometry_m)))
            else None
        )
        delta_odom: float | None = None
        if odom_val is not None and self._last_odom_m is not None and odom_val >= self._last_odom_m:
            delta_odom = odom_val - self._last_odom_m

        pose_step_speed_mps: float | None = None
        if self._last_pose_xy_m is not None and self._last_pose_at_s is not None:
            dx = pose_xy_m[0] - self._last_pose_xy_m[0]
            dy = pose_xy_m[1] - self._last_pose_xy_m[1]
            step_d = math.hypot(dx, dy)
            dt_p = pose_at_s - self._last_pose_at_s
            map_jumped = bool(
                (self._last_map_shift_rev is not None and map_shift_rev != self._last_map_shift_rev)
                or (delta_odom is not None and step_d >= 0.04 and delta_odom < 0.005)
            )
            if self.first_tol_at_s is not None:
                # 行程优先取连续的里程差。位姿的逐帧误差容限只用于判稳，不能按帧累加到行程。
                if delta_odom is not None:
                    self.odometry_after_tol_m += delta_odom
                    self.travel_after_tol_m += delta_odom
                else:
                    self._odometry_complete = False
                    if not map_jumped:
                        self.travel_after_tol_m += step_d
                if map_jumped:
                    self.map_correction_after_tol_m += step_d
            if map_jumped:
                # 将静默稳定滑窗整体平移到新地图基准，防止静止时的回环修正破坏 pose_stable 判定
                if self._pose_ring:
                    self._pose_ring = deque(
                        ((pt, px + dx, py + dy) for pt, px, py in self._pose_ring),
                        maxlen=self._pose_ring.maxlen,
                    )
                if dt_p > 1e-4 and delta_odom is not None:
                    pose_step_speed_mps = delta_odom / dt_p
            elif dt_p > 1e-4:
                eff_step = min(step_d, delta_odom + 0.02) if delta_odom is not None else step_d
                pose_step_speed_mps = eff_step / dt_p

        self._last_pose_at_s = pose_at_s
        self._last_pose_xy_m = pose_xy_m
        # 缺测后重新采基线，避免把已按位姿估计的路段再算一次。
        self._last_odom_m = odom_val
        self._last_map_shift_rev = int(map_shift_rev)
        if record_ring:
            self._pose_ring.append((pose_at_s, pose_xy_m[0], pose_xy_m[1]))
        return pose_step_speed_mps

    def interrupt_settle(self) -> None:
        """中断连续停稳计时。保留首次进入容差的里程、尝试起点和超时上限。"""
        self._axes_zero_since_s = None
        self._low_speed_since_s = None
        self._pose_ring.clear()

    def update(
        self,
        *,
        now_s: float,
        goal_id: int,
        in_goal_tol: bool,
        axes_zero: bool,
        feedback: MotionFeedbackSample,
        pose_xy_m: tuple[float, float] | None,
        pose_at_s: float | None,
        pose_stale: bool,
        grounded: bool | None,
        falling: bool,
        airborne: bool,
        odometry_m: float | None = None,
        map_shift_rev: int = 0,
    ) -> ArrivalConfirmationResult:
        if goal_id <= 0:
            self.reset()
            return ArrivalConfirmationResult("inactive")
        if goal_id != self.goal_id:
            self.reset()
            self.goal_id = goal_id

        if self.confirmed:
            return ArrivalConfirmationResult(
                "arrived",
                reason="goal_settled",
                low_speed_elapsed_s=self.SETTLE_HOLD_S,
                **self._stats_kwargs(),
            )
        if self.unconfirmed:
            return ArrivalConfirmationResult(
                "unconfirmed",
                reason=self.unconfirmed_reason or "settle_timeout",
                **self._stats_kwargs(),
            )

        if not in_goal_tol:
            if self.first_tol_at_s is not None:
                self._ingest_pose_sample(
                    pose_xy_m=pose_xy_m,
                    pose_at_s=pose_at_s,
                    pose_stale=pose_stale,
                    odometry_m=odometry_m,
                    map_shift_rev=map_shift_rev,
                    record_ring=False,
                )
            if self.active:
                self.active = False
                self._settle_attempt_since_s = None
                self.interrupt_settle()
                return ArrivalConfirmationResult("left_tolerance", reason="left_goal_tolerance")
            return ArrivalConfirmationResult("inactive")

        # Entered / continuing inside goal tolerance
        if not self.active:
            self.active = True
            if self.first_tol_at_s is None:
                self.first_tol_at_s = now_s
                self.first_tol_xy_m = pose_xy_m
            self._settle_attempt_since_s = now_s
            self._axes_zero_since_s = now_s if axes_zero else None
            self._low_speed_since_s = None
            self._pose_ring.clear()

        pose_step_speed_mps = self._ingest_pose_sample(
            pose_xy_m=pose_xy_m,
            pose_at_s=pose_at_s,
            pose_stale=pose_stale,
            odometry_m=odometry_m,
            map_shift_rev=map_shift_rev,
            record_ring=True,
        )

        if axes_zero:
            if self._axes_zero_since_s is None:
                self._axes_zero_since_s = now_s
        else:
            self._axes_zero_since_s = None
            self._low_speed_since_s = None

        # Evaluate groundedness (explicitly require grounded; airborne/falling/False/missing blocks confirm)
        eff_grounded: bool | None = feedback.grounded if feedback.grounded is not None else grounded
        if grounded is False or feedback.grounded is False:
            eff_grounded = False
        grounded_ok = bool(not falling and not airborne and eff_grounded is True)

        # Evaluate effective horizontal speed < 0.08 m/s without treating missing data as zero
        speed_ok = False
        block_reason: str | None = None
        if not axes_zero:
            block_reason = "axes_nonzero"
        elif pose_stale or pose_xy_m is None:
            block_reason = "pose_stale"
        elif falling:
            block_reason = "falling"
        elif airborne or eff_grounded is False:
            block_reason = "not_grounded"
        elif eff_grounded is None:
            block_reason = "grounded_unknown"
        elif pose_step_speed_mps is not None and pose_step_speed_mps >= self.SPEED_THRESH_MPS:
            block_reason = "pose_moving"
        elif feedback.available and feedback.horizontal_speed_mps is not None:
            if feedback.horizontal_speed_mps < self.SPEED_THRESH_MPS:
                speed_ok = True
            else:
                block_reason = "speed_above_threshold"
        elif (
            feedback.horizontal_feedback_confirmed
            and feedback.reason == "velocity_feedback_quiet"
            and self._axes_zero_since_s is not None
        ):
            # Change-driven OSC may go quiet once velocity hits 0. Require explicit zero packet
            # at/after stop AND continuous fresh stable poses across the settle window.
            zero_at = feedback.last_explicit_zero_vel_at_s
            has_zero_after_stop = (
                zero_at is not None and zero_at >= (self._axes_zero_since_s - 0.15)
            )
            # Check trailing settle window (up to 0.35 s back, never before _axes_zero_since_s - 0.06)
            # so initial coasting poses right as axes hit zero do not permanently poison max_disp!
            win_floor = max(self._axes_zero_since_s - 0.06, now_s - 0.35)
            recent_poses = [
                (pt, px, py)
                for pt, px, py in self._pose_ring
                if pt >= win_floor
            ]
            pose_stable = False
            if len(recent_poses) >= 2:
                span_t = recent_poses[-1][0] - recent_poses[0][0]
                x0, y0 = recent_poses[0][1], recent_poses[0][2]
                max_disp = max(math.hypot(px - x0, py - y0) for _, px, py in recent_poses)
                pose_stable = (
                    span_t >= self.POSE_MIN_STABLE_WINDOW_S
                    and (now_s - recent_poses[-1][0]) <= 0.30
                    and max_disp <= self.POSE_STABLE_SPAN_M
                )
            if has_zero_after_stop and pose_stable:
                speed_ok = True
            else:
                block_reason = "awaiting_zero_speed_or_stable_pose"
        else:
            block_reason = feedback.reason or "missing_velocity_feedback"

        if axes_zero and grounded_ok and speed_ok:
            if self._low_speed_since_s is None:
                self._low_speed_since_s = now_s
            held_s = max(0.0, now_s - self._low_speed_since_s)
            if held_s >= self.SETTLE_HOLD_S:
                self.confirmed = True
                return ArrivalConfirmationResult(
                    "arrived",
                    reason="goal_settled",
                    low_speed_elapsed_s=held_s,
                    **self._stats_kwargs(),
                )
            return ArrivalConfirmationResult(
                "arriving",
                reason="confirming_settle",
                low_speed_elapsed_s=held_s,
                **self._stats_kwargs(),
            )

        self._low_speed_since_s = None
        attempt_since = (
            self._settle_attempt_since_s
            if self._settle_attempt_since_s is not None
            else self.first_tol_at_s
        )
        if (
            attempt_since is not None
            and (now_s - attempt_since) >= self.unconfirmed_timeout_s
        ):
            self.unconfirmed = True
            self.unconfirmed_reason = block_reason or "settle_timeout"
            return ArrivalConfirmationResult(
                "unconfirmed",
                reason=self.unconfirmed_reason,
                low_speed_elapsed_s=0.0,
                **self._stats_kwargs(),
            )
        return ArrivalConfirmationResult(
            "arriving",
            reason=block_reason or "settling",
            low_speed_elapsed_s=0.0,
            **self._stats_kwargs(),
        )


# ---- Continuous in-place turn-progress observer ----


@dataclass
class TurnMonitorResult:
    in_place_turning: bool
    action: Literal[
        "inactive",
        "wait_ardy",
        "wait_generated_chunk",
        "assist",
        "recovered",
        "exited",
        "err_not_converging",
        "turn_no_progress",
        "pose_stale_hold",
    ]
    correction_deg: float = 0.0
    speed_dps: float | None = None
    halt_turn: bool = False
    diagnostic: dict[str, Any] | None = None


class TurnProgressMonitor:
    """Continuous map-frame HMD turn-progress observer for in-place turns.

    Replaces the two independent waits (0.85 s / 1.45 s) in ``_navigator_send_turn``:
    - Enters when ``|lookahead_err| > 50 deg``; exits only when ``|lookahead_err| <= 22 deg``.
    - Persists per ``goal_id`` across same-direction replans, chunk changes, and
      ``turning``/``following`` label flips.
    - Deduplicates map-frame HMD poses strictly by ``pose_at_s``; accumulates signed
      net yaw progress along requested direction (reverse wobble cancels out) and
      verifies lookahead error convergence.
    - Never uses ``scheduler.yaw_deg``, ``yaw_handoff_rad``, or ``turn_commands`` as
      measured turned angle (diagnostic only).
    - On first stall trigger after 0.85 s, anchors ``stall_anchor_t`` at that window's
      start so subsequent sliding windows never push back the 1.45 s total deadline.
    """

    ENTER_ERR_RAD: float = math.radians(50.0)
    EXIT_ERR_RAD: float = math.radians(22.0)
    WINDOW_S: float = 0.85
    REASSIST_WINDOW_S: float = 0.25
    MAX_STALL_S: float = 1.45
    ACTIVE_TURN_RECENT_S: float = 0.45
    ACTIVE_TURN_MIN_DEG: float = 5.0
    ACTIVE_TURN_ERR_SHRINK_DEG: float = 3.0
    MIN_REQ_RATE_DPS: float = 30.0
    MIN_PROGRESS_DEG: float = 5.0
    ERR_CONVERGE_EPS_DEG: float = 1.0
    MAX_ASSIST_DPS: float = 55.0

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.goal_id: int = 0
        self.active: bool = False
        self.req_sign: float = 0.0
        self.map_yaw_rev: int = 0
        self._last_pose_at_s: float | None = None
        self._last_theta_rad: float | None = None
        self._cum_signed_rad: float = 0.0
        # (tick_s, cum_signed_rad, abs_err_rad)
        self._history: deque[tuple[float, float, float]] = deque(maxlen=256)
        self._continuous_req_since_s: float | None = None
        self._stall_anchor_t: float | None = None
        self._stall_anchor_cum_rad: float = 0.0
        self._stall_anchor_err_rad: float = 0.0
        self.reported_no_progress: bool = False
        self._last_assist_at_s: float | None = None
        self._assisted_in_turn: bool = False

    def _reset_window(self, *, now_s: float, abs_err_rad: float) -> None:
        self._history.clear()
        self._history.append((now_s, self._cum_signed_rad, abs_err_rad))
        self._continuous_req_since_s = None
        self._stall_anchor_t = None
        self._stall_anchor_cum_rad = self._cum_signed_rad
        self._stall_anchor_err_rad = abs_err_rad
        self._last_assist_at_s = None

    def remaining_stall_budget_s(self, now_s: float) -> float:
        """Return remaining time budget before the anchored 1.45 s turn-stall deadline."""
        if not self.active:
            return max(0.05, self.MAX_STALL_S - self.WINDOW_S)
        if self._stall_anchor_t is not None:
            return max(0.05, self.MAX_STALL_S - max(0.0, float(now_s) - self._stall_anchor_t))
        return max(0.05, self.MAX_STALL_S - self.WINDOW_S)

    def _compose_turn_command(
        self,
        *,
        abs_err_deg: float,
        desired_from_now_deg: float,
        sched: SchedulerHeadingSample,
        min_topup_deg: float,
        speed_dps: float,
    ) -> tuple[float, float | None]:
        """Compose a scheduler ``correction_deg`` relative to current ``_yaw_rad``.

        ``BodyScheduler`` sets ``target = _yaw_rad + correction_deg`` (replaces target),
        so NEVER emit a smaller ``shortfall_deg`` that shrinks an already in-flight turn.
        Only emit when desired remaining turn exceeds current in-flight pending by >= ``min_topup_deg``.
        """
        des = min(abs_err_deg, max(0.0, float(desired_from_now_deg)))
        if des <= 1e-3:
            return 0.0, None
        sched_cover_deg = max(0.0, sched.pending_deg * self.req_sign)
        if (des - sched_cover_deg) < min_topup_deg:
            return 0.0, None
        return self.req_sign * des, round(float(speed_dps), 1)

    def _ardy_model_turn_cmd(
        self,
        *,
        abs_err_deg: float,
        ardy: ArdyMotionSample,
        sched: SchedulerHeadingSample,
        turn_allowed: bool,
        req_rate_dps: float,
    ) -> tuple[float, float | None]:
        """Forward approved 1:1 ARDY root-yaw step (or offline fallback) to BodyScheduler.

        In-place ``turning`` chunks use root-lock (no ``yaw_handoff_rad``), so ``BodyScheduler``
        must receive ARDY's natural root yaw delta to rotate the virtual HMD cleanly with footsteps.
        """
        if not turn_allowed:
            return 0.0, None
        if ardy.active:
            if ardy.chunk_valid and ardy.regime == "turning":
                same_dir_deg = max(0.0, math.degrees(ardy.yaw_delta_rad) * self.req_sign)
                if same_dir_deg >= 0.6:
                    # 限幅单拍 8.0°（80°/s），防止 ARDY 转向尾段偶发 110°/s 突刺甩头，同时完整跟住 65-75°/s 正常转身。
                    step_mag = min(abs_err_deg, 8.0, same_dir_deg)
                    spd = max(12.0, min(80.0, step_mag / 0.10))
                    return self._compose_turn_command(
                        abs_err_deg=abs_err_deg,
                        desired_from_now_deg=step_mag,
                        sched=sched,
                        min_topup_deg=0.5,
                        speed_dps=spd,
                    )
            return 0.0, None
        # ARDY offline fallback: drive directly from requested turn rate without waiting 0.85 s
        eff_rate_dps = abs(req_rate_dps) if abs(req_rate_dps) >= 15.0 else 45.0
        step_mag = min(abs_err_deg, 11.5, max(1.5, eff_rate_dps * 0.10))
        spd = max(18.0, min(95.0, eff_rate_dps))
        return self._compose_turn_command(
            abs_err_deg=abs_err_deg,
            desired_from_now_deg=step_mag,
            sched=sched,
            min_topup_deg=0.5,
            speed_dps=spd,
        )

    def update(
        self,
        *,
        now_s: float,
        dt_s: float,
        goal_id: int,
        lookahead_err_rad: float | None,
        requested_turn_rate_rps: float,
        pose_theta_rad: float | None,
        pose_at_s: float | None,
        pose_stale: bool,
        map_yaw_rev: int,
        ardy: ArdyMotionSample,
        sched: SchedulerHeadingSample,
        turn_allowed: bool = True,
        hint_turning_in_place: bool = False,
        enter_err_rad: float | None = None,
    ) -> TurnMonitorResult:
        if goal_id <= 0 or lookahead_err_rad is None or not math.isfinite(lookahead_err_rad):
            self.reset()
            return TurnMonitorResult(False, "inactive")

        if goal_id != self.goal_id:
            self.reset()
            self.goal_id = goal_id
            self.map_yaw_rev = map_yaw_rev

        if self.reported_no_progress:
            return TurnMonitorResult(
                True,
                "turn_no_progress",
                correction_deg=0.0,
                halt_turn=True,
                diagnostic=None,
            )

        abs_err_rad = abs(float(lookahead_err_rad))
        abs_err_deg = math.degrees(abs_err_rad)

        # Frame jump / relocalization: discard old window & pending correction, re-evaluate cleanly.
        if map_yaw_rev != self.map_yaw_rev:
            self.map_yaw_rev = map_yaw_rev
            self._last_pose_at_s = pose_at_s
            self._last_theta_rad = pose_theta_rad
            self._cum_signed_rad = 0.0
            self._assisted_in_turn = False
            self._reset_window(now_s=now_s, abs_err_rad=abs_err_rad)

        # Entry / hysteresis retention / exit
        eff_enter_err_rad = (
            max(self.ENTER_ERR_RAD, float(enter_err_rad))
            if (enter_err_rad is not None and math.isfinite(float(enter_err_rad)))
            else self.ENTER_ERR_RAD
        )
        if not self.active:
            if abs_err_rad > eff_enter_err_rad or (
                hint_turning_in_place and abs_err_rad > self.EXIT_ERR_RAD
            ):
                self.active = True
                self.req_sign = 1.0 if lookahead_err_rad > 0.0 else -1.0
                self._last_pose_at_s = pose_at_s
                self._last_theta_rad = pose_theta_rad
                self._cum_signed_rad = 0.0
                self._assisted_in_turn = False
                self._reset_window(now_s=now_s, abs_err_rad=abs_err_rad)
            else:
                return TurnMonitorResult(False, "inactive")
        else:
            if abs_err_rad <= self.EXIT_ERR_RAD:
                self.active = False
                self._stall_anchor_t = None
                self._continuous_req_since_s = None
                self._last_assist_at_s = None
                self._assisted_in_turn = False
                return TurnMonitorResult(
                    False,
                    "exited",
                    correction_deg=0.0,
                    halt_turn=False,
                    diagnostic={"abs_err_deg": round(abs_err_deg, 2)},
                )

        # Stale pose feedback: fail-safe hold, NEVER mistake missing poses for zero progress.
        if pose_stale or pose_theta_rad is None or pose_at_s is None:
            return TurnMonitorResult(
                True,
                "pose_stale_hold",
                correction_deg=0.0,
                halt_turn=True,
                diagnostic={"reason": "pose_stale", "abs_err_deg": round(abs_err_deg, 2)},
            )

        # Direction reversal discards old window and pending assist.
        err_sign = 1.0 if lookahead_err_rad > 0.0 else -1.0
        if self.req_sign != 0.0 and err_sign != self.req_sign:
            self.req_sign = err_sign
            self._last_pose_at_s = pose_at_s
            self._last_theta_rad = pose_theta_rad
            self._cum_signed_rad = 0.0
            self._assisted_in_turn = False
            self._reset_window(now_s=now_s, abs_err_rad=abs_err_rad)

        # Deduplicate map-frame HMD heading strictly by pose_at_s
        if self._last_pose_at_s is None or pose_at_s > self._last_pose_at_s + 1e-6:
            if self._last_theta_rad is not None:
                d_theta = wrap_rad(float(pose_theta_rad) - self._last_theta_rad)
                self._cum_signed_rad += self.req_sign * d_theta
            self._last_theta_rad = float(pose_theta_rad)
            self._last_pose_at_s = float(pose_at_s)

        self._history.append((now_s, self._cum_signed_rad, abs_err_rad))
        # Prune samples older than WINDOW_S + 0.5 s (keep anchor separately)
        cutoff = now_s - (self.WINDOW_S + 0.5)
        while len(self._history) > 2 and self._history[0][0] < cutoff:
            self._history.popleft()

        req_rate_dps = math.degrees(float(requested_turn_rate_rps))
        same_dir_req = (
            abs(req_rate_dps) >= self.MIN_REQ_RATE_DPS
            and (req_rate_dps * self.req_sign > 0.0)
        )
        model_corr_deg, model_spd_dps = self._ardy_model_turn_cmd(
            abs_err_deg=abs_err_deg,
            ardy=ardy,
            sched=sched,
            turn_allowed=turn_allowed,
            req_rate_dps=req_rate_dps,
        )
        if not same_dir_req:
            if self._stall_anchor_t is None:
                self._continuous_req_since_s = None
                return TurnMonitorResult(
                    True,
                    "wait_ardy",
                    correction_deg=model_corr_deg,
                    speed_dps=model_spd_dps,
                )
        if self._continuous_req_since_s is None:
            self._continuous_req_since_s = now_s

        # 1) Check recovery or timeout when already anchored on a stall
        if self._stall_anchor_t is not None:
            anchor_net_deg = math.degrees(self._cum_signed_rad - self._stall_anchor_cum_rad)
            anchor_err_deg = math.degrees(self._stall_anchor_err_rad)
            err_shrunk = abs_err_deg <= (anchor_err_deg - self.ERR_CONVERGE_EPS_DEG)
            elapsed_anchor = max(0.0, now_s - self._stall_anchor_t)

            if anchor_net_deg >= self.MIN_PROGRESS_DEG and err_shrunk:
                diag = {
                    "anchor_net_deg": round(anchor_net_deg, 2),
                    "anchor_err_deg": round(anchor_err_deg, 2),
                    "abs_err_deg": round(abs_err_deg, 2),
                    "elapsed_s": round(elapsed_anchor, 3),
                }
                # Only clear _assisted_in_turn when ARDY itself is producing same-dir yaw;
                # if recovery came purely from assist while ARDY is still at 0 deg/s, keep
                # a shorter REASSIST_WINDOW_S so the turn does not stall 0.85 s every 5 deg.
                ardy_self_turning = bool(
                    ardy.active
                    and ardy.chunk_valid
                    and ardy.regime == "turning"
                    and (math.degrees(ardy.yaw_delta_rad) * self.req_sign >= 0.6)
                )
                self._assisted_in_turn = (self._last_assist_at_s is not None) and not ardy_self_turning
                self._reset_window(now_s=now_s, abs_err_rad=abs_err_rad)
                self._continuous_req_since_s = now_s
                return TurnMonitorResult(
                    True,
                    "recovered",
                    correction_deg=model_corr_deg,
                    speed_dps=model_spd_dps,
                    diagnostic=diag,
                )

            if anchor_net_deg >= self.MIN_PROGRESS_DEG and not err_shrunk:
                # Physically turned >= 5 deg, yet heading error did not shrink:
                # recheck lookahead / coordinate frame; do NOT accelerate assist!
                diag = {
                    "reason": "rotated_without_error_convergence",
                    "anchor_net_deg": round(anchor_net_deg, 2),
                    "anchor_err_deg": round(anchor_err_deg, 2),
                    "abs_err_deg": round(abs_err_deg, 2),
                    "elapsed_s": round(elapsed_anchor, 3),
                    "sched_yaw_deg": round(sched.yaw_deg, 2),
                }
                if elapsed_anchor >= self.MAX_STALL_S:
                    self.reported_no_progress = True
                    return TurnMonitorResult(
                        True,
                        "turn_no_progress",
                        correction_deg=0.0,
                        halt_turn=True,
                        diagnostic=diag,
                    )
                return TurnMonitorResult(
                    True,
                    "err_not_converging",
                    correction_deg=0.0,
                    halt_turn=False,
                    diagnostic=diag,
                )

            if elapsed_anchor >= self.MAX_STALL_S:
                # Before aborting with turn_no_progress, verify real HMD is NOT currently making
                # strong active progress (e.g. recovering +20 deg at 50 deg/s after an earlier head-look dip).
                recent_cut = now_s - self.ACTIVE_TURN_RECENT_S
                recent_ref = None
                for item in self._history:
                    if item[0] >= recent_cut:
                        recent_ref = item
                        break
                if recent_ref is not None:
                    recent_net_deg = math.degrees(self._cum_signed_rad - recent_ref[1])
                    recent_err_drop_deg = math.degrees(recent_ref[2]) - abs_err_deg
                    if (
                        recent_net_deg >= self.ACTIVE_TURN_MIN_DEG
                        and recent_err_drop_deg >= self.ACTIVE_TURN_ERR_SHRINK_DEG
                    ):
                        diag_rec = {
                            "reason": "active_turn_recovery_from_dip",
                            "recent_net_deg": round(recent_net_deg, 2),
                            "recent_err_drop_deg": round(recent_err_drop_deg, 2),
                            "abs_err_deg": round(abs_err_deg, 2),
                        }
                        self._assisted_in_turn = self._last_assist_at_s is not None
                        self._reset_window(now_s=now_s, abs_err_rad=abs_err_rad)
                        self._continuous_req_since_s = now_s
                        return TurnMonitorResult(
                            True,
                            "recovered",
                            correction_deg=model_corr_deg,
                            speed_dps=model_spd_dps,
                            diagnostic=diag_rec,
                        )
                self.reported_no_progress = True
                diag = {
                    "reason": "turn_no_progress",
                    "requested_dps": round(req_rate_dps, 2),
                    "model_suggested_deg": round(math.degrees(ardy.yaw_delta_rad), 2),
                    "pending_sched_deg": round(sched.pending_deg, 2),
                    "measured_net_deg": round(anchor_net_deg, 2),
                    "lookahead_err_deg": round(math.degrees(lookahead_err_rad), 2),
                    "elapsed_from_anchor_s": round(elapsed_anchor, 3),
                    "sched_yaw_deg": round(sched.yaw_deg, 2),
                }
                return TurnMonitorResult(
                    True,
                    "turn_no_progress",
                    correction_deg=0.0,
                    halt_turn=True,
                    diagnostic=diag,
                )

            # Still between 0.85 s and 1.45 s: check ALREADY-GENERATED valid ARDY chunk first.
            rem_needed_deg = max(0.0, self.MIN_PROGRESS_DEG - max(0.0, anchor_net_deg))
            if ardy.has_generated_turn_chunk and ardy.chunk_valid:
                upcoming_same_deg = math.degrees(ardy.upcoming_yaw_rad) * self.req_sign
                if upcoming_same_deg >= rem_needed_deg:
                    return TurnMonitorResult(
                        True,
                        "wait_generated_chunk",
                        correction_deg=model_corr_deg,
                        speed_dps=model_spd_dps,
                        diagnostic={
                            "anchor_net_deg": round(anchor_net_deg, 2),
                            "upcoming_same_deg": round(upcoming_same_deg, 2),
                            "elapsed_s": round(elapsed_anchor, 3),
                        },
                    )

            # Rate-limited residual assist covering ONLY what model & in-flight scheduler miss.
            if not turn_allowed:
                return TurnMonitorResult(True, "wait_ardy", correction_deg=0.0)
            tick_dt = max(0.02, min(0.20, float(dt_s)))
            # Deduplicate against approved model yaw and in-flight scheduler turn without shrinking target
            model_cover_deg = max(0.0, math.degrees(ardy.yaw_delta_rad) * self.req_sign)
            sched_cover_deg = max(0.0, sched.pending_deg * self.req_sign)
            # ARDY 在线但尚未切入 turning（如刚从 idle/walking 起转）时，把平脚兜底角速度压到 28°/s，
            # 已切入 turning 后限幅 38°/s，消除 55°/s 猛甩粘地转盘感同时保住防卡死收敛能力与在途目标连续性。
            eff_assist_dps = (
                (28.0 if ardy.regime != "turning" else 38.0)
                if ardy.active
                else self.MAX_ASSIST_DPS
            )
            eff_assist_dps = min(self.MAX_ASSIST_DPS, eff_assist_dps)
            target_step_deg = min(abs_err_deg, self.MAX_ASSIST_DPS * max(tick_dt, 0.10))
            desired_from_now_deg = (
                max(0.0, target_step_deg - model_cover_deg)
                if ardy.path_chase_active
                else min(abs_err_deg, max(target_step_deg, min(11.5, model_cover_deg)))
            )
            speed_dps = min(eff_assist_dps, max(20.0, abs(req_rate_dps) * 0.85))
            corr_deg, eff_spd = self._compose_turn_command(
                abs_err_deg=abs_err_deg,
                desired_from_now_deg=desired_from_now_deg,
                sched=sched,
                min_topup_deg=0.5,
                speed_dps=speed_dps,
            )
            shortfall_deg = max(0.0, desired_from_now_deg - sched_cover_deg)
            self._last_assist_at_s = now_s
            return TurnMonitorResult(
                True,
                "assist",
                correction_deg=corr_deg,
                speed_dps=eff_spd,
                diagnostic={
                    "anchor_net_deg": round(anchor_net_deg, 2),
                    "model_cover_deg": round(model_cover_deg, 2),
                    "sched_cover_deg": round(sched_cover_deg, 2),
                    "shortfall_deg": round(shortfall_deg, 2),
                    "elapsed_s": round(elapsed_anchor, 3),
                },
            )

        # 2) Not yet stalled: inspect sliding window (0.85 s initial; 0.25 s after assist-only recovery)
        eff_window_s = self.REASSIST_WINDOW_S if self._assisted_in_turn else self.WINDOW_S
        cont_elapsed = now_s - self._continuous_req_since_s
        if cont_elapsed < eff_window_s - 1e-6:
            return TurnMonitorResult(
                True,
                "wait_ardy",
                correction_deg=model_corr_deg,
                speed_dps=model_spd_dps,
            )

        # Pick reference point at or just after now_s - eff_window_s
        win_start_target = now_s - eff_window_s
        ref = self._history[0]
        for item in self._history:
            if item[0] <= win_start_target + 1e-6:
                ref = item
            else:
                break
        win_start_t, win_start_cum, win_start_err = ref
        net_deg = math.degrees(self._cum_signed_rad - win_start_cum)
        err_shrunk = abs_err_deg <= (math.degrees(win_start_err) - self.ERR_CONVERGE_EPS_DEG)

        if net_deg >= self.MIN_PROGRESS_DEG and err_shrunk:
            return TurnMonitorResult(
                True,
                "wait_ardy",
                correction_deg=model_corr_deg,
                speed_dps=model_spd_dps,
                diagnostic={"window_net_deg": round(net_deg, 2), "abs_err_deg": round(abs_err_deg, 2)},
            )

        if net_deg >= self.MIN_PROGRESS_DEG and not err_shrunk:
            # Physically rotated >= 5 deg without converging: anchor and flag without accelerating!
            self._stall_anchor_t = max(self._continuous_req_since_s, win_start_t)
            self._stall_anchor_cum_rad = win_start_cum
            self._stall_anchor_err_rad = win_start_err
            return TurnMonitorResult(
                True,
                "err_not_converging",
                correction_deg=0.0,
                diagnostic={
                    "reason": "rotated_without_error_convergence",
                    "window_net_deg": round(net_deg, 2),
                    "win_start_err_deg": round(math.degrees(win_start_err), 2),
                    "abs_err_deg": round(abs_err_deg, 2),
                },
            )

        # First stall trigger: anchor ONCE at start of this 0.85 s window!
        self._stall_anchor_t = max(self._continuous_req_since_s, win_start_t)
        self._stall_anchor_cum_rad = win_start_cum
        self._stall_anchor_err_rad = win_start_err

        # Re-evaluate immediately under anchored branch (checks generated chunk vs residual assist)
        rem_needed_deg = max(0.0, self.MIN_PROGRESS_DEG - max(0.0, net_deg))
        if ardy.has_generated_turn_chunk and ardy.chunk_valid:
            upcoming_same_deg = math.degrees(ardy.upcoming_yaw_rad) * self.req_sign
            if upcoming_same_deg >= rem_needed_deg:
                return TurnMonitorResult(
                    True,
                    "wait_generated_chunk",
                    correction_deg=model_corr_deg,
                    speed_dps=model_spd_dps,
                    diagnostic={
                        "anchor_net_deg": round(net_deg, 2),
                        "upcoming_same_deg": round(upcoming_same_deg, 2),
                        "anchor_t": round(self._stall_anchor_t, 4),
                    },
                )

        if not turn_allowed:
            return TurnMonitorResult(True, "wait_ardy", correction_deg=0.0)

        tick_dt = max(0.02, min(0.20, float(dt_s)))
        model_cover_deg = max(0.0, math.degrees(ardy.yaw_delta_rad) * self.req_sign)
        sched_cover_deg = max(0.0, sched.pending_deg * self.req_sign)
        eff_assist_dps = (
            (28.0 if ardy.regime != "turning" else 38.0)
            if ardy.active
            else self.MAX_ASSIST_DPS
        )
        eff_assist_dps = min(self.MAX_ASSIST_DPS, eff_assist_dps)
        target_step_deg = min(abs_err_deg, self.MAX_ASSIST_DPS * max(tick_dt, 0.10))
        desired_from_now_deg = (
            max(0.0, target_step_deg - model_cover_deg)
            if ardy.path_chase_active
            else min(abs_err_deg, max(target_step_deg, min(11.5, model_cover_deg)))
        )
        speed_dps = min(eff_assist_dps, max(20.0, abs(req_rate_dps) * 0.85))
        corr_deg, eff_spd = self._compose_turn_command(
            abs_err_deg=abs_err_deg,
            desired_from_now_deg=desired_from_now_deg,
            sched=sched,
            min_topup_deg=0.5,
            speed_dps=speed_dps,
        )
        shortfall_deg = max(0.0, desired_from_now_deg - sched_cover_deg)
        self._last_assist_at_s = now_s
        return TurnMonitorResult(
            True,
            "assist",
            correction_deg=corr_deg,
            speed_dps=eff_spd,
            diagnostic={
                "anchor_t": round(self._stall_anchor_t, 4),
                "anchor_net_deg": round(net_deg, 2),
                "model_cover_deg": round(model_cover_deg, 2),
                "sched_cover_deg": round(sched_cover_deg, 2),
                "shortfall_deg": round(shortfall_deg, 2),
            },
        )


# ---- Shadow comparison record & unified controller ----


@dataclass(frozen=True)
class ShadowComparisonRecord:
    now_s: float
    goal_id: int
    phase: str
    intervention: str
    reasons: tuple[str, ...]
    ardy_v_fwd_mps: float
    ardy_v_right_mps: float
    new_axis_v: float
    new_axis_h: float
    new_turn_deg: float
    legacy_axis_v: float
    legacy_axis_h: float
    legacy_turn_deg: float
    pose_xy_m: tuple[float, float] | None
    pose_theta_rad: float | None
    brake_started: bool


@dataclass
class ControllerStats:
    adopt_ardy_ticks: int = 0
    clamp_lateral_ticks: int = 0
    clamp_brake_ticks: int = 0
    clamp_clearance_ticks: int = 0
    clamp_map_lag_ticks: int = 0
    veto_stop_ticks: int = 0
    turn_wait_ticks: int = 0
    turn_assist_ticks: int = 0
    turn_no_progress_count: int = 0
    arrived_count: int = 0
    arrival_unconfirmed_count: int = 0


class LocomotionController:
    """Single-tick NavMesh + ARDY motion controller (pure, offline-replayable).

    Supports three operating modes via a single mode switch:
    - ``legacy``: P0 safety/stop fixes active on legacy path; controller idle.
    - ``shadow``: runs alongside legacy on the same snapshot & inference, recording
      decisions and deltas without writing outputs.
    - ``unified``: owns translation and yaw outputs for plain NavMesh ``goto`` and
      ``goto_relative`` while preserving natural ARDY root-velocity cadence.
    """

    SIDE_CLAMP_START_M: float = 0.70
    SIDE_CLAMP_HARD_M: float = 0.35
    FWD_CLEARANCE_BRAKE_M: float = 1.60
    WALK_YAW_DEADBAND_DEG: float = 8.0
    WALK_YAW_CHASE_DEADBAND_DEG: float = 15.0
    WALK_YAW_CHASE_HOLD_S: float = 0.35
    WALK_YAW_CHASE_IMMEDIATE_DEG: float = 48.0
    WALK_YAW_MAX_ASSIST_DPS: float = 40.0
    LATERAL_SWAY_DEADBAND_MPS: float = 0.16
    SUSTAINED_CLAMP_S: float = 0.35

    def __init__(
        self,
        *,
        mode: LocomotionMode = "unified",
        stop_model: StopModelParams | None = None,
        vrc_fwd_max_mps: float = VRC_DEFAULT_FWD_MAX_MPS,
        vrc_right_max_mps: float = VRC_DEFAULT_RIGHT_MAX_MPS,
        shadow_history_size: int = 256,
    ) -> None:
        if mode not in VALID_LOCOMOTION_MODES:
            raise ValueError(f"invalid locomotion mode: {mode!r}")
        self._mode: LocomotionMode = mode
        self.calibrator = StopModelCalibrator(stop_model)
        self.vrc_fwd_max_mps = float(vrc_fwd_max_mps)
        self.vrc_right_max_mps = float(vrc_right_max_mps)
        self.arrival = ArrivalConfirmationTracker()
        self.turn_monitor = TurnProgressMonitor()
        self.stats = ControllerStats()
        self._shadow_log: deque[ShadowComparisonRecord] = deque(maxlen=max(16, int(shadow_history_size)))
        self._active_goal_id: int = 0
        self._last_tick_s: float | None = None
        self._last_axes: tuple[float, float] = (0.0, 0.0)
        self._last_approved_vel: tuple[float, float] = (0.0, 0.0)
        self._brake_started_at_s: float | None = None
        self._clr_cap_mps: float | None = None
        self._short_step_started: bool = False
        self._short_step_path_id: int = 0
        self._short_step_budget_m: float = 0.0
        self._short_step_consumed_m: float = 0.0
        self._zero_clamp_since_s: float | None = None
        self._zero_clamp_active: bool = False
        self._sustained_clamp_s: float = 0.0
        self._clamped_speed_ema: float = 0.0
        self._walk_yaw_drift_s: float = 0.0
        self._walk_yaw_drift_sign: float = 0.0
        self._approved_vel_scale_ema: float = 1.0
        self._approved_yaw_scale_ema: float = 1.0
        self._warm_handover_from_goal_id: int = 0
        self._warm_handover_to_goal_id: int = 0
        self._warm_handover_until_s: float = 0.0
        self._last_decision: LocomotionDecision | None = None
        self._recovery_since_s: float | None = None
        self._recovery_sign = 0.0

    @property
    def mode(self) -> LocomotionMode:
        return self._mode

    @property
    def stop_model(self) -> StopModelParams:
        return self.calibrator.params

    @property
    def last_axes(self) -> tuple[float, float]:
        return self._last_axes

    @property
    def translation_clamped_zero(self) -> bool:
        """控制器因停距/净空/等图/短步拦截持续把平移压成 0 时为 True（不含等待 ARDY 启动/转弯）。"""
        return bool(self._zero_clamp_active)

    def set_vrc_max_speeds(self, fwd_max_mps: float, right_max_mps: float) -> None:
        if math.isfinite(fwd_max_mps) and fwd_max_mps > 0.2:
            self.vrc_fwd_max_mps = float(fwd_max_mps)
        if math.isfinite(right_max_mps) and right_max_mps > 0.2:
            self.vrc_right_max_mps = float(right_max_mps)

    def set_mode(
        self,
        mode: LocomotionMode,
        *,
        is_stationary: bool = True,
        has_active_goal: bool = False,
        force_rollback: bool = False,
    ) -> tuple[bool, str | None]:
        """Switch mode cleanly. Only allowed while stationary with no active goal (unless rollback)."""
        if mode not in VALID_LOCOMOTION_MODES:
            return False, f"invalid_mode:{mode}"
        if mode == self._mode:
            return True, None
        if not force_rollback and (not is_stationary or has_active_goal):
            return False, "must_be_idle_and_stationary_to_switch_mode"
        self.reset_goal_state()
        self._mode = mode
        return True, None

    def reset_goal_state(self) -> None:
        """Clear all goal-scoped control state (on cancel, handover, rollback, or new goal)."""
        self._active_goal_id = 0
        self._last_decision = None
        self._recovery_since_s = None
        self._recovery_sign = 0.0
        self._last_axes = (0.0, 0.0)
        self._last_approved_vel = (0.0, 0.0)
        self._brake_started_at_s = None
        self._clr_cap_mps = None
        self._short_step_started = False
        self._short_step_path_id = 0
        self._short_step_budget_m = 0.0
        self._short_step_consumed_m = 0.0
        self._zero_clamp_since_s = None
        self._zero_clamp_active = False
        self._sustained_clamp_s = 0.0
        self._clamped_speed_ema = 0.0
        self._walk_yaw_drift_s = 0.0
        self._walk_yaw_drift_sign = 0.0
        self._approved_vel_scale_ema = 1.0
        self._approved_yaw_scale_ema = 1.0
        self._warm_handover_from_goal_id: int = 0
        self._warm_handover_to_goal_id: int = 0
        self._warm_handover_until_s: float = 0.0
        self.arrival.reset()
        self.turn_monitor.reset()

    def begin_warm_goal_handover(
        self,
        *,
        from_goal_id: int,
        to_goal_id: int,
        now_s: float,
        max_s: float = 0.55,
    ) -> None:
        """同向热切目标期间允许原 path_chase walking 段继续平稳承接最多 ``max_s`` 秒，
        同时等待 ARDY 分支生成新目标的弯道步态，期间仍严格执行所有净空/停距限幅。"""
        if int(from_goal_id) > 0 and int(to_goal_id) > 0 and int(from_goal_id) != int(to_goal_id):
            self._warm_handover_from_goal_id = int(from_goal_id)
            self._warm_handover_to_goal_id = int(to_goal_id)
            self._warm_handover_until_s = float(now_s) + max(0.05, min(1.20, float(max_s)))
        else:
            self._clear_warm_goal_handover()

    def _clear_warm_goal_handover(self) -> None:
        self._warm_handover_from_goal_id = 0
        self._warm_handover_to_goal_id = 0
        self._warm_handover_until_s = 0.0

    def approved_branch_scales(self) -> tuple[float, float]:
        """Return smoothed ``(approved_vel_scale, approved_yaw_scale)`` for ARDY branch projection."""
        return (
            round(max(0.0, min(1.0, self._approved_vel_scale_ema)), 3),
            round(max(0.0, min(1.0, self._approved_yaw_scale_ema)), 3),
        )

    def shadow_records(self) -> list[ShadowComparisonRecord]:
        return list(self._shadow_log)

    def record_shadow_comparison(
        self,
        decision: LocomotionDecision,
        *,
        ardy: ArdyMotionSample,
        nav: NavLocomotionSnapshot,
        legacy_axes: tuple[float, float],
        legacy_turn_deg: float = 0.0,
    ) -> ShadowComparisonRecord:
        rec = ShadowComparisonRecord(
            now_s=decision.now_s,
            goal_id=decision.goal_id,
            phase=decision.phase,
            intervention=decision.intervention,
            reasons=decision.reasons,
            ardy_v_fwd_mps=round(float(ardy.v_fwd_mps), 4),
            ardy_v_right_mps=round(float(ardy.v_right_mps), 4),
            new_axis_v=round(float(decision.axis_vertical), 4),
            new_axis_h=round(float(decision.axis_horizontal), 4),
            new_turn_deg=round(float(decision.turn_correction_deg), 3),
            legacy_axis_v=round(float(legacy_axes[0]), 4),
            legacy_axis_h=round(float(legacy_axes[1]), 4),
            legacy_turn_deg=round(float(legacy_turn_deg), 3),
            pose_xy_m=nav.pose_xy_m,
            pose_theta_rad=nav.pose_theta_rad,
            brake_started=self._brake_started_at_s is not None,
        )
        self._shadow_log.append(rec)
        return rec

    def snapshot_status(self) -> dict[str, Any]:
        last = self._last_decision
        return {
            "mode": self._mode,
            "active_goal_id": self._active_goal_id,
            "stop_model": {
                "latency_fwd_s": round(self.stop_model.latency_fwd_s, 4),
                "decel_fwd_mps2": round(self.stop_model.decel_fwd_mps2, 3),
                "latency_lat_s": round(self.stop_model.latency_lat_s, 4),
                "decel_lat_mps2": round(self.stop_model.decel_lat_mps2, 3),
                "safety_margin_m": round(self.stop_model.safety_margin_m, 3),
            },
            "stats": {
                "adopt_ardy_ticks": self.stats.adopt_ardy_ticks,
                "clamp_lateral_ticks": self.stats.clamp_lateral_ticks,
                "clamp_brake_ticks": self.stats.clamp_brake_ticks,
                "clamp_clearance_ticks": self.stats.clamp_clearance_ticks,
                "clamp_map_lag_ticks": self.stats.clamp_map_lag_ticks,
                "veto_stop_ticks": self.stats.veto_stop_ticks,
                "turn_wait_ticks": self.stats.turn_wait_ticks,
                "turn_assist_ticks": self.stats.turn_assist_ticks,
                "turn_no_progress_count": self.stats.turn_no_progress_count,
                "arrived_count": self.stats.arrived_count,
                "arrival_unconfirmed_count": self.stats.arrival_unconfirmed_count,
            },
            "shadow_count": len(self._shadow_log),
            "last_decision": (
                None
                if last is None
                else {
                    "phase": last.phase,
                    "intervention": last.intervention,
                    "reasons": list(last.reasons),
                    "axis_v": round(last.axis_vertical, 4),
                    "axis_h": round(last.axis_horizontal, 4),
                    "turn_deg": round(last.turn_correction_deg, 3),
                    "arrival_confirmed": last.arrival_confirmed,
                    "arrival_unconfirmed": last.arrival_unconfirmed,
                    "turn_no_progress": last.turn_no_progress,
                }
            ),
        }

    def _finish(
        self,
        decision: LocomotionDecision,
        *,
        dt_s: float = 0.02,
        blocked_at_zero: bool = False,
    ) -> LocomotionDecision:
        if blocked_at_zero:
            if self._zero_clamp_since_s is None:
                self._zero_clamp_since_s = decision.now_s
            # 放宽到 0.40 s 真实连续时长再触发 ARDY 原地收脚停步，避免短暂擦障（0.15-0.25 s）反复诱发 idle->walk 重启顿挫。
            self._zero_clamp_active = (decision.now_s - self._zero_clamp_since_s) >= 0.40 - 1e-6
        else:
            self._zero_clamp_since_s = None
            self._zero_clamp_active = False
        self._last_axes = (decision.axis_vertical, decision.axis_horizontal)
        self._last_approved_vel = (decision.approved_v_fwd_mps, decision.approved_v_right_mps)
        self._last_decision = decision
        return decision

    def _recovery_turn(
        self, nav: NavLocomotionSnapshot, ardy: ArdyMotionSample,
        sched: SchedulerHeadingSample, rate_rps: float, now: float,
    ) -> LocomotionDecision:
        """只执行本拍获准的原地避让或扫视，不向普通路径的前视点纠偏。"""
        self.turn_monitor.reset()
        self._short_step_started = False
        sign = math.copysign(1.0, rate_rps)
        if self._recovery_since_s is None or self._recovery_sign != sign:
            self._recovery_since_s = now
            self._recovery_sign = sign

        # 导航角速度是上限。让已有转身段带动朝向，换脚期间短暂等待，避免整段被近障急停吞掉。
        speed = min(65.0, abs(math.degrees(rate_rps)))
        if not ardy.chunk_valid or ardy.regime == "stale":
            speed = 0.0
        elif ardy.active:
            model_step = sign * math.degrees(ardy.yaw_delta_rad) if ardy.regime == "turning" else 0.0
            if model_step >= 0.6:
                speed = min(speed, model_step / 0.10)
            elif ardy.regime == "walking" and now - self._recovery_since_s < (TurnProgressMonitor.WINDOW_S + 0.65):
                # 正在从急停 walking 切入原地转身时，禁止对僵停/收脚的旧 walking 段施加平脚硬拧；超时后再低速兜底。
                speed = 0.0
            elif ardy.regime == "walking":
                speed = min(speed, 22.0)
            elif now - self._recovery_since_s < TurnProgressMonitor.WINDOW_S:
                speed = 0.0
        # 按当前朝向重定向。仅当剩余角度和速度都匹配时去重，避免继承之前的大转角或快转速。
        step_deg = speed * 0.10
        rate_changed = sched.turn_speed_dps > 0.0 and abs(sched.turn_speed_dps - speed) >= 0.5
        send = step_deg >= 0.5 and (abs(step_deg - sign * sched.pending_deg) >= 0.5 or rate_changed)
        return self._finish(LocomotionDecision(
            now_s=now, goal_id=nav.goal_id, phase="recovery_turn",
            approved_v_fwd_mps=0.0, approved_v_right_mps=0.0,
            axis_vertical=0.0, axis_horizontal=0.0, axis_ttl_s=0.0,
            turn_correction_deg=sign * step_deg if send else 0.0,
            turn_speed_dps=speed if send else None,
            halt_turn=step_deg < 0.5, hard_stop=nav.near_obstacle,
            intervention="recovery_turn", reasons=(nav.reason,),
        ))

    def step(
        self,
        nav: NavLocomotionSnapshot,
        ardy: ArdyMotionSample,
        feedback: MotionFeedbackSample,
        sched: SchedulerHeadingSample,
        *,
        now_s: float,
    ) -> LocomotionDecision:
        """Compute one deterministic 50 Hz locomotion control decision."""
        now = float(now_s)
        dt = 0.02 if self._last_tick_s is None else max(0.005, min(0.25, now - self._last_tick_s))
        self._last_tick_s = now

        # Inactive / non-unified / cancelled goal
        if not nav.running or not nav.is_unified_nav():
            if self._active_goal_id != 0:
                self.reset_goal_state()
            return self._finish(
                LocomotionDecision(
                    now_s=now,
                    goal_id=0,
                    phase="idle",
                    approved_v_fwd_mps=0.0,
                    approved_v_right_mps=0.0,
                    axis_vertical=0.0,
                    axis_horizontal=0.0,
                    axis_ttl_s=0.0,
                    halt_turn=False,
                    intervention="idle",
                )
            )

        # Goal switch resets goal-scoped state (replan keeps goal_id intact!)
        if nav.goal_id != self._active_goal_id:
            warm_from = self._warm_handover_from_goal_id
            warm_to = self._warm_handover_to_goal_id
            warm_until = self._warm_handover_until_s
            keep_warm = bool(warm_from > 0 and warm_to == nav.goal_id and now <= warm_until)
            saved_axes = self._last_axes
            saved_vel = self._last_approved_vel
            self.reset_goal_state()
            self._active_goal_id = nav.goal_id
            if keep_warm:
                self._warm_handover_from_goal_id = warm_from
                self._warm_handover_to_goal_id = warm_to
                self._warm_handover_until_s = warm_until
                self._last_axes = saved_axes
                self._last_approved_vel = saved_vel

        # 1) Authorization & safety checks FIRST — never delay stopping to finish an animation.
        veto_reasons: list[str] = []
        if nav.safety_read_error:
            veto_reasons.append(f"safety_read_error:{nav.safety_read_error}")
        if nav.is_expired(now):
            veto_reasons.append("snapshot_expired")
        if not nav.drive_enabled:
            veto_reasons.append("drive_disabled")
        if nav.drive_block:
            veto_reasons.append(f"drive_block:{nav.drive_block}")
        if nav.falling:
            veto_reasons.append("falling")
        if nav.steep_drop:
            veto_reasons.append("steep_drop")
        if nav.pose_stale:
            veto_reasons.append("pose_stale")
        if nav.stereo_stale:
            veto_reasons.append("stereo_stale")
        if nav.near_obstacle:
            veto_reasons.append("near_obstacle")
        if not nav.translation_allowed and nav.stop_reason and nav.stop_reason not in veto_reasons:
            # Near obstacle / steep drop / narrow front etc.
            if nav.stop_reason not in ("turning", "arriving", "arrived", "wait_map"):
                veto_reasons.append(nav.stop_reason)

        hard_safety_veto = bool(
            nav.safety_read_error
            or nav.is_expired(now)
            or not nav.drive_enabled
            or nav.drive_block
            or nav.falling
            or nav.steep_drop
            or nav.pose_stale
            or nav.stereo_stale
        )
        # Inside goal tolerance, axes are already forced to 0.0. If already slowed (<0.35 m/s)
        # with zero axes, do not let a transient stereo near_obstacle blip trigger notify_hard_stop()
        # and interrupt a smooth goal_approach landing into an awkward mid-stride freeze.
        meas_spd_early = (
            float(feedback.horizontal_speed_mps)
            if (feedback.available and feedback.horizontal_speed_mps is not None)
            else 0.0
        )
        axes_already_zero = (abs(self._last_axes[0]) <= 1e-4 and abs(self._last_axes[1]) <= 1e-4)
        near_veto_active = bool(
            nav.near_obstacle
            and not (nav.in_goal_tol and axes_already_zero and meas_spd_early < 0.35)
        )
        stopped_outside_tol = bool(
            nav.state in ("stopped", "blocked")
            and not nav.turning_in_place
            and not (nav.in_goal_tol and axes_already_zero and meas_spd_early < 0.35)
        )
        # 近障只可保留导航专门批准的原地转身。失去定位、撤权、陡降等仍同时否决平移和转向。
        recovery_rate = nav.recovery_turn_rate_rps()
        recovery_blocked = bool(recovery_rate and (
            nav.airborne or nav.grounded is False or feedback.grounded is False
            or nav.stop_reason not in (None, "near_obstacle", "avoid_stopped", "narrow_front", "turning")
        ))
        if recovery_blocked:
            veto_reasons.append("recovery_turn_blocked")
        if not recovery_rate or hard_safety_veto or recovery_blocked:
            self._recovery_since_s = None
        if hard_safety_veto or recovery_blocked or (
            (near_veto_active or stopped_outside_tol) and not recovery_rate
        ):
            self.stats.veto_stop_ticks += 1
            self.turn_monitor.reset()
            self._short_step_started = False
            self._clear_warm_goal_handover()
            self.arrival.interrupt_settle()
            return self._finish(
                LocomotionDecision(
                    now_s=now,
                    goal_id=nav.goal_id,
                    phase="veto_stop",
                    approved_v_fwd_mps=0.0,
                    approved_v_right_mps=0.0,
                    axis_vertical=0.0,
                    axis_horizontal=0.0,
                    axis_ttl_s=0.0,
                    turn_correction_deg=0.0,
                    halt_turn=True,
                    hard_stop=True,
                    intervention="veto",
                    reasons=tuple(veto_reasons or [nav.reason or "safety_veto"]),
                )
            )

        # 2) Explore frontier arrival/completion: cleanly settle without goto's 2-stage terminal arrival
        if not nav.is_plain_goto() and (
            nav.in_goal_tol or nav.state in ("frontier_reached", "arrived", "explore_done")
        ):
            self._short_step_started = False
            self.turn_monitor.reset()
            return self._finish(
                LocomotionDecision(
                    now_s=now,
                    goal_id=nav.goal_id,
                    phase="hold_stop",
                    approved_v_fwd_mps=0.0,
                    approved_v_right_mps=0.0,
                    axis_vertical=0.0,
                    axis_horizontal=0.0,
                    axis_ttl_s=0.0,
                    halt_turn=True,
                    hard_stop=False,
                    intervention="stop",
                    reasons=(nav.state or "frontier_reached",),
                )
            )

        # 2b) Two-stage arrival confirmation when inside goal tolerance (plain goto only)
        if nav.is_plain_goto() and (nav.in_goal_tol or nav.state in ("arriving", "arrived")):
            self._short_step_started = False
            # Always command zero translation axes once in tolerance; count axes as zero
            # only once previous output has already been cleared (never on a tick still braking).
            axes_zero_now = (abs(self._last_axes[0]) <= 1e-4 and abs(self._last_axes[1]) <= 1e-4)
            arr = self.arrival.update(
                now_s=now,
                goal_id=nav.goal_id,
                in_goal_tol=bool(nav.in_goal_tol),
                axes_zero=axes_zero_now,
                feedback=feedback,
                pose_xy_m=nav.pose_xy_m,
                pose_at_s=nav.pose_at_s,
                pose_stale=nav.pose_stale,
                grounded=nav.grounded,
                falling=nav.falling,
                airborne=nav.airborne,
                odometry_m=nav.odometry_m,
                map_shift_rev=nav.map_shift_rev,
            )
            if arr.status == "arrived":
                self.stats.arrived_count += 1
                return self._finish(
                    LocomotionDecision(
                        now_s=now,
                        goal_id=nav.goal_id,
                        phase="arrived",
                        approved_v_fwd_mps=0.0,
                        approved_v_right_mps=0.0,
                        axis_vertical=0.0,
                        axis_horizontal=0.0,
                        axis_ttl_s=0.0,
                        halt_turn=True,
                        hard_stop=False,
                        intervention="stop",
                        reasons=("goal_settled",),
                        arrival_confirmed=True,
                        first_tol_to_settled_m=arr.first_tol_to_settled_m,
                        first_tol_odometry_m=arr.first_tol_odometry_m,
                        first_tol_map_correction_m=arr.first_tol_map_correction_m,
                    )
                )
            if arr.status == "unconfirmed":
                self.stats.arrival_unconfirmed_count += 1
                return self._finish(
                    LocomotionDecision(
                        now_s=now,
                        goal_id=nav.goal_id,
                        phase="arrival_unconfirmed",
                        approved_v_fwd_mps=0.0,
                        approved_v_right_mps=0.0,
                        axis_vertical=0.0,
                        axis_horizontal=0.0,
                        axis_ttl_s=0.0,
                        halt_turn=True,
                        hard_stop=False,
                        intervention="stop",
                        reasons=(arr.reason or "arrival_unconfirmed",),
                        arrival_unconfirmed=True,
                        arrival_unconfirmed_reason=arr.reason or "arrival_unconfirmed",
                        first_tol_to_settled_m=arr.first_tol_to_settled_m,
                        first_tol_odometry_m=arr.first_tol_odometry_m,
                        first_tol_map_correction_m=arr.first_tol_map_correction_m,
                    )
                )
            if arr.status == "left_tolerance":
                return self._finish(
                    LocomotionDecision(
                        now_s=now,
                        goal_id=nav.goal_id,
                        phase="hold_stop",
                        approved_v_fwd_mps=0.0,
                        approved_v_right_mps=0.0,
                        axis_vertical=0.0,
                        axis_horizontal=0.0,
                        axis_ttl_s=0.0,
                        halt_turn=False,
                        intervention="stop",
                        reasons=("left_goal_tolerance_revalidate",),
                        left_goal_tolerance=True,
                    )
                )
            return self._finish(
                LocomotionDecision(
                    now_s=now,
                    goal_id=nav.goal_id,
                    phase="arriving",
                    approved_v_fwd_mps=0.0,
                    approved_v_right_mps=0.0,
                    axis_vertical=0.0,
                    axis_horizontal=0.0,
                    axis_ttl_s=0.0,
                    halt_turn=True,
                    hard_stop=False,
                    intervention="stop",
                    reasons=(arr.reason or "settling",),
                    first_tol_to_settled_m=arr.first_tol_to_settled_m,
                    first_tol_odometry_m=arr.first_tol_odometry_m,
                    first_tol_map_correction_m=arr.first_tol_map_correction_m,
                )
            )
        else:
            # Notify arrival tracker if we previously entered tol and now left it
            if self.arrival.active:
                self.arrival.update(
                    now_s=now,
                    goal_id=nav.goal_id,
                    in_goal_tol=False,
                    axes_zero=True,
                    feedback=feedback,
                    pose_xy_m=nav.pose_xy_m,
                    pose_at_s=nav.pose_at_s,
                    pose_stale=nav.pose_stale,
                    grounded=nav.grounded,
                    falling=nav.falling,
                    airborne=nav.airborne,
                    odometry_m=nav.odometry_m,
                    map_shift_rev=nav.map_shift_rev,
                )
                return self._finish(
                    LocomotionDecision(
                        now_s=now,
                        goal_id=nav.goal_id,
                        phase="hold_stop",
                        approved_v_fwd_mps=0.0,
                        approved_v_right_mps=0.0,
                        axis_vertical=0.0,
                        axis_horizontal=0.0,
                        axis_ttl_s=0.0,
                        intervention="stop",
                        reasons=("left_goal_tolerance_revalidate",),
                        left_goal_tolerance=True,
                    )
                )

        if recovery_rate:
            return self._recovery_turn(nav, ardy, sched, recovery_rate, now)

        # Wait for map / replan without stepping blindly (preserve active turn_monitor across transient replan,
        # but reset on frontier_pause between explore frontiers)
        if nav.state == "wait_map":
            if nav.reason == "frontier_pause":
                self.turn_monitor.reset()
            return self._finish(
                LocomotionDecision(
                    now_s=now,
                    goal_id=nav.goal_id,
                    phase="turning_in_place" if self.turn_monitor.active else "hold_stop",
                    approved_v_fwd_mps=0.0,
                    approved_v_right_mps=0.0,
                    axis_vertical=0.0,
                    axis_horizontal=0.0,
                    axis_ttl_s=0.0,
                    halt_turn=False,
                    intervention="turn_wait_ardy" if self.turn_monitor.active else "stop",
                    reasons=(nav.reason or "wait_map",),
                ),
                dt_s=dt,
                blocked_at_zero=(not self.turn_monitor.active),
            )

        # 3) In-place turn check & continuous turn-progress guard (50 deg default; syncs to 75 deg in open curved walk)
        eff_turn_enter_rad = (
            nav.turn_enter_err_rad
            if (
                nav.turn_enter_err_rad is not None
                and nav.state == "following"
                and nav.path_waypoints_usable
                and not nav.turning_in_place
                and not nav.near_obstacle
                and not nav.steep_drop
            )
            else None
        )
        turn_res = self.turn_monitor.update(
            now_s=now,
            dt_s=dt,
            goal_id=nav.goal_id,
            lookahead_err_rad=nav.lookahead_err_rad,
            requested_turn_rate_rps=nav.requested_turn_rate_rps,
            pose_theta_rad=nav.pose_theta_rad,
            pose_at_s=nav.pose_at_s,
            pose_stale=nav.pose_stale,
            map_yaw_rev=nav.map_yaw_rev,
            ardy=ardy,
            sched=sched,
            turn_allowed=bool(nav.drive_enabled and not nav.falling and not nav.steep_drop),
            hint_turning_in_place=bool(nav.turning_in_place or nav.state == "turning"),
            enter_err_rad=eff_turn_enter_rad,
        )
        if turn_res.action == "turn_no_progress":
            is_first = turn_res.diagnostic is not None
            if is_first:
                self.stats.turn_no_progress_count += 1
            return self._finish(
                LocomotionDecision(
                    now_s=now,
                    goal_id=nav.goal_id,
                    phase="turn_no_progress",
                    approved_v_fwd_mps=0.0,
                    approved_v_right_mps=0.0,
                    axis_vertical=0.0,
                    axis_horizontal=0.0,
                    axis_ttl_s=0.0,
                    turn_correction_deg=0.0,
                    halt_turn=True,
                    hard_stop=True,
                    intervention="veto",
                    reasons=("turn_no_progress",),
                    turn_no_progress=is_first,
                    turn_diagnostic=turn_res.diagnostic,
                )
            )
        if turn_res.in_place_turning:
            # Translation axes strictly ZERO while turning in place!
            if turn_res.action == "assist":
                self.stats.turn_assist_ticks += 1
                interv = "turn_assist"
            else:
                self.stats.turn_wait_ticks += 1
                interv = "turn_wait_ardy"
            return self._finish(
                LocomotionDecision(
                    now_s=now,
                    goal_id=nav.goal_id,
                    phase="turning_in_place",
                    approved_v_fwd_mps=0.0,
                    approved_v_right_mps=0.0,
                    axis_vertical=0.0,
                    axis_horizontal=0.0,
                    axis_ttl_s=0.0,
                    turn_correction_deg=turn_res.correction_deg,
                    turn_speed_dps=turn_res.speed_dps,
                    halt_turn=turn_res.halt_turn,
                    intervention=interv,
                    reasons=(turn_res.action,),
                    turn_diagnostic=turn_res.diagnostic,
                )
            )

        # 4) Translation phase (cruise / approach / bounded short step)
        if not nav.can_translate():
            self.stats.veto_stop_ticks += 1
            return self._finish(
                LocomotionDecision(
                    now_s=now,
                    goal_id=nav.goal_id,
                    phase="hold_stop",
                    approved_v_fwd_mps=0.0,
                    approved_v_right_mps=0.0,
                    axis_vertical=0.0,
                    axis_horizontal=0.0,
                    axis_ttl_s=0.0,
                    intervention="stop",
                    reasons=(nav.stop_reason or "translation_not_allowed",),
                ),
                dt_s=dt,
                blocked_at_zero=True,
            )

        rem_m = nav.effective_remaining_m()
        dc, dl, dr = nav.clearance_m
        reasons: list[str] = []

        # Decouple chase waypoints vs stopping distance: NEVER fall back to unbounded cruise
        # when path waypoints are gated off (e.g. avoid_bias >= 0.45) near the goal!
        dist_for_short = nav.direct_goal_dist_m if nav.direct_goal_dist_m is not None else rem_m
        is_short_step_zone = bool(
            dist_for_short is not None
            and nav.goal_tol_m < dist_for_short <= 0.65
            and not nav.path_waypoints_usable
        )
        # 离开短步区、切换新路径（含 explore 换新 frontier）或剩余距离重新拉远时，立刻清零短步预算，
        # 杜绝旧短步预算归零后跨 frontier 永久把新目标锁死在 clamp_brake（原地干走路不前进）。
        if self._short_step_started and (
            not is_short_step_zone
            or (nav.path_id > 0 and self._short_step_path_id > 0 and nav.path_id != self._short_step_path_id)
            or (rem_m is not None and rem_m > 0.75)
        ):
            self._short_step_started = False
            self._short_step_path_id = 0
            self._short_step_budget_m = 0.0
            self._short_step_consumed_m = 0.0
        if is_short_step_zone:
            if not nav.short_step_allowed:
                return self._finish(
                    LocomotionDecision(
                        now_s=now,
                        goal_id=nav.goal_id,
                        phase="hold_stop",
                        approved_v_fwd_mps=0.0,
                        approved_v_right_mps=0.0,
                        axis_vertical=0.0,
                        axis_horizontal=0.0,
                        axis_ttl_s=0.0,
                        intervention="stop",
                        reasons=(
                            nav.short_step_block_reason
                            or nav.path_waypoints_block_reason
                            or "short_path_unverified",
                        ),
                        remaining_budget_m=dist_for_short,
                    ),
                    dt_s=dt,
                    blocked_at_zero=True,
                )
            if not self._short_step_started:
                self._short_step_started = True
                self._short_step_path_id = int(nav.path_id)
                # Allow entering tolerance with bounded overshoot margin, no need to hit exact center
                self._short_step_budget_m = max(0.0, float(rem_m if rem_m is not None else dist_for_short))
                self._short_step_consumed_m = 0.0
            reasons.append("bounded_short_step")

        # 过期片段即使已经退出播放，也不能被当作用户主动关闭模型。
        if not ardy.chunk_valid or ardy.regime in ("stale", "turning", "expressive"):
            return self._finish(
                LocomotionDecision(
                    now_s=now,
                    goal_id=nav.goal_id,
                    phase="hold_stop",
                    approved_v_fwd_mps=0.0,
                    approved_v_right_mps=0.0,
                    axis_vertical=0.0,
                    axis_horizontal=0.0,
                    axis_ttl_s=0.0,
                    # 刚退出原地转向等待 walking 段接管时，立即刹停调度器残余转向，防止惯性过转 30° 后猛回甩。
                    halt_turn=(ardy.regime == "turning"),
                    intervention="stop",
                    reasons=(f"ardy_not_ready:{ardy.regime}",),
                    remaining_budget_m=rem_m,
                )
            )
        if ardy.active:
            if ardy.awaiting_walk_start and ardy.regime != "walking":
                return self._finish(
                    LocomotionDecision(
                        now_s=now,
                        goal_id=nav.goal_id,
                        phase="hold_stop",
                        approved_v_fwd_mps=0.0,
                        approved_v_right_mps=0.0,
                        axis_vertical=0.0,
                        axis_horizontal=0.0,
                        axis_ttl_s=0.0,
                        intervention="stop",
                        reasons=("awaiting_walk_start",),
                        remaining_budget_m=rem_m,
                    )
                )
            warm_bridge_ok = bool(
                self._warm_handover_from_goal_id > 0
                and ardy.chunk_goal_id == self._warm_handover_from_goal_id
                and self._warm_handover_to_goal_id == nav.goal_id
                and now <= self._warm_handover_until_s
                and ardy.path_chase_active
                and ardy.regime == "walking"
                and nav.can_translate()
                and not nav.near_obstacle
                and not nav.steep_drop
                and (nav.lookahead_err_rad is None or abs(nav.lookahead_err_rad) <= math.radians(75.0))
            )
            if ardy.chunk_goal_id == nav.goal_id or now > self._warm_handover_until_s:
                self._clear_warm_goal_handover()
            if ardy.chunk_goal_id > 0 and ardy.chunk_goal_id != nav.goal_id and not warm_bridge_ok:
                return self._finish(
                    LocomotionDecision(
                        now_s=now,
                        goal_id=nav.goal_id,
                        phase="hold_stop",
                        approved_v_fwd_mps=0.0,
                        approved_v_right_mps=0.0,
                        axis_vertical=0.0,
                        axis_horizontal=0.0,
                        axis_ttl_s=0.0,
                        intervention="stop",
                        reasons=("stale_chunk_goal_id",),
                        remaining_budget_m=rem_m,
                    )
                )
            prop_fwd = max(0.0, float(ardy.v_fwd_mps))
            # Filter small natural pelvis sway (< 0.16 m/s) even under path_chase_active so straight
            # walking never ping-pongs VRChat MoveHorizontal across the 0.10 stick deadzone.
            prop_right = (
                float(ardy.v_right_mps)
                if abs(ardy.v_right_mps) >= self.LATERAL_SWAY_DEADBAND_MPS
                else 0.0
            )
        else:
            # 仅在没有安装或明确关闭 ARDY 时使用导航给出的速度。
            prop_fwd = max(0.0, float(nav.desired_speed_mps))
            prop_right = 0.0

        # Start from ARDY's exact proposal (preserving natural intra-step crests & troughs)
        out_fwd = prop_fwd
        out_right = prop_right
        clamped = False
        intervention = "adopt_ardy"

        # Minimal component clamping:
        # (a) Side wall proximity: compress ONLY velocity moving toward the close wall, keeping forward cadence!
        if out_right > 0.0 and dr < self.SIDE_CLAMP_START_M:
            frac = max(0.0, min(1.0, (dr - self.SIDE_CLAMP_HARD_M) / max(0.05, self.SIDE_CLAMP_START_M - self.SIDE_CLAMP_HARD_M)))
            new_r = out_right * frac
            if new_r < out_right - 1e-4:
                out_right = new_r
                clamped = True
                intervention = "clamp_lateral"
                reasons.append("clamp_right_wall")
        elif out_right < 0.0 and dl < self.SIDE_CLAMP_START_M:
            frac = max(0.0, min(1.0, (dl - self.SIDE_CLAMP_HARD_M) / max(0.05, self.SIDE_CLAMP_START_M - self.SIDE_CLAMP_HARD_M)))
            new_r = out_right * frac
            if abs(new_r) < abs(out_right) - 1e-4:
                out_right = new_r
                clamped = True
                intervention = "clamp_lateral"
                reasons.append("clamp_left_wall")

        # (b) Physical stopping distance & clearance budget (including lateral in total speed!)
        meas_spd = (
            float(feedback.horizontal_speed_mps)
            if (feedback.available and feedback.horizontal_speed_mps is not None)
            else 0.0
        )
        snap_age_s = max(0.0, min(0.20, now - float(nav.snapshot_at_s)))
        est_travel_since_snap_m = snap_age_s * max(meas_spd, math.hypot(*self._last_approved_vel))
        budgets: list[tuple[float, str]] = []
        if rem_m is not None:
            # Target stopping AT goal center (never +overshoot_cap past center) and subtract 10 Hz snapshot lag
            # so fast 1.3-1.5 m/s approaches brake early enough to settle inside tolerance without coasting out.
            goal_budget = max(0.0, rem_m - est_travel_since_snap_m)
            if self._short_step_started:
                rem_short = max(0.0, self._short_step_budget_m - self._short_step_consumed_m)
                goal_budget = min(goal_budget, rem_short)
            budgets.append((goal_budget, "goal_stop_distance"))
        if math.isfinite(dc) and dc < self.FWD_CLEARANCE_BRAKE_M:
            # 正在沿弯道向开阔侧切离前方墙角（|err|>=28° 且转弯侧净空>=0.65 m、当前低速<=0.55 m/s）时，
            # 允许在 0.70..0.80 m 区间保持缓速弧线脱出（上限 0.45 m/s），打破 nav(0.70) 与 loco(0.80) 的死锁；
            # 直行逼近障碍仍严格保留 0.70 m 安全余量并在 dc<=0.80 m 立即归零硬刹。
            curving_away = False
            if (
                nav.path_waypoints_usable
                and nav.lookahead_err_rad is not None
                and math.isfinite(nav.lookahead_err_rad)
                and abs(nav.lookahead_err_rad) >= math.radians(28.0)
                and dc >= 0.68
                and meas_spd <= 0.55
            ):
                turn_side_clr = dl if nav.lookahead_err_rad > 0.0 else dr
                if math.isfinite(turn_side_clr) and turn_side_clr >= 0.65:
                    curving_away = True
            clr_budget = max(0.0, dc - (0.58 if curving_away else 0.70))
            budgets.append((clr_budget, "front_clearance"))

        tightest_budget: float | None = None
        budget_zeroed = False
        if budgets:
            tightest_budget, budget_reason = min(budgets, key=lambda x: x[0])
            # Conservative physical stopping speed cap using calibrated L & a
            lat_eff = max(self.stop_model.latency_fwd_s, self.stop_model.latency_lat_s)
            dec_eff = min(self.stop_model.decel_fwd_mps2, self.stop_model.decel_lat_mps2)
            v_stop_cap = max_safe_speed_for_distance(
                tightest_budget,
                lat_eff,
                dec_eff,
                self.stop_model.safety_margin_m,
            )
            # Also cap single-tick total displacement (including lateral!) to remaining budget
            v_tick_cap = tightest_budget / max(dt, 0.02)
            v_max_safe = min(v_stop_cap, v_tick_cap)

            # Check actual measured speed: if measured speed already needs entire budget to stop, brake now!
            meas_stop_d = stopping_distance_m(meas_spd, lat_eff, dec_eff, self.stop_model.safety_margin_m)
            if budget_reason == "front_clearance":
                # 前方净空减速采用比例平滑 + 瞬时下压/平滑抬升限幅（1.6 m/s²），
                # 消除 dc=0.83..1.08 m 处因 0 迟滞阶跃导致的 10 Hz 0.00<->0.26 刹车抖动；
                # 当 dc<=0.80 m（预算<=0.10 m）或实测停距超预算>=0.14 m 时仍立即归零硬刹。
                excess_d = meas_stop_d - tightest_budget
                if tightest_budget <= 0.10 or (excess_d >= 0.14 and tightest_budget < 1.2):
                    v_max_safe = 0.0
                elif excess_d > 0.0 and tightest_budget < 1.2:
                    brake_frac = max(0.0, 1.0 - excess_d / 0.14)
                    v_max_safe = min(v_max_safe, v_stop_cap * brake_frac)
                if math.isfinite(dc) and dc < 1.40:
                    if self._clr_cap_mps is None or v_max_safe <= self._clr_cap_mps:
                        self._clr_cap_mps = v_max_safe
                    else:
                        # 净空放开后若当前限速为 0 且安全帽 >= 0.16 m/s，直接跨出 VRChat 0.05 m/s 摇杆死区再平滑抬升。
                        step_up = self._clr_cap_mps + 1.6 * dt
                        if self._clr_cap_mps < 0.05 and v_max_safe >= 0.16:
                            step_up = max(step_up, 0.16)
                        self._clr_cap_mps = min(v_max_safe, step_up)
                    v_max_safe = self._clr_cap_mps
                else:
                    self._clr_cap_mps = None
            else:
                # 终点停距刹车同样采用短窗比例平缓减速（excess_d 0..0.08 m），避免 1 cm 越界时把 axis_v
                # 直接砸零再弹起造成 av_zero_crossings 急刹-前蹭顿挫；余量 <=0.12 m 或超距 >=0.08 m 仍立即归零硬刹。
                excess_g = meas_stop_d - tightest_budget
                if tightest_budget <= 0.12 or (excess_g >= 0.08 and tightest_budget < 1.2):
                    v_max_safe = 0.0
                elif excess_g > 0.0 and tightest_budget < 1.2:
                    brake_frac_g = max(0.0, 1.0 - excess_g / 0.08)
                    v_max_safe = min(v_max_safe, v_stop_cap * brake_frac_g)
                if math.isfinite(dc) and dc < 1.40 and self._clr_cap_mps is not None:
                    self._clr_cap_mps = min(v_max_safe, self._clr_cap_mps + 1.6 * dt)
                    v_max_safe = min(v_max_safe, self._clr_cap_mps)
                else:
                    self._clr_cap_mps = None

            if v_max_safe <= 0.02:
                budget_zeroed = True
            tot_spd = math.hypot(out_fwd, out_right)
            if tot_spd > v_max_safe + 1e-4:
                scale = 0.0 if tot_spd <= 1e-6 else max(0.0, v_max_safe / tot_spd)
                out_fwd *= scale
                out_right *= scale
                clamped = True
                if self._brake_started_at_s is None and budget_reason == "goal_stop_distance":
                    self._brake_started_at_s = now
                intervention = "clamp_clearance" if budget_reason == "front_clearance" else "clamp_brake"
                reasons.append(budget_reason)
        else:
            self._clr_cap_mps = None

        # (c) Upper speed sanity cap (preserve natural ARDY stride bursts up to 1.35x cruise, never boost clamped axes)
        if nav.desired_speed_mps > 0.05:
            # 保底 >=0.85 m/s，防止非 path_chase 段因单拍瞬时 desired_speed_mps 跌落被砸成 av=0.12 顿挫；
            # 真实安全限速仍严格由上方 front_clearance / goal_stop_distance 与下方 map_lag 负责。
            cruise_cap = max(
                0.85,
                nav.desired_speed_mps * 1.35,
                1.80 if ardy.path_chase_active else nav.desired_speed_mps * 1.28,
            )
            if out_fwd > cruise_cap:
                out_fwd = cruise_cap
                clamped = True
                reasons.append("cruise_speed_cap")
        # ARDY 追路可高于期望巡航速度，旧步态也会继续播，必须在实际摇杆输出前再次限幅。
        if nav.map_speed_cap_mps is not None and 0.0 < nav.map_speed_cap_mps < out_fwd:
            out_fwd = nav.map_speed_cap_mps
            clamped = True
            reasons.append("map_lag")
            self.stats.clamp_map_lag_ticks += 1
            if intervention == "adopt_ardy":
                intervention = "clamp_map_lag"
        nav_crab_clipped = False
        if nav.is_unified_nav():
            # 统一导航（goto/explore）巡航只走前向+偏航，绝不向 VRChat MoveHorizontal 透传大幅螃蟹横移；
            # 终点抵近收步（goal_approach_active）仅在前方与目标侧均开阔时保留 <= 0.25 m/s 轻量落点微调，
            # 贴墙/贴障时严格归零，避免 ARDY 末段微偏把角色侧推撞上障碍物。
            if ardy.goal_approach_active:
                clr_c = float(nav.clearance_m[0]) if len(nav.clearance_m) >= 1 else 2.8
                clr_l = float(nav.clearance_m[1]) if len(nav.clearance_m) >= 2 else 2.8
                clr_r = float(nav.clearance_m[2]) if len(nav.clearance_m) >= 3 else 2.8
                side_clr = clr_r if out_right > 0.0 else (clr_l if out_right < 0.0 else min(clr_l, clr_r))
                open_for_lat = (
                    math.isfinite(clr_c) and clr_c >= 1.50
                    and math.isfinite(side_clr) and side_clr >= 1.00
                    and min(clr_l, clr_r) >= 0.75
                )
                lat_limit = 0.25 if open_for_lat else 0.0
            else:
                lat_limit = 0.0
            if abs(out_right) > lat_limit + 1e-4:
                out_right = math.copysign(lat_limit, out_right) if lat_limit > 0.0 else 0.0
                nav_crab_clipped = True
                if intervention == "adopt_ardy":
                    intervention = "clamp_lateral"
                reasons.append("lateral_crab_cap")
        elif abs(out_right) > 1.40:
            out_right = math.copysign(1.40, out_right)
            clamped = True
            reasons.append("lateral_speed_cap")

        # Track short-step displacement consumption
        if self._short_step_started:
            self._short_step_consumed_m += math.hypot(out_fwd, out_right) * dt

        # Track sustained clamping so next ARDY chunk can re-plan waypoints at achievable speed
        # 纯横向防螃蟹裁剪（未触发前向/停距/净空限幅）不拉低前向 approved_vel_scale，也不误触发巡航降速。
        eff_prop_right = out_right if (nav_crab_clipped and not clamped) else prop_right
        prop_tot = math.hypot(prop_fwd, eff_prop_right)
        out_tot = math.hypot(out_fwd, out_right)
        cur_vel_scale = 1.0 if prop_tot <= 0.05 else max(0.0, min(1.0, out_tot / prop_tot))
        cur_yaw_scale = (
            0.0
            if (out_tot <= 1e-4 and prop_tot > 0.05)
            else (cur_vel_scale if intervention in ("clamp_brake", "clamp_clearance") else 1.0)
        )
        self._approved_vel_scale_ema = 0.60 * self._approved_vel_scale_ema + 0.40 * cur_vel_scale
        self._approved_yaw_scale_ema = 0.60 * self._approved_yaw_scale_ema + 0.40 * cur_yaw_scale
        recommended_speed: float | None = None
        if clamped and prop_tot > 0.20 and out_tot < prop_tot * 0.78:
            self._sustained_clamp_s += dt
            self._clamped_speed_ema = (
                out_tot
                if self._clamped_speed_ema <= 0.0
                else (0.75 * self._clamped_speed_ema + 0.25 * out_tot)
            )
            if self._sustained_clamp_s >= self.SUSTAINED_CLAMP_S:
                recommended_speed = round(max(0.35, self._clamped_speed_ema), 3)
        else:
            self._sustained_clamp_s = max(0.0, self._sustained_clamp_s - 2.0 * dt)
            if self._sustained_clamp_s <= 1e-4:
                self._clamped_speed_ema = 0.0

        # Goal approach cutoff: drop cleanly to zero once ARDY settles below cutoff
        if ardy.goal_approach_active and out_tot < 0.20:
            out_fwd = 0.0
            out_right = 0.0

        # 5) Walking yaw control (path_chase_active NO LONGER blindly masks all yaw correction,
        #    while gait-period persistence separates brief curious head glances from sustained drift!)
        walk_turn_deg = 0.0
        walk_turn_dps: float | None = None
        if nav.lookahead_err_rad is not None and math.isfinite(nav.lookahead_err_rad):
            err_deg = math.degrees(nav.lookahead_err_rad)
            des_rate_rps = float(nav.avoid_turn_rate_rps) if abs(nav.avoid_turn_rate_rps) > 1e-4 else float(nav.requested_turn_rate_rps)
            avoid_steering = abs(nav.avoid_bias_ema) >= 0.30
            if ardy.path_chase_active and not avoid_steering:
                # Under path_chase, ARDY already steers the pelvis via 1:1 yaw_handoff;
                # ignore brief curious head glances and paused v=0 frames, correcting only
                # sustained (>0.35 s) >15 deg drift or large >26 deg errors while actually walking.
                if abs(err_deg) > self.WALK_YAW_CHASE_DEADBAND_DEG and out_tot >= 0.20:
                    s_err = 1.0 if err_deg > 0.0 else -1.0
                    if s_err == self._walk_yaw_drift_sign:
                        self._walk_yaw_drift_s += dt
                    else:
                        self._walk_yaw_drift_sign = s_err
                        self._walk_yaw_drift_s = dt
                else:
                    self._walk_yaw_drift_s = 0.0
                    self._walk_yaw_drift_sign = 0.0
                yaw_correction_needed = bool(
                    out_tot >= 0.20
                    and (
                        abs(err_deg) >= self.WALK_YAW_CHASE_IMMEDIATE_DEG
                        or self._walk_yaw_drift_s >= self.WALK_YAW_CHASE_HOLD_S
                    )
                )
            else:
                self._walk_yaw_drift_s = 0.0
                self._walk_yaw_drift_sign = 0.0
                yaw_correction_needed = bool(
                    (abs(err_deg) > self.WALK_YAW_DEADBAND_DEG or avoid_steering)
                    and (out_tot >= 0.15 or abs(err_deg) > 18.0 or avoid_steering)
                )
            if yaw_correction_needed:
                req_sign_w = 1.0 if (des_rate_rps if abs(des_rate_rps) > 1e-4 else err_deg) > 0.0 else -1.0
                # Deduplicate against ARDY's natural upcoming yaw and in-flight scheduler yaw
                # without overwriting/shrinking an already in-flight scheduler turn target.
                model_yaw_deg = max(0.0, math.degrees(ardy.yaw_delta_rad) * req_sign_w) if ardy.path_chase_active else 0.0
                # 当 path_chase 正在以 >=20°/s（>=2.0°/0.10 s）主动朝目标方向平顺过弯时，
                # 严禁 50 Hz 控制器叠加 ±4.0° 抢转造成双倍过冲与左右 S 形画龙。
                if ardy.path_chase_active and not avoid_steering and model_yaw_deg >= 2.0:
                    desired_from_now_deg = 0.0
                else:
                    sched_yaw_deg = max(0.0, sched.pending_deg * req_sign_w)
                    desired_step_deg = min(
                        abs(err_deg) if abs(err_deg) > 1e-3 else 6.0,
                        min(self.WALK_YAW_MAX_ASSIST_DPS, max(15.0, abs(math.degrees(des_rate_rps)))) * 0.10,
                    )
                    desired_from_now_deg = max(0.0, desired_step_deg - model_yaw_deg)
                    if (desired_from_now_deg - sched_yaw_deg) >= 1.0:
                        walk_turn_deg = req_sign_w * desired_from_now_deg
                        walk_turn_dps = round(min(self.WALK_YAW_MAX_ASSIST_DPS, max(18.0, desired_from_now_deg / 0.10)), 1)
        else:
            self._walk_yaw_drift_s = 0.0
            self._walk_yaw_drift_sign = 0.0

        # Convert approved world speeds into VRChat stick axes
        ax_v = vrc_speed_mps_to_axis(out_fwd, self.vrc_fwd_max_mps)
        ax_h = vrc_speed_mps_to_axis(out_right, self.vrc_right_max_mps)
        ttl_s = NAV_AXIS_TTL_S if (ax_v != 0.0 or ax_h != 0.0) else 0.0

        # Update stats
        if intervention == "adopt_ardy":
            self.stats.adopt_ardy_ticks += 1
        elif intervention == "clamp_lateral":
            self.stats.clamp_lateral_ticks += 1
        elif intervention == "clamp_clearance":
            self.stats.clamp_clearance_ticks += 1
        elif intervention == "clamp_brake":
            self.stats.clamp_brake_ticks += 1

        phase = (
            "short_step"
            if self._short_step_started
            else ("approach" if (rem_m is not None and rem_m <= 1.2) else "cruise")
        )
        return self._finish(
            LocomotionDecision(
                now_s=now,
                goal_id=nav.goal_id,
                phase=phase,
                approved_v_fwd_mps=out_fwd,
                approved_v_right_mps=out_right,
                axis_vertical=ax_v,
                axis_horizontal=ax_h,
                axis_ttl_s=ttl_s,
                turn_correction_deg=walk_turn_deg,
                turn_speed_dps=walk_turn_dps,
                halt_turn=False,
                hard_stop=False,
                intervention=intervention,
                reasons=tuple(reasons),
                recommended_cruise_speed_mps=recommended_speed,
                remaining_budget_m=tightest_budget,
                approved_vel_scale=round(cur_vel_scale, 3),
                approved_yaw_scale=round(cur_yaw_scale, 3),
            ),
            dt_s=dt,
            blocked_at_zero=bool(budget_zeroed and ax_v == 0.0 and ax_h == 0.0),
        )
