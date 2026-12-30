# -*- coding: utf-8 -*-
"""Deterministic replay and acceptance tests for P0/P1/P2 NavMesh + ARDY locomotion refactor."""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig
from neko_anyadance_body.backend.ardy_bridge import (
    ArdyMotionBridge,
    ArdyRuntimeSettings,
    MotionContext,
    WALK_STYLE_PROMPTS,
    build_chase_waypoints_local,
    compose_walk_stage_prompt,
    project_path_target_for_branch,
)
from neko_anyadance_body.backend.locomotion import (
    ArdyMotionSample,
    ArrivalConfirmationTracker,
    LocomotionController,
    MotionFeedbackSample,
    NavLocomotionSnapshot,
    SchedulerHeadingSample,
    StopModelCalibrator,
    StopModelParams,
    TurnProgressMonitor,
    max_safe_speed_for_distance,
    stopping_distance_m,
    vrc_axis_to_speed_mps,
    vrc_speed_mps_to_axis,
    wrap_rad,
)
from neko_anyadance_body.backend.nav_follow import FollowConfig, PathFollower
from neko_anyadance_body.backend.nav_grid import FREE, OCC, NavGrid, GridMeta
from neko_anyadance_body.backend.nav_mapping import KeyframeGridMapper, MapperConfig, NavSession
from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator
from neko_anyadance_body.backend.service import BackendService, _DecelTail

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "nav_locomotion_replay_1227.json"


def _load_replay_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _make_open_nav_grid(size_m: float = 6.0, res_m: float = 0.10) -> NavGrid:
    n = int(round(size_m / res_m))
    grid = np.full((n, n), FREE, dtype=np.uint8)
    meta = GridMeta(
        resolution_m=res_m,
        origin_xy_m=(-size_m / 2.0, -size_m / 2.0),
        world_scale=1.0,
    )
    ng = NavGrid(grid=grid, meta=meta)
    ng.build(radius_m=0.25)
    return ng


# ==============================================================================
# P0.1: Real OnlineNavigator signature check & fail-closed safety snapshot
# ==============================================================================


def test_p0_near_obstacle_stop_binds_real_online_navigator_signature_and_fails_closed():
    """直接验证真实 OnlineNavigator.status 签名，绝不替换整个检查函数；异常或过期时必须 fail-closed 并记录故障。"""
    fixture = _load_replay_fixture()
    fwd_samples = fixture["forward_avoid_stop"]["samples"]
    s_359 = min(fwd_samples, key=lambda r: abs(r["t"] - 3.59))
    s_559 = min(fwd_samples, key=lambda r: abs(r["t"] - 5.59))

    class _StrictSignatureNav:
        running = True

        def __init__(self, data: dict[str, Any]) -> None:
            self.data = data

        def status(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            # 绑定真实 OnlineNavigator.status 签名：任何多余参数（如旧 Bug 的 include_grid=False）立刻抛出 TypeError
            inspect.signature(OnlineNavigator.status).bind(self, *args, **kwargs)
            return self.data

    svc = BackendService.__new__(BackendService)
    svc._navmesh_safety_fault = None

    # 3.59 s: near_obstacle.stop=True 且 clearance=[0.6, 0.72, 0.57] -> 必须返回 True
    svc.navmesh = _StrictSignatureNav(s_359)  # type: ignore[assignment]
    assert svc._navmesh_near_obstacle_stop() is True
    assert svc._navmesh_safety_fault is None

    # 5.59 s: near_obstacle.stop=False 且 clearance=[1.29, 2.8, 0.49] -> 前方净空 >= 0.65 -> 返回 False
    svc.navmesh = _StrictSignatureNav(s_559)  # type: ignore[assignment]
    assert svc._navmesh_near_obstacle_stop() is False
    assert svc._navmesh_safety_fault is None

    # 读取失败（抛异常）-> fail-closed 返回 True 且保留故障原因
    class _FailingNav:
        running = True

        def motion_safety_snapshot(self) -> dict[str, Any]:
            raise RuntimeError("sensor_lock_timeout")

    svc.navmesh = _FailingNav()  # type: ignore[assignment]
    assert svc._navmesh_near_obstacle_stop() is True
    assert svc._navmesh_safety_fault == "motion_safety_snapshot_error:RuntimeError"

    # 快照过期 -> fail-closed 返回 True 且保留过期原因
    class _ExpiredNav:
        running = True

        def motion_safety_snapshot(self) -> dict[str, Any]:
            return {
                "running": True,
                "clock_s": 100.5,
                "valid_until_s": 100.1,
                "near_obstacle": False,
                "steep_drop": False,
                "falling": False,
                "pose_stale": False,
                "stereo_stale": False,
                "translation_allowed": True,
            }

    svc.navmesh = _ExpiredNav()  # type: ignore[assignment]
    assert svc._navmesh_near_obstacle_stop() is True
    assert svc._navmesh_safety_fault == "motion_safety_snapshot_expired"


def test_p0_online_navigator_lightweight_motion_safety_snapshot():
    """真实 OnlineNavigator.motion_safety_snapshot 无需走完整 status()，正确反映近障/陡降/过期。"""
    now = [100.0]
    nav = OnlineNavigator(
        motion_history=lambda: (),
        send_move=lambda f, ms: None,
        send_turn=lambda d: None,
        stop_motion=lambda: None,
        drive_block_reason=lambda: None,
        clock=lambda: now[0],
    )
    nav._has_alive_threads = lambda: True  # type: ignore[method-assign]
    nav._drive_block = None
    nav._pose = np.eye(4)
    nav._pose_at = 100.0
    nav._stereo_at = 100.0
    nav._clearance = (2.5, 2.0, 2.0)
    nav._floor_safe = (True, 20, 0, False)
    nav._near = False

    snap = nav.motion_safety_snapshot()
    assert snap["translation_allowed"] is True
    assert snap["stop_reason"] is None

    # 近障
    nav._near = True
    snap_near = nav.motion_safety_snapshot()
    assert snap_near["translation_allowed"] is False
    assert snap_near["stop_reason"] == "near_obstacle"
    nav._near = False

    # 陡降
    nav._floor_safe = (False, 0, 12, True)
    snap_drop = nav.motion_safety_snapshot()
    assert snap_drop["translation_allowed"] is False
    assert snap_drop["stop_reason"] == "steep_drop"
    nav._floor_safe = (True, 20, 0, False)

    # 双目过期
    now[0] = 102.0
    snap_stale = nav.motion_safety_snapshot()
    assert snap_stale["translation_allowed"] is False
    assert snap_stale["pose_stale"] is True
    assert snap_stale["stereo_stale"] is True


# ==============================================================================
# P0.2: Two-stage arrival (entering tol -> confirmed settled) + quiet OSC + unconfirmed timeout
# ==============================================================================


def test_p0_two_stage_arrival_requires_zero_axes_low_speed_hold_grounded_and_handles_quiet_osc():
    """验证两阶段到达：
    1) 进入 0.30 m 容差时不立即清目标，需双轴=0 + 有效速度<0.08 m/s 持续200 ms + 仍在容差 + 已触地才发一次 arrived；
    2) 变化驱动 OSC 静默时，仅允许由停车后显式零速 + 连续稳定位姿交叉确认；
    3) 缺失数据不冒充零速，超时保持停止并报 unconfirmed；离开容差触发重新验证短路径。"""
    # (A) 正常显式速度回落确认
    tracker = ArrivalConfirmationTracker(unconfirmed_timeout_s=2.0)
    t = 10.0
    # 仍在减速（速度 0.25 m/s）-> arriving
    r1 = tracker.update(
        now_s=t, goal_id=1, in_goal_tol=True, axes_zero=True,
        feedback=MotionFeedbackSample(available=True, horizontal_speed_mps=0.25, grounded=True),
        pose_xy_m=(1.0, 0.0), pose_at_s=t, pose_stale=False, grounded=True, falling=False, airborne=False,
    )
    assert r1.status == "arriving"

    # 降到 <0.08 m/s 后持续 150 ms -> 尚未满 200 ms
    for dt in (0.05, 0.10, 0.15, 0.20):
        t_cur = 10.10 + dt
        res = tracker.update(
            now_s=t_cur, goal_id=1, in_goal_tol=True, axes_zero=True,
            feedback=MotionFeedbackSample(available=True, horizontal_speed_mps=0.02, grounded=True),
            pose_xy_m=(1.01, 0.0), pose_at_s=t_cur, pose_stale=False, grounded=True, falling=False, airborne=False,
        )
        if dt < 0.20 - 1e-6:
            assert res.status == "arriving"
    # 满 200 ms（从 t=10.15 开始低速 -> 10.35）
    res_ok = tracker.update(
        now_s=10.36, goal_id=1, in_goal_tol=True, axes_zero=True,
        feedback=MotionFeedbackSample(available=True, horizontal_speed_mps=0.01, grounded=True),
        pose_xy_m=(1.01, 0.0), pose_at_s=10.36, pose_stale=False, grounded=True, falling=False, airborne=False,
    )
    assert res_ok.status == "arrived"
    assert res_ok.first_tol_to_settled_m is not None and res_ok.first_tol_to_settled_m <= 0.02

    # (B) 变化驱动 OSC 静默：停车后有显式零速 + 连续稳定位姿 -> 交叉确认通过
    tracker_q = ArrivalConfirmationTracker(unconfirmed_timeout_s=2.0)
    for k in range(12):
        tk = 20.0 + k * 0.05
        res_q = tracker_q.update(
            now_s=tk, goal_id=2, in_goal_tol=True, axes_zero=True,
            feedback=MotionFeedbackSample(
                available=False,
                reason="velocity_feedback_quiet",
                horizontal_feedback_confirmed=True,
                grounded=True,
                last_explicit_zero_vel_at_s=20.0,
            ),
            pose_xy_m=(2.0, 0.0), pose_at_s=tk, pose_stale=False, grounded=True, falling=False, airborne=False,
        )
        if res_q.status == "arrived":
            break
    assert res_q.status == "arrived"

    # (C) 缺失数据（从未证明支持水平反馈 / 未触地）绝不当零速 -> 超时报 unconfirmed
    tracker_miss = ArrivalConfirmationTracker(unconfirmed_timeout_s=0.6)
    res_m = None
    for k in range(16):
        tk = 30.0 + k * 0.05
        res_m = tracker_miss.update(
            now_s=tk, goal_id=3, in_goal_tol=True, axes_zero=True,
            feedback=MotionFeedbackSample(available=False, reason="velocity_parameters_absent", horizontal_feedback_confirmed=False),
            pose_xy_m=(3.0, 0.0), pose_at_s=tk, pose_stale=False, grounded=True, falling=False, airborne=False,
        )
    assert res_m is not None and res_m.status == "unconfirmed"
    assert res_m.reason == "velocity_parameters_absent"

    # (D) 离地 / 未触地不能确认到达
    tracker_air = ArrivalConfirmationTracker(unconfirmed_timeout_s=0.6)
    res_air = None
    for k in range(16):
        tk = 40.0 + k * 0.05
        res_air = tracker_air.update(
            now_s=tk, goal_id=4, in_goal_tol=True, axes_zero=True,
            feedback=MotionFeedbackSample(available=True, horizontal_speed_mps=0.0, grounded=False),
            pose_xy_m=(4.0, 0.0), pose_at_s=tk, pose_stale=False, grounded=False, falling=False, airborne=True,
        )
    assert res_air is not None and res_air.status == "unconfirmed"
    assert res_air.reason == "not_grounded"

    # (E) 离开容差时通知重新验证短路径
    tracker_lv = ArrivalConfirmationTracker()
    tracker_lv.update(
        now_s=50.0, goal_id=5, in_goal_tol=True, axes_zero=True,
        feedback=MotionFeedbackSample(available=True, horizontal_speed_mps=0.3, grounded=True),
        pose_xy_m=(0.0, 0.0), pose_at_s=50.0, pose_stale=False, grounded=True, falling=False, airborne=False,
    )
    res_lv = tracker_lv.update(
        now_s=50.1, goal_id=5, in_goal_tol=False, axes_zero=True,
        feedback=MotionFeedbackSample(available=True, horizontal_speed_mps=0.2, grounded=True),
        pose_xy_m=(0.45, 0.0), pose_at_s=50.1, pose_stale=False, grounded=True, falling=False, airborne=False,
    )
    assert res_lv.status == "left_tolerance"


# ==============================================================================
# P0.3: Stopping distances 0.299/0.301/0.325/0.379 m, avoid_bias > 0.45, bounded decel tail
# ==============================================================================


@pytest.mark.parametrize("dist_m", [0.299, 0.301, 0.325, 0.379])
@pytest.mark.parametrize("avoid_bias", [0.10, 0.58])
def test_p0_stopping_distances_and_avoid_bias_matrix(dist_m: float, avoid_bias: float):
    """回放 0.299、0.301、0.325、0.379 m 与避障偏置跨 0.45 的所有组合：
    - 0.299 m 直接进入容差收稳，双轴归零；
    - 0.301 / 0.325 / 0.379 m 且 bias >= 0.45 时不退回无终点巡航：
      有验证短路径时允许有界短步进容差且沿末段越过终点 <= 0.10 m；无验证短路径则保持停止并明示原因。"""
    ctrl = LocomotionController(mode="unified")
    goal_tol = 0.30
    x = 0.0
    v = 0.0
    dt = 0.02
    now = 100.0
    in_tol_now = dist_m <= goal_tol
    wp_usable = abs(avoid_bias) < 0.45

    # 先验证无短路径验证时（bias >= 0.45 且不在容差内）必须保持停止并明示原因
    if (not in_tol_now) and (not wp_usable):
        snap_unverified = NavLocomotionSnapshot(
            snapshot_at_s=now, valid_until_s=now + 0.40, running=True,
            goal_id=10, goal_kind="goto", path_id=1, mode="goto", state="following",
            goal_xy_m=(dist_m, 0.0), remaining_path_m=dist_m, direct_goal_dist_m=dist_m,
            desired_forward_axis=0.36, desired_speed_mps=1.15, lookahead_err_rad=0.0,
            avoid_bias_ema=avoid_bias, clearance_m=(1.5, 1.5, 1.5), translation_allowed=True,
            pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=now, pose_stale=False, stereo_stale=False,
            grounded=True, in_goal_tol=False, path_waypoints_usable=False,
            path_waypoints_block_reason="avoid_bias_high",
            short_step_allowed=False, short_step_block_reason="short_path_obstacle",
        )
        dec_stop = ctrl.step(
            snap_unverified,
            ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.95, chunk_goal_id=10),
            MotionFeedbackSample(available=True, horizontal_speed_mps=0.0, grounded=True),
            SchedulerHeadingSample(available=True),
            now_s=now,
        )
        assert dec_stop.axis_vertical == 0.0 and dec_stop.axis_horizontal == 0.0
        assert "short_path_obstacle" in dec_stop.reasons

    # 闭环仿真（有已验证短路径 / 正常路径）：推进至到达确认，再继续观测 1.0 s 确认停稳后零推杆与 <=0.05 m 积分
    ctrl2 = LocomotionController(mode="unified")
    arrived_at: float | None = None
    post_arrived_vel_integral = 0.0
    post_arrived_nonzero_axes = False
    for step_i in range(250):
        t = 200.0 + step_i * dt
        rem = dist_m - x
        in_tol = abs(rem) <= goal_tol
        snap = NavLocomotionSnapshot(
            snapshot_at_s=t, valid_until_s=t + 0.40, running=True,
            goal_id=20, goal_kind="goto", path_id=1, mode="goto",
            state="arriving" if in_tol else "following",
            goal_xy_m=(dist_m, 0.0), remaining_path_m=max(0.0, rem), direct_goal_dist_m=abs(rem),
            desired_forward_axis=0.0 if in_tol else 0.36, desired_speed_mps=0.0 if in_tol else 1.15,
            lookahead_err_rad=0.0, avoid_bias_ema=avoid_bias, clearance_m=(1.6, 1.6, 1.6),
            translation_allowed=not in_tol,
            pose_xy_m=(x, 0.0), pose_theta_rad=0.0, pose_at_s=t, pose_stale=False, stereo_stale=False,
            grounded=True, in_goal_tol=in_tol, path_waypoints_usable=wp_usable,
            path_waypoints_block_reason=None if wp_usable else "avoid_bias_high",
            short_step_allowed=True if (not wp_usable and not in_tol) else False,
        )
        ardy_s = ArdyMotionSample(
            active=True, regime="walking" if not in_tol else "idle",
            v_fwd_mps=0.90 if not in_tol else 0.0, chunk_goal_id=20, goal_approach_active=True,
        )
        fb = MotionFeedbackSample(available=True, horizontal_speed_mps=v, grounded=True)
        dec = ctrl2.step(snap, ardy_s, fb, SchedulerHeadingSample(available=True), now_s=t)
        if arrived_at is not None:
            if dec.axis_vertical != 0.0 or dec.axis_horizontal != 0.0:
                post_arrived_nonzero_axes = True
            post_arrived_vel_integral += v * dt
            if t - arrived_at >= 1.0:
                break
        elif dec.arrival_confirmed:
            arrived_at = t
        # 简单一阶物理响应（减速度 2.8 m/s²）
        cmd_v = vrc_axis_to_speed_mps(dec.axis_vertical, ctrl2.vrc_fwd_max_mps)
        if cmd_v > v:
            v = min(cmd_v, v + 3.5 * dt)
        else:
            v = max(cmd_v, v - 2.8 * dt)
        x += v * dt

    assert arrived_at is not None, f"Failed to confirm arrival for dist={dist_m}, bias={avoid_bias}"
    final_err = abs(dist_m - x)
    overshoot = max(0.0, x - dist_m)
    assert final_err <= 0.30 + 1e-6
    assert overshoot <= 0.10 + 1e-6
    assert post_arrived_nonzero_axes is False
    assert post_arrived_vel_integral <= 0.05 + 1e-6


def test_p0_stop_model_calibrator_separates_forward_and_lateral():
    cal = StopModelCalibrator()
    # Forward trace: stop at t=1.0, response onset at 1.14 (L=0.14), stops at 1.54 (a≈2.4)
    fwd_trace = [(0.98, 1.0), (1.05, 1.0), (1.14, 0.88), (1.34, 0.45), (1.54, 0.05)]
    lat_trace = [(0.98, 0.8), (1.04, 0.8), (1.10, 0.70), (1.26, 0.35), (1.36, 0.04)]
    cal.calibrate_from_trace(axis="forward", stop_cmd_at_s=1.0, samples=fwd_trace)
    cal.calibrate_from_trace(axis="lateral", stop_cmd_at_s=1.0, samples=lat_trace)
    assert 0.10 <= cal.params.latency_fwd_s <= 0.18
    assert 0.07 <= cal.params.latency_lat_s <= 0.14
    assert cal.params.decel_lat_mps2 != cal.params.decel_fwd_mps2
    d_stop = stopping_distance_m(1.2, cal.params.latency_fwd_s, cal.params.decel_fwd_mps2, cal.params.safety_margin_m)
    v_inv = max_safe_speed_for_distance(d_stop, cal.params.latency_fwd_s, cal.params.decel_fwd_mps2, cal.params.safety_margin_m)
    assert abs(v_inv - 1.2) < 1e-4


def test_p0_legacy_decel_tail_bounded_by_stop_budget_and_near_obstacle(tmp_path):
    """回归 2.4 m 避障后到达仍推杆 0.74 s 问题：旧减速尾段同样受剩余停距与近障实时约束。"""
    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)
    svc.set_navmesh_locomotion_mode("legacy")

    class _OscStub:
        def __init__(self) -> None:
            self.axes: list[tuple[float, float]] = []

        def set_axes(self, axes: dict[str, float], ttl: float) -> tuple[bool, None]:
            self.axes.append((axes["move_vertical"], axes["move_horizontal"]))
            return True, None

        def stop_axes(self, keys: Any = None) -> tuple[bool, None]:
            self.axes.append((0.0, 0.0))
            return True, None

        def stop_all_axes(self) -> tuple[bool, None]:
            self.axes.append((0.0, 0.0))
            return True, None

    class _ArdyStub:
        def is_active(self) -> bool:
            return True

        def is_braking_or_walking(self) -> bool:
            return True

        def sample_root_velocity(self, *, lead_s: float = 0.06):
            return (0.85, 0.30, "walking", True)

    svc.osc = _OscStub()  # type: ignore[assignment]
    svc.ardy = _ArdyStub()  # type: ignore[assignment]
    svc._navmesh_near_obstacle_stop = lambda: False  # type: ignore[method-assign]
    svc._locomotion_decel_tail = _DecelTail(
        started_at=10.0,
        sign_fwd=1.0,
        sign_right=1.0,
        max_fwd_mps=1.1,
        max_right_mps=0.5,
        navigation=True,
        remaining_budget_m=0.08,
        last_step_t=10.0,
    )
    svc._vel_drive_last_axes = (0.28, 0.15)
    total_disp = 0.0
    for i in range(1, 30):
        svc._step_ardy_vel_drive(now=10.0 + i * 0.02)
        total_disp += math.hypot(*svc._vel_drive_last_ardy_vel) * 0.02
    assert total_disp <= 0.10
    assert svc._locomotion_decel_tail is None
    assert svc._vel_drive_last_axes == (0.0, 0.0)


# ==============================================================================
# P1: Emergency stop, minimal lateral clamp, mode switch/rollback, shadow mode
# ==============================================================================


@pytest.mark.parametrize(
    "fault_kw",
    [
        {"near_obstacle": True, "stop_reason": "near_obstacle"},
        {"steep_drop": True, "stop_reason": "steep_drop"},
        {"pose_stale": True, "stop_reason": "pose_stale"},
        {"stereo_stale": True, "stop_reason": "stereo_stale"},
        {"drive_block": "autonomy_not_armed", "stop_reason": "drive_block:autonomy_not_armed"},
        {"goal_id": 0, "mode": "idle"},
    ],
)
def test_p1_emergency_stop_vetoes_next_tick_immediately(fault_kw: dict[str, Any]):
    ctrl = LocomotionController(mode="unified")
    ardy = ArdyMotionSample(active=True, regime="walking", v_fwd_mps=1.2, v_right_mps=0.2, chunk_goal_id=5)
    fb = MotionFeedbackSample(available=True, horizontal_speed_mps=1.0, grounded=True)
    sched = SchedulerHeadingSample(available=True)

    ok_snap = NavLocomotionSnapshot(
        snapshot_at_s=10.0, valid_until_s=10.4, running=True, goal_id=5, goal_kind="goto",
        mode="goto", state="following", remaining_path_m=3.0, direct_goal_dist_m=3.0,
        desired_forward_axis=0.36, desired_speed_mps=1.2, lookahead_err_rad=0.0,
        clearance_m=(2.8, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=10.0, pose_stale=False, stereo_stale=False,
        grounded=True, path_waypoints_usable=True,
    )
    dec_go = ctrl.step(ok_snap, ardy, fb, sched, now_s=10.0)
    assert dec_go.axis_vertical > 0.2

    # Inject fault on very next tick
    bad_fields = dict(ok_snap.__dict__)
    bad_fields.update(snapshot_at_s=10.02, valid_until_s=10.42, **fault_kw)
    bad_snap = NavLocomotionSnapshot(**bad_fields)
    dec_stop = ctrl.step(bad_snap, ardy, fb, sched, now_s=10.02)
    assert dec_stop.axis_vertical == 0.0
    assert dec_stop.axis_horizontal == 0.0

    # Stale chunk from old goal_id must NOT drive axes
    stale_chunk_dec = ctrl.step(
        ok_snap,
        ArdyMotionSample(active=True, regime="walking", v_fwd_mps=1.2, chunk_goal_id=4),
        fb, sched, now_s=10.04,
    )
    assert stale_chunk_dec.axis_vertical == 0.0 and stale_chunk_dec.axis_horizontal == 0.0
    assert "stale_chunk_goal_id" in stale_chunk_dec.reasons


def test_p1_minimal_lateral_wall_clamp_preserves_forward_cadence_and_walking_yaw_correction():
    """右侧贴墙时仅压缩向右分量、保留前进节奏，且不把削减量转移到前向；path_chase 下仍能补足持续偏航误差。"""
    ctrl = LocomotionController(mode="unified")
    snap = NavLocomotionSnapshot(
        snapshot_at_s=1.0, valid_until_s=1.4, running=True, goal_id=1, goal_kind="goto",
        mode="goto", state="following", remaining_path_m=3.5, direct_goal_dist_m=3.5,
        desired_forward_axis=0.36, desired_speed_mps=1.2,
        lookahead_err_rad=math.radians(16.0), requested_turn_rate_rps=math.radians(25.0),
        clearance_m=(2.8, 2.5, 0.35),  # 右侧贴墙 0.35 m
        translation_allowed=True, pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0,
        pose_at_s=1.0, pose_stale=False, stereo_stale=False, grounded=True,
        path_waypoints_usable=True,
    )
    ardy = ArdyMotionSample(
        active=True, regime="walking", v_fwd_mps=1.10, v_right_mps=0.45,
        yaw_delta_rad=math.radians(0.5), path_chase_active=True, chunk_goal_id=1,
    )
    dec = ctrl.step(
        snap, ardy,
        MotionFeedbackSample(available=True, horizontal_speed_mps=1.0, grounded=True),
        SchedulerHeadingSample(available=True, yaw_deg=0.0, target_yaw_deg=0.0, turning=False),
        now_s=1.0,
    )
    # 右向分量被压至 0，前向自然步速原样保留（既不误砍也不补偿加码）
    assert dec.approved_v_right_mps == pytest.approx(0.0, abs=1e-4)
    assert dec.approved_v_fwd_mps == pytest.approx(1.10, abs=1e-4)
    assert dec.intervention == "clamp_lateral"
    # 首拍短暂侧看（16°）不立即与 ARDY 抢朝向；持续 >= 0.35 s 走偏后补足偏航残差（不再被 path_chase_active 整段屏蔽）
    assert dec.turn_correction_deg == 0.0
    dec_sus = dec
    for k in range(1, 22):
        tk = 1.0 + k * 0.02
        snap_k = NavLocomotionSnapshot(**{**snap.__dict__, "snapshot_at_s": tk, "valid_until_s": tk + 0.4, "pose_at_s": tk})
        dec_sus = ctrl.step(
            snap_k, ardy,
            MotionFeedbackSample(available=True, horizontal_speed_mps=1.0, grounded=True),
            SchedulerHeadingSample(available=True, yaw_deg=0.0, target_yaw_deg=0.0, turning=False),
            now_s=tk,
        )
    assert dec_sus.turn_correction_deg > 0.5


def test_p1_mode_switch_guard_shadow_recording_and_rollback_preserves_map(tmp_path):
    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)
    # 静止无目标时可自由切换 legacy / shadow / unified
    assert svc.set_navmesh_locomotion_mode("shadow")["ok"] is True
    assert svc.navmesh_locomotion_status()["mode"] == "shadow"

    # 有活跃目标时禁止切模式
    svc.navmesh.session.mode = "goto"
    res_deny = svc.set_navmesh_locomotion_mode("unified")
    assert res_deny["ok"] is False
    assert res_deny["mode"] == "shadow"

    # 影子模式只记录对比，不夺取输出权
    nav_snap = NavLocomotionSnapshot(
        snapshot_at_s=50.0, valid_until_s=50.4, running=True, goal_id=9, goal_kind="goto",
        mode="goto", state="following", remaining_path_m=2.0, direct_goal_dist_m=2.0,
        desired_forward_axis=0.36, desired_speed_mps=1.1, lookahead_err_rad=0.0,
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=50.0, pose_stale=False, stereo_stale=False, grounded=True,
        path_waypoints_usable=True,
    )
    assert svc._on_navmesh_control_snapshot(nav_snap) is False
    assert len(svc._locomotion_controller.shadow_records()) == 1

    # 回退清轴、取消目标并切回 legacy，且不重置地图（保留既有 ng 对象）
    ng_sentinel = _make_open_nav_grid()
    svc.navmesh.session.ng = ng_sentinel
    rb = svc.rollback_navmesh_locomotion()
    assert rb["ok"] is True
    assert rb["mode"] == "legacy"
    assert svc.navmesh.session.mode == "idle"
    assert svc.navmesh.session.ng is ng_sentinel


# ==============================================================================
# P1: Turn-stall telemetry replay (front/walk.log from 2.672s) & turn edge cases
# ==============================================================================


def test_p1_front_turn_stall_replay_detects_at_3594_and_handles_three_outcomes():
    """用 front/walk.log 从 2.672 s 起回放（保留中间 turning/following 标签切换）：
    1) 3.594 s 时已识别进展不足；
    2) 分别验证：a) 已生成段换脚后自然起转不干预；b) 纠偏生效后平滑交回；c) 持续无响应在 1.45 s 只报一次 turn_no_progress。"""
    fixture = _load_replay_fixture()
    front = fixture["front_turn_stall"]
    goal = tuple(front["goal_xy_m"])
    samples = [s for s in front["samples"] if 2.67 <= s["t"] <= 4.30]
    assert len(samples) >= 12

    def _run_branch(branch: str) -> list[Any]:
        mon = TurnProgressMonitor()
        results = []
        extra_yaw = 0.0
        prev_t = samples[0]["t"]
        for s in samples:
            t = float(s["t"])
            dt = max(0.02, t - prev_t)
            prev_t = t
            pos = s["pose_xy_m"]
            raw_th = float(s["pose_theta_rad"])
            if branch == "natural_foot_pivot" and t >= 3.70:
                extra_yaw = math.radians(min(12.0, (t - 3.70) * 35.0))
            elif branch == "assist_works" and results and any(r.action == "assist" for _, r in results):
                extra_yaw += math.radians(4.5)
            th = wrap_rad(raw_th + extra_yaw)
            err = wrap_rad(math.atan2(goal[1] - pos[1], goal[0] - pos[0]) - th)
            req_rate = float(s["last_step"]["turn_rate"])
            ardy_sample = ArdyMotionSample(
                active=True,
                regime="turning",
                upcoming_yaw_rad=math.radians(8.0) if branch == "natural_foot_pivot" else 0.0,
                has_generated_turn_chunk=(branch == "natural_foot_pivot"),
                chunk_valid=True,
            )
            res = mon.update(
                now_s=t, dt_s=dt, goal_id=1, lookahead_err_rad=err,
                requested_turn_rate_rps=req_rate, pose_theta_rad=th, pose_at_s=t,
                pose_stale=False, map_yaw_rev=0, ardy=ardy_sample,
                sched=SchedulerHeadingSample(available=True, yaw_deg=float(s["scheduler"]["yaw_deg"])),
                hint_turning_in_place=(s["last_step"]["reason"] == "heading_error"),
            )
            results.append((t, res))
        return results

    # (a) 持续无响应：3.594 s 识别进展不足，到总时限 1.45 s（从窗口起点计，不被滑动推迟）只报一次失败
    no_prog = _run_branch("no_response")
    res_3594 = min(no_prog, key=lambda x: abs(x[0] - 3.594))[1]
    assert res_3594.action == "assist"
    first_fail_hits = [t for t, r in no_prog if r.action == "turn_no_progress" and r.diagnostic is not None]
    assert len(first_fail_hits) == 1
    assert first_fail_hits[0] <= 2.672 + 1.45 + 0.15

    # (b) 已生成段自然换脚起转 -> 不注入额外纠偏，直接恢复
    nat = _run_branch("natural_foot_pivot")
    assert not any(r.action == "assist" for _, r in nat)
    assert any(r.action == "wait_generated_chunk" for _, r in nat)
    assert any(r.action == "recovered" for _, r in nat)

    # (c) 纠偏生效 -> 平滑交回（recovered 时 correction_deg == 0），不误报失败
    ast = _run_branch("assist_works")
    assert any(r.action == "assist" and r.correction_deg > 0.0 for _, r in ast)
    rec_hits = [r for _, r in ast if r.action == "recovered"]
    assert len(rec_hits) >= 1 and rec_hits[0].correction_deg == 0.0
    assert not any(r.action == "turn_no_progress" for _, r in ast)


def test_p1_turn_monitor_edge_cases_and_nav_session_replan_preserves_turning():
    """验证转向误判与恢复全边界：
    1) 53°->49°->45°->22° 同向重规划（NavSession.apply 保留 _turning_in_place）退出前不误起步；
    2) 跨 ±180° 正常累加；
    3) 中途反向、map_yaw_rev 重定位跳变、重复 pose_at_s、仅 scheduler yaw 变化、位姿过期、旋转但误差不收敛。"""
    # 1) NavSession.apply 同目标重规划保留 _turning_in_place
    mapper = KeyframeGridMapper(MapperConfig())
    sess = NavSession(mapper)
    sess.mode = "goto"
    old_f = PathFollower([[0.0, 0.0], [2.0, 0.0]])
    assert old_f.step({"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(-53.0), "sigma_m": 0.2})["state"] == "turning"
    sess.follower = old_f
    new_f = PathFollower([[0.0, 0.0], [2.0, 0.0]])
    sess.apply({"ng": None, "info": {"accepted": True}, "gen": sess._gen, "mode": "goto", "anchor": None, "follower": new_f, "contract": None})
    assert sess.follower is new_f
    # 重建后在 49° / 45° 依然维持原地转向，绝不误起步；降到 22° 以内才起步
    for deg in (49.0, 45.0):
        out_m = new_f.step({"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(-deg), "sigma_m": 0.2})
        assert out_m["state"] == "turning" and out_m["forward"] == 0.0
    out_ok = new_f.step({"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(-20.0), "sigma_m": 0.2})
    assert out_ok["state"] == "following" and out_ok["forward"] > 0.0

    # 2) 跨 ±180° 正常累加（+177° -> -176° = +7° CCW）且仅靠 scheduler.yaw_deg 变化不算进展
    mon = TurnProgressMonitor()
    ardy_idle = ArdyMotionSample(active=True, regime="idle")
    r0 = mon.update(
        now_s=1.0, dt_s=0.1, goal_id=1, lookahead_err_rad=math.radians(55.0),
        requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=math.radians(177.0),
        pose_at_s=1.0, pose_stale=False, map_yaw_rev=0, ardy=ardy_idle,
        sched=SchedulerHeadingSample(available=True, yaw_deg=0.0),
    )
    assert r0.in_place_turning is True
    # 重复 pose_at_s + scheduler yaw 大变 -> 绝不算实际转动
    for k in range(1, 10):
        tk = 1.0 + k * 0.1
        rk = mon.update(
            now_s=tk, dt_s=0.1, goal_id=1, lookahead_err_rad=math.radians(55.0),
            requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=math.radians(177.0),
            pose_at_s=1.0, pose_stale=False, map_yaw_rev=0, ardy=ardy_idle,
            sched=SchedulerHeadingSample(available=True, yaw_deg=k * 10.0),
        )
    assert rk.action == "assist"  # 0.9 s 内真实 HMD 位姿未动

    # 真实 HMD 跨 +180° 到 -176°（净左转 +7°）且误差降到 48° -> 立即恢复
    r_wrap = mon.update(
        now_s=2.0, dt_s=0.1, goal_id=1, lookahead_err_rad=math.radians(48.0),
        requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=math.radians(-176.0),
        pose_at_s=2.0, pose_stale=False, map_yaw_rev=0, ardy=ardy_idle,
        sched=SchedulerHeadingSample(available=True, yaw_deg=100.0),
    )
    assert r_wrap.action == "recovered"

    # 3) 中途反向 & map_yaw_rev 跳变丢弃旧窗口
    mon2 = TurnProgressMonitor()
    for k in range(10):
        mon2.update(
            now_s=10.0 + k * 0.1, dt_s=0.1, goal_id=2, lookahead_err_rad=math.radians(55.0),
            requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=0.0,
            pose_at_s=10.0 + k * 0.1, pose_stale=False, map_yaw_rev=0, ardy=ardy_idle,
            sched=SchedulerHeadingSample(available=True),
        )
    assert mon2._stall_anchor_t is not None
    # 反向到 -55° -> 丢弃旧停顿锚点重新计时
    r_rev = mon2.update(
        now_s=11.0, dt_s=0.1, goal_id=2, lookahead_err_rad=math.radians(-55.0),
        requested_turn_rate_rps=math.radians(-65.0), pose_theta_rad=0.0,
        pose_at_s=11.0, pose_stale=False, map_yaw_rev=0, ardy=ardy_idle,
        sched=SchedulerHeadingSample(available=True),
    )
    assert mon2._stall_anchor_t is None and r_rev.action == "wait_ardy"

    # map_yaw_rev 跳变同样重置窗口
    for k in range(10):
        mon2.update(
            now_s=11.1 + k * 0.1, dt_s=0.1, goal_id=2, lookahead_err_rad=math.radians(-55.0),
            requested_turn_rate_rps=math.radians(-65.0), pose_theta_rad=0.0,
            pose_at_s=11.1 + k * 0.1, pose_stale=False, map_yaw_rev=0, ardy=ardy_idle,
            sched=SchedulerHeadingSample(available=True),
        )
    assert mon2._stall_anchor_t is not None
    r_reloc = mon2.update(
        now_s=12.1, dt_s=0.1, goal_id=2, lookahead_err_rad=math.radians(-55.0),
        requested_turn_rate_rps=math.radians(-65.0), pose_theta_rad=math.radians(90.0),
        pose_at_s=12.1, pose_stale=False, map_yaw_rev=1, ardy=ardy_idle,
        sched=SchedulerHeadingSample(available=True),
    )
    assert mon2._stall_anchor_t is None and r_reloc.action == "wait_ardy"

    # 4) 反馈过期绝不把缺测当作未转动而加大纠偏
    r_stale = mon2.update(
        now_s=12.2, dt_s=0.1, goal_id=2, lookahead_err_rad=math.radians(-55.0),
        requested_turn_rate_rps=math.radians(-65.0), pose_theta_rad=None,
        pose_at_s=None, pose_stale=True, map_yaw_rev=1, ardy=ardy_idle,
        sched=SchedulerHeadingSample(available=True),
    )
    assert r_stale.action == "pose_stale_hold" and r_stale.correction_deg == 0.0

    # 5) 实际转动 >= 5° 但误差未缩小 -> err_not_converging，不继续加速纠偏
    mon3 = TurnProgressMonitor()
    mon3.update(
        now_s=20.0, dt_s=0.1, goal_id=3, lookahead_err_rad=math.radians(55.0),
        requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=0.0,
        pose_at_s=20.0, pose_stale=False, map_yaw_rev=0, ardy=ardy_idle,
        sched=SchedulerHeadingSample(available=True),
    )
    r_nc = mon3.update(
        now_s=20.9, dt_s=0.1, goal_id=3, lookahead_err_rad=math.radians(56.0),
        requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=math.radians(10.0),
        pose_at_s=20.9, pose_stale=False, map_yaw_rev=0, ardy=ardy_idle,
        sched=SchedulerHeadingSample(available=True),
    )
    assert r_nc.action == "err_not_converging" and r_nc.correction_deg == 0.0


# ==============================================================================
# P2.7: Walk style continuity across 5 moods x 3 seeds x 5 paths (75 combinations)
# ==============================================================================


def test_p2_walk_style_preserves_distinct_prompts_across_all_5_paths_and_same_goal_replan():
    """复现计划中的 75 组合对照（5 情绪 × 3 种子 × 5 路径）：
    直路、左弯、右弯、1.2 m 到达、0.325 m 短步均保留全部 8 种不同风格提示词，
    同目标重规划/避让不重抽，content/未知情绪保留默认自然表达，显式手势不改手别与方向。"""
    moods = ("curious", "excited", "relaxed", "sociable", "cautious")
    seeds = (3, 11, 19)
    paths = {
        "straight_4m": {
            "goal_id": 1, "path_id": 1,
            "points_local": ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0)),
            "remaining_m": 4.0, "reaches_goal": False, "cruise_speed_mps": 1.30,
        },
        "left_bend": {
            "goal_id": 2, "path_id": 2,
            "points_local": ((0.0, 0.0), (0.8, -0.15), (1.6, -0.65), (2.2, -1.40)),
            "remaining_m": 3.0, "reaches_goal": False, "cruise_speed_mps": 1.30,
        },
        "right_bend": {
            "goal_id": 3, "path_id": 3,
            "points_local": ((0.0, 0.0), (0.8, 0.15), (1.6, 0.65), (2.2, 1.40)),
            "remaining_m": 3.0, "reaches_goal": False, "cruise_speed_mps": 1.30,
        },
        "arrive_1_2m": {
            "goal_id": 4, "path_id": 4,
            "points_local": ((0.0, 0.0), (0.6, 0.0), (1.2, 0.0)),
            "remaining_m": 1.2, "reaches_goal": True, "cruise_speed_mps": 1.30,
        },
        "short_0_325m": {
            "goal_id": 5, "path_id": 5,
            "points_local": ((0.0, 0.0), (0.325, 0.0)),
            "remaining_m": 0.325, "reaches_goal": True, "cruise_speed_mps": 0.80, "short_step": True,
        },
    }

    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    base_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.05 * t] for t in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _CaptureClient:
        def __init__(self) -> None:
            self.prompts: list[str] = []
            self.seq = 0

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True}

        def step(self, payload, timeout_s=None):
            self.prompts.append(str(payload["prompt"]))
            self.seq += 1
            return {"ok": True, "seq": self.seq, "fps": 20.0, "frames": 40, "generation_ms": 80.0, "pose": base_pose}

    emitted_by_path: dict[str, set[str]] = {k: set() for k in paths}
    for path_name, pt in paths.items():
        for mood in moods:
            for seed in seeds:
                cli = _CaptureClient()
                bridge = ArdyMotionBridge(
                    ArdyRuntimeSettings(enabled=True, living_idle=False),
                    BodyProfile(), SafetyConfig(),
                    client=cli,  # type: ignore[arg-type]
                    context_provider=lambda m=mood, p=pt: MotionContext(
                        v_fwd_mps=1.30, nav_mode="walking", mood=m, navigation=True, path_target=p
                    ),
                    clock=lambda: 100.0,
                )
                bridge._living_idle_rng.seed(seed)
                assert bridge.step_once_for_test() is True
                emitted_by_path[path_name].add(cli.prompts[0])

    for path_name, prompt_set in emitted_by_path.items():
        assert len(prompt_set) == 8, f"{path_name} only emitted {len(prompt_set)} distinct prompts: {prompt_set}"

    # 平和 content 与未知情绪保留自然默认表达
    for neutral_mood in ("content", "unknown_mood"):
        cli_n = _CaptureClient()
        bridge_n = ArdyMotionBridge(
            ArdyRuntimeSettings(enabled=True, living_idle=False),
            BodyProfile(), SafetyConfig(),
            client=cli_n,  # type: ignore[arg-type]
            context_provider=lambda m=neutral_mood: MotionContext(
                v_fwd_mps=1.30, nav_mode="walking", mood=m, navigation=True, path_target=paths["straight_4m"]
            ),
            clock=lambda: 100.0,
        )
        assert bridge_n.step_once_for_test() is True
        assert cli_n.prompts[0] == "A person walks forward naturally, swinging their arms gently."

    # 同目标重规划（path_id 递增但 goal_id 不变）不重抽风格
    now = [200.0]
    cur_pt = [dict(paths["straight_4m"], goal_id=99, path_id=10)]
    cli_same = _CaptureClient()
    bridge_same = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(), SafetyConfig(),
        client=cli_same,  # type: ignore[arg-type]
        context_provider=lambda: MotionContext(
            v_fwd_mps=1.30, nav_mode="walking", mood="relaxed", navigation=True, path_target=cur_pt[0]
        ),
        clock=lambda: now[0],
    )
    bridge_same._living_idle_rng.seed(3)
    assert bridge_same.step_once_for_test() is True
    assert bridge_same.latest_frame() is not None
    locked_base = bridge_same._active_walk_style_prompt
    assert locked_base in WALK_STYLE_PROMPTS["relaxed"]
    # 同一目标重规划并进入左弯：必须延续同一锁定风格，不重抽另一条 relaxed 风格
    now[0] += 0.30
    cur_pt[0] = dict(paths["left_bend"], goal_id=99, path_id=11)
    assert bridge_same.step_once_for_test() is True
    assert cli_same.prompts[-1] == compose_walk_stage_prompt(locked_base, "curve_left")

    # 显式手势不改手别与方向
    cli_exp = _CaptureClient()
    bridge_exp = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(), SafetyConfig(),
        client=cli_exp,  # type: ignore[arg-type]
        context_provider=lambda: MotionContext(v_fwd_mps=0.0, nav_mode="idle", mood="excited"),
        clock=lambda: 300.0,
    )
    bridge_exp.set_prompt("A person waves their left hand.", duration_s=4.0, immediate=True)
    assert bridge_exp.step_once_for_test() is True
    assert cli_exp.prompts[0] == "A person waves their left hand."


# ==============================================================================
# P2.9: Foot-down continuity under 0.3 / 0.95 / 1.5 s generation delay
# ==============================================================================


@pytest.mark.parametrize("gen_delay_s", [0.30, 0.95, 1.50])
@pytest.mark.parametrize("with_contacts", [True, False])
def test_p2_hard_stop_footdown_lands_swing_foot_within_250ms_under_gen_latency(
    gen_delay_s: float, with_contacts: bool
):
    """注入 0.3、0.95、1.5 秒推理延迟：
    急停时摆动脚 8 cm 悬空必须在 <= 0.25 s 内原地落稳（不等下一次推理），平移速度立即归零；
    接触数据缺失时记录降级原因，绝不假定双脚已着地。"""
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    # 构造 40 帧行走段，左脚抬高 8 cm 持续到段末（模拟 0.6 s 悬空急停故障）
    rots = [[eye for _ in range(27)] for _ in range(40)]
    # 用微调左膝弯曲或直接测 _MotionChunk 落脚过渡：直接覆盖 retarget 后帧以精确控制 8 cm 脚高差
    roots = [[0.0, 0.96, 0.06 * t] for t in range(40)]
    pose: dict[str, Any] = {
        "local_rot_mats": rots,
        "root_positions": roots,
        "root_heading": [0.0] * 40,
    }
    if with_contacts:
        # 右脚着地 [0,0,1,1]，左脚悬空
        pose["foot_contacts"] = [[0.0, 0.0, 1.0, 1.0] for _ in range(40)]

    class _OneShotClient:
        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": False}

        def step(self, payload, timeout_s=None):
            return {"ok": True, "seq": 1, "fps": 20.0, "frames": 40, "generation_ms": gen_delay_s * 1000.0, "pose": pose}

    now = [100.0]
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(), SafetyConfig(),
        client=_OneShotClient(),  # type: ignore[arg-type]
        context_provider=lambda: MotionContext(v_fwd_mps=1.2, nav_mode="walking", navigation=True),
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    cur = bridge._current_chunk
    assert cur is not None
    # 精确注入 8 cm 左右脚高差（匹配 forward 遥测 0.357 vs 0.278）
    for f in cur.frames:
        lx, _ly, lz = f.devices["left_foot"].position
        rx, _ry, rz = f.devices["right_foot"].position
        f.devices["left_foot"].position = (lx, 0.357, lz)
        f.devices["right_foot"].position = (rx, 0.278, rz)

    now[0] = 100.50
    bridge.notify_hard_stop()

    # 平移根速度立即归零
    vf, vr, reg, ok = bridge.sample_root_velocity(lead_s=0.0)
    assert ok is True and vf == 0.0 and vr == 0.0 and reg == "idle"

    # 在 <= 0.25 s 内（无论后续 GPU 推理延迟是 0.30 / 0.95 / 1.50 s）摆动脚必须落到支撑脚平面
    now[0] = 100.50 + 0.20
    fr_landed = bridge.latest_frame()
    assert fr_landed is not None
    foot_gap = abs(fr_landed.devices["left_foot"].position[1] - fr_landed.devices["right_foot"].position[1])
    assert foot_gap < 0.005, f"swing foot still airborne by {foot_gap:.4f} m at +0.20 s"

    # 直到整个 gen_delay_s 等待期间（capped <= stale_after_s）双脚均保持落地稳定
    probe_dt = min(gen_delay_s, 1.40)
    now[0] = 100.50 + probe_dt
    fr_wait = bridge.latest_frame()
    assert fr_wait is not None
    assert abs(fr_wait.devices["left_foot"].position[1] - fr_wait.devices["right_foot"].position[1]) < 0.005

    snap = bridge.snapshot()
    if with_contacts:
        assert cur.contacts_reliable is True
        assert snap["footdown_degrade_reason"] is None
    else:
        assert cur.contacts_reliable is False
        assert snap["footdown_degrade_reason"] == "foot_contacts_missing"


def test_p1_branch_projection_respects_approved_velocity_scale():
    """被控制器限幅后，project_path_target_for_branch 按实际批准速度前推，不按未批准步幅过度前推。"""
    from neko_anyadance_body.backend.ardy_bridge import _MotionChunk
    from neko_anyadance_body.backend.model import neutral_frame

    chunk = _MotionChunk(
        seq=1, prompt="walk", stabilize_mode="walking", fps=20.0,
        frames=[neutral_frame() for _ in range(40)],
        regime="walking", path_chase=True,
        root_vels=[(1.2, 0.0) for _ in range(40)],
        frame_anchors=[(0.0, (0.0, 0.05 * i)) for i in range(40)],
    )
    pt = {
        "points_local": ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)),
        "goal_local": (2.0, 0.0),
        "remaining_m": 2.0,
        "reaches_goal": True,
    }
    full_pt, full_v = project_path_target_for_branch(pt, chunk, 0.2, 0.7, approved_vel_scale=1.0)
    half_pt, half_v = project_path_target_for_branch(pt, chunk, 0.2, 0.7, approved_vel_scale=0.5)
    assert full_v is not None and half_v is not None
    assert half_v == pytest.approx(full_v * 0.5, rel=0.05)
    # 限速到 0.5x 时前推位移减半，预测剩余距离更大（绝不产生欠走补齐）
    assert half_pt["remaining_m"] > full_pt["remaining_m"] + 0.20


def test_forward_telemetry_airborne_recorded_separately_and_blocks_arrival():
    """复现 forward/walk.log 6.735–8.36 s 零水平速度离地下落（斜率约 -9.71 m/s²）：
    单独记录离地并触发跌落保护，不误判为停稳到达。"""
    fixture = _load_replay_fixture()
    airborne_rows = [
        r for r in fixture["forward_avoid_stop"]["samples"]
        if 6.73 <= r["t"] <= 8.36 and r["motion"]["vertical_speed_mps"] is not None
    ]
    assert len(airborne_rows) >= 10
    ts = np.array([r["t"] for r in airborne_rows], dtype=float)
    vys = np.array([r["motion"]["vertical_speed_mps"] for r in airborne_rows], dtype=float)
    slope = float(np.polyfit(ts, vys, 1)[0])
    assert -10.2 <= slope <= -9.2

    # 喂入真实 OnlineNavigator._update_fall_state：必须记录 airborne_events 且激活 fall 保护
    now = [airborne_rows[0]["t"]]
    nav = OnlineNavigator(
        motion_history=lambda: (),
        send_move=lambda f, ms: None,
        send_turn=lambda d: None,
        stop_motion=lambda: None,
        drive_block_reason=lambda: None,
        clock=lambda: now[0],
    )
    T = np.eye(4)
    for r in airborne_rows:
        now[0] = float(r["t"])
        nav._vert_grounded = bool(r["motion"]["grounded"])
        nav._vert_grounded_at = now[0]
        nav._vert_vy = float(r["motion"]["vertical_speed_mps"])
        nav._vert_vy_at = now[0]
        nav._update_fall_state(now[0], T)
    assert nav._fall_active is True
    assert len(nav._airborne_events) >= 1
    assert nav.status()["airborne_events"][0]["horiz_speed_mps"] == 0.0


# ==============================================================================
# Audit Regression Tests (P0/P1/P2 findings)
# ==============================================================================


def test_audit_p0_unified_inplace_turn_forwards_ardy_root_yaw_and_offline_fallback():
    """统一模式原地转身：
    1) ARDY 在线且处于 turning 段时，1:1 转发模型根偏航增量到 BodyScheduler（不等 0.85 s）；
    2) ARDY 换脚停顿（yaw_delta≈0）时不推转盘；
    3) ARDY 离线时按请求角速度直接驱动转向，不干等 0.85 s。"""
    ctrl = LocomotionController(mode="unified")
    snap = NavLocomotionSnapshot(
        snapshot_at_s=10.0, valid_until_s=10.4, running=True, goal_id=1, goal_kind="goto",
        mode="goto", state="turning", remaining_path_m=2.0, direct_goal_dist_m=2.0,
        desired_forward_axis=0.0, desired_speed_mps=0.0,
        lookahead_err_rad=math.radians(65.0), requested_turn_rate_rps=math.radians(65.0),
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=False,
        pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=10.0,
        pose_stale=False, stereo_stale=False, grounded=True, turning_in_place=True,
    )
    fb = MotionFeedbackSample(available=True, horizontal_speed_mps=0.0, grounded=True)
    sched_idle = SchedulerHeadingSample(available=True, yaw_deg=0.0, target_yaw_deg=0.0, turning=False)

    # 1) ARDY turning 段有 4.2° 同向根偏航 -> 立即 1:1 转发，不空等 0.85 s
    dec_model = ctrl.step(
        snap,
        ArdyMotionSample(active=True, regime="turning", yaw_delta_rad=math.radians(4.2), chunk_valid=True),
        fb, sched_idle, now_s=10.0,
    )
    assert dec_model.phase == "turning_in_place"
    assert dec_model.axis_vertical == 0.0 and dec_model.axis_horizontal == 0.0
    assert dec_model.turn_correction_deg == pytest.approx(4.2, abs=0.05)
    assert dec_model.turn_speed_dps is not None and dec_model.turn_speed_dps >= 40.0

    # 2) ARDY turning 换脚停顿（0.1° < 0.6°）-> 不发转盘指令，双脚零滑动
    dec_pause = ctrl.step(
        snap,
        ArdyMotionSample(active=True, regime="turning", yaw_delta_rad=math.radians(0.1), chunk_valid=True),
        fb, sched_idle, now_s=10.05,
    )
    assert dec_pause.turn_correction_deg == 0.0

    # 3) ARDY 离线时 -> 立刻由请求角速度驱动转向
    ctrl_off = LocomotionController(mode="unified")
    dec_off = ctrl_off.step(
        snap,
        ArdyMotionSample(active=False),
        fb, sched_idle, now_s=10.0,
    )
    assert dec_off.phase == "turning_in_place"
    assert dec_off.turn_correction_deg >= 5.0


def test_audit_p0_correction_deg_never_shrinks_inflight_scheduler_turn():
    """BodyScheduler 用 target = _yaw_rad + correction_deg 覆盖目标：
    无论原地转身 assist 还是行进中偏航纠偏，在途已有 pending_deg 时绝不能发更小的 shortfall_deg 缩短在途转向。"""
    # (A) 原地转身 assist：target_step=5.5°, pending=3.0° -> 发 5.5°（而非 2.5°）；pending=5.2° -> 发 0.0°
    mon = TurnProgressMonitor()
    ardy_idle = ArdyMotionSample(active=True, regime="idle")
    for k in range(10):
        mon.update(
            now_s=1.0 + k * 0.1, dt_s=0.1, goal_id=1, lookahead_err_rad=math.radians(55.0),
            requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=0.0,
            pose_at_s=1.0 + k * 0.1, pose_stale=False, map_yaw_rev=0, ardy=ardy_idle,
            sched=SchedulerHeadingSample(available=True, yaw_deg=0.0, target_yaw_deg=0.0, turning=False),
        )
    res_extend = mon.update(
        now_s=2.0, dt_s=0.1, goal_id=1, lookahead_err_rad=math.radians(55.0),
        requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=0.0,
        pose_at_s=2.0, pose_stale=False, map_yaw_rev=0, ardy=ardy_idle,
        sched=SchedulerHeadingSample(available=True, yaw_deg=10.0, target_yaw_deg=13.0, turning=True),
    )
    assert res_extend.action == "assist"
    assert res_extend.correction_deg == pytest.approx(5.5, abs=0.05)

    res_keep = mon.update(
        now_s=2.05, dt_s=0.1, goal_id=1, lookahead_err_rad=math.radians(55.0),
        requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=0.0,
        pose_at_s=2.05, pose_stale=False, map_yaw_rev=0, ardy=ardy_idle,
        sched=SchedulerHeadingSample(available=True, yaw_deg=10.0, target_yaw_deg=15.2, turning=True),
    )
    assert res_keep.action == "assist"
    assert res_keep.correction_deg == 0.0

    # (B) 行进中偏航纠偏：持续漂移 >= 0.35 s 后，desired_from_now=4.0°, pending=2.0° -> 发 4.0°（而非 2.0°）；pending=3.5° -> 发 0.0°
    ctrl = LocomotionController(mode="unified")
    snap = NavLocomotionSnapshot(
        snapshot_at_s=1.0, valid_until_s=1.4, running=True, goal_id=2, goal_kind="goto",
        mode="goto", state="following", remaining_path_m=3.5, direct_goal_dist_m=3.5,
        desired_forward_axis=0.36, desired_speed_mps=1.2,
        lookahead_err_rad=math.radians(18.0), requested_turn_rate_rps=math.radians(40.0),
        clearance_m=(2.8, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=1.0, pose_stale=False, stereo_stale=False, grounded=True,
        path_waypoints_usable=True,
    )
    ardy_w = ArdyMotionSample(active=True, regime="walking", v_fwd_mps=1.1, path_chase_active=True, chunk_goal_id=2)
    fb = MotionFeedbackSample(available=True, horizontal_speed_mps=1.0, grounded=True)
    # 先累积 0.40 s 持续走偏，排除短暂侧看
    for k in range(20):
        tk = 1.0 + k * 0.02
        snap_k = NavLocomotionSnapshot(**{**snap.__dict__, "snapshot_at_s": tk, "valid_until_s": tk + 0.4, "pose_at_s": tk})
        ctrl.step(snap_k, ardy_w, fb, SchedulerHeadingSample(available=True), now_s=tk)
    snap_ext = NavLocomotionSnapshot(**{**snap.__dict__, "snapshot_at_s": 1.42, "valid_until_s": 1.82, "pose_at_s": 1.42})
    dec_ext = ctrl.step(
        snap_ext, ardy_w, fb,
        SchedulerHeadingSample(available=True, yaw_deg=0.0, target_yaw_deg=2.0, turning=True),
        now_s=1.42,
    )
    assert dec_ext.turn_correction_deg == pytest.approx(4.0, abs=0.05)

    snap_noop = NavLocomotionSnapshot(**{**snap.__dict__, "snapshot_at_s": 1.44, "valid_until_s": 1.84, "pose_at_s": 1.44})
    dec_noop = ctrl.step(
        snap_noop, ardy_w, fb,
        SchedulerHeadingSample(available=True, yaw_deg=0.0, target_yaw_deg=3.5, turning=True),
        now_s=1.44,
    )
    assert dec_noop.turn_correction_deg == 0.0


def test_audit_p0_quiet_osc_clock_domain_and_stop_then_move_race_guard(tmp_path):
    """验证：
    1) _sample_motion_feedback_perf 用 osc._clock 计算静默零速年龄，不受 perf_counter/monotonic 偏移污染；
    2) _step_unified_locomotion 采样期间发生 stop_movement 递增 stop_gen 时，立刻放弃写入，杜绝停后漏走。"""
    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)
    fake_osc_clock = [5000.0]

    class _OscQuietStub:
        def __init__(self) -> None:
            self._clock = lambda: fake_osc_clock[0]
            self.set_calls: list[dict[str, float]] = []
            self.stop_calls: int = 0

        def motion_feedback(self, max_age_ms: int = 350) -> dict[str, Any]:
            return {
                "available": False,
                "reason": "velocity_feedback_quiet",
                "horizontal_feedback_confirmed": True,
                "grounded": True,
            }

        def motion_history(self, limit: int = 8) -> list[dict[str, Any]]:
            # 0.12 s 前收到显式零速包（时间戳处于 osc._clock 域）
            return [{"timestamp": 4999.88, "velocity_x": 0.0, "velocity_z": 0.0}]

        def set_axes(self, axes: dict[str, float], ttl: float) -> tuple[bool, None]:
            self.set_calls.append(dict(axes))
            return True, None

        def stop_axes(self, keys: Any = None) -> tuple[bool, None]:
            self.stop_calls += 1
            return True, None

        def stop_all_axes(self) -> tuple[bool, None]:
            self.stop_calls += 1
            return True, None

    osc_stub = _OscQuietStub()
    svc.osc = osc_stub  # type: ignore[assignment]
    fb = svc._sample_motion_feedback_perf(now_perf=123.45)
    assert fb.last_explicit_zero_vel_at_s == pytest.approx(123.33, abs=1e-4)

    # 竞态测试：采样 ARDY 途中触发 stop_movement -> 本拍绝不可写入 set_axes
    svc.set_navmesh_locomotion_mode("unified")
    snap = NavLocomotionSnapshot(
        snapshot_at_s=200.0, valid_until_s=200.5, running=True, goal_id=7, goal_kind="goto",
        mode="goto", state="following", remaining_path_m=3.0, direct_goal_dist_m=3.0,
        desired_forward_axis=0.36, desired_speed_mps=1.2, lookahead_err_rad=0.0,
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=200.0, pose_stale=False, stereo_stale=False,
        grounded=True, path_waypoints_usable=True,
    )
    svc._unified_nav_snapshot = snap
    svc.navmesh = SimpleNamespace(locomotion_snapshot=lambda: snap)  # type: ignore[assignment]

    def _racing_ardy_sample(*, lead_s: float = 0.06, turn_horizon_s: float = 0.60) -> ArdyMotionSample:
        # 模拟采样中途用户按下急停
        svc.stop_movement()
        return ArdyMotionSample(active=True, regime="walking", v_fwd_mps=1.2, chunk_goal_id=7)

    svc._sample_ardy_motion_proposal = _racing_ardy_sample  # type: ignore[method-assign]
    assert svc._step_unified_locomotion(now_perf=200.0) is False
    assert osc_stub.set_calls == []


def test_audit_p1_async_replan_wait_map_preserves_turn_monitor_and_session_turning_state():
    """异步重规划期间（follower 暂为 None 且 state='wait_map'、lookahead_err_rad=None）：
    1) NavSession 跨异步重规划保留 _turning_in_place；
    2) LocomotionController 保留 turn_monitor.active 与 _stall_anchor_t，不误清转身进度。"""
    # 1) NavSession 异步重规划（request_update 存在 -> _need_update 将 follower 置 None）
    mapper = KeyframeGridMapper(MapperConfig())
    replan_reqs = [0]
    sess = NavSession(mapper, request_update=lambda: replan_reqs.__setitem__(0, replan_reqs[0] + 1))
    sess.mode = "goto"
    f1 = PathFollower([[0.0, 0.0], [2.0, 0.0]])
    sess.follower = f1
    est_53 = {"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(-53.0), "sigma_m": 0.2}
    out1 = sess.step(est_53)
    assert out1["state"] == "turning" and sess._turning_in_place is True
    # 触发异步重规划 -> follower 变为 None，但 sess._turning_in_place 保持 True
    sess._need_update(est_53)
    assert sess.follower is None and sess._turning_in_place is True
    f2 = PathFollower([[0.0, 0.0], [2.0, 0.0]])
    sess.apply({"ng": None, "info": {"accepted": True}, "gen": sess._gen, "mode": "goto", "anchor": None, "follower": f2, "contract": None})
    assert f2._turning_in_place is True

    # 2) LocomotionController 在 wait_map 期间不重置 turn_monitor
    ctrl = LocomotionController(mode="unified")
    fb = MotionFeedbackSample(available=True, horizontal_speed_mps=0.0, grounded=True)
    sched = SchedulerHeadingSample(available=True)
    ardy_idle = ArdyMotionSample(active=True, regime="idle")
    for k in range(10):
        tk = 10.0 + k * 0.1
        snap_t = NavLocomotionSnapshot(
            snapshot_at_s=tk, valid_until_s=tk + 0.4, running=True, goal_id=3, goal_kind="goto",
            mode="goto", state="turning", lookahead_err_rad=math.radians(55.0),
            requested_turn_rate_rps=math.radians(65.0), clearance_m=(2.5, 2.5, 2.5),
            translation_allowed=False, pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=tk,
            pose_stale=False, stereo_stale=False, grounded=True, turning_in_place=True,
        )
        ctrl.step(snap_t, ardy_idle, fb, sched, now_s=tk)
    anchor_before = ctrl.turn_monitor._stall_anchor_t
    assert ctrl.turn_monitor.active is True and anchor_before is not None

    # 异步重规划瞬间：state='wait_map', lookahead_err_rad=None
    snap_wait = NavLocomotionSnapshot(
        snapshot_at_s=11.0, valid_until_s=11.4, running=True, goal_id=3, goal_kind="goto",
        mode="goto", state="wait_map", reason="replanning", lookahead_err_rad=None,
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=False, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=11.0, pose_stale=False, stereo_stale=False, grounded=True,
    )
    dec_wait = ctrl.step(snap_wait, ardy_idle, fb, sched, now_s=11.0)
    assert dec_wait.axis_vertical == 0.0 and dec_wait.axis_horizontal == 0.0
    assert ctrl.turn_monitor.active is True
    assert ctrl.turn_monitor._stall_anchor_t == anchor_before


def test_audit_p1_intra_goal_wakeup_edge_hard_stop_approved_scales_and_short_step_min_speed(tmp_path):
    """验证：
    1) 同目标内状态切换（turning -> following）立即唤醒 ARDY；
    2) 持续急停状态下 notify_hard_stop 仅上升沿触发一次（不 50 Hz 刷屏）且 clear_style=False；
    3) _ardy_motion_context 注入 approved_vel_scale/approved_yaw_scale 并在 avoid_slow 短步期保证 >=0.45 m/s 不卡死 idle。"""
    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)
    svc.set_navmesh_locomotion_mode("unified")

    class _ArdySpy:
        def __init__(self) -> None:
            self.context_wakes = 0
            self.resume_wakes = 0
            self.hard_stops: list[bool] = []

        def is_active(self) -> bool:
            return True

        def sample_root_velocity(self, *, lead_s: float = 0.06):
            return (1.2, 0.0, "walking", True)

        def is_standing_idle(self) -> bool:
            return False

        def notify_locomotion_resumed(self) -> None:
            self.resume_wakes += 1

        def notify_context_changed(self) -> None:
            self.context_wakes += 1

        def notify_hard_stop(self, *, clear_style: bool = False) -> None:
            self.hard_stops.append(bool(clear_style))

    ardy_spy = _ArdySpy()
    svc.ardy = ardy_spy  # type: ignore[assignment]
    now_p = time.perf_counter()

    # 1) 同目标 turning -> following 必须唤醒 ARDY
    snap_turn = NavLocomotionSnapshot(
        snapshot_at_s=now_p, valid_until_s=now_p + 2.0, running=True, goal_id=12, goal_kind="goto",
        mode="goto", state="turning", lookahead_err_rad=math.radians(60.0),
        requested_turn_rate_rps=math.radians(60.0), clearance_m=(2.5, 2.5, 2.5),
        translation_allowed=False, pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=now_p,
        pose_stale=False, stereo_stale=False, grounded=True, turning_in_place=True,
    )
    svc.navmesh = SimpleNamespace(locomotion_snapshot=lambda: snap_turn, ardy_path_target=lambda **kw: None)  # type: ignore[assignment]
    assert svc._on_navmesh_control_snapshot(snap_turn) is True
    assert ardy_spy.resume_wakes == 1 and ardy_spy.context_wakes == 0

    snap_walk = NavLocomotionSnapshot(
        snapshot_at_s=now_p + 0.1, valid_until_s=now_p + 2.0, running=True, goal_id=12, goal_kind="goto",
        mode="goto", state="following", remaining_path_m=0.325, direct_goal_dist_m=0.325,
        goal_local=(0.325, 0.0), goal_xy_m=(0.325, 0.0),
        desired_forward_axis=0.05, desired_speed_mps=0.10,  # avoid_slow 压到 0.10 m/s
        lookahead_err_rad=0.0, avoid_bias_ema=0.55, clearance_m=(1.5, 1.5, 1.5),
        translation_allowed=True, pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=now_p + 0.1,
        pose_stale=False, stereo_stale=False, grounded=True,
        path_waypoints_usable=False, path_waypoints_block_reason="avoid_bias_high",
        short_step_allowed=True,
    )
    svc.navmesh = SimpleNamespace(locomotion_snapshot=lambda: snap_walk, ardy_path_target=lambda **kw: None)  # type: ignore[assignment]
    assert svc._on_navmesh_control_snapshot(snap_walk) is True
    assert ardy_spy.context_wakes == 1

    # 3) avoid_slow 低期望速短步期不卡死 idle，且 path_target 注入 approved_vel_scale / approved_yaw_scale
    ctx = svc._ardy_motion_context()
    assert ctx.nav_mode == "walking"
    assert ctx.v_fwd_mps >= 0.45
    assert ctx.path_target is not None and ctx.path_target.get("short_step") is True
    assert "approved_vel_scale" in ctx.path_target and "approved_yaw_scale" in ctx.path_target
    assert ctx.path_target["approved_vel_scale"] < 1.0  # 短步停距限幅已反映到分支前推缩放

    # 2) 连续 5 拍近障硬急停 -> notify_hard_stop 仅上升沿触发 1 次，且 clear_style=False
    snap_obs = NavLocomotionSnapshot(
        snapshot_at_s=now_p + 0.2, valid_until_s=now_p + 2.0, running=True, goal_id=12, goal_kind="goto",
        mode="goto", state="stopped", near_obstacle=True, stop_reason="near_obstacle",
        clearance_m=(0.45, 1.5, 1.5), translation_allowed=False, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=now_p + 0.2, pose_stale=False, stereo_stale=False, grounded=True,
    )
    svc.navmesh = SimpleNamespace(locomotion_snapshot=lambda: snap_obs, ardy_path_target=lambda **kw: None)  # type: ignore[assignment]
    svc._unified_nav_snapshot = snap_obs
    for i in range(5):
        svc._step_unified_locomotion(now_perf=now_p + 0.2 + i * 0.02)
    assert ardy_spy.hard_stops == [False]


def test_audit_p1_walk_style_survives_midtrip_pause_and_braking_from_walk():
    """同目标途中临时避让/急停（clear_style=False）保留已锁定的行走风格，且普通行走刹停延续该风格。"""
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    base_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.05 * t] for t in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _Client:
        def __init__(self) -> None:
            self.prompts: list[str] = []
            self.seq = 0

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True}

        def step(self, payload, timeout_s=None):
            self.prompts.append(str(payload["prompt"]))
            self.seq += 1
            return {"ok": True, "seq": self.seq, "fps": 20.0, "frames": 40, "generation_ms": 60.0, "pose": base_pose}

    now = [100.0]
    mode_box = ["walking"]
    pt = {
        "goal_id": 55, "path_id": 1,
        "points_local": ((0.0, 0.0), (1.5, 0.0), (3.0, 0.0)),
        "remaining_m": 3.0, "reaches_goal": False, "cruise_speed_mps": 1.25,
    }
    cli = _Client()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(), SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: MotionContext(
            v_fwd_mps=1.25 if mode_box[0] == "walking" else 0.0,
            nav_mode=mode_box[0],
            mood="curious",
            navigation=True,
            path_target=pt if mode_box[0] == "walking" else None,
        ),
        clock=lambda: now[0],
    )
    bridge._living_idle_rng.seed(7)
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    locked_style = bridge._active_walk_style_prompt
    assert locked_style in WALK_STYLE_PROMPTS["curious"]

    # 途中临时停顿（clear_style=False）：不清空锁定风格，普通行走刹停延续该风格的 goal_approach
    now[0] = 100.4
    bridge.notify_locomotion_stopped(clear_style=False)
    assert bridge._active_walk_style_prompt == locked_style
    mode_box[0] = "idle"
    assert bridge.step_once_for_test() is True
    assert cli.prompts[-1] == compose_walk_stage_prompt(locked_style, "goal_approach")

    # 目标结束后显式 clear_style=True 才清空风格
    bridge.notify_locomotion_stopped(clear_style=True)
    assert bridge._active_walk_style_prompt is None


def test_audit_p1_arrival_reentry_timeout_map_yaw_rev_pairing_follow_handover_and_heading_failclosed():
    """验证：
    1) 离开容差再进入时重置本轮停稳超时计时，但保留 first_tol_at_s 与越过距离遥测；
    2) map_yaw_rev 跳变时 locomotion_snapshot 不错配新 rev 与旧 theta，并立即将 dashboard_visible 提升为 drive_block；
    3) follow_player / _on_respawn_landed 清空 _nav_goal_id 与 _locomotion_snapshot；
    4) _should_relax_waypoint_heading_locked 缺少 clearance_m 时 fail-closed 返回 False。"""
    # 1) 离开容差再进入获得完整停稳超时，不因首进时间戳提前报 unconfirmed
    tr = ArrivalConfirmationTracker(unconfirmed_timeout_s=1.0)
    fb_moving = MotionFeedbackSample(available=True, horizontal_speed_mps=0.30, grounded=True)
    fb_still = MotionFeedbackSample(available=True, horizontal_speed_mps=0.01, grounded=True)
    tr.update(
        now_s=10.0, goal_id=1, in_goal_tol=True, axes_zero=True, feedback=fb_moving,
        pose_xy_m=(0.0, 0.0), pose_at_s=10.0, pose_stale=False, grounded=True, falling=False, airborne=False,
    )
    lv = tr.update(
        now_s=10.8, goal_id=1, in_goal_tol=False, axes_zero=True, feedback=fb_moving,
        pose_xy_m=(0.35, 0.0), pose_at_s=10.8, pose_stale=False, grounded=True, falling=False, airborne=False,
    )
    assert lv.status == "left_tolerance"
    # t=11.2 重进容差（距 first_tol_at_s=10.0 已超 1.0 s，但本轮仅 0 s）-> 应为 arriving 而非立即 unconfirmed
    re = tr.update(
        now_s=11.2, goal_id=1, in_goal_tol=True, axes_zero=True, feedback=fb_still,
        pose_xy_m=(0.20, 0.0), pose_at_s=11.2, pose_stale=False, grounded=True, falling=False, airborne=False,
    )
    assert re.status == "arriving"
    # t=11.30 静止首拍开始 200 ms 保持，t=11.55 满 250 ms 确认 arrived
    mid = tr.update(
        now_s=11.30, goal_id=1, in_goal_tol=True, axes_zero=True, feedback=fb_still,
        pose_xy_m=(0.20, 0.0), pose_at_s=11.30, pose_stale=False, grounded=True, falling=False, airborne=False,
    )
    assert mid.status == "arriving"
    ok = tr.update(
        now_s=11.55, goal_id=1, in_goal_tol=True, axes_zero=True, feedback=fb_still,
        pose_xy_m=(0.20, 0.0), pose_at_s=11.55, pose_stale=False, grounded=True, falling=False, airborne=False,
    )
    assert ok.status == "arrived"

    # 2) & 3) OnlineNavigator locomotion_snapshot map_yaw_rev 配对、dashboard_visible 急停、follow_player/respawn 清理
    now = [100.0]
    nav = OnlineNavigator(
        motion_history=lambda: (),
        send_move=lambda f, ms: None,
        send_turn=lambda d: None,
        stop_motion=lambda: None,
        drive_block_reason=lambda: None,
        clock=lambda: now[0],
    )
    nav._players_provider = lambda: {"visible": [{"id": "p1", "tag": "P1", "xy_m": [2.0, 0.0], "dist_m": 2.0, "bearing_deg": 0.0}]}
    nav._has_alive_threads = lambda: True  # type: ignore[method-assign]
    nav._drive_block = None
    nav._pose = np.eye(4)
    nav._pose_at = 100.0
    nav._stereo_at = 100.0
    nav._clearance = (2.5, 2.0, 2.0)
    nav._floor_safe = (True, 20, 0, False)
    nav._near = False
    nav._nav_goal_id = 42
    nav._nav_goal_kind = "goto"
    nav._map_yaw_rev = 0
    nav._locomotion_snapshot = NavLocomotionSnapshot(
        snapshot_at_s=100.0, valid_until_s=100.5, running=True, goal_id=42, goal_kind="goto",
        mode="goto", state="following", pose_xy_m=(0.0, 0.0), pose_theta_rad=0.1, pose_at_s=100.0,
        map_yaw_rev=0, translation_allowed=True, grounded=True,
    )
    # map_yaw_rev 跳变到 1 时，不把 1 混入旧 theta=0.1，且立即标 pose_stale + 禁平移
    nav._map_yaw_rev = 1
    s_jump = nav.locomotion_snapshot()
    assert s_jump is not None
    assert s_jump.map_yaw_rev == 0
    assert s_jump.pose_stale is True
    assert s_jump.translation_allowed is False
    assert s_jump.stop_reason == "map_yaw_reoriented"

    # dashboard_visible 立刻映射为 drive_block="dashboard_visible"
    nav._map_yaw_rev = 0
    nav._dashboard_visible = True
    s_dash = nav.locomotion_snapshot()
    assert s_dash is not None and s_dash.drive_block == "dashboard_visible"
    nav._dashboard_visible = False

    # follow_player 切换时清空旧 goto goal_id 与 snapshot
    res_fp = nav.follow_player()
    assert res_fp["ok"] is True
    assert nav._nav_goal_id == 0
    assert nav._nav_goal_kind == "follow"
    assert nav._locomotion_snapshot is None

    # _on_respawn_landed 同样清空 goal_id 与 snapshot
    nav._nav_goal_id = 43
    nav._nav_goal_kind = "goto"
    nav._locomotion_snapshot = s_dash
    nav._on_respawn_landed(101.0)
    assert nav._nav_goal_id == 0
    assert nav._locomotion_snapshot is None

    # 4) _should_relax_waypoint_heading_locked 缺少 clearance_m 时 fail-closed
    bridge_fc = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, relax_open_straight_heading=True),
        BodyProfile(), SafetyConfig(),
    )
    assert bridge_fc._should_relax_waypoint_heading_locked(
        path_target={"remaining_m": 4.0, "lookahead_err_rad": 0.0, "avoid_bias_ema": 0.0},
        chase_starting=False, chase_is_curved=False, chase_turn_deg=0.0,
        chase_max_lat=0.0, goal_approach_chunk=False, has_wrist_target=False,
    ) is False


def test_live_regressions_unified_turn_prestop_quiet_osc_trailing_window_and_conservative_braking(tmp_path):
    """锁定实机验证暴露的 4 项回归：
    1) 统一模式原地转身期间，scheduler 的小步 turning (diff <= 24°) 绝不得被 pre_stop_deg 清零 yaw_rate 打回 idle；
    2) 变化驱动 OSC 静默时，ArrivalConfirmationTracker 检查尾部稳定滑窗而非被 axes=0 瞬间余速位姿永久污染；
    3) 10 Hz 快照延迟叠加高速接近（1.4 m/s, d=0.46 m）提前制动，不再溜出容差外侧；
    4) StopModelCalibrator 对单次离散 OSC 跳零保持保守上下限（decel <= 3.6, latency >= 0.08）。"""
    # 1) Unified in-place turn must NOT have yaw_rate cleared by scheduler pre_stop_deg
    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)
    svc.set_navmesh_locomotion_mode("unified")
    now_p = time.perf_counter()
    svc._unified_nav_snapshot = NavLocomotionSnapshot(
        snapshot_at_s=now_p, valid_until_s=now_p + 2.0, running=True, goal_id=88, goal_kind="goto",
        mode="goto", state="turning", lookahead_err_rad=math.radians(85.0),
        requested_turn_rate_rps=math.radians(65.0), clearance_m=(2.5, 2.5, 2.5),
        translation_allowed=False, pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=now_p,
        pose_stale=False, stereo_stale=False, grounded=True, turning_in_place=True,
    )
    svc.scheduler = SimpleNamespace(
        snapshot=lambda: {
            "heading": {"turning": True, "yaw_deg": 25.0, "target_yaw_deg": 28.5, "turn_speed_dps": 40.0}
        }
    )  # type: ignore[assignment]
    ctx_turn = svc._ardy_motion_context()
    assert ctx_turn.nav_mode == "turning"
    assert ctx_turn.yaw_rate_rps >= 0.8

    # 2) Quiet OSC trailing pose window ignores initial post-zero deceleration coasting pose
    tr = ArrivalConfirmationTracker(unconfirmed_timeout_s=2.0)
    # t=4.00: axes=0, still decelerating from 0.18 -> 0.24 m; explicit zero speed arrives at t=4.00
    tr.update(
        now_s=4.00, goal_id=9, in_goal_tol=True, axes_zero=True,
        feedback=MotionFeedbackSample(available=True, horizontal_speed_mps=0.0, grounded=True, last_explicit_zero_vel_at_s=4.00),
        pose_xy_m=(0.18, 0.0), pose_at_s=4.00, pose_stale=False, grounded=True, falling=False, airborne=False,
    )
    # t=4.11..4.55: completely stationary at (0.24, 0.0); OSC goes quiet at t=4.38
    res_q = None
    for tk, avail in ((4.11, True), (4.24, True), (4.31, True), (4.38, False), (4.45, False), (4.55, False)):
        fb = (
            MotionFeedbackSample(available=True, horizontal_speed_mps=0.0, grounded=True, last_explicit_zero_vel_at_s=4.00)
            if avail
            else MotionFeedbackSample(
                available=False, reason="velocity_feedback_quiet",
                horizontal_feedback_confirmed=True, grounded=True, last_explicit_zero_vel_at_s=4.00,
            )
        )
        res_q = tr.update(
            now_s=tk, goal_id=9, in_goal_tol=True, axes_zero=True, feedback=fb,
            pose_xy_m=(0.24, 0.0), pose_at_s=tk, pose_stale=False, grounded=True, falling=False, airborne=False,
        )
        if res_q.status == "arrived":
            break
    assert res_q is not None and res_q.status == "arrived"

    # 3) Fast 1.4 m/s approach with 60 ms snapshot lag at d=0.46 m must brake to 0 immediately
    ctrl = LocomotionController(mode="unified")
    ctrl._last_approved_vel = (1.35, 0.0)
    snap_fast = NavLocomotionSnapshot(
        snapshot_at_s=10.00, valid_until_s=10.40, running=True, goal_id=10, goal_kind="goto",
        mode="goto", state="following", remaining_path_m=0.46, direct_goal_dist_m=0.46,
        desired_forward_axis=0.36, desired_speed_mps=1.30, lookahead_err_rad=0.0,
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=10.00, pose_stale=False, stereo_stale=False,
        grounded=True, path_waypoints_usable=True,
    )
    dec_brake = ctrl.step(
        snap_fast,
        ArdyMotionSample(active=True, regime="walking", v_fwd_mps=1.30, chunk_goal_id=10),
        MotionFeedbackSample(available=True, horizontal_speed_mps=1.41, grounded=True),
        SchedulerHeadingSample(available=True),
        now_s=10.06,
    )
    assert dec_brake.axis_vertical == 0.0 and dec_brake.axis_horizontal == 0.0
    assert dec_brake.intervention == "clamp_brake"

    # 4) StopModelCalibrator stays conservative on discrete OSC drop-to-zero packet
    cal = StopModelCalibrator()
    cal.calibrate_from_trace(
        axis="forward", stop_cmd_at_s=1.00,
        samples=[(1.00, 0.80), (1.05, 0.60), (1.10, 0.00)],
    )
    assert cal.params.latency_fwd_s >= 0.08
    assert cal.params.decel_fwd_mps2 <= 3.60

    # 5) Straight walk natural pelvis sway (< 0.16 m/s) under path_chase must NOT ping-pong MoveHorizontal
    ctrl_lat = LocomotionController(mode="unified")
    snap_str = NavLocomotionSnapshot(
        snapshot_at_s=20.0, valid_until_s=20.4, running=True, goal_id=11, goal_kind="goto",
        mode="goto", state="following", remaining_path_m=2.5, direct_goal_dist_m=2.5,
        desired_forward_axis=0.36, desired_speed_mps=1.2, lookahead_err_rad=0.0,
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=20.0, pose_stale=False, stereo_stale=False,
        grounded=True, path_waypoints_usable=True,
    )
    dec_sway = ctrl_lat.step(
        snap_str,
        ArdyMotionSample(active=True, regime="walking", v_fwd_mps=1.15, v_right_mps=0.09, path_chase_active=True, chunk_goal_id=11),
        MotionFeedbackSample(available=True, horizontal_speed_mps=1.0, grounded=True),
        SchedulerHeadingSample(available=True),
        now_s=20.0,
    )
    assert dec_sway.axis_horizontal == 0.0 and dec_sway.approved_v_right_mps == 0.0

    # 6) Transient near_obstacle blip while ALREADY slowed & zero-axis inside goal_tol must NOT fire hard_stop
    ctrl_arr = LocomotionController(mode="unified")
    snap_arr_near = NavLocomotionSnapshot(
        snapshot_at_s=30.0, valid_until_s=30.4, running=True, goal_id=12, goal_kind="goto",
        mode="goto", state="stopped", near_obstacle=True, stop_reason="near_obstacle",
        remaining_path_m=0.20, direct_goal_dist_m=0.20, in_goal_tol=True,
        clearance_m=(0.65, 2.0, 2.0), translation_allowed=False, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=30.0, pose_stale=False, stereo_stale=False, grounded=True,
    )
    dec_arr_near = ctrl_arr.step(
        snap_arr_near,
        ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.0, goal_approach_active=True, chunk_goal_id=12),
        MotionFeedbackSample(available=True, horizontal_speed_mps=0.02, grounded=True),
        SchedulerHeadingSample(available=True),
        now_s=30.0,
    )
    assert dec_arr_near.phase == "arriving"
    assert dec_arr_near.hard_stop is False
    assert dec_arr_near.axis_vertical == 0.0 and dec_arr_near.axis_horizontal == 0.0

    # 7) TurnProgressMonitor: active +20 deg recovery after a head-look dip must NOT falsely abort at 1.45 s,
    #    and assist-driven recovery uses short REASSIST_WINDOW_S (0.25 s) when ARDY stays at 0 deg/s
    mon_dip = TurnProgressMonitor()
    ardy_zero = ArdyMotionSample(active=True, regime="turning", yaw_delta_rad=0.0, chunk_valid=True)
    sched_0 = SchedulerHeadingSample(available=True)
    # 0.0..0.9 s: stalled at +85 deg (err=55 deg) -> triggers stall anchor at t=0.0
    for k in range(10):
        tk = 10.0 + k * 0.1
        mon_dip.update(
            now_s=tk, dt_s=0.1, goal_id=20, lookahead_err_rad=math.radians(55.0),
            requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=math.radians(85.0),
            pose_at_s=tk, pose_stale=False, map_yaw_rev=0, ardy=ardy_zero, sched=sched_0,
        )
    # t=11.0: head dips -25 deg to +60 deg (err=80 deg); then 11.1..11.5 assist rotates +26 deg (+60 -> +86 deg, err 80 -> 54 deg)
    dip_pts = [
        (11.0, 60.0, 80.0),
        (11.1, 65.0, 75.0),
        (11.2, 70.0, 70.0),
        (11.3, 76.0, 64.0),
        (11.4, 81.0, 59.0),
        (11.5, 86.0, 54.0),  # elapsed_anchor = 1.50 s >= 1.45 s, while actively turning +26 deg in last 0.45 s!
    ]
    res_dip = None
    for tk, th_deg, err_deg in dip_pts:
        res_dip = mon_dip.update(
            now_s=tk, dt_s=0.1, goal_id=20, lookahead_err_rad=math.radians(err_deg),
            requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=math.radians(th_deg),
            pose_at_s=tk, pose_stale=False, map_yaw_rev=0, ardy=ardy_zero, sched=sched_0,
        )
    assert res_dip is not None and res_dip.action == "recovered"
    assert mon_dip.reported_no_progress is False
    # After assist-only recovery with ARDY still 0 deg/s, assist re-engages within 0.30 s (not stalling 0.85 s!)
    res_reassist = None
    for tk in (11.6, 11.7, 11.8):
        res_reassist = mon_dip.update(
            now_s=tk, dt_s=0.1, goal_id=20, lookahead_err_rad=math.radians(54.0),
            requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=math.radians(86.0),
            pose_at_s=tk, pose_stale=False, map_yaw_rev=0, ardy=ardy_zero, sched=sched_0,
        )
    assert res_reassist is not None and res_reassist.action == "assist"


def test_soft_cancel_pins_support_foot_and_cuts_over_midwalk_goal_approach():
    """回归实机检查问题 1（疑似滑脚）：
    1) 软取消（axes_zeroed=True）打断仍在迈步中的 goal_approach 行走段时，立即锁定支撑脚水平接触点（< 2 mm），
       摆动脚 <= 0.20 s 平滑落稳且上身/髋部继续柔和收势，同时立即分支出原位站定段而非继续空播 1.4 s；
    2) 即使取消瞬间恰好踩中单帧步态速度低谷（0.12 m/s），前瞻峰值速度检测仍能可靠触发原位收步；
    3) 已进入 goal_approach 末段静止区（elapsed >= goal_arrive_s - 0.15 且后续峰值 <= 0.18 m/s）的正常到达，
       保持自然落稳不触发额外重生成。"""
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    rots = [[eye for _ in range(27)] for _ in range(40)]
    roots_walk = [[0.0, 0.96, 0.05 * t] for t in range(40)]
    roots_idle = [[0.0, 0.96, 0.0] for _ in range(40)]
    contacts = [[0.0, 0.0, 1.0, 1.0] for _ in range(40)]  # 右脚着地支撑，左脚摆动

    class _StepClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.seq = 0

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": False}

        def step(self, payload, timeout_s=None):
            self.calls.append(dict(payload))
            self.seq += 1
            roots = roots_walk if self.seq == 1 else roots_idle
            return {
                "ok": True,
                "seq": self.seq,
                "fps": 20.0,
                "frames": 40,
                "generation_ms": 180.0,
                "pose": {
                    "local_rot_mats": rots,
                    "root_positions": roots,
                    "root_heading": [0.0] * 40,
                    "foot_contacts": contacts,
                },
            }

    now = [100.0]
    ctx = [MotionContext(v_fwd_mps=1.0, nav_mode="walking", navigation=True)]
    client = _StepClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(),
        SafetyConfig(),
        client=client,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    cur = bridge._current_chunk
    assert cur is not None
    cur.goal_approach = True
    cur.goal_arrive_s = 1.90
    cur.root_vels = [(1.0, 0.0) if idx < 35 else (0.0, 0.0) for idx in range(len(cur.frames))]
    # 故意在取消瞬间帧（idx=13, t=0.65 s）制造单帧速度低谷 0.12 m/s，验证前瞻峰值不会被单帧低谷欺骗
    cur.root_vels[13] = (0.12, 0.0)
    for idx, f in enumerate(cur.frames):
        # 模拟原 walking 片段支撑右脚沿 -z 拖滑 2.5 cm/帧，左脚悬空 11 cm 且拖后 + 脚背向后抬起（绕 X 旋 40°）
        f.devices["right_foot"].position = (0.08, 0.08, -0.025 * idx)
        f.devices["right_foot"].rotation = (0.0, 0.0, 0.0, 1.0)
        f.devices["left_foot"].position = (-0.08, 0.19, 0.025 * idx)
        f.devices["left_foot"].rotation = (math.sin(math.radians(20.0)), 0.0, 0.0, math.cos(math.radians(20.0)))
        f.devices["hip"].position = (0.0, 0.96 - 0.001 * idx, 0.005 * idx)

    now[0] = 100.65
    f_cancel0 = bridge.latest_frame()
    assert f_cancel0 is not None
    rf0 = f_cancel0.devices["right_foot"].position
    hip0 = f_cancel0.devices["hip"].position

    bridge.notify_locomotion_stopped(clear_style=True, axes_zeroed=True)
    ctx[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", navigation=False)
    assert bridge.sample_root_velocity(lead_s=0.06) == (0.0, 0.0, "idle", True)

    # 取消后 240 ms 等待推理期间：右支撑脚水平偏移 < 2 mm；左摆动脚不仅落到支撑面，
    # 还平滑收回至右支撑脚旁（消除单脚滞后定格）且脚踝四元数放平，髋部柔和微移
    now[0] = 100.65 + 0.24
    f_brake = bridge.latest_frame()
    assert f_brake is not None
    rf1 = f_brake.devices["right_foot"].position
    lf1 = f_brake.devices["left_foot"].position
    lf1_rot = f_brake.devices["left_foot"].rotation
    hip1 = f_brake.devices["hip"].position
    assert math.hypot(rf1[0] - rf0[0], rf1[2] - rf0[2]) < 0.002
    assert abs(lf1[1] - rf1[1]) < 0.005
    assert abs(lf1[2] - rf1[2]) < 0.02  # 已收回至支撑脚同平面，不再拖在身后
    assert abs(lf1_rot[0]) < 0.02       # 脚踝已放平，不再足底朝后
    assert abs(hip1[2] - hip0[2]) > 0.001

    # 必须立刻分支生成原位站定段（而非继续播放剩余 1.35 s 的 goal_approach 行走段）
    # 并且激活后：1) 右支撑脚水平无缝对齐（不回拉 10-15 cm）；2) 走柔和跨段融合而非 100 ms 快切；
    # 3) 标记 is_stop_settle，不会在 0.35 s 后被 "A person stands calmly." 立即误抢切！
    assert bridge.step_once_for_test() is True
    assert len(client.calls) == 2
    assert "stops smoothly in place" in client.calls[-1]["prompt"]
    assert client.calls[-1]["constraint_mode"] == "free"
    assert bridge._current_chunk is not None and bridge._current_chunk.seq == 2
    assert bridge._current_chunk.is_stop_settle is True
    assert bridge._current_chunk.fast_cutover is False
    f_after_act = bridge.latest_frame()
    assert f_after_act is not None
    rf2 = f_after_act.devices["right_foot"].position
    assert math.hypot(rf2[0] - rf1[0], rf2[2] - rf1[2]) < 0.005
    # 0.15 s 后不得因 prompt 差异触发二次抢切
    now[0] += 0.15
    assert bridge.step_once_for_test() is False
    assert len(client.calls) == 2

    # 回归：弯道 path_chase 被 drive_revoked 后切入 idle 时，residual 偏航在局部系反向补偿，
    # 既不向 BodyScheduler 补发取消后转动，也不产生 15° 1P 画面跳角
    bridge._current_chunk.path_chase = True
    bridge._current_chunk.drive_revoked = True
    bridge._last_emitted_align_theta = 0.0
    next_idle = bridge._current_chunk
    from neko_anyadance_body.backend.ardy_bridge import _MotionChunk
    cand_frames = [f.clone() for f in next_idle.frames]
    cand_chunk = _MotionChunk(
        seq=3, prompt="A person stops smoothly in place.", stabilize_mode="idle", fps=20.0,
        frames=cand_frames, regime="idle", inherited_heading=math.radians(15.0),
    )
    bridge._pending_yaw_handoff_rad = 0.0
    with bridge._lock:
        bridge._activate_chunk_locked(cand_chunk, now[0])
    assert abs(bridge._pending_yaw_handoff_rad) < 1e-6
    assert cand_chunk.inherited_heading == pytest.approx(0.0, abs=1e-6)

    # 回归 Round 5 视频审计：软取消站定段前半段含残留刹车步与 ±12° 头部晃动时，
    # 必须自动裁剪 start_offset_s 跳过冗余刹车步，局部对齐 HMD 朝向（0° 1P 跳角）与支撑脚，并走 >=420 ms 柔和融合
    from neko_anyadance_body.backend.ardy_bridge import _quat_yaw_rad, _settled_idle_start_offset_s
    from neko_anyadance_body.backend.ardy_retarget import rotate_frame_yaw
    brake_frames = [f.clone() for f in next_idle.frames]
    for i, bf in enumerate(brake_frames):
        if i < 8:
            # 前 8 帧模拟残留刹车步：脚大幅滑动且头向左偏 12°
            bf.devices["left_foot"].position = (-0.09, 0.14, 0.20 - 0.025 * i)
            bf.devices["right_foot"].position = (0.09, 0.08, -0.02 * i)
            brake_frames[i] = rotate_frame_yaw(bf, math.radians(12.0))
        else:
            # 第 8 帧起已完全停稳（含 4 cm 轻微放松脚跟高差，复现 Round 6 实机场景），但保留了 10° 偏航偏移
            bf.devices["left_foot"].position = (-0.09, 0.08, 0.0)
            bf.devices["right_foot"].position = (0.09, 0.12, 0.0)
            brake_frames[i] = rotate_frame_yaw(bf, math.radians(10.0))
    settle_c = _MotionChunk(
        seq=4, prompt="A person stops smoothly in place and stands calmly upright.",
        stabilize_mode="idle", fps=20.0, frames=brake_frames, regime="idle",
        root_vels=[(0.6, 0.0) if i < 8 else (0.0, 0.0) for i in range(len(brake_frames))],
    )
    assert _settled_idle_start_offset_s(settle_c) == pytest.approx(8 / 20.0)
    # 模拟处于软取消锁脚制动状态下切入该段
    bridge._hard_stop_brake = (now[0], 0.5, bridge._current_chunk.seq)
    bridge._hard_stop_footdown = ("left_foot", 0.08, 0.08, now[0], 0.24, None, (("right_foot", 0.08, -0.325),), None)
    assert bridge._last_sampled_frame is not None
    prev_hmd_yaw = _quat_yaw_rad(bridge._last_sampled_frame.devices["hmd"].rotation)
    prev_rf = bridge._last_sampled_frame.devices["right_foot"].position
    with bridge._lock:
        bridge._activate_chunk_locked(settle_c, now[0])
    assert settle_c.start_offset_s == pytest.approx(0.40)
    assert bridge._blend_duration_s >= 0.42
    f_start = bridge._current_chunk.frames[8]
    assert abs(_quat_yaw_rad(f_start.devices["hmd"].rotation) - prev_hmd_yaw) < 0.02
    assert math.hypot(f_start.devices["right_foot"].position[0] - prev_rf[0],
                      f_start.devices["right_foot"].position[2] - prev_rf[2]) < 0.01

    # 对照：已进入 goal_approach 末段静止区时正常到达，不触发急停制动，也不额外重生成新段
    now2 = [200.0]
    ctx2 = [MotionContext(v_fwd_mps=1.0, nav_mode="walking", navigation=True)]
    client2 = _StepClient()
    bridge2 = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(),
        SafetyConfig(),
        client=client2,  # type: ignore[arg-type]
        context_provider=lambda: ctx2[0],
        clock=lambda: now2[0],
    )
    assert bridge2.step_once_for_test() is True
    assert bridge2.latest_frame() is not None
    cur2 = bridge2._current_chunk
    assert cur2 is not None
    cur2.goal_approach = True
    cur2.goal_arrive_s = 1.60
    cur2.root_vels = [(1.0, 0.0) if idx < 30 else (0.0, 0.0) for idx in range(len(cur2.frames))]
    now2[0] = 201.55  # >= goal_arrive_s - 0.15 且未来 0.6 s 峰值速度 = 0.0
    bridge2.notify_locomotion_stopped(clear_style=True, axes_zeroed=True)
    ctx2[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", navigation=False)
    assert bridge2._hard_stop_brake is None
    # 即使已进入正常末段预取窗口，也不得触发原位急停抢占切段：cur 保持原段 1，预取段为平静待机且不中途抢切
    bridge2.step_once_for_test()
    assert bridge2._current_chunk is not None and bridge2._current_chunk.seq == 1
    if bridge2._next_chunk is not None:
        assert bridge2._next_chunk.cutover_at_elapsed_s is None
        assert "stops smoothly in place" not in client2.calls[-1]["prompt"]


def test_live_near_obstacle_asymmetric_hysteresis_and_diag_capture(tmp_path):
    """回归实机检查问题 2（近障 0.16 m <-> 2.80 m 跳变停走反复）：
    1) 触发近障/极窄前方保持 0 ms 单帧即停；
    2) 单帧清空毛刺（0.16 -> 2.80 -> 0.16）不得立刻解除近障导致短步反复重启；
    3) 连续 3 帧清空后自然解除；
    4) 触发时记录轻量诊断（lr_ok/lr_ncc/z_p05_p50_p95/h_p05_p50_p95/sub_25cm_frac/head_pitch_deg）。"""
    clk = [100.0]
    nav = OnlineNavigator(
        motion_history=lambda: (),
        send_move=lambda _f, _ms: None,
        send_turn=lambda _deg: None,
        stop_motion=lambda: None,
        drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(world_scale=1.0),
        clock=lambda: clk[0],
        record_root=tmp_path,
    )
    nav._started_at = 100.0
    nav._cam_h = 1.45
    r_ob = np.eye(3, dtype=np.float32)
    # 构造带清晰纹理的左右灰图与前向 0.16-0.22 m 命中点
    img_l = np.tile(np.linspace(40, 210, 64, dtype=np.uint8), (48, 1))
    img_r = img_l.copy()
    pts_hit = np.array(
        [[0.16, 0.0, -0.80], [0.19, 0.05, -0.70], [0.22, -0.04, -0.60]],
        dtype=np.float32,
    )
    pts_empty = np.zeros((0, 3), dtype=np.float32)

    def _step_filter(tick: float, raw_near: bool, raw_pts: int, raw_clr: tuple[float, float, float], pts: np.ndarray):
        near_f, pts_f, clr_f = nav._filter_live_stereo_safety(
            raw_near=raw_near, raw_pts=raw_pts, raw_clr=raw_clr, tick=tick,
            pts_eff=pts, r_ob=r_ob, left_img=img_l, right_img=img_r,
            stop_hw=0.35, scale=1.0,
        )
        with nav._state_lock:
            nav._near = near_f
            nav._near_pts = pts_f
            nav._clearance = clr_f
        return near_f, pts_f, clr_f

    # 帧 1：0.16 m 近障 -> 0 ms 单帧即停 + 产出诊断样本
    n1, p1, c1 = _step_filter(107.24, True, 4832, (0.16, 2.80, 0.22), pts_hit)
    assert n1 is True and p1 == 4832 and c1[0] == pytest.approx(0.16)
    diag_list = nav.status()["near_obstacle_diag"]
    assert len(diag_list) == 1
    d0 = diag_list[0]
    assert d0["raw_near"] is True and d0["raw_pts"] == 4832
    assert d0["lr_ok"] is True and d0["lr_ncc"] > 0.9
    assert d0["sub_25cm_frac"] == pytest.approx(1.0)
    assert "z_p05_p50_p95" in d0 and "h_p05_p50_p95" in d0 and "head_pitch_deg" in d0

    # 帧 2：1 帧瞬间跳到 2.80 m（0 点）-> 维持近障不松手（消灭 1 帧重启短步）
    n2, _p2, c2 = _step_filter(107.30, False, 0, (2.80, 2.80, 2.22), pts_empty)
    assert n2 is True and c2[0] <= 0.16

    # 帧 3：立刻又回到 0.16 m（1039 点）-> 清空计数归零，继续停住
    n3, p3, c3 = _step_filter(107.38, True, 1039, (0.16, 0.17, 2.09), pts_hit)
    assert n3 is True and p3 == 1039 and c3[0] == pytest.approx(0.16)

    # 帧 4-5：前 2 帧清空仍保守保持；帧 6（连续第 3 帧清空）平滑解除
    n4, _, _ = _step_filter(107.44, False, 0, (2.80, 2.80, 2.80), pts_empty)
    n5, _, _ = _step_filter(107.50, False, 0, (2.80, 2.80, 2.80), pts_empty)
    n6, p6, c6 = _step_filter(107.56, False, 0, (2.80, 2.80, 2.80), pts_empty)
    assert n4 is True and n5 is True
    assert n6 is False and p6 == 0 and c6[0] == pytest.approx(2.80)


def test_arrival_tracker_separates_map_correction_jump_from_odometry_and_preserves_quiet_osc():
    """回归实机检查问题 3（静止时回环地图修正跳变 ~17-21 cm 夸大停车统计）：
    1) map_shift_rev 递增伴随的地图坐标跳变记入 first_tol_map_correction_m，绝不夸大 first_tol_to_settled_m
       或 first_tol_odometry_m，也不误报 pose_moving，且同步平移滑窗保证静默 OSC 正常确认到达；
    2) 即使未递增 map_shift_rev，单拍大步跳变（>= 4 cm）而里程几乎无增量（< 5 mm）同样归为地图修正。"""
    tr = ArrivalConfirmationTracker(unconfirmed_timeout_s=2.0)
    fb_zero = MotionFeedbackSample(
        available=True, horizontal_speed_mps=0.0, grounded=True, last_explicit_zero_vel_at_s=10.00
    )
    fb_quiet = MotionFeedbackSample(
        available=False, reason="velocity_feedback_quiet",
        horizontal_feedback_confirmed=True, grounded=True, last_explicit_zero_vel_at_s=10.00,
    )

    # t=10.00 -> 10.06：真实物理微小收步 +2 cm（里程同步 +0.02 m）
    tr.update(
        now_s=10.00, goal_id=31, in_goal_tol=True, axes_zero=True, feedback=fb_zero,
        pose_xy_m=(0.00, 0.00), pose_at_s=10.00, pose_stale=False,
        grounded=True, falling=False, airborne=False, odometry_m=76.90, map_shift_rev=0,
    )
    tr.update(
        now_s=10.06, goal_id=31, in_goal_tol=True, axes_zero=True, feedback=fb_zero,
        pose_xy_m=(0.02, 0.00), pose_at_s=10.06, pose_stale=False,
        grounded=True, falling=False, airborne=False, odometry_m=76.92, map_shift_rev=0,
    )
    # t=10.12：完全静止（里程 76.92 不变），回环修正把地图坐标拉移 (+0.18, +0.06) ≈ 18.97 cm
    res_shift = tr.update(
        now_s=10.12, goal_id=31, in_goal_tol=True, axes_zero=True, feedback=fb_zero,
        pose_xy_m=(0.20, 0.06), pose_at_s=10.12, pose_stale=False,
        grounded=True, falling=False, airborne=False, odometry_m=76.92, map_shift_rev=1,
    )
    assert res_shift.reason != "pose_moving"
    # t=10.18：再次出现未递增 map_shift_rev 的 17.3 cm 坐标跳变且里程增量为 0，同样按地图修正剥离
    res_shift2 = tr.update(
        now_s=10.18, goal_id=31, in_goal_tol=True, axes_zero=True, feedback=fb_zero,
        pose_xy_m=(0.373, 0.06), pose_at_s=10.18, pose_stale=False,
        grounded=True, falling=False, airborne=False, odometry_m=76.92, map_shift_rev=1,
    )
    assert res_shift2.reason != "pose_moving"

    # t=10.26..10.50：静默 OSC 下继续静止，必须顺利确认 arrived 且停车物理距离不被夸大
    res_final = None
    for tk in (10.26, 10.34, 10.42, 10.50):
        res_final = tr.update(
            now_s=tk, goal_id=31, in_goal_tol=True, axes_zero=True, feedback=fb_quiet,
            pose_xy_m=(0.373, 0.06), pose_at_s=tk, pose_stale=False,
            grounded=True, falling=False, airborne=False, odometry_m=76.92, map_shift_rev=1,
        )
        if res_final.status == "arrived":
            break
    assert res_final is not None and res_final.status == "arrived"
    assert res_final.first_tol_to_settled_m is not None and res_final.first_tol_to_settled_m <= 0.025
    assert res_final.first_tol_odometry_m == pytest.approx(0.02, abs=0.005)
    expected_map_corr = math.hypot(0.18, 0.06) + 0.173
    assert res_final.first_tol_map_correction_m == pytest.approx(expected_map_corr, abs=0.005)


def test_unified_locomotion_clears_active_goal_id_after_arrival_confirmed(tmp_path):
    """回归实机检查附带问题：目标到达确认后 locomotion.active_goal_id 必须归零，不再滞留旧 goal_id。"""
    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)
    svc.set_navmesh_locomotion_mode("unified")

    confirm_calls: list[dict[str, Any]] = []
    stop_calls: list[dict[str, Any]] = []
    now_t = [50.0]

    class _FakeNav:
        running = True

        def locomotion_snapshot(self):
            t = now_t[0]
            return NavLocomotionSnapshot(
                snapshot_at_s=t, valid_until_s=t + 1.0, running=True,
                goal_id=7, goal_kind="goto", mode="goto", state="following",
                remaining_path_m=0.08, direct_goal_dist_m=0.08, in_goal_tol=True,
                clearance_m=(2.5, 2.5, 2.5), translation_allowed=True,
                pose_xy_m=(1.0, 2.0), pose_theta_rad=0.0, pose_at_s=t,
                pose_stale=False, stereo_stale=False, grounded=True,
                odometry_m=12.34, map_shift_rev=0,
            )

        def confirm_goal_arrived(self, goal_id: int, **kwargs):
            confirm_calls.append({"goal_id": goal_id, **kwargs})
            return True

        def confirm_goal_unconfirmed(self, goal_id: int, **kwargs):
            return True

        def report_turn_no_progress(self, goal_id: int, **kwargs):
            return True

    nav_fake = _FakeNav()
    svc.navmesh = nav_fake  # type: ignore[assignment]
    svc._unified_nav_snapshot = nav_fake.locomotion_snapshot()
    svc._notify_ardy_walk_stopped = (  # type: ignore[method-assign]
        lambda *, clear_style=False, axes_zeroed=False: stop_calls.append(
            {"clear_style": clear_style, "axes_zeroed": axes_zeroed}
        )
    )
    svc._sample_motion_feedback_perf = lambda now_s: MotionFeedbackSample(  # type: ignore[method-assign]
        available=True, horizontal_speed_mps=0.0, grounded=True, last_explicit_zero_vel_at_s=50.0,
    )

    for dt in (0.0, 0.12, 0.24, 0.36):
        now_t[0] = 50.0 + dt
        svc._step_unified_locomotion(now_perf=now_t[0])
        if confirm_calls:
            break

    assert len(confirm_calls) == 1
    assert confirm_calls[0]["goal_id"] == 7
    assert "first_tol_odometry_m" in confirm_calls[0]
    assert "first_tol_map_correction_m" in confirm_calls[0]
    assert svc.navmesh_locomotion_status()["active_goal_id"] == 0
    assert any(c["clear_style"] and c["axes_zeroed"] for c in stop_calls)


def test_self_hand_and_forearm_culling_removes_hands_without_blinding_real_walls():
    """自身手部/前臂点云剔除验收：
    1) 无论头显偏航/低头与双目基线偏移（0.126 m），OpenVR 手柄位姿都能精确投影到左眼 base 系；
    2) 眼前抬手（0.22-0.42 m）与前臂点云全部剔除，不再误触发 near_obstacle / 压低前方净空；
    3) 即使手举在前方，0.55 m 处的真实墙面点云仍完好保留，近障急停 0 ms 照常触发；
    4) 超出合理臂长（>1.25 m）的异常飞点手柄会被自动忽略；
    5) OpenVRSensors.self_hand_capsules() 复用本拍 _poses（0 次额外 OpenVR IPC）且跳过非手柄追踪器。"""
    from neko_anyadance_body.backend.nav_online import (
        OpenVRSensors,
        build_self_hand_capsules_from_poses,
        clip_self_hand_points,
        local_clearance,
        near_obstacle,
    )

    # 1) 头显朝向 +90° 左转（OpenVR 绕 +Y 转 +90°：前向变为 -X），头显位于 (1.0, 1.50, 2.0)
    c90, s90 = 0.0, 1.0
    r_hmd = np.array([[c90, 0.0, s90], [0.0, 1.0, 0.0], [-s90, 0.0, c90]], dtype=np.float64)
    p_hmd = np.array([1.0, 1.50, 2.0], dtype=np.float64)
    # 右手抬在眼前正前方 0.35 m（沿 -X -> x=0.65）、头显下方 0.12 m（y=1.38）、略偏左 0.063 m（正对左眼，沿 +Z -> z=2.063）
    p_right_hand = np.array([0.65, 1.38, 2.063], dtype=np.float64)
    # 模拟一个追踪异常飞到 2.5 m 外的坏手柄，必须被忽略
    p_glitch = np.array([-1.50, 1.50, 2.0], dtype=np.float64)

    caps = build_self_hand_capsules_from_poses(
        r_hmd,
        p_hmd,
        [(p_right_hand, 2), (p_glitch, 1)],
        baseline_m=0.126,
        hand_radius_m=0.15,
        forearm_radius_m=0.11,
    )
    # 有效手柄生成手掌+前臂 2 个胶囊，飞点手柄被忽略
    assert len(caps) == 2
    a_hand, _b_hand, r_hand = caps[0]
    assert r_hand == pytest.approx(0.15)
    # 正对左眼（baseline/2 = 0.063 m）-> 左眼 base 系下应精确落到 (0.35, 0.0, -0.12)
    assert a_hand[0] == pytest.approx(0.35, abs=1e-4)
    assert a_hand[1] == pytest.approx(0.0, abs=1e-4)
    assert a_hand[2] == pytest.approx(-0.12, abs=1e-4)

    # 2) 在手掌、指尖与前臂胶囊周围撒 300 个近距点云：剔除前必触发 near_obstacle，剔除后完全清空
    rng = np.random.default_rng(42)
    hand_pts = np.asarray(a_hand, dtype=np.float32) + rng.uniform(-0.08, 0.08, size=(180, 3)).astype(np.float32)
    a_fa, b_fa, _ = caps[1]
    t_fa = rng.uniform(0.0, 1.0, size=(120, 1)).astype(np.float32)
    forearm_pts = (
        (1.0 - t_fa) * np.asarray(a_fa, dtype=np.float32)
        + t_fa * np.asarray(b_fa, dtype=np.float32)
        + rng.uniform(-0.05, 0.05, size=(120, 3)).astype(np.float32)
    )
    pts_hand_only = np.vstack([hand_pts, forearm_pts])

    r_ob = np.eye(3, dtype=np.float32)
    near_raw, n_raw = near_obstacle(
        pts_hand_only, r_ob, cam_h=1.50, scale=0.755,
        ahead_m=0.70, half_width_m=0.26, ground_tol_m=0.30, top_m=2.0, min_pts=40,
    )
    assert near_raw is True and n_raw >= 150

    pts_culled, n_culled = clip_self_hand_points(pts_hand_only, caps)
    assert n_culled == len(pts_hand_only)
    assert len(pts_culled) == 0
    near_clean, n_clean = near_obstacle(
        pts_culled, r_ob, cam_h=1.50, scale=0.755,
        ahead_m=0.70, half_width_m=0.26, ground_tol_m=0.30, top_m=2.0, min_pts=40,
    )
    clr_clean = local_clearance(
        pts_culled, r_ob, cam_h=1.50, scale=0.755,
        ground_tol_m=0.30, top_m=2.0, center_half_w_m=0.26,
    )
    assert near_clean is False and n_clean == 0
    assert clr_clean[0] == pytest.approx(2.8)

    # 3) 真实墙面在 0.65 m（追踪米，约 0.49 m 世界米）：即使举着手挡在前面，墙面仍触发 0 ms 近障急停
    ys = np.linspace(-0.25, 0.25, 20, dtype=np.float32)
    zs = np.linspace(-0.80, 0.15, 16, dtype=np.float32)
    yy, zz = np.meshgrid(ys, zs)
    wall_pts = np.column_stack([np.full(yy.size, 0.65, dtype=np.float32), yy.ravel(), zz.ravel()])
    pts_both = np.vstack([pts_hand_only, wall_pts])
    pts_after, n_drop2 = clip_self_hand_points(pts_both, caps)
    assert n_drop2 == len(pts_hand_only)
    near_wall, n_wall = near_obstacle(
        pts_after, r_ob, cam_h=1.50, scale=0.755,
        ahead_m=0.70, half_width_m=0.26, ground_tol_m=0.30, top_m=2.0, min_pts=40,
    )
    assert near_wall is True and n_wall >= 250

    # 4) OpenVRSensors.self_hand_capsules() 复用本拍 _poses，不重调 OpenVR IPC，跳过 FBT 追踪器
    class _Pose:
        def __init__(self, xyz: tuple[float, float, float], valid: bool = True) -> None:
            self.bPoseIsValid = valid
            self.mDeviceToAbsoluteTracking = [
                [1.0, 0.0, 0.0, xyz[0]],
                [0.0, 1.0, 0.0, xyz[1]],
                [0.0, 0.0, 1.0, xyz[2]],
            ]

    class _Sys:
        def __init__(self) -> None:
            self.pose_calls = 0
            self.devs = {0: (1, 0), 1: (2, 1), 2: (2, 2), 3: (3, 0)}  # 3 = FBT tracker

        def getDeviceToAbsoluteTrackingPose(self, *args):
            self.pose_calls += 1

        def isTrackedDeviceConnected(self, i: int) -> bool:
            return i in self.devs

        def getTrackedDeviceClass(self, i: int) -> int:
            return self.devs[i][0]

        def getControllerRoleForTrackedDeviceIndex(self, i: int) -> int:
            return self.devs[i][1]

    s = OpenVRSensors()
    s._vr = SimpleNamespace(
        k_unTrackedDeviceIndex_Hmd=0,
        TrackedDeviceClass_Controller=2,
    )
    s._system = _Sys()
    s.baseline_m = 0.126
    s._poses = [
        _Pose((0.0, 1.50, 0.0), True),        # HMD
        _Pose((-0.15, 1.35, -0.35), True),    # 左手在眼前
        _Pose((0.15, 1.35, -0.35), False),    # 右手姿态无效 -> 跳过
        _Pose((0.0, 0.90, -0.20), True),      # FBT 追踪器 -> 非手柄，跳过
    ]
    caps_ovr_hand_only = s.self_hand_capsules(torso_radius_m=0.0)
    assert s._system.pose_calls == 0
    assert len(caps_ovr_hand_only) == 2
    assert caps_ovr_hand_only[0][0][0] == pytest.approx(0.35, abs=1e-4)

    # 启用默认躯干剔除时：额外附加 1 个严格位于眼平线以下的 torso 胶囊（复用同一份 _poses，仍为 0 次额外 IPC）
    caps_ovr_full = s.self_hand_capsules()
    assert s._system.pose_calls == 0
    assert len(caps_ovr_full) == 3
    assert len(caps_ovr_full[2]) == 4 and caps_ovr_full[2][3] == "torso"


def test_self_torso_culling_filters_lookdown_chest_without_blinding_walls():
    """自身躯干/胸口胶囊剔除验收：
    1) 低头 -12.5° 时双目底沿扫到自身领口/胸口（世界米 0.16-0.21 m，高度 1.30-1.41 m）被完整剔除；
    2) 0.30 m 世界米（0.40 m 追踪米）处的真实矮桌/障碍完好保留，0 ms 触发 near_obstacle；
    3) 角色贴墙（0.20 m 追踪米处眼平以上有连续墙面）时，贴墙护栏自动退避，绝不把贴身实体墙挖空；
    4) 脚部 FBT 追踪器（dy≈1.22 m）不误当髋部，髋部 FBT 追踪器（dy≈0.42 m）0 IPC 自动命中。"""
    from neko_anyadance_body.backend.nav_online import (
        C_BASE,
        OpenVRSensors,
        build_self_hand_capsules_from_poses,
        clip_self_hand_points,
        near_obstacle,
    )

    pitch = math.radians(-12.5)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # OpenVR 绕 +X 向下俯仰 -12.5°
    r_hmd = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    p_hmd = np.array([0.0, 1.483, 0.0], dtype=np.float64)
    p_hip = np.array([0.0, 1.060, 0.05], dtype=np.float64)
    caps = build_self_hand_capsules_from_poses(
        r_hmd, p_hmd, [], baseline_m=0.126, torso_radius_m=0.25, hip_pos=p_hip,
    )
    assert len(caps) == 1 and caps[0][3] == "torso"

    # 把实机 r7_return_origin 复现的低头胸口/领结集群从站立系转到左眼 base 系
    rot_s2b = C_BASE.T @ r_hmd.T
    rng = np.random.default_rng(7)
    chest_stand = np.column_stack([
        rng.uniform(-0.08, 0.08, 70),        # 左右 ±8 cm
        rng.uniform(1.26, 1.40, 70),         # 领口/上胸高度（眼下 8-22 cm）
        -rng.uniform(0.18, 0.25, 70),        # 眼前 0.18-0.25 m（追踪米 ≈ 0.14-0.19 m 世界米）
    ])
    chest_base = ((chest_stand - p_hmd) @ rot_s2b.T).astype(np.float32)
    chest_base[:, 1] -= np.float32(0.063)

    # r_ob: 从 HMD base 系转到世界水平朝向（绕 +Y 反向抵消 -12.5° 俯仰）
    r_ob = (C_BASE.T @ r_hmd @ C_BASE).astype(np.float32)
    near_raw, n_raw = near_obstacle(
        chest_base, r_ob, cam_h=1.483, scale=0.755,
        ahead_m=0.70, half_width_m=0.26, ground_tol_m=0.30, top_m=2.0, min_pts=40,
    )
    assert near_raw is True and n_raw >= 50

    pts_clean, n_drop = clip_self_hand_points(chest_base, caps)
    assert n_drop >= 60
    near_after, _ = near_obstacle(
        pts_clean, r_ob, cam_h=1.483, scale=0.755,
        ahead_m=0.70, half_width_m=0.26, ground_tol_m=0.30, top_m=2.0, min_pts=40,
    )
    assert near_after is False

    # 2) 真实 0.30 m 世界米（~0.40 m 追踪米）处低矮障碍完全保留
    desk_stand = np.column_stack([
        rng.uniform(-0.18, 0.18, 80),
        rng.uniform(0.85, 1.25, 80),
        np.full(80, -0.42),
    ])
    desk_base = ((desk_stand - p_hmd) @ rot_s2b.T).astype(np.float32)
    desk_base[:, 1] -= np.float32(0.063)
    pts_desk, n_desk_drop = clip_self_hand_points(desk_base, caps)
    assert n_desk_drop == 0 and len(pts_desk) == len(desk_base)
    near_desk, n_desk = near_obstacle(
        pts_desk, r_ob, cam_h=1.483, scale=0.755,
        ahead_m=0.70, half_width_m=0.26, ground_tol_m=0.30, top_m=2.0, min_pts=40,
    )
    assert near_desk is True and n_desk >= 60

    # 3) 角色贴墙（0.20 m 追踪米处整面垂直墙覆盖眼平与胸口）-> 贴墙护栏放行，完整保留墙面
    yy_w, zz_w = np.meshgrid(np.linspace(-0.25, 0.25, 16), np.linspace(-0.55, 0.25, 16))
    wall_base = np.column_stack([
        np.full(yy_w.size, 0.20, dtype=np.float32),
        yy_w.ravel().astype(np.float32),
        zz_w.ravel().astype(np.float32),
    ])
    caps_lvl = build_self_hand_capsules_from_poses(
        np.eye(3), p_hmd, [], baseline_m=0.126, torso_radius_m=0.25, hip_pos=p_hip,
    )
    pts_wall, n_wall_drop = clip_self_hand_points(wall_base, caps_lvl)
    assert n_wall_drop == 0 and len(pts_wall) == len(wall_base)

    # 4) OpenVRSensors 在无手柄但有髋+双脚追踪器时仍精确选中髋部、忽略脚部，0 额外 IPC
    class _Pose:
        def __init__(self, xyz):
            self.bPoseIsValid = True
            self.mDeviceToAbsoluteTracking = [
                [1.0, 0.0, 0.0, xyz[0]],
                [0.0, 1.0, 0.0, xyz[1]],
                [0.0, 0.0, 1.0, xyz[2]],
            ]

    class _Sys:
        def __init__(self):
            self.pose_calls = 0
            self.devs = {0: 1, 3: 3, 4: 3, 5: 3}

        def getDeviceToAbsoluteTrackingPose(self, *a):
            self.pose_calls += 1

        def isTrackedDeviceConnected(self, i):
            return i in self.devs

        def getTrackedDeviceClass(self, i):
            return self.devs[i]

        def getControllerRoleForTrackedDeviceIndex(self, i):
            return 0

    s = OpenVRSensors()
    s._vr = SimpleNamespace(
        k_unTrackedDeviceIndex_Hmd=0,
        TrackedDeviceClass_Controller=2,
        TrackedDeviceClass_GenericTracker=3,
    )
    s._system = _Sys()
    s.baseline_m = 0.126
    s._poses = [
        _Pose((0.0, 1.483, 0.0)),   # 0: HMD
        _Pose((0.0, 0.0, 0.0)),     # 1: unused
        _Pose((0.0, 0.0, 0.0)),     # 2: unused
        _Pose((0.0, 1.060, 0.05)),  # 3: hip (dy=0.423 m)
        _Pose((-0.1, 0.260, 0.0)),  # 4: left foot (dy=1.223 m -> ignore)
        _Pose((0.1, 0.260, 0.0)),   # 5: right foot (dy=1.223 m -> ignore)
    ]
    caps_s = s.self_hand_capsules()
    assert s._system.pose_calls == 0
    assert len(caps_s) == 1 and caps_s[0][3] == "torso"
    # 髋部下延 0.14 m -> y=0.920 m，距眼 1.483 m 为 -0.563 m（若误选脚部则会落到 -1.36 m）
    assert caps_s[0][1][2] == pytest.approx(-0.563, abs=0.02)


def test_long_walk_routine_map_refresh_preserves_path_id_and_real_detour_branches_seamlessly():
    """回归长距离行走一瘸一拐根因：
    1) NavSession.apply() 在同目标常规 SLAM 地图刷新且未来 3.6 m 路线重合（<=0.28 m）时，
       必须保留原 follower.path_id（同时更新最新路点），杜绝每 0.4 s 误触 ARDY path_replanned 步中强切；
    2) 新障碍导致 A* 绕行 >0.28 m 或显式新 goto（_gen 递增）时，必须分配新 path_id 立即改道；
    3) 即便真正触发 walking->walking 改道，ARDY 也优先等待精确 branch_frame（<=0.40 s）无缝接力。"""
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
    )
    from neko_anyadance_body.backend.nav_follow import FollowConfig, PathFollower
    from neko_anyadance_body.backend.nav_mapping import (
        KeyframeGridMapper,
        NavSession,
        _paths_equivalent_ahead,
    )
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig

    # 1) NavSession.apply path_id 稳定性验证
    sess = NavSession(KeyframeGridMapper())
    sess._gen = 3
    sess._applied_gen = 3
    sess.mode = "goto"
    f0 = PathFollower([(0.0, 0.0), (2.0, 0.0), (4.0, 0.0), (6.0, 0.0)], FollowConfig())
    f0._progress = 1.2
    sess.follower = f0
    pid0 = f0.path_id

    # 常规建图刷新：起点随行进推进到 x=1.3 m，横向仅抖动 8 cm，同终点 -> 必须沿用 pid0
    f_routine = PathFollower([(1.3, 0.06), (3.0, 0.08), (4.5, -0.04), (6.02, 0.03)], FollowConfig())
    assert f_routine.path_id != pid0
    assert _paths_equivalent_ahead(f0, f_routine) is True
    sess.apply({"ng": None, "gen": 3, "mode": "goto", "anchor": (0, (6.0, 0.0)), "follower": f_routine, "contract": None, "info": {}})
    assert sess.follower is f_routine
    assert sess.follower.path_id == pid0

    # 真正绕障改道：前方出现新障碍，路径侧绕 0.85 m -> 必须保留新 path_id！
    f_detour = PathFollower([(1.5, 0.0), (2.8, 0.85), (4.5, 0.70), (6.0, 0.0)], FollowConfig())
    assert _paths_equivalent_ahead(f_routine, f_detour) is False
    sess.apply({"ng": None, "gen": 3, "mode": "goto", "anchor": (0, (6.0, 0.0)), "follower": f_detour, "contract": None, "info": {}})
    assert sess.follower.path_id != pid0
    pid_detour = sess.follower.path_id

    # 显式新 goto（_gen 递增）：即便路径重合也必须分配新 path_id
    sess._gen = 4
    f_new_goal = PathFollower([(1.5, 0.0), (2.8, 0.85), (4.5, 0.70), (6.0, 0.0)], FollowConfig())
    sess.apply({"ng": None, "gen": 4, "mode": "goto", "anchor": (0, (6.0, 0.0)), "follower": f_new_goal, "contract": None, "info": {}})
    assert sess.follower.path_id != pid_detour

    # 2) walking -> walking 真正改道时，提前 0.25 s 返回的推理必须排程在精确 branch_frame 接缝（不硬切）
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    def _walk_pose():
        return {
            "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
            "root_positions": [[0.0, 0.96, 0.06 * i] for i in range(40)],
            "root_heading": [0.0 for _ in range(40)],
            "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
        }

    class _DetourClient:
        def __init__(self) -> None:
            self.seq = 0

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True}

        def step(self, payload, timeout_s=None):
            self.seq += 1
            return {
                "ok": True, "seq": self.seq, "fps": 20.0, "frames": 40,
                "generation_ms": 260.0, "branch_frame": payload.get("branch_frame"),
                "pose": _walk_pose(),
            }

    now = [100.0]
    ctx = [MotionContext(
        v_fwd_mps=1.20, nav_mode="walking", navigation=True,
        path_target={
            "goal_id": 10, "path_id": 100,
            "points_local": ((0.0, 0.0), (1.8, 0.0), (3.6, 0.0)),
            "remaining_m": 6.0, "reaches_goal": False, "cruise_speed_mps": 1.25,
        },
    )]
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(),
        SafetyConfig(),
        client=_DetourClient(),  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    # 模拟第 1 段已稳定运行，EMA 约 300 ms -> lead ≈ 8 帧（0.40 s）
    bridge._gen_ms_ema = 300.0
    now[0] += 0.50
    ctx[0] = MotionContext(
        v_fwd_mps=1.20, nav_mode="walking", navigation=True,
        path_target={
            "goal_id": 10, "path_id": 101,
            "points_local": ((0.0, 0.0), (1.5, -0.7), (3.2, -0.9)),
            "remaining_m": 5.5, "reaches_goal": False, "cruise_speed_mps": 1.25,
        },
    )
    assert bridge.step_once_for_test() is True
    # 推理提前返回（距 branch_frame 尚有 ~0.35 s）：应挂入 _next_chunk 等待精确神经分支帧无缝接力，绝不强切！
    assert bridge._next_chunk is not None
    assert bridge._next_chunk.seamless_seam is True
    assert bridge._next_chunk.cutover_at_elapsed_s is not None


def test_locked_hands_unclasp_on_walk_and_calm_idle():
    """回归实机 r8_long_f1/r8_long_cross 长时间背手不摆臂：
    1) 分支帧双手合拢/背在身后（dLR < 0.24 m 或位于骨盆后方）被 _hands_locked_pose 准确检出；
    2) 起走时自动追加自然摆臂提示词并设 cfg_text=2.0，回平静待机时自动提示放下双手；
    3) 双手已自然垂于体侧时保持原 WALK_STYLE 提示词不变。"""
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
        _hands_locked_pose,
    )
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig
    from neko_anyadance_body.backend.model import neutral_frame

    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    walk_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.05 * i] for i in range(40)],
        "root_heading": [0.0 for _ in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _Client:
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []
            self.seq = 0

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True}

        def step(self, payload, timeout_s=None):
            self.payloads.append(dict(payload))
            self.seq += 1
            return {
                "ok": True, "seq": self.seq, "fps": 20.0, "frames": 40,
                "generation_ms": 120.0, "branch_frame": payload.get("branch_frame"),
                "pose": walk_pose,
            }

    now = [100.0]
    ctx = [MotionContext(v_fwd_mps=0.0, nav_mode="idle")]
    cli = _Client()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(),
        SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None

    # 中性站姿双手自然在体侧 -> 不应判为锁定
    nf = neutral_frame()
    assert _hands_locked_pose(nf, bridge.retargeter) is False

    # 模拟当前待机段处于背手合掌姿态（双手位于骨盆后方 +Z，间距 4 cm）
    cur = bridge._current_chunk
    assert cur is not None
    for fr in cur.frames:
        hp = fr.devices["hip"].position
        fr.devices["left_controller"].position = (hp[0] - 0.02, hp[1] - 0.25, hp[2] + 0.14)
        fr.devices["right_controller"].position = (hp[0] + 0.02, hp[1] - 0.25, hp[2] + 0.14)
    assert _hands_locked_pose(cur.frames[0], bridge.retargeter) is True

    # 1) 从背手姿态起走（含仅 4 帧历史前几帧背手、末帧刚开始放开）-> 必须前置放下双手并摆臂且 cfg_text=2.0
    now[0] += 0.30
    ctx[0] = MotionContext(
        v_fwd_mps=1.20, nav_mode="walking", navigation=True, mood="curious",
        path_target={
            "goal_id": 1, "path_id": 1,
            "points_local": ((0.0, 0.0), (1.8, 0.0), (3.6, 0.0)),
            "remaining_m": 5.0, "reaches_goal": False, "cruise_speed_mps": 1.25,
        },
    )
    assert bridge.step_once_for_test() is True
    p_walk = cli.payloads[-1]
    assert "lowers their hands to their sides" in p_walk["prompt"]
    assert "swinging their arms" in p_walk["prompt"]
    assert p_walk.get("cfg_text") == pytest.approx(2.0)

    # 2) 背手姿态在平静待机续段时 -> 提示放下双手
    cur2 = bridge._current_chunk
    assert cur2 is not None
    cur2.regime = "idle"
    cur2.is_living_idle = True
    for fr in cur2.frames:
        hp = fr.devices["hip"].position
        fr.devices["left_controller"].position = (hp[0] - 0.02, hp[1] - 0.25, hp[2] + 0.14)
        fr.devices["right_controller"].position = (hp[0] + 0.02, hp[1] - 0.25, hp[2] + 0.14)
    ctx[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle")
    now[0] += 1.40
    bridge._next_chunk = None
    assert bridge.step_once_for_test() is True
    assert "lowers their hands" in cli.payloads[-1]["prompt"]


def test_curve_yaw_overshoot_retry_turn_takeover_and_turn_tail_exhausted():
    """回归实机 r8_long_cross 中段过转甩头与原地转尾段卡顿：
    1) 弯道段出现 -72° 剧烈甩头（>170 deg/s 或 >35° 航向误差）时，chase_runaway 立即拦截并退回直行提示词重采样；
    2) notify_turn_takeover() 在切入原地转向的 0 ms 撤销旧 walking path_chase 偏航过户且保留本目标行走风格；
    3) turning 段前半段转完进入静止尾帧（turn_tail_exhausted）立即续转，不再原地干等 0.6–1.1 s；
    4) turning -> walking 切起步立即激活（不额外空等 150 ms）。"""
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
        _pose_chase_yaw_metrics,
    )
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig

    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    def _pose_with_hdg(hdg_fn):
        return {
            "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
            "root_positions": [[0.0, 0.96, 0.06 * i] for i in range(40)],
            "root_heading": [float(hdg_fn(i)) for i in range(40)],
            "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
        }

    # 1) 弯道甩头坏种子被 _pose_chase_yaw_metrics 与 chase_runaway 拦截重试
    bad_pose = _pose_with_hdg(lambda i: math.radians(-72.0 * min(1.0, i / 7.0)))
    good_pose = _pose_with_hdg(lambda i: math.radians(-34.0 * (i / 39.0)))
    wps_sample = [{"frame": 15, "forward": 1.0, "right": 0.25, "heading_delta": math.radians(-14.0)},
                  {"frame": 39, "forward": 2.2, "right": 1.2, "heading_delta": math.radians(-35.0)}]
    act_b, tgt_b, max_b, rate_b, peak_b = _pose_chase_yaw_metrics(bad_pose, wps_sample, fps=20.0)
    assert rate_b > 170.0 and peak_b > abs(tgt_b) + 32.0 and max_b > 38.0
    act_g, tgt_g, max_g, rate_g, peak_g = _pose_chase_yaw_metrics(good_pose, wps_sample, fps=20.0)
    assert rate_g < 60.0 and max_g < 10.0 and peak_g <= abs(tgt_g) + 5.0

    class _OvershootClient:
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []
            self.seq = 0
            self.calls_in_bend = 0

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True}

        def step(self, payload, timeout_s=None):
            self.payloads.append(dict(payload))
            self.seq += 1
            if "bend" in str(payload.get("prompt", "")):
                self.calls_in_bend += 1
                pose = bad_pose
            else:
                pose = good_pose
            return {
                "ok": True, "seq": self.seq, "fps": 20.0, "frames": 40,
                "generation_ms": 120.0, "branch_frame": payload.get("branch_frame"),
                "pose": pose,
            }

    now = [200.0]
    # 右拐 > 32° 触发 curve_right 提示词
    right_bend_pt = {
        "goal_id": 7, "path_id": 20,
        "points_local": ((0.0, 0.0), (0.8, 0.15), (1.6, 0.65), (2.2, 1.40)),
        "remaining_m": 3.0, "reaches_goal": False, "cruise_speed_mps": 1.30,
    }
    ctx = [MotionContext(v_fwd_mps=1.25, nav_mode="walking", navigation=True, mood="curious", path_target=right_bend_pt)]
    cli = _OvershootClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(),
        SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    # 首段因 do_reset=True 跳过 runaway；先建立一段基础行走，再测第二段弯道过转拦截
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    saved_style = bridge._active_walk_style_prompt
    assert saved_style is not None

    now[0] += 1.25
    assert bridge.step_once_for_test() is True
    # 弯道坏种子触发 1 次重试，重试退回直行风格并强制 waypoint_heading=True
    assert cli.calls_in_bend >= 1
    assert "bend" not in cli.payloads[-1]["prompt"]
    assert cli.payloads[-1]["waypoint_heading"] is True

    # 2) notify_turn_takeover() 0 ms 撤销 path_chase 偏航过户、保留行走风格、且绝不递增 _turn_generation 误杀在途转身段
    cur = bridge._current_chunk
    assert cur is not None and cur.regime == "walking"
    cur.path_chase = True
    cur.frame_anchors = [(math.radians(-4.0 * i), (0.0, 0.0)) for i in range(40)]
    bridge._last_emitted_align_theta = 0.0
    tgen_before = bridge._turn_generation
    wgen_before = bridge._walk_generation
    bridge.notify_turn_takeover()
    assert cur.drive_revoked is True
    assert bridge._active_walk_style_prompt == saved_style
    assert bridge._walk_generation == wgen_before + 1
    assert bridge._turn_generation == tgen_before
    now[0] += 0.10
    fr_after = bridge.latest_frame()
    assert fr_after is not None and abs(float(getattr(fr_after, "yaw_handoff_rad", 0.0))) < 1e-9

    # 2b) 退出原地转向等待 walking 段期间，LocomotionController 必须发 halt_turn=True 刹停调度器惯性过转
    ctrl_ht = LocomotionController(mode="unified")
    dec_ht = ctrl_ht.step(
        NavLocomotionSnapshot(
            snapshot_at_s=10.0, valid_until_s=10.5, running=True,
            goal_id=1, goal_kind="goto", path_id=1, mode="goto", state="following",
            remaining_path_m=2.0, direct_goal_dist_m=2.0, in_goal_tol=False,
            desired_forward_axis=0.5, desired_speed_mps=1.1, lookahead_err_rad=math.radians(8.0),
            clearance_m=(2.5, 2.5, 2.5), translation_allowed=True,
            pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=10.0,
            pose_stale=False, stereo_stale=False, grounded=True,
        ),
        ArdyMotionSample(active=True, regime="turning", chunk_valid=True),
        MotionFeedbackSample(available=True, horizontal_speed_mps=0.0, grounded=True),
        SchedulerHeadingSample(turning=True, yaw_deg=0.0, target_yaw_deg=-25.0),
        now_s=10.0,
    )
    assert dec_ht.phase == "hold_stop" and dec_ht.halt_turn is True

    # 3) turning 段进入静止尾帧（turn_tail_exhausted）时，无需等到 prefetch_lead 即刻生成续转段
    cur.regime = "turning"
    cur.drive_revoked = False
    cur.path_chase = False
    cur.started_at = now[0] - 0.80  # elapsed=0.80s, rem=1.20s > prefetch_lead(0.90s)
    # 前 16 帧（0.80s）转了 36°，后 24 帧完全静止
    cur.frame_anchors = [(math.radians(min(36.0, 2.25 * i)), (0.0, 0.0)) for i in range(40)]
    bridge._next_chunk = None
    bridge._urgent_cutover = False
    ctx[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=1.10, nav_mode="turning", navigation=True)
    n_before = len(cli.payloads)
    assert bridge.step_once_for_test() is True
    assert len(cli.payloads) > n_before

    # 4) turning -> walking 切起步仍优先保留精确 branch_frame 接缝（<=0.15 s 时进 _next_chunk，>0.15 s 立即激活）
    cur_t = bridge._current_chunk
    assert cur_t is not None
    cur_t.regime = "turning"
    cur_t.started_at = now[0] - 0.50
    bridge._next_chunk = None
    bridge._gen_ms_ema = 320.0
    ctx[0] = MotionContext(
        v_fwd_mps=1.20, nav_mode="walking", navigation=True, mood="curious",
        path_target={
            "goal_id": 7, "path_id": 21,
            "points_local": ((0.0, 0.0), (1.8, 0.0), (3.6, 0.0)),
            "remaining_m": 4.0, "reaches_goal": False, "cruise_speed_mps": 1.25,
        },
    )
    assert bridge.step_once_for_test() is True
    assert bridge._current_chunk is not None and bridge._current_chunk.regime == "walking"


def test_recovery_turn_keeps_turn_gen_and_turn_unclasp_and_trim_floor() -> None:
    """回归：
    1) recovery_turn 触发 notify_hard_stop(keep_turning=True) 时不递增 _turn_generation，不误杀在途转身；
    2) 背手态进入 ordinary_turn 时主动下发放下双手再转身提示词（显式 LLM 提示词仍优先）；
    3) 原地转身裁静态前摇后至少保留 0.85 s 播放缓冲，杜绝 buf_s=0.00 断粮。"""
    import math
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
    )
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig

    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    idle_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.0] for _ in range(40)],
        "root_heading": [0.0 for _ in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    # 构造晚启转身（前 34 帧静止、后 6 帧右转 72°）验证 turn_trim_s 至少保留 0.85 s 播放缓冲
    late_turn_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.0] for _ in range(40)],
        "root_heading": [0.0 if f < 34 else math.radians(-12.0 * (f - 33)) for f in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _TurnStubClient:
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []
            self.seq = 0

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True}

        def step(self, payload, timeout_s=None):
            self.payloads.append(dict(payload))
            self.seq += 1
            pose = late_turn_pose if "turns around" in str(payload.get("prompt", "")) else idle_pose
            return {
                "ok": True,
                "seq": self.seq,
                "fps": 20.0,
                "frames": 40,
                "generation_ms": 120.0,
                "branch_frame": payload.get("branch_frame"),
                "pose": pose,
            }

    now = [300.0]
    ctx = [MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=True)]
    cli = _TurnStubClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(),
        SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    cur_idle = bridge._current_chunk
    assert cur_idle is not None
    # 把当前待机段的双手摆成紧贴背后（dLR = 0.04 m, z > hip_z）
    for fr in cur_idle.frames:
        hx, hy, hz = fr.devices["hip"].position
        fr.devices["left_controller"].position = (hx - 0.02, hy - 0.10, hz + 0.18)
        fr.devices["right_controller"].position = (hx + 0.02, hy - 0.10, hz + 0.18)

    # 1) 背手态进入普通原地右转 -> 必须下发放下双手转身提示词，且裁前摇后保留 >= 0.85 s 缓冲
    now[0] += 0.25
    ctx[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=-1.10, nav_mode="turning", navigation=True)
    assert bridge.step_once_for_test() is True
    turn_payloads = [p for p in cli.payloads if "turns around" in str(p.get("prompt", ""))]
    assert turn_payloads
    assert "turns around to the right with arms at their sides" in turn_payloads[-1]["prompt"]
    cur_turn = bridge._current_chunk
    assert cur_turn is not None and cur_turn.regime == "turning"
    assert cur_turn.duration_s - cur_turn.start_offset_s >= 0.84

    # 2) notify_hard_stop(keep_turning=True) 绝不递增 _turn_generation 误杀在途转身，keep_turning=False 照常递增
    cur_turn.regime = "walking"
    cur_turn.drive_revoked = False
    tgen0 = bridge._turn_generation
    wgen0 = bridge._walk_generation
    bridge.notify_hard_stop(clear_style=False, keep_turning=True)
    assert bridge._turn_generation == tgen0
    assert bridge._walk_generation == wgen0 + 1
    assert cur_turn.drive_revoked is True

    bridge.notify_hard_stop(clear_style=False, keep_turning=False)
    assert bridge._turn_generation == tgen0 + 1





