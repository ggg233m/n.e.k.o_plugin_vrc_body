"""复现 12 月 28 日的收脚、近障和静止定位修正，全程无需连接设备。"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.ardy_bridge import (
    ArdyMotionBridge, ArdyRuntimeSettings, MotionContext, _MotionChunk,
    _apply_hard_stop_footdown, _plan_hard_stop_footdown, _settled_idle_start_offset_s,
)
from neko_anyadance_body.backend.ardy_footwork import plan_stance_alignment
from neko_anyadance_body.backend.ardy_retarget import (
    ArdyRetargeter, CORE27_NEUTRAL_JOINTS, rotate_frame_yaw,
)
from neko_anyadance_body.backend.locomotion import ArrivalConfirmationTracker, MotionFeedbackSample
from neko_anyadance_body.backend.nav_online import (
    OnlineNavConfig, _stereo_safety, build_self_hand_capsules_from_poses, clip_self_hand_points,
)
from neko_anyadance_body.config import BodyProfile, SafetyConfig
from neko_anyadance_body.model import DeviceState, neutral_frame


# 实机驱动 442066、442088、442140 帧。保留位置与旋转，避免用追踪器高度代替脚底高度。
_STRIDE = {
    "left_foot": ((-0.213254, 0.354434, 0.384807), (-0.375848, -0.023031, -0.016409, 0.92625)),
    "right_foot": ((0.059434, 0.234804, -0.12596), (0.210961, -0.143917, -0.044613, 0.965812)),
    "hip": ((-0.070723, 0.998461, -0.069179), (-0.039831, -0.041562, 0.024868, 0.998032)),
    "hmd": ((-0.071174, 1.45246, -0.032952), (0.077458, -0.196035, 0.018213, 0.977363)),
}
_RAISED = {
    "left_foot": ((-0.115387, 0.214261, -0.144419), (0.263078, -0.137039, -0.048307, 0.95377)),
    "right_foot": ((0.063913, 0.214261, -0.128564), (0.263078, -0.137039, -0.048307, 0.95377)),
    "hip": ((-0.024447, 1.011657, -0.100001), (-0.028178, -0.048501, -0.008675, 0.998388)),
    "hmd": ((-0.035595, 1.467399, -0.005558), (0.062737, -0.196084, 0.000892, 0.978578)),
}
_IDLE = {
    "left_foot": ((-0.193879, 0.244438, -0.177437), (0.009275, -0.137992, 0.007798, 0.990359)),
    "right_foot": ((0.067076, 0.244954, -0.114875), (0.008204, -0.19111, -0.003045, 0.98153)),
    "hip": ((0.020811, 1.050715, -0.328166), (0.006851, -0.123694, 0.00754, 0.992268)),
    "hmd": ((0.010906, 1.480446, -0.271545), (0.0199, -0.169557, 0.015376, 0.985199)),
}
_FEET = ("left_foot", "right_foot")
_MODEL = ArdyRetargeter(BodyProfile(height_m=1.5))


def _frame(data):
    f = neutral_frame()
    for name, (pos, rot) in data.items():
        f.devices[name] = DeviceState(pos, rot)
    return f


def _point(frame, key, toe=False, model=_MODEL):
    # 独立于制动代码，用关节长度和四元数向量旋转重建足底前后端。
    state = frame.devices[key]
    v = -model._fbt_mount_offsets[key].copy()
    if key in _FEET:
        i = 25 if key == "left_foot" else 21
        offset = (CORE27_NEUTRAL_JOINTS[i+1] - CORE27_NEUTRAL_JOINTS[i]) * [-1, 1, -1] * model._scale
        v += offset if toe else (0, offset[1], 0)
    q = np.array(state.rotation[:3])
    return np.array(state.position) + v + 2 * np.cross(q, np.cross(q, v) + state.rotation[3] * v)


def _xz(v):
    return math.hypot(v[0], v[2])


def _chunk(f, contacts):
    return _MotionChunk(seq=5, prompt="", stabilize_mode="walking", fps=20., regime="walking",
                        frames=[f.clone() for _ in range(16)], started_at=1.,
                        contacts_reliable=contacts is not None,
                        foot_contacts=(contacts,) * 16 if contacts is not None else None)


@pytest.mark.parametrize("contacts", [None, (0., 0., 1., 1.), (1., 1., 0., 0.), (1., 1., 1., 1.)])
@pytest.mark.parametrize("yaw", [0., 1.57, -2.9])
def test_cancel_rolls_around_contact_then_steps_under_hip(contacts, yaw):
    frame = rotate_frame_yaw(_frame(_STRIDE), yaw)
    plan = _plan_hard_stop_footdown(_chunk(frame, contacts), 1., 0., pin_support_feet=True)
    assert plan
    assert plan[4] == pytest.approx(.48)
    support = plan[6][0][0]
    toe = _point(frame, support, True)[1] < _point(frame, support)[1]
    last = frame
    for i in range(37):
        f = _apply_hard_stop_footdown(frame, plan, 1. + i / 60.)
        for key in _FEET:
            for tip in (True, False):
                p = _point(f, key, tip)
                assert p[1] > -0.02
                assert np.linalg.norm(p - _point(last, key, tip)) < 0.065
                if i >= 30:
                    assert abs(p[1]) < 0.02
        if i <= 12:
            assert _xz(_point(f, support, toe) - _point(frame, support, toe)) < 0.002
        last = f
    middle = sum(_point(last, k) for k in _FEET) / 2
    assert _xz(middle - _point(last, "hip")) < 0.125
    assert last.devices["left_foot"].rotation != last.devices["right_foot"].rotation
    short = _plan_hard_stop_footdown(_chunk(last, None), 2., 0., pin_support_feet=True)
    assert short[4] == pytest.approx(.24)


def test_trim_ignores_stationary_pitched_toes_and_chooses_actual_plant():
    frames = [_frame(_STRIDE) for _ in range(3)] + [_frame(_RAISED) for _ in range(8)]
    frames.extend(_frame(_IDLE) for _ in range(18))
    chunk = _MotionChunk(seq=2, prompt="", stabilize_mode="idle", fps=20., frames=frames,
                         root_vels=[(1., 0.)] * 3 + [(0., 0.)] * 26)
    assert _settled_idle_start_offset_s(chunk) == pytest.approx(11 / 20)


def test_standing_handoff_respects_foot_contact_and_pelvis():
    bridge = ArdyMotionBridge(ArdyRuntimeSettings(enabled=True), BodyProfile(height_m=1.5),
                              SafetyConfig(), client=object(), context_provider=lambda: MotionContext(),
                              clock=lambda: 2.)
    f = _frame(_STRIDE)
    prev = _chunk(f, None)
    plan = _plan_hard_stop_footdown(prev, 1., 0., pin_support_feet=True)
    assert plan
    landed = _apply_hard_stop_footdown(f, plan, 1.60)
    bridge._last_sampled_frame = landed
    bridge._current_chunk = prev
    bridge._hard_stop_footdown = plan
    bridge._hard_stop_brake = (1., 0., prev.seq)
    idle = _MotionChunk(seq=9, prompt="", stabilize_mode="idle", fps=20.,
                        frames=[_frame(_IDLE) for _ in range(30)])
    with bridge._lock:
        bridge._activate_chunk_locked(idle, 2.)
    start = idle.frames[round(idle.start_offset_s * idle.fps)]
    assert _xz(_point(landed, "hip") - _point(start, "hip")) < 0.10
    for key in _FEET:
        assert _xz(_point(landed, key, True) - _point(start, key, True)) < 0.035
        assert _xz(_point(landed, key) - _point(start, key)) < .005


def test_landing_preserves_planted_heel_but_releases_each_foot_on_lift():
    f = _frame(_STRIDE)
    plan = _plan_hard_stop_footdown(_chunk(f, None), 1., 0., pin_support_feet=True)
    landed = _apply_hard_stop_footdown(f, plan, 1.6)
    start = _frame(_IDLE)
    lifted = start.clone()
    foot = lifted.devices["left_foot"]
    x, y, z = foot.position
    foot.position = x, y + .14, z
    stance = plan_stance_alignment(landed, start, _MODEL)
    out, next_stance = stance.apply([start, lifted], _MODEL, start_index=0)
    following, _ = next_stance.apply([start], _MODEL, start_index=0)
    out += following
    for name in _FEET:
        for toe in (False, True):
            assert _xz(_point(out[0], name, toe) - _point(landed, name, toe)) < .005
    # 左脚离地后完全交还模型，右脚仍保留自己的落点和角度。
    for i in (1, 2):
        assert out[i].devices["left_foot"].rotation == start.devices["left_foot"].rotation
        assert out[i].devices["right_foot"] == out[0].devices["right_foot"]
    assert out[1].devices["left_foot"].position[1] == pytest.approx(y + .14)
    assert start.devices["left_foot"].position[1] == y


@pytest.mark.parametrize("delay", [.05, .18, .30, .48, .60, .95, 1.50])
def test_real_frame_handoff_survives_inference_latency(delay):
    """生产者提前返回也不应打断摆动脚，迟到时不依赖新片段才能落地。"""
    clock = [1.]
    bridge = ArdyMotionBridge(ArdyRuntimeSettings(enabled=True, stale_after_s=2.),
                              BodyProfile(height_m=1.5), SafetyConfig(),
                              client=object(), context_provider=lambda: MotionContext(), clock=lambda: clock[0])
    walk = _chunk(_frame(_STRIDE), (0., 0., 1., 1.))
    walk.root_vels = [(1., 0.)] * len(walk.frames)
    walk.goal_approach = True
    walk.goal_arrive_s = .70
    bridge._current_chunk = walk
    before = bridge.latest_frame()
    bridge.notify_locomotion_stopped(clear_style=True, axes_zeroed=True)
    idle = _MotionChunk(seq=9, prompt="", stabilize_mode="idle", fps=20.,
                        frames=[_frame(_IDLE) for _ in range(60)])
    settled = None
    for i in range(1, 126):
        now = i / 60.
        clock[0] = 1. + now
        if bridge._current_chunk is walk and now >= delay:
            with bridge._lock:
                bridge._activate_chunk_locked(idle, clock[0])
        f = bridge.latest_frame()
        assert f is not None
        assert bridge.sample_root_velocity()[:2] == (0., 0.)
        if i == 30:
            settled = f.clone()
        for key in _FEET:
            p, p0 = _point(f, key, True), _point(before, key, True)
            assert np.linalg.norm(p - p0) < .065
            if now >= .50:
                assert abs(p[1]) < .02
                assert _xz(p - p0) < .005
                for toe in (True, False):
                    assert _xz(_point(f, key, toe) - _point(settled, key, toe)) < .005
        assert _xz(_point(f, "hip") - _point(before, "hip")) < .018
        before = f


def test_next_navigation_idle_inherits_landing_without_accumulating_offsets():
    """下一个原始站姿仍在原来的模型坐标系，连续换段不能再次拉回，也不能重复叠加对齐。"""
    clock = [1.]
    bridge = ArdyMotionBridge(ArdyRuntimeSettings(enabled=True, stale_after_s=2.),
                              BodyProfile(height_m=1.5), SafetyConfig(),
                              client=object(), context_provider=lambda: MotionContext(), clock=lambda: clock[0])
    walk = _chunk(_frame(_STRIDE), None)
    walk.root_vels = [(1., 0.)] * len(walk.frames)
    walk.navigation = True
    bridge._current_chunk = walk
    assert bridge.latest_frame() is not None
    bridge.notify_locomotion_stopped(clear_style=True, axes_zeroed=True)
    clock[0] += .60
    assert bridge.latest_frame() is not None
    reference = None
    for seq in range(6, 10):
        idle = _MotionChunk(seq=seq, prompt="", stabilize_mode="idle", fps=20., navigation=True,
                            seamless_seam=seq > 6, frames=[_frame(_IDLE) for _ in range(24)])
        with bridge._lock:
            bridge._activate_chunk_locked(idle, clock[0])
        clock[0] += 1.15
        f = bridge.latest_frame()
        if reference is None:
            reference = f.clone()
        assert math.dist(f.devices["hmd"].position, reference.devices["hmd"].position) < .001
        for key in (*_FEET, "hip"):
            assert np.linalg.norm(_point(f, key) - _point(reference, key)) < .001
    # 显式动作不应沿用站姿对齐，交还给原始动作。
    gesture = _MotionChunk(seq=10, prompt="wave", stabilize_mode="expressive", fps=20., explicit=True,
                           seamless_seam=True, frames=[_frame(_IDLE) for _ in range(24)])
    with bridge._lock:
        bridge._activate_chunk_locked(gesture, clock[0])
    assert gesture.frames[0].devices["hip"] == _frame(_IDLE).devices["hip"]


def test_new_goal_does_not_replay_cancelled_stride_before_replacement_arrives():
    """换目标时解开抢占窗口，但在新段到来前不能把收好的脚瞬移回旧跨步。"""
    clock = [1.]
    bridge = ArdyMotionBridge(ArdyRuntimeSettings(enabled=True, stale_after_s=2.),
                              BodyProfile(height_m=1.5), SafetyConfig(),
                              client=object(), context_provider=lambda: MotionContext(), clock=lambda: clock[0])
    walk = _chunk(_frame(_STRIDE), None)
    walk.root_vels = [(1., 0.)] * len(walk.frames)
    bridge._current_chunk = walk
    assert bridge.latest_frame() is not None
    bridge.notify_locomotion_stopped(clear_style=True, axes_zeroed=True)
    clock[0] += .55
    landed = bridge.latest_frame()
    bridge.notify_locomotion_resumed()
    clock[0] += .10
    waiting = bridge.latest_frame()
    assert bridge.sample_root_velocity()[:2] == (0., 0.)
    for key in _FEET:
        assert np.linalg.norm(_point(waiting, key, True) - _point(landed, key, True)) < .001
    replacement = _chunk(_frame(_STRIDE), None)
    replacement.seq = 6
    replacement.root_vels = [(1., 0.)] * len(replacement.frames)
    with bridge._lock:
        bridge._activate_chunk_locked(replacement, clock[0])
    first = bridge.latest_frame()
    for key in _FEET:
        assert np.linalg.norm(_point(first, key, True) - _point(landed, key, True)) < .001
    clock[0] += .60
    assert bridge.sample_root_velocity()[0] > .90


def test_hard_stop_recognizes_higher_sole_despite_lower_tracker():
    f = _frame(_STRIDE)
    assert f.devices["right_foot"].position[1] < f.devices["left_foot"].position[1]
    plan = _plan_hard_stop_footdown(_chunk(f, (1., 1., 0., 0.)), 1., 0.)
    assert plan and plan[0] == "right_foot"
    landed = _apply_hard_stop_footdown(f, plan, 1.2)
    heights = [min(_point(landed, k, tip)[1] for tip in (False, True)) for k in _FEET]
    assert abs(heights[0] - heights[1]) < .002
    assert landed.devices["left_foot"] == f.devices["left_foot"]


@pytest.mark.parametrize("height", [1.18, 1.50, 1.85])
def test_sole_offsets_follow_profile_changes(height):
    model = ArdyRetargeter(BodyProfile(height_m=height))
    f = _frame(_STRIDE)
    for dev in f.devices.values():
        dev.position = tuple(v * height / 1.5 for v in dev.position)
    plan = _plan_hard_stop_footdown(_chunk(f, None), 1., 0., pin_support_feet=True, model=model)
    landed = _apply_hard_stop_footdown(f, plan, 1.6, model)
    for name in _FEET:
        for tip in (True, False):
            assert abs(_point(landed, name, tip, model)[1]) < .002


def _plane(x, y, z, width, height, ny, nz):
    yy, zz = np.meshgrid(np.linspace(y-width/2, y+width/2, ny), np.linspace(z-height/2, z+height/2, nz))
    return np.column_stack([np.full(yy.size, x), yy.ravel(), zz.ravel()]).astype(np.float32)


@pytest.mark.parametrize("hand_depth", [.35, .45, .48, .50, .52])
@pytest.mark.parametrize("include_hand", [False, True])
def test_near_protrusion_next_to_hand_survives_culling(hand_depth, include_hand):
    caps = build_self_hand_capsules_from_poses(
        np.eye(3), np.array([0., 1.5, 0.]), [(np.array([.145, 1.2, -hand_depth]), 2)], baseline_m=.126,
    )
    edge = _plane(.56, -.078, -.30, .06, .10, 12, 10)
    hand = _plane(hand_depth, -.208, -.30, .075, .10, 10, 15)
    background = _plane(4., 0., -.30, 3., 2., 45, 35)
    pts = np.vstack([background, edge, hand]) if include_hand else np.vstack([background, edge])
    filtered, removed = clip_self_hand_points(pts, caps)
    near, n, clr, _ = _stereo_safety(filtered, np.eye(3), OnlineNavConfig(), cam_h=1.5, scale=.755,
                                     stop_hw=.26, mirror_clearance=None)
    assert near and n >= len(edge)
    assert clr[0] == pytest.approx(.56 * .755, abs=.002)
    assert removed == (len(hand) if include_hand else 0)


@pytest.mark.parametrize("depth", [.37, .40, .56, .60])
@pytest.mark.parametrize("include_hand", [False, True])
def test_isolated_surface_in_line_with_wrist_is_not_part_of_hand(depth, include_hand):
    caps = build_self_hand_capsules_from_poses(
        np.eye(3), np.array([0., 1.5, 0.]), [(np.array([.145, 1.2, -.48]), 2)], baseline_m=.126,
    )
    edge = _plane(depth, -.208, -.30, .06, .10, 12, 10)
    hand = _plane(.48, -.208, -.30, .075, .10, 10, 15)
    pts = np.vstack([edge, hand]) if include_hand else edge
    filtered, removed = clip_self_hand_points(pts, caps)
    assert removed == (len(hand) if include_hand else 0)
    np.testing.assert_array_equal(filtered, edge)


def test_small_pose_drift_does_not_grow_travel_at_zero_odometry():
    tr = ArrivalConfirmationTracker()
    for i in range(6):
        t = 1.0 + .04 * i
        tr.update(now_s=t, goal_id=11, in_goal_tol=True, axes_zero=True,
                  feedback=MotionFeedbackSample(available=True, horizontal_speed_mps=0., grounded=True),
                  pose_xy_m=(i * .028, 0.), pose_at_s=t, pose_stale=False, grounded=True, falling=False,
                  airborne=False, odometry_m=12., map_shift_rev=0)
    assert tr.travel_after_tol_m == pytest.approx(0.)
    assert tr.odometry_after_tol_m == pytest.approx(0.)
    assert not tr.confirmed  # 统计去偏不能让导航在不稳定定位下直接报到达


def test_missing_odometry_and_reset_do_not_double_count_path():
    tr = ArrivalConfirmationTracker()
    for i, odom in enumerate((3., 3.02, None, 3.06, .01, .03)):
        t = 1. + .04 * i
        tr.update(now_s=t, goal_id=3, in_goal_tol=True, axes_zero=True,
                  feedback=MotionFeedbackSample(available=True, horizontal_speed_mps=.5, grounded=True),
                  pose_xy_m=(i * .02, 0.), pose_at_s=t, pose_stale=False,
                  grounded=True, falling=False, airborne=False, odometry_m=odom)
    assert tr.travel_after_tol_m == pytest.approx(.10)
    assert tr._stats_kwargs()["first_tol_odometry_m"] is None
