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
from neko_anyadance_body.backend.ardy_footwork import (
    plan_in_place_stop, plan_inplace_stop_joint_targets, plan_stance_alignment,
)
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


def test_inplace_stop_joint_targets_match_bone_geometry_and_yaw():
    f0 = _frame(_STRIDE)
    stop = plan_in_place_stop(f0, _MODEL, (0.0, 0.0, 1.0, 1.0))
    wps, jts, settle_f = plan_inplace_stop_joint_targets(stop, f0, f0, _MODEL, frames=40, fps=20.0)
    assert settle_f == 10
    assert [w["frame"] for w in wps] == [10, 24, 39]
    assert all(w["heading_delta"] == 0.0 for w in wps)
    assert len(jts) == 12
    # 同帧脚踝到脚尖的水平距离应精确对齐 Core27 脚骨长度（~0.1607 m），且脚尖在地面附近、脚踝高于脚尖
    by_joint = {j["joint"]: j for j in jts if j["frame"] == settle_f}
    for ankle, toe in (("LeftFoot", "LeftToeBase"), ("RightFoot", "RightToeBase")):
        a, t = by_joint[ankle], by_joint[toe]
        foot_len = math.hypot(t["forward"] - a["forward"], t["right"] - a["right"])
        assert foot_len == pytest.approx(0.1607, abs=0.004)
        assert 0.04 <= a["height"] <= 0.075
        assert -0.02 <= t["height"] <= 0.02
    assert by_joint["LeftFoot"]["right"] < 0.0 < by_joint["RightFoot"]["right"]

    # 旋转整帧 90° 后，局部系下左右脚相对坐标应保持完全不变（旋转不变性）
    f_rot = rotate_frame_yaw(f0, math.pi / 2.0)
    stop_rot = plan_in_place_stop(f_rot, _MODEL, (0.0, 0.0, 1.0, 1.0))
    wps_r, jts_r, _ = plan_inplace_stop_joint_targets(stop_rot, f_rot, f_rot, _MODEL, frames=40, fps=20.0)
    by_joint_r = {j["joint"]: j for j in jts_r if j["frame"] == settle_f}
    for jname in ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"):
        assert by_joint_r[jname]["forward"] == pytest.approx(by_joint[jname]["forward"], abs=0.005)
        assert by_joint_r[jname]["right"] == pytest.approx(by_joint[jname]["right"], abs=0.005)
    assert wps_r[0]["forward"] == pytest.approx(wps[0]["forward"], abs=0.005)
    assert wps_r[0]["right"] == pytest.approx(wps[0]["right"], abs=0.005)


@pytest.mark.parametrize("joint_targets_cap", [True, False])
def test_soft_cancel_sends_joint_targets_only_when_server_supports_it(joint_targets_cap):
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.95, 0.0] for _ in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _Client:
        def __init__(self):
            self.payloads = []

        def health(self, *, timeout_s=None):
            return {
                "ready": True,
                "pcvr_supported": True,
                "pcvr_path_waypoints": True,
                "pcvr_joint_targets": joint_targets_cap,
                "pcvr_root_y": joint_targets_cap,
            }

        def step(self, payload, *, timeout_s=None):
            self.payloads.append(dict(payload))
            return {"ok": True, "seq": len(self.payloads) + 10, "fps": 20.0, "frames": 40, "pose": pose}

        def reset(self, session_id, *, timeout_s=1.5):
            return {"ok": True}

    clock = [10.0]
    ctx = [MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=False)]
    cli = _Client()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, stale_after_s=2.0),
        BodyProfile(height_m=1.5),
        SafetyConfig(),
        client=cli,
        context_provider=lambda: ctx[0],
        clock=lambda: clock[0],
    )
    walk = _chunk(_frame(_STRIDE), (0.0, 0.0, 1.0, 1.0))
    walk.started_at = clock[0] - 0.50
    walk.root_vels = [(1.2, 0.0)] * len(walk.frames)
    walk.frame_anchors = [(0.0, (0.0, 0.0)) for _ in walk.frames]
    bridge._current_chunk = walk
    assert bridge.latest_frame() is not None

    bridge.notify_locomotion_stopped(clear_style=True, axes_zeroed=True)
    clock[0] += 0.10
    assert bridge.step_once_for_test()
    assert len(cli.payloads) == 1
    p = cli.payloads[0]
    if joint_targets_cap:
        assert p["constraint_mode"] == "waypoints"
        assert p["waypoint_heading"] is True
        assert len(p["waypoints_local"]) == 3
        assert all(0.88 <= w["root_y"] <= 0.98 for w in p["waypoints_local"])
        assert p["waypoints_local"][0]["frame"] == 16
        assert len(p["joint_targets"]) == 12
        assert bridge._current_chunk is not None
        assert bridge._current_chunk.min_settle_offset_s == pytest.approx(0.80)
    else:
        assert p["constraint_mode"] == "free"
        assert "joint_targets" not in p
        assert "waypoints_local" not in p


def test_world_scale_aligns_root_velocities_and_chase_waypoints():
    """VRChat 头像 world_scale（如 0.755）必须同时缩放 ARDY 根速度与追目标路点，消除 +32.5% 前拽。"""
    from neko_anyadance_body.backend.ardy_bridge import build_chase_waypoints_local

    # 1) build_chase_waypoints_local 不再把 0.6277 夹死在 0.68，且把巡航速压进源骨架自然步速上限（<=1.65*scale）
    ws_stride = 0.8314 * 0.755
    wps, reaches, peak, _, _ = build_chase_waypoints_local(
        {
            "path_id": 1,
            "points_local": ((0.0, 0.0), (0.6, 0.0), (1.15, -0.10)),
            "remaining_m": 1.16,
            "reaches_goal": True,
            "cruise_speed_mps": 1.35,
        },
        stride_scale=ws_stride,
        cur_speed_mps=1.0,
        is_starting=False,
    )
    assert reaches is True
    assert peak <= 1.65 * ws_stride + 0.02
    assert abs(wps[-1]["forward"] * ws_stride - 1.15) < 0.01
    assert abs(wps[-1]["right"] * ws_stride - (-0.10)) < 0.01

    # 2) ArdyMotionBridge 输出的 root_vels 与 snapshot 随 world_scale 精确等比缩放
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, t * 0.075] for t in range(40)],
        "root_heading": [0.0 for _ in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _WalkClient:
        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True}

        def step(self, payload, *, timeout_s=None):
            return {"ok": True, "seq": 1, "fps": 20.0, "frames": 40, "pose": pose}

    def _run_with_ws(ws: float):
        br = ArdyMotionBridge(
            ArdyRuntimeSettings(enabled=True, living_idle=False),
            BodyProfile(height_m=1.50),
            SafetyConfig(),
            client=_WalkClient(),
            context_provider=lambda: MotionContext(v_fwd_mps=1.0, nav_mode="walking", navigation=True),
            world_scale_provider=lambda: ws,
            clock=lambda: 10.0,
        )
        assert br.step_once_for_test() is True
        assert br.latest_frame() is not None
        assert br._current_chunk is not None and br._current_chunk.root_vels
        vf = sum(v[0] for v in br._current_chunk.root_vels) / len(br._current_chunk.root_vels)
        return vf, br.snapshot()

    v_full, snap_full = _run_with_ws(1.0)
    v_scaled, snap_scaled = _run_with_ws(0.755)
    assert v_full > 1.0
    assert v_scaled == pytest.approx(v_full * 0.755, rel=1e-3)
    assert snap_full["world_scale"] == pytest.approx(1.0)
    assert snap_scaled["world_scale"] == pytest.approx(0.755)
    assert snap_scaled["world_stride_scale"] == pytest.approx(snap_full["world_stride_scale"] * 0.755, abs=1e-3)


def test_scheduler_hmd_pivot_eliminates_off_center_orbit_without_double_pivoting_handoff():
    """偏心卡障转身时 BodyScheduler 以 HMD XZ 为枢轴旋转（0 mm 绕原点甩动），且不对 yaw_handoff 重复补偿。"""
    from neko_anyadance_body.config import PluginConfig
    from neko_anyadance_body.scheduler import BodyScheduler

    now = [100.0]
    sched = BodyScheduler(PluginConfig(), clock=lambda: now[0])
    sched._enabled = True
    sched._state = "idle"

    base = neutral_frame()
    base.devices["hmd"].position = (0.25, 1.46, -0.30)
    base.devices["hip"].position = (0.20, 0.90, -0.25)
    base.devices["left_foot"].position = (0.12, 0.08, -0.25)
    base.devices["right_foot"].position = (0.28, 0.08, -0.25)

    # 1) 主动转向 180°：整个过程 HMD 世界 XZ 严格钉在 (0.25, -0.30)，0 mm 甩弧！
    sched._yaw_target_rad = math.pi
    sched._yaw_speed_dps = 180.0
    sched._yaw_last_tick = now[0]
    for _ in range(32):
        now[0] += 1.0 / 30.0
        sched._output_frame = base.clone()
        sched._advance_yaw(now[0])
        sched._apply_play_space_yaw()
        hx, _, hz = sched._output_frame.devices["hmd"].position
        assert math.hypot(hx - 0.25, hz - (-0.30)) < 1e-6
    assert abs(sched._yaw_rad - math.pi) < 1e-6
    pivot_after_turn = sched._yaw_pivot_offset_xz
    assert math.hypot(*pivot_after_turn) > 0.20

    # 2) 站立静止期间枢轴偏移严格不衰减（0 mm 滑脚）
    for _ in range(20):
        now[0] += 1.0 / 30.0
        sched._output_frame = base.clone()
        sched._advance_yaw(now[0])
        sched._apply_play_space_yaw()
    assert sched._yaw_pivot_offset_xz == pytest.approx(pivot_after_turn)

    # 3) 原子 yaw_handoff_rad 不重复触发枢轴补偿，世界位置 0 mm 跳变
    handoff = math.radians(65.0)
    pre_frame = base.clone()
    sched._output_frame = pre_frame.clone()
    sched._apply_play_space_yaw()
    pre_hmd = sched._output_frame.devices["hmd"].position

    class _HandoffSrc:
        def latest_frame(self):
            fr = rotate_frame_yaw(base, -handoff)
            fr.yaw_handoff_rad = handoff
            return fr

    sched._idle_frame_source = _HandoffSrc()
    sched._sample_idle_relay()
    assert sched._yaw_pivot_offset_xz == pytest.approx(pivot_after_turn)
    sched._output_frame = sched._frame.clone()
    sched._apply_play_space_yaw()
    post_hmd = sched._output_frame.devices["hmd"].position
    assert math.dist(pre_hmd, post_hmd) < 1e-6

    # 4) 迈步行走时枢轴偏移温和回中
    for step_i in range(1, 20):
        now[0] += 1.0 / 30.0
        walk_f = base.clone()
        walk_f.devices["left_foot"].position = (0.12, 0.08, -0.25 + 0.04 * (step_i % 2))
        sched._output_frame = walk_f
        sched._advance_yaw(now[0])
    assert math.hypot(*sched._yaw_pivot_offset_xz) < math.hypot(*pivot_after_turn) - 0.03


def test_explore_mode_unified_controller_and_stable_path_id():
    """explore 模式进入统一控制器（不触发 goto 两阶段到达），前沿沿同走廊前移时保持 path_id 不断步。"""
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample, LocomotionController, NavLocomotionSnapshot, SchedulerHeadingSample,
    )
    from neko_anyadance_body.backend.nav_follow import PathFollower
    from neko_anyadance_body.backend.nav_mapping import NavSession

    ctrl = LocomotionController(mode="unified")
    base_nav = NavLocomotionSnapshot(
        snapshot_at_s=10.0,
        valid_until_s=11.0,
        running=True,
        goal_id=7,
        goal_kind="explore",
        path_id=3,
        mode="explore",
        state="following",
        desired_forward_axis=0.45,
        desired_speed_mps=1.0,
        translation_allowed=True,
        pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0,
        pose_at_s=10.0,
        pose_stale=False,
        stereo_stale=False,
        path_waypoints_usable=True,
    )
    assert base_nav.is_plain_goto() is False
    assert base_nav.is_unified_nav() is True

    ardy_walk = ArdyMotionSample(
        active=True, regime="walking", v_fwd_mps=0.95, v_right_mps=0.0,
        path_chase_active=True, chunk_valid=True, chunk_goal_id=7,
    )
    fb = MotionFeedbackSample(available=True, horizontal_speed_mps=0.8, grounded=True)
    sched = SchedulerHeadingSample(yaw_deg=0.0, target_yaw_deg=0.0, turning=False)

    d_walk = ctrl.step(base_nav, ardy_walk, fb, sched, now_s=10.05)
    assert d_walk.axis_vertical > 0.2
    assert d_walk.arrival_confirmed is False

    # 到达前沿 / frontier_pause：温和停稳，绝不误报 goto arrival_confirmed 或 hard_stop
    nav_fr = NavLocomotionSnapshot(
        **{**base_nav.__dict__, "state": "frontier_reached", "in_goal_tol": True,
           "desired_forward_axis": 0.0, "desired_speed_mps": 0.0, "translation_allowed": False}
    )
    d_fr = ctrl.step(nav_fr, ardy_walk, fb, sched, now_s=10.10)
    assert d_fr.phase == "hold_stop"
    assert d_fr.axis_vertical == 0.0
    assert d_fr.hard_stop is False
    assert d_fr.arrival_confirmed is False
    assert d_fr.arrival_unconfirmed is False

    # NavSession.apply：explore 前沿沿同走廊前移 +1.5 m 时保留 path_id；侧绕 >0.35 m 时分配新 path_id
    sess = NavSession(None)  # type: ignore[arg-type]
    sess.mode = "explore"
    sess._gen = 5
    sess._applied_gen = 5
    f1 = PathFollower([(0.0, 0.0), (1.5, 0.0), (3.0, 0.0)])
    f1.path_id = 42
    sess.follower = f1
    f_adv = PathFollower([(0.4, 0.05), (2.0, 0.08), (4.5, 0.05)])
    f_adv.path_id = 43
    sess.apply({"ng": None, "info": {}, "gen": 5, "mode": "explore", "anchor": None, "follower": f_adv, "contract": None})
    assert sess.follower is f_adv
    assert sess.follower.path_id == 42

    f_detour = PathFollower([(0.4, 0.0), (1.5, 0.90), (3.5, 0.90)])
    f_detour.path_id = 44
    sess.apply({"ng": None, "info": {}, "gen": 5, "mode": "explore", "anchor": None, "follower": f_detour, "contract": None})
    assert sess.follower is f_detour
    assert sess.follower.path_id == 44


def test_curved_path_chase_smooth_yaw_and_retarget_gait_filter():
    """急弯起步不要求 0.4 s 甩出 34°；40 帧弯道步态摆动经零相位平滑后降噪且严格守恒 0° 脚滑。"""
    from neko_anyadance_body.backend.ardy_bridge import build_chase_waypoints_local

    # 1) 起点即 55° 急左弯：首路点 (frame=7) 朝向引导受温和弯道限速约束（<=20°）
    sharp_pts = ((0.0, 0.0), (0.35, -0.50), (0.70, -1.00), (1.05, -1.50), (1.40, -2.00))
    wps, _, _, _, _ = build_chase_waypoints_local(
        {"path_id": 9, "points_local": sharp_pts, "remaining_m": 2.5, "reaches_goal": False, "cruise_speed_mps": 1.1},
        stride_scale=0.6277,
        cur_speed_mps=0.9,
        is_starting=False,
    )
    assert wps and wps[0]["frame"] == 7
    assert 0.0 < wps[0]["heading_delta"] <= math.radians(20.0)

    # 2) 40 帧弯道行走含 ±10° 骨盆步态摆动与中段 14° 尖峰：平滑 align_theta 降峰值角速且端点/世界脚位守恒
    t_len = 40
    t_idx = np.arange(t_len, dtype=np.float64)
    base_curve = np.linspace(0.0, math.radians(32.0), t_len)
    wobble = math.radians(10.0) * np.sin(2.0 * math.pi * t_idx / 10.0)
    wobble[0] = 0.0
    wobble[-1] = 0.0
    spike = np.zeros(t_len, dtype=np.float64)
    spike[18] = math.radians(14.0)
    headings = base_curve + wobble + spike

    rots = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 27, 3, 3)).copy()
    roots = np.zeros((t_len, 3), dtype=np.float64)
    roots[:, 1] = 0.96
    for i in range(t_len):
        c, s = math.cos(headings[i]), math.sin(headings[i])
        rots[i, 0] = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
        if i > 0:
            roots[i, 0] = roots[i - 1, 0] + 0.05 * math.sin(base_curve[i])
            roots[i, 2] = roots[i - 1, 2] + 0.05 * math.cos(base_curve[i])

    ret = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig())
    anchors: list[tuple[float, tuple[float, float]]] = []
    frames = ret.retarget_arrays(
        rots, roots, headings,
        stabilize_mode="walking", preserve_gait=False, out_anchors=anchors,
    )
    smooth_angles = np.asarray([a for a, _ in anchors], dtype=np.float64)
    assert smooth_angles[0] == pytest.approx(headings[0], abs=1e-9)
    assert smooth_angles[-1] == pytest.approx(headings[-1], abs=1e-9)
    raw_peak_step = float(np.max(np.abs(np.diff(headings))))
    smooth_peak_step = float(np.max(np.abs(np.diff(smooth_angles))))
    assert smooth_peak_step < raw_peak_step * 0.55

    # 世界系脚位守恒：把每帧旋转回 +align_theta 应与用原始 headings[t] 旋转的绝对坐标完全一致
    for i in (0, 10, 18, 28, 39):
        w_fr = rotate_frame_yaw(frames[i], smooth_angles[i])
        f_single = ret.retarget_arrays(
            rots[i:i + 1], roots[i:i + 1], headings[i:i + 1],
            stabilize_mode="walking", preserve_gait=False,
        )[0]
        w_ref = rotate_frame_yaw(f_single, float(headings[i]))
        assert math.dist(w_fr.devices["left_foot"].position, w_ref.devices["left_foot"].position) < 1e-5
        assert math.dist(w_fr.devices["right_foot"].position, w_ref.devices["right_foot"].position) < 1e-5


def test_walk_prompts_arm_swing_preserves_hands_locked_unlock_guard():
    """基础行走提示词带自然摆臂，同时不屏蔽背手/合掌锁定后的放手保护。"""
    from neko_anyadance_body.backend.ardy_bridge import WALK_STYLE_PROMPTS, compile_motion_directive

    default_walk, _, _ = compile_motion_directive(MotionContext(v_fwd_mps=1.1, nav_mode="walking"))
    assert "arm" in default_walk.lower()
    for variants in WALK_STYLE_PROMPTS.values():
        for p in variants:
            assert "arm" in p.lower(), p

    # 若 4 帧分支历史中双手锁在背后，起走时仍必须触发前置“放下双手并摆臂”句式
    locked = neutral_frame()
    locked.devices["hip"].position = (0.0, 0.90, 0.0)
    locked.devices["left_controller"].position = (-0.08, 0.85, 0.14)
    locked.devices["right_controller"].position = (0.08, 0.85, 0.14)

    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, t * 0.05] for t in range(40)],
        "root_heading": [0.0 for _ in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _CapClient:
        def __init__(self):
            self.prompts: list[str] = []

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True}

        def step(self, payload, *, timeout_s=None):
            self.prompts.append(str(payload.get("prompt") or ""))
            return {"ok": True, "seq": len(self.prompts) + 1, "fps": 20.0, "frames": 40, "pose": pose}

    cli = _CapClient()
    br = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        client=cli,
        context_provider=lambda: MotionContext(v_fwd_mps=1.0, nav_mode="walking", mood="curious", navigation=True),
        clock=lambda: 10.0,
    )
    prev = _chunk(locked, (1.0, 1.0, 1.0, 1.0))
    prev.regime = "idle"
    prev.started_at = 9.0
    br._current_chunk = prev
    assert br.step_once_for_test() is True
    assert cli.prompts and "lowers their hands" in cli.prompts[0].lower()


def test_avoid_slow_low_desired_speed_never_deadlocks_awaiting_walk_start(tmp_path):
    """回归 explore_accept_01 t=8.6-17.5s 死锁：can_translate=True 且 avoid_slow 把 desired_speed_mps
    压到 <0.25 m/s 时，_ardy_motion_context 必须仍给 ARDY 喂 >=0.45 m/s 迈步指令，绝不卡死在 idle。"""
    import time
    from neko_anyadance_body.backend.locomotion import NavLocomotionSnapshot
    from neko_anyadance_body.backend.service import BackendService

    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)
    svc._locomotion_controller.set_mode("unified")
    now_p = time.perf_counter()
    svc._unified_nav_snapshot = NavLocomotionSnapshot(
        snapshot_at_s=now_p,
        valid_until_s=now_p + 1.0,
        running=True,
        goal_id=12,
        goal_kind="explore",
        path_id=5,
        mode="explore",
        state="following",
        desired_forward_axis=0.13,
        desired_speed_mps=0.13,  # < 0.25 m/s ARDY 起步阈值
        translation_allowed=True,
        pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0,
        pose_at_s=now_p,
        pose_stale=False,
        stereo_stale=False,
        path_waypoints_usable=True,
    )
    ctx = svc._ardy_motion_context()
    assert ctx.nav_mode == "walking"
    assert ctx.v_fwd_mps >= 0.45


def test_recovery_turn_revokes_active_walking_path_chase_and_head_plunge_triggers_root_y_retry(tmp_path):
    """回归 goto_accept_02：
    1) recovery_turn 触发时必须调用 notify_turn_takeover() 撤销在播 walking 段的 path_chase 偏航过户；
    2) 行走段出现头显骤降 40 cm 弯腰撞地坏种子时，posture_collapse 同分支重采样注入 root_y=0.94，
       且 assess_chunk_health 兜底拦截 min_hmd_ratio < 0.82。"""
    import time
    from neko_anyadance_body.backend.ardy_retarget import assess_chunk_health
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample, NavLocomotionSnapshot, SchedulerHeadingSample,
    )
    from neko_anyadance_body.backend.service import BackendService

    # 1) recovery_turn 必须立刻调用 notify_turn_takeover()
    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)
    svc._locomotion_controller.set_mode("unified")
    now_p = time.perf_counter()
    snap = NavLocomotionSnapshot(
        snapshot_at_s=now_p,
        valid_until_s=now_p + 1.0,
        running=True,
        goal_id=19,
        goal_kind="goto",
        path_id=2,
        mode="goto",
        state="turning",
        reason="local_obstacle_turn",
        desired_forward_axis=0.0,
        desired_speed_mps=0.0,
        avoid_turn_rate_rps=1.1,
        near_obstacle=True,
        translation_allowed=False,
        stop_reason="near_obstacle",
        pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0,
        pose_at_s=now_p,
        pose_stale=False,
        stereo_stale=False,
    )
    svc._unified_nav_snapshot = snap
    takeovers: list[bool] = []

    class _FakeArdy:
        def notify_turn_takeover(self):
            takeovers.append(True)

        def notify_hard_stop(self, *, clear_style=False, keep_turning=False):
            pass

    svc.ardy = _FakeArdy()  # type: ignore[assignment]
    svc.navmesh = type("_Nav", (), {"locomotion_snapshot": lambda self: snap})()  # type: ignore[assignment]
    svc._sample_ardy_motion_proposal = lambda **kw: ArdyMotionSample(  # type: ignore[method-assign]
        active=True, regime="walking", v_fwd_mps=0.8, path_chase_active=True, chunk_valid=True, chunk_goal_id=19,
    )
    svc._sample_motion_feedback_perf = lambda t: MotionFeedbackSample(available=True, grounded=True)  # type: ignore[method-assign]
    svc._sample_scheduler_heading = lambda: SchedulerHeadingSample(available=True, yaw_deg=0.0, target_yaw_deg=0.0)  # type: ignore[method-assign]
    assert svc._step_unified_locomotion(now_perf=now_p) is True
    assert takeovers == [True]

    # 2) 行走弯腰低头（hip 仍在 0.88 m，但脊柱前折使头部骤降 43 cm）触发 posture_collapse 同分支重采样并加 root_y
    def _rx(deg: float) -> list[list[float]]:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]

    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    def _walk_pose(stoop_deg: float, drop_y: float):
        rots, roots = [], []
        for t in range(40):
            u = math.sin(math.pi * t / 39.0)
            rl = [eye for _ in range(27)]
            rl[1] = _rx(stoop_deg * u)
            rl[2] = _rx(stoop_deg * u)
            rots.append(rl)
            roots.append([0.0, 0.96 - drop_y * u, t * 0.06])
        return {
            "local_rot_mats": rots,
            "root_positions": roots,
            "root_heading": [0.0 for _ in range(40)],
            "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
        }

    bad_pose = _walk_pose(stoop_deg=42.0, drop_y=0.12)
    good_pose = _walk_pose(stoop_deg=0.0, drop_y=0.02)

    class _StoopClient:
        def __init__(self):
            self.payloads: list[dict] = []

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True, "pcvr_root_y": True}

        def step(self, payload, *, timeout_s=None):
            self.payloads.append(dict(payload))
            pose = bad_pose if len(self.payloads) == 1 else good_pose
            return {"ok": True, "seq": len(self.payloads), "fps": 20.0, "frames": 40, "pose": pose}

    cli = _StoopClient()
    pt = {
        "goal_id": 20, "path_id": 1,
        "points_local": ((0.0, 0.0), (1.5, 0.0), (3.0, 0.0)),
        "remaining_m": 3.0, "reaches_goal": False, "cruise_speed_mps": 1.1,
    }
    br = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(height_m=1.50), SafetyConfig(),
        client=cli,
        context_provider=lambda: MotionContext(v_fwd_mps=1.1, nav_mode="walking", navigation=True, path_target=pt),
        clock=lambda: 10.0,
    )
    prev_w = _chunk(neutral_frame(), (1.0, 1.0, 1.0, 1.0))
    prev_w.started_at = 9.0
    prev_w.frame_anchors = [(0.0, (0.0, 0.0)) for _ in prev_w.frames]
    br._current_chunk = prev_w
    assert br.step_once_for_test() is True
    assert len(cli.payloads) == 2
    assert all(wp.get("root_y") == pytest.approx(0.94) for wp in cli.payloads[1]["waypoints_local"])
    assert br.snapshot()["rejected_chunks"] == 0

    # 3) assess_chunk_health 兜底拒绝头显骤降到 1.05 m（< 0.82 * 1.46）的行走段
    ret = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig())
    bad_frames = ret.retarget_pose_dict(bad_pose, fps=20.0, stabilize_mode="walking")
    ok_h, reason_h, metrics_h = assess_chunk_health(bad_frames, fps=20.0, mode="walking", profile=ret.profile)
    assert ok_h is False
    assert reason_h is not None and "hmd_ratio" in reason_h
    assert metrics_h["min_hmd_y_ratio"] < 0.82


def test_live_stereo_self_occlusion_filter_blocks_hair_collar_whip_but_preserves_real_walls(tmp_path):
    """回归实机 16/16 假近障（眼平发丝/帽檐、底边衣领、转身甩发糊镜、高分零星噪点）：
    1) 眼平发丝（z=0.19m, h_span=0.04m）与底边衣领（y>=0.88H）被精准滤除并恢复真实净空；
    2) 发丝背后存在真实墙面（0.52 m）时，剔除贴镜发丝后仍 0 ms 触发近障急停；
    3) 贴身实体全高墙面（0.20 m）绝不被误滤；
    4) 转身甩发糊镜（z=0.14m, yaw_rate=-140°/s）前 4 帧内滤除，持续超时后 fail-closed 急停；
    5) 脸侧 4 cm 发丝不再触发 torso 胶囊 wall_above 误关闭胸口剔除。"""
    from neko_anyadance_body.backend.nav_online import OnlineNavigator

    clk = [200.0]
    nav = OnlineNavigator(
        motion_history=lambda: (),
        send_move=lambda _f, _ms: None,
        send_turn=lambda _deg: None,
        stop_motion=lambda: None,
        drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(world_scale=0.755),
        clock=lambda: clk[0],
        record_root=tmp_path,
    )
    nav._started_at = 200.0
    nav._cam_h = 1.745
    nav._sensor_info = {"fx": 540.0, "cx": 540.0, "cy": 303.0, "baseline_m": 0.126}
    nav._clearance = (2.8, 2.8, 2.8)
    r_ob = np.eye(3, dtype=np.float32)
    img_hd = np.tile(np.linspace(40, 210, 1080, dtype=np.uint8), (606, 1))

    def _run_live(pts: np.ndarray, tick: float, yaw_dps: float = 0.0):
        nav._last_yaw_rate_dps = yaw_dps
        raw_n, raw_p, raw_c, _ = _stereo_safety(
            pts, r_ob, nav.cfg, cam_h=nav._cam_h, scale=0.755, stop_hw=0.26, mirror_clearance=None,
        )
        nf, pf, cf = nav._filter_live_stereo_safety(
            raw_near=raw_n, raw_pts=raw_p, raw_clr=raw_c, tick=tick,
            pts_eff=pts, r_ob=r_ob, left_img=img_hd, right_img=img_hd,
            stop_hw=0.26, scale=0.755,
        )
        with nav._state_lock:
            nav._near, nav._near_pts, nav._clearance = nf, pf, cf
        return nf, pf, cf

    # 1) 眼平右侧发丝（z_world≈0.19m -> x_track≈0.25m, h≈1.68..1.71m -> z_base=-0.06..-0.03）
    rng = np.random.default_rng(1)
    hair_pts = np.column_stack([
        rng.uniform(0.24, 0.28, 220),
        rng.uniform(-0.32, -0.26, 220),
        rng.uniform(-0.06, -0.02, 220),
    ]).astype(np.float32)
    bg_pts = _plane(3.2, 0.0, -0.3, 2.0, 1.5, 25, 20)
    nf, pf, cf = _run_live(np.vstack([hair_pts, bg_pts]), 201.0)
    assert nf is False and pf == 0 and cf[0] >= 2.3

    # 2a) 同样发丝背后有一面真实障碍墙（x_track=0.68m -> z_world=0.51m）-> 必须 0 ms 急停！
    real_wall_behind = _plane(0.68, 0.0, -0.5, 0.60, 0.90, 20, 20)
    nf_w, pf_w, cf_w = _run_live(np.vstack([hair_pts, real_wall_behind]), 201.2)
    assert nf_w is True and pf_w >= 400 and cf_w[0] <= 0.55
    # 连续清空恢复开阔
    for k in range(3):
        _run_live(bg_pts, 201.3 + 0.1 * k)
    assert nav._near is False

    # 2b) 发丝背后 0.95 m 处有实墙（在 stop_ahead 之外）-> 剔除贴镜发丝后仍如实回报墙距（~0.72 m），绝不误报开阔
    mid_wall_behind = _plane(0.95, 0.0, -0.5, 0.80, 1.00, 20, 20)
    nf_mw, pf_mw, cf_mw = _run_live(np.vstack([hair_pts, mid_wall_behind]), 201.7)
    assert nf_mw is False and pf_mw == 0 and cf_mw[0] == pytest.approx(0.95 * 0.755, abs=0.05)

    # 2c) 正中眼平遮挡（|across| < 0.13 m）绝不被当成侧发丝滤掉，保持 0 ms 急停
    center_eye = np.column_stack([
        rng.uniform(0.24, 0.28, 220),
        rng.uniform(-0.08, 0.08, 220),
        rng.uniform(-0.04, 0.04, 220),
    ]).astype(np.float32)
    nf_ce, pf_ce, _ = _run_live(np.vstack([center_eye, bg_pts]), 201.85)
    assert nf_ce is True and pf_ce >= 150
    for k in range(3):
        _run_live(bg_pts, 201.9 + 0.05 * k)
    assert nav._near is False

    # 3) 画面底边 20% 衣领条带（x_track=0.32m, z_base=-0.16m -> v_px = 303 + 0.16*540/0.32 = 573 / 606 = 0.945H）
    collar_pts = np.column_stack([
        rng.uniform(0.30, 0.36, 400),
        rng.uniform(-0.12, 0.12, 400),
        rng.uniform(-0.20, -0.15, 400),
    ]).astype(np.float32)
    nf_c, pf_c, cf_c = _run_live(np.vstack([collar_pts, bg_pts]), 202.2)
    assert nf_c is False and pf_c == 0 and cf_c[0] >= 2.3

    # 4) 转身甩发糊镜（yaw=-140°/s, z_world=0.14m -> x_track=0.185m）：前 4 帧过滤，第 5 帧若仍在则 fail-closed 急停
    whip_pts = np.column_stack([
        rng.uniform(0.16, 0.21, 900),
        rng.uniform(-0.30, 0.30, 900),
        rng.uniform(-0.28, -0.02, 900),
    ]).astype(np.float32)
    for k in range(4):
        nf_wh, _, _ = _run_live(np.vstack([whip_pts, bg_pts]), 203.0 + 0.08 * k, yaw_dps=-140.0)
        assert nf_wh is False
    nf_wh5, pf_wh5, _ = _run_live(np.vstack([whip_pts, bg_pts]), 203.50, yaw_dps=-140.0)
    assert nf_wh5 is True and pf_wh5 >= 400

    # 5) 贴身实体全高墙（x_track=0.26m, 垂直覆盖 -0.9..+0.25m）：静止直走绝不误滤！
    for k in range(3):
        _run_live(bg_pts, 204.0 + 0.1 * k)
    close_wall = _plane(0.26, 0.0, -0.35, 0.70, 1.15, 24, 24)
    nf_cw, pf_cw, cf_cw = _run_live(close_wall, 204.5, yaw_dps=0.0)
    assert nf_cw is True and pf_cw >= 200 and cf_cw[0] < 0.25

    # 6) 脸侧 4 cm 窄发丝不应触发 torso 胶囊 wall_above 护栏把胸口剔除关掉
    caps = build_self_hand_capsules_from_poses(
        np.eye(3), np.array([0.0, 1.50, 0.0]), [], baseline_m=0.126, torso_radius_m=0.30,
        hip_pos=np.array([0.0, 1.05, 0.04]),
    )
    side_hair = np.column_stack([
        rng.uniform(0.18, 0.24, 90),
        rng.uniform(-0.28, -0.24, 90),  # 宽度仅 4 cm < 16 cm
        rng.uniform(-0.02, 0.04, 90),
    ]).astype(np.float32)
    chest = np.column_stack([
        rng.uniform(0.16, 0.28, 120),
        rng.uniform(-0.10, 0.10, 120),
        rng.uniform(-0.35, -0.18, 120),
    ]).astype(np.float32)
    _, n_dropped = clip_self_hand_points(np.vstack([side_hair, chest]), caps)
    assert n_dropped >= 100
    assert nav.status()["self_hand_cull"]["self_occlusion_filtered_frames"] >= 7



