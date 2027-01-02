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
from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig
from neko_anyadance_body.backend.model import DeviceState, neutral_frame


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
    """偏心转身的枢轴补偿有绝对上限、逐帧连续、handoff 不重复补偿，且不再靠行走平移回中。"""
    from neko_anyadance_body.backend.config import BodyConfig
    from neko_anyadance_body.backend.scheduler import BodyScheduler

    now = [100.0]
    sched = BodyScheduler(BodyConfig(), clock=lambda: now[0])
    sched._enabled = True
    sched._state = "idle"

    base = neutral_frame()
    base.devices["hmd"].position = (0.25, 1.46, -0.30)
    base.devices["hip"].position = (0.20, 0.90, -0.25)
    base.devices["left_foot"].position = (0.12, 0.08, -0.25)
    base.devices["right_foot"].position = (0.28, 0.08, -0.25)

    # 1) 主动转向 180°：整个过程 HMD 世界 XZ 严格钉在 (0.25, -0.30)，0 mm 甩弧！
    sched._yaw_target_rad = math.pi
    sched._yaw_speed_dps = 90.0
    sched._yaw_last_tick = now[0]
    start_hmd = None
    positions = []
    for _ in range(64):
        now[0] += 1.0 / 30.0
        sched._output_frame = base.clone()
        sched._advance_yaw(now[0])
        sched._apply_play_space_yaw()
        hx, _, hz = sched._output_frame.devices["hmd"].position
        positions.append((hx, hz))
        assert math.hypot(*sched._yaw_translation()) <= 0.220001
    assert abs(sched._yaw_rad - math.pi) < 1e-6
    assert max(math.dist(a, b) for a, b in zip(positions, positions[1:])) < 0.08
    assert math.dist(positions[-1], positions[1]) < 0.78  # 无补偿会绕 .39m 半径转 0.78m；软上限不应超出自然弧
    pivot_after_turn = sched._yaw_pivot_offset_xz
    assert 0.05 < math.hypot(*pivot_after_turn) <= 0.220001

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

    # 4) 迈步行走不再用整体平移回中（否则支撑脚会多一份 dT/dt 滑移）
    for step_i in range(1, 20):
        now[0] += 1.0 / 30.0
        walk_f = base.clone()
        walk_f.devices["left_foot"].position = (0.12, 0.08, -0.25 + 0.04 * (step_i % 2))
        sched._output_frame = walk_f
        sched._advance_yaw(now[0])
    assert sched._yaw_pivot_offset_xz == pytest.approx(pivot_after_turn)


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


def test_live_stereo_filter_covers_wide_centered_self_body_and_above_eye_hair(tmp_path):
    """实机 12/29 误检补充：宽/居中头饰、低头自见躯干也可滤；无自身证据的近距离实体仍保留急停。"""
    from neko_anyadance_body.backend.nav_online import OnlineNavigator

    clk = [200.0]
    nav = OnlineNavigator(
        motion_history=lambda: (), send_move=lambda _f, _ms: None,
        send_turn=lambda _deg: None, stop_motion=lambda: None,
        drive_block_reason=lambda: None, cfg=OnlineNavConfig(world_scale=0.755),
        clock=lambda: clk[0], record_root=tmp_path,
    )
    nav._started_at = 200.0
    nav._cam_h = 1.666
    nav._sensor_info = {"fx": 303.75, "cx": 540.0, "cy": 303.0, "baseline_m": 0.126}
    nav._clearance = (2.8, 2.8, 2.8)
    r_ob = np.eye(3, dtype=np.float32)
    img_hd = np.tile(np.linspace(40, 210, 1080, dtype=np.uint8), (606, 1))

    def _run(pts: np.ndarray, tick: float, *, self_culled: int = 0):
        raw_n, raw_p, raw_c, _ = _stereo_safety(
            pts, r_ob, nav.cfg, cam_h=nav._cam_h, scale=0.755, stop_hw=0.26, mirror_clearance=None,
        )
        nf, pf, cf = nav._filter_live_stereo_safety(
            raw_near=raw_n, raw_pts=raw_p, raw_clr=raw_c, tick=tick,
            pts_eff=pts, r_ob=r_ob, left_img=img_hd, right_img=img_hd,
            stop_hw=0.26, scale=0.755, self_culled=self_culled,
        )
        with nav._state_lock:
            nav._near, nav._near_pts, nav._clearance = nf, pf, cf
        return nf, pf, cf

    rng = np.random.default_rng(7)
    bg = _plane(3.2, 0.0, -0.3, 2.0, 1.5, 25, 20)
    # 宽且居中的自见上身：0.18-0.35m、眼平下 0.2-0.5m；旧 self_hair_cluster 的窄条/偏侧条件全部不满足。
    body = np.column_stack([
        rng.uniform(0.18, 0.35, 700),
        rng.uniform(-0.24, 0.22, 700),
        rng.uniform(-0.50, -0.22, 700),  # h=1.17..1.45 (cam_h=1.666)
    ]).astype(np.float32)
    nf, pf, cf = _run(np.vstack([body, bg]), 301.0, self_culled=2400)
    assert nf is False and pf == 0 and cf[0] >= 2.3
    # 同样的近距低障碍，若没有大量自身胶囊剔除证据，必须维持急停，绝不凭形状误删真实矮物。
    nf2, pf2, _ = _run(np.vstack([body, bg]), 301.2, self_culled=0)
    assert nf2 is True and pf2 >= 300
    for k in range(3):
        _run(bg, 301.4 + 0.1 * k)
    # 居中但整簇高于眼平的刘海/帽檐/鬓发（旧规则要求 |across|>=0.13，居中的完全漏掉）。
    hair = np.column_stack([
        rng.uniform(0.17, 0.25, 260),
        rng.uniform(-0.09, 0.09, 260),
        rng.uniform(0.12, 0.27, 260),  # h=1.786..1.936 > cam_h+0.04
    ]).astype(np.float32)
    nf3, pf3, cf3 = _run(np.vstack([hair, bg]), 302.0, self_culled=0)
    assert nf3 is False and pf3 == 0 and cf3[0] >= 2.3
    # 真实近墙仍在：低眼平以下真实矮桌保持不变（只需无自遮挡证据分支）。
    desk = _plane(0.32, 0.0, -0.45, 0.36, 0.60, 18, 18)
    nf4, pf4, cf4 = _run(desk, 302.3, self_culled=0)
    assert nf4 is True and pf4 >= 100 and cf4[0] < 0.32 * 0.755 + 0.02


def test_side_clearance_self_occlusion_and_open_front_no_spurious_dodge(tmp_path):
    """回归“走着走着突然往左/右躲一下”：
    1) 横跨中前与左侧的发丝（across∈[+0.15, +0.46] m）过滤后，不仅 dc 恢复，dl 也同步恢复开阔；
    2) 仅扫入右侧走廊的发丝/高分极稀疏飞噪（dc=2.8m, raw_near=False）被侧向过滤剔除，不再把 dr 砸成 0.14 m；
    3) 贴身真实全高侧墙/红幕布（floor->eye）绝不被侧向过滤器误删，dr 如实回报真实墙距；
    4) 正前开阔（dc=2.8m）经过 0.80 m 外侧家具或单帧未滤侧向毛刺，不触发 avoid_bias_ema >= 0.30 急躲。"""
    from neko_anyadance_body.backend.nav_online import OnlineNavigator

    clk = [400.0]
    nav = OnlineNavigator(
        motion_history=lambda: (), send_move=lambda _f, _ms: None,
        send_turn=lambda _deg: None, stop_motion=lambda: None,
        drive_block_reason=lambda: None, cfg=OnlineNavConfig(world_scale=0.755),
        clock=lambda: clk[0], record_root=tmp_path,
    )
    nav._started_at = 400.0
    nav._cam_h = 1.67
    nav._sensor_info = {"fx": 304.0, "cx": 540.0, "cy": 303.0, "baseline_m": 0.126}
    nav._clearance = (2.8, 2.8, 2.8)
    r_ob = np.eye(3, dtype=np.float32)
    img_hd = np.tile(np.linspace(40, 210, 1080, dtype=np.uint8), (606, 1))
    rng = np.random.default_rng(19)
    bg = _plane(3.4, 0.0, -0.3, 2.8, 1.6, 30, 20)

    def _run(pts: np.ndarray, tick: float, *, self_culled: int = 0, yaw_dps: float = 0.0):
        nav._last_yaw_rate_dps = yaw_dps
        raw_n, raw_p, raw_c, _ = _stereo_safety(
            pts, r_ob, nav.cfg, cam_h=nav._cam_h, scale=0.755, stop_hw=0.26, mirror_clearance=None,
        )
        nf, pf, cf = nav._filter_live_stereo_safety(
            raw_near=raw_n, raw_pts=raw_p, raw_clr=raw_c, tick=tick,
            pts_eff=pts, r_ob=r_ob, left_img=img_hd, right_img=img_hd,
            stop_hw=0.26, scale=0.755, self_culled=self_culled,
        )
        with nav._state_lock:
            nav._near, nav._near_pts, nav._clearance = nf, pf, cf
        return nf, pf, cf

    # 1) 横跨中前与左侧的发丝（world across∈[0.18, 0.45] -> track y∈[0.24, 0.60], along≈0.17 m）
    span_hair = np.column_stack([
        rng.uniform(0.18, 0.28, 420),
        rng.uniform(0.24, 0.60, 420),
        rng.uniform(-0.14, 0.02, 420),
    ]).astype(np.float32)
    nf1, pf1, cf1 = _run(np.vstack([span_hair, bg]), 401.0)
    assert nf1 is False and pf1 == 0
    assert cf1[0] >= 2.3 and cf1[1] >= 2.3 and cf1[2] >= 2.3

    # 2) 纯右侧发丝（只落入 right 走廊 world across∈[-0.48, -0.30] -> track y∈[-0.64, -0.40], dc=2.8m）
    right_hair = np.column_stack([
        rng.uniform(0.22, 0.34, 300),
        rng.uniform(-0.62, -0.40, 300),
        rng.uniform(-0.15, 0.03, 300),
    ]).astype(np.float32)
    nf2, pf2, cf2 = _run(np.vstack([right_hair, bg]), 401.3)
    assert nf2 is False and cf2[0] >= 2.3 and cf2[2] >= 2.3

    # 3) 高分双目右侧极稀疏飞噪（100 点）不砸穿 dr
    right_speck = np.column_stack([
        rng.uniform(0.20, 0.35, 100),
        rng.uniform(-0.70, -0.40, 100),
        rng.uniform(-0.40, 0.10, 100),
    ]).astype(np.float32)
    nf3, _, cf3 = _run(np.vstack([right_speck, bg]), 401.6)
    assert nf3 is False and cf3[2] >= 2.3

    # 4) 贴身真实全高侧墙（右侧 track y∈[-0.65, -0.35], z_base∈[-1.10, +0.25]）绝不误滤！
    real_side_wall = _plane(0.38, -0.50, -0.45, 0.35, 1.35, 20, 24)
    nf4, _, cf4 = _run(np.vstack([real_side_wall, bg]), 402.0)
    assert nf4 is False and cf4[2] == pytest.approx(0.38 * 0.755, abs=0.05)

    # 5) 验证 local_avoid：正前开阔时经过 0.80 m 路边家具不偏航；单帧 0.20 m 侧向毛刺不冲过 0.30 急躲阈值
    nav._running = True
    nav._pose_at = 403.0
    nav._stereo_at = 403.0
    nav._floor_safe = (True, 200, 0, False)
    nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav.session.mode = "goto"
    nav.session.step = lambda est, local_stop=False: {"state": "following", "forward": 1.0, "turn_rate": 0.0}  # type: ignore[method-assign]
    nav._avoid_bias_ema = 0.0

    # 5a) 路过 0.80 m 远路边物体，正前 2.8 m 开阔 -> 零侧推
    nav._clearance = (2.8, 0.80, 2.8)
    nav._control_tick(403.0)
    assert nav._avoid_bias_ema == pytest.approx(0.0, abs=1e-6)
    assert "avoid_turn" not in (nav._last_step or {})

    # 5b) 单帧突发贴身毛刺（dl=0.20, dr=2.8）-> 1 帧 EMA 低于 0.30（不触发急躲覆写）
    nav._clearance = (2.8, 0.20, 2.8)
    nav._control_tick(403.1)
    assert abs(nav._avoid_bias_ema) < 0.30
    # 持续 3 帧真实贴墙（dl=0.25）-> 平滑建立侧避偏航（向右避让 < 0）
    for k in range(3):
        nav._clearance = (2.8, 0.25, 2.8)
        nav._control_tick(403.2 + 0.1 * k)
    assert nav._avoid_bias_ema <= -0.35
    assert "avoid_turn" in (nav._last_step or {})


def test_off_path_rejoin_and_unicycle_chase_prevent_crab_step_dodging():
    """回归实机 dodge_observe_01（00:09.3–10.3 与 00:14.2–14.8 横向螃蟹侧扑）：
    1) 角色偏离 A* 中心线 0.45 m 时，ardy_chase_snapshot 平滑拉长并线（首 0.4 m 横偏角 < 25°，非 60° 急折）；
    2) build_chase_waypoints_local 巡航路点按独轮车航向前推，首路点 (frame=7) 绝不出现“朝向 16° 却横跨 0.40 m”的螃蟹步；
    3) LocomotionController 在统一导航中把 ARDY 偶发 0.92 m/s 侧扑压入温和前向锥（前速 0 时横速严格归 0）。"""
    from neko_anyadance_body.backend.ardy_bridge import build_chase_waypoints_local
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample,
        LocomotionController,
        MotionFeedbackSample,
        NavLocomotionSnapshot,
        SchedulerHeadingSample,
    )
    from neko_anyadance_body.backend.nav_follow import PathFollower

    # 1) 角色在 (0, +0.45) 偏离直线路径 [(0,0) -> (4,0)] 左侧 0.45 m，朝向 0° 平行前行
    pf = PathFollower([[0.0, 0.0], [4.0, 0.0]])
    snap = pf.ardy_chase_snapshot((0.0, 0.45), 0.0, horizon_m=3.6, sample_step_m=0.20)
    pts = snap["points_local"]
    assert len(pts) >= 4
    # 首段切线角必须温和（< 22°），不再是 0.25 m 内 61° 急折横拉
    first_ang_deg = abs(math.degrees(math.atan2(-pts[1][1], max(1e-6, pts[1][0]))))
    assert first_ang_deg < 22.0

    # 2) 即使直接喂给 build_chase_waypoints_local 一条 60° 侧折线，巡航首路点仍与自身朝向一致（零螃蟹横跨）
    dogleg = ((0.0, 0.0), (0.20, 0.45), (1.0, 0.45), (2.5, 0.45))
    wps, reaches, _, _, _ = build_chase_waypoints_local(
        {"path_id": 21, "points_local": dogleg, "remaining_m": 3.5, "reaches_goal": False, "cruise_speed_mps": 1.1},
        stride_scale=0.6277, cur_speed_mps=1.0, is_starting=False,
    )
    assert reaches is False
    wp0_f = wps[0]["forward"] * 0.6277
    wp0_r = wps[0]["right"] * 0.6277
    wp0_dir = math.atan2(-wp0_r, max(1e-6, wp0_f))
    # 路点实际位移方向与要求朝向几乎同轴（误差 < 12°），绝不会朝向 -14° 却横扑 +0.37 m！
    assert abs(math.degrees(wp0_dir - wps[0]["heading_delta"])) < 12.0
    assert abs(wp0_r) < 0.16

    # 3) LocomotionController 兜底：前速 0 时 ARDY 侧扑 0.38 m/s -> 横速归 0；巡航 0.51 m/s 突发 0.92 m/s -> 压到 <= 0.12 m/s
    ctrl = LocomotionController(mode="unified")
    nav_s = NavLocomotionSnapshot(
        snapshot_at_s=10.0, valid_until_s=10.5, running=True, goal_id=5, goal_kind="explore",
        mode="explore", state="following", remaining_path_m=3.0, direct_goal_dist_m=3.0,
        desired_forward_axis=0.36, desired_speed_mps=1.0, lookahead_err_rad=0.0,
        clearance_m=(2.8, 2.8, 2.8), translation_allowed=True,
        pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=10.0,
        pose_stale=False, stereo_stale=False, grounded=True, path_waypoints_usable=True,
    )
    fb = MotionFeedbackSample(available=True, horizontal_speed_mps=0.5, grounded=True)
    sched = SchedulerHeadingSample(available=True)
    dec_zero_fwd = ctrl.step(
        nav_s,
        ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.0, v_right_mps=0.38, path_chase_active=True, chunk_goal_id=5),
        fb, sched, now_s=10.0,
    )
    assert dec_zero_fwd.approved_v_right_mps == pytest.approx(0.0, abs=1e-6)
    assert dec_zero_fwd.axis_horizontal == pytest.approx(0.0, abs=1e-6)

    dec_crab = ctrl.step(
        nav_s,
        ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.51, v_right_mps=0.92, path_chase_active=True, chunk_goal_id=5),
        fb, sched, now_s=10.02,
    )
    assert dec_crab.approved_v_right_mps == pytest.approx(0.0, abs=1e-6)
    assert dec_crab.axis_horizontal == pytest.approx(0.0, abs=1e-6)
    assert "lateral_crab_cap" in dec_crab.reasons
    # 纯横向裁剪不得污染前向 approved_vel_scale（前向速度本身未受限）
    assert dec_crab.approved_vel_scale == pytest.approx(1.0, abs=1e-4)

    # 4) goal_approach 终点抵近保留 <= 0.30 m/s 轻量侧向微调（不强切导致终点偏位或横滑）
    dec_goal = ctrl.step(
        nav_s,
        ArdyMotionSample(
            active=True, regime="walking", v_fwd_mps=0.45, v_right_mps=-0.22,
            path_chase_active=True, goal_approach_active=True, chunk_goal_id=5,
        ),
        fb, sched, now_s=10.04,
    )
    assert dec_goal.approved_v_right_mps == pytest.approx(-0.22, abs=1e-4)

    # 5) 2.5 m 视野内 frontier（reaches_goal=True 但本段 2 s 走不到终点）同样启用独轮车巡航前推，防 60° 螃蟹路点
    wps_f, reaches_f, _, _, _ = build_chase_waypoints_local(
        {"path_id": 22, "points_local": ((0.0, 0.0), (0.20, 0.45), (1.2, 0.45), (2.6, 0.45)), "remaining_m": 2.8, "reaches_goal": True, "cruise_speed_mps": 1.0},
        stride_scale=0.6277, cur_speed_mps=0.9, is_starting=False,
    )
    assert reaches_f is False
    assert abs(wps_f[0]["right"] * 0.6277) < 0.16

    # 6) _pose_peak_lateral_speed_mps 0.20 s 有符号滑窗：正常左右交替摆动不误报，持续同向侧扑必命中
    from neko_anyadance_body.backend.ardy_bridge import _pose_peak_lateral_speed_mps
    osc_roots = [[0.04 * math.sin(i * 1.6), 0.96, i * 0.07] for i in range(40)]
    osc_pose = {"root_positions": osc_roots, "root_heading": [0.0] * 40}
    assert _pose_peak_lateral_speed_mps(osc_pose, stride_scale=0.6277, fps=20.0) < 0.20
    crab_roots = [[(-0.05 * i if 10 <= i <= 20 else 0.0), 0.96, i * 0.05] for i in range(40)]
    crab_pose = {"root_positions": crab_roots, "root_heading": [0.0] * 40}
    assert _pose_peak_lateral_speed_mps(crab_pose, stride_scale=0.6277, fps=20.0) > 0.55


def test_front_clearance_smooth_proportional_braking_no_bang_bang_chatter():
    """回归实测 stutter_diag_01（t=16.50..17.14）：
    1) dc 在 0.83..1.08 m 抖动且实测速度微超停距帽时，采用比例减速 + 平滑抬升，彻底消灭 0.00<->0.26 的 10 Hz 顿挫；
    2) dc <= 0.80 m 或实测停距大幅超限（>= 0.14 m）时仍立即归零硬刹；
    3) TurnProgressMonitor._ardy_model_turn_cmd 将 ARDY 偶发 110°/s 突刺限幅在 80°/s 以内，消除转弯甩头。"""
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample,
        LocomotionController,
        MotionFeedbackSample,
        NavLocomotionSnapshot,
        SchedulerHeadingSample,
        TurnProgressMonitor,
    )

    ctrl = LocomotionController(mode="unified")
    sched = SchedulerHeadingSample(available=True)
    # 复现实测序列：dc 缓慢压近 0.83 m、微回弹 0.89 m、跌到 0.78 m、再放开 1.11 m
    seq = [
        (16.50, 1.08, 0.96),
        (16.56, 0.97, 0.78),
        (16.62, 0.97, 0.68),
        (16.73, 0.89, 0.52),
        (16.78, 0.83, 0.36),
        (16.86, 0.87, 0.28),
        (16.94, 0.89, 0.30),
        (17.05, 0.78, 0.25),
        (17.14, 1.11, 0.05),
    ]
    axes = []
    for t, dc, meas_v in seq:
        nav_s = NavLocomotionSnapshot(
            snapshot_at_s=t, valid_until_s=t + 0.4, running=True, goal_id=8, goal_kind="explore",
            mode="explore", state="following", remaining_path_m=2.5, direct_goal_dist_m=2.5,
            desired_forward_axis=0.32, desired_speed_mps=1.0, lookahead_err_rad=0.0,
            clearance_m=(dc, 2.5, 2.5), translation_allowed=True,
            pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=t,
            pose_stale=False, stereo_stale=False, grounded=True, path_waypoints_usable=True,
        )
        dec = ctrl.step(
            nav_s,
            ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.90, path_chase_active=True, chunk_goal_id=8),
            MotionFeedbackSample(available=True, horizontal_speed_mps=meas_v, grounded=True),
            sched,
            now_s=t,
        )
        axes.append((dc, dec.axis_vertical, dec.approved_v_fwd_mps))

    # dc > 0.80 m 区间（前 7 拍）全程平滑减速，绝不出现 0.00 <-> 0.26 的 bang-bang 归零跳变
    assert all(ax > 0.0 for _, ax, _ in axes[:7]), axes
    # dc = 0.78 m（紧邻 0.70 m 红线）必须立即硬刹归零
    assert axes[7][1] == 0.0
    # dc 回升到 1.11 m 时平滑抬升（非 1 拍弹射回 0.90 m/s）
    assert 0.0 < axes[8][2] < 0.45

    # 极端高速直冲近障（meas_spd=1.45 m/s, dc=0.90 m，超预算 > 0.14 m）仍必须立即硬刹归零
    ctrl_emg = LocomotionController(mode="unified")
    nav_emg = NavLocomotionSnapshot(
        snapshot_at_s=20.0, valid_until_s=20.4, running=True, goal_id=9, goal_kind="explore",
        mode="explore", state="following", remaining_path_m=3.0, direct_goal_dist_m=3.0,
        desired_forward_axis=0.35, desired_speed_mps=1.2, lookahead_err_rad=0.0,
        clearance_m=(0.90, 2.5, 2.5), translation_allowed=True,
        pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=20.0,
        pose_stale=False, stereo_stale=False, grounded=True, path_waypoints_usable=True,
    )
    dec_emg = ctrl_emg.step(
        nav_emg,
        ArdyMotionSample(active=True, regime="walking", v_fwd_mps=1.2, path_chase_active=True, chunk_goal_id=9),
        MotionFeedbackSample(available=True, horizontal_speed_mps=1.45, grounded=True),
        sched,
        now_s=20.0,
    )
    assert dec_emg.axis_vertical == 0.0 and dec_emg.intervention == "clamp_clearance"

    # TurnProgressMonitor 单拍模型转向限幅 <= 8.0° / 80°/s
    mon = TurnProgressMonitor()
    mon.active = True
    mon.req_sign = -1.0
    corr, spd = mon._ardy_model_turn_cmd(
        abs_err_deg=45.0,
        ardy=ArdyMotionSample(active=True, regime="turning", yaw_delta_rad=math.radians(-11.5), chunk_valid=True),
        sched=sched,
        turn_allowed=True,
        req_rate_dps=-65.0,
    )
    assert corr == pytest.approx(-8.0, abs=1e-4)
    assert spd is not None and spd <= 80.0


def test_turning_prefetch_trim_and_map_cap_smoothing_prevent_stutter():
    """回归实测 stutter_diag_01 转弯前后冻帧、map_lag 阶跃及 turning->walking 沉膝保护：
    1) _MapObservation.forward_cap 刚跨过 0.80 m 预算时平滑斜坡切入，持续滞后 (>=0.98 m) 仍严格落地；
    2) turning 段 _prefetch_lead 紧凑 <= 0.62 s，且剩余角误差 <= 38° 且本段可转完时抑制冗余续转预取；
    3) walking -> turning 同样裁掉 0.60 s 静态起转前摇，且不在已撤销驱动的旧 walking 段上死等分支帧；
    4) turning -> walking 立即切入并保底 >= 220 ms 融合（防 100 ms 空间偏移归零引发下肢微蹲）；
    5) _pose_min_root_y_ratio 按 max(y0, 0.90) 归一化，拦截起帧略低但段内再深蹲的塌陷坏种子。"""
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
        _pose_min_root_y_ratio,
    )
    from neko_anyadance_body.backend.nav_online import _MapObservation
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig

    # 1) _MapObservation.forward_cap 平滑斜坡与全额限速
    obs = _MapObservation(kf=1, at_s=10.0, dist_m=0.0, yaw=0.0)
    cap_edge = obs.forward_cap(10.93, 0.82, 0.40)  # 刚越界 2 cm -> 温和过渡，不阶跃踩到 0.86
    assert cap_edge is not None and cap_edge > 1.15
    cap_full = obs.forward_cap(11.10, 1.30, 0.40)  # 持续滞后 -> 严格等于 0.8 / 1.1
    assert cap_full == pytest.approx(0.8 / 1.1, abs=1e-6)

    # 2-4) ArdyMotionBridge turning 预取收敛、walking->turning 裁前摇、turning->walking 秒切 + >=220ms 融合
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    walk_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.05 * i] for i in range(40)],
        "root_heading": [0.0 for _ in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    # 前 16 帧（0.80 s）完全静止，随后 24 帧右转 72°
    turn_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.0] for _ in range(40)],
        "root_heading": [0.0 if i < 16 else math.radians(-3.0 * (i - 15)) for i in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _StutterStubClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.seq = 0

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True}

        def step(self, payload, timeout_s=None):
            self.calls.append(dict(payload))
            self.seq += 1
            p = str(payload.get("prompt", "")).lower()
            pose = turn_pose if ("turn" in p or "pivot" in p) else walk_pose
            return {
                "ok": True, "seq": self.seq, "fps": 20.0, "frames": 40,
                "generation_ms": 120.0, "branch_frame": payload.get("branch_frame"),
                "pose": pose,
            }

    now = [500.0]
    ctx = [MotionContext(v_fwd_mps=1.0, yaw_rate_rps=0.0, nav_mode="walking", navigation=True)]
    cli = _StutterStubClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, crossfade_ms=300, locomotion_crossfade_ms=100),
        BodyProfile(),
        SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk is not None and bridge._current_chunk.regime == "walking"

    # walking -> turning：revoke 旧行走段后立即切入并裁掉 0.80 s 静态前摇（保留起转前 3 帧 -> start_offset_s ≈ 0.65 s）
    now[0] += 0.30
    bridge.notify_turn_takeover()
    ctx[0] = MotionContext(
        v_fwd_mps=0.0, yaw_rate_rps=-1.10, nav_mode="turning", navigation=True, turn_remaining_deg=60.0,
    )
    assert bridge.step_once_for_test() is True
    cur_t = bridge._current_chunk
    assert cur_t is not None and cur_t.regime == "turning"
    assert cur_t.start_offset_s >= 0.50
    assert bridge._prefetch_lead(cur_t) <= 0.62

    # 临近对准（剩余误差 30° <= 38°，且本段剩余偏航足够跨过 22° 退出线）进入预取窗时抑制冗余续转预取
    # cur_t 总长 1.95 s，当前 start_offset_s≈0.65 s -> 推到剩余 0.45 s（<= prefetch_lead）
    rem_now = cur_t.duration_s - (now[0] - (cur_t.started_at or now[0]))
    now[0] += max(0.0, rem_now - 0.45)
    ctx[0] = MotionContext(
        v_fwd_mps=0.0, yaw_rate_rps=-1.10, nav_mode="turning", navigation=True, turn_remaining_deg=30.0,
    )
    calls_before = len(cli.calls)
    assert bridge.step_once_for_test() is False
    assert len(cli.calls) == calls_before

    # turning -> walking：若 GPU 推理耗时超过分支前瞻帧（~0.40 s）则即时快切，且融合时长保底 >= 0.22 s 防沉膝
    assert bridge.latest_frame() is not None
    orig_step = cli.step
    def _slow_walk_step(payload, timeout_s=None):
        now[0] += 0.45
        return orig_step(payload, timeout_s=timeout_s)
    cli.step = _slow_walk_step  # type: ignore[method-assign]
    ctx[0] = MotionContext(v_fwd_mps=1.0, yaw_rate_rps=0.0, nav_mode="walking", navigation=True)
    assert bridge.step_once_for_test() is True
    cur_w = bridge._current_chunk
    assert cur_w is not None and cur_w.regime == "walking"
    assert bridge._next_chunk is None
    assert bridge._blend_duration_s >= 0.219

    # 5) _pose_min_root_y_ratio 按 max(y0, 0.90) 归一化，拦住起帧略低后再下蹲的坏种子
    dipped_pose = {"root_positions": [[0.0, 0.82, 0.0], [0.0, 0.70, 0.1]]}
    ratio = _pose_min_root_y_ratio(dipped_pose)
    assert ratio is not None and ratio < 0.80


def test_no_walking_in_place_short_step_reset_takeover_brake_and_curve_anticipation():
    """回归“有时候干走路不前进”三类根因 + 已知路径急弯前瞻：
    1) explore 同 goal_id 下短步预算耗尽后切新 frontier / 离开短步区必须清零 _short_step_started，绝不永久锁死 clamp_brake；
    2) remaining_path_m 提前归零 (<0.20 m) 但 direct_goal_dist_m > goal_tol_m 时回退直距，不提前归零卡死；
    3) translation_clamped_zero 持续 >=0.16 s 置位，障碍/停滞解除后即使 ardy.v_fwd_mps==0 也立即清零（无死锁）；
    4) notify_turn_takeover() 同步对在播 walking 段施加原地刹脚（_hard_stop_brake），杜绝等 turning 段时原地空走；
    5) PathFollower.ardy_chase_snapshot() 标出已知 >=85° 急弯折点，ARDY 提前降速并在折点前抑制多余 2 s 行走预取。"""
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
        build_chase_waypoints_local,
    )
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample,
        LocomotionController,
        MotionFeedbackSample,
        NavLocomotionSnapshot,
        SchedulerHeadingSample,
    )
    from neko_anyadance_body.backend.nav_follow import PathFollower
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig

    ctrl = LocomotionController(mode="unified")
    sched = SchedulerHeadingSample(available=True)
    fb = MotionFeedbackSample(available=True, horizontal_speed_mps=0.5, grounded=True)
    ardy_w = ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.85, path_chase_active=True, chunk_goal_id=7)

    # 1) 在短步区消耗完预算后，同 goal_id 切换新 frontier（path_id 变化且 rem=2.5 m）必须立刻恢复满速巡航
    snap_short = NavLocomotionSnapshot(
        snapshot_at_s=10.0, valid_until_s=10.5, running=True, goal_id=7, goal_kind="explore",
        path_id=101, mode="explore", state="following", remaining_path_m=0.45, direct_goal_dist_m=0.45,
        desired_forward_axis=0.30, desired_speed_mps=0.90, lookahead_err_rad=0.0,
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=10.0, pose_stale=False, stereo_stale=False,
        grounded=True, path_waypoints_usable=False, short_step_allowed=True,
    )
    ctrl.step(snap_short, ardy_w, fb, sched, now_s=10.0)
    assert ctrl._short_step_started is True
    ctrl._short_step_consumed_m = 0.60  # 模拟短步预算已耗尽

    snap_next_frontier = NavLocomotionSnapshot(
        snapshot_at_s=10.1, valid_until_s=10.6, running=True, goal_id=7, goal_kind="explore",
        path_id=102, mode="explore", state="following", remaining_path_m=2.50, direct_goal_dist_m=2.50,
        desired_forward_axis=0.33, desired_speed_mps=1.0, lookahead_err_rad=0.0,
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=10.1, pose_stale=False, stereo_stale=False,
        grounded=True, path_waypoints_usable=True, short_step_allowed=False,
    )
    dec_next = ctrl.step(snap_next_frontier, ardy_w, fb, sched, now_s=10.1)
    assert ctrl._short_step_started is False
    assert dec_next.intervention == "adopt_ardy"
    assert dec_next.axis_vertical > 0.20

    # 2) remaining_path_m=0.04 m 但 direct_goal_dist_m=0.42 m (> goal_tol_m=0.30) 不得被误判为 0.04 m 锁死
    snap_trunc = NavLocomotionSnapshot(
        snapshot_at_s=10.2, valid_until_s=10.7, running=True, goal_id=7, goal_kind="explore",
        path_id=102, mode="explore", state="following", remaining_path_m=0.04, direct_goal_dist_m=0.42,
        desired_forward_axis=0.30, desired_speed_mps=0.80, lookahead_err_rad=0.0,
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=10.2, pose_stale=False, stereo_stale=False,
        grounded=True, path_waypoints_usable=True, in_goal_tol=False, goal_tol_m=0.30,
    )
    assert snap_trunc.effective_remaining_m() == pytest.approx(0.42, abs=1e-6)

    # 3) 前方净空持续硬刹 >=0.40 s 置位 translation_clamped_zero；短暂 0.20 s 擦障不误触发；净空放开后立刻清零防死锁
    for k in range(5):
        t_k = 11.0 + k * 0.05
        snap_blk = NavLocomotionSnapshot(
            snapshot_at_s=t_k, valid_until_s=t_k + 0.4, running=True, goal_id=7, goal_kind="explore",
            path_id=102, mode="explore", state="following", remaining_path_m=2.5, direct_goal_dist_m=2.5,
            desired_forward_axis=0.33, desired_speed_mps=1.0, lookahead_err_rad=0.0,
            clearance_m=(0.75, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
            pose_theta_rad=0.0, pose_at_s=t_k, pose_stale=False, stereo_stale=False,
            grounded=True, path_waypoints_usable=True,
        )
        ctrl.step(snap_blk, ardy_w, fb, sched, now_s=t_k)
    assert ctrl.translation_clamped_zero is False
    for k in range(5, 10):
        t_k = 11.0 + k * 0.05
        snap_blk = NavLocomotionSnapshot(
            snapshot_at_s=t_k, valid_until_s=t_k + 0.4, running=True, goal_id=7, goal_kind="explore",
            path_id=102, mode="explore", state="following", remaining_path_m=2.5, direct_goal_dist_m=2.5,
            desired_forward_axis=0.33, desired_speed_mps=1.0, lookahead_err_rad=0.0,
            clearance_m=(0.75, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
            pose_theta_rad=0.0, pose_at_s=t_k, pose_stale=False, stereo_stale=False,
            grounded=True, path_waypoints_usable=True,
        )
        ctrl.step(snap_blk, ardy_w, fb, sched, now_s=t_k)
    assert ctrl.translation_clamped_zero is True
    # 净空恢复开阔，哪怕 ARDY 当前因刚刹脚报 v_fwd_mps=0.0，也必须立刻解除 translation_clamped_zero
    snap_open = NavLocomotionSnapshot(
        snapshot_at_s=11.55, valid_until_s=12.05, running=True, goal_id=7, goal_kind="explore",
        path_id=102, mode="explore", state="following", remaining_path_m=2.5, direct_goal_dist_m=2.5,
        desired_forward_axis=0.33, desired_speed_mps=1.0, lookahead_err_rad=0.0,
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=11.55, pose_stale=False, stereo_stale=False,
        grounded=True, path_waypoints_usable=True,
    )
    ardy_braked = ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.0, path_chase_active=True, chunk_goal_id=7)
    ctrl.step(snap_open, ardy_braked, MotionFeedbackSample(available=True, horizontal_speed_mps=0.0, grounded=True), sched, now_s=11.55)
    assert ctrl.translation_clamped_zero is False

    # 4) 已知路径急弯（90° L 形折点在 0.8 m 前）前瞻检测 + 提前降速 + 抑制折点前多余 walking 预取 + notify_turn_takeover 原地刹脚
    l_follower = PathFollower([(0.0, 0.0), (0.8, 0.0), (0.8, 2.0)])
    csnap = l_follower.ardy_chase_snapshot((0.0, 0.0), 0.0, horizon_m=3.6)
    assert csnap["sharp_turn_dist_m"] is not None and 0.4 <= csnap["sharp_turn_dist_m"] <= 1.1
    assert abs(csnap["sharp_turn_rad"]) >= math.radians(85.0)
    # 急弯前瞻主动降速：前 0.8 s 入弯路点位移明显低于同速直道（出弯后再自然恢复巡航速）
    wps_str, _, _, _, _ = build_chase_waypoints_local(
        {"points_local": ((0.0, 0.0), (1.0, 0.0), (2.5, 0.0)), "remaining_m": 2.5, "reaches_goal": False, "cruise_speed_mps": 1.1},
        stride_scale=0.6277, cur_speed_mps=1.0, is_starting=False,
    )
    wps_bend, _, _, _, _ = build_chase_waypoints_local(
        {**csnap, "cruise_speed_mps": 1.1},
        stride_scale=0.6277, cur_speed_mps=1.0, is_starting=False,
    )
    d_str_f15 = math.hypot(wps_str[1]["forward"], wps_str[1]["right"]) * 0.6277
    d_bend_f15 = math.hypot(wps_bend[1]["forward"], wps_bend[1]["right"]) * 0.6277
    assert d_bend_f15 < d_str_f15 - 0.12

    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    walk_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.05 * i] for i in range(40)],
        "root_heading": [0.0 for _ in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _WalkStub:
        def __init__(self) -> None:
            self.calls = 0

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True}

        def step(self, payload, timeout_s=None):
            self.calls += 1
            return {
                "ok": True, "seq": self.calls, "fps": 20.0, "frames": 40,
                "generation_ms": 120.0, "branch_frame": payload.get("branch_frame"),
                "pose": walk_pose,
            }

    now = [600.0]
    ctx = [MotionContext(v_fwd_mps=1.0, nav_mode="walking", navigation=True, path_target=csnap)]
    stub = _WalkStub()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(),
        SafetyConfig(),
        client=stub,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    # 推入普通 walking 预取窗（剩余 ~0.95 s < 1.25 s），因 0.8 m 前有已知 90° 急弯且剩余 >0.40 s，必须抑制多余 2 s 行走预取
    now[0] += 1.00
    calls_before = stub.calls
    assert bridge.step_once_for_test() is False
    assert stub.calls == calls_before

    # notify_turn_takeover() 同步对在播 walking 段加上 _hard_stop_brake，杜绝等 turning 段时原地空走
    bridge.notify_turn_takeover()
    assert bridge._current_chunk is not None and bridge._current_chunk.drive_revoked is True
    assert bridge._hard_stop_brake is not None and bridge._hard_stop_brake[2] == bridge._current_chunk.seq
    fr_braked = bridge.latest_frame()
    assert fr_braked is not None and fr_braked.in_place is True


def test_stale_stop_idle_never_overwrites_resumed_walk_or_triggers_reset():
    """回归实测 stutter_live_02（t=0.94..1.77, t=2.06, t=3.04..3.84, t=4.47..5.23）：
    1) 短时擦障/急停触发的迟到 idle（含 prompt_hard_stop）在导航已恢复 walking 时必须丢弃，绝不覆盖在播 walking；
    2) 已过期的 idle 即使触发 hand_rot_jitter 健康看门狗，也不得置 _pending_reset=True 拖累后续 walking 走 780 ms 重置；
    3) 非 path_chase 行走段遭遇单拍 desired_speed_mps 跌落时 cruise_speed_cap 保底 >= 0.85 m/s，不砸成 av=0.12；
    4) walking -> turning 裁静态起转前摇时不受正常摆臂手部回落（>8 cm）打断。"""
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
    )
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample,
        LocomotionController,
        MotionFeedbackSample,
        NavLocomotionSnapshot,
        SchedulerHeadingSample,
    )
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig

    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    walk_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.05 * i] for i in range(40)],
        "root_heading": [0.0 for _ in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    idle_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.0] for _ in range(40)],
        "root_heading": [0.0 for _ in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    # 模拟待机段蹲塌/抖动坏帧（hip y 降到 0.50 -> 必触发 idle_crouch_drift / 不健康）
    bad_idle_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.50, 0.0] for _ in range(40)],
        "root_heading": [0.0 for _ in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    now = [700.0]
    ctx = [MotionContext(v_fwd_mps=1.0, nav_mode="walking", navigation=True)]

    class _LateIdleClient:
        def __init__(self) -> None:
            self.seq = 0
            self.mode = "good_idle"

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True}

        def step(self, payload, timeout_s=None):
            self.seq += 1
            p = str(payload.get("prompt", "")).lower()
            if "stops" in p or "stands" in p:
                # 推理期间导航恢复行走！
                ctx[0] = MotionContext(v_fwd_mps=1.0, nav_mode="walking", navigation=True)
                pose = bad_idle_pose if self.mode == "bad_idle" else idle_pose
            else:
                pose = walk_pose
            return {
                "ok": True, "seq": self.seq, "fps": 20.0, "frames": 40,
                "generation_ms": 120.0, "branch_frame": payload.get("branch_frame"),
                "pose": pose,
            }

    cli = _LateIdleClient()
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
    assert bridge._current_chunk is not None and bridge._current_chunk.regime == "walking"

    # 1) 迟到的 soft_inplace_stop idle 绝不能覆盖已经恢复行走的 walking 段
    now[0] += 0.25
    bridge.notify_locomotion_stopped(clear_style=False, axes_zeroed=True)
    ctx[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", navigation=True)
    cli.mode = "good_idle"
    assert bridge.step_once_for_test() is True
    assert bridge._current_chunk is not None and bridge._current_chunk.regime == "walking"

    # 2) 已过期的不健康 idle 绝不能置 _pending_reset=True 或累加 _rejected_chunks
    now[0] += 0.15
    ctx[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", navigation=True)
    cli.mode = "bad_idle"
    assert bridge.step_once_for_test() is True
    assert bridge._pending_reset is False
    assert bridge._rejected_chunks == 0

    # 3) cruise_speed_cap 在非 path_chase 段单拍 desired_speed_mps=0.08 时保底 >=0.85 m/s，不砸成 av=0.12
    ctrl = LocomotionController(mode="unified")
    snap_dip = NavLocomotionSnapshot(
        snapshot_at_s=30.0, valid_until_s=30.5, running=True, goal_id=11, goal_kind="explore",
        mode="explore", state="following", remaining_path_m=2.5, direct_goal_dist_m=2.5,
        desired_forward_axis=0.12, desired_speed_mps=0.08, lookahead_err_rad=0.0,
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=30.0, pose_stale=False, stereo_stale=False,
        grounded=True, path_waypoints_usable=True,
    )
    dec_dip = ctrl.step(
        snap_dip,
        ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.80, path_chase_active=False, chunk_goal_id=11),
        MotionFeedbackSample(available=True, horizontal_speed_mps=0.75, grounded=True),
        SchedulerHeadingSample(available=True),
        now_s=30.0,
    )
    assert dec_dip.approved_v_fwd_mps == pytest.approx(0.80, abs=1e-4)
    assert "cruise_speed_cap" not in dec_dip.reasons


def test_live_1231_start_decel_stop_freeze_replan_gate_and_tight_goal_lateral_clamp():
    """回归实机 goto_01 / explore_01（2026-12-31）：
    1) build_chase_waypoints_local 起步 0.65 s 柔和斜坡消除首步猛蹲冲刺，终点减速 a_brake=0.72 提前收速；
    2) WALK_STYLE_STAGE_PROMPTS 到达提示词不再包含 'glancing gently around' 且 8 条风格保持互异；
    3) goal_approach_active 在近障/贴墙时严格归零侧移，杜绝把角色侧推撞上障碍物；
    4) 已停稳的 goal_approach 到点后提前预取普通快速待机（~0.85 s），不触发耗时 ~1.9 s 的 joint_targets；
    5) explore 顺直走廊常规 path_id 递增不腰斩当前巡航段，真弯道改道仍立即抢占。"""
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
        WALK_STYLE_STAGE_PROMPTS,
        build_chase_waypoints_local,
    )
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample,
        LocomotionController,
        MotionFeedbackSample,
        NavLocomotionSnapshot,
        SchedulerHeadingSample,
    )

    # 1) 温和起步斜坡 + 提前减速
    ws_stride = 0.8314 * 0.755
    wps_start, reaches_s, _, _, _ = build_chase_waypoints_local(
        {
            "path_id": 1,
            "points_local": ((0.0, 0.0), (1.0, 0.0), (2.5, 0.0), (4.0, 0.0)),
            "remaining_m": 4.0,
            "reaches_goal": False,
            "cruise_speed_mps": 1.15,
        },
        stride_scale=ws_stride,
        cur_speed_mps=0.0,
        is_starting=True,
    )
    assert reaches_s is False
    # Round 5: 直线起步采用 S1 A/B 胜出的极稀疏 2 点 [23, 39]，且保留 0.65 s 温和斜坡（f23 约 0.93 m，远低于旧 0.36 s 的 ~1.18 m）
    assert [w["frame"] for w in wps_start] == [23, 39]
    d23_world = math.hypot(wps_start[0]["forward"], wps_start[0]["right"]) * ws_stride
    assert 0.80 <= d23_world <= 1.05

    # 弯道起步仍输出 5 点弧线且首点受 0.65 s 温和斜坡约束（0.10-0.22 m）
    wps_curve_start, reaches_cs, _, _, _ = build_chase_waypoints_local(
        {
            "path_id": 1,
            "points_local": ((0.0, 0.0), (0.8, -0.18), (1.6, -0.65), (2.4, -1.35)),
            "remaining_m": 4.0,
            "reaches_goal": False,
            "cruise_speed_mps": 1.15,
        },
        stride_scale=ws_stride,
        cur_speed_mps=0.0,
        is_starting=True,
    )
    assert reaches_cs is False
    assert [w["frame"] for w in wps_curve_start] == [7, 15, 23, 31, 39]
    d0_world = math.hypot(wps_curve_start[0]["forward"], wps_curve_start[0]["right"]) * ws_stride
    assert 0.10 <= d0_world <= 0.22  # 旧 0.36 s 斜坡约 0.27 m 导致首步深蹲冲刺

    wps_ga, reaches_ga, _, _, _ = build_chase_waypoints_local(
        {
            "path_id": 2,
            "points_local": ((0.0, 0.0), (0.4, 0.0), (0.8, 0.0), (1.15, 0.0)),
            "remaining_m": 1.15,
            "reaches_goal": True,
            "cruise_speed_mps": 1.15,
        },
        stride_scale=ws_stride,
        cur_speed_mps=1.04,
        is_starting=False,
    )
    assert reaches_ga is True
    # 0.40 s -> 0.80 s 的位移应已低于满速巡航（0.40 * 1.04 = 0.416 m），证明从 >0.8 m 起就在收速
    assert len(wps_ga) >= 3
    d_first = wps_ga[0]["forward"] * ws_stride
    d_second = (wps_ga[1]["forward"] - wps_ga[0]["forward"]) * ws_stride
    assert d_second < d_first

    # 2) 到达提示词去掉 "glancing gently around" 且 8 条仍互不重复
    ga_prompts = [m["goal_approach"] for m in WALK_STYLE_STAGE_PROMPTS.values()]
    assert len(set(ga_prompts)) == 8
    assert all("glancing" not in p.lower() for p in ga_prompts)

    # 3) 贴墙/贴障 goal_approach 严禁透传侧移
    ctrl = LocomotionController(mode="unified")
    snap_tight = NavLocomotionSnapshot(
        snapshot_at_s=50.0, valid_until_s=50.5, running=True, goal_id=19, goal_kind="explore",
        mode="explore", state="following", remaining_path_m=0.95, direct_goal_dist_m=0.95,
        desired_forward_axis=0.25, desired_speed_mps=0.80, lookahead_err_rad=0.0,
        clearance_m=(1.35, 0.65, 2.20), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=50.0, pose_stale=False, stereo_stale=False,
        grounded=True, path_waypoints_usable=True,
    )
    dec_tight = ctrl.step(
        snap_tight,
        ArdyMotionSample(
            active=True, regime="walking", v_fwd_mps=0.60, v_right_mps=-0.30,
            path_chase_active=True, goal_approach_active=True, chunk_goal_id=19,
        ),
        MotionFeedbackSample(available=True, horizontal_speed_mps=0.55, grounded=True),
        SchedulerHeadingSample(available=True),
        now_s=50.0,
    )
    assert dec_tight.approved_v_right_mps == pytest.approx(0.0, abs=1e-6)
    assert dec_tight.axis_horizontal == pytest.approx(0.0, abs=1e-6)

    # 4) & 5) Bridge 回归：顺直 path_id 刷新不抢占、真弯道立刻抢占、停稳 goal_approach 提前预取且不发 joint_targets
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    walk_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.05 * i] for i in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    settled_ga_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.04 * min(i, 12)] for i in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _Client:
        def __init__(self) -> None:
            self.payloads: list[dict[str, object]] = []
            self.pose_next = walk_pose

        def health(self, timeout_s=None):
            return {
                "ready": True,
                "pcvr_supported": True,
                "pcvr_path_waypoints": True,
                "pcvr_joint_targets": True,
                "pcvr_root_y": True,
            }

        def step(self, payload, timeout_s=None):
            self.payloads.append(dict(payload))
            return {
                "ok": True, "seq": len(self.payloads), "fps": 20.0, "frames": 40,
                "generation_ms": 120.0, "branch_frame": payload.get("branch_frame"),
                "pose": self.pose_next,
            }

    now = [200.0]
    ctx = [
        MotionContext(
            v_fwd_mps=1.05, nav_mode="walking", navigation=True,
            path_target={
                "goal_id": 77, "path_id": 10,
                "points_local": ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.5, 0.0)),
                "remaining_m": 3.5, "reaches_goal": False, "cruise_speed_mps": 1.1,
            },
        )
    ]
    cli = _Client()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.90),
        BodyProfile(), SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    assert len(cli.payloads) == 1

    # 0.35 s 后 explore 建图刷新递增 path_id=11 但仍在顺直走廊内（偏角 ~6°）-> 不得腰斩重生成
    now[0] += 0.35
    ctx[0] = MotionContext(
        v_fwd_mps=1.05, nav_mode="walking", navigation=True,
        path_target={
            "goal_id": 77, "path_id": 11,
            "points_local": ((0.0, 0.0), (0.8, -0.07), (1.6, -0.16), (3.2, -0.28)),
            "remaining_m": 3.2, "reaches_goal": False, "cruise_speed_mps": 1.1,
        },
    )
    assert bridge.step_once_for_test() is False
    assert len(cli.payloads) == 1

    # 前方出现实质左弯（0.8 m 偏角 >25°）且 path_id=12 -> 立即抢占改道
    now[0] += 0.10
    ctx[0] = MotionContext(
        v_fwd_mps=1.05, nav_mode="walking", navigation=True,
        path_target={
            "goal_id": 77, "path_id": 12,
            "points_local": ((0.0, 0.0), (0.7, -0.45), (1.2, -1.15), (1.8, -1.95)),
            "remaining_m": 2.8, "reaches_goal": False, "cruise_speed_mps": 1.1,
        },
    )
    assert bridge.step_once_for_test() is True
    assert len(cli.payloads) >= 2
    assert bridge._next_chunk is not None or (bridge._current_chunk is not None and bridge._current_chunk.path_id == 12)

    # 已停稳的 goal_approach 到点切回 idle：剩 0.80 s 就提前预取快速待机，且绝不发耗时 joint_targets
    cli.pose_next = settled_ga_pose
    now[0] += 0.10
    ctx[0] = MotionContext(
        v_fwd_mps=1.0, nav_mode="walking", navigation=True,
        path_target={
            "goal_id": 77, "path_id": 13,
            "points_local": ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0)),
            "goal_xy_m": (5.0, 0.0), "remaining_m": 1.0, "reaches_goal": True, "cruise_speed_mps": 1.0,
        },
    )
    assert bridge.step_once_for_test() is True
    now[0] += 0.20
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk is not None and bridge._current_chunk.goal_approach is True
    # 走到第 1.15 s（已停稳，剩 0.80 s > 旧 0.45 s）并到点软停
    idle_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.0] for _ in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    cli.pose_next = idle_pose
    now[0] = bridge._current_chunk.started_at + 1.15
    assert bridge.latest_frame() is not None
    bridge.notify_locomotion_stopped(clear_style=True, axes_zeroed=True)
    ctx[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", navigation=False)
    assert bridge.step_once_for_test() is True
    last_p = cli.payloads[-1]
    assert last_p["constraint_mode"] == "free"
    assert "joint_targets" not in last_p


def test_live_1231_round3_footwork_swap_no_pop_counter_turn_and_buf_guards():
    """Round 3 实机复测问题回归：
    1) plan_in_place_stop：前脚已在髋下无需移动而滞后脚距 25 cm 时，即使 contacts 偏向滞后脚也立即互换让滞后脚第一拍收拢（无 0.24 s 僵直），且抬脚 >= 4.5 cm；
    2) sample_root_yaw_delta：左转段（turn_sign=+1）偶发反向骨盆回弹被归零，绝不向调度器透传右转 -8°；
    3) 探索中 goal_approach 段遇到更远前沿（remaining_m > 1.85 m）或提前减速（<=0.18 m/s）时及时抢占续走并保持柔和起步斜坡；
    4) 已硬刹住的 walking 段在 _hard_stop_until 过期后仍走 prompt_hard_stop 原位站定，不退回 braking_from_walk 重试拖空 buf；
    5) goal_approach 剩余缓冲 <= 1.55 s 触发原位软停时跳过耗时 joint_targets，避免播空冻帧；
    6) _activate_chunk_locked 在 finish_landing 已过期时不把 _blend_from 的足底单帧瞬移到终态。"""
    import math
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
        _MotionChunk,
    )
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig
    from neko_anyadance_body.backend.model import DeviceState, FrameState

    # 1) 前脚已在髋下（对齐 goto_02 t=6.500 真实几何：hip_off_z=+0.05, heel_off_z=-0.10）、右脚滞后 ~25 cm，
    #    即使 contacts 仍报右脚着地也互换让右脚第一拍立刻抬脚收拢
    f_split = _frame(_STRIDE)
    hx, hy, hz = f_split.devices["hip"].position
    f_split.devices["left_foot"] = DeviceState(
        position=(hx - 0.06, 0.26, hz + 0.11),
        rotation=(0.0, 0.0, 0.0, 1.0),
    )
    f_split.devices["right_foot"] = DeviceState(
        position=(hx + 0.25, 0.2636, hz + 0.36),
        rotation=(0.0, 0.0, 0.0, 1.0),
    )
    stop = plan_in_place_stop(f_split, _MODEL, (0.0, 0.0, 1.0, 1.0))
    assert stop.swing.name == "right_foot"
    assert stop.support.name == "left_foot"
    assert stop.duration_s == pytest.approx(0.24, abs=1e-4)
    assert stop.swing.lift >= 0.045

    # 2) sample_root_yaw_delta 屏蔽左转段中的反向负偏航回弹
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    pose_idle = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.0] for _ in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _Cli:
        def __init__(self):
            self.payloads: list[dict] = []
            self.pose_next = pose_idle

        def health(self, *, timeout_s=None):
            return {
                "ready": True,
                "pcvr_supported": True,
                "pcvr_path_waypoints": True,
                "pcvr_joint_targets": True,
                "pcvr_root_y": True,
                "text_encoder_mode": "minilm_onnx",
            }

        def step(self, payload, *, timeout_s=None):
            self.payloads.append(dict(payload))
            return {"ok": True, "seq": len(self.payloads) + 30, "fps": 20.0, "frames": 40, "pose": self.pose_next}

        def reset(self, session_id, *, timeout_s=1.5):
            return {"ok": True}

    now = [200.0]
    ctx = [MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=False)]
    cli = _Cli()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.6),
        BodyProfile(),
        SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None

    # 构造一个左转段（turn_sign=+1），其中第 0..4 帧出现 -10° 骨盆反向回弹，第 5..10 帧正常左转 +15°
    anchors = []
    for i in range(40):
        if i <= 4:
            ang = -math.radians(2.5 * i)
        else:
            ang = -math.radians(10.0) + math.radians(3.0 * (i - 4))
        anchors.append((ang, (0.0, 0.0)))
    left_turn_chunk = _MotionChunk(
        seq=55,
        prompt="A person turns around to the left.",
        stabilize_mode="turning",
        fps=20.0,
        frames=[f_split.clone() for _ in range(40)],
        started_at=now[0],
        regime="turning",
        turn_sign=1.0,
        frame_anchors=anchors,
    )
    with bridge._lock:
        bridge._current_chunk = left_turn_chunk
        bridge._next_chunk = None
    dy_recoil, reg_r, ok_r = bridge.sample_root_yaw_delta(window_s=0.10, lead_s=0.0)
    assert ok_r is True and reg_r == "turning"
    assert dy_recoil == 0.0  # 反向回弹被归零，不向外透传右转 -5°/-8°
    now[0] += 0.30
    dy_fwd, _, _ = bridge.sample_root_yaw_delta(window_s=0.10, lead_s=0.0)
    assert math.degrees(dy_fwd) > 4.0  # 正常左转仍 1:1 透传

    # 3) 探索中 goal_approach 段遇到更远前沿（remaining_m=2.6 m，reaches_goal 仍为 True）立即抢占续走
    walk_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.045 * t] for t in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    cli.pose_next = walk_pose
    ga_chunk = _MotionChunk(
        seq=43,
        prompt="A person slows smoothly to a natural upright stop at the destination and settles calmly.",
        stabilize_mode="walking",
        fps=20.0,
        frames=[f_split.clone() for _ in range(40)],
        started_at=now[0],
        regime="walking",
        navigation=True,
        path_chase=True,
        goal_approach=True,
        goal_arrive_s=1.20,
        goal_xy_m=(1.0, 0.0),
        goal_id=5,
        path_id=10,
        root_vels=[(0.8, 0.0) if i < 20 else (0.05, 0.0) for i in range(40)],
        target_speed_mps=0.8,
    )
    with bridge._lock:
        bridge._current_chunk = ga_chunk
        bridge._next_chunk = None
    now[0] += 0.50
    ctx[0] = MotionContext(
        v_fwd_mps=1.0,
        nav_mode="walking",
        navigation=True,
        path_target={
            "goal_id": 5,
            "path_id": 10,  # 即使 path_id 尚未变更、reaches_goal 仍为 True，只要新前沿距离 >1.85 m 仍须立即续走
            "points_local": ((0.0, 0.0), (1.3, 0.0), (2.6, 0.0)),
            "goal_xy_m": (4.0, 0.0),
            "remaining_m": 2.6,
            "reaches_goal": True,
            "cruise_speed_mps": 1.1,
        },
    )
    calls_before = len(cli.payloads)
    assert bridge.step_once_for_test() is True
    assert len(cli.payloads) == calls_before + 1

    # 4) 已硬刹住的 walking 段即使 _hard_stop_until 已过期，仍走 prompt_hard_stop 原位站定，不退回 braking_from_walk
    cli.pose_next = pose_idle
    braked_walk = _MotionChunk(
        seq=50,
        prompt="A person walks forward upright.",
        stabilize_mode="walking",
        fps=20.0,
        frames=[f_split.clone() for _ in range(40)],
        started_at=now[0] - 0.95,
        regime="walking",
        navigation=True,
        target_speed_mps=1.1,
    )
    with bridge._lock:
        bridge._current_chunk = braked_walk
        bridge._next_chunk = None
        bridge._queued_after_next = None
        bridge._hard_stop_until = now[0] - 0.20  # 过期
        bridge._soft_inplace_stop_until = 0.0
        bridge._hard_stop_brake = (now[0] - 0.90, 0.05, braked_walk.seq)
        bridge._hard_stop_footdown = None
    ctx[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", navigation=False)
    assert bridge.step_once_for_test() is True
    p_stop = cli.payloads[-1]
    assert p_stop["constraint_mode"] == "free"
    assert "stops promptly in place" in p_stop["prompt"].lower()

    # 5) goal_approach 剩余缓冲 <= 1.55 s 触发原位软停时跳过耗时 joint_targets
    ga_mid = _MotionChunk(
        seq=23,
        prompt="A person slows smoothly to a natural upright stop at the destination and settles calmly.",
        stabilize_mode="walking",
        fps=20.0,
        frames=[f_split.clone() for _ in range(40)],
        started_at=now[0] - 0.60,  # cur_rem_now = 1.35 s <= 1.55 s
        regime="walking",
        navigation=True,
        path_chase=True,
        goal_approach=True,
        root_vels=[(0.65, 0.0) for _ in range(40)],
        target_speed_mps=0.85,
    )
    with bridge._lock:
        bridge._current_chunk = ga_mid
        bridge._next_chunk = None
        bridge._queued_after_next = None
        bridge._hard_stop_until = 0.0
        bridge._hard_stop_brake = None
        bridge._hard_stop_footdown = None
        bridge._last_sampled_frame = f_split.clone()
    bridge.notify_locomotion_stopped(clear_style=False, axes_zeroed=True)
    ctx[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", navigation=False)
    assert bridge.step_once_for_test() is True
    p_arr = cli.payloads[-1]
    assert p_arr["constraint_mode"] == "free"
    assert "joint_targets" not in p_arr

    # 6) _activate_chunk_locked 在 finish_landing 已过期时不把 _blend_from 的右脚单帧瞬移到终态
    rf_before = f_split.devices["right_foot"].position
    expired_idle = _MotionChunk(
        seq=60,
        prompt="A person stops smoothly in place and stands calmly upright.",
        stabilize_mode="idle",
        fps=20.0,
        frames=[f_split.clone() for _ in range(40)],
        regime="idle",
        navigation=True,
        is_stop_settle=True,
    )
    with bridge._lock:
        bridge._current_chunk = ga_mid
        bridge._hard_stop_brake = (now[0] - 1.0, 0.60, ga_mid.seq)
        bridge._hard_stop_footdown = (
            stop.swing.name, stop.swing.start[1], stop.swing.end[1],
            now[0] - 1.0,  # 已过 1.0 s >> stop.duration_s + 0.15
            stop.duration_s, None, ((stop.support.name, stop.support.start[0], stop.support.start[2]),), stop,
        )
        bridge._last_sampled_frame = f_split.clone()
        bridge._blend_started_at = None
        bridge._activate_chunk_locked(expired_idle, now[0])
        assert bridge._blend_from is not None
        assert bridge._blend_from.devices["right_foot"].position == pytest.approx(rf_before, abs=1e-4)


def test_live_1231_round4_retry_brake_pin_flamingo_landing_telemetry_and_turn_tail():
    """Round 4 实机复测问题回归：
    1) _hard_stop_brake 冻结弯道 walking 段后触发质量重抽时，retry_bf 必须钉死原 brake_frame（绝不按墙钟跳到第 40 帧引发 +111° / 0.85 m 瞬移）；
    2) _plan_hard_stop_footdown(pin_support_feet=False)：即使 contacts 误报双脚着地 (1,1,1,1)，右脚悬高 +8.8 cm 仍触发落脚，
       且 _apply_hard_stop_footdown 把踮脚摆动脚滚平落到地面（消除 +6.5~9.1 cm 火烈鸟悬脚）；
    3) retry_count / last_retry_reason 暴露在 snapshot()；prompt_hard_stop 0.42 m 惯性减速不误触 idle_runaway；
       turning->walking 非 path_chase 的 30° 收尾偏航不误触 straight_drift 且限幅 v_fwd_mps <= 1.38；
    4) _recovery_turn 在 ARDY 仍为旧 walking 段期间（WINDOW_S + 0.65 s 内）不发出平脚硬拧；
    5) turning 段末尾在 _next_chunk is None 时通过 ease_turning_tail 平滑延展最后 0.35 s 缓冲。"""
    import math
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
        _MotionChunk,
    )
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample,
        LocomotionController,
        MotionFeedbackSample,
        NavLocomotionSnapshot,
        SchedulerHeadingSample,
    )
    from neko_anyadance_body.backend.ardy_footwork import sole_height
    from neko_anyadance_body.backend.model import DeviceState

    # 1) _plan_hard_stop_footdown + _apply_hard_stop_footdown：左脚单支撑 (1,1,0,0) 且右脚脚尖下垂悬高 +8.8 cm -> 滚平落稳
    f_flam = _frame(_STRIDE)
    hx, hy, hz = f_flam.devices["hip"].position
    f_flam.devices["left_foot"] = DeviceState(
        position=(hx - 0.10, 0.262, hz + 0.08),
        rotation=(0.0, 0.0, 0.0, 1.0),
    )
    # 右脚向前下垂 25°（脚尖接近地面但脚踝追踪器悬高至 0.350 m，+8.8 cm）
    pitch = math.radians(-25.0)
    f_flam.devices["right_foot"] = DeviceState(
        position=(hx + 0.10, 0.350, hz + 0.12),
        rotation=(math.sin(pitch * 0.5), 0.0, 0.0, math.cos(pitch * 0.5)),
    )
    plan_flam = _plan_hard_stop_footdown(_chunk(f_flam, (1.0, 1.0, 0.0, 0.0)), 10.0, 0.0, model=_MODEL)
    assert plan_flam is not None and plan_flam[0] == "right_foot"
    landed_flam = _apply_hard_stop_footdown(f_flam, plan_flam, 10.20, _MODEL)
    # 落地后脚底高度与左脚齐平，且俯仰已被滚平（x 旋转分量归零）
    assert abs(sole_height(landed_flam, "right_foot", _MODEL) - sole_height(landed_flam, "left_foot", _MODEL)) < 0.005
    assert abs(landed_flam.devices["right_foot"].rotation[0]) < 0.01

    # 2) _hard_stop_brake 冻结在第 16 帧后，wall clock 已过 1.8 s（live_f=36），Attempt 1 触发 turn_dir 重抽：
    #    Attempt 2 的 branch_frame 必须仍钉死在 ~16 帧，绝不跳到 40 帧，且 retry_count / last_retry_reason 可观测！
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    bad_turn_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.0] for _ in range(40)],
        "root_heading": [math.radians(5.0 * t / 39.0) for t in range(40)],  # 期望右转 (-1)，实际反方向左转 +5° -> turn_dir
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    good_turn_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.0] for _ in range(40)],
        "root_heading": [-math.radians(60.0 * t / 39.0) for t in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _RetryCli:
        def __init__(self):
            self.payloads: list[dict] = []
            self.responses: list[dict] = []

        def health(self, *, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True, "text_encoder_mode": "minilm_onnx"}

        def step(self, payload, *, timeout_s=None):
            self.payloads.append(dict(payload))
            pose = self.responses.pop(0) if self.responses else good_turn_pose
            return {
                "ok": True,
                "seq": len(self.payloads) + 80,
                "fps": 20.0,
                "frames": 40,
                "branch_frame": payload.get("branch_frame"),
                "pose": pose,
            }

        def reset(self, session_id, *, timeout_s=1.5):
            return {"ok": True}

    now = [300.0]
    ctx = [MotionContext(v_fwd_mps=0.0, yaw_rate_rps=-1.13, nav_mode="turning", navigation=True)]
    cli = _RetryCli()
    cli.responses = [good_turn_pose, bad_turn_pose, good_turn_pose]
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.6),
        BodyProfile(),
        SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None

    # 构造已冻结在第 16 帧（elapsed=0.75 s, stop_span=0.05 s -> brake_el=0.80 s -> frame 16）的左弯 path_chase 段，
    # 但墙钟已走到 started_at + 1.90 s（live_f = 38）
    curved_walk = _MotionChunk(
        seq=77,
        prompt="A person walks around a left bend upright.",
        stabilize_mode="walking",
        fps=20.0,
        frames=[f_flam.clone() for _ in range(40)],
        started_at=now[0] - 1.90,
        regime="walking",
        navigation=True,
        path_chase=True,
        drive_revoked=True,
        stop_span_s=0.05,
        frame_anchors=[(math.radians(3.0 * i), (0.0, -0.05 * i)) for i in range(40)],
    )
    with bridge._lock:
        bridge._current_chunk = curved_walk
        bridge._next_chunk = None
        bridge._hard_stop_brake = (now[0] - 1.15, 0.75, curved_walk.seq)
        bridge._urgent_cutover = True
    cli.payloads.clear()
    assert bridge.step_once_for_test() is True
    assert len(cli.payloads) == 2
    assert int(cli.payloads[0]["branch_frame"]) == 16
    assert int(cli.payloads[1]["branch_frame"]) == 16  # 钉死在 brake_frame=16，绝不跳到 40！
    snap = bridge.snapshot()
    assert snap["retry_count"] >= 1
    assert "turn_dir" in str(snap["last_retry_reason"])

    # 3) turning -> walking 非 path_chase：30° 收尾偏航不误触 straight_drift，且 v_fwd_mps 限幅 <= 1.38
    turn_to_walk_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, 0.04 * t] for t in range(40)],
        "root_heading": [math.radians(30.0 * t / 39.0) for t in range(40)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    cli.responses = [turn_to_walk_pose]
    cli.payloads.clear()
    retries_before = bridge.snapshot()["retry_count"]
    ctx[0] = MotionContext(v_fwd_mps=1.35, yaw_rate_rps=0.0, nav_mode="walking", navigation=True)
    assert bridge.step_once_for_test() is True
    assert len(cli.payloads) == 1  # 未误触 straight_drift 重抽
    assert bridge.snapshot()["retry_count"] == retries_before
    assert float(cli.payloads[0]["v_fwd_mps"]) <= 1.38 + 1e-6

    # 4) prompt_hard_stop 0.42 m 惯性减速但尾速 0.05 m/s -> 不误触 idle_runaway 重抽
    stop_inertia_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.96, min(0.42 / bridge._world_stride_scale(), 0.05 * t)] for t in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    cli.responses = [stop_inertia_pose]
    cli.payloads.clear()
    with bridge._lock:
        bridge._current_chunk = curved_walk
        bridge._next_chunk = None
        bridge._hard_stop_until = now[0] + 0.85
        bridge._hard_stop_brake = (now[0] - 0.1, 0.75, curved_walk.seq)
    ctx[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=False)
    assert bridge.step_once_for_test() is True
    assert len(cli.payloads) == 1

    # 5) _recovery_turn 在 ARDY 仍为旧 walking 段时（1.20 s < WINDOW_S + 0.65 s）不发出平脚硬拧
    ctrl = LocomotionController(mode="unified")
    nav_rec = NavLocomotionSnapshot(
        snapshot_at_s=10.0,
        valid_until_s=15.0,
        running=True,
        mode="explore",
        goal_id=9,
        goal_kind="explore",
        state="turning",
        reason="local_obstacle_turn",
        avoid_turn_rate_rps=-1.13,
        near_obstacle=True,
        stop_reason="near_obstacle",
        pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0,
        pose_at_s=10.0,
        pose_stale=False,
        stereo_stale=False,
        grounded=True,
    )
    ardy_walk = ArdyMotionSample(active=True, chunk_valid=True, regime="walking", yaw_delta_rad=0.0)
    fb_ok = MotionFeedbackSample(available=True, grounded=True, horizontal_speed_mps=0.0)
    sched_zero = SchedulerHeadingSample()
    d0 = ctrl.step(nav_rec, ardy_walk, fb_ok, sched_zero, now_s=10.0)
    d1 = ctrl.step(nav_rec, ardy_walk, fb_ok, sched_zero, now_s=11.20)
    assert d0.phase == "recovery_turn" and d0.turn_correction_deg == 0.0
    assert d1.phase == "recovery_turn" and d1.turn_correction_deg == 0.0
    # 超过 WINDOW_S + 0.65 s (1.50 s) 才低速兜底 <= 2.2°/拍
    d2 = ctrl.step(nav_rec, ardy_walk, fb_ok, sched_zero, now_s=11.60)
    assert d2.phase == "recovery_turn" and abs(d2.turn_correction_deg) <= 2.21

    # 6) ease_turning_tail 在 turning 段最后 0.35 s 无预取段时平滑借用时间避免 buf=0 冻帧
    turn_tail_chunk = _MotionChunk(
        seq=99,
        prompt="A person turns around to the right.",
        stabilize_mode="turning",
        fps=20.0,
        frames=[f_flam.clone() for _ in range(40)],
        started_at=400.0,
        regime="turning",
    )
    turn_tail_chunk.ease_turning_tail(401.70)  # remaining = 0.25 s <= 0.35 s
    assert turn_tail_chunk.tail_start is not None
    turn_tail_chunk.ease_turning_tail(402.00)  # elapsed=0.30 s -> 应推迟 started_at 保持缓冲 > 0
    assert (turn_tail_chunk.duration_s - (402.00 - turn_tail_chunk.started_at)) > 0.03


def test_live_1231_round5_idle_stoop_guard_flat_turn_retry_sparse_start_and_arrival_hysteresis(tmp_path):
    """Round 5 实机复测与真实 ARDY A/B 实测驱动的回归：
    1) 平静待机（calm_idle_free）抽到弯腰低头坏种子（explore_04 ch=177 1.2375 m）时触发 posture_collapse 重抽并注入 root_y=0.94；
    2) 原地转身抽到平脚不抬腿微转（<28° 且全段双脚着地）触发 turn_dir 重抽，且重抽改用明确迈步句式 + cfg_text=2.1（弃用 briskly 2.4）；
    3) 直线起步（is_starting=True, |turn|<=10°）输出 S1 A/B 胜出的极稀疏 2 点目标 [23, 39]，弯道起步保留 5 点弧线；
    4) TurnProgressMonitor 在 ARDY 尚未切入 turning 时把 turn_assist 限速压到 <=28°/s，切入后 <=38°/s；
    5) OnlineNavigator._build_locomotion_snapshot 进入 goal_tol 后具备 +8 cm 退出迟滞，4 cm 定位微跳不踢回 replanning。"""
    import math
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
        build_chase_waypoints_local,
    )
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample,
        SchedulerHeadingSample,
        TurnProgressMonitor,
    )

    # 1) 直线起步输出极稀疏 2 点 [23, 39]（无前 0.75 s 硬时间点），弯道起步保留 5 点
    wps_str, reaches_str, _, _, _ = build_chase_waypoints_local(
        {
            "points_local": ((0.0, 0.0), (1.0, 0.0), (2.2, 0.0)),
            "remaining_m": 2.2,
            "reaches_goal": False,
            "cruise_speed_mps": 1.05,
        },
        stride_scale=0.628,
        cur_speed_mps=0.0,
        is_starting=True,
    )
    assert reaches_str is False
    assert [w["frame"] for w in wps_str] == [23, 39]

    # 2) calm_idle_free 弯腰坏种子触发 posture_collapse + root_y=0.94；平脚微转触发 turn_dir + 迈步句式 cfg=2.1
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    # 脊柱前倾 55° 导致 head_y 比值跌破 0.86（模拟 ch=177 1.2375 m 弯腰待机）
    rad55 = math.radians(55.0)
    rx55 = [[1.0, 0.0, 0.0], [0.0, math.cos(rad55), -math.sin(rad55)], [0.0, math.sin(rad55), math.cos(rad55)]]
    upright_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.95, 0.0] for _ in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    stoop_idle_pose = {
        "local_rot_mats": [
            ([eye] * 27 if t == 0 else [eye, rx55] + [eye] * 25)
            for t in range(40)
        ],
        "root_positions": [[0.0, 0.95 if t == 0 else 0.88, 0.0] for t in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    flat_turn_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.95, 0.0] for _ in range(40)],
        "root_heading": [-math.radians(20.0 * t / 39.0) for t in range(40)],  # 20° < 28° 且全段双脚着地 -> 平脚转盘
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    stepping_turn_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.95, 0.0] for _ in range(40)],
        "root_heading": [-math.radians(55.0 * t / 39.0) for t in range(40)],
        "foot_contacts": [
            ([1.0, 1.0, 0.0, 0.0] if 8 <= t <= 16 else [1.0, 1.0, 1.0, 1.0])
            for t in range(40)
        ],
    }

    class _Cli5:
        def __init__(self):
            self.payloads: list[dict] = []
            self.responses: list[dict] = []

        def health(self, *, timeout_s=None):
            return {
                "ready": True,
                "pcvr_supported": True,
                "pcvr_path_waypoints": True,
                "pcvr_root_y": True,
                "text_encoder_mode": "minilm_onnx",
            }

        def step(self, payload, *, timeout_s=None):
            self.payloads.append(dict(payload))
            pose = self.responses.pop(0) if self.responses else upright_pose
            return {"ok": True, "seq": len(self.payloads) + 10, "fps": 20.0, "frames": 40, "pose": pose}

        def reset(self, session_id, *, timeout_s=1.5):
            return {"ok": True}

    now = [500.0]
    ctx = [MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=False)]
    cli = _Cli5()
    cli.responses = [upright_pose, stoop_idle_pose, upright_pose, flat_turn_pose, stepping_turn_pose]
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.9),
        BodyProfile(),
        SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    # 下一段 calm_idle_free 抽到 stoop_idle_pose -> 必须触发 posture_collapse 并带 root_y=0.94 重抽
    now[0] += 1.25
    cli.payloads.clear()
    assert bridge.step_once_for_test() is True
    assert len(cli.payloads) == 2
    assert "posture_collapse" in str(bridge.snapshot()["last_retry_reason"])
    assert cli.payloads[1].get("waypoints_local") and cli.payloads[1]["waypoints_local"][-1].get("root_y") == 0.94

    # 切入原地右转抽到 flat_turn_pose（20° 平脚无离地）-> 必须触发 turn_dir 并换用迈步句式 + cfg_text=2.1
    ctx[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=-1.13, nav_mode="turning", navigation=True)
    cli.payloads.clear()
    assert bridge.step_once_for_test() is True
    assert len(cli.payloads) == 2
    assert "turn_dir" in str(bridge.snapshot()["last_retry_reason"])
    assert cli.payloads[1]["cfg_text"] == pytest.approx(2.1)
    assert "takes steps and turns around" in cli.payloads[1]["prompt"].lower()
    assert "briskly" not in cli.payloads[1]["prompt"].lower()

    # 3) TurnProgressMonitor：ARDY 仍在 idle 时 turn_assist 限速 <=28°/s，切入 turning 后 <=38°/s（首拍与锚定拍均生效）
    mon = TurnProgressMonitor()
    ardy_idle = ArdyMotionSample(active=True, regime="idle")
    res_idle = None
    for k in range(11):
        res_idle = mon.update(
            now_s=1.0 + k * 0.1, dt_s=0.1, goal_id=1, lookahead_err_rad=math.radians(55.0),
            requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=0.0,
            pose_at_s=1.0 + k * 0.1, pose_stale=False, map_yaw_rev=0, ardy=ardy_idle,
            sched=SchedulerHeadingSample(available=True),
        )
        if k >= 9:
            assert res_idle.action == "assist"
            assert res_idle.speed_dps is not None and res_idle.speed_dps <= 28.0 + 1e-6

    mon2 = TurnProgressMonitor()
    ardy_turn = ArdyMotionSample(active=True, regime="turning", chunk_valid=True, yaw_delta_rad=0.0)
    res_turn = None
    for k in range(11):
        res_turn = mon2.update(
            now_s=10.0 + k * 0.1, dt_s=0.1, goal_id=2, lookahead_err_rad=math.radians(55.0),
            requested_turn_rate_rps=math.radians(65.0), pose_theta_rad=0.0,
            pose_at_s=10.0 + k * 0.1, pose_stale=False, map_yaw_rev=0, ardy=ardy_turn,
            sched=SchedulerHeadingSample(available=True),
        )
        if k >= 9:
            assert res_turn.action == "assist"
            assert res_turn.speed_dps is not None and res_turn.speed_dps <= 38.0 + 1e-6

    # 4) OnlineNavigator._build_locomotion_snapshot 到点容差 +8 cm 退出迟滞（0.30 -> 0.38 m）
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

    clk = [600.0]
    nav = OnlineNavigator(
        motion_history=lambda: (), send_move=lambda _f, _ms: None,
        send_turn=lambda _deg: None, stop_motion=lambda: None,
        drive_block_reason=lambda: None, cfg=OnlineNavConfig(world_scale=0.755),
        clock=lambda: clk[0], record_root=tmp_path,
    )
    nav._pose_at = 600.0
    nav._stereo_at = 600.0

    def _snap_at(goal_id: int, dist_m: float):
        return nav._build_locomotion_snapshot(
            tick=600.0, mode="goto", goal_id=goal_id, goal_kind="goto",
            goal_xy_m=(dist_m, 0.0), follower=None,
            out={"state": "replanning", "remaining_m": dist_m},
            step_info={}, forward_axis=0.0, turn_rate_rps=0.0,
            est={"state": "localized", "xy": (0.0, 0.0), "theta": 0.0},
            near_eff=False, steep_drop=False, goal_err_rad=0.0,
        )

    assert _snap_at(1, 0.34).in_goal_tol is False  # 未进入容差：0.34 > 0.30
    assert _snap_at(1, 0.27).in_goal_tol is True   # 首次进入：0.27 <= 0.30
    assert _snap_at(1, 0.35).in_goal_tol is True   # 定位微跳 +8 cm 内（0.35 <= 0.38）仍保持 in_goal_tol
    assert _snap_at(2, 0.35).in_goal_tol is False  # 换新目标 goal_id=2 不继承旧迟滞
    assert _snap_at(1, 0.40).in_goal_tol is False  # 超过 0.38 退出迟滞并清空记忆
    assert _snap_at(1, 0.35).in_goal_tol is False  # 清空后回到严格 0.30 门槛


def test_live_1231_round6_hard_stop_preserves_nav_settle_turn_cancel_revokes_handoff_and_turn_quality():
    """Round 6 实机与离线门禁回归（goto_05 / explore_05 P0/P1/P2）：
    1) P0：停稳后遇近障置位 _hard_stop_until 时，续播 idle 段仍保持 navigation_settle=True 且零平脚回中倒滑；
    2) P0：原地转身中途被 notify_hard_stop(keep_turning=False) 打断时置位 cur.drive_revoked=True，
       切入 idle 不向 BodyScheduler 泄露 yaw_handoff 猛甩朝向；
    3) P1：原地转身护栏同时拦截 >140°/s 猛甩（turn_whip, cfg_text=2.0）、>12° 反拧（turn_recoil）以及
       真腿部 FK 抬脚 <2.8 cm 的大角度平脚蹭地转（turn_flat）；
    4) P1/P2：ease_turning_tail 覆盖 0.55 s，WALK_STYLE_PROMPTS 无 glancing around 且 8 条互不重复；
    5) P2：goal_stop_distance 在 0..8 cm 轻微超停距时比例平缓减速而非直接砸零。"""
    import math
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
        WALK_STYLE_PROMPTS,
        _MotionChunk,
        _pose_turn_quality_metrics,
    )
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample,
        LocomotionController,
        MotionFeedbackSample,
        NavLocomotionSnapshot,
        SchedulerHeadingSample,
    )
    from neko_anyadance_body.backend.model import neutral_frame

    # 1) WALK_STYLE_PROMPTS 彻底移除 glancing around 且 8 条互不重复
    all_walk_prompts = [p for group in WALK_STYLE_PROMPTS.values() for p in group]
    assert len(all_walk_prompts) == 8 and len(set(all_walk_prompts)) == 8
    assert all("glancing" not in p.lower() for p in all_walk_prompts)

    # 2) ease_turning_tail 支持 0.55 s 尾段平滑延展
    f0 = neutral_frame()
    tc = _MotionChunk(
        seq=1, prompt="turn", stabilize_mode="turning", fps=20.0,
        frames=[f0.clone() for _ in range(40)], started_at=100.0, regime="turning",
    )
    tc.ease_turning_tail(101.45)  # remaining = 0.50 s <= 0.55 s
    assert tc.tail_start is not None
    tc.ease_turning_tail(101.95)  # 延展后仍保留缓冲
    assert (tc.duration_s - (101.95 - tc.started_at)) > 0.10

    # 3) _pose_turn_quality_metrics 精准识别 160°/s 猛甩、15° 反拧、以及大角度低抬脚平脚转
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    def _rx(deg: float):
        r = math.radians(deg)
        return [[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]]

    # 80° 右转但双腿几乎不弯（仅 2° 屈膝 -> 抬脚 < 1 cm）且带 160°/s 猛甩
    flat_whip_rots = []
    flat_whip_hdgs = []
    for t in range(40):
        mats = [eye for _ in range(27)]
        mats[20] = _rx(2.0)  # 非单位阵真实腿骨，但几乎不抬脚
        flat_whip_rots.append(mats)
        deg = -10.0 * min(1.0, t / 4.0) if t < 5 else -10.0 - 70.0 * min(1.0, (t - 4) / 8.0)
        flat_whip_hdgs.append(math.radians(deg))
    flat_whip_pose = {
        "local_rot_mats": flat_whip_rots,
        "root_positions": [[0.0, 0.95, 0.0] for _ in range(40)],
        "root_heading": flat_whip_hdgs,
        "foot_contacts": [[1.0, 1.0, 0.0, 0.0] if 10 <= t <= 16 else [1.0, 1.0, 1.0, 1.0] for t in range(40)],
    }
    pk, rc, lift = _pose_turn_quality_metrics(flat_whip_pose, stride_scale=0.628, fps=20.0, want_turn_sign=-1.0)
    assert pk > 140.0
    assert lift is not None and lift < 0.028

    # 正常慢步右转（60° 匀转 + 45° 屈膝真抬脚 > 6 cm）
    good_turn_rots = []
    good_turn_hdgs = []
    for t in range(40):
        mats = [eye for _ in range(27)]
        bend = 45.0 * math.sin(math.pi * (t - 10) / 14.0) if 10 <= t <= 24 else 0.0
        mats[19] = _rx(-bend * 0.7)
        mats[20] = _rx(bend)
        good_turn_rots.append(mats)
        good_turn_hdgs.append(math.radians(-60.0 * t / 39.0))
    good_turn_pose = {
        "local_rot_mats": good_turn_rots,
        "root_positions": [[0.0, 0.95, 0.0] for _ in range(40)],
        "root_heading": good_turn_hdgs,
        "foot_contacts": [[1.0, 1.0, 0.0, 0.0] if 12 <= t <= 22 else [1.0, 1.0, 1.0, 1.0] for t in range(40)],
    }
    pk_g, rc_g, lift_g = _pose_turn_quality_metrics(good_turn_pose, stride_scale=0.628, fps=20.0, want_turn_sign=-1.0)
    assert pk_g < 60.0 and rc_g < 1.0 and lift_g is not None and lift_g > 0.04

    # 4) 端到端验证：
    #    (a) 停稳态遇 _hard_stop_until 续播 idle 仍保持 navigation_settle=True 且脚滑 < 2 mm；
    #    (b) 原地转身抽到 flat_whip_pose 触发 turn_whip,turn_flat 重试并用 cfg_text=2.0；
    #    (c) 原地转身中途 notify_hard_stop(keep_turning=False) 撤销 drive_revoked 且切 idle 不泄露 yaw_handoff。
    offset_idle_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.95, 0.42] for _ in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    walk_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.95, 0.42 * t / 39.0] for t in range(40)],
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    # 取消后 idle 首帧航向偏离 -60° 末锚点 25°（模拟 explore_05 ch=168），必须转成局部旋回而非泄露 yaw_handoff
    cancel_idle_pose = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": [[0.0, 0.95, 0.42] for _ in range(40)],
        "root_heading": [math.radians(-35.0)] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }

    class _Cli6:
        def __init__(self):
            self.payloads: list[dict] = []
            self.responses: list[dict] = []

        def health(self, *, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True, "pcvr_root_y": True}

        def step(self, payload, *, timeout_s=None):
            self.payloads.append(dict(payload))
            pose = self.responses.pop(0) if self.responses else offset_idle_pose
            return {"ok": True, "seq": len(self.payloads), "fps": 20.0, "frames": 40, "pose": pose}

        def reset(self, session_id, *, timeout_s=1.5):
            return {"ok": True}

    now = [700.0]
    ctx = [MotionContext(v_fwd_mps=1.1, nav_mode="walking", navigation=True)]
    cli = _Cli6()
    cli.responses = [walk_pose, offset_idle_pose, offset_idle_pose, flat_whip_pose, good_turn_pose, cancel_idle_pose]
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.9),
        BodyProfile(),
        SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    # 导航停稳进入 idle_1（带 0.42 m playspace 偏移，navigation_settle=True）
    ctx[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", navigation=False)
    now[0] += 1.25
    assert bridge.step_once_for_test() is True
    now[0] += 0.80
    assert bridge.latest_frame() is not None
    assert bridge.snapshot()["navigation_settle"] is True

    # 模拟终点近障残留的 _hard_stop_until 窗口内预取 idle_2：绝不能丢失 navigation_settle 导致平脚倒滑！
    with bridge._lock:
        bridge._hard_stop_until = now[0] + 0.85
    now[0] += 1.25
    assert bridge.step_once_for_test() is True
    idle2 = bridge._next_chunk or bridge._current_chunk
    assert idle2 is not None and idle2.navigation is True
    slide_m = math.hypot(
        idle2.frames[-1].devices["left_foot"].position[0] - idle2.frames[0].devices["left_foot"].position[0],
        idle2.frames[-1].devices["left_foot"].position[2] - idle2.frames[0].devices["left_foot"].position[2],
    )
    assert slide_m < 0.005

    # 切入原地右转：首抽 flat_whip_pose 触发 turn_whip + turn_flat，用 cfg_text=2.0 重试采用 good_turn_pose
    ctx[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=-1.13, nav_mode="turning", navigation=True)
    cli.payloads.clear()
    assert bridge.step_once_for_test() is True
    assert len(cli.payloads) == 2
    assert "turn_whip" in str(bridge.snapshot()["last_retry_reason"])
    assert "turn_flat" in str(bridge.snapshot()["last_retry_reason"])
    assert cli.payloads[1]["cfg_text"] == pytest.approx(2.0)

    # 原地转身中途取消：notify_hard_stop(keep_turning=False) 置位 drive_revoked，切入 idle 绝不泄露 +25° yaw_handoff，
    # 且不把 handoff 反加到 local_yaw 凭空拧转 HMD（HMD 局部朝向跳变 < 3°）！
    now[0] += 0.40
    fr_pre = bridge.latest_frame()
    assert fr_pre is not None
    from neko_anyadance_body.backend.ardy_bridge import _quat_yaw_rad
    pre_hmd_yaw = _quat_yaw_rad(fr_pre.devices["hmd"].rotation)
    ctx[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=False)
    bridge.notify_hard_stop(clear_style=True, keep_turning=False)
    assert bridge._current_chunk is not None and bridge._current_chunk.drive_revoked is True
    assert bridge.step_once_for_test() is True
    now[0] += 0.35
    fr_post = bridge.latest_frame()
    assert fr_post is not None
    assert abs(float(getattr(fr_post, "yaw_handoff_rad", 0.0) or 0.0)) < 1e-6
    hmd_jump_deg = abs(math.degrees(math.remainder(_quat_yaw_rad(fr_post.devices["hmd"].rotation) - pre_hmd_yaw, math.tau)))
    assert hmd_jump_deg < 3.0
    assert bridge.snapshot()["navigation_settle"] is True

    # 5) goal_stop_distance 0..8 cm 轻微超停距比例缓降（不骤砸 0），超 >=8 cm 仍立即归零
    ctrl = LocomotionController(mode="unified")
    ctrl._last_approved_vel = (0.90, 0.0)
    # 实测 0.90 m/s 对应停距 ~0.32 m；设 remaining=0.34 m, snap_age=0.06 -> goal_budget=0.286 m -> excess ~0.035 m (< 0.08 m)
    snap_mild = NavLocomotionSnapshot(
        snapshot_at_s=30.00, valid_until_s=30.40, running=True, goal_id=12, goal_kind="goto",
        mode="goto", state="following", remaining_path_m=0.34, direct_goal_dist_m=0.34,
        desired_forward_axis=0.25, desired_speed_mps=0.90, lookahead_err_rad=0.0,
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=30.00, pose_stale=False, stereo_stale=False,
        grounded=True, path_waypoints_usable=True,
    )
    dec_mild = ctrl.step(
        snap_mild,
        ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.85, chunk_goal_id=12),
        MotionFeedbackSample(available=True, horizontal_speed_mps=0.90, grounded=True),
        SchedulerHeadingSample(available=True),
        now_s=30.06,
    )
    assert dec_mild.intervention == "clamp_brake"
    assert dec_mild.axis_vertical > 0.0  # 轻微超停距比例缓降，不直接砸零弹跳


def test_cliff_sealing_standoff_string_pull_and_anti_magnet_frontiers() -> None:
    """防悬崖全链路：
    1) Mapper 深落差累加器 cliff_grid 可逆（drop_points 后归零）；
    2) NavSession.compute 将深落差 UNK 格封口为 OCC + cliff_mask 并施加 >=0.55 m 护栏退让；
    3) frontiers() 不在悬崖沿生成探索诱饵，blacklist_void_edge 排斥大半径虚空边；
    4) NavGrid._string_pull 不把宽阔走廊里的 A* 路径扯回贴崖/贴墙 <0.45 m 窄带。
    """
    from neko_anyadance_body.backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from neko_anyadance_body.backend.nav_mapping import KeyframeGridMapper, MapperConfig, NavSession, frontiers

    cfg = MapperConfig(res_m=0.10, world_scale=1.0, cam_h_default=1.60, hi_bands=True, cliff_drop_m=0.55)
    mapper = KeyframeGridMapper(cfg)

    # 构造平台平地 x in [0.5, 3.0], y in [-1.5, 1.5] + 悬崖深落差 x in [3.2, 4.2], y in [-1.2, 1.2], z = -3.2 (h = -1.6 m)
    xs_f, ys_f = np.meshgrid(np.linspace(0.5, 3.0, 40), np.linspace(-1.5, 1.5, 40))
    floor_pts = np.column_stack([
        xs_f.ravel(), ys_f.ravel(), np.full(xs_f.size, -1.60, dtype=np.float32),
    ]).astype(np.float32)
    xs_c, ys_c = np.meshgrid(np.linspace(3.2, 4.2, 24), np.linspace(-1.2, 1.2, 36))
    # 每格投足够多深落差点（重复 3 份）
    cliff_pts = np.repeat(
        np.column_stack([xs_c.ravel(), ys_c.ravel(), np.full(xs_c.size, -3.20, dtype=np.float32)]).astype(np.float32),
        3,
        axis=0,
    )
    T0 = np.eye(4, dtype=np.float64)
    mapper.add_keyframe(0, floor_pts, T0)
    mapper.rasterize()
    base_cliff = mapper.cliff_grid()
    assert base_cliff is not None and float(base_cliff.sum()) == 0.0

    # 添加含悬崖深落差的关键帧 -> cliff_grid 非空；drop_points 后精确可逆归零
    mapper.add_keyframe(1, cliff_pts, T0)
    mapper.rasterize()
    cg1 = mapper.cliff_grid()
    assert cg1 is not None and float(cg1.sum()) > 100.0
    mapper.drop_points(1)
    mapper.rasterize()
    cg_after_drop = mapper.cliff_grid()
    assert cg_after_drop is not None and float(cg_after_drop.sum()) == pytest.approx(0.0, abs=1e-9)

    # 重新加入悬崖观测，交由 NavSession.compute 封口 + 护栏退让
    mapper.add_keyframe(2, cliff_pts, T0)
    now = [10.0]
    sess = NavSession(mapper, radius_m=0.25, clock=lambda: now[0])
    sess.explore()
    est = {"state": "localized", "xy": (1.5, 0.0), "theta": 0.0}
    info = sess.on_map_update(est)
    ng = sess.ng
    assert ng is not None
    assert info.get("cliff_cells_sealed", 0) > 0
    assert ng.cliff_mask is not None and bool(ng.cliff_mask.any())
    # 悬崖边缘 (3.4, 0.0) 已被封为 OCC，且距崖沿 0.30 m 处 (2.95, 0.0) 因 0.55 m 悬崖护栏禁止进入 center！
    rc_cliff = ng.to_cell((3.4, 0.0))
    assert ng.grid[rc_cliff] == OCC
    rc_lip = ng.to_cell((2.95, 0.0))
    assert not bool(ng.center[rc_lip])
    # 探索前沿不得落在悬崖边沿（x > 2.65）
    fs = frontiers(ng, (1.5, 0.0), limit=50)
    assert all(f.goal_xy_m[0] < 2.75 for f in fs), [f.goal_xy_m for f in fs]

    # blacklist_void_edge 大半径排斥虚空边
    sess.blacklist_void_edge((1.5, 1.3), radius_m=2.0, ttl_s=120.0, now=now[0])
    vbl = sess._resolved_void_bl(now[0])
    assert len(vbl) == 1 and vbl[0][2] == pytest.approx(2.0)

    # NavGrid._string_pull 保护宽阔走廊路径不被扯入 <0.45 m 贴边带
    grid = np.full((60, 60), FREE, dtype=np.uint8)
    grid[25:35, 25:35] = OCC  # 中间障碍柱，绕行路径应保持宽裕净空
    ng2 = NavGrid(grid, GridMeta(resolution_m=0.10, origin_xy_m=(0.0, 0.0), world_scale=1.0))
    ng2.build(radius_m=0.25)
    contract = ng2.plan((1.0, 1.0), (5.0, 5.0))
    assert contract.accepted and len(contract.waypoints_xy_m) >= 2
    # 校验拉直后的每一段折线采样点净空均保持 >= 0.44 m（不被贴角拉回 0.25 m）
    pts_w = contract.waypoints_xy_m
    min_pulled_clr = 99.0
    for a, b in zip(pts_w, pts_w[1:]):
        for u in np.linspace(0.0, 1.0, 25):
            rc_s = ng2.to_cell((a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u))
            min_pulled_clr = min(min_pulled_clr, float(ng2.clearance[rc_s]))
    assert min_pulled_clr >= 0.44, f"string_pull cut too close to edge: {min_pulled_clr:.3f} m"


def test_warm_goal_handover_fast_replan_and_mid_range_detour() -> None:
    """切目标与中距避障零卡顿：
    1) NavSession.replan_on_current_grid 复用现有栅格毫秒级重规划且不清空可用路径；
    2) LocomotionController 同向热交接（path_chase=True）不砸零摇杆，遇近障/超窗/非 path_chase 仍严格拦截；
    3) 中距临时障碍 extra_block 在现有栅格副本上绕开前方障碍且不触发硬急停。
    """
    from dataclasses import replace
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample,
        LocomotionController,
        MotionFeedbackSample,
        NavLocomotionSnapshot,
        SchedulerHeadingSample,
    )
    from neko_anyadance_body.backend.nav_grid import FREE, GridMeta, NavGrid
    from neko_anyadance_body.backend.nav_mapping import KeyframeGridMapper, MapperConfig, NavSession

    mapper = KeyframeGridMapper(MapperConfig(res_m=0.10, world_scale=1.0))
    sess = NavSession(mapper, radius_m=0.25)
    grid = np.full((80, 80), FREE, dtype=np.uint8)
    ng = NavGrid(grid, GridMeta(resolution_m=0.10, origin_xy_m=(-1.0, -4.0), world_scale=1.0))
    ng.build(radius_m=0.25)
    sess.ng = ng

    est = {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0}
    sess.goto((4.0, 0.0))
    assert sess.replan_on_current_grid(est) is True
    assert sess.follower is not None and not sess._awaiting

    # 中距障碍在正前方 (1.4, 0.0)：replan_on_current_grid(extra_block=...) 立即绕出平滑弧线
    sess.add_transient_detour_block((1.4, 0.0), radius_m=0.35, ttl_s=8.0)
    assert sess.replan_on_current_grid(
        est, extra_block=((1.4, 0.0), 0.35), max_detour_err_rad=math.radians(70.0),
    ) is True
    assert sess.follower is not None
    # 新路径应绕离 (1.4, 0.0) 至少 0.35 m（path_ahead 返回 (dx 右, dz 前)）
    ahead = sess.follower.path_ahead((0.0, 0.0), 0.0, steps=10, step_m=0.30)
    mid_pts = [p for p in ahead if 1.0 <= p[1] <= 1.8]
    assert mid_pts and max(abs(p[0]) for p in mid_pts) >= 0.35, ahead

    # LocomotionController 同向热交接：旧 path_chase walking 段在 <=0.55 s 内平滑承接 goal_id 1 -> 2
    ctrl = LocomotionController(mode="unified")
    snap1 = NavLocomotionSnapshot(
        snapshot_at_s=10.00, valid_until_s=10.40, running=True, goal_id=1, goal_kind="goto",
        mode="goto", state="following", remaining_path_m=3.5, direct_goal_dist_m=3.5,
        desired_forward_axis=0.60, desired_speed_mps=1.20, lookahead_err_rad=0.0,
        clearance_m=(2.5, 2.5, 2.5), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=10.00, pose_stale=False, stereo_stale=False,
        grounded=True, path_waypoints_usable=True,
    )
    ardy_g1 = ArdyMotionSample(
        active=True, regime="walking", v_fwd_mps=1.15, path_chase_active=True, chunk_goal_id=1,
    )
    fb = MotionFeedbackSample(available=True, horizontal_speed_mps=1.10, grounded=True)
    sched = SchedulerHeadingSample(available=True)
    d1 = ctrl.step(snap1, ardy_g1, fb, sched, now_s=10.02)
    assert d1.axis_vertical > 0.2

    # 切目标 1 -> 2（前方 25°）：开启热交接后不因 stale_chunk_goal_id 砸零！
    ctrl.begin_warm_goal_handover(from_goal_id=1, to_goal_id=2, now_s=10.04, max_s=0.55)
    snap2 = replace(snap1, snapshot_at_s=10.04, valid_until_s=10.44, goal_id=2, lookahead_err_rad=math.radians(25.0))
    d2 = ctrl.step(snap2, ardy_g1, fb, sched, now_s=10.06)
    assert d2.axis_vertical > 0.2 and "stale_chunk_goal_id" not in d2.reasons

    # 非 path_chase 段绝不允许跨 goal_id 热桥接
    ardy_no_chase = replace(ardy_g1, path_chase_active=False)
    d_nochase = ctrl.step(snap2, ardy_no_chase, fb, sched, now_s=10.08)
    assert d_nochase.axis_vertical == 0.0 and "stale_chunk_goal_id" in d_nochase.reasons

    # 超过 0.55 s 窗口后严格收回放行权
    snap2_late = replace(snap2, snapshot_at_s=10.65, valid_until_s=11.05)
    d_late = ctrl.step(snap2_late, ardy_g1, fb, sched, now_s=10.66)
    assert d_late.axis_vertical == 0.0 and "stale_chunk_goal_id" in d_late.reasons


def test_speculative_turn_to_walk_prefetch_and_cancel_guard() -> None:
    """原地转身即将跨过 22° 退出阈值（0.15..0.65 s 内）时，利用空闲 GPU 投机预取下一段 walking，
    对正瞬间 0 ms 神经接棒迈步；若中途急停取消则立即丢弃投机段。
    """
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
        _plan_speculative_turn_exit,
    )

    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    now = [100.0]

    def _turn_pose(yaw_total_deg: float = 80.0) -> dict:
        # 2.0 s 匀速左转（+yaw），每帧 +2.0°
        hdg = [math.radians(yaw_total_deg * i / 39.0) for i in range(40)]
        return {
            "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
            "root_positions": [[0.0, 0.96, 0.0] for _ in range(40)],
            "root_heading": hdg,
            "foot_contacts": [[1, 1, 0, 0] if (i // 5) % 2 == 0 else [0, 0, 1, 1] for i in range(40)],
        }

    def _walk_pose() -> dict:
        return {
            "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
            "root_positions": [[0.0, 0.96, 0.06 * i] for i in range(40)],
            "root_heading": [0.0] * 40,
            "foot_contacts": [[1, 1, 0, 0] if (i // 5) % 2 == 0 else [0, 0, 1, 1] for i in range(40)],
        }

    class _Client:
        def __init__(self) -> None:
            self.seq = 0
            self.payloads: list[dict] = []

        def health(self, timeout_s=None) -> dict:
            return {
                "ready": True,
                "pcvr_supported": True,
                "pcvr_path_waypoints": True,
                "pcvr_joint_targets": True,
                "pcvr_root_y": True,
            }

        def step(self, payload: dict, timeout_s=None) -> dict:
            self.seq += 1
            self.payloads.append(dict(payload))
            is_turn = abs(float(payload.get("yaw_rate_rps") or 0.0)) > 0.2 and float(payload.get("v_fwd_mps") or 0.0) <= 0.05
            return {
                "ok": True,
                "seq": self.seq,
                "fps": 20.0,
                "frames": 40,
                "generation_ms": 220.0,
                "pose": _turn_pose() if is_turn else _walk_pose(),
            }

    # 目标在左前方 32°（r < 0 为左），剩余 32°；匀速 40°/s -> 需转 12° (0.30 s) 跨过 20° 线
    ang_rad = math.radians(32.0)
    pt_turn = {
        "goal_id": 7,
        "path_id": 3,
        "points_local": ((0.0, 0.0), (2.5 * math.cos(ang_rad), -2.5 * math.sin(ang_rad))),
        "goal_local": (2.5 * math.cos(ang_rad), -2.5 * math.sin(ang_rad)),
        "goal_xy_m": (2.5, 1.5),
        "remaining_m": 2.5,
        "reaches_goal": True,
        "lookahead_err_rad": ang_rad,
        "turning_in_place": True,
        "cruise_speed_mps": 1.2,
        "clearance_m": (2.5, 2.5, 2.5),
    }
    ctx = [
        MotionContext(
            v_fwd_mps=0.0,
            yaw_rate_rps=1.0,
            nav_mode="turning",
            navigation=True,
            path_target=pt_turn,
            turn_remaining_deg=32.0,
        )
    ]
    cli = _Client()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(),
        SafetyConfig(),
        client=cli,
        clock=lambda: now[0],
        context_provider=lambda: ctx[0],
    )
    # 1) 生成首段 turning（seq=1）
    assert bridge.step_once_for_test() is True
    cur_t = bridge._current_chunk
    assert cur_t is not None and cur_t.regime == "turning"
    assert bridge.latest_frame() is not None

    # 2) 仍在 turning 且剩余 32°（预计 ~0.30 s 后对正）：立刻投机预取下一段 walking（seq=2）！
    now[0] += 0.10
    plan = _plan_speculative_turn_exit(cur_t, now[0] - (cur_t.started_at or now[0]), ctx[0])
    assert plan is not None
    spec_bf, spec_exit_t, rot_pt = plan
    # 旋转到对正帧后，路径终点应接近正前方（|lookahead_err| <= 22°）
    assert abs(math.degrees(rot_pt["lookahead_err_rad"])) <= 22.0
    assert bridge.step_once_for_test() is True
    assert cli.seq == 2
    nxt_w = bridge._next_chunk
    assert nxt_w is not None and nxt_w.regime == "walking" and nxt_w.seamless_seam is True
    assert nxt_w.cutover_at_elapsed_s == pytest.approx(spec_exit_t, abs=0.06)
    assert cli.payloads[-1].get("branch_frame") == spec_bf
    assert cli.payloads[-1].get("waypoints_local")

    # 3) 推进到对正时刻：0 ms 无缝激活 walking 段！
    now[0] = (cur_t.started_at or now[0]) + spec_exit_t + 0.01
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk is nxt_w and bridge._current_chunk.regime == "walking"

    # 4) 验证中途急停取消会清空投机预取段
    ctx[0] = MotionContext(
        v_fwd_mps=0.0, yaw_rate_rps=1.0, nav_mode="turning", navigation=True,
        path_target=pt_turn, turn_remaining_deg=32.0,
    )
    bridge.notify_turn_takeover()
    assert bridge.step_once_for_test() is True
    assert bridge._current_chunk is not None and bridge._current_chunk.regime == "turning"
    now[0] += 0.10
    assert bridge.step_once_for_test() is True
    assert bridge._next_chunk is not None and bridge._next_chunk.regime == "walking"
    bridge.notify_hard_stop(clear_style=True, keep_turning=False)
    assert bridge._next_chunk is None


def test_tight_space_orbit_bound_crevice_penalty_and_boxed_escape() -> None:
    """小空间钻入防困全链路回归：
    1) turning_roomscale 连续多段转身不再从 0.05 m 一路外漂到 1.00 m 甩出 SteamVR 0.22 m 枢轴包络；
    2) _frontier_score 强抑制 <0.42 m 窄缝死角（优先探索宽敞通道）；
    3) obstacle_path 对正已知 center 出口时允许 0.80 m / 0.28 m 窄口缓行脱困；
    4) 停稳找出口（v=0）的 avoid_stop 释放滞回收紧到 +0.08 m（0.82 m 可脱出，消除 0.70 进 0.90 出的死锁）；
    5) 三面受堵（dc/dl/dr 全窄）立即朝背后已知 center 出口启动最长 4.6 s（支持完整 180° 掉头）的 boxed_escape_pivot。
    """
    from unittest.mock import Mock
    from tests.test_ardy_retarget import _rest_pose
    from neko_anyadance_body.backend import nav_avoidance, nav_online
    from neko_anyadance_body.backend.ardy_retarget import ArdyRetargeter
    from neko_anyadance_body.backend.nav_grid import FREE, OCC, GridMeta, NavGrid
    from neko_anyadance_body.backend.nav_mapping import Frontier, NavSession

    # 1) turning_roomscale 从 0.05 m 入段连续 4 段外漂，首段被 0.22 m 枢轴包络拦住，4 段后也远低于旧 1.00 m
    rt = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    anc_o: tuple[float, float] = (0.0, -0.05)
    anc_h = 0.0
    for seg in range(4):
        rots, roots, hdgs = _rest_pose(frames=30)
        roots[:, 2] = np.linspace(0.0, 0.50, 30)
        anchors: list[tuple[float, tuple[float, float]]] = []
        rt.retarget_arrays(
            rots, roots, hdgs,
            stabilize_mode="turning",
            navigation_settle=True,
            anchor_origin_xz=anc_o,
            anchor_heading_rad=anc_h,
            out_anchors=anchors,
        )
        end_err = math.hypot(roots[-1, 0] - anchors[-1][1][0], roots[-1, 2] - anchors[-1][1][1])
        if seg == 0:
            assert end_err <= 0.225, f"first turn exceeded 0.22m pivot envelope: {end_err:.3f}"
        anc_h, anc_o = anchors[-1]
        # 下一段原点重置到相对帧 0 的当前偏心
        anc_o = (anc_o[0] - float(roots[-1, 0]), anc_o[1] - float(roots[-1, 2]))
    assert end_err <= 0.45, f"repeated turns spiraled too far: {end_err:.3f}"

    # 2) _frontier_score 强抑制窄缝死角（cl=0.26 m vs cl=0.70 m）
    f_same = Frontier(goal_xy_m=(3.0, 0.0), path_dist_m=3.0, size_m=1.2)
    s_crevice = NavSession._frontier_score(f_same, lu=4.0, le=1.5, cl=0.26, here=(0.0, 0.0), cur_th=0.0, min_d=0.65)
    s_wide = NavSession._frontier_score(f_same, lu=4.0, le=1.5, cl=0.70, here=(0.0, 0.0), cur_th=0.0, min_d=0.65)
    assert s_crevice < 0.45 * s_wide

    # 3) obstacle_path 对正已知 center 出口时允许 0.85 m 前 / 0.30 m 侧的窄出口缓行脱困
    g = np.full((60, 60), OCC, dtype=np.uint8)
    g[10:45, 25:35] = FREE  # 行 10..44 对应 y≈1.5..5.0 m, x≈2.5..3.5 m；center 止于 y≈4.65 m
    ng = NavGrid(g, GridMeta(resolution_m=0.10, origin_xy_m=(0.0, 0.0), world_scale=1.0))
    ng.build(radius_m=0.25)
    # 角色在走廊尽头窄角 (2.95, 5.10)（距 center 约 0.35 m）面向走廊中心 (-pi/2 朝南)
    p_aligned = nav_avoidance.obstacle_path(
        ng, (2.95, 5.10), -math.pi / 2.0,
        clearance=(0.85, 0.30, 0.30), near=False, floor=(True, 120, 0, False), started=False,
    )
    assert p_aligned.yaw is not None and p_aligned.can_advance is True
    # 若净空不足 0.80 m 或仍未对正出口则禁止前进
    p_too_tight = nav_avoidance.obstacle_path(
        ng, (2.95, 5.10), -math.pi / 2.0,
        clearance=(0.72, 0.30, 0.30), near=False, floor=(True, 120, 0, False), started=False,
    )
    assert p_too_tight.can_advance is False

    # 4) 停稳找出口（v=0）的 avoid_stop 释放滞回：0.82 m 立刻解除，不再死卡 0.90 m
    nav = nav_online.OnlineNavigator(
        motion_history=lambda: [], send_move=Mock(), send_turn=Mock(), stop_motion=Mock(),
        drive_block_reason=lambda: None,
        cfg=nav_online.OnlineNavConfig(world_scale=1.0, stereo_prewarm=False, loop_closure=False),
    )
    nav._avoid_stopped = True
    _ds, near_stationary, released_st = nav._update_avoid_stop(
        10.0, nav.cfg, v_cur=0.0, cur_xy=(0.0, 0.0), clearance=(0.82, 0.45, 0.45),
        near=False, steep_drop=False, defer_pivot=False,
    )
    assert near_stationary is False and released_st is True

    # 5) 三面受堵（dc=0.45, dl=0.50, dr=0.50）立即沿已知 center 出口启动 boxed_escape_pivot，且可持续至 3.5 s（支持 180° 掉头）
    turns: list[float] = []
    nav2 = nav_online.OnlineNavigator(
        motion_history=lambda: [], send_move=Mock(), send_turn=lambda d: turns.append(d), stop_motion=Mock(),
        drive_block_reason=lambda: None,
        cfg=nav_online.OnlineNavConfig(world_scale=1.0, stereo_prewarm=False, loop_closure=False),
    )
    nav2._running = True
    nav2.session.ng = ng
    nav2.session.mode = "goto"
    nav2.session.step = lambda est, local_stop=False: {
        "state": "stopped", "reason": "local_obstacle", "forward": 0.0, "turn_rate": 0.0,
    }
    nav2._est = lambda offset=None: {"state": "localized", "xy": (2.95, 5.10), "theta": math.pi / 2.0}
    nav2._stereo_at = 20.0
    nav2._near = True
    nav2._clearance = (0.45, 0.50, 0.50)
    nav2._floor_safe = (True, 100, 0, False)
    nav2._control_tick(20.0)
    assert nav2._last_step.get("boxed_escape_pivot") is True and len(turns) == 1
    # 持续到 3.5 s（超过旧 2.2 s 截断线）仍继续平稳掉头，不半途卡死
    nav2._stereo_at = 23.5
    nav2._control_tick(23.5)
    assert nav2._last_step.get("boxed_escape_pivot") is True and len(turns) == 2


def test_late_cutover_no_yaw_teleport_and_wall_walking_stability() -> None:
    """回归实机切目标瞬移与贴墙频繁中断：
    1) path_chase 迟到非无缝切段（not seamless_seam）绝不把过时 (inherited_heading - _last_emitted)
       反灌进 BodyScheduler 造成单帧 -35°..-45° 瞬移；无缝接棒（seamless_seam=True）仍严格伸缩守恒；
    2) NavGrid._string_pull 按实际 avatar_radius_m=0.32 缩放护壁边距，开放房间路径保持 >=0.50 m 净空；
    3) adjust_cruise 沿墙 0.46 m 巡航零侧推，跨 dc=2.00->1.95 边界无 0->0.67 阶跃跳变；
    4) mid_obs_ahead 忽略栅格中已建图的 OCC 墙体（不反复每 2 s 盖障重规划），对未建图新障仍 3 拍触发平滑绕行；
    5) OcclusionFrame.front_keep(points=...) 同步剥离低头衣领在画面最底 14%、0.40–0.52 m 的残留泄漏点，
       且保留眼平 0.55 m 真障；
    6) _ahead_has_known_occ 识别已知非悬崖实体墙抑制误报 void_drop，但对 cliff_mask 悬崖封口绝不放行。
    """
    from unittest.mock import Mock
    from neko_anyadance_body.backend import nav_avoidance, nav_online
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        _MotionChunk,
    )
    from neko_anyadance_body.backend.nav_grid import FREE, OCC, GridMeta, NavGrid
    from neko_anyadance_body.backend.nav_occlusion import OcclusionFrame
    from neko_anyadance_body.backend.nav_stereo_safety import corridor_coords

    def _make_frame():
        return neutral_frame()

    # 1) 迟到非无缝 path_chase 切段零偏航瞬移 vs 无缝接棒严格伸缩守恒
    now = [100.0]
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(),
        SafetyConfig(),
        clock=lambda: now[0],
    )
    frames_40 = [_make_frame() for _ in range(40)]
    anchors_1 = [(math.radians(60.0 * i / 39.0), (0.0, 0.0)) for i in range(40)]
    chunk1 = _MotionChunk(
        seq=1,
        prompt="walk",
        regime="walking",
        fps=20.0,
        frames=frames_40,
        path_chase=True,
        frame_anchors=anchors_1,
        stabilize_mode="locomotion",
    )
    bridge._activate_chunk_locked(chunk1, now[0])
    # 推进至第 32 帧（elapsed=1.60 s），此时 _last_emitted_align_theta 约 +49°
    now[0] += 1.60
    fr1 = bridge.latest_frame()
    assert fr1 is not None
    assert bridge._last_emitted_align_theta is not None
    assert math.degrees(bridge._last_emitted_align_theta) > 45.0

    # 切目标重规划段从旧段较早帧（~+20°）分支但迟到非无缝硬切（seamless_seam=False）
    anchors_2 = [(math.radians(20.0 + 0.5 * i), (0.0, 0.0)) for i in range(40)]
    chunk2_late = _MotionChunk(
        seq=2,
        prompt="walk new goal",
        regime="walking",
        fps=20.0,
        frames=list(frames_40),
        path_chase=True,
        frame_anchors=anchors_2,
        inherited_heading=math.radians(20.0),
        yaw_handoff_rad=math.radians(-6.0),
        seamless_seam=False,
        fast_cutover=True,
        stabilize_mode="locomotion",
    )
    bridge._pending_yaw_handoff_rad = 0.0
    bridge._activate_chunk_locked(chunk2_late, now[0])
    assert abs(bridge._pending_yaw_handoff_rad) < 1e-9, (
        f"late non-seamless cutover teleported yaw by {math.degrees(bridge._pending_yaw_handoff_rad):.1f} deg"
    )
    assert bridge._last_emitted_align_theta == pytest.approx(math.radians(20.0), abs=1e-6)
    fr2 = bridge.latest_frame()
    assert fr2 is not None and abs(float(getattr(fr2, "yaw_handoff_rad", 0.0))) < 1e-6

    # 对比：真正无缝接棒（seamless_seam=True）仍补齐微小 residual（伸缩守恒）
    now[0] += 0.50  # 10 帧 -> anchor = 25°
    _ = bridge.latest_frame()
    emitted_before = float(bridge._last_emitted_align_theta or 0.0)
    target_ih = emitted_before + math.radians(1.5)
    chunk3_seamless = _MotionChunk(
        seq=3,
        prompt="walk seamless",
        regime="walking",
        fps=20.0,
        frames=list(frames_40),
        path_chase=True,
        frame_anchors=[(target_ih, (0.0, 0.0)) for _ in range(40)],
        inherited_heading=target_ih,
        yaw_handoff_rad=0.0,
        seamless_seam=True,
        stabilize_mode="locomotion",
    )
    bridge._pending_yaw_handoff_rad = 0.0
    bridge._activate_chunk_locked(chunk3_seamless, now[0])
    assert math.degrees(bridge._pending_yaw_handoff_rad) == pytest.approx(1.5, abs=0.1)

    # 2) NavGrid._string_pull 随 avatar_radius_m=0.32 缩放护壁边距，开放空间路径 >=0.50 m
    g_wall = np.full((70, 70), FREE, dtype=np.uint8)
    g_wall[30:40, 30:40] = OCC
    ng_w = NavGrid(g_wall, GridMeta(resolution_m=0.10, origin_xy_m=(0.0, 0.0), world_scale=1.0))
    ng_w.build(radius_m=0.32)
    c_wall = ng_w.plan((1.0, 1.0), (6.0, 6.0))
    assert c_wall.accepted and len(c_wall.waypoints_xy_m) >= 2
    min_clr_w = 99.0
    for a, b in zip(c_wall.waypoints_xy_m, c_wall.waypoints_xy_m[1:]):
        for u in np.linspace(0.0, 1.0, 25):
            rc_s = ng_w.to_cell((a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u))
            min_clr_w = min(min_clr_w, float(ng_w.clearance[rc_s]))
    assert min_clr_w >= 0.50, f"radius=0.32 string_pull too close to wall: {min_clr_w:.3f} m"

    # 3) adjust_cruise 沿墙 0.46 m 零侧推，且 dc=2.00 -> 1.95 连续平滑不爆发 avoid_bias
    info_open: dict = {}
    _, tr_open, b_open = nav_avoidance.adjust_cruise(
        0.7, 0.0, remaining_m=3.0, clearance=(2.8, 2.8, 0.46), dyn_stop=0.70, bias_ema=0.0, step_info=info_open,
    )
    assert tr_open == 0.0 and b_open == 0.0 and "avoid_turn" not in info_open
    info_cross: dict = {}
    _, tr_cross, b_cross = nav_avoidance.adjust_cruise(
        0.7, 0.0, remaining_m=3.0, clearance=(1.95, 2.5, 0.45), dyn_stop=0.70, bias_ema=0.0, step_info=info_cross,
    )
    assert abs(b_cross) < 0.05 and abs(tr_cross) < 0.05

    # 4) mid_obs_ahead 忽略已知 OCC 墙体，仅对未建图新障 3 拍触发平滑绕行
    g_mid = np.full((80, 80), FREE, dtype=np.uint8)
    ng_free = NavGrid(g_mid.copy(), GridMeta(resolution_m=0.10, origin_xy_m=(-1.0, -4.0), world_scale=1.0))
    ng_free.build(radius_m=0.25)
    g_mapped = g_mid.copy()
    rc_m = ng_free.to_cell((1.30, 0.0))
    g_mapped[rc_m[0] - 1:rc_m[0] + 2, rc_m[1] - 1:rc_m[1] + 2] = OCC
    ng_mapped = NavGrid(g_mapped, GridMeta(resolution_m=0.10, origin_xy_m=(-1.0, -4.0), world_scale=1.0))
    ng_mapped.build(radius_m=0.25)

    def _run_mid_ticks(ng_in: NavGrid, n_ticks: int) -> bool:
        nav_m = nav_online.OnlineNavigator(
            motion_history=lambda: [], send_move=Mock(), send_turn=Mock(), stop_motion=Mock(),
            drive_block_reason=lambda: None,
            cfg=nav_online.OnlineNavConfig(world_scale=1.0, stereo_prewarm=False, loop_closure=False),
        )
        nav_m._running = True
        nav_m.session.ng = ng_in
        est_m = {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0}
        nav_m.session.goto((4.0, 0.0))
        nav_m.session.replan_on_current_grid(est_m)
        # 强制构造一条正对 (1.30, 0.0) 的直路径，独立验证 _control_tick 对已知 OCC vs 未建图新障的判定
        from neko_anyadance_body.backend.nav_follow import PathFollower
        nav_m.session.follower = PathFollower([(0.0, 0.0), (1.3, 0.0), (4.0, 0.0)])
        nav_m._est = lambda offset=None: dict(est_m)
        nav_m._near = False
        nav_m._clearance = (1.30, 2.50, 0.60)
        nav_m._floor_safe = (True, 120, 0, False)
        detoured = False
        for k in range(n_ticks):
            t_k = 30.0 + 0.1 * k
            nav_m._stereo_at = t_k
            nav_m._control_tick(t_k)
            if nav_m._last_step.get("mid_obs_detour"):
                detoured = True
        return detoured

    assert _run_mid_ticks(ng_mapped, 5) is False
    assert _run_mid_ticks(ng_free, 4) is True

    # 5) OcclusionFrame.front_keep(points=...) 剥离底部 14% 0.45 m 衣领泄漏点，保留眼平 0.55 m 真障
    cfg_occ = nav_online.OnlineNavConfig(world_scale=1.0)
    r_id = np.eye(3, dtype=np.float32)
    cam_h_occ = 1.35
    # fx=360, cy=303, img_h=606 -> v >= 0.86*606 = 521.16；在 x=0.45, z=-0.30 时 v = 303 - (-0.30)*(360/0.45) = 543 >= 521
    collar_pts = np.column_stack([
        np.full(50, 0.45, dtype=np.float32),
        np.linspace(-0.15, 0.15, 50, dtype=np.float32),
        np.full(50, -0.30, dtype=np.float32),
    ])
    # 眼平 0.55 m 真障（z=0.0 -> v=303 < 521, h=cam_h=1.35）
    wall_pts = np.column_stack([
        np.full(30, 0.55, dtype=np.float32),
        np.linspace(-0.15, 0.15, 30, dtype=np.float32),
        np.full(30, 0.0, dtype=np.float32),
    ])
    all_pts = np.vstack([collar_pts, wall_pts])
    coords_occ = corridor_coords(all_pts, r_id, cam_h_occ, 1.0)
    frame_occ = OcclusionFrame(
        cfg=cfg_occ, cam_h=cam_h_occ, stop_hw=0.26, tick=1.0, pitch_deg=-15.0,
        yaw_rate_dps=0.0, self_culled=0, img_h=606, img_size=606 * 606,
        info={"fx": 360.0, "cy": 303.0},
    )
    hits_occ = frame_occ.front_hits(coords_occ)
    keep_occ = frame_occ.front_keep(coords_occ, hits_occ, "self_bottom_collar", points=all_pts)
    assert not bool(np.any(keep_occ[:50])), "bottom-14% 0.45m collar leak points should be stripped"
    assert bool(np.all(keep_occ[50:])), "genuine eye-level obstacle at 0.55m must be preserved"

    # 6) _ahead_has_known_occ：实体墙返回 True 抑制误报 void_drop；cliff_mask 悬崖封口返回 False 保持防护
    g_occ = np.full((60, 60), FREE, dtype=np.uint8)
    ng_occ = NavGrid(g_occ, GridMeta(resolution_m=0.10, origin_xy_m=(0.0, 0.0), world_scale=1.0))
    rc_w = ng_occ.to_cell((2.80, 1.00))
    ng_occ.grid[rc_w] = OCC
    ng_occ.build(radius_m=0.25)
    assert nav_online.OnlineNavigator._ahead_has_known_occ(ng_occ, (1.00, 1.00), 0.0) is True
    cliff_m = np.zeros_like(ng_occ.grid, dtype=bool)
    cliff_m[rc_w] = True
    ng_occ.build(radius_m=0.25, cliff_mask=cliff_m)
    assert nav_online.OnlineNavigator._ahead_has_known_occ(ng_occ, (1.00, 1.00), 0.0) is False


def test_stereo_lr_mismatch_glitch_open_curved_walk_and_heading_relax() -> None:
    """回归向 Demo 丝滑度靠拢的三项核心增强：
    1) 双目左右目完全失配（lr_ok=False 且 lr_ncc<0.25）从开阔帧突发时，最多有界抑制 2 帧（~0.20 s）
       消除单帧 SteamVR 镜像撕裂/甩发假急停；连续第 3 帧或前帧本就不开阔、或真障 lr_ok=True 时必须 0 ms 急停；
    2) 开阔空间巡航中 51°–75° 中大弯保持 following 走 path_chase 弧线不刹停原地转，
       窄道、超 75° 大转或临近终点（<=1.25 m）仍严格切入 turning 原地转身；
    3) 生产配置 ArdyMotionConfig 默认启用 relax_open_straight_heading，开阔缓弯（<=24°）放松朝向引导，
       大弯与窄道严格恢复 waypoint_heading=True。
    """
    from unittest.mock import Mock
    from neko_anyadance_body.backend import nav_online
    from neko_anyadance_body.backend.ardy_bridge import ArdyMotionBridge, ArdyRuntimeSettings
    from neko_anyadance_body.backend.config import ArdyMotionConfig
    from neko_anyadance_body.backend.nav_follow import PathFollower
    from neko_anyadance_body.backend.nav_grid import FREE, GridMeta, NavGrid

    # 1) stereo_lr_mismatch_glitch 有界过滤 + 连续第 3 帧/非开阔/真障严格 fail-safe 急停
    nav = nav_online.OnlineNavigator(
        motion_history=lambda: [], send_move=Mock(), send_turn=Mock(), stop_motion=Mock(),
        drive_block_reason=lambda: None,
        cfg=nav_online.OnlineNavConfig(world_scale=1.0, stereo_prewarm=False, loop_closure=False),
    )
    rng = np.random.default_rng(2027)
    left_tex = rng.integers(0, 256, size=(90, 160), dtype=np.uint8)
    right_tear = rng.integers(0, 256, size=(90, 160), dtype=np.uint8)
    # 眼平 0.25 m 大面积点云（不触发 self_hair / self_body / self_bottom_collar）
    r_id = np.eye(3, dtype=np.float32)
    pts_bad = np.column_stack([
        np.full(260, 0.25, dtype=np.float32),
        np.linspace(-0.20, 0.20, 260, dtype=np.float32),
        np.linspace(-0.10, 0.20, 260, dtype=np.float32),
    ])
    nav._near = False
    nav._stereo_at = 9.9
    nav._clearance = (2.8, 2.8, 2.8)
    # 第 1、2 帧撕裂：被有界抑制，不砸 0 ms 急停
    nf1, pf1, cf1 = nav._filter_live_stereo_safety(
        raw_near=True, raw_pts=260, raw_clr=(0.25, 0.20, 0.22), tick=10.0,
        pts_eff=pts_bad, r_ob=r_id, left_img=left_tex, right_img=right_tear,
        stop_hw=0.26, scale=1.0, cam_h=1.40, yaw_rate_dps=10.0,
    )
    assert nf1 is False and cf1[0] >= 2.5
    assert nav._near_obstacle_diag[-1].get("self_occlusion_filtered") == "stereo_lr_mismatch_glitch"
    nav._stereo_at = 10.0
    nf2, _, cf2 = nav._filter_live_stereo_safety(
        raw_near=True, raw_pts=260, raw_clr=(0.25, 0.20, 0.22), tick=10.1,
        pts_eff=pts_bad, r_ob=r_id, left_img=left_tex, right_img=right_tear,
        stop_hw=0.26, scale=1.0, cam_h=1.40, yaw_rate_dps=10.0,
    )
    assert nf2 is False and cf2[0] >= 2.5
    # 第 3 帧仍失配：必须 fail-safe 急停！
    nav._stereo_at = 10.1
    nf3, _, _ = nav._filter_live_stereo_safety(
        raw_near=True, raw_pts=260, raw_clr=(0.25, 0.20, 0.22), tick=10.2,
        pts_eff=pts_bad, r_ob=r_id, left_img=left_tex, right_img=right_tear,
        stop_hw=0.26, scale=1.0, cam_h=1.40, yaw_rate_dps=10.0,
    )
    assert nf3 is True
    # 冷启动（_stereo_at=None）或单眼全黑（dead eye）：第 1 帧必须立刻 0 ms 急停
    nav._reset_avoid()
    nav._stereo_at = None
    nav._near = False
    nav._clearance = (9.9, 9.9, 9.9)
    nf_cold, _, _ = nav._filter_live_stereo_safety(
        raw_near=True, raw_pts=260, raw_clr=(0.25, 0.20, 0.22), tick=15.0,
        pts_eff=pts_bad, r_ob=r_id, left_img=left_tex, right_img=right_tear,
        stop_hw=0.26, scale=1.0, cam_h=1.40, yaw_rate_dps=10.0,
    )
    assert nf_cold is True
    nav._reset_avoid()
    nav._stereo_at = 15.9
    nav._near = False
    nav._clearance = (2.8, 2.8, 2.8)
    nf_dead, _, _ = nav._filter_live_stereo_safety(
        raw_near=True, raw_pts=260, raw_clr=(0.25, 0.20, 0.22), tick=16.0,
        pts_eff=pts_bad, r_ob=r_id, left_img=left_tex, right_img=np.zeros_like(left_tex),
        stop_hw=0.26, scale=1.0, cam_h=1.40, yaw_rate_dps=10.0,
    )
    assert nf_dead is True
    # 前一帧本身就不开阔（0.75 m < 0.85 m）：即使第 1 帧也必须立刻急停
    nav._reset_avoid()
    nav._stereo_at = 19.9
    nav._near = False
    nav._clearance = (0.75, 2.8, 2.8)
    nf_narrow, _, _ = nav._filter_live_stereo_safety(
        raw_near=True, raw_pts=260, raw_clr=(0.25, 0.20, 0.22), tick=20.0,
        pts_eff=pts_bad, r_ob=r_id, left_img=left_tex, right_img=right_tear,
        stop_hw=0.26, scale=1.0, cam_h=1.40, yaw_rate_dps=10.0,
    )
    assert nf_narrow is True
    # 左右目一致（真近障，lr_ok=True）：第 1 帧 0 ms 急停
    nav._reset_avoid()
    nav._stereo_at = 29.9
    nav._near = False
    nav._clearance = (2.8, 2.8, 2.8)
    nf_real, _, _ = nav._filter_live_stereo_safety(
        raw_near=True, raw_pts=260, raw_clr=(0.25, 0.20, 0.22), tick=30.0,
        pts_eff=pts_bad, r_ob=r_id, left_img=left_tex, right_img=left_tex.copy(),
        stop_hw=0.26, scale=1.0, cam_h=1.40, yaw_rate_dps=10.0,
    )
    assert nf_real is True

    # 2) PathFollower + OnlineNavigator 开阔空间 51°–75° 中大弯不断档，窄道/超 75°/临终点仍进 turning
    ang65 = math.radians(65.0)
    pf_default = PathFollower([(0.0, 0.0), (4.0 * math.cos(ang65), 4.0 * math.sin(ang65))])
    out_def = pf_default.step({"state": "localized", "xy": (0.0, 0.0), "theta": 0.0})
    assert out_def["state"] == "turning"

    pf_open = PathFollower([(0.0, 0.0), (4.0 * math.cos(ang65), 4.0 * math.sin(ang65))])
    out_open = pf_open.step({"state": "localized", "xy": (0.0, 0.0), "theta": 0.0}, turn_in_place_rad=math.radians(75.0))
    assert out_open["state"] == "following" and out_open["forward"] > 0.0

    # 超过 75°（85°）仍进 turning
    ang85 = math.radians(85.0)
    pf_sharp = PathFollower([(0.0, 0.0), (4.0 * math.cos(ang85), 4.0 * math.sin(ang85))])
    out_sharp = pf_sharp.step({"state": "localized", "xy": (0.0, 0.0), "theta": 0.0}, turn_in_place_rad=math.radians(75.0))
    assert out_sharp["state"] == "turning"

    # 临近终点（remain = 0.75 m <= 0.85 m）即使传入 75° 也严格回退 50° 防止绕圈过冲
    pf_short = PathFollower([(0.0, 0.0), (0.75 * math.cos(ang65), 0.75 * math.sin(ang65))])
    out_short = pf_short.step({"state": "localized", "xy": (0.0, 0.0), "theta": 0.0}, turn_in_place_rad=math.radians(75.0))
    assert out_short["state"] == "turning"

    # OnlineNavigator 端到端：巡航开阔区（2.5, 1.5, 1.5）走 65° 弯保持 following，窄道（2.5, 0.6, 1.5）进 turning
    g_open = np.full((80, 80), FREE, dtype=np.uint8)
    ng_open = NavGrid(g_open, GridMeta(resolution_m=0.10, origin_xy_m=(-1.0, -1.0), world_scale=1.0))
    ng_open.build(radius_m=0.25)
    for clr_case, expect_state in (((2.5, 1.5, 1.5), "following"), ((2.5, 0.60, 1.5), "turning")):
        nav_c = nav_online.OnlineNavigator(
            motion_history=lambda: [], send_move=Mock(), send_turn=Mock(), stop_motion=Mock(),
            drive_block_reason=lambda: None,
            cfg=nav_online.OnlineNavConfig(world_scale=1.0, stereo_prewarm=False, loop_closure=False),
        )
        nav_c._running = True
        nav_c.session.ng = ng_open
        nav_c.session.mode = "goto"
        nav_c.session.follower = PathFollower([(0.0, 0.0), (4.0 * math.cos(ang65), 4.0 * math.sin(ang65))])
        nav_c._last_step = {"state": "following"}
        nav_c._est = lambda offset=None: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0}
        nav_c._stereo_at = 50.0
        nav_c._near = False
        nav_c._clearance = clr_case
        nav_c._floor_safe = (True, 120, 0, False)
        nav_c._control_tick(50.0)
        assert nav_c._last_step.get("state") == expect_state, (clr_case, nav_c._last_step)

    # 3) 生产配置默认开启 relax_open_straight_heading，且开阔缓弯（<=24°）可放松、大弯/窄道恢复朝向引导
    assert ArdyMotionConfig().relax_open_straight_heading is True
    bridge_r = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, relax_open_straight_heading=True),
        BodyProfile(),
        SafetyConfig(),
    )
    pt_gentle = {
        "remaining_m": 4.0,
        "lookahead_err_rad": math.radians(18.0),
        "avoid_bias_ema": 0.05,
        "clearance_m": (2.5, 1.8, 1.8),
    }
    assert bridge_r._should_relax_waypoint_heading_locked(
        path_target=pt_gentle, chase_starting=False, chase_is_curved=True,
        chase_turn_deg=18.0, chase_max_lat=0.20, goal_approach_chunk=False, has_wrist_target=False,
    ) is True
    assert bridge_r._should_relax_waypoint_heading_locked(
        path_target=pt_gentle, chase_starting=False, chase_is_curved=True,
        chase_turn_deg=35.0, chase_max_lat=0.20, goal_approach_chunk=False, has_wrist_target=False,
    ) is False
    pt_narrow = dict(pt_gentle, clearance_m=(2.5, 0.80, 1.8))
    assert bridge_r._should_relax_waypoint_heading_locked(
        path_target=pt_narrow, chase_starting=False, chase_is_curved=False,
        chase_turn_deg=5.0, chase_max_lat=0.05, goal_approach_chunk=False, has_wrist_target=False,
    ) is False


def test_no_midcurve_chunk_thrashing_and_no_double_turn_pingpong() -> None:
    """回归实机 pid 10568 抓到的 3 大流畅度杀手：
    1) 过弯中每 0.35 s 建图刷新递增 path_id 但仍是同一方向弯道时，绝不触发 path_replanned 腰斩当前 2 s 段；
       但若新路径真正反向急拐（+35°），仍立即抢占重规划；
    2) path_chase 过弯（35°）且 ARDY 已在以 >=20°/s 自主转向时，LocomotionController 绝不叠加 ±4.0° 抢转造成左右画龙；
    3) 正常房角净空（dc=1.20, dl=1.05, dr=1.05）保持 75° 弧线跟走不踢进原地 turning。
    """
    from unittest.mock import Mock
    from neko_anyadance_body.backend import nav_online
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
    )
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample,
        LocomotionController,
        MotionFeedbackSample,
        NavLocomotionSnapshot,
        SchedulerHeadingSample,
    )
    from neko_anyadance_body.backend.nav_follow import PathFollower
    from neko_anyadance_body.backend.nav_grid import FREE, GridMeta, NavGrid

    # 1) 弯道中同向刷新 path_id 不腰斩当前段；真正反向急弯才立即重规划
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    now = [500.0]

    def _right_curve_pose():
        return {
            "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
            "root_positions": [[0.0, 0.96, 0.055 * i] for i in range(40)],
            "root_heading": [math.radians(-30.0 * i / 39.0) for i in range(40)],
            "foot_contacts": [[1.0, 1.0, 0.0, 0.0] if (i // 5) % 2 == 0 else [0.0, 0.0, 1.0, 1.0] for i in range(40)],
        }

    class _CurveCli:
        def __init__(self) -> None:
            self.seq = 0
            self.calls: list[dict] = []

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True}

        def step(self, payload, timeout_s=None):
            self.seq += 1
            self.calls.append(dict(payload))
            wps = payload.get("waypoints_local") or []
            pose = _right_curve_pose()
            if wps:
                # 沿 payload 下发的 waypoints_local 生成切向一致的无侧滑曲线步态，模拟真实 ARDY 过弯轨迹
                knots = [(0, 0.0, 0.0)] + [
                    (int(w.get("frame", 39)), float(w.get("forward", 0.0)), float(w.get("right", 0.0)))
                    for w in wps
                ]
                knots.sort(key=lambda item: item[0])
                roots = []
                for idx in range(40):
                    lo = knots[0]
                    hi = knots[-1]
                    for a, b in zip(knots, knots[1:]):
                        if a[0] <= idx <= b[0]:
                            lo, hi = a, b
                            break
                    span = max(1, hi[0] - lo[0])
                    u = max(0.0, min(1.0, (idx - lo[0]) / span)) if hi[0] > lo[0] else 0.0
                    fw = lo[1] + (hi[1] - lo[1]) * u
                    rw = lo[2] + (hi[2] - lo[2]) * u
                    roots.append([-rw, 0.96, fw])
                headings = []
                for idx in range(40):
                    j0 = max(0, idx - 1)
                    j1 = min(39, idx + 1)
                    dx = roots[j1][0] - roots[j0][0]
                    dz = roots[j1][2] - roots[j0][2]
                    headings.append(math.atan2(dx, max(1e-6, dz)))
                pose["root_positions"] = roots
                pose["root_heading"] = headings
            return {"ok": True, "seq": self.seq, "fps": 20.0, "frames": 40, "pose": pose}

    pt_r1 = {
        "goal_id": 4, "path_id": 10,
        "points_local": ((0.0, 0.0), (0.8, 0.28), (1.5, 0.72), (2.4, 1.45)),
        "remaining_m": 4.5, "reaches_goal": False, "cruise_speed_mps": 1.15,
        "clearance_m": (2.5, 2.0, 2.0),
    }
    ctx = [MotionContext(v_fwd_mps=1.1, nav_mode="walking", navigation=True, path_target=pt_r1)]
    cli = _CurveCli()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.9),
        BodyProfile(),
        SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    assert cli.seq == 1

    # 0.35 s 后地图刷新递增 path_id 10 -> 11，仍是同向右弯：绝不可腰斩重算！
    now[0] += 0.35
    pt_r2 = dict(pt_r1, path_id=11)
    ctx[0] = MotionContext(v_fwd_mps=1.1, nav_mode="walking", navigation=True, path_target=pt_r2)
    assert bridge.step_once_for_test() is False
    assert cli.seq == 1

    # 若新路径突然反转左拐（+35°）：必须立即抢占重规划！
    pt_flip = {
        "goal_id": 4, "path_id": 12,
        "points_local": ((0.0, 0.0), (0.7, -0.42), (1.4, -1.05), (2.2, -1.80)),
        "remaining_m": 4.5, "reaches_goal": False, "cruise_speed_mps": 1.15,
        "clearance_m": (2.5, 2.0, 2.0),
    }
    ctx[0] = MotionContext(v_fwd_mps=1.1, nav_mode="walking", navigation=True, path_target=pt_flip)
    assert bridge.step_once_for_test() is True
    assert cli.seq == 2

    # 2) path_chase 过弯（35°）不与 ARDY 双重抢转
    ctrl = LocomotionController(mode="unified")
    snap_c = NavLocomotionSnapshot(
        snapshot_at_s=10.0, valid_until_s=10.4, running=True, goal_id=4, goal_kind="explore",
        mode="explore", state="following", remaining_path_m=4.0, direct_goal_dist_m=4.0,
        desired_forward_axis=0.33, desired_speed_mps=1.0,
        lookahead_err_rad=math.radians(35.0), requested_turn_rate_rps=math.radians(55.0),
        clearance_m=(2.5, 2.0, 2.0), translation_allowed=True, pose_xy_m=(0.0, 0.0),
        pose_theta_rad=0.0, pose_at_s=10.0, pose_stale=False, stereo_stale=False, grounded=True,
        path_waypoints_usable=True,
    )
    fb = MotionFeedbackSample(available=True, horizontal_speed_mps=0.9, grounded=True)
    sched = SchedulerHeadingSample(available=True)
    # 即使 ARDY 刚起弯首拍 yaw_delta=0，35° < 48° 也不在首拍抢插 ±4°
    ardy_start = ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.9, yaw_delta_rad=0.0, path_chase_active=True, chunk_goal_id=4)
    d0 = ctrl.step(snap_c, ardy_start, fb, sched, now_s=10.0)
    assert d0.turn_correction_deg == 0.0
    # 持续 0.50 s 过弯中，只要 ARDY 自己在以 >=20°/s（4.0°/0.1s）同向平稳过弯，就不叠转
    ardy_turning = ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.9, yaw_delta_rad=math.radians(4.0), path_chase_active=True, chunk_goal_id=4)
    for k in range(1, 26):
        tk = 10.0 + 0.02 * k
        sk = NavLocomotionSnapshot(**{**snap_c.__dict__, "snapshot_at_s": tk, "valid_until_s": tk + 0.4, "pose_at_s": tk})
        dk = ctrl.step(sk, ardy_turning, fb, sched, now_s=tk)
        assert dk.turn_correction_deg == 0.0

    # 3) 房角净空（1.20, 1.05, 1.05）走 65° 弯保持 following 不断档
    g_open = np.full((80, 80), FREE, dtype=np.uint8)
    ng_open = NavGrid(g_open, GridMeta(resolution_m=0.10, origin_xy_m=(-1.0, -1.0), world_scale=1.0))
    ng_open.build(radius_m=0.25)
    ang65 = math.radians(65.0)
    nav_c = nav_online.OnlineNavigator(
        motion_history=lambda: [], send_move=Mock(), send_turn=Mock(), stop_motion=Mock(),
        drive_block_reason=lambda: None,
        cfg=nav_online.OnlineNavConfig(world_scale=1.0, stereo_prewarm=False, loop_closure=False),
    )
    nav_c.session.ng = ng_open
    nav_c.session.mode = "explore"
    nav_c.session.follower = PathFollower([(0.0, 0.0), (4.0 * math.cos(ang65), 4.0 * math.sin(ang65))])
    nav_c._last_step = {"state": "following"}
    nav_c._est = lambda offset=None: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0}
    nav_c._stereo_at = 50.0
    nav_c._near = False
    nav_c._clearance = (1.20, 1.05, 1.05)
    nav_c._floor_safe = (True, 120, 0, False)
    nav_c._control_tick(50.0)
    assert nav_c._last_step.get("state") == "following"


def test_no_splitbrain_curve_brake_self_arm_occlusion_and_small_area_escape() -> None:
    """回归实机 pid 25880 抓到的三大问题（频繁刹停、原地踏步、进入小区域无法脱困）：
    1) PathFollower(75°) 与 TurnProgressMonitor 同步 turn_enter_err_rad=75°：55°–70° 弧线过弯保持 cruise，
       不再把正在 walking 的 ARDY 一刀砸成 turning_in_place 原地踏步；
    2) 0.72–0.80 m 区间向开阔侧切弯允许缓速脱出，不与 nav(0.70) 形成永久刹停死锁；直行仍严格硬刹；
    3) 眼平自挥臂残点（was_clear + self_culled>=n/3 + z<0.24 m）与 49 点发丝噪点准确过滤，真墙仍拦截；
    4) 小区域（max(dl,dr)<=1.25 m）10 s 振荡冷却不锁死已知出口脱困转向，0.70–0.82 m 静止 0.8 s 自动破僵，
       且 1.1 m 窄走廊对面墙不误杀 grid_ahead_safe_for_escape。
    """
    from unittest.mock import Mock
    from neko_anyadance_body.backend import nav_avoidance, nav_occlusion, nav_online
    from neko_anyadance_body.backend.locomotion import (
        ArdyMotionSample,
        LocomotionController,
        MotionFeedbackSample,
        NavLocomotionSnapshot,
        SchedulerHeadingSample,
    )
    from neko_anyadance_body.backend.nav_grid import FREE, OCC, GridMeta, NavGrid

    # 1) 同步 turn_enter_err_rad=75°：62° 开阔弧线不再触发 50° split-brain 原地踏步
    ctrl = LocomotionController(mode="unified")
    fb = MotionFeedbackSample(available=True, horizontal_speed_mps=0.85, grounded=True)
    sched = SchedulerHeadingSample(available=True)
    ardy_w = ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.95, path_chase_active=True, chunk_goal_id=12)
    snap_62 = NavLocomotionSnapshot(
        snapshot_at_s=10.0, valid_until_s=10.4, running=True, goal_id=12, goal_kind="explore",
        mode="explore", state="following", remaining_path_m=3.5, direct_goal_dist_m=3.5,
        desired_forward_axis=0.33, desired_speed_mps=1.0,
        lookahead_err_rad=math.radians(62.0), requested_turn_rate_rps=math.radians(60.0),
        clearance_m=(2.8, 2.8, 2.8), translation_allowed=True,
        pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=10.0,
        pose_stale=False, stereo_stale=False, grounded=True,
        path_waypoints_usable=True, turn_enter_err_rad=math.radians(75.0),
    )
    d_curve = ctrl.step(snap_62, ardy_w, fb, sched, now_s=10.0)
    assert d_curve.phase == "cruise" and d_curve.axis_vertical > 0.0

    # 未开阔（turn_enter_err_rad=None）时 62° 仍按默认 50° 进入 turning_in_place
    ctrl_def = LocomotionController(mode="unified")
    snap_62_def = NavLocomotionSnapshot(**{**snap_62.__dict__, "turn_enter_err_rad": None})
    d_def = ctrl_def.step(snap_62_def, ardy_w, fb, sched, now_s=10.0)
    assert d_def.phase == "turning_in_place" and d_def.axis_vertical == 0.0

    # 2) dc=0.75 m 时向开阔侧切弯（+38°, dl=1.2 m, 低速 0.25 m/s）允许缓速弧线脱出；直行（0°）仍归零硬刹
    ctrl_clr = LocomotionController(mode="unified")
    fb_slow = MotionFeedbackSample(available=True, horizontal_speed_mps=0.25, grounded=True)
    snap_arc_out = NavLocomotionSnapshot(
        snapshot_at_s=20.0, valid_until_s=20.4, running=True, goal_id=13, goal_kind="explore",
        mode="explore", state="following", remaining_path_m=2.5, direct_goal_dist_m=2.5,
        desired_forward_axis=0.30, desired_speed_mps=0.80,
        lookahead_err_rad=math.radians(38.0), requested_turn_rate_rps=math.radians(45.0),
        clearance_m=(0.75, 1.20, 0.50), translation_allowed=True,
        pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=20.0,
        pose_stale=False, stereo_stale=False, grounded=True, path_waypoints_usable=True,
    )
    d_arc = ctrl_clr.step(snap_arc_out, ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.55, path_chase_active=True, chunk_goal_id=13), fb_slow, sched, now_s=20.0)
    assert d_arc.axis_vertical > 0.0

    ctrl_str = LocomotionController(mode="unified")
    snap_straight_hit = NavLocomotionSnapshot(**{**snap_arc_out.__dict__, "lookahead_err_rad": 0.0})
    d_str = ctrl_str.step(snap_straight_hit, ArdyMotionSample(active=True, regime="walking", v_fwd_mps=0.55, path_chase_active=True, chunk_goal_id=13), fb_slow, sched, now_s=20.0)
    assert d_str.axis_vertical == 0.0

    # 3) 眼平自挥臂残点 & 49 点发丝噪点准确剔除；真实逼近墙体（self_culled=0, was_clear=False）绝不误滤
    cfg_occ = nav_online.OnlineNavConfig(world_scale=1.0, stereo_prewarm=False, loop_closure=False)
    whip = nav_occlusion.TurnOcclusionWindow()
    n_arm = 600
    along_a = np.full(n_arm, 0.18, dtype=np.float32)
    across_a = np.linspace(-0.04, 0.04, n_arm, dtype=np.float32)
    h_a = np.linspace(1.66, 1.79, n_arm, dtype=np.float32)
    pts_a = np.column_stack((along_a, -across_a, h_a - 1.73))
    hits_a = np.ones(n_arm, dtype=bool)
    occ_arm = nav_occlusion.OcclusionFrame(
        cfg=cfg_occ, cam_h=1.73, stop_hw=0.26, tick=10.0, pitch_deg=1.0,
        yaw_rate_dps=-15.0, self_culled=600, img_h=606, img_size=1080 * 606,
        info={"fx": 303.75, "cy": 303.0},
    )
    assert occ_arm.front_reason(pts_a, (along_a, across_a, h_a), hits_a, raw_pts=n_arm, dc_raw=0.18, whip=whip, was_clear=True) == "self_arm_eye_occlusion"
    occ_wall = nav_occlusion.OcclusionFrame(
        cfg=cfg_occ, cam_h=1.73, stop_hw=0.26, tick=10.1, pitch_deg=1.0,
        yaw_rate_dps=0.0, self_culled=0, img_h=606, img_size=1080 * 606,
        info={"fx": 303.75, "cy": 303.0},
    )
    assert occ_wall.front_reason(pts_a, (along_a, across_a, h_a), hits_a, raw_pts=n_arm, dc_raw=0.18, whip=whip, was_clear=False) is None

    # 49 点眼平发丝（含 3 个 0.60 m 噪点拉高 p95）仍被判为 sparse_near_speck
    n_sp = 49
    along_s = np.concatenate((np.full(46, 0.25, dtype=np.float32), np.full(3, 0.60, dtype=np.float32)))
    across_s = np.linspace(-0.02, 0.02, n_sp, dtype=np.float32)
    h_s = np.linspace(1.71, 1.74, n_sp, dtype=np.float32)
    pts_s = np.column_stack((along_s, -across_s, h_s - 1.73))
    assert occ_wall.front_reason(pts_s, (along_s, across_s, h_s), np.ones(n_sp, dtype=bool), raw_pts=n_sp, dc_raw=0.22, whip=whip, was_clear=True) == "sparse_near_speck"

    # 4) 小区域脱困：1.1 m 窄走廊对面墙不阻断 grid_ahead_safe_for_escape；osc 冷却不锁死 boxed_escape_pivot；0.76 m 静止 0.8 s 自动破僵
    g_nook = np.full((60, 60), OCC, dtype=np.uint8)
    g_nook[18:45, 25:35] = FREE  # 出口后 1.0 m 有对面墙，但 y=1.5..4.2 m 宽敞可走
    g_nook[30:40, 20:42] = FREE  # T 形出口横向宽敞通道
    ng_nook = NavGrid(g_nook, GridMeta(resolution_m=0.10, origin_xy_m=(0.0, 0.0), world_scale=1.0))
    ng_nook.build(radius_m=0.25)
    # 距对面墙仅 1.15 m（y=3.0 -> 1.8），但前方 0.90 m 全 FREE 且更靠近 center -> 必须允许脱困
    assert nav_avoidance.grid_ahead_safe_for_escape(ng_nook, (2.95, 4.30), -math.pi / 2.0) is True

    turns_esc: list[float] = []
    nav_e = nav_online.OnlineNavigator(
        motion_history=lambda: [], send_move=Mock(), send_turn=lambda d: turns_esc.append(d), stop_motion=Mock(),
        drive_block_reason=lambda: None,
        cfg=nav_online.OnlineNavConfig(world_scale=1.0, stereo_prewarm=False, loop_closure=False),
    )
    nav_e._has_alive_threads = lambda: True  # type: ignore[method-assign]
    nav_e.session.ng = ng_nook
    nav_e.session.mode = "explore"
    nav_e._est = lambda offset=None: {"state": "localized", "xy": (2.95, 4.30), "theta": math.radians(60.0)}
    nav_e._stereo_at = 30.0
    nav_e._near = True
    nav_e._clearance = (0.50, 1.10, 0.95)  # 1.10 m 侧距小区域（超出旧 0.85 m 阈值）
    nav_e._floor_safe = (True, 100, 0, False)
    nav_e._avoid_osc_cooldown_until = 40.0  # 即使在 10 s 振荡冷却期内，有已知出口也绝不锁死面壁
    nav_e.session.step = lambda est, local_stop=False: {
        "state": "turning", "reason": "local_obstacle_turn", "forward": 0.0, "turn_rate": math.radians(60.0),
    }
    nav_e._control_tick(30.0)
    assert nav_e._last_step.get("boxed_escape_pivot") is True and len(turns_esc) == 1

    # 0.70..0.82 m 死区静止 >= 0.8 s 自动触发脱困转向，且快照 state="turning" 能被 recovery_turn 接管
    nav_e._near = False
    nav_e._avoid_stopped = False
    nav_e._clearance = (0.76, 1.10, 0.55)
    nav_e.session.step = lambda est, local_stop=False: {
        "state": "following", "reason": "ok", "forward": 0.25, "turn_rate": 0.0,
    }
    nav_e._stereo_at = 31.0
    nav_e._control_tick(31.0)
    assert nav_e._last_step.get("boxed_escape_pivot") is None
    nav_e._stereo_at = 31.9
    nav_e._control_tick(31.9)
    assert nav_e._last_step.get("boxed_escape_pivot") is True
    snap_esc = nav_e.locomotion_snapshot()
    assert snap_esc is not None and snap_esc.state == "turning" and snap_esc.recovery_turn_rate_rps() != 0.0


def test_ardy_tight_prefetch_stale_nxt_eviction_abort_retry_and_transient_resume() -> None:
    """实机延迟放大与盲播旧弯回归：
    1) path_chase 巡航自适应预取窗收敛到 ~0.75 s（不再硬保底 1.25 s），同时 braking 段保留 >=1.25 s；
    2) 新路径/local_ego 切换时同步驱逐偏离的已预取 _next_chunk，避免盲播旧弯道撞墙；
    3) 首抽触发护栏（如 idle_runaway / turn_dir）但上下文已切换时立即放弃二次 /pcvr/step 重抽；
    4) 同目标瞬态 notify_turn_takeover() 后 0.25 s 内解除，notify_locomotion_resumed(goal_id=...) 0 ms 无缝恢复，
       而取消目标（clear_style=True）或异目标调用仍严格拒绝恢复。
    """
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
        _MotionChunk,
    )
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig
    from neko_anyadance_body.backend.model import neutral_frame
    from tests.test_ardy_bridge import _FakeArdyClient

    now = [100.0]
    ctx_box: list[MotionContext] = [MotionContext(v_fwd_mps=1.0, nav_mode="walking", navigation=True)]

    class _AbortSpyClient(_FakeArdyClient):
        def __init__(self) -> None:
            super().__init__()
            self.step_count = 0
            self.hook = None

        def step(self, payload, **kwargs):
            self.step_count += 1
            if callable(self.hook):
                return self.hook(self.step_count, payload, super().step)
            return super().step(payload, **kwargs)

    client = _AbortSpyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.90),
        BodyProfile(),
        SafetyConfig(),
        client=client,
        context_provider=lambda: ctx_box[0],
        clock=lambda: now[0],
    )

    # 1) path_chase 巡航自适应紧预取（340 ms -> 0.82 s）vs braking 段（>=1.25 s）
    bridge._step_ms = 340.0
    frames_40 = [neutral_frame() for _ in range(40)]
    chase_cur = _MotionChunk(
        seq=1, prompt="walk", stabilize_mode="walking", fps=20.0,
        frames=frames_40,
        regime="walking", path_chase=True, navigation=True, goal_id=10, path_id=1,
        frame_anchors=[(0.0, (0.0, i * 0.05)) for i in range(40)],
        root_vels=[(1.0, 0.0) for _ in range(40)],
        started_at=now[0],
    )
    assert 0.78 <= bridge._prefetch_lead(chase_cur) <= 0.90

    brake_cur = _MotionChunk(
        seq=2, prompt="brake", stabilize_mode="idle", fps=20.0,
        frames=frames_40, regime="idle", is_braking=True,
    )
    assert bridge._prefetch_lead(brake_cur) >= 1.25

    # 2) 已预取的 _next_chunk 弯向左侧，但最新路径已切向右侧 -> _produce_once 必须驱逐旧 _next_chunk 并重算
    bridge._service_ready = True
    bridge._path_waypoints_supported = True
    bridge._current_chunk = chase_cur
    stale_nxt = _MotionChunk(
        seq=2, prompt="A person walks around a left bend upright and steadily, swinging their arms naturally.",
        stabilize_mode="walking", fps=20.0, frames=frames_40,
        regime="walking", path_chase=True, navigation=True, goal_id=10, path_id=1,
        local_ego_active=False, chase_turn_deg=45.0,
        frame_anchors=[(math.radians(45.0 * i / 39.0), (0.0, i * 0.05)) for i in range(40)],
        root_vels=[(1.0, 0.0) for _ in range(40)],
    )
    bridge._next_chunk = stale_nxt
    now[0] = chase_cur.started_at + 1.35  # rem=0.60 s <= 0.75 s 预取窗
    right_pts = tuple((0.25 * k, 0.14 * k) for k in range(12))  # 明显右弯 (+right)
    ctx_box[0] = MotionContext(
        v_fwd_mps=1.0, nav_mode="walking", navigation=True,
        path_target={
            "goal_id": 10, "path_id": 2, "points_local": right_pts,
            "remaining_m": 4.0, "reaches_goal": False, "cruise_speed_mps": 1.0,
            "local_ego_active": True,
        },
    )
    calls_before = client.step_count
    assert bridge.step_once_for_test() is True
    assert client.step_count >= calls_before + 1
    assert bridge._next_chunk is not stale_nxt

    # 3) 首抽触发 idle_runaway 但首次 HTTP 返回前上下文已切入 turning -> 立刻放弃二次重抽（仅 1 次调用！）
    bridge._current_chunk = _MotionChunk(
        seq=5, prompt="idle", stabilize_mode="idle", fps=20.0, frames=frames_40,
        regime="idle", started_at=now[0] - 1.5,
        frame_anchors=[(0.0, (0.0, 0.0)) for _ in range(40)],
        root_vels=[(0.0, 0.0) for _ in range(40)],
    )
    bridge._next_chunk = None
    ctx_box[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=False)

    def _runaway_then_turn(call_idx, payload, orig_step):
        resp = orig_step(payload)
        # 制造 idle_runaway（span > 0.32 m）并在推理途中把实时上下文切为原地转向
        for i, rp in enumerate(resp["pose"]["root_positions"]):
            rp[2] = 0.03 * i
        ctx_box[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.9, nav_mode="turning", navigation=True)
        return resp

    client.hook = _runaway_then_turn
    calls_r0 = client.step_count
    retries_r0 = bridge._retry_count
    assert bridge.step_once_for_test() is True
    assert client.step_count == calls_r0 + 1, "过期 idle_runaway 严禁发起第 2 次 /pcvr/step"
    assert bridge._retry_count == retries_r0
    client.hook = None

    # 4) 同目标瞬态 notify_turn_takeover() 后短窗（0.25 s）解除可 0 ms 续播，取消/异目标/超时仍严禁恢复
    walk_cur = _MotionChunk(
        seq=9, prompt="walk", stabilize_mode="walking", fps=20.0, frames=frames_40,
        regime="walking", path_chase=True, navigation=True, goal_id=55, path_id=7,
        frame_anchors=[(0.05 * i / 39.0, (0.0, i * 0.05)) for i in range(40)],
        root_vels=[(1.0, 0.0) for _ in range(40)],
        started_at=now[0] - 0.50,
    )
    bridge._current_chunk = walk_cur
    bridge._state = "active"
    bridge.notify_turn_takeover()
    assert walk_cur.drive_revoked is True
    assert bridge.sample_root_velocity()[2] == "idle"
    assert bridge.active_chunk_meta()["valid"] is False

    # 异目标严禁恢复
    now[0] += 0.25
    bridge.notify_locomotion_resumed(goal_id=99)
    assert walk_cur.drive_revoked is True

    # 同目标 0.25 s 内解除 -> 0 ms 无缝恢复，无需等待新推理
    bridge.notify_locomotion_resumed(goal_id=55)
    assert walk_cur.drive_revoked is False
    vf_res, _, reg_res, ok_res = bridge.sample_root_velocity()
    assert ok_res is True and reg_res == "walking" and vf_res > 0.5
    assert bridge.active_chunk_meta()["valid"] is True

    # 目标取消（clear_style=True）后的 drive_revoked 永不可恢复
    bridge.notify_turn_takeover()
    bridge.notify_locomotion_stopped(clear_style=True, axes_zeroed=True)
    bridge.notify_locomotion_resumed(goal_id=55)
    assert walk_cur.drive_revoked is True


def test_boxed_escape_no_center_snap_flip_and_exit_hold() -> None:
    """回归实机面壁 ±45°/∓65° 左右摆动：
    1) grid_escape_heading 支持 min_dist_m，过滤 1 格内（<=0.12 m）的离散吸附噪声；
    2) 角色已在 center 上或 0.50 m 邻域内且 A* 路径给出明确大角度撤离方向时，
       boxed_escape_pivot 优先服从路径方向，不因最近 center 像素横向偏移把转向符号拉反；
    3) 真正远离 center（>=0.50 m）触发 boxed_escape_pivot 后，离开 near_eff 时若
       PathFollower 试图立刻反方向 turning 甩回墙内，锁存窗口内保持同一转向（含 dc>=9.0 m），
       并在对准（<=45°）、进入开阔区（max(dl,dr)>1.50 m）、位移 >=0.45 m 或 5.0 s 上限后释放；
    4) step_info["turn_rate"] / step_info["forward"] 与实际下发 avoid_pivot 保持一致。
    """
    from unittest.mock import Mock
    from neko_anyadance_body.backend import nav_avoidance, nav_online
    from neko_anyadance_body.backend.nav_grid import FREE, OCC, GridMeta, NavGrid

    # 1) 复现 VRChat Home 分辨率（cell_world_m=0.0755）：距最近 center 格仅 0.0665 m
    res = 0.0755
    g = np.full((60, 60), OCC, dtype=np.uint8)
    g[10:45, 22:34] = FREE
    ng = NavGrid(g, GridMeta(resolution_m=res, origin_xy_m=(0.0, 0.0), world_scale=1.0))
    ng.build(radius_m=0.25)
    # 找一个 center 格行上的最东端格，构造位于其东侧 0.0665 m（非 center 邻格）的位姿
    # （类似实机 [9.239, 1.329] vs wp0 [9.173, 1.321]）
    center_rcs = np.argwhere(ng.center)
    c_row = int(center_rcs[len(center_rcs) // 2, 0])
    east_c = max((int(rc[1]) for rc in center_rcs if int(rc[0]) == c_row))
    c_rc = (c_row, east_c)
    cx, cy = ng.to_world(c_rc)
    pose_subcell = (cx + 0.066, cy + 0.008)
    assert nav_avoidance.grid_escape_heading(ng, pose_subcell, 4.0) is not None
    assert nav_avoidance.grid_escape_heading(ng, pose_subcell, 4.0, min_dist_m=max(0.12, 1.5 * res)) is None

    def _make_nav(clk_box: list[float], turns_out: list[float]) -> nav_online.OnlineNavigator:
        nav = nav_online.OnlineNavigator(
            motion_history=lambda: [],
            send_move=Mock(),
            send_turn=lambda d: turns_out.append(float(d)),
            stop_motion=Mock(),
            drive_block_reason=lambda: None,
            cfg=nav_online.OnlineNavConfig(world_scale=1.0, control_hz=10.0, stereo_prewarm=False, loop_closure=False),
            clock=lambda: clk_box[0],
        )
        nav._has_alive_threads = lambda: True  # type: ignore[method-assign]
        nav.session.ng = ng
        nav.session.mode = "explore"
        nav._floor_safe = (True, 100, 0, False)
        return nav

    # 2a) 子格偏移 + 路径向右 (-110°)：local_obstacle_turn (-65°/s) 不得被翻转成向左 (+45°/s)
    clk = [10.0]
    turns: list[float] = []
    nav = _make_nav(clk, turns)
    nav._est = lambda offset=None: {"state": "localized", "xy": pose_subcell, "theta": math.radians(48.3)}
    nav.session._follower_goal_err = lambda xy, th: (math.radians(-110.0), math.radians(-61.7))  # type: ignore[method-assign]
    nav.session.step = lambda est, local_stop=False: {
        "state": "turning", "reason": "local_obstacle_turn", "forward": 0.0, "turn_rate": math.radians(-65.0),
    }
    nav._stereo_at = 10.0
    nav._near = True
    nav._clearance = (0.59, 0.78, 0.33)
    nav._control_tick(10.0)
    assert len(turns) == 1 and turns[0] == pytest.approx(-6.5)
    assert nav._last_step.get("boxed_escape_pivot") is None

    # 2b) 同一位置但 session 返回 stopped/local_obstacle (turn_rate=0)：沿路径向右 -45°/s，且 turn_rate 与 avoid_pivot 一致
    turns.clear()
    nav._reset_avoid()
    nav.session.step = lambda est, local_stop=False: {
        "state": "stopped", "reason": "local_obstacle", "forward": 0.0, "turn_rate": 0.0,
    }
    clk[0] = 10.2
    nav._stereo_at = 10.2
    nav._control_tick(10.2)
    exp_pivot = round(math.radians(-45.0), 3)
    assert len(turns) == 1 and turns[0] == pytest.approx(-4.5)
    assert nav._last_step.get("boxed_escape_pivot") is True
    assert nav._last_step.get("avoid_pivot") == exp_pivot
    assert nav._last_step.get("turn_rate") == exp_pivot
    assert nav._last_step.get("forward") == 0.0

    # 2c) 东侧偏离 center 约 0.25 m（<0.50 m），最近 center 在西侧 (+132° 左)，路径在东南 (-110° 右)：仍优先服从路径向右
    ecx, ecy = cx, cy
    pose_near_east = (ecx + 0.25, ecy)
    esc_near = nav_avoidance.grid_escape_heading(ng, pose_near_east, 4.0, min_dist_m=0.12)
    assert esc_near is not None and esc_near[1] < 0.50
    turns.clear()
    nav._reset_avoid()
    nav._est = lambda offset=None: {"state": "localized", "xy": pose_near_east, "theta": math.radians(48.3)}
    nav.session.step = lambda est, local_stop=False: {
        "state": "turning", "reason": "local_obstacle_turn", "forward": 0.0, "turn_rate": math.radians(-65.0),
    }
    clk[0] = 11.0
    nav._stereo_at = 11.0
    nav._control_tick(11.0)
    assert len(turns) == 1 and turns[0] == pytest.approx(-6.5)

    # 3) 真正远离 center（>=0.50 m）向西（左 +132°）脱困后，离开 near_eff 时不许立刻反甩回右 (-65°/s)
    pose_far_east = (ecx + 0.58, ecy)
    esc_far = nav_avoidance.grid_escape_heading(ng, pose_far_east, 4.0, min_dist_m=0.12)
    assert esc_far is not None and esc_far[1] >= 0.50
    clk_h = [20.0]
    turns_h: list[float] = []
    nav_h = _make_nav(clk_h, turns_h)
    nav_h._est = lambda offset=None: {"state": "localized", "xy": pose_far_east, "theta": math.radians(48.3)}
    nav_h.session._follower_goal_err = lambda xy, th: (math.radians(-110.0), math.radians(-61.7))  # type: ignore[method-assign]
    nav_h.session.step = lambda est, local_stop=False: {
        "state": "turning", "reason": "local_obstacle_turn", "forward": 0.0, "turn_rate": math.radians(-65.0),
    }
    nav_h._stereo_at = 20.0
    nav_h._near = True
    nav_h._clearance = (0.59, 0.78, 0.33)
    nav_h._control_tick(20.0)
    assert len(turns_h) == 1 and turns_h[0] == pytest.approx(4.5)
    assert nav_h._last_step.get("boxed_escape_pivot") is True
    assert nav_h._last_step.get("turn_rate") == round(math.radians(45.0), 3)

    # 离开 near_eff（dc=1.00 m）且 PathFollower 试图 -65°/s 反甩 -> 锁存保持 +45°/s
    turns_h.clear()
    clk_h[0] = 20.6
    nav_h._stereo_at = 20.6
    nav_h._near = False
    nav_h._clearance = (1.00, 0.50, 0.31)
    nav_h.session.step = lambda est, local_stop=False: {
        "state": "turning", "reason": "heading_error", "forward": 0.0, "turn_rate": math.radians(-65.0),
    }
    nav_h._control_tick(20.6)
    assert len(turns_h) == 1 and turns_h[0] == pytest.approx(4.5)
    assert nav_h._last_step.get("boxed_escape_pivot") is True
    assert nav_h._last_step.get("turn_rate") == round(math.radians(45.0), 3)

    # 即使正前方 dc>=9.0 m（开阔远景），仍保持不反甩
    turns_h.clear()
    clk_h[0] = 20.8
    nav_h._stereo_at = 20.8
    nav_h._clearance = (9.9, 0.50, 0.31)
    nav_h._control_tick(20.8)
    assert len(turns_h) == 1 and turns_h[0] == pytest.approx(4.5)

    # 对准到 |goal_err_rad| <= 45° 后立即释放锁存
    turns_h.clear()
    clk_h[0] = 21.0
    nav_h._stereo_at = 21.0
    nav_h._clearance = (1.00, 0.50, 0.31)
    nav_h.session._follower_goal_err = lambda xy, th: (math.radians(-40.0), math.radians(8.3))  # type: ignore[method-assign]
    nav_h._control_tick(21.0)
    assert len(turns_h) == 1 and turns_h[0] == pytest.approx(-6.5)
    assert nav_h._boxed_pivot_hold_until == -math.inf

    # 反复出入 near_eff 也不得无限续期，总时长严格受 5.0 s deadline 封顶
    turns_h.clear()
    nav_h._reset_avoid()
    nav_h.session._follower_goal_err = lambda xy, th: (math.radians(-110.0), math.radians(-61.7))  # type: ignore[method-assign]
    clk_h[0] = 30.0
    nav_h._stereo_at = 30.0
    nav_h._near = True
    nav_h._clearance = (0.59, 0.78, 0.33)
    nav_h.session.step = lambda est, local_stop=False: {
        "state": "turning", "reason": "local_obstacle_turn", "forward": 0.0, "turn_rate": math.radians(-65.0),
    }
    nav_h._control_tick(30.0)
    assert nav_h._boxed_pivot_deadline == pytest.approx(35.0)
    # 模拟 34.5 s 仍处于 near_eff，hold_until 必须被 deadline=35.0 截断而非续到 36.5
    clk_h[0] = 34.5
    nav_h._stereo_at = 34.5
    nav_h._control_tick(34.5)
    assert nav_h._boxed_pivot_hold_until == pytest.approx(35.0)
    # 超过 35.0 s 离开 near_eff 后立即释放
    turns_h.clear()
    clk_h[0] = 35.1
    nav_h._stereo_at = 35.1
    nav_h._near = False
    nav_h._clearance = (1.00, 0.50, 0.31)
    nav_h.session.step = lambda est, local_stop=False: {
        "state": "turning", "reason": "heading_error", "forward": 0.0, "turn_rate": math.radians(-65.0),
    }
    nav_h._control_tick(35.1)
    assert len(turns_h) == 1 and turns_h[0] == pytest.approx(-6.5)
    assert nav_h._boxed_pivot_deadline == -math.inf


def test_obstacle_turn_defer_idle_turn_retries_non_starving_nxt_and_local_turn_remaining() -> None:
    """实机遇障转弯与突然刹停卡顿回归：
    1) 50 Hz 近障 veto_stop 抢跑调用 notify_hard_stop(defer_idle_s=0.14) 时，0 ms 刹停腿部，
       但在 140 ms 确认窗内暂不浪费 GPU 算废 idle；一旦 10 Hz 切入 turning 立刻 0 ms 起转，
       或收到 notify_context_changed(clear_defer_idle=True) 时立刻解除延后生成停步段；
    2) 走切转首抽使用 cfg_text=2.0（不再拉 2.3 诱发甩头），turn_flat 按 retarget_scale 度量
       不因 world_scale=0.755 误杀小步换脚，>=50° 干净转身的 25° 末段收脚回正不误触 turn_recoil；
    3) 硬急停 prompt_hard_stop 的 0.62 m 减速行程（尾速 <=0.15 m/s）不误触 idle_runaway 双抽；
    4) cur 剩余 <0.75 s 且同目标仅 local_ego 切换时保留旧 _next_chunk 作不断粮兜底并后台替换；
    5) local_obstacle_turn 同向时透传 turn_remaining_deg，反向或 avoid_pivot 保持 None。"""
    import math
    from types import SimpleNamespace
    from neko_anyadance_body.backend.ardy_bridge import (
        ArdyMotionBridge,
        ArdyRuntimeSettings,
        MotionContext,
        _MotionChunk,
    )
    from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig
    from neko_anyadance_body.backend.locomotion import NavLocomotionSnapshot
    from neko_anyadance_body.backend.model import neutral_frame
    from neko_anyadance_body.backend.service import BackendService
    from tests.test_ardy_bridge import _FakeArdyClient

    now = [500.0]
    ctx_box: list[MotionContext] = [MotionContext(v_fwd_mps=1.0, nav_mode="walking", navigation=True)]
    frames_40 = [neutral_frame() for _ in range(40)]

    class _SpyClient(_FakeArdyClient):
        def __init__(self) -> None:
            super().__init__()
            self.pose_override = None
            self.on_step = None

        def step(self, payload, **kwargs):
            if callable(self.on_step):
                self.on_step(payload)
            resp = super().step(payload, **kwargs)
            if self.pose_override is not None:
                resp = dict(resp)
                resp["pose"] = self.pose_override
            return resp

    cli = _SpyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.90),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        client=cli,
        context_provider=lambda: ctx_box[0],
        clock=lambda: now[0],
        world_scale_provider=lambda: 0.755,
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk is not None and bridge._current_chunk.regime == "walking"

    # 1) 50 Hz 近障抢跑：defer_idle_s=0.14 立即刹停腿部与根速度，但窗口内跳过投机 idle；切入 turning 秒启
    now[0] += 0.30
    bridge.latest_frame()
    bridge.notify_hard_stop(clear_style=False, keep_turning=False, defer_idle_s=0.14)
    assert bridge._hard_stop_brake is not None
    assert bridge.sample_root_velocity()[2] == "idle"
    ctx_box[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=True)
    calls_0 = len(cli.calls)
    now[0] += 0.05  # 仍在 140 ms 确认窗内
    assert bridge.step_once_for_test() is False
    assert len(cli.calls) == calls_0

    # 10 Hz 导航给出 local_obstacle_turn（turning）：即使仍在 140 ms 内也立刻 0 ms 生成 turning，且 cfg_text=2.0
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    def _rx(deg: float):
        r = math.radians(deg)
        return [[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]]

    # 构造 60° 干净左转 + 28° 屈膝小步抬脚（源抬脚 ~2.86 cm -> retarget_scale 0.8314 约 2.38 cm > 1.8 cm，
    # 但若错乘 world_scale=0.755 会压成 1.79 cm 误判 turn_flat）+ 末段 25° 收脚回正（>=50° 干净转身不应误判 turn_recoil）
    small_step_turn_rots = []
    small_step_turn_hdgs = []
    for t in range(40):
        mats = [eye for _ in range(27)]
        bend = 28.0 * math.sin(math.pi * (t - 10) / 14.0) if 10 <= t <= 24 else 0.0
        mats[19] = _rx(-bend * 0.7)
        mats[20] = _rx(bend)
        small_step_turn_rots.append(mats)
        if t <= 26:
            deg = 85.0 * (t / 26.0)
        else:
            deg = 85.0 - 25.0 * ((t - 26) / 13.0)
        small_step_turn_hdgs.append(math.radians(deg))
    cli.pose_override = {
        "local_rot_mats": small_step_turn_rots,
        "root_positions": [[0.0, 0.95, 0.0] for _ in range(40)],
        "root_heading": small_step_turn_hdgs,
        "foot_contacts": [[1.0, 1.0, 0.0, 0.0] if 12 <= t <= 22 else [1.0, 1.0, 1.0, 1.0] for t in range(40)],
    }
    ctx_box[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=1.1, nav_mode="turning", navigation=True)
    retries_before_turn = bridge._retry_count
    assert bridge.step_once_for_test() is True
    assert len(cli.calls) == calls_0 + 1, "应一次命中 turning，不产生废 idle 也不误触发 turn_flat/turn_recoil 重试"
    assert cli.calls[-1]["cfg_text"] == pytest.approx(2.0)
    assert bridge._retry_count == retries_before_turn
    cli.pose_override = None

    # 2) notify_context_changed(clear_defer_idle=True) 立即解除延后；硬急停 0.62 m 减速且尾速稳停不误触 idle_runaway
    now[0] += 0.20
    ctx_box[0] = MotionContext(v_fwd_mps=1.1, nav_mode="walking", navigation=True)
    assert bridge.step_once_for_test() is True
    bridge.latest_frame()
    now[0] += 0.30
    bridge.latest_frame()
    bridge.notify_hard_stop(clear_style=False, keep_turning=False, defer_idle_s=0.14)
    ctx_box[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=True)
    bridge.notify_context_changed(clear_defer_idle=True)
    # 0.62 m 源米减速行程（老阈值 0.52 m 会误触发 idle_runaway 双抽，新阈值 0.72 m 放行已稳停段），后 20 帧完全静止
    decel_roots = [[0.0, 0.95, 0.62 * min(1.0, t / 18.0)] for t in range(40)]
    cli.pose_override = {
        "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
        "root_positions": decel_roots,
        "root_heading": [0.0] * 40,
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
    }
    calls_1 = len(cli.calls)
    retries_1 = bridge._retry_count
    assert bridge.step_once_for_test() is True
    assert len(cli.calls) == calls_1 + 1, "硬急停已稳停（0.62 m, tail=0）不得触发 idle_runaway 双抽"
    assert bridge._retry_count == retries_1
    cli.pose_override = None

    # 3) cur 剩余 <0.75 s 且同目标仅 local_ego 切换时，推理途中 _next_chunk 保持兜底不断粮，算完后覆盖替换
    bridge._path_waypoints_supported = True
    cur_walk = _MotionChunk(
        seq=50, prompt="walk", stabilize_mode="walking", fps=20.0, frames=frames_40,
        regime="walking", path_chase=True, navigation=True, goal_id=88, path_id=3,
        local_ego_active=False,
        frame_anchors=[(0.0, (0.0, i * 0.05)) for i in range(40)],
        root_vels=[(1.0, 0.0) for _ in range(40)],
        started_at=now[0] - 1.55,  # rem = 0.40 s < 0.75 s
    )
    fallback_nxt = _MotionChunk(
        seq=51, prompt="walk", stabilize_mode="walking", fps=20.0, frames=frames_40,
        regime="walking", path_chase=True, navigation=True, goal_id=88, path_id=3,
        local_ego_active=False,
        frame_anchors=[(0.0, (0.0, i * 0.05)) for i in range(40)],
        root_vels=[(1.0, 0.0) for _ in range(40)],
    )
    bridge._current_chunk = cur_walk
    bridge._next_chunk = fallback_nxt
    seen_nxt_during_step: list[bool] = []
    cli.on_step = lambda _p: seen_nxt_during_step.append(bridge._next_chunk is fallback_nxt)
    ctx_box[0] = MotionContext(
        v_fwd_mps=1.0, nav_mode="walking", navigation=True,
        path_target={
            "goal_id": 88, "path_id": 4,
            "points_local": tuple((0.25 * k, 0.01 * k) for k in range(12)),
            "remaining_m": 3.5, "reaches_goal": False, "cruise_speed_mps": 1.0,
            "local_ego_active": True,
        },
    )
    assert bridge.step_once_for_test() is True
    assert seen_nxt_during_step and seen_nxt_during_step[0] is True, "剩余 <0.75 s 推理期间不得提前清空兜底 _next_chunk"
    assert bridge._next_chunk is not fallback_nxt and bridge._next_chunk is not None
    cli.on_step = None

    # 4) BackendService._build_ardy_motion_context 为同向 local_obstacle_turn 透传 turn_remaining_deg
    svc = BackendService.__new__(BackendService)
    svc._vel_drive_lock = __import__("threading").RLock()
    svc._locomotion_intent = None
    svc._locomotion_decel_tail = None
    svc._expression_generation = None
    svc._vel_drive_last_axes = (0.0, 0.0)
    svc._vel_drive_nonzero_since = 0.0
    svc._locomotion_prewarm = None
    svc._turn_prewarm = None
    svc._last_locomotion_stop_mono = 0.0
    svc._ardy_walk_pre_stop_lead_ms = 320.0
    svc._ardy_turn_pre_stop_lead_s = 0.24
    svc._ardy_standing_turn_speed_dps = 95.0
    svc._vrc_fwd_max_mps = 3.9
    svc._vrc_right_max_mps = 3.0
    svc.osc = None
    svc.scheduler = None
    svc.executive = None
    svc.navmesh = None
    svc._locomotion_controller = SimpleNamespace(
        mode="unified",
        turn_monitor=SimpleNamespace(active=False),
        translation_clamped_zero=False,
        _last_decision=None,
    )
    now_p = __import__("time").perf_counter()
    # 同向 local_obstacle_turn（左转 +1.13 rad/s，目标角 +35°）-> 透传 turn_remaining_deg=35.0
    svc._unified_nav_snapshot = NavLocomotionSnapshot(
        snapshot_at_s=now_p, valid_until_s=now_p + 1.0, running=True,
        goal_id=12, goal_kind="explore", mode="explore",
        state="turning", reason="local_obstacle_turn",
        desired_forward_axis=0.0, avoid_turn_rate_rps=1.13,
        lookahead_err_rad=math.radians(35.0), turning_in_place=True,
        near_obstacle=False,
    )
    ctx_loc = svc._ardy_motion_context()
    assert ctx_loc.nav_mode == "turning"
    assert ctx_loc.turn_remaining_deg == pytest.approx(35.0, abs=0.2)

    # avoid_pivot 不按 lookahead_err 退出 -> 保持 None
    svc._unified_nav_snapshot = NavLocomotionSnapshot(
        snapshot_at_s=now_p, valid_until_s=now_p + 1.0, running=True,
        goal_id=12, goal_kind="explore", mode="explore",
        state="turning", reason="avoid_pivot",
        desired_forward_axis=0.0, avoid_turn_rate_rps=0.78,
        lookahead_err_rad=math.radians(35.0), turning_in_place=True,
        near_obstacle=True,
    )
    ctx_piv = svc._ardy_motion_context()
    assert ctx_piv.nav_mode == "turning"
    assert ctx_piv.turn_remaining_deg is None


















