"""Unit tests for backend.ardy_retarget (CoreSkeleton27 FK & Root-Locked 6-pt retargeting)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.ardy_retarget import (
    ArdyRetargeter,
    CORE27_NEUTRAL_JOINTS,
    HMD_STABILIZE_MODES,
    INDEX_TPOSE_LEFT_QUAT,
    INDEX_TPOSE_RIGHT_QUAT,
    assess_chunk_health,
    crossfade_frames,
    fk_core27,
    rotmat_to_quat_xyzw,
    rotmat_to_yxz_euler_deg,
    sample_chunk_at,
)
from neko_anyadance_body.backend import vmd_bake as _vmd_bake
from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig
from neko_anyadance_body.backend.model import (
    DEVICE_IDS,
    IDENTITY_QUAT,
    LEFT_CANONICAL_QUAT,
    RIGHT_CANONICAL_QUAT,
    neutral_frame,
)
from neko_anyadance_body.backend.protocol import validate_frame


def _rx(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.asarray([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.asarray([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rz(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _quat_to_mat(q: tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = q
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_angle_deg(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    dot = abs(sum(x * y for x, y in zip(a, b)))
    return math.degrees(2.0 * math.acos(min(1.0, max(0.0, dot))))


def _rest_pose(frames: int = 1, heading_deg: float = 0.0, root_xz: tuple[float, float] = (0.0, 0.0)):
    floor_y = float(min(CORE27_NEUTRAL_JOINTS[22, 1], CORE27_NEUTRAL_JOINTS[26, 1]))
    rots = np.broadcast_to(np.eye(3, dtype=np.float64), (frames, 27, 3, 3)).copy()
    rots[:, 0] = _ry(heading_deg)
    roots = np.zeros((frames, 3), dtype=np.float64)
    roots[:, 0] = root_xz[0]
    roots[:, 1] = -floor_y
    roots[:, 2] = root_xz[1]
    headings = np.full((frames,), math.radians(heading_deg), dtype=np.float64)
    return rots, roots, headings


def test_rest_tpose_anatomical_positions_and_index_hand_basis():
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig())
    rots, roots, headings = _rest_pose(frames=2)
    frames = retargeter.retarget_arrays(rots, roots, headings, stabilize_mode="off")
    f0 = frames[0]
    # HMD=1.50, FBT trackers (hip, feet) align identically to neutral_frame() T-pose so VRChat
    # FBT calibration never sinks into the floor; controllers stay free of fake mount offsets.
    nf = neutral_frame()
    assert abs(f0.devices["hmd"].position[1] - 1.50) < 0.01
    for fbt_dev in ("hip", "left_foot", "right_foot"):
        assert np.allclose(f0.devices[fbt_dev].position, nf.devices[fbt_dev].position, atol=1e-4), fbt_dev
    assert abs(f0.devices["left_controller"].position[0] + f0.devices["right_controller"].position[0]) < 1e-6
    # 动作臂展随 1.22 倍肩掌距离计算，校准姿势仍为 136 cm。
    assert f0.devices["right_controller"].position[0] == pytest.approx(.74391, abs=.0001)
    assert nf.devices["right_controller"].position[0] == pytest.approx(.68)
    assert 1.12 <= f0.devices["right_controller"].position[1] <= 1.22  # level with anime avatar shoulders (~1.16 m)
    assert abs(f0.devices["right_controller"].position[2]) < 0.03  # zero artificial forward bias

    expected_rot = {
        "hmd": IDENTITY_QUAT,
        "hip": IDENTITY_QUAT,
        "left_foot": IDENTITY_QUAT,
        "right_foot": IDENTITY_QUAT,
        "left_controller": INDEX_TPOSE_LEFT_QUAT,
        "right_controller": INDEX_TPOSE_RIGHT_QUAT,
    }
    for dev in DEVICE_IDS:
        assert _quat_angle_deg(f0.devices[dev].rotation, expected_rot[dev]) < 1e-4, dev
    # Verify Valve Index finger vector aligns straight along -X (left) / +X (right) in T-pose
    ml = _quat_to_mat(f0.devices["left_controller"].rotation)
    mr = _quat_to_mat(f0.devices["right_controller"].rotation)
    assert np.allclose(ml @ np.asarray(_vmd_bake._NEUTRAL_INDEX_LEFT), [-1.0, 0.0, 0.0], atol=1e-4)
    assert np.allclose(mr @ np.asarray(_vmd_bake._NEUTRAL_INDEX_RIGHT), [+1.0, 0.0, 0.0], atol=1e-4)
    validate_frame(f0, SafetyConfig())

    # Arms dropped straight down along body: hands hang close to thighs (no chicken-wing flare) and fingers point straight down
    rots_d, roots_d, headings_d = _rest_pose(frames=1)
    # In ARDY (+X left, +Y up, +Z fwd), dropping LeftArm (+X -> -Y) is Rz(-90), RightArm (-X -> -Y) is Rz(+90)
    rots_d[0, 14] = _rz(-90.0)
    rots_d[0, 8] = _rz(+90.0)
    fd = retargeter.retarget_arrays(rots_d, roots_d, headings_d, stabilize_mode="off")[0]
    assert abs(fd.devices["right_controller"].position[0] - 0.16) < 0.05  # straight below shoulder (~0.16m)
    assert abs(fd.devices["right_controller"].position[2]) < 0.04  # not pushed forward
    assert 0.54 <= fd.devices["right_controller"].position[1] <= 0.62  # straight relaxed arms (~0.58 m) without elbow lock
    mld = _quat_to_mat(fd.devices["left_controller"].rotation)
    mrd = _quat_to_mat(fd.devices["right_controller"].rotation)
    assert np.allclose(mld @ np.asarray(_vmd_bake._NEUTRAL_INDEX_LEFT), [0.0, -1.0, 0.0], atol=1e-4)
    assert np.allclose(mrd @ np.asarray(_vmd_bake._NEUTRAL_INDEX_RIGHT), [0.0, -1.0, 0.0], atol=1e-4)


@pytest.mark.parametrize("side,wrist", [("left", 16), ("right", 10)])
def test_palm_follows_wrist_in_rotated_forearm_space(side, wrist):
    target = ArdyRetargeter(BodyProfile(height_m=1.50))
    rots, roots, headings = _rest_pose(frames=2, heading_deg=42.)
    rots[:, wrist - 1] = _ry(35.)
    rots[1, wrist] = _rz(60.)
    frames = target.retarget_arrays(rots, roots, headings, stabilize_mode="off")
    dev = side + "_controller"
    shift = np.subtract(frames[1].devices[dev].position, frames[0].devices[dev].position)
    forearm = CORE27_NEUTRAL_JOINTS[wrist] - CORE27_NEUTRAL_JOINTS[wrist - 1]
    expected = _ry(180.) @ _ry(35.) @ (_rz(60.) - np.eye(3)) @ forearm
    assert np.allclose(shift, expected * .21 * 1.22 * target._scale)
    for other in set(DEVICE_IDS) - {dev}:
        assert frames[0].devices[other].position == pytest.approx(frames[1].devices[other].position)


def test_preserve_relative_yaw_allows_in_place_spin_without_owl_neck():
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    rots, roots, headings = _rest_pose(frames=2)
    # Frame 0 faces 0 deg; Frame 1 spins +90 deg CCW in place (body + head both turn +90 deg)
    rots[1, 0] = _ry(90.0)
    headings[1] = math.radians(90.0)
    frames = retargeter.retarget_arrays(
        rots, roots, headings, stabilize_mode="expressive", preserve_relative_yaw=True
    )
    hmd_yaw_0, _, _ = rotmat_to_yxz_euler_deg(_quat_to_mat(frames[0].devices["hmd"].rotation))
    hmd_yaw_1, _, _ = rotmat_to_yxz_euler_deg(_quat_to_mat(frames[1].devices["hmd"].rotation))
    hip_yaw_1, _, _ = rotmat_to_yxz_euler_deg(_quat_to_mat(frames[1].devices["hip"].rotation))
    assert abs(hmd_yaw_0) < 0.5
    assert abs(hip_yaw_1 - 90.0) < 1.0
    assert abs(hmd_yaw_1 - 90.0) < 1.0  # HMD turns smoothly with body instead of twisting neck 90 deg


def test_chained_expressive_spin_and_drift_never_snaps_anchor():
    """Passing previous chunk's branch-frame anchor guarantees 0-cm / 0-deg seam even past 0.35m and 55deg."""
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    # Chunk 1: walks/sways 0.50m sideways and spins +90 deg
    rots1, roots1, hdg1 = _rest_pose(frames=10)
    for t in range(10):
        u = t / 9.0
        roots1[t, 0] = 0.50 * u
        rots1[t, 0] = _ry(90.0 * u)
        hdg1[t] = math.radians(90.0 * u)
    anchors1: list[tuple[float, tuple[float, float]]] = []
    f1 = retargeter.retarget_arrays(
        rots1, roots1, hdg1, stabilize_mode="expressive", preserve_relative_yaw=True, out_anchors=anchors1
    )

    # Chunk 2 continues from Chunk 1's exact final pose (0.50m, +90deg -> well past old 0.35m / 55deg cliff!)
    rots2, roots2, hdg2 = _rest_pose(frames=10)
    rots2[:, 0] = rots1[-1, 0]
    roots2[:, :] = roots1[-1, :]
    hdg2[:] = hdg1[-1]
    end_hdg, end_org = anchors1[-1]
    f2 = retargeter.retarget_arrays(
        rots2, roots2, hdg2,
        stabilize_mode="expressive",
        preserve_relative_yaw=True,
        anchor_heading_rad=end_hdg,
        anchor_origin_xz=end_org,
    )
    # Seam frame f1[-1] -> f2[0] must be IDENTICAL (0.0 cm / 0.0 deg snap!)
    for dev in DEVICE_IDS:
        assert np.allclose(f1[-1].devices[dev].position, f2[0].devices[dev].position, atol=1e-5), dev
        assert _quat_angle_deg(f1[-1].devices[dev].rotation, f2[0].devices[dev].rotation) < 1e-3, dev


def test_expressive_roomscale_allows_075m_stepping_with_aligned_hmd():
    """Stepping 0.60 m in expressive mode keeps HMD riding cleanly above hips instead of pulling neck back."""
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    rots, roots, hdg = _rest_pose(frames=3)
    # Frame 0 at origin; Frame 1 steps 0.60 m left (+X in ARDY -> -X in AnyaDance); Frame 2 tries 1.40 m (clamped to 0.75 m)
    roots[1, 0] = 0.60
    roots[2, 0] = 1.40
    frames = retargeter.retarget_arrays(rots, roots, hdg, stabilize_mode="expressive", preserve_relative_yaw=True)
    # At 0.60 m raw step (~0.50 m scaled), HMD and hip both travel together cleanly (no 0.18 m neck-yank!)
    hip_x1 = frames[1].devices["hip"].position[0]
    hmd_x1 = frames[1].devices["hmd"].position[0]
    assert abs(hip_x1) > 0.45
    assert abs(hmd_x1 - hip_x1) < 0.03
    # At 1.40 m raw step, still safely bounded within ~0.75 m room-scale radius
    assert abs(frames[2].devices["hip"].position[0]) < 0.70
    assert abs(frames[2].devices["hmd"].position[0]) < 0.75
    for f in frames:
        validate_frame(f, SafetyConfig())


def test_root_lock_invariance_under_world_translation_and_heading():
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig())
    rots0, roots0, headings0 = _rest_pose(frames=1, heading_deg=0.0, root_xz=(0.0, 0.0))
    # Raise right arm forward & nod head slightly
    rots0[0, 6] = _rx(15.0) @ _ry(20.0)
    rots0[0, 8] = _ry(-60.0)

    rots1, roots1, headings1 = _rest_pose(frames=1, heading_deg=67.0, root_xz=(12.3, -8.4))
    rots1[0, 6] = rots0[0, 6]
    rots1[0, 8] = rots0[0, 8]

    f0 = retargeter.retarget_arrays(rots0, roots0, headings0, stabilize_mode="idle")[0]
    f1 = retargeter.retarget_arrays(rots1, roots1, headings1, stabilize_mode="idle")[0]

    for dev in DEVICE_IDS:
        assert np.allclose(f0.devices[dev].position, f1.devices[dev].position, atol=1e-5), dev
        assert _quat_angle_deg(f0.devices[dev].rotation, f1.devices[dev].rotation) < 1e-3, dev


@pytest.mark.parametrize("course,with_heading", [(0., True), (179., True), (-68., False)])
def test_straight_walk_keeps_sway_and_twist_out_of_velocity(course, with_heading):
    from neko_anyadance_body.backend.ardy_retarget import compute_local_root_velocities

    target = ArdyRetargeter(BodyProfile(height_m=1.5))
    rots, roots, headings = _rest_pose(5, course, (12., 6.))
    twist = [0., 6., 0., -6., 0.]
    rots[:, 0] = [_ry(course + a) for a in twist]
    headings = (headings + np.radians(twist) + math.pi) % (2 * math.pi) - math.pi
    progress = [0., .06, .14, .27, .42]
    sway = [0., .03, 0., -.03, 0.]
    roots += np.column_stack((sway, np.zeros(5), progress)) @ _ry(course).T
    anchors = []
    frames = target.retarget_arrays(
        rots, roots, headings if with_heading else None, stabilize_mode="walking", out_anchors=anchors,
    )
    velocities = np.array(compute_local_root_velocities(anchors, scale=target._scale))
    assert np.allclose(velocities[:, 1], 0.)
    assert velocities[[0, -1], 0] == pytest.approx(np.array([.06, .15]) * 20 * target._scale)
    for i, frame in enumerate(frames):
        assert np.allclose(_quat_to_mat(frame.devices["hip"].rotation), _ry(twist[i]))
        assert np.allclose(anchors[i][1], roots[0, [0, 2]] + _ry(course)[[0, 2], 2] * progress[i])
    assert frames[1].devices["hip"].position[0] < -.015
    assert frames[3].devices["hip"].position[0] > .015


def test_straight_walk_branch_preserves_subcentimeter_sway_and_small_course_change():
    from neko_anyadance_body.backend.ardy_retarget import rotate_frame_yaw

    target = ArdyRetargeter(BodyProfile(height_m=1.5))
    rots, roots, headings = _rest_pose(12, heading_deg=6.)
    roots[:, 2] = np.linspace(0., .9, 12)
    roots[5, 0] = .003
    anchors = []
    frames = target.retarget_arrays(rots, roots, headings, stabilize_mode="walking", out_anchors=anchors)
    # 预取从第 5 帧分支。新段首帧保持原姿态，行进方向仅偏转 0.7°。
    heading, origin = anchors[5]
    roots2 = roots[5] + np.linspace(0., .9, 12)[:, None] * _ry(.7)[:, 2]
    handoff, next_anchors = [], []
    continued = target.retarget_arrays(
        rots, roots2, headings, stabilize_mode="walking",
        anchor_heading_rad=heading, anchor_origin_xz=origin,
        out_yaw_handoff=handoff, out_anchors=next_anchors,
    )
    assert handoff == pytest.approx([math.radians(.7)])
    start = rotate_frame_yaw(continued[0], handoff[0])
    for dev in DEVICE_IDS:
        assert np.allclose(start.devices[dev].position, frames[5].devices[dev].position, atol=1e-5)
        assert _quat_angle_deg(start.devices[dev].rotation, frames[5].devices[dev].rotation) < 1e-3
    assert np.allclose(next_anchors[-1][1], roots2[-1, [0, 2]])


@pytest.mark.parametrize("case", ["side", "back", "bend", "reverse", "turn", "short", "explicit", "brake"])
def test_only_ordinary_straight_walk_uses_path_projection(case):
    target = ArdyRetargeter(BodyProfile(height_m=1.5))
    rots, roots, headings = _rest_pose(5)
    roots[:, 2] = np.linspace(0., .8, 5)
    roots[2, 0] = .02
    if case == "side":
        roots[:, [0, 2]] = roots[:, [2, 0]]
    elif case == "back":
        roots[:, 2] *= -1
    elif case == "bend":
        roots[2, 0] = .18
    elif case == "reverse":
        roots[2, 2] = .05
    elif case == "turn":
        headings[-1] = math.radians(35.)
    elif case == "short":
        roots[:, 2] *= .2
    anchors = []
    target.retarget_arrays(
        rots, roots, headings, stabilize_mode="walking", out_anchors=anchors,
        preserve_gait=case != "explicit", is_braking=case == "brake",
    )
    assert np.allclose([origin for _, origin in anchors], roots[:, [0, 2]])
    assert np.allclose([angle for angle, _ in anchors], headings)


def test_head_rotation_axis_signs_match_anyadance():
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=False)

    # 1) ARDY +30 deg around +X (Left) nods chin DOWN -> AnyaDance -30 deg pitch around +X (Right)
    rots, roots, headings = _rest_pose(1)
    rots[0, 6] = _rx(30.0)
    f = retargeter.retarget_arrays(rots, roots, headings, stabilize_mode="off")[0]
    yaw, pitch, roll = rotmat_to_yxz_euler_deg(_quat_to_mat(f.devices["hmd"].rotation))
    assert abs(pitch - (-30.0)) < 0.2
    assert abs(yaw) < 0.2 and abs(roll) < 0.2

    # 2) ARDY +25 deg around +Y (Up) turns head LEFT -> AnyaDance +25 deg yaw around +Y (Up)
    rots, roots, headings = _rest_pose(1)
    rots[0, 6] = _ry(25.0)
    f = retargeter.retarget_arrays(rots, roots, headings, stabilize_mode="off")[0]
    yaw, pitch, roll = rotmat_to_yxz_euler_deg(_quat_to_mat(f.devices["hmd"].rotation))
    assert abs(yaw - 25.0) < 0.2
    assert abs(pitch) < 0.2 and abs(roll) < 0.2

    # 3) ARDY +20 deg around +Z (Forward) tilts head toward RIGHT shoulder -> AnyaDance -20 deg roll around +Z (Back)
    rots, roots, headings = _rest_pose(1)
    rots[0, 6] = _rz(20.0)
    f = retargeter.retarget_arrays(rots, roots, headings, stabilize_mode="off")[0]
    yaw, pitch, roll = rotmat_to_yxz_euler_deg(_quat_to_mat(f.devices["hmd"].rotation))
    assert abs(roll - (-20.0)) < 0.2
    assert abs(yaw) < 0.2 and abs(pitch) < 0.2


def test_stratified_hmd_stabilization_clamps_walking_tighter_than_idle():
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    rots, roots, headings = _rest_pose(1)
    # Extreme head rotation: 50 deg yaw, 35 deg pitch, 25 deg roll
    rots[0, 6] = _ry(50.0) @ _rx(35.0) @ _rz(25.0)

    f_walk = retargeter.retarget_arrays(rots, roots, headings, stabilize_mode="walking")[0]
    f_idle = retargeter.retarget_arrays(rots, roots, headings, stabilize_mode="idle")[0]

    yw, pw, rw = rotmat_to_yxz_euler_deg(_quat_to_mat(f_walk.devices["hmd"].rotation))
    yi, pi, ri = rotmat_to_yxz_euler_deg(_quat_to_mat(f_idle.devices["hmd"].rotation))

    w_env = HMD_STABILIZE_MODES["walking"]
    i_env = HMD_STABILIZE_MODES["idle"]
    assert abs(yw) <= w_env.max_yaw_deg + 0.1
    assert abs(pw) <= w_env.max_pitch_deg + 0.1
    assert abs(rw) <= w_env.max_roll_deg + 0.1
    assert abs(yi) > abs(yw) and abs(yi) <= i_env.max_yaw_deg + 0.1
    assert abs(pi) > abs(pw) and abs(pi) <= i_env.max_pitch_deg + 0.1
    validate_frame(f_walk, SafetyConfig())
    validate_frame(f_idle, SafetyConfig())


def test_20hz_to_60hz_sampling_and_crossfade_continuity():
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig())
    rots, roots, headings = _rest_pose(frames=3)
    rots[1, 6] = _ry(15.0)
    rots[2, 6] = _ry(30.0)
    frames = retargeter.retarget_arrays(rots, roots, headings, stabilize_mode="off")

    mid = sample_chunk_at(frames, elapsed_s=0.025, fps=20.0)  # halfway between frame 0 and 1
    yaw_mid, _, _ = rotmat_to_yxz_euler_deg(_quat_to_mat(mid.devices["hmd"].rotation))
    assert abs(yaw_mid - 7.5) < 0.25

    blended = crossfade_frames(frames[0], frames[2], 0.5)
    yaw_blend, _, _ = rotmat_to_yxz_euler_deg(_quat_to_mat(blended.devices["hmd"].rotation))
    assert abs(yaw_blend - 15.0) < 0.25


def test_fk_core27_rest_and_single_joint_rotation():
    rots = np.broadcast_to(np.eye(3, dtype=np.float64), (1, 27, 3, 3)).copy()
    roots = np.asarray([[0.0, 0.9544128, 0.0]], dtype=np.float64)
    grots, posed = fk_core27(rots, roots)
    assert np.allclose(grots[0, 6], np.eye(3), atol=1e-12)
    assert np.allclose(posed[0, 0], roots[0], atol=1e-12)
    assert np.allclose(posed[0, 6], roots[0] + CORE27_NEUTRAL_JOINTS[6], atol=1e-12)
    # RightArm (idx 8) rotated +90 deg around +Y swings RightHand forward (+Z in ARDY)
    rots[0, 8] = _ry(90.0)
    _, posed2 = fk_core27(rots, roots)
    # RightArm -> RightHand vector in rest is (-0.528, 0, 0); Ry(+90) maps (-1, 0, 0) -> (0, 0, +1)
    assert posed2[0, 10, 2] > posed[0, 10, 2] + 0.45


def test_assess_chunk_health_accepts_calm_and_rejects_twitch_or_crouch():
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig())
    # Calm idle chunk -> healthy & relaxed fingers curled
    rots, roots, headings = _rest_pose(frames=10)
    calm = retargeter.retarget_arrays(rots, roots, headings, stabilize_mode="idle", open_hands=False)
    assert calm[0].controllers["right_controller"].finger_bends["middle"] > 0.15
    ok, reason, _ = assess_chunk_health(calm, fps=20.0, mode="idle", profile=retargeter.profile)
    assert ok is True and reason is None

    # Open hands and fist hand poses -> distinct finger curl targets
    wave = retargeter.retarget_arrays(rots, roots, headings, stabilize_mode="expressive", open_hands=True)
    assert wave[0].controllers["right_controller"].finger_bends["middle"] == 0.0
    fist = retargeter.retarget_arrays(rots, roots, headings, stabilize_mode="expressive", hand_pose="fist")
    assert fist[0].controllers["right_controller"].finger_bends["middle"] >= 0.85
    assert fist[0].controllers["left_controller"].finger_bends["thumb"] >= 0.70

    # High-frequency wrist twitch (alternating +60/-60 deg every 50ms = 2400 dps) -> rejected in idle and expressive
    rots_j, roots_j, headings_j = _rest_pose(frames=10)
    for t in range(10):
        rots_j[t, 10] = _rx(60.0 if (t % 2 == 0) else -60.0)
    jitter = retargeter.retarget_arrays(rots_j, roots_j, headings_j, stabilize_mode="idle")
    ok_j, reason_j, _ = assess_chunk_health(jitter, fps=20.0, mode="idle", profile=retargeter.profile)
    assert ok_j is False and reason_j is not None and "jitter" in reason_j
    ok_je, reason_je, _ = assess_chunk_health(jitter, fps=20.0, mode="expressive", profile=retargeter.profile)
    assert ok_je is False and reason_je is not None and "jitter" in reason_je

    # Single-frame fast wrist pronation snap (~3500 dps on 1 frame out of 20 during boxing jab) -> accepted in expressive
    rots_snap, roots_snap, headings_snap = _rest_pose(frames=20)
    for t in range(10, 20):
        rots_snap[t, 10] = _rx(175.0)
    snap_frames = retargeter.retarget_arrays(rots_snap, roots_snap, headings_snap, stabilize_mode="expressive", hand_pose="fist")
    ok_snap, reason_snap, snap_m = assess_chunk_health(snap_frames, fps=20.0, mode="expressive", profile=retargeter.profile)
    assert ok_snap is True and reason_snap is None and snap_m["max_hand_rot_dps"] > 3000.0

    # Vigorous expressive waving (~3.8 m/s, ~400 dps) -> accepted in expressive mode, rejected in idle
    rots_w, roots_w, headings_w = _rest_pose(frames=10)
    for t in range(10):
        # Swing right arm smoothly ~20 deg per 50ms (= 400 dps)
        rots_w[t, 8] = _rz(-40.0 + 20.0 * math.sin(t * 1.1))
    vigorous = retargeter.retarget_arrays(rots_w, roots_w, headings_w, stabilize_mode="expressive")
    ok_we, reason_we, _ = assess_chunk_health(vigorous, fps=20.0, mode="expressive", profile=retargeter.profile)
    assert ok_we is True and reason_we is None

    # Idle crouch collapse (hips dropped 35 cm) -> rejected
    rots_c, roots_c, headings_c = _rest_pose(frames=10)
    roots_c[:, 1] -= 0.35
    crouch = retargeter.retarget_arrays(rots_c, roots_c, headings_c, stabilize_mode="idle")
    ok_c, reason_c, _ = assess_chunk_health(crouch, fps=20.0, mode="idle", profile=retargeter.profile)
    assert ok_c is False and reason_c is not None and "crouch" in reason_c

    # Walking/turning face-plant collapse (hips drop to floor) -> rejected in walking/turning,
    # still permitted in expressive mode (e.g. intentional lying/rising performance).
    rots_f, roots_f, headings_f = _rest_pose(frames=10)
    for t in range(10):
        roots_f[t, 1] -= 0.70 * (t / 9.0)
    fall = retargeter.retarget_arrays(rots_f, roots_f, headings_f, stabilize_mode="walking")
    ok_fw, reason_fw, _ = assess_chunk_health(fall, fps=20.0, mode="walking", profile=retargeter.profile)
    assert ok_fw is False and reason_fw is not None and "collapse" in reason_fw
    ok_ft, reason_ft, _ = assess_chunk_health(fall, fps=20.0, mode="turning", profile=retargeter.profile)
    assert ok_ft is False and reason_ft is not None and "collapse" in reason_ft
    ok_fe, reason_fe, _ = assess_chunk_health(fall, fps=20.0, mode="expressive", profile=retargeter.profile)
    assert ok_fe is True and reason_fe is None


def test_turning_roomscale_preserves_zero_slip_pivot_arc():
    """During stabilize_mode='turning', hips & HMD may travel within 0.28 m pivot radius while
    scheduler applies world yaw, so a planted stance foot does NOT translate/slide backward."""
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    rots, roots, headings = _rest_pose(frames=10)
    # Simulate pelvis shifting 0.20 m along +X while turning 45 deg CCW
    for t in range(10):
        frac = t / 9.0
        ang = 45.0 * frac
        rots[t, 0] = _ry(ang)
        headings[t] = math.radians(ang)
        roots[t, 0] = 0.20 * frac
    frames = retargeter.retarget_arrays(
        rots, roots, headings, stabilize_mode="turning", preserve_relative_yaw=False
    )
    # Hip retains the 0.20 m scaled pivot shift (~0.16 m) instead of being crushed to 0.00 m
    hip_disp = math.hypot(
        frames[-1].devices["hip"].position[0] - frames[0].devices["hip"].position[0],
        frames[-1].devices["hip"].position[2] - frames[0].devices["hip"].position[2],
    )
    assert 0.12 <= hip_disp <= 0.28
    # HMD follows cleanly over the pivoting pelvis (not yanked backward by an old 6 cm clamp)
    hmd_over_hip = math.hypot(
        frames[-1].devices["hmd"].position[0] - frames[-1].devices["hip"].position[0],
        frames[-1].devices["hmd"].position[2] - frames[-1].devices["hip"].position[2],
    )
    assert hmd_over_hip < 0.08
    validate_frame(frames[-1], SafetyConfig())


def test_cross_mode_glide_eliminates_cliff_across_all_transitions():
    """Exiting expressive (offset + yaw) or turning (offset) into idle/walking must start at
    0 cm / 0 deg discontinuity and smoothly glide back to (0, 0, 0 deg) without yanking the HMD."""
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)

    # 1) Expressive dance ends 0.32 m off-center and +35 deg rotated -> transitions to idle
    rots_e, roots_e, hdgs_e = _rest_pose(frames=10)
    for t in range(10):
        frac = t / 9.0
        ang = 35.0 * frac
        rots_e[t, 0] = _ry(ang)
        hdgs_e[t] = math.radians(ang)
        roots_e[t, 0] = 0.32 * frac
    exp_anchors: list[tuple[float, tuple[float, float]]] = []
    exp_frames = retargeter.retarget_arrays(
        rots_e, roots_e, hdgs_e, stabilize_mode="expressive", preserve_relative_yaw=True, out_anchors=exp_anchors
    )
    end_h, end_o = exp_anchors[-1]

    # Next idle chunk starts from the exact same ARDY pose (0.32 m, +35 deg)
    rots_i, roots_i, hdgs_i = _rest_pose(frames=20)
    rots_i[:, 0] = _ry(35.0)
    hdgs_i[:] = math.radians(35.0)
    roots_i[:, 0] = 0.32
    idle_frames = retargeter.retarget_arrays(
        rots_i,
        roots_i,
        hdgs_i,
        stabilize_mode="idle",
        preserve_relative_yaw=False,
        anchor_heading_rad=end_h,
        anchor_origin_xz=end_o,
    )
    # Zero position cliff at frame 0!
    cliff_m = math.hypot(
        idle_frames[0].devices["hip"].position[0] - exp_frames[-1].devices["hip"].position[0],
        idle_frames[0].devices["hip"].position[2] - exp_frames[-1].devices["hip"].position[2],
    )
    assert cliff_m < 0.005
    # HMD rides above the gliding pelvis on frame 0 (NOT yanked backward by 0.14 m idle clamp!)
    hmd_over_hip_0 = math.hypot(
        idle_frames[0].devices["hmd"].position[0] - idle_frames[0].devices["hip"].position[0],
        idle_frames[0].devices["hmd"].position[2] - idle_frames[0].devices["hip"].position[2],
    )
    assert hmd_over_hip_0 < 0.08
    # Smoothly centered at (0, 0) by end of idle chunk
    end_hip_r = math.hypot(idle_frames[-1].devices["hip"].position[0], idle_frames[-1].devices["hip"].position[2])
    assert end_hip_r < 0.06  # canonical hip mount Z offset is ~4.8 cm
    validate_frame(idle_frames[0], SafetyConfig())
    validate_frame(idle_frames[-1], SafetyConfig())

    # 2) Turning ends 0.14 m off-center -> transitions smoothly into walking with 0 cm cliff
    rots_t, roots_t, hdgs_t = _rest_pose(frames=10)
    for t in range(10):
        frac = t / 9.0
        ang = 90.0 * frac
        rots_t[t, 0] = _ry(ang)
        hdgs_t[t] = math.radians(ang)
        roots_t[t, 0] = 0.14 * frac
    turn_anchors: list[tuple[float, tuple[float, float]]] = []
    turn_frames = retargeter.retarget_arrays(
        rots_t, roots_t, hdgs_t, stabilize_mode="turning", preserve_relative_yaw=False, out_anchors=turn_anchors
    )
    th, to = turn_anchors[-1]
    rots_w, roots_w, hdgs_w = _rest_pose(frames=20)
    rots_w[:, 0] = _ry(90.0)
    hdgs_w[:] = math.radians(90.0)
    roots_w[:, 0] = 0.14
    walk_frames = retargeter.retarget_arrays(
        rots_w,
        roots_w,
        hdgs_w,
        stabilize_mode="walking",
        preserve_relative_yaw=False,
        anchor_heading_rad=th,
        anchor_origin_xz=to,
    )
    walk_cliff = math.hypot(
        walk_frames[0].devices["hip"].position[0] - turn_frames[-1].devices["hip"].position[0],
        walk_frames[0].devices["hip"].position[2] - turn_frames[-1].devices["hip"].position[2],
    )
    assert walk_cliff < 0.005

    # 3) Large 0.55 m offset returns across 2 chunks smoothly (capped at 0.35 m/chunk)
    rots_b, roots_b, hdgs_b = _rest_pose(frames=20)
    roots_b[:, 0] = 0.55
    c1_anchors: list[tuple[float, tuple[float, float]]] = []
    c1 = retargeter.retarget_arrays(
        rots_b, roots_b, hdgs_b, stabilize_mode="idle", anchor_origin_xz=(0.0, 0.0), out_anchors=c1_anchors
    )
    c2 = retargeter.retarget_arrays(
        rots_b, roots_b, hdgs_b, stabilize_mode="idle", anchor_origin_xz=c1_anchors[-1][1]
    )
    # Chunk 1 ends mid-way (~0.20 m scaled = ~0.16 m), chunk 2 continues seamlessly and reaches center
    c1_end_x = abs(c1[-1].devices["hip"].position[0])
    c2_start_x = abs(c2[0].devices["hip"].position[0])
    c2_end_x = abs(c2[-1].devices["hip"].position[0])
    assert 0.12 <= c1_end_x <= 0.22
    assert abs(c2_start_x - c1_end_x) < 0.005
    assert c2_end_x < 0.01


def test_bogus_multimeter_anchor_ignored_and_radial_clamp_survives_arbitrary_yaw():
    """A stale multi-meter anchor mismatch (e.g. NavMesh long walk prefetch) must be ignored,
    and _clamp_position's circular XZ bound must remain valid under arbitrary playspace yaw."""
    safety = SafetyConfig(max_position_abs_m=3.0, max_y_m=2.0)
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), safety, hmd_stabilize=True)

    # 1) Bogus 4.8 m anchor delta in idle/turning must be dropped instead of throwing the avatar off-center
    rots, roots, hdgs = _rest_pose(frames=10)
    roots[:, 2] = 8.0
    idle_safe = retargeter.retarget_arrays(rots, roots, hdgs, stabilize_mode="idle", anchor_origin_xz=(0.0, 3.2))
    assert math.hypot(idle_safe[0].devices["hip"].position[0], idle_safe[0].devices["hip"].position[2]) < 0.08
    turn_safe = retargeter.retarget_arrays(rots, roots, hdgs, stabilize_mode="turning", anchor_origin_xz=(0.0, 3.2))
    assert math.hypot(turn_safe[0].devices["hip"].position[0], turn_safe[0].devices["hip"].position[2]) < 0.08

    # 2) Circular clamp guarantees rotating (x, z) by 45 deg never exceeds max_position_abs_m
    cx, cy, cz = retargeter._clamp_position(np.asarray((5.0, 1.5, 5.0), dtype=np.float64))
    assert math.hypot(cx, cz) < safety.max_position_abs_m
    c45, s45 = math.cos(math.radians(45.0)), math.sin(math.radians(45.0))
    rx, rz = cx * c45 + cz * s45, -cx * s45 + cz * c45
    assert abs(rx) <= safety.max_position_abs_m and abs(rz) <= safety.max_position_abs_m

    # 3) Calm idle with a single-frame 820 dps wrist flick (med ~0 dps) is accepted (not falsely rejected)
    rots_f, roots_f, hdgs_f = _rest_pose(frames=20)
    for t in range(10, 20):
        rots_f[t, 10] = _rx(41.0)
    flick_frames = retargeter.retarget_arrays(rots_f, roots_f, hdgs_f, stabilize_mode="idle")
    ok_f, reason_f, _ = assess_chunk_health(flick_frames, fps=20.0, mode="idle", profile=retargeter.profile)
    assert ok_f is True and reason_f is None


def test_idle_roomscale_weight_shift_vs_braking_root_vel_and_hmd_freedom():
    """Calm idle preserves natural weight-shift (<= 0.18 m) & subtle posture twist (<= 14 deg),
    while braking idle keeps Root-Lock so 100% of deceleration displacement drives vel_drive."""
    from neko_anyadance_body.backend.ardy_retarget import compute_local_root_velocities

    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)

    # 1) Calm idle shifts weight 0.12 m sideways and turns hips +10 deg -> preserved visibly in playspace!
    rots_i, roots_i, hdgs_i = _rest_pose(frames=10)
    for t in range(10):
        u = t / 9.0
        roots_i[t, 0] = 0.12 * u
        rots_i[t, 0] = _ry(10.0 * u)
        hdgs_i[t] = math.radians(10.0 * u)
    idle_anchors: list[tuple[float, tuple[float, float]]] = []
    idle_frames = retargeter.retarget_arrays(
        rots_i, roots_i, hdgs_i, stabilize_mode="idle", is_braking=False, out_anchors=idle_anchors
    )
    hip_shift = abs(idle_frames[-1].devices["hip"].position[0] - idle_frames[0].devices["hip"].position[0])
    assert hip_shift > 0.08  # ~0.10 m scaled weight shift preserved (NOT welded to 0.0!)
    hip_yaw, _, _ = rotmat_to_yxz_euler_deg(_quat_to_mat(idle_frames[-1].devices["hip"].rotation))
    assert abs(hip_yaw - 10.0) < 1.5
    # And root_vels stay ~0 so VRChat joystick never drifts during calm standing sway!
    idle_vels = compute_local_root_velocities(idle_anchors, fps=20.0, scale=retargeter._scale)
    assert max(abs(v[0]) + abs(v[1]) for v in idle_vels) < 1e-4

    # 2) Braking idle (is_braking=True) moving +0.60 m forward -> routes 100% of velocity to vel_drive!
    rots_b, roots_b, hdgs_b = _rest_pose(frames=10)
    for t in range(10):
        roots_b[t, 2] = 0.60 * (t / 9.0)
    brake_anchors: list[tuple[float, tuple[float, float]]] = []
    retargeter.retarget_arrays(
        rots_b, roots_b, hdgs_b, stabilize_mode="idle", is_braking=True, out_anchors=brake_anchors
    )
    brake_vels = compute_local_root_velocities(brake_anchors, fps=20.0, scale=retargeter._scale)
    assert brake_vels[5][0] > 1.0  # forward deceleration velocity passed cleanly to vel_drive!

    # 3) Expressive HMD envelope allows generous head tilt/bow (> 20 deg pitch, > 15 deg roll)
    rots_e, roots_e, hdgs_e = _rest_pose(frames=1)
    rots_e[0, 6] = _rx(35.0) @ _rz(22.0)
    fe = retargeter.retarget_arrays(rots_e, roots_e, hdgs_e, stabilize_mode="expressive", preserve_relative_yaw=True)[0]
    _, pe, re = rotmat_to_yxz_euler_deg(_quat_to_mat(fe.devices["hmd"].rotation))
    assert abs(pe) > 25.0 and abs(re) > 15.0


def test_deep_bow_zero_gimbal_lock_and_c1_smooth_soft_clamp():
    """Verify: (1) _soft_clamp is strictly C1-continuous across knee=0.6*limit with zero step jump,
    and (2) bowing deep through -88 deg pitch and rising back up produces ZERO gimbal-lock whip
    and ZERO head-into-chest position crush."""
    from neko_anyadance_body.backend.ardy_retarget import _soft_clamp

    # 1) C1 continuity of _soft_clamp across 0..2*limit
    limit = 0.28
    prev = _soft_clamp(0.0, limit)
    for k in range(1, 200):
        x = k * 0.003
        cur = _soft_clamp(x, limit)
        step = cur - prev
        assert 0.0 <= step <= 0.0031  # never jumps backward or faster than slope 1.0!
        assert cur < limit
        prev = cur

    # 2) Deep 90 deg bow down and stand back up in expressive mode -> smooth rotation & zero head crush!
    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    retargeter_off = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=False)
    n = 31
    rots, roots, hdgs = _rest_pose(frames=n)
    for t in range(n):
        # Smooth triangle bow 0 -> 92 deg -> 0 deg around spine + neck (with slight 5 deg yaw/roll)
        frac = (t / 15.0) if t <= 15 else ((30 - t) / 15.0)
        bow_deg = 92.0 * frac
        rots[t, 1] = _rx(bow_deg * 0.65)
        rots[t, 6] = _rx(bow_deg * 0.35) @ _ry(5.0) @ _rz(4.0)
    f_on = retargeter.retarget_arrays(rots, roots, hdgs, stabilize_mode="expressive", preserve_relative_yaw=True)
    f_off = retargeter_off.retarget_arrays(rots, roots, hdgs, stabilize_mode="expressive", preserve_relative_yaw=True)
    for t in range(1, n):
        dr_on = _quat_angle_deg(f_on[t].devices["hmd"].rotation, f_on[t - 1].devices["hmd"].rotation)
        dr_off = _quat_angle_deg(f_off[t].devices["hmd"].rotation, f_off[t - 1].devices["hmd"].rotation)
        assert abs(dr_on - dr_off) < 0.2  # zero gimbal-lock whip!
        # No sudden position step or chest crush
        dp_on = math.dist(f_on[t].devices["hmd"].position, f_on[t - 1].devices["hmd"].position)
        dp_off = math.dist(f_off[t].devices["hmd"].position, f_off[t - 1].devices["hmd"].position)
        assert dp_on <= dp_off + 0.005
    # Max horizontal crush at peak bow is tiny (< 4 cm instead of 28 cm!)
    peak_gap = math.hypot(
        f_on[15].devices["hmd"].position[0] - f_off[15].devices["hmd"].position[0],
        f_on[15].devices["hmd"].position[2] - f_off[15].devices["hmd"].position[2],
    )
    assert peak_gap < 0.04


def test_lying_flat_zero_turntable_spin_and_atomic_yaw_handoff_invariance():
    """Verify Option 2:
    1) Lying flat on back across chunks with singular/flipped root_heading and 0.50 m shift
       produces 0.000 deg turntable spin and 0.000 mm ice-sliding;
    2) Exiting a +75 deg expressive spin (while 0.35 m off-center) into idle or walking via
       out_yaw_handoff yields exact SteamVR Frame-3 invariance (0.000 m, 0.000 deg) when
       composed with BodyScheduler._apply_play_space_yaw(+75 deg)."""
    from neko_anyadance_body.backend.ardy_retarget import rotate_frame_yaw

    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)

    # 1) Lying flat on back: chunk 1 lies down + shifts 0.50m + heading flips 135 deg; chunk 2 stays motionless on floor
    rots_lie1, roots_lie1, hdgs_lie1 = _rest_pose(frames=10)
    rots_lie1[:, 0] = _rx(-85.0)
    roots_lie1[:, 1] = 0.15
    roots_lie1[:, 2] = -0.50
    hdgs_lie1[:] = math.radians(135.0)
    anc1: list[tuple[float, tuple[float, float]]] = []
    ho1: list[float] = []
    f_lie1 = retargeter.retarget_arrays(
        rots_lie1, roots_lie1, hdgs_lie1,
        stabilize_mode="expressive", preserve_relative_yaw=True,
        anchor_heading_rad=0.0, anchor_origin_xz=(0.0, 0.0),
        out_anchors=anc1, out_yaw_handoff=ho1,
    )
    assert ho1 == [0.0]

    anc2: list[tuple[float, tuple[float, float]]] = []
    ho2: list[float] = []
    f_lie2 = retargeter.retarget_arrays(
        rots_lie1, roots_lie1, hdgs_lie1,
        stabilize_mode="expressive", preserve_relative_yaw=True,
        anchor_heading_rad=anc1[-1][0], anchor_origin_xz=anc1[-1][1],
        out_anchors=anc2, out_yaw_handoff=ho2,
    )
    assert ho2 == [0.0]
    # Motionless lying body must NOT spin like a vinyl record or slide on ice!
    for dev in DEVICE_IDS:
        assert np.allclose(f_lie2[0].devices[dev].position, f_lie2[-1].devices[dev].position, atol=1e-5), dev
        assert _quat_angle_deg(f_lie2[0].devices[dev].rotation, f_lie2[-1].devices[dev].rotation) < 1e-3, dev
        assert np.allclose(f_lie1[-1].devices[dev].position, f_lie2[0].devices[dev].position, atol=1e-5), dev

    # 2) Upright +75 deg expressive spin + 0.35 m off-center -> idle & walking atomic handoff
    rots_e, roots_e, hdgs_e = _rest_pose(frames=10)
    rots_e[:, 0] = _ry(75.0)
    roots_e[:, 0] = 0.30
    roots_e[:, 2] = 0.18
    hdgs_e[:] = math.radians(75.0)
    anc_e: list[tuple[float, tuple[float, float]]] = []
    ho_e: list[float] = []
    fe = retargeter.retarget_arrays(
        rots_e, roots_e, hdgs_e,
        stabilize_mode="expressive", preserve_relative_yaw=True,
        anchor_heading_rad=0.0, anchor_origin_xz=(0.0, 0.0),
        out_anchors=anc_e, out_yaw_handoff=ho_e,
    )
    assert ho_e == [0.0]

    for next_mode in ("idle", "walking", "turning"):
        anc_n: list[tuple[float, tuple[float, float]]] = []
        ho_n: list[float] = []
        fn = retargeter.retarget_arrays(
            rots_e, roots_e, hdgs_e,
            stabilize_mode=next_mode, preserve_relative_yaw=False,
            anchor_heading_rad=anc_e[-1][0], anchor_origin_xz=anc_e[-1][1],
            out_anchors=anc_n, out_yaw_handoff=ho_n,
        )
        assert len(ho_n) == 1
        assert abs(math.degrees(ho_n[0]) - 75.0) < 1e-4
        # Composing Frame-2 fn[0] with scheduler._apply_play_space_yaw(+75 deg) equals fe[-1] to machine precision!
        world_after = rotate_frame_yaw(fn[0], ho_n[0])
        for dev in DEVICE_IDS:
            # X/Z match to machine precision (<1e-12); Y may differ by <0.1 mm across expressive/walking vertical_gain
            assert np.allclose(fe[-1].devices[dev].position, world_after.devices[dev].position, atol=1e-4), (next_mode, dev)
            assert _quat_angle_deg(fe[-1].devices[dev].rotation, world_after.devices[dev].rotation) < 1e-3, (next_mode, dev)
        # And the body stays motionless at +75 deg in SteamVR world across the whole idle chunk (0 deg turntable spin!)
        if next_mode == "idle":
            world_end = rotate_frame_yaw(fn[-1], ho_n[0])
            assert _quat_angle_deg(world_after.devices["hip"].rotation, world_end.devices["hip"].rotation) < 1e-3


@pytest.mark.parametrize("distance", [.14, .15, .18, .22, .30])
def test_navigation_idle_preserves_planted_feet_across_chunks(distance):
    """双脚没有移动时，继承位置不应触发回中或半径收缩。"""
    target = ArdyRetargeter(BodyProfile(height_m=1.5))
    pose = _rest_pose(frames=40)
    origin = (0., -distance)
    for _ in range(3):
        anchors = []
        frames = target.retarget_arrays(
            *pose, navigation_settle=True, anchor_origin_xz=origin, out_anchors=anchors,
        )
        for foot in ("left_foot", "right_foot"):
            pos = frames[0].devices[foot].position
            assert all(math.dist(f.devices[foot].position, pos) < 1e-8 for f in frames)
        assert all(a[1] == pytest.approx(origin) for a in anchors)
        origin = anchors[-1][1]
    # 新起步仍能把偏移随行走接走，原本的普通待机规则也不变。
    walking = []
    target.retarget_arrays(*pose, stabilize_mode="walking", anchor_origin_xz=origin, out_anchors=walking)
    assert walking[-1][1] == pytest.approx((0., 0.))
    if distance > .14:
        ordinary = target.retarget_arrays(*pose, anchor_origin_xz=origin)
        assert math.dist(ordinary[0].devices["hip"].position, ordinary[-1].devices["hip"].position) > .1


@pytest.mark.parametrize("contacts", [True, False])
def test_navigation_brake_waits_through_gait_valley(contacts):
    """骨盆短暂停顿后还有最后一步，落地后的小幅重心变化留在局部空间。"""
    target = ArdyRetargeter(BodyProfile(height_m=1.5))
    rots, roots, hdgs = _rest_pose(frames=26)
    roots[:, 2] = np.interp(np.arange(26), [0, 3, 8, 14, 25], [0., .15, .15, .45, .485])
    weights = np.ones((26, 4)) if contacts else None
    if contacts:
        weights[8:14, 2:] = 0.
    anchors = []
    frames = target.retarget_arrays(
        rots, roots, hdgs, is_braking=True, navigation_settle=True,
        foot_contacts=weights, out_anchors=anchors,
    )
    assert anchors[14][1] == pytest.approx((0., .45))
    assert all(a[1] == pytest.approx(anchors[14][1]) for a in anchors[14:])
    assert math.dist(frames[14].devices["hip"].position, frames[-1].devices["hip"].position) > .02


def test_navigation_plant_requires_both_support_and_low_foot_speed():
    from neko_anyadance_body.backend.ardy_retarget import _navigation_plant_frame

    rots, roots, _ = _rest_pose(frames=24)
    _, joints = fk_core27(rots, roots)
    weights = np.ones((24, 4))
    # 先单脚着地，后右脚虽报告接触仍在动。最后只有右脚前掌是稳定支撑点。
    weights[:8, 2:] = 0.
    weights[8:, 2] = 0.
    joints[8:15, 22, 2] += np.arange(7) * .014
    joints[15:, 22, 2] += .084
    assert _navigation_plant_frame(joints, roots, weights, .83, 20.) == 14
    weights[:, 2:] = 0.
    assert _navigation_plant_frame(joints, roots, weights, .83, 20.) is None
    weights[:] = 1.
    weights[14:18, 2:] = 0.
    assert _navigation_plant_frame(joints, roots, weights, .83, 20.) == 18


def test_navigation_idle_room_for_sway_without_moving_floor():
    target = ArdyRetargeter()
    rots, roots, hdgs = _rest_pose(frames=40)
    roots[:, 2] = .03 * np.sin(np.linspace(0., math.pi, len(roots)))
    anchors = []
    target.retarget_arrays(
        rots, roots, hdgs, anchor_origin_xz=(0., -.18), navigation_settle=True, out_anchors=anchors,
    )
    assert all(a[1] == pytest.approx((0., -.18)) for a in anchors)


def test_braking_hybrid_anchor_freezes_floor_once_feet_plant():
    """刹停段前半程（高速收脚）Root-Lock 把速度送给 vel_drive；一旦双脚踩实（<=0.22 m/s），
    锚点立刻冻结在落脚点，后半程骨盆微晃只动骨盆、不再倒拖支撑脚且 root_vels 归零。"""
    from neko_anyadance_body.backend.ardy_retarget import compute_local_root_velocities

    retargeter = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    rots, roots, hdgs = _rest_pose(frames=20)
    # 帧 0..7：减速收脚（0.08 m/帧 ≈ 1.6 m/s -> 渐停）；帧 8..19：双脚踩实后骨盆小幅微晃 +0.06 m（0.005 m/帧 ≈ 0.1 m/s）
    z = 0.0
    for t in range(20):
        if t == 0:
            z = 0.0
        elif t <= 7:
            z += 0.08 * (1.0 - (t - 1) / 8.0)
        else:
            z += 0.005
        roots[t, 2] = z

    anchors: list[tuple[float, tuple[float, float]]] = []
    frames = retargeter.retarget_arrays(
        rots, roots, hdgs, stabilize_mode="idle", is_braking=True, out_anchors=anchors
    )
    vels = compute_local_root_velocities(anchors, fps=20.0, scale=retargeter._scale)
    # 前半段收脚期间，速度完整进入 vel_drive
    assert vels[2][0] > 0.8
    # 双脚踩实后（帧 12..19），锚点冻结在落脚点 -> root_vels 严格为 0.0，不驱动 VRChat 继续滑行！
    assert max(abs(v[0]) + abs(v[1]) for v in vels[12:]) < 1e-4
    # 同时后半段骨盆的自然微晃在 playspace 中得以保留（不再倒拖支撑脚）
    hip_settle = abs(frames[-1].devices["hip"].position[2] - frames[11].devices["hip"].position[2])
    assert hip_settle > 0.02


@pytest.mark.parametrize(
    "is_braking,entry_m",
    [
        (False, 0.0), (False, 0.18), (False, 0.22), (False, 0.25), (False, 0.45),
        (True, 0.0), (True, 0.17), (True, 0.18), (True, 0.25), (True, 0.45),
    ],
)
def test_navigation_settle_ankle_lean_produces_zero_foot_slide(is_braking, entry_m):
    """回归 walk/two 停步后脚底同步平移：双脚踩实原位、骨盆前倾 9 cm 时，无论是否经过刹停段都不应撞墙滑脚。"""
    from neko_anyadance_body.backend import ardy_retarget as ar

    rt = ArdyRetargeter(BodyProfile(height_m=1.50))
    rots, roots, hdgs = _rest_pose(frames=40)
    length = float(ar.CORE27_NEUTRAL_JOINTS[19, 1] - ar.CORE27_NEUTRAL_JOINTS[21, 1])
    for i in range(len(roots)):
        z = 0.09 * float(np.clip((i - 5) / 16.0, 0.0, 1.0))
        angle = math.degrees(math.asin(z / length))
        rots[i, 19] = rots[i, 23] = _rx(angle)
        rots[i, 21] = rots[i, 25] = _rx(-angle)
        roots[i, 2] = z
        roots[i, 1] += math.sqrt(length ** 2 - z ** 2) - length
    contacts = np.ones((40, 4))
    anchors: list[tuple[float, tuple[float, float]]] = []
    frames = rt.retarget_arrays(
        rots,
        roots,
        hdgs,
        anchor_origin_xz=(0.0, -entry_m),
        out_anchors=anchors,
        foot_contacts=contacts,
        navigation_settle=True,
        is_braking=is_braking,
        stabilize_mode="idle",
    )
    for foot in ("left_foot", "right_foot"):
        diff = math.dist(frames[-1].devices[foot].position, frames[0].devices[foot].position)
        assert diff < 1e-6, (is_braking, entry_m, foot, diff)
    assert math.dist(anchors[-1][1], anchors[0][1]) < 1e-9


def test_navigation_settle_radius_is_bounded_across_drifting_chunks():
    """连续多段向外漂移时，导航落脚活动半径仍应受封顶上限约束，不会无限累积外逃。"""
    rt = ArdyRetargeter(BodyProfile(height_m=1.50))
    origin = (0.0, 0.0)
    z_cursor = 0.0
    for _ in range(12):
        rots, roots, hdgs = _rest_pose(frames=20)
        roots[:, 2] = np.linspace(z_cursor, z_cursor + 0.12, 20)
        anchors: list[tuple[float, tuple[float, float]]] = []
        rt.retarget_arrays(
            rots, roots, hdgs, anchor_origin_xz=origin, navigation_settle=True, out_anchors=anchors,
        )
        origin = anchors[-1][1]
        z_cursor = float(roots[-1, 2])
    # 12 * 0.12 = 1.44 m 累计漂移，但局部偏移被封顶在 1.00 m 以内
    assert abs(z_cursor - origin[1]) <= 1.01


def test_navigation_brake_weight_transfer_over_front_foot_does_not_hit_radius_wall():
    """回归实测 clip3 c=392：刹停冻地时 plant_err=0.15 m、随后骨盆向已踩实前脚前移 0.28 m 完成收步，不应撞 0.30 m 墙倒拖双脚。"""
    rt = ArdyRetargeter(BodyProfile(height_m=1.50))
    rots, roots, hdgs = _rest_pose(frames=40)
    # 帧 0..7 静止准备冻地，帧 8..39 骨盆平缓前移 0.28 m（速度 ~0.17 m/s <= 0.20 m/s），模拟收步重心转移至前脚上方
    roots[:, 2] = np.interp(np.arange(40), [0, 7, 39], [0.0, 0.0, 0.28])
    contacts = np.ones((40, 4))
    anchors: list[tuple[float, tuple[float, float]]] = []
    rt.retarget_arrays(
        rots,
        roots,
        hdgs,
        anchor_origin_xz=(0.0, -0.15),
        out_anchors=anchors,
        foot_contacts=contacts,
        navigation_settle=True,
        is_braking=True,
        stabilize_mode="idle",
    )
    # 全程锚点纹丝不动（0.15 + 0.28 = 0.43 m <= brake_plant_radius 0.50 m），双脚 0 cm 拖滑
    assert all(a[1] == pytest.approx((0.0, -0.15), abs=1e-6) for a in anchors)


def test_navigation_brake_sub_cutoff_tail_freezes_without_entry_glide_drag():
    """回归 two 首次停步：刹停段速度永久降到 vel_drive 截止线（0.20 m/s）以下后，即便有轻微调脚也不应倒拖支撑脚。"""
    rt = ArdyRetargeter(BodyProfile(height_m=1.50))
    rots, roots, hdgs = _rest_pose(frames=30)
    # 帧 0..7 快速减速（>0.5 m/s）；帧 8..29 慢速微挪 0.12 m（~0.11 m/s <= 0.20 m/s）并伴随第 16..18 帧短暂抬脚调站姿
    roots[:, 2] = np.interp(np.arange(30), [0, 7, 29], [0.0, 0.35, 0.47])
    contacts = np.ones((30, 4))
    contacts[16:19, 2:] = 0.0
    anchors: list[tuple[float, tuple[float, float]]] = []
    rt.retarget_arrays(
        rots,
        roots,
        hdgs,
        anchor_origin_xz=(0.0, -0.15),
        out_anchors=anchors,
        foot_contacts=contacts,
        navigation_settle=True,
        is_braking=True,
        stabilize_mode="idle",
    )
    # 帧 7 以后速度永久 <= 0.30 m/s、剩余位移 <= 0.35 m 且不超 0.75 m 封顶：锚点原地冻结，不倒拖双脚
    assert anchors[7][1] == pytest.approx((0.0, 0.20), abs=1e-6)
    assert all(a[1] == pytest.approx(anchors[7][1], abs=1e-6) for a in anchors[7:])


@pytest.mark.parametrize("entry_m,step_m", [(0.062, 0.42), (0.418, 0.28)])
def test_navigation_settle_post_brake_step_from_small_or_mid_offset_does_not_hit_artificial_wall(entry_m, step_m):
    """回归实测 Round 2 clip1 c=378 (0.418 -> 0.618 墙) 与 clip3 c=406 (0.062 -> 0.380 墙)：
    导航停稳续段只要总偏心仍在 0.75 m 安全封顶内，不得被人造子半径墙卡死倒拖双脚。"""
    rt = ArdyRetargeter(BodyProfile(height_m=1.50))
    rots, roots, hdgs = _rest_pose(frames=30)
    roots[:, 2] = np.linspace(0.0, step_m, 30)
    contacts = np.ones((30, 4))
    anchors: list[tuple[float, tuple[float, float]]] = []
    rt.retarget_arrays(
        rots,
        roots,
        hdgs,
        anchor_origin_xz=(0.0, -entry_m),
        out_anchors=anchors,
        foot_contacts=contacts,
        navigation_settle=True,
        stabilize_mode="idle",
    )
    assert all(a[1] == pytest.approx((0.0, -entry_m), abs=1e-6) for a in anchors)


def test_navigation_brake_low_speed_shuffle_freezes_before_vel_drive_dropout():
    """回归实测 Round 2 clip3 Stop #4 (c=405)：刹车段进入 0.15..0.24 m/s 慢收脚（单脚慢抬、累计 ~0.20 m）时，
    vel_drive 已在 0.20 m/s 下松杆归零，本地必须同步冻地避免原地太空步；但偏心已近 0.75 m 封顶时不得误冻撞墙。"""
    rt = ArdyRetargeter(BodyProfile(height_m=1.50))
    rots, roots, hdgs = _rest_pose(frames=30)
    # 帧 0..4 高速减速（>0.5 m/s）；帧 5..29 以 ~0.22 m/s 慢收脚累计 0.24 m（缩放后 0.20 m）且单脚离地
    roots[:, 2] = np.interp(np.arange(30), [0, 4, 29], [0.0, 0.20, 0.44])
    contacts = np.ones((30, 4))
    contacts[5:, :2] = 0.0  # 左脚慢抬收步，右脚支撑
    anchors: list[tuple[float, tuple[float, float]]] = []
    rt.retarget_arrays(
        rots,
        roots,
        hdgs,
        anchor_origin_xz=(0.0, -0.062),
        out_anchors=anchors,
        foot_contacts=contacts,
        navigation_settle=True,
        is_braking=True,
        stabilize_mode="idle",
    )
    # 帧 4 之后无真迈步（<=0.30 m/s），且 0.062 + 0.24 = 0.302 <= 0.75 m：立刻冻地，支撑右脚 0 cm 滑移
    assert all(a[1] == pytest.approx(anchors[4][1], abs=1e-6) for a in anchors[4:])

    # 若入段已偏心 0.85 m，再叠加 0.24 m 会超 1.00 m 封顶，则不提前用 sub_idx 强冻
    anchors_far: list[tuple[float, tuple[float, float]]] = []
    rt.retarget_arrays(
        rots,
        roots,
        hdgs,
        anchor_origin_xz=(0.0, -0.85),
        out_anchors=anchors_far,
        foot_contacts=contacts,
        navigation_settle=True,
        is_braking=True,
        stabilize_mode="idle",
    )
    assert math.dist(anchors_far[-1][1], anchors_far[4][1]) > 0.10


def test_navigation_settle_corner_stop_at_085m_does_not_hit_radius_wall():
    """回归实测 Round 3 clip3 Stop #3 (c=474 turning -> c=475 idle)：
    高速转弯入目标落到 0.75 m 后，续段最后 10 cm 重心收稳（总偏心 0.85 m <= 1.00 m）不得撞墙倒拖双脚。"""
    rt = ArdyRetargeter(BodyProfile(height_m=1.50))
    rots, roots, hdgs = _rest_pose(frames=30)
    roots[:, 2] = np.linspace(0.0, 0.10, 30)
    contacts = np.ones((30, 4))
    anchors: list[tuple[float, tuple[float, float]]] = []
    rt.retarget_arrays(
        rots,
        roots,
        hdgs,
        anchor_origin_xz=(0.0, -0.75),
        out_anchors=anchors,
        foot_contacts=contacts,
        navigation_settle=True,
        stabilize_mode="idle",
    )
    assert all(a[1] == pytest.approx((0.0, -0.75), abs=1e-6) for a in anchors)


def test_navigation_brake_post_plant_hip_yaw_twist_does_not_rotate_planted_feet():
    """回归 free 刹停尾段保护：双脚落稳冻地后即使骨盆自然微转 12°，地板参考偏航也必须同步冻结，
    防止绕偏移原点旋转 playspace 把双脚扫出弧线滑步。"""
    rt = ArdyRetargeter(BodyProfile(height_m=1.50))
    rots, roots, hdgs = _rest_pose(frames=30)
    # 帧 0..5 减速落地，帧 6..29 停稳在偏移处但 root_heading 自然偏转 12°
    roots[:, 2] = np.interp(np.arange(30), [0, 5, 29], [0.0, 0.30, 0.30])
    hdgs[6:] = np.linspace(0.0, math.radians(12.0), 24)
    contacts = np.ones((30, 4))
    anchors: list[tuple[float, tuple[float, float]]] = []
    rt.retarget_arrays(
        rots,
        roots,
        hdgs,
        anchor_origin_xz=(0.0, -0.15),
        out_anchors=anchors,
        foot_contacts=contacts,
        navigation_settle=True,
        is_braking=True,
        stabilize_mode="idle",
    )
    # 落稳帧起，anchor 的 heading 与 origin 均完全冻结
    assert all(a[0] == pytest.approx(anchors[6][0], abs=1e-6) for a in anchors[6:])
    assert all(a[1] == pytest.approx(anchors[6][1], abs=1e-6) for a in anchors[6:])


def test_idle_roomscale_preserves_small_sway_and_caps_pathological_unwind():
    """回归 Round 5 clip1 (c=834/c=840)：平静待机 <=18° 自然转髋 1:1 保留且 t=0 零跳变，
    若异常回弹 -115° 则软封顶在 ±30° 保护 NavMesh 朝向；显式表演仍保留完整自由转体。"""
    rt = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    rots, roots, hdgs = _rest_pose(frames=3)
    # 帧 0: 0°；帧 1: +15°（<=18° 线性区）；帧 2: -115°（异常大回弹）
    rots[1, 0] = _ry(15.0)
    hdgs[1] = math.radians(15.0)
    rots[2, 0] = _ry(-115.0)
    hdgs[2] = math.radians(-115.0)

    idle_frames = rt.retarget_arrays(rots, roots, hdgs, stabilize_mode="idle", preserve_relative_yaw=False)
    hip_yaw_1, _, _ = rotmat_to_yxz_euler_deg(_quat_to_mat(idle_frames[1].devices["hip"].rotation))
    hip_yaw_2, _, _ = rotmat_to_yxz_euler_deg(_quat_to_mat(idle_frames[2].devices["hip"].rotation))
    assert abs(hip_yaw_1 - 15.0) < 0.5
    assert abs(hip_yaw_2) <= 30.5

    expr_frames = rt.retarget_arrays(rots, roots, hdgs, stabilize_mode="expressive", preserve_relative_yaw=True)
    expr_yaw_2, _, _ = rotmat_to_yxz_euler_deg(_quat_to_mat(expr_frames[2].devices["hip"].rotation))
    assert abs(expr_yaw_2 - (-115.0)) < 1.0


def test_braking_fixed_yaw_eliminates_offcenter_lever_arm_foot_sweep():
    """回归 offline_verify_87 clip3 Stop #4：偏心 0.56 m 刹停期间骨盆自然微摆 14° 时，
    参考航向必须锁定 start_theta，绝不把偏心杠杆臂（r × Δθ ≈ 14 cm）横扫到地面支撑脚上。"""
    rt = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    rots, roots, hdgs = _rest_pose(frames=20)
    # 帧 0..19 骨盆前移 0.40 m 且自然偏航微摆 14°，同时左脚与骨盆同步（模拟世界静止支撑，只检查侧向横扫）
    for t in range(20):
        u = t / 19.0
        roots[t, 2] = 0.40 * u
        yaw_deg = 14.0 * math.sin(u * math.pi)
        rots[t, 0] = _ry(yaw_deg)
        hdgs[t] = math.radians(yaw_deg)
    anchors: list[tuple[float, tuple[float, float]]] = []
    frames = rt.retarget_arrays(
        rots,
        roots,
        hdgs,
        stabilize_mode="idle",
        is_braking=True,
        navigation_settle=True,
        anchor_origin_xz=(0.0, -0.56),
        out_anchors=anchors,
    )
    # 全程参考航向恒定为 0.0 rad（0° 杠杆臂横扫）
    assert all(abs(a[0]) < 1e-6 for a in anchors)
    # 骨盆局部 X 只有 5 cm 安装偏置随 14° 旋转的 1.2 cm，绝不会因 0.56 m * sin(14°) 被甩出 ~11 cm 杠杆臂横扫
    max_hip_x = max(abs(f.devices["hip"].position[0]) for f in frames)
    assert max_hip_x < 0.02


def test_forward_walk_glide_return_progress_weighted_and_caps_lateral_slip():
    """回归 offline_verify_87 clip3 Leg 3/4：带大偏心起走时：
    1) 纵向回中按真实行走进度调制，起步 0 速段绝不把 root_vels 拉成负值，巡航段落在 vel_drive 驱动包络内；
    2) 直走无横向摇杆，大侧向偏心（0.30 m）单段回中严格限幅 <= 4 cm，避免横向冰滑。"""
    from neko_anyadance_body.backend.ardy_retarget import compute_local_root_velocities

    rt = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    rots, roots, hdgs = _rest_pose(frames=40)
    # 模拟带起步加速斜坡的 2.4 m 直线行走：前 4 帧几乎静止，随后加速到 ~1.35 m/s
    z = np.zeros(40, dtype=np.float64)
    for t in range(1, 40):
        u_r = min(1.0, t / 8.0)
        ramp = u_r * u_r * (3.0 - 2.0 * u_r)
        z[t] = z[t - 1] + 0.072 * ramp
    roots[:, 2] = z
    # 入段时角色在 playspace 后方 0.30 m、侧向 0.30 m（即 anchor_origin_xz = (-0.30, +0.30) -> entry_off = (+0.30, -0.30)）
    anchors: list[tuple[float, tuple[float, float]]] = []
    rt.retarget_arrays(
        rots,
        roots,
        hdgs,
        stabilize_mode="walking",
        anchor_origin_xz=(-0.30, 0.30),
        out_anchors=anchors,
    )
    vels = compute_local_root_velocities(anchors, fps=20.0, scale=rt._scale)
    # 1) 起步低速帧绝不能因为反向回中把前向速度拉负
    assert min(v[0] for v in vels) >= -1e-4
    # 2) 横向回中严格限幅在 0.04 m 内（原点 X 只从 -0.30 温和移到 -0.26，不强拖 30 cm 横滑）
    dx_origin = abs(anchors[-1][1][0] - anchors[0][1][0])
    assert dx_origin <= 0.041
    # 3) 纵向偏心（-0.30 m <= 0.14 * 2.48 m）完整、平滑地融入步进速度中消化掉
    end_z_err = abs((roots[-1, 2] - anchors[-1][1][1]))
    assert end_z_err < 0.01


def test_goal_plant_tracks_curved_approach_then_freezes_planted_feet():
    """目标追随带自带停步（goal_plant=True）：前段过弯完整剥离弧线位移与偏航，
    双脚在终点落稳后冻结 root_xz_origin 与 align_theta，后段微晃绝不产生滑步或偏航飘移。"""
    from neko_anyadance_body.backend.ardy_retarget import compute_local_root_velocities

    rt = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    rots, roots, hdgs = _rest_pose(frames=40)
    # 帧 0..22 沿左弯走 1.1 m 并转向 +35°；帧 23..39 停稳（仅留 1.5 cm 轻微重心晃动与 4° 髋微摆）
    x_cur, z_cur = 0.0, 0.0
    for t in range(40):
        if t <= 22:
            u = t / 22.0
            yaw_deg = 35.0 * u
            spd = 0.065 * math.sin(u * math.pi)
            h = math.radians(yaw_deg)
            if t > 0:
                x_cur += spd * math.sin(h)
                z_cur += spd * math.cos(h)
            roots[t, 0] = x_cur
            roots[t, 2] = z_cur
            rots[t, 0] = _ry(yaw_deg)
            hdgs[t] = h
        else:
            u_idle = (t - 22) / 17.0
            roots[t, 0] = x_cur + 0.012 * math.sin(u_idle * math.pi)
            roots[t, 2] = z_cur + 0.010 * math.sin(u_idle * math.pi)
            yaw_deg = 35.0 + 4.0 * math.sin(u_idle * math.pi)
            rots[t, 0] = _ry(yaw_deg)
            hdgs[t] = math.radians(yaw_deg)

    anchors: list[tuple[float, tuple[float, float]]] = []
    rt.retarget_arrays(
        rots,
        roots,
        hdgs,
        stabilize_mode="walking",
        goal_plant=True,
        navigation_settle=True,
        preserve_gait=False,
        out_anchors=anchors,
    )
    vels = compute_local_root_velocities(anchors, fps=20.0, scale=rt._scale)
    # 1) 前段弯道行走完整剥离出向前速度与弯道转向角（末速跌破 0.30 m/s 时在第 20 帧 ≈31.8° 处自然冻结落脚）
    assert max(v[0] for v in vels[:20]) > 0.85
    assert 30.0 < math.degrees(anchors[20][0]) <= 35.5
    # 2) 末段站稳后（帧 22..39）地板原点与参考偏航完全冻结，零速度零偏航滑移
    tail_origin = anchors[22][1]
    tail_yaw = anchors[22][0]
    for a in anchors[22:]:
        assert abs(a[0] - tail_yaw) < 1e-6
        assert math.hypot(a[1][0] - tail_origin[0], a[1][1] - tail_origin[1]) < 1e-6
    assert max(math.hypot(v[0], v[1]) for v in vels[24:]) < 1e-6


def test_goal_plant_glides_entry_offset_during_walk_then_freezes_and_bounds_turning():
    """回归多跳偏心累积导致转弯绕原点甩飞/回弹：
    1) goal_plant=True 入段带 0.35 m 偏心行走 1.2 m 后停步：行走阶段平滑把偏心消化回原点，
       落稳后（t >= brake_plant_idx）地板严格冻结 0 cm 滑移，偏心绝不越滚越大；
    2) turning_roomscale 在 navigation_settle=True 下不再允许偏心从 0.10 m 一路外漂到 1.00 m。"""
    rt = ArdyRetargeter(BodyProfile(height_m=1.50), SafetyConfig(), hmd_stabilize=True)
    rots, roots, hdgs = _rest_pose(frames=40)
    z_cur = 0.0
    for t in range(40):
        if t <= 22:
            u = t / 22.0
            spd = 0.085 * math.sin(u * math.pi)
            if t > 0:
                z_cur += spd
            roots[t, 2] = z_cur
        else:
            roots[t, 2] = z_cur

    anchors: list[tuple[float, tuple[float, float]]] = []
    rt.retarget_arrays(
        rots,
        roots,
        hdgs,
        stabilize_mode="walking",
        goal_plant=True,
        navigation_settle=True,
        preserve_gait=False,
        anchor_origin_xz=(0.0, -0.35),  # 入段偏心 +0.35 m
        out_anchors=anchors,
    )
    # 停稳后相对偏移显著收缩（不再维持或累加 0.35 m -> 0.70 m -> 1.00 m）
    end_err_m = math.hypot(roots[-1, 0] - anchors[-1][1][0], roots[-1, 2] - anchors[-1][1][1])
    assert end_err_m < 0.16
    # 落稳段（帧 22..39）锚点纹丝不动（0 cm 滑移）
    for a in anchors[22:]:
        assert math.hypot(a[1][0] - anchors[22][1][0], a[1][1] - anchors[22][1][1]) < 1e-6

    # turning_roomscale 从 0.10 m 偏心向外狂飘 0.75 m 时被 0.32 m 包络拦住，绝不扩成 0.85 m 甩飞杠杆臂
    rots_t, roots_t, hdgs_t = _rest_pose(frames=30)
    roots_t[:, 2] = np.linspace(0.0, 0.75, 30)
    anchors_t: list[tuple[float, tuple[float, float]]] = []
    rt.retarget_arrays(
        rots_t,
        roots_t,
        hdgs_t,
        stabilize_mode="turning",
        navigation_settle=True,
        anchor_origin_xz=(0.0, -0.10),
        out_anchors=anchors_t,
    )
    end_turn_err = math.hypot(roots_t[-1, 0] - anchors_t[-1][1][0], roots_t[-1, 2] - anchors_t[-1][1][1])
    assert end_turn_err <= 0.33





