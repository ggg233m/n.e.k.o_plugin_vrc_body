"""CoreSkeleton27 FK and Root-Locked 6-point AnyaDance retargeting.

Converts ARDY Core40 27-joint motion output (right-handed Y-up, +X left, +Z forward)
into AnyaDance 6-tracker FrameStates (right-handed Y-up, +X right, -Z forward):
  - 分离水平行程与朝向，普通直走时保留横向换重心和骨盆扭转。
  - Applies calibrated canonical tracker mount offsets so ARDY rest T-pose maps
    identically to AnyaDance neutral_frame().
  - Applies stratified HMD stabilization clamping to protect stereo SLAM / NavMesh
    during walking and turning while preserving expressive head motion while idle.
  - Provides 20 Hz -> 60 Hz linear/SLERP resampling and smooth crossfades.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from . import ardy_native
from .config import BodyProfile, SafetyConfig
from .model import (
    CONTROLLER_IDS,
    DEVICE_IDS,
    IDENTITY_QUAT,
    LEFT_CANONICAL_QUAT,
    RIGHT_CANONICAL_QUAT,
    ControllerState,
    DeviceState,
    FrameState,
    Quat,
    Vec3,
    neutral_frame,
    normalized_quat,
)
from .motion import euler_rotation, quat_multiply, quat_slerp, smoothstep, vec_lerp


CORE27_JOINT_NAMES: tuple[str, ...] = (
    "Hips",             # 0
    "Spine",            # 1
    "Spine1",           # 2
    "Spine2",           # 3
    "Spine3",           # 4
    "Neck",             # 5
    "Head",             # 6
    "RightShoulder",    # 7
    "RightArm",         # 8
    "RightForeArm",     # 9
    "RightHand",        # 10
    "RightHandEnd",     # 11
    "RightHandThumb1",  # 12
    "LeftShoulder",     # 13
    "LeftArm",          # 14
    "LeftForeArm",      # 15
    "LeftHand",         # 16
    "LeftHandEnd",      # 17
    "LeftHandThumb1",   # 18
    "RightUpLeg",       # 19
    "RightLeg",         # 20
    "RightFoot",        # 21
    "RightToeBase",     # 22
    "LeftUpLeg",        # 23
    "LeftLeg",          # 24
    "LeftFoot",         # 25
    "LeftToeBase",      # 26
)

CORE27_PARENTS: tuple[int, ...] = (
    -1,
    0, 1, 2, 3, 4, 5,
    4, 7, 8, 9, 10, 10,
    4, 13, 14, 15, 16, 16,
    0, 19, 20, 21,
    0, 23, 24, 25,
)

# Exact float32 neutral rest positions from ARDY CoreSkeleton27 (meters, Y-up, +X left, +Z forward).
CORE27_NEUTRAL_JOINTS: np.ndarray = np.asarray(
    (
        (0.0, 0.0, 0.0),
        (0.0, 0.07098910212516785, -0.04732609912753105),
        (0.0, 0.16420331597328186, -0.06376229226589203),
        (0.0, 0.2584953308105469, -0.07201182097196579),
        (0.0, 0.3531475365161896, -0.07201191782951355),
        (0.0, 0.6016095280647278, -0.03651756793260574),
        (0.0, 0.7297793626785278, -0.013917896896600723),
        (-0.03199490159749985, 0.5259195566177368, -0.01868729293346405),
        (-0.19090290367603302, 0.525919497013092, -0.01868729293346405),
        (-0.48633891344070435, 0.5259194374084473, -0.01868729293346405),
        (-0.7189909219741821, 0.5259193181991577, -0.01868729293346405),
        (-0.7886024117469788, 0.5259193181991577, -0.01868729293346405),
        (-0.746835470199585, 0.5073562860488892, 0.02772042341530323),
        (0.03199490159749985, 0.5259195566177368, -0.01868729293346405),
        (0.19090290367603302, 0.5259195566177368, -0.01868729293346405),
        (0.48633891344070435, 0.5259195566177368, -0.01868729293346405),
        (0.7189909219741821, 0.5259195566177368, -0.01868729293346405),
        (0.7886024117469788, 0.5259195566177368, -0.01868729293346405),
        (0.746835470199585, 0.5073565244674683, 0.02772042341530323),
        (-0.09491819888353348, -0.02772890031337738, 0.0),
        (-0.09491819888353348, -0.4398469030857086, 0.0),
        (-0.09491819888353348, -0.8959379196166992, 1.0127254295803483e-16),
        (-0.09491819888353348, -0.9544128179550171, 0.16065827012062073),
        (0.09491819888353348, -0.02772890031337738, 0.0),
        (0.09491819888353348, -0.4398469030857086, 0.0),
        (0.09491819888353348, -0.8959379196166992, 1.0127254295803483e-16),
        (0.09491819888353348, -0.9544128179550171, 0.16065827012062073),
    ),
    dtype=np.float64,
)

# Relative bone vectors in neutral T-pose (rel[j] = neutral[j] - neutral[parent[j]]).
_CORE27_REL_OFFSETS: np.ndarray = np.zeros_like(CORE27_NEUTRAL_JOINTS)
for _j, _p in enumerate(CORE27_PARENTS):
    if _p >= 0:
        _CORE27_REL_OFFSETS[_j] = CORE27_NEUTRAL_JOINTS[_j] - CORE27_NEUTRAL_JOINTS[_p]

_IDX_HIPS = 0
_IDX_HEAD = 6
_IDX_RIGHT_ARM = 8
_IDX_RIGHT_HAND = 10
_IDX_RIGHT_HAND_END = 11
_IDX_LEFT_ARM = 14
_IDX_LEFT_HAND = 16
_IDX_LEFT_HAND_END = 17
_IDX_RIGHT_FOOT = 21
_IDX_RIGHT_TOE = 22
_IDX_LEFT_FOOT = 25
_IDX_LEFT_TOE = 26

_DEVICE_JOINT_INDEX: dict[str, int] = {
    "hmd": _IDX_HEAD,
    "left_controller": _IDX_LEFT_HAND,
    "right_controller": _IDX_RIGHT_HAND,
    "hip": _IDX_HIPS,
    "left_foot": _IDX_LEFT_FOOT,
    "right_foot": _IDX_RIGHT_FOOT,
}

# Retarget parameters calibrated against live VRChat FBT + anime avatars (properly calibrated
# Upright ≈ 0.99, HMD = 1.50 m):
# - HMD & controllers are direct-tracked in SteamVR (NOT FBT offset-calibrated):
#   * HMD receives the +0.10 m head-origin -> headset mount lift (rest HMD = 1.50 m).
#   * 控制器沿肩到掌心放大 1.22 倍，与 AnyaDance 的 MMD 重定向一致。肩高补偿独立计算。
# - FBT trackers (hip, left_foot, right_foot) ARE offset-calibrated by VRChat against
#   neutral_frame() T-pose (hip y=1.07 m, feet y=0.26 m). They MUST carry rigid rotated
#   mount offsets (same as vmc_idle.py) so ARDY takeover causes zero floor sinking or knee bend.
_CANONICAL_HEIGHT_M = 1.50
_DEFAULT_HAND_REACH_SCALE = 1.22
# Core27 静止姿势的手腕旋转为单位阵。用静止前臂向量确定掌心在腕部局部坐标中的位置。
_LEFT_PALM_OFFSET = 0.21 * _CORE27_REL_OFFSETS[_IDX_LEFT_HAND]
_RIGHT_PALM_OFFSET = 0.21 * _CORE27_REL_OFFSETS[_IDX_RIGHT_HAND]
_DEFAULT_HAND_SHOULDER_DROP_M = 0.035
_DEFAULT_HEAD_MOUNT_UP_M = 0.10
_EXPRESSIVE_ROOMSCALE_RADIUS_M = 0.75
# 原地转身与平静待机的小范围活动半径：保留轴转踩步圆弧（0.22 m）与待机自然重心换脚/微晃（0.18 m），
# 离开阈值后由跨模式缓归温和回中；刹停段（is_braking=True）保持 Root-Lock 让全部刹停位移进 vel_drive。
_TURNING_ROOMSCALE_RADIUS_M = 0.22
_IDLE_ROOMSCALE_RADIUS_M = 0.18
# 平静待机段内允许自然微转髋的 C1 软封顶（<=18° 严格线性 1:1，封顶 30°），
# 防止前段偶发残余拧髋在 free 待机里反向回弹 100°+ 甩偏头显与 NavMesh 朝向；显式表演不受此限。
_IDLE_MAX_REL_YAW_DEG = 30.0
# 导航收步/站定落脚后保留的局部活动封顶半径：1.00 m（对应 playspace ~0.83 m，远低于 3.0 m 安全限幅），
# 既覆盖常规直走停步，也留足高速转弯入目标（walking -> turning -> idle 实测 ~0.85 m）的最后收步余量，
# 避免贴到 0.75 m 硬墙倒拖双脚，同时仍以固定上限封顶防止连续多段漂移无限外逃。
_NAVIGATION_SETTLE_MAX_RADIUS_M = 1.00
# 覆盖 service.py _ARDY_VEL_DRIVE_BRAKE_CUTOFF_MPS (0.20 m/s) 及紧邻低速慢收脚（<= 0.30 m/s），
# 远低于真实迈步速度（>= 0.45 m/s）：若刹车尾段不再有真迈步、剩余位移 <= 0.35 m 且装得进 0.75 m 封顶，
# 则提前冻结地板，避免 vel_drive 跌破 0.20 m/s 永久松杆后本地 Root-Lock 继续倒拖支撑脚。
_BRAKE_SUB_CUTOFF_SPEED_MPS = 0.30
_BRAKE_SUB_CUTOFF_TAIL_SPAN_M = 0.35
# 跨模式切回回中模式（idle / walking）时每 2 秒段最大平滑回中步幅与最大偏航回正角，
# 保证任何状态切换（expressive/turning -> idle/walking）都无瞬移断崖，且温和可控。
_GLIDE_RETURN_MAX_OFFSET_M = 0.35
_GLIDE_RETURN_MAX_YAW_DEG = 80.0
_FBT_TRACKER_IDS: tuple[str, ...] = ("hip", "left_foot", "right_foot")
_CANONICAL_FBT_POSITIONS: dict[str, np.ndarray] = {
    name: np.asarray(neutral_frame().devices[name].position, dtype=np.float64)
    for name in _FBT_TRACKER_IDS
}

# Proper 180-deg rotation around +Y: maps ARDY (+X left, +Y up, +Z fwd) -> AnyaDance (+X right, +Y up, -Z fwd).
_R_180_Y: np.ndarray = np.diag((-1.0, 1.0, -1.0))

# Valve Index controller rest orientation in AnyaDance T-pose (fingers straight along -X / +X,
# thumb edge forward -Z, palm down -Y), matching vmd_bake.py's calibrated Index grip basis
# (_NEUTRAL_INDEX_LEFT/RIGHT + _CONTROLLER_LOCAL_FORWARD). Using LEFT/RIGHT_CANONICAL_QUAT
# directly leaves a 59.5-deg forward wrist bend because the Index handle tilts forward.
INDEX_TPOSE_LEFT_QUAT: Quat = (
    -0.3800943947908253,
    0.3039723477891827,
    -0.6822359062708019,
    0.5456035474802066,
)
INDEX_TPOSE_RIGHT_QUAT: Quat = (
    -0.3800943947908253,
    -0.3039723477891827,
    0.6822359062708019,
    0.5456035474802066,
)

_REST_FLOOR_Y: float = float(min(CORE27_NEUTRAL_JOINTS[_IDX_LEFT_TOE, 1], CORE27_NEUTRAL_JOINTS[_IDX_RIGHT_TOE, 1]))
_REST_HEAD_Y: float = float(CORE27_NEUTRAL_JOINTS[_IDX_HEAD, 1])
_SOURCE_HEIGHT_M: float = (_REST_HEAD_Y - _REST_FLOOR_Y) + 0.12


@dataclass(frozen=True)
class HmdStabilizeEnvelope:
    """Bounds applied to HMD pose in Root-Locked AnyaDance space."""

    max_yaw_deg: float
    max_pitch_deg: float
    max_roll_deg: float
    max_horiz_m: float
    vertical_gain: float


HMD_STABILIZE_MODES: dict[str, HmdStabilizeEnvelope] = {
    "walking": HmdStabilizeEnvelope(
        max_yaw_deg=20.0,
        max_pitch_deg=16.0,
        max_roll_deg=8.0,
        # 放宽行走/慢跑头部自由度（保留 70% 真实跑步上下弹性与自然前倾/微晃），仍将剧烈甩头控制在 SLAM 安全区内。
        max_horiz_m=0.18,
        vertical_gain=0.70,
    ),
    "turning": HmdStabilizeEnvelope(
        max_yaw_deg=16.0,
        max_pitch_deg=12.0,
        max_roll_deg=6.0,
        # 放宽水平包络到 0.45 m（使 0.20 m 内的 _soft_clamp 衰减 < 1 cm，彻底消除 HMD 滞后拉歪上身）。
        max_horiz_m=0.45,
        vertical_gain=0.60,
    ),
    "idle": HmdStabilizeEnvelope(
        max_yaw_deg=35.0,
        max_pitch_deg=28.0,
        max_roll_deg=15.0,
        # 放宽待机头部自由度：支持自然歪头、低头/抬头看人与急停刹步短暂前倾卸力。
        max_horiz_m=0.30,
        vertical_gain=0.85,
    ),
    "expressive": HmdStabilizeEnvelope(
        max_yaw_deg=55.0,
        max_pitch_deg=45.0,
        max_roll_deg=25.0,
        # 表演模式下不做导航建图，几乎完全解放头部自由度（鞠躬、蹲跳、开心歪头、热舞头身一体）。
        max_horiz_m=0.95,
        vertical_gain=0.95,
    ),
}

_RELAXED_FINGER_BENDS: dict[str, float] = {
    "thumb": 0.12,
    "index": 0.18,
    "middle": 0.24,
    "ring": 0.28,
    "pinky": 0.32,
}
_OPEN_FINGER_BENDS: dict[str, float] = {
    "thumb": 0.0,
    "index": 0.0,
    "middle": 0.0,
    "ring": 0.0,
    "pinky": 0.0,
}
_FIST_FINGER_BENDS: dict[str, float] = {
    "thumb": 0.78,
    "index": 0.90,
    "middle": 0.92,
    "ring": 0.92,
    "pinky": 0.92,
}
_HAND_POSE_BENDS: dict[str, dict[str, float]] = {
    "relaxed": _RELAXED_FINGER_BENDS,
    "open": _OPEN_FINGER_BENDS,
    "fist": _FIST_FINGER_BENDS,
}


def _quat_angle_deg(a: Quat, b: Quat) -> float:
    dot = abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])
    return math.degrees(2.0 * math.acos(min(1.0, max(0.0, dot))))


def repair_idle_wrists(frames: Sequence[FrameState], fps: float) -> int:
    """只修复轻度腕部旋转噪声，保留手的位置、其余关节和首尾姿态。调用方仍须复检。"""
    if len(frames) < 5:
        return 0
    repaired = 0
    for dev in CONTROLLER_IDS:
        rotations = [f.devices[dev].rotation for f in frames]
        speeds = sorted(_quat_angle_deg(a, b) * fps for a, b in zip(rotations, rotations[1:]))
        med, p90 = speeds[len(speeds)//2], speeds[int(len(speeds)*0.9)]
        if speeds[-1] > 1100 or med > 350 or p90 > 750 or (med <= 180 and p90 <= 450):
            continue
        # 对称球面插值避免引入时间延迟，拒绝需要大幅改姿势的修正。
        filtered = rotations
        for _ in range(2):
            filtered = [filtered[0]] + [
                quat_slerp(q, quat_slerp(prev, nxt, 0.5), 0.5)
                for prev, q, nxt in zip(filtered, filtered[1:], filtered[2:])
            ] + [filtered[-1]]
        if max(_quat_angle_deg(a, b) for a, b in zip(rotations, filtered)) > 18:
            continue
        for frame, rot in zip(frames, filtered):
            frame.devices[dev].rotation = rot
        repaired += 1
    return repaired


def _navigation_plant_frame(
    joints: np.ndarray, roots: np.ndarray, contacts: Any, scale: float, fps: float,
) -> int | None:
    """从整段收步中找最后一步落稳的起点。短暂双支撑和骨盆速度波谷不能提前锁地。"""
    rate = max(1., float(fps))
    window = max(2, math.ceil(.15 * rate))
    if len(roots) <= window:
        return None
    weights = np.asarray(contacts, dtype=np.float64) if contacts is not None else None
    if weights is not None and (weights.shape != (len(roots), 4) or not np.isfinite(weights).all()):
        weights = None
    hip_speed = np.linalg.norm(np.diff(roots[:, (0, 2)], axis=0), axis=1) * scale * rate
    settled = hip_speed <= .22
    # 刹车段已有完整未来帧。只在最后一次明显迈步之后找落脚点，允许站稳后轻微摆动。
    stepping = hip_speed > .45
    for heel, toe, col in ((_IDX_LEFT_FOOT, _IDX_LEFT_TOE, 0), (_IDX_RIGHT_FOOT, _IDX_RIGHT_TOE, 2)):
        foot = joints[:, (heel, toe)]
        speed = np.linalg.norm(np.diff(foot, axis=0), axis=2) * scale * rate
        if weights is not None:
            contact = weights[:, col:col+2] >= .5
        else:
            # 旧服务可能不返回接触标记。仅接受靠近该脚最低位置且速度很低的支撑点。
            height = foot[:, :, 1]
            contact = (height - height.min(axis=0)) * scale <= .025
        planted = contact[:-1] & contact[1:]
        settled &= np.any(planted & (speed <= .16), axis=1)
        stepping |= np.all(speed > .45, axis=1)
        # 最后一步也可能很慢。连续离地两拍时，之前的双支撑仍是步间停顿。
        airborne = ~contact.any(axis=1)
        stepping |= airborne[:-1] & airborne[1:]
    start = int(np.flatnonzero(stepping)[-1]) + 1 if stepping.any() else 0
    for idx in range(start, len(roots) - window):
        if settled[idx:idx+window].all():
            return idx
    return None


def _stance_offsets(joints: np.ndarray, contacts: Any, scale: float, fps: float) -> dict[str, np.ndarray]:
    """在模型世界坐标中抵消支撑点的小幅水平漂移。保留脚跟滚至前掌的转动。"""
    if contacts is None:
        return {}
    try:
        weights = np.asarray(contacts, dtype=np.float64)
    except (ValueError, TypeError):
        return {}
    if not len(joints) or weights.shape != (len(joints), 4) or not np.isfinite(weights).all():
        return {}
    offsets = {}
    # Core27 通道顺序为左跟、左趾、右跟、右趾；至少两帧确认同一接触点。
    for dev, heel, toe, channel in (("left_foot", _IDX_LEFT_FOOT, _IDX_LEFT_TOE, 0),
                                     ("right_foot", _IDX_RIGHT_FOOT, _IDX_RIGHT_TOE, 2)):
        delta = np.zeros((len(joints), 3))
        stable = np.minimum(weights[:-1], weights[1:])
        toes = stable[:, channel+1] >= .5
        drift = np.where(toes[:, None], np.diff(joints[:, toe], axis=0),
                         np.diff(joints[:, heel], axis=0))
        support = (toes | (stable[:, channel] >= .5)) & (np.linalg.norm(drift, axis=1)*scale*fps <= .45)
        drift[:, 1] = 0.0
        edges = np.flatnonzero(np.diff(np.r_[False, support, False]))
        for idx in range(0, len(edges), 2):
            start, end = edges[idx:idx+2]
            next_start = edges[idx+2] if idx+2 < len(edges) else len(delta)-1
            release = min(4, next_start-end)
            correction = -np.cumsum(drift[start:end], axis=0)
            # 仅在离地后卸掉偏移。若片段末脚还在支撑，均摊必须保留的净位移，
            # 避免末帧回拉；混合系数对整个支撑段一致，保证修正不增加该段峰值。
            if release == 0:
                correction -= np.linspace(0., 1., end-start+1)[1:, None]*correction[-1]
            peak = float(np.linalg.norm(correction, axis=1).max()) * scale
            if peak < .001:
                continue
            factor = min(1., .03/peak)
            if release:
                factor = min(factor, .008*release/max(1e-9, np.linalg.norm(correction[-1])*scale))
            delta[start+1:end+1] = correction * factor
            if release:
                delta[end+1:end+release+1] = np.linspace(delta[end], np.zeros(3), release+1)[1:]
        offsets[dev] = delta
    return offsets


def assess_chunk_health(
    frames: Sequence[FrameState],
    *,
    fps: float = 20.0,
    mode: str = "idle",
    profile: BodyProfile | None = None,
) -> tuple[bool, str | None, dict[str, float]]:
    """Detect autoregressive rollout drift, crouching collapse, or high-frequency twitching.

    Returns ``(healthy, reject_reason, metrics)``.
    """
    if len(frames) < 2:
        return True, None, {}
    dt = 1.0 / max(1.0, float(fps))
    profile_scale = (profile.height_m if profile else _CANONICAL_HEIGHT_M) / _CANONICAL_HEIGHT_M
    rest_hip_y = float(_CANONICAL_FBT_POSITIONS["hip"][1]) * profile_scale
    rest_hmd_y = float(profile.height_m if profile else _CANONICAL_HEIGHT_M)

    hand_speeds: list[float] = []
    hand_rot_dps: list[float] = []
    hip_ys = [float(frames[0].devices["hip"].position[1])]
    hmd_ys = [float(frames[0].devices["hmd"].position[1])]

    for prev, curr in zip(frames, frames[1:]):
        hip_ys.append(float(curr.devices["hip"].position[1]))
        hmd_ys.append(float(curr.devices["hmd"].position[1]))
        for dev in CONTROLLER_IDS:
            pa = prev.devices[dev].position
            pb = curr.devices[dev].position
            dist = math.sqrt((pb[0] - pa[0]) ** 2 + (pb[1] - pa[1]) ** 2 + (pb[2] - pa[2]) ** 2)
            hand_speeds.append(dist / dt)
            ang = _quat_angle_deg(prev.devices[dev].rotation, curr.devices[dev].rotation)
            hand_rot_dps.append(ang / dt)

    hand_speeds.sort()
    hand_rot_dps.sort()
    n = len(hand_speeds)
    med_speed = hand_speeds[n // 2]
    p90_speed = hand_speeds[min(n - 1, int(n * 0.90))]
    max_speed = hand_speeds[-1]
    med_rot = hand_rot_dps[n // 2]
    p90_rot = hand_rot_dps[min(n - 1, int(n * 0.90))]
    max_rot = hand_rot_dps[-1]
    min_hip_ratio = min(hip_ys) / max(0.2, rest_hip_y)
    min_hmd_ratio = min(hmd_ys) / max(0.3, rest_hmd_y)

    metrics = {
        "median_hand_speed_mps": round(med_speed, 3),
        "p90_hand_speed_mps": round(p90_speed, 3),
        "max_hand_speed_mps": round(max_speed, 3),
        "median_hand_rot_dps": round(med_rot, 1),
        "p90_hand_rot_dps": round(p90_rot, 1),
        "max_hand_rot_dps": round(max_rot, 1),
        "min_hip_y_ratio": round(min_hip_ratio, 3),
        "min_hmd_y_ratio": round(min_hmd_ratio, 3),
    }

    if mode == "idle":
        if min_hip_ratio < 0.80:
            return False, f"idle_crouch_drift(hip_ratio={min_hip_ratio:.2f})", metrics
        # 用 med/p90 抑制单帧手腕微抖误杀（实测静止偶发 med=83dps、单帧 814dps），仍严格拦截真高频抽搐。
        if med_rot > 180.0 or p90_rot > 450.0 or max_rot > 1200.0:
            return False, f"hand_rot_jitter(med={med_rot:.0f}dps,p90={p90_rot:.0f}dps,max={max_rot:.0f}dps)", metrics
        if med_speed > 0.90 or p90_speed > 3.2 or max_speed > 5.5:
            return False, f"hand_pos_jitter(med={med_speed:.2f}mps,p90={p90_speed:.2f}mps,max={max_speed:.2f}mps)", metrics
        return True, None, metrics

    # 行走/转身（含刹停）只允许自然屈膝，绝不允许抽到前扑趴地/深弯腰低头撞地坏种子（如头显骤降 40 cm 穿模黑屏）；
    # expressive 模式保留无限制（允许主动坐下/蹲下/躺卧/起身表演）。
    if mode in ("walking", "turning"):
        if min_hip_ratio < 0.68:
            return False, f"locomotion_collapse_drift(hip_ratio={min_hip_ratio:.2f})", metrics
        if min_hmd_ratio < 0.82:
            return False, f"locomotion_collapse_drift(hmd_ratio={min_hmd_ratio:.2f})", metrics

    # Expressive / locomotion chunks legitimately reach ~3.5-5 m/s and occasional single-frame
    # fast wrist pronation snaps (~3500 dps at 20 Hz) during boxing punches; reject sustained
    # violent rotation divergence via median/p90 rather than single-frame max_rot.
    if med_rot > 720.0 or p90_rot > 1800.0:
        return False, f"hand_rot_jitter(med={med_rot:.0f}dps,p90={p90_rot:.0f}dps,max={max_rot:.0f}dps)", metrics
    if p90_speed > 6.5 or max_speed > 10.5:
        return False, f"hand_pos_jitter(p90={p90_speed:.2f}mps,max={max_speed:.2f}mps)", metrics
    return True, None, metrics


def chain_heights(
    rotations: Any, root_y: list[float], first: int, last: int,
) -> tuple[list[float], float]:
    """从髋关节沿连续的脊柱或腿链求高度，同时识别没有腿部旋转的占位数据。"""
    offsets = _CORE27_REL_OFFSETS[first:last+1]
    if isinstance(rotations, np.ndarray):
        result = ardy_native.chain_heights(rotations, root_y, first, offsets)
        if result is not None:
            return result

    # 只传播旋转矩阵的第二行，求高度无需算另外两行。
    chain = list(enumerate(offsets.tolist(), first))
    heights = []
    deviation = 0.0
    for t, y in enumerate(root_y):
        frame = rotations[t]
        x, u, z = map(float, frame[0][1])
        for j, (ox, oy, oz) in chain:
            y += x * ox + u * oy + z * oz
            m = frame[j]
            deviation = max(deviation, abs(float(m[0][0]) - 1), abs(float(m[1][1]) - 1),
                            abs(float(m[2][2]) - 1), abs(float(m[0][1])),
                            abs(float(m[0][2])), abs(float(m[1][2])))
            x, u, z = (x * float(m[0][i]) + u * float(m[1][i]) + z * float(m[2][i])
                       for i in range(3))
        heights.append(y)
    return heights, deviation


def fk_core27(
    local_rot_mats: np.ndarray,
    root_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward kinematics for ARDY CoreSkeleton27 (pure NumPy).

    Args:
        local_rot_mats: shape ``(T, 27, 3, 3)`` local rotation matrices.
        root_positions: shape ``(T, 3)`` world-space pelvis positions.

    Returns:
        ``(global_rot_mats, posed_joints)`` with shapes ``(T, 27, 3, 3)`` and ``(T, 27, 3)``.
    """
    rots = np.asarray(local_rot_mats, dtype=np.float64)
    roots = np.asarray(root_positions, dtype=np.float64)
    if rots.ndim != 4 or rots.shape[1:] != (27, 3, 3):
        raise ValueError(f"Expected local_rot_mats shape (T, 27, 3, 3), got {rots.shape}")
    if roots.ndim != 2 or roots.shape != (rots.shape[0], 3):
        raise ValueError(f"Expected root_positions shape ({rots.shape[0]}, 3), got {roots.shape}")

    t_len = rots.shape[0]
    global_rots = np.empty((t_len, 27, 3, 3), dtype=np.float64)
    posed_noroot = np.zeros((t_len, 27, 3), dtype=np.float64)

    global_rots[:, 0] = rots[:, 0]
    for j in range(1, 27):
        p = CORE27_PARENTS[j]
        # Every parent index p < j in CoreSkeleton27 topological order.
        posed_noroot[:, j] = posed_noroot[:, p] + np.einsum("tij,j->ti", global_rots[:, p], _CORE27_REL_OFFSETS[j])
        global_rots[:, j] = global_rots[:, p] @ rots[:, j]

    posed_joints = posed_noroot + roots[:, None, :]
    return global_rots, posed_joints


def rotmat_to_quat_xyzw(mat: np.ndarray) -> Quat:
    """Convert a 3x3 proper rotation matrix into a normalized (x, y, z, w) quaternion."""
    m00, m01, m02 = float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2])
    m10, m11, m12 = float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2])
    m20, m21, m22 = float(mat[2, 0]), float(mat[2, 1]), float(mat[2, 2])
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    return normalized_quat((qx, qy, qz, qw))


def rotmat_to_yxz_euler_deg(mat: np.ndarray) -> tuple[float, float, float]:
    """Decompose R = R_y(yaw) @ R_x(pitch) @ R_z(roll) into (yaw_deg, pitch_deg, roll_deg).

    Matches motion.euler_rotation(pitch_deg=..., yaw_deg=..., roll_deg=...).
    """
    # For R = Ry(y) Rx(p) Rz(r):
    #   R[1, 2] = -sin(p)
    #   R[0, 2] = sin(y) cos(p),  R[2, 2] = cos(y) cos(p)
    #   R[1, 0] = sin(r) cos(p),  R[1, 1] = cos(r) cos(p)
    sin_p = max(-1.0, min(1.0, -float(mat[1, 2])))
    pitch = math.asin(sin_p)
    cos_p = math.cos(pitch)
    if abs(cos_p) > 1e-5:
        yaw = math.atan2(float(mat[0, 2]), float(mat[2, 2]))
        roll = math.atan2(float(mat[1, 0]), float(mat[1, 1]))
    else:
        yaw = math.atan2(-float(mat[2, 0]), float(mat[0, 0]))
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def _soft_clamp(value: float, limit: float) -> float:
    """C1 连续软限幅（[-limit, +limit]）：0.6*limit 内严格线性无损，超出后切线连续过渡到 tanh，
    彻底消除旧版在 0.6*limit 与 1.0*limit 处的阶跃跳变（曾导致鞠躬起身瞬间头部瞬移 9 cm）。"""
    if limit <= 0.0:
        return 0.0
    knee = limit * 0.6
    mag = abs(value)
    if mag <= knee:
        return value
    headroom = limit - knee
    clamped = knee + headroom * math.tanh((mag - knee) / headroom)
    return math.copysign(clamped, value)


def _r_align_matrix(root_heading_rad: float) -> np.ndarray:
    """Proper rotation R_180_Y @ R_y(-heading) mapping ARDY world -> Root-Locked AnyaDance."""
    c = math.cos(root_heading_rad)
    s = math.sin(root_heading_rad)
    return np.asarray(
        (
            (-c, 0.0, s),
            (0.0, 1.0, 0.0),
            (-s, 0.0, -c),
        ),
        dtype=np.float64,
    )


def _infer_heading_from_hips(hips_rot_mat: np.ndarray) -> float:
    """Fallback heading angle if root_heading array is absent (forward = +Z column)."""
    fwd_x = float(hips_rot_mat[0, 2])
    fwd_z = float(hips_rot_mat[2, 2])
    if fwd_x * fwd_x + fwd_z * fwd_z < 1e-8:
        return 0.0
    return math.atan2(fwd_x, fwd_z)


def interpolate_frame_linear(a: FrameState, b: FrameState, alpha: float) -> FrameState:
    """Linearly resample two adjacent FrameStates (positions lerp + rotations SLERP)."""
    t = min(1.0, max(0.0, float(alpha)))
    if t <= 0.0:
        return a.clone()
    if t >= 1.0:
        return b.clone()
    devices: dict[str, DeviceState] = {}
    for name in DEVICE_IDS:
        da = a.devices[name]
        db = b.devices[name]
        devices[name] = DeviceState(
            position=vec_lerp(da.position, db.position, t),
            rotation=quat_slerp(da.rotation, db.rotation, t),
            valid=da.valid and db.valid,
            connected=da.connected and db.connected,
        )
    controllers: dict[str, ControllerState] = {}
    for name in CONTROLLER_IDS:
        ca = a.controllers[name]
        cb = b.controllers[name]
        bends = {
            k: ca.finger_bends.get(k, 0.0) + (cb.finger_bends.get(k, 0.0) - ca.finger_bends.get(k, 0.0)) * t
            for k in ca.finger_bends
        }
        controllers[name] = ControllerState(finger_bends=bends)
    return FrameState(
        devices=devices, controllers=controllers, in_place=b.in_place,
        root_offset_xz=(
            a.root_offset_xz[0] + (b.root_offset_xz[0] - a.root_offset_xz[0]) * t,
            a.root_offset_xz[1] + (b.root_offset_xz[1] - a.root_offset_xz[1]) * t,
        ),
    )


def crossfade_frames(prev: FrameState, curr: FrameState, progress: float) -> FrameState:
    """Smoothstep crossfade between two FrameStates across seams or handoffs."""
    return interpolate_frame_linear(prev, curr, smoothstep(progress))


def rotate_frame_yaw(frame: FrameState, yaw_rad: float) -> FrameState:
    """Rotate all 6 device positions and orientations around +Y by ``yaw_rad``."""
    if abs(yaw_rad) < 1e-9:
        return frame.clone()
    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    q_rot: Quat = (0.0, math.sin(yaw_rad * 0.5), 0.0, math.cos(yaw_rad * 0.5))
    devices: dict[str, DeviceState] = {}
    for name, dev in frame.devices.items():
        x, y, z = dev.position
        devices[name] = DeviceState(
            position=(x * cos_y + z * sin_y, y, -x * sin_y + z * cos_y),
            rotation=quat_multiply(q_rot, dev.rotation),
            valid=dev.valid,
            connected=dev.connected,
        )
    controllers = {
        name: ControllerState(finger_bends=dict(ctrl.finger_bends))
        for name, ctrl in frame.controllers.items()
    }
    rx, rz = frame.root_offset_xz
    return FrameState(
        devices=devices, controllers=controllers, in_place=frame.in_place,
        root_offset_xz=(rx * cos_y + rz * sin_y, rz * cos_y - rx * sin_y),
    )


def sample_chunk_at(frames: Sequence[FrameState], elapsed_s: float, fps: float = 20.0) -> FrameState:
    """Sample a 20 Hz FrameState sequence at arbitrary monotonic offset ``elapsed_s``."""
    if not frames:
        raise ValueError("frames sequence is empty")
    if len(frames) == 1 or elapsed_s <= 0.0:
        return frames[0].clone()
    pos = float(elapsed_s) * float(fps)
    idx0 = int(math.floor(pos))
    if idx0 >= len(frames) - 1:
        return frames[-1].clone()
    frac = pos - idx0
    return interpolate_frame_linear(frames[idx0], frames[idx0 + 1], frac)


def _straight_walk_path(
    roots: np.ndarray, headings: np.ndarray, scale: float,
) -> tuple[float, np.ndarray] | None:
    """只分离直走的行程。首尾落在同一条线上，段内保留真实步速与横摆。"""
    xz = roots[:, (0, 2)]
    delta = xz - xz[0]
    distance = float(np.linalg.norm(delta[-1]))
    if distance * scale < 0.30:
        return None
    forward = delta[-1] / distance
    course = math.atan2(float(forward[0]), float(forward[1]))
    # 比较朝向向量，跨越 ±π 时也能识别直走。侧步、倒走、明显转向沿用逐帧锁定。
    if np.any(np.cos(headings - course) < math.cos(math.radians(20.0))):
        return None
    progress = delta @ forward
    path = xz[0] + progress[:, None] * forward
    # 大幅弯道、折返不能当作换重心，否则会把导航位移留在局部空间。
    if np.max(np.linalg.norm(xz - path, axis=1)) * scale > 0.06:
        return None
    if np.max(np.maximum.accumulate(progress) - progress) * scale > 0.05:
        return None
    return course, path


def compute_local_root_velocities(
    anchors: Sequence[tuple[float, tuple[float, float]]],
    *,
    fps: float = 20.0,
    scale: float = 1.0,
) -> list[tuple[float, float]]:
    """Compute per-frame body-local horizontal root velocity ``(v_fwd_mps, v_right_mps)``.

    Projects the stripped playspace horizontal origin trajectory ``root_xz_origin[t]`` onto each
    frame's body heading ``align_theta`` and scales by ``scale`` (SteamVR meters/s). Because
    Root-Lock subtracts ``root_xz_origin`` from every joint before scaling by ``scale``, driving
    VRChat locomotion at this exact velocity cancels stance-foot ground slip 1:1.
    """
    n = len(anchors)
    if n == 0:
        return []
    if n == 1:
        return [(0.0, 0.0)]
    rate = max(1.0, float(fps))
    sc = float(scale)
    raw: list[tuple[float, float]] = []
    for i in range(n):
        if i == 0:
            vx = (anchors[1][1][0] - anchors[0][1][0]) * rate
            vz = (anchors[1][1][1] - anchors[0][1][1]) * rate
        elif i == n - 1:
            vx = (anchors[-1][1][0] - anchors[-2][1][0]) * rate
            vz = (anchors[-1][1][1] - anchors[-2][1][1]) * rate
        else:
            vx = (anchors[i + 1][1][0] - anchors[i - 1][1][0]) * (rate * 0.5)
            vz = (anchors[i + 1][1][1] - anchors[i - 1][1][1]) * (rate * 0.5)
        h = float(anchors[i][0])
        sin_h = math.sin(h)
        cos_h = math.cos(h)
        # 与 _r_align_matrix(h) 及 pcvr.py 严格一致：前进 = (sin h, cos h)，向右 = (-cos h, sin h)
        v_fwd = (vx * sin_h + vz * cos_h) * sc
        v_right = (-vx * cos_h + vz * sin_h) * sc
        raw.append((v_fwd, v_right))
    if n < 3:
        return raw
    # 轻量 3 点三角平滑 [0.2, 0.6, 0.2] 滤除 20 Hz 差分高频抖动，同时保留起步/停步斜坡与步频节奏。
    out: list[tuple[float, float]] = [raw[0]]
    for i in range(1, n - 1):
        vf = 0.2 * raw[i - 1][0] + 0.6 * raw[i][0] + 0.2 * raw[i + 1][0]
        vr = 0.2 * raw[i - 1][1] + 0.6 * raw[i][1] + 0.2 * raw[i + 1][1]
        out.append((vf, vr))
    out.append(raw[-1])
    return out


def sample_velocity_at(
    velocities: Sequence[tuple[float, float]],
    elapsed_s: float,
    fps: float = 20.0,
) -> tuple[float, float]:
    """Linearly interpolate a 20 Hz ``(v_fwd_mps, v_right_mps)`` trajectory at ``elapsed_s``."""
    if not velocities:
        return (0.0, 0.0)
    if len(velocities) == 1 or elapsed_s <= 0.0:
        return (float(velocities[0][0]), float(velocities[0][1]))
    pos = float(elapsed_s) * float(fps)
    idx0 = int(math.floor(pos))
    if idx0 >= len(velocities) - 1:
        return (float(velocities[-1][0]), float(velocities[-1][1]))
    frac = pos - idx0
    a = velocities[idx0]
    b = velocities[idx0 + 1]
    return (
        float(a[0]) + (float(b[0]) - float(a[0])) * frac,
        float(a[1]) + (float(b[1]) - float(a[1])) * frac,
    )


class ArdyRetargeter:
    """Retargets ARDY CoreSkeleton27 chunks into Root-Locked AnyaDance FrameStates."""

    def __init__(
        self,
        profile: BodyProfile | None = None,
        safety: SafetyConfig | None = None,
        *,
        hmd_stabilize: bool = True,
        hand_reach_scale: float = _DEFAULT_HAND_REACH_SCALE,
        hand_shoulder_drop_m: float = _DEFAULT_HAND_SHOULDER_DROP_M,
        head_mount_up_m: float = _DEFAULT_HEAD_MOUNT_UP_M,
    ) -> None:
        self.profile = profile or BodyProfile()
        self.safety = safety or SafetyConfig()
        self.hmd_stabilize = bool(hmd_stabilize)
        self.hand_reach_scale = float(hand_reach_scale)
        self.hand_shoulder_drop_m = float(hand_shoulder_drop_m)
        self.head_mount_up_m = float(head_mount_up_m)

        self._scale: float = self.profile.height_m / _SOURCE_HEIGHT_M
        profile_scale = self.profile.height_m / _CANONICAL_HEIGHT_M
        self._head_lift_y: float = self.head_mount_up_m * profile_scale
        self._hand_drop_y: float = self.hand_shoulder_drop_m * profile_scale
        self._hmd_ref: np.ndarray = np.asarray((0.0, self.profile.height_m, 0.0), dtype=np.float64)

        # Rigid FBT tracker mount offsets from ARDY rest skeleton to neutral_frame() T-pose,
        # rotated per frame with r_delta (matches vmc_idle.py so VRChat FBT calibration never sinks).
        rest_joints = CORE27_NEUTRAL_JOINTS.copy()
        rest_joints[:, 1] -= _REST_FLOOR_Y
        self._fbt_mount_offsets: dict[str, np.ndarray] = {}
        for dev in _FBT_TRACKER_IDS:
            rest_pos = (_R_180_Y @ rest_joints[_DEVICE_JOINT_INDEX[dev]]) * self._scale
            canonical_pos = _CANONICAL_FBT_POSITIONS[dev] * profile_scale
            self._fbt_mount_offsets[dev] = canonical_pos - rest_pos

        # 在追踪器的局部系内保存脚跟、前掌及髋关节。脚跟用踝关节在静止地面上的投影估计。
        self.sole_offsets: dict[str, tuple[Vec3, Vec3]] = {}
        for name, toe in (("left_foot", _IDX_LEFT_TOE), ("right_foot", _IDX_RIGHT_TOE)):
            ankle = _DEVICE_JOINT_INDEX[name]
            heel_offset = -self._fbt_mount_offsets[name]
            heel_offset[1] -= rest_joints[ankle, 1] * self._scale
            toe_offset = (_R_180_Y @ (rest_joints[toe] - rest_joints[ankle])) * self._scale
            toe_offset -= self._fbt_mount_offsets[name]
            self.sole_offsets[name] = (tuple(heel_offset.tolist()), tuple(toe_offset.tolist()))
        self.hip_joint_offset: Vec3 = tuple((-self._fbt_mount_offsets["hip"]).tolist())

    def _extract_device_anchors_single(
        self, joints_27: np.ndarray, global_rots: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """在 ARDY 空间定位六个设备。掌心随手腕转动，控制器握持方向在后续单独处理。"""
        l_shoulder = joints_27[_IDX_LEFT_ARM]
        l_palm = joints_27[_IDX_LEFT_HAND] + global_rots[_IDX_LEFT_HAND] @ _LEFT_PALM_OFFSET
        l_hand = l_shoulder + self.hand_reach_scale * (l_palm - l_shoulder)

        r_shoulder = joints_27[_IDX_RIGHT_ARM]
        r_palm = joints_27[_IDX_RIGHT_HAND] + global_rots[_IDX_RIGHT_HAND] @ _RIGHT_PALM_OFFSET
        r_hand = r_shoulder + self.hand_reach_scale * (r_palm - r_shoulder)

        return {
            "hmd": joints_27[_IDX_HEAD],
            "left_controller": l_hand,
            "right_controller": r_hand,
            "hip": joints_27[_IDX_HIPS],
            "left_foot": joints_27[_IDX_LEFT_FOOT],
            "right_foot": joints_27[_IDX_RIGHT_FOOT],
        }

    def _project_devices(
        self, global_rots: np.ndarray, posed_joints: np.ndarray,
        transforms: np.ndarray, support: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """两条路径输出相同的六点位置、非头显四元数和原始头部旋转矩阵。"""
        if DEVICE_IDS == ("hmd", "left_controller", "right_controller", "hip", "left_foot", "right_foot"):
            batch = ardy_native.project_devices(
                global_rots, posed_joints, transforms, support,
                indices=tuple(_DEVICE_JOINT_INDEX[d] for d in DEVICE_IDS) + (_IDX_LEFT_ARM, _IDX_RIGHT_ARM),
                offsets=(_LEFT_PALM_OFFSET, _RIGHT_PALM_OFFSET, *(self._fbt_mount_offsets[d] for d in DEVICE_IDS[3:])),
                grip=(INDEX_TPOSE_LEFT_QUAT, INDEX_TPOSE_RIGHT_QUAT),
                params=(self._scale, self.hand_reach_scale, self._hand_drop_y, self._head_lift_y),
            )
            if batch is not None:
                return batch

        rows = np.empty((len(transforms), len(DEVICE_IDS), 7), dtype=np.float64)
        heads = np.empty((len(transforms), 3, 3), dtype=np.float64)
        for t, transform in enumerate(transforms):
            r_align = _r_align_matrix(float(transform[0]))
            origin = transform[1:]
            anchors = self._extract_device_anchors_single(posed_joints[t], global_rots[t])
            for foot, offsets in support.items():
                anchors[foot] = anchors[foot] + offsets[t]
            for i, dev in enumerate(DEVICE_IDS):
                r_delta = r_align @ global_rots[t, _DEVICE_JOINT_INDEX[dev]] @ _R_180_Y
                pos = (r_align @ (anchors[dev] - origin)) * self._scale
                if dev == "hmd":
                    pos[1] += self._head_lift_y
                    heads[t] = r_delta
                    quat = IDENTITY_QUAT
                else:
                    if dev in CONTROLLER_IDS:
                        pos[1] -= self._hand_drop_y
                    elif dev in self._fbt_mount_offsets:
                        pos += r_delta @ self._fbt_mount_offsets[dev]
                    quat = rotmat_to_quat_xyzw(r_delta)
                    if dev == "left_controller":
                        quat = quat_multiply(quat, INDEX_TPOSE_LEFT_QUAT)
                    elif dev == "right_controller":
                        quat = quat_multiply(quat, INDEX_TPOSE_RIGHT_QUAT)
                rows[t, i, :3] = pos
                rows[t, i, 3:] = quat
        return rows, heads

    def aligned_anchor(
        self, heading: float, origin: tuple[float, float], yaw: float, shift: tuple[float, float],
    ) -> tuple[float, tuple[float, float]]:
        """将落脚时整副骨架的局部变换折回模型参考系。逐脚修正留在原段。"""
        angle = heading - yaw
        c, s = math.cos(angle), math.sin(angle)
        x, z = shift
        # 局部位置为 -R(-angle) (p - origin) * scale，反算平移要用骨架比例。
        return angle, (origin[0] + (c*x + s*z) / self._scale,
                       origin[1] + (c*z - s*x) / self._scale)

    def _clamp_position(self, pos: np.ndarray) -> Vec3:
        # 水平面采用旋转不变的圆形包络（sqrt(x^2 + z^2) <= max_abs），
        # 保证 scheduler._apply_play_space_yaw 叠任意朝向角后 X/Z 永远不会因对角线放大越过 safety.max_position_abs_m。
        max_abs = float(self.safety.max_position_abs_m) - 2e-3
        max_y = float(self.safety.max_y_m) - 2e-3
        x = float(pos[0])
        z = float(pos[2])
        r = math.hypot(x, z)
        if r > max_abs and r > 1e-9:
            scale = max_abs / r
            x *= scale
            z *= scale
        y = max(0.0, min(max_y, float(pos[1])))
        return (x, y, z)

    def _stabilize_hmd(
        self,
        hmd_pos: np.ndarray,
        hmd_rot_mat: np.ndarray,
        mode: str,
        *,
        body_rel_yaw_deg: float = 0.0,
        preserve_relative_yaw: bool = False,
        hip_horiz_xz: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, Quat]:
        if not self.hmd_stabilize or mode == "off":
            return hmd_pos, rotmat_to_quat_xyzw(hmd_rot_mat)
        env = HMD_STABILIZE_MODES.get(mode, HMD_STABILIZE_MODES["idle"])
        if mode == "expressive":
            # 表演模式下直接透传真实四元数旋转（不做 YXZ 欧拉拆解），彻底杜绝深鞠躬/低头接近 ±90°
            # 时触发万向节锁导致 yaw/roll 暴跳 ±150°、起身瞬间产生 600°/s 头部甩抖。
            q_clamped = rotmat_to_quat_xyzw(hmd_rot_mat)
        else:
            yaw_deg, pitch_deg, roll_deg = rotmat_to_yxz_euler_deg(hmd_rot_mat)
            if abs(pitch_deg) > 65.0:
                # 接近俯仰 ±90° 万向节奇点时改用无奇点的四元数角距软限幅，避免欧拉角翻跳。
                q_raw = rotmat_to_quat_xyzw(hmd_rot_mat)
                max_ang = max(env.max_yaw_deg, env.max_pitch_deg)
                ang = _quat_angle_deg(IDENTITY_QUAT, q_raw)
                if ang > 1e-4:
                    q_clamped = quat_slerp(IDENTITY_QUAT, q_raw, _soft_clamp(ang, max_ang) / ang)
                else:
                    q_clamped = q_raw
            else:
                if preserve_relative_yaw:
                    # Allow full body spin/groove while clamping neck yaw relative to hips (no owl neck).
                    rel_neck_yaw = ((yaw_deg - body_rel_yaw_deg + 180.0) % 360.0) - 180.0
                    yaw_c = body_rel_yaw_deg + _soft_clamp(rel_neck_yaw, env.max_yaw_deg)
                else:
                    yaw_c = _soft_clamp(yaw_deg, env.max_yaw_deg)
                pitch_c = _soft_clamp(pitch_deg, env.max_pitch_deg)
                roll_c = _soft_clamp(roll_deg, env.max_roll_deg)
                q_clamped = euler_rotation(pitch_deg=pitch_c, yaw_deg=yaw_c, roll_deg=roll_c)

        ref = self._hmd_ref
        hx = float(hmd_pos[0])
        hz = float(hmd_pos[2])
        hip_r = math.hypot(hip_horiz_xz[0], hip_horiz_xz[1]) if hip_horiz_xz is not None else 0.0
        gliding_offset = hip_r > 0.02
        if (preserve_relative_yaw or mode == "turning" or gliding_offset) and hip_horiz_xz is not None:
            # 让 HMD 在房间活动或深鞠躬期间自然跟随在骨盆上方：
            # 表演模式头-胯水平包络放宽至 0.72 m（匹配 1.50 m 骨架 ~0.61 m 脊柱全长，深鞠躬不压胸），
            # 且直接调用 C1 连续 _soft_clamp，彻底消灭超阈值瞬间头部倒退瞬移。
            rel_x = hx - hip_horiz_xz[0]
            rel_z = hz - hip_horiz_xz[1]
            rel_r = math.hypot(rel_x, rel_z)
            if mode == "expressive":
                max_head_over_hip = 0.72
            elif preserve_relative_yaw or mode == "turning":
                max_head_over_hip = 0.36
            else:
                max_head_over_hip = max(0.22, env.max_horiz_m)
            if rel_r > 1e-9:
                s = _soft_clamp(rel_r, max_head_over_hip) / rel_r
                hx = hip_horiz_xz[0] + rel_x * s
                hz = hip_horiz_xz[1] + rel_z * s
        dx = hx - float(ref[0])
        dz = hz - float(ref[2])
        horiz = math.hypot(dx, dz)
        # 骨盆处于跨模式缓归途中时，全局水平包络随骨盆当前半径同步收缩；直接用 C1 连续 _soft_clamp 无阶跃。
        effective_max_horiz = max(env.max_horiz_m, hip_r + env.max_horiz_m) if gliding_offset else env.max_horiz_m
        if horiz > 1e-9:
            ratio = _soft_clamp(horiz, effective_max_horiz) / horiz
            dx *= ratio
            dz *= ratio
        dy = (float(hmd_pos[1]) - float(ref[1])) * env.vertical_gain
        pos_clamped = np.asarray((ref[0] + dx, ref[1] + dy, ref[2] + dz), dtype=np.float64)
        return pos_clamped, q_clamped

    def retarget_arrays(
        self,
        local_rot_mats: np.ndarray,
        root_positions: np.ndarray,
        root_heading: np.ndarray | None = None,
        *,
        stabilize_mode: str = "idle",
        open_hands: bool = False,
        hand_pose: str | None = None,
        preserve_relative_yaw: bool = False,
        is_braking: bool = False,
        goal_plant: bool = False,
        navigation_settle: bool = False,
        preserve_gait: bool = True,
        expressive_travel: bool = False,
        anchor_heading_rad: float | None = None,
        anchor_origin_xz: tuple[float, float] | None = None,
        out_anchors: list[tuple[float, tuple[float, float]]] | None = None,
        out_yaw_handoff: list[float] | None = None,
        foot_contacts: Any = None,
        fps: float = 20.0,
    ) -> list[FrameState]:
        """Convert ARDY Core27 numpy arrays into a list of Root-Locked FrameStates."""
        global_rots, posed_joints = fk_core27(local_rot_mats, root_positions)
        t_len = posed_joints.shape[0]
        support = _stance_offsets(posed_joints, foot_contacts, self._scale, fps)
        headings: np.ndarray | None = None
        if root_heading is not None:
            headings = np.asarray(root_heading, dtype=np.float64).reshape(-1)
            if headings.shape[0] != t_len:
                raise ValueError(f"root_heading length {headings.shape[0]} != frames {t_len}")
        resolved_pose = (hand_pose or ("open" if open_hands else "relaxed")).strip().lower()
        bends_template = _HAND_POSE_BENDS.get(resolved_pose, _RELAXED_FINGER_BENDS)
        if headings is None:
            headings = np.asarray([_infer_heading_from_hips(rot) for rot in global_rots[:, _IDX_HIPS]])
        course = None
        locked_xz = root_positions[:, (0, 2)]
        if (preserve_gait and stabilize_mode == "walking" and not is_braking
                and not preserve_relative_yaw and not expressive_travel and not navigation_settle):
            walk = _straight_walk_path(root_positions, headings, self._scale)
            if walk is not None:
                course, locked_xz = walk
        frame0_theta = course if course is not None else float(headings[0])
        frame0_xz = np.asarray((float(root_positions[0, 0]), 0.0, float(root_positions[0, 2])), dtype=np.float64)

        # 1) 相对偏航无缝衔接（方案 2：原子过户给 BodyScheduler._yaw_rad，彻底消灭地板转盘回正）：
        # - preserve_relative_yaw=True（表演/躺卧/起身）：严格固定地板参考角 start_theta，绝不触发 yaw_recenter，
        #   杜绝仰面躺平触碰 root_heading 奇点时整个人在地上像黑胶唱片一样空转，也不限制自由转体；
        # - idle_roomscale（站立待机）：<= ±14° 保留自然微侧身；若超出 ±14° 且调用方支持原子过户（out_yaw_handoff）
        #   且骨盆直立（非平躺奇点），直接将偏航增量过户给 scheduler._yaw_rad，0° 拧回、0° 跳变；
        # - walking / turning / braking（Root-Lock，防止与 scheduler._yaw_rad 双倍转身）：
        #   站立态同样通过原子过户直接对齐 frame0_theta（0° 跳变、0° 拧回）；仅在未传 out_yaw_handoff（离线单测）
        #   或躺卧奇点起步时回退到平滑 yaw_glide_return。
        idle_roomscale = (not preserve_relative_yaw) and (stabilize_mode == "idle") and (not is_braking)
        turning_roomscale = (not preserve_relative_yaw) and (stabilize_mode == "turning")
        free_yaw_mode = preserve_relative_yaw or idle_roomscale
        pelvis_up_y = float(global_rots[0, _IDX_HIPS][1, 1])
        pelvis_upright = pelvis_up_y >= 0.65

        handoff_yaw_rad = 0.0
        yaw_recenter = 0.0
        entry_yaw_err = 0.0
        yaw_glide_return = 0.0

        if preserve_relative_yaw:
            start_theta = float(anchor_heading_rad) if anchor_heading_rad is not None else frame0_theta
        elif idle_roomscale:
            start_theta = float(anchor_heading_rad) if anchor_heading_rad is not None else frame0_theta
            yaw_err = ((frame0_theta - start_theta + math.pi) % (2.0 * math.pi)) - math.pi
            if abs(yaw_err) > math.radians(14.0):
                if out_yaw_handoff is not None and pelvis_upright:
                    handoff_yaw_rad = yaw_err
                    start_theta = start_theta + handoff_yaw_rad
                else:
                    max_yr = math.radians(_GLIDE_RETURN_MAX_YAW_DEG)
                    yaw_recenter = max(-max_yr, min(max_yr, yaw_err))
        else:
            start_theta = frame0_theta
            if anchor_heading_rad is not None:
                raw_yaw_err = ((frame0_theta - float(anchor_heading_rad) + math.pi) % (2.0 * math.pi)) - math.pi
                # 直走每段的行进方向可能只差零点几度，续接时也要对冲这部分角度。
                if abs(raw_yaw_err) > (1e-9 if course is not None else math.radians(1.0)):
                    if out_yaw_handoff is not None and pelvis_upright:
                        handoff_yaw_rad = raw_yaw_err
                    else:
                        entry_yaw_err = raw_yaw_err
                        max_yr = math.radians(_GLIDE_RETURN_MAX_YAW_DEG)
                        yaw_glide_return = max(-max_yr, min(max_yr, entry_yaw_err))

        if out_yaw_handoff is not None:
            out_yaw_handoff.clear()
            out_yaw_handoff.append(handoff_yaw_rad)

        # 2) Playspace 水平原点无缝衔接：
        # - allow_roomscale_xz=True：允许自然房间内重心移动（表演 0.75 m / 待机 0.18 m / 转身 0.16 m）；
        #   表演期放宽至 0.65 m 贴近硬边界才温和回中，避免平躺（~0.50 m 骨盆后移）在地板上滑冰。
        # - 行走 / 刹停由 root_xz_origin 提供摇杆位移。直走只送出沿路径的分量，横摆留给骨架。
        allow_roomscale_xz = preserve_relative_yaw or turning_roomscale or idle_roomscale
        travel_weight = 1.0
        if preserve_relative_yaw:
            # 在源骨架的 18～30 cm 区间平滑增加外移比例。整段共用一个权重，
            # 防止身体摆动经过阈值时反复切换包络。未授权的表演仍用原房间范围。
            roomscale_radius_m = _EXPRESSIVE_ROOMSCALE_RADIUS_M
            if expressive_travel:
                span = float(np.max(np.linalg.norm(
                    root_positions[:, (0, 2)] - root_positions[0, (0, 2)], axis=1
                )))
                roomscale_radius_m = 0.18
                travel_weight = smoothstep((span - roomscale_radius_m) / (0.30 - roomscale_radius_m))
            recenter_thresh_m = math.inf if expressive_travel else 0.65
            recenter_step_m = 0.25
        elif idle_roomscale:
            roomscale_radius_m = _IDLE_ROOMSCALE_RADIUS_M
            recenter_thresh_m = 0.14
            recenter_step_m = _GLIDE_RETURN_MAX_OFFSET_M
        else:
            roomscale_radius_m = _TURNING_ROOMSCALE_RADIUS_M
            recenter_thresh_m = 0.10
            recenter_step_m = 0.10

        # 合法的跨模式原点偏移不会超过安全余量（1.80 m，远高于最大房间活动半径 1.00 m）；
        # 避免在 1.15 m 临界边缘被一帧清零瞬移回弹，仅拦截真正数米级的序列号错位伪跳变。
        _max_sane_origin_err = max(_EXPRESSIVE_ROOMSCALE_RADIUS_M, _NAVIGATION_SETTLE_MAX_RADIUS_M, 1.80)
        if anchor_origin_xz is not None and allow_roomscale_xz:
            cand_origin = np.asarray((float(anchor_origin_xz[0]), 0.0, float(anchor_origin_xz[1])), dtype=np.float64)
            if math.hypot(float(frame0_xz[0] - cand_origin[0]), float(frame0_xz[2] - cand_origin[2])) <= _max_sane_origin_err:
                start_origin_xz = cand_origin
            else:
                start_origin_xz = frame0_xz.copy()
        else:
            start_origin_xz = frame0_xz.copy()
        origin_err = frame0_xz - start_origin_xz
        origin_err_dist = math.hypot(float(origin_err[0]), float(origin_err[2]))
        if navigation_settle and idle_roomscale:
            # 待机停稳态保留已占用的局部空间，杜绝原地微晃拖滑双脚。
            recenter_thresh_m = math.inf
            roomscale_radius_m = max(origin_err_dist, _NAVIGATION_SETTLE_MAX_RADIUS_M)
        elif navigation_settle and turning_roomscale:
            # 原地转身受 BodyScheduler 0.22 m 枢轴补偿上限约束：仅保留入段偏心+自然换脚摆动（+8 cm），
            # 严禁跨多段连续转身把偏心一路外漂到 1.00 m 导致 SteamVR Playspace 公转把人甩进墙/家具。
            recenter_thresh_m = math.inf
            roomscale_radius_m = min(
                _NAVIGATION_SETTLE_MAX_RADIUS_M,
                max(_TURNING_ROOMSCALE_RADIUS_M, origin_err_dist + 0.08),
            )
        if expressive_travel:
            roomscale_radius_m = max(roomscale_radius_m, origin_err_dist)
        if allow_roomscale_xz and origin_err_dist > recenter_thresh_m:
            # Allow genuine room-scale footwork (0.75 m expressive / 0.16 m turning) before gently gliding back.
            glide_frac = min(1.0, recenter_step_m / origin_err_dist)
            origin_recenter = origin_err * glide_frac
        else:
            origin_recenter = np.zeros(3, dtype=np.float64)

        entry_origin_offset = np.zeros(3, dtype=np.float64)
        raw_off_dist = 0.0
        if not allow_roomscale_xz and anchor_origin_xz is not None:
            anc_o_vec = np.asarray((float(anchor_origin_xz[0]), 0.0, float(anchor_origin_xz[1])), dtype=np.float64)
            raw_off = frame0_xz - anc_o_vec
            raw_off_dist = math.hypot(float(raw_off[0]), float(raw_off[2]))
            min_offset = 0.0 if course is not None else 0.005
            if min_offset < raw_off_dist <= _max_sane_origin_err:
                entry_origin_offset = raw_off

        # 导航收脚（含目标追随自带停步段）要等双脚落稳再冻结地板，普通走位沿用原骨盆速度判据。
        brake_plant_idx: int | None = None
        if (is_braking or goal_plant) and not allow_roomscale_xz and navigation_settle:
            brake_plant_idx = _navigation_plant_frame(posed_joints, root_positions, foot_contacts, self._scale, fps)
            # 若骨盆速度已永久落到低速慢收脚阈值（0.30 m/s）以下、剩余行程 <= 0.35 m 且冻地后
            # 不超 1.00 m 安全封顶，则提前冻结地板，避免 vel_drive 松杆归零后本地 Root-Lock 倒拖支撑脚。
            if t_len >= 2:
                hip_speeds = np.linalg.norm(np.diff(root_positions[:, (0, 2)], axis=0), axis=1) * self._scale * max(1.0, float(fps))
                fast_steps = np.flatnonzero(hip_speeds > _BRAKE_SUB_CUTOFF_SPEED_MPS)
                sub_idx = int(fast_steps[-1]) + 1 if fast_steps.size else 0
                if sub_idx < t_len:
                    tail_span_m = float(
                        np.max(np.linalg.norm(root_positions[sub_idx:, (0, 2)] - root_positions[sub_idx, (0, 2)], axis=1))
                    ) * self._scale
                    plant_origin_sub = locked_xz[sub_idx] - entry_origin_offset[[0, 2]]
                    max_radius_sub = float(
                        np.max(np.linalg.norm(root_positions[sub_idx:, (0, 2)] - plant_origin_sub, axis=1))
                    )
                    if tail_span_m <= _BRAKE_SUB_CUTOFF_TAIL_SPAN_M and max_radius_sub <= _NAVIGATION_SETTLE_MAX_RADIUS_M:
                        brake_plant_idx = sub_idx if brake_plant_idx is None else min(brake_plant_idx, sub_idx)
        elif is_braking and (not allow_roomscale_xz) and t_len >= 6:
            low_streak = 0
            # ARDY 固定 20 Hz（dt = 0.05 s），0.22 m/s 等价于 0.011 m/帧（按身高缩放前）
            plant_step_m = 0.22 * 0.05 / max(0.5, self._scale)
            for ti in range(4, t_len):
                step_d = math.hypot(
                    float(root_positions[ti, 0] - root_positions[ti - 1, 0]),
                    float(root_positions[ti, 2] - root_positions[ti - 1, 2]),
                )
                if step_d <= plant_step_m:
                    low_streak += 1
                    if low_streak >= 2:
                        brake_plant_idx = ti - 1
                        break
                else:
                    low_streak = 0

        origin_glide_return = np.zeros(3, dtype=np.float64)
        glide_progress: np.ndarray | None = None
        if not allow_roomscale_xz and raw_off_dist > 0.0 and float(np.linalg.norm(entry_origin_offset)) > 0.0:
            # 纯导航刹停（is_braking）本身已在收脚，绝不回中以免产生额外滑步；
            # 而 goal_plant 停步前仍有真实行走行程（0 .. brake_plant_idx），在行走阶段按步进进度把偏心
            # 平滑消化回 playspace 原点，落稳后（t >= brake_plant_idx）严格冻结 0 cm 滑移，杜绝多跳偏心越滚越大！
            if not (is_braking and navigation_settle):
                walk_end_idx = (
                    brake_plant_idx
                    if (goal_plant and brake_plant_idx is not None and brake_plant_idx > 0)
                    else (t_len - 1)
                )
                walk_delta = locked_xz[walk_end_idx] - locked_xz[0]
                walk_dist = float(math.hypot(float(walk_delta[0]), float(walk_delta[1])))
                walk_angle = (
                    math.atan2(float(walk_delta[0]), float(walk_delta[1]))
                    if walk_dist > 1e-6
                    else frame0_theta
                )
                if goal_plant and navigation_settle:
                    if walk_dist >= 0.25:
                        fwd_u = np.asarray((math.sin(walk_angle), 0.0, math.cos(walk_angle)), dtype=np.float64)
                        right_u = np.asarray((-math.cos(walk_angle), 0.0, math.sin(walk_angle)), dtype=np.float64)
                        d_fwd = float(np.dot(entry_origin_offset, fwd_u))
                        d_right = float(np.dot(entry_origin_offset, right_u))
                        max_fwd_g = min(_GLIDE_RETURN_MAX_OFFSET_M, 0.22 * walk_dist)
                        g_fwd = max(-max_fwd_g, min(max_fwd_g, d_fwd))
                        max_right_g = (
                            min(_GLIDE_RETURN_MAX_OFFSET_M, 0.22 * walk_dist)
                            if abs(d_right) > 0.25
                            else min(0.06, 0.15 * walk_dist)
                        )
                        g_right = max(-max_right_g, min(max_right_g, d_right))
                        origin_glide_return = fwd_u * g_fwd + right_u * g_right
                        seg_lens = np.zeros(t_len, dtype=np.float64)
                        if walk_end_idx > 0:
                            diffs_w = np.linalg.norm(np.diff(locked_xz[: walk_end_idx + 1], axis=0), axis=1)
                            seg_lens[1 : walk_end_idx + 1] = np.cumsum(diffs_w)
                            total_arc = float(seg_lens[walk_end_idx])
                            if total_arc > 1e-6:
                                seg_lens[walk_end_idx:] = total_arc
                                glide_progress = np.clip(seg_lens / total_arc, 0.0, 1.0)
                else:
                    forward_walk_glide = (
                        stabilize_mode == "walking"
                        and not is_braking
                        and walk_dist >= 0.30
                        and math.cos(frame0_theta - walk_angle) >= math.cos(math.radians(25.0))
                    )
                    if forward_walk_glide:
                        # 直走回中按真实步进进度调制，避免起步 0 速段反拉与 vel_drive 限幅截断，
                        # 且限制直走无横向摇杆时的侧向回中速率（<= 4 cm/段，防大偏心横向冰滑）。
                        h_walk = course if course is not None else walk_angle
                        fwd_u = np.asarray((math.sin(h_walk), 0.0, math.cos(h_walk)), dtype=np.float64)
                        right_u = np.asarray((-math.cos(h_walk), 0.0, math.sin(h_walk)), dtype=np.float64)
                        d_fwd = float(np.dot(entry_origin_offset, fwd_u))
                        d_right = float(np.dot(entry_origin_offset, right_u))
                        max_fwd_g = min(_GLIDE_RETURN_MAX_OFFSET_M, 0.14 * walk_dist)
                        g_fwd = max(-max_fwd_g, min(max_fwd_g, d_fwd))
                        max_right_g = 0.04 if abs(d_right) <= 0.45 else min(0.15, abs(d_right) - 0.41)
                        g_right = max(-max_right_g, min(max_right_g, d_right))
                        origin_glide_return = fwd_u * g_fwd + right_u * g_right
                        proj = (locked_xz - locked_xz[0]) @ np.asarray(
                            (math.sin(h_walk), math.cos(h_walk)), dtype=np.float64
                        )
                        mono_proj = np.maximum.accumulate(np.maximum(0.0, proj))
                        end_proj = float(mono_proj[-1])
                        if end_proj > 1e-6:
                            glide_progress = np.clip(mono_proj / end_proj, 0.0, 1.0)
                    else:
                        return_frac = min(1.0, _GLIDE_RETURN_MAX_OFFSET_M / raw_off_dist)
                        origin_glide_return = entry_origin_offset * return_frac
        brake_plant_origin: np.ndarray | None = None
        brake_plant_theta: float | None = None
        brake_plant_radius: float = _IDLE_ROOMSCALE_RADIUS_M

        if out_anchors is not None:
            out_anchors.clear()

        braking_fixed_yaw = bool(is_braking and not preserve_relative_yaw and not allow_roomscale_xz)
        # 弯道行走（course is None 且未冻结偏航）对 align_theta 做零相位平滑（严格钉住首末两帧），
        # 将 ARDY 步态骨盆左右摆动（±8–10°）与短促 0.2 s 偏航突刺留在骨盆自身而非灌给 1P 镜头和
        # BodyScheduler._yaw_rad，同时保持 R(+align_theta)@R(-align_theta)=I（0° 脚滑）与跨段伸缩守恒。
        smooth_walk_headings: np.ndarray | None = None
        if (
            not free_yaw_mode
            and not braking_fixed_yaw
            and course is None
            and stabilize_mode == "walking"
            and t_len >= 12
        ):
            unwrapped_h = np.unwrap(headings)
            lin_h = np.linspace(float(unwrapped_h[0]), float(unwrapped_h[-1]), t_len, dtype=np.float64)
            dev_h = unwrapped_h - lin_h
            kernel = np.asarray((1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0), dtype=np.float64)
            kernel /= float(np.sum(kernel))
            pad = len(kernel) // 2
            dev_smooth = np.convolve(np.pad(dev_h, (pad, pad), mode="constant"), kernel, mode="valid")
            idx_arr = np.arange(t_len, dtype=np.float64)
            end_taper = np.minimum(1.0, np.minimum(idx_arr, (t_len - 1.0) - idx_arr) / 2.0)
            smooth_walk_headings = lin_h + dev_smooth * end_taper
        # 先完成整段的航向、落脚和原点决策，数值映射只需跨一次原生边界。
        transforms = np.empty((t_len, 4), dtype=np.float64)
        root_offsets: list[tuple[float, float]] = []
        relative_yaws: list[float] = []
        denom = float(max(1, t_len - 1))
        for t in range(t_len):
            u = smoothstep(t / denom)
            u_glide = float(glide_progress[t]) if glide_progress is not None else u
            frame_theta = float(headings[t])
            if free_yaw_mode:
                base_theta = start_theta + yaw_recenter * u
                if idle_roomscale:
                    intra_yaw = ((frame_theta - frame0_theta + math.pi) % (2.0 * math.pi)) - math.pi
                    excess_yaw = intra_yaw - _soft_clamp(intra_yaw, math.radians(_IDLE_MAX_REL_YAW_DEG))
                    align_theta = base_theta + excess_yaw
                else:
                    align_theta = base_theta
            elif navigation_settle and brake_plant_idx is not None and t >= brake_plant_idx:
                # 导航刹车双脚落稳冻地后同步冻结地板参考偏航，防止刹车尾段自然微转髋时
                # 绕偏移原点旋转 playspace 把已落稳的双脚扫出弧线滑步。
                if brake_plant_theta is None:
                    rem_yaw_t = entry_yaw_err - yaw_glide_return * u
                    if braking_fixed_yaw:
                        intra_yaw = ((frame_theta - frame0_theta + math.pi) % (2.0 * math.pi)) - math.pi
                        excess_yaw = intra_yaw - _soft_clamp(intra_yaw, math.radians(_IDLE_MAX_REL_YAW_DEG))
                        brake_plant_theta = (start_theta - rem_yaw_t) + excess_yaw
                    else:
                        base_walk_theta = (
                            course
                            if course is not None
                            else (float(smooth_walk_headings[t]) if smooth_walk_headings is not None else frame_theta)
                        )
                        brake_plant_theta = base_walk_theta - rem_yaw_t
                align_theta = brake_plant_theta
            elif braking_fixed_yaw:
                # 刹停期间 BodyScheduler._yaw_rad 已静止；锁定固定参考航向 start_theta（仅对 >18° 异常大拧转
                # 做 C1 软封顶），彻底消灭偏心杠杆臂（r × Δθ）横扫支撑脚，并让根速度与胶囊朝向 100% 同轴。
                rem_yaw_t = entry_yaw_err - yaw_glide_return * u
                intra_yaw = ((frame_theta - frame0_theta + math.pi) % (2.0 * math.pi)) - math.pi
                excess_yaw = intra_yaw - _soft_clamp(intra_yaw, math.radians(_IDLE_MAX_REL_YAW_DEG))
                align_theta = (start_theta - rem_yaw_t) + excess_yaw
            else:
                rem_yaw_t = entry_yaw_err - yaw_glide_return * u
                base_walk_theta = (
                    course
                    if course is not None
                    else (float(smooth_walk_headings[t]) if smooth_walk_headings is not None else frame_theta)
                )
                align_theta = base_walk_theta - rem_yaw_t
            body_rel_yaw_deg = math.degrees((frame_theta - align_theta + math.pi) % (2.0 * math.pi) - math.pi)

            if allow_roomscale_xz:
                base_origin_t = start_origin_xz + origin_recenter * u
                if turning_roomscale or idle_roomscale:
                    # 入段已有的偏移留在局部坐标系里。反向旋转只作用于本段真实换重心和骨架。
                    # 在限幅前移动原点，后续段从任何一帧分支都能直接继承同一坐标系。
                    theta = align_theta - start_theta
                    c, s = math.cos(theta), math.sin(theta)
                    dx, dz = frame0_xz[0] - base_origin_t[0], frame0_xz[2] - base_origin_t[2]
                    base_origin_t[0] = frame0_xz[0] - (c * dx + s * dz)
                    base_origin_t[2] = frame0_xz[2] - (c * dz - s * dx)
                    if turning_roomscale and navigation_settle:
                        # 另限每段新增的平移（<= 12 cm，足够自然换脚摆动，防止连续转身累积甩出 0.22 m 枢轴包络）。
                        sx, sz = root_positions[t, 0] - frame0_xz[0], root_positions[t, 2] - frame0_xz[2]
                        shift = math.hypot(sx, sz)
                        if shift > 0.12:
                            base_origin_t[0] += sx * (1. - 0.12 / shift)
                            base_origin_t[2] += sz * (1. - 0.12 / shift)
                dx_w = float(root_positions[t, 0] - base_origin_t[0])
                dz_w = float(root_positions[t, 2] - base_origin_t[2])
                dist_w = math.hypot(dx_w, dz_w)
                # 从大半径模式（如 expressive 0.75 m）切入小半径模式（idle 0.18 m）时，
                # 包络半径随回中进度 u 平滑收敛，确保第 0 帧 0 mm 断崖。
                eff_radius = max(
                    roomscale_radius_m, origin_err_dist * (1.0 - u) + roomscale_radius_m * u,
                )
                if dist_w > eff_radius and dist_w > 1e-9:
                    # 只分配越界部分，剩余位移留在身体坐标中。继承偏移不得产生额外速度。
                    over = dist_w - eff_radius
                    if travel_weight < 1.0:
                        over = max(over * travel_weight, dist_w - max(_EXPRESSIVE_ROOMSCALE_RADIUS_M, origin_err_dist))
                    excess = over / dist_w
                    root_xz_origin = np.asarray(
                        (base_origin_t[0] + dx_w * excess, 0.0, base_origin_t[2] + dz_w * excess),
                        dtype=np.float64,
                    )
                else:
                    root_xz_origin = base_origin_t
            else:
                rem_off_t = entry_origin_offset - origin_glide_return * u_glide
                raw_locked_origin = np.asarray(
                    (
                        float(locked_xz[t, 0]) - float(rem_off_t[0]),
                        0.0,
                        float(locked_xz[t, 1]) - float(rem_off_t[2]),
                    ),
                    dtype=np.float64,
                )
                if brake_plant_idx is not None and t >= brake_plant_idx:
                    if brake_plant_origin is None:
                        brake_plant_origin = raw_locked_origin.copy()
                        plant_err = math.hypot(
                            float(root_positions[t, 0] - brake_plant_origin[0]),
                            float(root_positions[t, 2] - brake_plant_origin[2]),
                        )
                        if navigation_settle:
                            brake_plant_radius = max(plant_err, _NAVIGATION_SETTLE_MAX_RADIUS_M)
                        else:
                            brake_plant_radius = max(_IDLE_ROOMSCALE_RADIUS_M, plant_err)
                    dx_p = float(root_positions[t, 0] - brake_plant_origin[0])
                    dz_p = float(root_positions[t, 2] - brake_plant_origin[2])
                    dist_p = math.hypot(dx_p, dz_p)
                    if dist_p > brake_plant_radius and dist_p > 1e-9:
                        excess_p = (dist_p - brake_plant_radius) / dist_p
                        root_xz_origin = np.asarray(
                            (
                                float(brake_plant_origin[0]) + dx_p * excess_p,
                                0.0,
                                float(brake_plant_origin[2]) + dz_p * excess_p,
                            ),
                            dtype=np.float64,
                        )
                    else:
                        root_xz_origin = brake_plant_origin
                else:
                    root_xz_origin = raw_locked_origin

            if out_anchors is not None:
                out_anchors.append((align_theta, (float(root_xz_origin[0]), float(root_xz_origin[2]))))
            r_align = _r_align_matrix(align_theta)
            root_play_pos = (r_align @ np.asarray((
                float(root_positions[t, 0] - root_xz_origin[0]), 0.0,
                float(root_positions[t, 2] - root_xz_origin[2]),
            ), dtype=np.float64)) * self._scale

            transforms[t, 0] = align_theta
            transforms[t, 1:] = root_xz_origin
            root_offsets.append((float(root_play_pos[0]), float(root_play_pos[2])))
            relative_yaws.append(body_rel_yaw_deg)

        rows, heads = self._project_devices(global_rots, posed_joints, transforms, support)
        frames: list[FrameState] = []
        for t, body_rel_yaw_deg in enumerate(relative_yaws):
            devices: dict[str, DeviceState] = {}
            for i, dev in enumerate(DEVICE_IDS):
                pos = rows[t, i, :3]
                if dev == "hmd":
                    # Core27 的髋关节即根节点。头显限幅依赖关节位置，不能叠加腰部追踪器安装偏移。
                    pos, quat = self._stabilize_hmd(
                        pos, heads[t], stabilize_mode,
                        body_rel_yaw_deg=body_rel_yaw_deg,
                        preserve_relative_yaw=preserve_relative_yaw or abs(body_rel_yaw_deg) > 1.0,
                        hip_horiz_xz=root_offsets[t],
                    )
                else:
                    quat = tuple(rows[t, i, 3:].tolist())
                devices[dev] = DeviceState(
                    position=self._clamp_position(pos),
                    rotation=quat,
                    valid=True,
                    connected=True,
                )

            frames.append(
                FrameState(
                    devices=devices,
                    controllers={
                        name: ControllerState(finger_bends=dict(bends_template))
                        for name in CONTROLLER_IDS
                    },
                    root_offset_xz=root_offsets[t],
                )
            )
        return frames

    def retarget_pose_dict(
        self,
        pose: Mapping[str, Any],
        *,
        stabilize_mode: str = "idle",
        open_hands: bool = False,
        hand_pose: str | None = None,
        preserve_relative_yaw: bool = False,
        is_braking: bool = False,
        goal_plant: bool = False,
        navigation_settle: bool = False,
        preserve_gait: bool = True,
        expressive_travel: bool = False,
        anchor_heading_rad: float | None = None,
        anchor_origin_xz: tuple[float, float] | None = None,
        out_anchors: list[tuple[float, tuple[float, float]]] | None = None,
        out_yaw_handoff: list[float] | None = None,
        fps: float = 20.0,
    ) -> list[FrameState]:
        """Convert a ``/pcvr/step`` JSON ``pose`` dictionary into FrameStates."""
        local_rots = np.asarray(pose["local_rot_mats"], dtype=np.float64)
        root_pos = np.asarray(pose["root_positions"], dtype=np.float64)
        raw_heading = pose.get("root_heading")
        headings = np.asarray(raw_heading, dtype=np.float64) if raw_heading is not None else None
        return self.retarget_arrays(
            local_rots,
            root_pos,
            headings,
            stabilize_mode=stabilize_mode,
            open_hands=open_hands,
            hand_pose=hand_pose,
            preserve_relative_yaw=preserve_relative_yaw,
            is_braking=is_braking,
            goal_plant=goal_plant,
            navigation_settle=navigation_settle,
            preserve_gait=preserve_gait,
            expressive_travel=expressive_travel,
            foot_contacts=pose.get("foot_contacts"),
            fps=fps,
            anchor_heading_rad=anchor_heading_rad,
            anchor_origin_xz=anchor_origin_xz,
            out_anchors=out_anchors,
            out_yaw_handoff=out_yaw_handoff,
        )
