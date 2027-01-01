"""统一导航清轴后的原地落脚。只在收步和站姿交接时使用，不干预正常步态。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

from .model import DeviceState, FrameState, Quat, Vec3
from .motion import quat_multiply, quat_slerp, smoothstep, vec_lerp
from .ardy_retarget import ArdyRetargeter, rotate_frame_yaw


_FEET = ("left_foot", "right_foot")
_STEP_S = 0.24


def _rotate(q: Quat, v: Vec3) -> Vec3:
    """四元数旋转安装偏移，避免在逐帧路径上创建矩阵。"""
    x, y, z, w = q
    a, b, c = v
    tx, ty, tz = 2 * (y*c - z*b), 2 * (z*a - x*c), 2 * (x*b - y*a)
    return (a + w*tx + y*tz - z*ty, b + w*ty + z*tx - x*tz, c + w*tz + x*ty - y*tx)


def _point(device: DeviceState, local: Vec3) -> Vec3:
    dx, dy, dz = _rotate(device.rotation, local)
    x, y, z = device.position
    return x+dx, y+dy, z+dz


def quat_yaw_rad(q: Quat) -> float:
    """提取与 rotate_frame_yaw 同符号的绕 +Y 偏航角。"""
    x, y, z, w = q
    return math.atan2(2 * (x*z + y*w), 1 - 2 * (x*x + y*y))


def _yaw_rotation(angle: float) -> Quat:
    half = 0.5 * angle
    return 0., math.sin(half), 0., math.cos(half)


def _limit(dx: float, dz: float, radius: float) -> tuple[float, float]:
    k = min(1., radius / max(math.hypot(dx, dz), 1e-8))
    return dx*k, dz*k


def _shift(device: DeviceState, dx: float, dz: float) -> None:
    x, y, z = device.position
    device.position = x+dx, y, z+dz


def sole_height(frame: FrameState, name: str, model: ArdyRetargeter) -> float:
    """估算鞋底最低接触高度，脚踝旋转时不能直接比较追踪器高度。"""
    return min(_point(frame.devices[name], p)[1] for p in model.sole_offsets[name])


def sole_flat(frame: FrameState, model: ArdyRetargeter, *, max_height: float = .055) -> bool:
    """静止的翘脚不能当作已站稳。允许小幅踮脚及两脚不同的外展角。"""
    scale = model.profile.height_m / 1.50
    for key in _FEET:
        foot = frame.devices[key]
        heel, toe = model.sole_offsets[key]
        heel_y, toe_y = _point(foot, heel)[1], _point(foot, toe)[1]
        if abs(heel_y - toe_y) > .035 * scale or min(heel_y, toe_y) > max_height * scale:
            return False
    return True


@dataclass(frozen=True)
class _Landing:
    name: str
    pivot: Vec3
    start: Vec3
    end: Vec3
    rotation: Quat
    flat: Quat
    lift: float

    def apply(self, frame: FrameState, step: float, roll: float) -> None:
        # 先插值接触点，再反解追踪器位置。直接插值追踪器会把安装偏移转成地面滑动。
        dev = frame.devices[self.name]
        dev.rotation = quat_slerp(self.rotation, self.flat, roll)
        x, _, z = vec_lerp(self.start, self.end, step)
        y = self.start[1] + (self.end[1] - self.start[1]) * roll
        y += self.lift * math.sin(math.pi * step)
        dx, dy, dz = _rotate(dev.rotation, self.pivot)
        dev.position = x-dx, y-dy, z-dz


@dataclass(frozen=True)
class InPlaceStop:
    support: _Landing
    swing: _Landing
    hip_shift: tuple[float, float]
    step_s: float = _STEP_S
    # 硬停时不再跟随下一步抬髋。若制动起点已经腾空，随脚底共同回落。
    hip_limit: tuple[float, float] | None = None

    @property
    def duration_s(self) -> float:
        return self.step_s * (2 if self.support.lift > 0. else 1)

    def place_feet(self, frame: FrameState, elapsed: float) -> None:
        # 第一只脚落地后才允许原支撑脚离地。普通短步只做第一拍。
        first = smoothstep(elapsed / self.step_s)
        second = smoothstep((elapsed - self.step_s) / self.step_s)
        self.support.apply(frame, second, first)
        self.swing.apply(frame, first, first)

    def apply(self, frame: FrameState, elapsed: float) -> None:
        self.place_feet(frame, elapsed)
        first = smoothstep(elapsed / self.step_s)
        dx, dz = self.hip_shift
        _shift(frame.devices["hip"], dx * first, dz * first)
        if self.hip_limit is not None:
            start_y, drop = self.hip_limit
            dy = min(0., start_y - drop * first - frame.devices["hip"].position[1])
            for name, dev in frame.devices.items():
                if name not in _FEET:
                    x, y, z = dev.position
                    dev.position = x, max(0., y + dy), z

    def finish_landing(self, frame: FrameState, elapsed: float) -> None:
        """推理提前返回时，先完成两脚交替落地，再把下肢交回站姿。"""
        alpha = smoothstep((elapsed - self.duration_s) / .16)
        if alpha >= 1.:
            return
        if alpha <= 0.:
            self.place_feet(frame, elapsed)
            return
        goal = frame.clone()
        self.place_feet(frame, elapsed)
        for name in _FEET:
            dev, dst = frame.devices[name], goal.devices[name]
            dev.position = vec_lerp(dev.position, dst.position, alpha)
            dev.rotation = quat_slerp(dev.rotation, dst.rotation, alpha)


def plan_quick_landing(frame: FrameState, model: ArdyRetargeter) -> InPlaceStop | None:
    """硬停或断供时只滚平落脚，不迈第二步。以画面中的脚跟或脚尖为支点。"""
    feet = []
    for name in _FEET:
        foot = frame.devices[name]
        pivot = min(model.sole_offsets[name], key=lambda p: _point(foot, p)[1])
        start = _point(foot, pivot)
        flat = _yaw_rotation(quat_yaw_rad(foot.rotation))
        feet.append(_Landing(name, pivot, start, (start[0], 0., start[2]), foot.rotation, flat, 0.))
    feet.sort(key=lambda p: p.start[1])
    scale = model.profile.height_m / 1.50
    low = feet[0].start[1]
    if low < -.08 * scale:
        # 外部片段的地板原点可能不同，不能强制抬到校准平面。
        return None
    drop = min(.08 * scale, max(0., low - .01 * scale))
    return InPlaceStop(*feet, (0., 0.), step_s=.18, hip_limit=(frame.devices["hip"].position[1], drop))


def plan_in_place_stop(
    frame: FrameState, model: ArdyRetargeter, contacts: tuple[float, ...] | None,
) -> InPlaceStop:
    """按实际接触端滚平鞋底，跨步过大时分两拍交替落脚，不把双脚一起拉到身体前方。"""
    scale = model.profile.height_m / 1.50
    hip = frame.devices["hip"]
    hx, _, hz = _point(hip, model.hip_joint_offset)
    right = _rotate(_yaw_rotation(quat_yaw_rad(hip.rotation)), (1., 0., 0.))
    pivots = {}
    for key in _FEET:
        foot = frame.devices[key]
        heel, toe = model.sole_offsets[key]
        pivot = min((heel, toe), key=lambda p: _point(foot, p)[1])
        pivots[key] = (pivot, _point(foot, pivot))

    left_y, right_y = (pivots[k][1][1] for k in _FEET)
    on_left = bool(contacts and max(contacts[:2]) >= .5)
    on_right = bool(contacts and max(contacts[2:]) >= .5)
    if on_left != on_right and abs(left_y - right_y) < .055 * scale:
        support = _FEET[0 if on_left else 1]
    else:
        support = _FEET[0 if left_y <= right_y else 1]
    swing = _FEET[1 if support == _FEET[0] else 0]

    # 校准空间的地面为零。外部片段如果用了不同的高度原点，保留其自身平放支撑面。
    low = min(left_y, right_y)
    relative_floor = low < -.08 * scale
    ground = low if relative_floor else 0.
    placements = {}
    for key in (support, swing):
        pivot, start = pivots[key]
        foot = frame.devices[key]
        flat = _yaw_rotation(quat_yaw_rad(foot.rotation))
        heel = model.sole_offsets[key][0]
        heel_v, pivot_v = _rotate(flat, heel), _rotate(flat, pivot)
        # 以脚跟相对骨盆的偏移衡量跨距，保留原步宽、前后错位和每只脚自己的偏航。
        side = (-1. if key == "left_foot" else 1.) * .105 * scale
        cx = hx + right[0]*side + pivot_v[0] - heel_v[0]
        cz = hz + right[2]*side + pivot_v[2] - heel_v[2]
        dx, dz = start[0]-cx, start[2]-cz
        if relative_floor:
            # 缺少可靠的绝对地面基准时，以已知支撑脚为局部参照。
            tx, _, tz = frame.devices[support].position
            step = 0. if key == support else 2 * side
            ex, ez = tx + step*right[0] + pivot_v[0], tz + step*right[2] + pivot_v[2]
        elif math.hypot(dx, dz) <= .105 * scale:
            ex, ez = start[0], start[2]
        else:
            # 大跨步落在髋部下方的小范围内，不把收脚动作延伸成下一步。
            dx, dz = _limit(dx, dz, .045 * scale)
            ex, ez = cx+dx, cz+dz
        distance = math.hypot(start[0]-ex, start[2]-ez)
        lift = min(.055 * scale, .28 * distance)
        placements[key] = _Landing(key, pivot, start, (ex, ground, ez), foot.rotation, flat, lift)

    # 若原判定为 swing 的脚已在髋部正下方无需移动（<=1.5 cm），而另一只滞后脚仍需收回（>2.5 cm）
    # 且两脚都接近地面，则直接互换角色让滞后脚在第一拍立刻抬脚收拢，避免前 0.24 s 空等僵直。
    sup_p, swg_p = placements[support], placements[swing]
    sup_dist = math.hypot(sup_p.start[0] - sup_p.end[0], sup_p.start[2] - sup_p.end[2])
    swg_dist = math.hypot(swg_p.start[0] - swg_p.end[0], swg_p.start[2] - swg_p.end[2])
    if swg_dist <= .015 * scale and sup_dist > .025 * scale and abs(left_y - right_y) <= .04 * scale:
        support, swing = swing, support

    def heel_target(placement: _Landing) -> tuple[float, float]:
        x, _, z = placement.end
        a = _rotate(placement.flat, placement.pivot)
        b = _rotate(placement.flat, model.sole_offsets[placement.name][0])
        return x-a[0]+b[0], z-a[2]+b[2]

    lx, lz = heel_target(placements[support])
    rx, rz = heel_target(placements[swing])
    shift = _limit((.5*(lx+rx) - hx)*.55, (.5*(lz+rz) - hz)*.55, .04 * scale)
    return InPlaceStop(placements[support], placements[swing], shift)


def plan_inplace_stop_joint_targets(
    stop: InPlaceStop,
    start_frame: FrameState,
    branch_frame: FrameState,
    model: ArdyRetargeter,
    *,
    cur_speed_mps: float = 0.0,
    include_root_y: bool = False,
    frames: int = 40,
    fps: float = 20.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """将 InPlaceStop 的落稳骨盆与双脚/脚尖坐标换算为 ARDY 原生稀疏关节约束。

    返回 ``(waypoints_local, joint_targets, settle_frame)``：仅在自然减速落稳后的中途与段末帧施加约束
    （并同步约束直立骨盆高度 ``root_y`` 对齐 ARDY 训练分布），交接时由 ``plan_stance_alignment`` 整体平移对齐。
    """
    scale = max(0.5, float(getattr(model, "_scale", model.profile.height_m / 1.806)))
    hip_start = _point(start_frame.devices["hip"], model.hip_joint_offset)
    hip_landed = (
        hip_start[0] + float(stop.hip_shift[0]),
        hip_start[1],
        hip_start[2] + float(stop.hip_shift[1]),
    )
    hip_branch = _point(branch_frame.devices["hip"], model.hip_joint_offset)
    landed = start_frame.clone()
    stop.place_feet(landed, stop.duration_s)

    # AnyaDance (+X 右, -Z 前) -> ARDY 分支帧局部系 (+forward, +right, 源米)
    delta_h = quat_yaw_rad(branch_frame.devices["hip"].rotation)
    cos_h, sin_h = math.cos(delta_h), math.sin(delta_h)
    inv_scale = 1.0 / scale

    def _to_ardy(dx_a: float, dz_a: float) -> tuple[float, float]:
        fwd_a = -dz_a
        right_a = dx_a
        fwd_b = (fwd_a * cos_h - right_a * sin_h) * inv_scale
        right_b = (fwd_a * sin_h + right_a * cos_h) * inv_scale
        return fwd_b, right_b

    # 行走中急停时保留 ~0.30-0.36 m 自然减速行程（远在 StanceAlignment 0.40 m 刚性对齐上限内），
    # 避免在 0.50 s 内把 1.25 m/s 惯性撞墙钉死在原地诱发蹲膝；慢走/已近静止时直接原位收步。
    spd = max(0.0, float(cur_speed_mps))
    brake_fwd = min(0.36, spd * 0.28 * inv_scale) if spd >= 0.40 else 0.0
    hip_fwd_base, hip_right = _to_ardy(hip_landed[0] - hip_branch[0], hip_landed[2] - hip_branch[2])
    hip_fwd = max(-0.35, min(0.45, hip_fwd_base + brake_fwd))
    hip_right = max(-0.35, min(0.35, hip_right))

    base_land_f = max(8, min(frames - 10, int(round(stop.duration_s * max(1.0, float(fps))))))
    f_land = max(base_land_f, min(frames - 14, 16)) if spd >= 0.40 else base_land_f
    f_mid = min(frames - 2, max(f_land + 8, (f_land + frames - 1) // 2))
    f_end = max(f_land, frames - 1)
    key_frames = sorted({f_land, f_mid, f_end})

    standing_root_y = max(0.88, min(0.98, hip_start[1] * inv_scale))
    waypoints_local = []
    for f in key_frames:
        wp: dict[str, Any] = {
            "frame": f,
            "forward": round(hip_fwd, 4),
            "right": round(hip_right, 4),
            "heading_delta": 0.0,
        }
        if include_root_y:
            wp["root_y"] = round(standing_root_y, 4)
        waypoints_local.append(wp)

    mount_offsets = getattr(model, "_fbt_mount_offsets", {})
    foot_specs: list[tuple[str, float, float, float]] = []
    for dev_name, ankle_joint, toe_joint in (
        ("left_foot", "LeftFoot", "LeftToeBase"),
        ("right_foot", "RightFoot", "RightToeBase"),
    ):
        raw_mount = mount_offsets.get(dev_name)
        ankle_off: Vec3 = (
            (float(-raw_mount[0]), float(-raw_mount[1]), float(-raw_mount[2]))
            if raw_mount is not None
            else (0.0, 0.0, 0.0)
        )
        ankle_pos = _point(landed.devices[dev_name], ankle_off)
        toe_pos = _point(landed.devices[dev_name], model.sole_offsets[dev_name][1])
        af, ar = _to_ardy(ankle_pos[0] - hip_landed[0], ankle_pos[2] - hip_landed[2])
        tf, tr = _to_ardy(toe_pos[0] - hip_landed[0], toe_pos[2] - hip_landed[2])
        foot_specs.append((
            ankle_joint,
            max(-1.2, min(1.2, ar)),
            max(0.03, min(0.12, ankle_pos[1] * inv_scale)),
            max(-1.2, min(1.2, af)),
        ))
        foot_specs.append((
            toe_joint,
            max(-1.2, min(1.2, tr)),
            max(-0.02, min(0.06, toe_pos[1] * inv_scale)),
            max(-1.2, min(1.2, tf)),
        ))

    joint_targets = [
        {
            "frame": f,
            "joint": joint,
            "right": round(r, 4),
            "height": round(h, 4),
            "forward": round(fwd, 4),
        }
        for f in key_frames
        for joint, r, h, fwd in foot_specs
    ]
    return waypoints_local, joint_targets, f_land


def plan_recenter_targets(
    start_frame: FrameState,
    model: ArdyRetargeter,
    delta_local_xz: tuple[float, float],
    *,
    frames: int = 40,
    fps: float = 20.0,
    include_root_y: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """把一小步“回到追踪中心”编译为 ARDY 原生稀疏路点 + 落地脚关节约束。

    ``delta_local_xz`` 是输出局部系（+X 右、-Z 前、追踪米）中希望根节点移动的位移。
    根节点用稀疏 waypoints_local 约束；脚踝/脚尖只在落地与站稳帧给相对目标根节点的
    关节目标，不给逐帧轨迹，保留 ARDY 自己生成的抬脚、摆动与收势。"""
    scale = max(0.5, float(getattr(model, "_scale", model.profile.height_m / 1.806)))
    inv_scale = 1.0 / scale
    delta_h = quat_yaw_rad(start_frame.devices["hip"].rotation)
    cos_h, sin_h = math.cos(delta_h), math.sin(delta_h)

    def _to_ardy(dx_a: float, dz_a: float) -> tuple[float, float]:
        fwd_a = -dz_a
        right_a = dx_a
        return (
            (fwd_a * cos_h - right_a * sin_h) * inv_scale,
            (fwd_a * sin_h + right_a * cos_h) * inv_scale,
        )

    target_forward, target_right = _to_ardy(float(delta_local_xz[0]), float(delta_local_xz[1]))
    target_forward = max(-2.0, min(2.0, target_forward))
    target_right = max(-2.0, min(2.0, target_right))
    frames = max(20, int(frames))
    last_frame = frames - 1
    land_frame = max(8, min(frames - 14, 16))
    mid_frame = max(land_frame + 4, (land_frame + last_frame) // 2)
    pre_frame = max(4, land_frame // 2)
    progress = {pre_frame: 0.45, land_frame: 1.0, mid_frame: 1.0, last_frame: 1.0}

    hip_joint = _point(start_frame.devices["hip"], model.hip_joint_offset)
    standing_root_y = max(0.88, min(0.98, float(hip_joint[1]) * inv_scale))
    waypoints_local: list[dict[str, Any]] = []
    for frame in sorted(progress):
        u = float(progress[frame])
        wp: dict[str, Any] = {
            "frame": int(frame),
            "forward": round(target_forward * u, 4),
            "right": round(target_right * u, 4),
            "heading_delta": 0.0,
        }
        if include_root_y:
            wp["root_y"] = round(standing_root_y, 4)
        waypoints_local.append(wp)

    mount_offsets = getattr(model, "_fbt_mount_offsets", {})
    foot_specs: list[tuple[str, float, float, float]] = []
    for dev_name, ankle_joint, toe_joint in (
        ("left_foot", "LeftFoot", "LeftToeBase"),
        ("right_foot", "RightFoot", "RightToeBase"),
    ):
        foot = start_frame.devices[dev_name]
        raw_mount = mount_offsets.get(dev_name)
        ankle_off: Vec3 = (
            (float(-raw_mount[0]), float(-raw_mount[1]), float(-raw_mount[2]))
            if raw_mount is not None else (0.0, 0.0, 0.0)
        )
        ankle_pos = _point(foot, ankle_off)
        toe_pos = _point(foot, model.sole_offsets[dev_name][1])
        af, ar = _to_ardy(ankle_pos[0] - hip_joint[0], ankle_pos[2] - hip_joint[2])
        tf, tr = _to_ardy(toe_pos[0] - hip_joint[0], toe_pos[2] - hip_joint[2])
        foot_specs.append((
            ankle_joint,
            max(-1.2, min(1.2, ar)),
            max(0.03, min(0.12, float(ankle_pos[1]) * inv_scale)),
            max(-1.2, min(1.2, af)),
        ))
        foot_specs.append((
            toe_joint,
            max(-1.2, min(1.2, tr)),
            max(-0.02, min(0.06, float(toe_pos[1]) * inv_scale)),
            max(-1.2, min(1.2, tf)),
        ))
    joint_frames = sorted({land_frame, mid_frame, last_frame})
    joint_targets = [
        {
            "frame": int(frame),
            "joint": joint,
            "right": round(r, 4),
            "height": round(h, 4),
            "forward": round(fwd, 4),
        }
        for frame in joint_frames
        for joint, r, h, fwd in foot_specs
    ]
    return waypoints_local, joint_targets


@dataclass(frozen=True)
class StanceAlignment:
    """连续待机共享一次坐标变换。每脚的局部修正在该脚首次离地时释放。"""
    yaw: float
    shift: tuple[float, float]
    foot_offsets: dict[str, tuple[float, float, float]]
    weights: dict[str, float]

    def apply(
        self, frames: list[FrameState], model: ArdyRetargeter, *, start_index: int,
    ) -> tuple[list[FrameState], StanceAlignment]:
        scale = model.profile.height_m / 1.50
        weights = self.weights.copy()
        shifted = frames[:start_index]
        for frame in frames[start_index:]:
            out = rotate_frame_yaw(frame, self.yaw)
            for dev in out.devices.values():
                _shift(dev, *self.shift)
            out.root_offset_xz = (out.root_offset_xz[0] + self.shift[0], out.root_offset_xz[1] + self.shift[1])
            for name, (sx, sz, angle) in self.foot_offsets.items():
                if weights[name] <= 0.:
                    continue
                floor = sole_height(out, name, model)
                weight = min(weights[name], 1. - smoothstep((floor / scale - .015) / .05))
                weights[name] = weight
                if weight <= 0.:
                    continue
                dev = out.devices[name]
                toe = model.sole_offsets[name][1]
                before = _rotate(dev.rotation, toe)
                dev.rotation = quat_multiply(_yaw_rotation(angle * weight), dev.rotation)
                after = _rotate(dev.rotation, toe)
                _shift(dev, sx * weight + before[0] - after[0], sz * weight + before[2] - after[2])
            shifted.append(out)
        return shifted, replace(self, weights=weights)


def plan_stance_alignment(
    previous: FrameState, start: FrameState, model: ArdyRetargeter, *,
    yaw: float = 0., pinned_only: str | None = None,
) -> StanceAlignment:
    """以落地姿态求一次性坐标变换，平衡脚掌接触点和骨盆位置。"""
    scale = model.profile.height_m / 1.50
    start = rotate_frame_yaw(start, yaw)
    if pinned_only:
        # 仅有追踪器锁点的旧计划没有足底目标，不从未知的接触状态推算落点。
        p, q = previous.devices[pinned_only].position, start.devices[pinned_only].position
        dx, dz = _limit(p[0]-q[0], p[2]-q[2], .40 * scale)
        return StanceAlignment(yaw, (dx, dz), {}, {})
    old_hip = _point(previous.devices["hip"], model.hip_joint_offset)
    new_hip = _point(start.devices["hip"], model.hip_joint_offset)
    hx, hz = old_hip[0] - new_hip[0], old_hip[2] - new_hip[2]
    anchors = {}
    yaw_offsets = {}
    for name in _FEET:
        toe = model.sole_offsets[name][1]
        a, b = _point(previous.devices[name], toe), _point(start.devices[name], toe)
        anchors[name] = (a[0] - b[0], a[2] - b[2])
        # 只对齐脚尖会让脚跟绕着脚尖画弧。保留后续帧相对首帧的转动，逐脚离地后释放。
        delta = math.remainder(
            quat_yaw_rad(previous.devices[name].rotation) - quat_yaw_rad(start.devices[name].rotation), math.tau,
        )
        yaw_offsets[name] = max(-math.radians(25.), min(math.radians(25.), delta))
    mx, mz = (sum(v) * .5 for v in zip(*anchors.values()))
    dx, dz = _limit(mx-hx, mz-hz, .065 * scale)
    dx, dz = _limit(hx+dx, hz+dz, .40 * scale)
    residuals = {
        name: (*_limit(x - dx, z - dz, .085 * scale), yaw_offsets[name])
        for name, (x, z) in anchors.items()
    }
    return StanceAlignment(yaw, (dx, dz), residuals, dict.fromkeys(_FEET, 1.))
