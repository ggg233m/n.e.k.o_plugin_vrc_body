"""统一导航清轴后的原地落脚。只在收步和站姿交接时使用，不干预正常步态。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

from ..model import DeviceState, FrameState, Quat, Vec3
from ..motion import quat_multiply, quat_slerp, smoothstep, vec_lerp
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


def sole_flat(frame: FrameState, model: ArdyRetargeter) -> bool:
    """静止的翘脚不能当作已站稳。允许小幅踮脚及两脚不同的外展角。"""
    scale = model.profile.height_m / 1.50
    for key in _FEET:
        foot = frame.devices[key]
        heel, toe = model.sole_offsets[key]
        heel_y, toe_y = _point(foot, heel)[1], _point(foot, toe)[1]
        if abs(heel_y - toe_y) > .035 * scale or min(heel_y, toe_y) > .055 * scale:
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

    @property
    def duration_s(self) -> float:
        return _STEP_S * (2 if self.support.lift > 0. else 1)

    def place_feet(self, frame: FrameState, elapsed: float) -> None:
        # 第一只脚落地后才允许原支撑脚离地。普通短步只做第一拍。
        first = smoothstep(elapsed / _STEP_S)
        second = smoothstep((elapsed - _STEP_S) / _STEP_S)
        self.support.apply(frame, second, first)
        self.swing.apply(frame, first, first)

    def apply(self, frame: FrameState, elapsed: float) -> None:
        self.place_feet(frame, elapsed)
        first = smoothstep(elapsed / _STEP_S)
        dx, dz = self.hip_shift
        _shift(frame.devices["hip"], dx * first, dz * first)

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
        lift = min(.035 * scale, .25 * distance)
        placements[key] = _Landing(key, pivot, start, (ex, ground, ez), foot.rotation, flat, lift)

    def heel_target(placement: _Landing) -> tuple[float, float]:
        x, _, z = placement.end
        a = _rotate(placement.flat, placement.pivot)
        b = _rotate(placement.flat, model.sole_offsets[placement.name][0])
        return x-a[0]+b[0], z-a[2]+b[2]

    lx, lz = heel_target(placements[support])
    rx, rz = heel_target(placements[swing])
    shift = _limit((.5*(lx+rx) - hx)*.55, (.5*(lz+rz) - hz)*.55, .04 * scale)
    return InPlaceStop(placements[support], placements[swing], shift)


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
