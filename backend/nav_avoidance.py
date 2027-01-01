"""在线导航的巡航避障、起点脱困与栅格通行判断。"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .locomotion import CRUISE_FLOOR_MIN_REMAIN_M, CRUISE_MIN_FORWARD_AXIS
from .nav_follow import wrap as _wrap
from .nav_grid import FREE, OCC


def adjust_cruise(
    forward: float,
    turn_rate: float,
    *,
    remaining_m: float | None,
    clearance: tuple[float, float, float],
    dyn_stop: float,
    bias_ema: float,
    step_info: dict[str, Any],
) -> tuple[float, float, float]:
    """根据前方净空和两侧间距调整巡航，记录本拍干预，返回前进轴、角速度和新偏置。"""
    dc, dl, dr = clearance
    # P0: 将 0.28 最低前进轴限制在巡航段（remain > 0.80 m），抵近终点段放开以便按停距提前制动。
    in_cruise_floor = (
        remaining_m is None
        or not math.isfinite(float(remaining_m))
        or float(remaining_m) > CRUISE_FLOOR_MIN_REMAIN_M
    )
    walk_floor = min(forward, CRUISE_MIN_FORWARD_AXIS) if in_cruise_floor else 0.0
    if dc < 2.2:
        slow = float(np.clip((dc - dyn_stop) / max(0.45, 2.2 - dyn_stop), 0.25, 1.0))
        forward = max(walk_floor, forward * slow)
        step_info["avoid_slow"] = round(slow, 2)
    # 窄通道限速（两侧余隙最大值 1.5 -> 0.8 m 线性过渡到 0.45，避免硬阶跃与反复停-走）
    side_max = max(dl, dr) if (math.isfinite(dl) and math.isfinite(dr)) else math.inf
    if side_max < 1.5:
        frac = float(np.clip((side_max - 0.8) / (1.5 - 0.8), 0.0, 1.0))
        narrow_cap = 0.45 + (1.0 - 0.45) * frac
        if forward > narrow_cap:
            forward = max(walk_floor, narrow_cap)
            step_info["avoid_narrow"] = True
    # 2.0 m 内或真正贴身（<0.62 m）窄侧距内：用较平缓的 EMA 居中，
    # 避免单帧侧向毛刺（旧 0.45 权重 1 帧即冲过 0.30 触发急躲）或 0.7–0.95 m 远的路边家具引发无故左右闪避。
    narrow = (dl < 1.2 and dr < 1.2)
    side_min = min(dl, dr)
    diff_thr = 0.24 if narrow else 0.35
    front_open = (dc >= 2.0)
    # 前方开阔沿单侧墙巡航（非双侧窄道）时把侧推触发线收紧到 0.44 m（原 0.62 m 在 0.45–0.60 m 开放沿墙通道
    # 会持续把头推离路径，诱发 avoid_bias 飙升并踢进 turning_in_place 反复中断）；双侧窄道（narrow）保留 0.62 m 柔和居中。
    side_trigger_m = (0.62 if narrow else 0.44) if front_open else 0.95
    if (dc < 2.0 or side_min < side_trigger_m) and abs(dl - dr) > diff_thr:
        if front_open:
            closeness = float(np.clip((side_trigger_m - side_min) / max(0.25, side_trigger_m - 0.18), 0.0, 0.85))
            bias_gain = 0.55
        else:
            front_close = (2.0 - dc) / 1.35
            side_close = (0.44 - side_min) / 0.26
            closeness = float(np.clip(max(front_close, side_close), 0.0, 1.0))
            bias_gain = 0.75
        raw_bias = float(np.clip((dl - dr) / 1.00, -1.0, 1.0)) * closeness
        bias_ema = 0.72 * bias_ema + 0.28 * raw_bias
        max_tr = math.radians(65.0)
        turn_rate = float(np.clip(turn_rate + bias_ema * bias_gain, -max_tr, max_tr))
        step_info["avoid_turn"] = round(turn_rate, 3)
    else:
        bias_ema *= 0.5
    return forward, turn_rate, bias_ema


def can_clear_after_pivot(
    ng: Any,
    cur_xy: tuple[float, float] | None,
    theta: float | None,
    goal_err_rad: float | None,
) -> bool:
    """绕障后开始或继续短直行时，检查路径夹角和前方已知障碍。"""
    aligned = goal_err_rad is None or abs(goal_err_rad) <= math.radians(80.0)
    if not aligned:
        return False
    # 保留未建图时仅依据近距感知和路径夹角放行的行为。有图时必须能定位并检查走廊。
    if ng is None:
        return True
    return cur_xy is not None and theta is not None and grid_ahead_clear_of_occ(ng, cur_xy, theta)


def grid_ahead_clear_of_occ(
    ng: Any,
    cur_xy: tuple[float, float],
    theta: float,
    dists: tuple[float, ...] = (0.25, 0.45, 0.65, 0.85),
    lats: tuple[float, ...] = (-0.22, 0.0, 0.22),
) -> bool:
    """检查 ``cur_xy`` 沿 ``theta`` 前方矩形走廊内已建栅格是否无 ``OCC``（无栅格时保守返回 ``False``）。"""
    if ng is None or not hasattr(ng, "grid") or not hasattr(ng, "to_cell") or not hasattr(ng, "inside"):
        return False
    g = ng.grid
    fx, fy = math.cos(theta), math.sin(theta)
    rx, ry = -fy, fx
    for d in dists:
        for lat in lats:
            rc = ng.to_cell((float(cur_xy[0]) + fx * d + rx * lat,
                             float(cur_xy[1]) + fy * d + ry * lat))
            if ng.inside(rc) and int(g[rc[0], rc[1]]) == OCC:
                return False
    return True


def grid_escape_heading(
    ng: Any,
    cur_xy: tuple[float, float],
    max_search_m: float = 2.5,
    *,
    min_dist_m: float = 0.05,
) -> tuple[float, float] | None:
    """返回从 ``cur_xy`` 指向最近可走 ``center`` 格的 ``(yaw_rad, dist_m)``；过近或超出半径返回 ``None``。"""
    if ng is None or not hasattr(ng, "snap_to_center") or not hasattr(ng, "to_world"):
        return None
    sn = ng.snap_to_center(cur_xy, max_search_m)
    if sn is None:
        return None
    wx, wy = ng.to_world(sn[0])
    dx, dy = float(wx) - float(cur_xy[0]), float(wy) - float(cur_xy[1])
    dist = math.hypot(dx, dy)
    if dist <= float(min_dist_m):
        return None
    return math.atan2(dy, dx), dist


def grid_ahead_safe_for_escape(ng: Any, cur_xy: tuple[float, float], theta: float) -> bool:
    """``start_obstacle / start_too_narrow`` 脱困门控：允许从已身处 ``OCC`` 边缘向外走出，但必须朝向 ``FREE`` 且更靠近 ``center``。"""
    if ng is None or not hasattr(ng, "grid") or not hasattr(ng, "to_cell") or not hasattr(ng, "inside"):
        return False
    g = ng.grid
    fx, fy = math.cos(theta), math.sin(theta)
    rx, ry = -fy, fx
    seen_free = False
    free_cnt = 0
    for d in (0.35, 0.65, 0.90):
        row_occ = False
        for lat in (-0.18, 0.0, 0.18):
            rc = ng.to_cell((float(cur_xy[0]) + fx * d + rx * lat,
                             float(cur_xy[1]) + fy * d + ry * lat))
            if not ng.inside(rc):
                continue
            v = int(g[rc[0], rc[1]])
            if v == OCC:
                row_occ = True
            elif v == FREE and lat == 0.0:
                free_cnt += 1
        if seen_free and row_occ:
            return False
        if not row_occ and free_cnt > 0:
            seen_free = True
    if not seen_free:
        return False
    if hasattr(ng, "snap_to_center"):
        sn_now = ng.snap_to_center(cur_xy, 2.5)
        if sn_now is not None:
            step_xy = (float(cur_xy[0]) + fx * 0.45, float(cur_xy[1]) + fy * 0.45)
            sn_next = ng.snap_to_center(step_xy, 2.5)
            if sn_next is None or float(sn_next[1]) >= float(sn_now[1]) - 0.03:
                return False
    return True


def cold_start_grid_floor_ahead(ng: Any, cur_xy: tuple[float, float], theta: float) -> bool:
    """纯色/发光无纹理出生点（如平滑蓝色光板）的保守脱盲回退：

    当双目因缺纹理凑不够 ``forward_floor_safe`` 的 80 个近距平地点、但 ``drop_n == 0`` 且无障碍时，
    仅当已建三态栅格在正前方 ``1.0–3.0 m × ±0.2 m`` 内无任何 ``OCC``，且在盲区外
    ``1.8–3.0 m`` 已观测到足够多 ``FREE`` 地面（``>= 4/12`` 且 ``>= 2`` 落在 ``>= 2.2 m``）才放行。
    真悬崖/虚空/浅池外侧为 ``UNK`` 或有下陷点，仍严格返回 ``False``。
    """
    if ng is None or not hasattr(ng, "grid") or not hasattr(ng, "to_cell"):
        return False
    g = ng.grid
    fx, fy = math.cos(theta), math.sin(theta)
    rx, ry = -fy, fx
    free_n = 0
    far_free_n = 0
    for d in (1.0, 1.4, 1.8, 2.2, 2.6, 3.0):
        for lat in (-0.2, 0.0, 0.2):
            wx = float(cur_xy[0]) + fx * d + rx * lat
            wy = float(cur_xy[1]) + fy * d + ry * lat
            rc = ng.to_cell((wx, wy))
            if not ng.inside(rc):
                continue
            v = int(g[rc[0], rc[1]])
            if v == OCC:
                return False
            if d >= 1.8 and v == FREE:
                free_n += 1
                if d >= 2.2:
                    far_free_n += 1
    return free_n >= 4 and far_free_n >= 2


@dataclass(frozen=True)
class EscapeStep:
    """控制指令保留原始精度，状态报告中的角速度只保留三位小数。"""

    forward: float
    turn_rate: float
    info: dict[str, Any]

    @classmethod
    def create(cls, state: str, reason: str, forward: float, turn_rate: float, **details: Any) -> EscapeStep:
        info = {
            "state": state, "reason": reason, "forward": forward,
            "turn_rate": round(turn_rate, 3), **details,
        }
        return cls(forward, turn_rate, info)


@dataclass(frozen=True)
class EscapeWait:
    """脱困结束时记录发布次数和目标帧号，只有两个条件都满足才算地图已跟上。"""

    since: float
    updates: int
    keyframe: int

    def step(
        self, tick: float, updates: int, published_kf: int, *, timeout: float, reason: str,
    ) -> EscapeStep | None:
        elapsed = tick - self.since
        if not 0.0 <= elapsed <= timeout:
            return None
        if updates > self.updates and published_kf >= self.keyframe:
            return None
        return EscapeStep.create("wait_map", reason, 0.0, 0.0, wait_s=round(elapsed, 2))


@dataclass(frozen=True)
class ObstaclePath:
    yaw: float | None
    reached_center: bool
    can_advance: bool


def obstacle_path(
    ng: Any, xy: tuple[float, float], theta: float, *,
    clearance: tuple[float, float, float], near: bool, floor: tuple[bool, int, int, bool],
    started: bool,
) -> ObstaclePath:
    """判定能否沿已知走廊靠近可行走中心，已回到中心时优先结束脱困。"""
    target = grid_escape_heading(ng, xy, 2.5)
    yaw = target[0] if target is not None else None
    centered = (ng is not None and hasattr(ng, "snap_to_center")
                and ng.snap_to_center(xy, 0.35) is not None)
    if started and centered:
        return ObstaclePath(yaw, True, False)
    floor_ok, _, drop_n, steep_drop = floor
    dc, dl, dr = clearance
    # 面向已建图确认的可行走中心出口（|err| <= 40°）时，放宽窄出口净空门槛（0.80 m 前 / 0.28 m 侧），
    # 解决钻进 0.85–1.0 m 家具缝后因 1.15 m / 0.40 m 门槛过严而永远走不出来的死锁。
    well_aligned_exit = yaw is not None and abs(_wrap(yaw - theta)) <= math.radians(40.0)
    min_dc = 0.80 if well_aligned_exit else 1.15
    min_side = 0.28 if well_aligned_exit else 0.40
    clear = not near and dc >= min_dc and min(dl, dr) >= min_side and not steep_drop
    if clear and not floor_ok and drop_n == 0 and dc >= max(1.15, min_dc + 0.35):
        floor_ok = cold_start_grid_floor_ahead(ng, xy, theta)
    aligned = yaw is None or abs(_wrap(yaw - theta)) <= math.radians(55.0)
    advance = clear and floor_ok and aligned and grid_ahead_safe_for_escape(ng, xy, theta)
    return ObstaclePath(yaw, False, advance)
