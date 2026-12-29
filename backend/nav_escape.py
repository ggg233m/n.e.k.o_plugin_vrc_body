"""起点脱盲和窄道脱困的通行检查、运动输出及等待地图的条件。"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from . import nav_avoidance
from .nav_follow import wrap as _wrap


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
    clearance: tuple[float, float, float], near: bool, floor_ok: bool, drop_n: int, steep_drop: bool,
    started: bool,
) -> ObstaclePath:
    """判定能否沿已知走廊靠近可行走中心，已回到中心时优先结束脱困。"""
    target = nav_avoidance.grid_escape_heading(ng, xy, 2.5)
    yaw = target[0] if target is not None else None
    centered = (ng is not None and hasattr(ng, "snap_to_center")
                and ng.snap_to_center(xy, 0.35) is not None)
    if started and centered:
        return ObstaclePath(yaw, True, False)
    dc, dl, dr = clearance
    clear = not near and dc >= 1.15 and min(dl, dr) >= 0.40 and not steep_drop
    if clear and not floor_ok and drop_n == 0 and dc >= 1.5:
        floor_ok = nav_avoidance.cold_start_grid_floor_ahead(ng, xy, theta)
    aligned = yaw is None or abs(_wrap(yaw - theta)) <= math.radians(55.0)
    advance = clear and floor_ok and aligned and nav_avoidance.grid_ahead_safe_for_escape(ng, xy, theta)
    return ObstaclePath(yaw, False, advance)
