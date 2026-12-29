"""导航目标计算。仅使用传入的栅格和位姿，不修改当前会话或发送运动指令。"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from .nav_mapping import clamp_ray_to_center


_REL_DIR_DEG: dict[str, float] = {
    "front": 0.0, "forward": 0.0, "ahead": 0.0, "f": 0.0,
    "front-left": 45.0, "front_left": 45.0, "fl": 45.0,
    "left": 90.0, "l": 90.0,
    "back-left": 135.0, "back_left": 135.0, "bl": 135.0,
    "back": 180.0, "backward": 180.0, "behind": 180.0, "b": 180.0,
    "back-right": -135.0, "back_right": -135.0, "br": -135.0,
    "right": -90.0, "r": -90.0,
    "front-right": -45.0, "front_right": -45.0, "fr": -45.0,
}
_COMPASS_DIR_DEG: dict[str, float] = {
    "e": 0.0, "east": 0.0,
    "ne": 45.0, "northeast": 45.0,
    "n": 90.0, "north": 90.0,
    "nw": 135.0, "northwest": 135.0,
    "w": 180.0, "west": 180.0,
    "sw": -135.0, "southwest": -135.0,
    "s": -90.0, "south": -90.0,
    "se": -45.0, "southeast": -45.0,
}


def route_points(waypoints: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    """保留至多八个有效航点，忽略过近的相邻点。"""
    raw_pts: list[tuple[float, float]] = []
    for item in waypoints or ():
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                fx, fy = float(item[0]), float(item[1])
            except (TypeError, ValueError):
                continue
            if math.isfinite(fx) and math.isfinite(fy):
                if not raw_pts or math.hypot(fx - raw_pts[-1][0], fy - raw_pts[-1][1]) >= 0.35:
                    raw_pts.append((fx, fy))
                if len(raw_pts) >= 8:
                    break
    return raw_pts


def route_orientation(
    look_at_xy: Sequence[float] | None, look_at_yaw_deg: float | None,
) -> tuple[list[float] | None, float | None]:
    look_xy_clean: list[float] | None = None
    if isinstance(look_at_xy, (list, tuple)) and len(look_at_xy) >= 2:
        try:
            lx, ly = float(look_at_xy[0]), float(look_at_xy[1])
            if math.isfinite(lx) and math.isfinite(ly):
                look_xy_clean = [round(lx, 3), round(ly, 3)]
        except (TypeError, ValueError):
            look_xy_clean = None
    look_yaw_clean: float | None = None
    if look_at_yaw_deg is not None:
        try:
            lyaw = float(look_at_yaw_deg)
            if math.isfinite(lyaw):
                look_yaw_clean = round(lyaw, 1)
        except (TypeError, ValueError):
            look_yaw_clean = None
    return look_xy_clean, look_yaw_clean


def resolve_route(
    raw_pts: list[tuple[float, float]], ng: Any, here_xy: tuple[float, float] | None, *, clamp: bool,
) -> tuple[list[tuple[float, float]], bool]:
    """依次尝试原位置、就近吸附、从上一可达点沿射线截断。"""
    safe_pts: list[tuple[float, float]] = []
    clamped_any = False
    if clamp and ng is not None and here_xy is not None:
        prev_pt = here_xy
        for pt in raw_pts:
            if ng.classify(pt) == "free_center":
                safe_pt = pt
            else:
                sn = ng.snap_to_center(pt, 1.4)
                if sn is not None:
                    safe_pt = ng.to_world(sn[0])
                    clamped_any = True
                else:
                    hit = clamp_ray_to_center(ng, prev_pt, pt, stop_on_gap=False)
                    if hit is not None:
                        safe_pt = hit[0]
                        clamped_any = True
                    else:
                        continue
            if not safe_pts or math.hypot(safe_pt[0] - safe_pts[-1][0], safe_pt[1] - safe_pts[-1][1]) >= 0.35:
                safe_pts.append((round(float(safe_pt[0]), 3), round(float(safe_pt[1]), 3)))
                prev_pt = safe_pts[-1]
    else:
        safe_pts = [(round(p[0], 3), round(p[1], 3)) for p in raw_pts]
    return safe_pts, clamped_any


@dataclass(frozen=True)
class RayTarget:
    xy: tuple[float, float]
    distance: float
    clamped: bool
    clamp_reason: str | None
    direction: str | None = None


def _unavailable(ng: Any, est: dict[str, Any]) -> dict[str, Any] | None:
    if ng is None or est.get("state") != "localized" or est.get("xy") is None:
        return {
            "ok": False,
            "reason": "no_map_yet" if ng is None else str(est.get("reason") or "not_localized"),
        }
    return None


def clamp_target(ng: Any, est: dict[str, Any], tx: float, ty: float) -> RayTarget | dict[str, Any]:
    """绝对目标允许越过中间缺口查找可达中心格。"""
    error = _unavailable(ng, est)
    if error:
        return error
    here = (float(est["xy"][0]), float(est["xy"][1]))
    hit = clamp_ray_to_center(ng, here, (tx, ty), stop_on_gap=False)
    if hit is None:
        if ng.snap_to_center(here, 0.5) is None:
            return {
                "ok": False, "reason": f"start_{ng.classify(here)}",
                "clamped": False,
                "requested_xy_m": [round(tx, 3), round(ty, 3)],
            }
        return {
            "ok": False, "reason": "no_reachable_point_toward_goal",
            "requested_xy_m": [round(tx, 3), round(ty, 3)],
        }
    return RayTarget(*hit)


def relative_target(
    ng: Any, est: dict[str, Any], direction: str | None, bearing_deg: float | None, req_d: float,
) -> RayTarget | dict[str, Any]:
    """相对推进在第一个缺口前停下，罗盘方位无需已知角色朝向。"""
    error = _unavailable(ng, est)
    if error:
        return error
    here = (float(est["xy"][0]), float(est["xy"][1]))
    th_raw = est.get("theta")
    theta = float(th_raw) if (th_raw is not None and math.isfinite(float(th_raw))) else None
    world_ang: float | None = None
    dir_label: str
    if direction is not None and str(direction).strip():
        key = str(direction).strip().lower()
        if key in _COMPASS_DIR_DEG:
            world_ang = math.radians(_COMPASS_DIR_DEG[key])
            dir_label = key.upper()
        elif key in _REL_DIR_DEG:
            if theta is None:
                return {"ok": False, "reason": "heading_unavailable"}
            world_ang = theta + math.radians(_REL_DIR_DEG[key])
            dir_label = key
        else:
            return {"ok": False, "reason": "invalid_direction", "direction": str(direction)}
    elif bearing_deg is not None:
        if theta is None:
            return {"ok": False, "reason": "heading_unavailable"}
        if not math.isfinite(float(bearing_deg)):
            return {"ok": False, "reason": "invalid_bearing"}
        world_ang = theta + math.radians(float(bearing_deg))
        dir_label = f"{float(bearing_deg):+.0f}deg"
    else:
        return {"ok": False, "reason": "direction_or_bearing_required"}
    assert world_ang is not None
    raw_target = (here[0] + math.cos(world_ang) * req_d, here[1] + math.sin(world_ang) * req_d)
    hit = clamp_ray_to_center(ng, here, raw_target, stop_on_gap=True)
    if hit is None:
        if ng.snap_to_center(here, 0.5) is None:
            return {
                "ok": False, "reason": f"start_{ng.classify(here)}",
                "direction": dir_label, "requested_dist_m": round(req_d, 2),
            }
        return {
            "ok": False, "reason": "blocked_in_direction",
            "direction": dir_label, "requested_dist_m": round(req_d, 2),
        }
    return RayTarget(*hit, direction=dir_label)


def select_follow_candidate(
    visible: Sequence[dict[str, Any]],
    *,
    target: str | None = None,
    locked_id: str | None = None,
    last_xy: tuple[float, float] | None = None,
) -> dict[str, Any] | None:
    cands = [p for p in visible if isinstance(p, dict)]
    if not cands:
        return None
    if locked_id:
        for p in cands:
            if str(p.get("id") or "") == locked_id:
                return p
    t_raw = str(target or "").strip()
    t_low = t_raw.lower()
    named = bool(t_low and t_low not in ("nearest", "auto", "any"))
    if named:
        if len(t_low) >= 2 and t_low[0] == "p" and t_low[1:].isdigit():
            idx = int(t_low[1:]) - 1
            if 0 <= idx < len(cands):
                return cands[idx]
        for p in cands:
            if str(p.get("id") or "").lower() == t_low or str(p.get("tag") or "").lower() == t_low:
                return p
        for p in cands:
            if t_low in str(p.get("tag") or "").lower() or t_low in str(p.get("id") or "").lower():
                return p
    # 识别编号变化时，只能在上次位置附近重锁指定玩家。自动跟随才允许回退到最近玩家。
    if last_xy is not None:
        closest = None
        best = math.inf
        for player in cands:
            xy = player.get("xy_m")
            if not isinstance(xy, (list, tuple)) or len(xy) < 2:
                continue
            distance = math.hypot(float(xy[0]) - last_xy[0], float(xy[1]) - last_xy[1])
            if distance <= 2.5 and distance < best:
                closest, best = player, distance
        if closest is not None:
            return closest
    if named:
        return None
    return min(
        cands,
        key=lambda p: (
            float(p["dist_m"]) if isinstance(p.get("dist_m"), (int, float)) else 999.0,
            abs(float(p.get("bearing_deg") or 0.0)),
        ),
    )


def standoff_goal_for_player(
    here: tuple[float, float],
    player_xy: tuple[float, float],
    stop_dist_m: float,
    ng: Any,
) -> tuple[float, float]:
    dx, dy = here[0] - player_xy[0], here[1] - player_xy[1]
    d = math.hypot(dx, dy)
    if d <= 1e-4:
        return here
    ux, uy = dx / d, dy / d
    gx = player_xy[0] + ux * stop_dist_m
    gy = player_xy[1] + uy * stop_dist_m
    if ng is not None and hasattr(ng, "classify") and hasattr(ng, "snap_to_center"):
        if ng.classify((gx, gy)) != "free":
            sn = ng.snap_to_center((gx, gy), 1.0)
            if sn is not None and hasattr(ng, "to_world"):
                wx, wy = ng.to_world(sn[0])
                return float(wx), float(wy)
    return float(gx), float(gy)
