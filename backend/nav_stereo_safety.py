"""双目走廊投影、近障、左右净空和地面判定。"""
from __future__ import annotations

import math

import numpy as np


CorridorCoords = tuple[np.ndarray, np.ndarray, np.ndarray]
SIDE_OUTER_M = 1.05


def side_corridor_mask(across: np.ndarray, center_half_w_m: float, *, left: bool,
                       outer_m: float = SIDE_OUTER_M) -> np.ndarray:
    """侧廊与中路重叠 4 厘米，内边界开、外边界闭，横向距离左正右负。"""
    inner = max(0.18, float(center_half_w_m) - 0.04)
    if left:
        return (across > inner) & (across <= outer_m)
    return (across < -inner) & (across >= -outer_m)


def corridor_coords(points_base: np.ndarray, r_ob: np.ndarray, cam_h: float,
                     scale: float) -> CorridorCoords | None:
    """同一帧的前向距离、横向距离（左正，世界米）和离地高度（追踪米）。"""
    if not len(points_base):
        return None
    fwd = np.array([r_ob[0, 0], r_ob[1, 0]], np.float32)
    n = float(np.hypot(*fwd))
    if n < 1e-6:
        return None
    fwd /= n
    q = points_base @ np.asarray(r_ob, np.float32).T
    along = (q[:, 0] * fwd[0] + q[:, 1] * fwd[1]) * scale
    across = (-q[:, 0] * fwd[1] + q[:, 1] * fwd[0]) * scale
    return along, across, q[:, 2] + cam_h


def sampled_corridor(points_base: np.ndarray, r_ob: np.ndarray, cam_h: float, scale: float,
                       coords: CorridorCoords | None = None) -> CorridorCoords | None:
    """净空和地面检测共用原来的抽稀规则。独立调用或非 float32 输入保留旧精度。"""
    step = 4 if len(points_base) > 4000 else 1
    if coords is not None and all(axis.dtype == np.float32 for axis in coords):
        along, across, h = coords
        return along[::step], across[::step], h[::step]
    return corridor_coords(np.asarray(points_base[::step], np.float32), r_ob, float(cam_h), float(scale))


def front_hits(
    coords: CorridorCoords, ahead_m: float, half_width_m: float, ground_tol_m: float, top_m: float,
) -> np.ndarray:
    """急停、遮挡复核和诊断使用相同的开区间。"""
    along, across, h = coords
    return (along > 0.0) & (along < ahead_m) & (np.abs(across) < half_width_m) & (h > ground_tol_m) & (h < top_m)


def near_obstacle(points_base: np.ndarray, r_ob: np.ndarray, *, cam_h: float, scale: float,
                  ahead_m: float, half_width_m: float, ground_tol_m: float, top_m: float,
                  min_pts: int, _coords: CorridorCoords | None = None) -> tuple[bool, int]:
    """当前双目帧里，正前方 ahead_m × 2·half_width_m（世界米）内的障碍点数。"""
    if not len(points_base):
        return False, 0
    coords = _coords or corridor_coords(points_base, r_ob, cam_h, scale)
    if coords is None:
        return False, 0
    hit = front_hits(coords, ahead_m, half_width_m, ground_tol_m, top_m)
    count = int(np.count_nonzero(hit))
    return count >= min_pts, count


def local_clearance(
    points_base: np.ndarray,
    r_ob: np.ndarray,
    *,
    cam_h: float,
    scale: float,
    ground_tol_m: float,
    top_m: float,
    max_range_m: float = 2.8,
    center_half_w_m: float = 0.35,
    side_outer_w_m: float = SIDE_OUTER_M,
    min_pts: int = 12,
    _coords: CorridorCoords | None = None,
) -> tuple[float, float, float]:
    """从单帧双目点云（1/4 抽稀，~0.4 ms）计算中/左/右三条前向走廊的最近障碍距离（世界米）。

    不依赖全局 SLAM 位姿，用于长距离航位漂移或回环跳变时做「提前渐变减速 + 往空旷侧轻柔绕偏」。
    """
    hi = float(max_range_m)
    if len(points_base) < min_pts:
        return hi, hi, hi
    coords = _coords or sampled_corridor(points_base, r_ob, cam_h, scale)
    if coords is None:
        return hi, hi, hi
    along, across, h = coords
    valid = (along > 0.02) & (along < hi) & (np.abs(across) <= side_outer_w_m) & (h > ground_tol_m) & (h < top_m)
    if np.count_nonzero(valid) < min_pts:
        return hi, hi, hi
    av = along[valid]
    cv_a = across[valid]
    # 抽稀后用下限阈值 5..min_pts 过滤单点飞噪
    req = max(5, min_pts // 2)
    c_pts = av[np.abs(cv_a) <= center_half_w_m]
    l_pts = av[side_corridor_mask(cv_a, center_half_w_m, left=True, outer_m=side_outer_w_m)]
    r_pts = av[side_corridor_mask(cv_a, center_half_w_m, left=False, outer_m=side_outer_w_m)]
    dc = float(np.percentile(c_pts, 8.0)) if len(c_pts) >= req else hi
    dl = float(np.percentile(l_pts, 8.0)) if len(l_pts) >= req else hi
    dr = float(np.percentile(r_pts, 8.0)) if len(r_pts) >= req else hi
    return dc, dl, dr


def forward_floor_safe(
    points_base: np.ndarray,
    r_ob: np.ndarray,
    *,
    cam_h: float,
    scale: float,
    ground_tol_m: float,
    min_ahead_m: float = 0.8,
    max_ahead_m: float = 2.4,
    half_width_m: float = 0.35,
    min_floor_pts: int = 80,
    drop_tol_m: float = 0.65,
    steep_drop_tol_m: float = 0.85,
    _coords: CorridorCoords | None = None,
) -> tuple[bool, int, int, bool]:
    """检测正前方走廊是否有连续平地以及是否存在明显陡降/悬崖。

    返回 ``(floor_ok, floor_n, drop_n, steep_drop)``：
    * ``floor_ok``：冷启动跨盲区前移的严格门控（需至少 ``min_floor_pts`` 个 ``|h| <= ground_tol_m`` 平地点，
      且 ``h < -drop_tol_m`` 的下陷点占比不超过 8%）。默认 fail-closed（空帧/虚空/悬崖/水池均返回 False）。
    * ``steep_drop``：常规巡航的保守急停门控（前方 ``[0.8, 2.0] m`` 内存在大量 ``h < -steep_drop_tol_m`` 陡降点
      且多于平地点，用于刹停在真正悬崖/深坑前；平地与 ~0.35 m 浅台阶/水池不误触发）。
    """
    if len(points_base) < 12 or not (math.isfinite(cam_h) and math.isfinite(scale) and scale > 0.0):
        return False, 0, 0, False
    coords = _coords or sampled_corridor(points_base, r_ob, cam_h, scale)
    if coords is None:
        return False, 0, 0, False
    along, across, h = coords
    corridor = (along >= min_ahead_m) & (along <= max_ahead_m) & (np.abs(across) <= half_width_m) & np.isfinite(h)
    if not bool(corridor.any()):
        return False, 0, 0, False
    hm = h[corridor]
    am = along[corridor]
    floor_n = int(np.count_nonzero(np.abs(hm) <= ground_tol_m))
    drop_n = int(np.count_nonzero(hm < -drop_tol_m))
    floor_ok = (floor_n >= min_floor_pts) and (drop_n <= max(15, int(0.08 * (floor_n + drop_n))))
    near_hm = hm[am <= min(max_ahead_m, 2.0)]
    steep_n = int(np.count_nonzero(near_hm < -steep_drop_tol_m))
    near_floor_n = int(np.count_nonzero(np.abs(near_hm) <= ground_tol_m))
    steep_drop = (steep_n >= min_floor_pts) and (steep_n > near_floor_n)
    return bool(floor_ok), floor_n, drop_n, bool(steep_drop)


def apply_mirror_limits(
    near: bool, count: int, clearance: tuple[float, float, float],
    mirror: tuple[float, float, float] | None, *, ahead_m: float, min_pts: int,
) -> tuple[bool, int, tuple[float, float, float]]:
    """已知玻璃不依赖当前点云。去除自身遮挡后也必须保留三条走廊的镜面约束。"""
    if mirror is None:
        return near, count, clearance
    limited = (min(clearance[0], mirror[0]), min(clearance[1], mirror[1]), min(clearance[2], mirror[2]))
    if mirror[0] < ahead_m:
        return True, max(count, min_pts), limited
    return near, count, limited
