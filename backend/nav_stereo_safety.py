"""双目图像校验、走廊投影、近障、左右净空和地面判定。"""
from __future__ import annotations

import math
import zlib
from typing import Any

import cv2
import numpy as np


# 关键帧左右目一致性门控（4 竖条 top-2 归一化互相关，仅拦截关键帧入图，不阻断近距避障与 _stereo_at）。
_LR_CONSIST_MIN_NCC = 0.55


def stereo_lr_consistent(
    left: Any,
    right: Any,
    *,
    min_ncc: float = _LR_CONSIST_MIN_NCC,
) -> tuple[bool, float]:
    """快速检测左右灰度目是否属于同一物理帧（返回 ``(ok, top2_ncc)``）。

    在 ``160×90`` 缩略图上取 4 条竖向条带，沿极线物理视差范围 ``d ∈ [-2, +20]``（步长 2，
    对应 ``1080×606`` 约 ``[-13.5, +135]`` px）计算归一化互相关，取第 2 高分 ``top2_ncc``。
    - 既能拦截镜像撕裂/残留眼（如首帧偏角 ~40°）与整眼完全遮挡（``top2_ncc ≈ 0``），
    - 也能放过单眼 30%–50% 局部遮挡（至少 2 条未遮挡竖条仍高相关）。
    - 小于 ``120×64`` 的单测桩或双眼同时纯平/全黑帧默认放行，避免误杀。
    """
    if left is None or right is None:
        return False, 0.0
    l_arr = np.asarray(left)
    r_arr = np.asarray(right)
    if l_arr.ndim != 2 or r_arr.ndim != 2 or l_arr.shape != r_arr.shape:
        return False, 0.0
    if l_arr.dtype.kind == "f" and not np.all(np.isfinite(l_arr)):
        return False, 0.0
    if r_arr.dtype.kind == "f" and not np.all(np.isfinite(r_arr)):
        return False, 0.0
    h, w = int(l_arr.shape[0]), int(l_arr.shape[1])
    if h < 64 or w < 120:
        return True, 1.0
    s_l = cv2.resize(l_arr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)
    s_r = cv2.resize(r_arr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)
    if not (np.all(np.isfinite(s_l)) and np.all(np.isfinite(s_r))):
        return False, 0.0
    if float(s_l.std()) < 6.0 and float(s_r.std()) < 6.0:
        return True, 1.0
    scores: list[float] = []
    for qi in range(4):
        x0 = 22 + qi * 30
        x1 = x0 + 28
        q_l = s_l[10:80, x0:x1]
        z_l = q_l - float(q_l.mean())
        n_l = float(np.linalg.norm(z_l))
        if n_l < 1e-3:
            scores.append(0.0)
            continue
        best = -1.0
        for d in range(-2, 21, 2):
            q_r = s_r[10:80, x0 - d : x1 - d]
            z_r = q_r - float(q_r.mean())
            n_r = float(np.linalg.norm(z_r))
            v = 0.0 if n_r < 1e-3 else float(np.sum(z_l * z_r)) / (n_l * n_r)
            if v > best:
                best = v
        scores.append(max(-1.0, min(1.0, best)))
    scores.sort(reverse=True)
    top2 = float(scores[1])
    return (top2 >= float(min_ncc)), top2


StereoFingerprint = tuple[tuple[int, int], int, int]


def stereo_frame_fingerprint(left: Any, right: Any) -> StereoFingerprint | None:
    """轻量双目灰度帧指纹 ``(shape, crc_left, crc_right)``；单测小图或纯平帧返回 ``None``（不做冻帧去重）。

    用于拦截 SteamVR 异步重投影期间镜像纹理连续返回字节完全一致的冻帧（如 20261219_022103
    中 ``kf 492==493==494`` 在 ``ft_ts`` 仍递增时被贴到相距 1.36 m 的三个位姿上）。
    """
    if left is None or right is None:
        return None
    l_arr = np.asarray(left)
    r_arr = np.asarray(right)
    if l_arr.ndim != 2 or r_arr.ndim != 2 or l_arr.shape != r_arr.shape:
        return None
    h, w = int(l_arr.shape[0]), int(l_arr.shape[1])
    if h < 64 or w < 120:
        return None
    sl = np.ascontiguousarray(l_arr[::2, ::2])
    sr = np.ascontiguousarray(r_arr[::2, ::2])
    if float(sl.std()) < 6.0 and float(sr.std()) < 6.0:
        return None
    return ((h, w), zlib.crc32(sl) & 0xFFFFFFFF, zlib.crc32(sr) & 0xFFFFFFFF)


def gray_pair(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SGBM、关键帧校验和特征提取需要灰度，LAS2 普通帧直接保留 RGB。"""
    if left.ndim == 2:
        return left, right
    return cv2.cvtColor(left, cv2.COLOR_RGB2GRAY), cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)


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


def forward_void_cutoff(
    points_base: np.ndarray,
    r_ob: np.ndarray,
    *,
    cam_h: float,
    scale: float,
    ground_tol_m: float,
    obst_top_m: float = 2.0,
    near_min_m: float = 0.8,
    near_max_m: float = 1.55,
    far_min_m: float = 1.65,
    far_max_m: float = 2.55,
    half_width_m: float = 0.35,
    min_near_floor_pts: int = 30,
    max_far_floor_pts: int = 3,
    max_obst_pts: int = 6,
    _coords: CorridorCoords | None = None,
) -> bool:
    """检测“虚空型悬崖”的地面突然截断：近端可见稳定纹理平地，但中远端平地骤降归零且无墙遮挡。

    仅当近段 ``[near_min_m, near_max_m]`` 已稳定观测到 ``>= min_near_floor_pts`` 个平地点
    （说明地面在视野内且具备足够纹理，排除纯色光滑地面/抬头视野盲区），同时远段
    ``[far_min_m, far_max_m]`` 几乎没有平地点且整个走廊没有实体墙遮挡时才返回 ``True``。
    """
    if len(points_base) < 12 or not (math.isfinite(cam_h) and math.isfinite(scale) and scale > 0.0):
        return False
    coords = _coords or sampled_corridor(points_base, r_ob, cam_h, scale)
    if coords is None:
        return False
    along, across, h = coords
    in_w = (np.abs(across) <= half_width_m) & np.isfinite(h)
    near_strip = in_w & (along >= near_min_m) & (along <= near_max_m)
    near_floor_n = int(np.count_nonzero(np.abs(h[near_strip]) <= ground_tol_m))
    if near_floor_n < min_near_floor_pts:
        return False
    far_strip = in_w & (along >= far_min_m) & (along <= far_max_m)
    far_floor_n = int(np.count_nonzero(np.abs(h[far_strip]) <= ground_tol_m))
    if far_floor_n > max_far_floor_pts:
        return False
    full_strip = in_w & (along >= near_min_m) & (along <= far_max_m)
    hf = h[full_strip]
    obst_n = int(np.count_nonzero((hf > ground_tol_m) & (hf < obst_top_m)))
    return obst_n <= max_obst_pts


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
