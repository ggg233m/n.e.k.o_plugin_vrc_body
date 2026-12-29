# -*- coding: utf-8 -*-
"""在线导航的镜面几何计算，输入为已发布的镜面线段。"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from .nav_follow import wrap as _wrap
from .nav_stereo_safety import SIDE_OUTER_M, side_corridor_mask


def _mirror_segments(
    mirrors: Sequence[dict[str, Any]],
) -> Iterator[tuple[dict[str, Any], float, float, float, float]]:
    """只统一端点解析，各调用方按自己的距离单位和容差做裁剪。"""
    for m in mirrors:
        a = m.get("a_xy")
        b = m.get("b_xy")
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) >= 2 and len(b) >= 2):
            continue
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        yield m, ax, ay, bx, by


def clip_points_behind_mirrors(
    points_base: np.ndarray,
    origin_xy_world: tuple[float, float],
    r_ob: np.ndarray,
    *,
    scale: float,
    mirrors: Sequence[dict[str, Any]],
    behind_margin_m: float = 0.06,
    lateral_pad_m: float = 0.08,
) -> tuple[np.ndarray, int]:
    """剔除光线穿过已知镜面线段落入镜背面的双目虚像点，防止建图凿出“镜后幻影房”。

    无镜面时 O(1) 零拷贝直通；对台面/洗手台上方的高位镜（``z_lo > 0.25``）按光线交点高度门控，
    保留镜子下方真实台面点云。
    """
    if not mirrors or len(points_base) == 0:
        return points_base, 0
    ox, oy = float(origin_xy_world[0]), float(origin_xy_world[1])
    if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(scale) and scale > 0.0):
        return points_base, 0
    r_arr = np.asarray(r_ob, dtype=np.float32)
    q = np.asarray(points_base, dtype=np.float32) @ r_arr.T
    dx = q[:, 0] * float(scale)
    dy = q[:, 1] * float(scale)
    dz = q[:, 2] * float(scale)
    dist_xy = np.hypot(dx, dy)
    clipped = np.zeros(len(points_base), dtype=bool)
    margin = max(0.01, float(behind_margin_m))
    for m, ax, ay, bx, by in _mirror_segments(mirrors):
        sx, sy = bx - ax, by - ay
        seg_len = math.hypot(sx, sy)
        if seg_len < 0.2:
            continue
        cx_m, cy_m = 0.5 * (ax + bx), 0.5 * (ay + by)
        if math.hypot(cx_m - ox, cy_m - oy) > 12.0 + 0.5 * seg_len:
            continue
        qx, qy = ax - ox, ay - oy
        denom = dx * sy - dy * sx
        valid_d = np.abs(denom) > 1e-7
        if not bool(valid_d.any()):
            continue
        inv_d = np.where(valid_d, 1.0 / np.where(valid_d, denom, 1.0), 0.0)
        t = (qx * sy - qy * sx) * inv_d
        u = (qx * dy - qy * dx) * inv_d
        pad_u = float(lateral_pad_m) / max(seg_len, 0.4)
        hit = valid_d & (t > 0.0) & (u >= -pad_u) & (u <= 1.0 + pad_u) & (((1.0 - t) * dist_xy) > margin)
        zr = m.get("z_range")
        if bool(hit.any()) and isinstance(zr, (list, tuple)) and len(zr) >= 2:
            z_lo, z_hi = float(zr[0]), float(zr[1])
            if math.isfinite(z_lo) and math.isfinite(z_hi) and z_lo > 0.25:
                z_hit = t * dz
                hit &= (z_hit >= (z_lo - 0.15)) & (z_hit <= (z_hi + 0.20))
        if bool(hit.any()):
            clipped |= hit
    n_clip = int(np.count_nonzero(clipped))
    if n_clip == 0:
        return points_base, 0
    return points_base[~clipped], n_clip


def mirror_corridor_clearance(
    origin_xy_world: tuple[float, float],
    yaw_rad: float,
    mirrors: Sequence[dict[str, Any]],
    *,
    max_range_m: float = 2.8,
    center_half_w_m: float = 0.35,
    side_outer_w_m: float = SIDE_OUTER_M,
) -> tuple[float, float, float]:
    """把已知镜面玻璃线段按 ``local_clearance`` 同口径投影到前向中/左/右三条走廊，防止面向镜子贴脸撞玻璃。"""
    hi = float(max_range_m)
    if not mirrors:
        return hi, hi, hi
    ox, oy = float(origin_xy_world[0]), float(origin_xy_world[1])
    if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(yaw_rad)):
        return hi, hi, hi
    fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
    dc, dl, dr = hi, hi, hi
    for m, ax, ay, bx, by in _mirror_segments(mirrors):
        seg_len = math.hypot(bx - ax, by - ay)
        if seg_len < 0.2:
            continue
        cx_m, cy_m = 0.5 * (ax + bx), 0.5 * (ay + by)
        if math.hypot(cx_m - ox, cy_m - oy) > hi + 0.5 * seg_len + 0.5:
            continue
        n_samp = max(6, min(96, int(math.ceil(seg_len / 0.08)) + 1))
        us = np.linspace(0.0, 1.0, n_samp, dtype=np.float32)
        px = (ax + us * (bx - ax)) - ox
        py = (ay + us * (by - ay)) - oy
        along = px * fx + py * fy
        across = -px * fy + py * fx
        in_r = (along > 0.05) & (along < hi) & (np.abs(across) <= side_outer_w_m)
        if not bool(in_r.any()):
            continue
        av, cv_a = along[in_r], across[in_r]
        cm = np.abs(cv_a) <= center_half_w_m
        if bool(cm.any()):
            dc = min(dc, float(av[cm].min()))
        lm = side_corridor_mask(cv_a, center_half_w_m, left=True, outer_m=side_outer_w_m)
        if bool(lm.any()):
            dl = min(dl, float(av[lm].min()))
        rm = side_corridor_mask(cv_a, center_half_w_m, left=False, outer_m=side_outer_w_m)
        if bool(rm.any()):
            dr = min(dr, float(av[rm].min()))
    return dc, dl, dr


def mirror_view_coverage(
    origin_xy_world: tuple[float, float],
    yaw_rad: float,
    mirrors: Sequence[dict[str, Any]],
    *,
    fov_h_deg: float = 102.45,
    max_dist_m: float = 2.2,
) -> tuple[float, float | None]:
    """估计近距镜面在当前水平视场中的占比（0..1）与最近镜距，用于近贴照镜时屏蔽污染回环的反射 ORB 特征。"""
    if not mirrors:
        return 0.0, None
    ox, oy = float(origin_xy_world[0]), float(origin_xy_world[1])
    if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(yaw_rad)):
        return 0.0, None
    half_fov = 0.5 * math.radians(max(20.0, float(fov_h_deg)))
    intervals: list[tuple[float, float]] = []
    min_d: float | None = None
    for m, ax, ay, bx, by in _mirror_segments(mirrors):
        sx, sy = bx - ax, by - ay
        l2 = sx * sx + sy * sy
        if l2 < 0.04:
            continue
        proj = max(0.0, min(1.0, ((ox - ax) * sx + (oy - ay) * sy) / l2))
        px, py = ax + proj * sx, ay + proj * sy
        d_seg = math.hypot(ox - px, oy - py)
        if d_seg > max_dist_m:
            continue
        # 抽样镜面线段在相机前方的水平视角区间
        n_samp = max(5, min(33, int(math.ceil(math.sqrt(l2) / 0.15)) + 1))
        angs: list[float] = []
        for i in range(n_samp):
            u = i / float(n_samp - 1)
            mx, my = ax + u * sx, ay + u * sy
            rel = _wrap(math.atan2(my - oy, mx - ox) - yaw_rad)
            if abs(rel) <= half_fov:
                angs.append(rel)
        if len(angs) >= 2:
            lo_a, hi_a = max(-half_fov, min(angs)), min(half_fov, max(angs))
            if hi_a > lo_a:
                intervals.append((lo_a, hi_a))
                min_d = d_seg if min_d is None else min(min_d, d_seg)
    if not intervals:
        return 0.0, None
    intervals.sort()
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for lo_a, hi_a in intervals[1:]:
        if lo_a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi_a)
        else:
            merged.append([lo_a, hi_a])
    cov = sum(hi_a - lo_a for lo_a, hi_a in merged) / max(1e-6, 2.0 * half_fov)
    return min(1.0, max(0.0, cov)), min_d


def _mirror_intersections(
    mirrors: Sequence[dict[str, Any]], ox: float, oy: float,
    dx: float, dy: float, lateral_pad_m: float,
) -> Iterator[tuple[dict[str, Any], float]]:
    """返回沿给定向量的交点参数 t。只有单位方向向量对应的 t 才是距离。"""
    for m, ax, ay, bx, by in _mirror_segments(mirrors):
        sx, sy = bx - ax, by - ay
        seg_len = math.hypot(sx, sy)
        if seg_len < 0.2:
            continue
        denom = dx * sy - dy * sx
        if abs(denom) <= 1e-8:
            continue
        qx, qy = ax - ox, ay - oy
        t = (qx * sy - qy * sx) / denom
        u = (qx * dy - qy * dx) / denom
        pad_u = float(lateral_pad_m) / max(seg_len, 0.4)
        if -pad_u <= u <= 1.0 + pad_u:
            yield m, t


def point_behind_mirror(
    origin_xy_world: tuple[float, float],
    target_xy_world: tuple[float, float],
    mirrors: Sequence[dict[str, Any]],
    *,
    behind_margin_m: float = 0.08,
    lateral_pad_m: float = 0.08,
) -> bool:
    """判断 2D 目标点是否位于从 ``origin_xy_world`` 望去某块镜面的背面（即镜中虚像/倒影）。"""
    if not mirrors:
        return False
    ox, oy = float(origin_xy_world[0]), float(origin_xy_world[1])
    tx, ty = float(target_xy_world[0]), float(target_xy_world[1])
    dx, dy = tx - ox, ty - oy
    dist = math.hypot(dx, dy)
    if dist <= behind_margin_m or not math.isfinite(dist):
        return False
    for _, t in _mirror_intersections(mirrors, ox, oy, dx, dy, lateral_pad_m):
        if t > 0.0 and ((1.0 - t) * dist) > behind_margin_m:
            return True
    return False


def ray_hits_mirror(
    origin_xy_world: tuple[float, float],
    ray_yaw_rad: float,
    mirrors: Sequence[dict[str, Any]],
    *,
    max_range_m: float = 6.5,
    lateral_pad_m: float = 0.08,
) -> tuple[dict[str, Any], float] | None:
    """从 ``origin_xy_world`` 沿 ``ray_yaw_rad`` 发射 2D 射线，返回最近命中的镜面及距离（米）。"""
    if not mirrors:
        return None
    ox, oy = float(origin_xy_world[0]), float(origin_xy_world[1])
    dx, dy = math.cos(ray_yaw_rad), math.sin(ray_yaw_rad)
    best: tuple[dict[str, Any], float] | None = None
    for m, t in _mirror_intersections(mirrors, ox, oy, dx, dy, lateral_pad_m):
        if 0.05 < t <= float(max_range_m):
            if best is None or t < best[1]:
                best = (m, float(t))
    return best


def is_mirror_reflection(
    mirrors: Sequence[dict[str, Any]], est: dict[str, Any],
    intrinsics: tuple[float, float, float, int, int] | None, *,
    xy_m: Sequence[float] | None, bbox_norm: Sequence[float] | None,
    bearing_deg: float | None, range_source: str | None, fov_h_deg: float,
) -> bool:
    """已知三维位置时依据镜面前后关系判断，否则用视线和投影框复核。"""
    if est.get("state") != "localized" or est.get("xy") is None:
        return False
    here = (float(est["xy"][0]), float(est["xy"][1]))
    if isinstance(xy_m, (list, tuple)) and len(xy_m) >= 2:
        try:
            tx, ty = float(xy_m[0]), float(xy_m[1])
        except (TypeError, ValueError):
            return False
        if math.isfinite(tx) and math.isfinite(ty):
            return point_behind_mirror(here, (tx, ty), mirrors)
    # 无 3D 坐标（通常因为镜后虚像点已被裁剪而回落到 bbox_angle）：检查视线是否命中镜面且框落在镜面投影内
    th_raw = est.get("theta")
    if th_raw is None or not math.isfinite(float(th_raw)):
        return False
    theta = float(th_raw)
    b_deg: float | None = None
    if isinstance(bearing_deg, (int, float)) and math.isfinite(float(bearing_deg)):
        b_deg = float(bearing_deg)
    elif isinstance(bbox_norm, (list, tuple)) and len(bbox_norm) >= 4:
        cx_n = 0.5 * (float(bbox_norm[0]) + float(bbox_norm[2]))
        b_deg = (0.5 - cx_n) * float(fov_h_deg)
    if b_deg is None:
        return False
    hit = ray_hits_mirror(here, theta + math.radians(b_deg), mirrors, max_range_m=6.5)
    if hit is None:
        return False
    m, d_hit = hit
    # 若可投影镜面 3D 角点到当前画面，进一步核对人物框中心是否真落在镜面矩形内
    c8 = m.get("corners_8")
    if (
        isinstance(bbox_norm, (list, tuple)) and len(bbox_norm) >= 4
        and isinstance(c8, list) and len(c8) >= 4
        and intrinsics is not None
    ):
        fx, cx_i, cy_i, w_i, h_i = intrinsics
        if w_i > 0 and h_i > 0 and fx > 1.0:
            ct, st_v = math.cos(theta), math.sin(theta)
            us_n: list[float] = []
            vs_n: list[float] = []
            for pt3 in c8:
                if len(pt3) < 3:
                    continue
                dx_w = float(pt3[0]) - here[0]
                dy_w = float(pt3[1]) - here[1]
                xc = ct * dx_w + st_v * dy_w
                if xc <= 0.15:
                    continue
                yc = -st_v * dx_w + ct * dy_w
                zc = float(pt3[2])
                us_n.append((fx * (-yc / xc) + cx_i) / float(w_i))
                vs_n.append((fx * (-zc / xc) + cy_i) / float(h_i))
            if len(us_n) >= 2:
                bcx = 0.5 * (float(bbox_norm[0]) + float(bbox_norm[2]))
                bcy = 0.5 * (float(bbox_norm[1]) + float(bbox_norm[3]))
                in_u = (min(us_n) - 0.05) <= bcx <= (max(us_n) + 0.05)
                in_v = (min(vs_n) - 0.06) <= bcy <= (max(vs_n) + 0.06)
                return bool(in_u and in_v)
    return bool(d_hit <= 6.0 and range_source in (None, "bbox_angle"))
