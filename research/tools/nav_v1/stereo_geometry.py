# -*- coding: utf-8 -*-
"""双目 3D 几何感知模块（零 GPU 显存，复用 ``backend/nav_mapping.py`` 坐标系与 SGBM）。

坐标系约定（与 ``backend/nav_mapping.py:stereo_points`` 和 ``navmesh_recordings`` 逐字节对齐）：
- 相机局部 base 系 ``pts_cam``：``x`` 前、``y`` 左、``z`` 上（单位：追踪米；乘以 ``world_scale`` 得世界米）。
- 光学图像投影（相机局部系 → 左目像素 ``(u, v)``）：
    ``u = fx * (-y_cam / x_cam) + cx``
    ``v = fy * (-z_cam / x_cam) + cy``
- 去俯仰水平系 ``pts_lvl``（当相机抬头 ``pitch_up_deg > 0`` 时）：
    ``x_lvl =  x_cam * cos(p) - z_cam * sin(p)``
    ``y_lvl =  y_cam``
    ``z_lvl =  x_cam * sin(p) + z_cam * cos(p)``

输出两份几何结构给 System 1 控制器：
1. ``Target3D``：将 VLM 的 ``bbox_2d`` 核心区域（每边内缩 20% 去背景边）反投影到双目点云，
   取前景分位数（默认 p35）得到稳健的目标 3D 水平距离与方位（世界米）。
2. ``ClearanceProfile``：自动估计当前帧地面高度 ``z_floor``，切出障碍高度带 ``[0.18m, 1.85m]``，
   在 ``[-60°, +60°]`` 极坐标扇区上计算**含身体半径膨胀（VFH+）**的各方向净空距离（世界米）。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from .grounder import CameraIntrinsics


@dataclass(frozen=True)
class StereoGeometryConfig:
    """双目几何与极坐标避障参数（除显式注明外，均以世界米为单位）。"""

    world_scale: float = 0.755
    baseline_m: float = 0.126
    default_eye_height_m: float = 1.26
    max_range_track_m: float = 6.0
    # 0.38m 世界米下限：滤掉 SGBM <=0.30m 近场边界构造性伪影（见 backend/nav_mapping.py）
    min_valid_dist_m: float = 0.38
    # bbox 核心内缩比例（0.20 = 每边缩 20%，保留中心 60%×60% 去背景污染）
    bbox_inner_shrink: float = 0.20
    # 前景深度分位数：椅子/画架镂空时背景墙会拉远均值，p35 锁在物体本体表面
    target_depth_percentile: float = 35.0
    min_target_points: int = 12
    # 障碍高度带（相对本帧估计地面 z_floor，世界米）
    obstacle_min_height_m: float = 0.18
    obstacle_max_height_m: float = 1.85
    # 极坐标扇区网格（CCW 左正右负）
    sector_min_deg: float = -60.0
    sector_max_deg: float = 60.0
    sector_step_deg: float = 10.0
    # 身体碰撞膨胀半径 + 安全余量（世界米）
    body_radius_m: float = 0.30
    # 单个扇区至少需要多少个障碍点才算有效遮挡（滤掉 SGBM 孤立飞点）
    min_obstacle_points_per_sector: int = 15
    # 无障碍时报告的最大可见净空（世界米）
    clear_horizon_m: float = 4.0


@dataclass(frozen=True)
class Target3D:
    """目标在水平系中的 3D 估计（世界米）。"""

    valid: bool
    dist_m: float | None        # 水平平面距离 hypot(x_lvl, y_lvl)
    x_fwd_m: float | None       # 正前距离（世界米）
    y_left_m: float | None      # 正左距离（世界米）
    z_height_m: float | None    # 相对地面的高度（世界米，若 floor 已知）
    bearing_ccw_deg: float | None
    point_count: int
    reason: str = "ok"


@dataclass(frozen=True)
class ClearanceProfile:
    """以自身为中心的极坐标净空分布（世界米，CCW 左正右负）。"""

    angles_deg: tuple[float, ...]       # 候选朝向角（-60, -50, ..., +60）
    raw_dist_m: tuple[float, ...]       # 各扇区原始最近障碍距
    inflated_dist_m: tuple[float, ...]  # 考虑 body_radius 膨胀后的可直行净空
    front_clear_m: float                # 正前 [-15°, +15°] 最小膨胀净空
    left_clear_m: float                 # 左侧 [+20°, +55°] 平均膨胀净空
    right_clear_m: float                # 右侧 [-55°, -20°] 平均膨胀净空
    floor_z_world_m: float              # 本帧估计地面高度（相对相机，世界米，通常 ~-1.26）
    obstacle_point_count: int
    total_point_count: int


def depitch_points(
    pts_cam: np.ndarray,
    pitch_up_deg: float = 0.0,
    roll_ccw_deg: float = 0.0,
) -> np.ndarray:
    """将相机局部 base 系点云 ``(N, 3)`` [x前, y左, z上] 旋回水平车体系。"""
    if len(pts_cam) == 0:
        return pts_cam.astype(np.float32, copy=False)
    pts = np.asarray(pts_cam, dtype=np.float32)
    if abs(pitch_up_deg) < 1e-4 and abs(roll_ccw_deg) < 1e-4:
        return pts
    out = pts.copy()
    if abs(roll_ccw_deg) >= 1e-4:
        r = math.radians(roll_ccw_deg)
        cr, sr = math.cos(r), math.sin(r)
        y, z = out[:, 1].copy(), out[:, 2].copy()
        out[:, 1] = y * cr - z * sr
        out[:, 2] = y * sr + z * cr
    if abs(pitch_up_deg) >= 1e-4:
        p = math.radians(pitch_up_deg)
        cp, sp = math.cos(p), math.sin(p)
        x, z = out[:, 0].copy(), out[:, 2].copy()
        out[:, 0] = x * cp - z * sp
        out[:, 2] = x * sp + z * cp
    return out


def compute_stereo_points_sgbm(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    intrinsics: CameraIntrinsics,
    cfg: StereoGeometryConfig | None = None,
    matcher: Any = None,
    step: int = 2,
) -> np.ndarray:
    """调用仓库既有 ``backend/nav_mapping`` 的 SGBM 算双目点云（追踪米，相机局部 base 系）。

    额外剔除视差饱和带 ``d >= nd - 2``：SGBM 在 ``nd`` 上界饱和时会把近场/弱纹理区域塌成一张
    固定 0.30m 假墙，剔除后与 LAS2 录制点云一致。
    """
    c = cfg or StereoGeometryConfig()
    from backend.nav_mapping import disparity_range_px, make_sgbm, stereo_disparity, stereo_points

    l_gray = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY) if left_rgb.ndim == 3 else left_rgb
    r_gray = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2GRAY) if right_rgb.ndim == 3 else right_rgb
    nd = disparity_range_px(intrinsics.fx)
    if matcher is None:
        matcher = make_sgbm(nd)
    disp = stereo_disparity(l_gray, r_gray, matcher)
    # 剔除 SGBM 上界饱和伪影（d >= nd - 2）
    disp[disp >= float(nd - 2)] = 0.0
    return stereo_points(
        l_gray,
        r_gray,
        fx=intrinsics.fx,
        cx=intrinsics.cx,
        cy=intrinsics.cy,
        baseline_m=c.baseline_m,
        max_range_m=c.max_range_track_m,
        step=step,
        matcher=matcher,
        disp=disp,
    )


def estimate_floor_z_world(
    pts_lvl_world: np.ndarray,
    default_eye_height_m: float = 1.26,
) -> float:
    """估计水平系下的地面高度 ``z_floor``（相对相机，负值，单位世界米）。

    用与 ``nav_mapping._ground_offset`` 相同的思想：在 ``[-eye-0.45, -eye+0.35]`` 窗口内做 4cm
    直方图平滑取众数；若地面点稀疏（例如贴墙抬头），安全退回 ``-default_eye_height_m``。
    """
    fallback = -abs(float(default_eye_height_m))
    if len(pts_lvl_world) < 80:
        return fallback
    r_xy = np.hypot(pts_lvl_world[:, 0], pts_lvl_world[:, 1])
    z = pts_lvl_world[:, 2]
    lo, hi = fallback - 0.45, fallback + 0.35
    sel = (z >= lo) & (z <= hi) & (r_xy >= 0.4) & (r_xy <= 4.5)
    if int(np.count_nonzero(sel)) < 80:
        return fallback
    zs = z[sel]
    bin_w = 0.04
    nbins = int(math.ceil((hi - lo) / bin_w)) + 1
    idx = np.clip(((zs - lo) / bin_w).astype(np.int64), 0, nbins - 1)
    hist = np.bincount(idx, minlength=nbins).astype(np.float64)
    smooth = np.convolve(hist, np.ones(3), mode="same")
    peak = int(np.argmax(smooth))
    if smooth[peak] < 40.0:
        return fallback
    return float(lo + (peak + 0.5) * bin_w)


def project_bbox_to_3d(
    bbox_norm: tuple[float, float, float, float] | None,
    pts_cam_track: np.ndarray,
    intrinsics: CameraIntrinsics,
    cfg: StereoGeometryConfig | None = None,
    *,
    pitch_up_deg: float = 0.0,
    roll_ccw_deg: float = 0.0,
    floor_z_world_m: float | None = None,
) -> Target3D:
    """将归一化 ``bbox_2d (0..1000)`` 投影进双目 3D 点云，估计目标的世界米距离与坐标。"""
    c = cfg or StereoGeometryConfig()
    if bbox_norm is None or len(pts_cam_track) == 0:
        return Target3D(False, None, None, None, None, None, 0, "no_bbox_or_points")

    x1n, y1n, x2n, y2n = bbox_norm
    bw = x2n - x1n
    bh = y2n - y1n
    # 收缩框保留核心前景（若框本身很小则只缩 10%，保证足够点数）
    shrink = c.bbox_inner_shrink if min(bw, bh) >= 50.0 else 0.10
    ix1, iy1 = intrinsics.norm_to_pixel(x1n + bw * shrink, y1n + bh * shrink)
    ix2, iy2 = intrinsics.norm_to_pixel(x2n - bw * shrink, y2n - bh * shrink)

    pts_cam = np.asarray(pts_cam_track, dtype=np.float32)
    x_c = pts_cam[:, 0]
    y_c = pts_cam[:, 1]
    z_c = pts_cam[:, 2]
    valid_x = x_c > (c.min_valid_dist_m / max(1e-3, c.world_scale))
    if not np.any(valid_x):
        return Target3D(False, None, None, None, None, None, 0, "no_valid_depth")

    pts_v = pts_cam[valid_x]
    inv_x = 1.0 / pts_v[:, 0]
    u = intrinsics.fx * (-pts_v[:, 1] * inv_x) + intrinsics.cx
    v = intrinsics.fy * (-pts_v[:, 2] * inv_x) + intrinsics.cy

    in_core = (u >= ix1) & (u <= ix2) & (v >= iy1) & (v <= iy2)
    cnt = int(np.count_nonzero(in_core))
    if cnt < c.min_target_points:
        # 核心框点数不足（细杆/远小目标）→ 放宽到完整框再试一次
        fx1, fy1 = intrinsics.norm_to_pixel(x1n, y1n)
        fx2, fy2 = intrinsics.norm_to_pixel(x2n, y2n)
        in_core = (u >= fx1) & (u <= fx2) & (v >= fy1) & (v <= fy2)
        cnt = int(np.count_nonzero(in_core))
        if cnt < c.min_target_points:
            return Target3D(False, None, None, None, None, None, cnt, "too_few_stereo_points")

    sel_cam = pts_v[in_core]
    sel_lvl_w = depitch_points(sel_cam, pitch_up_deg, roll_ccw_deg) * float(c.world_scale)
    r_xy = np.hypot(sel_lvl_w[:, 0], sel_lvl_w[:, 1])
    # 剔除极端近距双目伪影
    good = r_xy >= c.min_valid_dist_m
    if int(np.count_nonzero(good)) < c.min_target_points:
        return Target3D(False, None, None, None, None, None, int(np.count_nonzero(good)), "too_close_noise")
    sel_lvl_w = sel_lvl_w[good]
    r_xy = r_xy[good]

    # 取前景簇：围绕 p35 的 ±0.35m 窄带内取中位数，抗背景墙穿透又抗单点噪点
    r_ref = float(np.percentile(r_xy, c.target_depth_percentile))
    band = np.abs(r_xy - r_ref) <= 0.35
    cluster = sel_lvl_w[band] if int(np.count_nonzero(band)) >= 5 else sel_lvl_w

    x_m = float(np.median(cluster[:, 0]))
    y_m = float(np.median(cluster[:, 1]))
    z_m = float(np.median(cluster[:, 2]))
    dist_m = math.hypot(x_m, y_m)
    bearing_deg = math.degrees(math.atan2(y_m, max(1e-4, x_m)))
    z_h = (z_m - floor_z_world_m) if floor_z_world_m is not None else None
    return Target3D(
        valid=True,
        dist_m=dist_m,
        x_fwd_m=x_m,
        y_left_m=y_m,
        z_height_m=z_h,
        bearing_ccw_deg=bearing_deg,
        point_count=int(len(cluster)),
        reason="ok",
    )


def compute_clearance_profile(
    pts_cam_track: np.ndarray,
    cfg: StereoGeometryConfig | None = None,
    *,
    pitch_up_deg: float = 0.0,
    roll_ccw_deg: float = 0.0,
    eye_height_m: float | None = None,
    exclude_target: Target3D | None = None,
    target_exclude_radius_m: float = 0.45,
) -> ClearanceProfile:
    """从双目 3D 点云计算去俯仰、含身体半径膨胀（VFH+）的极坐标障碍净空分布。

    若提供 ``exclude_target``，则目标本体位置附近且不近于 ``dist_m - 0.35m`` 的点被视作目标自身，
    避免临近目标时把目标自己当成障碍物绕开。
    """
    c = cfg or StereoGeometryConfig()
    n_sec = int(round((c.sector_max_deg - c.sector_min_deg) / c.sector_step_deg)) + 1
    angles = tuple(round(c.sector_min_deg + i * c.sector_step_deg, 2) for i in range(n_sec))
    eye_h = float(eye_height_m) if eye_height_m is not None else c.default_eye_height_m

    if len(pts_cam_track) == 0:
        inf_arr = tuple(c.clear_horizon_m for _ in angles)
        return ClearanceProfile(
            angles_deg=angles,
            raw_dist_m=inf_arr,
            inflated_dist_m=inf_arr,
            front_clear_m=c.clear_horizon_m,
            left_clear_m=c.clear_horizon_m,
            right_clear_m=c.clear_horizon_m,
            floor_z_world_m=-eye_h,
            obstacle_point_count=0,
            total_point_count=0,
        )

    pts_lvl_w = depitch_points(pts_cam_track, pitch_up_deg, roll_ccw_deg) * float(c.world_scale)
    floor_z = estimate_floor_z_world(pts_lvl_w, default_eye_height_m=eye_h)

    h = pts_lvl_w[:, 2] - floor_z
    x = pts_lvl_w[:, 0]
    y = pts_lvl_w[:, 1]
    r = np.hypot(x, y)

    obs_mask = (
        (x > 0.05)
        & (r >= c.min_valid_dist_m)
        & (r <= c.clear_horizon_m)
        & (h >= c.obstacle_min_height_m)
        & (h <= c.obstacle_max_height_m)
    )
    obs = pts_lvl_w[obs_mask]

    # 排除目标本体区域（仅排除靠近目标且不在目标前方的点，目标前面挡路的障碍仍保留！）
    if exclude_target is not None and exclude_target.valid and exclude_target.x_fwd_m is not None and len(obs):
        tx = exclude_target.x_fwd_m
        ty = exclude_target.y_left_m or 0.0
        td = exclude_target.dist_m or math.hypot(tx, ty)
        d_to_target = np.hypot(obs[:, 0] - tx, obs[:, 1] - ty)
        obs_r = np.hypot(obs[:, 0], obs[:, 1])
        is_target_body = (d_to_target <= target_exclude_radius_m) & (obs_r >= max(0.30, td - 0.35))
        obs = obs[~is_target_body]

    obs_cnt = int(len(obs))
    if obs_cnt == 0:
        inf_arr = tuple(c.clear_horizon_m for _ in angles)
        return ClearanceProfile(
            angles_deg=angles,
            raw_dist_m=inf_arr,
            inflated_dist_m=inf_arr,
            front_clear_m=c.clear_horizon_m,
            left_clear_m=c.clear_horizon_m,
            right_clear_m=c.clear_horizon_m,
            floor_z_world_m=floor_z,
            obstacle_point_count=0,
            total_point_count=int(len(pts_lvl_w)),
        )

    # 先按 0.08m 平面体素去重降采样，加速后续向量化射线膨胀（60k 点 → ~1k 平面障碍格，<0.5ms）
    gx = np.floor(obs[:, 0] / 0.08).astype(np.int32)
    gy = np.floor(obs[:, 1] / 0.08).astype(np.int32)
    keys = (gx.astype(np.int64) << 20) ^ (gy.astype(np.int64) + (1 << 19))
    u_keys, first_idx, inv_idx, counts = np.unique(
        keys, return_index=True, return_inverse=True, return_counts=True
    )
    # 同时检查每个 8cm 柱子的垂直厚度 z_span：实体障碍至少有一定高度跨度（>=0.05m），
    # 而 SGBM 水平重复纹理误匹配往往塌在单条扫描线上（z_span≈0.00~0.01m）。
    z_min_cell = np.full(len(u_keys), np.inf, dtype=np.float32)
    z_max_cell = np.full(len(u_keys), -np.inf, dtype=np.float32)
    np.minimum.at(z_min_cell, inv_idx, obs[:, 2])
    np.maximum.at(z_max_cell, inv_idx, obs[:, 2])
    z_span = z_max_cell - z_min_cell
    keep_cells = (counts >= 5) & (z_span >= 0.05)
    if not np.any(keep_cells):
        inf_arr = tuple(c.clear_horizon_m for _ in angles)
        return ClearanceProfile(
            angles_deg=angles,
            raw_dist_m=inf_arr,
            inflated_dist_m=inf_arr,
            front_clear_m=c.clear_horizon_m,
            left_clear_m=c.clear_horizon_m,
            right_clear_m=c.clear_horizon_m,
            floor_z_world_m=floor_z,
            obstacle_point_count=obs_cnt,
            total_point_count=int(len(pts_lvl_w)),
        )
    obs_x_raw = obs[:, 0]
    obs_y_raw = obs[:, 1]
    obs_r_raw = np.hypot(obs_x_raw, obs_y_raw)
    obs_ang_deg = np.degrees(np.arctan2(obs_y_raw, obs_x_raw))

    # 1) 原始扇区距离（半宽 = step/2）
    half_w = c.sector_step_deg * 0.5
    raw_list: list[float] = []
    for a in angles:
        m = np.abs(obs_ang_deg - a) <= half_w
        if int(np.count_nonzero(m)) >= c.min_obstacle_points_per_sector:
            raw_list.append(float(np.percentile(obs_r_raw[m], 5)))
        else:
            raw_list.append(c.clear_horizon_m)

    # 2) 身体半径膨胀净空（对每条候选射线 θ，检查垂直距 ≤ body_radius 的去重障碍格）
    cell_idx = first_idx[keep_cells]
    cx_cells = obs_x_raw[cell_idx]
    cy_cells = obs_y_raw[cell_idx]
    cell_w = counts[keep_cells]

    inflated_list: list[float] = []
    r_body = float(c.body_radius_m)
    for a in angles:
        rad = math.radians(a)
        ca, sa = math.cos(rad), math.sin(rad)
        # 沿射线方向投影 proj（前向距离）与垂距 perp（横向距离）
        proj = cx_cells * ca + cy_cells * sa
        perp = np.abs(-cx_cells * sa + cy_cells * ca)
        hit = (proj > 0.05) & (perp <= r_body)
        if not np.any(hit):
            inflated_list.append(c.clear_horizon_m)
        else:
            # 要求命中的体素总点数 ≥ min_obstacle_points_per_sector，防极稀疏噪点误刹
            if int(cell_w[hit].sum()) < c.min_obstacle_points_per_sector:
                inflated_list.append(c.clear_horizon_m)
            else:
                # 扣除身体半径：能安全前行的净距离 = 障碍前向投影 - body_radius
                min_proj = float(np.percentile(proj[hit], 5))
                inflated_list.append(max(0.0, min_proj - r_body * 0.5))

    front_vals = [d for a, d in zip(angles, inflated_list) if abs(a) <= 15.0]
    left_vals = [d for a, d in zip(angles, inflated_list) if 20.0 <= a <= 55.0]
    right_vals = [d for a, d in zip(angles, inflated_list) if -55.0 <= a <= -20.0]

    return ClearanceProfile(
        angles_deg=angles,
        raw_dist_m=tuple(round(v, 3) for v in raw_list),
        inflated_dist_m=tuple(round(v, 3) for v in inflated_list),
        front_clear_m=round(min(front_vals) if front_vals else c.clear_horizon_m, 3),
        left_clear_m=round(sum(left_vals) / len(left_vals) if left_vals else c.clear_horizon_m, 3),
        right_clear_m=round(sum(right_vals) / len(right_vals) if right_vals else c.clear_horizon_m, 3),
        floor_z_world_m=round(floor_z, 3),
        obstacle_point_count=obs_cnt,
        total_point_count=int(len(pts_lvl_w)),
    )
