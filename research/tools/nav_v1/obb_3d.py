# -*- coding: utf-8 -*-
"""Quest 风格 3D 旋转包围盒（OBB）反投影线框可视化与离线缓存 Demo（v3）。

纯几何核心已下沉至 ``backend/nav_obb.py``（零 ``research/`` 依赖）；本模块保留线框绘制与缓存复跑 CLI，
并原样重导出所有几何符号以保持测试与调用方兼容。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.nav_grid import FREE, OCC, NavGrid
from backend.nav_obb import (  # noqa: F401 - re-exported for callers & tests
    OBB3D,
    PinholeIntrinsics,
    _angle_diff_mod90_deg,
    _box_corners_from_rect,
    _fit_2d_obb,
    _fit_vertical_plane_ransac,
    _lvl_to_map_points,
    _obb_pair_3d_metrics,
    _poly_overlap_and_gap,
    _project_lvl_points_to_image,
    _rect_area,
    _voxel_downsample,
    canonical_label_family,
    classify_hazard_level,
    classify_obb_mode,
    compute_global_manhattan_rad,
    depitch_points,
    detect_stereo_tear,
    estimate_floor_z_world,
    estimate_local_manhattan_yaw,
    estimate_wide_floor_z_world,
    extract_frame_obbs,
    extract_obb_3d_for_frame,
    merge_map_obbs,
)
from research.tools.nav_v1.grounder import CameraIntrinsics
from research.tools.nav_v1.replay import NavmeshRecording, RecordingFrame, make_contact_sheet
from research.tools.nav_v1.semantic_map import build_slam_grid


_CUBE_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),  # 底面
    (4, 5), (5, 6), (6, 7), (7, 4),  # 顶面
    (0, 4), (1, 5), (2, 6), (3, 7),  # 四根立柱
)


def draw_obb_wireframe_on_rgb(
    bgr: np.ndarray,
    obb: OBB3D,
    intrinsics_scaled: CameraIntrinsics,
    color_bgr: tuple[int, int, int],
    label: str,
    *,
    pitch_up_deg: float = 0.0,
    placed_labels: list[tuple[int, int, int, int]] | None = None,
) -> None:
    """将 3D OBB 的 8 个顶点与 12 条棱线反投影画到 RGB 图上（Quest 风格 3D 线框）。"""
    c8 = np.asarray(obb.corners_8, dtype=np.float32)
    uv, valid = _project_lvl_points_to_image(c8, intrinsics_scaled, pitch_up_deg=pitch_up_deg)
    if int(np.count_nonzero(valid)) < 4:
        return

    if all(valid[i] for i in range(4)):
        poly = uv[:4].astype(np.int32)
        h, w = bgr.shape[:2]
        if np.all(np.abs(poly[:, 0]) < w * 2) and np.all(np.abs(poly[:, 1]) < h * 2):
            ov = bgr.copy()
            cv2.fillConvexPoly(ov, poly, color_bgr)
            cv2.addWeighted(ov, 0.14, bgr, 0.86, 0, bgr)

    for i, j in _CUBE_EDGES:
        if not (valid[i] and valid[j]):
            continue
        p1 = (int(round(uv[i, 0])), int(round(uv[i, 1])))
        p2 = (int(round(uv[j, 0])), int(round(uv[j, 1])))
        thick = 2 if (i >= 4 or j >= 4) else 1
        cv2.line(bgr, p1, p2, color_bgr, thick, cv2.LINE_AA)

    top_vis = [uv[i] for i in range(4, 8) if valid[i]]
    if top_vis:
        l, w, h_m = obb.size_lwh
        txt = f"{label} ({l:.1f}x{w:.1f}x{h_m:.1f}m)"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        tx = int(np.clip(np.mean([p[0] for p in top_vis]) - tw * 0.5, 4, bgr.shape[1] - tw - 6))
        ty0 = int(np.clip(np.min([p[1] for p in top_vis]) - 5, th + 24, bgr.shape[0] - 6))
        ty = ty0
        if placed_labels is not None:
            for shift in (0, -13, 13, -26, 26, -39, 39, -52):
                cy = int(np.clip(ty0 + shift, th + 24, bgr.shape[0] - 6))
                bx0, by0, bx1, by1 = tx - 2, cy - th - 2, tx + tw + 2, cy + 2
                if not any(not (bx1 < px0 or bx0 > px1 or by1 < py0 or by0 > py1) for px0, py0, px1, py1 in placed_labels):
                    ty = cy
                    placed_labels.append((bx0, by0, bx1, by1))
                    break
        cv2.putText(bgr, txt, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (10, 12, 16), 2, cv2.LINE_AA)
        cv2.putText(bgr, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color_bgr, 1, cv2.LINE_AA)


def _draw_dashed_line(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_px: int = 6,
    gap_px: int = 4,
) -> None:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    # 极端越界线段先用 OpenCV 裁剪到图像外扩 1 倍框内，避免循环百万次
    h, w = img.shape[:2]
    ok, c1, c2 = cv2.clipLine((-w, -h, w * 3, h * 3), p1, p2)
    if not ok:
        return
    dx = c2[0] - c1[0]
    dy = c2[1] - c1[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    step = dash_px + gap_px
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        e = min(dist, pos + dash_px)
        a = (int(round(c1[0] + ux * pos)), int(round(c1[1] + uy * pos)))
        b = (int(round(c1[0] + ux * e)), int(round(c1[1] + uy * e)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        pos += step


def draw_map_obb_reprojection(
    bgr: np.ndarray,
    corners_8_map_world: list[list[float]],
    T_cam_map: np.ndarray,
    world_scale: float,
    intrinsics_scaled: CameraIntrinsics,
    color_bgr: tuple[int, int, int],
    *,
    label: str | None = None,
    max_dist_m: float = 8.0,
) -> bool:
    """将地图系 3D OBB 回投到当前关键帧图像上（细虚线，表示「地图已固化、非本帧新建」）。"""
    c8_map = np.asarray(corners_8_map_world, dtype=np.float64).reshape(8, 3)
    R = T_cam_map[:3, :3]
    t = T_cam_map[:3, 3]
    c8_cam = ((c8_map / float(world_scale)) - t[None, :]) @ R * float(world_scale)
    ctr = c8_cam.mean(axis=0)
    dist = float(np.hypot(ctr[0], ctr[1]))
    if ctr[0] <= 0.35 or dist > max_dist_m:
        return False

    x = c8_cam[:, 0]
    valid = x > 0.25
    if int(np.count_nonzero(valid)) < 4:
        return False
    u = np.full(8, -9999.0, dtype=np.float64)
    v = np.full(8, -9999.0, dtype=np.float64)
    u[valid] = intrinsics_scaled.fx * (-c8_cam[valid, 1] / x[valid]) + intrinsics_scaled.cx
    v[valid] = intrinsics_scaled.fy * (-c8_cam[valid, 2] / x[valid]) + intrinsics_scaled.cy
    h, w = bgr.shape[:2]
    # 至少有 1 个顶点落在画面内，避免把视野外实体乱画进来
    in_view = valid & (u >= -12) & (u <= w + 12) & (v >= -12) & (v <= h + 12)
    if not np.any(in_view):
        return False

    for i, j in _CUBE_EDGES:
        if not (valid[i] and valid[j]):
            continue
        p1 = (int(round(u[i])), int(round(v[i])))
        p2 = (int(round(u[j])), int(round(v[j])))
        _draw_dashed_line(bgr, p1, p2, color_bgr, thickness=1, dash_px=5, gap_px=4)

    if label:
        vis_idx = [i for i in range(4, 8) if in_view[i]] or [i for i in range(8) if in_view[i]]
        tx = int(np.clip(np.mean([u[i] for i in vis_idx]) - 28, 4, w - 120))
        ty = int(np.clip(np.min([v[i] for i in vis_idx]) - 4, 24, h - 6))
        cv2.putText(bgr, label, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (8, 10, 14), 2, cv2.LINE_AA)
        cv2.putText(bgr, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color_bgr, 1, cv2.LINE_AA)
    return True




def fuse_local_neighbor_points(
    rec: NavmeshRecording,
    poses: dict[int, np.ndarray],
    target_kf: int,
    target_frame: RecordingFrame,
    *,
    kf_radius: int = 12,
    kf_step: int = 2,
    max_cam_dist_world_m: float = 2.6,
    max_point_range_world_m: float = 5.5,
) -> tuple[np.ndarray, float | None]:
    """将前后 ``±kf_radius`` 帧内干净邻帧的 LAS2 点云变换到当前帧水平系，同时返回邻帧中位地面高。"""
    ws = rec.world_scale
    T_k = poses[target_kf]
    T_k_inv = np.linalg.inv(T_k)
    p_k = T_k[:3, 3] * ws

    curr_lvl = depitch_points(target_frame.pts_cam_track * ws, target_frame.pitch_up_deg)
    chunks: list[np.ndarray] = [_voxel_downsample(curr_lvl, 0.04)]
    nbr_floors: list[float] = []

    kf_set = set(rec.kf_indices)
    for dk in range(-kf_radius, kf_radius + 1, kf_step):
        if dk == 0:
            continue
        jk = target_kf + dk
        if jk not in kf_set or jk not in poses:
            continue
        T_j = poses[jk]
        if float(np.linalg.norm(T_j[:3, 3] * ws - p_k)) > max_cam_dist_world_m:
            continue
        z_j = np.load(rec.kf_dir / f"{jk:06d}.npz", allow_pickle=True)
        pts_j_tr = np.asarray(z_j["pts"], dtype=np.float32)
        if len(pts_j_tr) < 100:
            continue
        R_j = T_j[:3, :3]
        pitch_j = math.degrees(math.asin(max(-1.0, min(1.0, float(R_j[2, 0])))))
        lvl_j = depitch_points(pts_j_tr * ws, pitch_j)
        torn_j, z_j_floor, _ = detect_stereo_tear(lvl_j, rec.eye_height_m)
        if torn_j:
            continue
        nbr_floors.append(z_j_floor)
        # 仅保留邻帧 4.5m 内高精点，再变到 target_kf 相机系 → 水平系
        rj = np.hypot(pts_j_tr[:, 0] * ws, pts_j_tr[:, 1] * ws)
        keep_j = (pts_j_tr[:, 0] * ws >= 0.40) & (rj <= 4.5)
        if not np.any(keep_j):
            continue
        pj = pts_j_tr[keep_j]
        T_rel = T_k_inv @ T_j
        pts_in_k_cam = ((pj.astype(np.float64) @ T_rel[:3, :3].T) + T_rel[:3, 3][None, :]).astype(np.float32) * ws
        pts_in_k_lvl = depitch_points(pts_in_k_cam, target_frame.pitch_up_deg)
        rk = np.hypot(pts_in_k_lvl[:, 0], pts_in_k_lvl[:, 1])
        pts_in_k_lvl = pts_in_k_lvl[rk <= max_point_range_world_m]
        if len(pts_in_k_lvl) > 0:
            chunks.append(_voxel_downsample(pts_in_k_lvl, 0.04))

    fused = _voxel_downsample(np.vstack(chunks), 0.04) if len(chunks) > 1 else chunks[0]
    med_floor = float(np.median(nbr_floors)) if len(nbr_floors) >= 2 else None
    return fused, med_floor


def run_cached_obb_demo(
    rec_dir: str | Path,
    cache_dir: str | Path,
    *,
    end_kf: int | None = None,
    grid_step_kf: int = 2,
) -> dict[str, Any]:
    """零 API 费用：读取已有 ``vlm_cache.json``，运行 v2 精准 3D OBB 流水线并输出线框图与 2D 占地地图。"""
    rec = NavmeshRecording(rec_dir)
    cdir = Path(cache_dir)
    vlm_cache = json.loads((cdir / "vlm_cache.json").read_text("utf-8"))
    selected_kfs = sorted(int(k) for k in vlm_cache.keys())

    grid, poses, traj_xy = build_slam_grid(rec, step_kf=grid_step_kf, end_kf=end_kf)
    ws = rec.world_scale

    cat_colors = {
        "hazard_zone": (55, 65, 245),   # 红（硬危险禁行区：水池/悬崖/岩障）
        "soft_ground": (105, 175, 115), # 淡绿（软装饰地面：草坪/地毯，不封死路径）
        "mirror": (245, 220, 40),       # 亮青（镜子）
        "portal": (235, 95, 215),       # 紫（传送门）
        "doorway": (55, 225, 110),      # 绿（门洞）
        "furniture": (35, 165, 255),    # 橙黄（家具：桌/凳/架/柜/画架）
        "prop": (225, 230, 55),         # 青黄（道具：书/瓶/盆栽/花瓶/拖把）
        "decor": (250, 155, 90),        # 天蓝（挂画/大窗/装饰）
    }

    def _entity_color(category: str, hazard_level: str) -> tuple[int, int, int]:
        if hazard_level == "hard":
            return cat_colors["hazard_zone"]
        if hazard_level == "soft":
            return cat_colors["soft_ground"]
        return cat_colors.get(category, (35, 165, 255))

    # Pass 1：预加载关键帧并从全部干净帧中估计离群剔除后的全局房间曼哈顿主轴（抑制 kf=0228 这类单帧斜墙离群）
    loaded_frames: dict[int, RecordingFrame] = {}
    pre_samples: list[tuple[float, float]] = []
    for k in selected_kfs:
        fr = rec.load_frame(k, stereo_source="npz")
        loaded_frames[k] = fr
        lvl = depitch_points(fr.pts_cam_track * ws, fr.pitch_up_deg)
        torn, z_wide, _ = detect_stereo_tear(lvl, fr.eye_height_m)
        if torn:
            continue
        myaw, mconf = estimate_local_manhattan_yaw(lvl, z_wide)
        if myaw is not None and mconf >= 0.45:
            pre_samples.append(((math.degrees(myaw) + fr.yaw_ccw_deg) % 90.0, float(mconf)))
    map_manh_rad, map_manh_conf = compute_global_manhattan_rad(pre_samples, min_r_vec=0.55, trim_deg=15.0)

    wf_panels: list[np.ndarray] = []
    panel_meta: list[dict[str, Any]] = []
    map_obbs: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    torn_kfs: list[int] = []

    for k in selected_kfs:
        frame = loaded_frames[k]
        T = poses[k]
        lms = vlm_cache[str(k)]["landmarks"]

        fused_lvl, nbr_floor_z = fuse_local_neighbor_points(rec, poses, k, frame)
        g_local_yaw = (
            (map_manh_rad - math.radians(frame.yaw_ccw_deg)) % (math.pi / 2.0)
            if map_manh_rad is not None
            else None
        )
        accepted, rej_k, fmeta = extract_frame_obbs(
            lms,
            frame.pts_cam_track,
            frame.intrinsics,
            world_scale=ws,
            pitch_up_deg=frame.pitch_up_deg,
            default_eye_height_m=frame.eye_height_m,
            fused_lvl_world=fused_lvl,
            neighbor_floor_z=nbr_floor_z,
            global_manhattan_yaw_rad=g_local_yaw,
            global_manhattan_conf=map_manh_conf,
        )
        for r in rej_k:
            rejected.append({"kf_id": k, **r})

        base_bgr = cv2.cvtColor(cv2.resize(frame.left_rgb, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        panel = base_bgr.copy()
        intr_s = frame.intrinsics.scaled(640, 360)

        if fmeta["stereo_torn"]:
            torn_kfs.append(k)
            cv2.rectangle(panel, (0, 0), (640, 26), (30, 20, 140), -1)
            cv2.putText(
                panel,
                f"kf={k:04d} [SKIPPED: {fmeta['tear_reason']}]",
                (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 235, 235),
                1,
                cv2.LINE_AA,
            )
            wf_panels.append(panel)
            panel_meta.append({"kf_id": k, "torn": True, "panel": panel})
            continue

        local_draws: list[tuple[OBB3D, tuple[int, int, int], str]] = []
        placed_wf: list[tuple[int, int, int, int]] = []
        # 先画地面薄片，再画墙面，最后画前景实心家具
        for lm, obb, clean_pts_lvl in accepted:
            lbl = str(lm["label"])
            cat = str(lm.get("category") or "prop")
            haz, blk = classify_hazard_level(lbl, cat)
            col = _entity_color(cat, haz)
            draw_obb_wireframe_on_rgb(
                panel, obb, intr_s, col, lbl, pitch_up_deg=frame.pitch_up_deg, placed_labels=placed_wf
            )
            local_draws.append((obb, col, lbl))

            bx1, by1, bx2, by2 = (float(v) for v in lm["bbox_2d"])
            clipped = (bx1 <= 12.0) or (bx2 >= 988.0) or (by1 <= 12.0) or (by2 >= 988.0)
            cam_dist = max(0.6, math.hypot(obb.center_xyz[0], obb.center_xyz[1]))
            q_score = float(obb.coverage_ratio) * (0.72 if clipped else 1.25) / cam_dist

            c8_map = _lvl_to_map_points(np.asarray(obb.corners_8), T, ws, frame.pitch_up_deg)
            pts_map = _lvl_to_map_points(clean_pts_lvl, T, ws, frame.pitch_up_deg)
            fp_map = c8_map[:4, :2]
            map_obbs.append(
                {
                    "kf_id": k,
                    "label": lbl,
                    "canonical_family": canonical_label_family(lbl),
                    "category": cat,
                    "hazard_level": haz,
                    "blocks_nav": blk,
                    "navigable": (not blk),
                    "fit_mode": obb.fit_mode,
                    "size_lwh": obb.size_lwh,
                    "coverage": obb.coverage_ratio,
                    "quality_score": round(q_score, 4),
                    "clipped": clipped,
                    "cam_dist_m": round(cam_dist, 3),
                    "center_map_world": [round(float(v), 3) for v in c8_map.mean(axis=0)],
                    "footprint_map_world": [[round(float(x), 3), round(float(y), 3)] for x, y in fp_map],
                    "corners_8_map_world": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in c8_map],
                    "_pts_map": pts_map,
                }
            )

        manh_txt = f"  wall={fmeta['manhattan_deg']:.0f}deg({fmeta['manhattan_conf']:.2f})" if fmeta["manhattan_deg"] is not None else ""
        cv2.rectangle(panel, (0, 0), (430, 22), (16, 18, 24), -1)
        cv2.putText(
            panel,
            f"kf={k:04d}  3D-OBB={len(accepted)}/{len(lms)}{manh_txt}",
            (6, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (235, 242, 255),
            1,
            cv2.LINE_AA,
        )
        wf_panels.append(panel)
        panel_meta.append(
            {
                "kf_id": k,
                "torn": False,
                "base_bgr": base_bgr,
                "T": T,
                "intr_s": intr_s,
                "pitch": frame.pitch_up_deg,
                "local_draws": local_draws,
            }
        )

    # 凝聚式 3D 去重与防漂移拉胖合并（保留最优单视角紧凑尺寸 + 温和中心平滑）
    merged = merge_map_obbs(map_obbs, map_manh_rad=map_manh_rad, map_manh_conf=map_manh_conf)

    # 生成整屋回投视图（Quest 风格：虚线 = 地图其它关键帧已固化实体，实线 = 本帧新建实体）
    global_panels: list[np.ndarray] = []
    for pm in panel_meta:
        if pm["torn"]:
            global_panels.append(pm["panel"].copy())
            continue
        k = pm["kf_id"]
        gpan = pm["base_bgr"].copy()
        reproj_n = 0
        for m in merged:
            if k in m["kf_ids"]:
                continue
            # 远距离软草坪虚线不回投，避免地板线过密遮挡家具
            if m.get("hazard_level") == "soft":
                continue
            base_col = _entity_color(m["category"], m.get("hazard_level", "none"))
            muted = (int(base_col[0] * 0.60 + 68), int(base_col[1] * 0.60 + 68), int(base_col[2] * 0.60 + 68))
            reproj_lbl = m["label"] if len(merged) <= 22 else None
            drawn = draw_map_obb_reprojection(
                gpan,
                m["corners_8_map_world"],
                pm["T"],
                ws,
                pm["intr_s"],
                muted,
                label=reproj_lbl,
                max_dist_m=7.0,
            )
            if drawn:
                reproj_n += 1
        placed_g: list[tuple[int, int, int, int]] = []
        for obb, col, lbl in pm["local_draws"]:
            draw_obb_wireframe_on_rgb(gpan, obb, pm["intr_s"], col, lbl, pitch_up_deg=pm["pitch"], placed_labels=placed_g)
        cv2.rectangle(gpan, (0, 0), (470, 22), (16, 18, 24), -1)
        cv2.putText(
            gpan,
            f"kf={k:04d}  new(solid)={len(pm['local_draws'])}  map(dashed)={reproj_n}",
            (6, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (235, 242, 255),
            1,
            cv2.LINE_AA,
        )
        global_panels.append(gpan)

    # 渲染 2D SLAM 地图上的旋转矩形 OBB 占地
    g = grid.grid
    h, w = g.shape
    scale = max(4, min(9, int(920 / max(h, w, 1))))
    img = np.full((h, w, 3), (32, 35, 42), dtype=np.uint8)
    img[g == FREE] = (210, 215, 222)
    img[g == OCC] = (38, 42, 58)
    canvas = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    def world_to_px(xw: float, yw: float) -> tuple[int, int]:
        r, c = grid.to_cell((xw, yw))
        return int((c + 0.5) * scale), int((r + 0.5) * scale)

    if len(traj_xy) >= 2:
        pts_px = np.array([world_to_px(x * ws, y * ws) for x, y in traj_xy], dtype=np.int32)
        cv2.polylines(canvas, [pts_px], False, (175, 145, 40), 2, cv2.LINE_AA)

    # 先画地面薄片（低透明度），再画墙面，最后画实心家具（高亮），避免草坪大块盖住家具
    layer_ord = {"floor_patch": 0, "wall_plane": 1, "solid_obb": 2}
    draw_order = sorted(merged, key=lambda m: (layer_ord.get(m["fit_mode"], 2), -len(m["kf_ids"])))
    for m in draw_order:
        col = _entity_color(m["category"], m.get("hazard_level", "none"))
        poly = np.array([world_to_px(x, y) for x, y in m["footprint_map_world"]], dtype=np.int32)
        alpha = 0.14 if m.get("hazard_level") == "soft" else (0.30 if m["fit_mode"] == "floor_patch" else 0.42)
        border_w = 1 if m["fit_mode"] == "floor_patch" else 2
        ov = canvas.copy()
        cv2.fillConvexPoly(ov, poly, col)
        cv2.addWeighted(ov, alpha, canvas, 1.0 - alpha, 0, canvas)
        cv2.polylines(canvas, [poly], True, col, border_w, cv2.LINE_AA)

    # 优先标注多视角融合的家具/门窗/危险区，找不到不重叠空位则省略（完整清单见 JSON）
    font_sc = 0.34 if len(merged) > 20 else 0.42
    placed_boxes: list[tuple[int, int, int, int]] = []
    label_pri = sorted(
        merged,
        key=lambda m: (
            0 if m["category"] in ("doorway", "mirror", "portal") else (1 if m["category"] == "furniture" else 2),
            -len(m["kf_ids"]),
            -float(m["size_lwh"][0]),
        ),
    )
    labels_drawn = 0
    for m in label_pri:
        cx, cy = world_to_px(m["center_map_world"][0], m["center_map_world"][1])
        l, wd, _ = m["size_lwh"]
        tag = f"#{m['entity_id']} {m['label']}"
        if len(merged) <= 25:
            tag += f" {l:.1f}x{wd:.1f}m"
        if len(m["kf_ids"]) >= 2:
            tag += f" x{len(m['kf_ids'])}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 1)
        chosen: tuple[int, int] | None = None
        for dx, dy in ((5, 4), (5, -10), (5, 18), (-tw - 5, 4), (-tw - 5, -10), (5, -24), (5, 32), (-tw - 5, 18)):
            cand_x = max(6, min(canvas.shape[1] - tw - 8, cx + dx))
            cand_y = max(th + 6, min(canvas.shape[0] - 6, cy + dy))
            bx0, by0, bx1, by1 = cand_x - 2, cand_y - th - 2, cand_x + tw + 2, cand_y + 2
            if not any(not (bx1 < px0 or bx0 > px1 or by1 < py0 or by0 > py1) for px0, py0, px1, py1 in placed_boxes):
                chosen = (cand_x, cand_y)
                placed_boxes.append((bx0, by0, bx1, by1))
                break
        if chosen is None:
            continue
        tx, ty = chosen
        cv2.putText(canvas, tag, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, font_sc, (10, 12, 16), 2, cv2.LINE_AA)
        cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_sc, (245, 248, 255), 1, cv2.LINE_AA)
        labels_drawn += 1

    bar = np.full((32, canvas.shape[1], 3), (20, 24, 32), dtype=np.uint8)
    cv2.putText(
        bar,
        f"{rec.rec_dir.name} | v3 3D OBB ({len(merged)} entities, {labels_drawn} labeled, {len(torn_kfs)} torn skipped, {len(rejected)} rejected)",
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (235, 240, 250),
        1,
        cv2.LINE_AA,
    )
    legend = np.full((26, canvas.shape[1], 3), (20, 24, 32), dtype=np.uint8)
    lx = 10
    for cname in ("doorway", "furniture", "prop", "decor", "hazard_zone", "soft_ground", "mirror", "portal"):
        cc = cat_colors[cname]
        cv2.rectangle(legend, (lx, 7), (lx + 12, 19), cc, -1)
        cv2.putText(legend, cname, (lx + 17, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 228, 240), 1, cv2.LINE_AA)
        lx += 24 + len(cname) * 7 + 12
    map_out = np.vstack([bar, canvas, legend])

    sheet_cols = 4 if len(wf_panels) > 8 else 2
    cv2.imwrite(str(cdir / "quest_3d_wireframe.jpg"), make_contact_sheet(wf_panels, cols=sheet_cols), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(cdir / "quest_3d_wireframe_global.jpg"), make_contact_sheet(global_panels, cols=sheet_cols), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(cdir / "semantic_obb_map_2d.png"), map_out)

    clean_merged = [{k: v for k, v in m.items() if not k.startswith("_")} for m in merged]
    summary = {
        "recording": rec.rec_dir.name,
        "entities": len(clean_merged),
        "multi_view_fused": sum(1 for m in clean_merged if len(m["kf_ids"]) >= 2),
        "torn_keyframes_skipped": torn_kfs,
        "map_manhattan_deg": round(math.degrees(map_manh_rad), 1) if map_manh_rad is not None else None,
        "rejected_occluded_or_far": len(rejected),
        "rejected_samples": rejected,
    }
    (cdir / "semantic_obb.json").write_text(
        json.dumps({"summary": summary, "entities": clean_merged}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="零费用复跑缓存生成 v2 校准版 Quest 风格 3D OBB 线框与 2D 占地地图")
    ap.add_argument("--rec", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--end-kf", type=int, default=None)
    ap.add_argument("--grid-step-kf", type=int, default=2)
    args = ap.parse_args(argv)
    run_cached_obb_demo(args.rec, args.cache_dir, end_kf=args.end_kf, grid_step_kf=args.grid_step_kf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
