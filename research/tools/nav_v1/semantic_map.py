# -*- coding: utf-8 -*-
"""关键帧锚定 3D 语义地标建图原型（Keyframe-Anchored Semantic Landmarks on Existing SLAM）。

核心思想：
1. 直接复用 ``backend/nav_mapping.py:KeyframeGridMapper`` + ``navmesh_recordings`` 的 ``T_map`` 建出真实 2D 占据栅格；
2. 稀疏挑选 6~10 个视角互补的关键帧（按位移 ≥2.0m 或转角 ≥50° 抽帧），调用 ``.env`` 中的强云端 VLM
   一次性标出每帧的静态地标、功能区与危险地形（如传送池/玻璃/悬崖），并返回归一化 ``bbox_2d (0..1000)``；
3. 将每个 ``bbox_2d`` 核心前景反投影到当帧双目点云，得到**关键帧局部相机系** 3D 坐标 ``local_xyz_cam_track``
   （不写死全局坐标，未来回环挪动 ``T_map[kf_id]`` 时自动随关键帧平移旋转，不与墙体错位）；
4. 投影到地图系 ``p_map = T_map[:3,:3] @ local_xyz_cam_track + T_map[:3,3]``，做多视角同名聚类并量出
   跨视角一致性误差（验证现有 SLAM 精度是否足够当语义地标底座）；
5. 在真实 ``NavGrid`` 上直接跑 A* 路径规划到固化出来的语义地标，输出 2D 语义栅格总览图与标注关键帧拼图。

用法：
    .venv\\Scripts\\python.exe -m research.tools.nav_v1.semantic_map `
        --rec navmesh_recordings\\20261031_001200 --max-kfs 8 --out .tmp\\nav_v1_semmap\\paint
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.nav_grid import FREE, OCC, UNK, NavGrid
from backend.nav_mapping import KeyframeGridMapper, MapperConfig
from research.tools.label_g6_vlm import _post_json, resolve_config
from research.tools.nav_v1.grounder import CameraIntrinsics, encode_rgb_jpeg_data_url
from research.tools.nav_v1.replay import NavmeshRecording, make_contact_sheet


def build_semantic_system_prompt(max_landmarks: int = 12, *, dimmed_far: bool = False) -> str:
    """构造云端 VLM 语义建图系统提示词（支持动态上限与近景深度引导）。"""
    dim_rule = (
        "6. Distant pixels beyond ~4.8m are softly darkened in the image. Focus on objects inside the BRIGHT "
        "near/mid-range region (~0.6 to 4.8m) and avoid spending quota on the darkened distant background.\n"
        if dimmed_far
        else ""
    )
    return (
        "You are an embodied navigation 3D semantic mapper for VRChat worlds.\n"
        "Given a single first-person RGB image from a VR camera, detect EVERY distinct, clearly visible "
        "STATIC object, furniture piece, architectural fixture (door, window, mirror, portal), wall decor "
        "(individual framed painting/poster), tabletop prop cluster (e.g. stack of books, potted plant, box, "
        "lamp), stool/chair, easel, shelf, and hazardous/non-walkable floor zone (e.g. glowing teleport pool, "
        "water, cliff edge, indoor grass patch, overgrown floor).\n\n"
        "Rules:\n"
        "1. Do NOT label generic walkable plain floors, ceilings, sky, empty bare walls, self-avatar parts, "
        "HUD overlays, or tiny scattered paper scraps.\n"
        "2. Do NOT detect reflections inside mirrors as real objects (label the mirror panel itself as "
        "\"avatar mirror\" or \"mirror\").\n"
        "3. Prioritize objects within ~0.6 to 4.8 meters (close/medium distance). Do NOT detect very far "
        "background objects (> 5.5m) unless they are major portals/hazards.\n"
        "4. Use short, consistent lowercase English canonical labels (e.g. \"wooden worktable\", "
        "\"wooden stool\", \"chair\", \"wooden easel\", \"grandfather clock\", \"metal shelving\", "
        "\"wooden sideboard\", \"dark cabinet\", \"large window\", \"dark doorway\", \"framed painting\", "
        "\"potted plant\", \"stack of books\", \"wooden crate\", \"hanging lamp\", \"tree trunk\", "
        "\"avatar mirror\", \"glowing blue pool\", \"indoor grass patch\", \"sofa\", \"portal\", \"signboard\").\n"
        f"5. Output up to {int(max_landmarks)} distinct clearest objects per image. Put tighter boxes on "
        "individual items rather than one huge box merging unrelated furniture, and list foreground items cleanly.\n"
        f"{dim_rule}"
        "7. Coordinates MUST be normalized integers 0-1000: [x1, y1, x2, y2] with origin top-left (x right, y down).\n"
        "8. Set `navigable`: true if a player can walk near/approach it as a destination (including furniture, "
        "doors, mirrors, paintings, props); set `navigable`: false ONLY for hazardous/impassable floor zones "
        "(teleport pools, cliffs, glass barriers, overgrown grass) or unreachable high ceiling items.\n"
        "9. Output STRICT JSON only (no markdown fences):\n"
        "{\n"
        '  "scene_summary": "short 1-sentence description",\n'
        '  "landmarks": [\n'
        "    {\n"
        '      "label": "canonical English label",\n'
        '      "category": "furniture|mirror|doorway|portal|prop|hazard_zone|decor",\n'
        '      "navigable": true,\n'
        '      "bbox_2d": [x1, y1, x2, y2],\n'
        '      "note": "brief cue"\n'
        "    }\n"
        "  ]\n"
        "}"
    )


SEMANTIC_SYSTEM_PROMPT = build_semantic_system_prompt(max_landmarks=12, dimmed_far=False)


def apply_near_depth_dimming(
    rgb: np.ndarray,
    pts_cam_track: np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    world_scale: float = 0.755,
    max_range_world_m: float = 5.0,
    far_gain: float = 0.50,
) -> np.ndarray:
    """将双目有效测距（``<= max_range_world_m``）之外的远景像素柔和压暗，避免 VLM 浪费名额在无深度远景上。"""
    if len(pts_cam_track) == 0:
        return rgb
    h, w = rgb.shape[:2]
    pts_w = np.asarray(pts_cam_track, dtype=np.float32) * float(world_scale)
    r_xy = np.hypot(pts_w[:, 0], pts_w[:, 1])
    ok = (pts_w[:, 0] >= 0.35) & (r_xy <= max_range_world_m)
    if not np.any(ok):
        return rgb
    intr_s = intrinsics if (intrinsics.width == w and intrinsics.height == h) else intrinsics.scaled(w, h)
    u = np.round(intr_s.fx * (-pts_w[ok, 1] / pts_w[ok, 0]) + intr_s.cx).astype(np.int32)
    v = np.round(intr_s.fy * (-pts_w[ok, 2] / pts_w[ok, 0]) + intr_s.cy).astype(np.int32)
    in_img = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not np.any(in_img):
        return rgb
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[v[in_img], u[in_img]] = 255
    # 适当膨胀 + 羽化：填平 step=2 采样缝隙并保住门窗边缘/细框架亮度，无生硬黑边
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    mask = cv2.dilate(mask, k_dil)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (41, 41), 0)
    gain = float(far_gain) + (1.0 - float(far_gain)) * alpha
    out = np.clip(rgb.astype(np.float32) * gain[:, :, None], 0.0, 255.0).astype(np.uint8)
    return out


@dataclass
class LandmarkObservation:
    kf_id: int
    label: str
    category: str
    navigable: bool
    bbox_norm: tuple[float, float, float, float]
    note: str
    grounded_3d: bool
    local_xyz_cam_track: tuple[float, float, float] | None  # 关键帧局部系（追踪米）
    map_xyz_track: tuple[float, float, float] | None        # 当前 T_map 下的地图系（追踪米）
    dist_world_m: float | None
    point_count: int
    reason: str = "ok"


@dataclass
class SemanticLandmarkCluster:
    cluster_id: int
    label: str
    category: str
    navigable: bool
    map_xy_track: tuple[float, float]
    map_z_track: float
    map_xy_world_m: tuple[float, float]
    multi_view_spread_world_m: float | None
    anchor_kf_ids: list[int] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)


def _strip_fence(text: str) -> str:
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return s


def project_bbox_cam_track(
    bbox_norm: tuple[float, float, float, float],
    pts_cam_track: np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    world_scale: float = 0.755,
    min_dist_world_m: float = 0.40,
    max_dist_track_m: float = 5.2,
    min_points: int = 12,
) -> tuple[tuple[float, float, float] | None, float | None, int, str]:
    """将 ``bbox_2d`` 核心区域反投影到**纯相机局部系**双目点云（追踪米，不去俯仰，供 ``T_map`` 直接刚体变换）。"""
    if len(pts_cam_track) == 0:
        return None, None, 0, "empty_pts"
    x1n, y1n, x2n, y2n = bbox_norm
    bw, bh = x2n - x1n, y2n - y1n
    if bw < 2.0 or bh < 2.0:
        return None, None, 0, "tiny_box"
    shrink = 0.20 if min(bw, bh) >= 50.0 else 0.10
    ix1, iy1 = intrinsics.norm_to_pixel(x1n + bw * shrink, y1n + bh * shrink)
    ix2, iy2 = intrinsics.norm_to_pixel(x2n - bw * shrink, y2n - bh * shrink)

    pts = np.asarray(pts_cam_track, dtype=np.float32)
    min_x_track = min_dist_world_m / max(1e-3, world_scale)
    valid = (pts[:, 0] >= min_x_track) & (pts[:, 0] <= max_dist_track_m)
    if not np.any(valid):
        return None, None, 0, "out_of_stereo_range"
    pv = pts[valid]
    inv_x = 1.0 / pv[:, 0]
    u = intrinsics.fx * (-pv[:, 1] * inv_x) + intrinsics.cx
    v = intrinsics.fy * (-pv[:, 2] * inv_x) + intrinsics.cy

    sel = (u >= ix1) & (u <= ix2) & (v >= iy1) & (v <= iy2)
    if int(np.count_nonzero(sel)) < min_points:
        fx1, fy1 = intrinsics.norm_to_pixel(x1n, y1n)
        fx2, fy2 = intrinsics.norm_to_pixel(x2n, y2n)
        sel = (u >= fx1) & (u <= fx2) & (v >= fy1) & (v <= fy2)
    cnt = int(np.count_nonzero(sel))
    if cnt < min_points:
        return None, None, cnt, "too_few_points_or_far"

    sub = pv[sel]
    r_track = np.hypot(sub[:, 0], sub[:, 1])
    # 前景 p35 窄带中位数（防镂空物体穿透到背景墙）
    r_ref = float(np.percentile(r_track, 35.0))
    band = np.abs(r_track - r_ref) <= (0.35 / max(1e-3, world_scale))
    cluster = sub[band] if int(np.count_nonzero(band)) >= 5 else sub
    lx = float(np.median(cluster[:, 0]))
    ly = float(np.median(cluster[:, 1]))
    lz = float(np.median(cluster[:, 2]))
    dist_w = math.hypot(lx, ly) * float(world_scale)
    return (lx, ly, lz), dist_w, int(len(cluster)), "ok"


def select_diverse_keyframes(
    rec: NavmeshRecording,
    *,
    max_kfs: int = 8,
    min_dist_world_m: float = 1.8,
    min_yaw_deg: float = 48.0,
    max_abs_pitch_deg: float = 22.0,
    end_kf: int | None = None,
    skip_torn: bool = True,
) -> list[int]:
    """按空间距离与朝向互补性稀疏挑选关键帧，均匀覆盖整段轨迹（默认预过滤 L/R 撕裂帧）。"""
    from research.tools.nav_v1.obb_3d import detect_stereo_tear
    from research.tools.nav_v1.stereo_geometry import depitch_points

    kfs = [k for k in rec.kf_indices if end_kf is None or k <= end_kf]
    if not kfs:
        return []
    # 先快速读取所有候选关键帧的位姿与点云（只读 npz，不读图）
    metas: list[tuple[int, float, float, float, float, int]] = []
    skipped_torn = 0
    for k in kfs:
        z = np.load(rec.kf_dir / f"{k:06d}.npz", allow_pickle=True)
        T = np.asarray(z["T_map"] if "T_map" in z.files else z["T_dr"], dtype=np.float64)
        R = T[:3, :3]
        yaw = math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(R[2, 0])))))
        if abs(pitch) > max_abs_pitch_deg:
            continue
        pts = np.asarray(z["pts"], dtype=np.float32)
        n_pts = int(len(pts))
        if n_pts < 15000:
            continue
        if skip_torn:
            # 抽稀 1/4 点即可秒级检出地面塌缩撕裂帧
            sub_lvl = depitch_points(pts[::4] * rec.world_scale, pitch)
            torn, _, _ = detect_stereo_tear(sub_lvl, rec.eye_height_m)
            if torn:
                skipped_torn += 1
                continue
        metas.append((k, float(T[0, 3]) * rec.world_scale, float(T[1, 3]) * rec.world_scale, yaw, pitch, n_pts))

    if skipped_torn > 0:
        print(f"      [select_kfs] pre-filtered {skipped_torn} stereo-torn keyframes", flush=True)

    # 第一轮：按距离或朝向变化挑出不重复视角；若池子不足 max_kfs，自动温和放宽间隔一档
    pool: list[tuple[int, float, float, float]] = []
    for scale in (1.0, 0.72, 0.50):
        d_thr = min_dist_world_m * scale
        y_thr = min_yaw_deg * scale
        cand_pool: list[tuple[int, float, float, float]] = []
        for k, xw, yw, yaw, _, _ in metas:
            if not cand_pool:
                cand_pool.append((k, xw, yw, yaw))
                continue
            far_from_all = True
            for _, px, py, pyaw in cand_pool:
                d = math.hypot(xw - px, yw - py)
                dy = abs(((yaw - pyaw + 180.0) % 360.0) - 180.0)
                if d < d_thr and dy < y_thr:
                    far_from_all = False
                    break
            if far_from_all:
                cand_pool.append((k, xw, yw, yaw))
        pool = cand_pool
        if len(pool) >= max_kfs:
            break

    if len(pool) <= max_kfs:
        return [p[0] for p in pool]
    # 均匀抽样覆盖全段轨迹
    idxs = np.linspace(0, len(pool) - 1, max_kfs).round().astype(int)
    return [pool[int(i)][0] for i in dict.fromkeys(idxs)]


def build_slam_grid(
    rec: NavmeshRecording,
    *,
    step_kf: int = 1,
    end_kf: int | None = None,
) -> tuple[NavGrid, dict[int, np.ndarray], list[tuple[float, float]]]:
    """用仓库既有 ``KeyframeGridMapper`` 将录制点云与 ``T_map`` 栅格化为 ``NavGrid``。"""
    cfg = MapperConfig(world_scale=rec.world_scale)
    mapper = KeyframeGridMapper(cfg)
    poses: dict[int, np.ndarray] = {}
    traj_xy: list[tuple[float, float]] = []

    kfs = [k for k in rec.kf_indices if end_kf is None or k <= end_kf]
    for idx, k in enumerate(kfs):
        z = np.load(rec.kf_dir / f"{k:06d}.npz", allow_pickle=True)
        T = np.asarray(z["T_map"] if "T_map" in z.files else z["T_dr"], dtype=np.float64)
        poses[k] = T
        traj_xy.append((float(T[0, 3]), float(T[1, 3])))
        if idx % max(1, step_kf) != 0:
            continue
        pts = np.asarray(z["pts"], dtype=np.float32)
        dist_m = float(z["dist_m"]) if "dist_m" in z.files else None
        t_s = rec._kf_time.get(k, float(k) * 0.25)
        mapper.add_keyframe(k, pts, T, osc_dist_m=dist_m, t_s=t_s)

    extra = np.asarray(traj_xy, dtype=np.float64) if traj_xy else None
    grid = mapper.rasterize(extra_xy=extra)
    walked_world = [np.asarray(traj_xy, dtype=np.float64) * rec.world_scale] if len(traj_xy) >= 2 else ()
    grid.build(radius_m=0.25, walked=walked_world)
    return grid, poses, traj_xy


def query_cloud_vlm_landmarks(
    rgb: np.ndarray,
    *,
    base_url: str,
    api_key: str,
    model: str,
    img_size: tuple[int, int] = (720, 405),
    max_landmarks: int = 12,
    dimmed_far: bool = False,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """调用 ``.env`` 中的强云端 VLM 标出单帧显著静态语义地标与 ``bbox_2d``。"""
    data_url = encode_rgb_jpeg_data_url(rgb, size_wh=img_size, quality=90)
    sys_prompt = build_semantic_system_prompt(max_landmarks=max_landmarks, dimmed_far=dimmed_far)
    range_hint = " in the bright near/mid-range area (~0.6-4.8m)" if dimmed_far else " within ~0.6-4.8m"
    user_content = [
        {"type": "image_url", "image_url": {"url": data_url}},
        {
            "type": "text",
            "text": (
                f"Identify up to {int(max_landmarks)} distinct, clearly visible static objects, furniture, "
                f"doors/windows, paintings, props, and hazard zones{range_hint} (skip plain walkable floors, "
                "ceilings, sky, and bare walls). Output strict JSON with scene_summary and "
                "landmarks[].bbox_2d (0-1000 integers)."
            ),
        },
    ]
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": 2800,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low",
    }
    resp: dict[str, Any] | None = None
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp, _ = _post_json(url, body, api_key, timeout=90)
            break
        except Exception as exc:
            last_exc = exc
            if "response_format" in body and "400" in str(exc):
                body.pop("response_format", None)
                continue
            time.sleep(1.5 * (attempt + 1))
    if resp is None:
        raise RuntimeError(f"cloud VLM call failed: {last_exc}")
    content = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    usage = resp.get("usage") or {}

    raw = _strip_fence(content)
    data = json.loads(raw)
    summary = str(data.get("scene_summary") or "")
    landmarks = data.get("landmarks") or []
    valid_lms: list[dict[str, Any]] = []
    for item in landmarks:
        if not isinstance(item, dict):
            continue
        box = item.get("bbox_2d")
        if not isinstance(box, list) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        x1, x2 = max(0.0, min(1000.0, x1)), max(0.0, min(1000.0, x2))
        y1, y2 = max(0.0, min(1000.0, y1)), max(0.0, min(1000.0, y2))
        if (x2 - x1) < 5.0 or (y2 - y1) < 5.0:
            continue
        label = str(item.get("label") or "").strip().lower()
        if not label:
            continue
        valid_lms.append(
            {
                "label": label,
                "category": str(item.get("category") or "prop").strip().lower(),
                "navigable": bool(item.get("navigable", True)),
                "bbox_2d": (x1, y1, x2, y2),
                "note": str(item.get("note") or "").strip(),
            }
        )
    return summary, valid_lms, usage


def cluster_observations(
    obs_list: list[LandmarkObservation],
    *,
    world_scale: float,
    merge_dist_world_m: float = 1.6,
) -> list[SemanticLandmarkCluster]:
    """将多关键帧观测到的同名 3D 地标按空间距离聚类，并统计跨视角分散度（验证 SLAM 一致性）。"""
    grounded = [o for o in obs_list if o.grounded_3d and o.map_xyz_track is not None]
    groups: list[list[LandmarkObservation]] = []

    def _norm_label(lbl: str) -> str:
        s = lbl.lower().strip()
        # 轻微归一常见冠词/复数，便于跨帧合并同一物体
        for pref in ("the ", "a ", "an "):
            if s.startswith(pref):
                s = s[len(pref) :]
        return s

    for o in grounded:
        ol = _norm_label(o.label)
        ox, oy, _ = o.map_xyz_track  # type: ignore[misc]
        placed = False
        for g in groups:
            gl = _norm_label(g[0].label)
            same_name = (ol == gl) or (ol in gl) or (gl in ol)
            if not same_name:
                continue
            gx = float(np.mean([it.map_xyz_track[0] for it in g]))  # type: ignore[index]
            gy = float(np.mean([it.map_xyz_track[1] for it in g]))  # type: ignore[index]
            d_world = math.hypot(ox - gx, oy - gy) * world_scale
            if d_world <= merge_dist_world_m:
                g.append(o)
                placed = True
                break
        if not placed:
            groups.append([o])

    clusters: list[SemanticLandmarkCluster] = []
    for cid, g in enumerate(groups, 1):
        xs = [float(it.map_xyz_track[0]) for it in g]  # type: ignore[index]
        ys = [float(it.map_xyz_track[1]) for it in g]  # type: ignore[index]
        zs = [float(it.map_xyz_track[2]) for it in g]  # type: ignore[index]
        mx, my, mz = float(np.mean(xs)), float(np.mean(ys)), float(np.mean(zs))
        # 多视角跨帧离散度：仅对来自 ≥2 个不同关键帧的观测计算成对最大距离 / 到质心均距
        uniq_kfs = sorted({it.kf_id for it in g})
        spread_w: float | None = None
        if len(uniq_kfs) >= 2:
            dists = [math.hypot(x - mx, y - my) * world_scale for x, y in zip(xs, ys)]
            spread_w = round(float(np.mean(dists)), 3)
        # 选出现次数最多（或最短干净）的标签
        best_label = min((it.label for it in g), key=lambda s: (-sum(1 for x in g if x.label == s), len(s)))
        clusters.append(
            SemanticLandmarkCluster(
                cluster_id=cid,
                label=best_label,
                category=g[0].category,
                navigable=all(it.navigable for it in g),
                map_xy_track=(round(mx, 3), round(my, 3)),
                map_z_track=round(mz, 3),
                map_xy_world_m=(round(mx * world_scale, 3), round(my * world_scale, 3)),
                multi_view_spread_world_m=spread_w,
                anchor_kf_ids=uniq_kfs,
                observations=[asdict(it) for it in g],
            )
        )
    clusters.sort(key=lambda c: (-len(c.anchor_kf_ids), c.label))
    return clusters


def plan_astar_to_landmark(
    grid: NavGrid,
    start_xy_world: tuple[float, float],
    landmark: SemanticLandmarkCluster,
    *,
    standoff_world_m: float = 0.85,
) -> dict[str, Any]:
    """在现有 ``NavGrid`` 上规划一条从起点到地标附近可站立点的真实 A* 路径（全部为世界米）。"""
    sx, sy = start_xy_world
    tx, ty = landmark.map_xy_world_m
    dx, dy = sx - tx, sy - ty
    d_norm = math.hypot(dx, dy)
    if d_norm > 1e-3:
        cand_x = tx + (dx / d_norm) * standoff_world_m
        cand_y = ty + (dy / d_norm) * standoff_world_m
    else:
        cand_x, cand_y = tx, ty

    contract = grid.plan(
        (sx, sy),
        (cand_x, cand_y),
        start_snap_m=1.2,
        goal_snap_m=1.8,
    )
    return {
        "cluster_id": landmark.cluster_id,
        "label": landmark.label,
        "ok": bool(contract.accepted),
        "reason": contract.reason,
        "length_m": round(float(contract.length_m), 2) if contract.accepted else None,
        "waypoints_world": [[round(float(x), 3), round(float(y), 3)] for x, y in contract.waypoints_xy_m],
    }


def render_semantic_map_2d(
    grid: NavGrid,
    traj_xy_track: list[tuple[float, float]],
    selected_kfs: list[int],
    poses: dict[int, np.ndarray],
    clusters: list[SemanticLandmarkCluster],
    astar_paths: list[dict[str, Any]],
    *,
    title: str = "",
) -> np.ndarray:
    """渲染高分辨率 2D SLAM 栅格 + 轨迹 + 关键帧视锥 + 3D 语义地标 + A* 路径图（BGR）。"""
    g = grid.grid
    ws = grid.meta.world_scale
    h, w = g.shape
    scale = max(4, min(9, int(920 / max(h, w, 1))))
    img = np.full((h, w, 3), (32, 35, 42), dtype=np.uint8)  # UNK 深灰
    img[g == FREE] = (210, 215, 222)                        # FREE 浅灰可走
    img[g == OCC] = (38, 42, 58)                            # OCC 深蓝黑墙体/障碍

    # NavGrid.grid 第 0 行已是地图最北侧（+y 向上），直接放大即可
    canvas = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    H_px, W_px = canvas.shape[:2]

    def world_to_px(x_w: float, y_w: float) -> tuple[int, int]:
        r, c = grid.to_cell((x_w, y_w))
        px = int((c + 0.5) * scale)
        py = int((r + 0.5) * scale)
        return px, py

    # 1) 完整行走轨迹（青灰线）
    if len(traj_xy_track) >= 2:
        pts_px = np.array([world_to_px(x * ws, y * ws) for x, y in traj_xy_track], dtype=np.int32)
        cv2.polylines(canvas, [pts_px], False, (180, 150, 40), 2, cv2.LINE_AA)
        cv2.circle(canvas, tuple(pts_px[0]), 6, (0, 220, 100), -1)
        cv2.putText(canvas, "START", (pts_px[0][0] + 8, pts_px[0][1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 160, 60), 2, cv2.LINE_AA)

    # 2) 被云端 VLM 抽检的关键帧相机位姿与朝向（小蓝箭头）
    for k in selected_kfs:
        T = poses[k]
        cx, cy = world_to_px(float(T[0, 3]) * ws, float(T[1, 3]) * ws)
        fx, fy = float(T[0, 0]), float(T[1, 0])
        tx, ty = world_to_px((float(T[0, 3]) + fx * 0.9) * ws, (float(T[1, 3]) + fy * 0.9) * ws)
        cv2.arrowedLine(canvas, (cx, cy), (tx, ty), (220, 130, 30), 2, tipLength=0.35)
        cv2.circle(canvas, (cx, cy), 4, (240, 170, 50), -1)
        cv2.putText(canvas, f"k{k}", (cx + 5, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 110, 20), 1, cv2.LINE_AA)

    # 3) A* 规划路径（亮洋红/青黄/绿粗线）
    path_cols = [(230, 60, 220), (20, 190, 255), (40, 200, 80)]
    for pi, p in enumerate(astar_paths):
        if not p.get("ok") or len(p.get("waypoints_world") or []) < 2:
            continue
        p_px = np.array([world_to_px(x, y) for x, y in p["waypoints_world"]], dtype=np.int32)
        col = path_cols[pi % len(path_cols)]
        cv2.polylines(canvas, [p_px], False, col, 3, cv2.LINE_AA)

    # 4) 语义地标聚类（带类别配色与多视角标识）
    cat_colors = {
        "hazard_zone": (40, 40, 240),   # 红：危险区（传送池/水/悬崖）
        "mirror": (245, 190, 30),       # 亮青蓝：镜子
        "portal": (235, 80, 190),       # 紫：传送门
        "doorway": (40, 200, 90),       # 绿：门洞
        "furniture": (30, 135, 245),    # 橙：家具
        "prop": (50, 180, 235),
        "decor": (140, 160, 220),
    }
    placed_labels: list[tuple[int, int]] = []
    for cl in clusters:
        px, py = world_to_px(cl.map_xy_world_m[0], cl.map_xy_world_m[1])
        col = cat_colors.get(cl.category, (30, 150, 255))
        if len(cl.anchor_kf_ids) >= 2:
            for obs in cl.observations:
                ox, oy, _ = obs["map_xyz_track"]
                opx, opy = world_to_px(ox * ws, oy * ws)
                cv2.line(canvas, (px, py), (opx, opy), col, 1, cv2.LINE_AA)
                cv2.circle(canvas, (opx, opy), 3, col, -1)
        cv2.circle(canvas, (px, py), 7, col, -1)
        cv2.circle(canvas, (px, py), 8, (255, 255, 255), 2)

        tag = f"#{cl.cluster_id} {cl.label}"
        if len(cl.anchor_kf_ids) >= 2:
            tag += f" (x{len(cl.anchor_kf_ids)}, ±{cl.multi_view_spread_world_m:.2f}m)"
        if not cl.navigable:
            tag += " [HAZARD]"

        # 简单防文字重叠偏移
        lx, ly = px + 10, py + 4
        for ux, uy in placed_labels:
            if abs(lx - ux) < 110 and abs(ly - uy) < 15:
                ly += 16
        lx = max(6, min(W_px - 220, lx))
        ly = max(36, min(H_px - 8, ly))
        placed_labels.append((lx, ly))
        cv2.putText(canvas, tag, (lx + 1, ly + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (15, 15, 20), 2, cv2.LINE_AA)
        cv2.putText(canvas, tag, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (250, 252, 255), 1, cv2.LINE_AA)

    # 顶栏标题与图例
    bar = np.full((34, W_px, 3), (20, 24, 32), dtype=np.uint8)
    hdr = f"{title} | 2D SLAM Grid + {len(clusters)} 3D Landmarks ({len(selected_kfs)} VLM KFs) | Cyan=Traj Magenta/Yellow=A*"
    cv2.putText(bar, hdr, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 250), 1, cv2.LINE_AA)
    return np.vstack([bar, canvas])


def render_annotated_keyframe(
    rgb: np.ndarray,
    kf_id: int,
    obs_for_kf: list[LandmarkObservation],
) -> np.ndarray:
    im = cv2.resize(rgb, (560, 314), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    for o in obs_for_kf:
        x1, y1, x2, y2 = o.bbox_norm
        px1, py1 = int(x1 / 1000.0 * w), int(y1 / 1000.0 * h)
        px2, py2 = int(x2 / 1000.0 * w), int(y2 / 1000.0 * h)
        col = (40, 40, 240) if not o.navigable else ((40, 220, 120) if o.grounded_3d else (160, 160, 180))
        cv2.rectangle(bgr, (px1, py1), (px2, py2), col, 2)
        d_txt = f"{o.dist_world_m:.1f}m" if o.dist_world_m is not None else "far"
        txt = f"{o.label} ({d_txt})"
        ty = max(16, py1 - 4)
        cv2.putText(bgr, txt, (px1 + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (10, 10, 15), 2, cv2.LINE_AA)
        cv2.putText(bgr, txt, (px1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    cv2.rectangle(bgr, (0, 0), (200, 22), (18, 20, 26), -1)
    n3d = sum(1 for o in obs_for_kf if o.grounded_3d)
    cv2.putText(bgr, f"kf={kf_id:04d}  3D={n3d}/{len(obs_for_kf)}", (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 245, 255), 1, cv2.LINE_AA)
    return bgr


def run_semantic_map_prototype(
    rec_dir: str | Path,
    *,
    max_kfs: int = 8,
    max_landmarks: int = 12,
    dim_far: bool = True,
    skip_torn: bool = True,
    end_kf: int | None = None,
    grid_step_kf: int = 1,
    concurrency: int = 4,
    out_dir: str | Path = ".tmp/nav_v1_semmap/run",
) -> dict[str, Any]:
    base_url, api_key, model = resolve_config()
    if not base_url or not api_key or not model:
        raise RuntimeError("Missing G6_VLM_BASE_URL / G6_VLM_API_KEY / G6_VLM_MODEL in .env")

    rec = NavmeshRecording(rec_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[1/4] Building SLAM NavGrid from {rec.rec_dir.name} ({len(rec)} kfs)...", flush=True)
    grid, poses, traj_xy = build_slam_grid(rec, step_kf=grid_step_kf, end_kf=end_kf)
    t_grid = time.perf_counter() - t0
    print(f"      NavGrid {grid.grid.shape} built in {t_grid:.2f}s", flush=True)

    # 抽帧数 >= 12 时自动加密视角间距，避免中小型房间抽不满
    min_d = 1.25 if max_kfs >= 12 else 1.8
    min_y = 35.0 if max_kfs >= 12 else 48.0
    selected_kfs = select_diverse_keyframes(
        rec,
        max_kfs=max_kfs,
        min_dist_world_m=min_d,
        min_yaw_deg=min_y,
        end_kf=end_kf,
        skip_torn=skip_torn,
    )
    print(f"[2/4] Selected {len(selected_kfs)} diverse keyframes: {selected_kfs}", flush=True)

    # 加载选中的关键帧并并发调用强云端 VLM（带本地 vlm_cache.json 断点缓存，避免重复计费）
    cache_path = out_path / "vlm_cache.json"
    vlm_cache: dict[str, Any] = (
        json.loads(cache_path.read_text("utf-8")) if cache_path.exists() else {}
    )
    loaded_frames = {k: rec.load_frame(k, stereo_source="npz") for k in selected_kfs}
    vlm_results: dict[int, tuple[str, list[dict[str, Any]], dict[str, Any]]] = {}
    to_query: list[int] = []
    for k in selected_kfs:
        ck = str(k)
        if ck in vlm_cache:
            c = vlm_cache[ck]
            vlm_results[k] = (c["summary"], c["landmarks"], c.get("usage") or {})
        else:
            to_query.append(k)

    # 保存一张首帧送检预览图（含远景压暗效果），便于肉眼核查
    if dim_far and selected_kfs:
        f0 = loaded_frames[selected_kfs[0]]
        dim0 = apply_near_depth_dimming(f0.left_rgb, f0.pts_cam_track, f0.intrinsics, world_scale=rec.world_scale)
        cv2.imwrite(
            str(out_path / "vlm_input_sample.jpg"),
            cv2.cvtColor(cv2.resize(dim0, (720, 405), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )

    t_vlm0 = time.perf_counter()

    def _job(k: int) -> tuple[int, str, list[dict[str, Any]], dict[str, Any]]:
        f = loaded_frames[k]
        rgb_in = (
            apply_near_depth_dimming(f.left_rgb, f.pts_cam_track, f.intrinsics, world_scale=rec.world_scale)
            if dim_far
            else f.left_rgb
        )
        s, lms, usage = query_cloud_vlm_landmarks(
            rgb_in,
            base_url=base_url,
            api_key=api_key,
            model=model,
            max_landmarks=max_landmarks,
            dimmed_far=dim_far,
        )
        return k, s, lms, usage

    if to_query:
        with ThreadPoolExecutor(max_workers=max(1, min(concurrency, 6))) as pool:
            futs = [pool.submit(_job, k) for k in to_query]
            for fut in as_completed(futs):
                k, s, lms, usage = fut.result()
                vlm_results[k] = (s, lms, usage)
                vlm_cache[str(k)] = {"summary": s, "landmarks": lms, "usage": usage}
                cache_path.write_text(json.dumps(vlm_cache, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"      kf={k:04d}: {len(lms)} landmarks -> {[x['label'] for x in lms]}", flush=True)
    t_vlm = time.perf_counter() - t_vlm0

    # [3/4] 双目 3D 反投影并挂到关键帧局部系 + T_map 变换
    all_obs: list[LandmarkObservation] = []
    obs_by_kf: dict[int, list[LandmarkObservation]] = {k: [] for k in selected_kfs}
    total_in_tok = 0
    total_cached_tok = 0
    total_out_tok = 0

    for k in selected_kfs:
        f = loaded_frames[k]
        T = poses[k]
        R_map = T[:3, :3]
        t_map = T[:3, 3]
        _, lms, usage = vlm_results[k]
        total_in_tok += int(usage.get("prompt_tokens") or 0)
        det = usage.get("prompt_tokens_details") or {}
        total_cached_tok += int(det.get("cached_tokens") or usage.get("cached_tokens") or 0)
        total_out_tok += int(usage.get("completion_tokens") or 0)

        for lm in lms:
            loc_xyz, dist_w, pts_n, reason = project_bbox_cam_track(
                lm["bbox_2d"],
                f.pts_cam_track,
                f.intrinsics,
                world_scale=rec.world_scale,
            )
            map_xyz: tuple[float, float, float] | None = None
            if loc_xyz is not None:
                pm = R_map @ np.asarray(loc_xyz, dtype=np.float64) + t_map
                map_xyz = (round(float(pm[0]), 3), round(float(pm[1]), 3), round(float(pm[2]), 3))
            obs = LandmarkObservation(
                kf_id=k,
                label=lm["label"],
                category=lm["category"],
                navigable=lm["navigable"],
                bbox_norm=lm["bbox_2d"],
                note=lm["note"],
                grounded_3d=(map_xyz is not None),
                local_xyz_cam_track=None if loc_xyz is None else tuple(round(v, 3) for v in loc_xyz),
                map_xyz_track=map_xyz,
                dist_world_m=None if dist_w is None else round(dist_w, 3),
                point_count=pts_n,
                reason=reason,
            )
            all_obs.append(obs)
            obs_by_kf[k].append(obs)

    clusters = cluster_observations(all_obs, world_scale=rec.world_scale)

    # [4/4] 在真实 NavGrid 上验证从起点到前 3 个可导航语义地标的 A* 路径规划
    start_xy_world = (
        (traj_xy[0][0] * rec.world_scale, traj_xy[0][1] * rec.world_scale) if traj_xy else (0.0, 0.0)
    )
    nav_targets = [c for c in clusters if c.navigable]
    nav_targets_far = sorted(
        nav_targets,
        key=lambda c: math.hypot(
            c.map_xy_world_m[0] - start_xy_world[0], c.map_xy_world_m[1] - start_xy_world[1]
        ),
        reverse=True,
    )[:3]
    astar_paths = [plan_astar_to_landmark(grid, start_xy_world, c) for c in nav_targets_far]

    # 渲染总览图与标注关键帧拼图
    map_img = render_semantic_map_2d(
        grid, traj_xy, selected_kfs, poses, clusters, astar_paths, title=rec.rec_dir.name
    )
    cv2.imwrite(str(out_path / "semantic_map_2d.png"), map_img)

    kf_panels = [render_annotated_keyframe(loaded_frames[k].left_rgb, k, obs_by_kf[k]) for k in selected_kfs]
    sheet = make_contact_sheet(kf_panels, cols=2)
    cv2.imwrite(str(out_path / "keyframes_annotated.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # 费用估算（按 gpt-6.1-sol ¥0.4/1M in, ¥0.04/1M cached, ¥2/1M out）
    uncached = max(0, total_in_tok - total_cached_tok)
    cost_yuan = (uncached * 0.4 + total_cached_tok * 0.04 + total_out_tok * 2.0) / 1e6

    multi_spreads = [c.multi_view_spread_world_m for c in clusters if c.multi_view_spread_world_m is not None]
    summary = {
        "recording": rec.rec_dir.name,
        "model": model,
        "grid_shape": list(grid.grid.shape),
        "grid_build_s": round(t_grid, 2),
        "vlm_wall_s": round(t_vlm, 2),
        "keyframes_queried": len(selected_kfs),
        "total_detections": len(all_obs),
        "grounded_3d_detections": sum(1 for o in all_obs if o.grounded_3d),
        "unique_3d_clusters": len(clusters),
        "multi_view_clusters": len(multi_spreads),
        "multi_view_spread_median_m": round(float(np.median(multi_spreads)), 3) if multi_spreads else None,
        "astar_tested": astar_paths,
        "tokens": {"in": total_in_tok, "cached": total_cached_tok, "out": total_out_tok},
        "est_cost_yuan": round(cost_yuan, 5),
    }
    full = {
        "summary": summary,
        "clusters": [asdict(c) for c in clusters],
        "observations": [asdict(o) for o in all_obs],
    }
    (out_path / "semantic_map.json").write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return full


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="关键帧锚定 3D 语义地标 SLAM 建图最小验证")
    ap.add_argument("--rec", required=True)
    ap.add_argument("--max-kfs", type=int, default=8)
    ap.add_argument("--max-landmarks", type=int, default=12)
    ap.add_argument("--no-dim-far", action="store_true")
    ap.add_argument("--end-kf", type=int, default=None)
    ap.add_argument("--grid-step-kf", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", default=".tmp/nav_v1_semmap/run")
    args = ap.parse_args(argv)
    run_semantic_map_prototype(
        args.rec,
        max_kfs=args.max_kfs,
        max_landmarks=args.max_landmarks,
        dim_far=not args.no_dim_far,
        end_kf=args.end_kf,
        grid_step_kf=args.grid_step_kf,
        concurrency=args.concurrency,
        out_dir=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
