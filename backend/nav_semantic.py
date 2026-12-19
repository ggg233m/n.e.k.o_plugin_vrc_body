# -*- coding: utf-8 -*-
"""在线增量 3D 语义 OBB 建图引擎（``KeyframeGridMapper`` 的轻量孪生派生层）。

核心设计（确保同一区域反复扫描、异步乱序回包与回环拉回均不膨胀、不拉胖、不跳号）：
1. **入口双门控 + ``in-flight`` 占位（``try_reserve_keyframe``）**：
   - 自动丢弃 ``refresh`` 原地补帧、快转帧、大俯仰帧、以及 ``detect_stereo_tear`` 左右眼撕裂帧；
   - 门控 A（位姿邻近）：与任意已完成或**在途（``in-flight``）**关键帧满足 ``dist < min_dist_m`` 且
     ``|Δyaw| < min_yaw_deg`` 时跳过（支持可选低频 ``revisit_ttl_s`` 复检与每分钟限速）；
   - 门控 B（2D 朝向视锥新颖度）：维护 ``(gx, gy, dir_bin)`` 8 朝向桶覆盖栅格（``0.5 m``/格），
     仅当当前帧 ``0.55..4.8 m`` 障碍表面中「未标注过的新格占比 ``>= min_novel_ratio``」时才派发 VLM；
   - 发请求前立即写入 ``in-flight`` 占位，超时/失败调 ``release_ticket`` 回滚。
2. **双层不可变状态机（只存关键帧局部锚定，绝不累加写死全局坐标）**：
   - 底层真值 ``LocalObservation`` 只存 ``(kf_id, local_corners_lvl_world, local_pts_lvl_world, ...)``；
   - 每次 ``commit_vlm_result`` 懒绑定此刻**最新** ``T_map[kf_id]``，避免 25 s 延迟回包用过期位姿；
   - 单实体保留 **Top-K（默认 8）** 条最高质量观测，长会话内存与 JSON 有严格上界。
3. **在线曼哈顿主轴收敛 + 历史框自动回正**：
   - 每来一帧干净关键帧即累计墙角样本（4× 圆均值 + ``±15°`` 离群剔除）；
   - 当全局主轴首次确立（``>= 3`` 帧且 ``conf >= 0.58``）或变动 ``> 2.5°`` 时，利用保存的轻量局部点云
     自动把早期入库的观测重拟合到新主轴，使流式增量结果收敛到离线两趟批量精度。
4. **回环幂等重投影 + 稳定 ``entity_id`` + ``merged_into`` 别名转发**：
   - ``update_poses(poses)`` 直接挂接 ``nav_online.py`` 的回环回调：重算覆盖栅格 + 全部局部观测刚体变换
     + 确定性 ``merge_map_obbs``（跨圈保留最优单视角紧凑尺寸，绝不拉胖小凳子）；
   - 实体 ID 通过观测集合多数投票继承，被吸收的旧 ID 记入 ``merged_into``（``resolve_entity_id`` 透明转发）。
5. **动态小道具射线穿透清理（``carve_free_space``）**：
   - 仅针对 ``category == "prop"``（绝不误删大家具/门窗/硬危险区）：若连续 ``carve_miss_threshold`` 个独立干净帧
     看到一条严格穿过旧框中心、打在 ``+0.50 m`` 后方墙面的有效深度，判定道具已移走并移除。
"""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from .nav_grid import FREE, OCC, UNK, NavGrid, TerrainClass
from .nav_memory import _write_atomic
from .nav_obb import (
    IntrinsicsLike,
    _angle_diff_mod90_deg,
    _box_corners_from_rect,
    _fit_2d_obb,
    _lvl_to_map_points,
    canonical_label_family,
    classify_hazard_level,
    compute_global_manhattan_rad,
    depitch_points,
    detect_stereo_tear,
    estimate_local_manhattan_yaw,
    extract_frame_obbs,
    is_overhead_label,
    merge_map_obbs,
)


_PIT_LABEL_RE = re.compile(r"\b(?:pool|water|cliff|void|pit|lava)\b", re.IGNORECASE)


def _pose_yaw_pitch_deg(T: np.ndarray) -> tuple[float, float]:
    R = np.asarray(T[:3, :3], dtype=np.float64)
    r00, r10, r20 = float(R[0, 0]), float(R[1, 0]), float(R[2, 0])
    yaw = math.degrees(math.atan2(r10, r00)) if (math.isfinite(r00) and math.isfinite(r10)) else float("nan")
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, r20)))) if math.isfinite(r20) else float("nan")
    return yaw, pitch


def _pose_yaw_pitch_roll_deg(T: np.ndarray) -> tuple[float, float, float]:
    """提取 ``(yaw_deg, pitch_deg, roll_deg)``，与 ``nav_obb.depitch_points`` 符号/顺序一致。"""
    yaw, pitch = _pose_yaw_pitch_deg(T)
    R = np.asarray(T[:3, :3], dtype=np.float64)
    if not bool(np.all(np.isfinite(R))):
        return yaw, pitch, float("nan")
    if math.isfinite(pitch) and abs(math.cos(math.radians(pitch))) < 1e-9:
        yaw = math.degrees(math.atan2(-float(R[0, 1]), float(R[1, 1])))
        roll = 0.0
    else:
        roll = math.degrees(math.atan2(float(R[2, 1]), float(R[2, 2])))
    return yaw, pitch, roll


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _downsample_pts(pts: np.ndarray, max_n: int = 96, voxel_m: float = 0.06) -> list[list[float]]:
    """保密度确定性均匀抽样（避免体素去重放大稀疏飞点占比，破坏 ``_fit_2d_obb`` 的 ``p2.5..p97.5`` 截尾）。"""
    del voxel_m
    if len(pts) == 0:
        return []
    arr = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    n = len(arr)
    if n > max_n:
        rng = np.random.default_rng(n * 2654435761 & 0xFFFFFFFF)
        pick = np.sort(rng.choice(n, size=max_n, replace=False))
        sub = arr[pick]
    else:
        sub = arr
    return [[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for x, y, z in sub]


def _extract_local_cov_voxels(
    pts_cam_track: np.ndarray,
    world_scale: float,
    pitch_up_deg: float,
    floor_z: float,
    *,
    roll_ccw_deg: float = 0.0,
    cell_m: float = 0.50,
    max_range_m: float = 3.575,
    max_voxels: int = 220,
) -> np.ndarray:
    """提取当前帧有效障碍表面（离地 ``>= 0.20 m``）的轻量水平系 2D 采样点（追踪米，``(M, 2)``）。"""
    if len(pts_cam_track) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    pts_w = np.asarray(pts_cam_track[::4], dtype=np.float32) * float(world_scale)
    r_xy = np.hypot(pts_w[:, 0], pts_w[:, 1])
    ok = (pts_w[:, 0] >= 0.45) & (r_xy <= max_range_m)
    if not np.any(ok):
        return np.zeros((0, 2), dtype=np.float32)
    sub_cam_w = pts_w[ok]
    sub_lvl = depitch_points(sub_cam_w, pitch_up_deg, roll_ccw_deg)
    obs = (sub_lvl[:, 2] - floor_z) >= 0.20
    if not np.any(obs):
        return np.zeros((0, 2), dtype=np.float32)
    xy_w = sub_lvl[obs, :2]
    q = np.floor(xy_w / cell_m).astype(np.int32)
    _, idx = np.unique(q, axis=0, return_index=True)
    # 存水平车体系追踪米，回环后直接与最新 yaw 旋转矩阵变换
    xy_tr = xy_w[idx] / max(1e-6, float(world_scale))
    if len(xy_tr) > max_voxels:
        pick = np.linspace(0, len(xy_tr) - 1, max_voxels).round().astype(int)
        xy_tr = xy_tr[pick]
    return xy_tr.astype(np.float32)


def _cov_keys_in_map(
    local_xy_tr: np.ndarray,
    T_map: np.ndarray,
    world_scale: float,
    cell_m: float = 0.50,
) -> set[tuple[int, int, int]]:
    """将水平车体系局部覆盖点变到地图世界米并编码为 ``(gx, gy, dir_bin_0_7)``（8 朝向桶，区分墙体正背面）。"""
    if len(local_xy_tr) == 0:
        return set()
    yaw_deg, _ = _pose_yaw_pitch_deg(T_map)
    t2 = np.asarray(T_map[:2, 3], dtype=np.float64)
    if not (math.isfinite(yaw_deg) and bool(np.all(np.isfinite(t2)))):
        return set()
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    R2 = np.array([[cy, -sy], [sy, cy]], dtype=np.float64)
    cam_w = t2 * float(world_scale)
    pts_w = (local_xy_tr.astype(np.float64) @ R2.T + t2[None, :]) * float(world_scale)
    gx = np.floor(pts_w[:, 0] / cell_m).astype(np.int32)
    gy = np.floor(pts_w[:, 1] / cell_m).astype(np.int32)
    dx = pts_w[:, 0] - cam_w[0]
    dy = pts_w[:, 1] - cam_w[1]
    ang_deg = np.degrees(np.arctan2(dy, dx)) % 360.0
    dbin = (np.floor(ang_deg / 45.0).astype(np.int32)) % 8
    return set(zip(gx.tolist(), gy.tolist(), dbin.tolist()))


@dataclass
class SemanticConfig:
    """增量 3D 语义建图配置（距离单位均为世界米）。"""

    enabled: bool = False
    world_scale: float = 0.755
    default_eye_height_m: float = 1.26
    max_range_world_m: float = 3.775

    # 云端 VLM 派发与预处理（并发硬上限 <= 10）
    max_landmarks: int = 15
    dim_far: bool = True
    min_luma: float = 10.0
    img_width: int = 720
    img_height: int = 405
    vlm_timeout_s: float = 25.0
    stamp_hazards: bool = True
    hazard_min_kfs: int = 2   # 至少被 N 个独立关键帧观测到的危险区才参与刷写，防单帧误判
    hazard_hard_block: bool = False  # 默认 False：VLM 文本无权直接写硬墙 OCC，只写软代价 WATER
    hazard_hard_drop_m: float = 0.35 # 即使开启 hazard_hard_block，也须实测低于地面 >= 此值才写 OCC
    overhead_min_height_m: float = 1.50
    enable_carve: bool = True
    auto_save: bool = True
    save_interval_s: float = 30.0

    # 入口过滤（防废帧与重复扫）
    max_abs_pitch_deg: float = 22.0
    max_abs_roll_deg: float = 20.0
    max_yaw_rate_dps: float = 40.0
    min_points_for_vlm: int = 12000
    min_dist_world_m: float = 1.25
    min_yaw_deg: float = 35.0
    cov_cell_world_m: float = 0.50
    min_novel_ratio: float = 0.22
    min_cov_voxels: int = 6
    novelty_check_radius_m: float = 6.5

    # 长期低频复检（None 或 <=0 表示禁用，永不重复复检同一视角）
    revisit_ttl_s: float | None = 300.0
    max_revisits_per_min: float = 1.0
    max_in_flight: int = 6

    # 在线曼哈顿主轴收敛与重拟合
    manhattan_min_samples: int = 3
    manhattan_min_conf: float = 0.58
    manhattan_refit_delta_deg: float = 2.5

    # 观测上界 & 回环重建阈值
    max_obs_per_entity: int = 8
    pose_rebuild_min_shift_m: float = 0.03

    # 动态小道具（仅 category == "prop"）射线穿透清理
    carve_grace_s: float = 20.0
    carve_grace_kfs: int = 15
    carve_clear_margin_m: float = 0.70
    carve_drift_radius_m: float = 0.30
    carve_miss_threshold: int = 3
    carve_miss_kf_gap: int = 10
    carve_max_range_m: float = 3.5


@dataclass(frozen=True)
class CoverageTicket:
    """``try_reserve_keyframe`` 颁发的在途请求票据（用于防并发重复派发与失败回滚）。"""

    session_id: str
    kf_id: int
    reserved_t: float
    is_revisit: bool
    novel_ratio: float
    local_cov_xy_tr: np.ndarray = field(repr=False)
    pitch_up_deg: float = 0.0
    yaw_ccw_deg: float = 0.0
    floor_z: float = -1.26
    roll_ccw_deg: float = 0.0


@dataclass
class _TicketState:
    ticket: CoverageTicket
    status: str  # "in_flight" | "completed"
    completed_t: float = 0.0


@dataclass
class LocalObservation:
    """不可变（除在线曼哈顿重对齐的几何外接框外）的关键帧局部 3D 观测。"""

    obs_id: str
    kf_id: int
    frame_yaw_deg: float
    pitch_up_deg: float
    floor_z: float
    label: str
    canonical_family: str
    category: str
    fit_mode: str
    hazard_level: str
    blocks_nav: bool
    coverage: float
    quality_score: float
    clipped: bool
    cam_dist_m: float
    created_t: float
    local_corners_lvl_world: list[list[float]]
    local_size_lwh: list[float]
    local_pts_lvl_world: list[list[float]]   # <= 64 下采样水平系世界米点（用于主轴更新后即时重拟合）
    local_z_lvl_range: list[float]           # [z_lo, z_hi]
    miss_kfs: list[int] = field(default_factory=list)
    roll_ccw_deg: float = 0.0
    note: str = ""
    affordances: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "obs_id": self.obs_id,
            "kf_id": self.kf_id,
            "frame_yaw_deg": self.frame_yaw_deg,
            "pitch_up_deg": self.pitch_up_deg,
            "roll_ccw_deg": self.roll_ccw_deg,
            "floor_z": self.floor_z,
            "label": self.label,
            "canonical_family": self.canonical_family,
            "category": self.category,
            "fit_mode": self.fit_mode,
            "hazard_level": self.hazard_level,
            "blocks_nav": self.blocks_nav,
            "coverage": self.coverage,
            "quality_score": self.quality_score,
            "clipped": self.clipped,
            "cam_dist_m": self.cam_dist_m,
            "created_t": self.created_t,
            "local_corners_lvl_world": self.local_corners_lvl_world,
            "local_size_lwh": self.local_size_lwh,
            "local_pts_lvl_world": self.local_pts_lvl_world,
            "local_z_lvl_range": self.local_z_lvl_range,
            "note": self.note,
            "affordances": list(self.affordances),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LocalObservation":
        return cls(
            obs_id=str(d["obs_id"]),
            kf_id=int(d["kf_id"]),
            frame_yaw_deg=float(d["frame_yaw_deg"]),
            pitch_up_deg=float(d["pitch_up_deg"]),
            floor_z=float(d["floor_z"]),
            label=str(d["label"]),
            canonical_family=str(d["canonical_family"]),
            category=str(d["category"]),
            fit_mode=str(d["fit_mode"]),
            hazard_level=str(d["hazard_level"]),
            blocks_nav=bool(d["blocks_nav"]),
            coverage=float(d["coverage"]),
            quality_score=float(d["quality_score"]),
            clipped=bool(d.get("clipped", False)),
            cam_dist_m=float(d.get("cam_dist_m", 2.0)),
            created_t=float(d.get("created_t", 0.0)),
            local_corners_lvl_world=d["local_corners_lvl_world"],
            local_size_lwh=[float(v) for v in d["local_size_lwh"]],
            local_pts_lvl_world=d.get("local_pts_lvl_world") or [],
            local_z_lvl_range=[float(v) for v in d.get("local_z_lvl_range") or [-1.0, 0.0]],
            roll_ccw_deg=float(d.get("roll_ccw_deg") or 0.0),
            note=str(d.get("note") or "").strip()[:160],
            affordances=normalize_affordances(
                d.get("affordances"), label=str(d["label"]), category=str(d["category"]),
            ),
        )


_MAJOR_ENTITY_CATEGORIES = frozenset({"furniture", "mirror", "doorway", "portal", "hazard_zone"})
VALID_AFFORDANCES: tuple[str, ...] = ("sit", "mirror", "portal", "door", "screen", "interact")
_VALID_AFFORDANCE_SET = frozenset(VALID_AFFORDANCES)
_SIT_LABEL_RE = re.compile(r"\b(sofa|couch|chair|stool|bench|ottoman|armchair|seat|beanbag|loveseat|recliner|cushion)\b", re.IGNORECASE)
_DOOR_LABEL_RE = re.compile(r"\b(door|doorway|gate|archway|entrance|exit)\b", re.IGNORECASE)
_SCREEN_LABEL_RE = re.compile(r"\b(tv|television|screen|monitor|video player|projector|whiteboard|display board)\b", re.IGNORECASE)
_INTERACT_EXPLICIT_RE = re.compile(
    r"\b(button|switch|panel|console|keypad|lever|toggle|control|menu|pickup|door|doorway|gate|portal|mirror|sign|kiosk|arcade|vending|radio|piano|guitar|bell|faucet|pen|marker|brush)\b",
    re.IGNORECASE,
)
_PASSIVE_NO_INTERACT_RE = re.compile(
    r"\b(table|worktable|desk|sideboard|shelf|shelving|easel|canvas|painting|portrait|poster|book|books|plant|pot|vase|bottle|cup|bowl|bucket|box|crate|supplies|prop cluster|rock|tree|vine|vines|grass|rug|carpet|curtain|window|clock|pillar|column|statue|cabinet|draped)\b",
    re.IGNORECASE,
)


def normalize_affordances(
    raw: Any = None,
    *,
    label: str = "",
    category: str = "",
) -> list[str]:
    """规范化 VLM 交互属性标签，并对显而易见的家具/镜子/门/传送门/屏幕补齐保守兜底推断。"""
    found: set[str] = set()
    if isinstance(raw, str):
        raw_items: Iterable[Any] = [raw]
    elif isinstance(raw, (list, tuple, set)):
        raw_items = raw
    else:
        raw_items = ()
    for item in raw_items:
        tok = str(item or "").strip().lower()
        if tok in _VALID_AFFORDANCE_SET:
            found.add(tok)
    cat_l = str(category or "").strip().lower()
    lbl_l = str(label or "").strip().lower()
    if cat_l == "mirror" or "mirror" in lbl_l:
        found.add("mirror")
    if cat_l == "portal" or "portal" in lbl_l:
        found.add("portal")
    if cat_l == "doorway" or _DOOR_LABEL_RE.search(lbl_l):
        found.add("door")
    if _SIT_LABEL_RE.search(lbl_l):
        found.add("sit")
    if _SCREEN_LABEL_RE.search(lbl_l):
        found.add("screen")
    # 抑制 VLM 对普通静物（桌/架/画架/书/盆栽等）泛化标出 interact，避免挤占 INTERACT 槽位
    if "interact" in found and _PASSIVE_NO_INTERACT_RE.search(lbl_l) and not _INTERACT_EXPLICIT_RE.search(lbl_l):
        found.discard("interact")
    return [a for a in VALID_AFFORDANCES if a in found]


def _bbox_overlaps_excluded(box_1000: Sequence[float], excluded_norm: Sequence[Sequence[float]]) -> bool:
    """判断 0..1000 语义框是否与任意 0..1 动态人物框高度重叠（避免把静止玩家建成静态家具）。"""
    if not excluded_norm or len(box_1000) < 4:
        return False
    x1, y1, x2, y2 = (float(box_1000[i]) / 1000.0 for i in range(4))
    if x2 <= x1 or y2 <= y1:
        return False
    area_b = (x2 - x1) * (y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    for eb in excluded_norm:
        if not isinstance(eb, (list, tuple)) or len(eb) < 4:
            continue
        ex1, ey1, ex2, ey2 = (float(eb[i]) for i in range(4))
        if ex2 <= ex1 or ey2 <= ey1:
            continue
        ix1, iy1 = max(x1, ex1), max(y1, ey1)
        ix2, iy2 = min(x2, ex2), min(y2, ey2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        inter = (ix2 - ix1) * (iy2 - iy1)
        area_e = (ex2 - ex1) * (ey2 - ey1)
        iou = inter / max(1e-9, area_b + area_e - inter)
        if iou >= 0.45:
            return True
        if (ex1 <= cx <= ex2 and ey1 <= cy <= ey2) and (inter / max(1e-9, area_b)) >= 0.50:
            return True
    return False


def classify_entity_tier(
    category: str,
    fit_mode: str,
    size_lwh: Sequence[float],
    blocks_nav: bool = False,
) -> str:
    """将 3D 语义实体分为 ``major``（主家具/出入口/镜子/大件装饰/危险区）与 ``prop``（细碎小物件）。"""
    if blocks_nav or str(category or "").strip().lower() in _MAJOR_ENTITY_CATEGORIES:
        return "major"
    vals: list[float] = []
    for v in (size_lwh or ())[:3]:
        try:
            fv = abs(float(v))
            if math.isfinite(fv):
                vals.append(fv)
        except (TypeError, ValueError):
            pass
    horiz = max(vals[:2], default=0.0)
    height = vals[2] if len(vals) >= 3 else 0.0
    if horiz >= 0.55 or height >= 0.85:
        return "major"
    if str(fit_mode or "").strip().lower() == "floor_patch" and horiz >= 0.45:
        return "major"
    return "prop"


@dataclass
class SemanticEntity:
    """对外暴露的稳定 3D 语义实体（由底层 ``LocalObservation`` + 最新 ``T_map`` 派生）。"""

    entity_id: str
    label: str
    canonical_family: str
    category: str
    hazard_level: str
    blocks_nav: bool
    navigable: bool
    fit_mode: str
    best_kf_id: int
    best_obs_id: str
    obs_ids: list[str]
    kf_ids: list[int]
    center_map_world: list[float]
    size_lwh: list[float]
    footprint_map_world: list[list[float]]
    corners_8_map_world: list[list[float]]
    confidence: float
    last_seen_t: float
    is_overhead: bool = False
    min_height_m: float = 0.0
    hard_kf_ids: list[int] = field(default_factory=list)
    tier: str = "major"
    note: str = ""
    affordances: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "label": self.label,
            "canonical_family": self.canonical_family,
            "category": self.category,
            "tier": self.tier,
            "note": self.note,
            "affordances": list(self.affordances),
            "hazard_level": self.hazard_level,
            "blocks_nav": self.blocks_nav,
            "navigable": self.navigable,
            "fit_mode": self.fit_mode,
            "best_kf_id": self.best_kf_id,
            "best_obs_id": self.best_obs_id,
            "obs_ids": self.obs_ids,
            "kf_ids": self.kf_ids,
            "hard_kf_ids": self.hard_kf_ids,
            "center_map_world": self.center_map_world,
            "size_lwh": self.size_lwh,
            "footprint_map_world": self.footprint_map_world,
            "corners_8_map_world": self.corners_8_map_world,
            "confidence": self.confidence,
            "last_seen_t": self.last_seen_t,
            "is_overhead": self.is_overhead,
            "min_height_m": self.min_height_m,
        }


class IncrementalSemanticMap:
    """线程安全的在线增量 3D 语义 OBB 地图（零 GPU 显存、零 ``research/`` 依赖）。"""

    def __init__(self, cfg: SemanticConfig | None = None, *, session_id: str = "s0") -> None:
        self.cfg = cfg or SemanticConfig()
        self._lock = threading.RLock()
        # 仅在 _lock 外获取，串行化重投影与 merge_map_obbs，严禁持 _lock 时反拿 _rebuild_lock。
        self._rebuild_lock = threading.Lock()
        self._mut_ver: int = 0
        self._session_id = str(session_id)

        self._poses: dict[int, np.ndarray] = {}
        self._tickets: dict[int, _TicketState] = {}
        self._cov_grid: set[tuple[int, int, int]] = set()
        self._revisit_times: deque[float] = deque()

        self._manh_samples: dict[int, tuple[float, float]] = {}
        self._map_manh_rad: float | None = None
        self._map_manh_conf: float = 0.0
        self._applied_manh_rad: float | None = None
        self._applied_manh_conf: float = 0.0
        self._manhattan_refit_count: int = 0

        self._observations: dict[str, LocalObservation] = {}
        self._obs_seq: int = 0
        self._kf_summaries: dict[int, str] = {}
        self._kf_room_zones: dict[int, str] = {}
        self._entities: dict[str, SemanticEntity] = {}
        self._prev_obs_to_eid: dict[str, str] = {}
        self._prev_eid_size: dict[str, int] = {}
        self._merged_into: dict[str, str] = {}
        self._walked_cleared_obs: set[str] = set()
        self._mirror_cleared_obs: set[str] = set()
        self._co_exclude: set[tuple[str, str]] = set()
        self._next_eid: int = 1
        self._revision: int = 0

        # 可观测统计
        self._skip_counts: dict[str, int] = {}
        self._reserved_total: int = 0
        self._reserved_revisit: int = 0
        self._committed_kfs: int = 0
        self._vlm_landmarks_total: int = 0
        self._rejected_total: int = 0
        self._rejected_reasons: dict[str, int] = {}
        self._released_tickets: int = 0
        self._stale_commits: int = 0
        self._obs_evicted_topk: int = 0
        self._obs_carved: int = 0
        self._rebuild_count: int = 0
        self._rebuild_ms_hist: deque[float] = deque(maxlen=256)
        self._loop_rebuilds: int = 0

    @property
    def session_id(self) -> str:
        with self._lock:
            return self._session_id

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def reset_session(self, new_session_id: str) -> None:
        """切换世界或头像缩放重开会话：递增代际号并清空状态，旧会话在途 VLM 回包将自动丢弃。"""
        with self._lock:
            self._session_id = str(new_session_id)
            self._poses.clear()
            self._tickets.clear()
            self._cov_grid.clear()
            self._revisit_times.clear()
            self._manh_samples.clear()
            self._map_manh_rad = None
            self._map_manh_conf = 0.0
            self._applied_manh_rad = None
            self._applied_manh_conf = 0.0
            self._observations.clear()
            self._kf_summaries.clear()
            self._kf_room_zones.clear()
            self._entities.clear()
            self._prev_obs_to_eid.clear()
            self._prev_eid_size.clear()
            self._merged_into.clear()
            self._walked_cleared_obs.clear()
            self._mirror_cleared_obs.clear()
            self._co_exclude.clear()
            self._vlm_landmarks_total = 0
            self._rejected_total = 0
            self._rejected_reasons.clear()
            self._next_eid = 1
            self._mut_ver += 1
            self._revision += 1

    def close_session(self) -> None:
        """结束当前会话（停止接收迟到的在途 VLM 回包），但保留已建实体与互斥表供 UI 只读查看与落盘。"""
        with self._lock:
            self._session_id = f"{self._session_id}__closed"
            self._tickets = {k: st for k, st in self._tickets.items() if st.status == "completed"}
            self._rebuild_cov_grid_locked()

    def _inc_skip(self, reason: str) -> None:
        self._skip_counts[reason] = self._skip_counts.get(reason, 0) + 1

    def _rebuild_cov_grid_locked(self) -> None:
        grid: set[tuple[int, int, int]] = set()
        ws = self.cfg.world_scale
        cell = self.cfg.cov_cell_world_m
        for k, st in self._tickets.items():
            T = self._poses.get(k)
            if T is None:
                continue
            grid.update(_cov_keys_in_map(st.ticket.local_cov_xy_tr, T, ws, cell_m=cell))
        self._cov_grid = grid

    def _update_manhattan_locked(self, kf_id: int, pts_lvl_world: np.ndarray, floor_z: float, yaw_deg: float) -> bool:
        """登记单帧墙角样本；若全局主轴收敛或偏移 > 阈值，原地重拟合全部历史观测并返回 True。"""
        # 已用足够多的干净帧稳固锁定主轴、或在曲面世界攒满 96 帧样本后不再无限追加（防长会话膨胀）
        if len(self._manh_samples) >= 96:
            return False
        if (
            self._applied_manh_rad is not None
            and len(self._manh_samples) >= 64
            and self._map_manh_conf >= 0.72
        ):
            return False
        if kf_id not in self._manh_samples:
            myaw, mconf = estimate_local_manhattan_yaw(pts_lvl_world, floor_z)
            if myaw is not None and mconf >= 0.45:
                map_ang = (math.degrees(myaw) + yaw_deg) % 90.0
                self._manh_samples[kf_id] = (map_ang, float(mconf))
        if len(self._manh_samples) < self.cfg.manhattan_min_samples:
            return False
        new_rad, new_conf = compute_global_manhattan_rad(
            list(self._manh_samples.values()),
            min_r_vec=self.cfg.manhattan_min_conf,
            trim_deg=15.0,
        )
        self._map_manh_rad = new_rad
        self._map_manh_conf = new_conf
        if new_rad is None:
            return False
        changed = self._applied_manh_rad is None or (
            _angle_diff_mod90_deg(math.degrees(new_rad), math.degrees(self._applied_manh_rad))
            >= self.cfg.manhattan_refit_delta_deg
        )
        if not changed:
            return False
        self._applied_manh_rad = new_rad
        self._applied_manh_conf = new_conf
        if self._observations:
            self._refit_observations_to_manhattan_locked(new_rad, new_conf)
            return True
        return False

    def _refit_observations_to_manhattan_locked(self, map_manh_rad: float, map_manh_conf: float) -> None:
        """用最新全局曼哈顿主轴原地重拟合已入库的局部观测，使早期单帧框自动回正。"""
        self._manhattan_refit_count += 1
        self._mut_ver += 1
        for obs in self._observations.values():
            local_yaw = (map_manh_rad - math.radians(obs.frame_yaw_deg)) % (math.pi / 2.0)
            c8_cur = np.asarray(obs.local_corners_lvl_world, dtype=np.float64)
            fp_cur = c8_cur[:4, :2]
            e0 = fp_cur[1] - fp_cur[0]
            e1 = fp_cur[2] - fp_cur[1]
            v_long = e0 if math.hypot(float(e0[0]), float(e0[1])) >= math.hypot(float(e1[0]), float(e1[1])) else e1
            cur_deg = math.degrees(math.atan2(float(v_long[1]), float(v_long[0]))) % 90.0
            tgt_deg = math.degrees(local_yaw) % 90.0
            cur_diff = _angle_diff_mod90_deg(cur_deg, tgt_deg)
            delta = ((tgt_deg - cur_deg + 45.0) % 90.0) - 45.0
            # 已对齐到目标主轴（<= 1.5°）的框保留原始全点云拟合，避免重复扰动
            if cur_diff <= 1.5:
                continue
            # 已接近目标主轴（<= 12°）的框直接绕中心微旋对齐：避免用下采样 96 点重拟合时因面积比波动反而“退对齐”拧歪
            if cur_diff <= 12.0 or obs.fit_mode == "wall_plane":
                if cur_diff <= 15.0:
                    ctr = fp_cur.mean(axis=0)
                    r = math.radians(delta)
                    rot = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]], dtype=np.float64)
                    fp_new = (fp_cur - ctr) @ rot.T + ctr
                    z0, z1 = float(obs.local_z_lvl_range[0]), float(obs.local_z_lvl_range[1])
                    c8, _, _, lwh, _ = _box_corners_from_rect(fp_new, z0, max(z0 + 0.08, z1))
                    obs.local_corners_lvl_world = c8
                    obs.local_size_lwh = list(lwh)
                continue
            if obs.fit_mode in ("solid_obb", "floor_patch") and len(obs.local_pts_lvl_world) >= 6:
                pts = np.asarray(obs.local_pts_lvl_world, dtype=np.float64)
                min_s = 0.18 if obs.fit_mode == "floor_patch" else 0.12
                ratio = 1.95 if obs.fit_mode == "floor_patch" else 1.85
                rect4 = _fit_2d_obb(
                    pts[:, :2],
                    min_side=min_s,
                    manhattan_yaw_rad=local_yaw,
                    manhattan_conf=map_manh_conf,
                    manhattan_area_ratio_max=ratio,
                )
                ne0, ne1 = rect4[1] - rect4[0], rect4[2] - rect4[1]
                nv = ne0 if math.hypot(float(ne0[0]), float(ne0[1])) >= math.hypot(float(ne1[0]), float(ne1[1])) else ne1
                new_diff = _angle_diff_mod90_deg(math.degrees(math.atan2(float(nv[1]), float(nv[0]))) % 90.0, tgt_deg)
                # 仅当新框确实更贴近目标主轴时才替换，杜绝重拟合把框拧歪
                if new_diff < cur_diff - 1.0:
                    z0, z1 = float(obs.local_z_lvl_range[0]), float(obs.local_z_lvl_range[1])
                    c8, _, _, lwh, _ = _box_corners_from_rect(rect4, z0, max(z0 + 0.08, z1))
                    obs.local_corners_lvl_world = c8
                    obs.local_size_lwh = list(lwh)

    def _can_revisit_locked(self, now_s: float) -> bool:
        ttl = self.cfg.revisit_ttl_s
        if ttl is None or ttl <= 0.0:
            return False
        while self._revisit_times and (now_s - self._revisit_times[0]) > 60.0:
            self._revisit_times.popleft()
        return len(self._revisit_times) < int(max(1, math.floor(self.cfg.max_revisits_per_min)))

    def try_reserve_keyframe(
        self,
        kf_id: int,
        pts_cam_track: np.ndarray,
        T_map: np.ndarray,
        *,
        refresh: bool = False,
        yaw_rate_dps: float = 0.0,
        now_s: float | None = None,
        skip_novelty_gate: bool = False,
    ) -> CoverageTicket | None:
        """原子判定该关键帧是否值得派发给云端 VLM；通过则立刻写入 ``in-flight`` 占位并返回票据。"""
        t_now = time.monotonic() if now_s is None else float(now_s)
        c = self.cfg
        T_copy = np.asarray(T_map, dtype=np.float64).copy()
        yaw_deg, pitch_deg, roll_deg = _pose_yaw_pitch_roll_deg(T_copy)

        with self._lock:
            self._poses[int(kf_id)] = T_copy

            if refresh:
                self._inc_skip("refresh")
                return None
            if not (abs(float(pitch_deg)) <= c.max_abs_pitch_deg):
                self._inc_skip("pitch")
                return None
            if not (abs(float(roll_deg)) <= c.max_abs_roll_deg):
                self._inc_skip("roll")
                return None
            if not (abs(float(yaw_rate_dps)) <= c.max_yaw_rate_dps):
                self._inc_skip("fast_turn")
                return None
            pts = np.asarray(pts_cam_track, dtype=np.float32)
            if len(pts) < c.min_points_for_vlm:
                self._inc_skip("few_pts")
                return None

            # 1/4 抽稀检测 L/R 异步撕裂（快速且准确）
            sub_lvl = depitch_points(pts[::4] * c.world_scale, pitch_deg, roll_deg)
            torn, floor_z, _ = detect_stereo_tear(sub_lvl, c.default_eye_height_m)
            if torn:
                self._inc_skip("stereo_tear")
                return None

            # 即使本帧最终不送 VLM，也顺手贡献墙角样本加速全局曼哈顿主轴收敛
            refitted = self._update_manhattan_locked(int(kf_id), sub_lvl, floor_z, yaw_deg)
            if refitted:
                self._rebuild_entities_locked()

            in_flight_n = sum(1 for st in self._tickets.values() if st.status == "in_flight")
            if in_flight_n >= c.max_in_flight:
                self._inc_skip("max_in_flight")
                return None

            existing = self._tickets.get(int(kf_id))
            if existing is not None:
                self._inc_skip("same_kf")
                return None

            # 门控 A：位姿邻近（对比所有已完成 & 在途关键帧的最新 T_map）
            pos_w = T_copy[:2, 3] * c.world_scale
            nearest_close_dist = 999.0
            nearest_close_age = 0.0
            blocked_by_in_flight = False
            any_within_nov_rad = False

            for ok_kf, st in self._tickets.items():
                To = self._poses.get(ok_kf)
                if To is None:
                    continue
                op_w = To[:2, 3] * c.world_scale
                d = float(np.hypot(pos_w[0] - op_w[0], pos_w[1] - op_w[1]))
                if d <= c.novelty_check_radius_m:
                    any_within_nov_rad = True
                oyaw, _ = _pose_yaw_pitch_deg(To)
                dy = abs(_wrap_deg(yaw_deg - oyaw))
                if d < c.min_dist_world_m and dy < c.min_yaw_deg:
                    if st.status == "in_flight":
                        blocked_by_in_flight = True
                        break
                    age = max(0.0, t_now - st.completed_t)
                    if d < nearest_close_dist:
                        nearest_close_dist = d
                        nearest_close_age = age

            if blocked_by_in_flight:
                self._inc_skip("in_flight_nearby")
                return None

            is_revisit = False
            if nearest_close_dist < c.min_dist_world_m:
                ttl = c.revisit_ttl_s
                if ttl is not None and ttl > 0.0 and nearest_close_age >= ttl and self._can_revisit_locked(t_now):
                    is_revisit = True
                else:
                    self._inc_skip("pose_covered")
                    return None

            # 门控 B：2D 朝向视锥新颖度（防止换个站位重复拍同一面已被标满的墙）
            local_cov = _extract_local_cov_voxels(
                pts,
                c.world_scale,
                pitch_deg,
                floor_z,
                roll_ccw_deg=roll_deg,
                cell_m=c.cov_cell_world_m,
                max_range_m=c.max_range_world_m - 0.2,
            )
            if len(local_cov) < c.min_cov_voxels:
                self._inc_skip("empty_view")
                return None

            keys = _cov_keys_in_map(local_cov, T_copy, c.world_scale, cell_m=c.cov_cell_world_m)
            unseen = keys - self._cov_grid
            novel_ratio = len(unseen) / max(1, len(keys))
            if (not skip_novelty_gate) and (not is_revisit) and any_within_nov_rad and novel_ratio < c.min_novel_ratio:
                self._inc_skip("frustum_covered")
                return None

            # 通过全部门控 → 立即登记 in-flight 占位并刷入覆盖栅格
            ticket = CoverageTicket(
                session_id=self._session_id,
                kf_id=int(kf_id),
                reserved_t=t_now,
                is_revisit=is_revisit,
                novel_ratio=round(novel_ratio, 3),
                local_cov_xy_tr=local_cov,
                pitch_up_deg=pitch_deg,
                yaw_ccw_deg=yaw_deg,
                floor_z=floor_z,
                roll_ccw_deg=roll_deg,
            )
            self._tickets[int(kf_id)] = _TicketState(ticket=ticket, status="in_flight")
            self._cov_grid.update(keys)
            self._reserved_total += 1
            if is_revisit:
                self._reserved_revisit += 1
                self._revisit_times.append(t_now)
            return ticket

    def release_ticket(self, ticket: CoverageTicket) -> None:
        """VLM 请求超时/失败/取消时释放占位并回滚其覆盖栅格。"""
        with self._lock:
            if ticket.session_id != self._session_id:
                return
            st = self._tickets.get(ticket.kf_id)
            if st is None or st.status != "in_flight":
                return
            del self._tickets[ticket.kf_id]
            self._released_tickets += 1
            self._rebuild_cov_grid_locked()

    def commit_vlm_result(
        self,
        ticket: CoverageTicket,
        landmarks: list[dict[str, Any]],
        pts_cam_track_snapshot: np.ndarray,
        intrinsics: IntrinsicsLike,
        *,
        now_s: float | None = None,
        scene_summary: str | None = None,
        room_zone: str | None = None,
        exclude_bboxes_norm: Sequence[Sequence[float]] = (),
    ) -> dict[str, Any]:
        """提交异步云端 VLM 返回的 2D 框：使用拍摄快照提取局部 3D OBB，并懒绑定此刻最新 ``T_map[kf_id]``。"""
        t_now = time.monotonic() if now_s is None else float(now_s)
        c = self.cfg

        with self._lock:
            if ticket.session_id != self._session_id:
                self._stale_commits += 1
                return {"accepted": False, "reason": "stale_session", "added": 0}
            if ticket.kf_id not in self._poses:
                self.release_ticket(ticket)
                return {"accepted": False, "reason": "missing_pose", "added": 0}
            g_rad = self._applied_manh_rad
            g_conf = self._applied_manh_conf

        g_local_yaw = (
            (g_rad - math.radians(ticket.yaw_ccw_deg)) % (math.pi / 2.0)
            if g_rad is not None
            else None
        )
        filtered_lms: list[dict[str, Any]] = []
        masked_rej: list[dict[str, Any]] = []
        if exclude_bboxes_norm:
            for lm_item in landmarks:
                bx = lm_item.get("bbox_2d") if isinstance(lm_item, dict) else None
                if isinstance(bx, (list, tuple)) and _bbox_overlaps_excluded(bx, exclude_bboxes_norm):
                    masked_rej.append({"label": str(lm_item.get("label") or ""), "reason": "dynamic_person_mask"})
                else:
                    filtered_lms.append(lm_item)
        else:
            filtered_lms = list(landmarks)
        # 在锁外做重几何计算（RANSAC / minAreaRect），避免阻塞主建图线程读取实体
        accepted, rejected, fmeta = extract_frame_obbs(
            filtered_lms,
            pts_cam_track_snapshot,
            intrinsics,
            world_scale=c.world_scale,
            pitch_up_deg=ticket.pitch_up_deg,
            roll_ccw_deg=ticket.roll_ccw_deg,
            default_eye_height_m=c.default_eye_height_m,
            max_range_world_m=c.max_range_world_m,
            global_manhattan_yaw_rad=g_local_yaw,
            global_manhattan_conf=g_conf,
        )
        if masked_rej:
            rejected = list(rejected) + masked_rej

        with self._lock:
            if ticket.session_id != self._session_id:
                self._stale_commits += 1
                return {"accepted": False, "reason": "stale_session", "added": 0}

            st = self._tickets.get(ticket.kf_id)
            if st is not None:
                st.status = "completed"
                st.completed_t = t_now
            else:
                self._tickets[ticket.kf_id] = _TicketState(ticket=ticket, status="completed", completed_t=t_now)
                self._rebuild_cov_grid_locked()
            self._committed_kfs += 1
            self._vlm_landmarks_total += len(landmarks)
            if scene_summary is not None:
                sum_s = " ".join(str(scene_summary).strip().split())[:200]
                if sum_s:
                    self._kf_summaries[int(ticket.kf_id)] = sum_s
            if room_zone is not None:
                rz_s = " ".join(str(room_zone).strip().lower().split())[:32]
                if rz_s:
                    self._kf_room_zones[int(ticket.kf_id)] = rz_s
            for rj in rejected:
                self._rejected_total += 1
                r_raw = str((rj.get("reason") if isinstance(rj, dict) else rj) or "unknown")
                r_key = r_raw.split("(", 1)[0].strip() or "unknown"
                self._rejected_reasons[r_key] = self._rejected_reasons.get(r_key, 0) + 1

            added = 0
            for lm, obb, cl_pts in accepted:
                lbl = str(lm["label"])
                cat = str(lm.get("category") or "prop")
                haz, blk = classify_hazard_level(lbl, cat)
                bx1, by1, bx2, by2 = (float(v) for v in lm["bbox_2d"])
                clipped = (bx1 <= 12.0) or (bx2 >= 988.0) or (by1 <= 12.0) or (by2 >= 988.0)
                cam_dist = max(0.6, math.hypot(obb.center_xyz[0], obb.center_xyz[1]))
                # 1.6 m 以内贴脸视角不再额外加分，并加重裁切惩罚，避免扶手/桌角裁切帧盖过完整视角
                eff_dist = max(1.6, cam_dist)
                q_score = float(obb.coverage_ratio) * (0.50 if clipped else 1.25) / (eff_dist ** 0.7)

                self._obs_seq += 1
                obs_id = f"obs_{ticket.kf_id}_{self._obs_seq}"
                zs = [p[2] for p in obb.corners_8]
                self._observations[obs_id] = LocalObservation(
                    obs_id=obs_id,
                    kf_id=int(ticket.kf_id),
                    frame_yaw_deg=ticket.yaw_ccw_deg,
                    pitch_up_deg=ticket.pitch_up_deg,
                    floor_z=float(fmeta.get("floor_z", ticket.floor_z)),
                    label=lbl,
                    canonical_family=canonical_label_family(lbl),
                    category=cat,
                    fit_mode=obb.fit_mode,
                    hazard_level=haz,
                    blocks_nav=blk,
                    coverage=float(obb.coverage_ratio),
                    quality_score=round(q_score, 4),
                    clipped=clipped,
                    cam_dist_m=round(cam_dist, 3),
                    created_t=t_now,
                    local_corners_lvl_world=obb.corners_8,
                    local_size_lwh=list(obb.size_lwh),
                    local_pts_lvl_world=_downsample_pts(cl_pts, max_n=96),
                    local_z_lvl_range=[round(float(min(zs)), 4), round(float(max(zs)), 4)],
                    roll_ccw_deg=ticket.roll_ccw_deg,
                    note=" ".join(str(lm.get("note") or "").strip().split())[:160],
                    affordances=normalize_affordances(lm.get("affordances"), label=lbl, category=cat),
                )
                added += 1

            # 若锁外期间已应用的全局曼哈顿主轴发生确立或跳变，立刻补对齐观测
            if self._applied_manh_rad is not None and self._applied_manh_rad != g_rad and added > 0:
                self._refit_observations_to_manhattan_locked(self._applied_manh_rad, self._applied_manh_conf)

            need_rebuild = bool(added > 0 or ticket.is_revisit)
            if need_rebuild:
                self._mut_ver += 1
            ent_n = len(self._entities)
            rev_n = self._revision

        if need_rebuild:
            self._rebuild_entities_unlocked()
            with self._lock:
                ent_n = len(self._entities)
                rev_n = self._revision

        return {
            "accepted": True,
            "kf_id": ticket.kf_id,
            "added": added,
            "rejected": len(rejected),
            "entities": ent_n,
            "revision": rev_n,
        }

    def update_poses(self, poses: dict[int, np.ndarray], *, force_rebuild: bool = False) -> dict[str, Any]:
        """挂接 ``LoopCloser`` 回环回调：更新位姿表，若锚定关键帧发生位移则幂等重投影与重聚类。"""
        with self._lock:
            ws = self.cfg.world_scale
            anchored = set(self._tickets.keys()) | {o.kf_id for o in self._observations.values()}
            max_shift = 0.0
            for k, T in poses.items():
                ki = int(k)
                T_new = np.asarray(T, dtype=np.float64).copy()
                if ki in anchored and ki in self._poses:
                    shift = float(np.linalg.norm(T_new[:3, 3] - self._poses[ki][:3, 3])) * ws
                    if shift > max_shift:
                        max_shift = shift
                self._poses[ki] = T_new

            if not force_rebuild and max_shift < self.cfg.pose_rebuild_min_shift_m:
                return {"rebuilt": False, "max_shift_m": round(max_shift, 4), "entities": len(self._entities)}

            self._rebuild_cov_grid_locked()
            self._loop_rebuilds += 1
            self._mut_ver += 1

        dt_ms = self._rebuild_entities_unlocked()
        with self._lock:
            ent_n = len(self._entities)
            rev_n = self._revision
        return {
            "rebuilt": True,
            "max_shift_m": round(max_shift, 4),
            "rebuild_ms": round(dt_ms, 2),
            "entities": ent_n,
            "revision": rev_n,
        }

    @staticmethod
    def _project_and_merge_obbs(
        obs_list: list[LocalObservation],
        poses: dict[int, np.ndarray],
        co_exclude: set[tuple[str, str]],
        ws: float,
        map_manh_rad: float | None,
        map_manh_conf: float,
    ) -> tuple[list[dict[str, Any]], set[tuple[str, str]]]:
        """纯计算：将快照中的局部观测重投影到地图系并执行 ``merge_map_obbs``（不持有 ``self._lock``）。"""
        items: list[dict[str, Any]] = []
        for obs in obs_list:
            T = poses.get(obs.kf_id)
            if T is None:
                continue
            c8_map = _lvl_to_map_points(
                np.asarray(obs.local_corners_lvl_world, dtype=np.float32),
                T,
                ws,
                obs.pitch_up_deg,
                roll_ccw_deg=obs.roll_ccw_deg,
            )
            pts_map = (
                _lvl_to_map_points(
                    np.asarray(obs.local_pts_lvl_world, dtype=np.float32),
                    T,
                    ws,
                    obs.pitch_up_deg,
                    roll_ccw_deg=obs.roll_ccw_deg,
                )
                if obs.local_pts_lvl_world
                else None
            )
            fp_map = c8_map[:4, :2]
            items.append(
                {
                    "obs_id": obs.obs_id,
                    "kf_id": obs.kf_id,
                    "label": obs.label,
                    "canonical_family": obs.canonical_family,
                    "category": obs.category,
                    "hazard_level": obs.hazard_level,
                    "blocks_nav": obs.blocks_nav,
                    "navigable": (not obs.blocks_nav),
                    "fit_mode": obs.fit_mode,
                    "size_lwh": obs.local_size_lwh,
                    "coverage": obs.coverage,
                    "quality_score": obs.quality_score,
                    "clipped": bool(obs.clipped),
                    "center_map_world": [round(float(v), 3) for v in c8_map.mean(axis=0)],
                    "footprint_map_world": [[round(float(x), 3), round(float(y), 3)] for x, y in fp_map],
                    "corners_8_map_world": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in c8_map],
                    "_pts_map": pts_map,
                }
            )

        active_item_ids = {it["obs_id"] for it in items}
        co_excl = {
            (oa, ob) if oa < ob else (ob, oa)
            for oa, ob in co_exclude
            if oa in active_item_ids and ob in active_item_ids and oa != ob
        }
        merged_raw = merge_map_obbs(
            items,
            map_manh_rad=map_manh_rad,
            map_manh_conf=map_manh_conf,
            co_exclude=co_excl,
        )
        return merged_raw, co_excl

    def _rebuild_entities_unlocked(self) -> float:
        """在 ``self._lock`` 外执行重投影与 ``merge_map_obbs``，避免阻塞建图线程读/写锁。"""
        with self._rebuild_lock:
            for attempt in range(3):
                t0 = time.perf_counter()
                with self._lock:
                    snap_sid = self._session_id
                    snap_ver = self._mut_ver
                    ws = self.cfg.world_scale
                    manh_rad = self._applied_manh_rad
                    manh_conf = self._applied_manh_conf
                    obs_snap = [
                        copy.copy(o)
                        for o in sorted(self._observations.values(), key=lambda o: (o.kf_id, o.obs_id))
                    ]
                    poses_snap = {o.kf_id: self._poses[o.kf_id].copy() for o in obs_snap if o.kf_id in self._poses}
                    co_snap = set(self._co_exclude)
                merged_raw, co_excl = self._project_and_merge_obbs(
                    obs_snap, poses_snap, co_snap, ws, manh_rad, manh_conf,
                )
                with self._lock:
                    if self._session_id != snap_sid:
                        return 0.0
                    if self._mut_ver == snap_ver:
                        return self._apply_merged_obbs_locked(merged_raw, co_excl, t0)
                    if attempt == 2:
                        return self._rebuild_entities_locked()
            return 0.0

    def _rebuild_entities_locked(self) -> float:
        t0 = time.perf_counter()
        obs_sorted = sorted(self._observations.values(), key=lambda o: (o.kf_id, o.obs_id))
        merged_raw, co_excl = self._project_and_merge_obbs(
            obs_sorted, self._poses, self._co_exclude,
            self.cfg.world_scale, self._applied_manh_rad, self._applied_manh_conf,
        )
        return self._apply_merged_obbs_locked(merged_raw, co_excl, t0)

    def _apply_merged_obbs_locked(
        self,
        merged_raw: list[dict[str, Any]],
        co_excl: set[tuple[str, str]],
        t0: float,
    ) -> float:
        ws = self.cfg.world_scale

        # 稳定 entity_id 继承：先按观测数降序分配，防止一个旧 ID 被两个分裂簇同时抢走
        claimed_eids: set[str] = set()
        new_entities: dict[str, SemanticEntity] = {}
        new_obs_to_eid: dict[str, str] = {}
        new_eid_size: dict[str, int] = {}
        prev_obs_remaining_by_eid: dict[str, set[str]] = {}
        for oid, eid in self._prev_obs_to_eid.items():
            prev_obs_remaining_by_eid.setdefault(eid, set()).add(oid)

        merged_raw.sort(key=lambda m: (-len(m.get("obs_ids") or []), m["best_kf_id"], m["label"]))
        evict_ids: list[str] = []
        oid_to_ci: dict[str, int] = {}
        kf_to_cis: dict[int, list[int]] = {}
        cluster_meta: list[tuple[str, list[str], str, str]] = []

        for m in merged_raw:
            all_oids = list(m.get("obs_ids") or [])
            oids = list(all_oids)
            all_kfs = {self._observations[oid].kf_id for oid in all_oids if oid in self._observations}
            best_oid = str(m.get("best_obs_id") or (oids[0] if oids else ""))
            # Top-K 观测剪枝：长会话下单个实体最多保留 K 条最高质量观测（始终保住 best_obs）
            k_cap = self.cfg.max_obs_per_entity
            if k_cap > 0 and len(oids) > k_cap:
                ranked = sorted(
                    oids,
                    key=lambda oid: (
                        oid == best_oid,
                        self._observations[oid].quality_score if oid in self._observations else 0.0,
                        self._observations[oid].created_t if oid in self._observations else 0.0,
                    ),
                    reverse=True,
                )
                keep_set = set(ranked[:k_cap])
                for oid in ranked[k_cap:]:
                    if oid in self._observations:
                        evict_ids.append(oid)
                oids = [oid for oid in oids if oid in keep_set]

            # 统计原 entity_id 投票
            votes: dict[str, tuple[int, float, int]] = {}
            for oid in oids:
                peid = self._prev_obs_to_eid.get(oid)
                if peid is None or peid in claimed_eids:
                    continue
                cnt, qsum, psz = votes.get(peid, (0, 0.0, self._prev_eid_size.get(peid, 0)))
                oq = self._observations[oid].quality_score if oid in self._observations else 0.0
                votes[peid] = (cnt + 1, qsum + oq, psz)

            if votes:
                chosen_eid = max(votes.keys(), key=lambda e: (votes[e][0], votes[e][1], votes[e][2], e))
                claimed_eids.add(chosen_eid)
            else:
                chosen_eid = f"ent_{self._next_eid:05d}"
                self._next_eid += 1

            # 记录被本簇完全吸收的旧 entity_id → merged_into 别名转发
            absorbed_candidates = {self._prev_obs_to_eid[oid] for oid in oids if oid in self._prev_obs_to_eid} - {chosen_eid}
            oid_set = set(oids)
            for aeid in absorbed_candidates:
                prev_all = prev_obs_remaining_by_eid.get(aeid) or set()
                if prev_all and prev_all.issubset(oid_set):
                    self._merged_into[aeid] = chosen_eid

            last_t = max((self._observations[oid].created_t for oid in oids if oid in self._observations), default=0.0)
            kf_ids = sorted({self._observations[oid].kf_id for oid in oids if oid in self._observations})
            conf = round(min(1.0, 0.45 + 0.18 * len(kf_ids)), 2)
            c8_ent = list(m["corners_8_map_world"])
            best_o = self._observations.get(best_oid)
            ref_floor = float(best_o.floor_z) if best_o is not None else -abs(self.cfg.default_eye_height_m)
            # 若该关键帧位姿带竖直 z，用相机 z + floor_z 对齐到地图地面
            if best_o is not None and best_o.kf_id in self._poses:
                ref_floor += float(self._poses[best_o.kf_id][2, 3]) * ws
            z_min_ent = min((float(p[2]) for p in c8_ent), default=ref_floor)
            h_min = round(z_min_ent - ref_floor, 2)
            lbl_str = str(m["label"])
            fm_str = str(m["fit_mode"])
            ov_thr = float(self.cfg.overhead_min_height_m)
            if fm_str == "wall_plane" and not is_overhead_label(lbl_str):
                is_ov = h_min >= max(1.85, ov_thr + 0.35)
            else:
                is_ov = (h_min >= ov_thr) or (h_min >= 1.05 and is_overhead_label(lbl_str))
            walked_ok = bool(self._walked_cleared_obs and any(oid in self._walked_cleared_obs for oid in oids))
            haz_lvl = "soft" if walked_ok else str(m["hazard_level"])
            blk_flag = False if walked_ok else bool(m["blocks_nav"])
            nav_flag = False if is_ov else (True if walked_ok else bool(m["navigable"]))
            kf_set = set(kf_ids)
            if walked_ok or not blk_flag:
                hard_kf_ids: list[int] = []
            else:
                raw_hard_kfs = m.get("hard_hazard_kf_ids")
                if raw_hard_kfs is not None:
                    hard_kf_ids = sorted({int(k) for k in raw_hard_kfs if int(k) in kf_set})
                else:
                    hard_kf_ids = sorted({
                        self._observations[oid].kf_id
                        for oid in oids
                        if oid in self._observations
                        and classify_hazard_level(self._observations[oid].label, self._observations[oid].category)[1]
                    })

            cat_str = str(m["category"])
            tier_str = classify_entity_tier(cat_str, fm_str, m["size_lwh"], blk_flag)
            note_str = str(best_o.note).strip() if (best_o is not None and best_o.note) else ""
            if not note_str:
                for oid in sorted(
                    oids,
                    key=lambda x: float(self._observations[x].quality_score) if x in self._observations else 0.0,
                    reverse=True,
                ):
                    ob_n = self._observations.get(oid)
                    if ob_n is not None and ob_n.note:
                        note_str = str(ob_n.note).strip()
                        break

            aff_counts: dict[str, int] = {}
            best_affs: set[str] = set(best_o.affordances) if best_o is not None else set()
            for oid in oids:
                ob_a = self._observations.get(oid)
                if ob_a is None:
                    continue
                for af in ob_a.affordances:
                    aff_counts[af] = aff_counts.get(af, 0) + 1
            voted_affs = [a for a in VALID_AFFORDANCES if aff_counts.get(a, 0) >= 2 or a in best_affs]
            aff_list = normalize_affordances(voted_affs, label=lbl_str, category=cat_str)

            ent = SemanticEntity(
                entity_id=chosen_eid,
                label=lbl_str,
                canonical_family=str(m["canonical_family"]),
                category=cat_str,
                hazard_level=haz_lvl,
                blocks_nav=blk_flag,
                navigable=nav_flag,
                fit_mode=fm_str,
                best_kf_id=int(m["best_kf_id"]),
                best_obs_id=best_oid,
                obs_ids=oids,
                kf_ids=kf_ids,
                center_map_world=list(m["center_map_world"]),
                size_lwh=list(m["size_lwh"]),
                footprint_map_world=list(m["footprint_map_world"]),
                corners_8_map_world=list(m["corners_8_map_world"]),
                confidence=conf,
                last_seen_t=last_t,
                is_overhead=is_ov,
                min_height_m=h_min,
                hard_kf_ids=hard_kf_ids,
                tier=tier_str,
                note=note_str,
                affordances=aff_list,
            )
            ci = len(cluster_meta)
            cluster_meta.append((best_oid, oids, str(m["canonical_family"]), str(m["category"])))
            for oid in all_oids:
                oid_to_ci[oid] = ci
            for kf in all_kfs:
                kf_to_cis.setdefault(kf, []).append(ci)
            new_entities[chosen_eid] = ent
            new_eid_size[chosen_eid] = len(oids)
            for oid in oids:
                new_obs_to_eid[oid] = chosen_eid

        # 兜底：若某个旧 entity_id 在回环重聚类中被拆分并分别并入不同更大簇（未存活且非单一簇子集），
        # 将其转发给承接其最多/质量最高剩余观测的新簇（被 carve 彻底清空的旧 ID 则保持 None）
        for old_eid in self._prev_eid_size:
            if old_eid in new_entities or old_eid in self._merged_into:
                continue
            prev_oids = prev_obs_remaining_by_eid.get(old_eid) or set()
            dest_votes: dict[str, tuple[int, float]] = {}
            for oid in prev_oids:
                neid = new_obs_to_eid.get(oid)
                if neid is None:
                    continue
                cnt, qsum = dest_votes.get(neid, (0, 0.0))
                oq = self._observations[oid].quality_score if oid in self._observations else 0.0
                dest_votes[neid] = (cnt + 1, qsum + oq)
            if dest_votes:
                best_dest = max(dest_votes.keys(), key=lambda e: (dest_votes[e][0], dest_votes[e][1], e))
                self._merged_into[old_eid] = best_dest

        for oid in evict_ids:
            if self._observations.pop(oid, None) is not None:
                self._obs_evicted_topk += 1

        # 维护 SM-4 同帧互斥对：跨 Top-K 淘汰传播到存活观测，防止丢弃共现帧后独立同类物体误合并
        active_obs = set(self._observations.keys())
        excl_cluster_pairs: set[tuple[int, int]] = set()
        for oa, ob in co_excl:
            ci = oid_to_ci.get(oa)
            cj = oid_to_ci.get(ob)
            if ci is not None and cj is not None and ci != cj:
                excl_cluster_pairs.add((ci, cj) if ci < cj else (cj, ci))
        for cis in kf_to_cis.values():
            if len(cis) < 2:
                continue
            for idx_a in range(len(cis)):
                ci = cis[idx_a]
                fam_i, cat_i = cluster_meta[ci][2], cluster_meta[ci][3]
                for idx_b in range(idx_a + 1, len(cis)):
                    cj = cis[idx_b]
                    fam_j, cat_j = cluster_meta[cj][2], cluster_meta[cj][3]
                    if (
                        fam_i == fam_j
                        or cat_i == cat_j
                        or (cat_i in ("decor", "prop") and cat_j in ("decor", "prop"))
                    ):
                        excl_cluster_pairs.add((ci, cj) if ci < cj else (cj, ci))
        max_co_exclude = 8192
        new_co: set[tuple[str, str]] = set()
        sorted_pairs = sorted(excl_cluster_pairs)
        anchors: list[str] = [
            best if best in active_obs else next((o for o in oids_k if o in active_obs), "")
            for best, oids_k, _, _ in cluster_meta
        ]
        for ci, cj in sorted_pairs:
            ba, bb = anchors[ci], anchors[cj]
            if ba and bb and ba != bb:
                new_co.add((ba, bb) if ba < bb else (bb, ba))
                if len(new_co) >= max_co_exclude:
                    break
        if len(new_co) < max_co_exclude:
            for ci, cj in sorted_pairs:
                ba, bb = anchors[ci], anchors[cj]
                if not ba or not bb or ba == bb:
                    continue
                for oa in cluster_meta[ci][1]:
                    if oa != ba and oa != bb and oa in active_obs:
                        new_co.add((oa, bb) if oa < bb else (bb, oa))
                        if len(new_co) >= max_co_exclude:
                            break
                if len(new_co) >= max_co_exclude:
                    break
                for ob in cluster_meta[cj][1]:
                    if ob != bb and ob != ba and ob in active_obs:
                        new_co.add((ba, ob) if ba < ob else (ob, ba))
                        if len(new_co) >= max_co_exclude:
                            break
                if len(new_co) >= max_co_exclude:
                    break
        self._co_exclude = new_co

        self._entities = new_entities
        self._prev_obs_to_eid = new_obs_to_eid
        self._prev_eid_size = new_eid_size
        self._revision += 1
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._rebuild_count += 1
        self._rebuild_ms_hist.append(dt_ms)
        return dt_ms

    def carve_free_space(
        self,
        kf_id: int,
        pts_cam_track: np.ndarray,
        T_map: np.ndarray,
        intrinsics: IntrinsicsLike,
        *,
        now_s: float | None = None,
        fast_turn: bool = False,
        is_dark: bool = False,
        max_points: int = 8000,
    ) -> int:
        """动态小道具（仅 ``category == "prop"``）射线穿透清理：连续穿透旧框中心达阈值则移除幽灵道具。"""
        if fast_turn or is_dark:
            return 0
        t_now = time.monotonic() if now_s is None else float(now_s)
        kf_i = int(kf_id)
        T_copy = np.asarray(T_map, dtype=np.float64)
        _, pitch_deg, roll_deg = _pose_yaw_pitch_roll_deg(T_copy)
        pts_raw = np.asarray(pts_cam_track, dtype=np.float32)
        if pts_raw.ndim != 2 or pts_raw.shape[1] < 3 or len(pts_raw) < 500:
            return 0

        # 1) 在锁内做门控与候选 prop 快照（重投影与撕裂检测全部移出 self._lock）
        with self._lock:
            c = self.cfg
            if not (abs(float(pitch_deg)) <= c.max_abs_pitch_deg and abs(float(roll_deg)) <= c.max_abs_roll_deg):
                return 0
            snap_sid = self._session_id
            ws = float(c.world_scale)
            eye_h = float(c.default_eye_height_m)
            carve_max_range = float(c.carve_max_range_m)
            drift_r = float(c.carve_drift_radius_m)
            clear_margin = float(c.carve_clear_margin_m)
            grace_s = float(c.carve_grace_s)
            grace_kfs = int(c.carve_grace_kfs)
            miss_gap = int(c.carve_miss_kf_gap)
            miss_thr = int(c.carve_miss_threshold)
            cands: list[tuple[str, np.ndarray, np.ndarray, float, float, float]] = []
            for oid, obs in self._observations.items():
                if obs.category != "prop" or obs.fit_mode != "solid_obb" or obs.blocks_nav:
                    continue
                if (t_now - obs.created_t) < grace_s:
                    continue
                if abs(kf_i - obs.kf_id) < grace_kfs:
                    continue
                if kf_i in obs.miss_kfs:
                    continue
                To = self._poses.get(obs.kf_id)
                if To is None:
                    continue
                cands.append((
                    oid,
                    np.asarray(obs.local_corners_lvl_world, dtype=np.float32).copy(),
                    To.copy(),
                    float(obs.pitch_up_deg),
                    float(obs.roll_ccw_deg),
                    float(obs.local_size_lwh[0]),
                ))
        if not cands:
            return 0

        # 2) 在锁外执行单次抽稀、撕裂检测与 O(N_props * N_pts) 投影（避免双重 ::4 削弱地面峰）
        pts_xyz = pts_raw[:, :3]
        cap = int(max_points)
        if cap > 0 and len(pts_xyz) > cap:
            stride = max(1, (len(pts_xyz) + cap - 1) // cap)
            pts = pts_xyz[::stride]
        else:
            pts = pts_xyz
        pts_w = pts * ws
        torn, _, _ = detect_stereo_tear(depitch_points(pts_w, pitch_deg, roll_deg), eye_h)
        if torn:
            return 0

        ok = (
            (pts_w[:, 0] >= 0.35)
            & np.isfinite(pts_w[:, 0])
            & np.isfinite(pts_w[:, 1])
            & np.isfinite(pts_w[:, 2])
        )
        if not np.any(ok):
            return 0
        pw = pts_w[ok]
        u = intrinsics.fx * (-pw[:, 1] / pw[:, 0]) + intrinsics.cx
        v = intrinsics.fy * (-pw[:, 2] / pw[:, 0]) + intrinsics.cy
        x_d = pw[:, 0]

        R = T_copy[:3, :3]
        t = T_copy[:3, 3]
        if not (bool(np.all(np.isfinite(R))) and bool(np.all(np.isfinite(t)))):
            return 0
        ws_safe = max(1e-6, ws)

        hits: list[str] = []
        misses: list[str] = []
        for oid, c8_lvl, To, obs_pitch, obs_roll, size_l in cands:
            c8_map = _lvl_to_map_points(c8_lvl, To, ws, obs_pitch, roll_ccw_deg=obs_roll)
            ctr_map = c8_map.mean(axis=0)
            ctr_cam = ((ctr_map / ws_safe) - t) @ R * ws
            px_cam = float(ctr_cam[0])
            if not (0.65 <= px_cam <= carve_max_range):
                continue
            uc = intrinsics.fx * (-float(ctr_cam[1]) / px_cam) + intrinsics.cx
            vc = intrinsics.fy * (-float(ctr_cam[2]) / px_cam) + intrinsics.cy
            # 按 SLAM 漂移容差半径自适应投影锥（避免近距 10px = 4cm 细射线因 15cm 漂移擦过花瓶）
            r_px = max(12.0, min(70.0, intrinsics.fx * drift_r / px_cam))
            margin_px = max(16.0, min(40.0, r_px * 0.5))
            if not (margin_px <= uc < intrinsics.width - margin_px and margin_px <= vc < intrinsics.height - margin_px):
                continue
            patch = (np.abs(u - uc) <= r_px) & (np.abs(v - vc) <= r_px)
            if int(np.count_nonzero(patch)) < 12:
                continue
            half_l = 0.5 * size_l
            d_front = px_cam - half_l - 0.35
            d_back = px_cam + half_l + clear_margin
            d_near = float(np.percentile(x_d[patch], 5.0))
            if d_front <= d_near <= d_back:
                hits.append(oid)
            elif d_near > d_back:
                misses.append(oid)

        if not hits and not misses:
            return 0

        # 3) 重获锁校验 _session_id 后原子提交命中清零/穿透累加/移除
        removed = 0
        with self._lock:
            if self._session_id != snap_sid:
                return 0
            for oid in hits:
                obs = self._observations.get(oid)
                if obs is not None and obs.miss_kfs:
                    obs.miss_kfs.clear()
            to_drop: list[str] = []
            for oid in misses:
                obs = self._observations.get(oid)
                if obs is None:
                    continue
                if obs.category != "prop" or obs.fit_mode != "solid_obb" or obs.blocks_nav:
                    continue
                if kf_i in obs.miss_kfs:
                    continue
                if (not obs.miss_kfs) or abs(kf_i - obs.miss_kfs[-1]) >= miss_gap:
                    obs.miss_kfs.append(kf_i)
                    if len(obs.miss_kfs) >= miss_thr:
                        to_drop.append(oid)
            for oid in to_drop:
                if self._observations.pop(oid, None) is not None:
                    removed += 1
                    self._obs_carved += 1
            if removed > 0:
                self._mut_ver += 1
        if removed > 0:
            self._rebuild_entities_unlocked()
        return removed

    def resolve_entity_id(self, entity_id: str) -> str | None:
        """透明解析可能已被回环合并吸收的旧 ``entity_id``，返回当前存活的 ID（不存在则返回 ``None``）。"""
        with self._lock:
            cur = str(entity_id)
            seen: set[str] = set()
            while cur not in self._entities and cur in self._merged_into and cur not in seen:
                seen.add(cur)
                cur = self._merged_into[cur]
            return cur if cur in self._entities else None

    def get_entity(self, entity_id: str) -> SemanticEntity | None:
        with self._lock:
            eid = self.resolve_entity_id(entity_id)
            return None if eid is None else self._entities.get(eid)

    def _attach_neighbors_locked(self, dicts: list[dict[str, Any]], k: int = 2, max_dist_m: float = 4.5) -> None:
        all_ents = list(self._entities.values())
        if len(all_ents) <= 1:
            for d in dicts:
                d["neighbors"] = []
            return
        for d in dicts:
            eid = d["entity_id"]
            cx, cy = float(d["center_map_world"][0]), float(d["center_map_world"][1])
            cands: list[tuple[float, str]] = []
            for other in all_ents:
                if other.entity_id == eid or other.is_overhead:
                    continue
                dist = math.hypot(other.center_map_world[0] - cx, other.center_map_world[1] - cy)
                if dist <= max_dist_m:
                    cands.append((dist, other.label))
            cands.sort(key=lambda t: (t[0], t[1]))
            d["neighbors"] = [f"{lbl} ({dist:.1f}m)" for dist, lbl in cands[:k]]

    def viewing_pose_world(self, entity_id: str) -> dict[str, Any] | None:
        """返回实体的观赏站位点（``best_kf_id`` 当时所站的 ``FREE`` 坐标与拍摄朝向），供 ``goto_landmark`` 使用。"""
        with self._lock:
            eid = self.resolve_entity_id(entity_id)
            if eid is None:
                return None
            ent = self._entities.get(eid)
            if ent is None:
                return None
            T = self._poses.get(ent.best_kf_id)
            if T is None:
                return None
            ws = self.cfg.world_scale
            vx = float(T[0, 3]) * ws
            vy = float(T[1, 3]) * ws
            obs = self._observations.get(ent.best_obs_id)
            if obs is not None:
                vyaw = float(obs.frame_yaw_deg)
            else:
                vyaw, _ = _pose_yaw_pitch_deg(T)
            return {
                "entity_id": ent.entity_id,
                "label": ent.label,
                "category": ent.category,
                "best_kf_id": ent.best_kf_id,
                "view_xy_world": [round(vx, 3), round(vy, 3)],
                "view_yaw_deg": round(vyaw, 1),
                "entity_xy_world": [round(float(ent.center_map_world[0]), 3), round(float(ent.center_map_world[1]), 3)],
                "navigable": bool(ent.navigable),
                "blocks_nav": bool(ent.blocks_nav),
            }

    def viewing_poses_world(self, entity_id: str, *, limit: int = 8) -> list[dict[str, Any]]:
        """返回实体的候选观赏站位列表（按主观测 ``best_obs_id`` 优先、其余观测按 ``quality_score`` 降序，按 ``kf_id`` 去重）。

        供 ``goto_landmark`` 在主视点因回环漂移落入贴墙膨胀圈（``goal_too_narrow``）时回退到同一实体的其他观测站位。
        """
        cap = max(1, int(limit))
        with self._lock:
            eid = self.resolve_entity_id(entity_id)
            if eid is None:
                return []
            ent = self._entities.get(eid)
            if ent is None:
                return []
            ordered_obs: list[str] = []
            if ent.best_obs_id:
                ordered_obs.append(ent.best_obs_id)
            rest = [oid for oid in ent.obs_ids if oid != ent.best_obs_id and oid in self._observations]
            rest.sort(key=lambda oid: float(self._observations[oid].quality_score), reverse=True)
            ordered_obs.extend(rest)

            seen_kf: set[int] = set()
            cands: list[tuple[int, float | None]] = []
            for oid in ordered_obs:
                obs = self._observations.get(oid)
                if obs is None or obs.kf_id in seen_kf:
                    continue
                seen_kf.add(obs.kf_id)
                cands.append((int(obs.kf_id), float(obs.frame_yaw_deg)))
            if ent.best_kf_id not in seen_kf:
                seen_kf.add(int(ent.best_kf_id))
                cands.insert(0, (int(ent.best_kf_id), None))
            for kid in ent.kf_ids:
                ik = int(kid)
                if ik not in seen_kf:
                    seen_kf.add(ik)
                    cands.append((ik, None))

            ws = self.cfg.world_scale
            ex = round(float(ent.center_map_world[0]), 3)
            ey = round(float(ent.center_map_world[1]), 3)
            out: list[dict[str, Any]] = []
            for kid, obs_yaw in cands:
                T = self._poses.get(kid)
                if T is None:
                    continue
                vx = float(T[0, 3]) * ws
                vy = float(T[1, 3]) * ws
                vyaw = obs_yaw if obs_yaw is not None else _pose_yaw_pitch_deg(T)[0]
                out.append({
                    "entity_id": ent.entity_id,
                    "label": ent.label,
                    "category": ent.category,
                    "best_kf_id": kid,
                    "view_xy_world": [round(vx, 3), round(vy, 3)],
                    "view_yaw_deg": round(float(vyaw), 1),
                    "entity_xy_world": [ex, ey],
                    "navigable": bool(ent.navigable),
                    "blocks_nav": bool(ent.blocks_nav),
                })
                if len(out) >= cap:
                    break
            return out

    def keyframe_summaries(self) -> dict[int, str]:
        """返回已入库关键帧的 VLM 单句场景摘要（只读快照，零额外 VLM 成本）。"""
        with self._lock:
            return dict(self._kf_summaries)

    def keyframe_room_zones(self) -> dict[int, str]:
        """返回已入库关键帧的房间/功能分区短名（只读快照）。"""
        with self._lock:
            return dict(self._kf_room_zones)

    def list_landmarks(
        self,
        *,
        navigable_only: bool = False,
        category: str | None = None,
        include_neighbors: bool = False,
        include_overhead: bool = False,
        include_props: bool = True,
        affordance: str | None = None,
    ) -> list[dict[str, Any]]:
        """返回供高层 LLM 浏览的当前语义地标清单（默认过滤头顶/天花板吊饰 ``is_overhead``；支持 ``include_props=False`` 与 ``affordance`` 过滤）。"""
        aff_q = None if affordance is None or not str(affordance).strip() else str(affordance).strip().lower()
        with self._lock:
            out = []
            for e in self._entities.values():
                if not include_overhead and e.is_overhead:
                    continue
                if not include_props and e.tier == "prop":
                    continue
                if navigable_only and not e.navigable:
                    continue
                if category is not None and e.category != category:
                    continue
                if aff_q is not None and aff_q not in e.affordances:
                    continue
                out.append(e.to_dict())
            out.sort(key=lambda d: (-len(d["kf_ids"]), d["entity_id"]))
            if include_neighbors:
                self._attach_neighbors_locked(out)
            return out

    def query_landmark(
        self,
        query: str,
        *,
        ref_xy_world: tuple[float, float] | None = None,
        navigable_only: bool = False,
        include_neighbors: bool = False,
        include_overhead: bool = False,
    ) -> list[dict[str, Any]]:
        """按标签关键词、语义族、交互属性或观察备注检索候选地标（若提供 ``ref_xy_world`` 则按距离升序，默认排除高空吊饰）。"""
        q_low = query.lower().strip()
        if not q_low:
            return []
        q_fam = canonical_label_family(q_low)
        with self._lock:
            hits: list[tuple[int, float, dict[str, Any]]] = []
            for e in self._entities.values():
                if not include_overhead and e.is_overhead:
                    continue
                if navigable_only and not e.navigable:
                    continue
                exact = (e.label == q_low) or (q_low in e.label)
                fam_hit = (e.canonical_family == q_fam)
                aff_hit = (q_low in e.affordances)
                note_hit = bool(len(q_low) >= 3 and e.note and q_low in e.note.lower())
                if not (exact or fam_hit or aff_hit or note_hit):
                    continue
                pri = 0 if exact else (1 if (fam_hit or aff_hit) else 2)
                dist = (
                    math.hypot(e.center_map_world[0] - ref_xy_world[0], e.center_map_world[1] - ref_xy_world[1])
                    if ref_xy_world is not None
                    else -float(len(e.kf_ids))
                )
                hits.append((pri, dist, e.to_dict()))
            hits.sort(key=lambda t: (t[0], t[1]))
            out = [h[2] for h in hits]
            if include_neighbors:
                self._attach_neighbors_locked(out)
            return out

    def hazard_fingerprint(self) -> tuple[Any, ...]:
        """返回当前可参与刷写的硬危险实体几何/状态确定性指纹（不可变、可哈希，用于 SM-10 脏检测）。"""
        def _r3(v: float) -> float | str:
            fv = float(v)
            return round(fv, 3) if math.isfinite(fv) else str(fv)

        with self._lock:
            req_kfs = max(1, int(self.cfg.hazard_min_kfs))
            out: list[tuple[Any, ...]] = []
            for e in sorted(self._entities.values(), key=lambda x: x.entity_id):
                if not (e.blocks_nav and not e.is_overhead and len(e.hard_kf_ids) >= req_kfs):
                    continue
                out.append((
                    e.entity_id,
                    e.label,
                    e.hazard_level,
                    bool(e.blocks_nav),
                    bool(e.is_overhead),
                    True,
                    _r3(e.min_height_m),
                    tuple(_r3(v) for v in e.center_map_world),
                    tuple(_r3(v) for v in e.size_lwh),
                    tuple((_r3(p[0]), _r3(p[1])) for p in e.footprint_map_world),
                    tuple((_r3(p[0]), _r3(p[1]), _r3(p[2])) for p in e.corners_8_map_world),
                ))
            return tuple(out)

    def stamp_hard_hazards(
        self,
        grid: NavGrid,
        *, 
        into_grid: bool | None = None,
        min_kfs: int | None = None,
        walked: Iterable[np.ndarray] = (),
        walked_half_m: float = 0.20,
    ) -> int:
        """将经多帧确认的危险区刷入 ``NavGrid``（请在 ``grid.build`` 前调用）。

        三条鲁棒性护栏（避免 2D VLM 把发光地台/玻璃地板误封成死墙）：
        1. 身体踩过一票否决：``walked`` 轨迹（含出生点）只要落入该区域，立即永久撤销 ``blocks_nav`` 并不再刷写；
        2. 默认只写软代价 ``TerrainClass.WATER``（4× 有限代价，A* 优先绕行但永不锁死）；
        3. 仅当显式开启 ``hazard_hard_block``（或 ``into_grid=True``）**且**实测 3D 高度低于地面
           ``>= hazard_hard_drop_m``（默认 0.35 m）时，才写入硬墙 ``OCC`` / ``PIT``。
        """
        req_kfs = max(1, int(self.cfg.hazard_min_kfs if min_kfs is None else min_kfs))
        hard_occ = bool(self.cfg.hazard_hard_block if into_grid is None else into_grid)
        drop_thr = max(0.0, float(self.cfg.hazard_hard_drop_m))
        raw_half = float(walked_half_m)
        half_m = max(0.0, raw_half) if math.isfinite(raw_half) else 0.20
        with self._lock:
            snap_sid = self._session_id
            hazards = [
                e for e in self._entities.values()
                if e.blocks_nav and not e.is_overhead and len(e.hard_kf_ids) >= req_kfs
            ]
        if not hazards:
            return 0
        h, w = grid.grid.shape
        wm: np.ndarray | None = None
        w_list = [np.asarray(p, dtype=np.float64) for p in walked]
        if w_list:
            wm = grid.walked_mask(w_list, half_m=half_m)
            rad_px = 0 if half_m == 0.0 else max(1, int(round(half_m / max(1e-6, grid.meta.cell_world_m))))
            for poly_w in w_list:
                if len(poly_w) == 1:
                    rc = grid.to_cell(poly_w[0])
                    if grid.inside(rc):
                        cv2.circle(wm.view(np.uint8), (rc[1], rc[0]), rad_px, 1, -1)
        stamped = 0
        cleared_eids: list[SemanticEntity] = []
        for e in hazards:
            pts_rc = [grid.to_cell((x, y)) for x, y in e.footprint_map_world]
            poly = np.array([[c, r] for r, c in pts_rc], dtype=np.int32)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, poly, 255)
            m_bool = mask > 0
            cnt = int(np.count_nonzero(m_bool))
            if cnt == 0:
                continue
            if wm is not None and bool(np.any(m_bool & wm)):
                cleared_eids.append(e)
                continue
            has_drop = float(e.min_height_m) <= -drop_thr
            if hard_occ and has_drop:
                grid.grid[m_bool] = OCC
                if grid.terrain_class is not None:
                    is_pit = bool(_PIT_LABEL_RE.search(e.label))
                    tval = int(TerrainClass.PIT if is_pit else TerrainClass.OBSTACLE)
                    grid.terrain_class[m_bool] = tval
                    if grid.terrain_conf is not None:
                        grid.terrain_conf[m_bool] = max(0.85, float(e.confidence))
                stamped += cnt
            else:
                if grid.terrain_class is None:
                    grid.attach_terrain(
                        np.full((h, w), int(TerrainClass.FLAT), dtype=np.uint8),
                        np.ones((h, w), dtype=np.float32),
                    )
                assert grid.terrain_class is not None
                soft_m = m_bool & (grid.terrain_class >= int(TerrainClass.FLAT)) & (grid.terrain_class < int(TerrainClass.WATER))
                if np.any(soft_m):
                    grid.terrain_class[soft_m] = int(TerrainClass.WATER)
                    if grid.terrain_conf is not None:
                        grid.terrain_conf[soft_m] = max(0.85, float(e.confidence))
                    stamped += int(np.count_nonzero(soft_m))
        if cleared_eids:
            with self._lock:
                if self._session_id == snap_sid:
                    self._mut_ver += 1
                    for e in cleared_eids:
                        self._walked_cleared_obs.update(e.obs_ids)
                        live = self._entities.get(e.entity_id)
                        if live is not None:
                            live.blocks_nav = False
                            live.hazard_level = "soft"
                            live.navigable = not live.is_overhead
                            live.hard_kf_ids = []
                    self._revision += 1
        return stamped

    @staticmethod
    def _segment_2d_crosses(
        p0: tuple[float, float],
        p1: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
        *,
        u_margin: float = 0.05,
    ) -> bool:
        """判断 2D 线段 ``p0->p1`` 是否穿过线段 ``a->b`` 内部（用于 walked 证伪假镜面）。"""
        dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
        sx, sy = float(b[0] - a[0]), float(b[1] - a[1])
        denom = dx * sy - dy * sx
        if abs(denom) <= 1e-9:
            return False
        qx, qy = float(a[0] - p0[0]), float(a[1] - p0[1])
        t = (qx * sy - qy * sx) / denom
        u = (qx * dy - qy * dx) / denom
        return (0.0 <= t <= 1.0) and (u_margin <= u <= 1.0 - u_margin)

    def _mirror_planes_locked(self, *, min_confidence: float = 0.45) -> list[dict[str, Any]]:
        """在持 ``self._lock`` 下提取全部有效镜面的 2D 平面线段、前向法向与垂直范围。"""
        ws = float(self.cfg.world_scale)
        out: list[dict[str, Any]] = []
        for e in sorted(self._entities.values(), key=lambda x: x.entity_id):
            if e.is_overhead:
                continue
            if not (e.category == "mirror" or "mirror" in e.affordances):
                continue
            if float(e.confidence) < float(min_confidence):
                continue
            if e.obs_ids and any(oid in self._mirror_cleared_obs for oid in e.obs_ids):
                continue
            fp = e.footprint_map_world
            if not isinstance(fp, list) or len(fp) < 4:
                continue
            pts = [(float(p[0]), float(p[1])) for p in fp[:4]]
            if not all(math.isfinite(x) and math.isfinite(y) for x, y in pts):
                continue
            d01 = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
            d12 = math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
            if d01 >= d12:
                ax = 0.5 * (pts[0][0] + pts[3][0])
                ay = 0.5 * (pts[0][1] + pts[3][1])
                bx = 0.5 * (pts[1][0] + pts[2][0])
                by = 0.5 * (pts[1][1] + pts[2][1])
            else:
                ax = 0.5 * (pts[0][0] + pts[1][0])
                ay = 0.5 * (pts[0][1] + pts[1][1])
                bx = 0.5 * (pts[2][0] + pts[3][0])
                by = 0.5 * (pts[2][1] + pts[3][1])
            length = math.hypot(bx - ax, by - ay)
            if not (0.45 <= length <= 14.0):
                continue
            cx, cy = 0.5 * (ax + bx), 0.5 * (ay + by)
            tx, ty = (bx - ax) / length, (by - ay) / length
            nx, ny = -ty, tx
            obs_xys: list[tuple[float, float]] = []
            view_xy: list[float] | None = None
            T_best = self._poses.get(int(e.best_kf_id))
            if T_best is not None and T_best.shape == (4, 4) and np.all(np.isfinite(T_best[:2, 3])):
                vx, vy = float(T_best[0, 3]) * ws, float(T_best[1, 3]) * ws
                view_xy = [round(vx, 3), round(vy, 3)]
                obs_xys.append((vx, vy))
            for kid in e.kf_ids:
                Tk = self._poses.get(int(kid))
                if Tk is not None and Tk.shape == (4, 4) and np.all(np.isfinite(Tk[:2, 3])):
                    obs_xys.append((float(Tk[0, 3]) * ws, float(Tk[1, 3]) * ws))
            if obs_xys:
                side_sum = sum((ox - cx) * nx + (oy - cy) * ny for ox, oy in obs_xys)
                if side_sum < 0.0:
                    nx, ny = -nx, -ny
            z_lo, z_hi = -1.2, 1.2
            if e.corners_8_map_world:
                zs = [float(c[2]) for c in e.corners_8_map_world if len(c) >= 3 and math.isfinite(float(c[2]))]
                if zs:
                    z_lo, z_hi = min(zs), max(zs)
            elif len(e.center_map_world) >= 3 and len(e.size_lwh) >= 3:
                cz = float(e.center_map_world[2])
                hh = 0.5 * max(0.3, float(e.size_lwh[2]))
                z_lo, z_hi = cz - hh, cz + hh
            out.append({
                "entity_id": e.entity_id,
                "label": e.label,
                "a_xy": [round(ax, 3), round(ay, 3)],
                "b_xy": [round(bx, 3), round(by, 3)],
                "center_xy": [round(cx, 3), round(cy, 3)],
                "normal_xy": [round(nx, 4), round(ny, 4)],
                "tangent_xy": [round(tx, 4), round(ty, 4)],
                "length_m": round(length, 3),
                "z_range": [round(z_lo, 3), round(z_hi, 3)],
                "view_xy": view_xy,
                "corners_8": [list(c) for c in e.corners_8_map_world] if e.corners_8_map_world else [],
                "confidence": round(float(e.confidence), 3),
                "obs_ids": list(e.obs_ids),
            })
        return out

    def mirror_planes(self, *, min_confidence: float = 0.45) -> list[dict[str, Any]]:
        """返回已确认且未被 walked 证伪的镜面 2D 平面列表（供镜面防护墙、点云截断与倒影过滤）。"""
        with self._lock:
            return [
                {k: v for k, v in m.items() if k != "obs_ids"}
                for m in self._mirror_planes_locked(min_confidence=min_confidence)
            ]

    def mirror_fingerprint(self, *, min_confidence: float = 0.45) -> tuple[Any, ...]:
        """返回镜面防护集合的不可变确定性指纹（用于发现新镜面或回环移动后自动触发重刷栅格）。"""
        with self._lock:
            return tuple(
                (
                    m["entity_id"],
                    tuple(m["a_xy"]),
                    tuple(m["b_xy"]),
                    tuple(m["normal_xy"]),
                    tuple(m["z_range"]),
                )
                for m in self._mirror_planes_locked(min_confidence=min_confidence)
            )

    def stamp_mirror_barriers(
        self,
        grid: NavGrid,
        *,
        walked: Iterable[np.ndarray] = (),
        walked_half_m: float = 0.14,
        kf_xy_world: Iterable[tuple[float, float]] = (),
        erase_depth_m: float = 5.5,
    ) -> dict[str, int]:
        """在 ``grid.build`` 前把已识别镜面刷成实体 ``OCC`` 墙，并回溯抹除 VLM 识别前凿出的镜后幻影房。

        安全护栏：
        1. ``walked`` 轨迹若真实穿越镜面线段内部，立即永久撤销该镜面防护（防误标门洞封死）；
        2. 仅当没有任何关键帧位姿或 ``walked`` 轨迹到过镜背面时，才把镜后反射视锥内的非 ``walked`` 栅格重置为 ``UNK``，
           绝不误删可绕到背面的独立立式镜后真实房间。
        """
        with self._lock:
            snap_sid = self._session_id
            ws = float(self.cfg.world_scale)
            mirrors = self._mirror_planes_locked()
            sem_kf_xy = [
                (float(T[0, 3]) * ws, float(T[1, 3]) * ws)
                for T in self._poses.values()
                if T.shape == (4, 4) and np.all(np.isfinite(T[:2, 3]))
            ]
        if not mirrors:
            return {"mirrors": 0, "wall_cells": 0, "erased_cells": 0, "cleared": 0}

        h, w = grid.grid.shape
        cell_m = max(1e-4, float(grid.meta.cell_world_m))
        w_list = [np.asarray(p, dtype=np.float64) for p in walked if len(p) >= 1]
        wm: np.ndarray | None = None
        if w_list:
            w_rad = max(0.08, min(0.16, float(walked_half_m)))
            wm = grid.walked_mask(w_list, half_m=w_rad)
            rad_px = max(1, int(round(w_rad / cell_m)))
            for poly_w in w_list:
                if len(poly_w) == 1:
                    rc = grid.to_cell(poly_w[0])
                    if grid.inside(rc):
                        cv2.circle(wm.view(np.uint8), (rc[1], rc[0]), rad_px, 1, -1)

        all_obs_xy: list[tuple[float, float]] = list(sem_kf_xy)
        for p in kf_xy_world:
            if len(p) >= 2 and math.isfinite(float(p[0])) and math.isfinite(float(p[1])):
                all_obs_xy.append((float(p[0]), float(p[1])))
        for poly_w in w_list:
            for pt in poly_w:
                if len(pt) >= 2 and math.isfinite(float(pt[0])) and math.isfinite(float(pt[1])):
                    all_obs_xy.append((float(pt[0]), float(pt[1])))

        wall_total = 0
        erased_total = 0
        active_n = 0
        cleared_obs: list[str] = []
        thick_px = max(2, int(round(0.16 / cell_m)))
        depth_m = max(1.0, float(erase_depth_m))

        for m in mirrors:
            ax, ay = float(m["a_xy"][0]), float(m["a_xy"][1])
            bx, by = float(m["b_xy"][0]), float(m["b_xy"][1])
            cx, cy = float(m["center_xy"][0]), float(m["center_xy"][1])
            nx, ny = float(m["normal_xy"][0]), float(m["normal_xy"][1])
            tx, ty = float(m["tangent_xy"][0]), float(m["tangent_xy"][1])
            length = float(m["length_m"])

            # 1) walked 穿越证伪：只有真的走穿镜面内部才撤销（贴近镜前站立绝不误撤）
            crossed = False
            for poly_w in w_list:
                if len(poly_w) < 2:
                    continue
                for idx in range(len(poly_w) - 1):
                    p0 = (float(poly_w[idx, 0]), float(poly_w[idx, 1]))
                    p1 = (float(poly_w[idx + 1, 0]), float(poly_w[idx + 1, 1]))
                    if self._segment_2d_crosses(p0, p1, (ax, ay), (bx, by), u_margin=0.05):
                        crossed = True
                        break
                if crossed:
                    break
            if crossed:
                cleared_obs.extend(m.get("obs_ids") or ())
                continue

            active_n += 1
            # 2) 沿镜面线段（两端各轻扩 0.10 m 接牢邻墙）刷实墙 OCC
            pad = 0.10
            a_ext = (ax - tx * pad, ay - ty * pad)
            b_ext = (bx + tx * pad, by + ty * pad)
            ra, ca = grid.to_cell(a_ext)
            rb, cb = grid.to_cell(b_ext)
            wall_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.line(wall_mask, (int(ca), int(ra)), (int(cb), int(rb)), 255, thickness=thick_px)
            wall_bool = wall_mask > 0
            if wm is not None:
                wall_bool &= ~wm
            w_cnt = int(np.count_nonzero(wall_bool))
            if w_cnt > 0:
                grid.grid[wall_bool] = OCC
                if grid.terrain_class is not None:
                    grid.terrain_class[wall_bool] = int(TerrainClass.OBSTACLE)
                    if grid.terrain_conf is not None:
                        grid.terrain_conf[wall_bool] = max(0.90, float(m.get("confidence") or 0.9))
                wall_total += w_cnt

            # 3) 回溯抹除镜后反射视锥内的假 FREE/OCC（若从未有人到过镜背面）
            has_back_obs = False
            half_span = 0.5 * length + 1.2
            for ox, oy in all_obs_xy:
                rx, ry = ox - cx, oy - cy
                dn = rx * nx + ry * ny
                if -6.0 < dn < -0.25 and abs(rx * tx + ry * ty) <= half_span:
                    has_back_obs = True
                    break
            if has_back_obs:
                continue

            back_off = 0.22
            a0 = (a_ext[0] - nx * back_off, a_ext[1] - ny * back_off)
            b0 = (b_ext[0] - nx * back_off, b_ext[1] - ny * back_off)
            vxy = m.get("view_xy")
            a_far = (a0[0] - nx * (depth_m - back_off), a0[1] - ny * (depth_m - back_off))
            b_far = (b0[0] - nx * (depth_m - back_off), b0[1] - ny * (depth_m - back_off))
            if isinstance(vxy, list) and len(vxy) >= 2:
                vx, vy = float(vxy[0]), float(vxy[1])
                v_dn = (vx - cx) * nx + (vy - cy) * ny
                if v_dn >= 0.35:
                    def _proj_far(pt0: tuple[float, float]) -> tuple[float, float]:
                        dvx, dvy = pt0[0] - vx, pt0[1] - vy
                        dvn = dvx * nx + dvy * ny
                        if dvn >= -0.15:
                            return (pt0[0] - nx * (depth_m - back_off), pt0[1] - ny * (depth_m - back_off))
                        s_far = (-depth_m - v_dn) / dvn
                        fx, fy = vx + s_far * dvx, vy + s_far * dvy
                        # 限制掠射角过宽，避免横扫邻近真实走廊
                        lat = (fx - pt0[0]) * tx + (fy - pt0[1]) * ty
                        lat_c = max(-2.2, min(2.2, lat))
                        return (
                            pt0[0] + tx * lat_c - nx * (depth_m - back_off),
                            pt0[1] + ty * lat_c - ny * (depth_m - back_off),
                        )
                    a_far = _proj_far(a0)
                    b_far = _proj_far(b0)

            quad_rc = [grid.to_cell(p) for p in (a0, b0, b_far, a_far)]
            poly = np.array([[int(c), int(r)] for r, c in quad_rc], dtype=np.int32)
            erase_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(erase_mask, poly, 255)
            erase_bool = (erase_mask > 0) & (~wall_bool) & (grid.grid != UNK)
            if wm is not None:
                erase_bool &= ~wm
            e_cnt = int(np.count_nonzero(erase_bool))
            if e_cnt > 0:
                grid.grid[erase_bool] = UNK
                if grid.terrain_class is not None:
                    grid.terrain_class[erase_bool] = int(TerrainClass.UNKNOWN)
                    if grid.terrain_conf is not None:
                        grid.terrain_conf[erase_bool] = 0.0
                erased_total += e_cnt

        if cleared_obs:
            with self._lock:
                if self._session_id == snap_sid:
                    self._mut_ver += 1
                    self._mirror_cleared_obs.update(cleared_obs)
                    self._revision += 1
        return {
            "mirrors": active_n,
            "wall_cells": wall_total,
            "erased_cells": erased_total,
            "cleared": len(cleared_obs),
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            ms = list(self._rebuild_ms_hist)
            ms_p50 = round(float(np.median(ms)), 2) if ms else 0.0
            ms_p95 = round(float(np.percentile(ms, 95)), 2) if ms else 0.0
            ms_max = round(float(max(ms)), 2) if ms else 0.0
            return {
                "session_id": self._session_id,
                "revision": self._revision,
                "entities": len(self._entities),
                "entities_ground": sum(1 for e in self._entities.values() if not e.is_overhead),
                "entities_major": sum(1 for e in self._entities.values() if not e.is_overhead and e.tier != "prop"),
                "entities_prop": sum(1 for e in self._entities.values() if not e.is_overhead and e.tier == "prop"),
                "entities_interactive": sum(1 for e in self._entities.values() if not e.is_overhead and bool(e.affordances)),
                "entities_overhead": sum(1 for e in self._entities.values() if e.is_overhead),
                "kf_summaries": len(self._kf_summaries),
                "kf_room_zones": len(self._kf_room_zones),
                "multi_view_fused": sum(1 for e in self._entities.values() if len(e.kf_ids) >= 2),
                "hard_hazards": sum(
                    1 for e in self._entities.values()
                    if e.blocks_nav and not e.is_overhead and len(e.hard_kf_ids) >= max(1, int(self.cfg.hazard_min_kfs))
                ),
                "mirrors": len(self._mirror_planes_locked()),
                "observations": len(self._observations),
                "poses": len(self._poses),
                "tickets_total": len(self._tickets),
                "tickets_in_flight": sum(1 for st in self._tickets.values() if st.status == "in_flight"),
                "cov_cells": len(self._cov_grid),
                "reserved_total": self._reserved_total,
                "reserved_revisit": self._reserved_revisit,
                "committed_kfs": self._committed_kfs,
                "vlm_landmarks_total": self._vlm_landmarks_total,
                "rejected_total": self._rejected_total,
                "rejected_reasons": dict(self._rejected_reasons),
                "released_tickets": self._released_tickets,
                "stale_commits": self._stale_commits,
                "obs_evicted_topk": self._obs_evicted_topk,
                "obs_carved": self._obs_carved,
                "skip_counts": dict(self._skip_counts),
                "manhattan_deg": round(math.degrees(self._map_manh_rad), 1) if self._map_manh_rad is not None else None,
                "manhattan_conf": round(self._map_manh_conf, 2),
                "manhattan_samples": len(self._manh_samples),
                "manhattan_refits": self._manhattan_refit_count,
                "rebuild_count": self._rebuild_count,
                "loop_rebuilds": self._loop_rebuilds,
                "rebuild_ms": {"p50": ms_p50, "p95": ms_p95, "max": ms_max},
                "merged_aliases": len(self._merged_into),
            }

    def save(self, path: str | Path) -> int:
        """持久化关键帧局部观测、位姿与实体别名表，返回本次快照对应的精确 ``revision``。"""
        p = Path(path)
        with self._lock:
            saved_rev = int(self._revision)
            anchored_kfs = {o.kf_id for o in self._observations.values()} | {
                k for k, st in self._tickets.items() if st.status == "completed"
            }
            payload = {
                "version": 1,
                "session_id": self._session_id,
                "world_scale": self.cfg.world_scale,
                "next_eid": self._next_eid,
                "obs_seq": self._obs_seq,
                "map_manh_rad": self._map_manh_rad,
                "map_manh_conf": self._map_manh_conf,
                "applied_manh_rad": self._applied_manh_rad,
                "applied_manh_conf": self._applied_manh_conf,
                "manh_samples": {str(k): list(v) for k, v in self._manh_samples.items()},
                "merged_into": dict(self._merged_into),
                "walked_cleared_obs": sorted(self._walked_cleared_obs),
                "co_exclude": [list(pair) for pair in sorted(self._co_exclude)],
                "prev_obs_to_eid": dict(self._prev_obs_to_eid),
                "prev_eid_size": dict(self._prev_eid_size),
                "completed_tickets": [
                    {
                        "kf_id": k,
                        "completed_t": st.completed_t,
                        "pitch_up_deg": st.ticket.pitch_up_deg,
                        "roll_ccw_deg": st.ticket.roll_ccw_deg,
                        "yaw_ccw_deg": st.ticket.yaw_ccw_deg,
                        "floor_z": st.ticket.floor_z,
                        "local_cov_xy_tr": [[round(float(x), 3), round(float(y), 3)] for x, y in st.ticket.local_cov_xy_tr],
                    }
                    for k, st in self._tickets.items()
                    if st.status == "completed"
                ],
                "poses": {str(k): self._poses[k].tolist() for k in sorted(anchored_kfs) if k in self._poses},
                "kf_summaries": {str(k): v for k, v in sorted(self._kf_summaries.items()) if v},
                "kf_room_zones": {str(k): v for k, v in sorted(self._kf_room_zones.items()) if v},
                "observations": [o.to_dict() for o in self._observations.values()],
                "entities": [e.to_dict() for e in self._entities.values()],
            }
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        _write_atomic(p, raw)
        return saved_rev

    @classmethod
    def load(cls, path: str | Path, cfg: SemanticConfig | None = None) -> "IncrementalSemanticMap":
        """从持久化 ``semantic_obbs.json`` 恢复增量地图并重建覆盖栅格与实体视图。"""
        data = json.loads(Path(path).read_text("utf-8"))
        c = cfg or SemanticConfig(world_scale=float(data.get("world_scale") or 0.755))
        sm = cls(c, session_id=str(data.get("session_id") or "loaded"))
        sm._next_eid = int(data.get("next_eid") or 1)
        sm._obs_seq = int(data.get("obs_seq") or 0)
        sm._map_manh_rad = data.get("map_manh_rad")
        sm._map_manh_conf = float(data.get("map_manh_conf") or 0.0)
        sm._applied_manh_rad = data.get("applied_manh_rad")
        sm._applied_manh_conf = float(
            data.get("applied_manh_conf")
            if data.get("applied_manh_conf") is not None
            else (sm._map_manh_conf if sm._applied_manh_rad is not None else 0.0)
        )
        sm._manh_samples = {int(k): (float(v[0]), float(v[1])) for k, v in (data.get("manh_samples") or {}).items()}
        sm._merged_into = {str(k): str(v) for k, v in (data.get("merged_into") or {}).items()}
        sm._walked_cleared_obs = {str(x) for x in (data.get("walked_cleared_obs") or [])}
        for pair in data.get("co_exclude") or []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                oa, ob = str(pair[0]), str(pair[1])
                if oa and ob and oa != ob:
                    sm._co_exclude.add((oa, ob) if oa < ob else (ob, oa))
        sm._prev_obs_to_eid = {str(k): str(v) for k, v in (data.get("prev_obs_to_eid") or {}).items()}
        sm._prev_eid_size = {str(k): int(v) for k, v in (data.get("prev_eid_size") or {}).items()}
        sm._poses = {int(k): np.asarray(v, dtype=np.float64) for k, v in (data.get("poses") or {}).items()}
        sm._kf_summaries = {
            int(k): " ".join(str(v).strip().split())[:200]
            for k, v in (data.get("kf_summaries") or {}).items()
            if str(v or "").strip()
        }
        sm._kf_room_zones = {
            int(k): " ".join(str(v).strip().lower().split())[:32]
            for k, v in (data.get("kf_room_zones") or {}).items()
            if str(v or "").strip()
        }
        for td in data.get("completed_tickets") or []:
            cov = np.asarray(td.get("local_cov_xy_tr") or [], dtype=np.float32).reshape(-1, 2)
            tk = CoverageTicket(
                session_id=sm._session_id,
                kf_id=int(td["kf_id"]),
                reserved_t=float(td.get("completed_t") or 0.0),
                is_revisit=False,
                novel_ratio=1.0,
                local_cov_xy_tr=cov,
                pitch_up_deg=float(td.get("pitch_up_deg") or 0.0),
                yaw_ccw_deg=float(td.get("yaw_ccw_deg") or 0.0),
                floor_z=float(td.get("floor_z") or -c.default_eye_height_m),
                roll_ccw_deg=float(td.get("roll_ccw_deg") or 0.0),
            )
            sm._tickets[tk.kf_id] = _TicketState(ticket=tk, status="completed", completed_t=tk.reserved_t)
        for od in data.get("observations") or []:
            obs = LocalObservation.from_dict(od)
            sm._observations[obs.obs_id] = obs
        sm._rebuild_cov_grid_locked()
        sm._rebuild_entities_locked()
        return sm
