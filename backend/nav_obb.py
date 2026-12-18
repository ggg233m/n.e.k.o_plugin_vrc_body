# -*- coding: utf-8 -*-
"""3D 有向包围盒（OBB）提取、撕裂门控、曼哈顿主轴对齐与多视角去重纯几何核心。

零 ``research/`` 依赖（仅 stdlib + numpy + cv2），供 ``backend/nav_semantic.py`` 在线增量建图
与 ``research/tools/nav_v1/obb_3d.py`` 离线可视化共用。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Protocol

import cv2
import numpy as np


class IntrinsicsLike(Protocol):
    """兼容 ``CameraIntrinsics`` 的最小针孔内参协议。"""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def norm_to_pixel(self, xn: float, yn: float) -> tuple[float, float]: ...


@dataclass(frozen=True)
class PinholeIntrinsics:
    """轻量针孔相机内参（与 ``backend/openvr_mirror.py`` 及 ``navmesh_recordings`` 一致）。"""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_matrix(cls, K: np.ndarray, size_wh: tuple[int, int]) -> "PinholeIntrinsics":
        arr = np.asarray(K, dtype=np.float64)
        return cls(int(size_wh[0]), int(size_wh[1]), float(arr[0, 0]), float(arr[1, 1]), float(arr[0, 2]), float(arr[1, 2]))

    def norm_to_pixel(self, xn: float, yn: float) -> tuple[float, float]:
        return float(xn) / 1000.0 * self.width, float(yn) / 1000.0 * self.height

    def scaled(self, width: int, height: int) -> "PinholeIntrinsics":
        sx = float(width) / max(1.0, float(self.width))
        sy = float(height) / max(1.0, float(self.height))
        return PinholeIntrinsics(int(width), int(height), self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy)


# 兼容类型注解别名
CameraIntrinsics = IntrinsicsLike


def depitch_points(
    pts_cam: np.ndarray,
    pitch_up_deg: float = 0.0,
    roll_ccw_deg: float = 0.0,
    *,
    inverse: bool = False,
) -> np.ndarray:
    """将相机局部 base 系点云 ``(N, 3)`` [x前, y左, z上] 旋回水平车体系；``inverse=True`` 执行精确逆旋转。"""
    if len(pts_cam) == 0:
        return np.asarray(pts_cam, dtype=np.float32)
    pts = np.asarray(pts_cam, dtype=np.float32)
    if abs(pitch_up_deg) < 1e-4 and abs(roll_ccw_deg) < 1e-4:
        return pts
    out = pts.astype(np.float64, copy=True)

    def _apply_roll(deg: float) -> None:
        if abs(deg) < 1e-4:
            return
        r = math.radians(deg)
        cr, sr = math.cos(r), math.sin(r)
        y, z = out[:, 1].copy(), out[:, 2].copy()
        out[:, 1] = y * cr - z * sr
        out[:, 2] = y * sr + z * cr

    def _apply_pitch(deg: float) -> None:
        if abs(deg) < 1e-4:
            return
        p = math.radians(deg)
        cp, sp = math.cos(p), math.sin(p)
        x, z = out[:, 0].copy(), out[:, 2].copy()
        out[:, 0] = x * cp - z * sp
        out[:, 2] = x * sp + z * cp

    if inverse:
        # 正向为 Ry(-pitch) @ Rx(roll)，逆向严格为 Rx(-roll) @ Ry(+pitch)
        _apply_pitch(-pitch_up_deg)
        _apply_roll(-roll_ccw_deg)
    else:
        _apply_roll(roll_ccw_deg)
        _apply_pitch(pitch_up_deg)
    return out.astype(np.float32, copy=False)


def estimate_floor_z_world(
    pts_lvl_world: np.ndarray,
    default_eye_height_m: float = 1.26,
) -> float:
    """估计水平系下的地面高度 ``z_floor``（相对相机，负值，单位世界米）。"""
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


_GENERIC_WALKABLE_FLOOR_RE = re.compile(
    r"\b(floor|deck|walkway|boardwalk|platform|ground|path|pavement|sidewalk)\b"
)
_FLOOR_SURFACE_RE = re.compile(
    r"\b(floor|deck|walkway|boardwalk|pool|grass|ground|platform|marker|path|"
    r"garden|overgrown|stair|staircase|rug|carpet|mat|water|pond)\b"
)
_FLAT_WALL_RE = re.compile(
    r"\b(window|mirror|door|doorway|poster|painting|signboard|portal|screen|"
    r"wall|chalkboard|whiteboard|mural)\b"
)
_OPENING_WALL_RE = re.compile(r"\b(window|mirror|door|doorway|portal)\b")
_HARD_HAZARD_RE = re.compile(
    r"\b(pool|water|pond|cliff|lava|void|pit|ravine|chasm|glass barrier|rock barrier|rocky terrain|barrier|abyss|drop[- ]?off|drop)\b"
)
_HARD_HAZARD_EXCLUDE_RE = re.compile(
    r"(?:"
    r"\bwater[- ]?(?:bottles?|glass(?:es)?|dispensers?|coolers?|cups?|mugs?|jugs?|pitchers?|carafes?|"
    r"kettles?|flasks?|canteens?|tumblers?|bowls?|buckets?|pails?|cans?|pots?|vases?|jars?|barrels?|"
    r"drums?|hoses?|taps?|faucets?|spigots?|pipes?|valves?|heaters?|filters?|meters?|pumps?|sprayers?|"
    r"guns?|pistols?|blasters?|balloons?|droplets?|drops?|sprays?|mists?|lil(?:y|ies)|melons?|wheels?|"
    r"beds?|towers?|marks?|colou?rs?|proof|sheds?|stains?|dish(?:es)?|trays?|tins?|thermos(?:es)?|"
    r"goblets?|chalices?|ing\s+cans?)\b"
    r"|\b(?:bottles?|glass(?:es)?|cups?|mugs?|jugs?|pitchers?|carafes?|kettles?|flasks?|canteens?|"
    r"tumblers?|bowls?|buckets?|pails?|cans?|pots?|vases?|jars?|barrels?|dish(?:es)?|trays?|droplets?|"
    r"drops?|splash(?:es)?|sips?|tanks?|packs?|box(?:es)?)\s+of\s+"
    r"(?:(?:cold|hot|warm|drinking|sparkling|fresh|bottled|clean|dirty|ice|iced)\s+)*water\b"
    r"|\b(?:bottled|drinking|sparkling|mineral|distilled|tap|coconut|rose|micellar|holy|tonic|soda|"
    r"seltzer|ice|iced|flavored|infused)\s+water\b"
    r"|\bpool[- ]?(?:tables?|cues?|balls?|sticks?|racks?|chalk|triangles?|pockets?|cloths?|felt|"
    r"halls?|noodles?|float(?:ie)?s?|rings?|toys?|chairs?|loungers?|umbrellas?|towels?|mats?|"
    r"filters?|pumps?|nets?|skimmers?|brush(?:es)?|hoses?|covers?|lamps?|lights?|side\s+(?:chairs?|tables?))\b"
    r"|\b(?:billiard|snooker)\s+pools?\b|\bpool\s+of\s+light\b"
    r"|\blava[- ]?(?:lamps?|lights?|candles?|cakes?|mugs?|cups?|beads?|bracelets?|necklaces?|"
    r"diffusers?|toys?|slime|rocks?\s+lamps?)\b"
    r"|\bpond[- ]?(?:lil(?:y|ies)|weeds?|plants?|skimmers?|filters?|pumps?|liners?|nets?|toys?|"
    r"decor(?:ations?)?)\b"
    r"|\bbarrier[- ]?(?:tape|ribbons?|creams?|lotions?|balms?|films?|sheets?|sprays?|mats?|bags?|"
    r"pouch(?:es)?|cones?|strips?|cloths?)\b"
    r"|\b(?:tape|ribbon|skin|moisture|vapou?r|thermal|sound|noise|acoustic|dra(?:ft|ught)|bug|insect|weed)\s+barriers?\b"
    r"|\bdrop[- ]?(?:cloths?|sheets?|tarps?|lea(?:f|ves)|box(?:es)?|ceilings?|lights?|lamps?|fixtures?|"
    r"pendants?|chandeliers?|earrings?|beads?|tables?|desks?|slots?|chutes?|ins?|downs?|caps?|shots?|"
    r"kicks?|trays?|pans?|legs?|seats?|bars?|handles?|fronts?|pins?|lids?|doors?|curtains?|screens?)\b"
    r"|\b(?:rain|water|eye|ear|nose|cough|lemon|gum|dew|tear|honey|sugar|chocolate|mint|throat|candy|"
    r"ink|paint|oil|blood|sweat|wax|glue|resin|back|air|name|price|beat|mic|jaw|pin|snow|sun|moon|star|"
    r"silver|gold|pearl|crystal|glass|eaves|fruit|berry)[- ]?drops?\b"
    r"|\bpit[- ]?(?:bulls?|stops?|boss(?:es)?|crews?|lanes?|vipers?|hats?|stains?|pads?|liners?|toys?|"
    r"tools?|tongs|rakes?)\b"
    r"|\b(?:arm|peach|cherr(?:y|ies)|olive|avocado|plum|apricot|mango|date|fruit|nectarine|cock|"
    r"barbecue|bbq|smoke|orchestra|mosh|ball|gravel|conversation)\s+pits?\b"
    r"|\bcliff[- ]?(?:bars?|hangers?|notes?)\b"
    r"|\b(?:tax|receipt|stamp|che(?:ck|que)|ticket|card|sticker|label|warranty)\s+void\b"
    r"|\bvoid\s+(?:stamps?|stickers?|labels?|che(?:ck|que)s?|tickets?|cards?|receipts?)\b"
    r"|\bglass[- ]?(?:bottles?|cups?|tables?|bowls?|vases?|jars?|mugs?|pitchers?|lamps?|shelves?)\b"
    r"|\b(?:rocking\s+chairs?|fountain\s+pens?|backdrops?)\b"
    r")"
)
_HARD_HAZARD_DEPICTION_RE = re.compile(
    r"\b(?:paintings?|posters?|photos?|photographs?|pictures?|prints?|murals?|artworks?|art|"
    r"canvas(?:es)?|drawings?|sketch(?:es)?|illustrations?|wallpapers?|tapestr(?:y|ies)|calendars?|"
    r"postcards?|stickers?|decals?|signs?|signboards?|banners?|framed|picture\s+frames?|"
    r"photo\s+frames?|sculptures?|figurines?|statues?|plaques?|logos?|icons?|monitors?|"
    r"televisions?|books?|magazines?|albums?|maps?)\b"
)
_NON_HAZARD_CATEGORIES = frozenset({"prop", "decoration", "decor", "wall_art"})
_SOFT_HAZARD_RE = re.compile(r"\b(grass|moss|overgrown|garden|rug|carpet|mat|flowerbed|foliage|patch|shadow|inlay)\b")
_OVERHEAD_LABEL_RE = re.compile(
    r"\b(ceiling|overhead|string light|string lights|fairy light|fairy lights|icicle|icicles|"
    r"chandelier|pendant|palm frond|palm fronds|canopy|rafter|skylight|hanging)\b"
)


def is_overhead_label(label: str) -> bool:
    """判断英文标签是否属于天花板/高空吊饰/树冠类物体。"""
    return bool(_OVERHEAD_LABEL_RE.search(label.lower()))


def classify_hazard_level(label: str, category: str) -> tuple[str, bool]:
    """区分硬危险禁行区与软装饰地面：返回 ``(hazard_level, blocks_nav)``。

    - ``("hard", True)``：水池/悬崖/岩障/玻璃墙等硬不可通行区（写入 ``NavGrid`` 禁行层）；
    - ``("soft", False)``：装饰草坪/地毯/苔藓等软地面（视觉淡绿，不封死 ``NavGrid``）；
    - ``("none", False)``：普通家具/道具/装饰。
    """
    low = str(label or "").lower().strip()
    cat = str(category or "").lower().strip()
    if (
        cat not in _NON_HAZARD_CATEGORIES
        and _HARD_HAZARD_RE.search(low)
        and not _HARD_HAZARD_EXCLUDE_RE.search(low)
        and not _HARD_HAZARD_DEPICTION_RE.search(low)
    ):
        return "hard", True
    if _SOFT_HAZARD_RE.search(low):
        return "soft", False
    # 未命中硬危险白名单的 hazard_zone（如暗色地板/阴影/浅凹装饰地砖）一律降为 soft，绝不误封死 NavGrid
    if cat == "hazard_zone":
        return "soft", False
    return "none", False


_CANONICAL_FAMILY_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(door|doorway|entrance)\b"), "doorway"),
    (re.compile(r"\bwindow\b"), "window"),
    (re.compile(r"\bmirror\b"), "mirror"),
    (re.compile(r"\bportal\b"), "portal"),
    (re.compile(r"\b(worktable|side table|coffee table|dining table|table(?!\s+(?:ornament|lamp|cloth|ware|runner|prop|mat|setting|sign|decor|mirror|clock|vase|plant|top))|desk|counter)\b"), "table"),
    (re.compile(r"\bstool\b"), "stool"),
    (re.compile(r"\b(ottoman|pouf|pouffe|footstool|beanbag|bean bag)\b"), "ottoman"),
    (re.compile(r"\bchair\b"), "chair"),
    (re.compile(r"\bbench\b"), "bench"),
    (re.compile(r"\bsofa|couch\b"), "sofa"),
    (re.compile(r"\beasel\b"), "easel"),
    (re.compile(r"\b(shelving|shelf|bookshelf|bookcase)\b"), "shelving"),
    (re.compile(r"\b(cabinet|sideboard|cupboard|wardrobe|dresser|console)\b"), "cabinet"),
    (re.compile(r"\b(clock)\b"), "clock"),
    (re.compile(r"\b(signboard|signpost|sign|poster display|illuminated display|display board|display screen|display panel|bulletin board|billboard|menu board)\b"), "signboard"),
    (re.compile(r"\b(painting|canvas|poster|mural|artwork)\b"), "painting"),
    (re.compile(r"\b(grass|overgrown|moss)\b"), "grass"),
    (re.compile(r"\b(pool|pond|water)\b"), "pool"),
    (re.compile(r"\bhanging plant\b"), "hanging_plant"),
    (re.compile(r"\bplanting bed\b"), "planting_bed"),
    (re.compile(r"\b(potted plant|plant|planter)\b"), "potted_plant"),
    (re.compile(r"\b(hanging lamp|pendant|chandelier)\b"), "hanging_lamp"),
    (re.compile(r"\b(art supplies|paint supplies|paint palette|paint buckets|supplies)\b"), "art_supplies"),
    (re.compile(r"\b(mushroom|mushrooms|toadstool)\b"), "mushroom"),
    (re.compile(r"\b(boulder|boulders|rock formation|stone outcrop|rock outcrop|rock|rocks)\b"), "rock"),
    (re.compile(r"\blantern\b"), "lantern"),
    (re.compile(r"\bvase\b"), "vase"),
    (re.compile(r"\btree trunk|tree\b"), "tree"),
)


def canonical_label_family(label: str) -> str:
    """将同义英文标签归一到稳定语义族（供跨帧去重，避免 ``mop`` 误匹配 ``mop bucket``）。"""
    low = re.sub(r"[^a-z0-9\s]+", " ", label.lower()).strip()
    low = re.sub(r"\s+", " ", low)
    if "mop bucket" in low:
        return "mop_bucket"
    if re.search(r"\bmop\b", low):
        return "mop"
    for pat, fam in _CANONICAL_FAMILY_RULES:
        if pat.search(low):
            return fam
    for pref in ("the ", "a ", "an "):
        if low.startswith(pref):
            low = low[len(pref):]
    if low.endswith("s") and len(low) > 4 and not low.endswith("ss"):
        low = low[:-1]
    return low or "object"


@dataclass
class OBB3D:
    """水平旋转 3D 包围盒（与重力对齐，允许任意水平偏航角 yaw；单位世界米）。"""

    center_xyz: tuple[float, float, float]      # (x, y, z) 世界米
    size_lwh: tuple[float, float, float]        # (length, width, height) 世界米
    yaw_rad: float                              # 水平旋转角（rad，绕 +z）
    corners_8: list[list[float]]                # 8 个 3D 顶点（下底面 4 点 + 上顶面 4 点）
    footprint_4: list[list[float]]              # 水平底面 4 个 (x, y) 顶点
    height_above_floor_range: tuple[float, float]
    point_count: int
    coverage_ratio: float
    fit_mode: str                               # "solid_obb" | "wall_plane" | "floor_patch"


def classify_obb_mode(label: str, category: str, navigable: bool = True) -> str:
    """用词边界正则分类几何模式：``skip_floor | floor_patch | wall_plane | solid_obb``。"""
    lbl_low = label.lower()
    cat_low = category.lower()
    combined = f"{lbl_low} {cat_low}"

    # 1) 泛可走地面（含被 VLM 误标成 hazard_zone 的 dark floor zone / recessed floor zone 等）直接跳过，
    #    除非明确命中硬危险/软草坪/台阶/门洞关键词
    if (
        _GENERIC_WALKABLE_FLOOR_RE.search(lbl_low)
        and not _HARD_HAZARD_RE.search(lbl_low)
        and not _SOFT_HAZARD_RE.search(lbl_low)
        and not re.search(r"\b(stair|staircase|marker|door|doorway)\b", lbl_low)
    ):
        return "skip_floor"
    if not navigable and cat_low == "decor" and is_overhead_label(lbl_low) and re.search(r"\b(ceiling|icicle|string light|fairy light|rafter|overhead beam)\b", lbl_low):
        return "skip_floor"

    # 2) 先判地面类（防止 'indoor grass patch' 等含 'door' 子串或被误判成竖墙）
    if _FLOOR_SURFACE_RE.search(lbl_low):
        return "floor_patch"

    # 3) 再判贴墙薄面/透射体（门/窗/镜/海报/招牌/传送门）
    if cat_low in ("mirror", "doorway", "portal") or _FLAT_WALL_RE.search(combined):
        return "wall_plane"

    return "solid_obb"


def estimate_wide_floor_z_world(
    pts_lvl_world: np.ndarray,
    default_eye_height_m: float = 1.26,
) -> tuple[float, int]:
    """在宽高度带 ``[-2.6, -0.20] m`` 内估计真实地面主峰，用于检出 L/R 撕裂引起的地面上浮塌缩。"""
    fallback = -abs(float(default_eye_height_m))
    if len(pts_lvl_world) < 80:
        return fallback, 0
    r_xy = np.hypot(pts_lvl_world[:, 0], pts_lvl_world[:, 1])
    z = pts_lvl_world[:, 2]
    lo, hi = -2.60, -0.20
    sel = (r_xy >= 0.40) & (r_xy <= 4.20) & (z >= lo) & (z <= hi)
    n_sel = int(np.count_nonzero(sel))
    if n_sel < 80:
        return fallback, 0
    zs = z[sel]
    nbins = 60  # 4cm / bin
    hist, edges = np.histogram(zs, bins=nbins, range=(lo, hi))
    smooth = np.convolve(hist.astype(np.float64), np.ones(3), mode="same")
    pk = int(np.argmax(smooth))
    if smooth[pk] < 50.0:
        return fallback, int(smooth[pk])
    z_pk = 0.5 * (float(edges[pk]) + float(edges[pk + 1]))
    return z_pk, int(smooth[pk])


def detect_stereo_tear(
    pts_lvl_world: np.ndarray,
    default_eye_height_m: float = 1.26,
    *,
    neighbor_floor_z: float | None = None,
) -> tuple[bool, float, str]:
    """检测双目左右眼异步撕裂帧（快速转身导致正视差偏置、全帧深度塌缩、地面抬升）。

    返回 ``(is_torn, z_floor_wide, reason)``。
    """
    z_wide, pk_cnt = estimate_wide_floor_z_world(pts_lvl_world, default_eye_height_m)
    if pk_cnt < 80:
        return False, z_wide, "ok_sparse_floor"
    # 物理非对称判据：低头看悬崖/水池可让地面更低（-1.6..-1.85m），但站立平视时地面绝不可能上浮到 <-0.93m
    hi_limit = -0.74 * abs(float(default_eye_height_m))
    if z_wide > hi_limit:
        return True, z_wide, f"stereo_tear_floor_collapse(z={z_wide:+.2f}m>{hi_limit:+.2f}m)"
    if neighbor_floor_z is not None and (z_wide - neighbor_floor_z) > 0.35 and z_wide > -0.85 * abs(float(default_eye_height_m)):
        return True, z_wide, f"stereo_tear_jump(z={z_wide:+.2f}m vs nbr={neighbor_floor_z:+.2f}m)"
    return False, z_wide, "ok"


def estimate_local_manhattan_yaw(
    pts_lvl_world: np.ndarray,
    floor_z: float,
    *,
    max_range_m: float = 5.5,
) -> tuple[float | None, float]:
    """从局部水平系 3D 点云的竖直墙体带（离地 0.45..2.20m）提取房间正交主轴角 ``theta_rad ∈ [0, π/2)``。

    返回 ``(theta_rad_or_None, confidence_0_to_1)``。
    """
    if len(pts_lvl_world) < 200:
        return None, 0.0
    r = np.hypot(pts_lvl_world[:, 0], pts_lvl_world[:, 1])
    h = pts_lvl_world[:, 2] - floor_z
    sel = (r >= 0.55) & (r <= max_range_m) & (h >= 0.45) & (h <= 2.20)
    wpts = pts_lvl_world[sel]
    if len(wpts) < 120:
        return None, 0.0

    res = 0.05
    half_extent = max_range_m + 0.5
    grid_n = int(math.ceil(2.0 * half_extent / res))
    gx = np.floor((wpts[:, 0] + half_extent) / res).astype(np.int32)
    gy = np.floor((wpts[:, 1] + half_extent) / res).astype(np.int32)
    ok = (gx >= 0) & (gx < grid_n) & (gy >= 0) & (gy < grid_n)
    cnt = np.zeros((grid_n, grid_n), dtype=np.int32)
    np.add.at(cnt, (gy[ok], gx[ok]), 1)
    bw = (cnt >= 4).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(bw, 1, np.pi / 180.0, threshold=14, minLineLength=12, maxLineGap=4)
    if lines is None or len(lines) < 3:
        return None, 0.0

    hist = np.zeros(90, dtype=np.float64)
    for x1, y1, x2, y2 in lines[:, 0]:
        seg_len = math.hypot(float(x2 - x1), float(y2 - y1))
        ang = math.degrees(math.atan2(float(y2 - y1), float(x2 - x1))) % 90.0
        hist[int(round(ang)) % 90] += seg_len
    tot = float(hist.sum())
    if tot < 30.0:
        return None, 0.0

    ext = np.concatenate([hist[-4:], hist, hist[:4]])
    sm = np.convolve(ext, np.ones(5) / 5.0, mode="valid")[2:92]
    pk = int(np.argmax(sm))
    # 局部加权圆形均值精化角度到 0.1°
    win_angles = []
    win_weights = []
    for d in range(-6, 7):
        w = float(hist[(pk + d) % 90])
        if w > 0:
            win_angles.append(float(pk + d))
            win_weights.append(w)
    near_w = float(sum(win_weights))
    conf = near_w / tot
    if near_w <= 0:
        return None, 0.0
    refined_deg = (sum(a * w for a, w in zip(win_angles, win_weights)) / near_w) % 90.0
    return math.radians(refined_deg), float(conf)


def _box_corners_from_rect(
    rect_pts_2d: np.ndarray,
    z_min: float,
    z_max: float,
) -> tuple[list[list[float]], list[list[float]], tuple[float, float, float], tuple[float, float, float], float]:
    """4 个有序水平角点 (4,2) + [z_min, z_max] -> (corners_8, footprint_4, center, size_lwh, yaw_rad)。"""
    p = np.asarray(rect_pts_2d, dtype=np.float64).reshape(4, 2)
    e0 = p[1] - p[0]
    e1 = p[2] - p[1]
    l0 = float(np.hypot(e0[0], e0[1]))
    l1 = float(np.hypot(e1[0], e1[1]))
    if l0 >= l1:
        length, width = l0, l1
        yaw = math.atan2(float(e0[1]), float(e0[0]))
    else:
        length, width = l1, l0
        yaw = math.atan2(float(e1[1]), float(e1[0]))
    cx, cy = float(p[:, 0].mean()), float(p[:, 1].mean())
    cz = 0.5 * (z_min + z_max)
    height = max(0.05, float(z_max - z_min))
    bottom = [[round(float(x), 4), round(float(y), 4), round(float(z_min), 4)] for x, y in p]
    top = [[round(float(x), 4), round(float(y), 4), round(float(z_max), 4)] for x, y in p]
    fp = [[round(float(x), 4), round(float(y), 4)] for x, y in p]
    return (
        bottom + top,
        fp,
        (round(cx, 4), round(cy, 4), round(cz, 4)),
        (round(max(0.06, length), 3), round(max(0.06, width), 3), round(height, 3)),
        round(yaw, 4),
    )


def _rect_area(rect4: np.ndarray) -> float:
    e0 = rect4[1] - rect4[0]
    e1 = rect4[2] - rect4[1]
    return float(np.hypot(e0[0], e0[1]) * np.hypot(e1[0], e1[1]))


def _fit_2d_obb(
    xy: np.ndarray,
    *,
    min_side: float = 0.08,
    manhattan_yaw_rad: float | None = None,
    manhattan_conf: float = 0.0,
    manhattan_area_ratio_max: float = 1.38,
) -> np.ndarray:
    """对水平点集 (N, 2) 拟合紧凑旋转矩形；若有可靠曼哈顿房间主轴则优先正交对齐，杜绝单面 L 形斜拧。"""
    pts = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 4:
        x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
        y0, y1 = float(pts[:, 1].min()), float(pts[:, 1].max())
        x1 = max(x1, x0 + min_side)
        y1 = max(y1, y0 + min_side)
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)

    # 沿主/次方向去尾部 2.5% 飞点
    mean = pts.mean(axis=0)
    centered = pts - mean
    cov = np.cov(centered.T)
    _, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs
    lo = np.percentile(proj, 2.5, axis=0)
    hi = np.percentile(proj, 97.5, axis=0)
    inlier = (
        (proj[:, 0] >= lo[0]) & (proj[:, 0] <= hi[0])
        & (proj[:, 1] >= lo[1]) & (proj[:, 1] <= hi[1])
    )
    clean = pts[inlier] if int(np.count_nonzero(inlier)) >= 6 else pts

    rect = cv2.minAreaRect(clean.astype(np.float32))
    (rcx, rcy), (rw, rh), ang = rect
    rw = max(float(rw), min_side)
    rh = max(float(rh), min_side)
    box_free = cv2.boxPoints(((rcx, rcy), (rw, rh), ang)).astype(np.float64)

    if manhattan_yaw_rad is not None and manhattan_conf >= 0.40:
        c, s = math.cos(manhattan_yaw_rad), math.sin(manhattan_yaw_rad)
        u0 = np.array([c, s], dtype=np.float64)
        u1 = np.array([-s, c], dtype=np.float64)
        p0 = clean @ u0
        p1 = clean @ u1
        a0, b0 = float(np.percentile(p0, 2.0)), float(np.percentile(p0, 98.0))
        a1, b1 = float(np.percentile(p1, 2.0)), float(np.percentile(p1, 98.0))
        if (b0 - a0) < min_side:
            mid = 0.5 * (a0 + b0)
            a0, b0 = mid - 0.5 * min_side, mid + 0.5 * min_side
        if (b1 - a1) < min_side:
            mid = 0.5 * (a1 + b1)
            a1, b1 = mid - 0.5 * min_side, mid + 0.5 * min_side
        box_manh = np.array(
            [
                a0 * u0 + a1 * u1,
                b0 * u0 + a1 * u1,
                b0 * u0 + b1 * u1,
                a0 * u0 + b1 * u1,
            ],
            dtype=np.float64,
        )
        area_free = max(1e-4, _rect_area(box_free))
        area_manh = _rect_area(box_manh)
        # 单视角 45° 看到的细薄正面切片（花瓶/瓶子/吊灯，厚 < 0.26m）外接面积天生偏小，放宽吸附阈值防斜拧成斜片
        is_thin_slice = (min(rw, rh) < 0.26) and (max(rw, rh) < 1.15)
        if area_manh <= area_free * manhattan_area_ratio_max or (
            is_thin_slice and area_manh <= max(area_free * 2.6, 0.28)
        ):
            return box_manh

    return box_free


def _fit_vertical_plane_ransac(
    pts_xy: np.ndarray,
    *,
    inlier_thresh_m: float = 0.08,
    n_iters: int = 240,
    manhattan_yaw_rad: float | None = None,
    manhattan_conf: float = 0.0,
) -> tuple[np.ndarray, float, np.ndarray] | None:
    """在水平 XY 平面拟合竖直墙面 ``n·p = d``（``||n||=1, d>0``，法线指向墙后，即从相机朝向墙面）。

    返回 ``(normal_2d, d, inlier_mask)``。
    """
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 15:
        return None

    rng = np.random.default_rng(1337)
    best_cnt = -1
    best_n: np.ndarray | None = None
    best_d = 0.0

    idx_a = rng.integers(0, n, size=n_iters)
    idx_b = rng.integers(0, n, size=n_iters)
    for ia, ib in zip(idx_a.tolist(), idx_b.tolist()):
        if ia == ib:
            continue
        diff = pts[ib] - pts[ia]
        seg = float(np.hypot(diff[0], diff[1]))
        if seg < 0.18:
            continue
        nv = np.array([-diff[1] / seg, diff[0] / seg], dtype=np.float64)
        dv = float(nv[0] * pts[ia, 0] + nv[1] * pts[ia, 1])
        if dv < 0.0:
            nv = -nv
            dv = -dv
        err = np.abs(pts @ nv - dv)
        cnt = int(np.count_nonzero(err <= inlier_thresh_m))
        if cnt > best_cnt:
            best_cnt = cnt
            best_n = nv
            best_d = dv

    if best_n is None or best_cnt < max(12, int(n * 0.20)):
        return None

    # Total Least Squares (PCA) 精修内点平面
    mask = np.abs(pts @ best_n - best_d) <= inlier_thresh_m
    inliers = pts[mask]
    ctr = inliers.mean(axis=0)
    cov = np.cov((inliers - ctr).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    nv = eigvecs[:, 0]  # 最小特征值对应法线方向
    nv = nv / max(1e-9, float(np.hypot(nv[0], nv[1])))
    dv = float(nv @ ctr)
    if dv < 0.0:
        nv = -nv
        dv = -dv

    # 若局部/全局曼哈顿主轴可靠且法线在 ±15° 内，吸附到精确房间墙面法线
    if manhattan_yaw_rad is not None and manhattan_conf >= 0.45:
        cands = [
            np.array([math.cos(manhattan_yaw_rad), math.sin(manhattan_yaw_rad)], dtype=np.float64),
            np.array([-math.sin(manhattan_yaw_rad), math.cos(manhattan_yaw_rad)], dtype=np.float64),
        ]
        for cn in cands:
            dot = float(nv @ cn)
            if abs(dot) >= math.cos(math.radians(15.0)):
                sn = cn if dot >= 0 else -cn
                sd = float(np.median(inliers @ sn))
                if sd > 0.25:
                    sn_cnt = int(np.count_nonzero(np.abs(pts @ sn - sd) <= inlier_thresh_m * 1.20))
                    if sn_cnt >= int(best_cnt * 0.80):
                        nv, dv = sn, sd
                break

    final_mask = np.abs(pts @ nv - dv) <= (inlier_thresh_m * 1.25)
    if int(np.count_nonzero(final_mask)) < 12:
        return None
    return nv, dv, final_mask


def _seed_connected_xy_component(
    pts: np.ndarray,
    r_seed: float,
    *,
    cell_m: float = 0.14,
    seed_band_m: float = 0.40,
    min_cell_pts: int = 3,
    max_depth_behind_m: float = 2.2,
    max_obj_span_m: float = 3.2,
) -> np.ndarray:
    """保留包含前景主峰种子的 2D XY 连通块（按投影宽度动态约束纵深，既不腰斩长桌又不吞后墙）。"""
    if len(pts) < 20:
        return pts
    r_xy = np.hypot(pts[:, 0], pts[:, 1])
    keep_r = (r_xy >= max(0.35, r_seed - 0.35)) & (r_xy <= r_seed + max_depth_behind_m)
    sub = pts[keep_r]
    if len(sub) < 15:
        sub = pts

    gx = np.floor(sub[:, 0] / cell_m).astype(np.int32)
    gy = np.floor(sub[:, 1] / cell_m).astype(np.int32)
    min_x, min_y = int(gx.min()), int(gy.min())
    ix, iy = gx - min_x, gy - min_y
    W, H = int(ix.max()) + 1, int(iy.max()) + 1
    if W > 160 or H > 160 or W * H <= 1:
        return sub

    cnt_grid = np.zeros((H, W), dtype=np.int32)
    np.add.at(cnt_grid, (iy, ix), 1)
    # 仅允许 >= min_cell_pts 的实体格参与连通，防止稀疏噪点把桌子和后墙搭桥粘在一起
    grid = (cnt_grid >= min_cell_pts).astype(np.uint8)
    if int(np.count_nonzero(grid)) < 3:
        grid = (cnt_grid >= 1).astype(np.uint8)
    # 轻微闭运算连通桌腿/扶手 1 格小缝（不做膨胀避免粘后墙）
    kernel = np.ones((3, 3), dtype=np.uint8)
    closed = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, kernel)
    n_lbl, lbl_map, _, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if n_lbl <= 1:
        return sub

    pt_lbl = lbl_map[iy, ix]
    sub_r = np.hypot(sub[:, 0], sub[:, 1])
    in_seed = np.abs(sub_r - r_seed) <= seed_band_m
    seed_lbls = pt_lbl[in_seed]
    if len(seed_lbls) > 0:
        counts = np.bincount(seed_lbls, minlength=n_lbl)
        counts[0] = 0
        best_lbl = int(np.argmax(counts))
    else:
        counts = np.bincount(pt_lbl, minlength=n_lbl)
        counts[0] = 0
        best_lbl = int(np.argmax(counts))

    if best_lbl == 0:
        return sub
    comp = sub[pt_lbl == best_lbl]
    if len(comp) < 12:
        return sub

    # 若某物体紧贴墙壁被连成 > max_obj_span_m 的巨块，退回较紧的前景深度带防止吞墙
    span = max(
        float(comp[:, 0].max() - comp[:, 0].min()),
        float(comp[:, 1].max() - comp[:, 1].min()),
    )
    if span > max_obj_span_m:
        comp_r = np.hypot(comp[:, 0], comp[:, 1])
        tight = comp[comp_r <= r_seed + 1.50]
        if len(tight) >= 15:
            return tight
    return comp


def _find_foreground_seed_r(r_xy: np.ndarray) -> float:
    """在 12cm 径向直方图上寻找最靠前的显著前景峰（避开孤立近噪与后方远墙）。"""
    if len(r_xy) < 20:
        return float(np.median(r_xy))
    r_lo = float(np.percentile(r_xy, 3.0))
    r_hi = float(np.percentile(r_xy, 97.0))
    if r_hi - r_lo <= 0.35:
        return float(np.median(r_xy))
    nb = max(4, int(math.ceil((r_hi - r_lo) / 0.12)))
    hist, edges = np.histogram(r_xy, bins=nb, range=(r_lo, r_hi))
    smooth = np.convolve(hist.astype(np.float64), np.array([0.25, 0.5, 0.25]), mode="same")
    # 显著前景峰：至少达到全框最高峰的 30% 且 >= 25 点，取最靠前的那个局部极大值
    thresh = max(25.0, float(smooth.max()) * 0.30)
    for i in range(len(smooth)):
        if smooth[i] >= thresh:
            is_left = (i == 0) or (smooth[i] >= smooth[i - 1])
            is_right = (i == len(smooth) - 1) or (smooth[i] >= smooth[i + 1])
            if is_left and is_right:
                return 0.5 * (float(edges[i]) + float(edges[i + 1]))
    # 兜底：前 60% 距离段最高峰
    front_n = max(1, int(math.ceil(nb * 0.60)))
    pk = int(np.argmax(smooth[:front_n]))
    return 0.5 * (float(edges[pk]) + float(edges[pk + 1]))


_BOX_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
_NEAR_PLANE_X_M = 0.05


def _clip_box_near_plane(corners_cam: np.ndarray, *, min_x: float = _NEAR_PLANE_X_M) -> np.ndarray:
    """将相机系 8 角点 3D 框的 12 条棱裁剪到近平面 ``x >= min_x``，防止跨近平面角点投影爆炸。"""
    c = np.asarray(corners_cam, dtype=np.float64).reshape(-1, 3)
    if len(c) == 0:
        return np.empty((0, 3), dtype=np.float32)
    if len(c) != 8:
        ok = np.isfinite(c).all(axis=1) & (c[:, 0] > min_x)
        return c[ok].astype(np.float32)
    pts: list[np.ndarray] = []
    for i in range(8):
        if np.isfinite(c[i]).all() and c[i, 0] > min_x:
            pts.append(c[i])
    for ia, ib in _BOX_EDGES:
        pa, pb = c[ia], c[ib]
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            continue
        da, db = float(pa[0] - min_x), float(pb[0] - min_x)
        if (da > 0.0 and db <= 0.0) or (db > 0.0 and da <= 0.0):
            denom = float(pb[0] - pa[0])
            if abs(denom) > 1e-9:
                t = (min_x - float(pa[0])) / denom
                pts.append(pa + t * (pb - pa))
    if not pts:
        return np.empty((0, 3), dtype=np.float32)
    return np.vstack(pts).astype(np.float32)


def _project_lvl_points_to_image(
    pts_lvl_world: np.ndarray,
    intrinsics: CameraIntrinsics,
    pitch_up_deg: float = 0.0,
    roll_ccw_deg: float = 0.0,
    *,
    min_x: float = _NEAR_PLANE_X_M,
) -> tuple[np.ndarray, np.ndarray]:
    """将水平车体系 3D 点（世界米）转回相机局部系并投影到像素 ``(u, v)``。"""
    pts_cam = depitch_points(
        np.asarray(pts_lvl_world, dtype=np.float32),
        pitch_up_deg,
        roll_ccw_deg,
        inverse=True,
    )
    if len(pts_cam) == 0:
        return np.empty((0, 2), dtype=np.float64), np.zeros(0, dtype=bool)
    x = pts_cam[:, 0]
    valid = np.isfinite(pts_cam).all(axis=1) & (x > float(min_x))
    u = np.full(len(pts_cam), -9999.0, dtype=np.float64)
    v = np.full(len(pts_cam), -9999.0, dtype=np.float64)
    u[valid] = intrinsics.fx * (-pts_cam[valid, 1] / x[valid]) + intrinsics.cx
    v[valid] = intrinsics.fy * (-pts_cam[valid, 2] / x[valid]) + intrinsics.cy
    return np.column_stack([u, v]), valid


def extract_obb_3d_for_frame(
    bbox_norm: tuple[float, float, float, float],
    label: str,
    category: str,
    pts_cam_track: np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    navigable: bool = True,
    world_scale: float = 0.755,
    pitch_up_deg: float = 0.0,
    roll_ccw_deg: float = 0.0,
    default_eye_height_m: float = 1.26,
    max_range_world_m: float = 3.775,
    min_coverage_ratio: float = 0.10,
    manhattan_yaw_rad: float | None = None,
    manhattan_conf: float = 0.0,
    claimed_depth_map: np.ndarray | None = None,
    fused_lvl_world: np.ndarray | None = None,
    floor_z_override: float | None = None,
) -> tuple[OBB3D | None, np.ndarray | None, str]:
    """从单帧（可叠加局部多帧融合点云与前景深度掩码）提取 **水平车体系（世界米）** 下的精准 3D OBB。"""
    mode = classify_obb_mode(label, category, navigable=navigable)
    if mode == "skip_floor":
        return None, None, "generic_walkable_floor"

    if len(pts_cam_track) == 0:
        return None, None, "empty_pts"

    x1n, y1n, x2n, y2n = bbox_norm
    bw, bh = x2n - x1n, y2n - y1n
    if bw < 14.0 or bh < 14.0:
        return None, None, "tiny_box"

    px1, py1 = intrinsics.norm_to_pixel(x1n, y1n)
    px2, py2 = intrinsics.norm_to_pixel(x2n, y2n)
    box_w_px = max(1.0, px2 - px1)
    box_h_px = max(1.0, py2 - py1)

    pts_cam_w = np.asarray(pts_cam_track, dtype=np.float32) * float(world_scale)
    pts_lvl_w = depitch_points(pts_cam_w, pitch_up_deg, roll_ccw_deg)
    if floor_z_override is not None:
        floor_z = float(floor_z_override)
    else:
        z_wide, pk_cnt = estimate_wide_floor_z_world(pts_lvl_w, default_eye_height_m)
        floor_z = z_wide if pk_cnt >= 80 else estimate_floor_z_world(pts_lvl_w, default_eye_height_m)

    valid_r = (pts_cam_w[:, 0] >= 0.38) & (np.hypot(pts_cam_w[:, 0], pts_cam_w[:, 1]) <= max_range_world_m)
    if not np.any(valid_r):
        return None, None, "no_valid_range"

    pv_cam = pts_cam_w[valid_r]
    pv_lvl = pts_lvl_w[valid_r]
    inv_x = 1.0 / pv_cam[:, 0]
    u = intrinsics.fx * (-pv_cam[:, 1] * inv_x) + intrinsics.cx
    v = intrinsics.fy * (-pv_cam[:, 2] * inv_x) + intrinsics.cy

    # 扣减已被更近前景实体占用的像素深度（防后景墙/铁架/树借位）
    unclaimed = np.ones(len(pv_cam), dtype=bool)
    if claimed_depth_map is not None:
        h_m, w_m = claimed_depth_map.shape[:2]
        ui = np.clip(np.round(u).astype(np.int32), 0, w_m - 1)
        vi = np.clip(np.round(v).astype(np.int32), 0, h_m - 1)
        in_img = (u >= 0) & (u < w_m) & (v >= 0) & (v < h_m)
        # 仅当点落在已认领深度以内（含 +0.30m 缓冲）才判定为属于前景遮挡物
        unclaimed[in_img] = pv_cam[in_img, 0] > claimed_depth_map[vi[in_img], ui[in_img]]

    in_box = unclaimed & (u >= px1) & (u <= px2) & (v >= py1) & (v <= py2)
    n_box = int(np.count_nonzero(in_box))
    if n_box < 20:
        return None, None, "too_few_points_or_occluded"

    u_in, v_in = u[in_box], v[in_box]
    gx = np.clip(((u_in - px1) / box_w_px * 16.0).astype(np.int32), 0, 15)
    gy = np.clip(((v_in - py1) / box_h_px * 16.0).astype(np.int32), 0, 15)
    occ_cells = len(set(zip(gx.tolist(), gy.tolist())))
    coverage = occ_cells / 256.0

    # 2D 跨度门控：点不能只挤在某个小角落（彻底干掉 kf=0448 远景小门蹭绿叶、kf=0000 落地钟蹭桌面）
    u_rel = (u_in - px1) / box_w_px
    v_rel = (v_in - py1) / box_h_px
    u_span = float(np.percentile(u_rel, 95.0) - np.percentile(u_rel, 5.0))
    v_span = float(np.percentile(v_rel, 95.0) - np.percentile(v_rel, 5.0))

    eff_min_cov = 0.06 if mode == "wall_plane" else min_coverage_ratio
    if coverage < eff_min_cov:
        return None, None, f"low_coverage({coverage:.2f}<{eff_min_cov:.2f})"

    if mode != "floor_patch" and bh > 120.0 and float(np.percentile(v_rel, 15.0)) > 0.72:
        return None, None, "bottom_edge_occluder_bleed"

    if mode != "floor_patch" and (u_span < 0.28 or v_span < 0.28):
        return None, None, f"partial_corner_bleed(span={u_span:.2f}x{v_span:.2f})"

    pts_in_lvl = pv_lvl[in_box]

    # -------------------------------------------------------------- 分支 A：wall_plane（真 3D 平面 RANSAC + 精确内接矩形）
    if mode == "wall_plane":
        is_opening = bool(_OPENING_WALL_RE.search(f"{label} {category}".lower()))
        rim_pts: np.ndarray | None = None
        rim_ref_pts: np.ndarray | None = None
        used_rim_only = False
        fitted: tuple[np.ndarray, float, np.ndarray] | None = None
        if is_opening:
            # 门/窗/镜：优先仅用贴近框边的环带 rim_mask（外扩 10% 到内缩 8%）拟合真实门窗框墙面，
            # 防止敞开门洞后墙或镜中虚像点云主导 RANSAC；仅在 rim_mask 点不足时回退 in_box。
            pad_x, pad_y = box_w_px * 0.10, box_h_px * 0.10
            in_x, in_y = box_w_px * 0.08, box_h_px * 0.08
            outer = unclaimed & (u >= px1 - pad_x) & (u <= px2 + pad_x) & (v >= py1 - pad_y) & (v <= py2 + pad_y)
            inner = (u >= px1 + in_x) & (u <= px2 - in_x) & (v >= py1 + in_y) & (v <= py2 - in_y)
            rim_mask = outer & (~inner)
            rim_all = pv_lvl[rim_mask]
            rim_nf = rim_all[(rim_all[:, 2] - floor_z) >= 0.16]
            rim_pts = rim_nf if len(rim_nf) >= 25 else rim_all
            rim_ref_pts = rim_pts
            if len(rim_pts) >= 25:
                # 若环带本身同时混入前景门框与穿透后墙（双峰深度），优先取前景峰簇拟合
                rim_r = np.hypot(rim_pts[:, 0], rim_pts[:, 1])
                r_seed_rim = _find_foreground_seed_r(rim_r)
                if float(np.median(rim_r)) - r_seed_rim > 0.55:
                    rim_fg = rim_pts[rim_r <= r_seed_rim + 0.65]
                    if len(rim_fg) >= 25:
                        fitted = _fit_vertical_plane_ransac(
                            rim_fg[:, :2],
                            inlier_thresh_m=0.08,
                            n_iters=260,
                            manhattan_yaw_rad=manhattan_yaw_rad,
                            manhattan_conf=manhattan_conf,
                        )
                        if fitted is not None:
                            cand_pts = rim_fg
                            rim_ref_pts = rim_fg
                            used_rim_only = True
                if fitted is None:
                    cand_pts = rim_pts
                    fitted = _fit_vertical_plane_ransac(
                        cand_pts[:, :2],
                        inlier_thresh_m=0.08,
                        n_iters=260,
                        manhattan_yaw_rad=manhattan_yaw_rad,
                        manhattan_conf=manhattan_conf,
                    )
                    if fitted is not None:
                        used_rim_only = True
            if fitted is None:
                cand_pts = pv_lvl[rim_mask | in_box]
                cand_nf = cand_pts[(cand_pts[:, 2] - floor_z) >= 0.16]
                if len(cand_nf) >= 25:
                    cand_pts = cand_nf
                fitted = _fit_vertical_plane_ransac(
                    cand_pts[:, :2],
                    inlier_thresh_m=0.08,
                    n_iters=260,
                    manhattan_yaw_rad=manhattan_yaw_rad,
                    manhattan_conf=manhattan_conf,
                )
        else:
            # 挂画/海报墙/招牌：不透明表面，直接用框内未被前景遮挡的实测点
            cand_pts = pts_in_lvl
            cand_nf = cand_pts[(cand_pts[:, 2] - floor_z) >= 0.16]
            if len(cand_nf) >= 25:
                cand_pts = cand_nf
            fitted = _fit_vertical_plane_ransac(
                cand_pts[:, :2],
                inlier_thresh_m=0.08,
                n_iters=260,
                manhattan_yaw_rad=manhattan_yaw_rad,
                manhattan_conf=manhattan_conf,
            )

        if fitted is None:
            return None, None, "wall_plane_ransac_failed"
        nv, dv, inl_mask = fitted
        inliers = cand_pts[inl_mask]

        if is_opening:
            if dv > max_range_world_m + 0.25:
                return None, None, f"opening_plane_too_far(dv={dv:.2f})"
            if rim_ref_pts is not None and len(rim_ref_pts) >= 10:
                rim_proj = rim_ref_pts[:, :2].astype(np.float64) @ nv
                rim_d_med = float(np.median(rim_proj))
                rim_tol = 0.65 if used_rim_only else 0.55
                if rim_d_med > 0.25 and abs(dv - rim_d_med) > rim_tol:
                    return None, None, f"opening_plane_depth_mismatch(dv={dv:.2f} vs rim={rim_d_med:.2f})"

        # 检查平面内点是否真的覆盖了 2D 框的相当比例（而非只由框外边缘蹭出假平面）
        inl_uv, inl_ok = _project_lvl_points_to_image(inliers, intrinsics, pitch_up_deg, roll_ccw_deg)
        inl_in = inl_ok & (inl_uv[:, 0] >= px1 - box_w_px * 0.08) & (inl_uv[:, 0] <= px2 + box_w_px * 0.08) & (inl_uv[:, 1] >= py1 - box_h_px * 0.08) & (inl_uv[:, 1] <= py2 + box_h_px * 0.08)
        if int(np.count_nonzero(inl_in)) < 20:
            return None, None, "wall_inliers_outside_box"
        iu_rel = (inl_uv[inl_in, 0] - px1) / box_w_px
        iv_rel = (inl_uv[inl_in, 1] - py1) / box_h_px
        if (float(np.percentile(iu_rel, 95) - np.percentile(iu_rel, 5)) < 0.30) or (
            float(np.percentile(iv_rel, 95) - np.percentile(iv_rel, 5)) < 0.30
        ):
            return None, None, "wall_inliers_narrow_span"

        # 中心射线与墙面法线夹角门控：拒绝 <13° 的极端掠射薄片
        rc_mid = np.array(
            [[1.0, -(0.5 * (px1 + px2) - intrinsics.cx) / intrinsics.fx, -(0.5 * (py1 + py2) - intrinsics.cy) / intrinsics.fy]],
            dtype=np.float32,
        )
        rl_mid = depitch_points(rc_mid, pitch_up_deg, roll_ccw_deg)[0].astype(np.float64)
        rl_mid_xy = rl_mid[:2] / max(1e-6, float(np.hypot(rl_mid[0], rl_mid[1])))
        if float(nv @ rl_mid_xy) < 0.22:
            return None, None, "wall_plane_too_grazing"

        inl_r_p98 = float(np.percentile(np.hypot(inliers[:, 0], inliers[:, 1]), 98.0))
        if is_opening:
            ray_t_max = min(max_range_world_m + 0.8, dv * 1.8 + 0.6, inl_r_p98 + 1.2)
        else:
            ray_t_max = min(max_range_world_m + 0.8, dv * 2.2 + 0.8)

        # 精确射线-平面求交（水平系）：r_lvl = depitch([1, -(u-cx)/fx, -(v-cy)/fy])，t = d / (n · r_lvl_xy)
        def intersect_ray_plane(u_px: float, v_px: float) -> np.ndarray | None:
            rc = np.array(
                [[1.0, -(u_px - intrinsics.cx) / intrinsics.fx, -(v_px - intrinsics.cy) / intrinsics.fy]],
                dtype=np.float32,
            )
            rl = depitch_points(rc, pitch_up_deg, roll_ccw_deg)[0].astype(np.float64)
            denom = float(nv[0] * rl[0] + nv[1] * rl[1])
            if denom <= 0.14:
                return None
            t = dv / denom
            if t < 0.35 or t > ray_t_max:
                return None
            return rl * t

        # 墙面切向 t = (ny, -nx) 恒指「从左到右」
        tv = np.array([nv[1], -nv[0]], dtype=np.float64)
        inl_s = inliers[:, :2].astype(np.float64) @ tv
        s_inl_lo, s_inl_hi = float(np.percentile(inl_s, 1.5)), float(np.percentile(inl_s, 98.5))
        z_inl_lo, z_inl_hi = float(np.percentile(inliers[:, 2], 1.5)), float(np.percentile(inliers[:, 2], 98.5))

        p_tl = intersect_ray_plane(px1, py1)
        p_bl = intersect_ray_plane(px1, py2)
        p_tr = intersect_ray_plane(px2, py1)
        p_br = intersect_ray_plane(px2, py2)

        if all(p is not None for p in (p_tl, p_bl, p_tr, p_br)):
            assert p_tl is not None and p_bl is not None and p_tr is not None and p_br is not None
            s_tl, s_bl = float(p_tl[:2] @ tv), float(p_bl[:2] @ tv)
            s_tr, s_br = float(p_tr[:2] @ tv), float(p_br[:2] @ tv)
            # 精确反演广角俯仰 2D AABB 的外扩：内接矩形 = [max(左), min(右)] × [max(底), min(顶)]
            s_lo = max(s_tl, s_bl)
            s_hi = min(s_tr, s_br)
            z_lo = max(float(p_bl[2]), float(p_br[2]))
            z_hi = min(float(p_tl[2]), float(p_tr[2]))

            # 极端斜视角退化保护：若内接退化过窄，则回退到四条边中点射线求交
            s_outer_span = max(s_tr, s_br) - min(s_tl, s_bl)
            if s_hi - s_lo < max(0.18, 0.30 * s_outer_span):
                p_ml = intersect_ray_plane(px1, 0.5 * (py1 + py2))
                p_mr = intersect_ray_plane(px2, 0.5 * (py1 + py2))
                if p_ml is not None and p_mr is not None:
                    s_lo = float(p_ml[:2] @ tv)
                    s_hi = float(p_mr[:2] @ tv)
            z_outer_span = max(float(p_tl[2]), float(p_tr[2])) - min(float(p_bl[2]), float(p_br[2]))
            if z_hi - z_lo < max(0.18, 0.30 * z_outer_span):
                p_mt = intersect_ray_plane(0.5 * (px1 + px2), py1)
                p_mb = intersect_ray_plane(0.5 * (px1 + px2), py2)
                if p_mt is not None and p_mb is not None:
                    z_lo = float(p_mb[2])
                    z_hi = float(p_mt[2])
            # 用实际内点范围限幅防止广角掠射角拉出墙外（开口类放宽以容忍门窗中心空洞）
            if not is_opening:
                s_lo = max(s_lo, s_inl_lo - 0.15)
                s_hi = min(s_hi, s_inl_hi + 0.15)
            else:
                s_lo = max(s_lo, s_inl_lo - 0.55)
                s_hi = min(s_hi, s_inl_hi + 0.55)
                z_lo = max(z_lo, z_inl_lo - 0.75)
                z_hi = min(z_hi, z_inl_hi + 0.75)
        else:
            # 宽视角极端掠射角（例如 121° 画面最右边的斜墙）：直接用实际 RANSAC 墙面内点包络
            if s_inl_hi - s_inl_lo < 0.20 or z_inl_hi - z_inl_lo < 0.20:
                return None, None, "wall_ray_grazing_or_behind"
            s_lo, s_hi = s_inl_lo, s_inl_hi
            z_lo, z_hi = z_inl_lo, z_inl_hi

        if s_hi <= s_lo + 0.14 or z_hi <= z_lo + 0.14:
            return None, None, "degenerate_wall_rect"

        # 针孔尺度自洽门控：防止 40px 窄斜小画框被掠射平面拉成 1.9m 刀片或 1.5m 幽灵高板
        mid_pt_xy = nv * dv + tv * (0.5 * (s_lo + s_hi))
        d_mid = max(0.5, float(np.hypot(mid_pt_xy[0], mid_pt_xy[1])))
        w_pin = (box_w_px / max(1.0, intrinsics.fx)) * d_mid
        h_pin = (box_h_px / max(1.0, intrinsics.fy)) * d_mid
        w_fit = s_hi - s_lo
        h_fit = z_hi - z_lo
        if not is_opening:
            if w_fit > max(1.5, 2.8 * w_pin):
                return None, None, f"wall_grazing_stretch(w={w_fit:.2f}>2.8*{w_pin:.2f})"
            if h_fit > max(0.95, 1.95 * h_pin) or h_fit < 0.30 * h_pin:
                return None, None, f"wall_scale_mismatch(h={h_fit:.2f} vs {h_pin:.2f})"
        else:
            if w_fit > max(2.2, 3.6 * w_pin):
                return None, None, f"opening_grazing_stretch(w={w_fit:.2f}>3.6*{w_pin:.2f})"
            if h_fit > max(1.6, 2.6 * h_pin) or h_fit < 0.25 * h_pin:
                return None, None, f"opening_scale_mismatch(h={h_fit:.2f} vs {h_pin:.2f})"

        z_lo = max(floor_z, z_lo)
        z_hi = max(z_lo + 0.15, z_hi)
        # 门洞底边若离地 < 0.25m 自然贴地
        if category == "doorway" and 0.0 < (z_lo - floor_z) <= 0.25:
            z_lo = floor_z

        half_t = 0.06  # 12cm 贴墙薄片（前表面距平面 0，向墙内收 12cm，视觉上更贴墙不凸出）
        a_pt = nv * dv + tv * s_lo
        b_pt = nv * dv + tv * s_hi
        rect4 = np.array(
            [
                a_pt - nv * 0.02,
                b_pt - nv * 0.02,
                b_pt + nv * (2.0 * half_t),
                a_pt + nv * (2.0 * half_t),
            ],
            dtype=np.float64,
        )
        c8, fp4, ctr, lwh, yaw = _box_corners_from_rect(rect4, z_lo, z_hi)
        obb = OBB3D(
            center_xyz=ctr,
            size_lwh=lwh,
            yaw_rad=yaw,
            corners_8=c8,
            footprint_4=fp4,
            height_above_floor_range=(round(z_lo - floor_z, 3), round(z_hi - floor_z, 3)),
            point_count=int(len(inliers)),
            coverage_ratio=round(coverage, 3),
            fit_mode="wall_plane",
        )
        return obb, inliers, "ok"

    # -------------------------------------------------------------- 分支 B：floor_patch（水池/草地/台阶薄片）
    if mode == "floor_patch":
        sx, sy = box_w_px * 0.06, box_h_px * 0.06
        core_m = unclaimed & (u >= px1 + sx) & (u <= px2 - sx) & (v >= py1 + sy) & (v <= py2 - sy)
        cand = pv_lvl[core_m] if int(np.count_nonzero(core_m)) >= 25 else pts_in_lvl
        # 仅保留近地面高度带 [-0.35, +0.35] m（排除蹭到的墙体/栏杆）
        near_g = cand[(cand[:, 2] >= floor_z - 0.35) & (cand[:, 2] <= floor_z + 0.35)]
        if len(near_g) >= 20:
            cand = near_g
        r_seed = _find_foreground_seed_r(np.hypot(cand[:, 0], cand[:, 1]))
        cluster = _seed_connected_xy_component(cand, r_seed, cell_m=0.16, max_obj_span_m=6.0)
        if len(cluster) < 15:
            return None, None, "floor_cluster_too_small"
        rect4 = _fit_2d_obb(
            cluster[:, :2],
            min_side=0.18,
            manhattan_yaw_rad=manhattan_yaw_rad,
            manhattan_conf=manhattan_conf,
            manhattan_area_ratio_max=1.80,
        )
        z_lo = float(np.percentile(cluster[:, 2], 10.0))
        z_hi = min(z_lo + 0.16, max(z_lo + 0.08, float(np.percentile(cluster[:, 2], 85.0))))
        c8, fp4, ctr, lwh, yaw = _box_corners_from_rect(rect4, z_lo, z_hi)
        obb = OBB3D(
            center_xyz=ctr,
            size_lwh=lwh,
            yaw_rad=yaw,
            corners_8=c8,
            footprint_4=fp4,
            height_above_floor_range=(round(z_lo - floor_z, 3), round(z_hi - floor_z, 3)),
            point_count=int(len(cluster)),
            coverage_ratio=round(coverage, 3),
            fit_mode="floor_patch",
        )
        return obb, cluster, "ok"

    # -------------------------------------------------------------- 分支 C：solid_obb（实心家具/道具）
    # 轻微内缩 5%（留足桌边与桌腿）
    sx, sy = box_w_px * 0.05, box_h_px * 0.05
    core_m = unclaimed & (u >= px1 + sx) & (u <= px2 - sx) & (v >= py1 + sy) & (v <= py2 - sy)
    cand = pv_lvl[core_m] if int(np.count_nonzero(core_m)) >= 25 else pts_in_lvl

    above_floor = cand[(cand[:, 2] - floor_z) >= 0.13]
    if len(above_floor) < 18:
        return None, None, "only_floor_points"
    cand = above_floor

    r_seed = _find_foreground_seed_r(np.hypot(cand[:, 0], cand[:, 1]))
    # 投影几何先验：按物体在前景距离处的表观物理宽度自适应限制最大纵深（瘦高落地钟不吞后墙、宽大工作台不腰斩）
    w_front_m = (box_w_px / max(1.0, intrinsics.fx)) * max(0.6, r_seed)
    depth_mult = 1.35 if box_w_px < 0.72 * box_h_px else 2.10
    max_depth_behind = max(0.55, min(2.30, w_front_m * depth_mult))
    cluster = _seed_connected_xy_component(
        cand,
        r_seed,
        cell_m=0.14,
        max_depth_behind_m=max_depth_behind,
        max_obj_span_m=max(1.2, min(3.2, w_front_m * 2.6)),
    )
    if len(cluster) < 15:
        return None, None, "cluster_too_small"

    # 二次核验：提取出的前景簇在 2D 框内的跨度不能只是 1 个小角（防后景树偷到半角桌边）
    cl_uv, cl_ok = _project_lvl_points_to_image(cluster, intrinsics, pitch_up_deg, roll_ccw_deg)
    if int(np.count_nonzero(cl_ok)) < 15:
        return None, None, "cluster_proj_empty"
    cu_rel = (cl_uv[cl_ok, 0] - px1) / box_w_px
    cv_rel = (cl_uv[cl_ok, 1] - py1) / box_h_px
    cu_span = float(np.percentile(cu_rel, 95) - np.percentile(cu_rel, 5))
    cv_span = float(np.percentile(cv_rel, 95) - np.percentile(cv_rel, 5))
    if cu_span < 0.28 or cv_span < 0.26:
        return None, None, f"cluster_too_partial({cu_span:.2f}x{cv_span:.2f})"

    fit_pts = cluster

    rect4 = _fit_2d_obb(
        fit_pts[:, :2],
        min_side=0.12,
        manhattan_yaw_rad=manhattan_yaw_rad,
        manhattan_conf=manhattan_conf,
        manhattan_area_ratio_max=1.65,
    )
    z_lo = float(np.percentile(fit_pts[:, 2], 3.0))
    z_hi = float(np.percentile(fit_pts[:, 2], 97.0))
    # 仅对家具（桌/椅/柜/架）做桌腿自动贴地；prop（架上黑罐/绿瓶/书堆）保持真实离地高度，避免拉成落地柱
    if category == "furniture" and 0.08 <= (z_lo - floor_z) <= 0.55:
        z_lo = floor_z
    z_hi = max(z_lo + 0.08, z_hi)

    # 高大物体 2D 框却只拟合出 < 14cm 极薄一片 → 典型蹭边伪影，拒收
    if bh > 160.0 and (z_hi - z_lo) < 0.15:
        return None, None, f"flat_sliver_artifact(h={z_hi - z_lo:.2f}m)"

    c8, fp4, ctr, lwh, yaw = _box_corners_from_rect(rect4, z_lo, z_hi)
    obb = OBB3D(
        center_xyz=ctr,
        size_lwh=lwh,
        yaw_rad=yaw,
        corners_8=c8,
        footprint_4=fp4,
        height_above_floor_range=(round(z_lo - floor_z, 3), round(z_hi - floor_z, 3)),
        point_count=int(len(fit_pts)),
        coverage_ratio=round(coverage, 3),
        fit_mode="solid_obb",
    )
    return obb, fit_pts, "ok"


def _angle_diff_mod90_deg(a_deg: float, b_deg: float) -> float:
    return abs(((a_deg - b_deg + 45.0) % 90.0) - 45.0)


def compute_global_manhattan_rad(
    samples_deg_weight: list[tuple[float, float]],
    *,
    min_r_vec: float = 0.55,
    trim_deg: float = 15.0,
) -> tuple[float | None, float]:
    """用 4× 圆均值（模 90°）从多帧局部墙角样本中计算鲁棒的地图级曼哈顿主轴，并剔除 ``±trim_deg`` 外离群帧。"""
    if not samples_deg_weight:
        return None, 0.0

    def _circ_mean(items: list[tuple[float, float]]) -> tuple[float, float]:
        sx = sum(w * math.cos(math.radians(4.0 * a)) for a, w in items)
        sy = sum(w * math.sin(math.radians(4.0 * a)) for a, w in items)
        wt = sum(w for _, w in items)
        if wt <= 1e-6:
            return 0.0, 0.0
        ang = (math.degrees(math.atan2(sy, sx)) / 4.0) % 90.0
        r = math.hypot(sx, sy) / wt
        return ang, r

    ang0, r0 = _circ_mean(samples_deg_weight)
    if r0 < min_r_vec * 0.80:
        return None, 0.0
    inliers = [(a, w) for a, w in samples_deg_weight if _angle_diff_mod90_deg(a, ang0) <= trim_deg]
    if len(inliers) < max(2, int(len(samples_deg_weight) * 0.55)):
        if r0 >= min_r_vec:
            return math.radians(ang0), float(min(0.95, r0))
        return None, 0.0
    ang1, r1 = _circ_mean(inliers)
    inlier_w = sum(w for _, w in inliers)
    tot_w = sum(w for _, w in samples_deg_weight)
    conf = float(min(0.95, r1 * (inlier_w / max(tot_w, 1e-6))))
    if conf < min_r_vec:
        return None, 0.0
    return math.radians(ang1), conf


def _seg_dist_2d_sq_xy(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    abx = bx - ax
    aby = by - ay
    denom = abx * abx + aby * aby
    if denom <= 1e-12:
        dx = px - ax
        dy = py - ay
        return dx * dx + dy * dy
    t = ((px - ax) * abx + (py - ay) * aby) / denom
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    dx = px - (ax + t * abx)
    dy = py - (ay + t * aby)
    return dx * dx + dy * dy


def _seg_dist_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return math.sqrt(
        _seg_dist_2d_sq_xy(float(p[0]), float(p[1]), float(a[0]), float(a[1]), float(b[0]), float(b[1]))
    )


def _build_poly_cache(
    fp: Any,
) -> tuple[np.ndarray, float, tuple[tuple[float, float], ...], tuple[float, float, float, float]] | None:
    pa = np.asarray(fp, dtype=np.float32).reshape(-1, 2)
    if len(pa) < 3:
        return None
    hull = cv2.convexHull(pa)
    area = float(abs(cv2.contourArea(hull)))
    if area <= 1e-6:
        return None
    va = hull.reshape(-1, 2)
    verts = tuple((float(x), float(y)) for x, y in va)
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    return hull, area, verts, (min(xs), min(ys), max(xs), max(ys))


def _poly_metrics_cached(
    ca: tuple[np.ndarray, float, tuple[tuple[float, float], ...], tuple[float, float, float, float]] | None,
    cb: tuple[np.ndarray, float, tuple[tuple[float, float], ...], tuple[float, float, float, float]] | None,
    *,
    max_gap: float = 3.5,
) -> tuple[float, float, float, float, float, float]:
    """基于缓存凸包计算 ``(iou_xy, ios_xy, gap_xy, inter_xy, area_a, area_b)``（零重复 ``convexHull`` 与零 numpy 标量开销）。"""
    if ca is None or cb is None:
        return 0.0, 0.0, 99.0, 0.0, 0.0, 0.0
    ha, area_a, va, (ax0, ay0, ax1, ay1) = ca
    hb, area_b, vb, (bx0, by0, bx1, by1) = cb
    gx = bx0 - ax1 if bx0 > ax1 else (ax0 - bx1 if ax0 > bx1 else 0.0)
    if gx > max_gap:
        return 0.0, 0.0, 99.0, 0.0, area_a, area_b
    gy = by0 - ay1 if by0 > ay1 else (ay0 - by1 if ay0 > by1 else 0.0)
    if gy > max_gap:
        return 0.0, 0.0, 99.0, 0.0, area_a, area_b

    if gx == 0.0 and gy == 0.0:
        inter_area, _ = cv2.intersectConvexConvex(ha, hb)
        inter = float(inter_area) if inter_area > 0.0 else 0.0
        if inter > 1e-6:
            union = area_a + area_b - inter
            if union < 1e-6:
                union = 1e-6
            mn = area_a if area_a < area_b else area_b
            return inter / union, inter / (mn if mn > 1e-6 else 1e-6), 0.0, inter, area_a, area_b

    # 不相交时用纯 Python 浮点算精确边到边最短距离（两四边形 4+4 顶点对边）
    best_sq = 1e9
    na = len(va)
    nb = len(vb)
    for px, py in va:
        for j in range(nb):
            ax, ay = vb[j]
            bx, by = vb[j + 1] if j + 1 < nb else vb[0]
            dsq = _seg_dist_2d_sq_xy(px, py, ax, ay, bx, by)
            if dsq < best_sq:
                best_sq = dsq
    for px, py in vb:
        for i in range(na):
            ax, ay = va[i]
            bx, by = va[i + 1] if i + 1 < na else va[0]
            dsq = _seg_dist_2d_sq_xy(px, py, ax, ay, bx, by)
            if dsq < best_sq:
                best_sq = dsq
    return 0.0, 0.0, math.sqrt(best_sq), 0.0, area_a, area_b


def _poly_overlap_and_gap(fp_a: Any, fp_b: Any) -> tuple[float, float, float]:
    """计算两个凸四边形占地（世界米）的精确 ``(iou_xy, ios_xy, edge_gap_m)``。"""
    iou_xy, ios_xy, gap_xy, _, _, _ = _poly_metrics_cached(_build_poly_cache(fp_a), _build_poly_cache(fp_b), max_gap=3.5)
    return iou_xy, ios_xy, gap_xy


def _obb_pair_3d_metrics(
    fp_a: Any,
    z_a: tuple[float, float],
    fp_b: Any,
    z_b: tuple[float, float],
    *,
    poly_a: Any = None,
    poly_b: Any = None,
    max_gap: float = 3.5,
) -> tuple[float, float, float, float, float, float]:
    """返回 ``(iou_xy, ios_xy, gap_xy, gap_z, iou_3d, ios_3d)``。"""
    za0, za1 = float(z_a[0]), float(z_a[1])
    zb0, zb1 = float(z_b[0]), float(z_b[1])
    gap_z = zb0 - za1 if zb0 > za1 else (za0 - zb1 if za0 > zb1 else 0.0)
    ca = poly_a if poly_a is not None else _build_poly_cache(fp_a)
    cb = poly_b if poly_b is not None else _build_poly_cache(fp_b)
    iou_xy, ios_xy, gap_xy, inter_xy, aa, ab = _poly_metrics_cached(ca, cb, max_gap=max_gap)
    if iou_xy <= 0.0 or inter_xy <= 1e-6:
        return iou_xy, ios_xy, gap_xy, gap_z, 0.0, 0.0
    z_ov = (za1 if za1 < zb1 else zb1) - (za0 if za0 > zb0 else zb0)
    if z_ov <= 0.0:
        return iou_xy, ios_xy, gap_xy, gap_z, 0.0, 0.0
    ha = za1 - za0
    hb = zb1 - zb0
    va = aa * (ha if ha > 0.05 else 0.05)
    vb = ab * (hb if hb > 0.05 else 0.05)
    inter_v = inter_xy * z_ov
    denom = va + vb - inter_v
    iou_3d = inter_v / (denom if denom > 1e-6 else 1e-6)
    mv = va if va < vb else vb
    ios_3d = inter_v / (mv if mv > 1e-6 else 1e-6)
    return iou_xy, ios_xy, gap_xy, gap_z, iou_3d, ios_3d


def _fp_long_dir(fp: Any) -> np.ndarray:
    p = np.asarray(fp, dtype=np.float64).reshape(-1, 2)
    e0 = p[1] - p[0]
    e1 = p[2] - p[1]
    v = e0 if np.hypot(e0[0], e0[1]) >= np.hypot(e1[0], e1[1]) else e1
    n = max(1e-9, float(np.hypot(v[0], v[1])))
    return v / n


_CROSS_CAT_DECOR_PROP = frozenset({"decor", "prop"})


def _cats_merge_compat(cat_a: str, cat_b: str) -> bool:
    if cat_a == cat_b:
        return True
    return cat_a in _CROSS_CAT_DECOR_PROP and cat_b in _CROSS_CAT_DECOR_PROP


def _pad_thin_fp(fp: Any, pad_m: float = 0.20, min_short_m: float = 0.30) -> list[list[float]]:
    """仅当薄片 ``wall_plane`` 短边小于 ``min_short_m`` 时沿短轴外扩 ``pad_m``，供 3D 重叠判据使用（不改输出框）。"""
    p = np.asarray(fp, dtype=np.float64).reshape(-1, 2)
    if len(p) != 4:
        return [[float(x), float(y)] for x, y in p]
    e0 = p[1] - p[0]
    e1 = p[2] - p[1]
    l0 = float(np.hypot(e0[0], e0[1]))
    l1 = float(np.hypot(e1[0], e1[1]))
    short_len, sv = (l0, e0) if l0 <= l1 else (l1, e1)
    if short_len >= min_short_m or short_len < 1e-6:
        return [[float(x), float(y)] for x, y in p]
    u = sv / short_len
    ctr = p.mean(axis=0)
    signs = np.where((p - ctr) @ u >= 0.0, 1.0, -1.0)[:, None]
    out = p + signs * u[None, :] * float(pad_m)
    return [[float(x), float(y)] for x, y in out]


def _translate_corners(c8: list[list[float]], dx: float, dy: float) -> tuple[list[list[float]], list[list[float]], list[float]]:
    out = [[round(float(x + dx), 4), round(float(y + dy), 4), round(float(z), 4)] for x, y, z in c8]
    fp = [[round(float(x), 3), round(float(y), 3)] for x, y, _ in out[:4]]
    arr = np.asarray(out, dtype=np.float64)
    ctr = [round(float(v), 3) for v in arr.mean(axis=0)]
    return out, fp, ctr


def merge_map_obbs(
    map_obbs: list[dict[str, Any]],
    *,
    map_manh_rad: float | None = None,
    map_manh_conf: float = 0.0,
    drift_thr_m: float = 0.65,
    co_exclude: set[tuple[str, str]] | frozenset[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """跨关键帧 + 同帧重叠加权凝聚去重（防一个物体标多个，且防跨圈漂移把小凳子拉胖成 1.6m 长条）。"""
    drift_thr = max(0.0, float(drift_thr_m))
    solid_gap_thr = min(0.55, drift_thr)
    clusters: list[dict[str, Any]] = []
    for uid, item in enumerate(map_obbs):
        c8 = item["corners_8_map_world"]
        zs = [p[2] for p in c8]
        z_rng = (float(min(zs)), float(max(zs)))
        fam = item.get("canonical_family") or canonical_label_family(item["label"])
        haz, blk = classify_hazard_level(item["label"], item["category"])
        q = float(item.get("quality_score") or max(0.05, float(item.get("coverage", 0.2))))
        fp = item["footprint_map_world"]
        raw_oid = item.get("obs_id")
        oid_str = "" if raw_oid is None else str(raw_oid)
        enriched = {**item, "_z_rng": z_rng, "_q": q, "_family": fam, "_haz": haz, "_blk": blk, "_oid": oid_str}
        clusters.append(
            {
                "uid": uid,
                "ver": 0,
                "family": fam,
                "category": item["category"],
                "fit_mode": item["fit_mode"],
                "hazard_level": haz,
                "blocks_nav": blk,
                "navigable": bool(item.get("navigable", not blk)),
                "items": [enriched],
                "kf_set": {int(item["kf_id"])},
                "obs_set": {oid_str} if oid_str else set(),
                "best": enriched,
                "fp": fp,
                "poly": _build_poly_cache(fp),
                "ldir": _fp_long_dir(fp) if item["fit_mode"] == "wall_plane" else None,
                "c8": c8,
                "z_rng": z_rng,
                "ctr": list(item["center_map_world"]),
                "lwh": list(item["size_lwh"]),
            }
        )

    _cos25 = math.cos(math.radians(25.0))

    def _is_co_excluded(a: dict[str, Any], b: dict[str, Any]) -> bool:
        if not co_exclude:
            return False
        sa = a["obs_set"]
        sb = b["obs_set"]
        if not sa or not sb:
            return False
        for oa in sa:
            for ob in sb:
                pair = (oa, ob) if oa <= ob else (ob, oa)
                if pair in co_exclude:
                    return True
        return False

    def _pair_score(a: dict[str, Any], b: dict[str, Any]) -> float:
        """返回合并匹配分（越小越优先；>= 1e6 表示不可合并）。"""
        same_fam = a["family"] == b["family"]
        same_cat = a["category"] == b["category"]
        if not same_fam and not _cats_merge_compat(a["category"], b["category"]):
            return 1e9
        fm_a = a["fit_mode"]
        fm_b = b["fit_mode"]
        both_wall = fm_a == "wall_plane" and fm_b == "wall_plane"
        mixed_ws = (
            fm_a != fm_b
            and fm_a in ("solid_obb", "wall_plane")
            and fm_b in ("solid_obb", "wall_plane")
        )
        if fm_a != fm_b and not mixed_ws:
            return 1e9

        za0, za1 = a["z_rng"]
        zb0, zb1 = b["z_rng"]
        gap_z = zb0 - za1 if zb0 > za1 else (za0 - zb1 if za0 > zb1 else 0.0)
        if gap_z > (0.70 if fm_a == "wall_plane" else 0.50):
            return 1e9

        ca, cb = a["ctr"], b["ctr"]
        la = float(a["lwh"][0])
        lb = float(b["lwh"][0])
        if la < 0.1:
            la = 0.1
        if lb < 0.1:
            lb = 0.1
        max_reach = 0.5 * (la + lb) + max(1.25, drift_thr)
        dx_c = ca[0] - cb[0]
        if dx_c > max_reach or dx_c < -max_reach:
            return 1e9
        dy_c = ca[1] - cb[1]
        if dy_c > max_reach or dy_c < -max_reach:
            return 1e9
        cdist = math.hypot(dx_c, dy_c)
        if cdist > max_reach:
            return 1e9

        disjoint_kf = a["kf_set"].isdisjoint(b["kf_set"])
        wall_parallel = True
        has_wall = fm_a == "wall_plane" or fm_b == "wall_plane"
        # 同帧非相交（仅 grass 允许 <= 0.35m）或跨帧不同族（仅 3D 重叠/薄片近接触）→ 可在 AABB 层直接剪枝
        if not disjoint_kf:
            if not same_fam:
                return 1e9
            if gap_z > 0.0 and not (fm_a == "floor_patch" and a["family"] == "grass"):
                return 1e9
            mg = 0.35 if (fm_a == "floor_patch" and a["family"] == "grass") else 0.0
        elif not same_fam:
            if gap_z > 0.0:
                return 1e9
            if (not same_cat or has_wall) and cdist > 0.65:
                return 1e9
            mg = 0.15 if has_wall else 0.0
        elif both_wall:
            va = a["ldir"] if a["ldir"] is not None else _fp_long_dir(a["fp"])
            vb = b["ldir"] if b["ldir"] is not None else _fp_long_dir(b["fp"])
            wall_parallel = abs(float(va[0] * vb[0] + va[1] * vb[1])) >= _cos25
            if wall_parallel:
                mg = 1.15 if (la >= 2.0 or lb >= 2.0) else 0.55
            else:
                # 斜视角/弧形墙导致 RANSAC 法线翻偏 ~80-90° 时，仅放行极近且交叉/紧贴的同族薄片
                if cdist > 0.65 or gap_z > 0.35:
                    return 1e9
                mg = 0.15
        elif fm_a == "floor_patch":
            if gap_z > 0.45:
                return 1e9
            mg = 0.55
        else:
            mg = solid_gap_thr

        if co_exclude and _is_co_excluded(a, b):
            return 1e9

        dz = abs(ca[2] - cb[2])
        iou_xy, ios_xy, gap_xy, gap_z, iou_3d, ios_3d = _obb_pair_3d_metrics(
            a["fp"], a["z_rng"], b["fp"], b["z_rng"], poly_a=a["poly"], poly_b=b["poly"], max_gap=mg
        )
        size_ratio = (la / lb) if la >= lb else (lb / la)

        # 1) 同帧场景：仅合并明显重叠的同族双标框或紧贴草坪片（绝不合并同帧两个独立凳子/挂画）
        if not disjoint_kf:
            if same_fam and a["fit_mode"] == "floor_patch" and a["family"] == "grass" and gap_xy <= 0.35:
                return gap_xy + 0.1
            if same_fam and (iou_3d >= 0.30 or ios_3d >= 0.65):
                return 0.05 + (1.0 - iou_3d) * 0.2
            return 1e9

        # 2) 跨帧不同族但同/兼容类别（decor <-> prop，不含 mirror <-> window / hazard_zone）：
        #    仅当 3D 体积高度重合才去重；含 0.14m 薄片 wall_plane 且极近接触时临时沿短轴外扩 0.20m 再算重合。
        if not same_fam:
            if not same_cat and cdist > 0.65:
                return 1e9
            if has_wall:
                if cdist > 0.65 or gap_xy > 0.15:
                    return 1e9
                p_fa = _pad_thin_fp(a["fp"]) if fm_a == "wall_plane" else a["fp"]
                p_fb = _pad_thin_fp(b["fp"]) if fm_b == "wall_plane" else b["fp"]
                _, _, _, _, p_iou3, p_ios3 = _obb_pair_3d_metrics(
                    p_fa, a["z_rng"], p_fb, b["z_rng"], max_gap=0.05
                )
                if p_iou3 >= 0.35 or (p_ios3 >= 0.65 and size_ratio <= 2.0):
                    return 0.35 + (1.0 - p_iou3) * 0.5
                return 1e9
            if (iou_3d >= 0.35) or (ios_3d >= 0.65 and size_ratio <= 2.0):
                return (0.30 if same_cat else 0.40) + (1.0 - iou_3d) * 0.5
            return 1e9

        # 3) 跨帧同族：按几何类别用精准判据
        if both_wall:
            if wall_parallel:
                if gap_z > 0.70:
                    return 1e9
                max_gap = 1.15 if max(la, lb) >= 2.0 else 0.55
                if gap_xy <= max_gap:
                    return gap_xy + 0.2 * gap_z
                return 1e9
            if cdist <= 0.65 and gap_z <= 0.35 and gap_xy <= 0.15:
                return 0.35 + cdist * 0.4 + gap_xy
            return 1e9

        if a["fit_mode"] == "floor_patch":
            if gap_z <= 0.45 and gap_xy <= 0.55:
                return gap_xy
            return 1e9

        # solid_obb（家具/道具）
        if gap_z > 0.50:
            return 1e9
        if iou_xy >= 0.12 or ios_xy >= 0.40:
            return 0.05 + (1.0 - max(iou_xy, ios_xy)) * 0.4
        if gap_xy <= solid_gap_thr:
            return 0.20 + gap_xy
        # 固定中等 SLAM 漂移容差（不再随 min_dkf 线性放到 2.05m；兼容回环残差 0.34–1.14m）
        if (
            fm_a == fm_b
            and a["category"] == b["category"]
            and cdist <= drift_thr
            and size_ratio <= 1.75
            and dz <= 0.30
        ):
            return 0.80 + cdist * 0.5
        return 1e9

    def _rebuild_cluster(cl: dict[str, Any]) -> None:
        items = cl["items"]
        # 挑出质量最高的锚点观测：q_score 已在提交时施加裁切与近距上限惩罚，这里不再重复折减；
        # 大墙面优先最宽版本；当多个观测均为裁切帧时，抑制面积不足中位数 25% 的贴脸细条（如 0.34m 沙发扶手）。
        max_l = max(float(it["size_lwh"][0]) for it in items)
        areas = sorted(float(it["size_lwh"][0]) * float(it["size_lwh"][1]) for it in items)
        med_area = areas[len(areas) // 2] if areas else 0.0
        has_wall_item = any(it["fit_mode"] == "wall_plane" for it in items) and not any(it["fit_mode"] == "floor_patch" for it in items)

        def _best_key(it: dict[str, Any]) -> tuple[float, float]:
            q = float(it["_q"])
            clipped = bool(it.get("clipped"))
            area = float(it["size_lwh"][0]) * float(it["size_lwh"][1])
            if has_wall_item and it["fit_mode"] == "wall_plane" and max_l >= 1.5:
                return (float(it["size_lwh"][0]) * (0.65 + 0.35 * q), q)
            if it["fit_mode"] == "solid_obb" and clipped and len(items) >= 3 and med_area > 0.0 and area < 0.25 * med_area:
                return (q * 0.25, area)
            if it["fit_mode"] == "wall_plane" and clipped and len(items) >= 2 and max_l > 0.0 and float(it["size_lwh"][0]) < 0.45 * max_l:
                return (q * 0.25, float(it["size_lwh"][0]))
            return (q, area)

        best = max(items, key=_best_key)
        cl["best"] = best
        # 按族频次（平局取 best）同步刷新 family，并同步 category/fit_mode，消除合并顺序敏感
        fam_counts: dict[str, int] = {}
        for it in items:
            fk = str(it["_family"])
            fam_counts[fk] = fam_counts.get(fk, 0) + 1
        cl["family"] = max(fam_counts.keys(), key=lambda fk: (fam_counts[fk], fk == str(best["_family"])))
        cl["category"] = str(best["category"])
        cl["fit_mode"] = str(best["fit_mode"])
        cl["kf_set"] = {int(it["kf_id"]) for it in items}
        cl["obs_set"] = {it["_oid"] for it in items if it.get("_oid")}
        cl["blocks_nav"] = any(it["_blk"] for it in items)
        cl["hazard_level"] = "hard" if cl["blocks_nav"] else ("soft" if any(it["_haz"] == "soft" for it in items) else "none")

        dkf_span = max(cl["kf_set"]) - min(cl["kf_set"])
        best_area = max(0.02, float(best["size_lwh"][0]) * float(best["size_lwh"][1]))

        if cl["fit_mode"] == "floor_patch" and len(items) >= 2 and all(it.get("_pts_map") is not None and len(it["_pts_map"]) > 0 for it in items):
            all_pts = np.vstack([it["_pts_map"] for it in items])
            rect4 = _fit_2d_obb(
                all_pts[:, :2],
                min_side=0.18,
                manhattan_yaw_rad=map_manh_rad,
                manhattan_conf=map_manh_conf,
                manhattan_area_ratio_max=1.80,
            )
            sum_area = sum(max(0.04, float(it["size_lwh"][0]) * float(it["size_lwh"][1])) for it in items)
            if _rect_area(rect4) <= sum_area * 2.2:
                z0 = float(np.percentile(all_pts[:, 2], 10))
                z1 = min(z0 + 0.16, max(z0 + 0.08, float(np.percentile(all_pts[:, 2], 85))))
                c8, fp4, ctr, lwh, _ = _box_corners_from_rect(rect4, z0, z1)
                cl["c8"], cl["fp"], cl["ctr"], cl["lwh"], cl["z_rng"] = c8, fp4, list(ctr), list(lwh), (z0, z1)
                cl["poly"] = _build_poly_cache(fp4)
                return

        if cl["fit_mode"] == "solid_obb" and len(items) >= 2 and dkf_span <= 35 and all(it.get("_pts_map") is not None and len(it["_pts_map"]) > 0 for it in items):
            # 仅在极短帧距（低漂移）且并集面积不膨胀超过 1.40× 时做多视角点云补全（补全贴边截断的长桌）
            all_pts = np.vstack([it["_pts_map"] for it in items])
            rect4 = _fit_2d_obb(
                all_pts[:, :2],
                min_side=0.12,
                manhattan_yaw_rad=map_manh_rad,
                manhattan_conf=map_manh_conf,
                manhattan_area_ratio_max=1.65,
            )
            if _rect_area(rect4) <= best_area * 1.40:
                z0 = float(np.percentile(all_pts[:, 2], 3))
                z1 = max(z0 + 0.08, float(np.percentile(all_pts[:, 2], 97)))
                c8, fp4, ctr, lwh, _ = _box_corners_from_rect(rect4, z0, z1)
                cl["c8"], cl["fp"], cl["ctr"], cl["lwh"], cl["z_rng"] = c8, fp4, list(ctr), list(lwh), (z0, z1)
                cl["poly"] = _build_poly_cache(fp4)
                cl["ldir"] = None
                return

        # 默认策略（跨圈或非膨胀）：保留最优单视角紧凑尺寸，仅将中心温和移向加权均值（限幅 <= 0.45m，杜绝拉胖成拖影）
        ws_q = np.array([it["_q"] for it in items], dtype=np.float64)
        ws_q = ws_q / max(1e-9, float(ws_q.sum()))
        mean_x = float(sum(w * it["center_map_world"][0] for w, it in zip(ws_q, items)))
        mean_y = float(sum(w * it["center_map_world"][1] for w, it in zip(ws_q, items)))
        dx = mean_x - float(best["center_map_world"][0])
        dy = mean_y - float(best["center_map_world"][1])
        shift = math.hypot(dx, dy)
        if shift > 0.45:
            dx *= 0.45 / shift
            dy *= 0.45 / shift
        c8, fp4, ctr = _translate_corners(best["corners_8_map_world"], dx, dy)
        cl["c8"], cl["fp"], cl["ctr"], cl["lwh"], cl["z_rng"] = c8, fp4, ctr, list(best["size_lwh"]), best["_z_rng"]
        cl["poly"] = _build_poly_cache(fp4)
        cl["ldir"] = _fp_long_dir(fp4) if cl["fit_mode"] == "wall_plane" else None

    # 惰性删除最小堆凝聚聚类：仅重算与新合并簇相邻的 O(N) 对（从 O(N^3) 降至 O(N^2 log N)，并与原循环完全等价）
    import heapq

    active: dict[int, dict[str, Any]] = {cl["uid"]: cl for cl in clusters}
    heap: list[tuple[float, int, int, int, int]] = []
    n_init = len(clusters)
    for i in range(n_init):
        ci = clusters[i]
        ui = ci["uid"]
        for j in range(i + 1, n_init):
            cj = clusters[j]
            sc = _pair_score(ci, cj)
            if sc < 1e6:
                heapq.heappush(heap, (sc, ui, cj["uid"], 0, 0))

    while heap:
        sc, ui, uj, vi, vj = heapq.heappop(heap)
        ci = active.get(ui)
        cj = active.get(uj)
        if ci is None or cj is None or ci["ver"] != vi or cj["ver"] != vj:
            continue
        ci["items"].extend(cj["items"])
        del active[uj]
        _rebuild_cluster(ci)
        nvi = ci["ver"] + 1
        ci["ver"] = nvi
        for uk, ck in active.items():
            if uk == ui:
                continue
            nsc = _pair_score(ci, ck)
            if nsc < 1e6:
                if ui < uk:
                    heapq.heappush(heap, (nsc, ui, uk, nvi, ck["ver"]))
                else:
                    heapq.heappush(heap, (nsc, uk, ui, ck["ver"], nvi))

    clusters = [active[u] for u in sorted(active.keys())]

    merged: list[dict[str, Any]] = []
    for cl in clusters:
        items = cl["items"]
        best = cl["best"]
        # 展示名取出现频次最高（平局取 best_obs 标签）
        lbl_counts: dict[str, int] = {}
        for it in items:
            lbl_counts[it["label"]] = lbl_counts.get(it["label"], 0) + 1
        disp_label = max(lbl_counts.keys(), key=lambda s: (lbl_counts[s], s == best["label"]))
        hard_kf_ids = sorted({int(it["kf_id"]) for it in items if it["_blk"]})
        hard_obs_count = sum(1 for it in items if it["_blk"])
        merged.append(
            {
                "entity_id": len(merged) + 1,
                "label": disp_label,
                "canonical_family": cl["family"],
                "category": best["category"],
                "hazard_level": cl["hazard_level"],
                "blocks_nav": cl["blocks_nav"],
                "hard_hazard_kf_ids": hard_kf_ids,
                "hard_hazard_obs_count": hard_obs_count,
                "navigable": (not cl["blocks_nav"]),
                "fit_mode": cl["fit_mode"],
                "best_kf_id": int(best["kf_id"]),
                "best_obs_id": best.get("obs_id"),
                "obs_ids": [it["obs_id"] for it in items if it.get("obs_id") is not None],
                "kf_ids": sorted(cl["kf_set"]),
                "center_map_world": cl["ctr"],
                "size_lwh": cl["lwh"],
                "footprint_map_world": cl["fp"],
                "corners_8_map_world": cl["c8"],
            }
        )
    merged.sort(key=lambda m: (-len(m["kf_ids"]), m["best_kf_id"], m["label"]))
    for idx, m in enumerate(merged, 1):
        m["entity_id"] = idx
    return merged


def extract_frame_obbs(
    landmarks: list[dict[str, Any]],
    pts_cam_track: np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    world_scale: float = 0.755,
    pitch_up_deg: float = 0.0,
    roll_ccw_deg: float = 0.0,
    default_eye_height_m: float = 1.26,
    max_range_world_m: float = 3.775,
    fused_lvl_world: np.ndarray | None = None,
    neighbor_floor_z: float | None = None,
    global_manhattan_yaw_rad: float | None = None,
    global_manhattan_conf: float = 0.0,
) -> tuple[list[tuple[dict[str, Any], OBB3D, np.ndarray]], list[dict[str, Any]], dict[str, Any]]:
    """对单帧所有 VLM 检测执行「撕裂拦截 → 曼哈顿主轴 → 前景优先深度认领 → 3D OBB 提取」。"""
    pts_cam_w = np.asarray(pts_cam_track, dtype=np.float32) * float(world_scale)
    pts_lvl_w = depitch_points(pts_cam_w, pitch_up_deg, roll_ccw_deg)
    torn, z_wide, tear_reason = detect_stereo_tear(
        pts_lvl_w, default_eye_height_m, neighbor_floor_z=neighbor_floor_z
    )
    floor_z = z_wide if z_wide > -2.55 else estimate_floor_z_world(pts_lvl_w, default_eye_height_m)

    if torn:
        rej = [{"label": str(lm["label"]), "reason": tear_reason} for lm in landmarks]
        return [], rej, {
            "stereo_torn": True,
            "tear_reason": tear_reason,
            "floor_z": round(floor_z, 3),
            "manhattan_deg": None,
            "manhattan_conf": 0.0,
        }

    # 优先用本帧估计局部曼哈顿主轴（零漂移）；若本帧墙面不足或与全图共识偏离 >12°（离群角如 kf=0228），改用全局主轴
    manh_yaw, manh_conf = estimate_local_manhattan_yaw(pts_lvl_w, floor_z)
    if (manh_yaw is None or manh_conf < 0.48) and fused_lvl_world is not None and len(fused_lvl_world) >= 300:
        f_yaw, f_conf = estimate_local_manhattan_yaw(fused_lvl_world, floor_z)
        if f_yaw is not None and f_conf > manh_conf:
            manh_yaw, manh_conf = f_yaw, f_conf
    if global_manhattan_yaw_rad is not None and global_manhattan_conf >= 0.58:
        if manh_yaw is None or manh_conf < 0.52 or _angle_diff_mod90_deg(
            math.degrees(manh_yaw), math.degrees(global_manhattan_yaw_rad)
        ) > 12.0:
            manh_yaw = global_manhattan_yaw_rad
            manh_conf = global_manhattan_conf

    # 预估每个检测的粗略前景距离，确定「近景实心 → 远景实心 → 墙面 → 地面」处理顺序
    valid_r = (pts_cam_w[:, 0] >= 0.38) & (np.hypot(pts_cam_w[:, 0], pts_cam_w[:, 1]) <= max_range_world_m)
    pv_cam = pts_cam_w[valid_r]
    pv_lvl = pts_lvl_w[valid_r]
    inv_x = 1.0 / np.maximum(pv_cam[:, 0], 1e-4)
    u_all = intrinsics.fx * (-pv_cam[:, 1] * inv_x) + intrinsics.cx
    v_all = intrinsics.fy * (-pv_cam[:, 2] * inv_x) + intrinsics.cy

    mode_priority = {"solid_obb": 0, "wall_plane": 1, "floor_patch": 2, "skip_floor": 3}
    order_items: list[tuple[int, float, float, int, dict[str, Any]]] = []
    for idx, lm in enumerate(landmarks):
        lbl = str(lm["label"])
        cat = str(lm.get("category") or "prop")
        nav = bool(lm.get("navigable", True))
        m = classify_obb_mode(lbl, cat, navigable=nav)
        x1, y1, x2, y2 = (float(v) for v in lm["bbox_2d"])
        px1, py1 = intrinsics.norm_to_pixel(x1, y1)
        px2, py2 = intrinsics.norm_to_pixel(x2, y2)
        area = max(1.0, (x2 - x1) * (y2 - y1))
        in_b = (u_all >= px1) & (u_all <= px2) & (v_all >= py1) & (v_all <= py2) & ((pv_lvl[:, 2] - floor_z) >= 0.14)
        rough_d = float(np.percentile(pv_cam[in_b, 0], 25.0)) if int(np.count_nonzero(in_b)) >= 15 else 99.0
        order_items.append((mode_priority[m], round(rough_d, 2), area, idx, lm))
    order_items.sort(key=lambda t: (t[0], t[1], t[2], t[3]))

    claimed_depth = np.zeros((intrinsics.height, intrinsics.width), dtype=np.float32)
    claimed_owner = np.full((intrinsics.height, intrinsics.width), -1, dtype=np.int16)
    claimed_parents: list[tuple[int, tuple[float, float, float, float], str, float, float]] = []
    stamp_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    accepted: list[tuple[dict[str, Any], OBB3D, np.ndarray]] = []
    rejected: list[dict[str, Any]] = []

    for _, _, _, _, lm in order_items:
        box = tuple(float(v) for v in lm["bbox_2d"])
        lbl = str(lm["label"])
        cat = str(lm.get("category") or "prop")
        cat_low = cat.lower().strip()
        nav = bool(lm.get("navigable", True))

        # 豁免落在已认领家具表面之上的子 prop 框（避免大桌子/货架把桌上/架上道具抹掉）
        eff_claimed: np.ndarray | None = claimed_depth
        if cat_low == "prop" and claimed_parents:
            bx1n, by1n, bx2n, by2n = box
            b_area = max(1.0, (bx2n - bx1n) * (by2n - by1n))
            exempt_ids: list[int] = []
            cand_z_stats: tuple[float, float] | None = None
            for oid, pbox, pcat, pz_lo, pz_hi in claimed_parents:
                if pcat == "prop":
                    continue
                px1n, py1n, px2n, py2n = pbox
                p_area = max(1.0, (px2n - px1n) * (py2n - py1n))
                if b_area >= 0.85 * p_area:
                    continue
                ix = max(0.0, min(bx2n, px2n) - max(bx1n, px1n))
                iy = max(0.0, min(by2n, py2n) - max(by1n, py1n))
                inter_frac = (ix * iy) / b_area
                if inter_frac < 0.25:
                    continue
                if cand_z_stats is None:
                    cpx1, cpy1 = intrinsics.norm_to_pixel(bx1n, by1n)
                    cpx2, cpy2 = intrinsics.norm_to_pixel(bx2n, by2n)
                    in_c = (u_all >= cpx1) & (u_all <= cpx2) & (v_all >= cpy1) & (v_all <= cpy2)
                    in_c_nf = in_c & ((pv_lvl[:, 2] - floor_z) >= 0.13)
                    sel_c = in_c_nf if int(np.count_nonzero(in_c_nf)) >= 8 else in_c
                    if int(np.count_nonzero(sel_c)) >= 8:
                        cz = pv_lvl[sel_c, 2]
                        cand_z_stats = (float(np.percentile(cz, 50.0)), float(np.percentile(cz, 85.0)))
                    else:
                        cand_z_stats = (-1e9, -1e9)
                pz_mid = 0.5 * (pz_lo + pz_hi)
                above_surface = cand_z_stats[1] >= pz_hi - 0.25 and cand_z_stats[0] >= pz_mid
                contained_in_furniture = (
                    pcat == "furniture"
                    and inter_frac >= 0.65
                    and b_area < 0.50 * p_area
                    and cand_z_stats[0] >= pz_lo - 0.05
                    and cand_z_stats[1] <= pz_hi + 0.15
                )
                if above_surface or contained_in_furniture:
                    exempt_ids.append(oid)
            if exempt_ids:
                if len(exempt_ids) == 1:
                    eff_claimed = np.where(claimed_owner == exempt_ids[0], np.float32(0.0), claimed_depth)
                else:
                    eff_claimed = np.where(np.isin(claimed_owner, exempt_ids), np.float32(0.0), claimed_depth)

        obb, cl_pts, reason = extract_obb_3d_for_frame(
            box,
            lbl,
            cat,
            pts_cam_track,
            intrinsics,
            navigable=nav,
            world_scale=world_scale,
            pitch_up_deg=pitch_up_deg,
            roll_ccw_deg=roll_ccw_deg,
            default_eye_height_m=default_eye_height_m,
            max_range_world_m=max_range_world_m,
            manhattan_yaw_rad=manh_yaw,
            manhattan_conf=manh_conf,
            claimed_depth_map=eff_claimed,
            fused_lvl_world=fused_lvl_world,
            floor_z_override=floor_z,
        )
        if obb is None or cl_pts is None:
            rejected.append({"label": lbl, "reason": reason})
            continue
        owner_id = len(accepted)
        accepted.append((lm, obb, cl_pts))

        # 近景实心物体成功后，仅用实际命中的 3D 内点（含 5% 框边同体素邻居）写入逐像素窄带深度，
        # 不再以 3D 凸包 ∪ 2D 框整块覆盖 d_far + 0.25m（避免抹杀桌上/桌下/腿间子物体）。
        if obb.fit_mode == "solid_obb" and len(cl_pts) > 0:
            c8_lvl = np.asarray(obb.corners_8, dtype=np.float32)
            c8_cam = depitch_points(c8_lvl, pitch_up_deg, roll_ccw_deg, inverse=True)
            clipped_c8 = _clip_box_near_plane(c8_cam, min_x=_NEAR_PLANE_X_M)
            if len(clipped_c8) >= 3:
                stamp_lvl = np.asarray(cl_pts, dtype=np.float32).reshape(-1, 3)
                # 补齐 core_m 5% 外沿内与内点相邻 1 个 0.10m 3D 体素（无体素边界漏缝）的实测点，
                # 防止遮挡物边缘漏点被后景借位，同时不跨越腿间/桌下大空隙。
                bx1, by1 = intrinsics.norm_to_pixel(box[0], box[1])
                bx2, by2 = intrinsics.norm_to_pixel(box[2], box[3])
                in_b_all = (u_all >= bx1) & (u_all <= bx2) & (v_all >= by1) & (v_all <= by2)
                if int(np.count_nonzero(in_b_all)) > len(stamp_lvl):
                    vox_s = 0.10
                    q_cl = np.floor(stamp_lvl / vox_s).astype(np.int32)
                    q_lo = q_cl.min(axis=0) - 1
                    q_hi = q_cl.max(axis=0) + 1
                    dims = (q_hi - q_lo + 1).tolist()
                    if 0 < dims[0] <= 120 and 0 < dims[1] <= 120 and 0 < dims[2] <= 120:
                        occ = np.zeros(dims, dtype=bool)
                        occ[q_cl[:, 0] - q_lo[0], q_cl[:, 1] - q_lo[1], q_cl[:, 2] - q_lo[2]] = True
                        occ_x = occ.copy()
                        occ_x[1:, :, :] |= occ[:-1, :, :]
                        occ_x[:-1, :, :] |= occ[1:, :, :]
                        occ_y = occ_x.copy()
                        occ_y[:, 1:, :] |= occ_x[:, :-1, :]
                        occ_y[:, :-1, :] |= occ_x[:, 1:, :]
                        occ = occ_y.copy()
                        occ[:, :, 1:] |= occ_y[:, :, :-1]
                        occ[:, :, :-1] |= occ_y[:, :, 1:]
                        cand_b_lvl = pv_lvl[in_b_all]
                        q_b = np.floor(cand_b_lvl / vox_s).astype(np.int32) - q_lo
                        in_g = (
                            (q_b[:, 0] >= 0) & (q_b[:, 0] < dims[0])
                            & (q_b[:, 1] >= 0) & (q_b[:, 1] < dims[1])
                            & (q_b[:, 2] >= 0) & (q_b[:, 2] < dims[2])
                        )
                        if np.any(in_g):
                            qg = q_b[in_g]
                            hit = occ[qg[:, 0], qg[:, 1], qg[:, 2]]
                            if np.any(hit):
                                stamp_lvl = np.vstack([stamp_lvl, cand_b_lvl[in_g][hit]])

                stamp_cam = depitch_points(stamp_lvl, pitch_up_deg, roll_ccw_deg, inverse=True)
                ok_pt = np.isfinite(stamp_cam).all(axis=1) & (stamp_cam[:, 0] > _NEAR_PLANE_X_M)
                if np.any(ok_pt):
                    sc = stamp_cam[ok_pt]
                    inv_sx = 1.0 / sc[:, 0]
                    su = intrinsics.fx * (-sc[:, 1] * inv_sx) + intrinsics.cx
                    sv = intrinsics.fy * (-sc[:, 2] * inv_sx) + intrinsics.cy
                    ui = np.round(su).astype(np.int32)
                    vi = np.round(sv).astype(np.int32)
                    in_img = (ui >= 0) & (ui < intrinsics.width) & (vi >= 0) & (vi < intrinsics.height)
                    if np.any(in_img):
                        obj_depth = np.zeros((intrinsics.height, intrinsics.width), dtype=np.float32)
                        np.maximum.at(obj_depth, (vi[in_img], ui[in_img]), (sc[in_img, 0] + 0.08).astype(np.float32))
                        obj_depth = cv2.dilate(obj_depth, stamp_kernel)
                        upd = obj_depth > claimed_depth
                        claimed_depth = np.where(upd, obj_depth, claimed_depth)
                        claimed_owner = np.where(upd, np.int16(owner_id), claimed_owner)
                        pz_lo = float(min(p[2] for p in obb.corners_8))
                        pz_hi = float(max(p[2] for p in obb.corners_8))
                        claimed_parents.append((owner_id, box, cat_low, pz_lo, pz_hi))

    # 同帧 3D 体积 NMS：剔除同一物体在单帧内被 VLM 重叠双标的冗余框（如重叠画布/两半边同一货架）
    nms_kept: list[tuple[dict[str, Any], OBB3D, np.ndarray]] = []
    # 按覆盖率 × 点数降序保留更完整的一个
    ranked = sorted(accepted, key=lambda t: (t[1].coverage_ratio * math.log1p(t[1].point_count)), reverse=True)
    for lm, obb, cl_pts in ranked:
        fam = canonical_label_family(str(lm["label"]))
        z_a = (min(p[2] for p in obb.corners_8), max(p[2] for p in obb.corners_8))
        suppressed = False
        for klm, kobb, _ in nms_kept:
            kfam = canonical_label_family(str(klm["label"]))
            if fam != kfam:
                continue
            z_b = (min(p[2] for p in kobb.corners_8), max(p[2] for p in kobb.corners_8))
            _, _, _, _, iou_3d, ios_3d = _obb_pair_3d_metrics(obb.footprint_4, z_a, kobb.footprint_4, z_b)
            if iou_3d >= 0.25 or (ios_3d >= 0.55 and (max(obb.size_lwh[0], kobb.size_lwh[0]) / max(0.1, min(obb.size_lwh[0], kobb.size_lwh[0]))) <= 2.2):
                rejected.append({"label": str(lm["label"]), "reason": f"same_frame_nms_dup(ios={ios_3d:.2f})"})
                suppressed = True
                break
        if not suppressed:
            nms_kept.append((lm, obb, cl_pts))
    accepted = nms_kept

    meta = {
        "stereo_torn": False,
        "tear_reason": "ok",
        "floor_z": round(floor_z, 3),
        "manhattan_deg": round(math.degrees(manh_yaw), 1) if manh_yaw is not None else None,
        "manhattan_conf": round(manh_conf, 2),
    }
    return accepted, rejected, meta




def _lvl_to_map_points(
    pts_lvl_world: np.ndarray,
    T_map: np.ndarray,
    world_scale: float,
    pitch_up_deg: float,
    roll_ccw_deg: float = 0.0,
) -> np.ndarray:
    """水平车体系（世界米）→ 相机局部系（追踪米）→ 地图系（世界米）。"""
    pts_cam_tr = (
        depitch_points(
            np.asarray(pts_lvl_world, dtype=np.float32),
            pitch_up_deg,
            roll_ccw_deg,
            inverse=True,
        )
        / float(world_scale)
    )
    R = T_map[:3, :3]
    t = T_map[:3, 3]
    pts_map_tr = (pts_cam_tr.astype(np.float64) @ R.T) + t[None, :]
    return pts_map_tr * float(world_scale)


def _voxel_downsample(pts: np.ndarray, voxel_m: float = 0.04) -> np.ndarray:
    if len(pts) < 100:
        return pts
    q = np.floor(pts / voxel_m).astype(np.int32)
    _, idx = np.unique(q, axis=0, return_index=True)
    return pts[idx]


