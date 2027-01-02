# -*- coding: utf-8 -*-
"""三态栅格 → 可行走中心区 → A* + 拉直 → 路径合约。

输入是 ``.tmp/cloud_to_grid.py`` 输出的 PGM（178 free / 0 obstacle / 89 unknown）
和同名 ``*_map.json``（原点、分辨率、行序）。原型 ``.tmp/navmesh_proto.py`` 靠轨迹
对齐搜索找原点，这里直接读 json，不再猜。

坐标：**导航系** = RTAB-Map 地图系的 xy 平面（z 朝上），单位世界米
（追踪米 × world_scale）。朝向 = 从 +x 逆时针的弧度。

红线（与原型一致）：
* unknown 永远不当 free；可走 = 观测 free ∪ 走过的走廊，且不压观测障碍；
* 中心点离"非可走"（障碍 + 未知 + 图外）至少 avatar 半径；
* 起点/终点不在中心区、跨区域都拒绝，并给出原因，执行器只吃合约不读栅格。
"""
from __future__ import annotations

import heapq
import json
import math
import zlib
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from . import nav_native

FREE, OCC, UNK = 178, 0, 89


class TerrainClass(IntEnum):
    """地图上单格的地面类别。

    为什么是**代价**而不是**类别**：机器人与地形的交互是连续的，"能不能过"
    是个连续量。Shaban et al.（CoRL 2022）与 RELLIS-OCC（2024）都落在四档代价上，
    而不是二值 free/not-free。二值化在这里的具体代价是：**正确地图与错误地图
    会给出同一个答案**（都"过不去"），于是下游任何以"能否通行"为判据的信号
    都没有梯度。⇒ 必须保留中间档。
    """

    UNKNOWN = 0     # 没有地面证据。**不是 free**（见 nav_grid 红线）
    FLAT = 1        # 地板
    STAIRS = 2      # 楼梯：可上可下，代价略高于平地
    WATER = 3       # 水：**可涉但昂贵**，不是障碍
    PIT = 4         # 坑 / 断崖：不可通行
    OBSTACLE = 5    # 实心障碍：不可通行


# 每类的**基准**代价（无量纲，乘算，不是米）。取值理由：
#   FLAT     = 1.0   基准
#   STAIRS   = 1.25  上下一级台阶有实打实的时间与打滑风险，但远没到"危险"
#   WATER    = 4.0   **关键**：刻意给成有限值而不是 inf。见下方 TERRAIN_HARD_BLOCK 注释。
#   PIT/OBC  = inf   真的过不去
# 上下都可以调，但**改这里等于改规划行为**，必须跑 research/tools/mapping_gate 看漂移。
TERRAIN_COST: dict[int, float] = {
    TerrainClass.FLAT: 1.0,
    TerrainClass.STAIRS: 1.25,
    TerrainClass.WATER: 4.0,
    TerrainClass.PIT: math.inf,
    TerrainClass.OBSTACLE: math.inf,
}

#: 置信度低时，代价往"保守"方向插值的目标值。
#: 为什么要这一项：网络/规则给出的类别必然有错，而"自信地判错"比"不确定"贵得多。
#: 让 cost' = lerp(cost, 保守值, 1-conf)，等价于给判错自动加价。
TERRAIN_CONSERVATIVE_COST = 8.0

#: 代价上限。inf 在 Dijkstra 里能收敛，但序列化/哈希/比较都不友好，
#: 而且"地图炸了"会变成 inf-inf=nan。封顶让异常可见又可诊断。
TERRAIN_COST_MAX = 1.0e3

#: 地形通道缺失时的策略。
#:   "lethal"  = 无地形证据一律按不可通行（本项目默认，保守）
#:   "inherit" = 忽略地形层，退回纯几何代价（**只用于 A/B**，见 Docs 诚实性约束）
TERRAIN_MISSING = ("lethal", "inherit")


@dataclass
class GridMeta:
    resolution_m: float          # 追踪米 / 格
    origin_xy_m: tuple[float, float]
    world_scale: float = 0.755

    @property
    def cell_world_m(self) -> float:
        return self.resolution_m * self.world_scale


@dataclass
class PathContract:
    accepted: bool
    reason: str
    waypoints_xy_m: list[list[float]] = field(default_factory=list)
    length_m: float = 0.0
    corridor_half_width_m: float = 0.0
    start_snapped_m: float = 0.0
    frame: str = "nav_map_xy_world_m"

    def to_dict(self) -> dict[str, Any]:
        return {"accepted": self.accepted, "reason": self.reason, "frame": self.frame,
                "waypoints_xy_m": self.waypoints_xy_m, "length_m": round(self.length_m, 3),
                "corridor_half_width_m": round(self.corridor_half_width_m, 3),
                "start_snapped_m": round(self.start_snapped_m, 3)}


_SQRT2 = math.sqrt(2.0)
_DIRS8_SORTED: tuple[tuple[int, int, float], ...] = (
    (-1, -1, _SQRT2), (-1, 0, 1.0), (-1, 1, _SQRT2),
    (0, -1, 1.0), (0, 1, 1.0),
    (1, -1, _SQRT2), (1, 0, 1.0), (1, 1, _SQRT2),
)
_DIRS8_WEIGHTS = np.array([d[2] for d in _DIRS8_SORTED], dtype=np.float64)


def build_grid_csr_topology(
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """为二维布尔掩码直接构建行内升序的 8 邻域 CSR 拓扑（免去 COO→CSR 排序）。

    返回 ``(rr, cc, idx_pad, indptr, indices, w_base)``，其中 ``idx_pad`` 外扩 1 圈 ``-1`` 哨兵
    （原格 ``(r, c)`` 对应 ``idx_pad[r + 1, c + 1]``）。因 ``np.nonzero`` 按行主序编号且
    ``_DIRS8_SORTED`` 按行主序排列，每行 ``indices`` 天然严格递增，可直接置
    ``has_sorted_indices = has_canonical_format = True``。
    """
    h, w = mask.shape
    rr, cc = np.nonzero(mask)
    n = int(rr.size)
    pw = w + 2
    idx_pad = np.full((h + 2, pw), -1, np.int32)
    if n == 0:
        return (
            rr, cc, idx_pad,
            np.zeros(1, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float64),
        )
    idx_pad[rr + 1, cc + 1] = np.arange(n, dtype=np.int32)
    if n == 1:
        return (
            rr, cc, idx_pad,
            np.zeros(2, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float64),
        )
    u_flat = (rr + 1).astype(np.intp) * pw + (cc + 1).astype(np.intp)
    offsets = np.array([dr * pw + dc for dr, dc, _w in _DIRS8_SORTED], dtype=np.intp)
    nbs = idx_pad.ravel()[u_flat[:, None] + offsets[None, :]]
    ok = nbs >= 0
    indptr = np.empty(n + 1, np.int32)
    indptr[0] = 0
    np.cumsum(ok.sum(axis=1, dtype=np.int32), out=indptr[1:])
    indices = nbs[ok]
    w_base = np.broadcast_to(_DIRS8_WEIGHTS, (n, 8))[ok]
    return rr, cc, idx_pad, indptr, indices, w_base


def pack_walked_xy(walked: Iterable[np.ndarray], *,
                   cell_limit: tuple[float, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """合并轨迹点以批量投影，保留各段的切分位置。异常点所在的整段不可参与画线。

    射线清障额外传入（每米格数，格坐标上限），在转整数前排除极端坐标。
    """
    parts = []
    for poly in walked:
        q = np.asarray(poly, float)
        if q.ndim == 2 and len(q) >= 2 and q.shape[1] >= 2:
            parts.append(q[:, :2])
    if not parts:
        return np.empty((0, 2)), np.empty(0, np.intp)
    xy = np.concatenate(parts)
    ends = np.cumsum([len(q) for q in parts])
    valid = np.isfinite(xy).all(axis=1)
    if cell_limit is not None:
        scale, limit = cell_limit
        with np.errstate(over="ignore"):
            valid &= np.max(np.abs(xy), axis=1) * abs(scale) <= limit
    if not valid.all():
        keep = np.logical_and.reduceat(valid, np.r_[0, ends[:-1]])
        lengths = np.diff(ends, prepend=0)
        xy = xy[np.repeat(keep, lengths)]
        ends = np.cumsum(lengths[keep])
    return xy, ends[:-1]


class NavGrid:
    def __init__(self, grid: np.ndarray, meta: GridMeta) -> None:
        g = np.asarray(grid, np.uint8)
        bad = ~np.isin(g, (FREE, OCC, UNK))
        if bad.any():
            # 非三态值（插值/压缩伪影）一律按 unknown，不猜成 free。
            g = g.copy()
            g[bad] = UNK
        self.grid = g
        self.meta = meta
        self.center = np.zeros_like(g, bool)
        self.labels = np.zeros(g.shape, np.int32)
        self.clearance = np.zeros(g.shape, np.float32)   # 世界米，到非可走
        self.radius_m = 0.0
        self.cliff_mask: np.ndarray | None = None        # bool，悬崖/跌落危险格
        self.cliff_clearance: np.ndarray | None = None   # 世界米，到最近悬崖格
        # ---- 地形层（S0）----
        # 三个通道默认**全为 None**。None 的含义是"这张图没有地形信息"，
        # 与"有地形信息但判成 UNKNOWN"是**两件不同的事**，必须能区分：
        # 前者让 _cost() 逐位退回改动前的行为（可用 research/tools/mapping_gate 证明），
        # 后者按 TERRAIN_MISSING 策略处理，默认禁行。
        self.terrain_class: np.ndarray | None = None   # uint8，TerrainClass 取值
        self.terrain_conf: np.ndarray | None = None     # float32 0..1，证据强度
        self.terrain_missing: str = "lethal"
        # 缓存 (refs, sig, array)：任一源数组替换/原地改动、策略/代价表变化或
        # build()/attach_terrain() 调用时失效。无地形层时不写入缓存，保持与改动前逐位一致。
        self._cost_cache: tuple[tuple[Any, ...], tuple[Any, ...], np.ndarray] | None = None
        self._passable_cache: tuple[tuple[Any, ...], tuple[Any, ...], np.ndarray] | None = None
        self._graph_cache: tuple[tuple[int, int], int, Any, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._topo_cache: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._comp_graph_cache: tuple[int, tuple[int, int], int, Any, np.ndarray, np.ndarray, np.ndarray] | None = None
        # 每张图仅保留最近一次总览几何查询，不跨地图发布复用。
        self._overview_frontiers: tuple[tuple[int, int], tuple[Any, ...]] | None = None
        self._overview_zones: tuple[tuple[Any, ...], tuple[Any, ...]] | None = None

    def _invalidate_cache(self) -> None:
        self._overview_frontiers = None
        self._overview_zones = None
        self._cost_cache = None
        self._passable_cache = None
        self._graph_cache = None
        self._topo_cache = None
        self._comp_graph_cache = None

    @property
    def has_terrain(self) -> bool:
        return self.terrain_class is not None

    def attach_terrain(self, klass: np.ndarray, conf: np.ndarray | None = None, *,
                       missing: str = "lethal") -> None:
        """挂上地面类别图。形状必须与三态图逐位相同，否则**抛错不做广播**——
        广播会静默把一张错位/错分辨率的类别图当成合法证据用，那种错查不出来。

        ``conf`` 缺省视为全 1（完全信任）。给低置信度是让代价自动向保守方向插值，
        这样"自信地判错"比"不确定"贵——见 TERRAIN_CONSERVATIVE_COST。
        """
        if missing not in TERRAIN_MISSING:
            raise ValueError(f"missing 只能是 {TERRAIN_MISSING}，收到 {missing!r}")
        k = np.asarray(klass)
        if k.shape != self.grid.shape:
            raise ValueError(f"terrain_class 形状 {k.shape} != 栅格 {self.grid.shape}")
        valid = {int(c) for c in TerrainClass}
        bad = sorted({int(v) for v in np.unique(k)} - valid)
        if bad:
            # 越界类别一律当 UNKNOWN，不 clamp 成最近的合法值：clamp 会把
            # "上游算错了"伪装成"上游判成某个合法类别"，那正是约束 1 禁止的。
            raise ValueError(f"terrain_class 含非法取值 {bad}（合法 {sorted(valid)}）")
        # ⚠️ 全部校验做完再赋值。曾经把 conf 的校验放在赋值之后，结果
        # attach(conf=NaN) 抛了错却把 terrain_class 留在了图上——调用方以为
        # "什么都没发生"，实际拿到一张半成品地形图，且 has_terrain 已经是 True。
        c: np.ndarray | None = None
        if conf is not None:
            c = np.asarray(conf, np.float32)
            if c.shape != self.grid.shape:
                raise ValueError(f"terrain_conf 形状 {c.shape} != 栅格 {self.grid.shape}")
            if not np.isfinite(c).all():
                raise ValueError("terrain_conf 含 NaN/Inf")
            c = np.clip(c, 0.0, 1.0)
        self.terrain_class = k.astype(np.uint8, copy=True)
        self.terrain_conf = None if c is None else c.astype(np.float32, copy=True)
        self.terrain_missing = missing
        self._invalidate_cache()

    def terrain_cost_map(self) -> np.ndarray | None:
        """把类别图 + 置信度烘成**纯地形代价**（不含几何项），供离线诊断与门使用。

        返回 None 表示这张图没有地形层。代价语义见 TERRAIN_COST。
        """
        if self.terrain_class is None:
            return None
        k = self.terrain_class
        out = np.full(k.shape, TERRAIN_COST_MAX, np.float32)
        finite = np.zeros(k.shape, bool)
        for cls, base in TERRAIN_COST.items():
            if math.isfinite(base):
                m = k == int(cls)
                out[m] = float(base)
                finite |= m
        if self.terrain_conf is not None:
            conf_raw = np.asarray(self.terrain_conf, np.float32)
            # 旁路直接写入 NaN/Inf 时按 0 置信（最保守）处理，避免扩散 NaN。
            conf = np.clip(np.where(np.isfinite(conf_raw), conf_raw, np.float32(0.0)), 0.0, 1.0)
            # 置信越低越往保守值插值；仅对有限基准代价生效且绝不向下插值。
            # PIT / OBSTACLE / UNKNOWN（非有限或未入 TERRAIN_COST）在任意 conf（含 0.0）下
            # 均保持 TERRAIN_COST_MAX，避免低置信度把不可通行格拉低成可穿行（或产生 0*inf=nan）。
            lerped = out + (TERRAIN_CONSERVATIVE_COST - out) * (np.float32(1.0) - conf)
            out = np.where(finite, np.maximum(out, lerped), TERRAIN_COST_MAX)
        return np.minimum(out, TERRAIN_COST_MAX).astype(np.float32)

    @classmethod
    def load(cls, pgm: str | Path) -> "NavGrid":
        pgm = Path(pgm)
        side = pgm.with_suffix(".json")
        if not side.exists():
            raise FileNotFoundError(f"{side} 不存在：栅格必须带原点，不接受对齐搜索")
        info = json.loads(side.read_text(encoding="utf-8"))
        g = cv2.imread(str(pgm), cv2.IMREAD_UNCHANGED)
        if g is None:
            raise FileNotFoundError(str(pgm))
        if g.shape != (int(info["rows"]), int(info["cols"])) or info.get("row0") != "max_y":
            raise ValueError(f"{pgm} 与 {side.name} 的尺寸或行序不一致")
        # 不回落默认值：world_scale 随 avatar 变，猜一个会把整张图按错的比例换成世界米。
        if "world_scale" not in info:
            raise ValueError(f"{side.name} 缺 world_scale")
        return cls(g, GridMeta(float(info["resolution_m"]),
                               (float(info["origin_xy_m"][0]), float(info["origin_xy_m"][1])),
                               float(info["world_scale"])))

    # ---- 坐标 ----
    def to_cell(self, xy_world: Sequence[float]) -> tuple[int, int]:
        m, s = self.meta, self.meta.world_scale
        c = int(math.floor((xy_world[0] / s - m.origin_xy_m[0]) / m.resolution_m))
        row_from_bottom = int(math.floor((xy_world[1] / s - m.origin_xy_m[1]) / m.resolution_m))
        return self.grid.shape[0] - 1 - row_from_bottom, c

    def to_world(self, rc: Sequence[int]) -> tuple[float, float]:
        m, s = self.meta, self.meta.world_scale
        x = m.origin_xy_m[0] + (rc[1] + 0.5) * m.resolution_m
        y = m.origin_xy_m[1] + (self.grid.shape[0] - 1 - rc[0] + 0.5) * m.resolution_m
        return x * s, y * s

    def inside(self, rc: Sequence[int]) -> bool:
        return 0 <= rc[0] < self.grid.shape[0] and 0 <= rc[1] < self.grid.shape[1]

    # ---- 建可走区 ----
    def _walked_polylines(self, walked: Iterable[np.ndarray]) -> list[np.ndarray]:
        """将世界米折线列表向量化为 OpenCV 像素坐标（与逐点 ``to_cell`` 逐位等价）。"""
        m, s, h = self.meta, self.meta.world_scale, self.grid.shape[0]
        ox, oy, res = m.origin_xy_m[0], m.origin_xy_m[1], m.resolution_m
        xy, cuts = pack_walked_xy(walked)
        if not len(xy):
            return []
        c = np.floor((xy[:, 0] / s - ox) / res).astype(np.int32)
        r = (h - 1) - np.floor((xy[:, 1] / s - oy) / res).astype(np.int32)
        return np.split(np.column_stack((c, r)).reshape(-1, 1, 2), cuts)

    def walked_mask(self, walked: Iterable[np.ndarray], half_m: float = 0.20) -> np.ndarray:
        """走过走廊的**格掩码**（``walked``：导航系世界米折线，与 ``build`` 同口径加粗）。

        身体走过 = 活的通行证据。先验障碍消费要它：gauge 有残余误差时，一张错位的
        先验障碍守在走廊上会把规划自己的起点困住，所以那一圈格上一律不落先验障碍。
        """
        m = np.zeros(self.grid.shape, np.uint8)
        thick = max(1, int(round(2 * half_m / self.meta.cell_world_m)))
        polys = self._walked_polylines(walked)
        if polys:
            cv2.polylines(m, polys, False, 1, thick)
        return m > 0

    def build(self, radius_m: float = 0.25, walked: Iterable[np.ndarray] = (),
              walked_half_m: float = 0.20, *,
              cliff_mask: np.ndarray | None = None,
              cliff_margin_m: float = 0.30) -> dict[str, Any]:
        """``walked``：导航系世界米的折线列表，**调用方已用 OSC 门控切掉位姿跳变**。
        ``cliff_mask``：已确认的悬崖/陡降/跌落危险格，额外施加 ``cliff_margin_m`` 护栏退让。"""
        g, cw = self.grid, self.meta.cell_world_m
        occ, free_obs = g == OCC, g == FREE
        polys = self._walked_polylines(walked)   # 一次向量化，掩码与中心线共用
        walked_mask = np.zeros(g.shape, np.uint8)
        line = np.zeros(g.shape, np.uint8)
        if polys:
            thick = max(1, int(round(2 * walked_half_m / cw)))
            cv2.polylines(walked_mask, polys, False, 1, thick)
            cv2.polylines(line, polys, False, 1, 1)
        passable = (free_obs | (walked_mask > 0)) & ~occ
        # pad 一圈 0：图外与未知、障碍一样算"非可走"。
        dt = cv2.distanceTransform(np.pad(passable, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] * cw
        d_occ = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * cw
        center = dt >= radius_m
        # 身体实际走过的中心线就是"装得下"的证据，但离观测障碍仍需 ≥ 半径。
        center |= (line > 0) & passable & (d_occ >= radius_m)
        if cliff_mask is not None and cliff_mask.shape == g.shape and bool(cliff_mask.any()):
            cm = np.asarray(cliff_mask, dtype=bool)
            d_cliff = cv2.distanceTransform((~cm).astype(np.uint8), cv2.DIST_L2, 5) * cw
            standoff = float(radius_m) + max(0.0, float(cliff_margin_m))
            center &= (d_cliff >= standoff)
            self.cliff_mask = cm.copy()
            self.cliff_clearance = d_cliff.astype(np.float32, copy=False)
        else:
            self.cliff_mask = None
            self.cliff_clearance = None
        n, labels = cv2.connectedComponents(center.astype(np.uint8), connectivity=8)
        self.center, self.labels, self.clearance, self.radius_m = center, labels, dt, float(radius_m)
        self._invalidate_cache()
        areas = np.bincount(labels.ravel(), minlength=n)[1:] * cw * cw
        total = float(center.sum()) * cw * cw
        return {"cell_world_m": round(cw, 4), "avatar_radius_m": radius_m,
                "observed_free_m2": round(float(free_obs.sum()) * cw * cw, 1),
                "obstacle_m2": round(float(occ.sum()) * cw * cw, 1),
                "walkable_center_m2": round(total, 1), "regions": int(n - 1),
                "largest_region_share": round(float(areas.max()) / total, 3) if total else 0.0}

    # ---- 查询 ----
    def classify(self, xy_world: Sequence[float]) -> str:
        """free_center / too_narrow / obstacle / unknown / outside。"""
        rc = self.to_cell(xy_world)
        if not self.inside(rc):
            return "outside"
        if self.center[rc]:
            return "free_center"
        v = self.grid[rc]
        return "obstacle" if v == OCC else ("unknown" if v == UNK else "too_narrow")

    def snap_to_center(self, xy_world: Sequence[float], max_m: float) -> tuple[tuple[int, int], float] | None:
        rc = self.to_cell(xy_world)
        if self.inside(rc) and self.center[rc]:
            return rc, 0.0
        k = int(math.ceil(max_m / self.meta.cell_world_m))
        r0, c0 = max(0, rc[0] - k), max(0, rc[1] - k)
        win = self.center[r0:rc[0] + k + 1, c0:rc[1] + k + 1]
        cand = np.argwhere(win)
        if not len(cand):
            return None
        d = np.hypot(cand[:, 0] + r0 - rc[0], cand[:, 1] + c0 - rc[1]) * self.meta.cell_world_m
        i = int(np.argmin(d))
        if d[i] > max_m:
            return None
        return (int(cand[i, 0] + r0), int(cand[i, 1] + c0)), float(d[i])

    def _unknown_near(self, xy_world: Sequence[float], r_world: float) -> bool:
        """目标周围一个身体半径内有 unknown：多半是边缘外还没看清，不能吸附进来。"""
        r0, c0 = self.to_cell(xy_world)
        k = int(math.ceil(r_world / self.meta.cell_world_m))
        h, w = self.grid.shape
        win = self.grid[max(0, r0 - k):min(h, r0 + k + 1), max(0, c0 - k):min(w, c0 + k + 1)]
        return win.size == 0 or bool((win == UNK).any())

    def plan(self, start_xy: Sequence[float], goal_xy: Sequence[float],
             start_snap_m: float = 0.5, goal_snap_m: float = 0.5) -> PathContract:
        """起点允许吸附到最近中心格（定位噪声）。终点只在"已观测但太窄/障碍"时吸附 ≤ goal_snap_m
        （点在墙边、窄处很常见）；终点在 unknown / 图外必须拒绝，不猜。"""
        if self.radius_m <= 0:
            raise RuntimeError("先调用 build()")
        goal_kind = self.classify(goal_xy)
        if goal_kind in ("too_narrow", "obstacle") and not self._unknown_near(goal_xy, self.radius_m):
            gs = self.snap_to_center(goal_xy, goal_snap_m)
            if gs is None:
                return PathContract(False, f"goal_{goal_kind}")
            goal_xy = self.to_world(gs[0])
        elif goal_kind != "free_center":
            return PathContract(False, f"goal_{goal_kind}")
        snapped = self.snap_to_center(start_xy, start_snap_m)
        if snapped is None:
            return PathContract(False, f"start_{self.classify(start_xy)}")
        s, snap_d = snapped
        t = self.to_cell(goal_xy)
        if self.labels[s] != self.labels[t]:
            return PathContract(False, "goal_disconnected", start_snapped_m=snap_d)
        path = self._astar(s, t)
        if path is None:
            return PathContract(False, "no_path", start_snapped_m=snap_d)
        pulled = self._string_pull(path)
        pts = [list(self.to_world(p)) for p in pulled]
        pts[-1] = [float(goal_xy[0]), float(goal_xy[1])]
        length = float(np.linalg.norm(np.diff(np.array(pts), axis=0), axis=1).sum()) if len(pts) > 1 else 0.0
        return PathContract(True, "ok", [[round(v, 3) for v in p] for p in pts], length,
                            float(min(self.clearance[p] for p in path)), snap_d)

    def segment_clear(self, a_xy: Sequence[float], b_xy: Sequence[float]) -> bool:
        return self._line_ok(self.to_cell(a_xy), self.to_cell(b_xy))

    # ---- 内部 ----
    @staticmethod
    def _array_crc(a: np.ndarray) -> int:
        c = np.ascontiguousarray(a)
        return zlib.crc32(memoryview(c).cast("B"))

    def _terrain_cache_key(self) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        tc = self.terrain_class
        assert tc is not None
        tconf = self.terrain_conf
        refs = (self.center, self.clearance, tc, tconf)
        sig = (
            self.terrain_missing,
            tuple(TERRAIN_COST.items()),
            TERRAIN_CONSERVATIVE_COST,
            TERRAIN_COST_MAX,
            self._array_crc(self.center),
            self._array_crc(self.clearance),
            self._array_crc(tc),
            None if tconf is None else self._array_crc(tconf),
        )
        return refs, sig

    @staticmethod
    def _cache_matches(
        entry: tuple[tuple[Any, ...], tuple[Any, ...], np.ndarray] | None,
        refs: tuple[Any, ...],
        sig: tuple[Any, ...],
    ) -> bool:
        if entry is None:
            return False
        e_refs, e_sig, _ = entry
        return (
            e_refs[0] is refs[0]
            and e_refs[1] is refs[1]
            and e_refs[2] is refs[2]
            and e_refs[3] is refs[3]
            and e_sig == sig
        )

    def _passable(self) -> np.ndarray:
        """可通行掩码 = 中心区 **且** 代价没被顶到 C_max。

        为什么必须和 ``_cost()`` 一起看，而不是只看 ``center``：
        ``_line_ok`` 原来只查 ``center``，于是 ``_string_pull`` 会把 A* 好不容易
        绕开坑的 105 格路径，拉成一条**横穿坑**的 2 点直线——地形代价对搜索有效、
        对拉直无效，分数一样但结果是错的。实测：加了地形层后 A* 路径穿过坑 0 格，
        ``plan()`` 出来的折点却正好横跨坑。

        无地形层时 ``_cost()`` 与改动前逐位相同（``C_max`` 判据不会命中），
        所以这条掩码对既有行为是惰性的，可用 research/tools/mapping_gate 证明。
        """
        if self.terrain_class is None:
            if self._passable_cache is not None or self._cost_cache is not None:
                self._invalidate_cache()
            return self.center
        refs, sig = self._terrain_cache_key()
        cached = self._passable_cache
        if self._cache_matches(cached, refs, sig):
            assert cached is not None
            return cached[2]
        cost_entry = self._cost_cache
        if self._cache_matches(cost_entry, refs, sig):
            assert cost_entry is not None
            cost = cost_entry[2]
        else:
            cost = self._cost()
        mask = self.center & (cost < TERRAIN_COST_MAX)
        mask.setflags(write=False)
        self._passable_cache = (refs, sig, mask)
        return mask

    def _cost(self) -> np.ndarray:
        # 贴墙加价（0.6 m 内线性到 ×3），让路径尽量走中间。
        if self.terrain_class is None:
            # 没有地形层 ⇒ **逐位退回**加地形之前的行为。这条分支是
            # research/tools/mapping_gate 证明"S0 没有动到既有规划"的依据，别在这里"顺手优化"。
            if self._cost_cache is not None or self._passable_cache is not None:
                self._invalidate_cache()
            return np.where(self.center, 1.0 + 2.0 * np.clip(0.6 - self.clearance, 0, None) / 0.6, np.inf)
        refs, sig = self._terrain_cache_key()
        cached = self._cost_cache
        if self._cache_matches(cached, refs, sig):
            assert cached is not None
            return cached[2]
        base = np.where(self.center, 1.0 + 2.0 * np.clip(0.6 - self.clearance, 0, None) / 0.6, np.inf)
        t = self.terrain_cost_map()
        if t is None:                       # 不可达，但显式写出来比隐含假设好
            return base
        t_cap = np.minimum(t, TERRAIN_COST_MAX)
        if self.terrain_missing == "inherit":
            # 只在有类别证据的格上用地形代价；UNKNOWN 格退回几何代价。
            # 有限继承代价封顶到 TERRAIN_COST_MAX，不覆写不可通行 inf，也不把 NaN 变成有限值。
            known = self.terrain_class != int(TerrainClass.UNKNOWN)
            with np.errstate(invalid="ignore"):
                prod = base * t_cap
            capped = np.where(np.isfinite(base), np.minimum(prod, TERRAIN_COST_MAX), base)
            out = np.where(self.center & known, capped, base)
        else:
            # 默认 "lethal"：UNKNOWN 与 PIT/OBSTACLE 一样，按"实际不可通行"处理。
            # ⚠️ 注意这里给的是**有限的 C_max，不是 inf**。这是刻意的：
            #   ① inf 参与任何算术（序列化、哈希、inf-inf）都会变成 nan，难诊断；
            #   ② 硬阻断会让"正确地图"和"错误地图"给出同一个结果（都过不去），
            #      下游以能否通行为判据的信号就没有梯度了——见 TerrainClass 的 docstring。
            #   代价：**地形层本身不硬阻断路径**，只把那条路变贵约 1000 倍。
            #   真正"不走"的保证要由规划侧的**路径代价预算**给出，那是 S1 的事，
            #   属于导航行为，本次不动。
            # 这里**不**用 base * t ——base 在非中心格是 inf，inf * 0 会出 nan。
            with np.errstate(invalid="ignore"):
                prod = base * t_cap
            out = np.where(self.center, np.minimum(prod, TERRAIN_COST_MAX), np.inf)
        out.setflags(write=False)
        self._cost_cache = (refs, sig, out)
        return out

    def _astar_heapq(self, s: tuple[int, int], t: tuple[int, int],
                     cost_2d: np.ndarray | None = None) -> list[tuple[int, int]] | None:
        """纯 Python 8 邻域 A*（小图或缺少 scipy 时使用）。"""
        h, w = self.grid.shape
        cost = (self._cost() if cost_2d is None else cost_2d).ravel()
        g = np.full(h * w, np.inf)
        prev = np.full(h * w, -1, np.int64)
        si, ti = s[0] * w + s[1], t[0] * w + t[1]
        g[si] = 0.0
        pq = [(0.0, si)]
        nb = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
              (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)))
        closed = np.zeros(h * w, bool)
        while pq:
            _, cur = heapq.heappop(pq)
            if closed[cur]:
                continue
            closed[cur] = True
            if cur == ti:
                out = [cur]
                while prev[out[-1]] >= 0:
                    out.append(int(prev[out[-1]]))
                return [(i // w, i % w) for i in reversed(out)]
            r, c = divmod(cur, w)
            for dr, dc, d in nb:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < h and 0 <= nc < w):
                    continue
                ni = nr * w + nc
                if closed[ni] or not math.isfinite(cost[ni]):
                    continue
                ng = g[cur] + d * cost[ni]
                if ng < g[ni]:
                    g[ni], prev[ni] = ng, cur
                    heapq.heappush(pq, (ng + math.hypot(nr - t[0], nc - t[1]), ni))
        return None

    def component_topology(
        self, label_id: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """构建并缓存指定连通分量的 8 邻域有序 CSR 拓扑，供 ``frontiers`` 与 ``plan`` 共享。"""
        lbl = int(label_id)
        cached = self._topo_cache
        if cached is not None and cached[0] == lbl:
            return cached[1:]
        topo = build_grid_csr_topology(self.center & (self.labels == lbl))
        self._topo_cache = (lbl, *topo)
        return topo

    def _astar_scipy(self, s: tuple[int, int], t: tuple[int, int],
                     cost_2d: np.ndarray, *, _center_cost: bool = False) -> list[tuple[int, int]] | None:
        """有向 CSR 最短路。Rust 与 SciPy 共用同一份加权图和路径回溯逻辑。"""
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra

        h, w = cost_2d.shape
        sr, sc = s
        tr, tc = t
        if not math.isfinite(float(cost_2d[tr, tc])):
            return None
        use_cache = math.isfinite(float(cost_2d[sr, sc]))
        graph = idx = rr = cc = None
        crc = 0
        # 无地形层且来自 _cost() 时，s/t 同属一个 center 连通分量：直接复用 component_topology
        # 的已排序 8 邻域 CSR 拓扑（与 frontiers() 共享，跳过重复建图与 COO→CSR 排序）。
        comp_lbl = 0
        if (_center_cost and use_cache and self.terrain_class is None
                and self.center[sr, sc] and self.center[tr, tc]):
            lbl_s = int(self.labels[sr, sc])
            if lbl_s > 0 and int(self.labels[tr, tc]) == lbl_s:
                comp_lbl = lbl_s
        if use_cache:
            crc = self._array_crc(cost_2d)
            if comp_lbl > 0:
                ccached = self._comp_graph_cache
                if ccached is not None and ccached[0] == comp_lbl and ccached[1] == (h, w) and ccached[2] == crc:
                    _, _, _, graph, idx, rr, cc = ccached
            else:
                cached = self._graph_cache
                if cached is not None and cached[0] == (h, w) and cached[1] == crc:
                    _, _, graph, idx, rr, cc = cached
        if graph is None and comp_lbl > 0:
            rr, cc, idx_pad, indptr, indices, w_base = self.component_topology(comp_lbl)
            n = int(rr.size)
            if n <= 1 or indices.size == 0:
                return None
            cvals = cost_2d[rr, cc].astype(np.float64, copy=False)
            if bool(np.all(np.isfinite(cvals) & (cvals > 0.0))):
                graph = csr_matrix((w_base * cvals[indices], indices, indptr), shape=(n, n), copy=False)
                graph.has_sorted_indices = True
                graph.has_canonical_format = True
                idx = idx_pad[1:-1, 1:-1]
                self._comp_graph_cache = (comp_lbl, (h, w), crc, graph, idx, rr, cc)
            else:
                comp_lbl = 0
        if graph is None:
            fin = np.isfinite(cost_2d)
            start_forced = not bool(fin[sr, sc])
            if start_forced:
                # 与 _astar_heapq 语义一致：即使 cost[s] 为 inf，仍允许从起点向外展开（不回流）。
                fin = fin.copy()
                fin[sr, sc] = True
            rr, cc = np.nonzero(fin)
            n = int(rr.size)
            if n <= 1:
                return None
            idx = np.full((h, w), -1, np.int32)
            idx[rr, cc] = np.arange(n, dtype=np.int32)
            cvals = cost_2d[rr, cc].astype(np.float64, copy=False)
            if start_forced:
                cvals = cvals.copy()
                cvals[int(idx[sr, sc])] = np.inf
            finite_c = cvals[np.isfinite(cvals)]
            if finite_c.size == 0 or bool(np.any(finite_c <= 0.0)):
                return self._astar_heapq(s, t, cost_2d)
            s2 = math.sqrt(2.0)
            rows: list[np.ndarray] = []
            cols: list[np.ndarray] = []
            vals: list[np.ndarray] = []
            for dr, dc, d in ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                              (-1, -1, s2), (-1, 1, s2), (1, -1, s2), (1, 1, s2)):
                r0 = max(0, -dr)
                r1 = h - max(0, dr)
                c0 = max(0, -dc)
                c1 = w - max(0, dc)
                a = idx[r0:r1, c0:c1]
                b = idx[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
                ok = (a >= 0) & (b >= 0)
                if start_forced:
                    ok &= (b != int(idx[sr, sc]))
                if ok.any():
                    v = b[ok]
                    rows.append(a[ok])
                    cols.append(v)
                    vals.append(d * cvals[v])
            if not rows:
                return None
            graph = csr_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                shape=(n, n),
            )
            if use_cache:
                self._graph_cache = ((h, w), crc, graph, idx, rr, cc)
        assert idx is not None and rr is not None and cc is not None
        si = int(idx[sr, sc])
        ti = int(idx[tr, tc])
        if si < 0 or ti < 0:
            return None
        result = nav_native.dijkstra(graph.indptr, graph.indices, graph.data, si, predecessors=True)
        if result is None:
            dist, pred = dijkstra(graph, directed=True, indices=si, return_predecessors=True)
        else:
            dist, pred = result
            assert pred is not None
        if not math.isfinite(float(dist[ti])):
            return None
        out = [ti]
        while pred[out[-1]] >= 0:
            out.append(int(pred[out[-1]]))
        if out[-1] != si:
            return None
        return [(int(rr[i]), int(cc[i])) for i in reversed(out)]

    def _astar(self, s: tuple[int, int], t: tuple[int, int]) -> list[tuple[int, int]] | None:
        if s == t:
            return [s]
        cost_2d = self._cost()
        if self.grid.size > 4096 or math.hypot(s[0] - t[0], s[1] - t[1]) > 20.0:
            try:
                return self._astar_scipy(s, t, cost_2d, _center_cost=(self.terrain_class is None))
            except ImportError:
                pass
        return self._astar_heapq(s, t, cost_2d)

    def _line_ok(self, a: Sequence[int], b: Sequence[int],
                 passable: np.ndarray | None = None) -> bool:
        if not (self.inside(a) and self.inside(b)):
            return False
        # 两处都不能省：
        # 1) 步数要用 L1（|dr|+|dc|）。切比雪夫步数下每步位移可达 √2 格。
        # 2) 取整必须用 floor 而不是 round：round 取的是**最近**格，不是线段
        #    **所在**格；to_cell() 本身就是 floor 口径，只有 floor 才与它自洽。
        #    L1 步数保证每步 |Δr|+|Δc| == 1，floor 后逐样本必 8-连通，不会整格
        #    跳过（随机 4000 组 dr/dc∈[0,60] 全覆盖；只加 L1 而保留 round 仍漏 ~37%，
        #    典型反例 (5,5)→(9,6) 会漏掉真正压过的 (8,5)）。
        #    +1e-9 让正好落在整数坐标上的端点不被浮点误差掉到上一格。
        n = int(abs(b[0] - a[0]) + abs(b[1] - a[1])) + 1
        r = np.floor(np.linspace(a[0], b[0], n) + 1e-9).astype(int)
        c = np.floor(np.linspace(a[1], b[1], n) + 1e-9).astype(int)
        mask = self._passable() if passable is None else passable
        return bool(mask[r, c].all())

    def _string_pull(self, path: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if len(path) <= 2:
            return list(path)
        passable = self._passable()
        clr = self.clearance
        # 若原 A* 路径段整体位于宽阔安全区（随角色半径缩放，如 radius=0.32 -> >=0.56 m），
        # 禁止拉直切入贴崖/贴墙窄边带（>=0.52 m），防止贴墙走时频繁触发双目侧向纠偏与近障中断；
        # 窄门/窄道（原本净空更小）照常按 passable 拉直，不阻断合法通行。
        wide_src = max(0.48, float(self.radius_m) + 0.24)
        wide_pull = max(0.45, float(self.radius_m) + 0.20)
        n_pts = len(path)
        first_narrow = [n_pts] * n_pts
        nxt_narrow = n_pts
        for idx in range(n_pts - 1, -1, -1):
            if float(clr[path[idx]]) < wide_src:
                nxt_narrow = idx
            first_narrow[idx] = nxt_narrow
        wide_passable: np.ndarray | None = None
        out, i = [path[0]], 0
        while i < n_pts - 1:
            j = n_pts - 1
            narrow_at = first_narrow[i]
            while j > i + 1:
                if j < narrow_at:
                    if wide_passable is None:
                        wide_passable = passable & (clr >= wide_pull)
                    mask = wide_passable
                else:
                    mask = passable
                if self._line_ok(path[i], path[j], passable=mask):
                    break
                j -= 1
            out.append(path[j])
            i = j
        return out
