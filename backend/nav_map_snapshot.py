# -*- coding: utf-8 -*-
"""建图线程生成覆盖率、高度与标注快照，读取端只消费已发布的数据。"""
from __future__ import annotations

import base64
import math
import time
import weakref
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import cv2
import numpy as np

from .nav_follow import wrap as _wrap
from .nav_grid import FREE, OCC, UNK


@dataclass(frozen=True)
class MapObservation:
    """地图实际包含的最新关键帧。重规划不能把旧观测的时间和里程刷新。"""

    kf: int
    at_s: float
    dist_m: float
    yaw: float

    def forward_cap(self, now: float, dist_m: float, kf_dist_m: float) -> float | None:
        # 时间和里程都超限才降速。静止补帧、纯转向和回环平移不增加 OSC 里程。
        age = now - self.at_s
        moved = dist_m - self.dist_m
        budget = max(0.8, 2.0 * kf_dist_m)
        if not (math.isfinite(age) and math.isfinite(moved) and age > 0.6 and moved > budget):
            return None
        # 把下一段同等延迟内的行程压回预算，保留缓行能力，决不抬高本来更低的速度；
        # 刚越过里程预算的前 0.18 m 线性斜坡切入，消除单拍关键帧边界上的巡航阶跃顿挫。
        raw_cap = max(0.55, budget / age)
        ramp_frac = min(1.0, (moved - budget) / 0.18)
        if ramp_frac >= 1.0:
            return raw_cap
        return raw_cap + (1.0 - ramp_frac) * max(0.0, 1.25 - raw_cap)

    def refresh_interval(
        self, prev: MapObservation, *, near: bool, state: str | None, base: float,
        kf_turn_deg: float, kf_dist_m: float, control_hz: float,
    ) -> float:
        """仅在有新观测且导航已启用时调用，用相邻帧估算本次发布间隔。"""
        turned = abs(math.degrees(_wrap(self.yaw - prev.yaw))) >= kf_turn_deg * 0.5
        if near or turned or state in ("turning", "blind_spot_exit", "obstacle_escape", "wait_map"):
            return 0.0
        # 用相邻观测的实际里程估速，不受地图平移校正和线程排队时间影响。
        dt = self.at_s - prev.at_s
        moved = self.dist_m - prev.dist_m
        if dt <= 0.0 or moved <= 0.0:
            return base
        # 直行最多多等半个关键帧间距，常规刷新无需比控制周期更密。
        return min(base, max(1.0 / control_hz, 0.5 * kf_dist_m * dt / moved))


def needs_height_refresh(
    res: dict[str, Any], layers: dict[str, Any] | None, *, now_snap: float,
    view_at: float, snap_at: float, loop_updated: bool, backlogged: bool,
) -> bool:
    """回环或近期查看的栅格尺寸变化时优先刷新，积压时暂缓普通刷新。"""
    ng_cur = res.get("ng") if isinstance(res, dict) else None
    cur_shape = None if ng_cur is None else getattr(getattr(ng_cur, "grid", None), "shape", None)
    prev_bg = None if layers is None else layers.get("bands")
    shape_changed = bool(
        cur_shape is not None and prev_bg is not None
        and getattr(prev_bg, "ndim", 0) == 3 and prev_bg.shape[1:] != cur_shape
    )
    return (
        layers is None
        or loop_updated
        or (shape_changed and (now_snap - view_at) <= 10.0)
        or (not backlogged and (now_snap - snap_at) >= 1.5)
    )


def annotation_data(
    mapper: Any, thumb_kfs: Iterable[int],
) -> tuple[tuple[np.ndarray, ...], dict[int, tuple[float, float, float]], frozenset[int]]:
    """排除离群和不可用位姿，将关键帧平移换算为世界米。"""
    try:
        walked_snap = tuple(mapper.walked())
        ws_snap = float(mapper.cfg.world_scale)
        kf_poses_snap = {
            int(k_id): (
                float(T_k[0, 3]) * ws_snap,
                float(T_k[1, 3]) * ws_snap,
                math.atan2(float(T_k[1, 0]), float(T_k[0, 0])),
            )
            for k_id, T_k in mapper._pose.items()
            if k_id not in mapper._outlier_keys and mapper._pose_usable(k_id)
        }
        return walked_snap, kf_poses_snap, frozenset(thumb_kfs)
    except Exception:  # noqa: BLE001 - 标注快照失败不阻断主图发布
        return (), {}, frozenset()


def snapshot_height_layers(mapper: Any) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """建图线程内（compute 之后、_nav_lock 之外）构建不可变高度分带/表面层快照。

    HTTP 侧（``status`` / ``grid_view``）仅读发布后的快照引用，绝不碰活 ``mapper``。
    """
    mcfg = getattr(mapper, "cfg", None)
    if not getattr(mcfg, "hi_bands", False):
        return None, None
    obst_top_m = float(mcfg.obst_top_m)
    hi_band_top_m = float(mcfg.hi_band_top_m)
    bc = mapper.band_counts()
    edges: tuple[float, ...] = ()
    band_snap: dict[str, Any] | None = None
    if bc is not None:
        edges = tuple(float(v) for v in bc["edges_m"])
        bands: dict[str, dict[str, int]] = {}
        for name in ("below", "lo", "mid", "hi"):
            a = bc[name]
            bands[name] = {"cells": int((a > 0.5).sum()), "points": int(a.sum())}
        band_snap = {
            "edges_m": list(edges),
            "res_m": float(bc["res_m"]),
            "bands": bands,
            "obst_top_m": obst_top_m,
        }
    surface_entry: dict[str, np.ndarray] | None = None
    sc_fn = getattr(mapper, "surface_counts", None)
    cut_fn = getattr(mapper, "_cut_acc", None)
    if callable(sc_fn) and callable(cut_fn):
        sc = sc_fn()
        if sc is not None:
            # 仅裁 n / sum_h 并算 mean_h，跳过 surface_grid 多余的 sum_h2 与 sd_h sqrt 及额外拷贝。
            n = cut_fn(sc["n"])
            sum_h = cut_fn(sc["sum_h"])
            nz = n > 0.5
            mean_h = np.where(nz, sum_h / np.where(nz, n, 1.0), np.nan)
            mean_h.setflags(write=False)
            n.setflags(write=False)
            surface_entry = {"mean_h": mean_h, "n": n}
    else:
        sg = mapper.surface_grid()
        if sg is not None:
            mean_h = np.array(sg["mean_h"], copy=True)
            n = np.array(sg["n"], copy=True)
            mean_h.setflags(write=False)
            n.setflags(write=False)
            surface_entry = {"mean_h": mean_h, "n": n}
    bg = mapper.band_grid()
    bands_arr: np.ndarray | None = None
    if bg is not None:
        if isinstance(bg, np.ndarray):
            bands_arr = bg if (bg.base is None and bg.flags.writeable) else bg.copy()
        else:
            bands_arr = np.stack(bg)
        bands_arr.setflags(write=False)
    layer_snap = {
        "surface": surface_entry,
        "bands": bands_arr,
        "edges_m": edges,
        "hi_band_top_m": hi_band_top_m,
        "obst_top_m": obst_top_m,
    }
    return band_snap, layer_snap


def _world_to_cov_cell(xy_world: Sequence[float], meta: Any, coarse_m: float,
                       rows: int) -> tuple[int, int]:
    x = xy_world[0] / meta.world_scale - meta.origin_xy_m[0]
    y = xy_world[1] / meta.world_scale - meta.origin_xy_m[1]
    return rows - 1 - int(math.floor(y / coarse_m)), int(math.floor(x / coarse_m))


def build_coverage(
    mapper: Any, res: dict[str, Any], c: Any, *, history: deque, map_updates: int,
    keyframes: int, started_at: float | None, clock: Callable[[], float],
    estimate: Callable[[], dict[str, Any]], goal_xy: Callable[[], tuple[float, float] | None],
) -> dict[str, Any] | None:
    """建图线程内（apply 之后、_nav_lock 之外）算覆盖伴生快照：粗格分类 + 走过 hull + 诚实指标。

    分类规则（粗格，0.30 m 追踪格）：occ=黑（障碍叠加）；hull 内 total==0 = 信息洞·未观测（亮紫红）；
    total>0 且 near==0 = 信息洞·只远看（橙）；0<near<cov_sparse_pts = 融合洞提示（黄）；
    near≥cov_sparse_pts = 高质量（绿）；hull 外未观测 = 深灰（不算洞，不把没走过的世界报成欠账）。
    纯显示：这里出任何异常只记进快照，不许拖垮建图线程。"""
    t0 = time.perf_counter()
    cc = mapper.coverage_counts()
    ng = res["ng"]
    if cc is None:
        return None
    g = ng.grid                       # 行 0 = +y 最大（显示布局）
    h, w = g.shape
    m = ng.meta
    res_m, s = m.resolution_m, m.world_scale
    f = max(1, int(round(c.cov_coarse_m / res_m)))
    Hc, Wc = -(-h // f), -(-w // f)
    # 累加器布局 → 主格布局窗口裁剪（与 rasterize 同一套对齐；主格行 0 = min y）。
    near = np.zeros((h, w))
    far = np.zeros((h, w))
    (x0, y0), (Ha, Wa) = cc["lo"], cc["near"].shape
    lx, ly = int(round(m.origin_xy_m[0] / res_m)), int(round(m.origin_xy_m[1] / res_m))
    ox0, oy0 = max(lx, x0), max(ly, y0)
    ox1, oy1 = min(lx + w, x0 + Wa), min(ly + h, y0 + Ha)
    if ox1 > ox0 and oy1 > oy0:
        near[oy0 - ly:oy1 - ly, ox0 - lx:ox1 - lx] = cc["near"][oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0]
        far[oy0 - ly:oy1 - ly, ox0 - lx:ox1 - lx] = cc["far"][oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0]

    def pool(a: np.ndarray) -> np.ndarray:
        # 细格 → 粗格求和池化（观测是加性量）；补零到 f 的倍数。
        pad_h, pad_w = Hc * f - h, Wc * f - w
        if pad_h or pad_w:
            a = np.pad(a, ((0, pad_h), (0, pad_w)))
        return a.reshape(Hc, f, Wc, f).sum(axis=(1, 3))

    # 转到显示布局（行 0 = +y 最大），与 g 一致。
    near_c, far_c = pool(near)[::-1], pool(far)[::-1]
    occ_c = pool((g[::-1] == OCC).astype(np.float64))[::-1] > 0.5
    # hull = 走过折线（OSC 门控，walked() 按 _ver 缓存）按 cov_hull_m 半径膨胀的粗格掩码。
    cw = c.cov_coarse_m * s           # 粗格世界米
    ox, oy = m.origin_xy_m[0], m.origin_xy_m[1]
    cov_polys: list[np.ndarray] = []
    for poly in mapper.walked():
        p = np.asarray(poly, float)
        if p.ndim != 2 or len(p) < 2 or p.shape[1] < 2:
            continue
        cols = np.floor((p[:, 0] / s - ox) / c.cov_coarse_m).astype(np.int32)
        rows = (Hc - 1 - np.floor((p[:, 1] / s - oy) / c.cov_coarse_m).astype(np.int32))
        cov_polys.append(np.column_stack((cols, rows)).reshape(-1, 1, 2))
    hull = np.zeros((Hc, Wc), np.uint8)
    thick = max(1, int(round(2 * c.cov_hull_m / cw)))
    if cov_polys:
        cv2.polylines(hull, cov_polys, False, 1, thick)
    hullb = hull > 0
    total_c = near_c + far_c
    cls = np.zeros((Hc, Wc), np.uint8)
    cls[total_c > 0] = 1                                  # 只远看
    cls[(near_c > 0) & (near_c < c.cov_sparse_pts)] = 2   # 近看但稀
    cls[near_c >= c.cov_sparse_pts] = 3                   # 高质量
    cls[(total_c == 0) & hullb] = 4                       # 信息洞·未观测
    hull_cells = int(hullb.sum())
    observed_cells = int((hullb & (total_c > 0)).sum())
    coverage_ratio = observed_cells / hull_cells if hull_cells else 0.0
    near_ratio = float((hullb & (near_c > 0)).sum()) / hull_cells if hull_cells else 0.0
    # frontier 边界（细格、模式无关）：观测 free 紧挨 unknown。
    touch = cv2.dilate((g == UNK).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    frontier_cells = int(((g == FREE) & touch).sum())
    history.append({
        "t_s": round(clock() - (started_at if started_at is not None else clock()), 1),
        "coverage_ratio": round(coverage_ratio, 3), "near_ratio": round(near_ratio, 3),
        "frontier_cells": frontier_cells})
    img = np.full((Hc, Wc, 3), 60, np.uint8)              # hull 外未观测 = 深灰
    for v, col in ((1, (0, 140, 255)), (2, (0, 215, 255)), (3, (60, 180, 75)), (4, (255, 0, 255))):
        img[cls == v] = col
    img[occ_c] = (0, 0, 0)
    # 走过中心线（浅蓝）+ 当前位姿（红）+ 目标（绿），与 grid_view 同色约定。
    if cov_polys:
        cv2.polylines(img, cov_polys, False, (255, 190, 120), 1)
    est = estimate()
    if est.get("state") == "localized":
        cc_r, cc_c = _world_to_cov_cell(est["xy"], m, c.cov_coarse_m, Hc)
        cv2.circle(img, (cc_c, cc_r), 2, (0, 0, 255), -1)
    goal = goal_xy()
    if goal is not None:
        gg_r, gg_c = _world_to_cov_cell(goal, m, c.cov_coarse_m, Hc)
        cv2.circle(img, (gg_c, gg_r), 2, (0, 200, 0), -1)
    return {
        "available": True, "seq": map_updates,
        "metrics": {
            "hull_cells": hull_cells, "observed_cells": observed_cells,
            "coverage_ratio": round(coverage_ratio, 3), "near_ratio": round(near_ratio, 3),
            "hull_m2": round(hull_cells * cw * cw, 1), "observed_m2": round(observed_cells * cw * cw, 1),
            "hole_cells": int((hullb & (total_c == 0)).sum()),
            "far_only_cells": int((hullb & (total_c > 0) & (near_c == 0)).sum()),
            "frontier_cells": frontier_cells,
            "frontier_goals": res["info"].get("frontiers"),
            "keyframes": keyframes, "map_updates": map_updates,
            "near_m": float(cc["cov_near_m"]), "coarse_m": float(c.cov_coarse_m),
            "cov_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
        "grid": {"rows": int(Hc), "cols": int(Wc),
                 "origin_xy_track_m": [float(m.origin_xy_m[0]), float(m.origin_xy_m[1])],
                 "resolution_track_m": float(c.cov_coarse_m), "world_scale": float(s),
                 "frame": "nav_map_xy_world_m"},
        "trend": list(history),
        "img": img}


class CoveragePngCache:
    """按图像对象缓存最近的编码，弱引用避免长期持有旧会话的数组。"""

    def __init__(self) -> None:
        self._last: tuple[weakref.ReferenceType[np.ndarray], str | None] | None = None

    def view(self, cov: dict[str, Any] | None) -> dict[str, Any] | None:
        if cov is None:
            return None
        out = {k: v for k, v in cov.items() if k != "img"}
        img = cov.get("img")
        if isinstance(img, np.ndarray):
            # 请求可能交错执行，始终用本次命中的局部结果，不回读其他请求刚写的缓存。
            cached = self._last
            if cached is not None and cached[0]() is img:
                png = cached[1]
            else:
                ok, buf = cv2.imencode(".png", img)
                png = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None
                self._last = (weakref.ref(img), png)
            out["grid"] = {**cov["grid"], "png_base64": png}
        return out
