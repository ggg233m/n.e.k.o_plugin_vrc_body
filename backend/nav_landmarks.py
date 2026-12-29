"""地标查询、可达观赏站位与前沿标注。所有计算均在导航锁外完成。"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .nav_grid import OCC
from .nav_semantic import IncrementalSemanticMap
from .nav_semantic_bridge import supported_options


@dataclass(frozen=True)
class LandmarkRequest:
    """查询前捕获会话和目标版本，用于在异步结果写回前识别取消和目标切换。"""

    semantic: IncrementalSemanticMap
    generation: int
    goal_version: int
    session_id: str | None


def snap_landmark_view(
    ng: Any,
    xy: tuple[float, float],
    *,
    start_lbl: int | None = None,
    max_m: float = 0.85,
) -> tuple[tuple[float, float], float] | None:
    """将地标观赏站位吸附到 ``max_m`` 内最近的可达 ``free_center``（不跨 ``OCC`` 墙）。"""
    if ng is None or float(getattr(ng, "radius_m", 0.0) or 0.0) <= 0.0:
        return None
    center = getattr(ng, "center", None)
    labels = getattr(ng, "labels", None)
    grid = getattr(ng, "grid", None)
    if center is None or grid is None or (start_lbl is not None and labels is None):
        return None
    rc0 = ng.to_cell(xy)
    cw = float(ng.meta.cell_world_m)
    h, w = grid.shape
    if ng.inside(rc0) and bool(center[rc0]) and (start_lbl is None or int(labels[rc0]) == start_lbl):
        return (float(xy[0]), float(xy[1])), 0.0
    k = max(1, int(math.ceil(float(max_m) / max(cw, 1e-6))))
    r0, c0 = max(0, rc0[0] - k), max(0, rc0[1] - k)
    r1, c1 = min(h, rc0[0] + k + 1), min(w, rc0[1] + k + 1)
    if r0 >= r1 or c0 >= c1:
        return None
    win = center[r0:r1, c0:c1]
    if start_lbl is not None:
        win = win & (labels[r0:r1, c0:c1] == start_lbl)
    cand = np.argwhere(win)
    if not len(cand):
        return None
    rr = cand[:, 0] + r0
    cc = cand[:, 1] + c0
    ds = np.hypot(rr - rc0[0], cc - rc0[1]) * cw
    order = np.argsort(ds, kind="stable")
    src_is_occ = bool(ng.inside(rc0) and grid[rc0] == OCC)
    for idx in order:
        d_i = float(ds[idx])
        if d_i > float(max_m):
            break
        tr, tc = int(rr[idx]), int(cc[idx])
        steps = int(abs(tr - rc0[0]) + abs(tc - rc0[1])) + 1
        lr = np.floor(np.linspace(rc0[0], tr, steps) + 1e-9).astype(int)
        lc = np.floor(np.linspace(rc0[1], tc, steps) + 1e-9).astype(int)
        inb = (lr >= 0) & (lr < h) & (lc >= 0) & (lc < w)
        if inb.any():
            vals = grid[lr[inb], lc[inb]]
            if src_is_occ and ng.inside(rc0) and len(vals) > 1:
                # 起点本身压在薄墙上时只检查离开起点后的线段，避免直接跨墙仍可走同一连通分量。
                if bool((vals[1:] == OCC).any()):
                    continue
            elif bool((vals == OCC).any()):
                continue
        wx, wy = ng.to_world((tr, tc))
        return (float(wx), float(wy)), d_i
    return None


def pick_landmark_goal(
    sm: Any,
    vp: dict[str, Any],
    ng: Any,
    here: tuple[float, float] | None,
    mirrors: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], tuple[float, float], float]:
    """在当前栅格上为地标挑出可达观赏站位：主视点 → 其他观测 ``kf_id`` → 最近不跨墙 ``free_center`` 吸附。

    对镜面地标额外保证安全观赏距离（``>= 1.85 m``），避免贴脸站立导致双目深度与回环被镜面反射占满。
    """
    vx, vy = float(vp["view_xy_world"][0]), float(vp["view_xy_world"][1])
    if ng is None or float(getattr(ng, "radius_m", 0.0) or 0.0) <= 0.0:
        return vp, (vx, vy), 0.0
    start_lbl: int | None = None
    if here is not None:
        sn = ng.snap_to_center(here, 0.5)
        if sn is not None and getattr(ng, "labels", None) is not None:
            start_lbl = int(ng.labels[sn[0]])
    cands: list[dict[str, Any]] = [vp]
    fn_all = getattr(sm, "viewing_poses_world", None)
    if callable(fn_all):
        try:
            seen_kf = {vp.get("best_kf_id")}
            for alt in fn_all(str(vp["entity_id"])):
                if isinstance(alt, dict) and alt.get("best_kf_id") not in seen_kf:
                    seen_kf.add(alt.get("best_kf_id"))
                    cands.append(alt)
        except Exception:  # noqa: BLE001 - 备选视点查询异常时退回主视点
            pass
    is_mirror_lm = (
        str(vp.get("category") or "").lower() == "mirror"
        or "mirror" in str(vp.get("label") or "").lower()
    )
    exy_raw = vp.get("entity_xy_world")
    if is_mirror_lm and isinstance(exy_raw, (list, tuple)) and len(exy_raw) >= 2:
        ex, ey = float(exy_raw[0]), float(exy_raw[1])
        min_mirror_d = 1.85
        if math.hypot(vx - ex, vy - ey) < min_mirror_d:
            # 1) 优先从历史观测站位挑一个距镜面 1.85..4.0 m 且可达的视点
            for alt_vp in cands[1:]:
                axy = alt_vp.get("view_xy_world")
                if not (isinstance(axy, (list, tuple)) and len(axy) >= 2):
                    continue
                ax_v, ay_v = float(axy[0]), float(axy[1])
                d_alt = math.hypot(ax_v - ex, ay_v - ey)
                if min_mirror_d <= d_alt <= 4.0:
                    sn_alt = snap_landmark_view(ng, (ax_v, ay_v), start_lbl=start_lbl, max_m=0.65)
                    if sn_alt is not None:
                        gpt, sd = sn_alt
                        if math.hypot(gpt[0] - ex, gpt[1] - ey) >= 1.65:
                            return alt_vp, (round(gpt[0], 3), round(gpt[1], 3)), sd
            # 2) 否则沿镜面前向法向后退至 2.05 m 安全观赏位并吸附到 FREE
            nx_m, ny_m = 0.0, 0.0
            for mp in mirrors:
                if str(mp.get("entity_id") or "") == str(vp.get("entity_id") or ""):
                    nxy = mp.get("normal_xy")
                    if isinstance(nxy, (list, tuple)) and len(nxy) >= 2:
                        nx_m, ny_m = float(nxy[0]), float(nxy[1])
                        break
            if math.hypot(nx_m, ny_m) < 0.5:
                dv_m = math.hypot(vx - ex, vy - ey)
                if dv_m > 1e-4:
                    nx_m, ny_m = (vx - ex) / dv_m, (vy - ey) / dv_m
            if math.hypot(nx_m, ny_m) >= 0.5:
                safe_pt = (ex + nx_m * 2.05, ey + ny_m * 2.05)
                sn_safe = snap_landmark_view(ng, safe_pt, start_lbl=start_lbl, max_m=0.85)
                if sn_safe is not None:
                    gpt, sd = sn_safe
                    if math.hypot(gpt[0] - ex, gpt[1] - ey) >= 1.60:
                        safe_vp = dict(vp)
                        safe_vp["view_xy_world"] = [round(gpt[0], 3), round(gpt[1], 3)]
                        return safe_vp, (round(gpt[0], 3), round(gpt[1], 3)), sd
    # Pass 1：主视点直接可达且连通，零改动返回
    if snap_landmark_view(ng, (vx, vy), start_lbl=start_lbl, max_m=0.0) is not None:
        return vp, (vx, vy), 0.0
    # Pass 2：优先选主视点近距吸附（<= 0.6 m）与其他观测站位中吸附距离最短者
    best_choice: tuple[float, dict[str, Any], tuple[float, float], float] | None = None
    for i, cand_vp in enumerate(cands):
        cxy = cand_vp.get("view_xy_world")
        if not (isinstance(cxy, (list, tuple)) and len(cxy) >= 2):
            continue
        pt = (float(cxy[0]), float(cxy[1]))
        max_m = 0.85 if i == 0 else 0.65
        snapped = snap_landmark_view(ng, pt, start_lbl=start_lbl, max_m=max_m)
        if snapped is None:
            continue
        gpt, sd = snapped
        # 主视点仅需极小吸附（<= 0.5 m）时直接优先保留主视角
        if i == 0 and sd <= 0.5:
            return cand_vp, (round(gpt[0], 3), round(gpt[1], 3)), sd
        score = sd + (0.0 if i == 0 else 0.05)
        if best_choice is None or score < best_choice[0]:
            best_choice = (score, cand_vp, (round(gpt[0], 3), round(gpt[1], 3)), sd)
    if best_choice is not None:
        return best_choice[1], best_choice[2], best_choice[3]
    return vp, (vx, vy), 0.0


def match_find_goal(
    sm: IncrementalSemanticMap,
    *,
    query: str | None = None,
    affordance: str | None = None,
    category: str | None = None,
    here: tuple[float, float] | None = None,
) -> dict[str, Any] | None:
    q = str(query or "").strip()
    aff = str(affordance or "").strip().lower() or None
    cat = str(category or "").strip().lower() or None
    hits: list[dict[str, Any]] = []
    if q:
        raw = list(sm.query_landmark(q, ref_xy_world=here, navigable_only=True, include_neighbors=False) or ())
        for h in raw:
            if cat and str(h.get("category") or "").lower() != cat:
                continue
            if aff and aff not in [str(a).lower() for a in (h.get("affordances") or ())]:
                continue
            hits.append(h)
    elif aff or cat:
        hits = list(sm.list_landmarks(
            category=cat, affordance=aff, navigable_only=True,
            include_neighbors=False, include_overhead=False,
        ) or ())
        if here is not None:
            hits.sort(key=lambda e: (
                0 if e.get("tier") != "prop" else 1,
                math.hypot(float(e["center_map_world"][0]) - here[0], float(e["center_map_world"][1]) - here[1])
                if e.get("center_map_world") else 999.0,
            ))
    return hits[0] if hits else None


def query_landmarks(
    sm: IncrementalSemanticMap, here: tuple[float, float] | None, *,
    query: str | None, category: str | None, navigable_only: bool, include_neighbors: bool,
    include_overhead: bool, include_props: bool, affordance: str | None,
) -> list[dict[str, Any]]:
    has_q = bool(query and str(query).strip())
    aff_q = None if affordance is None or not str(affordance).strip() else str(affordance).strip().lower()
    if has_q:
        ents = sm.query_landmark(
            str(query),
            ref_xy_world=here,
            navigable_only=navigable_only,
            include_neighbors=include_neighbors,
            include_overhead=include_overhead,
        )
        if category:
            ents = [e for e in ents if e.get("category") == category]
    else:
        options: dict[str, Any] = {}
        if not include_props:
            options["include_props"] = False
        if aff_q is not None:
            options["affordance"] = aff_q
        ents = sm.list_landmarks(
            navigable_only=navigable_only, category=category or None, include_neighbors=include_neighbors,
            include_overhead=include_overhead, **supported_options(sm.list_landmarks, **options),
        )
    # 对查询和列表统一过滤，兼容不支持属性筛选的旧版语义图。
    if not include_props:
        ents = [e for e in ents if e.get("tier") != "prop"]
    if aff_q is not None:
        ents = [e for e in ents if aff_q in (e.get("affordances") or ())]
    if here is not None:
        ents = [
            {**e, "dist_m": round(math.hypot(e["center_map_world"][0] - here[0],
                                            e["center_map_world"][1] - here[1]), 2)}
            for e in ents
        ]
    return ents


def nearby_frontiers(
    ng: Any, here: tuple[float, float], sm: IncrementalSemanticMap,
    entities: list[dict[str, Any]] | None, frontiers: Callable[..., Any],
) -> list[dict[str, Any]]:
    """搜索时也用全部地标给前沿标注，路径距离沿用规划器的结果。"""
    f_list: list[dict[str, Any]] = []
    try:
        all_ents = sm.list_landmarks() if entities is None else entities
        for fr in frontiers(ng, here, limit=6):
            fx_f, fy_f = float(fr.goal_xy_m[0]), float(fr.goal_xy_m[1])
            near_lbl = None
            near_d = 4.0
            for e in all_ents:
                d = math.hypot(e["center_map_world"][0] - fx_f, e["center_map_world"][1] - fy_f)
                if d < near_d:
                    near_d = d
                    near_lbl = f"{e['label']} ({d:.1f}m)"
            f_list.append({
                "goal_xy_m": [round(fx_f, 2), round(fy_f, 2)],
                "dist_m": round(float(fr.path_dist_m), 2),
                "size_m": round(float(fr.size_m), 2),
                "near": near_lbl,
            })
    except Exception:  # noqa: BLE001
        pass
    return f_list
