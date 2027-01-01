# -*- coding: utf-8 -*-
"""用已发布的关键帧、语义与栅格数据构建空间查询结果。缓存和版本号由导航器管理。"""
from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from .nav_mapping import major_frontiers, open_zones

Poses = dict[int, tuple[float, float, float]]
Choices = dict[str, dict[str, Any]]


@dataclass(frozen=True, slots=True)
class SpatialSnapshot:
    """单次查询的输入。位姿和候选字典由发布者整批替换，查询方只读。"""

    poses: Poses
    frontiers: Choices
    zones: Choices
    here: tuple[float, float] | None
    memory_status: dict[str, Any]
    semantic: Any
    memory: Any
    thumb_kfs: frozenset[int]
    semantic_reason: str | None

    def query_landmarks(self, query: str) -> list[dict[str, Any]]:
        return list(self.semantic.query_landmark(
            query, ref_xy_world=self.here, include_neighbors=False, include_overhead=True,
        ) or ())


def thumbnail_ids(mem: Any, published: frozenset[int]) -> tuple[frozenset[int], bool]:
    """会话存储能列出缩略图时，空集表示确实没有图片，不能回退到任意关键帧。"""
    read = getattr(mem, "thumb_ids", None)
    return (read(), True) if callable(read) else (published, False)


def _landmarks(sm: Any) -> list[dict[str, Any]]:
    if sm is None:
        return []
    try:
        return list(sm.list_landmarks(include_neighbors=False, include_overhead=False) or ())
    except Exception:  # 语义暂时不可用时仍能按几何位置查询。
        return []


def _keyframe_labels(read: Callable[[], Any] | None) -> dict[int, str]:
    if not callable(read):
        return {}
    try:
        return dict(read() or {})
    except Exception:  # 房间标签和场景摘要各自独立降级。
        return {}


def bearing_label(here: tuple[float, float], theta: float | None,
                   target: tuple[float, float]) -> tuple[str | None, int | None]:
    """将目标点相对当前位姿朝向转为 8 方位标签（左手顺时针为负、逆时针左转为正）与整数度。"""
    if theta is None or not math.isfinite(float(theta)):
        return None, None
    dx = float(target[0]) - float(here[0])
    dy = float(target[1]) - float(here[1])
    if dx * dx + dy * dy <= 1e-9:
        return "front", 0
    rel = (math.atan2(dy, dx) - float(theta) + math.pi) % (2.0 * math.pi) - math.pi
    deg = int(round(math.degrees(rel)))
    sectors = ("front", "front-left", "left", "back-left", "back", "back-right", "right", "front-right")
    idx = int(math.floor((math.degrees(rel) + 22.5) / 45.0)) % 8
    return sectors[idx], deg


def _bbox_stereo_offset(
    bounds: tuple[float, float, float, float], points: np.ndarray,
    intrinsics: tuple[float, float, float, int, int], world_scale: float,
) -> tuple[float, float] | None:
    """只取框内中央区域的有效点，前向取 35 分位以降低背景穿透，横向取中位数。"""
    fx, cx, cy, w_i, h_i = intrinsics
    if len(points) < 12 or w_i <= 0 or h_i <= 0 or not (fx > 1.0):
        return None
    x1, y1, x2, y2 = bounds
    bw, bh = x2 - x1, y2 - y1
    pts_w = np.asarray(points, dtype=np.float32) * world_scale
    x_f = pts_w[:, 0]
    sub = pts_w[(x_f >= 0.35) & (x_f <= 12.0)]
    if len(sub) < 12:
        return None
    u = fx * (-sub[:, 1] / sub[:, 0]) + cx
    v = fx * (-sub[:, 2] / sub[:, 0]) + cy
    u_lo, u_hi = (x1 + 0.20 * bw) * w_i, (x2 - 0.20 * bw) * w_i
    v_lo, v_hi = (y1 + 0.15 * bh) * h_i, (y2 - 0.15 * bh) * h_i
    in_b = (u >= u_lo) & (u <= u_hi) & (v >= v_lo) & (v <= v_hi)
    if np.count_nonzero(in_b) < 12:
        return None
    sel = sub[in_b]
    return float(np.percentile(sel[:, 0], 35.0)), float(np.median(sel[:, 1]))


def estimate_bbox_world(
    bbox_norm: Sequence[float], *, est: dict[str, Any],
    stereo: tuple[float, np.ndarray, tuple[float, float, float, int, int]] | None,
    world_scale: float, fov_h_deg: float,
) -> dict[str, Any] | None:
    """用新鲜的双目快照定位；没有可靠深度时只返回框中心对应的方位。"""
    if not isinstance(bbox_norm, (list, tuple)) or len(bbox_norm) < 4:
        return None
    try:
        x1, y1, x2, y2 = (float(bbox_norm[i]) for i in range(4))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    x1, x2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
    y1, y2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
    bw, bh = x2 - x1, y2 - y1
    if bw <= 1e-4 or bh <= 1e-4:
        return None
    if stereo is not None:
        _, points, intrinsics = stereo
        offset = _bbox_stereo_offset((x1, y1, x2, y2), points, intrinsics, world_scale)
        if offset is not None:
            dx_c, dy_c = offset
            loc_ok = est.get("state") == "localized" and est.get("xy") is not None
            here = (float(est["xy"][0]), float(est["xy"][1])) if loc_ok else None
            th_raw = est.get("theta") if loc_ok else None
            theta = float(th_raw) if (th_raw is not None and math.isfinite(float(th_raw))) else None
            dist_m = math.hypot(dx_c, dy_c)
            b_deg = int(round(math.degrees(math.atan2(dy_c, dx_c))))
            d_lbl = bearing_label((0.0, 0.0), 0.0, (dx_c, dy_c))[0]
            xy_w: list[float] | None = None
            if here is not None and theta is not None:
                ct, st_v = math.cos(theta), math.sin(theta)
                wx = here[0] + ct * dx_c - st_v * dy_c
                wy = here[1] + st_v * dx_c + ct * dy_c
                xy_w = [round(wx, 2), round(wy, 2)]
            return {
                "dist_m": round(dist_m, 2),
                "dir": d_lbl,
                "bearing_deg": b_deg,
                "xy_m": xy_w,
                "range_source": "stereo_3d",
            }
    # 兜底：无有效双目点时按归一化水平中心角给方位
    cx_n = 0.5 * (x1 + x2)
    b_deg = int(round((0.5 - cx_n) * float(fov_h_deg)))
    b_rad = math.radians(b_deg)
    d_lbl = bearing_label((0.0, 0.0), 0.0, (math.cos(b_rad), math.sin(b_rad)))[0]
    return {
        "dist_m": None,
        "dir": d_lbl,
        "bearing_deg": b_deg,
        "xy_m": None,
        "range_source": "bbox_angle",
    }


class _KeyframeLookup:
    """每次总览请求只整理一次位姿，供所有前沿或区域共用。"""

    def __init__(self, poses: Poses, thumbs: frozenset[int], authoritative: bool):
        self.poses = poses
        self.thumbs = thumbs
        self.authoritative = authoritative
        if len(poses) >= 128:
            self.ids = list(poses)
            self.x, self.y, yaw = np.asarray(list(poses.values()), dtype=float).T
            self.cos, self.sin = np.cos(yaw), np.sin(yaw)
            self.allowed = (np.fromiter((k in thumbs for k in self.ids), bool, len(poses))
                            if authoritative or thumbs else np.ones(len(poses), bool))

    def select(self, gx: float, gy: float, anchors: Poses):
        poses = self.poses
        if len(poses) >= 128:
            dx, dy = gx - self.x, gy - self.y
            dist = np.hypot(dx, dy)
            # 仅收窄候选集。距离或分数接近边界时，仍由原标量规则按插入顺序决胜。
            if anchors is poses:
                nearest = np.flatnonzero(dist <= dist.min() + 1e-10)
                anchors = {self.ids[i]: poses[self.ids[i]] for i in nearest}
            ok = self.allowed & (dist <= 8.0 + 1e-10)
            ca = (dx * self.cos + dy * self.sin) / np.maximum(dist, 0.5)
            score = ca / (np.abs(dist - 2.5) + 1.)
            sure = ok & (dist >= 0.6 + 1e-10) & (dist <= 8.0 - 1e-10) & (ca > 0.35 + 1e-10)
            best = np.max(score, where=sure, initial=-1.)
            near = np.min(dist, where=ok, initial=8.)
            keep = ok & ((dist <= near + 1e-10) | ((dist >= 0.6 - 1e-10)
                         & (ca >= 0.35 - 1e-10) & (score >= best - 1e-10)))
            poses = {self.ids[i]: poses[self.ids[i]] for i in np.flatnonzero(keep)}
        thumb = _pick_frontier_thumb_kf(gx, gy, poses, self.thumbs, authoritative=self.authoritative)
        return thumb, _make_kf_anchor(gx, gy, anchors)


def _pick_frontier_thumb_kf(gx: float, gy: float,
                            kf_poses: dict[int, tuple[float, float, float]],
                            thumb_kfs: frozenset[int],
                            *, authoritative: bool = False) -> int | None:
    """选一张离目标 0.6–8.0 m 且朝向该目标的已存缩略图关键帧（无朝向匹配时回退最近缩略图帧）。"""
    # 权威列表为空时没有可选图片；非权威空列表仍允许用位姿回退。
    if not kf_poses or (authoritative and not thumb_kfs):
        return None
    restrict = authoritative or bool(thumb_kfs)
    best_k: int | None = None
    best_s = -1.0
    near_k: int | None = None
    near_d = 8.0
    for k, (kx, ky, kyaw) in kf_poses.items():
        if restrict and k not in thumb_kfs:
            continue
        dx, dy = gx - kx, gy - ky
        d = math.hypot(dx, dy)
        if d < near_d:
            near_d = d
            near_k = k
        if 0.6 <= d <= 8.0:
            ca = (dx * math.cos(kyaw) + dy * math.sin(kyaw)) / d
            if ca > 0.35:
                s = ca / (abs(d - 2.5) + 1.0)
                if s > best_s:
                    best_s = s
                    best_k = k
    return best_k if best_k is not None else near_k


def _make_kf_anchor(
    gx: float, gy: float, kf_poses: dict[int, tuple[float, float, float]],
) -> tuple[int | None, tuple[float, float] | None]:
    """将世界坐标挂靠到最近关键帧水平局部系，使回环挪动后仍能跟踪目标。"""
    if not kf_poses:
        return None, None
    anc_kf = min(kf_poses, key=lambda k: math.hypot(kf_poses[k][0] - gx, kf_poses[k][1] - gy))
    kx, ky, kyaw = kf_poses[anc_kf]
    ddx, ddy = gx - kx, gy - ky
    ck, sk = math.cos(kyaw), math.sin(kyaw)
    return int(anc_kf), (ck * ddx + sk * ddy, -sk * ddx + ck * ddy)


def resolve_kf_anchor(
    entry: dict[str, Any], kf_poses: dict[int, tuple[float, float, float]],
) -> tuple[float, float]:
    gx, gy = float(entry["goal_xy_m"][0]), float(entry["goal_xy_m"][1])
    anc_kf = entry.get("anchor_kf")
    anc_local = entry.get("anchor_local")
    if anc_kf is not None and anc_local is not None and int(anc_kf) in kf_poses:
        kx, ky, kyaw = kf_poses[int(anc_kf)]
        lx, ly = float(anc_local[0]), float(anc_local[1])
        ck, sk = math.cos(kyaw), math.sin(kyaw)
        return kx + ck * lx - sk * ly, ky + sk * lx + ck * ly
    return gx, gy


def _choice_distances(
    here: tuple[float, float], choices: Choices, poses: Poses,
) -> Iterator[tuple[float, str, tuple[float, float]]]:
    """按当前关键帧位姿还原候选点，避免回环后沿用旧距离。"""
    for key, choice in choices.items():
        xy = resolve_kf_anchor(choice, poses)
        yield math.hypot(xy[0] - here[0], xy[1] - here[1]), key, xy


def nearest_frontier_hint(
    here: tuple[float, float] | None, theta: float | None, frontiers: Choices, poses: Poses,
) -> str | None:
    """第一人称底栏的最近前沿，同距时保留列表中靠前的候选。"""
    if here is None or theta is None:
        return None
    candidates = (entry for entry in _choice_distances(here, frontiers, poses) if entry[0] < 999.0)
    best = min(candidates, key=lambda item: item[0], default=None)
    if best is None:
        return None
    distance, fid, xy = best
    label, degrees = bearing_label(here, theta, xy)
    return f"{fid}:{distance:.1f}m {label or ''}({degrees}d)"


def recovery_options(
    clearance: tuple[float, float, float], here: tuple[float, float] | None, *,
    zones: Choices, frontiers: Choices, poses: Poses,
) -> list[dict[str, Any]]:
    """按净空、区域和前沿给出可执行建议，距离相同时按编号选取。"""
    dc, dl, dr = clearance
    opts: list[dict[str, Any]] = []
    # 优先沿双目测得的最空旷方向短步脱离。
    if dc < 9.0:
        best_dir, best_c = max((("front", dc), ("left", dl), ("right", dr)), key=lambda it: it[1])
        if best_c >= 1.1:
            opts.append({
                "action": "goto",
                "direction": best_dir,
                "dist_m": round(min(2.0, max(0.8, best_c - 0.5)), 1),
                "reason": f"clear_{best_dir}_{best_c:.1f}m",
            })
    if here is not None:
        for kind, choices in (("zone", zones), ("frontier", frontiers)):
            candidates = _choice_distances(here, choices, poses)
            best = min((c for c in candidates if kind == "frontier" or c[0] >= 1.0), default=None)
            if best is None:
                continue
            distance, key, _ = best
            reason = "nearest_frontier"
            if kind == "zone":
                reason = f"nearest_zone:{choices[key].get('room_zone') or key}"
            opts.append({"action": "goto", kind: key, "dist_m": round(distance, 1), "reason": reason})
    if not opts:
        opts.append({"action": "explore", "reason": "resume_frontier_exploration"})
    return opts


def normalize_zone_id(zone_id: str) -> str:
    raw = str(zone_id or "").strip().upper()
    if raw in ("ORIGIN", "SPAWN", "START", "ORG", "S"):
        return "origin"
    if raw.isdigit():
        return f"Z{raw}"
    return raw


def build_frontiers(
    ng: Any, here: tuple[float, float], theta: float | None, *, limit: int,
    bl_snap: Sequence[tuple[float, float]], kf_poses: Poses, thumb_kfs: frozenset[int],
    thumb_auth: bool, semantic: Any,
) -> tuple[list[dict[str, Any]], int, int, Choices]:
    """按路径距离等指标筛选前沿，保留内部锚点用于回环后重新定位。"""
    picked, total_raw, blacklisted = major_frontiers(
        ng, here, theta=theta, blacklist=bl_snap, limit=max(1, min(16, int(limit))),
    )
    ents = _landmarks(semantic)
    items: list[dict[str, Any]] = []
    choices: dict[str, dict[str, Any]] = {}
    lookup = _KeyframeLookup(kf_poses, thumb_kfs, thumb_auth)
    for idx, (fr, lu, _le, cl, _sc) in enumerate(picked, 1):
        fid = f"F{idx}"
        gx, gy = float(fr.goal_xy_m[0]), float(fr.goal_xy_m[1])
        near_lbl: str | None = None
        near_d = 5.0
        near_is_major = False
        for e in ents:
            cw = e.get("center_map_world")
            if not cw or len(cw) < 2:
                continue
            d = math.hypot(float(cw[0]) - gx, float(cw[1]) - gy)
            if d >= 5.0:
                continue
            is_maj = e.get("tier") != "prop"
            if (is_maj and not near_is_major) or (is_maj == near_is_major and d < near_d):
                near_d = d
                near_is_major = is_maj
                near_lbl = f"{e.get('label', '?')} ({d:.1f}m)"
        d_lbl, b_deg = bearing_label(here, theta, (gx, gy))
        tkf, (anc_kf, anc_local) = lookup.select(gx, gy, kf_poses)
        rec = {
            "id": fid,
            "goal_xy_m": [round(gx, 2), round(gy, 2)],
            "dist_m": round(float(fr.path_dist_m), 2),
            "dir": d_lbl,
            "bearing_deg": b_deg,
            "size_m": round(float(fr.size_m), 2),
            "unk_m2": round(float(lu), 1),
            "clearance_m": round(float(cl), 2),
            "near": near_lbl,
            "thumb_kf": tkf,
        }
        items.append(rec)
        choices[fid] = {**rec, "anchor_kf": anc_kf, "anchor_local": anc_local}
    return items, total_raw, blacklisted, choices


def build_zones(
    ng: Any, here: tuple[float, float], theta: float | None, *, limit: int,
    exclude_xy: Sequence[tuple[float, float]], kf_poses: Poses, thumb_kfs: frozenset[int],
    thumb_auth: bool, semantic: Any,
) -> tuple[list[dict[str, Any]], Choices]:
    """出生点跟随首帧，其他空旷区跟随各自最近的关键帧。"""
    ents = _landmarks(semantic)
    kf_sums = _keyframe_labels(getattr(semantic, "keyframe_summaries", None))
    kf_rzs = _keyframe_labels(getattr(semantic, "keyframe_room_zones", None))

    def _pick_nearest_kf_val(tbl: dict[int, str], gx: float, gy: float, tkf: int | None, max_len: int) -> str | None:
        if not tbl:
            return None
        val: str | None = None
        if tkf is not None and int(tkf) in tbl:
            val = tbl[int(tkf)]
        else:
            best_d = 5.0
            for k_s, txt_s in tbl.items():
                kp = kf_poses.get(int(k_s))
                if kp is None or not txt_s:
                    continue
                dk = math.hypot(float(kp[0]) - gx, float(kp[1]) - gy)
                if dk < best_d:
                    best_d = dk
                    val = txt_s
        return " ".join(str(val).strip().split())[:max_len] if val else None

    def _zone_semantics(gx: float, gy: float, tkf: int | None) -> tuple[str | None, list[str], str | None, str | None]:
        maj: list[tuple[float, int, str, str]] = []
        prp: list[tuple[float, int, str, str]] = []
        for e in ents:
            cw = e.get("center_map_world")
            if not cw or len(cw) < 2:
                continue
            d = math.hypot(float(cw[0]) - gx, float(cw[1]) - gy)
            if d >= 6.0:
                continue
            item = (d, -len(e.get("kf_ids") or ()), str(e.get("entity_id") or ""), str(e.get("label") or "?"))
            if e.get("tier") != "prop":
                maj.append(item)
            else:
                prp.append(item)
        pool = maj if maj else prp
        pool.sort()
        near_lbl = f"{pool[0][3]} ({pool[0][0]:.1f}m)" if pool else None
        top_lbls: list[str] = []
        seen_low: set[str] = set()
        for d, _nk, _eid, lb in pool:
            if d > 5.0 and top_lbls:
                break
            key = lb.strip().lower()
            if key and key not in seen_low:
                seen_low.add(key)
                top_lbls.append(lb.strip())
                if len(top_lbls) >= 3:
                    break
        z_sum = _pick_nearest_kf_val(kf_sums, gx, gy, tkf, 100)
        z_rz = _pick_nearest_kf_val(kf_rzs, gx, gy, tkf, 32)
        return near_lbl, top_lbls, z_sum, z_rz

    items: list[dict[str, Any]] = []
    choices: dict[str, dict[str, Any]] = {}

    lookup = _KeyframeLookup(kf_poses, thumb_kfs, thumb_auth)

    def _add_zone(
        zid: str, kind: str, gx: float, gy: float, cl_v: float,
        anchors: dict[int, tuple[float, float, float]],
    ) -> None:
        d_lbl, b_deg = bearing_label(here, theta, (gx, gy))
        tkf, (anc_kf, anc_local) = lookup.select(gx, gy, anchors)
        z_near, z_lms, z_sum, z_rz = _zone_semantics(gx, gy, tkf)
        rec = {
            "id": zid,
            "kind": kind,
            "goal_xy_m": [round(gx, 2), round(gy, 2)],
            "dist_m": round(math.hypot(gx - here[0], gy - here[1]), 2),
            "dir": d_lbl,
            "bearing_deg": b_deg,
            "clearance_m": round(cl_v, 2),
            "near": z_near,
            "room_zone": z_rz,
            "landmarks": z_lms,
            "summary": z_sum,
            "thumb_kf": tkf,
        }
        items.append(rec)
        choices[zid] = {**rec, "anchor_kf": anc_kf, "anchor_local": anc_local}

    excl: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in exclude_xy]
    if kf_poses:
        k_orig = min(kf_poses)
        ox, oy, _ = kf_poses[k_orig]
        sn = ng.snap_to_center((ox, oy), 1.0)
        gx, gy = (float(ng.to_world(sn[0])[0]), float(ng.to_world(sn[0])[1])) if sn is not None else (float(ox), float(oy))
        cl_v = float(ng.clearance[sn[0]]) if sn is not None else 0.0
        # 出生点始终跟随最早的关键帧，不能改挂到吸附后较近的其他帧。
        _add_zone("origin", "origin", gx, gy, cl_v, {k_orig: kf_poses[k_orig]})
        excl.append((gx, gy))
    for idx, ((gx, gy), cl_v) in enumerate(
        open_zones(ng, here, limit=max(1, min(16, int(limit))), exclude_xy=excl), 1,
    ):
        _add_zone(f"Z{idx}", "open_space", gx, gy, cl_v, kf_poses)
    return items, choices


def recall_keyframes(
    snapshot: SpatialSnapshot, *, load_zones: Callable[[], Choices] | None = None,
    matches: list[dict[str, Any]] | None = None,
    entity_id: str | None = None,
    query: str | None = None,
    frontier_id: str | None = None,
    zone_id: str | None = None,
    x: float | None = None,
    y: float | None = None,
    kf_id: int | None = None,
    radius_m: float = 8.0,
    limit: int = 3,
    require_thumb: bool = True,
) -> dict[str, Any]:
    """按帧、语义、候选点或世界坐标召回关键帧。只在请求区域且缓存为空时加载区域。"""
    import urllib.parse as _up

    kf_poses = snapshot.poses
    thumb_kfs, thumb_auth = thumbnail_ids(snapshot.memory, snapshot.thumb_kfs)
    mem_st = snapshot.memory_status
    world_id = mem_st.get("world_id") or mem_st.get("world_key")
    session_id = mem_st.get("session_id")
    lim = max(1, min(12, int(limit)))
    rad = max(0.5, min(50.0, float(radius_m))) if math.isfinite(float(radius_m)) else 8.0

    def _thumb_ok(k: int) -> bool:
        if thumb_auth:
            return int(k) in thumb_kfs
        return (int(k) in thumb_kfs) if thumb_kfs else (session_id is not None and world_id is not None)

    def _thumb_url(k: int) -> str | None:
        if not (world_id and session_id):
            return None
        return "/worldmodel/navmesh/memory/thumb?" + _up.urlencode(
            {"world": str(world_id), "session": str(session_id), "k": int(k)}
        )

    def _make_item(
        k: int, *, target_xy: tuple[float, float] | None = None, entity: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ki = int(k)
        pose = kf_poses.get(ki)
        xy_m = [round(pose[0], 2), round(pose[1], 2)] if pose is not None else None
        yaw_r = round(pose[2], 3) if pose is not None else None
        dist_t = None
        fcos = None
        if pose is not None and target_xy is not None:
            dx, dy = float(target_xy[0]) - pose[0], float(target_xy[1]) - pose[1]
            d = math.hypot(dx, dy)
            dist_t = round(d, 2)
            if d > 1e-6:
                fcos = round((dx * math.cos(pose[2]) + dy * math.sin(pose[2])) / d, 3)
        has_t = _thumb_ok(ki)
        rec: dict[str, Any] = {
            "k": ki,
            "world_id": world_id,
            "session_id": session_id,
            "source": "current",
            "xy_m": xy_m,
            "yaw_rad": yaw_r,
            "dist_to_target_m": dist_t,
            "facing_cos": fcos,
            "has_thumb": bool(has_t),
            "thumb_url": _thumb_url(ki),
        }
        if entity is not None:
            rec["entity_id"] = entity.get("entity_id")
            rec["label"] = entity.get("label")
            rec["category"] = entity.get("category")
        return rec

    def _diverse_pick(cands: list[tuple[float, int, dict[str, Any] | None]],
                      target_xy: tuple[float, float] | None, *, force_first: int | None = None) -> list[dict[str, Any]]:
        # 按分数降序，结合位移 >=0.5 m 或朝向差 >=25° 去重，避免返回 3 张几乎同视角帧。
        ranked = sorted(cands, key=lambda it: it[0], reverse=True)
        picked: list[dict[str, Any]] = []
        used_k: set[int] = set()
        used_poses: list[tuple[float, float, float]] = []

        def _accept(ki: int, ent: dict[str, Any] | None, ignore_div: bool = False) -> bool:
            if ki in used_k:
                return False
            if require_thumb and not _thumb_ok(ki):
                return False
            pose = kf_poses.get(ki)
            if (not ignore_div) and pose is not None and used_poses:
                for ux, uy, uyaw in used_poses:
                    if math.hypot(pose[0] - ux, pose[1] - uy) < 0.5:
                        dyaw = abs((pose[2] - uyaw + math.pi) % (2.0 * math.pi) - math.pi)
                        if dyaw < math.radians(25.0):
                            return False
            used_k.add(ki)
            if pose is not None:
                used_poses.append(pose)
            picked.append(_make_item(ki, target_xy=target_xy, entity=ent))
            return True

        if force_first is not None:
            for _sc, ki, ent in ranked:
                if ki == int(force_first):
                    _accept(ki, ent, ignore_div=True)
                    break
        for _sc, ki, ent in ranked:
            if len(picked) >= lim:
                break
            _accept(ki, ent, ignore_div=False)
        if len(picked) < lim:
            for _sc, ki, ent in ranked:
                if len(picked) >= lim:
                    break
                _accept(ki, ent, ignore_div=True)
        return picked

    def _pose_cands(tx: float, ty: float, entity: dict[str, Any] | None = None) -> list[tuple[float, int, dict[str, Any] | None]]:
        out_c: list[tuple[float, int, dict[str, Any] | None]] = []
        for ki, (kx, ky, kyaw) in kf_poses.items():
            dx, dy = tx - kx, ty - ky
            d = math.hypot(dx, dy)
            if d > rad:
                continue
            ca = (dx * math.cos(kyaw) + dy * math.sin(kyaw)) / d if d > 1e-6 else 1.0
            sc = (ca + 0.35) / (abs(d - 2.5) + 1.0)
            if ca < -0.2:
                sc *= 0.25
            out_c.append((sc, ki, entity))
        return out_c

    if kf_id is not None:
        ki = int(kf_id)
        return {
            "ok": True, "mode": "kf", "world_id": world_id, "session_id": session_id,
            "target": {"kf_id": ki}, "keyframes": [_make_item(ki)],
        }

    if entity_id or (query and str(query).strip()):
        sm = snapshot.semantic
        if sm is None:
            return {
                "ok": False, "mode": "landmark", "reason": f"semantic_inactive:{snapshot.semantic_reason}",
                "world_id": world_id, "session_id": session_id, "keyframes": [],
            }
        if entity_id:
            eid_s = str(entity_id).strip()
            all_e = list(sm.list_landmarks(include_neighbors=False, include_overhead=True) or ())
            matched = [e for e in all_e if str(e.get("entity_id") or "") == eid_s]
            target_info: dict[str, Any] = {"entity_id": eid_s}
        else:
            q_s = str(query).strip()
            matched = snapshot.query_landmarks(q_s) if matches is None else matches
            target_info = {"query": q_s}
        if not matched:
            return {
                "ok": True, "mode": "landmark", "reason": "landmark_not_found",
                "world_id": world_id, "session_id": session_id, "target": target_info, "keyframes": [],
            }
        cands_l: list[tuple[float, int, dict[str, Any] | None]] = []
        first_bk: int | None = None
        cw0 = matched[0].get("center_map_world")
        txy = (float(cw0[0]), float(cw0[1])) if cw0 and len(cw0) >= 2 else None
        for e_idx, e in enumerate(matched[:6]):
            bk = e.get("best_kf_id")
            klist: list[int] = []
            if bk is not None:
                bki = int(bk)
                klist.append(bki)
                if first_bk is None:
                    first_bk = bki
            for raw_k in reversed(e.get("kf_ids") or ()):
                ki = int(raw_k)
                if ki not in klist:
                    klist.append(ki)
            for r_i, ki in enumerate(klist):
                cands_l.append((10.0 - e_idx * 1.5 - r_i * 0.25, ki, e))
        return {
            "ok": True, "mode": "landmark", "world_id": world_id, "session_id": session_id,
            "target": target_info, "keyframes": _diverse_pick(cands_l, txy, force_first=first_bk),
        }

    if frontier_id and str(frontier_id).strip():
        mode = "frontier"
        target_id = str(frontier_id).strip().upper()
        if target_id.isdigit():
            target_id = f"F{target_id}"
        choices = snapshot.frontiers
    elif zone_id and str(zone_id).strip():
        mode = "zone"
        target_id = normalize_zone_id(zone_id)
        choices = snapshot.zones
        if not choices and load_zones is not None:
            choices = load_zones()
    else:
        mode = None

    if mode is not None:
        entry = choices.get(target_id)
        if entry is None:
            return {
                "ok": False, "mode": mode, "reason": f"{mode}_not_found",
                "id": target_id, "available_ids": sorted(choices) if mode == "frontier" else list(choices),
                "world_id": world_id, "session_id": session_id, "keyframes": [],
            }
        gx, gy = resolve_kf_anchor(entry, kf_poses)
        tkf = entry.get("thumb_kf")
        cands = _pose_cands(gx, gy)
        if tkf is not None and all(ki != int(tkf) for _, ki, _ in cands):
            cands.append((9.0, int(tkf), None))
        return {
            "ok": True, "mode": mode, "world_id": world_id, "session_id": session_id,
            "target": {f"{mode}_id": target_id, "goal_xy_m": [round(gx, 2), round(gy, 2)]},
            "keyframes": _diverse_pick(cands, (gx, gy), force_first=None if tkf is None else int(tkf)),
        }

    if x is not None and y is not None:
        tx, ty = float(x), float(y)
        if not (math.isfinite(tx) and math.isfinite(ty)):
            return {"ok": False, "mode": "xy", "reason": "x_y_must_be_finite", "keyframes": []}
        return {
            "ok": True, "mode": "xy", "world_id": world_id, "session_id": session_id,
            "target": {"xy_m": [round(tx, 2), round(ty, 2)], "radius_m": round(rad, 2)},
            "keyframes": _diverse_pick(_pose_cands(tx, ty), (tx, ty)),
        }

    return {"ok": False, "reason": "target_required", "keyframes": []}


def _num_key(entry: dict[str, Any]) -> tuple[int, str]:
    eid = str(entry.get("id") or "")
    if len(eid) >= 2 and eid[1:].isdigit():
        return int(eid[1:]), eid
    return 999, eid


_TAIL_STOPS = frozenset({"a", "an", "the", "and", "or", "with", "of", "in", "on", "to", "by", "at", "for", "from", "near", "along"})


def _clean_lbl(s: Any, max_len: int = 24, *, drop_tail_stop: bool = False) -> str:
    raw = " ".join(str(s or "").strip().split())
    clean = "".join(ch for ch in raw if 32 <= ord(ch) < 127).strip()
    if len(clean) <= max_len:
        return clean
    cut = clean[:max_len]
    if clean[max_len].isalnum() and " " in cut:
        trimmed = cut.rsplit(" ", 1)[0].rstrip(",;:- ")
        if len(trimmed) >= max(4, max_len // 3):
            cut = trimmed
    cut = cut.rstrip(",;:- ")
    if drop_tail_stop:
        words = cut.split()
        while len(words) > 2 and words[-1].rstrip(".,;:").lower() in _TAIL_STOPS:
            words.pop()
        cut = " ".join(words).rstrip(",;:- ")
    return cut.strip()


def _compass_of(rad: float | None) -> str:
    if rad is None:
        return "?"
    deg = math.degrees(rad) % 360.0
    names = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")
    return f"{names[int(math.floor((deg + 22.5) / 45.0)) % 8]}({int(round(math.degrees(rad)))}deg)"


def _static_context(
    world_key: str, free_m2: float, ents: list[dict[str, Any]], z_ordered: list[dict[str, Any]],
    kf_sums_ctx: dict[int, str], past_labels: Sequence[str],
) -> tuple[str, str, list[dict[str, Any]]]:
    """稳定摘要不依赖当前朝向或相对距离，供宿主复用提示词缓存。"""
    free_bucket = int(round(free_m2 / 10.0) * 10)

    major_cnt = sum(1 for e in ents if e.get("tier") != "prop")
    prop_cnt = len(ents) - major_cnt
    ent_tag = f"entities={len(ents)}(major={major_cnt})" if prop_cnt > 0 else f"entities={len(ents)}"
    z_static_parts: list[str] = []
    scene_parts: list[str] = []
    seen_scene: set[str] = set()
    for z in z_ordered:
        zid = "ORG" if z.get("kind") == "origin" else str(z.get("id") or "?")
        z_rz_s = _clean_lbl(z.get("room_zone"), 22)
        z_head = f"{zid}[{z_rz_s}]" if z_rz_s else zid
        z_lms = [lb for lb in (_clean_lbl(x, 24) for x in (z.get("landmarks") or ())) if lb][:3]
        if z_lms:
            picked_lms: list[str] = []
            for lb in z_lms:
                cand = ", ".join(picked_lms + [lb])
                if not picked_lms or len(cand) <= 54:
                    picked_lms.append(lb)
                else:
                    break
            z_desc = ", ".join(picked_lms)
        else:
            near_raw = z.get("near")
            near_base = re.sub(r"\s*\(\d+(?:\.\d+)?m\)\s*$", "", str(near_raw)).strip() if near_raw else ""
            z_desc = (_clean_lbl(near_base, 24) if near_base else "") or ("start" if zid == "ORG" else "open")
        z_static_parts.append(f"{z_head}({z_desc})")
        z_sum_s = _clean_lbl(z.get("summary"), 78, drop_tail_stop=True)
        if z_sum_s and z_sum_s.lower() not in seen_scene and len(scene_parts) < 2:
            seen_scene.add(z_sum_s.lower())
            scene_parts.append(f"{zid}: {z_sum_s}")
    if not scene_parts and kf_sums_ctx:
        latest_k = max(kf_sums_ctx)
        latest_s = _clean_lbl(kf_sums_ctx.get(latest_k), 96, drop_tail_stop=True)
        if latest_s:
            scene_parts.append(latest_s)
    _aff_pri = {"portal": 0, "mirror": 1, "door": 2, "screen": 3, "sit": 4, "interact": 5}
    inter_cands = [
        e for e in ents
        if e.get("tier") != "prop" and isinstance(e.get("affordances"), (list, tuple)) and len(e["affordances"]) > 0
    ]
    inter_cands.sort(key=lambda e: (
        min((_aff_pri.get(str(a), 9) for a in (e.get("affordances") or ())), default=9),
        -len(e.get("kf_ids") or ()),
        str(e.get("entity_id") or ""),
    ))
    interact_parts: list[str] = []
    interact_items: list[dict[str, Any]] = []
    for e in inter_cands[:8]:
        lbl_i = _clean_lbl(e.get("label"), 20) or "?"
        eid_i = str(e.get("entity_id") or "")
        affs_i = [str(a) for a in (e.get("affordances") or ()) if str(a)][:2]
        if affs_i:
            interact_parts.append(f"{lbl_i}[{','.join(affs_i)}]({eid_i})")
            interact_items.append({"id": eid_i, "label": lbl_i, "affordances": affs_i})
    past_clean = sorted({lb for lb in (_clean_lbl(x, 24).lower() for x in past_labels) if lb})[:16]
    static_lines = [
        f"[MAP world={_clean_lbl(world_key, 32)} free~={free_bucket}m2 {ent_tag}]",
    ]
    if z_static_parts:
        static_lines.append("ZONES: " + " | ".join(z_static_parts))
    if interact_parts:
        static_lines.append("INTERACT: " + " | ".join(interact_parts))
    if scene_parts:
        static_lines.append("SCENE: " + " | ".join(scene_parts))
    if past_clean:
        static_lines.append("PAST: " + ", ".join(past_clean))
    static_text = "\n".join(static_lines)
    static_rev = f"{zlib.crc32(static_text.encode('utf-8')) & 0xFFFFFFFF:08x}"
    return static_text, static_rev, interact_items


def _nearby_landmarks(
    ents: list[dict[str, Any]], here: tuple[float, float] | None, theta: float | None,
    near_m: float, near_limit: int,
) -> tuple[list[dict[str, Any]], int, str | None]:
    """优先列出主要地标，附近没有主要地标时再显示道具。"""
    line = None
    near_items: list[dict[str, Any]] = []
    near_props_omitted = 0
    if here is not None and ents:
        rad_n = max(1.0, min(30.0, float(near_m)))
        scored_maj: list[tuple[float, dict[str, Any]]] = []
        scored_prp: list[tuple[float, dict[str, Any]]] = []
        for e in ents:
            cw = e.get("center_map_world")
            if not cw or len(cw) < 2:
                continue
            d = math.hypot(float(cw[0]) - here[0], float(cw[1]) - here[1])
            if d <= rad_n:
                if e.get("tier") != "prop":
                    scored_maj.append((d, e))
                else:
                    scored_prp.append((d, e))
        scored_maj.sort(key=lambda it: (it[0], str(it[1].get("entity_id") or "")))
        scored_prp.sort(key=lambda it: (it[0], str(it[1].get("entity_id") or "")))
        lim_n = max(1, min(20, int(near_limit)))
        chosen = scored_maj[:lim_n] if scored_maj else scored_prp[:lim_n]
        near_props_omitted = len(scored_prp) if scored_maj else max(0, len(scored_prp) - len(chosen))
        by_dir: dict[str, list[str]] = {}
        for d, e in chosen:
            cw = e["center_map_world"]
            d_lbl, b_deg = bearing_label(here, theta, (float(cw[0]), float(cw[1])))
            lbl = _clean_lbl(e.get("label"), 20) or "?"
            eid = str(e.get("entity_id") or "")
            near_items.append({
                "id": eid, "label": lbl, "tier": str(e.get("tier") or "major"),
                "dist_m": round(d, 1), "dir": d_lbl, "bearing_deg": b_deg,
            })
            by_dir.setdefault(d_lbl or "near", []).append(f"{lbl} {d:.1f}m({eid})")
        if by_dir:
            tail_p = f" (+{near_props_omitted} props)" if near_props_omitted > 0 else ""
            line = (f"NEAR(<={rad_n:.0f}m): " + " | ".join(
                f"{sec} {', '.join(vs)}" for sec, vs in by_dir.items()
            ) + tail_p)
    return near_items, near_props_omitted, line


def build_context(
    snapshot: SpatialSnapshot, *, mode: str, last_plan: dict[str, Any],
    active_lm: dict[str, Any] | None, follow_g: dict[str, Any] | None,
    theta: float | None, available: bool, running: bool,
    query: str | None,
    near_m: float, near_limit: int, zone_limit: int, frontier_limit: int,
    past_labels: Sequence[str],
) -> dict[str, Any]:
    """生成面向宿主的空间文本，将稳定的地图摘要与每拍变化的方位分开。"""
    kf_poses, here = snapshot.poses, snapshot.here
    f_choices, z_choices = snapshot.frontiers, snapshot.zones
    mem_st = snapshot.memory_status
    world_id = mem_st.get("world_id") or mem_st.get("world_key")
    world_key = mem_st.get("world_key") or world_id or "unknown"
    session_id = mem_st.get("session_id")

    lp_grid = last_plan.get("grid") if isinstance(last_plan.get("grid"), dict) else {}
    free_m2 = float(lp_grid.get("observed_free_m2") or 0.0)
    sm = snapshot.semantic
    ents = _landmarks(sm)
    kf_sums_ctx = _keyframe_labels(getattr(sm, "keyframe_summaries", None))

    z_ordered = sorted(
        z_choices.values(),
        key=lambda e: (0 if e.get("kind") == "origin" else 1, *_num_key(e)),
    )[: max(1, int(zone_limit)) + 1]
    static_text, static_rev, interact_items = _static_context(
        world_key, free_m2, ents, z_ordered, kf_sums_ctx, past_labels,
    )

    # 下面的动态文本随位姿、目标和当前查询更新。
    mode_s = mode
    if follow_g is not None and follow_g.get("state") not in ("arrived", "lost", "cancelled"):
        mode_s = f"follow->{_clean_lbl(follow_g.get('tag'), 18)}({follow_g.get('state')})"
    elif mode == "goto" and active_lm and active_lm.get("label"):
        mode_s = f"goto->{_clean_lbl(active_lm.get('label'), 20)}"
    pose_s = f"({here[0]:.1f},{here[1]:.1f}) facing={_compass_of(theta)}" if here is not None else "unlocalized"

    zones_rel: list[dict[str, Any]] = []
    closest_zone_s = ""
    for z in z_ordered:
        gx, gy = resolve_kf_anchor(z, kf_poses)
        d_m = round(math.hypot(gx - here[0], gy - here[1]), 1) if here is not None else None
        d_lbl, b_deg = bearing_label(here, theta, (gx, gy)) if here is not None else (None, None)
        zones_rel.append({
            "id": z.get("id"), "kind": z.get("kind"),
            "goal_xy_m": [round(gx, 2), round(gy, 2)],
            "dist_m": d_m, "dir": d_lbl, "bearing_deg": b_deg,
            "near": z.get("near"),
            "room_zone": z.get("room_zone"),
            "landmarks": list(z.get("landmarks") or ()),
            "summary": z.get("summary"),
        })
    if zones_rel and here is not None:
        cz = min((z for z in zones_rel if z["dist_m"] is not None), key=lambda z: z["dist_m"], default=None)
        if cz is not None:
            closest_zone_s = f" | near={cz['id']}({cz['dist_m']:.1f}m)"

    dyn_lines = [f"[NOW] {mode_s} | pose={pose_s}{closest_zone_s} | free={free_m2:.1f}m2"]

    near_items, near_props_omitted, near_line = _nearby_landmarks(ents, here, theta, near_m, near_limit)
    if near_line:
        dyn_lines.append(near_line)

    if zones_rel and here is not None:
        zr_parts = [
            f"{'ORG' if z['kind'] == 'origin' else z['id']} {z['dist_m']:.1f}m {z['dir'] or ''}".strip()
            for z in zones_rel if z["dist_m"] is not None
        ]
        if zr_parts:
            dyn_lines.append("ZONES_REL: " + " | ".join(zr_parts))

    frontiers_rel: list[dict[str, Any]] = []
    f_ordered = sorted(f_choices.values(), key=_num_key)[: max(1, int(frontier_limit))]
    for fr in f_ordered:
        gx, gy = resolve_kf_anchor(fr, kf_poses)
        d_m = round(math.hypot(gx - here[0], gy - here[1]), 1) if here is not None else fr.get("dist_m")
        d_lbl, b_deg = bearing_label(here, theta, (gx, gy)) if here is not None else (fr.get("dir"), fr.get("bearing_deg"))
        frontiers_rel.append({
            "id": fr.get("id"), "goal_xy_m": [round(gx, 2), round(gy, 2)],
            "dist_m": d_m, "dir": d_lbl, "bearing_deg": b_deg, "unk_m2": fr.get("unk_m2"),
        })
    if frontiers_rel and here is not None:
        fr_parts = [
            f"{f['id']} {f['dist_m']:.1f}m {f['dir'] or ''}(unk {f.get('unk_m2', 0)}m2)".strip()
            for f in frontiers_rel if f["dist_m"] is not None
        ]
        if fr_parts:
            dyn_lines.append("FRONTIERS: " + " | ".join(fr_parts))
    elif mode == "done":
        dyn_lines.append("FRONTIERS: none (explored)")

    matched_lm: list[dict[str, Any]] = []
    matched_kf: list[dict[str, Any]] = []
    q_s = str(query or "").strip()
    if q_s and sm is not None:
        try:
            hits = snapshot.query_landmarks(q_s)
            for e in hits[:3]:
                cw = e.get("center_map_world") or []
                d_m = None
                d_lbl = None
                if here is not None and len(cw) >= 2:
                    d_m = round(math.hypot(float(cw[0]) - here[0], float(cw[1]) - here[1]), 1)
                    d_lbl, _ = bearing_label(here, theta, (float(cw[0]), float(cw[1])))
                matched_lm.append({
                    "id": e.get("entity_id"), "label": _clean_lbl(e.get("label"), 24),
                    "tier": str(e.get("tier") or "major"),
                    "affordances": list(e.get("affordances") or ()),
                    "note": _clean_lbl(e.get("note"), 48) or None,
                    "dist_m": d_m, "dir": d_lbl, "best_kf": e.get("best_kf_id"),
                })
            if hits:
                # 文本取前三个实体，关键帧仍从同一批命中的前六个实体中排序。
                matched_kf = recall_keyframes(snapshot, query=q_s, matches=hits)["keyframes"]
        except Exception:  # noqa: BLE001
            pass
    if matched_lm:
        dyn_lines.append(f"MATCH({_clean_lbl(q_s, 18)}): " + " | ".join(
            f"{m['label']}({m['id']}) {m['dist_m']}m {m['dir'] or ''}".strip() for m in matched_lm
        ))

    dynamic_text = "\n".join(dyn_lines)
    return {
        "available": available,
        "running": running,
        "mode": mode,
        "world": world_id,
        "world_key": world_key,
        "session": session_id,
        "static_rev": static_rev,
        "static_text": static_text,
        "dynamic_text": dynamic_text,
        "text": f"{static_text}\n{dynamic_text}",
        "pose": None if here is None else {"xy_m": [round(here[0], 2), round(here[1], 2)],
                                           "theta_rad": None if theta is None else round(theta, 3)},
        "observed_free_m2": round(free_m2, 1),
        "near_landmarks": near_items,
        "near_props_omitted": near_props_omitted,
        "interactive_landmarks": interact_items,
        "zones": zones_rel,
        "frontiers": frontiers_rel,
        "matched_landmarks": matched_lm,
        "matched_keyframes": matched_kf,
    }
