# -*- coding: utf-8 -*-
"""绘制导航栅格和第一人称标注，图像使用 BGR，图例使用 RGB。"""
from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from .nav_grid import FREE, OCC, NavGrid
from .nav_obb import PinholeIntrinsics
from .nav_prior import L_FREE, L_OCC

# ---- 栅格底图图层 ----
# 为什么不加"地面高度"层：在线 mapper 每格只留 7 个数（4 个分带计数 + 3 个矩），
# **没有逐格的地面高度**。要它就得给热路径加累加器（`_kf_base` 每帧多两次 bincount），
# 而本轮改动先走"零热路径"路线。⇒ 现有图层里，深度信息最直接的是 `surface`
# （头顶 obst_top_m 之上那张面的绝对高度）—— 那是天花板/楼板的高度，不是脚下。
_GRID_LAYERS = ("tristate", "prior", "surface", "bands", "clearance")

# 四条高度带（below=地面以下 / lo=2~hi_band / mid / hi）的配色，顺序与
# ``MapperConfig`` 里 hb 的赋值顺序一致（nav_mapping.py:568-574）。
# below 用**冷色**：它代表"地面以下有东西"，是坑的候选，必须一眼能挑出来。
#
# ⚠️ 颜色有**两个口径**，写成一份必错（2026-10-06 修）：
#   * 图里的像素走 ``np 数组 → cv2.imencode`` ⇒ OpenCV 认 **BGR**；
#   * 图例（``_band_layer`` 回给前端的 ``rgb``）走 CSS ``background:rgb(...)`` ⇒ 认 **RGB**。
# 原来只有一份 RGB 意图，被当成 BGR 画进图里 ⇒ "below 冷色"实际显示成红，而且**图例与图不一致**。
# 现在意图只写一份（RGB），画图时取反：改动只此一处。
_BAND_COLORS_RGB = ((60, 60, 255), (40, 190, 255), (60, 210, 90), (40, 70, 240))
_BAND_COLORS = tuple(c[::-1] for c in _BAND_COLORS_RGB)      # BGR，只给 cv2 用

#: ``prior`` 图层的四色。⚠️ **BGR**：整条链是 ``np 数组 → cv2.imencode``，OpenCV 认的是 BGR，
#: 写成 RGB 会把红画成蓝（灰阶色调掩盖了这个坑，彩色的那几层才碰得到）。
#: UI 图例写 ``#rrggbb``（石绿/红/暗绿/暗红），两边必须成对改。
_PRIOR_COLORS = {
    "free": (150, 225, 150),          # #96e196 先验补 free（真写进去了）
    "occ": (60, 60, 225),             # #e13c3c 先验补 障碍
    "free_ignored": (110, 160, 110),  # #6ea06e 先验说 free，但 live 已有证据 ⇒ 没采纳
    "occ_ignored": (50, 50, 130),     # #823232 先验说障碍，但 live 已有证据 ⇒ 没采纳
}


def _ramp_layer(field: np.ndarray, vmax: float, valid, vmin: float, top: float,
                unit: str) -> tuple[np.ndarray, dict[str, Any]]:
    """标量场 → 热力图。范围**固定**（不从数据取分位），这样帧与帧之间颜色可比。

    ⚠️ NaN/Inf 必须在**转 uint8 之前**清掉：``(NaN*255).astype(uint8)`` 在 numpy 里是
    未定义行为（实测会打 ``invalid value encountered in cast`` 警告并写出垃圾像素）。
    做法是先按掩码把无效格压到 ``vmin``，再 clip、再转 —— 这样后面那句
    ``img[~ok] = 灰`` 只是"把无效格显式涂灰"，不再承担修正垃圾的责任。
    """
    f = np.asarray(field, np.float32)
    ok = np.asarray(valid(f), bool)
    safe = np.where(ok, f, np.float32(vmin))
    t = np.clip((safe - vmin) / max(top - vmin, 1e-9), 0, 1)
    img = cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[~ok] = (70, 70, 70)
    return img, {"available": True, "vmin": vmin, "vmax": top, "unit": unit,
                 "data_max": (round(float(np.max(np.where(ok, f, -np.inf))), 3)
                              if ok.any() else None),
                 "valid_cells": int(ok.sum())}


def _occupancy_background(g: np.ndarray) -> np.ndarray:
    img = np.full(g.shape + (3,), 90, np.uint8)
    img[g == FREE] = (170, 170, 170)
    img[g == OCC] = (0, 0, 0)
    return img


def _prior_layer(ng: Any, g: np.ndarray, prior: Any, *, prior_view: Any = None) -> tuple[np.ndarray, dict[str, Any]]:
    """世界先验（P0.3b）在本场会话帧的投影。**只显示，不参与任何判定**。

    配色只说一件事："这些格是先验补的，还是 live 自己看的"——
    亮绿/亮红 = 先验**真写进去了**（当时那格是 unknown，见 ``PriorOverlay.applied_mask``）；
    暗绿/暗红 = 先验有意见但 live 已有证据（或走廊规则挡下）⇒ 没被采纳。
    底图与三态同色，切回 tristate 就能看纯 live，两层对一眼就知道先验补得对不对。
    """
    img = _occupancy_background(g)
    info: dict[str, Any] = {"available": False, "reason": "no_prior"}
    if prior is None:
        info["reason"] = "disabled"
        return img, info
    # 调用方已取过快照时复用同一份 (ovl, pst)，避免 token 与渲染看到两次不同刷新。
    ovl, pst = prior.view() if prior_view is None else prior_view
    if ovl is None:
        info["reason"] = str(pst.get("state") or "no_prior")
        return img, info
    row, col, inb = ovl.cells_of(ng)
    applied = ovl.applied_mask
    if applied is None or len(applied) != len(ovl.labels):
        # 还没跑过 apply_into（正常路径不会发生：compute 先叠加再 build）⇒ 只画位置不置色。
        applied = np.zeros(len(ovl.labels), bool)
    sel = np.flatnonzero(inb)
    rs, cs = row[inb], col[inb]
    lab, app = ovl.labels[inb], applied[inb]
    for is_occ in (False, True):
        want = (lab == (L_OCC if is_occ else L_FREE))
        img[rs[want & app], cs[want & app]] = _PRIOR_COLORS[("occ" if is_occ else "free")]
        img[rs[want & ~app], cs[want & ~app]] = _PRIOR_COLORS[("occ_ignored" if is_occ
                                                               else "free_ignored")]
    info = {"available": True, "cells_in_crop": int(len(sel)),
            "applied_free": int((lab[app] == L_FREE).sum()),
            "applied_occ": int((lab[app] == L_OCC).sum()),
            "not_applied": int((~app).sum()),
            "state": str(pst.get("state") or ""),
            "base_sid": (pst.get("prior") or {}).get("base_sid")}
    return img, info


def _surface_layer(g: np.ndarray, snap: dict[str, Any] | None) -> tuple[np.ndarray, dict[str, Any]]:
    """头顶那张**面**的离地高（仅读建图线程发布的快照）。用 ``surface_grid`` 的均值 —— 注意它系统性偏高约 0.1 m
    （见 ``Docs/建图实测能力边界（2026-10-05）.md` §二），**只用于肉眼找结构，不当米制**。"""
    sg = None if snap is None else snap.get("surface")
    if sg is None:
        return np.full(g.shape + (3,), 90, np.uint8), {"available": False,
                                                      "reason": "hi_bands_disabled"}
    mean_h = sg["mean_h"]
    n = sg["n"]
    if mean_h.shape != g.shape or n.shape != g.shape:
        return np.full(g.shape + (3,), 90, np.uint8), {"available": False,
                                                      "reason": "snapshot_stale"}
    hi = float(snap["hi_band_top_m"])
    img, ramp = _ramp_layer(mean_h, hi, lambda v: np.isfinite(v) & (v > -1.0),
                            0.0, hi, "m")
    img[n <= 0.5] = (60, 60, 60)          # 没观测到面
    ramp.update({"available": True, "field": "surface_mean_h", "above_m": float(snap["obst_top_m"])})
    return img, ramp


def _band_layer(g: np.ndarray, snap: dict[str, Any] | None) -> tuple[np.ndarray, dict[str, Any]]:
    """四条高度带里点数最多的那条（仅读建图线程发布的快照）。**不替上层下"这是障碍还是楼板"的结论** ——
    那个要带内高度聚类（``surface_counts`` docstring 原话），尚未做。"""
    bg = None if snap is None else snap.get("bands")
    if bg is None:
        return np.full(g.shape + (3,), 90, np.uint8), {"available": False,
                                                      "reason": "hi_bands_disabled"}
    if bg.ndim != 3 or bg.shape[1:] != g.shape:
        return np.full(g.shape + (3,), 90, np.uint8), {"available": False,
                                                      "reason": "snapshot_stale"}
    dom = np.argmax(bg, axis=0)
    any_pts = bg.max(axis=0) > 0.5
    img = np.full(g.shape + (3,), 55, np.uint8)
    for i, col in enumerate(_BAND_COLORS):
        img[(dom == i) & any_pts] = col
    edges = snap.get("edges_m") or ()
    return img, {"available": True, "field": "dominant_height_band",
                 # ⚠️ 图例要用 **RGB**（前端写 background:rgb(...)），图里要用 BGR ——
                 # 同一份意图导出两套，见 _BAND_COLORS_RGB 的注释。
                 "bands": [{"name": n, "rgb": list(c)}
                           for n, c in zip(("below", "lo", "mid", "hi"), _BAND_COLORS_RGB)],
                 "edges_m": [float(v) for v in edges]}


def render_grid_layer(
    ng: Any, layer: str, *, prior: Any, layer_snap: dict[str, Any] | None,
    prior_view: Any = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """用同一次发布的栅格和高度快照生成底图，不修改输入数组。"""
    g = ng.grid
    if layer == "tristate":
        img = _occupancy_background(g)
        img[ng.center] = (255, 255, 255)
        ramp: dict[str, Any] = {}
    elif layer == "prior":
        img, ramp = _prior_layer(ng, g, prior, prior_view=prior_view)
    elif layer == "surface":
        img, ramp = _surface_layer(g, layer_snap)
    elif layer == "bands":
        img, ramp = _band_layer(g, layer_snap)
    elif layer == "clearance":
        img, ramp = _ramp_layer(ng.clearance, float(np.nanmax(ng.clearance) or 0.0),
                                lambda v: np.isfinite(v), 0.0, 1.0, "m")
        img[~ng.center] = (90, 90, 90)
    else:
        raise ValueError(f"layer 只能是 {_GRID_LAYERS}，收到 {layer!r}")
    return img, ramp


def _render_annotated_grid(
    semantic: Any,
    base_bgr: np.ndarray,
    ng: Any,
    est: dict[str, Any],
    contract: Any,
    goal: tuple[float, float] | None,
    walked_snap: tuple[np.ndarray, ...],
    frontiers_list: list[dict[str, Any]],
    rev: int,
    zones_list: Sequence[dict[str, Any]] = (),
) -> tuple[np.ndarray, int]:
    """在 2D 栅格底图上放大并叠加多模态 LLM 可读标注（2 m 格网、朝向箭头、轨迹、地标、F1..Fk 前沿）。"""
    H, W = base_bgr.shape[:2]
    scale = max(2, min(4, int(math.ceil(720.0 / max(H, W, 1)))))
    up = cv2.resize(base_bgr, (W * scale, H * scale), interpolation=cv2.INTER_NEAREST)
    pad_t, pad_b, pad_l, pad_r = 24, 26, 44, 16
    canvas = np.full((H * scale + pad_t + pad_b, W * scale + pad_l + pad_r, 3), (36, 36, 40), np.uint8)
    canvas[pad_t:pad_t + H * scale, pad_l:pad_l + W * scale] = up
    cH, cW = canvas.shape[:2]

    m = ng.meta
    cw = max(float(m.cell_world_m), 1e-6)
    ox_w = float(m.origin_xy_m[0]) * float(m.world_scale)
    oy_w = float(m.origin_xy_m[1]) * float(m.world_scale)

    def w2px(wx: float, wy: float) -> tuple[int, int]:
        cf = (wx - ox_w) / cw
        rf = H - (wy - oy_w) / cw
        return pad_l + int(round(cf * scale)), pad_t + int(round(rf * scale))

    # 2 m 世界米格网线（半透明）+ 边缘刻度
    overlay = canvas.copy()
    x_lo, x_hi = ox_w, ox_w + W * cw
    y_lo, y_hi = oy_w, oy_w + H * cw
    step_m = 2.0
    font = cv2.FONT_HERSHEY_SIMPLEX
    gx0 = math.ceil(x_lo / step_m) * step_m
    gx = gx0
    while gx <= x_hi + 1e-6:
        px, _ = w2px(gx, y_lo)
        if pad_l <= px <= pad_l + W * scale:
            cv2.line(overlay, (px, pad_t), (px, pad_t + H * scale), (125, 130, 140), 1)
            if int(round(gx)) % 4 == 0 or (x_hi - x_lo) <= 16.0:
                cv2.putText(canvas, f"{int(round(gx))}", (max(2, px - 10), pad_t - 6),
                            font, 0.36, (210, 210, 215), 1, cv2.LINE_AA)
        gx += step_m
    gy = math.ceil(y_lo / step_m) * step_m
    while gy <= y_hi + 1e-6:
        _, py = w2px(x_lo, gy)
        if pad_t <= py <= pad_t + H * scale:
            cv2.line(overlay, (pad_l, py), (pad_l + W * scale, py), (125, 130, 140), 1)
            if int(round(gy)) % 4 == 0 or (y_hi - y_lo) <= 16.0:
                cv2.putText(canvas, f"{int(round(gy))}", (4, min(cH - pad_b, py + 4)),
                            font, 0.36, (210, 210, 215), 1, cv2.LINE_AA)
        gy += step_m
    cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0.0, canvas)
    cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + W * scale - 1, pad_t + H * scale - 1), (110, 110, 120), 1)

    # 走过轨迹（青色）与当前 A* 路径（亮蓝橙）
    for poly in walked_snap:
        if poly.ndim == 2 and len(poly) >= 2:
            pts = np.array([w2px(float(p[0]), float(p[1])) for p in poly], np.int32)
            cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, (220, 175, 60), 2, cv2.LINE_AA)
    if contract is not None and contract.accepted and len(contract.waypoints_xy_m) >= 2:
        pts = np.array([w2px(float(p[0]), float(p[1])) for p in contract.waypoints_xy_m], np.int32)
        cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, (255, 130, 0), 2, cv2.LINE_AA)

    placed: list[tuple[int, int, int, int]] = []

    def _overlaps(box: tuple[int, int, int, int]) -> bool:
        x0, y0, x1, y1 = box
        return any(not (x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1) for bx0, by0, bx1, by1 in placed)

    def _draw_pill(cx: int, cy: int, text: str, bg: tuple[int, int, int],
                   fg: tuple[int, int, int] = (255, 255, 255), fscale: float = 0.42,
                   thick: int = 1, force: bool = False) -> bool:
        (tw, th), _ = cv2.getTextSize(text, font, fscale, thick)
        bx0 = max(pad_l + 1, min(cW - pad_r - tw - 7, cx - tw // 2 - 3))
        by0 = max(pad_t + 1, min(cH - pad_b - th - 7, cy - th // 2 - 3))
        box = (bx0, by0, bx0 + tw + 6, by0 + th + 6)
        if not force and _overlaps(box):
            return False
        cv2.rectangle(canvas, (box[0], box[1]), (box[2], box[3]), bg, -1)
        cv2.rectangle(canvas, (box[0], box[1]), (box[2], box[3]), (245, 245, 245), 1)
        cv2.putText(canvas, text, (bx0 + 3, by0 + th + 2), font, fscale, fg, thick, cv2.LINE_AA)
        placed.append(box)
        return True

    # 编号大前沿 F1..Fk（最高优先级，强制绘制避免被地标遮挡）
    for fr in frontiers_list:
        px, py = w2px(float(fr["goal_xy_m"][0]), float(fr["goal_xy_m"][1]))
        cv2.circle(canvas, (px, py), 7, (0, 120, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 7, (255, 255, 255), 1, cv2.LINE_AA)
        _draw_pill(px, py - 16, str(fr["id"]), (0, 95, 220), (255, 255, 255), fscale=0.50, thick=1, force=True)

    # 出生点 ORG 与已探空旷区中心 Z1..Zk（菱形标记；优先四向避重，绝不遮挡 F1..Fk）
    for zn in zones_list:
        px, py = w2px(float(zn["goal_xy_m"][0]), float(zn["goal_xy_m"][1]))
        is_org = zn.get("kind") == "origin"
        diam = np.array([[px, py - 7], [px + 7, py], [px, py + 7], [px - 7, py]], np.int32)
        fill = (180, 60, 180) if is_org else (150, 145, 20)
        cv2.fillPoly(canvas, [diam], fill, cv2.LINE_AA)
        cv2.polylines(canvas, [diam], True, (255, 255, 255), 1, cv2.LINE_AA)
        tag = "ORG" if is_org else str(zn["id"])
        for ox_p, oy_p in ((0, 16), (0, -16), (26, 0), (-26, 0)):
            if _draw_pill(px + ox_p, py + oy_p, tag, fill, (255, 255, 255), fscale=0.44, thick=1, force=False):
                break
        else:
            if is_org:
                _draw_pill(px, py - 16, tag, fill, (255, 255, 255), fscale=0.44, thick=1, force=True)

    # Top 16 地面语义地标（带标签避重）
    sm = semantic
    if sm is not None:
        try:
            ents = list(sm.list_landmarks(include_neighbors=False, include_overhead=False) or ())
            ents.sort(key=lambda e: (0 if e.get("tier") != "prop" else 1, -len(e.get("kf_ids") or ()), str(e.get("entity_id") or "")))
            for e in ents[:16]:
                fp = e.get("footprint_map_world")
                if isinstance(fp, (list, tuple)) and len(fp) >= 3:
                    fpts = np.array([w2px(float(p[0]), float(p[1])) for p in fp], np.int32)
                    cv2.polylines(canvas, [fpts.reshape(-1, 1, 2)], True, (70, 165, 230), 1, cv2.LINE_AA)
                cw_pt = e.get("center_map_world")
                if not cw_pt or len(cw_pt) < 2:
                    continue
                lx, ly = w2px(float(cw_pt[0]), float(cw_pt[1]))
                raw_lbl = str(e.get("label") or "")
                lbl = "".join(ch for ch in raw_lbl if 32 <= ord(ch) < 127).strip()[:22]
                if lbl:
                    _draw_pill(lx, ly, lbl, (55, 70, 85), (235, 240, 245), fscale=0.40, thick=1, force=False)
        except Exception:  # noqa: BLE001
            pass

    # 当前目标（绿点）与机器人位姿 + 朝向箭头（红点 + 黄箭头）
    if goal is not None:
        px, py = w2px(float(goal[0]), float(goal[1]))
        cv2.circle(canvas, (px, py), 6, (0, 210, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 6, (255, 255, 255), 1, cv2.LINE_AA)
    if est.get("state") == "localized" and est.get("xy") is not None:
        rx, ry = w2px(float(est["xy"][0]), float(est["xy"][1]))
        th_raw = est.get("theta")
        if th_raw is not None and math.isfinite(float(th_raw)):
            th = float(th_raw)
            ax = rx + int(round(math.cos(th) * 26.0))
            ay = ry - int(round(math.sin(th) * 26.0))
            cv2.arrowedLine(canvas, (rx, ry), (ax, ay), (20, 20, 20), 4, cv2.LINE_AA, tipLength=0.35)
            cv2.arrowedLine(canvas, (rx, ry), (ax, ay), (0, 210, 255), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.circle(canvas, (rx, ry), 7, (0, 0, 235), -1, cv2.LINE_AA)
        cv2.circle(canvas, (rx, ry), 7, (255, 255, 255), 2, cv2.LINE_AA)

    # 底部图例（含方向与单位说明，避免与顶部 x 刻度重叠；窄竖图按画布宽缩字号并按实测字宽微调防裁切）
    legend = f"Red+Arrow=You  Green=Goal  F1..Fk=Frontiers(rev {rev})  ORG/Z1..Zk=Zones  Cyan=Walked  Grid=2m  |  N(+y) E(+x) unit:m"
    avail_w = max(40, cW - 16)

    def _fit_legend(txt: str) -> tuple[float, int]:
        (w0, _), _ = cv2.getTextSize(txt, font, 0.39, 1)
        sc = 0.39 if w0 <= avail_w else max(0.24, 0.39 * avail_w / max(w0, 1))
        wt = cv2.getTextSize(txt, font, sc, 1)[0][0]
        while sc > 0.24 and wt > avail_w:
            sc = max(0.24, round(sc - 0.01, 3))
            wt = cv2.getTextSize(txt, font, sc, 1)[0][0]
        return sc, wt

    lscale, ltw = _fit_legend(legend)
    if ltw > avail_w:
        legend = f"Red=You Green=Goal F#=Frontier(r{rev}) ORG/Z#=Zone Grid=2m N(+y) E(+x) m"
        lscale, _ = _fit_legend(legend)
    cv2.putText(canvas, legend, (8, cH - 8), font, lscale, (225, 230, 235), 1, cv2.LINE_AA)
    return canvas, scale


@dataclass(frozen=True, slots=True)
class GridAnnotations:
    """前沿和区域必须分别携带构建列表时的版本。"""

    frontiers: list[dict[str, Any]]
    frontier_revision: int
    zones: list[dict[str, Any]]
    zone_revision: int


def encode_grid_view(
    img: np.ndarray, ng: Any, layer: str, ramp: dict[str, Any], est: dict[str, Any],
    *, contract: Any, goal: tuple[float, float] | None, walked_snap: tuple[np.ndarray, ...],
    annotations: GridAnnotations | None, semantic: Any,
) -> dict[str, Any] | None:
    """在独立底图上叠加路径与目标，编码 PNG 并返回图层坐标及可选标注。"""
    # 元数据对应锁内生成的原始底图，不能从放大后的标注画布推算行列。
    rows, cols = img.shape[:2]
    if annotations is not None:
        img, ann_scale = _render_annotated_grid(
            semantic, img, ng, est, contract, goal, walked_snap, annotations.frontiers,
            annotations.frontier_revision, zones_list=annotations.zones,
        )
    else:
        if contract is not None and contract.accepted and len(contract.waypoints_xy_m) >= 2:
            pts = np.array([ng.to_cell(p)[::-1] for p in contract.waypoints_xy_m], np.int32)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (255, 120, 0), 1)
        if goal is not None:
            r, cc = ng.to_cell(goal)
            cv2.circle(img, (cc, r), 2, (0, 200, 0), -1)
        if est.get("state") == "localized":
            r, cc = ng.to_cell(est["xy"])
            cv2.circle(img, (cc, r), 2, (0, 0, 255), -1)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return None
    m = ng.meta
    out_view: dict[str, Any] = {
        "png_base64": base64.b64encode(buf.tobytes()).decode("ascii"),
        "rows": int(rows), "cols": int(cols),
        "layer": layer, "ramp": ramp,
        # 列 c、行 r 的格中心：x = (ox + (c+0.5)·res)·s，y = (oy + (rows−1−r+0.5)·res)·s
        "origin_xy_track_m": [float(m.origin_xy_m[0]), float(m.origin_xy_m[1])],
        "resolution_track_m": float(m.resolution_m), "world_scale": float(m.world_scale),
        "frame": "nav_map_xy_world_m",
    }
    if annotations is not None:
        out_view["annotated"] = True
        out_view["scale"] = ann_scale
        out_view["image_size"] = [int(img.shape[1]), int(img.shape[0])]
        out_view["frontiers"] = annotations.frontiers
        out_view["frontier_revision"] = annotations.frontier_revision
        out_view["zones"] = annotations.zones
        out_view["zone_revision"] = annotations.zone_revision
    return out_view


def draw_first_person_landmarks(
    bgr_img: np.ndarray, landmarks: Sequence[dict[str, Any]], *,
    intrinsics: tuple[float, float, float, int, int] | None, max_width: int,
    here: tuple[float, float] | None, theta: float | None, cam_z_w: float, ng_snap: NavGrid | None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """在底图副本上投影未被墙遮挡的地标，按距离和可交互性排布互不重叠的编号。"""
    h0, w0 = int(bgr_img.shape[0]), int(bgr_img.shape[1])
    mw = max(240, min(1280, int(max_width)))
    if w0 > mw:
        scale = mw / float(w0)
        img = cv2.resize(bgr_img, (mw, max(32, int(round(h0 * scale)))), interpolation=cv2.INTER_AREA)
    else:
        img = bgr_img.copy()
    H, W = int(img.shape[0]), int(img.shape[1])
    marks: list[dict[str, Any]] = []
    if here is None or theta is None or not landmarks:
        return img, marks
    if intrinsics is not None and intrinsics[3] > 0 and intrinsics[4] > 0 and intrinsics[0] > 1.0:
        fx0, cx0, cy0, ws0, hs0 = intrinsics
        camera = PinholeIntrinsics(ws0, hs0, fx0, fx0, cx0, cy0).scaled(W, H)
        fx, fy, cx, cy = camera.fx, camera.fy, camera.cx, camera.cy
    else:
        fx = (W * 0.5) / math.tan(math.radians(102.45 * 0.5))
        fy = fx
        cx, cy = W * 0.5, H * 0.5

    def _los_clear(origin_xy: tuple[float, float], target_xy: tuple[float, float], dist_m: float) -> bool:
        if ng_snap is None or not hasattr(ng_snap, "grid") or not hasattr(ng_snap, "to_cell") or not hasattr(ng_snap, "inside"):
            return True
        end_d = dist_m - 0.55
        if end_d <= 0.40:
            return True
        g_arr = ng_snap.grid
        ux = (target_xy[0] - origin_xy[0]) / max(dist_m, 1e-6)
        uy = (target_xy[1] - origin_xy[1]) / max(dist_m, 1e-6)
        occ_run = 0
        d = 0.35
        while d <= end_d:
            rc = ng_snap.to_cell((origin_xy[0] + ux * d, origin_xy[1] + uy * d))
            if ng_snap.inside(rc) and int(g_arr[rc[0], rc[1]]) == OCC:
                occ_run += 1
                if occ_run >= 2:
                    return False
            else:
                occ_run = 0
            d += 0.15
        return True

    ct, st_v = math.cos(theta), math.sin(theta)
    proj_cands: list[tuple[float, int, int, float, dict[str, Any]]] = []
    for e in landmarks:
        cw = e.get("center_map_world")
        if not cw or len(cw) < 2:
            continue
        ex, ey = float(cw[0]), float(cw[1])
        ez = float(cw[2]) if len(cw) >= 3 else -0.3
        dx_w, dy_w = ex - here[0], ey - here[1]
        xc = ct * dx_w + st_v * dy_w
        yc = -st_v * dx_w + ct * dy_w
        zc = ez - cam_z_w
        if xc < 0.45 or xc > 7.5:
            continue
        dist_m = math.hypot(dx_w, dy_w)
        if not _los_clear(here, (ex, ey), dist_m):
            continue
        u = int(round(fx * (-yc / xc) + cx))
        v = int(round(fy * (-zc / xc) + cy))
        if 16 <= u <= (W - 16) and 18 <= v <= (H - 34):
            has_aff = 1 if (e.get("affordances") or ()) else 0
            score = dist_m - 1.2 * has_aff
            proj_cands.append((score, u, v, dist_m, e))
    proj_cands.sort(key=lambda it: (it[0], str(it[4].get("entity_id") or "")))
    placed_anchors: list[tuple[int, int]] = []
    placed_pills: list[tuple[int, int, int, int]] = []

    def _pill_hits(rect: tuple[int, int, int, int]) -> bool:
        rx1, ry1, rx2, ry2 = rect
        for px1, py1, px2, py2 in placed_pills:
            if rx1 < px2 + 3 and rx2 + 3 > px1 and ry1 < py2 + 3 and ry2 + 3 > py1:
                return True
        return False

    for _sc, u, v, dist_m, e in proj_cands:
        if len(marks) >= 10:
            break
        if any(abs(u - pu) < 14 and abs(v - pv) < 14 for pu, pv in placed_anchors):
            continue
        mid = f"#{len(marks) + 1}"
        affs = [str(a) for a in (e.get("affordances") or ())][:2]
        lbl = " ".join(str(e.get("label") or "?").split())[:18]
        aff_s = f"({','.join(affs)})" if affs else ""
        tag_txt = f"{mid} {lbl} {dist_m:.1f}m{aff_s}"
        (tw, th_t), _ = cv2.getTextSize(tag_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        pw, ph = tw + 6, th_t + 6
        bx1 = max(2, min(W - pw - 2, u - pw // 2))
        cand_ys = (v - ph - 8, v + 8, v - 2 * ph - 14, v + ph + 14)
        chosen_rect: tuple[int, int, int, int] | None = None
        for cy1 in cand_ys:
            if cy1 < 2 or (cy1 + ph) > (H - 30):
                continue
            rect = (bx1, cy1, bx1 + pw, cy1 + ph)
            if not _pill_hits(rect):
                chosen_rect = rect
                break
        if chosen_rect is None:
            continue
        placed_anchors.append((u, v))
        placed_pills.append(chosen_rect)
        bx1, by1, bx2, by2 = chosen_rect
        rec_m = {
            "mark": mid,
            "entity_id": str(e.get("entity_id") or ""),
            "label": lbl,
            "dist_m": round(dist_m, 1),
            "affordances": affs,
            "px": [u, v],
            "pill_box": [bx1, by1, bx2, by2],
        }
        marks.append(rec_m)
        col = (245, 220, 60) if affs else (70, 200, 255)  # BGR: cyan-ish / amber
        if by2 < v - 10 or by1 > v + 10:
            anchor_edge_y = by2 if by2 < v else by1
            cv2.line(img, (u, v), (max(bx1 + 4, min(bx2 - 4, u)), anchor_edge_y), col, 1, cv2.LINE_AA)
        cv2.circle(img, (u, v), 5, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(img, (u, v), 3, col, -1, cv2.LINE_AA)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), (20, 20, 20), -1)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), col, 1)
        cv2.putText(img, tag_txt, (bx1 + 3, by1 + th_t + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
    return img, marks


def encode_first_person_view(
    img: np.ndarray, marks: list[dict[str, Any]], *, players: Sequence[dict[str, Any]],
    clearance: tuple[float, float, float], mode: str, frontier_hint: str | None, jpeg_quality: int,
) -> dict[str, Any]:
    """在地标图上画玩家框和底栏，编码成功后才返回对应的编号列表。"""
    H, W = img.shape[:2]
    # 叠加可见真人框（绿框）
    vis_p_out: list[dict[str, Any]] = []
    for idx_p, p in enumerate(players or (), 1):
        if not isinstance(p, dict):
            continue
        bx = p.get("bbox")
        if isinstance(bx, (list, tuple)) and len(bx) >= 4:
            x1 = max(0, min(W - 1, int(round(float(bx[0]) * W))))
            y1 = max(0, min(H - 1, int(round(float(bx[1]) * H))))
            x2 = max(x1 + 1, min(W - 1, int(round(float(bx[2]) * W))))
            y2 = max(y1 + 1, min(H - 1, int(round(float(bx[3]) * H))))
            cv2.rectangle(img, (x1, y1), (x2, y2), (80, 235, 110), 2)
            d_s = f" {p['dist_m']:.1f}m" if isinstance(p.get("dist_m"), (int, float)) else ""
            ptxt = f"P{idx_p} {str(p.get('tag') or 'player')[:14]}{d_s}"
            (tw, th_t), _ = cv2.getTextSize(ptxt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ty1 = max(2, y1 - th_t - 6)
            cv2.rectangle(img, (x1, ty1), (min(W - 1, x1 + tw + 6), ty1 + th_t + 5), (20, 45, 25), -1)
            cv2.putText(img, ptxt, (x1 + 3, ty1 + th_t + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 140), 1, cv2.LINE_AA)
        vis_p_out.append({k: v for k, v in p.items() if k != "bbox"})

    # 底栏 26px 3D 余隙与最近前沿方向 HUD
    bar_h = 26
    cv2.rectangle(img, (0, H - bar_h), (W, H), (18, 20, 24), -1)
    dc, dl, dr = (float(clearance[0]), float(clearance[1]), float(clearance[2]))
    c_txt = f"L:{dl:.1f}m  C:{dc:.1f}m  R:{dr:.1f}m" if dc < 9.0 else "L:?  C:?  R:?"
    c_col = (90, 230, 120) if dc >= 1.4 else ((80, 200, 255) if dc >= 0.85 else (80, 95, 255))
    cv2.putText(img, c_txt, (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, c_col, 1, cv2.LINE_AA)
    r_txt = f"mode={mode}"
    if frontier_hint:
        r_txt += f" | {frontier_hint}"
    (rw, _), _ = cv2.getTextSize(r_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
    cv2.putText(img, r_txt, (max(190, W - rw - 8), H - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (215, 220, 230), 1, cv2.LINE_AA)

    quality = max(50, min(95, int(jpeg_quality)))
    try:
        ok_enc, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    except cv2.error:
        return {"ok": False, "available": False, "reason": "jpeg_encode_failed"}
    if not ok_enc:
        return {"ok": False, "available": False, "reason": "jpeg_encode_failed"}
    return {
        "ok": True,
        "available": True,
        "image_size": [W, H],
        "jpeg_bytes": buf.tobytes(),
        "marks": marks,
        "players": vis_p_out,
        "clearance_m": [round(dc, 2), round(dl, 2), round(dr, 2)] if dc < 9.0 else None,
    }
