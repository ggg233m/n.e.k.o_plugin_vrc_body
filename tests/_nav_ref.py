# -*- coding: utf-8 -*-
"""纯 Python 参考真值实现（仅用于测试校验 Rust 必选内核的数值一致性，不进入生产代码）。"""
from __future__ import annotations

import heapq
import math
from typing import Any, Sequence

import numpy as np

_SQRT2 = math.sqrt(2.0)
_DIRS8_SORTED: tuple[tuple[int, int, float], ...] = (
    (-1, -1, _SQRT2), (-1, 0, 1.0), (-1, 1, _SQRT2),
    (0, -1, 1.0), (0, 1, 1.0),
    (1, -1, _SQRT2), (1, 0, 1.0), (1, 1, _SQRT2),
)
_DIRS8_WEIGHTS = np.array([d[2] for d in _DIRS8_SORTED], dtype=np.float64)
_POPCOUNT16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)


def build_grid_csr_topology(
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """为二维布尔掩码构建行内升序的 8 邻域 CSR 拓扑（供 CSR Dijkstra 对照测试使用）。"""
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


def geodesic_heapq(mask: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """纯 Python 8 邻域 Dijkstra 参考真值。"""
    dist = np.full(mask.shape, np.inf, np.float32)
    dist[start] = 0.0
    pq = [(0.0, start)]
    h, w = mask.shape
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        for dr, dc, step in _DIRS8_SORTED:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and mask[rr, cc] and d + step < dist[rr, cc]:
                dist[rr, cc] = d + step
                heapq.heappush(pq, (d + step, (rr, cc)))
    return dist


def astar_heapq(
    cost_2d: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]] | None:
    """纯 Python 8 邻域 A* 参考真值（支持 cost[start]==inf 时强制向外展开）。"""
    if start == goal:
        return [start]
    h, w = cost_2d.shape
    cost = np.asarray(cost_2d, dtype=np.float64).ravel()
    si, ti = start[0] * w + start[1], goal[0] * w + goal[1]
    if not math.isfinite(float(cost[ti])):
        return None
    g = np.full(h * w, np.inf)
    prev = np.full(h * w, -1, np.int64)
    g[si] = 0.0
    pq = [(0.0, si)]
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
        for dr, dc, step in _DIRS8_SORTED:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w):
                continue
            ni = nr * w + nc
            if closed[ni] or not math.isfinite(cost[ni]):
                continue
            ng = g[cur] + step * cost[ni]
            if ng < g[ni]:
                g[ni], prev[ni] = ng, cur
                heapq.heappush(pq, (ng + math.hypot(nr - goal[0], nc - goal[1]), ni))
    return None


def _unique_sorted_triples(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按 (x, y, z) 字典序稳定去重（不依赖稠密包围盒，支持超大稀疏坐标）。"""
    if len(v) == 0:
        return v, np.zeros(0, dtype=np.intp)
    order = np.lexsort((v[:, 2], v[:, 1], v[:, 0]))
    vs = v[order]
    keep = np.ones(len(vs), dtype=bool)
    if len(vs) > 1:
        keep[1:] = np.any(vs[1:] != vs[:-1], axis=1)
    first = order[keep]
    return vs[keep], first


def ray_voxels_py(
    rxy: np.ndarray,
    h: np.ndarray,
    t: np.ndarray,
    cam_h: float,
    cfg: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """``_ray_voxels`` 纯 Python 参考真值（与 Rust 浮点输入口径一致：先转 float32 再升 float64）。"""
    res, tol, top, zb = float(cfg.res_m), float(cfg.ground_tol_m), float(cfg.obst_top_m), float(cfg.ray_z_m)
    empty = np.zeros((0, 3), np.int64)
    if not len(rxy):
        return empty, empty
    rxy64 = np.asarray(rxy, dtype=np.float32).astype(np.float64)
    h64 = np.asarray(h, dtype=np.float32).astype(np.float64)
    tx, ty = float(t[0]), float(t[1])

    def _cells(xy: np.ndarray, hh: np.ndarray) -> np.ndarray:
        out = np.empty((len(xy), 3), np.int64)
        out[:, 0] = np.floor((xy[:, 0] + tx) / res)
        out[:, 1] = np.floor((xy[:, 1] + ty) / res)
        out[:, 2] = np.floor((hh - tol) / zb)
        return out

    o = (h64 > tol) & (h64 < top)
    hits = _unique_sorted_triples(_cells(rxy64[o], h64[o]))[0] if o.any() else empty
    sel = (h64 >= -tol) & (h64 < top)
    if not sel.any():
        return hits, empty
    exy, eh = rxy64[sel], h64[sel]
    q = np.empty((len(exy), 3), np.int64)
    q[:, 0] = np.floor(exy[:, 0] / 0.1)
    q[:, 1] = np.floor(exy[:, 1] / 0.1)
    q[:, 2] = np.floor(eh / 0.1)
    _, first = _unique_sorted_triples(q)
    exy, eh = exy[first], eh[first]
    r = np.hypot(exy[:, 0], exy[:, 1])
    n = np.maximum(0, np.floor((r - float(cfg.ray_stop_m)) / float(cfg.ray_step_m)).astype(np.int64))
    total_n = int(n.sum())
    if not total_n:
        return hits, empty
    idx = np.repeat(np.arange(len(r), dtype=np.int32), n)
    j = np.arange(total_n, dtype=np.int64) - np.repeat(np.cumsum(n) - n, n) + 1
    f = j * float(cfg.ray_step_m) / r[idx]
    sh = float(cam_h) + f * (eh[idx] - float(cam_h))
    ok = (sh > tol) & (sh < top)
    if not ok.any():
        return hits, empty
    idx_ok, f_ok, sh_ok = idx[ok], f[ok], sh[ok]
    raw_miss = np.empty((len(idx_ok), 3), np.int64)
    raw_miss[:, 0] = np.floor((exy[idx_ok, 0] * f_ok + tx) / res)
    raw_miss[:, 1] = np.floor((exy[idx_ok, 1] * f_ok + ty) / res)
    raw_miss[:, 2] = np.floor((sh_ok - tol) / zb)
    miss, _ = _unique_sorted_triples(raw_miss)
    if len(hits) and len(miss):
        hit_set = {tuple(row) for row in hits.tolist()}
        keep = [tuple(row) not in hit_set for row in miss.tolist()]
        miss = miss[np.asarray(keep, dtype=bool)]
    return hits, miss


def ray_veto_py(
    acc_o: np.ndarray,
    ray_hit: np.ndarray,
    ray_mis: np.ndarray,
    walk_line: np.ndarray | None,
    min_pts_thr: float,
    ray_beta: float,
    ray_walk_w: float,
) -> np.ndarray:
    """``nav_native.ray_veto`` 纯 Python 参考真值。"""
    h, w = acc_o.shape
    veto = np.zeros((h, w), dtype=bool)
    cand = np.flatnonzero(acc_o.reshape(-1) > min_pts_thr)
    if not len(cand):
        return veto
    walk_votes = (
        walk_line.reshape(-1)[cand].astype(np.float32) * np.float32(ray_walk_w)
        if walk_line is not None else None
    )
    has_hit = np.zeros(len(cand), dtype=bool)
    survives = np.zeros(len(cand), dtype=bool)
    for hits, misses in zip(ray_hit, ray_mis):
        hit = hits.reshape(-1)[cand].astype(np.float32)
        pos = hit > 0.0
        if not pos.any():
            continue
        has_hit[pos] = True
        mis = misses.reshape(-1)[cand][pos].astype(np.float32)
        if walk_votes is not None:
            mis = mis + walk_votes[pos]
        survives[pos] |= mis < np.float32(ray_beta) * hit[pos]
    veto.reshape(-1)[cand] = has_hit & ~survives
    return veto


def scatter_acc_py(
    acc: np.ndarray,
    x0: int,
    y0: int,
    ix_list: Sequence[np.ndarray],
    iy_list: Sequence[np.ndarray],
    val_list: Sequence[np.ndarray] | None,
    sx_list: Sequence[int],
    sy_list: Sequence[int],
    signs: Sequence[float],
    val_kind: int,
) -> np.ndarray:
    """``nav_native.scatter_acc`` 纯 Python 参考真值。"""
    out = acc.copy()
    for i in range(len(ix_list)):
        ix = ix_list[i].astype(np.int64) + int(sx_list[i]) - int(x0)
        iy = iy_list[i].astype(np.int64) + int(sy_list[i]) - int(y0)
        sg = float(signs[i])
        if val_kind == 0:
            np.add.at(out, (iy, ix), sg)
        else:
            assert val_list is not None
            np.add.at(out, (iy, ix), val_list[i].astype(np.float64) * sg)
    return out


def scatter_ray_py(
    acc: np.ndarray,
    arrays: Sequence[np.ndarray],
    offsets: Sequence[int],
    signs: Sequence[int],
) -> np.ndarray:
    """``nav_native.scatter_ray`` 纯 Python 参考真值。"""
    out = acc.copy()
    flat = out.reshape(-1)
    for arr, off, sg in zip(arrays, offsets, signs):
        np.add.at(flat, arr.astype(np.int64) + int(off), np.int32(sg))
    return out


def bow_transform_py(vocab: Any, des: np.ndarray) -> np.ndarray:
    """``BowVocabulary.transform`` 纯 NumPy 查表参考真值。"""
    des_u8 = np.ascontiguousarray(des, dtype=np.uint8)
    if len(des_u8) == 0:
        return np.zeros(0, np.int64)
    a = des_u8.view(np.uint64)
    node = np.zeros(len(a), np.int64)
    for c in vocab._packed():
        x = np.ascontiguousarray(a[:, None, :] ^ c[node])
        d = _POPCOUNT16[x.view(np.uint16)].sum(-1, dtype=np.uint16)
        node = node * vocab.branching + d.argmin(1)
    return node
