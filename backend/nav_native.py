"""导航热路径的必选 Rust 原生内核（通过 ctypes CDLL 调用自动释放 GIL）。

查找顺序：优先在 ``backend/_native/<lib>``（发行包内置 / ``packaging/native_artifacts.py pull``
同步产物）与 ``native/nav/target/release/<lib>``（本地开发编译产物）之间选取较新的文件。
缺失或版本不兼容时调用即抛出明确异常，不再在生产代码维护第二份 Python 热路径实现。
"""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

_LIB_NAME = {"win32": "vrc_nav.dll", "darwin": "libvrc_nav.dylib"}.get(sys.platform, "libvrc_nav.so")
_REQUIRED_SPECS: tuple[tuple[str, list[object]], ...] = (
    ("nav_dijkstra_v1", [
        ct.c_size_t, ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_size_t, ct.c_void_p, ct.c_void_p,
    ]),
    ("nav_grid_geodesic_v1", [
        ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_void_p,
    ]),
    ("nav_grid_dijkstra_target_v1", [
        ct.c_void_p, ct.c_size_t, ct.c_size_t,
        ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_size_t,
        ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t),
    ]),
    ("nav_frontier_erode_v2", [
        ct.c_void_p, ct.c_void_p, ct.c_uint8, ct.c_size_t, ct.c_size_t,
        ct.c_void_p, ct.c_void_p, ct.c_size_t,
        ct.c_void_p, ct.c_void_p, ct.c_size_t,
        ct.c_float, ct.c_void_p, ct.c_void_p, ct.c_void_p,
    ]),
    ("nav_ray_veto_v1", [
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_size_t, ct.c_size_t, ct.c_double, ct.c_double, ct.c_float, ct.c_void_p,
    ]),
    ("nav_scatter_ray_v1", [
        ct.c_void_p, ct.c_size_t,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_size_t,
    ]),
    ("nav_scatter_acc_v1", [
        ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_int64, ct.c_int64,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int32,
    ]),
    ("nav_ray_voxels_v1", [
        ct.c_void_p, ct.c_void_p, ct.c_size_t,
        ct.c_double, ct.c_double, ct.c_double,
        ct.c_double, ct.c_double, ct.c_double, ct.c_double,
        ct.c_double, ct.c_double,
        ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
        ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t),
    ]),
    ("nav_bow_transform_v1", [
        ct.c_void_p, ct.c_size_t,
        ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_size_t,
        ct.c_void_p,
    ]),
    ("nav_match_mutual_v1", [
        ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_size_t,
        ct.c_double, ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_size_t,
        ct.POINTER(ct.c_size_t),
    ]),
    ("nav_string_pull_v1", [
        ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t,
        ct.c_void_p, ct.c_void_p, ct.c_size_t,
        ct.c_float, ct.c_float,
        ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t),
    ]),
    ("nav_p2p_gravity_ransac_v1", [
        ct.c_void_p, ct.c_void_p, ct.c_size_t,
        ct.c_double, ct.c_double, ct.c_double, ct.c_double,
        ct.c_void_p, ct.c_void_p,
        ct.c_double, ct.c_size_t, ct.c_size_t,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_size_t),
    ]),
)


def _candidate_paths() -> list[Path]:
    here = Path(__file__).resolve()
    return [
        here.parent / "_native" / _LIB_NAME,
        here.parents[1] / "native" / "nav" / "target" / "release" / _LIB_NAME,
    ]


def _safe_mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return -1


def _resolve_lib_path() -> Path | None:
    existing = [p for p in _candidate_paths() if p.is_file()]
    if not existing:
        return None
    if len(existing) == 1:
        return existing[0]
    return max(existing, key=_safe_mtime_ns)


def _load() -> tuple[ct.CDLL | None, str, Path | None]:
    path = _resolve_lib_path()
    if path is None:
        return None, "not_built", None
    try:
        # CDLL 在调用期间自动释放 GIL。所有必需符号必须齐全，禁止旧 ABI 混用。
        lib = ct.CDLL(str(path))
        for sym, argtypes in _REQUIRED_SPECS:
            fn = getattr(lib, sym)
            fn.argtypes = argtypes
            fn.restype = ct.c_bool
        return lib, "ready", path
    except (OSError, AttributeError):
        return None, "incompatible", path


_lib, STATUS, LIB_PATH = _load()


def require_lib() -> ct.CDLL:
    if _lib is None:
        raise RuntimeError(
            f"导航原生内核 {_LIB_NAME} 未就绪（status={STATUS}）。"
            "请运行 `python packaging/native_artifacts.py pull` 拉取预编译产物，"
            "或运行 `python packaging/native_artifacts.py build` 从 native/nav 本地编译。"
        )
    return _lib


def _ok_buf(a: np.ndarray, ndim: int, dtype: type | np.dtype) -> bool:
    return a.ndim == ndim and a.dtype == dtype and a.flags.c_contiguous and a.flags.aligned


def dijkstra(indptr: np.ndarray, indices: np.ndarray, weights: np.ndarray, start: int,
             *, predecessors: bool) -> tuple[np.ndarray, np.ndarray | None] | None:
    """CSR 有向最短路（无效缓冲区或负/非有限权重返回 None）。"""
    lib = require_lib()
    for a, dtype in ((indptr, np.int32), (indices, np.int32), (weights, np.float64)):
        if not _ok_buf(a, 1, dtype):
            return None
    n, m = len(indptr) - 1, len(indices)
    if not 0 <= start < n or m != len(weights):
        return None
    dist = np.empty(n, np.float64)
    pred = np.empty(n, np.int32) if predecessors else None
    if not lib.nav_dijkstra_v1(n, m, indptr.ctypes.data, indices.ctypes.data, weights.ctypes.data,
                               start, dist.ctypes.data, pred.ctypes.data if pred is not None else None):
        return None
    return dist, pred


def grid_geodesic(mask: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """直接在二维布尔/uint8 掩码上求 8 邻域测地距离（免构建 CSR）。"""
    lib = require_lib()
    if mask.ndim != 2:
        raise ValueError(f"mask 必须为二维数组，收到 shape={mask.shape}")
    h, w = mask.shape
    sr, sc = int(start[0]), int(start[1])
    if h <= 0 or w <= 0 or not (0 <= sr < h and 0 <= sc < w):
        raise ValueError(f"非法起点 {start} 或网格尺寸 {(h, w)}")
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    out = np.empty((h, w), np.float32)
    if not lib.nav_grid_geodesic_v1(m.ctypes.data, h, w, sr, sc, out.ctypes.data):
        raise RuntimeError("nav_grid_geodesic_v1 执行失败")
    return out


def grid_dijkstra_target(
    cost_2d: np.ndarray,
    start: tuple[int, int],
    target: tuple[int, int],
) -> list[tuple[int, int]] | None:
    """二维加权网格目标早停最短路，无路径返回 None。"""
    lib = require_lib()
    if cost_2d.ndim != 2:
        raise ValueError(f"cost_2d 必须为二维数组，收到 shape={cost_2d.shape}")
    h, w = cost_2d.shape
    sr, sc = int(start[0]), int(start[1])
    tr, tc = int(target[0]), int(target[1])
    if h <= 0 or w <= 0 or not (0 <= sr < h and 0 <= sc < w and 0 <= tr < h and 0 <= tc < w):
        raise ValueError(f"非法起终点 {start}->{target} 或网格尺寸 {(h, w)}")
    c = np.ascontiguousarray(cost_2d, dtype=np.float64)
    cap = min(h * w, max(1024, (h + w) * 8))
    for _ in range(2):
        pr = np.empty(cap, np.int32)
        pc = np.empty(cap, np.int32)
        plen = ct.c_size_t(0)
        ok = lib.nav_grid_dijkstra_target_v1(
            c.ctypes.data, h, w, sr, sc, tr, tc,
            pr.ctypes.data, pc.ctypes.data, cap, ct.byref(plen),
        )
        if ok:
            n = int(plen.value)
            if n == 0:
                return None
            return list(zip(pr[:n].tolist(), pc[:n].tolist()))
        if cap >= h * w:
            raise ValueError("cost_2d 包含非正有限代价或无效数据，无法执行最短路搜索")
        cap = h * w
    raise RuntimeError("nav_grid_dijkstra_target_v1 执行失败")


def frontier_erode(
    geo: np.ndarray,
    er: np.ndarray,
    ec: np.ndarray,
    kr: np.ndarray,
    kc: np.ndarray,
    big: float,
    *,
    grid: np.ndarray | None = None,
    free_val: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在前沿边缘格上求椭圆邻域测地距离最小值与字典序最小 argmin 坐标（可选按 grid==free_val 过滤）。"""
    lib = require_lib()
    if geo.ndim != 2:
        raise ValueError(f"geo 必须为二维数组，收到 shape={geo.shape}")
    h, w = geo.shape
    er_i = np.ascontiguousarray(er, dtype=np.int32)
    ec_i = np.ascontiguousarray(ec, dtype=np.int32)
    n_edges = len(er_i)
    if n_edges == 0:
        return np.empty(0, np.float32), np.empty(0, np.int32), np.empty(0, np.int32)
    g = np.ascontiguousarray(geo, dtype=np.float32)
    grid_c: np.ndarray | None = None
    if grid is not None:
        if grid.shape != (h, w):
            raise ValueError(f"grid 形状 {grid.shape} 与 geo {(h, w)} 不一致")
        grid_c = np.ascontiguousarray(grid, dtype=np.uint8)
    kr_i = np.ascontiguousarray(kr, dtype=np.int32)
    kc_i = np.ascontiguousarray(kc, dtype=np.int32)
    out_min = np.empty(n_edges, np.float32)
    out_r = np.empty(n_edges, np.int32)
    out_c = np.empty(n_edges, np.int32)
    if not lib.nav_frontier_erode_v2(
        g.ctypes.data,
        grid_c.ctypes.data if grid_c is not None else None,
        int(free_val) & 0xFF,
        h, w,
        er_i.ctypes.data, ec_i.ctypes.data, n_edges,
        kr_i.ctypes.data, kc_i.ctypes.data, len(kr_i),
        float(big), out_min.ctypes.data, out_r.ctypes.data, out_c.ctypes.data,
    ):
        raise RuntimeError("nav_frontier_erode_v2 执行失败")
    return out_min, out_r, out_c


def ray_veto(
    acc_o: np.ndarray,
    ray_hit: np.ndarray,
    ray_mis: np.ndarray,
    walk_line: np.ndarray | None,
    min_pts_thr: float,
    ray_beta: float,
    ray_walk_w: float,
) -> np.ndarray:
    """逐格 Z 层早退的射线看穿否决，返回 (H, W) bool 掩码。"""
    lib = require_lib()
    acc_c = np.ascontiguousarray(acc_o, dtype=np.float64)
    hit_c = np.ascontiguousarray(ray_hit, dtype=np.int32)
    mis_c = np.ascontiguousarray(ray_mis, dtype=np.int32)
    h, w = acc_c.shape
    z_layers = hit_c.shape[0]
    if hit_c.shape != (z_layers, h, w) or mis_c.shape != (z_layers, h, w):
        raise ValueError(f"射线数组形状不匹配: acc_o={acc_c.shape}, hit={hit_c.shape}, mis={mis_c.shape}")
    wl_c = np.ascontiguousarray(walk_line, dtype=np.uint8) if walk_line is not None else None
    out = np.empty((h, w), np.uint8)
    if not lib.nav_ray_veto_v1(
        acc_c.ctypes.data, hit_c.ctypes.data, mis_c.ctypes.data,
        wl_c.ctypes.data if wl_c is not None else None,
        z_layers, h * w, float(min_pts_thr), float(ray_beta), float(ray_walk_w), out.ctypes.data,
    ):
        raise RuntimeError("nav_ray_veto_v1 执行失败")
    return out.view(bool)


def scatter_ray(
    acc: np.ndarray,
    arrays: Sequence[np.ndarray],
    offsets: Sequence[int],
    signs: Sequence[int],
) -> None:
    """原地批量散射射线体素计数（免 np.concatenate 与 np.add.at 锁 GIL）。"""
    lib = require_lib()
    n = len(arrays)
    if n == 0:
        return
    if not acc.flags.c_contiguous or not acc.flags.aligned or acc.dtype != np.int32:
        raise ValueError(f"acc 必须为连续 int32 数组，收到 dtype={acc.dtype}")
    if len(offsets) != n or len(signs) != n:
        raise ValueError("scatter_ray 长度不匹配")
    kept = [np.ascontiguousarray(a, dtype=np.int32) for a in arrays]
    ptrs = np.empty(n, np.uintp)
    lens = np.empty(n, np.uintp)
    for i, a in enumerate(kept):
        ptrs[i] = a.ctypes.data if a.size else 0
        lens[i] = a.size
    off_arr = np.asarray(offsets, dtype=np.int64)
    sg_arr = np.asarray(signs, dtype=np.int32)
    if not lib.nav_scatter_ray_v1(
        acc.ctypes.data, acc.size,
        ptrs.ctypes.data, lens.ctypes.data, off_arr.ctypes.data, sg_arr.ctypes.data, n,
    ):
        raise RuntimeError("nav_scatter_ray_v1 执行失败（索引越界或缓冲区无效）")


def scatter_acc(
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
) -> None:
    """原地批量散射累加器槽（val_kind: 0=无权1.0, 1=int32, 2=float64）。"""
    lib = require_lib()
    n = len(ix_list)
    if n == 0:
        return
    if not _ok_buf(acc, 2, np.float64):
        raise ValueError("acc 必须为连续二维 float64 数组")
    if len(iy_list) != n or len(sx_list) != n or len(sy_list) != n or len(signs) != n:
        raise ValueError("scatter_acc 参数长度不匹配")
    if val_kind != 0 and (val_list is None or len(val_list) != n):
        raise ValueError("scatter_acc 缺少权重数组")
    expected_vtype = np.int32 if val_kind == 1 else np.float64
    ix_kept = [np.ascontiguousarray(a, dtype=np.int32) for a in ix_list]
    iy_kept = [np.ascontiguousarray(a, dtype=np.int32) for a in iy_list]
    val_kept = ([np.ascontiguousarray(a, dtype=expected_vtype) for a in val_list]
                if val_kind != 0 and val_list is not None else None)
    ix_ptrs = np.empty(n, np.uintp)
    iy_ptrs = np.empty(n, np.uintp)
    lens = np.empty(n, np.uintp)
    val_ptrs = np.empty(n, np.uintp) if val_kind != 0 else None
    for i in range(n):
        m = ix_kept[i].size
        if iy_kept[i].size != m:
            raise ValueError("scatter_acc 坐标长度不一致")
        lens[i] = m
        ix_ptrs[i] = ix_kept[i].ctypes.data if m else 0
        iy_ptrs[i] = iy_kept[i].ctypes.data if m else 0
        if val_kept is not None and val_ptrs is not None:
            if val_kept[i].size != m:
                raise ValueError("scatter_acc 权重长度不一致")
            val_ptrs[i] = val_kept[i].ctypes.data if m else 0
    sx_arr = np.asarray(sx_list, dtype=np.int64)
    sy_arr = np.asarray(sy_list, dtype=np.int64)
    sg_arr = np.asarray(signs, dtype=np.float64)
    h, w = acc.shape
    if not lib.nav_scatter_acc_v1(
        acc.ctypes.data, h, w, int(x0), int(y0),
        ix_ptrs.ctypes.data, iy_ptrs.ctypes.data,
        val_ptrs.ctypes.data if val_ptrs is not None else None,
        lens.ctypes.data, sx_arr.ctypes.data, sy_arr.ctypes.data, sg_arr.ctypes.data,
        n, int(val_kind),
    ):
        raise RuntimeError("nav_scatter_acc_v1 执行失败（索引越界或缓冲区无效）")


def ray_voxels(
    rxy: np.ndarray,
    h_arr: np.ndarray,
    tx: float,
    ty: float,
    cam_h: float,
    res: float,
    tol: float,
    top: float,
    zb: float,
    ray_step_m: float,
    ray_stop_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """关键帧射线体素化（支持稀疏超大包围盒与动态扩容重试，释放 GIL）。"""
    lib = require_lib()
    if rxy.ndim != 2 or rxy.shape[1] != 2 or h_arr.ndim != 1 or len(rxy) != len(h_arr):
        raise ValueError("ray_voxels 输入形状非法")
    n = len(h_arr)
    if n == 0:
        empty = np.zeros((0, 3), np.int64)
        return empty, empty
    rxy_c = np.ascontiguousarray(rxy, dtype=np.float32)
    h_c = np.ascontiguousarray(h_arr, dtype=np.float32)
    hits_cap = n
    miss_cap = 131_072
    for _ in range(2):
        hits_buf = np.empty((hits_cap, 3), np.int64)
        miss_buf = np.empty((miss_cap, 3), np.int64)
        n_hits = ct.c_size_t(0)
        n_miss = ct.c_size_t(0)
        ok = lib.nav_ray_voxels_v1(
            rxy_c.ctypes.data, h_c.ctypes.data, n,
            float(tx), float(ty), float(cam_h),
            float(res), float(tol), float(top), float(zb),
            float(ray_step_m), float(ray_stop_m),
            hits_buf.ctypes.data, hits_cap, miss_buf.ctypes.data, miss_cap,
            ct.byref(n_hits), ct.byref(n_miss),
        )
        nh, nm = int(n_hits.value), int(n_miss.value)
        if ok:
            return hits_buf[:nh].copy(), miss_buf[:nm].copy()
        if nh > hits_cap or nm > miss_cap:
            hits_cap = max(hits_cap, nh)
            miss_cap = max(miss_cap, nm)
            continue
        raise RuntimeError("nav_ray_voxels_v1 执行失败")
    raise RuntimeError("nav_ray_voxels_v1 输出缓冲扩容重试失败")


def bow_transform(
    des: np.ndarray,
    levels_u64: np.ndarray,
    level_offsets: np.ndarray,
    branching: int,
) -> np.ndarray:
    """硬件 popcount 词袋量化（释放 GIL）。"""
    lib = require_lib()
    if des.ndim != 2 or des.shape[1] != 32:
        raise ValueError(f"des 必须为 (N, 32) uint8，收到 shape={des.shape}")
    n = len(des)
    if n == 0:
        return np.zeros(0, np.int64)
    d = np.ascontiguousarray(des, dtype=np.uint8)
    lv = np.ascontiguousarray(levels_u64, dtype=np.uint64)
    off = np.ascontiguousarray(level_offsets, dtype=np.uintp)
    out = np.empty(n, np.int64)
    if not lib.nav_bow_transform_v1(
        d.ctypes.data, n, lv.ctypes.data, lv.size, off.ctypes.data, off.size, int(branching),
        out.ctypes.data,
    ):
        raise RuntimeError("nav_bow_transform_v1 执行失败")
    return out


def match_mutual(
    query: np.ndarray,
    train: np.ndarray,
    ratio: float,
    *,
    min_matches: int = 0,
) -> np.ndarray:
    """双向二进制描述子汉明距离比率互匹配（前向早退 + 子集反向，释放 GIL）。"""
    lib = require_lib()
    if query.ndim != 2 or train.ndim != 2 or query.shape[1] != train.shape[1]:
        raise ValueError(f"描述子形状不匹配: query={query.shape}, train={train.shape}")
    nq, des_bytes = int(query.shape[0]), int(query.shape[1])
    nt = int(train.shape[0])
    if nq < 2 or nt < 2 or des_bytes <= 0:
        return np.zeros((0, 2), dtype=int)
    q_c = np.ascontiguousarray(query, dtype=np.uint8)
    t_c = np.ascontiguousarray(train, dtype=np.uint8)
    cap = min(nq, nt)
    out_q = np.empty(cap, dtype=np.int32)
    out_t = np.empty(cap, dtype=np.int32)
    out_len = ct.c_size_t(0)
    if not lib.nav_match_mutual_v1(
        q_c.ctypes.data, nq, t_c.ctypes.data, nt, des_bytes,
        float(ratio), max(0, int(min_matches)),
        out_q.ctypes.data, out_t.ctypes.data, cap, ct.byref(out_len),
    ):
        raise RuntimeError("nav_match_mutual_v1 执行失败")
    cnt = int(out_len.value)
    if cnt == 0:
        return np.zeros((0, 2), dtype=int)
    pairs = np.empty((cnt, 2), dtype=int)
    pairs[:, 0] = out_q[:cnt]
    pairs[:, 1] = out_t[:cnt]
    return pairs


def string_pull(
    passable: np.ndarray,
    clearance: np.ndarray,
    path: Sequence[tuple[int, int]],
    wide_src: float,
    wide_pull: float,
) -> list[tuple[int, int]]:
    """保持宽走廊净空保护的贪心视线拉直（释放 GIL，免 Python O(L^2) 临时数组分配）。"""
    n_pts = len(path)
    if n_pts <= 2:
        return list(path)
    lib = require_lib()
    if passable.ndim != 2 or clearance.shape != passable.shape:
        raise ValueError(f"passable={passable.shape} 与 clearance={clearance.shape} 形状不匹配")
    h, w = int(passable.shape[0]), int(passable.shape[1])
    p_u8 = np.ascontiguousarray(passable, dtype=np.uint8)
    c_f32 = np.ascontiguousarray(clearance, dtype=np.float32)
    pr = np.fromiter((int(rc[0]) for rc in path), dtype=np.int32, count=n_pts)
    pc = np.fromiter((int(rc[1]) for rc in path), dtype=np.int32, count=n_pts)
    out_idx = np.empty(n_pts, dtype=np.int32)
    out_len = ct.c_size_t(0)
    if not lib.nav_string_pull_v1(
        p_u8.ctypes.data, c_f32.ctypes.data, h, w,
        pr.ctypes.data, pc.ctypes.data, n_pts,
        float(wide_src), float(wide_pull),
        out_idx.ctypes.data, n_pts, ct.byref(out_len),
    ):
        raise RuntimeError("nav_string_pull_v1 执行失败")
    cnt = int(out_len.value)
    return [path[int(i)] for i in out_idx[:cnt].tolist()]


_M_OPT_T = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)


def p2p_gravity_ransac(
    obj: np.ndarray,
    img: np.ndarray,
    K: np.ndarray,
    R_map: np.ndarray,
    R_query: np.ndarray,
    reproj_px: float,
    min_inliers: int,
    *,
    max_iters: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """重力约束 2 点 4-DoF PnP RANSAC（自由求解 yaw + xyz，释放 GIL）。

    返回 ``(R_opt_init, t_opt_init, inlier_indices)``；内点数不足 ``min_inliers`` 时返回 ``None``。
    """
    lib = require_lib()
    n = int(len(obj))
    if n < 2 or n < int(min_inliers):
        return None
    obj_c = np.ascontiguousarray(obj, dtype=np.float64).reshape(n, 3)
    img_c = np.ascontiguousarray(img, dtype=np.float64).reshape(n, 2)
    K_c = np.asarray(K, dtype=np.float64).reshape(3, 3)
    Ra = np.ascontiguousarray(R_map, dtype=np.float64).reshape(3, 3)
    Rb = np.ascontiguousarray(R_query, dtype=np.float64).reshape(3, 3)
    # Ra 与 Rb 已将各自头部系对齐至世界重力轴 +Z，A_opt = M_OPT^T @ Rb^T 直接映射至 query 光学系，
    # 自由求解绕世界 Z 轴的相对偏航角，兼容任意会话间 yaw 偏移且无仰视万向锁奇异。
    A_opt = np.ascontiguousarray(_M_OPT_T @ Rb.T, dtype=np.float64)
    r_out = np.empty((3, 3), dtype=np.float64)
    t_out = np.empty(3, dtype=np.float64)
    mask_out = np.empty(n, dtype=np.uint8)
    inl_cnt = ct.c_size_t(0)
    ok = lib.nav_p2p_gravity_ransac_v1(
        obj_c.ctypes.data, img_c.ctypes.data, n,
        float(K_c[0, 0]), float(K_c[1, 1]), float(K_c[0, 2]), float(K_c[1, 2]),
        Ra.ctypes.data, A_opt.ctypes.data,
        float(reproj_px), int(min_inliers), int(max_iters),
        r_out.ctypes.data, t_out.ctypes.data, mask_out.ctypes.data, ct.byref(inl_cnt),
    )
    if not ok or int(inl_cnt.value) < int(min_inliers):
        return None
    idx = np.flatnonzero(mask_out)
    if len(idx) < int(min_inliers):
        return None
    return r_out, t_out, idx
