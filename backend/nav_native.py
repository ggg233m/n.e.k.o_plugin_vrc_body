"""导航最短路的可选 Rust 实现。只加载项目内的发布构建。"""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import sys

import numpy as np


def _load() -> tuple[ct.CDLL | None, str]:
    if os.getenv("VRC_NAV_RUST", "1").strip().lower() in {"0", "false", "off", "no"}:
        return None, "disabled"
    name = {"win32": "vrc_nav.dll", "darwin": "libvrc_nav.dylib"}.get(sys.platform, "libvrc_nav.so")
    path = Path(__file__).resolve().parents[1] / "native" / "nav" / "target" / "release" / name
    if not path.is_file():
        return None, "not_built"
    try:
        # CDLL 在调用期间释放 GIL。符号按缓冲区契约版本化。
        lib = ct.CDLL(str(path))
        lib.nav_dijkstra_v1.argtypes = [
            ct.c_size_t, ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_void_p,
            ct.c_size_t, ct.c_void_p, ct.c_void_p,
        ]
        lib.nav_dijkstra_v1.restype = ct.c_bool
        return lib, "ready"
    except (OSError, AttributeError):
        return None, "incompatible"


_lib, STATUS = _load()


def dijkstra(indptr: np.ndarray, indices: np.ndarray, weights: np.ndarray, start: int,
             *, predecessors: bool) -> tuple[np.ndarray, np.ndarray | None] | None:
    """使用调用方只读的 CSR 缓冲区。布局不匹配或计算失败时由原 SciPy 路径处理。"""
    if _lib is None:
        return None
    for a, dtype in ((indptr, np.int32), (indices, np.int32), (weights, np.float64)):
        if a.ndim != 1 or a.dtype != dtype or not a.flags.c_contiguous or not a.flags.aligned:
            return None
    n, m = len(indptr) - 1, len(indices)
    if not 0 <= start < n or m != len(weights):
        return None
    dist = np.empty(n, np.float64)
    pred = np.empty(n, np.int32) if predecessors else None
    if not _lib.nav_dijkstra_v1(n, m, indptr.ctypes.data, indices.ctypes.data, weights.ctypes.data,
                                start, dist.ctypes.data, pred.ctypes.data if pred is not None else None):
        return None
    return dist, pred
