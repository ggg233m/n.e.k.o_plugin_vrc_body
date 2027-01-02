"""ARDY 可选 Rust 内核。仅加载项目本地的发布构建，缺少时沿用 Python。"""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np


def _safe_mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return -1


def _load() -> tuple[ct.CDLL | None, str]:
    if os.getenv("VRC_ARDY_RUST", "1").strip().lower() in {"0", "false", "off"}:
        return None, "disabled"
    name = {"win32": "vrc_ardy.dll", "darwin": "libvrc_ardy.dylib"}.get(sys.platform, "libvrc_ardy.so")
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "_native" / name,
        here.parents[1] / "native" / "ardy" / "target" / "release" / name,
    ]
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        return None, "not_built"
    path = existing[0] if len(existing) == 1 else max(existing, key=_safe_mtime_ns)
    try:
        # CDLL 调用期间释放 GIL。符号名与缓冲区布局一起版本化，旧构建不可混用。
        lib = ct.CDLL(str(path))
        lib.ardy_rotations_v1.argtypes = [
            ct.c_char_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t),
        ]
        lib.ardy_rotations_v1.restype = ct.c_bool
        lib.ardy_devices_v1.argtypes = [ct.c_size_t] + [ct.c_void_p] * 10
        lib.ardy_devices_v1.restype = ct.c_bool
        lib.ardy_heights_v1.argtypes = [
            ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_void_p, ct.c_void_p,
        ]
        lib.ardy_heights_v1.restype = ct.c_double
        return lib, "ready"
    except (OSError, AttributeError):
        return None, "incompatible"


_lib, STATUS = _load()


def decode_step(raw: bytes, loads: Callable[[bytes], Any]) -> Any:
    """只替换 pose.local_rot_mats，保留服务的所有其他字段和解析错误语义。"""
    if _lib is not None:
        # 常规 40 帧，兼容变长段。过长、旧格式和错误响应均交给原解析器。
        buf = np.empty((128, 27, 3, 3), dtype=np.float64)
        span = (ct.c_size_t * 3)()
        if _lib.ardy_rotations_v1(raw, len(raw), buf.ctypes.data, len(buf), span):
            start, end, count = span
            if 0 <= start < end <= len(raw) and 0 < count <= len(buf):
                response = loads(raw[:start] + b"null" + raw[end:])
                response["pose"]["local_rot_mats"] = buf[:count]
                return response
    return loads(raw)


def chain_heights(
    rotations: np.ndarray, root_y: list[float], first: int, offsets: np.ndarray,
) -> tuple[list[float], float] | None:
    """计算连续关节链的末端高度和相对单位矩阵的最大偏差。"""
    n = len(root_y)
    if (_lib is None or rotations.shape != (n, 27, 3, 3) or offsets.shape != (len(offsets), 3)
            or any(a.dtype != np.float64 or not a.flags.c_contiguous or not a.flags.aligned
                   for a in (rotations, offsets))):
        return None
    roots = np.asarray(root_y, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    delta = _lib.ardy_heights_v1(n, rotations.ctypes.data, roots.ctypes.data, first,
                                 len(offsets), offsets.ctypes.data, out.ctypes.data)
    return (out.tolist(), delta) if delta >= 0 else None


def project_devices(
    rotations: np.ndarray, joints: np.ndarray, transforms: np.ndarray,
    support: dict[str, np.ndarray], *, indices: tuple[int, ...],
    offsets: tuple[np.ndarray, ...], grip: tuple, params: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray] | None:
    """批量计算六点位置、四元数及头部矩阵。异常输出整段交回原公式。"""
    if _lib is None:
        return None
    n = len(rotations)
    feet = np.zeros((n, 2, 3), dtype=np.float64)
    for side, name in enumerate(("left_foot", "right_foot")):
        if name in support:
            feet[:, side] = support[name]
    # 对应 ardy_devices_v1。指针交给 Rust 前逐项检查形状、步长、精度和对齐。
    inputs = (
        (rotations, (n, 27, 3, 3), np.float64),
        (joints, (n, 27, 3), np.float64),
        (transforms, (n, 4), np.float64),
        (feet, (n, 2, 3), np.float64),
        (np.asarray(indices, dtype=np.uintp), (8,), np.uintp),
        (np.asarray(offsets, dtype=np.float64), (5, 3), np.float64),
        (np.asarray(grip, dtype=np.float64), (2, 4), np.float64),
        (np.asarray(params, dtype=np.float64), (4,), np.float64),
    )
    if any(a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous or not a.flags.aligned
           for a, shape, dtype in inputs):
        return None
    devices = np.empty((n, 6, 7), dtype=np.float64)
    heads = np.empty((n, 3, 3), dtype=np.float64)
    if not _lib.ardy_devices_v1(n, *(a.ctypes.data for a, _, _ in inputs),
                                devices.ctypes.data, heads.ctypes.data):
        return None
    return devices, heads
