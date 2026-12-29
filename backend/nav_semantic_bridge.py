"""在线语义图和视觉工作线程的接口适配与危险区快照。"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .nav_obb import PinholeIntrinsics


def supported_options(fn: Callable[..., Any], **options: Any) -> dict[str, Any]:
    """旧工作线程或语义图可能还不接受新增的可选参数。"""
    if not options:
        return {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return options
    return {k: v for k, v in options.items() if k in params}


def submit_semantic_vlm(
    worker: Any,
    ticket: Any,
    rgb: np.ndarray,
    pts: np.ndarray,
    intr: PinholeIntrinsics,
    sm: Any,
    *,
    on_committed: Callable[[dict[str, Any]], None],
    should_abort: Callable[[], bool],
    exclude_bboxes_norm: Sequence[tuple[float, float, float, float]] = (),
) -> bool:
    submit_fn = worker.submit
    options: dict[str, Any] = {"should_abort": should_abort}
    if exclude_bboxes_norm:
        options["exclude_bboxes_norm"] = exclude_bboxes_norm
    return bool(submit_fn(ticket, rgb, pts, intr, sm, on_committed=on_committed,
                          **supported_options(submit_fn, **options)))


def hazard_fingerprint(sm: Any) -> tuple[Any, ...]:
    """读取硬危险与镜面防护几何指纹；无镜面时保持与纯硬危险完全一致的返回格式。"""
    base_fp: tuple[Any, ...] = ()
    fp_fn = getattr(sm, "hazard_fingerprint", None)
    if callable(fp_fn):
        fp = fp_fn()
        base_fp = fp if isinstance(fp, tuple) else tuple(fp)
    else:
        st_fn = getattr(sm, "status", None)
        if callable(st_fn):
            st = st_fn()
            if isinstance(st, dict):
                cnt = int(st.get("hard_hazards") or 0)
                base_fp = () if cnt <= 0 else (("hard_hazards_count", cnt),)
    mfp_fn = getattr(sm, "mirror_fingerprint", None)
    if callable(mfp_fn):
        try:
            mfp = mfp_fn()
            mfp_t = mfp if isinstance(mfp, tuple) else tuple(mfp)
            if mfp_t:
                return base_fp + (("mirrors", mfp_t),)
        except Exception:  # noqa: BLE001
            pass
    return base_fp


def mirror_planes(sm: Any) -> tuple[dict[str, Any], ...] | None:
    """读取失败时保留上次发布的镜面，成功返回空集合才表示清空。"""
    read = getattr(sm, "mirror_planes", None)
    if callable(read):
        try:
            return tuple(read() or ())
        except Exception:  # noqa: BLE001 - 保留上次的防护数据
            pass
    return None


def stamp_hazards(
    sm: Any, ng: Any, *, walked: Iterable[np.ndarray], current_xy: tuple[float, float] | None,
    radius_m: float, kf_poses: Iterable[tuple[float, float, float]],
) -> tuple[int, tuple[int, int] | None]:
    """在已行走轨迹及当前位置周围留出通道，返回标记格数和可选镜面统计。"""
    paths = list(walked)
    if current_xy is not None:
        paths.append(np.asarray([current_xy, current_xy], dtype=np.float64))
    stamped = sm.stamp_hard_hazards(ng, walked=paths, walked_half_m=max(0.20, radius_m))
    stamp_mirrors = getattr(sm, "stamp_mirror_barriers", None)
    if callable(stamp_mirrors):
        result = stamp_mirrors(
            ng, walked=paths, walked_half_m=min(0.16, max(0.10, radius_m * 0.5)),
            kf_xy_world=[(float(p[0]), float(p[1])) for p in kf_poses],
        )
        if isinstance(result, dict):
            walls = int(result.get("wall_cells") or 0)
            return stamped + walls, (walls, int(result.get("erased_cells") or 0))
    return stamped, None


def status_snapshot(source: Any) -> dict[str, Any] | None:
    """会话关闭后尽力保留最后一次状态，缺失或异常不阻断清理。"""
    status = getattr(source, "status", None)
    if callable(status):
        try:
            raw = status()
            if isinstance(raw, dict):
                return dict(raw)
        except Exception:  # noqa: BLE001
            pass
    return None
