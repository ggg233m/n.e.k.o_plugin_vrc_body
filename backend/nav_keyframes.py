"""在线导航关键帧的选帧策略、排队数据及录制信息。"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import numpy as np

from .nav_follow import wrap as _wrap
from .nav_map_snapshot import MapObservation

if TYPE_CHECKING:
    from .nav_online import OnlineNavConfig
    from .nav_recording import SessionRecorder


class KeyframePolicy:
    """双目帧要不要成为关键帧。``decide`` 返回 None（不取）、``"new"``（追加）或
    ``"refresh"``（原地补帧：点云替换上一关键帧的，位姿/回环节点照留）。在线与离线回放共用。"""

    def __init__(self, cfg: OnlineNavConfig) -> None:
        self.cfg = cfg
        self.scale = cfg.world_scale
        self.xy: np.ndarray | None = None
        self.yaw = 0.0
        self.at = -math.inf
        self.defer_since: float | None = None
        self.deferred = 0
        self._prev: tuple | None = None          # 上一次 _take 之前的状态，给 undo 用

    def decide(self, t: float, xy: np.ndarray, yaw: float, yaw_rate_dps: float) -> str | None:
        c = self.cfg
        if self.xy is None:
            return self._take(t, xy, yaw, "new")
        d = float(np.hypot(*(np.asarray(xy[:2], float) - self.xy))) * self.scale
        dyaw = abs(math.degrees(_wrap(yaw - self.yaw)))
        moved = d >= c.kf_dist_m or dyaw >= c.kf_turn_deg
        if not moved and t - self.at < c.kf_max_age_s:
            return None
        if not (abs(yaw_rate_dps) <= c.kf_defer_dps):
            if self.defer_since is None:
                self.defer_since = t
            if t - self.defer_since < c.kf_defer_max_s and d < c.kf_defer_max_m:
                self.deferred += 1
                return None
        # defer 一旦开过（defer_since 非 None，_take 才会清它），说明上一关键帧
        # 之后有过一段「快转中被推迟」的时间，本帧要么是超时兜底取到的、要么是
        # 转速刚回落时取到的——两者都还在快转的余波里。这种帧一律按 new 处理：
        #   * refresh 的代价远大于 new —— 它替换上一关键帧的点云，
        #     并连带删掉那一帧的回环词袋（nav_xsession.on_keyframe）与磁盘上的
        #     kf npz / thumb jpg（nav_memory._write_kf），删掉的东西找不回来；
        #   * 判成 new 只是多一份噪声，判成 refresh 是拿模糊帧覆盖好帧并丢数据。
        # 只在原地（d、dyaw 都很小）时才可能走到 refresh，而 defer 恰恰只在
        # 净位移很小时才持续——原地快摆头/抖动是最典型的触发场景。
        if self.defer_since is not None:
            return self._take(t, xy, yaw, "new")
        kind = "refresh" if (not moved and d < c.kf_still_m and dyaw < c.kf_still_deg) else "new"
        return self._take(t, xy, yaw, kind)

    def _take(self, t: float, xy: np.ndarray, yaw: float, kind: str) -> str:
        self._prev = (self.xy, self.yaw, self.at, self.defer_since)
        self.xy, self.yaw, self.at, self.defer_since = np.asarray(xy[:2], float).copy(), yaw, t, None
        return kind

    def undo(self) -> None:
        """撤销上一次取帧：这一帧没送到双目线程（解耦队列满），等于没取过。

        不撤的话下一帧要从这个**没落盘**的位置再走满 ``kf_dist_m`` 才判 ⇒ 关键帧间距被拉稀
        （20261025_202630：丢了的间隔中位 1.16 m vs 0.56 m）。撤了下一拍照常再判。
        只撤一次：连续两次 undo 没有意义（中间必然有过一次 decide）。
        """
        if self._prev is not None:
            self.xy, self.yaw, self.at, self.defer_since = self._prev
            self._prev = None


def finite_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


class PendingKeyframe(NamedTuple):
    """保留队列原有字段顺序。旧的九字段数据仍能回放，扩展字段只追加在尾部。"""

    k: int
    pts: np.ndarray
    pose: np.ndarray
    dist: float
    feat: Any
    tick: float
    refresh: bool
    thumb: Any
    images: tuple[np.ndarray, np.ndarray] | None
    semantic: tuple | None = None
    fast_turn: bool = False
    rot_src: str = "hmd"
    pose_trust: tuple[float | None, bool] | None = None
    jump_seq: int = 0
    img_age_s: float | None = None
    ft_ts: float | None = None

    @classmethod
    def from_item(cls, item: tuple) -> PendingKeyframe:
        if isinstance(item, cls):
            return item
        return cls(*item[:len(cls._fields)])

    def can_refresh(
        self, prev: tuple[int, np.ndarray] | None, jumped: bool, cfg: OnlineNavConfig,
    ) -> bool:
        """仅允许覆盖相邻且静止的上一帧，跨跳变或无效位姿都按新帧入图。"""
        if not self.refresh or jumped or prev is None or prev[0] != int(self.k) - 1:
            return False
        pose, last = np.asarray(self.pose, float), prev[1]
        if (pose.shape != (4, 4) or last.shape != (4, 4)
                or not np.all(np.isfinite(pose)) or not np.all(np.isfinite(last))):
            return False
        distance = math.hypot(float(pose[0, 3] - last[0, 3]), float(pose[1, 3] - last[1, 3])) * cfg.world_scale
        yaw = math.atan2(float(pose[1, 0]), float(pose[0, 0]))
        last_yaw = math.atan2(float(last[1, 0]), float(last[0, 0]))
        return distance <= cfg.kf_still_m and abs(math.degrees(_wrap(yaw - last_yaw))) <= cfg.kf_still_deg

    def loop_features(self, loops: Any, refresh: bool) -> Any:
        # 快转禁用特征。原地补帧只在上一帧没有特征时补回词袋。
        if self.fast_turn:
            return None
        if refresh:
            has_fn = getattr(loops, "has_features", None)
            if not callable(has_fn) or has_fn(int(self.k) - 1):
                return None
        return self.feat

    def record(
        self, rec: SessionRecorder, map_pose: np.ndarray, *, refresh: bool,
        pose_trust: tuple[float | None, bool], loops: list, clock: Callable[[], float] | None,
    ) -> None:
        """建图与停机补录共享格式。只有已消费的帧才有完成时间，异步落盘时间不参与计时。"""
        rec.keyframe(self.k, self.pts, self.pose, map_pose, self.dist, self.feat,
                     images=self.images, copy_images=False)
        done_t = clock() if clock is not None else None
        gap, frozen = pose_trust
        age = finite_float_or_none(self.img_age_s)
        ft_ts = finite_float_or_none(self.ft_ts)
        event = {
            "kind": "kf", "k": self.k, "t": self.tick, "dist_m": self.dist,
            "loops": loops, "refresh": refresh, "done_t": done_t,
            "img_w": int(rec.img_max_w) if rec.images else 0,
            "pose_gap_s": None if gap is None else round(gap, 3),
            "pose_frozen": bool(frozen), "fast_turn": bool(self.fast_turn),
            "rot_src": str(self.rot_src),
            "img_age_s": None if age is None else round(age, 4),
            "ft_ts": None if ft_ts is None else round(ft_ts, 4),
        }
        if clock is None:
            event["unmapped"] = "backlog"
        rec.line("events", event)


def max_loop_correction(loops: list, world_scale: float) -> float:
    """回环修正缺失或非有限时强制同步，不能因为估不出距离而跳过更新。"""
    largest = 0.0
    for loop in loops:
        if not isinstance(loop, dict) or loop.get("correction_m") is None:
            return math.inf
        distance = abs(float(loop["correction_m"])) * world_scale
        if not math.isfinite(distance):
            return math.inf
        largest = max(largest, distance)
    return largest


@dataclass
class MappingProgress:
    """建图线程独占的待发布状态。节流时可跨批次保留，不能与已发布的导航快照混用。"""

    dirty: bool = False
    pending_offset: np.ndarray | None = None
    pending_obs: MapObservation | None = None
    batch_kf: int = 0
    loop_updated: bool = False
    loop_poses_dirty: bool = False
    loop_sync_at: float = -math.inf
    loop_sync_accum_m: float = 0.0
    # 观测用：本批 compute 前累计的回环位姿同步 wall/本线程 CPU（毫秒）。
    loop_sync_ms: float = 0.0
    loop_sync_cpu_ms: float = 0.0
    latest_loop_info: dict[str, Any] | None = None

    def sync_due(self, now: float, cfg: OnlineNavConfig) -> bool:
        return (now - self.loop_sync_at >= cfg.loop_mapper_min_interval_s
                or self.loop_sync_accum_m >= cfg.loop_mapper_immediate_shift_m)

    def mark_synced(self, now: float) -> None:
        self.loop_poses_dirty = False
        self.loop_sync_accum_m = 0.0
        self.loop_sync_at = now
        self.latest_loop_info = None
