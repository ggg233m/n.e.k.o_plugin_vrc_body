"""进程内共享状态黑板与分级 SSE 事件总线（纯 stdlib，零第三方依赖）。

所有状态与事件都刻意采用扁平 JSON 原始契约（``goal_epoch``、``cursor``、``pose`` 坐标等），
不携带 Python 对象引用，便于未来将底层 60Hz 调度或 NavMesh 热点迁移至 Rust 扩展/守护进程时零改动对接。
"""

from __future__ import annotations

from collections import deque
import math
import threading
import time
from typing import Any, Mapping


VALID_EVENT_TIERS = frozenset({"mirror_only", "speak_worthy"})


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if math.isfinite(parsed) else default


def normalize_pose_snapshot(pose: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """将 NavMesh/位姿快照归一化为扁平 ``{x, y, yaw_deg, ts}`` 字典。"""
    if not isinstance(pose, Mapping):
        return None
    x = pose.get("x")
    y = pose.get("y")
    if (x is None or y is None) and isinstance(pose.get("xy_m"), (list, tuple)) and len(pose["xy_m"]) >= 2:
        x, y = pose["xy_m"][0], pose["xy_m"][1]
    if x is None or y is None:
        return None
    fx = _finite_float(x, math.nan)
    fy = _finite_float(y, math.nan)
    if not (math.isfinite(fx) and math.isfinite(fy)):
        return None
    yaw_deg: float | None = None
    if pose.get("yaw_deg") is not None:
        val = _finite_float(pose.get("yaw_deg"), math.nan)
        if math.isfinite(val):
            yaw_deg = val
    elif pose.get("theta_rad") is not None:
        val = _finite_float(pose.get("theta_rad"), math.nan)
        if math.isfinite(val):
            yaw_deg = math.degrees(val)
    elif pose.get("theta") is not None:
        val = _finite_float(pose.get("theta"), math.nan)
        if math.isfinite(val):
            yaw_deg = math.degrees(val)
    ts_val = _finite_float(pose.get("ts"), time.monotonic())
    out: dict[str, Any] = {
        "x": round(fx, 3),
        "y": round(fy, 3),
        "ts": round(ts_val, 3),
    }
    if yaw_deg is not None:
        out["yaw_deg"] = round(yaw_deg, 2)
    return out


class BodyBlackboard:
    """``vrc_body`` 唯一状态真源与 SSE 分级事件发布器。"""

    def __init__(self, *, max_events: int = 256, mirror_refresh_s: float = 35.0) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._closed = False
        self._goal_epoch: int = 0
        self._cursor: int = 0
        self._events: deque[dict[str, Any]] = deque(maxlen=max(32, int(max_events)))
        self._mirror_refresh_s = max(5.0, float(mirror_refresh_s))

        self._active_goal: dict[str, Any] | None = None
        self._body_brief: str = "当前在 VRChat 中待机。"
        self._last_mirror_brief: str = ""
        self._last_mirror_mono: float = 0.0
        self._locomotion_state: str = "idle"
        self._segment_progress: float = 0.0
        self._user_speaking: bool = False
        self._avatar_speaking: bool = False
        self._last_pose: dict[str, Any] | None = None
        self._drive_state: dict[str, Any] = {}
        self._memory_digest: str = ""
        self._recent_episodes: list[dict[str, Any]] = []
        self._last_epoch_reason: str = ""
        self._updated_mono: float = time.monotonic()

    def current_epoch(self) -> int:
        with self._lock:
            return self._goal_epoch

    def current_cursor(self) -> int:
        with self._lock:
            return self._cursor

    def bump_epoch(self, reason: str = "") -> int:
        """原子递增 ``goal_epoch``，用于毫秒级作废飞行中的旧规划与旧航点。"""
        with self._cond:
            self._goal_epoch += 1
            self._last_epoch_reason = str(reason or "").strip()[:80]
            self._updated_mono = time.monotonic()
            epoch = self._goal_epoch
            self._cond.notify_all()
            return epoch

    def set_active_goal(self, goal: Mapping[str, Any] | None) -> None:
        with self._cond:
            self._active_goal = dict(goal) if isinstance(goal, Mapping) else None
            self._updated_mono = time.monotonic()
            self._cond.notify_all()

    def set_speech_state(
        self,
        *,
        user_speaking: bool | None = None,
        avatar_speaking: bool | None = None,
    ) -> dict[str, Any]:
        with self._cond:
            if user_speaking is not None:
                self._user_speaking = bool(user_speaking)
            if avatar_speaking is not None:
                self._avatar_speaking = bool(avatar_speaking)
            self._updated_mono = time.monotonic()
            self._cond.notify_all()
            return {
                "user_speaking": self._user_speaking,
                "avatar_speaking": self._avatar_speaking,
            }

    def update_memory_context(
        self,
        *,
        drive_state: Mapping[str, Any] | None = None,
        memory_digest: str | None = None,
        recent_episodes: list[dict[str, Any]] | None = None,
    ) -> None:
        """同步中层内驱力与空间情景记忆摘要至共享黑板，供主脑与 UI 实时读取。"""
        with self._cond:
            if isinstance(drive_state, Mapping):
                self._drive_state = dict(drive_state)
            if memory_digest is not None:
                self._memory_digest = " ".join(str(memory_digest).split()).strip()[:260]
            if recent_episodes is not None:
                self._recent_episodes = [
                    dict(item) for item in recent_episodes[:8] if isinstance(item, Mapping)
                ]
            self._updated_mono = time.monotonic()
            self._cond.notify_all()

    def is_conversation_busy(self) -> bool:
        with self._lock:
            return bool(self._user_speaking or self._avatar_speaking)

    def update_brief(
        self,
        brief: str,
        *,
        locomotion_state: str | None = None,
        segment_progress: float | None = None,
        pose: Mapping[str, Any] | None = None,
        emit_mirror: bool = True,
        force_mirror: bool = False,
    ) -> bool:
        """更新实时身体简报，并在内容变化或 TTL 临近刷新时发一条 ``mirror_only`` 事件。"""
        clean = " ".join(str(brief or "").split()).strip()[:180]
        now = time.monotonic()
        with self._cond:
            if clean:
                self._body_brief = clean
            if locomotion_state is not None:
                self._locomotion_state = str(locomotion_state).strip()[:32] or "idle"
            if segment_progress is not None:
                self._segment_progress = max(0.0, min(1.0, _finite_float(segment_progress, 0.0)))
            norm_pose = normalize_pose_snapshot(pose)
            if norm_pose is not None:
                self._last_pose = norm_pose
            self._updated_mono = now

            if not emit_mirror or not self._body_brief:
                return False
            changed = self._body_brief != self._last_mirror_brief
            stale = (now - self._last_mirror_mono) >= self._mirror_refresh_s
            if not (force_mirror or changed or stale):
                return False
            self._last_mirror_brief = self._body_brief
            self._last_mirror_mono = now
            self._append_event_locked(
                tier="mirror_only",
                kind="body_brief",
                payload={
                    "brief": self._body_brief,
                    "locomotion_state": self._locomotion_state,
                    "segment_progress": round(self._segment_progress, 3),
                    "active_goal": dict(self._active_goal) if self._active_goal else None,
                    "pose": dict(self._last_pose) if self._last_pose else None,
                    "drive": dict(self._drive_state) if self._drive_state else None,
                    "memory_digest": self._memory_digest,
                },
                epoch=self._goal_epoch,
            )
            return True

    def publish_event(
        self,
        tier: str,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        epoch: int | None = None,
    ) -> dict[str, Any]:
        clean_tier = str(tier or "").strip().lower()
        if clean_tier not in VALID_EVENT_TIERS:
            raise ValueError(f"unsupported blackboard event tier: {tier!r}")
        clean_kind = str(kind or "event").strip()[:64] or "event"
        with self._cond:
            ev_epoch = self._goal_epoch if epoch is None else int(epoch)
            return self._append_event_locked(
                tier=clean_tier,
                kind=clean_kind,
                payload=dict(payload) if isinstance(payload, Mapping) else {},
                epoch=ev_epoch,
            )

    def _append_event_locked(
        self,
        *,
        tier: str,
        kind: str,
        payload: dict[str, Any],
        epoch: int,
    ) -> dict[str, Any]:
        self._cursor += 1
        event = {
            "cursor": self._cursor,
            "ts": round(time.time(), 3),
            "epoch": int(epoch),
            "tier": tier,
            "kind": kind,
            "payload": payload,
        }
        self._events.append(event)
        self._cond.notify_all()
        return event

    def poll_events(
        self,
        after_cursor: int = 0,
        *,
        timeout_s: float = 15.0,
        limit: int = 32,
        stop_event: threading.Event | None = None,
    ) -> tuple[list[dict[str, Any]], int, bool]:
        """阻塞等待新事件或超时；停机/关闭时 <50 ms 内返回。"""
        try:
            since = max(0, int(after_cursor))
        except (TypeError, ValueError):
            since = 0
        lim = max(1, min(128, int(limit)))
        deadline = time.monotonic() + max(0.0, float(timeout_s))

        with self._cond:
            while True:
                items = [ev for ev in self._events if ev["cursor"] > since]
                if items:
                    batch = items[:lim]
                    return batch, batch[-1]["cursor"], self._closed
                if self._closed or (stop_event is not None and stop_event.is_set()):
                    return [], self._cursor, True
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return [], self._cursor, self._closed
                # 分片等待：兼容外部 stop_event，避免停机被长 timeout 挂住。
                self._cond.wait(timeout=min(remaining, 0.2))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "goal_epoch": self._goal_epoch,
                "last_epoch_reason": self._last_epoch_reason,
                "cursor": self._cursor,
                "body_brief": self._body_brief,
                "locomotion_state": self._locomotion_state,
                "segment_progress": round(self._segment_progress, 3),
                "user_speaking": self._user_speaking,
                "avatar_speaking": self._avatar_speaking,
                "active_goal": dict(self._active_goal) if self._active_goal else None,
                "pose": dict(self._last_pose) if self._last_pose else None,
                "drive": dict(self._drive_state) if self._drive_state else None,
                "memory_digest": self._memory_digest,
                "recent_episodes": [dict(item) for item in self._recent_episodes],
                "closed": self._closed,
            }

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
