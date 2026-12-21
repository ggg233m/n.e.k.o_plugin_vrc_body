"""把 N.E.K.O 宿主实时抽出的内联 ``[m: ...]`` 动作标签转发给后端 ARDY。

宿主侧 ``MotionTagStripper`` 在流式输出刚读到 ``]`` 的毫秒级瞬间，就会通过
``motion_tag_observed`` -> 插件事件总线 ``bus.events`` (``type="motion_tag"``)
发出一条事件。本模块在独立后台线程的常驻事件循环上订阅该总线（不可用时自动
降级为高频轻量轮询），去重、过水位闸后立即转发给后端 ``semantic_express``，
由后端按当前行走状态原子决定执行或让权。
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import hashlib
import re
import threading
import time
from typing import Any, Callable, Mapping

# 防御性正则：与宿主 utils/motion_tag_stripper.py 对齐，用于 ChatboxRelay 在旧宿主
# 或磁盘回退路径下兜底剥离 [m: ...] / ［m：...］ 及其紧随的单个分隔空格。
_INLINE_MOTION_TAG_RE = re.compile(
    r"[\[［][mM][:：][^\]］\r\n]{1,160}[\]］][ \u3000]?"
)


def strip_inline_motion_tags(text: str) -> str:
    """从文本中剥离 ``[m: ...]`` 内联动作标签，保留其余括号与正文。"""
    if not text or ("[" not in text and "［" not in text):
        return text or ""
    return _INLINE_MOTION_TAG_RE.sub("", text)


@dataclass(frozen=True)
class MotionTagEvent:
    """一条已校验、准备下发给 ARDY 的内联动作标签事件。"""

    prompt: str
    event_id: str | None
    lanlan_name: str | None
    turn_id: str | None
    timestamp: float | None


def _event_field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        value = record.get(name)
        if value is not None:
            return value
        for nested_key in ("args", "metadata"):
            nested = record.get(nested_key)
            if isinstance(nested, Mapping) and nested.get(name) is not None:
                return nested.get(name)
        return None
    value = getattr(record, name, None)
    if value is not None:
        return value
    for nested_key in ("args", "metadata"):
        nested = getattr(record, nested_key, None)
        if isinstance(nested, Mapping) and nested.get(name) is not None:
            return nested.get(name)
    return None


def extract_motion_tag_event(record: Any) -> MotionTagEvent | None:
    """把事件总线记录归一化为 ``MotionTagEvent``；非动作标签记录返回 ``None``。"""
    ev_type = str(_event_field(record, "type") or "").strip().lower()
    if ev_type != "motion_tag":
        return None
    raw_prompt = (
        _event_field(record, "motion_prompt")
        or _event_field(record, "content")
    )
    if not isinstance(raw_prompt, str):
        return None
    prompt = " ".join(raw_prompt.replace("\x00", "").split()).strip()[:320]
    if not prompt:
        return None
    ts_raw = _event_field(record, "timestamp")
    ts = float(ts_raw) if isinstance(ts_raw, (int, float)) else None
    turn_id_raw = _event_field(record, "turn_id")
    turn_id = str(turn_id_raw).strip() if turn_id_raw else None
    lanlan_raw = _event_field(record, "lanlan_name")
    lanlan_name = str(lanlan_raw).strip() if lanlan_raw else None
    event_id_raw = _event_field(record, "event_id") or _event_field(record, "trace_id")
    if event_id_raw:
        event_id = str(event_id_raw)
    else:
        seed = f"{turn_id or ''}|{ts or ''}|{prompt}"
        event_id = "motion_tag:" + hashlib.sha1(seed.encode("utf-8")).hexdigest()
    return MotionTagEvent(
        prompt=prompt,
        event_id=event_id,
        lanlan_name=lanlan_name,
        turn_id=turn_id,
        timestamp=ts,
    )


class MotionTagRelay:
    """监听宿主 ``bus.events`` 的 ``motion_tag`` 事件并实时下发给后端。"""

    def __init__(
        self,
        *,
        bus_events_getter: Callable[[], Any] | None = None,
        source: Callable[[int, float | None], Any] | None = None,
        dispatch: Callable[[MotionTagEvent], Mapping[str, Any]],
        poll_interval_s: float = 0.12,
        dedupe_repeat_window_s: float = 0.40,
        same_turn_cooldown_s: float = 1.50,
        logger: Any = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._bus_events_getter = bus_events_getter
        self._source = source
        self._dispatch = dispatch
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self._dedupe_repeat_window_s = max(0.0, float(dedupe_repeat_window_s))
        self._same_turn_cooldown_s = max(0.0, float(same_turn_cooldown_s))
        self.logger = logger
        self._clock = clock
        self._wall_clock = wall_clock

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._seen_ids: deque[str] = deque(maxlen=256)
        self._seen_id_set: set[str] = set()
        self._last_seen_ts: float | None = None
        # 水位：忽略插件启动前的历史动作事件，防止重启后突然做旧动作。
        self._started_at_ts: float = self._wall_clock()
        self._mode: str = "idle"
        self._dispatched_count = 0
        self._yielded_count = 0
        self._skipped_count = 0
        self._error_count = 0
        self._last_prompt: str | None = None
        self._last_observed_prompt: str | None = None
        self._last_dispatched_turn_id: str | None = None
        self._last_dispatched_at: float | None = None
        self._last_dispatched_mono: float | None = None
        self._last_reason: str | None = None
        self._last_error: str | None = None
        self._recent: deque[dict[str, Any]] = deque(maxlen=10)

    @property
    def thread_alive(self) -> bool:
        thread = self._thread
        return bool(thread is not None and thread.is_alive())

    def start(self) -> None:
        if self.thread_alive:
            return
        with self._lock:
            self._started_at_ts = max(
                float(self._last_seen_ts or 0.0),
                self._wall_clock(),
            )
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_thread,
            name="neko-motion-tag-relay",
            daemon=True,
        )
        self._thread.start()
        if self.logger is not None:
            self.logger.info("Motion tag relay started")

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None
        with self._lock:
            self._mode = "stopped"

    def _remember(self, event_id: str) -> bool:
        with self._lock:
            if event_id in self._seen_id_set:
                return False
            if len(self._seen_ids) == self._seen_ids.maxlen:
                oldest = self._seen_ids[0]
                self._seen_id_set.discard(oldest)
            self._seen_ids.append(event_id)
            self._seen_id_set.add(event_id)
            return True

    def handle_record(self, record: Any) -> bool:
        """处理单条事件记录；真正下发并被接受时返回 True。"""
        event = extract_motion_tag_event(record)
        if event is None:
            return False

        with self._lock:
            if event.timestamp is not None:
                if self._last_seen_ts is None or event.timestamp > self._last_seen_ts:
                    self._last_seen_ts = event.timestamp
                stale = event.timestamp < self._started_at_ts - 0.5
            else:
                stale = False
        if stale:
            with self._lock:
                self._skipped_count += 1
            return False

        if event.event_id is None or not self._remember(event.event_id):
            return False

        now_mono = self._clock()
        with self._lock:
            if (
                self._dedupe_repeat_window_s > 0.0
                and self._last_prompt == event.prompt
                and self._last_dispatched_mono is not None
                and (now_mono - self._last_dispatched_mono) < self._dedupe_repeat_window_s
            ):
                self._skipped_count += 1
                return False
            # 同一轮发言若在 1.5 s 内连吐两条 [m: ...]，保留第一条清晰动作，
            # 防止十几毫秒后的第二条标签把刚下发的动作瞬间顶掉。
            if (
                self._same_turn_cooldown_s > 0.0
                and event.turn_id
                and event.turn_id == self._last_dispatched_turn_id
                and self._last_dispatched_mono is not None
                and (now_mono - self._last_dispatched_mono) < self._same_turn_cooldown_s
            ):
                self._skipped_count += 1
                self._last_observed_prompt = event.prompt
                self._last_reason = "same_turn_coalesced"
                self._recent.append({
                    "at_unix": round(self._wall_clock(), 3),
                    "prompt": event.prompt,
                    "effective_prompt": event.prompt,
                    "accepted": False,
                    "reason": "same_turn_coalesced",
                })
                if self.logger is not None:
                    self.logger.info(
                        "Motion tag skipped (same_turn_coalesced): %r (turn=%s)",
                        event.prompt,
                        event.turn_id,
                    )
                return False

        try:
            result = self._dispatch(event)
        except Exception as exc:
            with self._lock:
                self._error_count += 1
                self._last_error = str(exc)[:300]
            if self.logger is not None:
                self.logger.warning("Motion tag dispatch failed: %s", exc)
            return False

        accepted = bool(isinstance(result, Mapping) and result.get("accepted"))
        reason = str(result.get("reason") or "") if isinstance(result, Mapping) else ""
        effective_prompt = (
            str(result.get("motion_prompt") or event.prompt)
            if isinstance(result, Mapping)
            else event.prompt
        )
        now_wall = self._wall_clock()
        with self._lock:
            self._last_observed_prompt = event.prompt
            self._last_reason = reason or ("ok" if accepted else "rejected")
            self._recent.append({
                "at_unix": round(now_wall, 3),
                "prompt": event.prompt,
                "effective_prompt": effective_prompt,
                "accepted": accepted,
                "reason": self._last_reason,
            })
            if accepted:
                self._dispatched_count += 1
                self._last_prompt = event.prompt
                self._last_dispatched_turn_id = event.turn_id
                self._last_dispatched_at = now_wall
                self._last_dispatched_mono = now_mono
                self._last_error = None
            elif reason in ("yielded_to_locomotion", "ardy_unavailable"):
                self._yielded_count += 1
            elif reason == "facial_only_prompt":
                self._skipped_count += 1
            else:
                self._error_count += 1
                self._last_error = reason or "rejected"
        if self.logger is not None:
            if accepted:
                if effective_prompt != event.prompt:
                    self.logger.info(
                        "Motion tag -> ARDY accepted: %r -> %r",
                        event.prompt,
                        effective_prompt,
                    )
                else:
                    self.logger.info("Motion tag -> ARDY accepted: %r", event.prompt)
            elif reason in ("yielded_to_locomotion", "ardy_unavailable", "facial_only_prompt"):
                self.logger.info("Motion tag skipped (%s): %r", reason, event.prompt)
            else:
                self.logger.warning("Motion tag rejected (%s): %r", reason or "rejected", event.prompt)
        return accepted

    def poll_once(self) -> int:
        """显式拉取一次事件源（供降级轮询和单元测试使用）。"""
        source = self._source
        if source is None:
            client = self._bus_events_getter() if self._bus_events_getter is not None else None
            if client is None:
                return 0
            with self._lock:
                since_ts = self._last_seen_ts or self._started_at_ts
            try:
                records = client.get(max_count=32, since_ts=since_ts)
                if asyncio.iscoroutine(records):
                    records.close()
                    return 0
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)[:300]
                return 0
        else:
            with self._lock:
                since_ts = self._last_seen_ts or self._started_at_ts
            try:
                records = source(32, since_ts)
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)[:300]
                return 0

        handled = 0
        for rec in list(records or ()):
            if self.handle_record(rec):
                handled += 1
        return handled

    def _run_thread(self) -> None:
        try:
            asyncio.run(self._async_main())
        except Exception as exc:
            with self._lock:
                self._error_count += 1
                self._last_error = f"{type(exc).__name__}: {exc}"[:300]
            if self.logger is not None:
                self.logger.warning("Motion tag relay loop exited: %s", exc)

    async def _async_main(self) -> None:
        watcher = None
        pending: asyncio.Queue[Any] = asyncio.Queue(maxsize=64)
        loop = asyncio.get_running_loop()

        def _enqueue_on_loop(record: Any) -> None:
            try:
                pending.put_nowait(record)
            except asyncio.QueueFull:
                try:
                    pending.get_nowait()
                    pending.put_nowait(record)
                except Exception:
                    pass

        def _enqueue(record: Any) -> None:
            if loop.is_closed():
                return
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                _enqueue_on_loop(record)
            else:
                try:
                    loop.call_soon_threadsafe(_enqueue_on_loop, record)
                except RuntimeError:
                    pass

        def _on_delta(delta: Any) -> None:
            added = getattr(delta, "added", None) or ()
            for rec in added:
                _enqueue(rec)

        async def _poll_once_async() -> int:
            if self._source is not None:
                return await asyncio.to_thread(self.poll_once)
            client = self._bus_events_getter() if self._bus_events_getter is not None else None
            if client is None:
                return 0
            with self._lock:
                since_ts = self._last_seen_ts or self._started_at_ts
            try:
                records = client.get(max_count=32, since_ts=since_ts)
                if asyncio.iscoroutine(records):
                    records = await records
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)[:300]
                return 0
            handled = 0
            for rec in list(records or ()):
                if await asyncio.to_thread(self.handle_record, rec):
                    handled += 1
            return handled

        async def _try_attach_watcher() -> Any:
            if self._bus_events_getter is None:
                return None
            client = self._bus_events_getter()
            if client is None:
                return None
            records = await client.get(max_count=32)
            filtered = records.filter(type="motion_tag")
            w = filtered.watch()
            w.subscribe(on="add")(_on_delta)
            await asyncio.to_thread(w.start)
            return w

        async def _drain_queue() -> None:
            while not pending.empty():
                rec = pending.get_nowait()
                await asyncio.to_thread(self.handle_record, rec)

        next_watcher_retry = 0.0
        try:
            while not self._stop_event.is_set():
                if watcher is None and self._bus_events_getter is not None:
                    now = self._clock()
                    if now >= next_watcher_retry:
                        try:
                            watcher = await _try_attach_watcher()
                            if watcher is not None:
                                with self._lock:
                                    self._mode = "watcher"
                                if self.logger is not None:
                                    self.logger.info("Motion tag relay attached to bus.events watcher")
                        except Exception as exc:
                            watcher = None
                            next_watcher_retry = now + 5.0
                            with self._lock:
                                self._mode = "poll"
                                self._last_error = f"watcher_attach: {type(exc).__name__}: {exc}"[:300]
                if watcher is not None:
                    try:
                        rec = await asyncio.wait_for(pending.get(), timeout=0.25)
                        await asyncio.to_thread(self.handle_record, rec)
                        await _drain_queue()
                    except asyncio.TimeoutError:
                        pass
                else:
                    with self._lock:
                        self._mode = "poll"
                    await _poll_once_async()
                    # 用短周期 sleep 响应 stop_event。
                    await asyncio.sleep(self._poll_interval_s)
        finally:
            if watcher is not None:
                try:
                    await asyncio.to_thread(watcher.stop)
                except Exception:
                    pass

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "thread_alive": self.thread_alive,
                "mode": self._mode,
                "dispatched_count": self._dispatched_count,
                "yielded_count": self._yielded_count,
                "skipped_count": self._skipped_count,
                "error_count": self._error_count,
                "last_prompt": self._last_prompt,
                "last_observed_prompt": self._last_observed_prompt,
                "last_dispatched_at_unix": self._last_dispatched_at,
                "last_reason": self._last_reason,
                "last_error": self._last_error,
                "recent": list(self._recent),
            }
