# -*- coding: utf-8 -*-
"""后端内置 VRChat 本地日志追踪器（``output_log_*.txt`` 增量只读尾随）。

将原本依赖宿主插件推送的 ``vrchat_log`` 能力下沉到后端自身，使独立运行的 ``backend/process.py``
与 N.E.K.O. 薄外壳插件共享同一份权威房间与玩家名单：
- ``Joining wrld_...`` / ``Entering Room: ...`` / ``OnLeftRoom``：切房时立即重置旧房玩家实体并建立来源水位；
- ``OnPlayerJoined`` / ``OnPlayerLeft``：实时增删 ``vrchat:player:<id>`` 实体与离散事件；
- ``Initialized PlayerAPI "<name>" is local`` / ``User Authenticated:``：精确识别本机玩家（``is_local=True``），
  使单人房能够 100% 权威门控 YOLO 幽灵人物误检，多人房直接获得真实玩家名。
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable

from .world_state import (
    VRCHAT_LOG_SOURCE,
    VRCHAT_PLAYER_ID_PREFIX,
    WorldStateStore,
    vrchat_player_entity_id,
)

_RE_JOIN_WORLD = re.compile(r"\[Behaviour\]\s+Joining\s+(wrld_[0-9a-zA-Z_-]+)", re.IGNORECASE)
_RE_ENTER_ROOM = re.compile(r"\[Behaviour\]\s+(?:Entering Room|Joining or Creating Room):\s*(.+?)\s*$")
_RE_LEFT_ROOM = re.compile(r"\[Behaviour\]\s+OnLeftRoom\b")
_RE_PLAYER_JOINED = re.compile(r"\[Behaviour\]\s+OnPlayerJoined\s+(.+?)\s*$")
_RE_PLAYER_LEFT = re.compile(r"\[Behaviour\]\s+OnPlayerLeft\s+(.+?)\s*$")
_RE_LOCAL_PLAYER_API = re.compile(r'\[Behaviour\]\s+Initialized PlayerAPI\s+"([^"]+)"\s+is\s+local\b')
_RE_USER_AUTH = re.compile(r"\bUser Authenticated:\s*(.+?)\s*(?:\(usr_[0-9a-zA-Z_-]+\))?\s*$")
_RE_TRAILING_UID = re.compile(r"^(.*?)\s*\((usr_[0-9a-zA-Z_-]+)\)\s*$")


def default_vrchat_log_dir() -> Path:
    """返回 Windows 下 VRChat 默认 ``output_log_*.txt`` 目录（可被 ``VRC_LOG_DIR`` 覆盖）。"""
    env_dir = str(os.getenv("VRC_LOG_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    local_low = os.path.expandvars(r"%USERPROFILE%\AppData\LocalLow\VRChat\VRChat")
    return Path(local_low)


def _split_name_and_uid(raw: str) -> tuple[str, str]:
    """解析 ``DisplayName (usr_xxx)`` 或旧版 ``DisplayName``，返回 ``(display_name, stable_key)``。"""
    text = str(raw or "").strip()
    m = _RE_TRAILING_UID.match(text)
    if m:
        name = m.group(1).strip() or m.group(2).strip()
        uid = m.group(2).strip()
        return name[:64], uid
    name = text[:64]
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_").lower() or "player"
    return name, f"name_{slug[:48]}"


class VRChatLogWatcher:
    """只读追踪最新 ``output_log_*.txt`` 并同步权威房间与玩家名单到 ``WorldStateStore``。"""

    def __init__(
        self,
        world_state: WorldStateStore,
        *,
        log_dir: str | Path | None = None,
        poll_interval_s: float = 0.5,
        heartbeat_s: float = 20.0,
        logger: Any = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._world_state = world_state
        self._log_dir = Path(log_dir) if log_dir is not None else default_vrchat_log_dir()
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self._heartbeat_s = max(5.0, min(45.0, float(heartbeat_s)))
        self._logger = logger
        self._clock = clock or time.monotonic

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._active_file: Path | None = None
        self._offset: int = 0
        self._partial: str = ""
        self._active: bool = False
        self._world_id: str | None = None
        self._room_name: str | None = None
        self._local_name: str | None = None
        # entity_id -> {"entity_id", "user_id", "display_name", "is_local"}
        self._players: dict[str, dict[str, Any]] = {}
        self._last_sync_at: float = -1e9
        self._last_heartbeat_at: float = -1e9
        self._lines_parsed: int = 0
        self._last_error: str | None = None

    @property
    def active(self) -> bool:
        with self._lock:
            return bool(self._active)

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
        try:
            self.poll_once()
        except Exception as exc:  # noqa: BLE001 - 启动首扫失败不阻断后端
            with self._lock:
                self._last_error = f"{type(exc).__name__}: {exc}"[:240]
        thread = threading.Thread(
            target=self._run_loop,
            name="vrchat-log-watcher",
            daemon=True,
        )
        with self._lock:
            self._thread = thread
        thread.start()

    def stop(self, timeout_s: float = 1.5) -> None:
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.1, float(timeout_s)))

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self._poll_interval_s):
            try:
                self.poll_once()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"[:240]

    def _pick_latest_log(self) -> Path | None:
        try:
            if not self._log_dir.is_dir():
                return None
            best: tuple[float, str, Path] | None = None
            with os.scandir(self._log_dir) as it:
                for entry in it:
                    name = entry.name
                    if not (name.startswith("output_log_") and name.endswith(".txt")):
                        continue
                    try:
                        st = entry.stat()
                    except OSError:
                        continue
                    cand = (float(st.st_mtime), name, Path(entry.path))
                    if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                        best = cand
            return None if best is None else best[2]
        except OSError:
            return None

    def _make_entity_payload(self, rec: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": rec["entity_id"],
            "label": "player",
            "confidence": 1.0,
            "state": "in_world",
            "attributes": {
                "display_name": rec["display_name"],
                "name": rec["display_name"],
                "user_id": rec["user_id"],
                "is_local": bool(rec["is_local"]),
                "is_self": bool(rec["is_local"]),
            },
            "source": [VRCHAT_LOG_SOURCE],
            "ttl_s": 50.0,
        }

    def _apply_line(
        self,
        line: str,
        *,
        live_emit: bool,
    ) -> None:
        s = line.strip()
        if not s:
            return
        self._lines_parsed += 1

        m_auth = _RE_USER_AUTH.search(s)
        if m_auth:
            uname = m_auth.group(1).strip()
            if uname:
                self._local_name = uname
                self._mark_local_by_name(uname, live_emit=live_emit)
            return

        if "[Behaviour]" not in s:
            return

        m_join_w = _RE_JOIN_WORLD.search(s)
        if m_join_w:
            self._world_id = m_join_w.group(1).lower()
            self._room_name = None
            self._players.clear()
            if live_emit:
                self._world_state.remove_entities_by_source(
                    VRCHAT_LOG_SOURCE, prefix=VRCHAT_PLAYER_ID_PREFIX,
                )
                self._last_sync_at = self._clock()
            return

        m_enter = _RE_ENTER_ROOM.search(s)
        if m_enter:
            rname = m_enter.group(1).strip()
            if rname:
                self._room_name = rname[:96]
            return

        if _RE_LEFT_ROOM.search(s):
            self._players.clear()
            if live_emit:
                self._world_state.remove_entities_by_source(
                    VRCHAT_LOG_SOURCE, prefix=VRCHAT_PLAYER_ID_PREFIX,
                )
                self._last_sync_at = self._clock()
            return

        m_local = _RE_LOCAL_PLAYER_API.search(s)
        if m_local:
            lname = m_local.group(1).strip()
            if lname:
                self._local_name = lname
                self._mark_local_by_name(lname, live_emit=live_emit)
            return

        m_pj = _RE_PLAYER_JOINED.search(s)
        if m_pj:
            dname, uid = _split_name_and_uid(m_pj.group(1))
            if not dname:
                return
            eid = vrchat_player_entity_id(uid)
            is_local = bool(self._local_name and dname.lower() == self._local_name.lower())
            rec = {
                "entity_id": eid,
                "user_id": uid,
                "display_name": dname,
                "is_local": is_local,
            }
            self._players[eid] = rec
            if live_emit:
                ev_list = [] if is_local else [{
                    "type": "player_joined",
                    "target_id": eid,
                    "confidence": 1.0,
                    "data": {"display_name": dname},
                    "source": VRCHAT_LOG_SOURCE,
                }]
                self._world_state.ingest(
                    entities=[self._make_entity_payload(rec)],
                    events=ev_list,
                    source=VRCHAT_LOG_SOURCE,
                )
                self._last_sync_at = self._clock()
            return

        m_pl = _RE_PLAYER_LEFT.search(s)
        if m_pl:
            dname, uid = _split_name_and_uid(m_pl.group(1))
            eid = vrchat_player_entity_id(uid)
            removed = self._players.pop(eid, None)
            if removed is None and dname:
                for k_id, rec in list(self._players.items()):
                    if str(rec.get("display_name") or "").lower() == dname.lower():
                        eid = k_id
                        removed = self._players.pop(k_id, None)
                        break
            if live_emit and removed is not None:
                is_local = bool(removed.get("is_local"))
                ev_list = [] if is_local else [{
                    "type": "player_left",
                    "target_id": eid,
                    "confidence": 1.0,
                    "data": {"display_name": removed.get("display_name") or dname},
                    "source": VRCHAT_LOG_SOURCE,
                }]
                self._world_state.ingest(
                    entities=(),
                    events=ev_list,
                    source=VRCHAT_LOG_SOURCE,
                    remove_entity_ids=[eid],
                    remove_source=VRCHAT_LOG_SOURCE,
                )
                self._last_sync_at = self._clock()

    def _mark_local_by_name(self, name: str, *, live_emit: bool) -> None:
        low = name.strip().lower()
        if not low:
            return
        updated: list[dict[str, Any]] = []
        for rec in self._players.values():
            if str(rec.get("display_name") or "").lower() == low and not rec.get("is_local"):
                rec["is_local"] = True
                updated.append(rec)
        if live_emit and updated:
            self._world_state.ingest(
                entities=[self._make_entity_payload(r) for r in updated],
                source=VRCHAT_LOG_SOURCE,
            )
            self._last_sync_at = self._clock()

    def _flush_full_snapshot_locked(self) -> None:
        """首次载入或换日志文件后，一次性把最终当前房态原子同步到 ``WorldStateStore``。"""
        self._world_state.remove_entities_by_source(
            VRCHAT_LOG_SOURCE, prefix=VRCHAT_PLAYER_ID_PREFIX,
        )
        if self._players:
            self._world_state.ingest(
                entities=[self._make_entity_payload(r) for r in self._players.values()],
                source=VRCHAT_LOG_SOURCE,
            )
        now = self._clock()
        self._last_sync_at = now
        self._last_heartbeat_at = now

    def poll_once(self) -> dict[str, Any]:
        """执行一次只读增量轮询（支持文件切换、截断重读与保活心跳）。"""
        latest = self._pick_latest_log()
        now = self._clock()
        with self._lock:
            if latest is None:
                self._active = False
                self._active_file = None
                self._offset = 0
                self._partial = ""
                return self.status()

            switched = (self._active_file is None or latest != self._active_file)
            try:
                size = latest.stat().st_size
            except OSError as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"[:240]
                return self.status()

            if not switched and size < self._offset:
                switched = True

            if switched:
                self._active_file = latest
                self._offset = 0
                self._partial = ""
                self._world_id = None
                self._room_name = None
                self._local_name = None
                self._players.clear()

            if size > self._offset:
                try:
                    with latest.open("rb") as f:
                        f.seek(self._offset)
                        chunk = f.read(size - self._offset)
                    self._offset += len(chunk)
                except OSError as exc:
                    self._last_error = f"{type(exc).__name__}: {exc}"[:240]
                    return self.status()

                text = self._partial + chunk.decode("utf-8", errors="replace")
                lines = text.splitlines(keepends=True)
                self._partial = ""
                if lines and not (lines[-1].endswith("\n") or lines[-1].endswith("\r")):
                    self._partial = lines.pop()

                live_emit = not switched
                for raw_line in lines:
                    self._apply_line(raw_line, live_emit=live_emit)
                self._active = True
                self._last_error = None
                if switched:
                    self._flush_full_snapshot_locked()
            else:
                self._active = True
                if switched:
                    self._flush_full_snapshot_locked()
                elif (now - self._last_heartbeat_at) >= self._heartbeat_s:
                    # WorldEntity.ttl_s 上限 60 s：定期轻量保活在房玩家，避免长停期间过期
                    if self._players:
                        self._world_state.ingest(
                            entities=[self._make_entity_payload(r) for r in self._players.values()],
                            source=VRCHAT_LOG_SOURCE,
                        )
                    self._last_heartbeat_at = now
            return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            others = sorted(
                str(r["display_name"])
                for r in self._players.values()
                if not r.get("is_local")
            )
            return {
                "active": bool(self._active),
                "world_id": self._world_id,
                "room_name": self._room_name,
                "local_player": self._local_name,
                "other_players_count": len(others),
                "other_players": others[:16],
                "log_file": None if self._active_file is None else self._active_file.name,
                "lines_parsed": int(self._lines_parsed),
                "last_error": self._last_error,
            }


__all__ = ["VRChatLogWatcher", "default_vrchat_log_dir"]
