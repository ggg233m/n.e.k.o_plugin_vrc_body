"""建图期间按需收起 SteamVR 仪表盘。是否恢复入图始终由 OpenVR 的可见性决定。"""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from typing import Callable


class DashboardAutoClose:
    """每次持续打开只尝试一次。开关随本次后端进程保留，停止建图时清空计时。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._enabled = False
        self._since: float | None = None
        self._state = "idle"
        self._attempt = 0

    def _clear(self) -> None:
        self._since = None
        self._state = "idle"
        self._attempt += 1

    def reset(self) -> None:
        with self._lock:
            self._clear()

    def set_enabled(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise ValueError("enabled 必须是布尔值")
        with self._lock:
            if self._enabled != enabled:
                self._enabled = enabled
                self._clear()

    def status(self) -> dict[str, bool | str]:
        with self._lock:
            return {"enabled": self._enabled, "state": self._state}

    def on_visible(self, now: float, resolve_command: Callable[[], Path],
                   stop: threading.Event) -> None:
        with self._lock:
            if not self._enabled or stop.is_set():
                return
            if self._since is None:
                self._since = now
                self._state = "waiting"
                return
            if self._state == "closing" and now - self._since >= 5.0:
                self._state = "failed"
            if self._state != "waiting" or now - self._since < 2.0:
                return
            self._state = "closing"
            self._since = now
            attempt = self._attempt
        try:
            # 只在传感器所属线程访问 OpenVR。进程启动和等待不能阻塞位姿循环。
            exe = resolve_command()
            threading.Thread(target=self._hide, args=(exe, attempt, stop),
                             name="nav-hide-dashboard", daemon=True).start()
        except Exception:
            self._failed(attempt)

    def _failed(self, attempt: int) -> None:
        with self._lock:
            if attempt == self._attempt:
                self._state = "failed"

    def _hide(self, exe: Path, attempt: int, stop: threading.Event) -> None:
        with self._lock:
            if attempt != self._attempt or stop.is_set() or self._state != "closing":
                return
        try:
            # 只发明确的隐藏命令。用户刚刚手动关掉时，切换命令会把菜单重新打开。
            subprocess.run([str(exe), "--hidedashboard"], check=True, timeout=4,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.SubprocessError):
            self._failed(attempt)
