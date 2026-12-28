"""不触碰真实 SteamVR 的仪表盘自动关闭回归测试。"""
from pathlib import Path
import subprocess
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import nav_dashboard, openvr_source
from neko_anyadance_body.backend.nav_dashboard import DashboardAutoClose
from neko_anyadance_body.backend.nav_online import OpenVRSensors


def test_close_once_per_open_and_wait_for_confirmation(monkeypatch, tmp_path):
    close = DashboardAutoClose()
    stop = threading.Event()
    exe = tmp_path / "vrcmd.exe"
    resolve = Mock(return_value=exe)
    called = threading.Event()
    run = Mock(side_effect=lambda *a, **kw: called.set())
    monkeypatch.setattr(nav_dashboard.subprocess, "run", run)
    for t in (0, 10):
        close.on_visible(t, resolve, stop)
    resolve.assert_not_called()
    close.set_enabled(True)
    for t in (11, 12.99):
        close.on_visible(t, resolve, stop)
    resolve.assert_not_called()
    close.on_visible(13, resolve, stop)
    assert called.wait(1)
    assert run.call_args.args[0] == [str(exe), "--hidedashboard"]
    assert run.call_args.kwargs["timeout"] == 4
    # 命令返回不代表仪表盘已隐藏。持续可见时不刷命令，超时后给出手动关闭提示。
    close.on_visible(14, resolve, stop)
    assert close.status()["state"] == "closing"
    for t in (19, 50):
        close.on_visible(t, resolve, stop)
    assert close.status()["state"] == "failed"
    run.assert_called_once()
    close.reset()
    assert close.status() == {"enabled": True, "state": "idle"}
    called.clear()
    for t in (51, 53):
        close.on_visible(t, resolve, stop)
    assert called.wait(1)
    assert run.call_count == 2


def test_cancel_wait_and_reject_old_result():
    close = DashboardAutoClose()
    stop = threading.Event()
    resolve = Mock(side_effect=RuntimeError("场景不匹配"))
    close.set_enabled(True)
    close.on_visible(0, resolve, stop)
    close.set_enabled(False)
    close.on_visible(3, resolve, stop)
    close.set_enabled(True)
    close.on_visible(4, resolve, stop)
    stop.set()
    close.on_visible(7, resolve, stop)
    resolve.assert_not_called()
    close.reset()
    stop = threading.Event()
    for t in (8, 10, 18):
        close.on_visible(t, resolve, stop)
    resolve.assert_called_once()
    assert close.status()["state"] == "failed"


def test_command_error_and_stale_completion(monkeypatch):
    close = DashboardAutoClose()
    close.set_enabled(True)
    stop = threading.Event()
    # 同步执行模拟子进程，精确复现旧会话命令在新会话开始后才返回。
    monkeypatch.setattr(nav_dashboard.threading, "Thread",
                        lambda target, args, **kw: SimpleNamespace(start=lambda: target(*args)))
    run = Mock(side_effect=FileNotFoundError())
    monkeypatch.setattr(nav_dashboard.subprocess, "run", run)
    for t in (0, 2):
        close.on_visible(t, lambda: Path("vrcmd.exe"), stop)
    assert close.status()["state"] == "failed"

    def timeout(*args, **kwargs):
        close.reset()
        raise subprocess.TimeoutExpired("vrcmd", 4)

    run.side_effect = timeout
    close.reset()
    for t in (4, 6):
        close.on_visible(t, lambda: Path("vrcmd.exe"), stop)
    assert close.status()["state"] == "idle"


def test_command_requires_vrchat_and_runtime_path(monkeypatch, tmp_path):
    sensors = OpenVRSensors()
    sensors._vr = SimpleNamespace(getRuntimePath=lambda: str(tmp_path))
    monkeypatch.setattr(openvr_source, "vrchat_scene", lambda _: False)
    with pytest.raises(RuntimeError):
        sensors.dashboard_command()
    monkeypatch.setattr(openvr_source, "vrchat_scene", lambda _: True)
    assert sensors.dashboard_command() == tmp_path / "bin" / "win64" / "vrcmd.exe"
    sensors._vr.getRuntimePath = lambda: ""
    with pytest.raises(RuntimeError):
        sensors.dashboard_command()
