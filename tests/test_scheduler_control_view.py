"""scheduler 轻量控制态/朝向读取/锁外深拷贝回归。"""
from __future__ import annotations

import copy
import threading

import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import scheduler as scheduler_mod
from neko_anyadance_body.backend.config import BodyConfig
from neko_anyadance_body.backend.behavior import expression_admission
from neko_anyadance_body.backend.scheduler import BodyScheduler


class _NullTransport:
    @property
    def local_port(self):
        return None

    def send(self, payload, address):
        pass

    def close(self):
        pass


class _AliveThread:
    def is_alive(self):
        return True


def _scheduler() -> BodyScheduler:
    return BodyScheduler(BodyConfig(), transport=_NullTransport())


def test_submit_path_never_calls_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    sched = _scheduler()
    sched._thread = _AliveThread()  # 跳过“未启动”拒绝，覆盖接受/拒绝两条路径

    def _boom():
        raise AssertionError("submit must not deep-copy the full snapshot")

    monkeypatch.setattr(sched, "snapshot", _boom)
    accepted = sched.submit("turn", {"correction_deg": 1.0})
    assert accepted["accepted"] is True
    assert accepted["state"] == "disabled"
    assert accepted["safety_state"] == "normal"
    rejected = sched.submit("arm_pose", {"side": "right"})
    assert rejected["accepted"] is False
    assert rejected["state"] == "disabled"
    assert "body output cannot accept motions while state is disabled" in rejected["reason"]
    assert rejected["safety_state"] == "normal"
    assert sched.submit("stop")["accepted"] is True
    sched._state = "idle"
    sched._publish_snapshot()
    assert sched.submit("input_axes", {"side": "left", "x": 0.0, "y": 0.0})["accepted"] is True
    assert sched.submit("input_release")["accepted"] is True


def test_not_running_rejection_never_calls_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    sched = _scheduler()
    monkeypatch.setattr(sched, "snapshot", lambda: (_ for _ in ()).throw(AssertionError("snapshot called")))
    result = sched.submit("turn", {"halt": True})
    assert result["accepted"] is False
    assert result["reason"] == "scheduler is not running"
    assert result["state"] == "disabled"
    assert result["safety_state"] == "normal"


def test_control_state_co_published_with_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    sched = _scheduler()
    for state, safety in (("disabled", "normal"), ("idle", "normal"), ("moving", "normal"), ("stopped_latched", "normal"), ("fault_latched", "fault")):
        sched._state = state
        sched._safety_state = safety
        sched._publish_snapshot()
        snap = sched.snapshot()
        assert sched._control_state().state == snap["state"] == state
        assert sched._control_state().safety_state == snap["safety_state"] == safety
        base = (snap.get("behavior") or {}).get("base")
        mode = str(base.get("mode", "")) if isinstance(base, dict) else ""
        assert sched._control_state().behavior_base_mode == mode


def test_expression_admission_minimal_view_matches_full_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    for mode in ("", "clip", "interaction", "sequence", "clip_expression", "gesture", "posing"):
        sched = _scheduler()
        sched._state = "moving"
        sched._safety_state = "normal"
        behavior = {"mode": "moving", "base": {"mode": mode} if mode else None}
        monkeypatch.setattr(sched._behavior, "snapshot", lambda **kw: dict(behavior))
        monkeypatch.setattr(sched, "_build_awareness", lambda now, beh, idle: {})
        sched._publish_snapshot()
        control = sched._control_state()
        assert control.state == "moving"
        assert control.behavior_base_mode == mode
        full = sched._snapshot
        assert full["behavior"]["base"] == ({"mode": mode} if mode else None)
        # 与 submit() 内部构造的最小视图完全一致，但 full 来自真实发布路径
        minimal = {
            "state": control.state,
            "behavior": {
                "base": {"mode": control.behavior_base_mode} if control.behavior_base_mode else None
            },
        }
        for gesture in ("wave", "clap", "dance"):
            assert expression_admission(minimal, gesture) == expression_admission(full, gesture)

def test_snapshot_deepcopy_runs_outside_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    sched = _scheduler()
    sched._publish_snapshot()
    target = sched._snapshot
    entered = threading.Event()
    release = threading.Event()
    real_deepcopy = copy.deepcopy

    def blocking_deepcopy(value, *args, **kwargs):
        if value is target:
            entered.set()
            release.wait(2.0)
        return real_deepcopy(value, *args, **kwargs)

    monkeypatch.setattr(scheduler_mod.copy, "deepcopy", blocking_deepcopy)
    result: dict[str, object] = {}
    reader = threading.Thread(target=lambda: result.setdefault("snap", sched.snapshot()), daemon=True)
    reader.start()
    try:
        assert entered.wait(2.0)
        assert sched._snapshot_lock.acquire(blocking=False), "snapshot deepcopy must not hold the publish lock"
        sched._snapshot_lock.release()
        sched._publish_snapshot()  # 发布不能被一个正在拷贝的读者卡住
        assert sched._snapshot is not target
    finally:
        release.set()
        reader.join(2.0)
    assert isinstance(result["snap"], dict)
    assert result["snap"]["state"] == target["state"]


def test_heading_snapshot_is_lightweight_and_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    sched = _scheduler()
    sched._publish_snapshot()
    fast = sched.heading_snapshot()
    full = sched.snapshot()["heading"]
    assert fast == full
    assert set(fast.keys()) == {
        "yaw_deg", "target_yaw_deg", "turning", "turn_commands", "turn_speed_dps", "max_turn_speed_dps",
    }
    fast["yaw_deg"] = -1.0
    assert sched.heading_snapshot()["yaw_deg"] == full["yaw_deg"]
    monkeypatch.setattr(scheduler_mod.copy, "deepcopy", lambda *a, **k: (_ for _ in ()).throw(AssertionError("deepcopy called")))
    assert sched.heading_snapshot() == full


def test_snapshot_concurrent_readers_are_isolated() -> None:
    sched = _scheduler()
    sched._publish_snapshot()
    outputs: list[dict] = []
    errors: list[BaseException] = []

    def reader() -> None:
        try:
            for _ in range(50):
                snap = sched.snapshot()
                snap["heading"]["yaw_deg"] = -999.0
                snap["behavior"]["base"] = {"mode": "tampered"}
                outputs.append(json_loads_ok(snap))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def json_loads_ok(value):
        import json

        json.loads(json.dumps(value))
        return value

    threads = [threading.Thread(target=reader, daemon=True) for _ in range(4)]
    for t in threads:
        t.start()
    for _ in range(20):
        sched._publish_snapshot()
    for t in threads:
        t.join(3.0)
    assert not errors
    assert len(outputs) == 200
    fresh = sched.snapshot()
    assert fresh["heading"]["yaw_deg"] != -999.0

