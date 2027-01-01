"""P1 状态接口回归：快照复用/字段过滤、cognition 注入、JSON 快路径。"""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.service import BackendService
from neko_anyadance_body.backend.cognition import CognitionRuntime


def _make_service():
    svc = BackendService.__new__(BackendService)
    calls: Counter[str] = Counter()
    cog_calls: list[dict] = []

    class Fake:
        def __init__(self, name, factory):
            self.name = name
            self.factory = factory

        def snapshot(self):
            calls[self.name] += 1
            return self.factory()

    svc.scheduler = Fake("scheduler", lambda: {
        "state": "idle", "safety_state": "normal", "output_enabled": True,
        "current_action": None, "queue_length": 0,
        "udp": {"sent_packets": 3, "send_failures": 1, "local_port": 5000},
        "metrics": {"actual_hz": 120.0},
    })
    svc.driver_log = Fake("driver_log", lambda: {"enabled": False, "senders": [], "connection": "none"})
    svc.osc = Fake("osc", lambda: {"enabled": True, "connection": "ok", "received_packets": 2, "parameter_count": 3, "send_failures": 0})
    svc.vmc_idle = Fake("vmc_idle", lambda: {"enabled": False})
    svc._idle_source = None
    svc.vision = Fake("vision", lambda: {
        "available": True, "status": {"entity_count": 1, "event_count": 2, "last_observation_age_ms": 5},
        "vision": {"enabled": True}, "entities": [], "events": [],
    })

    def worker_status():
        calls["worker"] += 1
        return {"running": True}

    svc._vision_worker_status = worker_status

    def cognition_snapshot(**kwargs):
        cog_calls.append(kwargs)
        return {"state": {"sources": kwargs.get("source_status", {})}}

    svc.cognition = SimpleNamespace(snapshot=cognition_snapshot)
    svc.action_timeline_status = lambda: {"ok": True}
    svc.ardy_status = lambda: {"available": False}
    svc.host_vmc = Fake("host_vmc", lambda: {"managed": False, "active": False})
    svc.autonomy = Fake("autonomy", lambda: {"state": "disarmed"})
    svc.navigator = Fake("navigation", lambda: {"running": False})
    svc.turn_trace_snapshot = lambda: {}
    svc.control_metrics_snapshot = lambda: {"count": 0}
    svc.navmesh = SimpleNamespace(stereo_backend_status=lambda: {"backend": "sgbm"})
    svc._started = True
    svc.dry_run = False
    svc._last_error = None
    svc.config = SimpleNamespace(
        host="127.0.0.1", port=1234, rate_hz=120.0,
        behavior=SimpleNamespace(prefer_vmd_expressions=True),
        vmc_idle=SimpleNamespace(listen_host="127.0.0.1", listen_port=1),
        vrchat_osc=SimpleNamespace(send_host="127.0.0.1", send_port=9000, listen_host="127.0.0.1", listen_port=9001),
        driver_log=SimpleNamespace(multicast_group="239.0.0.1", listen_port=9002),
    )
    return svc, calls, cog_calls


def test_full_snapshot_collects_each_subsystem_once_and_reuses_for_cognition() -> None:
    svc, calls, cog_calls = _make_service()
    snap = BackendService.snapshot(svc)
    assert set(snap) == set(BackendService._SNAPSHOT_FIELD_ORDER)
    for name in ("scheduler", "driver_log", "osc", "vmc_idle", "vision", "worker"):
        assert calls[name] == 1, (name, calls[name])
    assert len(cog_calls) == 1
    sources = cog_calls[0]["source_status"]
    assert sources["body"]["state"] == "idle"
    assert sources["vrchat_osc"]["enabled"] is True
    assert sources["vmc_idle"]["enabled"] is False
    assert sources["world"]["entity_count"] == 1
    assert sources["vision_worker"] == {"running": True}
    # 服务层输出结构不变
    assert snap["body"]["runtime_config"]["rate_hz"] == 120.0
    assert snap["idle_relay"] == {"enabled": False}
    assert snap["backend"]["started"] is True


def test_snapshot_fields_build_only_requested_sections() -> None:
    svc, calls, cog_calls = _make_service()
    only_osc = BackendService.snapshot(svc, ["vrchat_osc"])
    assert list(only_osc) == ["vrchat_osc"]
    assert only_osc["vrchat_osc"]["enabled"] is True
    assert calls["osc"] == 1
    assert calls["scheduler"] == 0 and calls["vision"] == 0 and calls["driver_log"] == 0
    assert cog_calls == []

    svc, calls, _ = _make_service()
    partial = BackendService.snapshot(svc, ["body", "control_latency", "world"])
    assert list(partial) == ["body", "world", "control_latency"]
    assert partial["body"]["runtime_config"]["anyadance_target"] == "127.0.0.1:1234"
    assert partial["control_latency"] == {"count": 0}
    assert calls["scheduler"] == 1 and calls["driver_log"] == 1
    assert calls["osc"] == 0 and calls["vmc_idle"] == 0
    assert calls["vision"] == 1

    with pytest.raises(ValueError):
        BackendService.snapshot(svc, ["body", "not_a_section"])
    assert set(BackendService.snapshot(svc, [])) == set(BackendService._SNAPSHOT_FIELD_ORDER)


def test_cognition_snapshot_accepts_injected_sources_without_calling_provider() -> None:
    calls = []

    def provider():
        calls.append("provider")
        return {"body": {"state": "idle"}}

    runtime = CognitionRuntime(provider, clock=lambda: 10.0)
    injected = {"body": {"state": "moving"}}
    out = runtime.snapshot(source_status=injected)
    assert calls == []
    sources = out["state"]["sources"]
    assert sources["body"]["runtime"]["state"] == "moving"
    runtime.snapshot()
    assert calls == ["provider"]


def test_process_dumps_json_fast_path_equivalence(monkeypatch) -> None:
    from neko_anyadance_body.backend import process as proc

    for value in ({"a": 1, "b": [1, 2, {"c": "中文"}]}, {"t": (1, 2)}, {"x": 0.5}):
        assert proc._dumps_json(value) == __import__("json").dumps(
            proc._json_safe(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert proc._dumps_json({"v": bad}) == '{"v":null}'
    # 正常负载不调用 _json_safe（快路径不重建对象树）
    real = proc._json_safe
    monkeypatch.setattr(proc, "_json_safe", lambda v: (_ for _ in ()).throw(AssertionError("fallback called")))
    assert proc._dumps_json({"ok": [1, 2, 3]}) == '{"ok":[1,2,3]}'
    monkeypatch.setattr(proc, "_json_safe", real)
    assert proc._dumps_json({"v": float("nan")}) == '{"v":null}'
    with pytest.raises(TypeError):
        proc._dumps_json({"bad": object()})


def test_world_delta_compact_omits_bulk_fields_but_keeps_safety_fields() -> None:
    from neko_anyadance_body.backend.world_state import WorldStateStore

    store = WorldStateStore(clock=lambda: 1.0)
    store.ingest(
        entities=[{"id": "world:cup", "label": "cup", "source": "world_sim"}],
        events=[{"type": "world_changed", "target_id": "world:cup", "source": "world_sim"}],
        source="world_sim",
    )
    full = store.delta(0, wait_ms=0, limit=16)
    compact = store.delta(0, wait_ms=0, limit=16, compact=True)
    assert "entities" in full["world"]
    for key in ("entities", "memory", "backends"):
        assert key not in compact["world"], key
    for key in ("available", "uncertainties", "status", "events"):
        assert key in compact["world"], key
    assert compact["world"]["events"] == full["world"]["events"]
    assert compact["changes"] == full["changes"]
    assert compact["journal"] == full["journal"]
    # 默认协议未变
    assert full["world"]["entities"]


def test_perception_exposes_opencv_thread_config() -> None:
    svc = SimpleNamespace(
        _opencv_threads={"requested": 8, "applied": True, "threads": 8, "error": None},
        vision=SimpleNamespace(snapshot=lambda: {"available": True}),
        navigator=SimpleNamespace(snapshot=lambda: {"running": False}),
        _vision_worker_status=lambda: {"running": True},
    )
    out = BackendService.perception(svc)
    assert out["opencv_threads"]["requested"] == 8
    assert out["opencv_threads"]["applied"] is True
    assert out["worker"] == {"running": True}


def test_cpu_clock_helpers_tolerate_missing_thread_time(monkeypatch) -> None:
    import time as real_time
    from neko_anyadance_body.backend import nav_online as nav_mod

    fake = SimpleNamespace(
        perf_counter=real_time.perf_counter, monotonic=real_time.monotonic,
        sleep=real_time.sleep,
    )
    monkeypatch.setattr(nav_mod, "time", fake)
    assert nav_mod._cpu_clock_now() is None
    assert nav_mod._cpu_elapsed_ms(None) is None
    assert nav_mod._cpu_elapsed_ms(1.0, 2.0) == pytest.approx(1000.0)


def test_world_delta_service_passes_compact_and_keeps_autonomy_inputs() -> None:
    seen = []

    class FakeVision:
        def __init__(self):
            self.got = []

        def delta(self, after, *, wait_ms=250, limit=16, compact=False):
            self.got.append((after, wait_ms, limit, compact))
            return {
                "revision": 2, "changed": True,
                "world": {"available": True, "status": {"revision": 2}, "events": [{"type": "world_changed"}]},
                "changes": {"entities": []}, "journal": {"entries": []},
            }

    svc = BackendService.__new__(BackendService)
    svc.vision = FakeVision()
    svc.autonomy = SimpleNamespace(update_world=lambda world: seen.append(world))
    svc.navigator = SimpleNamespace(snapshot=lambda: {"running": False})
    out = BackendService.world_delta(svc, 1, wait_ms=0, limit=8, compact=True)
    assert svc.vision.got == [(1, 0, 8, True)]
    assert seen == [{"available": True, "status": {"revision": 2}, "events": [{"type": "world_changed"}]}]
    assert out["navigation"] == {"running": False}
    out_default = BackendService.world_delta(svc, 1, wait_ms=0, limit=8)
    assert svc.vision.got[-1] == (1, 0, 8, False)
    assert out_default["world"]["available"] is True
    # 默认 compact=False 时只传旧参数（兼容不接受 compact 关键字的旧 vision 桩）
    class OldVision:
        def __init__(self): self.called = False
        def delta(self, after, *, wait_ms=250, limit=16):
            self.called = True
            return {"world": {"available": True}, "navigation": {}}
    svc.vision = OldVision()
    svc.navigator = SimpleNamespace(snapshot=lambda: {"running": True})
    BackendService.world_delta(svc, 0, wait_ms=0, limit=8)
    assert svc.vision.called is True

