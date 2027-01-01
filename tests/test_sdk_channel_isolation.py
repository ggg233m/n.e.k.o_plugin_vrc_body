"""SDK 读/控制/急停通道路由回归：只读请求不得阻塞控制，急停不得排在普通控制或读取后面。"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping

import pytest

from sdk.python.vrc_body_sdk import (
    BackendClient,
    RemoteAutonomy,
    RemoteControllerInput,
    RemoteDriverLog,
    RemoteHostVmc,
    RemoteOsc,
    RemoteScheduler,
    RemoteVmcIdle,
    RemoteVision,
)


class _GateServer:
    def __init__(self) -> None:
        self.gates: dict[str, tuple[threading.Event, threading.Event]] = {}
        self.active_actions = 0
        gates = self.gates

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def _reply(self, payload: Mapping[str, Any]) -> None:
                raw = json.dumps(dict(payload)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _handle(self, path: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                gate = gates.get(path)
                if gate is not None:
                    started, release = gate
                    started.set()
                    release.wait(5.0)
                if path in {"/osc/stop_movement", "/osc/cancel", "/input/release", "/autonomy/stop", "/action", "/vision/start"}:
                    self._reply({"accepted": True, "state": "stopped_latched"})
                elif path == "/clips/list":
                    self._reply({"clips": [], "invalid_clips": []})
                elif path == "/awareness":
                    self._reply({"vrchat_osc": {"enabled": True}})
                elif path == "/autonomy":
                    self._reply({"state": "disarmed", "armed": False})
                elif path == "/perception":
                    self._reply({"world": {}, "worker": {}})
                elif path.startswith("/vision/frame") or path.startswith("/semantic/request") or path.startswith("/world/delta") or path == "/snapshot":
                    self._reply({"available": True, "body": {}, "world": {}, "diagnostics": {}, "error": None})
                else:
                    self._reply({"ok": True, "accepted": True})

            def do_GET(self) -> None:
                self._handle(self.path.split("?", 1)[0])

            def do_POST(self) -> None:
                self._handle(self.path.split("?", 1)[0])

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        host, port = self.server.server_address[:2]
        self.url = f"http://{host}:{port}"

    def gate(self, path: str) -> tuple[threading.Event, threading.Event]:
        pair = (threading.Event(), threading.Event())
        self.gates[path] = pair
        return pair

    def close(self) -> None:
        for started, release in list(self.gates.values()):
            release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2.0)


@pytest.fixture()
def gate_server():
    srv = _GateServer()
    try:
        yield srv
    finally:
        srv.close()


def _client(srv: _GateServer) -> BackendClient:
    return BackendClient(url=srv.url, token="test-token", health_timeout_s=0.5)


def _wait_under(seconds: float, fn):
    result: dict[str, Any] = {}

    def run() -> None:
        try:
            result["value"] = fn()
        except BaseException as exc:  # noqa: BLE001
            result["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    return worker.is_alive(), result


def test_blocked_read_does_not_block_stop_movement(gate_server: _GateServer) -> None:
    started, release = gate_server.gate("/world/delta")
    client = _client(gate_server)
    reader = threading.Thread(target=lambda: client.vision.delta(0, wait_ms=250), daemon=True)
    reader.start()
    try:
        assert started.wait(2.0)
        alive, result = _wait_under(0.5, client.osc.stop_movement)
        assert not alive, "急停被 /world/delta 长轮询阻塞"
        assert result.get("value") == (True, None), result
    finally:
        release.set()
        reader.join(2.0)
        client.stop()


def test_blocked_ordinary_control_does_not_block_urgent_stop(gate_server: _GateServer) -> None:
    started, release = gate_server.gate("/action")
    client = _client(gate_server)
    submitter = threading.Thread(target=lambda: client.scheduler.submit("wave"), daemon=True)
    submitter.start()
    try:
        assert started.wait(2.0)
        alive, result = _wait_under(0.5, client.osc.stop_movement)
        assert not alive, "急停排在普通控制请求后"
        assert result.get("value") == (True, None), result
        assert submitter.is_alive(), "普通控制请求应在急停之后仍保持自身在途状态"
        assert client._fast_connection is not client._urgent_connection
    finally:
        release.set()
        submitter.join(2.0)
        client.stop()


def test_urgent_lane_waits_instead_of_timeout_failure(gate_server: _GateServer) -> None:
    started, release = gate_server.gate("/osc/cancel")
    client = _client(gate_server)
    cancellers = threading.Thread(target=client.osc.cancel_scheduled_inputs, daemon=True)
    cancellers.start()
    try:
        assert started.wait(2.0)
        result: dict[str, Any] = {}

        def urgent() -> None:
            result["value"] = client.osc.stop_movement()

        stopper = threading.Thread(target=urgent, daemon=True)
        stopper.start()
        time.sleep(0.2)
        assert stopper.is_alive(), "急停应等待同一急停泳道的前一个请求而不是立即失败"
        assert "value" not in result
        release.set()
        stopper.join(2.0)
        assert not stopper.is_alive()
        assert result.get("value") == (True, None), result
    finally:
        release.set()
        cancellers.join(2.0)
        client.stop()


def test_stop_closes_both_lanes_and_reconnects(gate_server: _GateServer) -> None:
    client = _client(gate_server)
    try:
        assert client.fast_request("POST", "/vision/start", {})["accepted"] is True
        assert client.urgent_request("POST", "/osc/stop_movement", {})["accepted"] is True
        assert client._fast_connection is not None and client._urgent_connection is not None
        assert client._fast_connection is not client._urgent_connection
        client.stop()
        assert client._fast_connection is None and client._urgent_connection is None
        assert client.osc.stop_movement() == (True, None)
    finally:
        client.stop()


class _RecordingClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bool]] = []
        from sdk.python.vrc_body_sdk import RemoteOscConfig

        self.osc_config = RemoteOscConfig()

    def request(self, method: str, path: str, payload=None, *, timeout_s: float = 3.0, concurrent: bool = False):
        self.calls.append((method, path, concurrent))
        if path.startswith("/snapshot"):
            return {
                "vrchat_osc": {"enabled": True},
                "body": {"controller_input": {"mode": "none"}},
                "driver_log": {"enabled": False},
                "idle_relay": {"enabled": False},
                "host_vmc": {"active": False},
                "world": {"available": True},
                "diagnostics": {},
                "control_latency": {"count": 0},
            }
        if path == "/awareness":
            return {"vrchat_osc": {"enabled": True}}
        if path == "/perception":
            return {"world": {}, "worker": {}}
        if path == "/autonomy":
            return {"state": "disarmed"}
        if path == "/world/delta" or path.startswith("/world/delta?"):
            return {"changed": False}
        if path == "/vision/frame" or path.startswith("/vision/frame?") or path == "/semantic/request" or path.startswith("/semantic/request?"):
            return {"available": True}
        return {"accepted": True}

    def fast_request(self, method: str, path: str, payload=None):
        self.calls.append((method, path, False))
        return {"accepted": True}

    def urgent_request(self, method: str, path: str, payload=None):
        self.calls.append((method, path, True))
        return {"accepted": True}


def test_all_read_proxies_use_concurrent_channel() -> None:
    client = _RecordingClient()
    vision = RemoteVision(client)
    scheduler = RemoteScheduler(client)
    osc = RemoteOsc(client)
    controller = RemoteControllerInput(client)
    autonomy = RemoteAutonomy(client)
    driver = RemoteDriverLog(client)
    vmc = RemoteVmcIdle(client)
    host = RemoteHostVmc(client)
    for fn in (
        scheduler.snapshot,
        osc.snapshot,
        osc.awareness,
        controller.snapshot,
        autonomy.snapshot,
        driver.snapshot,
        vmc.snapshot,
        host.snapshot,
        vision.snapshot,
        vision.perception,
        vision.delta,
        vision.frame,
        vision.semantic_request,
    ):
        client.calls.clear()
        fn()
        assert client.calls, fn
        assert all(call[2] is True for call in client.calls), (fn, client.calls)
    client.calls.clear()
    vision.semantic_commit("rid", 1, [{"target_id": "a"}])
    assert client.calls[-1][2] is True
    client.calls.clear()
    vision.ingest({"entities": []})
    assert client.calls[-1][2] is True


def test_urgent_methods_route_to_urgent_lane() -> None:
    client = _RecordingClient()
    osc = RemoteOsc(client)
    controller = RemoteControllerInput(client)
    autonomy = RemoteAutonomy(client)
    scheduler = RemoteScheduler(client)
    scheduler.submit("stop")
    assert client.calls[-1] == ("POST", "/action", True)
    scheduler.submit("turn", {"correction_deg": 1.0})
    assert client.calls[-1] == ("POST", "/action", False)
    osc.stop_movement()
    assert client.calls[-1][0:2] == ("POST", "/osc/stop_movement") and client.calls[-1][2] is True
    osc.cancel_scheduled_inputs()
    assert client.calls[-1][0:2] == ("POST", "/osc/cancel") and client.calls[-1][2] is True
    controller.release("all")
    assert client.calls[-1][0:2] == ("POST", "/input/release") and client.calls[-1][2] is True
    autonomy.stop()
    assert client.calls[-1][0:2] == ("POST", "/autonomy/stop") and client.calls[-1][2] is True


def test_remote_snapshots_request_only_needed_fields() -> None:
    client = _RecordingClient()
    vision = RemoteVision(client)
    scheduler = RemoteScheduler(client)
    osc = RemoteOsc(client)
    controller = RemoteControllerInput(client)
    driver = RemoteDriverLog(client)
    vmc = RemoteVmcIdle(client)
    host = RemoteHostVmc(client)
    expected = {
        scheduler.snapshot: "/snapshot?fields=body,control_latency",
        osc.snapshot: "/snapshot?fields=vrchat_osc",
        controller.snapshot: "/snapshot?fields=body",
        driver.snapshot: "/snapshot?fields=driver_log",
        vmc.snapshot: "/snapshot?fields=idle_relay",
        host.snapshot: "/snapshot?fields=host_vmc",
        vision.snapshot: "/snapshot?fields=world",
    }
    for fn, path in expected.items():
        client.calls.clear()
        fn()
        assert client.calls == [("GET", path, True)], (fn, client.calls)


def test_urgent_missing_falls_back_to_fast_request_and_bad_kind_is_safe() -> None:
    from sdk.python.vrc_body_sdk import _control_request

    class LegacyClient:
        def __init__(self):
            self.calls = []

        def fast_request(self, method, path, payload=None):
            self.calls.append((method, path, payload))
            return {"accepted": True}

    legacy = LegacyClient()
    assert _control_request(legacy, "POST", "/osc/stop_movement", {}, urgent=True) == {"accepted": True}
    assert legacy.calls[-1][1] == "/osc/stop_movement"
    client = _RecordingClient()
    scheduler = RemoteScheduler(client)
    client.calls.clear()
    result = scheduler.submit(["stop"])  # 不可哈希 kind：不得在客户端抛 TypeError，交后端拒绝
    assert client.calls == [("POST", "/action", False)]
    assert "action_id" in result or "accepted" in result
    client.calls.clear()
    scheduler.submit("cancel")
    assert client.calls[-1] == ("POST", "/action", True)


def test_vision_delta_compact_appends_query_flag() -> None:
    client = _RecordingClient()
    RemoteVision(client).delta(3, wait_ms=0, limit=8, compact=True)
    assert client.calls[-1][1].endswith("/world/delta?after_revision=3&wait_ms=0&limit=8&compact=1")
    assert client.calls[-1][2] is True
    RemoteVision(client).delta(3, wait_ms=0, limit=8)
    assert "compact=1" not in client.calls[-1][1]
    assert client.calls[-1][2] is True

