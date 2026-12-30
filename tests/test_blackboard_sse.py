from __future__ import annotations

import threading
import time
import unittest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.blackboard import BodyBlackboard, normalize_pose_snapshot
from sdk.python.vrc_body_sdk import BackendClient, BackendEventStream
from neko_anyadance_body.backend.process import BackendHttpServer, StandaloneConfigStore


class _StubService:
    def __init__(self) -> None:
        self.blackboard = BodyBlackboard(mirror_refresh_s=60.0)
        self._http_client_addr = None

    def blackboard_snapshot(self) -> dict:
        return self.blackboard.snapshot()


class BlackboardAndSseTests(unittest.TestCase):
    def test_pose_normalization_and_tiered_events(self) -> None:
        pose = normalize_pose_snapshot({"xy_m": [1.2345, -2.5], "theta_rad": 1.5708, "ts": 10.0})
        self.assertIsNotNone(pose)
        assert pose is not None
        self.assertAlmostEqual(pose["x"], 1.234, places=2)
        self.assertAlmostEqual(pose["y"], -2.5, places=2)
        self.assertAlmostEqual(pose["yaw_deg"], 90.0, places=1)

        bb = BodyBlackboard(mirror_refresh_s=60.0)
        self.assertEqual(bb.current_epoch(), 0)
        e1 = bb.bump_epoch("new_goal")
        self.assertEqual(e1, 1)

        # Identical brief deduplicates until refresh interval
        self.assertTrue(bb.update_brief("正前往圣诞树", locomotion_state="walking", segment_progress=0.4, pose=pose))
        self.assertFalse(bb.update_brief("正前往圣诞树", locomotion_state="walking", segment_progress=0.5))
        self.assertTrue(bb.update_brief("已到圣诞树旁", locomotion_state="idle", segment_progress=1.0))

        bb.publish_event("speak_worthy", "executive_finished", {"text": "到圣诞树旁边啦"})
        events, cursor, closed = bb.poll_events(after_cursor=0, timeout_s=0.1)
        self.assertFalse(closed)
        self.assertEqual(len(events), 3)
        self.assertEqual(cursor, 3)
        self.assertEqual(events[0]["tier"], "mirror_only")
        self.assertEqual(events[2]["tier"], "speak_worthy")
        self.assertEqual(events[2]["epoch"], 1)

        with self.assertRaises(ValueError):
            bb.publish_event("invalid_tier", "x", {})

    def test_reconnect_replays_new_instance_even_when_cursor_has_caught_up(self):
        # 用相同端口先后运行两个服务，第二个服务在重连之前就产生了语音事件。
        config = StandaloneConfigStore({}, settings_path=None, editable=False, mode="test", source="test", offline=True)

        def start(port, count):
            service = _StubService()
            for idx in range(count):
                service.blackboard.publish_event("speak_worthy", "test", {"text": str(idx)})
            server = BackendHttpServer(("127.0.0.1", port), "test", service, config_store=config)
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
            thread.start()
            return server, thread

        def close(server, thread):
            server.request_stop("test")
            thread.join(2)
            server.server_close()

        first, heard = threading.Event(), threading.Event()
        received = []

        def receive(name, payload):
            if name == "snapshot":
                first.set()
            else:
                received.append(payload["payload"]["text"])
                heard.set()

        server, thread = start(0, 1)
        port = server.bound_port
        client = BackendClient(f"http://127.0.0.1:{port}", token="test")
        stream = BackendEventStream(client, receive)
        try:
            stream.start()
            self.assertTrue(first.wait(3))
            self.assertEqual(stream.snapshot()["cursor"], 1)
            close(server, thread)
            server, thread = start(port, 1)
            self.assertTrue(heard.wait(4))
            self.assertEqual(received, ["0"])
        finally:
            close(server, thread)
            stream.stop()

    def test_sse_stream_pushes_snapshot_and_events_and_closes_fast_on_shutdown(self) -> None:
        service = _StubService()
        config_store = StandaloneConfigStore(
            {},
            settings_path=None,
            editable=False,
            mode="test",
            source="test",
            offline=True,
        )
        server = BackendHttpServer(("127.0.0.1", 0), "secret-tok", service, config_store=config_store)  # type: ignore[arg-type]
        server_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        server_thread.start()

        received: list[tuple[str, dict]] = []
        got_speak = threading.Event()

        def _on_event(name: str, payload: dict) -> None:
            received.append((name, payload))
            if payload.get("tier") == "speak_worthy":
                got_speak.set()

        client = BackendClient(f"http://127.0.0.1:{server.bound_port}", token="secret-tok")
        stream = BackendEventStream(client, _on_event)
        try:
            stream.start()
            # Wait briefly for initial snapshot frame
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not received:
                time.sleep(0.02)
            self.assertTrue(received, "expected initial SSE snapshot")
            self.assertEqual(received[0][0], "snapshot")
            self.assertEqual(received[0][1]["instance_id"], server.instance_id)
            self.assertEqual(stream.snapshot()["cursor"], 0)

            service.blackboard.bump_epoch("test_goal")
            service.blackboard.update_brief("正往灯笼走，剩 3 米", locomotion_state="walking")
            service.blackboard.publish_event("speak_worthy", "executive_finished", {"text": "回到灯笼这边啦"})

            self.assertTrue(got_speak.wait(timeout=3.0), "expected speak_worthy SSE event")
            tiers = [item[1].get("tier") for item in received[1:]]
            self.assertIn("mirror_only", tiers)
            self.assertIn("speak_worthy", tiers)
            snap = stream.snapshot()
            self.assertTrue(snap["connected"])
            self.assertGreaterEqual(snap["cursor"], 2)

            # Verify shutdown closes SSE stream cleanly without hanging
            t0 = time.monotonic()
            server.request_stop("unit_test_shutdown")
            server_thread.join(timeout=2.0)
            self.assertFalse(server_thread.is_alive())
            self.assertLess(time.monotonic() - t0, 2.0)
        finally:
            stream.stop()
            server.request_stop("cleanup")
            server.server_close()


if __name__ == "__main__":
    unittest.main()
