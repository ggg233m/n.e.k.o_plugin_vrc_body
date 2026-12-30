from __future__ import annotations

import json
import unittest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.config import DriverLogConfig
from neko_anyadance_body.backend.driver_log import DriverLogListener, parse_driver_log_event


# Copied from AnyaDance docs/protocol.md so the parser stays aligned with the
# published contract rather than with an assumption about it.
COMMAND_EVENT = {
    "version": 1,
    "event": "command_processed",
    "sequence": 42,
    "suppressed": 613,
    "detail": "accepted 2 device entries; clamped Y for 1",
    "source": {"host": "127.0.0.1", "port": 54321},
    "command": {
        "protocol": "pose_frame",
        "bytes": 347,
        "accepted": True,
        "devices": ["hmd", "left_controller"],
        "y_clamped": ["hmd"],
        "payload": '{"version":1,...}',
    },
}
HAPTIC_EVENT = {
    "version": 1,
    "event": "haptic_vibration",
    "sequence": 7,
    "suppressed": 0,
    "detail": "0.125 s at 160.5 Hz, amplitude 0.75",
    "device": "right_controller",
    "haptic": {"duration_seconds": 0.125, "frequency_hz": 160.5, "amplitude": 0.75},
}


def datagram(base: dict, **overrides) -> bytes:
    payload = {**base, **overrides}
    return json.dumps(payload).encode("utf-8")


class DriverLogParseTests(unittest.TestCase):
    def test_documented_command_event_parses(self) -> None:
        event = parse_driver_log_event(datagram(COMMAND_EVENT))
        assert event is not None
        self.assertEqual(event["type"], "command_processed")
        self.assertEqual(event["sequence"], 42)
        self.assertEqual(event["suppressed"], 613)
        self.assertEqual(event["source"], {"host": "127.0.0.1", "port": 54321})
        self.assertTrue(event["command"]["accepted"])
        self.assertEqual(event["command"]["bytes"], 347)
        self.assertEqual(event["command"]["devices"], ["hmd", "left_controller"])
        self.assertEqual(event["command"]["y_clamped"], ["hmd"])

    def test_command_payload_exposes_hmd_yaw(self) -> None:
        payload = json.dumps({
            "version": 1,
            "devices": {"hmd": {"pose": {
                "rotation_xyzw": [0.0, 0.3826834, 0.0, 0.9238795]
            }}}
        })
        event = parse_driver_log_event(datagram(
            COMMAND_EVENT,
            command={**COMMAND_EVENT["command"], "payload": payload},
        ))
        assert event is not None
        self.assertAlmostEqual(event["hmd_yaw_deg"], 45.0, places=3)

    def test_documented_haptic_event_parses(self) -> None:
        event = parse_driver_log_event(datagram(HAPTIC_EVENT))
        assert event is not None
        self.assertEqual(event["type"], "haptic_vibration")
        self.assertEqual(event["device"], "right_controller")
        self.assertAlmostEqual(event["haptic"]["frequency_hz"], 160.5)
        self.assertAlmostEqual(event["haptic"]["amplitude"], 0.75)

    def test_unknown_event_name_still_parses_with_envelope(self) -> None:
        # The group is designed to grow; a receiver must skip, not fail.
        event = parse_driver_log_event(
            datagram({"version": 1, "event": "future_event", "sequence": 3, "detail": "x"})
        )
        assert event is not None
        self.assertEqual(event["type"], "unknown")
        self.assertEqual(event["event"], "future_event")
        self.assertEqual(event["sequence"], 3)

    def test_unknown_fields_are_ignored(self) -> None:
        event = parse_driver_log_event(datagram(COMMAND_EVENT, future_field={"a": 1}))
        assert event is not None
        self.assertEqual(event["type"], "command_processed")
        self.assertNotIn("future_field", event)

    def test_unknown_version_is_ignored(self) -> None:
        self.assertIsNone(parse_driver_log_event(datagram(COMMAND_EVENT, version=2)))

    def test_malformed_payloads_are_rejected(self) -> None:
        self.assertIsNone(parse_driver_log_event(b""))
        self.assertIsNone(parse_driver_log_event(b"not json"))
        self.assertIsNone(parse_driver_log_event(b"[1, 2, 3]"))
        self.assertIsNone(parse_driver_log_event(b'{"version":1,"event":"x"}'))
        self.assertIsNone(parse_driver_log_event(datagram(COMMAND_EVENT, sequence=-1)))
        self.assertIsNone(parse_driver_log_event(datagram(COMMAND_EVENT, event="")))
        self.assertIsNone(parse_driver_log_event(b'{"version":1,"event":"x","sequence":NaN}'))
        self.assertIsNone(parse_driver_log_event(datagram(COMMAND_EVENT, version=True)))
        self.assertIsNone(parse_driver_log_event(datagram(COMMAND_EVENT, version=1.0)))

    def test_oversized_payload_is_truncated(self) -> None:
        event = parse_driver_log_event(
            datagram(COMMAND_EVENT, command={**COMMAND_EVENT["command"], "payload": "x" * 9000})
        )
        assert event is not None
        self.assertEqual(len(event["command"]["payload"]), 2048)


_HMD_PAYLOAD = json.dumps({
    "version": 1,
    "devices": {"hmd": {"pose": {
        "position": [0.1, 1.5, -0.2],
        "rotation_xyzw": [0.0, 0.3826834, 0.0, 0.9238795],
    }}}
})


class DriverLogListenerTests(unittest.TestCase):
    """Deterministic: the public ingest path is exercised without a socket."""

    def hmd_command(self) -> bytes:
        """带 HMD 姿态的 command_processed：只有它才会走到 on_hmd 回调。"""
        return datagram(COMMAND_EVENT,
                        command={**COMMAND_EVENT["command"], "payload": _HMD_PAYLOAD})

    def listener(self, **overrides) -> DriverLogListener:
        config = DriverLogConfig(**overrides)
        return DriverLogListener(config, clock=lambda: 100.0)

    def test_command_event_updates_counters_and_last_command(self) -> None:
        listener = self.listener()
        self.assertTrue(listener.ingest_packet(datagram(COMMAND_EVENT), now=100.0))
        status = listener.snapshot()
        self.assertEqual(status["accepted_commands"], 1)
        self.assertEqual(status["rejected_commands"], 0)
        self.assertEqual(status["y_clamped_commands"], 1)
        self.assertEqual(status["decoded_events"], 1)
        self.assertEqual(status["last_command"]["source"], "127.0.0.1:54321")
        self.assertEqual(status["connection"], "detected")

    def test_hmd_sink_receives_driver_arrival_monotonic_time(self) -> None:
        payload = json.dumps({
            "version": 1,
            "devices": {"hmd": {"pose": {
                "rotation_xyzw": [0.0, 0.3826834, 0.0, 0.9238795]
            }}}
        })
        seen = []
        listener = DriverLogListener(
            DriverLogConfig(enabled=False),
            on_hmd=lambda sample, received_at: seen.append((sample, received_at)),
        )
        self.assertTrue(listener.ingest_packet(datagram(
            COMMAND_EVENT,
            command={**COMMAND_EVENT["command"], "payload": payload},
        ), now=12.5))
        self.assertEqual(len(seen), 1)
        self.assertAlmostEqual(seen[0][0]["yaw_deg"], 45.0, places=3)
        self.assertEqual(seen[0][1], 12.5)

    def test_hmd_sink_failure_survives_the_ingest_error_clear(self) -> None:
        """HMD sink 的失败不能被 ingest_packet 的 ``_last_error = None`` 吞掉。

        代码里 :288-290 正是为这件事才把 _last_action_error 从 _last_error 里分出来，
        action sink 用了，HMD sink 漏了。
        """

        def boom(_sample, _received_at):
            raise RuntimeError("hmd reader exploded")

        listener = DriverLogListener(DriverLogConfig(enabled=False), on_hmd=boom)
        self.assertTrue(listener.ingest_packet(self.hmd_command(), now=12.5))
        snapshot = listener.snapshot()
        self.assertIn("HMD telemetry sink failed", snapshot["last_hmd_error"] or "")
        self.assertIsNone(snapshot["last_action_error"])
        # 失败不得影响遥测本身：计数器照常前进。
        self.assertEqual(snapshot["accepted_commands"], 1)

    def test_hmd_sink_error_is_cleared_on_the_next_success(self) -> None:
        """一次偶发的读取器抖动不该永久挂在面板上：下次成功投递即清除。"""
        seen = []
        listener = DriverLogListener(
            DriverLogConfig(enabled=False),
            on_hmd=lambda sample, at: seen.append((sample, at)),
        )
        listener._last_hmd_error = "stale failure"
        self.assertTrue(listener.ingest_packet(self.hmd_command(), now=12.5))
        self.assertIsNone(listener.snapshot()["last_hmd_error"])
        self.assertEqual(len(seen), 1)

    def test_hmd_sink_preserves_full_pose(self) -> None:
        payload = json.dumps({
            "version": 1,
            "devices": {"hmd": {"pose": {
                "position": [0.1, 1.5, -0.2],
                "rotation_xyzw": [0.0, 0.3826834, 0.0, 0.9238795]
            }}}
        })
        seen = []
        listener = DriverLogListener(
            DriverLogConfig(enabled=False),
            on_hmd=lambda sample, received_at: seen.append(sample),
        )
        self.assertTrue(listener.ingest_packet(datagram(
            COMMAND_EVENT,
            command={**COMMAND_EVENT["command"], "payload": payload},
        ), now=12.5))
        self.assertEqual(seen[0]["position_xyz"], [0.1, 1.5, -0.2])
        self.assertEqual(len(seen[0]["rotation_xyzw"]), 4)
        self.assertEqual(listener.snapshot()["last_hmd_position_xyz"], [0.1, 1.5, -0.2])

    def test_rejected_command_is_counted_separately(self) -> None:
        listener = self.listener()
        listener.ingest_packet(
            datagram(COMMAND_EVENT, command={**COMMAND_EVENT["command"], "accepted": False, "y_clamped": []}),
            now=100.0,
        )
        status = listener.snapshot()
        self.assertEqual(status["accepted_commands"], 0)
        self.assertEqual(status["rejected_commands"], 1)
        self.assertEqual(status["y_clamped_commands"], 0)

    def test_haptic_event_records_last_haptic(self) -> None:
        listener = self.listener()
        self.assertTrue(listener.ingest_packet(datagram(HAPTIC_EVENT), now=100.0))
        status = listener.snapshot()
        self.assertEqual(status["last_haptic"]["device"], "right_controller")
        self.assertEqual(status["accepted_commands"], 0)
        # A haptic report alone is not proof a pose command arrived.
        self.assertEqual(status["connection"], "unknown")

    def test_unknown_event_is_counted_not_rejected(self) -> None:
        listener = self.listener()
        self.assertTrue(
            listener.ingest_packet(
                datagram({"version": 1, "event": "future_event", "sequence": 1}), now=100.0
            )
        )
        status = listener.snapshot()
        self.assertEqual(status["unknown_events"], 1)
        self.assertEqual(status["rejected_packets"], 0)

    def test_malformed_datagram_increments_rejected(self) -> None:
        listener = self.listener()
        self.assertFalse(listener.ingest_packet(b"not json", now=100.0))
        status = listener.snapshot()
        self.assertEqual(status["rejected_packets"], 1)
        self.assertEqual(status["decoded_events"], 0)

    def test_sequence_gap_counts_loss(self) -> None:
        listener = self.listener()
        listener.ingest_packet(datagram(HAPTIC_EVENT, sequence=1), now=100.0)
        listener.ingest_packet(datagram(HAPTIC_EVENT, sequence=5), now=100.0)
        self.assertEqual(listener.snapshot()["lost_events"], 3)

    def test_repeated_sequence_is_a_duplicate(self) -> None:
        listener = self.listener()
        listener.ingest_packet(datagram(COMMAND_EVENT, sequence=1), now=100.0)
        self.assertFalse(listener.ingest_packet(datagram(COMMAND_EVENT, sequence=1), now=100.0))
        status = listener.snapshot()
        self.assertEqual(status["duplicate_events"], 1)
        self.assertEqual(status["accepted_commands"], 1)

    def test_late_arrival_inside_window_is_not_counted_as_loss(self) -> None:
        listener = self.listener()
        listener.ingest_packet(datagram(HAPTIC_EVENT, sequence=4), now=100.0)
        listener.ingest_packet(datagram(HAPTIC_EVENT, sequence=6), now=100.0)
        self.assertEqual(listener.snapshot()["lost_events"], 1)
        # Sequence 5 arriving late must not be counted a second time.
        listener.ingest_packet(datagram(HAPTIC_EVENT, sequence=5), now=100.0)
        status = listener.snapshot()
        self.assertEqual(status["lost_events"], 1)
        self.assertEqual(status["decoded_events"], 3)

    def test_multiple_sources_are_tracked(self) -> None:
        listener = self.listener()
        listener.ingest_packet(datagram(COMMAND_EVENT, sequence=1), now=100.0)
        listener.ingest_packet(
            datagram(COMMAND_EVENT, sequence=2, source={"host": "127.0.0.1", "port": 9999}),
            now=100.0,
        )
        self.assertEqual(
            listener.snapshot()["senders"], ["127.0.0.1:54321", "127.0.0.1:9999"]
        )

    def test_recent_sender_is_retained_when_sender_history_is_bounded(self) -> None:
        listener = self.listener()
        listener.ingest_packet(datagram(COMMAND_EVENT, sequence=1), now=100.0)
        for sequence, port in enumerate(range(55000, 55015), start=2):
            listener.ingest_packet(
                datagram(
                    COMMAND_EVENT,
                    sequence=sequence,
                    source={"host": "127.0.0.1", "port": port},
                ),
                now=100.0,
            )
        # Refresh the original source so it is more recent than the 15th
        # source, then add one more source to force bounded-history eviction.
        listener.ingest_packet(datagram(COMMAND_EVENT, sequence=17), now=100.0)
        listener.ingest_packet(
            datagram(
                COMMAND_EVENT,
                sequence=18,
                source={"host": "127.0.0.1", "port": 55015},
            ),
            now=100.0,
        )
        senders = listener.snapshot()["senders"]
        self.assertIn("127.0.0.1:54321", senders)
        self.assertNotIn("127.0.0.1:55000", senders)

    def test_connection_goes_stale_after_the_configured_window(self) -> None:
        current = [100.0]
        listener = DriverLogListener(DriverLogConfig(stale_after_ms=3000), clock=lambda: current[0])
        listener.ingest_packet(datagram(COMMAND_EVENT), now=current[0])
        self.assertEqual(listener.snapshot()["connection"], "detected")
        current[0] += 5.0
        self.assertEqual(listener.snapshot()["connection"], "stale")

    def test_disabled_listener_never_binds(self) -> None:
        listener = DriverLogListener(DriverLogConfig(enabled=False))
        listener.start()
        try:
            self.assertFalse(listener.thread_alive)
            self.assertFalse(listener.snapshot()["receiver_listening"])
        finally:
            listener.stop()


if __name__ == "__main__":
    unittest.main()
