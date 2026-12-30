from __future__ import annotations

import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.chatbox_relay import ChatboxRelay, _normalize_text
from neko_anyadance_body.plugin_config import ChatboxRelayConfig
from neko_anyadance_body.motion_tag_relay import (
    MotionTagEvent,
    MotionTagRelay,
    extract_motion_tag_event,
    strip_inline_motion_tags,
)


class InlineMotionTagStripTests(unittest.TestCase):
    def test_strip_inline_motion_tags_and_chatbox_normalize(self) -> None:
        self.assertEqual(
            strip_inline_motion_tags("[m: wave left hand gently] 你好。"),
            "你好。",
        )
        self.assertEqual(
            strip_inline_motion_tags("［M：tilt head slightly］ 没注意，要我帮你找吗？"),
            "没注意，要我帮你找吗？",
        )
        self.assertEqual(
            strip_inline_motion_tags("[play_music: 晴天] 听听这首[1]"),
            "[play_music: 晴天] 听听这首[1]",
        )
        self.assertEqual(
            _normalize_text("[m: spin around slowly and smile] 这样可以吗？\n第二行"),
            "这样可以吗？ 第二行",
        )

    def test_chatbox_relay_strips_residual_motion_tags(self) -> None:
        sent: list[str] = []
        now = 2000.0
        records = [{
            "id": "rec-1",
            "turn_type": "proactive_reply",
            "content": "[m: nod and step back slightly] 好，那你慢慢找。",
            "timestamp": now + 1.0,
        }]
        relay = ChatboxRelay(
            ChatboxRelayConfig(enabled=True, poll_interval_s=0.05),
            source=lambda _max, _since: records,
            send=lambda text: (sent.append(text) or True, None),
            wall_clock=lambda: now,
        )
        relay._poll_once()
        self.assertEqual(sent, ["好，那你慢慢找。"])


class MotionTagRelayTests(unittest.TestCase):
    def test_extract_filters_non_motion_events_and_reads_nested_args(self) -> None:
        self.assertIsNone(extract_motion_tag_event({"type": "plugin_triggered", "content": "x"}))
        evt = extract_motion_tag_event({
            "type": "motion_tag",
            "event_id": "evt-1",
            "timestamp": 1005.0,
            "args": {
                "motion_prompt": "wave left hand gently",
                "lanlan_name": "然然",
                "turn_id": "turn-7",
            },
        })
        self.assertIsNotNone(evt)
        assert evt is not None
        self.assertEqual(evt.prompt, "wave left hand gently")
        self.assertEqual(evt.event_id, "evt-1")
        self.assertEqual(evt.lanlan_name, "然然")
        self.assertEqual(evt.turn_id, "turn-7")

    def test_relay_watermark_dedupe_and_yield_accounting(self) -> None:
        mono = [10.0]
        wall = [1000.0]
        dispatched: list[MotionTagEvent] = []
        responses = [
            {"accepted": True, "source": "ardy"},
            {"accepted": False, "reason": "yielded_to_locomotion"},
        ]

        def fake_dispatch(evt: MotionTagEvent) -> dict:
            dispatched.append(evt)
            return responses[min(len(dispatched) - 1, len(responses) - 1)]

        relay = MotionTagRelay(
            dispatch=fake_dispatch,
            clock=lambda: mono[0],
            wall_clock=lambda: wall[0],
        )

        # Pre-start stale event must be skipped.
        self.assertFalse(relay.handle_record({
            "type": "motion_tag",
            "event_id": "old-1",
            "content": "old wave",
            "timestamp": 995.0,
        }))

        # Fresh event dispatches immediately.
        self.assertTrue(relay.handle_record({
            "type": "motion_tag",
            "event_id": "new-1",
            "content": "wave left hand gently",
            "timestamp": 1001.0,
        }))
        # Duplicate event_id is ignored.
        self.assertFalse(relay.handle_record({
            "type": "motion_tag",
            "event_id": "new-1",
            "content": "wave left hand gently",
            "timestamp": 1001.0,
        }))
        # Same prompt within 0.4s repeat window is skipped even with a new event_id.
        mono[0] = 10.1
        self.assertFalse(relay.handle_record({
            "type": "motion_tag",
            "event_id": "new-2",
            "content": "wave left hand gently",
            "timestamp": 1001.1,
        }))
        # Distinct prompt while walking is yielded cleanly without error_count bump.
        mono[0] = 10.2
        self.assertFalse(relay.handle_record({
            "type": "motion_tag",
            "event_id": "new-3",
            "content": "spin around slowly and smile",
            "timestamp": 1001.2,
        }))

        snap = relay.snapshot()
        self.assertEqual(snap["dispatched_count"], 1)
        self.assertEqual(snap["yielded_count"], 1)
        self.assertEqual(snap["skipped_count"], 2)
        self.assertEqual(snap["error_count"], 0)
        self.assertEqual(snap["last_prompt"], "wave left hand gently")
        self.assertEqual(snap["last_reason"], "yielded_to_locomotion")

    def test_relay_watcher_mode_delivers_in_background_thread(self) -> None:
        received = threading.Event()
        prompts: list[str] = []
        callback_holder: list = []

        class FakeWatcher:
            def subscribe(self, on: str = "add"):
                assert on == "add"
                def _reg(fn):
                    callback_holder.append(fn)
                    return fn
                return _reg

            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

        class FakeFiltered:
            def watch(self) -> FakeWatcher:
                return FakeWatcher()

        class FakeBusList:
            def filter(self, **kwargs):
                assert kwargs.get("type") == "motion_tag"
                return FakeFiltered()

        class FakeEventsClient:
            async def get(self, max_count: int = 32):
                return FakeBusList()

        def fake_dispatch(evt: MotionTagEvent) -> dict:
            prompts.append(evt.prompt)
            received.set()
            return {"accepted": True}

        relay = MotionTagRelay(
            bus_events_getter=lambda: FakeEventsClient(),
            dispatch=fake_dispatch,
        )
        relay.start()
        try:
            deadline = time.monotonic() + 2.0
            while not callback_holder and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(callback_holder, "watcher callback was not registered")
            callback_holder[0](SimpleNamespace(added=[{
                "type": "motion_tag",
                "event_id": "live-1",
                "content": "tilt head slightly and look around",
                "timestamp": time.time() + 1.0,
            }]))
            self.assertTrue(received.wait(timeout=2.0))
            self.assertEqual(prompts, ["tilt head slightly and look around"])
        finally:
            relay.stop()


class BackendInlineMotionYieldTests(unittest.TestCase):
    def test_semantic_express_inline_tag_yields_during_locomotion_and_guards_ardy_off(self) -> None:
        from neko_anyadance_body.backend.service import BackendService

        svc = BackendService.__new__(BackendService)
        svc._vel_drive_lock = threading.Lock()
        svc._locomotion_intent = object()
        svc._locomotion_decel_tail = None
        svc.ardy = MagicMock()

        res_walk = svc.semantic_express({
            "intent": "custom",
            "motion_prompt": "wave left hand gently",
            "source": "inline_motion_tag",
        })
        self.assertFalse(res_walk["accepted"])
        self.assertEqual(res_walk["reason"], "yielded_to_locomotion")

        # Idle, but ARDY unavailable -> must NOT fall back to VMD clips.
        svc._locomotion_intent = None
        svc._ardy_motion_context = lambda: SimpleNamespace(nav_mode="idle")
        svc.ardy.snapshot.return_value = {"enabled": False, "service_ready": False}
        res_off = svc.semantic_express({
            "intent": "custom",
            "motion_prompt": "wave left hand gently",
            "source": "inline_motion_tag",
        })
        self.assertFalse(res_off["accepted"])
        self.assertEqual(res_off["reason"], "ardy_unavailable")

        # Idle + ARDY ready -> strips meaningless facial suffix and dispatches to ardy_set_prompt.
        svc.ardy.snapshot.return_value = {"enabled": True, "service_ready": True}
        called: list[tuple[str, float, bool]] = []
        svc.ardy_set_prompt = lambda prompt, *, duration_s=4.0, immediate=True: (
            called.append((prompt, duration_s, immediate))
            or {"ok": True, "accepted": True, "duration_s": duration_s, "ardy": {}}
        )
        res_ok = svc.semantic_express({
            "intent": "custom",
            "motion_prompt": "spin around slowly and smile",
            "source": "inline_motion_tag",
            "duration_s": 4.0,
        })
        self.assertTrue(res_ok["accepted"])
        self.assertEqual(res_ok["source"], "ardy")
        self.assertEqual(res_ok["motion_prompt"], "spin around slowly")
        self.assertEqual(res_ok["raw_motion_prompt"], "spin around slowly and smile")
        self.assertEqual(called, [("spin around slowly", 4.0, True)])

        # Pure facial-only inline prompt must be skipped cleanly without burning GPU inference.
        res_face = svc.semantic_express({
            "intent": "custom",
            "motion_prompt": "smile warmly and wink",
            "source": "inline_motion_tag",
        })
        self.assertFalse(res_face["accepted"])
        self.assertEqual(res_face["reason"], "facial_only_prompt")
        self.assertEqual(len(called), 1)

        # Prompt history records every outcome for UI observability.
        history = svc._ardy_recent_prompts_snapshot()
        self.assertGreaterEqual(len(history), 4)
        self.assertEqual(history[-2]["raw_prompt"], "spin around slowly and smile")
        self.assertEqual(history[-2]["prompt"], "spin around slowly")
        self.assertTrue(history[-2]["accepted"])
        self.assertEqual(history[-1]["reason"], "facial_only_prompt")
        self.assertFalse(history[-1]["accepted"])

    def test_sanitize_inline_motion_prompt_variants(self) -> None:
        from neko_anyadance_body.backend.ardy_bridge import sanitize_inline_motion_prompt

        self.assertEqual(
            sanitize_inline_motion_prompt("blink and tilt head"),
            ("tilt head", None),
        )
        self.assertEqual(
            sanitize_inline_motion_prompt("wave right hand with a warm smile"),
            ("wave right hand", None),
        )
        self.assertEqual(
            sanitize_inline_motion_prompt("nod gently while smiling warmly"),
            ("nod gently", None),
        )
        self.assertEqual(
            sanitize_inline_motion_prompt("raise left arm high above head"),
            ("raise left arm high above head", None),
        )
        self.assertEqual(
            sanitize_inline_motion_prompt("blink"),
            (None, "facial_only_prompt"),
        )
        self.assertEqual(
            sanitize_inline_motion_prompt("smile warmly and blush"),
            (None, "facial_only_prompt"),
        )
        self.assertEqual(
            sanitize_inline_motion_prompt("blink in confusion"),
            (None, "facial_only_prompt"),
        )
        self.assertEqual(
            sanitize_inline_motion_prompt("blink once curiously"),
            (None, "facial_only_prompt"),
        )
        self.assertEqual(
            sanitize_inline_motion_prompt("squint at the screen"),
            (None, "facial_only_prompt"),
        )
        self.assertEqual(
            sanitize_inline_motion_prompt("nod slowly with a wry look"),
            ("nod slowly", None),
        )
        self.assertEqual(
            sanitize_inline_motion_prompt("point at the screen"),
            ("point forward", None),
        )
        # Rich full HumanML3D-style English sentences must preserve punctuation & clause grammar verbatim!
        rich = "A person bends their knees and jumps cheerfully straight up with both arms raised wide, then lands steadily."
        self.assertEqual(sanitize_inline_motion_prompt(rich), (rich, None))
        # Stripping trailing facial modifier preserves sentence period without extra space.
        self.assertEqual(
            sanitize_inline_motion_prompt("A person tilts their head curiously to one side with a playful grin."),
            ("A person tilts their head curiously to one side.", None),
        )

    def test_prepare_ardy_standing_turn_clears_preexisting_explicit_prompt(self) -> None:
        from neko_anyadance_body.backend.service import BackendService

        svc = BackendService.__new__(BackendService)
        svc._vel_drive_lock = threading.Lock()
        svc._locomotion_intent = None
        svc._locomotion_decel_tail = None
        svc._locomotion_start_anticipation_ms = 0
        svc._ardy_standing_turn_speed_dps = 95.0
        svc._turn_prewarm = None
        svc.osc = None
        svc._has_active_locomotion_intent = lambda: False

        cleared: list[bool] = []
        notified: list[bool] = []
        ardy = MagicMock()
        ardy.is_active.return_value = True
        ardy.is_standing_idle.return_value = False
        ardy.snapshot.return_value = {"explicit_prompt": "A person turns around quickly."}
        ardy.clear_prompt.side_effect = lambda: cleared.append(True) or {"accepted": True}
        ardy.notify_context_changed.side_effect = lambda: notified.append(True)
        svc.ardy = ardy

        proceed, speed = svc._prepare_ardy_standing_turn(180.0)
        self.assertTrue(proceed)
        self.assertEqual(speed, 95.0)
        self.assertEqual(cleared, [True])
        self.assertEqual(notified, [True])

    def test_relay_coalesces_back_to_back_same_turn_tags(self) -> None:
        mono = [100.0]
        wall = [2000.0]
        dispatched: list[str] = []

        def fake_dispatch(evt: MotionTagEvent) -> dict:
            dispatched.append(evt.prompt)
            return {"accepted": True, "motion_prompt": evt.prompt}

        relay = MotionTagRelay(
            dispatch=fake_dispatch,
            same_turn_cooldown_s=1.5,
            clock=lambda: mono[0],
            wall_clock=lambda: wall[0],
        )
        self.assertTrue(relay.handle_record({
            "type": "motion_tag",
            "event_id": "t1-a",
            "content": "lean forward and look ahead",
            "turn_id": "turn-42",
            "timestamp": 2001.0,
        }))
        # 15 ms later in the same turn -> must NOT overwrite the first motion!
        mono[0] = 100.015
        self.assertFalse(relay.handle_record({
            "type": "motion_tag",
            "event_id": "t1-b",
            "content": "cross arms and nod",
            "turn_id": "turn-42",
            "timestamp": 2001.015,
        }))
        # Different turn immediately after -> allowed.
        mono[0] = 100.05
        self.assertTrue(relay.handle_record({
            "type": "motion_tag",
            "event_id": "t2-a",
            "content": "wave right hand high",
            "turn_id": "turn-43",
            "timestamp": 2001.05,
        }))
        self.assertEqual(dispatched, ["lean forward and look ahead", "wave right hand high"])
        snap = relay.snapshot()
        self.assertEqual(snap["skipped_count"], 1)
        self.assertEqual(snap["dispatched_count"], 2)


if __name__ == "__main__":
    unittest.main()
