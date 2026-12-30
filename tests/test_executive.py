from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.blackboard import BodyBlackboard
from neko_anyadance_body.backend.executive import (
    EmbodiedExecutive,
    ExecutiveSettings,
    anchor_relative_to_world,
    parse_executive_decision,
    rank_frontiers,
    resolve_executive_config,
)


class _FakeNavService:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.pose = {"xy_m": [0.0, 0.0], "theta_rad": 0.0}
        self.mode = "idle"
        self.goal_xy: list[float] | None = None
        self.last_step: dict = {"state": "idle"}
        self.goto_calls: list[tuple[float, float, bool]] = []
        self.cancel_count = 0
        self.stop_count = 0
        self.autonomy_stop_count = 0
        self.nav_running = True
        self.auto_move_progress = False

    def navmesh_status(self, *, include_grid: bool = False) -> dict:
        with self.lock:
            return {
                "running": self.nav_running,
                "mode": self.mode,
                "pose": dict(self.pose),
                "goal_xy_m": list(self.goal_xy) if self.goal_xy else None,
                "last_step": dict(self.last_step),
            }

    def navmesh_brief(self, **kwargs) -> dict:
        return {
            "ok": True,
            "available": True,
            "running": self.nav_running,
            "dynamic_text": "POSE (0,0) LANDMARKS: tree(4.0, 0.0)",
            "recovery_options": [],
        }

    def navmesh_frontiers(self, limit: int = 5) -> dict:
        return {"ok": True, "frontiers": [{"id": "F1", "xy_m": [5.0, 1.0], "dist_m": 5.1}]}

    def vision_frame(self, **kwargs) -> dict:
        return {"available": False}

    def navmesh_goto(self, x, y, clamp: bool = False) -> dict:
        with self.lock:
            fx, fy = float(x), float(y)
            self.goto_calls.append((fx, fy, clamp))
            self.goal_xy = [fx, fy]
            self.mode = "goto"
            self.last_step = {"state": "moving"}
        return {"ok": True, "goal_xy_m": [fx, fy]}

    def navmesh_semantic_goto(self, entity_id=None, query=None) -> dict:
        return self.navmesh_goto(4.0, 0.0, clamp=True)

    def navmesh_goto_frontier(self, fid) -> dict:
        return self.navmesh_goto(5.0, 1.0, clamp=True)

    def navmesh_goto_zone(self, zid) -> dict:
        return self.navmesh_goto(2.0, 2.0, clamp=True)

    def navmesh_explore(self) -> dict:
        return self.navmesh_goto(5.0, 1.0, clamp=True)

    def navmesh_goto_relative(self, **kwargs) -> dict:
        return {"ok": True, "goal_xy_m": [2.0, 0.0]}

    def navmesh_follow_player(self, **kwargs) -> dict:
        return {"ok": True}

    def navmesh_cancel(self) -> dict:
        with self.lock:
            self.cancel_count += 1
            self.mode = "idle"
            self.last_step = {"state": "cancelled"}
        return {"ok": True}

    def stop_movement(self) -> tuple[bool, None]:
        with self.lock:
            self.stop_count += 1
        return True, None

    def autonomy_stop(self, reason: str = "") -> dict:
        with self.lock:
            self.autonomy_stop_count += 1
        return {"accepted": True}

    def autonomy_snapshot(self) -> dict:
        return {"armed": True}

    def set_turn(self, horizontal, duration_ms, source="") -> tuple[bool, None]:
        return True, None

    def ardy_set_prompt(self, prompt, **kwargs) -> dict:
        return {"ok": True}


class ExecutiveTests(unittest.TestCase):
    def test_anchor_relative_to_world_uses_capture_pose_and_right_hand_angle(self) -> None:
        # Facing +Y (yaw_deg=90), bearing_deg=-90 (right) at 3m -> +X by 3m
        anchored = anchor_relative_to_world({"x": 1.0, "y": 2.0, "yaw_deg": 90.0}, -90.0, 3.0)
        self.assertIsNotNone(anchored)
        assert anchored is not None
        self.assertAlmostEqual(anchored[0], 4.0, places=2)
        self.assertAlmostEqual(anchored[1], 2.0, places=2)

        # Facing +X (yaw_deg=0), bearing_deg=+90 (left) at 2m -> +Y by 2m
        anchored_left = anchor_relative_to_world({"x": 0.0, "y": 0.0, "yaw_deg": 0.0}, 90.0, 2.0)
        assert anchored_left is not None
        self.assertAlmostEqual(anchored_left[0], 0.0, places=2)
        self.assertAlmostEqual(anchored_left[1], 2.0, places=2)

    def test_config_reuse_and_zero_secret_leak_in_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "G6_VLM_BASE_URL=https://api.example.test/v1\n"
                "G6_VLM_API_KEY=sk-super-secret-value-12345\n"
                "G6_VLM_MODEL=fast-vlm-1\n"
                "VRC_EXEC_THINK_MODEL=think-vlm-2\n",
                encoding="utf-8",
            )
            cfg = resolve_executive_config(env_file)
            self.assertEqual(cfg["base_url"], "https://api.example.test/v1")
            self.assertEqual(cfg["api_key"], "sk-super-secret-value-12345")
            self.assertEqual(cfg["model"], "fast-vlm-1")
            self.assertEqual(cfg["think_model"], "think-vlm-2")

            bb = BodyBlackboard()
            svc = _FakeNavService()
            ex = EmbodiedExecutive(svc, bb, dotenv_path=env_file)
            ex._record_error("upstream failed with sk-super-secret-value-12345")
            serialized = json.dumps(ex.status(), ensure_ascii=False)
            self.assertNotIn("sk-super-secret-value-12345", serialized)
            self.assertIn("https://api.example.test", serialized)

    def test_fire_and_ack_anchored_goto_and_epoch_preemption_drops_stale_reply(self) -> None:
        bb = BodyBlackboard()
        svc = _FakeNavService()
        in_llm = threading.Event()
        release_llm = threading.Event()

        def _slow_llm(messages, model, effort, timeout_s):
            in_llm.set()
            release_llm.wait(timeout=3.0)
            return json.dumps({
                "thought": "old turn should be dropped",
                "action": "goto_world",
                "params": {"x": 9.0, "y": 9.0},
                "brief_zh": "旧计划不该执行",
                "speak_zh": "",
            }), {}

        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(idle_patrol_enabled=False, max_steps_per_goal=5),
            llm_caller=_slow_llm,
        )
        try:
            t0 = time.perf_counter()
            ack = ex.submit_goal("去很远的地方")
            self.assertLess((time.perf_counter() - t0) * 1000.0, 200.0)
            self.assertTrue(ack["accepted"])
            self.assertTrue(in_llm.wait(timeout=2.0))

            # User says stop while LLM is in-flight -> epoch bumps
            stop_res = ex.stop_goal("user_stop")
            self.assertTrue(stop_res["stopped"])
            self.assertGreater(stop_res["epoch"], ack["epoch"])

            release_llm.set()
            time.sleep(0.25)

            # Stale LLM reply MUST NOT invoke navmesh_goto!
            self.assertEqual(svc.goto_calls, [])
            self.assertGreaterEqual(ex.status()["stats"]["total_stale_drops"], 1)
        finally:
            ex.stop()

    def test_lookahead_and_stuck_escalation_to_think_model(self) -> None:
        bb = BodyBlackboard()
        svc = _FakeNavService()
        calls: list[tuple[str, str]] = []
        finished = threading.Event()

        def _llm(messages, model, effort, timeout_s):
            calls.append((model, effort))
            idx = len(calls)
            if idx == 1:
                # Trigger a 5m move; another thread will advance pose to 75% to fire lookahead!
                def _walk_sim():
                    time.sleep(0.9)
                    with svc.lock:
                        svc.pose = {"xy_m": [3.8, 0.0], "theta_rad": 0.0}
                threading.Thread(target=_walk_sim, daemon=True).start()
                return json.dumps({
                    "action": "goto_world",
                    "params": {"x": 5.0, "y": 0.0, "label": "tree"},
                    "brief_zh": "正去圣诞树",
                }), {}
            if idx in (2, 3):
                # Simulate two blocked moves with zero displacement -> triggers think escalation on idx=4!
                with svc.lock:
                    svc.mode = "idle"
                    svc.last_step = {"state": "blocked"}
                return json.dumps({
                    "action": "goto_relative_anchored",
                    "params": {"bearing_deg": 0.0, "dist_m": 2.0},
                    "brief_zh": "尝试往前",
                }), {}
            finished.set()
            return json.dumps({
                "action": "finish",
                "params": {"summary_zh": "绕路到达目标啦", "speak": True},
                "brief_zh": "已到达目标",
            }), {}

        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(
                idle_patrol_enabled=False,
                lookahead_enabled=True,
                lookahead_progress=0.70,
                stuck_steps_threshold=2,
                segment_wait_timeout_s=2.5,
            ),
            llm_caller=_llm,
        )
        ex._model = "fast-model"
        ex._reasoning_effort = "low"
        ex._think_model = "think-model"
        ex._think_effort = "medium"

        try:
            ex.submit_goal("去圣诞树旁")
            self.assertTrue(finished.wait(timeout=8.0), f"calls so far: {calls}")
            time.sleep(0.15)
            st = ex.status()
            self.assertGreaterEqual(st["stats"]["total_lookaheads"], 1)
            self.assertGreaterEqual(st["stats"]["total_escalations"], 1)
            # 4th call must have escalated to think-model / medium!
            self.assertEqual(calls[3], ("think-model", "medium"))
            events, _, _ = bb.poll_events(after_cursor=0, timeout_s=0.1)
            speak_events = [e for e in events if e["tier"] == "speak_worthy"]
            self.assertTrue(any("绕路到达目标啦" in e["payload"].get("text", "") for e in speak_events))
        finally:
            ex.stop()

    def test_parse_fenced_json_decision(self) -> None:
        raw = '```json\n{"thought":"ok","action":"goto_world","params":{"x":1.5,"y":-2,},"brief_zh":"前进中"}\n```'
        parsed = parse_executive_decision(raw)
        self.assertEqual(parsed["action"], "goto_world")
        self.assertEqual(parsed["params"]["x"], 1.5)

        # Action aliases: explore -> explore (continuous 10 Hz), find -> find_and_goto, goto(x,y) -> goto_world
        self.assertEqual(parse_executive_decision('{"action":"explore","params":{"duration_s":16}}')["action"], "explore")
        self.assertEqual(parse_executive_decision('{"action":"wander","params":{}}')["action"], "explore")
        self.assertEqual(parse_executive_decision('{"action":"find","params":{"query":"tree"}}')["action"], "find_and_goto")
        self.assertEqual(parse_executive_decision('{"action":"goto","params":{"x":1,"y":2}}')["action"], "goto_world")
        self.assertEqual(parse_executive_decision('{"action":"move","params":{"bearing_deg":30,"dist_m":2}}')["action"], "goto_relative_anchored")
        self.assertEqual(parse_executive_decision('{"action":"turn","params":{"direction":"left"}}')["action"], "turn_and_look")

    def test_wait_segment_ignores_stale_previous_arrived_state_and_fires_lookahead(self) -> None:
        bb = BodyBlackboard()
        svc = _FakeNavService()
        # Simulate stale last_step="arrived" left over from previous segment while mode="goto"
        svc.mode = "goto"
        svc.last_step = {"state": "arrived"}
        svc.pose = {"xy_m": [0.0, 0.0], "theta_rad": 0.0}

        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(idle_patrol_enabled=False, lookahead_enabled=True, lookahead_progress=0.70),
            llm_caller=lambda *a: ('{"action":"wait","params":{}}', {}),
        )
        epoch = bb.bump_epoch("test")

        def _walk() -> None:
            time.sleep(0.85)
            with svc.lock:
                svc.pose = {"xy_m": [3.7, 0.0], "theta_rad": 0.0}

        threading.Thread(target=_walk, daemon=True).start()
        outcome = ex._wait_segment_with_lookahead(epoch, (0.0, 0.0), [5.0, 0.0], start_event_seq=10)
        self.assertEqual(outcome["reason"], "lookahead")

    def test_rank_frontiers_avoids_narrow_visited_blocked_and_micro_hops(self) -> None:
        now = 1000.0
        raw = [
            {"id": "F1", "goal_xy_m": [0.5, 0.5], "dist_m": 1.2, "dir": "front", "bearing_deg": 10, "clearance_m": 0.65},
            {"id": "F2", "goal_xy_m": [4.0, 0.0], "dist_m": 4.0, "dir": "front", "bearing_deg": 5, "clearance_m": 0.35},
            {"id": "F3", "goal_xy_m": [3.5, -1.5], "dist_m": 4.2, "dir": "right", "bearing_deg": -35, "clearance_m": 0.68},
            {"id": "F4", "goal_xy_m": [-4.5, 2.0], "dist_m": 5.0, "dir": "front-left", "bearing_deg": 40, "clearance_m": 0.72},
            {"id": "F5", "goal_xy_m": [1.0, 5.0], "dist_m": 5.1, "dir": "left", "bearing_deg": 75, "clearance_m": 0.66},
            {"id": "F6", "goal_xy_m": [-4.1, -0.9], "dist_m": 4.2, "dir": "front", "bearing_deg": 10, "clearance_m": 0.72},
        ]
        ranked = rank_frontiers(
            raw,
            visited_spots=[(3.6, -1.4, now - 20.0)],
            blocked_spots=[(1.1, 4.9, now - 10.0)],
            current_goal_xy=[-3.9, -0.6],
            now_mono=now,
        )
        # Best must be F4: unvisited, unblocked, wide clearance (0.72m), comfortable stride (5.0m), forward (+40deg)
        self.assertEqual(ranked[0]["id"], "F4")
        self.assertEqual(ranked[0]["tags"], [])
        by_id = {item["id"]: item for item in ranked}
        self.assertIn("TOO_CLOSE", by_id["F1"]["tags"])
        self.assertIn("NARROW", by_id["F2"]["tags"])
        self.assertIn("VISITED", by_id["F3"]["tags"])
        self.assertIn("BLOCKED", by_id["F5"]["tags"])
        self.assertIn("NEAR_CURRENT_GOAL", by_id["F6"]["tags"])

    def test_long_context_append_only_prefix_cache_compaction_and_world_reset(self) -> None:
        bb = BodyBlackboard()
        svc = _FakeNavService()
        world_box = {"name": "wrld_home"}
        brief_calls: list[dict] = []

        def _fake_brief(**kwargs):
            brief_calls.append(dict(kwargs))
            rev = "rev-home-1" if world_box["name"] == "wrld_home" else "rev-snow-1"
            unchanged = kwargs.get("since_static_rev") == rev
            return {
                "ok": True,
                "available": True,
                "running": True,
                "world": world_box["name"],
                "static_rev": rev,
                "static_text": None if unchanged else f"FULL_STATIC_MAP({world_box['name']}): tree(4,0), sofa(-2,3)",
                "dynamic_text": "POSE (0,0) clear=2.5m",
                "delta": {"new_landmarks": [], "events": []},
                "cursors": {"static_rev": rev, "entity_seq": 3, "event_seq": 5},
                "recovery_options": [],
            }

        svc.navmesh_brief = _fake_brief  # type: ignore[method-assign]
        svc.vision_frame = lambda **kw: {"available": True, "data_base64": "AAAA"}  # type: ignore[method-assign]

        captured_messages: list[list[dict]] = []
        done = threading.Event()

        def _llm(messages, model, effort, timeout_s):
            captured_messages.append(messages)
            step_n = len(captured_messages)
            if step_n == 1:
                return json.dumps({"action": "turn_and_look", "params": {"direction": "left", "deg": 40}, "brief_zh": "先左看"}), {}
            if step_n == 2:
                return json.dumps({"action": "finish", "params": {"summary_zh": "第一段逛完", "speak": False}, "brief_zh": "逛完第一段"}), {}
            done.set()
            return json.dumps({"action": "finish", "params": {"summary_zh": "第二段逛完", "speak": False}, "brief_zh": "逛完第二段"}), {}

        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(idle_patrol_enabled=False, max_history_turns=10, compaction_batch_turns=4),
            llm_caller=_llm,
        )
        try:
            ex.submit_goal("第一次巡游", source="neko", max_steps=3)
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline and len(captured_messages) < 2:
                time.sleep(0.05)
            time.sleep(0.15)

            # Submit second goal (new epoch) -> MUST keep full history from epoch 1!
            ex.submit_goal("第二次巡游", source="neko", max_steps=2)
            self.assertTrue(done.wait(timeout=4.0))
            time.sleep(0.15)

            # Verify strict system -> user -> assistant -> ... -> user alternation across 3 turns
            self.assertEqual([m["role"] for m in captured_messages[0]], ["system", "user"])
            self.assertEqual([m["role"] for m in captured_messages[1]], ["system", "user", "assistant", "user"])
            self.assertEqual([m["role"] for m in captured_messages[2]], ["system", "user", "assistant", "user", "assistant", "user"])

            # Verify KV Prefix Cache immutability: turn 1's historical user+assistant are byte-identical in turn 2 & turn 3, with NO base64 image in history!
            self.assertIsInstance(captured_messages[2][1]["content"], str)
            self.assertEqual(captured_messages[1][1], captured_messages[2][1])
            self.assertEqual(captured_messages[1][2], captured_messages[2][2])
            self.assertIn("FULL_STATIC_MAP(wrld_home)", captured_messages[1][1]["content"])
            # Turn 2 skipped static_text because since_static_rev matched
            t2_user_text = captured_messages[1][3]["content"][0]["text"]
            self.assertNotIn("FULL_STATIC_MAP(wrld_home)", t2_user_text)
            self.assertIn("PREV_STEP_RESULT", t2_user_text)

            # Verify batch compaction when exceeding max_history_turns (10)
            for i in range(10):
                ex._commit_history_turn(f"user turn {i}", json.dumps({"action": "wait", "params": {"seconds": 0.2}, "brief_zh": f"步{i}"}), {})
            self.assertGreaterEqual(ex.status()["stats"]["history_compactions"], 1)
            self.assertLessEqual(ex.status()["stats"]["history_turns"], 10)
            self.assertIn("EARLIER_EXPLORATION_SUMMARY", ex._history_messages[0]["content"])

            # Verify world change resets history cleanly
            world_box["name"] = "wrld_snow"
            packet = ex._capture_fuser_packet(ex._active_goal or type("G", (), {"epoch": 9, "intent": "看雪", "source": "neko", "max_steps": 3, "context_hint": ""})(), 1, [])
            self.assertEqual(ex.status()["stats"]["history_turns"], 0)
            self.assertIn("FULL_STATIC_MAP(wrld_snow)", packet["static_text"])
        finally:
            ex.stop()

    def test_idle_patrol_requires_navmesh_running_and_ray_clamp_fallback(self) -> None:
        bb = BodyBlackboard()
        svc = _FakeNavService()
        svc.nav_running = False
        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(idle_patrol_enabled=True, idle_patrol_interval_s=0.1),
            llm_caller=lambda *a: ('{"action":"wait","params":{"seconds":0.2},"brief_zh":"等"}', {}),
        )
        ex._next_idle_mono = 0.0
        # NavMesh not running -> idle patrol MUST NOT trigger even when autonomy is armed
        self.assertFalse(ex._should_start_idle_patrol())

        # When navmesh_goto fails with no_reachable_point_toward_goal, goto_world & goto_relative_anchored fall back to ray clamp
        svc.nav_running = True
        svc.navmesh_goto = lambda x, y, clamp=False: {"ok": False, "reason": "no_reachable_point_toward_goal"}  # type: ignore[method-assign]
        res_world = ex._dispatch_action("goto_world", {"x": 3.0, "y": 0.0}, {"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
        self.assertTrue(res_world["ok"])
        self.assertEqual(res_world["reason"], "world_ray_clamp_fallback")

        res_rel = ex._dispatch_action("goto_relative_anchored", {"bearing_deg": 15.0, "dist_m": 2.5}, {"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
        self.assertTrue(res_rel["ok"])
        self.assertEqual(res_rel["reason"], "anchored_ray_clamp_fallback")

    def test_idle_patrol_timeout_triggers_backoff_without_polluting_brief(self) -> None:
        bb = BodyBlackboard()
        svc = _FakeNavService()
        failed_once = threading.Event()

        def _timeout_llm(*args):
            failed_once.set()
            raise TimeoutError("The read operation timed out")

        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(idle_patrol_enabled=False),
            llm_caller=_timeout_llm,
        )
        try:
            ex.submit_goal("自主闲逛", source="idle_patrol", max_steps=1)
            self.assertTrue(failed_once.wait(timeout=2.0))
            time.sleep(0.15)
            self.assertGreater(ex._llm_backoff_until, time.monotonic())
            self.assertNotIn("连不上云端", bb.snapshot()["body_brief"])
        finally:
            ex.stop()

    def test_finish_and_blocked_immediately_cancel_active_navmesh_goto(self) -> None:
        bb = BodyBlackboard()
        svc = _FakeNavService()
        svc.mode = "goto"
        svc.last_step = {"state": "blocked", "reason": "goal_too_narrow"}
        done = threading.Event()
        turn_i = [0]

        def _llm(*args):
            turn_i[0] += 1
            if turn_i[0] == 1:
                return json.dumps({
                    "action": "goto_world",
                    "params": {"x": 5.8, "y": -2.0},
                    "brief_zh": "靠近木墙",
                }), {}
            done.set()
            return json.dumps({
                "action": "finish",
                "params": {"summary_zh": "已到木墙边停下", "speak": False},
                "brief_zh": "停下观察",
            }), {}

        # 模拟 navmesh_goto 后仍停留在 mode=goto + blocked（底层正试图绕障/挤墙）
        def _goto_sticks(x, y, clamp=False):
            with svc.lock:
                svc.mode = "goto"
                svc.goal_xy = [float(x), float(y)]
                svc.last_step = {"state": "blocked", "reason": "goal_too_narrow"}
            return {"ok": True, "mode": "goto", "goal_xy_m": [float(x), float(y)]}

        svc.navmesh_goto = _goto_sticks  # type: ignore[method-assign]
        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(idle_patrol_enabled=False, lookahead_enabled=False),
            llm_caller=_llm,
        )
        try:
            ex.submit_goal("去木墙边看看", source="idle_patrol", max_steps=3)
            self.assertTrue(done.wait(timeout=4.0))
            time.sleep(0.15)
            # blocked 退出等待 + finish 终态均已调用 navmesh_cancel 停掉底层 goto
            self.assertGreaterEqual(svc.cancel_count, 2)
            self.assertGreaterEqual(svc.stop_count, 2)
            self.assertEqual(svc.mode, "idle")
        finally:
            ex.stop()

    def test_finish_facing_blank_wall_auto_turns_to_open_space(self) -> None:
        bb = BodyBlackboard()
        svc = _FakeNavService()
        svc.last_step = {"state": "stopped", "reason": "local_obstacle", "clearance_m": [0.12, 0.10, 2.40]}
        turn_calls: list[tuple[float, int, str]] = []
        svc.set_turn = lambda h, d, source="": (turn_calls.append((float(h), int(d), str(source))) or (True, None))  # type: ignore[method-assign]
        captured_prompts: list[str] = []
        done = threading.Event()

        def _llm(messages, *args):
            content = messages[-1]["content"]
            captured_prompts.append(content if isinstance(content, str) else content[0]["text"])
            done.set()
            return json.dumps({
                "action": "finish",
                "params": {"summary_zh": "停下观察", "speak": False},
                "brief_zh": "停下观察",
            }), {}

        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(idle_patrol_enabled=False),
            llm_caller=_llm,
        )
        try:
            ex.submit_goal("自主散步", source="idle_patrol", max_steps=2)
            self.assertTrue(done.wait(timeout=3.0))
            time.sleep(0.25)
            self.assertIn("WARNING_FACING_WALL", captured_prompts[0])
            # 右侧更开阔（2.40 m vs 0.10 m）-> finish 兜底必须向右转面向开阔房间，绝不面壁发呆！
            self.assertTrue(any(src == "executive:face_open_space" and h > 0 for h, _d, src in turn_calls), f"turns={turn_calls}")
        finally:
            ex.stop()

    def test_idle_patrol_skips_active_navmesh_and_llm_error_before_move_never_cancels(self) -> None:
        """回归实机 explore_01（19.88 s）：
        1) navmesh 正在执行外部/手动 explore/goto 或 find/follow 时，闲时巡游不得抢跑启动；
        2) 行动大脑在第 1 步 LLM 报错（如 http_401）且本目标从未下发过导航时，绝不能调 navmesh_cancel 误杀外部导航。"""
        bb = BodyBlackboard()
        svc = _FakeNavService()
        err_seen = threading.Event()

        def _llm_401(*_args):
            err_seen.set()
            raise RuntimeError("http_401")

        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(idle_patrol_enabled=True, idle_patrol_interval_s=0.1),
            llm_caller=_llm_401,
        )
        try:
            ex._next_idle_mono = 0.0
            ex._llm_backoff_until = 0.0
            svc.mode = "explore"
            self.assertFalse(ex._should_start_idle_patrol())
            svc.mode = "goto"
            self.assertFalse(ex._should_start_idle_patrol())
            svc.mode = "idle"
            self.assertTrue(ex._should_start_idle_patrol())

            # 模拟外部已启动 explore，同时 executive 收到目标但在第 1 步 LLM 即失败
            svc.mode = "explore"
            ex.submit_goal("逛逛", source="idle_patrol", max_steps=2)
            self.assertTrue(err_seen.wait(timeout=3.0))
            time.sleep(0.15)
            self.assertEqual(svc.cancel_count, 0)
            self.assertEqual(svc.stop_count, 0)
            self.assertEqual(svc.mode, "explore")
        finally:
            ex.stop()


if __name__ == "__main__":
    unittest.main()
