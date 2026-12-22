from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.blackboard import BodyBlackboard
from neko_anyadance_body.backend.embodied_memory import (
    IntrinsicDriveEngine,
    ProactiveSpeechGate,
    SpatialEpisodeStore,
)
from neko_anyadance_body.backend.executive import (
    EmbodiedExecutive,
    ExecutiveSettings,
    normalize_executive_action,
)
from neko_anyadance_body.backend.nav_semantic_vlm import resolve_vlm_config


# 1x1 valid JPEG bytes (compact, no cv2 decode failure even if downscale skipped)
_TINY_JPEG_BYTES = (
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c"
    b"\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c"
    b" $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\xff\xc0\x00\x0b\x08\x00\x01\x00\x01"
    b"\x01\x01\x11\x00\xff\xc4\x00\x14\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    b"\x00\x00\x00\x00\x00\x00\x00\xff\xc4\x00\x14\x10\x01\x00\x00\x00\x00\x00\x00"
    b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xda\x00\x08\x01\x01\x00\x00?\x00"
    b"\xbf\x00\xff\xd9"
)
_TINY_JPEG_B64 = base64.b64encode(_TINY_JPEG_BYTES).decode("ascii")


class _FakeRecallService:
    def __init__(self, state_dir: Path | None = None) -> None:
        self.state_dir = state_dir
        self.pose = {"xy_m": [0.0, 0.0], "theta_rad": 0.0}
        self.mode = "idle"
        self.recall_calls: list[dict] = []
        self.goto_calls: list[tuple[float, float]] = []

    def navmesh_status(self, *, include_grid: bool = False) -> dict:
        return {
            "running": True,
            "mode": self.mode,
            "pose": dict(self.pose),
            "goal_xy_m": None,
            "last_step": {"state": "idle", "clearance_m": [2.8, 2.2, 2.5]},
        }

    def navmesh_brief(self, **kwargs) -> dict:
        return {
            "ok": True,
            "world": "wrld_test_room",
            "static_text": "LANDMARKS: portal(3.5, -1.2)",
            "dynamic_text": "POSE (0,0)",
            "players": [],
            "interactive_landmarks": [{"entity_id": "L1", "label": "blue portal", "xy_m": [3.5, -1.2]}],
            "recovery_options": [],
            "cursors": {"static_rev": "rev1", "entity_seq": 1, "event_seq": 1},
        }

    def navmesh_frontiers(self, limit: int = 8) -> dict:
        return {"ok": True, "frontiers": [{"id": "F1", "xy_m": [4.0, 1.0], "dist_m": 4.1, "clearance_m": 1.2}]}

    def vision_frame(self, **kwargs) -> dict:
        return {"available": True, "image_base64": _TINY_JPEG_B64}

    def navmesh_recall_keyframes(self, **kwargs) -> dict:
        self.recall_calls.append(dict(kwargs))
        if kwargs.get("kf_id") == 99 or "portal" in str(kwargs.get("query") or "").lower() or "传送门" in str(kwargs.get("query") or "") or kwargs.get("frontier_id") == "F1" or kwargs.get("x") is not None:
            return {
                "ok": True,
                "mode": "landmark" if kwargs.get("query") else "xy",
                "world_id": "wrld_test_room",
                "session_id": "s_demo",
                "keyframes": [
                    {
                        "k": 42,
                        "world_id": "wrld_test_room",
                        "session_id": "s_demo",
                        "source": "current",
                        "xy_m": [3.5, -1.2],
                        "yaw_rad": 0.5,
                        "label": "blue portal",
                        "dist_to_target_m": 1.8,
                        "has_thumb": True,
                        "thumb_url": "/worldmodel/navmesh/memory/thumb?world=wrld_test_room&session=s_demo&k=42",
                    }
                ],
            }
        return {"ok": False, "reason": "landmark_not_found", "keyframes": []}

    def navmesh_memory_thumbnail(self, world_id, session_id, k) -> bytes:
        return _TINY_JPEG_BYTES

    def navmesh_goto(self, x, y, clamp: bool = False) -> dict:
        self.goto_calls.append((float(x), float(y)))
        self.pose = {"xy_m": [float(x), float(y)], "theta_rad": 0.0}
        return {"ok": True, "goal_xy_m": [float(x), float(y)]}

    def navmesh_semantic_goto(self, entity_id=None, query=None) -> dict:
        return self.navmesh_goto(3.5, -1.2, clamp=True)

    def navmesh_goto_frontier(self, fid) -> dict:
        return self.navmesh_goto(4.0, 1.0, clamp=True)

    def navmesh_goto_zone(self, zid) -> dict:
        return self.navmesh_goto(2.0, 2.0, clamp=True)

    def navmesh_explore(self) -> dict:
        return self.navmesh_goto(4.0, 1.0, clamp=True)

    def navmesh_goto_relative(self, **kwargs) -> dict:
        return self.navmesh_goto(2.0, 0.0, clamp=True)

    def navmesh_follow_player(self, **kwargs) -> dict:
        return {"ok": True}

    def navmesh_cancel(self) -> dict:
        self.mode = "idle"
        return {"ok": True}

    def stop_movement(self) -> tuple[bool, None]:
        return True, None

    def autonomy_stop(self, reason: str = "") -> dict:
        return {"accepted": True}

    def set_turn(self, horizontal, duration_ms, source="") -> tuple[bool, None]:
        return True, None

    def ardy_set_prompt(self, prompt, **kwargs) -> dict:
        return {"ok": True}


class SpatialMemoryAndDriveTests(unittest.TestCase):
    def test_episode_store_persist_dedup_and_chinese_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "spatial_episodes.json"
            store = SpatialEpisodeStore(persist_path=p)
            ep1 = store.record(
                world_id="wrld_a",
                kind="discovery",
                summary_zh="在蓝色传送门环前停下欣赏夜景",
                xy_m=[3.5, -1.2],
                place_label="蓝色传送门",
                kf_id=42,
                salience=0.82,
                ts=1000.0,
            )
            self.assertIsNotNone(ep1)
            # 30 秒内同位置高度相似事件应原地合并，不刷屏重复条目
            ep1_dup = store.record(
                world_id="wrld_a",
                kind="discovery",
                summary_zh="在蓝色传送门环前停下欣赏夜景",
                xy_m=[3.6, -1.1],
                place_label="蓝色传送门",
                kf_id=43,
                salience=0.85,
                ts=1025.0,
            )
            assert ep1 is not None and ep1_dup is not None
            self.assertEqual(ep1["ep_id"], ep1_dup["ep_id"])
            self.assertEqual(ep1_dup["kf_id"], 43)

            store.record(
                world_id="wrld_a",
                kind="social",
                summary_zh="在圣诞树旁边遇到玩家小雨打招呼",
                xy_m=[-2.0, 4.0],
                place_label="圣诞树",
                actors=["小雨"],
                salience=0.78,
                ts=1060.0,
            )
            store.record(
                world_id="wrld_b",
                kind="visit",
                summary_zh="别的世界的沙发",
                xy_m=[1.0, 1.0],
                ts=1070.0,
            )

            # 持久化重启恢复 + 世界隔离 + 中文关键词匹配
            reloaded = SpatialEpisodeStore(persist_path=p)
            self.assertEqual(reloaded.summary("wrld_a")["world_episodes"], 2)
            hits = reloaded.query(world_id="wrld_a", query="回蓝色传送门看看", limit=2, now_ts=1100.0)
            self.assertTrue(hits)
            self.assertEqual(hits[0]["place_label"], "蓝色传送门")
            self.assertEqual(hits[0]["kf_id"], 43)

            scenic = reloaded.best_scenic_episode("wrld_a", exclude_near_xy=[0.0, 0.0], min_dist_m=1.5)
            self.assertIsNotNone(scenic)
            assert scenic is not None
            self.assertEqual(scenic["place_label"], "蓝色传送门")

            digest = reloaded.format_for_host_digest("wrld_a", limit=2, now_ts=1100.0)
            self.assertIn("圣诞树", digest)
            self.assertIn("蓝色传送门", digest)

    def test_intrinsic_drive_engine_human_rhythm_and_intent_selection(self) -> None:
        eng = IntrinsicDriveEngine()
        # 有玩家时优先触发 social_greet
        eng.tick(now_mono=100.0, has_players=True, unvisited_frontiers=2)
        plan_social = eng.choose_idle_intent(
            players=[{"name": "Alice"}],
            frontiers=[{"id": "F1", "tags": []}],
            now_mono=100.0,
        )
        self.assertEqual(plan_social["mode"], "social_greet")
        self.assertIn("Alice", plan_social["intent"])

        # 长时间走路消耗精力后，且面向开阔处 -> 触发 scenic_pause 静默歇息且拉长间隔
        eng.on_player_interaction(greeted=True, now_mono=101.0)
        for _ in range(5):
            eng.on_move_completed(10.0, is_explore=True)
        snap_tired = eng.snapshot()
        self.assertLess(snap_tired["energy"], 0.36)
        self.assertEqual(snap_tired["mood"], "relaxed")
        self.assertGreater(eng.recommended_idle_interval_s(20.0), 30.0)
        plan_pause = eng.choose_idle_intent(players=[], frontiers=[{"id": "F1", "tags": []}], facing_wall=False, now_mono=120.0)
        self.assertEqual(plan_pause["mode"], "scenic_pause")

        # 休息后精力中等 + 无新前沿 + 有风景记忆 -> revisit_favorite_view 并带回 recall_target
        eng.on_rest_pause(10.0)
        plan_revisit = eng.choose_idle_intent(
            players=[],
            frontiers=[],
            scenic_episode={"ep_id": "EP1", "place_label": "蓝色传送门", "xy_m": [3.5, -1.2], "kf_id": 42},
            now_mono=150.0,
        )
        self.assertEqual(plan_revisit["mode"], "revisit_favorite_view")
        self.assertEqual(plan_revisit["recall_target"], {"kf_id": 42})

    def test_proactive_speech_gate_filters_routine_chatter_and_allows_explicit_or_novel(self) -> None:
        gate = ProactiveSpeechGate(cooldown_s=60.0, min_novelty=0.50)

        # 显式用户目标完成和求助永远放行
        ok_fin, r_fin = gate.evaluate("已经走到沙发旁了", kind="executive_finished", goal_source="neko", novelty=0.1, now_mono=10.0)
        self.assertTrue(ok_fin)
        self.assertEqual(r_fin, "explicit_finish")

        ok_help, _ = gate.evaluate("前面被栏杆挡住了", kind="executive_help", goal_source="idle_patrol", novelty=0.1, is_conversation_busy=True, now_mono=12.0)
        self.assertTrue(ok_help)

        # 对话占用期间禁止主动插话
        ok_busy, r_busy = gate.evaluate("发现一棵大圣诞树！", kind="executive_note", goal_source="idle_patrol", novelty=0.9, is_conversation_busy=True, now_mono=20.0)
        self.assertFalse(ok_busy)
        self.assertEqual(r_busy, "conversation_busy")

        # 普通漫步碎碎念因低新奇被静音
        ok_low, r_low = gate.evaluate("我先往左转一下继续逛", kind="executive_note", goal_source="idle_patrol", novelty=0.35, salience=0.35, now_mono=30.0)
        self.assertFalse(ok_low)
        self.assertEqual(r_low, "low_novelty")

        # 真正的新鲜发现允许开口，但随后 60s 内再次主动开口会被冷却拦截
        ok_nov, _ = gate.evaluate("发现一个会发光的蓝色传送门环！", kind="executive_note", goal_source="idle_patrol", novelty=0.75, now_mono=40.0)
        self.assertTrue(ok_nov)
        ok_cd, r_cd = gate.evaluate("旁边还有一棵发光圣诞树！", kind="executive_note", goal_source="idle_patrol", novelty=0.85, now_mono=65.0)
        self.assertFalse(ok_cd)
        self.assertEqual(r_cd, "cooldown")

        # 冷却结束后高度重复句子仍会被去重拦截
        ok_dup, r_dup = gate.evaluate("发现一个发光蓝色传送门环", kind="executive_note", goal_source="idle_patrol", novelty=0.85, now_mono=120.0)
        self.assertFalse(ok_dup)
        self.assertEqual(r_dup, "duplicate_recent")

    def test_executive_recall_view_auto_prerecall_kv_prefix_and_thought_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bb = BodyBlackboard()
            svc = _FakeRecallService(state_dir=Path(tmp))
            seen_messages: list[list[dict]] = []
            turn = [0]
            done = threading.Event()

            def _llm(messages, *args):
                seen_messages.append(messages)
                turn[0] += 1
                if turn[0] == 1:
                    return json.dumps({
                        "thought": "先回忆一下蓝色传送门的历史关键帧确认长相再走",
                        "action": "recall_view",
                        "params": {"query": "蓝色传送门", "limit": 2},
                        "brief_zh": "回忆蓝色传送门的画面",
                        "speak_zh": "",
                    }), {}
                if turn[0] == 2:
                    return json.dumps({
                        "thought": "看到记忆图里传送门在 (3.5,-1.2)，直接走过去",
                        "action": "goto_landmark",
                        "params": {"query": "blue portal"},
                        "brief_zh": "走去蓝色传送门",
                        "speak_zh": "",
                    }), {}
                done.set()
                return json.dumps({
                    "thought": "已经到蓝色传送门前且视野开阔，可以收尾",
                    "action": "finish",
                    "params": {"summary_zh": "已经走到蓝色传送门前啦", "place_label": "蓝色传送门", "speak": True},
                    "brief_zh": "到达蓝色传送门",
                    "speak_zh": "",
                }), {}

            ex = EmbodiedExecutive(
                svc,
                bb,
                settings=ExecutiveSettings(idle_patrol_enabled=False, lookahead_enabled=False, auto_recall_enabled=True),
                llm_caller=_llm,
            )
            try:
                # 归一化检查
                self.assertEqual(normalize_executive_action("remember_view", {"kf": 42}), ("recall_view", {"kf": 42, "kf_id": 42}))

                ex.submit_goal("去蓝色传送门看看", source="neko", max_steps=2)
                self.assertTrue(done.wait(timeout=5.0))
                time.sleep(0.15)

                # recall_view 自动给了 +1 步宽限，3 轮（recall -> goto -> finish）完整走完
                self.assertEqual(turn[0], 3)

                # Step 1 自动预召回 + Step 2 recall_view 显式召回都把 LIVE 图 + RECALLED 图附在当前 user 轮
                step1_user = seen_messages[0][-1]["content"]
                self.assertIsInstance(step1_user, list)
                step1_imgs = [p for p in step1_user if isinstance(p, dict) and p.get("type") == "image_url"]
                self.assertEqual(len(step1_imgs), 2, "Step 1 应附带 1 张实时图 + 1 张自动预召回记忆图")

                step2_user = seen_messages[1][-1]["content"]
                step2_imgs = [p for p in step2_user if isinstance(p, dict) and p.get("type") == "image_url"]
                self.assertEqual(len(step2_imgs), 2, "Step 2 应附带 1 张实时图 + 1 张 recall_view 召回记忆图")

                # KV Prefix Cache 保护：历史消息中绝不能包含任何 base64 图片块，且旧前缀字节恒定！
                step3_history = seen_messages[2][1:-1]
                self.assertTrue(all(isinstance(m["content"], str) for m in step3_history))
                self.assertFalse(any("data:image/" in m["content"] for m in step3_history))
                self.assertEqual(seen_messages[1][1], seen_messages[2][1], "历史首轮 user 文本前缀必须字节恒定")

                # 轨迹包含 thought / recalled_count / mood，记忆库落盘并同步到黑板
                st = ex.status()
                traces = st["recent_trace"]
                self.assertTrue(any("先回忆一下蓝色传送门" in t.get("thought", "") for t in traces))
                self.assertGreaterEqual(st["stats"]["total_recalls"], 2)
                self.assertGreaterEqual(st["memory"]["world_episodes"], 1)
                self.assertIn("蓝色传送门", st["blackboard"]["memory_digest"])
                self.assertTrue((Path(tmp) / "spatial_episodes.json").exists())
            finally:
                ex.stop()

    def test_idle_patrol_routine_speech_suppressed_by_gate(self) -> None:
        bb = BodyBlackboard()
        svc = _FakeRecallService()
        done = threading.Event()

        def _llm(*args):
            done.set()
            return json.dumps({
                "thought": "原地稍微逛了一下",
                "action": "finish",
                "params": {"summary_zh": "我先往左转一下继续逛", "speak": True},
                "brief_zh": "稍微逛了一下",
                "speak_zh": "",
            }), {}

        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(idle_patrol_enabled=False, speech_min_novelty=0.80),
            llm_caller=_llm,
        )
        try:
            ex.submit_goal("自主散步", source="idle_patrol", max_steps=1)
            self.assertTrue(done.wait(timeout=3.0))
            time.sleep(0.15)
            events, _, _ = bb.poll_events(0, timeout_s=0.05)
            speak_events = [e for e in events if e["tier"] == "speak_worthy"]
            self.assertEqual(len(speak_events), 0, "低新奇度的闲逛碎碎念应被发言门控静音")
            self.assertGreaterEqual(ex.status()["speech_gate"]["suppressed"], 1)
        finally:
            ex.stop()

    def test_semantic_vlm_inherits_exec_model_when_semantic_model_unset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_p = Path(tmp) / ".env"
            env_p.write_text(
                "VRC_EXEC_BASE_URL=https://relay.example/v1\n"
                "VRC_EXEC_API_KEY=sk-test-only\n"
                "VRC_EXEC_MODEL=deepseek-vision-test\n",
                encoding="utf-8",
            )
            with mock.patch.dict("os.environ", {}, clear=True):
                base, key, model, _eff = resolve_vlm_config(env_p)
                self.assertEqual(base, "https://relay.example/v1")
                self.assertEqual(key, "sk-test-only")
                self.assertEqual(model, "deepseek-vision-test")

    def test_executive_finish_uses_soft_stop_and_triggers_express_prompt(self) -> None:
        bb = BodyBlackboard()
        svc = _FakeRecallService()
        svc.mode = "explore"
        cancel_soft_flags: list[bool] = []
        soft_stops = [0]
        hard_stops = [0]
        express_prompts: list[str] = []

        svc.navmesh_cancel = lambda *, soft=False: (cancel_soft_flags.append(bool(soft)) or {"ok": True})  # type: ignore[method-assign]
        svc.soft_stop_locomotion = lambda: (soft_stops.__setitem__(0, soft_stops[0] + 1) or (True, None))  # type: ignore[attr-defined]
        svc.stop_movement = lambda: (hard_stops.__setitem__(0, hard_stops[0] + 1) or (True, None))  # type: ignore[method-assign]
        svc.ardy_set_prompt = lambda prompt, **kw: (express_prompts.append(str(prompt)) or {"ok": True})  # type: ignore[method-assign]

        done = threading.Event()

        def _llm(*args):
            done.set()
            return json.dumps({
                "thought": "正对开阔发光水池，停下来伸个懒腰欣赏一下",
                "action": "finish",
                "params": {
                    "summary_zh": "走到发光水池前停下歇息",
                    "speak": False,
                    "express_prompt": "A person stretches both arms gently upward and looks around at the scenery.",
                },
                "brief_zh": "水池前驻足伸懒腰",
                "speak_zh": "",
            }), {}

        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(idle_patrol_enabled=False, auto_recall_enabled=False),
            llm_caller=_llm,
        )
        try:
            ex.submit_goal("去水池边看看", source="idle_patrol", max_steps=1)
            self.assertTrue(done.wait(timeout=3.0))
            time.sleep(0.70)
            self.assertEqual(cancel_soft_flags, [True], "开阔处正常 finish 必须走软停防脚滑")
            self.assertEqual(soft_stops[0], 1)
            self.assertEqual(hard_stops[0], 0)
            self.assertEqual(len(express_prompts), 1)
            self.assertIn("stretches both arms", express_prompts[0])
        finally:
            ex.stop()

    def test_first_person_prompt_final_step_check_and_medium_wall_turn(self) -> None:
        from neko_anyadance_body.backend.executive import EXECUTIVE_SYSTEM_PROMPT

        self.assertIn("我是然然", EXECUTIVE_SYSTEM_PROMPT)
        bb = BodyBlackboard()
        svc = _FakeRecallService()
        # 前方 1.45 m 贴海报墙，右侧 2.6 m 开阔大厅 -> 新阈值下必须触发 WARNING_FACING_WALL 并在 finish 时右转！
        svc.navmesh_status = lambda *, include_grid=False: {  # type: ignore[method-assign]
            "running": True,
            "mode": "idle",
            "pose": {"xy_m": [0.0, 0.0], "theta_rad": 0.0},
            "goal_xy_m": None,
            "last_step": {"state": "idle", "clearance_m": [1.45, 0.80, 2.60]},
        }
        turns: list[float] = []
        svc.set_turn = lambda h, d, source="": (turns.append(float(h)) or (True, None))  # type: ignore[method-assign]
        prompts_seen: list[str] = []
        turn_n = [0]
        done = threading.Event()

        def _llm(messages, *args):
            c = messages[-1]["content"]
            prompts_seen.append(c if isinstance(c, str) else c[0]["text"])
            turn_n[0] += 1
            if turn_n[0] == 1:
                return json.dumps({
                    "thought": "先原地等一下",
                    "action": "wait",
                    "params": {"seconds": 0.2},
                    "brief_zh": "观察视野",
                    "speak_zh": "",
                }), {}
            done.set()
            return json.dumps({
                "thought": "准备结束",
                "action": "finish",
                "params": {"summary_zh": "先停在这", "speak": False},
                "brief_zh": "停下",
                "speak_zh": "",
            }), {}

        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(idle_patrol_enabled=False, auto_recall_enabled=False),
            llm_caller=_llm,
        )
        try:
            ex.submit_goal("逛逛看看风景", source="idle_patrol", max_steps=2)
            self.assertTrue(done.wait(timeout=4.0))
            time.sleep(0.20)
            self.assertIn("WARNING_FACING_WALL", prompts_seen[0])
            self.assertIn("FINAL_STEP_VIEWPOINT_CHECK", prompts_seen[1])
            self.assertTrue(any(h > 0 for h in turns), f"1.45m 贴墙且右侧开阔应自动右转，turns={turns}")
        finally:
            ex.stop()

    def test_stitched_multi_waypoint_route_avoids_obstacle_and_skips_unreachable_mid(self) -> None:
        import numpy as np
        from neko_anyadance_body.backend.nav_grid import FREE, OCC, GridMeta, NavGrid
        from neko_anyadance_body.backend.nav_mapping import NavSession

        # 构造 10m x 10m 房间（0.2 m/格），中央 [4..6, 4..6] 放一根柱子障碍
        g = np.full((50, 50), FREE, dtype=np.uint8)
        g[0, :] = OCC
        g[-1, :] = OCC
        g[:, 0] = OCC
        g[:, -1] = OCC
        g[20:30, 20:30] = OCC  # 世界坐标约 x in [4,6], y in [4,6]
        ng = NavGrid(g, GridMeta(origin_xy_m=(0.0, 0.0), resolution_m=0.2, world_scale=1.0))
        ng.build(radius_m=0.3)

        # 模型画一条 L 形绕柱路线：(1.5,1.5) -> (8.0,1.8) -> (8.0,8.0)
        contract = NavSession._plan_stitched_route(
            ng,
            (1.5, 1.5),
            [(8.0, 1.8), (8.0, 8.0)],
        )
        self.assertTrue(contract.accepted, f"route failed: {contract}")
        self.assertEqual(contract.reason, "route_ok")
        self.assertGreater(contract.length_m, 11.0)
        # 路径必经右下方拐点（x > 6.5, y < 3.5）且最终到达右上角（x > 7.2, y > 7.2）
        self.assertTrue(any(p[0] > 6.5 and p[1] < 3.5 for p in contract.waypoints_xy_m))
        self.assertGreater(contract.waypoints_xy_m[-1][0], 7.2)
        self.assertGreater(contract.waypoints_xy_m[-1][1], 7.2)

        # 中间点画在柱子内部（5.0, 5.0）时自动吸附到柱子旁安全走廊中心，不炸整条路线！
        c_snap = NavSession._plan_stitched_route(ng, (1.5, 1.5), [(5.0, 5.0), (8.0, 8.0)])
        self.assertTrue(c_snap.accepted)

    def test_executive_attaches_top_down_map_and_executes_walk_route_preserving_kv_prefix(self) -> None:
        bb = BodyBlackboard()
        svc = _FakeRecallService()
        route_calls: list[dict] = []
        express_calls: list[str] = []

        svc.navmesh_overview_image = lambda *, max_width=576: {  # type: ignore[attr-defined]
            "ok": True,
            "jpeg_base64": _TINY_JPEG_B64,
            "image_size": [320, 240],
        }
        svc.navmesh_route = lambda wps, *, look_at_xy=None, look_at_yaw_deg=None, clamp=True: (  # type: ignore[attr-defined]
            route_calls.append({"waypoints": list(wps), "look_at_xy": look_at_xy, "look_at_yaw_deg": look_at_yaw_deg})
            or {
                "ok": True,
                "mode": "goto",
                "route": True,
                "waypoints_xy_m": list(wps),
                "goal_xy_m": list(wps[-1]),
                "route_length_m": 8.5,
            }
        )
        svc.ardy_set_prompt = lambda prompt, **kw: (express_calls.append(str(prompt)) or {"ok": True})  # type: ignore[method-assign]

        seen_msgs: list[list[dict]] = []
        turn = [0]
        done = threading.Event()

        def _llm(messages, *args):
            seen_msgs.append(messages)
            turn[0] += 1
            if turn[0] == 1:
                return json.dumps({
                    "thought": "看着俯视地图里的白色走廊，画一条绕过中央柱子走到水池边的曲线并面向水池",
                    "action": "walk_route",
                    "params": {
                        "waypoints": [[2.0, 1.0], [4.5, 2.5], [3.5, 5.0]],
                        "look_at_xy": [1.0, 5.5],
                        "express_prompt": "A person puts hands lightly behind their back and admires the glowing pool.",
                    },
                    "brief_zh": "沿白色走廊画弧线绕到水池边",
                    "speak_zh": "",
                }), {}
            done.set()
            return json.dumps({
                "thought": "已经按路线走到水池边且面向风景，收尾",
                "action": "finish",
                "params": {"summary_zh": "绕到水池边停下欣赏", "speak": False},
                "brief_zh": "到达水池边",
                "speak_zh": "",
            }), {}

        ex = EmbodiedExecutive(
            svc,
            bb,
            settings=ExecutiveSettings(idle_patrol_enabled=False, auto_recall_enabled=False, map_image_enabled=True),
            llm_caller=_llm,
        )
        try:
            self.assertEqual(
                normalize_executive_action("draw_route", {"path": [[1, 2], [3, 4]], "face_xy": [5, 6]}),
                ("walk_route", {"path": [[1, 2], [3, 4]], "face_xy": [5, 6], "waypoints": [[1, 2], [3, 4]], "look_at_xy": [5, 6]}),
            )
            ex.submit_goal("自己挑条好看的路线逛去水池边", source="neko", max_steps=2)
            self.assertTrue(done.wait(timeout=5.0))
            time.sleep(0.20)

            # 第 1 拍应附带 2 张图：IMAGE 1 = 实时第一人称相机 + IMAGE 2 = 俯视 NavMesh 地图
            step1_content = seen_msgs[0][-1]["content"]
            self.assertIsInstance(step1_content, list)
            step1_imgs = [p for p in step1_content if isinstance(p, dict) and p.get("type") == "image_url"]
            self.assertEqual(len(step1_imgs), 2)
            self.assertIn("TOP_DOWN_MAP_IMAGE", step1_content[0]["text"])

            # 历史前缀纯文本零 base64（100% 保留 KV Prefix Cache）
            self.assertIsInstance(seen_msgs[1][1]["content"], str)
            self.assertNotIn("data:image/", seen_msgs[1][1]["content"])

            # walk_route 正确下发多航点 + look_at_xy，并在到达后触发 express_prompt！
            self.assertEqual(len(route_calls), 1)
            self.assertEqual(len(route_calls[0]["waypoints"]), 3)
            self.assertEqual(route_calls[0]["look_at_xy"], [1.0, 5.5])
            self.assertEqual(len(express_calls), 1)
            self.assertIn("admires the glowing pool", express_calls[0])
        finally:
            ex.stop()

    def test_prune_route_start_index_monotonic_and_u_shape_safe(self) -> None:
        from neko_anyadance_body.backend.nav_mapping import NavSession

        # 1) 实测折返复现：从 (0.0,-3.0) 出发走 [(0.4,-3.1), (3.3,-8.8), (6.4,-9.9)]
        pts = [(0.4, -3.1), (3.3, -8.8), (6.4, -9.9)]
        self.assertEqual(NavSession._prune_route_start_index((0.0, -3.0), pts), 1)
        # 走到中段接近 W1 时永久跳过 W1，只留终点
        self.assertEqual(NavSession._prune_route_start_index((2.8, -8.2), pts), 2)
        # 已经越过 W1 超过 1.5 m 朝向 W2 时同样只留终点，绝不回头折返 W0/W1
        self.assertEqual(NavSession._prune_route_start_index((4.8, -9.3), pts), 2)

        # 2) U 形路线防误删：刚起步靠近 W0=(0,0) 时，即使人离终点 W3=(4,0) 比 W2=(4,4) 更近，也绝不误剪 W2！
        u_pts = [(0.0, 0.0), (0.0, 4.0), (4.0, 4.0), (4.0, 0.0)]
        self.assertEqual(NavSession._prune_route_start_index((0.2, 0.2), u_pts), 1)

    def test_clip_express_prompt_and_parse_aliases_and_walk_speed_defaults(self) -> None:
        from neko_anyadance_body.backend.executive import _clip_express_prompt, parse_executive_decision
        from neko_anyadance_body.backend.nav_online import OnlineNavConfig

        # 1) 长段落 express_prompt 必须自动截断在 <= 240 字符（远小于 ARDY 320 字符硬上限），且优先按句号断句
        long_prompt = (
            "A person pauses gracefully beside the glowing blue fountain and gently tilts their head. "
            "Then they slowly reach out one hand to admire the floating particles in the quiet courtyard while smiling warmly. "
            "After a brief moment of contemplation they shift weight onto the other foot and look around the entire garden. "
            "Finally they nod happily with relaxed shoulders."
        )
        self.assertGreater(len(long_prompt), 320)
        clipped = _clip_express_prompt(long_prompt)
        self.assertLessEqual(len(clipped), 240)
        self.assertTrue(clipped.endswith("."))
        self.assertIn("glowing blue fountain", clipped)

        # 2) parse_executive_decision 兼容模型偶发字段别名与前缀废话
        raw_reply = (
            '好的，我来执行：\n```json\n'
            '{"reasoning": "前面发光树挺好看，走近看看", "action": "walk_route", '
            '"params": {"waypoints": [[1.0, 2.0], [2.5, 4.0]]}, '
            '"brief": "绕去发光树那边看看", "speak_zh": ""}\n```'
        )
        parsed = parse_executive_decision(raw_reply)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["action"], "walk_route")
        self.assertIn("发光树", parsed["thought"])
        self.assertIn("发光树", parsed["brief_zh"])

        # 3) 室内步行速度倍率默认降至舒缓自然档（<= 0.48）
        cfg = OnlineNavConfig()
        self.assertLessEqual(cfg.explore_speed_scale, 0.45)
        self.assertLessEqual(cfg.goto_speed_scale, 0.48)


if __name__ == "__main__":
    unittest.main()
