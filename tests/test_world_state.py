from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import vision as vision_module
from neko_anyadance_body.backend.vision import (
    MssFrameSource,
    SemanticCandidateCache,
    SemanticJob,
    VisionObservation,
    VisionRuntime,
    VisionWorker,
    optional_dependency_status,
)
from neko_anyadance_body.backend.world_state import (
    WorldEntity,
    WorldEvent,
    WorldStateStore,
    blocking_uncertainties,
    stable_entity_id,
    stable_track_entity_id,
    vrchat_player_entity_id,
)


class WorldStateStoreTests(unittest.TestCase):
    def test_autonomy_view_shares_expiration_and_events_without_serializing_entities(self) -> None:
        store = WorldStateStore(clock=lambda: 10.0, default_ttl_s=1.0)
        store.ingest(
            entities=[{"id": "p1", "label": "person", "confidence": 0.9}],
            events=[{"type": "world_changed", "data": {"world": "test"}}, {"kind": "enter"}],
            uncertainties=["visual_capture_occluded"],
        )
        # 实体恰好过期、事件仍生效，以及事件过期的临界时刻都必须一致。
        for now in (10.0, 11.0, 11.001, 15.0, 15.001):
            with self.subTest(now=now):
                full = store.snapshot(now=now)
                with unittest.mock.patch.object(WorldEntity, "to_dict", side_effect=AssertionError), \
                        unittest.mock.patch.object(WorldEvent, "to_dict", side_effect=AssertionError):
                    control = store.snapshot(now=now, for_autonomy=True)
                for key in ("available", "uncertainties", "status"):
                    self.assertEqual(control[key], full[key])
                self.assertEqual(control["events"], [{"type": event["type"]} for event in full["events"]])
                self.assertNotIn("entities", control)

    def test_transient_visual_entities_are_not_persisted_or_rewritten_per_frame(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "world.json"
            now = [1.0]
            store = WorldStateStore(
                clock=lambda: now[0],
                persistence_path=path,
                persist_world=True,
                persist_players=False,
            )
            store.ingest(
                entities=[
                    {"id": "world:cup", "label": "cup", "source": "vision"},
                    {
                        "id": "avatar:session:test:1",
                        "label": "person",
                        "source": "openvino",
                        "attributes": {
                            "identity_scope": "session",
                            "track_entity_id": "openvino:track:1",
                        },
                    },
                    {"id": "openvino:track:2", "label": "person", "source": "openvino"},
                    {"id": "onnxruntime:track:3", "label": "person", "source": "onnxruntime"},
                    {"id": "synthetic:person:test", "label": "person", "source": "fixture"},
                    {"id": "openvino:person:4", "label": "person", "source": "openvino"},
                    {
                        "id": "custom:observation:5",
                        "label": "person",
                        "source": "external",
                        "attributes": {"memory_scope": "observation"},
                    },
                ],
                events=[
                    {
                        "type": "door_opened",
                        "target_id": "world:cup",
                        "source": "world_sim",
                    },
                    {
                        "type": "avatar_seen",
                        "target_id": "avatar:session:test:1",
                        "source": "openvino",
                    },
                ],
                source="vision",
            )
            self.assertEqual(store.snapshot()["memory"]["persistence_write_count"], 1)

            # 只有逐帧视觉内容和单调时钟发生变化时，稳定持久化负载不变，不应
            # 再 replace 文件。
            now[0] = 2.0
            store.ingest(
                entities=[{
                    "id": "avatar:session:test:2",
                    "label": "person",
                    "source": "openvino",
                    "attributes": {"memory_scope": "observation"},
                }],
                source="openvino",
            )
            self.assertEqual(store.snapshot()["memory"]["persistence_write_count"], 1)

            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual([item["id"] for item in payload["entities"]], ["world:cup"])
            self.assertEqual([item["type"] for item in payload["events"]], ["door_opened"])
            self.assertFalse({"age_ms", "ttl_ms", "visible"} & payload["entities"][0].keys())
            self.assertNotIn("age_ms", payload["events"][0])

            loaded = WorldStateStore(
                clock=lambda: now[0],
                persistence_path=path,
                persist_world=True,
                persist_players=False,
            ).snapshot()
            self.assertEqual([item["id"] for item in loaded["entities"]], ["world:cup"])
            self.assertEqual([item["type"] for item in loaded["events"]], ["door_opened"])
            self.assertFalse(loaded["memory"]["transient_entities_persisted"])

    def test_persist_players_does_not_persist_session_avatar_or_visual_tracks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "world.json"
            store = WorldStateStore(
                clock=lambda: 1.0,
                persistence_path=path,
                persist_world=True,
                persist_players=True,
            )
            store.ingest(
                entities=[
                    {
                        "id": "vrchat:player:usr_1",
                        "label": "player",
                        "source": "vrchat_log",
                    },
                    {
                        "id": "avatar:session:test:1",
                        "label": "person",
                        "source": "openvino",
                    },
                    {
                        "id": "openvino:track:1",
                        "label": "person",
                        "source": "openvino",
                    },
                ],
                source="vision",
            )

            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(
                [item["id"] for item in payload["entities"]],
                ["vrchat:player:usr_1"],
            )

    def test_blocking_uncertainties_filters_capability_boundaries_only(self) -> None:
        self.assertEqual(
            blocking_uncertainties(["depth_unavailable", "ocr_unavailable", "opencv_hog_person_only"]),
            [],
        )
        # 白名单之外默认阻断，包括尚未出现过的新编码。
        self.assertEqual(
            blocking_uncertainties(["depth_unavailable", "observation_stale"]),
            ["observation_stale"],
        )
        self.assertEqual(blocking_uncertainties(["future_code"]), ["future_code"])
        self.assertEqual(blocking_uncertainties(None), [])
        self.assertEqual(blocking_uncertainties([]), [])

    def test_safe_navigation_ignores_capability_boundary_uncertainties(self) -> None:
        store = WorldStateStore()
        store.ingest(
            entities=[{"id": "person", "label": "person", "confidence": 0.9}],
            source="openvino",
            uncertainties=["depth_unavailable", "ocr_unavailable"],
        )
        self.assertTrue(store.delta(after_revision=0, wait_ms=0)["navigation"]["safe_navigation"])

        store.ingest(
            entities=[{"id": "person", "label": "person", "confidence": 0.9}],
            source="openvino",
            uncertainties=["depth_unavailable", "world_switched"],
        )
        self.assertFalse(store.delta(after_revision=0, wait_ms=0)["navigation"]["safe_navigation"])

    def test_stable_entity_id_and_track_id_fallback(self) -> None:
        self.assertEqual(stable_entity_id("yolo", "cup", 7), "yolo:cup:7")
        self.assertEqual(stable_entity_id("yolo", "cup:large", 7), "yolo:cup_large:7")
        self.assertEqual(stable_track_entity_id("yolo", 7), "yolo:track:7")
        self.assertEqual(vrchat_player_entity_id("usr:123"), "vrchat:player:usr_123")
        with self.assertRaises(ValueError):
            stable_entity_id("yolo", "cup", "")

        store = WorldStateStore(clock=lambda: 10.0)
        snapshot = store.ingest(
            entities=[{
                "track_id": 7,
                "label": "cup",
                "confidence": 0.9,
            }],
            source="yolo",
        )
        self.assertEqual(snapshot["entities"][0]["id"], "yolo:cup:7")

    def test_entity_is_bounded_and_expires(self) -> None:
        now = [10.0]
        store = WorldStateStore(clock=lambda: now[0], default_ttl_s=1.0)
        snapshot = store.ingest(
            entities=[
                {
                    "id": "button",
                    "label": "button",
                    "confidence": 1.5,
                    "bbox": [-1.0, 0.25, 1.5, 0.75],
                    "state": "pressed",
                    "attributes": {"long": "x" * 1000},
                    "source": [f"source_{index}" for index in range(20)],
                    "relations": [{"target": index} for index in range(20)],
                }
            ],
            source="yolo",
        )
        entity = snapshot["entities"][0]
        self.assertEqual(entity["confidence"], 1.0)
        self.assertEqual(entity["bbox"], [0.0, 0.25, 1.0, 0.75])
        self.assertLessEqual(len(entity["attributes"]["long"]), 512)
        self.assertLessEqual(len(entity["source"]), 8)
        self.assertLessEqual(len(entity["relations"]), 16)
        self.assertTrue(snapshot["available"])

        now[0] = 11.1
        expired = store.snapshot()
        self.assertFalse(expired["available"])
        self.assertEqual(expired["entities"], [])
        self.assertIn("no_recent_visual_observation", expired["uncertainties"])

    def test_invalid_entities_are_ignored_and_entity_count_is_bounded(self) -> None:
        store = WorldStateStore(max_entities=2, clock=lambda: 1.0)
        snapshot = store.ingest(
            entities=[
                {"id": "a", "label": "a", "confidence": 0.4},
                {"id": "b", "label": "b", "confidence": 0.9},
                {"id": "c", "label": "c", "confidence": 0.8},
                {"label": "missing_id"},
            ]
        )
        self.assertEqual(len(snapshot["entities"]), 2)
        self.assertEqual({item["id"] for item in snapshot["entities"]}, {"b", "c"})

    def test_future_timestamps_are_clamped_and_older_tracks_do_not_replace_newer(self) -> None:
        now = [10.0]
        store = WorldStateStore(clock=lambda: now[0], default_ttl_s=1.0)
        first = store.ingest(
            entities=[{
                "id": "yolo:cup:7",
                "label": "cup",
                "confidence": 0.9,
                "state": "new",
            }],
            source="yolo",
            observed_at=999.0,
        )
        self.assertEqual(first["entities"][0]["age_ms"], 0.0)

        now[0] = 10.5
        reordered = store.ingest(
            entities=[{
                "id": "yolo:cup:7",
                "label": "cup",
                "confidence": 0.95,
                "state": "old",
            }],
            source="yolo",
            observed_at=9.5,
        )
        self.assertEqual(reordered["entities"][0]["state"], "new")
        self.assertEqual(reordered["status"]["last_observation_age_ms"], 500.0)

        now[0] = 11.1
        self.assertFalse(store.snapshot()["available"])

    def test_dataclass_observations_cannot_bypass_normalization(self) -> None:
        now = [20.0]
        store = WorldStateStore(clock=lambda: now[0])
        snapshot = store.ingest(
            entities=[WorldEntity(
                id="yolo:cup:8",
                label="cup",
                confidence=4.0,
                source=("yolo",),
                observed_at=999_999.0,
                ttl_s=0.1,
            )],
            events=[WorldEvent(
                kind="cup_seen",
                target_id="yolo:cup:8",
                confidence=3.0,
                source=("yolo",),
                observed_at=999_999.0,
            )],
        )
        self.assertEqual(snapshot["entities"][0]["confidence"], 1.0)
        self.assertEqual(snapshot["entities"][0]["age_ms"], 0.0)
        self.assertEqual(snapshot["events"][0]["confidence"], 1.0)
        self.assertEqual(snapshot["events"][0]["age_ms"], 0.0)

        now[0] = 20.2
        expired = store.snapshot()
        self.assertEqual(expired["entities"], [])
        self.assertEqual(expired["events"][0]["age_ms"], 200.0)

    def test_remove_entities_is_atomic_source_filtered_and_keeps_events(self) -> None:
        now = [10.0]
        store = WorldStateStore(clock=lambda: now[0])
        store.ingest(
            entities=[
                {
                    "id": "vrchat:player:alice",
                    "label": "player",
                    "source": "vrchat_log",
                    "confidence": 0.9,
                },
                {
                    "id": "vision:player:alice",
                    "label": "player",
                    "source": "vision",
                    "confidence": 0.8,
                },
                {
                    "id": "vrchat:player:bob",
                    "label": "player",
                    "source": "vrchat_log",
                    "confidence": 0.7,
                },
            ],
            source="test",
        )

        result = store.remove_entities(
            ["vrchat:player:alice", "vrchat:player:alice", "missing"],
            source="vrchat_log",
            events=[{
                "type": "player_left",
                "target_id": "vrchat:player:alice",
                "source": "vrchat_log",
                "confidence": 1.0,
            }],
        )

        self.assertEqual(
            {item["id"] for item in result["entities"]},
            {"vision:player:alice", "vrchat:player:bob"},
        )
        self.assertEqual(result["events"][0]["type"], "player_left")
        self.assertEqual(result["events"][0]["target_id"], "vrchat:player:alice")
        # 返回值包含本次变更；其核心世界快照应与后续读取一致。
        current = store.snapshot()
        self.assertEqual(current["entities"], result["entities"])
        self.assertEqual(current["events"], result["events"])
        self.assertEqual(current["status"], result["status"])

    def test_remove_entity_and_source_prefix_helpers(self) -> None:
        store = WorldStateStore(clock=lambda: 20.0)
        store.ingest(
            entities=[
                {"id": "vrchat:player:alice", "label": "player", "source": "vrchat_log"},
                {"id": "vrchat:player:bob", "label": "player", "source": "vrchat_log"},
                {"id": "vrchat:world:portal", "label": "portal", "source": "vrchat_log"},
                {"id": "vision:player:alice", "label": "player", "source": "vision"},
            ]
        )

        self.assertFalse(store.remove_entity("missing"))
        self.assertFalse(store.remove_entity("vision:player:alice", source="vrchat_log"))
        self.assertTrue(store.remove_entity("vrchat:player:alice", source="vrchat_log"))
        self.assertFalse(store.remove_entity("vrchat:player:alice", source="vrchat_log"))
        self.assertEqual(store.remove_entities_by_source("vrchat_log", prefix="vrchat:player:"), 1)
        self.assertEqual(store.remove_entities_by_source("vrchat_log", prefix="vrchat:player:"), 0)
        snapshot = store.snapshot()
        self.assertEqual(
            {item["id"] for item in snapshot["entities"]},
            {"vrchat:world:portal", "vision:player:alice"},
        )

    def test_remove_missing_entity_with_owner_fences_late_first_frame(self) -> None:
        now = [10.0]
        store = WorldStateStore(clock=lambda: now[0], default_ttl_s=10.0)
        self.assertFalse(store.remove_entity("vrchat:player:early", source="vrchat_log"))
        now[0] = 11.0
        stale = store.ingest(entities=[{
            "id": "vrchat:player:early",
            "label": "late",
            "source": "vrchat_log",
            "observed_at": 10.0,
        }], source="vrchat_log")
        self.assertEqual(stale["entities"], [])

    def test_ingest_lifecycle_removal_is_atomic_and_source_scoped(self) -> None:
        now = [30.0]
        store = WorldStateStore(clock=lambda: now[0])
        store.ingest(
            entities=[{
                "id": "vrchat:player:usr_1",
                "label": "player",
                "source": "vrchat_log",
            }]
        )
        result = store.ingest(
            entities=[{
                "id": "vrchat:player:usr_1",
                "label": "stale-reappearance",
                "source": "vrchat_log",
            }],
            events=[{
                "type": "player_left",
                "target_id": "vrchat:player:usr_1",
                "source": "vrchat_log",
                "confidence": 1.0,
            }],
            source="vrchat_log",
            remove_entity_ids="vrchat:player:usr_1",
            remove_source="vrchat_log",
        )
        self.assertEqual(result["changes"]["removed_entity_ids"], ["vrchat:player:usr_1"])
        self.assertEqual(result["changes"]["removed_entity_count"], 1)
        self.assertEqual(result["entities"], [])
        self.assertEqual(result["events"][0]["type"], "player_left")

        # 来源过滤不能删掉同 ID 的其他来源实体。
        store.ingest(entities=[{
            "id": "shared-id",
            "label": "vision-object",
            "source": "vision",
        }])
        scoped = store.ingest(
            source="vrchat_log",
            remove_entity_ids=["shared-id"],
            remove_source="vrchat_log",
        )
        self.assertEqual(scoped["changes"]["removed_entity_ids"], [])
        self.assertEqual(scoped["entities"][0]["id"], "shared-id")
        with self.assertRaises(ValueError):
            store.ingest(remove_source="vrchat_log")

    def test_delayed_player_left_does_not_delete_newer_entity(self) -> None:
        now = [100.0]
        store = WorldStateStore(clock=lambda: now[0], default_ttl_s=10.0)
        store.ingest(
            entities=[{
                "id": "vrchat:player:u1",
                "label": "player",
                "source": "vrchat_log",
                "observed_at": 100.0,
            }],
            source="vrchat_log",
        )

        # 日志事件在 90 时刻观测到，但在更新的检测帧之后才到达，不能擦除新状态。
        now[0] = 101.0
        result = store.ingest(
            events=[{
                "type": "player_left",
                "target_id": "vrchat:player:u1",
                "source": "vrchat_log",
                "observed_at": 90.0,
            }],
            source="vrchat_log",
            observed_at=90.0,
            remove_entity_ids=["vrchat:player:u1"],
            remove_source="vrchat_log",
        )
        self.assertEqual(result["changes"]["removed_entity_ids"], [])
        self.assertEqual(result["entities"][0]["id"], "vrchat:player:u1")

    def test_delete_watermark_blocks_late_frame_but_allows_newer_reentry(self) -> None:
        now = [100.0]
        store = WorldStateStore(clock=lambda: now[0], default_ttl_s=10.0)
        store.ingest(entities=[{
            "id": "vrchat:player:u2",
            "label": "player",
            "source": "vrchat_log",
            "observed_at": 100.0,
        }], source="vrchat_log")

        now[0] = 101.0
        removed = store.ingest(
            source="vrchat_log",
            remove_entity_ids=["vrchat:player:u2"],
            remove_source="vrchat_log",
            observed_at=101.0,
        )
        self.assertEqual(removed["changes"]["removed_entity_ids"], ["vrchat:player:u2"])

        now[0] = 102.0
        stale = store.ingest(entities=[{
            "id": "vrchat:player:u2",
            "label": "stale",
            "source": "vrchat_log",
            "observed_at": 100.0,
        }], source="vrchat_log")
        self.assertEqual(stale["entities"], [])

        now[0] = 103.0
        fresh = store.ingest(entities=[{
            "id": "vrchat:player:u2",
            "label": "rejoined",
            "source": "vrchat_log",
            "observed_at": 102.0,
        }], source="vrchat_log")
        self.assertEqual(fresh["entities"][0]["label"], "rejoined")

    def test_lifecycle_schema_requires_source_and_full_removal_batch(self) -> None:
        store = WorldStateStore(max_removals=1, clock=lambda: 10.0)
        store.ingest(entities=[{
            "id": "target",
            "label": "object",
            "source": "vision",
        }])
        with self.assertRaisesRegex(ValueError, "remove_source is required"):
            store.ingest(remove_entity_ids=["target"])
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            store.ingest(remove_entity_ids=["target"], remove_source=" ")
        with self.assertRaisesRegex(ValueError, "at most 1"):
            store.ingest(
                remove_entity_ids=["missing", "target"],
                remove_source="vision",
            )
        self.assertEqual(store.snapshot()["entities"][0]["id"], "target")

    def test_player_left_must_match_removed_target_and_bulk_reset_rejects_it(self) -> None:
        store = WorldStateStore(clock=lambda: 10.0)
        with self.assertRaisesRegex(ValueError, "target_id"):
            store.ingest(
                events=[{
                    "type": "player_left",
                    "target_id": "a",
                    "source": "vrchat_log",
                }],
                source="vrchat_log",
                remove_entity_ids=["b"],
                remove_source="vrchat_log",
            )
        with self.assertRaisesRegex(ValueError, "cannot publish player_left"):
            store.remove_entities_by_source(
                "vrchat_log",
                events=[{
                    "type": "player_left",
                    "target_id": "vrchat:player:a",
                    "source": "vrchat_log",
                }],
            )

    def test_bulk_source_reset_fences_late_frames(self) -> None:
        now = [10.0]
        store = WorldStateStore(clock=lambda: now[0], default_ttl_s=10.0)
        store.ingest(entities=[{
            "id": "vrchat:player:u3",
            "label": "player",
            "source": "vrchat_log",
            "observed_at": 10.0,
        }], events=[{
            "type": "player_joined",
            "target_id": "vrchat:player:u3",
            "source": "vrchat_log",
        }], source="vrchat_log")
        now[0] = 11.0
        self.assertEqual(
            store.remove_entities_by_source(
                "vrchat_log",
                prefix="vrchat:player:",
                observed_at=10.0,
            ),
            1,
        )
        self.assertEqual(store.snapshot()["events"], [])
        now[0] = 12.0
        stale = store.ingest(entities=[{
            "id": "vrchat:player:u3",
            "label": "stale",
            "source": "vrchat_log",
            "observed_at": 10.0,
        }], source="vrchat_log")
        self.assertEqual(stale["entities"], [])

    def test_lifecycle_source_uses_canonical_owner_for_multi_source_entity(self) -> None:
        now = [10.0]
        store = WorldStateStore(clock=lambda: now[0], default_ttl_s=10.0)
        store.ingest(entities=[{
            "id": "shared",
            "label": "object",
            "source": ["vision", "vrchat_log"],
        }])
        result = store.ingest(
            source="vrchat_log",
            remove_entity_ids=["shared"],
            remove_source="vrchat_log",
        )
        self.assertEqual(result["changes"]["removed_entity_ids"], [])
        self.assertEqual(result["entities"][0]["id"], "shared")

    def test_revision_journal_pages_intermediate_events_without_raw_frames(self) -> None:
        now = [1.0]
        store = WorldStateStore(clock=lambda: now[0], revision_history_size=16)
        store.ingest(
            entities=[{"id": "npc", "label": "npc", "confidence": 0.8}],
            events=[{"type": "npc_waved", "target_id": "npc", "confidence": 0.9}],
            source="openai_vlm",
        )
        now[0] = 2.0
        store.ingest(
            entities=[{"id": "npc", "label": "npc", "confidence": 0.85}],
            source="openai_vlm",
        )

        first = store.delta(after_revision=0, wait_ms=0, limit=1)["journal"]
        self.assertTrue(first["has_more"])
        self.assertEqual(first["entries"][0]["events"][0]["type"], "npc_waved")
        self.assertFalse(first["persistent"])
        self.assertNotIn("frame", first["entries"][0])

        second = store.journal(first["through_revision"], limit=8)
        self.assertFalse(second["has_more"])
        self.assertEqual(second["entries"][0]["entities"][0]["confidence"], 0.85)

    def test_revision_journal_reports_when_a_consumer_falls_behind_capacity(self) -> None:
        now = [0.0]
        store = WorldStateStore(clock=lambda: now[0], revision_history_size=16)
        for index in range(20):
            now[0] = float(index)
            store.ingest(
                entities=[{"id": "npc", "label": "npc", "confidence": 0.8}],
                source="openai_vlm",
            )

        journal = store.journal(0, limit=64)

        self.assertTrue(journal["truncated"])
        self.assertEqual(len(journal["entries"]), 16)
        self.assertGreater(journal["earliest_revision"], 1)
        self.assertEqual(store.snapshot()["memory"]["revision_journal"]["entry_count"], 16)

    def test_semantic_candidate_ids_do_not_merge_on_tiny_bbox_overlap(self) -> None:
        cache = SemanticCandidateCache(clock=lambda: 1.0, session_token="test")
        job = SemanticJob(
            data=b"not-an-image",
            captured_at=1.0,
            frame_id="frame-1",
            revision=1,
            world={"entities": []},
        )

        first, _ = cache.bind({
            "label": "npc a", "semantic_type": "npc", "confidence": 0.9,
            "bbox": [0.0, 0.1, 0.4, 0.5],
        }, job=job)
        second, _ = cache.bind({
            "label": "npc b", "semantic_type": "npc", "confidence": 0.9,
            "bbox": [0.39, 0.1, 0.79, 0.5],
        }, job=job)

        self.assertNotEqual(first["id"], second["id"])

    def _semantic_pair_cache(self, far_first: bool) -> tuple[SemanticCandidateCache, str, str]:
        """建一个含「同屏候选」与「远处撞脸候选」的缓存，返回 (cache, 同屏 id, 远处 id)。"""
        job = SemanticJob(
            data=b"not-an-image",
            captured_at=1.0,
            frame_id="frame-1",
            revision=1,
            world={"entities": []},
        )
        cache = SemanticCandidateCache(clock=lambda: 1.0, session_token="test")
        on_screen = {"label": "npc on screen", "semantic_type": "npc",
                     "confidence": 0.9, "bbox": [0.0, 0.0, 0.5, 0.5]}
        lookalike = {"label": "lookalike across the room", "semantic_type": "npc",
                     "confidence": 0.9, "bbox": [0.8, 0.8, 1.0, 1.0]}
        order = [lookalike, on_screen] if far_first else [on_screen, lookalike]
        bound: dict[str, str] = {}
        for raw in order:
            candidate, _ = cache.bind(raw, job=job)
            bound[candidate["label"]] = candidate["id"]
        near_id = bound["npc on screen"]
        far_id = bound["lookalike across the room"]
        self.assertNotEqual(near_id, far_id)
        # 描述子直接注入：本用例验的是「匹配优先级」，不该受 PIL 是否可用影响。
        cache._items[near_id]["descriptor"] = tuple([0.10] * 192)
        cache._items[far_id]["descriptor"] = tuple([0.90] * 192)
        return cache, near_id, far_id

    def test_spatial_match_is_not_overruled_by_a_lookalike_elsewhere(self) -> None:
        """空间上真正同屏的候选不能被「远处长得像」的候选反超。

        enrich_observation 的注释说「先尝试严格同屏框重叠；仍不匹配才计算外观
        描述子」。旧实现把两件事混在一轮里取 max：同屏候选先拿到 0.85，轮到远处
        候选时 ``score <= best_score`` 成立，外观 1.0 就把 0.85 盖掉了。而且掺不
        掺得进还取决于 dict 的迭代顺序——同屏候选在后时，它自己的外观 0.2 又救不
        回来。两种插入顺序都必须选出同屏那个。
        """
        for far_first in (False, True):
            with self.subTest(far_first=far_first):
                cache, near_id, _ = self._semantic_pair_cache(far_first)
                observation = VisionObservation(
                    entities=({"id": "local_det_1", "label": "avatar", "confidence": 0.9,
                               "bbox": [0.02, 0.02, 0.48, 0.48]},),
                    source="fake_yolo",
                    observed_at=1.0,
                )
                with unittest.mock.patch.object(
                    vision_module, "_semantic_descriptor",
                    return_value=tuple([0.90] * 192),
                ):
                    enriched = cache.enrich_observation(observation, frame=b"frame", now=1.0)

                entity = dict(enriched.entities[0])
                self.assertEqual(
                    entity.get("attributes", {}).get("semantic_candidate_id"), near_id,
                    "远处撞脸的候选反超了真正同屏的候选",
                )
                self.assertEqual(entity.get("label"), "npc on screen")

    def test_appearance_still_matches_when_nothing_overlaps(self) -> None:
        """没有任何候选在框上重叠时，外观兜底必须还在。

        上一条把空间轮和外观轮拆开了，这条守住「拆开不等于砍掉」：只剩远处一个
        候选、外观又极像时，仍然要认。
        """
        cache, _, far_id = self._semantic_pair_cache(False)
        with cache._lock:
            cache._items.pop(
                next(key for key, item in cache._items.items()
                     if item.get("label") == "npc on screen"),
                None,
            )
        observation = VisionObservation(
            entities=({"id": "local_det_1", "label": "avatar", "confidence": 0.9,
                       "bbox": [0.02, 0.02, 0.48, 0.48]},),
            source="fake_yolo",
            observed_at=1.0,
        )
        with unittest.mock.patch.object(
            vision_module, "_semantic_descriptor", return_value=tuple([0.90] * 192),
        ):
            enriched = cache.enrich_observation(observation, frame=b"frame", now=1.0)

        entity = dict(enriched.entities[0])
        self.assertEqual(
            entity.get("attributes", {}).get("semantic_candidate_id"), far_id,
            "无空间匹配时外观兜底失效了",
        )


class _Detector:
    name = "fake_yolo"

    def __init__(self) -> None:
        self.calls = 0

    def status(self):
        return {"available": True, "backend": "test"}

    def observe(self, frame, *, now):
        self.calls += 1
        return VisionObservation(
            entities=({"id": "avatar_1", "label": "avatar", "confidence": 0.9},),
            source=self.name,
            observed_at=now,
        )


class _Semantic:
    name = "fake_vlm"

    def __init__(self) -> None:
        self.calls = 0

    def status(self):
        return {"available": True, "backend": "test"}

    def observe(self, frame, *, world, now):
        self.calls += 1
        return VisionObservation(
            events=({"type": "avatar_seen", "target_id": "avatar_1", "confidence": 0.8},),
            source=self.name,
            observed_at=now,
        )


class _FrameSource:
    name = "fake_source"

    def __init__(self) -> None:
        self.closed = False
        self.frames = 0

    def status(self):
        return {"available": not self.closed, "frames": self.frames}

    def read(self):
        if self.closed:
            return None
        self.frames += 1
        return {"frame": self.frames}

    def close(self):
        self.closed = True


class _LateFrameSource(_FrameSource):
    """模拟 close() 后才返回一帧的采集源，用于验证停止竞态。"""

    def __init__(self) -> None:
        super().__init__()
        self.read_entered = threading.Event()
        self.release_read = threading.Event()

    def read(self):
        self.read_entered.set()
        self.release_read.wait(2.0)
        # 即使 close() 已经被调用，也故意返回一帧迟到画面。
        self.frames += 1
        return {"frame": self.frames}


class _WorkerDetector:
    name = "fake_detector"

    def __init__(self) -> None:
        self.calls = 0
        self.first_result = threading.Event()

    def status(self):
        return {"available": True, "backend": "test"}

    def observe(self, frame, *, now):
        self.calls += 1
        self.first_result.set()
        return VisionObservation(
            entities=({
                "track_id": 7,
                "label": "cup",
                "confidence": 0.9,
                "ttl_s": 0.5,
            },),
            source=self.name,
            observed_at=now,
            frame_id=str(frame["frame"]),
        )


class VisionRuntimeTests(unittest.TestCase):
    def test_lifecycle_mapping_rejects_scalar_and_blank_source(self) -> None:
        runtime = VisionRuntime(WorldStateStore())
        with self.assertRaisesRegex(ValueError, "must be an array"):
            runtime.ingest({"remove_entity_ids": "entity"})
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            runtime.ingest({"remove_entity_ids": ["entity"], "remove_source": " "})
        with self.assertRaisesRegex(ValueError, "observation must be an object"):
            runtime.ingest(42)  # type: ignore[arg-type]

    def test_normal_observation_keeps_legacy_store_signature_compatible(self) -> None:
        class LegacyStore:
            def __init__(self):
                self.calls = []

            def ingest(self, entities, events, *, source, observed_at):
                self.calls.append((entities, events, source, observed_at))
                return {"entities": [], "events": [], "status": {}}

            def set_backend_status(self, *_args):
                return None

        store = LegacyStore()
        runtime = VisionRuntime(store)  # type: ignore[arg-type]
        runtime.ingest(VisionObservation(source="legacy"))
        self.assertEqual(store.calls[0][2], "legacy")

    def test_optional_mss_source_degrades_without_model_dependencies(self) -> None:
        source = MssFrameSource()
        status = source.status()
        self.assertIn("available", status)
        if not optional_dependency_status()["mss"]:
            self.assertFalse(status["available"])
        source.close()

    def test_callback_and_worker_keep_capture_outside_control_path(self) -> None:
        observed = []
        store = WorldStateStore()
        runtime = VisionRuntime(
            store,
            detector=_WorkerDetector(),
            observation_callback=lambda item, result: observed.append((item, result)),
        )
        source = _FrameSource()
        detector = runtime.detector
        worker = VisionWorker(runtime, source, interval_s=0.01, queue_size=1)
        self.assertTrue(worker.start())
        self.assertTrue(detector.first_result.wait(1.0))
        worker.stop()

        status = worker.status()
        self.assertFalse(status["running"])
        self.assertGreaterEqual(status["frames_captured"], 1)
        self.assertGreaterEqual(status["frames_processed"], 1)
        self.assertTrue(source.closed)
        self.assertTrue(observed)
        snapshot = store.snapshot()
        self.assertEqual(snapshot["entities"][0]["id"], "fake_detector:cup:7")
        self.assertEqual(snapshot["entities"][0]["source"], ["fake_detector"])

    def test_worker_without_detector_does_not_start(self) -> None:
        source = _FrameSource()
        runtime = VisionRuntime(WorldStateStore())
        worker = VisionWorker(runtime, source, interval_s=0.01)
        self.assertFalse(worker.start())
        self.assertIn("no detector", worker.status()["last_error"])
        worker.stop()

    def test_capture_only_worker_reports_frames_without_fabricating_world_entities(self) -> None:
        source = _FrameSource()
        store = WorldStateStore()
        runtime = VisionRuntime(store)
        worker = VisionWorker(runtime, source, interval_s=0.01, capture_only=True)
        self.assertTrue(worker.start())
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and worker.status()["frames_captured"] < 1:
            time.sleep(0.005)
        worker.stop()
        status = worker.status()
        self.assertTrue(status["capture_only"])
        self.assertGreaterEqual(status["frames_captured"], 1)
        self.assertEqual(store.snapshot()["entities"], [])

    def test_late_frame_after_stop_cannot_reactivate_capture_or_write_world(self) -> None:
        source = _LateFrameSource()
        store = WorldStateStore()
        runtime = VisionRuntime(store, detector=_WorkerDetector())
        worker = VisionWorker(runtime, source, interval_s=0.01)
        self.assertTrue(worker.start())
        self.assertTrue(source.read_entered.wait(1.0))

        stopper = threading.Thread(target=worker.stop)
        stopper.start()
        # 让 stop() 先设置停止门，再释放阻塞的 read()。
        time.sleep(0.02)
        source.release_read.set()
        stopper.join(2.0)

        self.assertFalse(stopper.is_alive())
        self.assertFalse(runtime.capture_state()["active"])
        self.assertEqual(store.snapshot()["entities"], [])

    def test_stopped_worker_frame_is_rejected_by_runtime_ingest(self) -> None:
        store = WorldStateStore()
        runtime = VisionRuntime(store)
        runtime.set_capture_state(False, "manual_stop")
        result = runtime.ingest(
            VisionObservation(
                source="late_detector",
                entities=({"id": "stale", "label": "stale", "confidence": 0.9},),
            ),
            _reactivate=False,
        )
        self.assertFalse(result["available"])
        self.assertEqual(store.snapshot()["entities"], [])

    def test_detector_runs_every_frame_and_semantic_backend_is_rate_limited(self) -> None:
        now = [0.0]
        detector = _Detector()
        semantic = _Semantic()
        runtime = VisionRuntime(
            WorldStateStore(clock=lambda: now[0]),
            detector=detector,
            semantic=semantic,
            semantic_cooldown_s=1.0,
            clock=lambda: now[0],
        )

        try:
            runtime.process_frame(b"jpeg")
            deadline = time.monotonic() + 1.0
            while semantic.calls < 1 and time.monotonic() < deadline:
                time.sleep(0.005)
            now[0] = 0.25
            runtime.process_frame(b"jpeg")
            now[0] = 1.1
            runtime.process_frame(b"jpeg")
            deadline = time.monotonic() + 1.0
            while semantic.calls < 2 and time.monotonic() < deadline:
                time.sleep(0.005)

            self.assertEqual(detector.calls, 3)
            self.assertEqual(semantic.calls, 2)
            snapshot = runtime.snapshot()
            self.assertEqual(snapshot["status"]["entity_count"], 1)
            self.assertEqual(snapshot["status"]["event_count"], 2)
            self.assertTrue(snapshot["vision"]["detector"]["available"])
            self.assertTrue(snapshot["vision"]["semantic"]["available"])
            self.assertEqual(snapshot["vision"]["semantic_worker"]["processed"], 2)
        finally:
            runtime.close()

    def test_semantic_worker_does_not_block_detection_and_binds_stable_id(self) -> None:
        class SlowSemantic:
            name = "slow_vlm"

            def __init__(self) -> None:
                self.started = threading.Event()
                self.release = threading.Event()

            def status(self):
                return {"available": True}

            def observe(self, frame, *, world, now):
                self.started.set()
                self.release.wait(1.0)
                return VisionObservation(
                    entities=({
                        "label": "white seated npc",
                        "semantic_type": "npc",
                        "confidence": 0.91,
                        "bbox": [0.2, 0.3, 0.45, 0.8],
                    },),
                    source=self.name,
                    observed_at=now,
                )

        now = [5.0]
        semantic = SlowSemantic()
        runtime = VisionRuntime(
            WorldStateStore(clock=lambda: now[0]),
            semantic=semantic,
            semantic_cooldown_s=0.1,
            clock=lambda: now[0],
        )
        try:
            started = time.perf_counter()
            runtime.process_frame(b"jpeg")
            elapsed = time.perf_counter() - started
            self.assertLess(elapsed, 0.1)
            self.assertTrue(semantic.started.wait(0.5))
            semantic.release.set()
            deadline = time.monotonic() + 1.0
            candidate_id = None
            while time.monotonic() < deadline:
                candidates = runtime.status()["semantic_candidates"]["candidates"]
                if candidates:
                    candidate_id = candidates[0]["id"]
                    break
                time.sleep(0.005)
            self.assertIsNotNone(candidate_id)
            self.assertTrue(str(candidate_id).startswith("semantic:session:"))
            self.assertFalse(runtime.status()["semantic_candidates"]["persistent"])

            now[0] = 5.2
            runtime.process_frame(b"jpeg", force_semantic=True)
            deadline = time.monotonic() + 1.0
            while runtime.status()["semantic_worker"]["processed"] < 2 and time.monotonic() < deadline:
                time.sleep(0.005)
            candidates = runtime.status()["semantic_candidates"]["candidates"]
            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0]["id"], candidate_id)
            self.assertEqual(candidates[0]["semantic_type"], "npc")
        finally:
            semantic.release.set()
            runtime.close()

    def test_slow_semantic_result_enriches_a_later_local_frame_instead_of_replaying_old_time(self) -> None:
        class BoxDetector:
            name = "box_detector"

            def status(self):
                return {"available": True}

            def observe(self, frame, *, now):
                return VisionObservation(
                    entities=({
                        "id": "avatar:session:test:1",
                        "label": "person",
                        "confidence": 0.95,
                        "bbox": [0.2, 0.3, 0.45, 0.8],
                        "attributes": {"bearing_deg": -15.0, "apparent_height": 0.5},
                    },),
                    source=self.name,
                    observed_at=now,
                )

        class DelayedSemantic:
            name = "delayed_vlm"

            def __init__(self):
                self.started = threading.Event()
                self.release = threading.Event()

            def status(self):
                return {"available": True}

            def observe(self, frame, *, world, now):
                self.started.set()
                self.release.wait(1.0)
                return VisionObservation(
                    entities=({
                        "label": "white seated npc",
                        "semantic_type": "npc",
                        "confidence": 0.9,
                        "bbox": [0.2, 0.3, 0.45, 0.8],
                    },),
                    source=self.name,
                    observed_at=now,
                )

        now = [0.0]
        semantic = DelayedSemantic()
        runtime = VisionRuntime(
            WorldStateStore(clock=lambda: now[0]),
            detector=BoxDetector(),
            semantic=semantic,
            semantic_cooldown_s=60.0,
            clock=lambda: now[0],
        )
        try:
            runtime.process_frame(b"jpeg", observed_at=0.0)
            self.assertTrue(semantic.started.wait(0.5))
            now[0] = 10.0
            semantic.release.set()
            deadline = time.monotonic() + 1.0
            while not runtime.status()["semantic_candidates"]["candidates"] and time.monotonic() < deadline:
                time.sleep(0.005)

            # 旧 VLM 帧的 observed_at=0 已经过期；分类必须等当前 detector 再确认位置。
            current = runtime.process_frame(b"jpeg", observed_at=10.0)
            entity = current["entities"][0]
            self.assertEqual(entity["id"], "avatar:session:test:1")
            self.assertEqual(entity["attributes"]["semantic_type"], "npc")
            self.assertTrue(entity["attributes"]["semantic_verified"])
            self.assertLess(entity["age_ms"], 10.0)
        finally:
            semantic.release.set()
            runtime.close()

    def test_main_llm_semantic_request_is_single_slot_and_commits_to_next_local_frame(self) -> None:
        class BoxDetector:
            name = "box_detector"

            def status(self):
                return {"available": True}

            def observe(self, frame, *, now):
                return VisionObservation(
                    entities=({
                        "id": "avatar:session:test:1",
                        "label": "person",
                        "confidence": 0.96,
                        "bbox": [0.2, 0.2, 0.5, 0.9],
                        "attributes": {"bearing_deg": -13.5, "apparent_height": 0.7},
                    },),
                    source=self.name,
                    observed_at=now,
                    frame_id=f"frame-{now}",
                )

        now = [1.0]
        runtime = VisionRuntime(
            WorldStateStore(clock=lambda: now[0]),
            detector=BoxDetector(),
            main_llm_semantic=True,
            main_llm_min_interval_s=12.0,
            frame_cache_interval_s=0.0,
            clock=lambda: now[0],
        )
        try:
            runtime.process_frame(b"jpeg", observed_at=1.0)
            created = runtime.request_main_llm_semantics(
                {"semantic_type": "npc", "min_confidence": 0.7},
            )
            self.assertTrue(created["accepted"])
            self.assertTrue(created["created"])

            # detector 连续报告未解决也只能复用一个 pending 槽，不能按帧刷图。
            duplicate = runtime.request_main_llm_semantics({"semantic_type": "npc"})
            self.assertTrue(duplicate["accepted"])
            self.assertFalse(duplicate["created"])
            self.assertEqual(duplicate["request_id"], created["request_id"])

            request = runtime.main_llm_semantic_request()
            self.assertTrue(request["available"])
            self.assertEqual(request["request_id"], created["request_id"])
            self.assertIsInstance(request["data"], bytes)
            repeated = runtime.main_llm_semantic_request(
                after_request_id=request["request_id"]
            )
            self.assertFalse(repeated["available"])
            self.assertEqual(repeated["reason"], "no_new_request")

            stale = runtime.commit_main_llm_semantics(
                request["request_id"],
                request["revision"] + 1,
                [],
            )
            self.assertFalse(stale["accepted"])
            self.assertEqual(stale["reason"], "frame_revision_mismatch")

            committed = runtime.commit_main_llm_semantics(
                request["request_id"],
                request["revision"],
                [{
                    "target_id": "avatar:session:test:1",
                    "semantic_type": "npc",
                    "label": "white seated npc",
                    "confidence": 0.93,
                }],
            )
            self.assertTrue(committed["accepted"])
            self.assertEqual(committed["classified"], 1)
            self.assertEqual(
                committed["position_update"],
                "deferred_to_next_local_detection",
            )

            # 主 LLM 的旧帧不直接更新位置；下一帧 detector 才带上语义缓存。
            now[0] = 2.0
            current = runtime.process_frame(b"jpeg", observed_at=2.0)
            entity = current["entities"][0]
            self.assertEqual(entity["id"], "avatar:session:test:1")
            self.assertEqual(entity["attributes"]["semantic_type"], "npc")
            self.assertTrue(entity["attributes"]["semantic_verified"])
            self.assertIn("main_llm_vlm", entity["source"])
            status = runtime.status()["main_llm_semantic"]
            self.assertEqual(status["requests_created"], 1)
            self.assertEqual(status["requests_committed"], 1)
            self.assertEqual(status["results_rejected"], 1)
        finally:
            runtime.close()

    def test_main_llm_can_seed_open_category_candidate_without_local_box(self) -> None:
        now = [3.0]
        runtime = VisionRuntime(
            WorldStateStore(clock=lambda: now[0]),
            main_llm_semantic=True,
            frame_cache_interval_s=0.0,
            clock=lambda: now[0],
        )
        try:
            runtime.process_frame(b"jpeg", observed_at=3.0)
            created = runtime.request_main_llm_semantics({"semantic_type": "object"})
            self.assertTrue(created["accepted"])
            request = runtime.main_llm_semantic_request()
            self.assertTrue(request["available"])
            self.assertEqual((request.get("overlay") or {}).get("entities_available"), 0)

            committed = runtime.commit_main_llm_semantics(
                request["request_id"],
                request["revision"],
                [{
                    "bbox": [0.55, 0.25, 0.82, 0.88],
                    "semantic_type": "npc",
                    "label": "map npc",
                    "confidence": 0.81,
                }],
            )
            self.assertTrue(committed["accepted"])
            self.assertTrue(
                committed["bindings"][0]["target_id"].startswith("semantic:session:")
            )
            self.assertEqual(
                runtime.status()["semantic_candidates"]["candidates"][0]["semantic_type"],
                "npc",
            )
        finally:
            runtime.close()

    def test_cancelled_main_llm_request_exposes_lightweight_tombstone(self) -> None:
        now = [5.0]
        runtime = VisionRuntime(
            WorldStateStore(clock=lambda: now[0]),
            main_llm_semantic=True,
            frame_cache_interval_s=0.0,
            clock=lambda: now[0],
        )
        try:
            runtime.process_frame(b"jpeg", observed_at=5.0)
            created = runtime.request_main_llm_semantics({"semantic_type": "npc"})
            request_id = created["request_id"]
            runtime.clear_main_llm_semantic_request("explore_duration_exhausted")

            cancelled = runtime.main_llm_semantic_request(after_request_id=request_id)
            self.assertFalse(cancelled["available"])
            self.assertEqual(cancelled["reason"], "request_cancelled")
            self.assertEqual(cancelled["request_id"], request_id)
            self.assertEqual(cancelled["cancellation_reason"], "explore_duration_exhausted")
            status = runtime.status()["main_llm_semantic"]
            self.assertEqual(status["requests_cancelled"], 1)
            self.assertEqual(status["last_cancelled_request_id"], request_id)

            stale = runtime.commit_main_llm_semantics(request_id, created["revision"], [])
            self.assertFalse(stale["accepted"])
            self.assertEqual(stale["reason"], "request_cancelled")
        finally:
            runtime.close()

    def test_wander_route_request_requires_exact_id_and_fresh_frame(self) -> None:
        """路线消费只认原请求，且不会让静态方向决定存活超过执行时限。"""
        now = [1.0]
        runtime = VisionRuntime(
            WorldStateStore(clock=lambda: now[0]),
            main_llm_semantic=True,
            frame_cache_interval_s=0.0,
            clock=lambda: now[0],
        )
        try:
            runtime.process_frame(b"jpeg", observed_at=1.0)
            created = runtime.request_main_llm_semantics(
                {"semantic_type": "object"},
                reason="agent_wander_direction_unresolved",
                force=True,
            )
            mismatch = runtime.consume_main_llm_route_request(
                created["request_id"] + ":old"
            )
            self.assertFalse(mismatch["accepted"])
            self.assertEqual(mismatch["reason_code"], "route_request_id_mismatch")

            now[0] = 22.0
            expired = runtime.consume_main_llm_route_request(created["request_id"])
            self.assertFalse(expired["accepted"])
            self.assertEqual(expired["reason_code"], "wander_route_frame_expired")

            runtime.process_frame(b"jpeg", observed_at=22.0)
            renewed = runtime.request_main_llm_semantics(
                {"semantic_type": "object"},
                reason="agent_wander_direction_unresolved",
                force=True,
            )
            consumed = runtime.consume_main_llm_route_request(renewed["request_id"])
            self.assertTrue(consumed["accepted"])
            self.assertEqual(consumed["target_binding"], "none")
            status = runtime.status()["main_llm_semantic"]
            self.assertEqual(status["route_requests_consumed"], 1)
            self.assertIsNone(status["request_id"])
        finally:
            runtime.close()

    def test_detect_interval_throttles_inference_without_erasing_the_world(self) -> None:
        """检测占空比是 CPU 上限的第二个轴，但跳帧不能变成"看到了空场景"。

        限线程只管"一次推理占几个核"，限间隔才管"一秒推几次"，两者相乘才是
        实际占用。而跳过的帧必须**不写**世界状态：补一个空观测会把「这一帧
        没看」伪造成「这一帧什么都没有」，实体会在两次推理之间整体闪烁消失。
        不写则由 store 自己让 age_ms 长上去，「多久之前看到的」仍然是真话。
        """
        now = [0.0]
        detector = _Detector()
        runtime = VisionRuntime(
            WorldStateStore(clock=lambda: now[0]),
            detector=detector,
            detect_interval_s=0.5,
            clock=lambda: now[0],
        )

        runtime.process_frame(object())
        self.assertEqual(detector.calls, 1)
        # 间隔内的帧被跳过：推理次数不涨，但已有实体不能消失。
        for moment in (0.1, 0.25, 0.49):
            now[0] = moment
            snapshot = runtime.process_frame(object())
            self.assertEqual(detector.calls, 1, moment)
            self.assertEqual(len(snapshot["entities"]), 1, moment)

        now[0] = 0.5
        runtime.process_frame(object())
        self.assertEqual(detector.calls, 2)

        throttle = runtime.snapshot()["vision"]["detect_throttle"]
        self.assertEqual(throttle["interval_s"], 0.5)
        self.assertEqual(throttle["skipped_frames"], 3)

    def test_zero_detect_interval_leaves_every_frame_inferred(self) -> None:
        """0 表示不限速——这是基准测量和默认行为依赖的出口，不能被钳成有限值。"""
        now = [0.0]
        detector = _Detector()
        runtime = VisionRuntime(
            WorldStateStore(clock=lambda: now[0]),
            detector=detector,
            detect_interval_s=0.0,
            clock=lambda: now[0],
        )
        for index in range(4):
            now[0] = index * 0.001
            runtime.process_frame(object())
        self.assertEqual(detector.calls, 4)
        self.assertEqual(runtime.snapshot()["vision"]["detect_throttle"]["skipped_frames"], 0)

    def test_an_obscured_frame_is_not_inferred_at_all(self) -> None:
        """窗口被盖住时抓到的是上层窗口的像素，对它推理等于凭空造实体。

        DXGI 抓的是合成后的桌面，被遮挡时采集"成功"但内容是别的应用。检测器
        在浏览器或聊天窗里找到的人形会被写成世界里的玩家，而下游分不出真假。
        所以整帧不推理——检测器和 VLM 一个都不叫。
        """
        detector = _Detector()
        semantic = _Semantic()
        runtime = VisionRuntime(detector=detector, semantic=semantic)

        snapshot = runtime.process_frame(object(), source_obscured=True)

        self.assertEqual(detector.calls, 0)
        self.assertEqual(semantic.calls, 0)
        self.assertEqual(snapshot["entities"], [])
        self.assertIn("visual_capture_occluded", snapshot["uncertainties"])
        self.assertEqual(snapshot["vision"]["obscured_frames"], 1)

    def test_occlusion_uncertainty_stops_movement(self) -> None:
        """看不见就不该走：这条不确定性必须留在阻断集合里。

        ``INFORMATIONAL_UNCERTAINTIES`` 白名单里的编码不阻断移动。遮挡说的是
        "当前观测不可信"，不是"这项能力天生没有"，一旦被误加进白名单，机器人
        就会照着一屏浏览器画面继续导航。
        """
        self.assertEqual(
            blocking_uncertainties(["visual_capture_occluded"]),
            ["visual_capture_occluded"],
        )

    def test_obscured_frames_let_known_entities_age_out_instead_of_erasing_them(self) -> None:
        """遮挡不是离场证据，已有实体只能按各自 TTL 自然老化。

        强清会把"我暂时看不见"伪造成"它们走了"，Alt-Tab 一下世界就空掉；而 TTL
        路径保留了 age_ms，"多久之前看到的"仍然是真话。
        """
        now = [0.0]
        detector = _Detector()
        runtime = VisionRuntime(
            WorldStateStore(clock=lambda: now[0]),
            detector=detector,
            clock=lambda: now[0],
        )
        runtime.process_frame(object())
        self.assertEqual(len(runtime.snapshot()["entities"]), 1)

        for moment in (0.2, 0.4, 0.6):
            now[0] = moment
            snapshot = runtime.process_frame(object(), source_obscured=True)
            self.assertEqual(len(snapshot["entities"]), 1, moment)
            self.assertNotIn("changes", snapshot, moment)

        self.assertEqual(detector.calls, 1)
        self.assertGreater(snapshot["entities"][0]["age_ms"], 0.0)

    def test_obscured_writes_follow_the_detect_interval(self) -> None:
        """遮挡期间的声明也要限流，否则每帧都在推高世界修订号。

        遮挡可能持续几分钟。若每帧都写一次，消费者的增量流会被一条重复的
        不确定性刷满，真正的变化反而被挤出窗口。
        """
        now = [0.0]
        runtime = VisionRuntime(
            WorldStateStore(clock=lambda: now[0]),
            detector=_Detector(),
            detect_interval_s=0.5,
            clock=lambda: now[0],
        )
        first = runtime.process_frame(object(), source_obscured=True)["status"]["revision"]
        for moment in (0.1, 0.25, 0.49):
            now[0] = moment
            self.assertEqual(
                runtime.process_frame(object(), source_obscured=True)["status"]["revision"],
                first,
                moment,
            )

        now[0] = 0.5
        self.assertGreater(
            runtime.process_frame(object(), source_obscured=True)["status"]["revision"],
            first,
        )
        vision = runtime.snapshot()["vision"]
        self.assertEqual(vision["obscured_frames"], 5)
        self.assertEqual(vision["detect_throttle"]["skipped_frames"], 3)

    def test_worker_reads_occlusion_from_the_source_before_inferring(self) -> None:
        """遮挡状态由采集源报告，worker 只负责把它传下去。

        运行时拿不到窗口句柄，只有采集源知道自己抓的是不是目标窗口。
        """
        class ObscuredSource(_FrameSource):
            def status(self):
                return {"available": True, "window_found": True, "window_obscured": True}

        detector = _Detector()
        runtime = VisionRuntime(detector=detector)
        worker = VisionWorker(runtime=runtime, source=ObscuredSource(), interval_s=0.01)
        worker.start()
        try:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and runtime.status()["obscured_frames"] < 1:
                time.sleep(0.01)
        finally:
            worker.stop()

        self.assertGreaterEqual(runtime.status()["obscured_frames"], 1)
        self.assertEqual(detector.calls, 0)
        self.assertIn("visual_capture_occluded", runtime.snapshot()["uncertainties"])

    def test_worker_treats_an_unreadable_source_status_as_visible(self) -> None:
        """探测故障不能停掉全部感知：宁放不误封。

        把 status() 抛异常读成"被遮挡"，等于用一个诊断故障换掉整条视觉通路。
        """
        class BrokenStatusSource(_FrameSource):
            def status(self):
                raise RuntimeError("status unavailable")

        detector = _Detector()
        runtime = VisionRuntime(detector=detector)
        worker = VisionWorker(runtime=runtime, source=BrokenStatusSource(), interval_s=0.01)
        worker.start()
        try:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and detector.calls < 1:
                time.sleep(0.01)
        finally:
            worker.stop()

        self.assertGreaterEqual(detector.calls, 1)
        self.assertEqual(runtime.status()["obscured_frames"], 0)

    def test_backend_error_is_reported_without_raising_to_control_loop(self) -> None:
        class BrokenDetector(_Detector):
            def observe(self, frame, *, now):
                raise RuntimeError("detector offline")

        runtime = VisionRuntime(detector=BrokenDetector())
        snapshot = runtime.process_frame(object())
        self.assertIn("detector offline", snapshot["vision"]["last_error"])

    def test_stopped_capture_masks_stale_world_without_deleting_store(self) -> None:
        store = WorldStateStore()
        runtime = VisionRuntime(store)
        runtime.ingest(VisionObservation(
            source="test_detector",
            entities=({"id": "button", "label": "button", "confidence": 0.9},),
        ))
        self.assertTrue(runtime.snapshot()["available"])

        runtime.set_capture_state(False, "manual_stop")
        masked = runtime.snapshot()
        self.assertFalse(masked["available"])
        self.assertEqual(masked["entities"], [])
        self.assertIn("visual_capture_stopped", masked["uncertainties"])
        self.assertEqual(masked["capture_reason"], "manual_stop")
        self.assertEqual(store.snapshot()["entities"][0]["id"], "button")

        delta = runtime.delta(after_revision=0, wait_ms=0)
        self.assertFalse(delta["world"]["available"])
        self.assertEqual(delta["changes"]["entities"], [])
        self.assertEqual(delta["journal"]["entries"], [])
        self.assertEqual(delta["journal"]["through_revision"], delta["revision"])
        self.assertFalse(delta["navigation"]["safe_navigation"])

        runtime.set_capture_state(True, "running")
        self.assertEqual(runtime.snapshot()["entities"][0]["id"], "button")


if __name__ == "__main__":
    unittest.main()
