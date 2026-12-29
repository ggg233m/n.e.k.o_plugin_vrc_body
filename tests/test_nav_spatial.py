"""空间查询与栅格视图的快照契约，全程不启动导航线程。"""
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.nav_grid import FREE, UNK, GridMeta, NavGrid
from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator


@pytest.fixture
def nav():
    navigator = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda *_: None, send_turn=lambda *_: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "offline",
        cfg=OnlineNavConfig(loop_closure=False, stereo_prewarm=False),
    )
    grid = np.full((80, 90), UNK, dtype=np.uint8)
    grid[10:70, 10:80] = FREE
    ng = NavGrid(grid, GridMeta(0.1, (0.0, 0.0), 1.0))
    ng.build(0.25)
    navigator.session.ng = ng
    navigator._est = lambda: {"state": "localized", "xy": (3.0, 3.0), "theta": 0.0}
    navigator._kf_poses_snap = {1: (2.0, 3.0, 0.0), 2: (5.0, 4.0, 0.0)}
    return navigator


def test_som_only_publishes_marks_for_successfully_encoded_images(nav, monkeypatch):
    img = np.zeros((240, 320, 3), np.uint8)
    landmark = {"entity_id": "chair", "label": "Chair", "center_map_world": [5.0, 3.0, 0.0]}
    nav._semantic = SimpleNamespace(list_landmarks=lambda **_: [landmark])
    first = nav.annotate_first_person_som(img)
    assert first["ok"] and first["marks"][0]["entity_id"] == "chair"
    landmark["entity_id"] = "table"
    with monkeypatch.context() as patch:
        patch.setattr(cv2, "imencode", lambda *_: (False, None))
        assert nav.annotate_first_person_som(img)["reason"] == "jpeg_encode_failed"
    assert nav.resolve_som_mark("#1")["entity_id"] == "chair"
    assert nav.annotate_first_person_som(img)["ok"]
    assert nav.resolve_som_mark("#1")["entity_id"] == "table"
    # 成功返回没有标记的画面时，不能继续沿用上次的标记。
    nav._semantic = None
    assert nav.annotate_first_person_som(img)["marks"] == []
    assert nav.resolve_som_mark("#1") is None
    assert not img.any()


def test_som_discards_image_if_session_changes_during_encoding(nav, monkeypatch):
    encode = cv2.imencode

    def restart_during_encoding(*args):
        with nav._state_lock:
            nav._gen += 1
        nav._som_marks = {"#1": {"entity_id": "new"}}
        return encode(*args)

    monkeypatch.setattr(cv2, "imencode", restart_during_encoding)
    result = nav.annotate_first_person_som(np.zeros((240, 320, 3), np.uint8))
    assert result == {"ok": False, "available": False, "reason": "session_changed"}
    assert nav.resolve_som_mark("#1")["entity_id"] == "new"


def test_recovery_uses_corrected_anchors_and_ignores_too_close_zones(nav):
    nav._clearance = (0.2, 2.0, 0.9)
    nav._zone_choices = {"Z1": {"goal_xy_m": (3.5, 3.0)}, "Z2": {"goal_xy_m": (3.0, 4.0)}}
    nav._frontier_choices = {
        "F2": {"goal_xy_m": (3.2, 3.0), "anchor_kf": 2, "anchor_local": (0.0, 0.0)},
        "F1": {"goal_xy_m": (4.0, 3.0)},
    }
    move, zone, frontier = nav.recovery_options()
    assert (move["direction"], move["dist_m"]) == ("left", 1.5)
    assert (zone["zone"], zone["dist_m"]) == ("Z2", 1.0)
    assert (frontier["frontier"], frontier["dist_m"]) == ("F1", 1.0)
    nav._est = lambda: {"state": "unknown"}
    nav._clearance = (9.9, 9.9, 9.9)
    assert nav.recovery_options() == [{"action": "explore", "reason": "resume_frontier_exploration"}]


@pytest.mark.parametrize("found", [True, False])
def test_context_reuses_one_landmark_query_for_text_and_keyframes(nav, found):
    # 若第二次查时地图刚好更新，文字与关键帧就会指向两个不同的实体。
    def landmark(k):
        return {"entity_id": str(k), "label": "chair", "best_kf_id": k, "kf_ids": [k],
                "center_map_world": [float(k + 1), 3.0, 0.0]}

    nav._est = Mock(wraps=nav._est)
    nav._mem = Mock()
    nav._mem.status.return_value = {"world_id": "world", "session_id": "session"}
    nav._mem.thumb_ids.return_value = frozenset({1, 2})
    nav._semantic = Mock()
    nav._semantic.list_landmarks.return_value = []
    nav._semantic.keyframe_summaries.return_value = {}
    nav._semantic.query_landmark.side_effect = [[landmark(1)] if found else [], [landmark(2)]]
    result = nav.spatial_context(query="chair")
    expected = ["1"] if found else []
    assert [e["id"] for e in result["matched_landmarks"]] == expected
    assert [f["entity_id"] for f in result["matched_keyframes"]] == expected
    nav._semantic.query_landmark.assert_called_once()
    nav._mem.status.assert_called_once()
    nav._est.assert_called_once()


def test_zone_recall_refreshes_only_when_selected_and_cache_is_empty(nav):
    nav.list_zones = Mock(wraps=nav.list_zones)
    # 多个选择条件同时存在时，帧号和前沿优先，不能顺便刷新区域版本。
    assert nav.recall_keyframes(kf_id=1, zone_id="spawn")["mode"] == "kf"
    assert nav.recall_keyframes(frontier_id="1", zone_id="spawn")["reason"] == "frontier_not_found"
    nav.list_zones.assert_not_called()

    first = nav.recall_keyframes(zone_id="spawn", require_thumb=False)
    # 起点吸附在 0.1 m 栅格中心，回环平移后仍保留这半格偏移。
    assert first["target"] == {"zone_id": "origin", "goal_xy_m": [2.05, 3.05]}
    nav._kf_poses_snap = {1: (3.0, 4.0, 0.0)}
    second = nav.recall_keyframes(zone_id="origin", require_thumb=False)
    assert second["target"]["goal_xy_m"] == [3.05, 4.05]
    nav.list_zones.assert_called_once_with()


def test_annotation_keeps_separate_revisions_and_does_not_modify_grid(nav):
    nav._frontier_rev, nav._zone_rev = 10, 20
    grid = nav.session.ng.grid
    original = grid.copy()
    view = nav.grid_view("tristate", annotate=True)
    assert (view["rows"], view["cols"]) == grid.shape
    assert view["image_size"][0] > view["cols"]
    assert view["frontier_revision"] == nav._frontier_rev == 11
    assert view["zone_revision"] == nav._zone_rev == 21
    assert view["zones"][0]["id"] == "origin"
    assert "anchor_kf" not in view["zones"][0]
    assert "anchor_kf" in nav._zone_choices["origin"]
    assert "annotated" not in nav.grid_view("tristate")
    assert (nav._frontier_rev, nav._zone_rev) == (11, 21)
    np.testing.assert_array_equal(grid, original)


def test_spatial_labels_degrade_independently(nav):
    nav._semantic = SimpleNamespace(
        list_landmarks=Mock(side_effect=RuntimeError("offline")),
        keyframe_summaries=lambda: {1: "reading corner"},
        keyframe_room_zones=Mock(side_effect=RuntimeError("offline")),
    )
    result = nav.spatial_context()
    assert result["available"]
    assert "reading corner" in result["static_text"]
    assert result["near_landmarks"] == []
    assert result["zones"][0]["room_zone"] is None


@pytest.mark.parametrize("layer", ["surface", "bands"])
def test_stale_height_layer_uses_current_grid_size(nav, layer):
    stale = np.ones((3, 4), dtype=np.float32)
    nav._layer_snap = {"surface": {"mean_h": stale, "n": stale}, "bands": stale[None]}
    view = nav.grid_view(layer)
    assert view["ramp"] == {"available": False, "reason": "snapshot_stale"}
    assert (view["rows"], view["cols"]) == nav.session.ng.grid.shape
    assert nav._layer_view_at > 0
