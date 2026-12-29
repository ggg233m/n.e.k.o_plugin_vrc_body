"""语义查询期间切换目标的离线回归，使用回调固定并发操作的先后顺序。"""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator


def viewpoint(eid):
    x = 1.0 if eid == "old" else 3.0
    return {"entity_id": eid, "label": eid, "view_xy_world": [x, 2.0], "best_kf_id": 1}


@pytest.fixture
def nav(monkeypatch):
    navigator = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda *_: None, send_turn=lambda *_: None,
        stop_motion=Mock(), drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False),
    )
    monkeypatch.setattr(navigator, "_has_alive_threads", lambda: True)
    navigator.mapper.add_keyframe(1, np.zeros((1, 3), np.float32), np.eye(4))
    navigator._semantic = SimpleNamespace(
        query_landmark=Mock(return_value=[]), viewing_pose_world=Mock(side_effect=viewpoint),
    )
    return navigator


def test_late_find_hit_cannot_replace_new_search(nav):
    assert nav.find_and_goto(query="old")["phase"] == "searching"
    sm = nav._semantic

    def switch(query, **kwargs):
        sm.query_landmark = Mock(return_value=[])
        assert nav.find_and_goto(query="new")["phase"] == "searching"
        return [viewpoint("old")]

    sm.query_landmark.side_effect = switch
    nav._check_find_goal_match(sm, gen=nav._gen)
    assert nav.session.mode == "explore"
    assert nav._find_goal["query"] == "new"
    assert nav._find_goal["state"] == "searching"
    assert not nav.wait_events(kinds=["target_found"])["events"]


def test_cancel_during_viewpoint_lookup_keeps_navigation_idle(nav):
    nav.find_and_goto(query="old")
    sm = nav._semantic
    sm.query_landmark.return_value = [viewpoint("old")]

    def cancel_before_return(eid):
        nav.cancel()
        return viewpoint(eid)

    sm.viewing_pose_world.side_effect = cancel_before_return
    nav._check_find_goal_match(sm, gen=nav._gen)
    assert nav.session.mode == "idle" and nav._nav_goal_id == 0
    assert nav._active_landmark is None and nav._find_goal is None
    assert not nav.wait_events(kinds=["target_found"])["events"]


@pytest.mark.parametrize("missing", [False, True])
def test_refresh_cannot_overwrite_replacement_or_consume_its_fallback(nav, missing):
    assert nav.goto_landmark(entity_id="old")["ok"]
    sm = nav._semantic

    def replace_before_return(eid):
        sm.viewing_pose_world = viewpoint
        assert nav.goto_landmark(entity_id="new")["ok"]
        return None if missing else {**viewpoint(eid), "view_xy_world": [4.0, 3.0]}

    sm.viewing_pose_world.side_effect = replace_before_return
    nav._refresh_landmark_goal(sm=sm, gen=nav._gen, force=True)
    assert nav.session.goal_xy() == (3.0, 2.0)
    assert nav._active_landmark["entity_id"] == "new"
    assert not nav._landmark_fallback_tried


def test_landmark_replaces_route_final_orientation(nav):
    assert nav.follow_route([(1, 1), (2, 1)], look_at_yaw_deg=90, clamp=False)["ok"]
    assert nav._route_look_at is not None
    assert nav.goto_landmark(entity_id="new")["ok"]
    assert nav._route_look_at is None


def test_failed_viewpoint_can_be_retried_on_next_semantic_update(nav):
    nav.find_and_goto(query="old")
    sm = nav._semantic
    sm.query_landmark.return_value = [viewpoint("old")]
    sm.viewing_pose_world.side_effect = [None, viewpoint("old")]
    nav._check_find_goal_match(sm, gen=nav._gen)
    assert nav._find_goal["state"] == "searching"
    nav._check_find_goal_match(sm, gen=nav._gen)
    assert nav._find_goal["state"] == "found_approaching"
    assert len(nav.wait_events(kinds=["target_found"])["events"]) == 1


@pytest.mark.parametrize("hit", [False, True])
def test_find_query_yields_to_newer_manual_goal(nav, hit):
    def change_goal(query, **kwargs):
        assert nav.goto(7.0, 8.0)["ok"]
        return [viewpoint("old")] if hit else []

    nav._semantic.query_landmark.side_effect = change_goal
    result = nav.find_and_goto(query="old")
    assert result == {"ok": False, "reason": "goal_changed"}
    assert nav.session.goal_xy() == (7.0, 8.0)
    assert nav._find_goal is None and nav._active_landmark is None
    assert not nav.wait_events(kinds=["find_started", "target_found"])["events"]


def test_semantic_session_change_during_refresh_suppresses_old_events(nav):
    sm = nav._semantic
    sm._session_id = "first"
    assert nav.goto_landmark(entity_id="old")["ok"]

    def switch_session(eid):
        sm._session_id = "second"
        return {**viewpoint(eid), "view_xy_world": [4.0, 3.0]}

    sm.viewing_pose_world.side_effect = switch_session
    nav._on_semantic_committed({"accepted": True, "added": 1}, sm=sm, gen=nav._gen, sid="first")
    assert nav.session.goal_xy() == (1.0, 2.0)
    assert not nav.wait_events(kinds=["landmarks_updated"])["events"]


def test_landmark_distances_do_not_modify_shared_entities(nav):
    entity = {**viewpoint("old"), "center_map_world": [3.0, 4.0, 1.0]}
    nav._semantic.query_landmark.return_value = [entity]
    nav._semantic.revision = 1
    nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0)}
    result = nav.semantic_landmarks(query="old")
    assert result["entities"][0]["dist_m"] == 5.0
    assert "dist_m" not in entity
