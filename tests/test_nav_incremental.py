"""建图导出、总览缓存和记忆写入的离线回归。"""
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import nav_loop, nav_mapping, nav_memory, nav_spatial
from neko_anyadance_body.backend.nav_grid import FREE, UNK, GridMeta, NavGrid
from neko_anyadance_body.backend.nav_online import OnlineNavigator


def pose(k):
    t = np.eye(4)
    t[:3, 3] = (k / 10, -k / 20, k / 50)
    return t


def test_incremental_annotations_handle_refresh_outliers_scale_and_loop():
    mapper = nav_mapping.KeyframeGridMapper(nav_mapping.MapperConfig(world_scale=2.))
    empty = np.empty((0, 3))
    for k in range(128):
        mapper.add_keyframe(k, empty, pose(k))
    mapper._pose[3][0, 3] = np.nan
    mapper._outlier_keys.add(2)
    first = mapper.keyframe_poses_world()
    assert list(first) == [k for k in range(128) if k not in (2, 3)]
    first.pop(0)
    mapper._outlier_keys.clear()
    with patch.object(mapper, "_pose_usable", wraps=mapper._pose_usable) as valid:
        assert 0 in mapper.keyframe_poses_world()
        assert 2 in mapper.keyframe_poses_world()
        valid.assert_not_called()
        mapper.add_keyframe(128, empty, pose(128))
        mapper.keyframe_poses_world()
        valid.assert_called_once_with(128)
    mapper.drop_points(4)
    mapper.add_keyframe(4, empty, pose(44))
    mapper.drop_points(5)
    mapper.update_poses({3: pose(3), 5: pose(5.01)})
    second = mapper.keyframe_poses_world()
    assert list(second) == list(range(129))
    assert second[4][:2] == pytest.approx((8.8, -4.4))
    assert second[5][:2] == pytest.approx((1.002, -.501))
    assert first[4][:2] == pytest.approx((.8, -.4))
    mapper.cfg.world_scale = 1.
    assert mapper.keyframe_poses_world()[4][:2] == pytest.approx((4.4, -2.2))
    mapper.update_poses({k: pose(k + 10) for k in range(128)})
    updated = mapper.keyframe_poses_world()
    assert updated[5][:2] == pytest.approx((1.5, -.75))
    assert updated[128][:2] == pytest.approx((12.8, -6.4))


@pytest.mark.parametrize("use_z", [False, True])
def test_memory_appends_only_new_rows_and_rebuilds_after_optimization(use_z):
    loops = nav_loop.LoopCloser(nav_loop.LoopConfig(enable_z=use_z))
    nav = SimpleNamespace(loops=loops, _mem_rows={}, _mem_cache=None)

    def add(k):
        loops.add_keyframe(k, pose(k), float(k), None)
        nav._mem_rows[k] = (pose(k), float(k), .1 * k)

    for k in (1, 4, 7):
        add(k)
    original = OnlineNavigator._mem_table(nav)
    with patch.object(loops, "pose_batch", wraps=loops.pose_batch) as batch:
        add(9)
        saved = OnlineNavigator._mem_table(nav)
        batch.assert_called_once_with([9])
        saved["T_map"][0, 0, 0] = -1
        assert OnlineNavigator._mem_table(nav)["T_map"][0, 0, 0] == 1
        x = np.array([loops._x[k] for k in loops._order])
        x[1:, 0] += .15
        with patch.object(nav_loop, "_solve_laplacian", return_value=x):
            assert loops.optimize() > 0
        corrected = OnlineNavigator._mem_table(nav)
        batch.assert_called_with([1, 4, 7, 9])
    np.testing.assert_array_equal(corrected["T_map"], [loops.pose(k) for k in loops._order])
    np.testing.assert_array_equal(corrected["T_dr"], [pose(k) for k in loops._order])
    assert len(original["ids"]) == 3 and original["T_map"][1, 0, 3] != corrected["T_map"][1, 0, 3]
    nav.loops = None
    np.testing.assert_array_equal(OnlineNavigator._mem_table(nav)["T_map"], corrected["T_dr"])


def test_memory_missing_loop_pose_is_not_cached():
    loops = nav_loop.LoopCloser()
    nav = SimpleNamespace(loops=loops, _mem_rows={3: (pose(3), .3, .1)}, _mem_cache=None)
    np.testing.assert_array_equal(OnlineNavigator._mem_table(nav)["T_map"][0], pose(3))
    loops.add_keyframe(3, pose(7), .3, None)
    np.testing.assert_array_equal(OnlineNavigator._mem_table(nav)["T_map"][0], loops.pose(3))


def test_thumb_counts_do_not_scan_on_every_write(tmp_path):
    img = np.zeros((8, 8), np.uint8)
    w = nav_memory.SessionWriter(tmp_path, {"session_id": "test"}, nav_memory.MemoryConfig())
    try:
        with patch.object(Path, "glob", side_effect=AssertionError("写入时不应扫描目录")):
            w._write_kf(1, None, img, False)
            w._write_kf(1, None, img, False)
            assert w.thumb_ids() == {1} and w.status()["thumbs"] == 1
            w._feat_ids.add(1)
            with patch.object(nav_memory, "encode_features", return_value=b"feat"):
                w._write_kf(2, SimpleNamespace(des3d=[1]), img, True)
            assert w.thumb_ids() == {2} and w.status()["thumbs"] == 1
    finally:
        w.close(None)


def test_overview_reuses_geometry_but_refreshes_selection_and_grid():
    grid = np.full((90, 90), UNK, np.uint8)
    grid[10:80, 10:80] = FREE
    ng = NavGrid(grid, GridMeta(.1, (0., 0.), 1.))
    ng.build(.25)
    here = (3., 3.)
    with patch.object(nav_mapping, "_geodesic", wraps=nav_mapping._geodesic) as geo:
        picked, _, _ = nav_mapping.major_frontiers(ng, here)
        first = picked[0][0].goal_xy_m
        picked[0][0].goal_xy_m = (999., 999.)
        assert nav_mapping.major_frontiers(ng, here)[0][0][0].goal_xy_m == first
        assert nav_mapping.major_frontiers(ng, here, theta=math.pi, blacklist=[first])[2] > 0
        assert geo.call_count == 1
        nav_mapping.major_frontiers(ng, (4., 4.))
        assert geo.call_count == 2
        zones = nav_mapping.open_zones(ng, here)
        assert zones
        with patch.object(nav_mapping.cv2, "dilate", side_effect=AssertionError("应复用区域几何")):
            assert nav_mapping.open_zones(ng, here) == zones
        assert zones[0] not in nav_mapping.open_zones(ng, here, exclude_xy=[zones[0][0]])
        ng.build(.35)
        assert ng._overview_zones is None
        nav_mapping.major_frontiers(ng, (4., 4.))
        assert geo.call_count == 3


def test_large_pose_lookup_matches_scalar_rules():
    rng = np.random.default_rng(349)
    poses = {k: tuple(x) for k, x in enumerate(rng.uniform(-10, 10, (1500, 3)).tolist())}
    poses[1] = poses[0] = (0., 0., 0.)
    for thumbs, auth in [(frozenset(), True), (frozenset(), False), (frozenset(range(0, 1500, 3)), True)]:
        index = nav_spatial._KeyframeLookup(poses, thumbs, auth)
        for x, y in [(0., 0.), (.6, 0.), (8., 0.), *rng.uniform(-20, 20, (30, 2)).tolist()]:
            selected = nav_spatial._pick_frontier_thumb_kf(x, y, poses, thumbs, authoritative=auth)
            assert index.select(x, y, poses) == (selected, nav_spatial._make_kf_anchor(x, y, poses))
            origin = {0: poses[0]}
            assert index.select(x, y, origin) == (selected, nav_spatial._make_kf_anchor(x, y, origin))
