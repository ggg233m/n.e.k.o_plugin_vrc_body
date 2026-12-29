"""双目走廊、贴镜遮挡和镜面约束的离线组合测试。"""
from unittest.mock import Mock, patch

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import nav_online, nav_stereo_safety


@pytest.fixture
def nav():
    navigator = nav_online.OnlineNavigator(
        motion_history=lambda: [], send_move=Mock(), send_turn=Mock(), stop_motion=Mock(),
        drive_block_reason=lambda: None,
        cfg=nav_online.OnlineNavConfig(world_scale=1.0, stereo_prewarm=False, loop_closure=False),
    )
    navigator._cam_h = 1.6
    navigator._sensor_info = {"fx": 180.0, "cx": 160.0, "cy": 120.0, "baseline_m": 0.126}
    return navigator


def evaluate(nav, pts, tick=1.0):
    img = np.zeros((240, 320), np.uint8)
    frame = nav_online._StereoFrame((img, img), img, 180, 160, 120, 0.126)
    return nav._evaluate_stereo_safety(frame, pts, np.eye(4), np.eye(3), nav.cfg, tick=tick, self_culled=0)


def test_front_hair_filter_keeps_mirror_stop_and_side_limits(nav):
    nav._mirror_planes_snap = ({"a_xy": (0.55, -1.0), "b_xy": (0.55, 1.0)},)
    hair = np.tile(np.array([0.18, 0.16, -0.03], np.float32), (240, 1))
    result = evaluate(nav, hair)
    assert nav._self_occlusion_filtered_frames == 1
    assert result.near and result.count >= nav.cfg.stop_min_pts
    assert result.clearance == pytest.approx((0.55, 0.55, 0.55))
    assert nav._near_obstacle_diag[-1]["raw_near"] is True


def test_filtered_mirror_stop_needs_three_clear_frames_to_release(nav):
    nav._mirror_planes_snap = ({"a_xy": (0.55, -1.0), "b_xy": (0.55, 1.0)},)
    hair = np.tile(np.array([0.18, 0.16, -0.03], np.float32), (240, 1))
    empty = np.empty((0, 3), np.float32)
    for index, expected in enumerate((True, True, True, False)):
        tick = 1.0 + 0.05 * index
        result = evaluate(nav, hair if index == 0 else empty, tick)
        assert result.near is expected
        assert result.clearance[0] == pytest.approx(0.55 if expected else 2.8)
        with nav._state_lock:
            nav._publish_stereo_safety_locked(result.near, result.count, result.clearance, result.floor, tick)
        nav._mirror_planes_snap = ()


@pytest.mark.parametrize("sign", [-1, 1])
def test_side_filter_keeps_mirror_clearance_without_front_stop(nav, sign):
    nav._mirror_planes_snap = ({"a_xy": (0.42, 0.40 * sign), "b_xy": (0.42, 0.92 * sign)},)
    hair = np.tile(np.array([0.18, 0.36 * sign, -0.03], np.float32), (240, 1))
    result = evaluate(nav, hair)
    assert nav._self_occlusion_filtered_frames == 1
    assert not result.near
    expected = (2.8, 0.42, 2.8) if sign > 0 else (2.8, 2.8, 0.42)
    assert result.clearance == pytest.approx(expected)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("width,inside", [(0.31, False), (0.311, True), (1.049, True), (1.05, True), (1.051, False)])
def test_point_and_mirror_side_boundaries_match(sign, width, inside):
    y = width * sign
    wall = np.tile(np.array([0.42, y, -0.65], np.float32), (40, 1))
    points = nav_online.local_clearance(wall, np.eye(3), cam_h=1.6, scale=1.0, ground_tol_m=0.1, top_m=2.0)
    mirror = nav_online.mirror_corridor_clearance(
        (0.0, 0.0), 0.0, [{"a_xy": (0.42, y), "b_xy": (0.8, y)}],
    )
    expected = 0.42 if inside else 2.8
    side = 1 if sign > 0 else 2
    assert points[side] == pytest.approx(expected)
    assert mirror[side] == pytest.approx(expected)


@pytest.mark.parametrize("n", [360, 4100])
def test_near_obstacle_reuses_frame_projection_for_diagnostics(nav, n):
    wall = np.tile(np.array([0.53, 0.0, -0.65], np.float32), (n, 1))
    project = Mock(wraps=nav_online._corridor_coords)
    with (patch.object(nav_online, "_corridor_coords", project),
          patch.object(nav_stereo_safety, "corridor_coords", project)):
        result = evaluate(nav, wall)
    assert result.near and result.count == n
    assert nav._near_obstacle_diag[-1]["z_p05_p50_p95"] == [0.53] * 3
    assert project.call_count == 1
