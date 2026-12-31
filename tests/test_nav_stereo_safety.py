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


def test_forward_void_cutoff_detects_cliff_without_false_positives(nav):
    """近端有稳定平地纹理而中远端突然归零且无墙遮挡 -> 检出虚空悬崖；平地、有墙或无纹理均不误报。"""
    near_floor = np.column_stack([
        np.linspace(0.85, 1.50, 60, dtype=np.float32),
        np.zeros(60, dtype=np.float32),
        np.full(60, -1.60, dtype=np.float32),
    ])
    far_floor = np.column_stack([
        np.linspace(1.70, 2.50, 60, dtype=np.float32),
        np.zeros(60, dtype=np.float32),
        np.full(60, -1.60, dtype=np.float32),
    ])
    wall_ahead = np.column_stack([
        np.full(40, 1.80, dtype=np.float32),
        np.zeros(40, dtype=np.float32),
        np.full(40, -0.60, dtype=np.float32),
    ])
    # 1) 虚空悬崖：只有近端平地，远端既无地也无墙
    assert nav_stereo_safety.forward_void_cutoff(
        near_floor, np.eye(3), cam_h=1.6, scale=1.0, ground_tol_m=0.30,
    ) is True
    # 2) 连续平地：不误报
    assert nav_stereo_safety.forward_void_cutoff(
        np.vstack([near_floor, far_floor]), np.eye(3), cam_h=1.6, scale=1.0, ground_tol_m=0.30,
    ) is False
    # 3) 前方有实体墙挡住远端地面：不误报为悬崖
    assert nav_stereo_safety.forward_void_cutoff(
        np.vstack([near_floor, wall_ahead]), np.eye(3), cam_h=1.6, scale=1.0, ground_tol_m=0.30,
    ) is False
    # 4) 近端无纹理/无点：不误报
    assert nav_stereo_safety.forward_void_cutoff(
        np.empty((0, 3), np.float32), np.eye(3), cam_h=1.6, scale=1.0, ground_tol_m=0.30,
    ) is False
    # 5) 在线连续 3 帧确认才置位 _void_drop_active，且单帧打断即清零
    for i in range(3):
        res = evaluate(nav, near_floor, tick=2.0 + 0.1 * i)
        assert res.void_cutoff is True
        with nav._state_lock:
            nav._publish_stereo_safety_locked(
                res.near, res.count, res.clearance, res.floor, 2.0 + 0.1 * i, void_cutoff=res.void_cutoff,
            )
    assert nav._void_drop_active is True
    res_flat = evaluate(nav, np.vstack([near_floor, far_floor]), tick=2.4)
    assert res_flat.void_cutoff is False
    with nav._state_lock:
        nav._publish_stereo_safety_locked(
            res_flat.near, res_flat.count, res_flat.clearance, res_flat.floor, 2.4, void_cutoff=res_flat.void_cutoff,
        )
    assert nav._void_drop_active is False
