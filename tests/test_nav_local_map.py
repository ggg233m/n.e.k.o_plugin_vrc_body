"""验证局部滚动深度子图（LocalEgoMap）与零漂移局部路径细化器（LocalEgoPlanner）。"""
from __future__ import annotations

import math
from unittest.mock import Mock

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.nav_follow import FollowConfig, PathFollower
from neko_anyadance_body.backend.nav_grid import FREE, GridMeta, NavGrid
from neko_anyadance_body.backend.nav_local_map import LocalEgoConfig, LocalEgoMap, LocalEgoPlanner
from neko_anyadance_body.backend import nav_online


def _make_scene_points(
    *,
    cam_h: float = 1.45,
    floor_x: tuple[float, float] = (1.35, 3.80),
    floor_y: tuple[float, float] = (-2.20, 2.20),
    obst_box: tuple[float, float, float, float] | None = None,
    cliff_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """生成相机基坐标系下的点云（+x 前，+y 左，+z 上；地面在 z = -cam_h，含 0..1.35 m 脚底视野盲区）。"""
    xs = np.linspace(floor_x[0], floor_x[1], 32, dtype=np.float32)
    ys = np.linspace(floor_y[0], floor_y[1], 32, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    gx_f, gy_f = gx.ravel(), gy.ravel()
    if cliff_box is not None:
        cx0, cx1, cy0, cy1 = cliff_box
        keep_f = ~((gx_f >= cx0) & (gx_f <= cx1) & (gy_f >= cy0) & (gy_f <= cy1))
        gx_f, gy_f = gx_f[keep_f], gy_f[keep_f]
    gz_f = np.full_like(gx_f, -cam_h)
    parts = [np.column_stack((gx_f, gy_f, gz_f))]

    if obst_box is not None:
        ox0, ox1, oy0, oy1 = obst_box
        ox = np.linspace(ox0, ox1, 10, dtype=np.float32)
        oy = np.linspace(oy0, oy1, 14, dtype=np.float32)
        oz = np.linspace(-cam_h + 0.45, -cam_h + 1.35, 4, dtype=np.float32)
        ogx, ogy, ogz = np.meshgrid(ox, oy, oz)
        parts.append(np.column_stack((ogx.ravel(), ogy.ravel(), ogz.ravel())))

    if cliff_box is not None:
        cx0, cx1, cy0, cy1 = cliff_box
        cx = np.linspace(cx0, cx1, 12, dtype=np.float32)
        cy = np.linspace(cy0, cy1, 14, dtype=np.float32)
        cgx, cgy = np.meshgrid(cx, cy)
        cgz = np.full(cgx.size, -cam_h - 1.20, dtype=np.float32)
        parts.append(np.column_stack((cgx.ravel(), cgy.ravel(), cgz)))

    return np.vstack(parts).astype(np.float32)


def test_local_ego_detour_around_drifted_global_wall_and_cache_stability() -> None:
    """全局路径因漂移或动态障碍被实时深度切入时：
    1) 即使 0..1.35 m 存在相机脚底视野盲区，局部子图仍能毫秒级连出零漂移绕行弧线；
    2) 保留全局终点剩余距离与 reaches_goal=False（不在中间引导点误刹车）；
    3) 连续帧复用缓存局部路径（path_id 不抖动）。
    """
    lmap = LocalEgoMap(LocalEgoConfig(max_pts_per_frame=2400))
    planner = LocalEgoPlanner(lmap)
    T = np.eye(4, dtype=float)
    R = np.eye(3, dtype=np.float32)
    pts = _make_scene_points(obst_box=(1.55, 2.05, -0.35, 0.35))
    for i in range(3):
        assert lmap.ingest(tick=10.0 + 0.1 * i, points_base=pts, T_odom=T, r_ob=R, cam_h=1.45, scale=1.0)

    # 全局规划器认为 (0,0) -> (6,0) 是直线畅通（模拟全局漂移或未建图新障）
    g_follower = PathFollower([(0.0, 0.0), (6.0, 0.0)])
    g_snap = g_follower.ardy_chase_snapshot((0.0, 0.0), 0.0, horizon_m=3.6)

    res1 = planner.refine(
        tick=10.25,
        odom_xy=(0.0, 0.0),
        odom_theta=0.0,
        goal_id=42,
        global_chase_snap=g_snap,
        radius_m=0.25,
        follow_cfg=FollowConfig(),
        open_curve_rad=math.radians(75.0),
    )
    assert res1.active is True and res1.reason == "local_replanned"
    assert res1.chase_snap is not None
    assert res1.chase_snap["reaches_goal"] is False
    assert res1.remaining_m is not None and res1.remaining_m > 4.5
    assert res1.forward > 0.0
    # 绕行路径在障碍段 x ∈ [1.2, 2.4] 处应明显横向绕开 >= 0.45 m
    pts_loc = res1.chase_snap["points_local"]
    mid_lat = [abs(r) for f, r in pts_loc if 1.2 <= f <= 2.4]
    assert mid_lat and max(mid_lat) >= 0.45, pts_loc

    # 下一拍（前进 0.10 m）：复用同一局部路径不抖动（path_id 保持不变），且稳态构建耗时 < 30 ms
    T2 = np.eye(4, dtype=float)
    T2[0, 3] = 0.10
    lmap.ingest(tick=10.35, points_base=pts, T_odom=T2, r_ob=R, cam_h=1.45, scale=1.0)
    res2 = planner.refine(
        tick=10.35,
        odom_xy=(0.10, 0.0),
        odom_theta=0.0,
        goal_id=42,
        global_chase_snap=g_follower.ardy_chase_snapshot((0.10, 0.0), 0.0, horizon_m=3.6),
        radius_m=0.25,
        follow_cfg=FollowConfig(),
        open_curve_rad=math.radians(75.0),
    )
    assert res2.active is True and res2.reason == "local_cached"
    assert res2.chase_snap is not None
    assert res2.chase_snap["path_id"] == res1.chase_snap["path_id"]
    assert res2.build_ms < 30.0


def test_local_ego_passthrough_when_clear_decay_and_yaw_rev_flush() -> None:
    """1) 全局路径在实时深度上净空充裕时零干预透传；
    2) 超过 4.5 s 窗口后离开的动态障碍自动衰减清空；
    3) yaw_rev 切换时自动清空旧坐标系帧，杜绝旋转重影。
    """
    lmap = LocalEgoMap(LocalEgoConfig(window_s=4.5, max_pts_per_frame=2400))
    planner = LocalEgoPlanner(lmap)
    T = np.eye(4, dtype=float)
    R = np.eye(3, dtype=np.float32)

    # 侧墙在 y = +1.3..+1.7 m，中路完全畅通
    pts_clear = _make_scene_points(obst_box=(1.4, 3.2, 1.30, 1.70))
    for i in range(3):
        lmap.ingest(tick=20.0 + 0.1 * i, points_base=pts_clear, T_odom=T, r_ob=R, cam_h=1.45, scale=1.0, yaw_rev=1)
    g_follower = PathFollower([(0.0, 0.0), (5.0, 0.0)])
    res_clear = planner.refine(
        tick=20.25, odom_xy=(0.0, 0.0), odom_theta=0.0, goal_id=1,
        global_chase_snap=g_follower.ardy_chase_snapshot((0.0, 0.0), 0.0, horizon_m=3.6),
        radius_m=0.25, yaw_rev=1,
    )
    assert res_clear.active is False and res_clear.reason == "global_clear"

    # 写入一个动态障碍，然后超过 4.5 s 后写入空旷帧 -> 旧障碍自动蒸发
    pts_dyn = _make_scene_points(obst_box=(1.6, 2.0, -0.35, 0.35))
    for i in range(3):
        lmap.ingest(tick=25.0 + 0.1 * i, points_base=pts_dyn, T_odom=T, r_ob=R, cam_h=1.45, scale=1.0, yaw_rev=1)
    res_dyn = planner.refine(
        tick=25.25, odom_xy=(0.0, 0.0), odom_theta=0.0, goal_id=1,
        global_chase_snap=g_follower.ardy_chase_snapshot((0.0, 0.0), 0.0, horizon_m=3.6),
        radius_m=0.25, yaw_rev=1,
    )
    assert res_dyn.active is True

    for i in range(3):
        lmap.ingest(tick=31.0 + 0.1 * i, points_base=pts_clear, T_odom=T, r_ob=R, cam_h=1.45, scale=1.0, yaw_rev=1)
    # 连续 2 拍净空确认防闪烁释放（第 1 拍保活防 1 拍毛刺抖动，第 2 拍平稳交还全局）
    res_after_1 = planner.refine(
        tick=31.25, odom_xy=(0.0, 0.0), odom_theta=0.0, goal_id=1,
        global_chase_snap=g_follower.ardy_chase_snapshot((0.0, 0.0), 0.0, horizon_m=3.6),
        radius_m=0.25, yaw_rev=1,
    )
    res_after_2 = planner.refine(
        tick=31.35, odom_xy=(0.0, 0.0), odom_theta=0.0, goal_id=1,
        global_chase_snap=g_follower.ardy_chase_snapshot((0.0, 0.0), 0.0, horizon_m=3.6),
        radius_m=0.25, yaw_rev=1,
    )
    assert res_after_1.active is True
    assert res_after_2.active is False and res_after_2.reason in ("global_clear", "released_to_global")

    # yaw_rev 跳变立即清空旧朝向点云，防止旋转重影
    assert lmap.build_grid(now=31.30, robot_xy=(0.0, 0.0), yaw_rev=2) is None
    assert lmap.frame_count() == 0


def test_local_ego_avoids_live_cliff_drop() -> None:
    """实时深度在全局路径正前方看到 -1.2 m 深落差悬崖时，局部子图主动绕开并保持悬崖退让。"""
    lmap = LocalEgoMap(LocalEgoConfig(max_pts_per_frame=2400))
    planner = LocalEgoPlanner(lmap)
    T = np.eye(4, dtype=float)
    R = np.eye(3, dtype=np.float32)
    pts_cliff = _make_scene_points(cliff_box=(1.60, 2.30, -0.50, 0.35))
    for i in range(3):
        lmap.ingest(tick=40.0 + 0.1 * i, points_base=pts_cliff, T_odom=T, r_ob=R, cam_h=1.45, scale=1.0)
    g_follower = PathFollower([(0.0, 0.0), (5.0, 0.0)])
    res = planner.refine(
        tick=40.25,
        odom_xy=(0.0, 0.0),
        odom_theta=0.0,
        goal_id=9,
        global_chase_snap=g_follower.ardy_chase_snapshot((0.0, 0.0), 0.0, horizon_m=3.6),
        radius_m=0.25,
        open_curve_rad=math.radians(75.0),
    )
    assert res.active is True and res.chase_snap is not None
    # 悬崖在 y ∈ [-0.50, 0.35]（偏右到中路），绕行弧线应向左侧（right < -0.55 m）明显退让
    pts_loc = res.chase_snap["points_local"]
    min_right = min(r for f, r in pts_loc if 1.2 <= f <= 2.6)
    assert min_right <= -0.55, pts_loc


def test_online_navigator_integrates_local_ego_detour_end_to_end() -> None:
    """OnlineNavigator 端到端集成：
    全局地图全为 FREE 且全局定位带 +0.8 m 回环偏移时，实时局部深度发现正前方 1.7 m 处新障碍：
    _control_tick 自动切入 local_ego_detour，同步把零漂移弧线喂给 NavLocomotionSnapshot 与 ardy_path_target()。
    """
    nav = nav_online.OnlineNavigator(
        motion_history=lambda: [], send_move=Mock(), send_turn=Mock(), stop_motion=Mock(),
        drive_block_reason=lambda: None,
        cfg=nav_online.OnlineNavConfig(world_scale=1.0, stereo_prewarm=False, loop_closure=False),
    )
    nav._has_alive_threads = lambda: True  # type: ignore[method-assign]
    g_free = np.full((100, 100), FREE, dtype=np.uint8)
    ng = NavGrid(g_free, GridMeta(resolution_m=0.10, origin_xy_m=(-2.0, -5.0), world_scale=1.0))
    ng.build(radius_m=0.25)
    nav.session.ng = ng
    nav.session.mode = "goto"
    nav._nav_goal_id = 77
    nav._nav_goal_kind = "goto"
    # 全局坐标系里带 +0.8 m 偏移：est["xy"] = (0.8, 0.0)，但纯 odom T_dr = (0.0, 0.0)
    nav._pose = np.eye(4, dtype=float)
    nav._pose_at = 60.2
    nav._offset = np.array([0.8, 0.0], dtype=float)
    nav._clock = lambda: 60.25  # type: ignore[method-assign]
    nav.session.follower = PathFollower([(0.8, 0.0), (6.8, 0.0)])
    nav._stereo_at = 60.2
    nav._near = False
    nav._clearance = (1.70, 2.60, 2.60)
    nav._floor_safe = (True, 150, 0, False)

    R = np.eye(3, dtype=np.float32)
    pts = _make_scene_points(obst_box=(1.55, 2.05, -0.35, 0.35))
    for i in range(3):
        nav._local_map.ingest(
            tick=60.0 + 0.1 * i, points_base=pts, T_odom=nav._pose, r_ob=R, cam_h=1.45, scale=1.0,
        )

    nav._control_tick(60.25)
    assert nav._last_step.get("local_ego_detour") is True
    assert nav.status()["local_ego_map"]["active"] is True

    snap = nav._locomotion_snapshot
    assert snap is not None and snap.path_waypoints_usable is True
    assert any(abs(r) >= 0.45 for f, r in snap.points_local if 1.2 <= f <= 2.4), snap.points_local
    assert snap.remaining_path_m is not None and snap.remaining_path_m > 4.5

    ardy_pt = nav.ardy_path_target(cruise_speed_mps=1.2)
    assert ardy_pt is not None and ardy_pt.get("local_ego_active") is True
    assert any(abs(r) >= 0.45 for f, r in ardy_pt["points_local"] if 1.2 <= f <= 2.4)
