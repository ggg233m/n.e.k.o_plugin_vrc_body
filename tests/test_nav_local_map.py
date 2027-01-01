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


def test_local_ego_rejects_self_hair_single_frame_noise_and_floor_bobbing(monkeypatch) -> None:
    """静态地图抗伪障碍回归：
    1) 自身发丝/躯干残点（0.22–0.46 m）被 min_range_m=0.48 m 与自遮挡清理双重挡在 LocalEgoMap 外；
    2) 单帧视差飞点与走路 HMD 上下起伏（地板漂高 +0.14 m）绝不在空地画出假 OCC；
    3) 缓存局部绕行超过 replan_min_interval_s 后仍走快路径，不重复触发重型 finalize_grid()；
    4) 极贴镜薄缕居中眉发（z=0.18 m, h_span=0.06 m）识别为 self_hair_cluster，通高真墙仍 0 ms 急停；
    5) 已建图静态 goto 走廊且 LocalEgoMap 新鲜、正前方开阔时豁免全局大图短时 clamp_map_lag。
    """
    from neko_anyadance_body.backend.nav_map_snapshot import MapObservation
    from neko_anyadance_body.backend.nav_occlusion import OcclusionFrame, TurnOcclusionWindow
    from neko_anyadance_body.backend.nav_stereo_safety import corridor_coords

    lmap = LocalEgoMap(LocalEgoConfig(max_pts_per_frame=2400))
    planner = LocalEgoPlanner(lmap)
    T = np.eye(4, dtype=float)
    R = np.eye(3, dtype=np.float32)

    # 1) 静态地板 + 走路 HMD 起伏（z=-cam_h+0.14）+ 0.30 m 自身发丝 + 单帧 1.8 m 飞点 -> 必须零 OCC！
    base_floor = _make_scene_points(cam_h=1.45)
    bobbed_floor = base_floor.copy()
    bobbed_floor[:, 2] += 0.14
    hair_pts = np.column_stack((
        np.full(120, 0.32, dtype=np.float32),
        np.linspace(-0.18, 0.18, 120, dtype=np.float32),
        np.full(120, 0.05, dtype=np.float32),
    ))
    one_frame_speck = np.column_stack((
        np.full(24, 1.80, dtype=np.float32),
        np.linspace(-0.08, 0.08, 24, dtype=np.float32),
        np.full(24, -0.80, dtype=np.float32),
    ))
    for i in range(4):
        pts_i = np.vstack([bobbed_floor, hair_pts, one_frame_speck]) if i == 0 else np.vstack([bobbed_floor, hair_pts])
        assert lmap.ingest(tick=100.0 + 0.1 * i, points_base=pts_i, T_odom=T, r_ob=R, cam_h=1.45, scale=1.0)
    g_follower = PathFollower([(0.0, 0.0), (5.0, 0.0)])
    res_clean = planner.refine(
        tick=100.35, odom_xy=(0.0, 0.0), odom_theta=0.0, goal_id=11,
        global_chase_snap=g_follower.ardy_chase_snapshot((0.0, 0.0), 0.0, horizon_m=3.6),
        radius_m=0.25,
    )
    assert res_clean.active is False and res_clean.reason == "global_clear"

    # 2) 真实持续静态障碍触发绕行后，超过 replan_min_interval_s（+0.8 s）仍复用缓存且绝不再跑 finalize_grid()
    pts_wall = _make_scene_points(cam_h=1.45, obst_box=(1.60, 2.05, -0.35, 0.35))
    for i in range(3):
        lmap.ingest(tick=110.0 + 0.1 * i, points_base=pts_wall, T_odom=T, r_ob=R, cam_h=1.45, scale=1.0)
    res_detour = planner.refine(
        tick=110.25, odom_xy=(0.0, 0.0), odom_theta=0.0, goal_id=12,
        global_chase_snap=g_follower.ardy_chase_snapshot((0.0, 0.0), 0.0, horizon_m=3.6),
        radius_m=0.25, open_curve_rad=math.radians(75.0),
    )
    assert res_detour.active is True and res_detour.reason == "local_replanned"

    finalize_calls = [0]
    orig_fin = lmap.finalize_grid
    def _spy_fin(*a, **kw):
        finalize_calls[0] += 1
        return orig_fin(*a, **kw)
    monkeypatch.setattr(lmap, "finalize_grid", _spy_fin)
    T_adv = np.eye(4, dtype=float)
    T_adv[0, 3] = 0.20
    lmap.ingest(tick=111.05, points_base=pts_wall, T_odom=T_adv, r_ob=R, cam_h=1.45, scale=1.0)
    res_cached = planner.refine(
        tick=111.10, odom_xy=(0.20, 0.0), odom_theta=0.0, goal_id=12,
        global_chase_snap=g_follower.ardy_chase_snapshot((0.20, 0.0), 0.0, horizon_m=3.6),
        radius_m=0.25, open_curve_rad=math.radians(75.0),
    )
    assert res_cached.active is True and res_cached.reason == "local_cached"
    assert finalize_calls[0] == 0

    # 3) 实机 t_s=1510.469 极贴镜居中薄缕眉发（z=0.18 m, h=1.70..1.75 m, across=-0.106 m）识别为 self_hair_cluster；
    #    同距离通高真墙（h=1.20..1.85 m）绝不被过滤
    cfg_occ = nav_online.OnlineNavConfig(world_scale=0.755, stereo_prewarm=False, loop_closure=False)
    occ_f = OcclusionFrame(
        cfg=cfg_occ, cam_h=1.666, stop_hw=0.26, tick=1510.5, pitch_deg=7.2,
        yaw_rate_dps=9.9, self_culled=0, img_h=606, img_size=606 * 1080, info={},
    )
    whip = TurnOcclusionWindow()
    brow_pts = np.column_stack((
        np.linspace(0.215, 0.255, 220, dtype=np.float32),
        np.linspace(-0.16, -0.06, 220, dtype=np.float32),
        np.linspace(0.034, 0.088, 220, dtype=np.float32),
    ))
    c_brow = corridor_coords(brow_pts, np.eye(3, dtype=np.float32), 1.666, 0.755)
    h_brow = occ_f.front_hits(c_brow)
    assert occ_f.front_reason(brow_pts, c_brow, h_brow, raw_pts=int(h_brow.sum()), dc_raw=0.17, whip=whip, was_clear=True) == "self_hair_cluster"

    wall_pts = np.column_stack((
        np.full(220, 0.24, dtype=np.float32),
        np.linspace(-0.20, 0.20, 220, dtype=np.float32),
        np.linspace(-0.45, 0.20, 220, dtype=np.float32),
    ))
    c_wall = corridor_coords(wall_pts, np.eye(3, dtype=np.float32), 1.666, 0.755)
    h_wall = occ_f.front_hits(c_wall)
    assert occ_f.front_reason(wall_pts, c_wall, h_wall, raw_pts=int(h_wall.sum()), dc_raw=0.18, whip=whip, was_clear=True) is None

    # 4) 已建图静态 goto 走廊 + LocalEgoMap 新鲜 + 前方开阔（dc>=1.40 m）时，豁免 1.5 s 全局图刷新限速；
    #    但若全局图真正停摆 >4.5 s 则仍严格启用 map_cap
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
    nav._nav_goal_id = 88
    nav._nav_goal_kind = "goto"
    nav._pose = np.eye(4, dtype=float)
    nav._pose_at = 200.2
    nav._clock = lambda: 200.25  # type: ignore[method-assign]
    nav.session.follower = PathFollower([(0.0, 0.0), (5.0, 0.0)])
    nav._stereo_at = 200.2
    nav._near = False
    nav._clearance = (2.60, 2.60, 2.60)
    nav._floor_safe = (True, 150, 0, False)
    nav.dr.dist_m = 2.0
    nav._map_observation = MapObservation(10, 198.7, 0.4, 0.0)  # age=1.55 s, moved=1.6 m
    for i in range(3):
        nav._local_map.ingest(tick=200.0 + 0.1 * i, points_base=base_floor, T_odom=nav._pose, r_ob=R, cam_h=1.45, scale=1.0)
    nav._control_tick(200.25)
    assert nav.locomotion_snapshot() is not None
    assert nav.locomotion_snapshot().map_speed_cap_mps is None

    nav._map_observation = MapObservation(10, 195.0, 0.4, 0.0)  # age=5.25 s > 4.5 s -> 必须限速
    nav._control_tick(200.30)
    assert nav.locomotion_snapshot().map_speed_cap_mps is not None

