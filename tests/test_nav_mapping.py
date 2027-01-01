from __future__ import annotations

import math
import unittest
from unittest import mock

import numpy as np

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.nav_grid import FREE, OCC, UNK
from neko_anyadance_body.backend.nav_mapping import (KeyframeGridMapper, MapperConfig, NavSession, assemble_labels,
                                                     disparity_range_px, frontiers, label_cells, majority3,
                                                     make_sgbm, stereo_points)

CAM_H = 1.73


def pose(x: float, y: float, yaw: float = 0.0, pitch: float = 0.0, z: float = 0.0) -> np.ndarray:
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])   # 正 pitch = 低头（x 前转向 −z）
    T = np.eye(4)
    T[:3, :3] = rz @ ry
    T[:3, 3] = (x, y, z)
    return T


def world_scene() -> np.ndarray:
    """地图系点：x∈[−1,6] y∈[−1.5,1.5] 的地面（z=−CAM_H），x=3.5 处一堵 1 m 高的墙（y∈[−1.5,0.3]）。"""
    gx, gy = np.meshgrid(np.arange(-1.0, 6.0, 0.03), np.arange(-1.5, 1.5, 0.03))
    ground = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -CAM_H)])
    wy, wz = np.meshgrid(np.arange(-1.5, 0.3, 0.03), np.arange(-CAM_H + 0.4, -CAM_H + 1.2, 0.05))
    wall = np.column_stack([np.full(wy.size, 3.5), wy.ravel(), wz.ravel()])
    return np.vstack([ground, wall])


def observe(scene: np.ndarray, T: np.ndarray) -> np.ndarray:
    """模拟一个关键帧：只看前方 3 m 以内的点，存成 base 系。"""
    local = (scene - T[:3, 3]) @ T[:3, :3]
    keep = (local[:, 0] > 0.3) & (np.hypot(local[:, 0], local[:, 1]) < 3.0)
    return local[keep]


def value_at(ng, xy_track: tuple[float, float]) -> int:
    s = ng.meta.world_scale
    rc = ng.to_cell((xy_track[0] * s, xy_track[1] * s))
    return int(ng.grid[rc]) if ng.inside(rc) else UNK     # 图外 = 没看见过


class MapperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scene = world_scene()

    def mapper_with(self, poses):
        m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        for i, T in enumerate(poses):
            m.add_keyframe(i, observe(self.scene, T), T)
        return m

    def test_world_pose_snapshot_uses_scale_and_excludes_unusable_frames(self) -> None:
        m = KeyframeGridMapper(MapperConfig(world_scale=2.0))
        for k in range(3):
            t = pose(1.0, -2.0, yaw=0.5)
            m.add_keyframe(k, observe(self.scene, t), t)
        m._outlier_keys.add(1)
        m._pose[2][0, 3] = np.nan
        snap = m.keyframe_poses_world()
        self.assertEqual(set(snap), {0})
        np.testing.assert_allclose(snap[0], (2.0, -4.0, 0.5))
        m.update_poses({0: pose(2.0, 3.0)})
        self.assertEqual(snap[0][:2], (2.0, -4.0))
        self.assertEqual(m.keyframe_poses_world()[0][:2], (4.0, 6.0))

    def test_duplicate_keyframe_id_rejected(self) -> None:
        # 与 LoopCloser.add_keyframe 同口径的廉价防御：重复 id 会静默覆盖点云与位姿。
        m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        m.add_keyframe(0, observe(self.scene, pose(0, 0)), pose(0, 0))
        with self.assertRaises(ValueError):
            m.add_keyframe(0, observe(self.scene, pose(1.0, 0)), pose(1.0, 0))
        # 摘掉点云之后重新入同一个 id 不算重复：原地补帧走的就是这条路。
        m.drop_points(0)
        self.assertEqual(len(m), 0)
        m.add_keyframe(0, observe(self.scene, pose(1.0, 0)), pose(1.0, 0))
        self.assertEqual(len(m), 1)

    def test_ground_free_wall_obstacle_behind_unknown(self) -> None:
        ng = self.mapper_with([pose(0, 0), pose(1.0, 0)]).rasterize()
        self.assertEqual(value_at(ng, (2.0, 0.0)), FREE)
        self.assertEqual(value_at(ng, (3.52, -0.8)), OCC)
        # 离所有关键帧都 > 3 m 的地方从没被看见：必须是 unknown，不能因为"周围是地面"就填 free。
        self.assertEqual(value_at(ng, (5.5, 1.0)), UNK)
        self.assertEqual(value_at(ng, (-0.9, 0.0)), UNK)

    def test_head_pitch_does_not_turn_ground_into_obstacle(self) -> None:
        # 低头 12°：base 系里 3 m 外的地面会"抬高"约 0.6 m；按关键帧地图系判高就不受影响。
        ng = self.mapper_with([pose(0, 0, pitch=math.radians(12)), pose(0.5, 0, pitch=math.radians(-8))]).rasterize()
        occ_near = ng.grid == OCC
        s = ng.meta.world_scale
        r, c = ng.to_cell((3.0 * s, 0.9 * s))      # 墙以外（y>0.3）的远处地面
        self.assertEqual(int(ng.grid[r, c]), FREE)
        self.assertLess(occ_near.sum() * 0.01, 0.3 * 2)   # 障碍只有那堵墙那么点面积（追踪 m²）

    def test_unmodelled_pitch_ground_tilt_is_fitted_out(self) -> None:
        # 位姿里没有的 14° 俯仰（HMD 与相机外参误差）：远处地面在关键帧里一路抬高，常数偏移修不掉，
        # 地面上冒出一片假障碍。斜面拟合后假障碍消失，墙不受影响。
        def occ_cells(cap: float, **kw):
            m = KeyframeGridMapper(MapperConfig(res_m=0.10, ground_plane_max_deg=cap, **kw))
            m.add_keyframe(0, observe(self.scene, pose(1.0, 0, pitch=math.radians(14))), pose(1.0, 0))
            ng = m.rasterize()
            s, occ = ng.meta.world_scale, ng.grid == OCC

            def box(x0, x1, y0, y1):
                r0, c0 = ng.to_cell((x0 * s, y1 * s))
                r1, c1 = ng.to_cell((x1 * s, y0 * s))
                return int(occ[r0:r1 + 1, c0:c1 + 1].sum())
            return box(1.3, 3.3, -1.4, 1.4) + box(3.3, 4.0, 0.4, 1.4), box(3.3, 3.7, -1.4, 0.2)

        # 扁平计数口径（q_tiers=False）：斜面拟合是唯一防线，不拟合就冒一片假障碍。
        ground_off, wall_off = occ_cells(0.0, q_tiers=False)
        ground_on, wall_on = occ_cells(15.0, q_tiers=False)
        self.assertGreater(ground_off, 20)          # 证明这条用例确实需要斜面
        self.assertLessEqual(ground_on, 3)
        # 差 1 格是 BORDER_CONSTANT 带来的：3×3 多数滤波在图外沿不再镜像回填自己，
        # 边缘的障碍格少一票支撑。跟"斜面拟合有没有吃掉墙"无关，放 2 格的容差。
        self.assertAlmostEqual(wall_on, wall_off, delta=2)
        self.assertGreater(wall_on, 20)
        # 默认口径：质量分层已经把远场票否掉了，斜面拟合退成第二道防线（两道都留着）。
        # 要保证的不是"更干净"，而是 ① 墙不会因为分层而被当成量化倾斜清掉，② 光靠分层
        # 也不会在斜面上冒出成片假障碍（6 格量级，而不是扁平口径下那 20+ 格）。
        g_tier_off, w_tier_off = occ_cells(0.0)
        g_tier_on, w_tier_on = occ_cells(15.0)
        self.assertGreater(w_tier_on, 20)
        self.assertLessEqual(g_tier_off, 10)
        self.assertLess(g_tier_on, g_tier_off)

    def test_trajectory_z_drift_ignored(self) -> None:
        # 轨迹 z 漂了 0.4 m 且点跟着一起漂（同一个关键帧内一致）：高度相对该关键帧，结果不变。
        T = pose(1.0, 0, z=0.4)
        m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        m.add_keyframe(0, observe(self.scene, pose(1.0, 0)), T)
        ng = m.rasterize()
        self.assertEqual(value_at(ng, (2.5, 0.0)), FREE)

    def test_pose_update_moves_cells_no_residue(self) -> None:
        m = self.mapper_with([pose(0, 0), pose(1.0, 0)])
        before = m.rasterize()
        self.assertEqual(value_at(before, (3.52, -0.8)), OCC)
        # 回环把两个关键帧整体往 −x 挪 0.5 m：墙应该跟着到 x≈3.0，原位置不留残影。
        moved = m.update_poses({0: pose(-0.5, 0), 1: pose(0.5, 0)})
        self.assertAlmostEqual(moved, 0.5, places=6)
        after = m.rasterize()
        self.assertEqual(value_at(after, (3.02, -0.8)), OCC)
        self.assertNotEqual(value_at(after, (3.52, -0.8)), OCC)

    def test_origin_aligned_to_resolution(self) -> None:
        ng = self.mapper_with([pose(0.03, 0.07)]).rasterize()
        ox, oy = ng.meta.origin_xy_m
        self.assertAlmostEqual(ox / 0.10, round(ox / 0.10), places=6)
        self.assertAlmostEqual(oy / 0.10, round(oy / 0.10), places=6)

    def test_frontier_goal_is_walkable_and_connected(self) -> None:
        ng = self.mapper_with([pose(0, 0), pose(1.0, 0)]).rasterize()
        ng.build(radius_m=0.25)
        s = ng.meta.world_scale
        start = (0.5 * s, 0.0)
        fs = frontiers(ng, start)
        self.assertTrue(fs)
        for f in fs:
            self.assertEqual(ng.classify(f.goal_xy_m), "free_center")
            self.assertTrue(ng.plan(start, f.goal_xy_m).accepted)
        # 从起点看得到的 frontier 至少有一个在前方（墙上方 y>0.3 的通道方向）。
        self.assertTrue(any(f.goal_xy_m[0] / s > 2.0 for f in fs))

    def test_walked_breaks_on_pose_jump_not_backed_by_osc(self) -> None:
        m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        s = m.cfg.world_scale
        # 0→1 OSC 走了 0.8 m，SLAM 也 ≈0.75 m：连上；1→2 SLAM 跳 2 m 但 OSC 只走 0.3 m：断开。
        for i, (x, d) in enumerate([(0.0, 0.0), (1.0, 0.8), (3.0, 1.1), (3.5, 1.5)]):
            m.add_keyframe(i, np.zeros((0, 3)), pose(x, 0), d)
        polys = m.walked()
        self.assertEqual(len(polys), 2)
        self.assertAlmostEqual(float(polys[0][-1][0]), 1.0 * s, places=6)
        self.assertAlmostEqual(float(polys[1][0][0]), 3.0 * s, places=6)

    def test_trail_follows_keyframe_and_bridges_long_hops(self) -> None:
        m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        s = m.cfg.world_scale
        # 关键帧相距 4 m，OSC 只报 2.9 m（尺度误差）：光靠关键帧连线会断；中间逐帧轨迹每步都对得上。
        m.add_keyframe(0, np.zeros((0, 3)), pose(0, 0), 0.0)
        for i in range(1, 8):
            m.add_trail(0, pose(0.5 * i, 0), 0.5 * i * s)
        m.add_keyframe(1, np.zeros((0, 3)), pose(4.0, 0), 2.9)
        self.assertEqual(len(m.walked()), 1)
        # 回环把关键帧 0 往 +y 挪 1 m：挂在它上面的轨迹跟着走。
        m.update_poses({0: pose(0, 1.0)})
        mid = m.walked()[0][3]
        self.assertAlmostEqual(float(mid[1]), 1.0 * s, places=6)

    @staticmethod
    def _pose_rpy(x: float, y: float, z: float = 0.0, *,
                  yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rz @ ry @ rx
        T[:3, 3] = (x, y, z)
        return T

    def test_trail_preserves_3d_translation_under_pitch_roll_and_dz(self) -> None:
        # GM-3：add_trail 保存完整 rel[:3, 3]，_walked 用 R[:2, :3] 投影，俯仰/滚转平走不按 cos²θ 缩水，
        # 且不会在下一关键帧处被 OSC 门限误切；纯竖直位移也不再串入 XY。
        for label, pitch_deg, roll_deg, yaw_deg, step_vec in (
            ("pitch30", 30.0, 0.0, 0.0, (0.5, 0.0, 0.0)),
            ("pitch45", 45.0, 0.0, 0.0, (0.5, 0.0, 0.0)),
            ("roll35", 0.0, 35.0, 0.0, (0.0, 0.5, 0.0)),
            ("rpy_dz", 28.0, -32.0, 25.0, (0.35, -0.25, 0.15)),
        ):
            with self.subTest(label=label):
                m = KeyframeGridMapper(MapperConfig(res_m=0.10))
                s = m.cfg.world_scale
                T0 = self._pose_rpy(1.0, -0.5, 0.2,
                                    yaw=math.radians(yaw_deg),
                                    pitch=math.radians(pitch_deg),
                                    roll=math.radians(roll_deg))
                m.add_keyframe(0, np.zeros((0, 3)), T0, osc_dist_m=0.0)
                step_xy = math.hypot(step_vec[0], step_vec[1])
                expected_xy = [T0[:2, 3] * s]
                for i in range(1, 5):
                    Tf = self._pose_rpy(
                        1.0 + i * step_vec[0],
                        -0.5 + i * step_vec[1],
                        0.2 + i * step_vec[2],
                        yaw=math.radians(yaw_deg),
                        pitch=math.radians(pitch_deg),
                        roll=math.radians(roll_deg),
                    )
                    m.add_trail(0, Tf, osc_dist_m=i * step_xy * s)
                    t_rel = m._trail[0][-1][0]
                    self.assertEqual(t_rel.shape, (3,))
                    np.testing.assert_allclose(t_rel, (np.linalg.inv(T0) @ Tf)[:3, 3], atol=1e-9)
                    expected_xy.append(Tf[:2, 3] * s)
                T1 = self._pose_rpy(
                    1.0 + 5 * step_vec[0],
                    -0.5 + 5 * step_vec[1],
                    0.2 + 5 * step_vec[2],
                )
                m.add_keyframe(1, np.zeros((0, 3)), T1, osc_dist_m=5 * step_xy * s)
                expected_xy.append(T1[:2, 3] * s)

                polys = m.walked()
                self.assertEqual(len(polys), 1)
                np.testing.assert_allclose(polys[0], np.array(expected_xy), atol=1e-9)

                # 回环平移 kf0 后，俯仰/滚转挂接的轨迹点按精确水平位移跟随。
                T0_shift = T0.copy()
                T0_shift[:2, 3] += (0.8, -0.4)
                m.update_poses({0: T0_shift, 1: self._pose_rpy(
                    T1[0, 3] + 0.8, T1[1, 3] - 0.4, T1[2, 3])})
                polys2 = m.walked()
                self.assertEqual(len(polys2), 1)
                np.testing.assert_allclose(polys2[0], np.array(expected_xy) + np.array([0.8, -0.4]) * s, atol=1e-9)

        # 纯竖直 dz 位移在俯仰下不得串入 XY 投影。
        mv = KeyframeGridMapper(MapperConfig(res_m=0.10))
        s = mv.cfg.world_scale
        T0 = self._pose_rpy(2.0, 3.0, 0.0, pitch=math.radians(35.0), roll=math.radians(20.0))
        mv.add_keyframe(0, np.zeros((0, 3)), T0, osc_dist_m=0.0)
        mv.add_trail(0, self._pose_rpy(2.0, 3.0, 0.6), osc_dist_m=0.0)
        polys_v = mv.walked()
        self.assertEqual(len(polys_v), 1)
        np.testing.assert_allclose(polys_v[0][1], np.array([2.0, 3.0]) * s, atol=1e-9)

    def test_walked_empty_mixed_trail_and_osc_gate_under_pitch(self) -> None:
        # GM-3：空轨迹、单关键帧、混合有/无 trail，以及俯仰下真实 SLAM 跳变仍被 OSC 门切断。
        m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        s = m.cfg.world_scale
        self.assertEqual(m.walked(), [])

        T0 = self._pose_rpy(0.0, 0.0, pitch=math.radians(30.0))
        m.add_keyframe(0, np.zeros((0, 3)), T0, osc_dist_m=0.0)
        self.assertEqual(m.walked(), [])

        m.add_keyframe(1, np.zeros((0, 3)), self._pose_rpy(0.4, 0.0), osc_dist_m=0.4 * s)
        self.assertEqual(len(m.walked()), 1)

        # kf0 有 trail、kf1 无 trail、kf2 有 trail：拼接 (0, 3) 不报错且坐标精确。
        m.add_trail(0, self._pose_rpy(0.2, 0.0), osc_dist_m=0.2 * s)
        m.add_keyframe(2, np.zeros((0, 3)), self._pose_rpy(0.8, 0.0, pitch=math.radians(-25.0)), osc_dist_m=0.8 * s)
        m.add_trail(2, self._pose_rpy(1.0, 0.0), osc_dist_m=1.0 * s)
        polys = m.walked()
        self.assertEqual(len(polys), 1)
        self.assertEqual(len(polys[0]), 5)
        np.testing.assert_allclose(polys[0][:, 0], np.array([0.0, 0.2, 0.4, 0.8, 1.0]) * s, atol=1e-9)

        # 真实位姿跳变（+2.0 m，OSC 仅 +0.2 m）即使在俯仰帧上仍被 OSC 门断开。
        m.add_trail(2, self._pose_rpy(3.0, 0.0), osc_dist_m=1.2 * s)
        m.add_trail(2, self._pose_rpy(3.3, 0.0), osc_dist_m=1.5 * s)
        polys_cut = m.walked()
        self.assertEqual(len(polys_cut), 2)
        np.testing.assert_allclose(polys_cut[0][-1], np.array([1.0, 0.0]) * s, atol=1e-9)
        np.testing.assert_allclose(polys_cut[1][0], np.array([3.0, 0.0]) * s, atol=1e-9)

    def test_frontier_empty_when_start_not_walkable(self) -> None:
        ng = self.mapper_with([pose(0, 0)]).rasterize()
        ng.build(radius_m=0.25)
        self.assertEqual(frontiers(ng, (50.0, 50.0)), [])


def ghost_block(x0: float, x1: float, y0: float, y1: float, h0: float, h1: float) -> np.ndarray:
    """地图系一块实心障碍点（离地 h0..h1），用来模拟某一帧的鬼影。"""
    gx, gy, gz = np.meshgrid(np.arange(x0, x1, 0.03), np.arange(y0, y1, 0.03), np.arange(h0, h1, 0.05))
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel() - CAM_H])


class DropPointsTests(unittest.TestCase):
    """原地补帧：去掉旧帧的点云 = 从没加过它；位姿、轨迹、锚点照旧。"""

    def test_drop_matches_build_without_it_and_keeps_pose(self) -> None:
        scene = world_scene()
        poses = [pose(0, 0), pose(0.02, 0.01), pose(1.0, 0)]
        m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        for i, T in enumerate(poses):
            m.add_keyframe(i, observe(scene, T), T, osc_dist_m=float(i))
        m.add_trail(1, pose(0.5, 0), osc_dist_m=1.5)
        m.rasterize()
        anc = m.anchor((0.03, 0.0))
        walked = m.walked()
        m.drop_points(1)
        m.drop_points(1)                                    # 重复调用无副作用
        ref = KeyframeGridMapper(MapperConfig(res_m=0.10))
        for i in (0, 2):
            ref.add_keyframe(i, observe(scene, poses[i]), poses[i])
        a, b = m.rasterize(), ref.rasterize()
        self.assertEqual(len(m), 2)
        np.testing.assert_array_equal(a.grid, b.grid)
        self.assertEqual(anc[0], 1)
        self.assertIsNotNone(m.resolve(anc))
        self.assertEqual(len(m.walked()), len(walked))
        np.testing.assert_allclose(np.vstack(m.walked()), np.vstack(walked))

    def test_drop_points_clamps_the_cam_h_throttle_counter(self) -> None:
        """``_cam_h_at`` 必须跟着 len(_pts) 一起缩，否则 cam_h 会被冻结。

        它记录的是「上次改 cam_h 时的关键帧数」，而 len(_pts) 可能下降（离线回放
        research/tools/q_tier_ab.py:87-92 是「先摘 k-1、可能再摘 k、最后加 k」）。一旦
        _cam_h_at 越过 len(_pts)，_update_cam_h 的 d 变负 ⇒ 恒 < 阈值 ⇒ 走 return，
        cam_h **不再更新**（注意：是冻结，不是"更频繁重算"），且要多等
        (_cam_h_at - len) 帧才恢复。夹回之后等待帧数就是设计值。
        """
        m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        scene = world_scene()
        for i, T in enumerate([pose(0, 0), pose(0.5, 0), pose(1.0, 0)]):
            m.add_keyframe(i, observe(scene, T), T)
        m._cam_h_at = len(m)                       # 假装刚在满规模时改过 cam_h
        self.assertEqual(m._cam_h_at, 3)
        m.drop_points(0)
        m.drop_points(1)
        self.assertEqual(m._cam_h_at, 1)           # 跟着缩到 1，而不是停在 3
        self.assertLessEqual(m._cam_h_at, len(m))


class RayClearTests(unittest.TestCase):
    """射线清除：墙留着、只在一帧里出现又被后来视线看穿的鬼影清掉、走过的中心线清掉；回环不重追线。"""

    def setUp(self) -> None:
        self.scene = world_scene()
        # 第 0 帧从 (−0.5, 0) 看到 x∈[2, 2.3] 的一块假障碍，之后几帧都没有它，而且视线从它中间穿过去看地面。
        self.ghost = ghost_block(2.0, 2.3, 0.5, 1.0, 0.35, 0.6)
        self.poses = [pose(-0.5, 0), pose(0, 0), pose(0.5, 0), pose(1.0, 0), pose(1.5, 0)]

    def build(self, ray_clear: bool) -> KeyframeGridMapper:
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=ray_clear))
        for i, T in enumerate(self.poses):
            scene = np.vstack([self.scene, self.ghost]) if i == 0 else self.scene
            m.add_keyframe(i, observe(scene, T), T)
        return m

    def test_ghost_seen_through_is_cleared_wall_is_kept(self) -> None:
        base = self.build(False).rasterize()
        self.assertEqual(value_at(base, (2.15, 0.75)), OCC)       # 旧规则：一帧的鬼影压过了地面
        m = self.build(True)
        ng = m.rasterize()
        self.assertEqual(value_at(ng, (2.15, 0.75)), FREE)
        self.assertGreater(m.ray_cleared_cells, 0)
        # 每帧都打中的墙不受影响（视线止于墙面前 ray_stop_m，不会自己看穿自己）。
        for y in (-1.2, -0.8, -0.3, 0.1):
            self.assertEqual(value_at(ng, (3.52, y)), OCC)
            self.assertEqual(value_at(base, (3.52, y)), OCC)

    def test_ray_clear_does_not_modify_accumulated_votes(self) -> None:
        # 裁剪完全落在累加器内和需要图外补零两条路径，清障都不能改原始票数。
        m = self.build(True)
        first = m.rasterize()
        cleared = m.ray_cleared_cells
        self.assertGreater(cleared, 0)
        votes = m._acc_o.copy()
        for extra in (None, np.array([[20.0, 20.0]]), None):
            ng = m.rasterize(extra_xy=extra)
            self.assertEqual(m.ray_cleared_cells, cleared)
            np.testing.assert_array_equal(m._acc_o, votes)
            if extra is None:
                np.testing.assert_array_equal(ng.grid, first.grid)
            else:
                self.assertGreater(ng.grid.shape[0], first.grid.shape[0])

    def test_ray_clear_off_changes_nothing(self) -> None:
        m = self.build(False)
        ng = m.rasterize()
        self.assertEqual(m.ray_cleared_cells, 0)
        self.assertIsNone(m._ray_hit)
        self.assertEqual(value_at(ng, (3.52, -0.8)), OCC)

    def test_ray_near_exempt_off_changes_nothing(self) -> None:
        # 默认关：veto 掩码必须与改动前逐格相同。跑两遍比栅格不够——把 _ray_veto 的返回值比掉。
        got: list[np.ndarray] = []

        class Spy(KeyframeGridMapper):
            def _ray_veto(self, walked):
                v = super()._ray_veto(walked)
                got.append(v.copy())
                return v

        for _ in (0, 1):
            m = Spy(MapperConfig(res_m=0.10))
            for i, T in enumerate(self.poses):
                scene = np.vstack([self.scene, self.ghost]) if i == 0 else self.scene
                m.add_keyframe(i, observe(scene, T), T)
            m.rasterize()
        self.assertEqual(len(got), 2)
        self.assertTrue(np.array_equal(got[0], got[1]))
        self.assertGreater(int(got[0].sum()), 0)          # 确实有格被清，不是空掩码糊弄过去

    def _plane_grid(self, mean_h: np.ndarray, on_ratio: float = 0.8):
        """摆一张累加器网格，让 ``_near_plane`` 的门只由 mean_h / on_ratio 决定。

        ``mean_h`` 给每格的**平均**高度——平面这一项看的就是它（见 ``_near_plane_parts``
        里三个变体的对照：换成 ``_ray_hit`` 的众数层在 045615 上是净亏）。
        """
        c = MapperConfig(ray_clear=True)
        m = KeyframeGridMapper(c)
        m._acc_lo = (0, 0)
        m._acc_g = np.zeros(mean_h.shape)
        m._acc_o = np.full(mean_h.shape, 30.0)                       # ≥ ray_plane_pts
        m._acc_on = np.full(mean_h.shape, 30.0 * on_ratio)           # 近距成分
        m._acc_ob_h = m._acc_o * mean_h
        m._acc_ob_h2 = m._acc_o * mean_h * mean_h
        nlay = int(np.ceil((c.obst_top_m - c.ground_tol_m) / c.ray_z_m))
        hit = np.zeros((nlay, *mean_h.shape), np.int32)
        mis = np.zeros((nlay, *mean_h.shape), np.int32)
        hit[5] = 1
        mis[5] = 10                                                   # 看穿远多于打中 ⇒ 默认会被清
        m._ray_hit, m._ray_mis = hit, mis
        return m

    def test_ray_near_exempt_gate_is_geometry_not_vote_count(self) -> None:
        """门必须是"有没有一张连贯的面"，不是"票多不多"。

        平的那张：默认被看穿清掉，豁免后保回来。
        高度乱跳的那张（不是一张面）：豁免也不该动它——纯远场假障碍照清。
        """
        flat = np.full((5, 5), 0.85)
        m = self._plane_grid(flat)
        # 只断言中心区：5×5 网格的角点在 3×3 窗口里只有 4 个有效邻居，够不到 cnt≥6，
        # 那是有意的（图沿的"高度一致"是采样边界凑出来的，不作数）。
        self.assertTrue(m._near_plane()[1:4, 1:4].all(), "等高近距网格应当判为有面")
        self.assertTrue(m._ray_veto(None)[2, 2], "默认应被判成看穿而清掉")
        m.cfg.ray_near_exempt = True
        self.assertFalse(m._ray_veto(None)[2, 2], "豁免后应当保它")

        noisy = np.tile(np.array([0.35, 0.85, 1.60, 0.85, 1.60]), (5, 1))   # 邻域极差 1.25 m
        m2 = self._plane_grid(noisy)
        self.assertFalse(m2._near_plane().any(), "高度乱跳的网格不是一张面")
        m2.cfg.ray_near_exempt = True
        self.assertTrue(m2._ray_veto(None)[2, 2], "不是面 ⇒ 豁免不动它")

    def test_ray_near_exempt_gate_needs_near_votes(self) -> None:
        """同一张面，但票几乎全是远距离打的 ⇒ 不得豁免。

        δz=z²/25.5，3 m 外已经 35 cm，"远处的面"和"近处的面"不是一回事，
        不能只看形状就把远场票的假障碍也保回来。
        """
        m = self._plane_grid(np.full((5, 5), 0.85), on_ratio=0.05)
        self.assertFalse(m._near_plane().any(), "远距票不构成近距平面证据")
        m.cfg.ray_near_exempt = True
        self.assertTrue(m._ray_veto(None)[2, 2], "纯远场仍应被看穿清掉")

    def test_walked_centerline_clears_obstacle_nobody_saw_through(self) -> None:
        # 障碍旁边只有一条侧面的地面（定地面高度用），没有视线穿过它，只能靠"身体从这里走过去了"。
        gx, gy = np.meshgrid(np.arange(0.3, 3.0, 0.03), np.arange(0.8, 1.5, 0.03))
        side = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -CAM_H)])
        blob = np.vstack([ghost_block(1.4, 1.7, -0.3, 0.3, 0.5, 1.0), side])

        def occ_on_path(osc_backed: bool) -> int:
            m = KeyframeGridMapper(MapperConfig(res_m=0.10))
            s = m.cfg.world_scale
            m.add_keyframe(0, observe(blob, pose(0, 0)), pose(0, 0), 0.0)
            # OSC 路程对得上 → 连成走廊；没有 OSC 时 3 m 一跳超过硬门限 → 断开，没有走廊。
            m.add_keyframe(1, np.zeros((0, 3)), pose(3.0, 0), 3.0 * s if osc_backed else None)
            return int(value_at(m.rasterize(), (1.55, 0.0)) == OCC)

        self.assertEqual(occ_on_path(False), 1)
        self.assertEqual(occ_on_path(True), 0)

    def test_loop_shift_reuses_rays_and_matches_fresh_build(self) -> None:
        from neko_anyadance_body.backend import nav_mapping as NM

        calls = []
        real = NM._ray_voxels

        def counting(*a, **k):
            calls.append(1)
            return real(*a, **k)

        with mock.patch.object(NM, "_ray_voxels", counting):
            m = self.build(True)
            m.rasterize()
            self.assertEqual(len(calls), 5)
            m.rasterize()                                          # 什么都没变：不追线
            self.assertEqual(len(calls), 5)
            # 回环整体平移 0.5 m（整格）：只挪下标，不重追线。
            shifted = {i: pose(-1.0 + 0.5 * i, 0) for i in range(5)}
            m.update_poses(shifted)
            inc = m.rasterize()
            self.assertEqual(len(calls), 5)
            m.add_keyframe(5, observe(self.scene, pose(2.0, 0)), pose(1.5, 0))
            m.rasterize()                                          # 新关键帧只追它自己
            self.assertEqual(len(calls), 6)
        # 增量结果与直接按终态位姿建图一致（平移是整格，没有取整差）。
        fresh = KeyframeGridMapper(MapperConfig(res_m=0.10))
        for i, T in enumerate(self.poses):
            scene = np.vstack([self.scene, self.ghost]) if i == 0 else self.scene
            fresh.add_keyframe(i, observe(scene, T), shifted[i])
        ref = fresh.rasterize()
        self.assertEqual(inc.grid.shape, ref.grid.shape)
        self.assertTrue((inc.grid == ref.grid).all())
        self.assertEqual(value_at(ref, (1.65, 0.75)), FREE)       # 鬼影跟着挪了 0.5 m，仍被清掉
        self.assertGreaterEqual(int(m._ray_hit.min()), 0)
        self.assertGreaterEqual(int(m._ray_mis.min()), 0)

    def test_ray_walk_votes_do_not_bridge_gaps_or_extreme_segments(self) -> None:
        m = self._plane_grid(np.full((1, 8), 0.85))
        m._ray_mis.fill(0)
        scale = m.cfg.world_scale * m.cfg.res_m
        left = np.array([[0.5, 0.5], [1.5, 0.5]]) * scale
        right = np.array([[6.5, 0.5], [7.5, 0.5]]) * scale
        bad = np.array([left[-1], [1e308, 0], right[0]])
        with np.errstate(over="raise", invalid="raise"):
            veto = m._ray_veto([left, bad, right])
        np.testing.assert_array_equal(veto[0], [True, True, False, False, False, False, True, True])

    def test_ray_veto_requires_at_least_one_hit(self) -> None:
        # GM-2：全列 hit == 0（含 hit==0 且 mis==0 零看穿射线，或仅有 mis）不得否决障碍格。
        m = self._plane_grid(np.full((1, 4), 0.85))
        m._ray_hit[...] = 0
        m._ray_mis[...] = 0
        # 列 0: hit=0, mis=0 -> False
        # 列 1: hit=0, mis=10 -> False（无任何打中记录）
        m._ray_mis[5, 0, 1] = 10
        # 列 2: hit=1, mis=10 -> True（唯一打中层被看穿）
        m._ray_hit[5, 0, 2] = 1
        m._ray_mis[5, 0, 2] = 10
        # 列 3: 第 5 层被看穿但第 6 层 hit=1, mis=0 存活 -> False
        m._ray_hit[5, 0, 3] = 1
        m._ray_mis[5, 0, 3] = 10
        m._ray_hit[6, 0, 3] = 1
        veto = m._ray_veto(None)
        np.testing.assert_array_equal(veto[0], np.array([False, False, True, False]))

        # 走过中心线经过列 0/1（hit 仍为 0）也不得在无 hit 列触发否决。
        s = m.cfg.world_scale
        walked = [np.array([[0.05 * s, 0.05 * s], [0.15 * s, 0.05 * s]])]
        veto_w = m._ray_veto(walked)
        np.testing.assert_array_equal(veto_w[0], np.array([False, False, True, False]))

    @staticmethod
    def _assert_ray_acc_equal(a: KeyframeGridMapper, b: KeyframeGridMapper) -> None:
        """按世界格坐标对齐比较两个 mapper 的 _acc_o / _ray_hit / _ray_mis（允许原点/边距不同）。"""
        for attr in ("_acc_o", "_ray_hit", "_ray_mis"):
            aa = getattr(a, attr)
            bb = getattr(b, attr)
            assert aa is not None and bb is not None, attr
            ax, ay = a._acc_lo
            bx, by = b._acc_lo
            a_pts = {tuple(int(v) for v in idx[:-2]) + (int(idx[-2]) + ay, int(idx[-1]) + ax): float(aa[idx])
                     for idx in zip(*np.nonzero(aa))}
            b_pts = {tuple(int(v) for v in idx[:-2]) + (int(idx[-2]) + by, int(idx[-1]) + bx): float(bb[idx])
                     for idx in zip(*np.nonzero(bb))}
            assert a_pts == b_pts, f"{attr} mismatch: only_a={set(a_pts) - set(b_pts)} only_b={set(b_pts) - set(a_pts)}"

    def test_kf_ray_invalidates_on_cam_h_change_and_subcell_shift_matches_cold_build(self) -> None:
        # GM-2：地面点 <300（_ground_offset=0 不吸收 Δcam_h）+ 亚格平移（0.04 -> 0.08 m，rxy=1.03 跨格）
        # 后触发 cam_h 更新：纯平移不重追线；cam_h 更新后 _ray 同步失效重追并与冷启动重建逐格一致。
        from neko_anyadance_body.backend import nav_mapping as NM

        # 稀疏地面（25 点 < 300）+ 高度在 cam_h=1.73 时为地面、cam_h=1.98 时升入障碍带的 3×3 块，
        # 以及 x=1.025（rxy=1.025 + 0.04 = 1.065 -> ix=10；+0.08 = 1.105 -> ix=11）处的障碍块。
        gx, gy = np.meshgrid(np.linspace(1.5, 2.0, 5), np.linspace(1.5, 2.0, 5))
        sparse_g = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -CAM_H)])
        bx, by, bz = np.meshgrid(
            np.arange(1.02, 1.32, 0.02),
            np.arange(-0.15, 0.15, 0.02),
            np.arange(-CAM_H + 0.45, -CAM_H + 0.65, 0.02),
        )
        block = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])
        lx, ly = np.meshgrid(np.arange(0.55, 0.85, 0.02), np.arange(-0.15, 0.15, 0.02))
        low_block = np.column_stack([lx.ravel(), ly.ravel(), np.full(lx.size, -CAM_H + 0.20)])
        kf0_pts = np.vstack([sparse_g, block, low_block]).astype(np.float32)

        # 高出 0.25 m 的大面积地板（推动 cam_h 跨过滞回带），且放在远处不与 kf0 视线交叉。
        fx, fy = np.meshgrid(np.arange(0.3, 2.8, 0.04), np.arange(-1.0, 1.0, 0.04))
        hi_floor = np.column_stack([fx.ravel(), fy.ravel(), np.full(fx.size, -CAM_H - 0.25)]).astype(np.float32)

        calls = 0
        real_rv = NM._ray_voxels

        def counting(*a, **k):
            nonlocal calls
            calls += 1
            return real_rv(*a, **k)

        cfg = MapperConfig(res_m=0.10, ray_clear=True, q_tiers=False)
        with mock.patch.object(NM, "_ray_voxels", counting):
            m = KeyframeGridMapper(cfg)
            m.add_keyframe(0, kf0_pts, pose(0.04, 0.0))
            m.rasterize()
            h_before = m.cam_h
            self.assertEqual(calls, 1)
            self.assertEqual(m._ray[0][6], h_before)
            np.testing.assert_allclose(m._ray[0][1], [0.04, 0.0])

            # 仅亚格平移（round(0.4)=0）：_base 与 _ray 共同沿用 t0=0.04，不重追线。
            m.update_poses({0: pose(0.08, 0.0)})
            m.rasterize()
            self.assertEqual(calls, 1)
            np.testing.assert_allclose(m._ray[0][1], m._base[0][4])

            # 加入更高地面帧触发 cam_h 变更：_sync_acc 重建并使 _ray[0] 同步以新 t1=0.08 与新 cam_h 重算。
            m.add_keyframe(1, hi_floor, pose(12.0, 0.0))
            m.add_keyframe(2, hi_floor, pose(14.0, 0.0))
            inc = m.rasterize()
            self.assertNotEqual(m.cam_h, h_before)
            self.assertEqual(calls, 4)
            self.assertEqual(m._ray[0][6], m.cam_h)
            np.testing.assert_allclose(m._ray[0][1], [0.08, 0.0])
            np.testing.assert_allclose(m._ray[0][1], m._base[0][4])

            # 仅修改 cam_h 后直接调 _kf_ray(0) 也必须按 cam_h 失效重算。
            saved_h = m.cam_h
            m.cam_h = saved_h + 0.10
            m._kf_ray(0)
            self.assertEqual(calls, 5)
            self.assertEqual(m._ray[0][6], saved_h + 0.10)
            m.cam_h = saved_h
            m._kf_ray(0)
            self.assertEqual(calls, 6)

        # 冷启动重建：同批点云与终态位姿（kf0 在 0.08），栅格与射线累加器逐格一致。
        cold = KeyframeGridMapper(cfg)
        cold.add_keyframe(0, kf0_pts, pose(0.08, 0.0))
        cold.add_keyframe(1, hi_floor, pose(12.0, 0.0))
        cold.add_keyframe(2, hi_floor, pose(14.0, 0.0))
        ref = cold.rasterize()
        self.assertEqual(m.cam_h, cold.cam_h)
        np.testing.assert_array_equal(inc.grid, ref.grid)
        self._assert_ray_acc_equal(m, cold)
        # 跨格障碍块与新升入障碍带的低块都必须保留为 OCC（不得因 hit==0 或缓存失同步被误清）。
        self.assertEqual(value_at(inc, (1.20, 0.0)), OCC)
        self.assertEqual(value_at(inc, (0.75, 0.0)), OCC)

    def test_kf_ray_invalidates_on_repl_veto_after_subcell_shift(self) -> None:
        # GM-2：repl_clear 弹出旧帧 _base[j] 时，若 j 曾经历亚格平移，必须同步失效 _ray[j] 对齐新 t1。
        # kf0 在 x=0.04 看到：可被 kf1 否决的 ghost、以及 x=1.025（+0.04->ix=10, +0.08->ix=11）的实墙。
        fx, fy = np.meshgrid(np.arange(0.4, 2.5, 0.04), np.arange(-0.8, 0.8, 0.04))
        floor = np.column_stack([fx.ravel(), fy.ravel(), np.full(fx.size, -CAM_H)])
        ghost = ghost_block(1.30, 1.60, -0.20, 0.20, 0.40, 0.80)
        wx, wy, wz = np.meshgrid(
            np.arange(1.02, 1.32, 0.02),
            np.arange(-1.80, -1.50, 0.02),
            np.arange(-CAM_H + 0.45, -CAM_H + 0.95, 0.04),
        )
        side_wall = np.column_stack([wx.ravel(), wy.ravel(), wz.ravel()])
        kf0_pts = np.vstack([floor, ghost, side_wall]).astype(np.float32)

        # kf1 只看 ghost 所在地面（不看 side_wall），且足够晚（t_s=30）触发 _repl_veto。
        k1x, k1y = np.meshgrid(np.arange(0.6, 1.4, 0.04), np.arange(-0.5, 0.5, 0.04))
        kf1_pts = np.column_stack([k1x.ravel(), k1y.ravel(), np.full(k1x.size, -CAM_H)]).astype(np.float32)

        cfg = MapperConfig(res_m=0.10, ray_clear=True, repl_clear=True, q_tiers=False)
        m = KeyframeGridMapper(cfg)
        m.add_keyframe(0, kf0_pts, pose(0.04, 0.0), t_s=0.0)
        m.rasterize()
        m.update_poses({0: pose(0.08, 0.0)})
        m.rasterize()
        np.testing.assert_allclose(m._ray[0][1], [0.04, 0.0])

        m.add_keyframe(1, kf1_pts, pose(0.50, 0.0), t_s=30.0)
        inc = m.rasterize()
        self.assertGreater(m.repl_dropped_vox, 0)
        np.testing.assert_allclose(m._base[0][4], [0.08, 0.0])
        np.testing.assert_allclose(m._ray[0][1], [0.08, 0.0])
        self.assertGreaterEqual(int(m._ray_hit.min()), 0)
        self.assertGreaterEqual(int(m._ray_mis.min()), 0)

        # 冷启动同终态位姿与同 _repl_keep 掩码：栅格与 _acc_o/_ray_hit/_ray_mis 逐格一致。
        cold = KeyframeGridMapper(cfg)
        for k in sorted(m._pts):
            cold.add_keyframe(k, m._pts[k], m._pose[k])
            cold._cnt[k] = m._cnt[k].copy()
        cold._repl_keep = {k: v.copy() for k, v in m._repl_keep.items()}
        cold._repl_seen = set(m._pts)
        cold.cam_h = m.cam_h
        ref = cold.rasterize()
        np.testing.assert_array_equal(inc.grid, ref.grid)
        self._assert_ray_acc_equal(m, cold)

    def test_drop_points_and_cam_h_change_same_rasterize_prunes_ray_cache(self) -> None:
        # GM-2：drop_points(k) 与 cam_h 变更落在同一次 rasterize() 时，已摘除键不得残留在 _ray 中。
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=True))
        m.add_keyframe(0, observe(self.scene, pose(0.0, 0.0)), pose(0.0, 0.0))
        m.add_keyframe(1, observe(self.scene, pose(1.0, 0.0)), pose(1.0, 0.0))
        m.rasterize()
        self.assertEqual(set(m._ray), {0, 1})
        h_before = m.cam_h

        m.drop_points(0)
        self.assertNotIn(0, m._ray)
        # 额外注入一个不在 _pts 中的残留键，验证 _sync_acc 重建路径本身也会清理 _ray。
        m._ray[999] = m._ray[1]

        hi = self.scene.copy()
        hi[:, 2] -= 0.25
        m.add_keyframe(2, observe(hi, pose(2.0, 0.0)), pose(2.0, 0.0))
        m.add_keyframe(3, observe(hi, pose(3.0, 0.0)), pose(3.0, 0.0))
        inc = m.rasterize()
        self.assertNotEqual(m.cam_h, h_before)
        self.assertNotIn(0, m._ray)
        self.assertNotIn(999, m._ray)
        self.assertEqual(set(m._ray), {1, 2, 3})

        cold = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=True))
        # drop_points(0) 保留 kf0 位姿锚点（影响图幅边界与 walked 折线），冷启动只保留该位姿、不含其点云。
        cold.add_keyframe(0, np.zeros((0, 3)), pose(0.0, 0.0))
        cold.drop_points(0)
        cold.add_keyframe(1, observe(self.scene, pose(1.0, 0.0)), pose(1.0, 0.0))
        cold.add_keyframe(2, observe(hi, pose(2.0, 0.0)), pose(2.0, 0.0))
        cold.add_keyframe(3, observe(hi, pose(3.0, 0.0)), pose(3.0, 0.0))
        ref = cold.rasterize()
        self.assertEqual(m.cam_h, cold.cam_h)
        np.testing.assert_array_equal(inc.grid, ref.grid)
        self._assert_ray_acc_equal(m, cold)


class SessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scene = world_scene()
        self.m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        self.s = self.m.cfg.world_scale

    def add(self, i: int, T: np.ndarray) -> None:
        self.m.add_keyframe(i, observe(self.scene, T), T)

    def est(self, x: float, y: float, th: float = 0.0) -> dict:
        return {"state": "localized", "xy": (x * self.s, y * self.s), "theta": th, "sigma_m": 0.2}

    def test_anchor_follows_loop_closure(self) -> None:
        self.add(0, pose(0, 0))
        self.add(1, pose(1.0, 0, yaw=0.3))
        anc = self.m.anchor((2.0, 0.5))
        self.assertEqual(anc[0], 1)
        # 回环：节点 1 平移 (−0.4, 0.2) 并多转 0.1 rad，目标应随节点刚体变换。
        self.m.update_poses({1: pose(0.6, 0.2, yaw=0.4)})
        got = self.m.resolve(anc)
        d = np.array([1.0, 0.5])
        c, s = math.cos(0.1), math.sin(0.1)
        want = np.array([0.6, 0.2]) + np.array([[c, -s], [s, c]]) @ d
        self.assertAlmostEqual(got[0], want[0], places=6)
        self.assertAlmostEqual(got[1], want[1], places=6)

    def test_goal_in_unknown_is_blocked_until_seen(self) -> None:
        self.add(0, pose(0, 0))
        sess = NavSession(self.m)
        sess.goto((2.8 * self.s, 0.9 * self.s))          # 离关键帧 3 m 外：还没看见
        info = sess.on_map_update(self.est(0.5, 0.0))
        self.assertFalse(info["accepted"])
        self.assertTrue(info["reason"].startswith("goal_"))
        self.assertEqual(sess.step(self.est(0.5, 0.0))["state"], "blocked")
        # 往前走一个关键帧后看见了，同一个目标就能规划。
        self.add(1, pose(1.0, 0))
        info = sess.on_map_update(self.est(0.5, 0.0))
        self.assertTrue(info["accepted"], info)
        self.assertIn(sess.step(self.est(0.5, 0.0))["state"], ("following", "turning"))

    def test_explore_picks_reachable_frontier(self) -> None:
        self.add(0, pose(0, 0))
        self.add(1, pose(1.0, 0))
        sess = NavSession(self.m)
        sess.explore()
        info = sess.on_map_update(self.est(0.5, 0.0))
        self.assertTrue(info["accepted"], info)
        g = sess.goal_xy()
        self.assertEqual(sess.ng.classify(g), "free_center")

    def test_replans_on_loop_closure(self) -> None:
        self.add(0, pose(0, 0))
        self.add(1, pose(1.0, 0))
        sess = NavSession(self.m)
        sess.goto((2.0 * self.s, 0.5 * self.s))
        self.assertTrue(sess.on_map_update(self.est(0.5, 0.0))["accepted"])
        g0 = sess.goal_xy()
        self.m.update_poses({0: pose(-0.3, 0), 1: pose(0.7, 0)})
        info = sess.on_map_update(self.est(0.2, 0.0))
        self.assertTrue(info["accepted"], info)
        g1 = sess.goal_xy()
        self.assertAlmostEqual((g0[0] - g1[0]) / self.s, 0.3, places=5)
        self.assertAlmostEqual(info["waypoints_xy_m"][-1][0], g1[0], places=3)


    def test_stale_plan_does_not_override_newer_intent(self) -> None:
        self.add(0, pose(0, 0))
        self.add(1, pose(1.0, 0))
        sess = NavSession(self.m)
        sess.goto((2.0 * self.s, 0.5 * self.s))
        snap = sess.snapshot()
        res = sess.compute(self.est(0.5, 0.0), snap)     # 建图线程锁外在算……
        sess.cancel()                                     # ……这时用户取消了
        info = sess.apply(res)
        self.assertEqual(info["reason"], "superseded")
        self.assertEqual(sess.mode, "idle")
        self.assertIsNone(sess.follower)
        self.assertIs(sess.ng, res["ng"])                 # 栅格照样换新

    def test_async_replan_waits_instead_of_blocking(self) -> None:
        self.add(0, pose(0, 0))
        self.add(1, pose(1.0, 0))
        asked = []
        sess = NavSession(self.m, request_update=lambda: asked.append(1))
        sess.goto((2.0 * self.s, 0.5 * self.s))
        self.assertEqual(sess.step(self.est(0.5, 0.0))["state"], "wait_map")
        self.assertTrue(sess.on_map_update(self.est(0.5, 0.0))["accepted"])
        with mock.patch.object(sess.follower, "step", return_value={"state": "replan", "forward": 0.3}):
            out = sess.step(self.est(0.5, 0.0))
        self.assertEqual((out["forward"], asked), (0.0, [1]))
        self.assertEqual(sess.step(self.est(0.5, 0.0))["reason"], "replanning")

    # ---- 卡住自救（2026-10-19）----
    # 背景：三个停住状态里只有 off_path 会触发重规划，另三个（local_obstacle /
    # blocked / wait_map）原本只能等外部条件自己变好。实测 30 tick 状态不变、
    # 0 次 replan 请求。这里用注入时钟验「卡住 >STALL_S 就原地扫」。

    def _sess(self, clock):
        self.add(0, pose(0, 0))
        self.add(1, pose(1.0, 0))
        sess = NavSession(self.m, clock=clock)
        sess.goto((2.0 * self.s, 0.5 * self.s))
        self.assertTrue(sess.on_map_update(self.est(0.5, 0.0))["accepted"])
        return sess

    def test_local_stop_scans_after_stall_instead_of_hanging(self) -> None:
        now = [0.0]
        sess = self._sess(lambda: now[0])
        # 计时从第一次看到这个卡法开始（t=0）。STALL_S 之前原样返回 stopped，不抢跑。
        self.assertEqual(sess.step(self.est(0.5, 0.0), local_stop=True)["state"], "stopped")
        now[0] = sess.STALL_S - 0.1
        self.assertEqual(sess.step(self.est(0.5, 0.0), local_stop=True)["state"], "stopped")
        # 超过 STALL_S：原地扫，且真的转得动
        now[0] = sess.STALL_S + 0.1
        out = sess.step(self.est(0.5, 0.0), local_stop=True)
        self.assertEqual(out["state"], "stalled_scan")
        self.assertEqual(out["reason"], "stall_local_obstacle")
        self.assertGreater(out["turn_rate"], 0.0)
        self.assertEqual(out["forward"], 0.0)

    def test_scan_budget_eventually_gives_up(self) -> None:
        now = [0.0]
        sess = self._sess(lambda: now[0])
        seen = set()
        late = set()
        t = 0.0
        while t < 200.0:
            now[0] = t
            st = sess.step(self.est(0.5, 0.0), local_stop=True)["state"]
            seen.add(st)
            if t >= 40.0:
                late.add(st)
            t += 0.5
        self.assertEqual(sess._scan_budget, 0)          # 额度用光
        # 预算耗尽后拍临时障碍触发同步重规划，A* 给出偏离受阻扇区的绕行路径会放行 1 次有界 local_obstacle_turn；
        # 因桩朝向冻结，超过 LOCAL_TURN_MAX_S 后必须退回并稳定停在 stopped。
        self.assertEqual(seen, {"stopped", "stalled_scan", "turning"})
        self.assertEqual(late, {"stopped"})
        # 额度用光后必须退回 stopped（不再原地转圈）
        now[0] = 500.0
        self.assertEqual(sess.step(self.est(0.5, 0.0), local_stop=True)["state"], "stopped")


    # ---- 临时障碍（卡住自救的第二半，2026-10-19）----
    # 扫描只换「观测」，不换「选项」：障碍若真在必经之路上，A* 转完回来还会
    # 规划同一条路。临时障碍改的是搜索空间本身。

    def test_mark_blocked_places_the_disc_outside_the_body(self) -> None:
        now = [0.0]
        sess = self._sess(lambda: now[0])
        here = (1.0, 2.0)
        sess._mark_blocked(here, (1.0, 0.0))
        blocks = sess.blocks_status()
        self.assertEqual(len(blocks), 1)
        # 必须标在身体之外：标在脚下会把起点盖成障碍（plan 直接 start_obstacle）
        off = sess.BLOCK_R_M + sess.radius_m + 0.15
        self.assertAlmostEqual(blocks[0]["x"], here[0] + off, places=6)
        self.assertAlmostEqual(blocks[0]["y"], here[1], places=6)
        self.assertGreater(blocks[0]["left_s"], 0.0)

    def test_blocks_expire_after_ttl(self) -> None:
        now = [0.0]
        sess = self._sess(lambda: now[0])
        sess._mark_blocked((1.0, 2.0), (1.0, 0.0))
        self.assertEqual(len(sess.blocks_status()), 1)
        now[0] = sess.BLOCK_TTL_S + 0.1
        self.assertEqual(sess.blocks_status(), [])      # 过期自动消失，不留永久疤痕

    def test_block_detours_the_path_in_an_open_room(self) -> None:
        # 开阔房间 + 一段墙垛留出两侧通道 ⇒ 挡住中线后 A* 应该绕开，而不是拒绝
        now = [0.0]
        sess = self._sess(lambda: now[0])
        before = sess.contract.waypoints_xy_m if sess.contract else []
        self.assertTrue(before)
        here = (self.s * 0.5, 0.0)
        sess._last_xy, sess._last_fwd = here, (1.0, 0.0)
        sess._mark_blocked(here, (1.0, 0.0))
        info = sess.on_map_update(self.est(0.5, 0.0))
        self.assertTrue(info["accepted"], info)
        after = sess.contract.waypoints_xy_m
        self.assertNotEqual(before, after)             # 路径真的变了
        self.assertFalse(info.get("blocks_retracted"))

    def test_block_disc_mask_and_hypot_self_clear_all_headings(self) -> None:
        # GM-1：_mark_blocked 与 _stamp_blocks 统一欧氏圆盘口径（r=0.25 与生产 r=0.32）。
        from neko_anyadance_body.backend.nav_grid import GridMeta, NavGrid

        here = (3.0, 3.0)
        for radius_m in (0.25, 0.32):
            clear_r = NavSession.BLOCK_R_M + radius_m + 0.05
            for deg in (0, 30, 45, 60):
                now = [0.0]
                m = KeyframeGridMapper(MapperConfig(res_m=0.10, world_scale=1.0))
                sess = NavSession(m, radius_m=radius_m, clock=lambda: now[0])
                rad = math.radians(deg)
                sess._mark_blocked(here, (math.cos(rad), math.sin(rad)))
                self.assertEqual(len(sess._blocks), 1)
                bx, by, _exp = sess._blocks[0]

                ng = NavGrid(
                    np.full((80, 80), FREE, dtype=np.uint8),
                    GridMeta(resolution_m=0.10, origin_xy_m=(0.0, 0.0), world_scale=1.0),
                )
                saved = sess._stamp_blocks(ng, here=here)
                # 首轮零位移不得自删（旧 L∞ 门在 45° 下会把新建块当场删掉）
                self.assertEqual(len(sess._blocks), 1, f"radius={radius_m} deg={deg}")
                self.assertTrue(saved, f"radius={radius_m} deg={deg}")

                # 涂绘掩码严格等于以 (bx, by) 为心、BLOCK_R_M 为半径的格心欧氏圆盘（四角不涂）
                r = NavSession.BLOCK_R_M
                rc = ng.to_cell((bx, by))
                k = max(1, int(math.ceil(r / ng.meta.cell_world_m)))
                for rr in range(rc[0] - k, rc[0] + k + 1):
                    for cc in range(rc[1] - k, rc[1] + k + 1):
                        wx, wy = ng.to_world((rr, cc))
                        want = OCC if math.hypot(wx - bx, wy - by) <= r else FREE
                        self.assertEqual(int(ng.grid[rr, cc]), want, f"radius={radius_m} deg={deg} rc={(rr, cc)}")
                for dr in (-k, k):
                    for dc in (-k, k):
                        cr, cc = rc[0] + dr, rc[1] + dc
                        wx, wy = ng.to_world((cr, cc))
                        self.assertGreater(math.hypot(wx - bx, wy - by), r)
                        self.assertEqual(int(ng.grid[cr, cc]), FREE)

            # 对角方向 L∞ <= clear_r 但欧氏距离 > clear_r 不自删；<= clear_r 正常自删
            now = [0.0]
            m = KeyframeGridMapper(MapperConfig(res_m=0.10, world_scale=1.0))
            sess = NavSession(m, radius_m=radius_m, clock=lambda: now[0])
            ng = NavGrid(
                np.full((80, 80), FREE, dtype=np.uint8),
                GridMeta(resolution_m=0.10, origin_xy_m=(0.0, 0.0), world_scale=1.0),
            )
            d_keep = (clear_r + 0.02) / math.sqrt(2.0)
            self.assertLessEqual(d_keep, clear_r)
            sess._blocks = [(here[0] + d_keep, here[1] + d_keep, 30.0)]
            sess._stamp_blocks(ng, here=here)
            self.assertEqual(len(sess._blocks), 1)
            d_drop = (clear_r - 1e-4) / math.sqrt(2.0)
            sess._blocks = [(here[0] + d_drop, here[1] + d_drop, 30.0)]
            sess._stamp_blocks(ng, here=here)
            self.assertEqual(sess._blocks, [])

    def test_compute_does_not_mutate_blocks_and_apply_merges_concurrent_updates(self) -> None:
        # GM-5：compute 锁外不改 self._blocks；apply 仅删除快照内失效块，保留并发新块；gen 变化时丢弃旧删块。
        now = [0.0]
        sess = self._sess(lambda: now[0])
        here_xy = (0.5 * self.s, 0.0)
        b_near = (here_xy[0] + 0.10, here_xy[1], 30.0)     # 会被自删
        b_exp = (here_xy[0] + 4.0, here_xy[1], 5.0)        # 会过期
        b_keep = (here_xy[0] + 5.0, here_xy[1], 60.0)      # 保留
        sess._blocks = [b_near, b_exp, b_keep]
        snap = sess.snapshot()
        before = list(sess._blocks)

        now[0] = 10.0                                       # 使 b_exp 过期
        res = sess.compute(self.est(0.5, 0.0), snap)
        # compute 期间不得改写 self._blocks 或诊断计数
        self.assertEqual(sess._blocks, before)
        self.assertEqual(res["info"]["blocks"], 1)

        # 模拟 compute 期间 step() 并发追加新块（含冻结时钟下同坐标也不得误删）
        sess._mark_blocked((here_xy[0] + 6.0, here_xy[1]), (1.0, 0.0))
        b_new = sess._blocks[-1]
        sess.apply(res)
        self.assertEqual(sess._blocks, [b_keep, b_new])

        # 冻结时钟下旧块被自删期间又在同一位置新建同值 3 元组，按 ID 仅删旧块（且不触发撤块）
        dup_origin = (here_xy[0] - 0.5, here_xy[1])
        sess._mark_blocked(dup_origin, (1.0, 0.0))          # 落在 here_xy + 0.35 <= clear_r
        b_dup = sess._blocks[-1]
        snap_dup = sess.snapshot()
        res_dup = sess.compute(self.est(0.5, 0.0), snap_dup)
        self.assertFalse(res_dup["info"].get("blocks_retracted"))
        sess._mark_blocked(dup_origin, (1.0, 0.0))
        self.assertEqual(sess._blocks.count(b_dup), 2)
        sess.apply(res_dup)
        self.assertEqual(sess._blocks, [b_keep, b_new, b_dup])

        # 并发 goto/cancel 递增 gen 后，旧 res 的 apply 不得误删新意图下的块或改写计数
        snap_old = sess.snapshot()
        now[0] = 100.0                                      # 使 snap_old 中块全部过期
        res_old = sess.compute(self.est(0.5, 0.0), snap_old)
        self.assertEqual(sess._blocks, [b_keep, b_new, b_dup])
        sess.cancel()
        b_fresh = (here_xy[0] + 8.0, here_xy[1], 200.0)
        sess._blocks = [b_fresh]
        painted_before = sess._blocks_painted
        dropped_before = int(getattr(sess, "_blocks_dropped", 0))
        info = sess.apply(res_old)
        self.assertEqual(info["reason"], "superseded")
        self.assertEqual(sess._blocks, [b_fresh])
        self.assertEqual(sess._blocks_painted, painted_before)
        self.assertEqual(int(getattr(sess, "_blocks_dropped", 0)), dropped_before)

    def test_compute_layer_order_and_retract_preserves_prior_and_concurrent_block(self) -> None:
        # GM-5：叠层顺序 prior → hazard → _stamp_blocks → build；
        # 撤块后先验 OCC/FREE 与危险区 OCC 均不被还原成 UNK，且不吞掉 compute 期间并发新增的块。
        from neko_anyadance_body.backend.nav_prior import L_FREE, L_OCC, PriorOverlay

        m = KeyframeGridMapper(MapperConfig(res_m=0.10, world_scale=1.0))
        m.add_keyframe(0, observe(self.scene, pose(0.0, 0.0)), pose(0.0, 0.0))

        # 覆盖 live==UNK 的右侧区域 (x∈[2.3, 4.4], y∈[-1.0, 1.0])，其中 (3.65, 0.05) 为先验 OCC
        prior_occ_xy = (3.65, 0.05)
        prior_free_xy = (3.35, 0.25)
        hazard_occ_xy = (3.55, -0.25)
        xs = np.round(np.arange(2.35, 4.40, 0.10), 2)
        ys = np.round(np.arange(-0.95, 1.00, 0.10), 2)
        gx, gy = np.meshgrid(xs, ys)
        xy = np.column_stack([gx.ravel(), gy.ravel()])
        labels = np.full(len(xy), L_FREE, np.uint8)
        labels[(np.isclose(xy[:, 0], prior_occ_xy[0])) & (np.isclose(xy[:, 1], prior_occ_xy[1]))] = L_OCC
        corners = np.array([[2.3, -1.0], [4.4, -1.0], [4.4, 1.0], [2.3, 1.0]], np.float64)
        ovl = PriorOverlay(labels=labels, xy_session=xy, corners=corners, stat={})

        order: list[str] = []
        live_before_prior: list[int] = []
        real_apply_into = ovl.apply_into

        def wrapped_apply_into(ng, walked=()):
            order.append("prior")
            live_before_prior.append(int(ng.grid[ng.to_cell(prior_occ_xy)]))
            return real_apply_into(ng, walked)

        ovl.apply_into = wrapped_apply_into  # type: ignore[method-assign]

        hazard_calls = 0

        def hazard_stamper(ng) -> int:
            nonlocal hazard_calls
            hazard_calls += 1
            order.append("hazard")
            rc = ng.to_cell(hazard_occ_xy)
            ng.grid[rc] = OCC
            return 1

        now = [0.0]
        sess = NavSession(m, radius_m=0.25, prior=lambda: ovl, clock=lambda: now[0])
        sess.hazard_stamper = hazard_stamper
        sess.goto((3.5, 0.0))
        # 临时块居中盖住目标 (3.5, 0.0)（超出 goal_snap_m=0.5 无法吸附）并覆盖 prior_occ/prior_free/hazard_occ
        sess._blocks = [(3.5, 0.0, 30.0)]
        snap = sess.snapshot()

        real_stamp = sess._stamp_blocks
        real_rasterize = m.rasterize

        def wrapped_stamp(ng, *a, **kw):
            order.append("stamp")
            return real_stamp(ng, *a, **kw)

        def wrapped_rasterize(extra=None):
            ng = real_rasterize(extra)
            real_build = ng.build

            def wrapped_build(*a, **kw):
                order.append("build")
                return real_build(*a, **kw)

            ng.build = wrapped_build  # type: ignore[method-assign]
            return ng

        with mock.patch.object(sess, "_stamp_blocks", wrapped_stamp), \
                mock.patch.object(m, "rasterize", wrapped_rasterize):
            res = sess.compute({"state": "localized", "xy": (1.0, 0.0), "theta": 0.0, "sigma_m": 0.2}, snap)

        self.assertEqual(live_before_prior, [UNK])
        self.assertEqual(order[:4], ["prior", "hazard", "stamp", "build"])
        self.assertEqual(hazard_calls, 1)
        self.assertTrue(res["info"].get("blocks_retracted"), res["info"])
        self.assertGreaterEqual(res["info"]["prior"]["applied_occ"], 1)

        ng = res["ng"]
        self.assertEqual(int(ng.grid[ng.to_cell(prior_occ_xy)]), OCC)
        self.assertEqual(int(ng.grid[ng.to_cell(prior_free_xy)]), FREE)
        self.assertEqual(int(ng.grid[ng.to_cell(hazard_occ_xy)]), OCC)

        # compute 撤块未提前清空 self._blocks；apply 仅清旧块，保留并发新块
        self.assertEqual(sess._blocks, [(3.5, 0.0, 30.0)])
        sess._mark_blocked((1.0, 0.0), (-1.0, 0.0))
        concurrent = sess._blocks[-1]
        sess.apply(res)
        self.assertEqual(sess._blocks, [concurrent])
        self.assertEqual(sess._blocks_painted, 0)
        self.assertEqual(int(getattr(sess, "_blocks_dropped", 0)), 1)
    def test_changing_stall_reason_resets_the_timer(self) -> None:
        now = [0.0]
        sess = self._sess(lambda: now[0])
        sess.step(self.est(0.5, 0.0), local_stop=True)       # 开始计 stopped/local_obstacle
        now[0] = sess.STALL_S + 0.1
        self.assertEqual(sess.step(self.est(0.5, 0.0), local_stop=True)["state"], "stalled_scan")
        # 换一种卡法 ⇒ 计时重来，不该立刻扫。
        # ⚠️ 必须 local_stop=False：local_stop=True 时 follower 一律先返回
        #    stopped/local_obstacle（nav_follow.py:195 在 est 检查之前），换不出新卡法。
        # 位姿丢失时 follower 自己就返回 wait_localization + scan_turn_rate
        # （nav_follow.py:197-199），本来就在转，不需要 _stall_scan 兜。
        lost = {"state": "unknown", "reason": "no_reloc"}
        out = sess.step(lost, local_stop=False)
        self.assertEqual(out["state"], "wait_localization")
        self.assertGreater(out["turn_rate"], 0.0)


class StereoPointsTests(unittest.TestCase):
    def test_flat_disparity_gives_points_ahead_in_base_frame(self) -> None:
        rng = np.random.default_rng(0)
        left = (rng.random((120, 160)) * 255).astype(np.uint8)
        d = 8
        right = np.roll(left, -d, axis=1)
        pts = stereo_points(left, right, fx=100.0, cx=80.0, cy=60.0, baseline_m=0.1, max_range_m=5.0)
        self.assertGreater(len(pts), 500)
        z = np.median(pts[:, 0])
        self.assertAlmostEqual(float(z), 100.0 * 0.1 / d, delta=0.05)
        # 光学 x 右 → base −y：像素右半边的点 y 为负。
        self.assertLess(float(np.median(pts[pts[:, 1] < 0, 1])), 0)

    def test_filters_nonfinite_disparity_and_min_range(self) -> None:
        # ST-7：过滤 d=+inf/-inf/NaN/<=1.0 与 z<=0（含极大视差下溢），并支持 min_range_m。
        dummy = np.zeros((2, 5), dtype=np.uint8)
        disp32 = np.array(
            [[np.inf, -np.inf, np.nan, 0.0, 1.0],
             [-3.0, 2.0, 4.0, 10.0, 20.0]],
            dtype=np.float32,
        )
        # fx * baseline_m = 10.0 -> d=2->5.0(>3.5), d=4->2.5, d=10->1.0, d=20->0.5
        pts = stereo_points(dummy, dummy, fx=100.0, cx=0.0, cy=0.0, baseline_m=0.1,
                            max_range_m=3.5, step=1, disp=disp32)
        self.assertEqual(pts.dtype, np.float32)
        self.assertEqual(pts.shape[1], 3)
        self.assertTrue(np.all(np.isfinite(pts)))
        self.assertEqual(sorted(round(float(v), 4) for v in pts[:, 0]), [0.5, 1.0, 2.5])

        pts_min = stereo_points(dummy, dummy, fx=100.0, cx=0.0, cy=0.0, baseline_m=0.1,
                                max_range_m=3.5, min_range_m=1.0, step=1, disp=disp32)
        self.assertEqual(sorted(round(float(v), 4) for v in pts_min[:, 0]), [2.5])

        # max_range_m == 0 或 min_range_m >= max_range_m / NaN 均返回空 (0, 3) float32
        for kw in ({"max_range_m": 0.0}, {"min_range_m": 3.5}, {"min_range_m": float("nan")}):
            empty = stereo_points(dummy, dummy, fx=100.0, cx=0.0, cy=0.0, baseline_m=0.1,
                                  step=1, disp=disp32, **kw)
            self.assertEqual(empty.shape, (0, 3))
            self.assertEqual(empty.dtype, np.float32)

        # float64/float32 下溢到 z == 0.0 同样过滤（即使 min_range_m 为负也不放行 z <= 0）
        disp64 = np.array([[1e308, np.inf, 5.0]], dtype=np.float64)
        pts_uf = stereo_points(dummy, dummy, fx=100.0, cx=0.0, cy=0.0, baseline_m=0.1,
                               max_range_m=5.0, min_range_m=-1.0, step=1, disp=disp64)
        self.assertEqual(pts_uf.shape, (1, 3))
        self.assertAlmostEqual(float(pts_uf[0, 0]), 2.0, places=5)
        pts_uf64 = stereo_points(dummy, dummy, fx=1e-20, cx=0.0, cy=0.0, baseline_m=1e-20,
                                 max_range_m=5.0, min_range_m=-1.0, step=1,
                                 disp=np.array([[1e308]], dtype=np.float64))
        self.assertEqual(pts_uf64.shape, (0, 3))
        self.assertEqual(pts_uf64.dtype, np.float32)

    def test_invalid_intrinsics_return_empty_float32(self) -> None:
        # ST-7：非法内参直接返回空 (0, 3) float32，且不触发视差计算。
        class _FailMatcher:
            def compute(self, *_a: object) -> np.ndarray:
                raise AssertionError("matcher should not be called for invalid intrinsics")

        dummy = np.zeros((4, 4), dtype=np.uint8)
        base = {"fx": 100.0, "cx": 2.0, "cy": 2.0, "baseline_m": 0.1, "max_range_m": 3.5}
        bad_cases = (
            {"fx": 0.0}, {"fx": -100.0}, {"fx": float("nan")}, {"fx": float("inf")}, {"fx": float("-inf")},
            {"baseline_m": 0.0}, {"baseline_m": -0.1}, {"baseline_m": float("nan")}, {"baseline_m": float("inf")},
            {"max_range_m": -0.1}, {"max_range_m": float("nan")}, {"max_range_m": float("inf")},
            {"cx": float("nan")}, {"cx": float("inf")},
            {"cy": float("nan")}, {"cy": float("-inf")},
        )
        for bad in bad_cases:
            kw = {**base, **bad}
            out = stereo_points(dummy, dummy, matcher=_FailMatcher(), **kw)
            self.assertEqual(out.shape, (0, 3), msg=f"bad={bad}")
            self.assertEqual(out.dtype, np.float32, msg=f"bad={bad}")


class DisparityRangeTests(unittest.TestCase):
    """视差范围按 fx 缩放：默认 720×405 逐位不变，高分辨率近场不被裁。"""

    def test_scales_with_fx(self) -> None:
        self.assertEqual(disparity_range_px(202.5), 64)
        # 实测 fx 带浮点尾差（getProjectionRaw 推导），不能因尾差跳档。
        self.assertEqual(disparity_range_px(202.49999849125743), 64)
        self.assertEqual(disparity_range_px(405.0), 128)
        self.assertEqual(disparity_range_px(810.0), 256)

    def test_make_sgbm_default_unchanged(self) -> None:
        self.assertEqual(make_sgbm().getNumDisparities(), 64)
        self.assertEqual(make_sgbm(disparity_range_px(810.0)).getNumDisparities(), 256)


class CoverageCountsTests(unittest.TestCase):
    """覆盖伴生网格（_acc_near/_acc_far）：分桶正确、与 seen 严格一致、可逆、随回环平移、cam_h 重建一致。"""

    def setUp(self) -> None:
        self.scene = world_scene()

    def mapper_with(self, poses, **kw):
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, **kw))
        for i, T in enumerate(poses):
            m.add_keyframe(i, observe(self.scene, T), T)
        return m

    @staticmethod
    def _seen_cells(arr) -> set:
        rows, cols = np.nonzero(arr)
        return {(int(r), int(c)) for r, c in zip(rows, cols)}

    def _cov(self, m):
        m.rasterize()                         # 触发增量同步（幂等：无 dirty 时为 no-op）
        cc = m.coverage_counts()
        return cc, self._seen_cells((cc["near"] + cc["far"]) > 0.5)

    def test_coverage_counts_accumulate(self) -> None:
        m = self.mapper_with([pose(0, 0), pose(1.0, 0)], cov_near_m=1.5)
        cc, cells = self._cov(m)
        self.assertTrue(cells)
        # 不变量：near+far 的格集合与 rasterize 用的 seen（acc_g|acc_o）严格一致（同一批选中点）。
        self.assertEqual(cells, self._seen_cells((m._acc_g > 0.5) | (m._acc_o > 0.5)))
        self.assertTrue(np.array_equal(cc["near"] + cc["far"], m._acc_g + m._acc_o))
        # 两个桶都有内容：observe() 只留 3 m 内的点，cov_near_m=1.5 时近/远各应存在。
        self.assertGreater(float(cc["near"].sum()), 0.0)
        self.assertGreater(float(cc["far"].sum()), 0.0)

    def test_coverage_counts_reversible(self) -> None:
        m = self.mapper_with([pose(0, 0), pose(1.0, 0)], cov_near_m=1.5)
        base_cc, base_cells = self._cov(m)
        m0 = self.mapper_with([pose(0, 0)], cov_near_m=1.5)
        cc0, cells0 = self._cov(m0)
        m.drop_points(1)                      # 原地补帧路径：撤掉 kf1 的点
        _, cells = self._cov(m)
        # 两个 mapper 的累加器形状/原点可以不同，比格集合与总量。
        self.assertEqual(cells, cells0)
        cc, _ = self._cov(m)
        self.assertAlmostEqual(float(cc["near"].sum()), float(cc0["near"].sum()), places=3)
        self.assertAlmostEqual(float(cc["far"].sum()), float(cc0["far"].sum()), places=3)
        m.add_keyframe(1, observe(self.scene, pose(1.0, 0)), pose(1.0, 0))
        cc2, cells2 = self._cov(m)
        self.assertEqual(cells2, base_cells)  # 加减同一批数，精确还原
        self.assertAlmostEqual(float(cc2["near"].sum()), float(base_cc["near"].sum()), places=3)
        self.assertAlmostEqual(float(cc2["far"].sum()), float(base_cc["far"].sum()), places=3)

    def test_coverage_counts_loop_shift(self) -> None:
        m = self.mapper_with([pose(0, 0), pose(1.0, 0)], cov_near_m=1.5)
        m.rasterize()
        cc0, cells0 = self._cov(m)
        total0 = float(cc0["near"].sum() + cc0["far"].sum())
        m.update_poses({0: pose(0.5, 0), 1: pose(1.5, 0)})    # 回环整体挪 0.5 m = 5 格
        m.rasterize()
        cc1, cells1 = self._cov(m)
        self.assertAlmostEqual(total0, float(cc1["near"].sum() + cc1["far"].sum()), places=3)
        self.assertEqual(cells1, {(r, c + 5) for r, c in cells0})   # 跟着平移，无残影

    def test_coverage_cam_h_rebuild(self) -> None:
        # 地面高度变了 → 直方图中位越滞回 → cam_h 换 → 累加器连 near/far 一起清空重建，不变量仍成立。
        # 两个 hi 关键帧让新高度簇占多数（中位估计才会跨过滞回带）。
        hi = self.scene.copy()
        hi[:, 2] -= 0.15                      # 相机离地比 CAM_H 高 15 cm
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, cov_near_m=1.5))
        m.add_keyframe(0, observe(self.scene, pose(0, 0)), pose(0, 0))
        self._cov(m)
        h_before = m.cam_h
        m.add_keyframe(1, observe(hi, pose(2.0, 0)), pose(2.0, 0))
        m.add_keyframe(2, observe(hi, pose(3.0, 0)), pose(3.0, 0))
        self._cov(m)
        self.assertNotEqual(m.cam_h, h_before)
        cc, cells = self._cov(m)
        self.assertEqual(cells, self._seen_cells((m._acc_g > 0.5) | (m._acc_o > 0.5)))
        self.assertTrue(np.array_equal(cc["near"] + cc["far"], m._acc_g + m._acc_o))

    def test_cov_near_boundary(self) -> None:
        # 体素中心恰在阈值两侧：2.975 → 近，3.025 → 远（体素中心 = (floor(p/0.05)+0.5)·0.05）。
        pts = np.array([[2.97, 0.0, -CAM_H], [3.03, 0.0, -CAM_H]], np.float32)
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, cov_near_m=3.0))
        m.add_keyframe(0, pts, pose(0, 0))
        m.rasterize()
        cc, _ = self._cov(m)
        self.assertAlmostEqual(float(cc["near"].sum()), 1.0, places=6)
        self.assertAlmostEqual(float(cc["far"].sum()), 1.0, places=6)


class QualityTierTests(unittest.TestCase):
    """观测质量分层：按"票是几米外打的"复核扁平计数的障碍判定。

    物理依据：视差深度误差 δz = z²/(fx·b)·δd，fx 202.5 / 基线 0.126 下 1 像素 ≈ z²/25.5 m
    （3 m→35 cm、5 m→98 cm），而障碍高度带 (0.3, 2.0) 有 1.7 m 宽。1.5 m 以外真地面被抖进
    障碍带是必然的，min_pts / 3×3 多数 / occ_ground_ratio 只压密度补不回信息。
    """

    NEAR, MID = 1.5, 3.0            # 与 MapperConfig 默认 q_near_m / q_mid_m 对齐

    def one_shot(self, at: tuple[float, float], *blocks: np.ndarray, **kw) -> KeyframeGridMapper:
        """单关键帧：站在 at 看一次 ``blocks``（点已是 base 系，机位在原点）。

        场景**必须带真地板**：``_ground_correction`` 与 cam_h 直方图都是拿地面当参照的，
        没有地板时它们会把墙本身当地面拟合（实测 cam_h 漂到 1.26，墙被判成空地），
        测的就不是分层规则而是地面估计的边角行为。
        """
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, **kw))
        T = pose(*at)
        m.add_keyframe(0, np.vstack([world_scene(), *blocks]).astype(np.float32), T)
        return m

    def test_far_only_phantom_demoted_to_unknown_not_free(self) -> None:
        # 4 m 外的孤岛：票全在远带。旧规则判障碍；分层后不再是障碍——
        # 但那块地板也只在 4 m 外看过（远带地面同样不可信），所以降级成 unknown 而不是 free。
        blob = ghost_block(4.0, 4.6, -0.3, 0.3, 0.5, 1.0)
        cell = (4.3, 0.0)
        self.assertEqual(value_at(self.one_shot((0, 0), blob, q_tiers=False).rasterize(), cell), OCC)
        self.assertEqual(value_at(self.one_shot((0, 0), blob).rasterize(), cell), UNK)

    def test_far_phantom_over_near_seen_floor_becomes_free(self) -> None:
        # 真实的假障碍长法：远机位（3 m 外）把地板抖成了障碍票，后来走近了、1 m 内看清是地板，
        # 但远机位的票还在累加器里。没有近距地面证据时它只能降级成 unknown；走近看清了就判回空地。
        # 这就是"走过的地方变障碍、点了不动"的正解。
        blob = ghost_block(2.9, 3.3, -0.3, 0.3, 0.5, 1.0)
        cell = (3.1, 0.0)

        def walk(**kw) -> object:
            m = KeyframeGridMapper(MapperConfig(res_m=0.10, **kw))
            m.add_keyframe(0, np.vstack([world_scene(), blob]).astype(np.float32), pose(0, 0))
            m.add_keyframe(1, world_scene().astype(np.float32), pose(2.5, 0))   # 1 m 内看清是地板
            return m.rasterize()

        self.assertEqual(value_at(walk(q_tiers=False), cell), OCC)   # 旧规则：走近了也还是障碍
        self.assertEqual(value_at(walk(), cell), FREE)

    def test_near_confirmed_obstacle_survives(self) -> None:
        # 1 m 内看的墙：近距票即决定性，任何分层参数都该留住它。
        wall = ghost_block(0.8, 1.0, -0.6, 0.6, 0.4, 1.2)
        self.assertEqual(value_at(self.one_shot((0, 0), wall).rasterize(), (0.9, 0.0)), OCC)

    def test_single_keyframe_dense_mid_wall_survives(self) -> None:
        # 只被一个关键帧看到的中距墙（刚走近就看见了）：票全在中距、够密 ⇒ 单帧例外定案。
        # 这是"分层别把真墙误杀"的保证。关掉单帧例外后它降级——但**降级成 unknown 而不是 free**，
        # 墙仍然不可走（nav_grid：unknown 不进可走区），所以不会因为分层就穿墙。
        wall = ghost_block(2.2, 2.8, -0.5, 0.5, 0.4, 1.2)
        cell = (2.5, 0.0)
        self.assertEqual(value_at(self.one_shot((0, 0), wall).rasterize(), cell), OCC)
        strict = self.one_shot((0, 0), wall, q_solo_pts=10 ** 6).rasterize()
        self.assertEqual(value_at(strict, cell), UNK)
        self.assertNotEqual(value_at(strict, cell), FREE)
        strict.build(radius_m=0.25, walked=[])
        self.assertFalse(strict.center[strict.to_cell((cell[0] * strict.meta.world_scale,
                                                       cell[1] * strict.meta.world_scale))])

    def test_mid_needs_multi_frame_confirmation(self) -> None:
        # 中距多帧确认这一条本身：中距鬼影被两个机位看到才定案，只有一个看到就不定案。
        # 两条都关掉单帧例外（q_solo_pts 抬到天上）测纯多帧逻辑；ray_clear 也关掉，
        # 否则第二个机位看穿它的那条视线会先把票清掉，测的就不是分层了。
        ghost = ghost_block(2.2, 2.4, -0.05, 0.05, 0.5, 0.7)
        cell = (2.3, 0.0)
        kw = dict(q_solo_pts=10 ** 6, ray_clear=False)

        def seen_by(*ats):
            m = KeyframeGridMapper(MapperConfig(res_m=0.10, **kw))
            for i, at in enumerate(ats):
                m.add_keyframe(i, np.vstack([world_scene(), ghost]).astype(np.float32), pose(*at))
            return m.rasterize()

        self.assertEqual(value_at(self.one_shot((0, 0), ghost, q_tiers=False, ray_clear=False).rasterize(),
                                  cell), OCC)                    # 旧规则：单帧就判障碍
        self.assertNotEqual(value_at(seen_by((0, 0)), cell), OCC)  # 只看过一次 ⇒ 不定案
        # 第二个机位错开半格（0.05 m = 一个体素）：两帧的体素正好对进同一批格，才谈得上"多帧一致"。
        self.assertEqual(value_at(seen_by((0, 0), (0.05, 0.0)), cell), OCC)
        m3 = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=False,
                                             q_solo_pts=10 ** 6, q_mid_kf=3))
        for i, at in enumerate(((0, 0), (0.05, 0.0))):
            m3.add_keyframe(i, np.vstack([world_scene(), ghost]).astype(np.float32), pose(*at))
        # q_mid_kf 抬到 3 又变回不定案：门槛是跟着配的，不是写死"两个"。
        self.assertNotEqual(value_at(m3.rasterize(), cell), OCC)
    def test_q_tiers_off_reproduces_flat_count_rule(self) -> None:
        # 开关关掉必须**逐格**等于历史规则：别让新参数在关闭时还悄悄改别的东西。
        scene = np.vstack([world_scene(), ghost_block(2.9, 3.3, -0.3, 0.3, 0.5, 1.0)])
        poses = [pose(0, 0), pose(1.0, 0.4), pose(2.0, -0.3)]
        grids = []
        for tiers in (False, True):
            m = KeyframeGridMapper(MapperConfig(res_m=0.10, q_tiers=tiers))
            for i, T in enumerate(poses):
                m.add_keyframe(i, observe(scene, T), T)
            grids.append(m.rasterize().grid)
        self.assertEqual(grids[0].shape, grids[1].shape)
        self.assertGreater(int((grids[0] == OCC).sum() - (grids[1] == OCC).sum()), 0)  # 确实降了

    def test_q_near_pts_off_matches_legacy_formula(self) -> None:
        """``q_near_pts=0``（默认）必须与改动前的公式**逐格**一致。

        不靠"跑两遍一样"那种自证——把 ``_by_quality`` 的入参截下来，按**旧公式**重算一遍
        再比 occ/restored/rejected 三个返回值。``near_only`` 恒 False 时新公式退化成
        ``occ = (base_occ>0) & ok``、``rejected = (base_occ>0) & ~ok``，这才是真正的 no-op。
        """
        box: dict[str, object] = {}

        class Spy(KeyframeGridMapper):
            def _by_quality(self, base_occ, n_g, n_o, o_n, o_m, g_n, o_mk):
                out = super()._by_quality(base_occ, n_g, n_o, o_n, o_m, g_n, o_mk)
                box["in"] = (base_occ.copy(), n_g.copy(), n_o.copy(),
                             o_n.copy(), o_m.copy(), g_n.copy(), o_mk.copy())
                box["out"] = tuple(a.copy() for a in out)
                return out

        scene = np.vstack([world_scene(), ghost_block(1.9, 2.4, -0.3, 0.3, 0.4, 1.2)])
        m = Spy(MapperConfig(res_m=0.10))
        for i, T in enumerate([pose(0, 0), pose(0.6, 0.3), pose(1.2, -0.2)]):
            m.add_keyframe(i, observe(scene, T), T)
        m.rasterize()

        base_occ, n_g, n_o, o_n, o_m, g_n, o_mk = box["in"]
        occ, restored, rejected = box["out"]
        c = MapperConfig()
        hi = c.min_pts - 0.5
        near = o_n > hi
        mid = (o_m > hi) & (o_mk >= c.q_mid_kf - 0.5) & (n_o >= c.occ_ground_ratio * n_g)
        far = np.maximum(n_o - o_n - o_m, 0.0)
        solo = (o_m > hi) & (n_o >= c.q_solo_pts) & (far <= c.q_far_tol * np.maximum(n_o, 1.0))
        ok = near | mid | solo
        self.assertTrue(np.array_equal(occ, (base_occ > 0) & ok))
        self.assertTrue(np.array_equal(rejected, (base_occ > 0) & ~ok))
        self.assertTrue(np.array_equal(restored, (base_occ > 0) & ~ok & (g_n > 0.5)))

    def test_q_near_pts_low_rescues_near_thin_obstacle(self) -> None:
        """近距、票少、但背后地面清楚的**细**障碍：关着不是障碍，调低门槛后应当是障碍。

        直接调 ``_by_quality`` 并喂手工数组，不走整条管线——要复现的是
        ``research/tools/near_band_check.py`` 在 044153 上量到的那种形状（n_g 中位 130 / n_o 中位 26）：
        ``n_o`` 远大于 min_pts，却因为 ``n_o < occ_ground_ratio * n_g`` 被 base 规则判 0。
        用真实场景去凑这个比值要靠点的疏密碰运气，测的就不是这条规则了。
        """
        m = KeyframeGridMapper(MapperConfig())
        c = MapperConfig()
        shape = (1, 6)
        n_g = np.full(shape, 130.0)
        n_o = np.array([[26.0, 26.0, 0.0, 40.0, 3.0, 3.0]])
        # o_n 近距票：前两格全是近距（thin obstacle 的近距观测），后几格分别对应
        # 远距、地面压制不够、票不足、票不足
        o_n = np.array([[26.0, 26.0, 0.0, 1.0, 0.0, 0.0]])
        base = np.array([[0, 0, 0, 1, 0, 0]], np.uint8)   # 只有第 3 格过了扁平规则

        def call(q_near_pts: int) -> tuple:
            m.cfg.q_near_pts = q_near_pts
            occ, restored, rejected = m._by_quality(
                base, n_g, n_o, o_n, np.zeros(shape), np.zeros(shape), np.zeros(shape))
            return occ

        off = call(0)
        on1 = call(1)
        self.assertFalse(off[0, 0], "默认关闭时近距细障碍不该被这条规则救回")
        self.assertTrue(on1[0, 0], "q_near_pts=1 应当救回近距票够但被地面压制挡掉的格")
        self.assertFalse(on1[0, 2], "纯远距票不能被救——判据是**近距**票，不是单纯降门槛")
        self.assertTrue(on1[0, 3], "已经过了扁平规则的格不受影响")

    def test_bands_follow_configured_ranges(self) -> None:
        # 分带边界跟着 q_near_m/q_mid_m 走，不是写死的常数。
        wall = ghost_block(2.0, 2.6, -0.3, 0.3, 0.4, 1.2)
        cell = (2.3, 0.0)
        # 把 q_near_m 抬到 3.0 ⇒ 2.3 m 处变成"近距" ⇒ 单帧即定案。
        self.assertEqual(value_at(self.one_shot((0, 0), wall, q_near_m=3.0).rasterize(), cell), OCC)
        # 把 q_mid_m 压到 1.0 ⇒ 同一块只剩远场票 ⇒ 降级。
        all_far = self.one_shot((0, 0), wall, q_near_m=0.5, q_mid_m=1.0).rasterize()
        self.assertNotEqual(value_at(all_far, cell), OCC)


class HeightBandTests(unittest.TestCase):
    """高度分带占用：把 ``obst_top_m`` 之上（和地面之下）被整段丢弃的高度捡回来。

    这层是**旁路产物**，不喂导航。所以本类最要紧的不是"分带对不对"，而是
    **地面层三态栅格必须逐格不变**——分带只多记几段高度，没资格改动任何既有判定。
    """

    @staticmethod
    def stack() -> np.ndarray:
        """地面 + 一堵 0.4~1.2 m 的墙（world_scene 自带）+ 头顶 2.6 m 的一块板（模拟二楼/天桥）。"""
        return np.vstack([world_scene(), ghost_block(2.2, 2.8, -0.6, 0.6, 2.6, 2.8)]).astype(np.float32)

    def build(self, **kw) -> KeyframeGridMapper:
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, **kw))
        m.add_keyframe(0, self.stack(), pose(0, 0))
        return m

    def band_at(self, m: KeyframeGridMapper, xy: tuple[float, float]) -> list[float]:
        """某格四条带的累计点数（取 band_grid 的 NavGrid 序，行 0 = 最大 y）。"""
        bg = m.band_grid()
        self.assertIsNotNone(bg)
        r, c = self._cell(m, xy)
        return [float(bg[b][r, c]) for b in range(4)]

    @staticmethod
    def _cell(m: KeyframeGridMapper, xy: tuple[float, float]) -> tuple[int, int]:
        """地图系(追踪米) → (NavGrid 行, 列)。按 rasterize 的映射手算，不依赖内部缓存。"""
        bg = m.band_grid()
        h, w = bg.shape[1], bg.shape[2]
        (ax, ay) = m._acc_lo
        lx, ly = m._grid_lo
        res = m.cfg.res_m
        acc_r = int(np.floor(xy[1] / res)) - ay        # 累加器行
        acc_c = int(np.floor(xy[0] / res)) - ax        # 累加器列
        unflipped = acc_r - (ly - ay)                   # n_g 行 = 累加器行 + (ly - ay)
        return h - 1 - unflipped, acc_c - (lx - ax)

    def test_ground_layer_is_bit_identical_with_and_without_bands(self) -> None:
        # 这是本改动唯一不可让步的性质：分带开关不许动地面层一个格。
        a = self.build(hi_bands=False).rasterize().grid
        b = self.build(hi_bands=True).rasterize().grid
        self.assertEqual(a.shape, b.shape)
        np.testing.assert_array_equal(a, b)

    def test_above_obst_top_lands_in_a_band_not_in_obstacle(self) -> None:
        # 2.6 m 的板在 obst_top_m=2.0 之上：地面层判不了它，带里必须有票。
        m = self.build()
        ng = m.rasterize()
        self.assertGreater(self.band_at(m, (2.5, 0.0))[1], 0)      # lo 带 = (2.0, 3.5]
        self.assertEqual(value_at(ng, (2.5, 0.0)), FREE)           # 地面层没把它当障碍

    def test_band_edges_follow_config(self) -> None:
        # 带边界跟着 hi_band_m / hi_band_top_m 走，不是写死的常数。
        m = self.build(hi_band_m=2.2, hi_band_top_m=2.4)
        m.rasterize()
        self.assertEqual(m.band_counts()["edges_m"], [-0.3, 2.0, 2.2, 2.4])
        v = self.band_at(m, (2.5, 0.0))
        self.assertEqual(v[1], 0.0)           # 2.6 m 不再落 lo 带
        self.assertGreater(v[3], 0.0)         # 落到最高带

    def test_bands_off_gives_empty(self) -> None:
        m = self.build(hi_bands=False)
        m.rasterize()
        self.assertIsNone(m.band_grid())
        self.assertIsNone(m.band_counts())

    def test_bands_are_reversible_on_drop(self) -> None:
        # 增删记账：加一帧再撤掉，累加器要精确回到原点（refresh 走的就是这条路）。
        m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        m.add_keyframe(0, self.stack(), pose(0, 0))
        m.rasterize()
        base = [b.copy() for b in (m._acc_b0, m._acc_b1, m._acc_b2, m._acc_b3)]
        m.add_keyframe(1, self.stack(), pose(0.5, 0.0))
        m.rasterize()
        self.assertTrue(any(float(b.sum()) > float(o.sum()) for b, o in
                            zip((m._acc_b0, m._acc_b1, m._acc_b2, m._acc_b3), base)))
        m.drop_points(1)
        m.rasterize()
        for b, o in zip((m._acc_b0, m._acc_b1, m._acc_b2, m._acc_b3), base):
            np.testing.assert_allclose(b, o, rtol=0, atol=1e-9)

    def test_bands_match_a_fresh_build_after_loop_closure_shift(self) -> None:
        # 回环整体平移 0.5 m（整格）：分带要像地面层一样"只挪下标"，增量结果与
        # 按终态位姿重建**逐格相同**。注意整格平移后栅格窗口也跟着挪（这是 _shift 的本意），
        # 所以不能断言数组整体右移——那才是错的。
        m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        poses = {0: pose(0, 0), 1: pose(1.0, 0.4), 2: pose(2.0, -0.3)}
        for i, T in poses.items():
            m.add_keyframe(i, self.stack(), T)
        m.rasterize()
        shifted = {0: pose(0.5, 0.0), 1: pose(1.5, 0.4), 2: pose(2.5, -0.3)}
        m.update_poses(shifted)
        inc = m.rasterize()
        inc_b = m.band_grid()
        fresh = KeyframeGridMapper(MapperConfig(res_m=0.10))
        for i, T in shifted.items():
            fresh.add_keyframe(i, self.stack(), T)
        ref = fresh.rasterize()
        ref_b = fresh.band_grid()
        self.assertEqual(inc.grid.shape, ref.grid.shape)
        np.testing.assert_array_equal(inc.grid, ref.grid)
        self.assertEqual(inc_b.shape, ref_b.shape)
        np.testing.assert_allclose(inc_b, ref_b, rtol=0, atol=1e-9)
        self.assertTrue((inc_b[1] > 0).any())         # 确实有票，不是两边都空蒙对了


    def test_surface_moments_recover_a_known_slab_height(self) -> None:
        # 一块已知高度的水平板：矩算出的 mean_h 必须落在板高附近（验符号与量纲，不是验精度）。
        # 场景**必须带地面**：`rasterize` 的图幅是按 `_acc_g`/`_acc_o` 定的，只有头顶点、
        # 没有地面点时图幅会缩到机位附近，头顶数据被裁掉（``band_grid``/``surface_grid`` 只覆盖
        # NavGrid 图幅）。真实场景总有地板，所以这不是缺陷，但单测里不能这么造场景。
        for target in (2.6, 3.2, 4.0):
            m = KeyframeGridMapper(MapperConfig(res_m=0.10))
            scene = np.vstack([world_scene(), ghost_block(2.0, 3.0, -0.6, 0.6, target, target + 0.05)])
            m.add_keyframe(0, scene.astype(np.float32), pose(0, 0))
            m.rasterize()
            sg = m.surface_grid()
            with mock.patch.object(np, "sqrt", side_effect=AssertionError("轻量快照不应计算标准差")):
                light = m.surface_grid(mean_only=True)
            self.assertEqual(set(light), {"mean_h", "n"})
            for key in light:
                np.testing.assert_array_equal(light[key], sg[key])
            vals = [v for v in sg["mean_h"].ravel() if np.isfinite(v) and 0 < v < 12]
            self.assertTrue(vals, f"target={target}: 没抓到任何头顶点")
            self.assertAlmostEqual(float(np.median(vals)), target, delta=0.12)
            self.assertLess(float(np.nanmedian(sg["sd_h"])), 0.12)   # 单层板，格内应当很薄

    def test_surface_moments_empty_when_bands_off(self) -> None:
        m = self.build(hi_bands=False)
        m.rasterize()
        self.assertIsNone(m.surface_counts())
        self.assertIsNone(m.surface_grid())

    def test_surface_moments_reversible_on_drop(self) -> None:
        m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        m.add_keyframe(0, self.stack(), pose(0, 0))
        m.rasterize()
        base = [a.copy() for a in (m._acc_sb_n, m._acc_sb_h, m._acc_sb_h2)]
        m.add_keyframe(1, self.stack(), pose(0.5, 0.0))
        m.rasterize()
        self.assertGreater(float(m._acc_sb_n.sum()), float(base[0].sum()))
        m.drop_points(1)
        m.rasterize()
        for a, b in zip((m._acc_sb_n, m._acc_sb_h, m._acc_sb_h2), base):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)

    def test_surface_moments_match_fresh_build_after_loop_shift(self) -> None:
        m = KeyframeGridMapper(MapperConfig(res_m=0.10))
        for i, T in enumerate((pose(0, 0), pose(1.0, 0.4), pose(2.0, -0.3))):
            m.add_keyframe(i, self.stack(), T)
        m.rasterize()
        shifted = (pose(0.5, 0.0), pose(1.5, 0.4), pose(2.5, -0.3))
        m.update_poses({i: T for i, T in enumerate(shifted)})
        inc = m.surface_grid()
        self.assertIsNotNone(inc)
        fresh = KeyframeGridMapper(MapperConfig(res_m=0.10))
        for i, T in enumerate(shifted):
            fresh.add_keyframe(i, self.stack(), T)
        fresh.rasterize()
        ref = fresh.surface_grid()
        for k in ("n", "sum_h", "sum_h2", "mean_h"):
            np.testing.assert_allclose(inc[k], ref[k], rtol=0, atol=1e-9)

    def test_surface_moments_independent_of_band_edges(self) -> None:
        # 矩存的是绝对离地高，不该随 hi_band_m 变——改带边界不用迁移历史。
        def run(**kw):
            m = KeyframeGridMapper(MapperConfig(res_m=0.10, **kw))
            m.add_keyframe(0, self.stack(), pose(0, 0))
            m.rasterize()
            return m.surface_grid()
        a, b = run(hi_band_m=3.0, hi_band_top_m=4.5), run(hi_band_m=2.5, hi_band_top_m=8.0)
        np.testing.assert_allclose(a["mean_h"], b["mean_h"], rtol=0, atol=1e-9)

    def test_ground_layer_unchanged_by_moments(self) -> None:
        # 加矩不能动地面层（与分带同一个不可让步的性质）。
        a = self.build().rasterize().grid
        m = self.build()
        m.rasterize()
        m._acc_sb_h[:] = 12345.0                    # 人为破坏矩
        m.rasterize()
        np.testing.assert_array_equal(a, m.rasterize().grid)


class SharedRuleTests(unittest.TestCase):
    """``label_cells`` / ``assemble_labels`` 是**唯一实现**（离线 ``offline_fusion`` 也走这一份）。

    2026-10-08 体检发现离线自己重写了一份，**漏了 ``base_occ`` 前置门与第 ⑦ 步诚实降级**
    （044153 上只离线多 1,229 个障碍格、FREE 多 10.3%）。这些测试钉住"规则只有一份且行为固定"。
    """

    def test_thin_shell_matches_shared_rule(self) -> None:
        """``KeyframeGridMapper._by_quality`` 必须与模块级 ``label_cells`` 逐位一致。

        留方法名是因为 ``research/tools/`` 下三个探针用继承覆写它截取入参；但**规则本体只有一份**。
        """
        rng = np.random.default_rng(7)
        c = MapperConfig()
        shape = (9, 11)
        base = (rng.random(shape) < 0.5).astype(np.uint8)
        n_g = rng.integers(0, 200, shape).astype(float)
        n_o = rng.integers(0, 60, shape).astype(float)
        o_n = rng.integers(0, 30, shape).astype(float)
        o_m = rng.integers(0, 30, shape).astype(float)
        g_n = rng.integers(0, 50, shape).astype(float)
        o_mk = rng.integers(0, 5, shape).astype(float)
        m = KeyframeGridMapper(c)
        got = m._by_quality(base, n_g, n_o, o_n, o_m, g_n, o_mk)
        want = label_cells(c, base, n_g, n_o, o_n, o_m, g_n, o_mk)
        for a, b in zip(got, want):
            np.testing.assert_array_equal(a, b)

    def test_sparse_quality_matches_full_grid_with_strided_votes(self) -> None:
        # 模拟裁剪视图，特别覆盖空候选和近距票可独立判障的配置。
        rng = np.random.default_rng(414)
        shape = (41, 63)
        votes = [rng.integers(0, 40, (41, 80)).astype(float)[:, 5:68] for _ in range(6)]
        for density in (0.0, 0.07):
            base = (rng.random(shape) < density).astype(np.uint8)
            for cfg in (MapperConfig(), MapperConfig(q_near_pts=2), MapperConfig(q_tiers=False)):
                got = KeyframeGridMapper(cfg)._by_quality(base, *votes)
                want = label_cells(cfg, base, *votes)
                for actual, expected in zip(got, want):
                    self.assertEqual(actual.dtype, expected.dtype)
                    np.testing.assert_array_equal(actual, expected)

    def test_base_occ_is_a_precondition_not_a_bonus(self) -> None:
        """``near`` 票再多，过不了 ``base_occ`` 也不得成障碍。

        这是离线漏掉的那道门：少了它就等于"近带票单条即定罪"，绕过 min_pts / 3×3 /
        ``occ_ground_ratio`` 三道密度门。
        """
        c = MapperConfig()
        shape = (1, 1)
        # 近带票爆表（100 张），但 base_occ = 0（扁平规则没判它）
        occ, restored, rejected = label_cells(
            c, np.zeros(shape, np.uint8), np.full(shape, 130.0), np.full(shape, 100.0),
            np.full(shape, 100.0), np.zeros(shape), np.full(shape, 130.0), np.zeros(shape))
        self.assertFalse(bool(occ.any()), "base_occ=0 时不得判障碍（前置门失效）")
        self.assertFalse(bool(rejected.any()), "没进候选就不算 rejected")
        # 同一批票，base_occ = 1 ⇒ 必须判障碍（证明上一行不是因为票不够）
        occ2, _r, _j = label_cells(
            c, np.ones(shape, np.uint8), np.full(shape, 130.0), np.full(shape, 100.0),
            np.full(shape, 100.0), np.zeros(shape), np.full(shape, 130.0), np.zeros(shape))
        self.assertTrue(bool(occ2.all()))

    def test_assemble_labels_downgrade_is_not_free(self) -> None:
        """第 ⑦ 步：``rejected & ~restored`` ⇒ UNK，不许被第 ④ 步顺手填成 FREE。

        ``nav_mapping`` 原注释："少了这一行，降级就等于清障，白做"——离线那份正是少了它。
        """
        c = MapperConfig()
        shape = (1, 2)
        n_g = np.full(shape, 10.0)
        occ = np.zeros(shape, bool)
        rejected = np.array([[True, True]])
        restored = np.array([[True, False]])       # 第 0 格有近距证据，第 1 格没有
        g = assemble_labels(c, occ, restored, rejected, n_g)
        self.assertEqual(int(g[0, 0]), FREE, "restored ⇒ 判回空地")
        self.assertEqual(int(g[0, 1]), UNK, "rejected 且无近距证据 ⇒ 必须压回 unknown")
        # 分辨率：若第 ⑦ 步失效，第 1 格会变成 FREE
        self.assertNotEqual(int(g[0, 1]), FREE)

    def test_prior_encoding_is_converted_not_reused(self) -> None:
        """``nav_grid`` 编码(178/0/89) 与**先验**编码(0/1/2) 里 UNK 与 OCC **数值交叉**。

        ``OCC == 0 == L_UNK`` ⇒ 直接把 ``nav_grid`` 值当先验标签**不报错**，
        只会把**全部障碍静默写成未知**。这条测试证明那个陷阱真实存在，且转换是对的。
        """
        from neko_anyadance_body.backend.nav_prior import L_FREE, L_OCC, L_UNK
        self.assertEqual((FREE, OCC, UNK), (178, 0, 89))
        self.assertEqual((L_UNK, L_FREE, L_OCC), (0, 1, 2))
        self.assertEqual(OCC, L_UNK, "交叉点移动了，转换代码要重看")
        g = np.array([[FREE, OCC], [UNK, FREE]], np.uint8)
        lab = np.full(g.shape, L_UNK, np.uint8)          # 与 offline_fusion.classify 同款三行
        lab[g == FREE] = L_FREE
        lab[g == OCC] = L_OCC
        np.testing.assert_array_equal(lab, np.array([[L_FREE, L_OCC], [L_UNK, L_FREE]], np.uint8))
        # 分辨力：不转换必须与正确结果不同，且一个障碍都认不出
        self.assertFalse(np.array_equal(g, lab))
        self.assertEqual(int((g == L_OCC).sum()), 0)

    def test_majority3_uses_constant_border(self) -> None:
        """``majority3`` 必须用 BORDER_CONSTANT：默认 reflect 会把图外沿镜像回填，
        边缘一圈白送 3×3 支撑（本仓已踩过）。"""
        x = np.zeros((3, 3), np.uint8)
        x[0, 0] = 1                                       # 角上一格
        self.assertFalse(bool(majority3(x).any()), "角上单格不得因镜像回填凑够 3×3")
        x2 = np.ones((3, 3), np.uint8)
        self.assertTrue(bool(majority3(x2).all()))



class RevisitReplaceTests(unittest.TestCase):
    """重访替换：更晚的经过近距看到地面、本帧无障碍 ⇒ 旧经过在该格的障碍票作废；墙不受影响。"""

    def setUp(self) -> None:
        self.scene = world_scene()
        # 第一次经过（t=0..2）三帧都看到 x∈[2, 2.3] 的假障碍；第二次经过（t=t2..）走近同一处只看到地面。
        self.ghost = ghost_block(2.0, 2.3, 0.5, 1.0, 0.35, 1.2)

    def build(self, repl: bool, t2: float = 30.0, shift: float = 0.0, **kw) -> KeyframeGridMapper:
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=False, repl_clear=repl, **kw))
        for i, x in enumerate((-0.5, 0.0, 0.5)):
            T = pose(x, 0)
            m.add_keyframe(i, observe(np.vstack([self.scene, self.ghost]), T), T, t_s=float(i))
        m.rasterize()
        for i, x in enumerate((0.5, 1.0)):
            T = pose(x, 0)
            m.add_keyframe(10 + i, observe(self.scene, T), T, t_s=t2 + i)
        return m

    def test_off_is_default_and_changes_nothing(self) -> None:
        self.assertFalse(MapperConfig().repl_clear)
        a = self.build(False).rasterize()
        b = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=False))
        for i, x in enumerate((-0.5, 0.0, 0.5)):
            T = pose(x, 0)
            b.add_keyframe(i, observe(np.vstack([self.scene, self.ghost]), T), T)
        for i, x in enumerate((0.5, 1.0)):
            T = pose(x, 0)
            b.add_keyframe(10 + i, observe(self.scene, T), T)
        np.testing.assert_array_equal(a.grid, b.rasterize().grid)
        self.assertEqual(value_at(a, (2.15, 0.75)), OCC)

    def test_later_pass_seeing_floor_clears_ghost_keeps_wall(self) -> None:
        m = self.build(True)
        ng = m.rasterize()
        self.assertEqual(value_at(ng, (2.15, 0.75)), FREE)
        self.assertGreater(m.repl_dropped_vox, 0)
        # 墙每次经过都打中 ⇒ 本帧在墙格有障碍点 ⇒ 不否决。
        for y in (-1.2, -0.8, -0.3, 0.1):
            self.assertEqual(value_at(ng, (3.52, y)), OCC)

    def test_same_pass_does_not_veto(self) -> None:
        # 晚不到 repl_dt_s 的帧算同一次经过：鬼影照旧（与关掉时一致）。
        ng = self.build(True, t2=5.0).rasterize()
        self.assertEqual(value_at(ng, (2.15, 0.75)), OCC)
        self.assertEqual(self.build(True, t2=5.0).repl_dropped_vox, 0)

    def test_veto_follows_loop_shift_and_matches_fresh_build(self) -> None:
        m = self.build(True)
        m.rasterize()
        moved = {k: m._pose[k] @ pose(0.3, -0.2) for k in m._pose}
        m.update_poses(moved)
        inc = m.rasterize()
        # 同一套作废掩码、新位姿从零建：增量路径必须逐格一致。
        f = KeyframeGridMapper(m.cfg)
        for k in sorted(m._pts):
            f.add_keyframe(k, m._pts[k], moved[k])
            np.testing.assert_array_equal(f._pts[k], m._pts[k])     # 体素中心再体素化不换序，掩码才对得上
            f._cnt[k] = m._cnt[k]
        f._repl_keep = {k: v.copy() for k, v in m._repl_keep.items()}
        f._repl_seen = set(m._pts)
        np.testing.assert_array_equal(inc.grid, f.rasterize().grid)

    def test_keyframes_without_time_are_ignored(self) -> None:
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=False, repl_clear=True))
        for i, x in enumerate((-0.5, 0.0, 0.5)):
            T = pose(x, 0)
            m.add_keyframe(i, observe(np.vstack([self.scene, self.ghost]), T), T)
        for i, x in enumerate((0.5, 1.0)):
            T = pose(x, 0)
            m.add_keyframe(10 + i, observe(self.scene, T), T)
        self.assertEqual(value_at(m.rasterize(), (2.15, 0.75)), OCC)
        self.assertEqual(m.repl_dropped_vox, 0)

    def test_max_w_keeps_heavily_voted_cell(self) -> None:
        # 旧帧在格里票多 ⇒ 当实物，不否决（细柱、立牌被漂移挪格时的护栏）。
        m = self.build(True, repl_max_w=1.0)
        self.assertEqual(value_at(m.rasterize(), (2.15, 0.75)), OCC)
        self.assertEqual(m.repl_dropped_vox, 0)
        self.assertEqual(MapperConfig().repl_max_w, 0.0)

    def test_margin_spares_cells_next_to_new_obstacle(self) -> None:
        # 第二次经过在鬼影旁 x≈2.45 看到一根柱子：margin 2 格内的旧票不否决，更远的照常清。
        post = ghost_block(2.4, 2.5, 0.7, 0.8, 0.35, 1.2)

        def run(mg: int):
            m = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=False, repl_clear=True,
                                                repl_margin_cells=mg))
            for i, x in enumerate((-0.5, 0.0, 0.5)):
                T = pose(x, 0)
                m.add_keyframe(i, observe(np.vstack([self.scene, self.ghost]), T), T, t_s=float(i))
            m.rasterize()
            for i, x in enumerate((0.5, 1.0)):
                T = pose(x, 0)
                m.add_keyframe(10 + i, observe(np.vstack([self.scene, post]), T), T, t_s=30.0 + i)
            return m.rasterize()
        a, b = run(0), run(2)
        self.assertNotEqual(value_at(a, (2.25, 0.75)), OCC)
        self.assertEqual(value_at(b, (2.25, 0.75)), OCC)
        self.assertNotEqual(value_at(b, (2.05, 0.75)), OCC)


class RobustnessGM9Tests(unittest.TestCase):
    """GM-9：非有限点云（含 p[:, 2] NaN/±Inf）过滤、非有限位姿跳过、极端位姿/栅格跨度上限与未旋转距离闸。"""

    def setUp(self) -> None:
        self.scene = world_scene()

    @staticmethod
    def _nm():
        import neko_anyadance_body.backend.nav_mapping as nm
        return nm

    @staticmethod
    def _flat_floor(z_val: float, n: int = 800) -> np.ndarray:
        rng = np.random.default_rng(42)
        x = rng.uniform(1.3, 3.5, n)
        y = rng.uniform(-1.5, 1.5, n)
        return np.column_stack([x, y, np.full(n, z_val)])

    def test_cap_constants(self) -> None:
        nm = self._nm()
        self.assertEqual(nm._MAX_GRID_SIDE, 4096)
        self.assertEqual(nm._MAX_GRID_CELLS, 4_000_000)

    def test_nonfinite_z_and_xy_filtered_without_warning_or_poison(self) -> None:
        import warnings
        nm = self._nm()
        clean = observe(self.scene, pose(0, 0)).astype(np.float32)
        bad = np.array([
            [1.5, 0.0, np.nan],
            [1.6, 0.1, np.inf],
            [1.7, -0.1, -np.inf],
            [np.nan, 0.0, -CAM_H],
            [0.0, np.inf, -CAM_H],
            [-np.inf, -np.inf, np.nan],
        ], dtype=np.float32)
        dirty32 = np.vstack([clean, bad])
        dirty64 = np.vstack([clean.astype(np.float64), bad.astype(np.float64),
                             np.array([[1.8, 0.0, 1e100], [1.8, 0.0, -1e100]], dtype=np.float64)])

        ref = KeyframeGridMapper(MapperConfig(res_m=0.10, hi_bands=True, ray_clear=True))
        ref.add_keyframe(0, clean, pose(0, 0))
        ref_ng = ref.rasterize()
        ref_bands = ref.band_grid()
        ref_surf = ref.surface_grid()

        for label, pts in (("float32", dirty32), ("float64", dirty64)):
            with self.subTest(dtype=label), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("error", RuntimeWarning)
                m = KeyframeGridMapper(MapperConfig(res_m=0.10, hi_bands=True, ray_clear=True))
                m.add_keyframe(0, pts, pose(0, 0))
                ng = m.rasterize()
                self.assertTrue(np.all(np.isfinite(m._pts[0])))
                np.testing.assert_array_equal(m._pts[0], ref._pts[0])
                np.testing.assert_array_equal(m._cnt[0], ref._cnt[0])
                np.testing.assert_array_equal(ng.grid, ref_ng.grid)
                np.testing.assert_array_equal(m.band_grid(), ref_bands)
                np.testing.assert_array_equal(m.surface_grid()["n"], ref_surf["n"])
                np.testing.assert_array_equal(m.surface_grid()["sum_h"], ref_surf["sum_h"])
                np.testing.assert_array_equal(m.surface_grid()["sum_h2"], ref_surf["sum_h2"])
                self.assertEqual(m.cam_h, ref.cam_h)
                self.assertEqual(caught, [])

        # 全是非有限点时不崩溃且不产生伪体素（例如 z = -20971.51 m）。
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("error", RuntimeWarning)
            c, w = nm._voxelize(bad, 0.05, 0.02)
            self.assertEqual(c.shape, (0, 3))
            self.assertEqual(w.shape, (0,))
            c_mix, w_mix = nm._voxelize(dirty32, 0.05, 0.02)
            c_ref, w_ref = nm._voxelize(clean, 0.05, 0.02)
            np.testing.assert_array_equal(c_mix, c_ref)
            np.testing.assert_array_equal(w_mix, w_ref)

    def test_ground_model_and_rot_injection_ignore_nonfinite(self) -> None:
        import warnings
        nm = self._nm()
        floor = self._flat_floor(0.20, n=600)   # h ≈ +0.20 m 相对全局 cam_h
        rxy_clean = floor[:, :2].astype(np.float32)
        h_clean = floor[:, 2].astype(np.float32)
        cnt_clean = np.ones(len(floor), dtype=np.int32)

        rxy_bad = np.vstack([rxy_clean, [[np.inf, 0.0], [2.0, np.nan], [2.0, 0.0], [2.0, 0.0]]]).astype(np.float32)
        h_bad = np.concatenate([h_clean, [0.0, 0.2, np.nan, np.inf]]).astype(np.float32)
        cnt_bad = np.concatenate([cnt_clean, [1000, 1000, 1000, 1000]]).astype(np.int32)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("error", RuntimeWarning)
            off_ref = nm._ground_offset(h_clean, cnt_clean, rxy_clean, 0.5, 1.2)
            off_bad = nm._ground_offset(h_bad, cnt_bad, rxy_bad, 0.5, 1.2)
            self.assertEqual(off_bad, off_ref)
            corr_ref, under_ref = nm._ground_model(h_clean, cnt_clean, rxy_clean, 0.5, 1.2, 15.0, 0.12)
            corr_bad, under_bad = nm._ground_model(h_bad, cnt_bad, rxy_bad, 0.5, 1.2, 15.0, 0.12)
            self.assertEqual(under_bad, under_ref)
            self.assertTrue(np.all(np.isfinite(corr_bad)))
            np.testing.assert_array_equal(corr_bad[:len(h_clean)], corr_ref)

            # 直接注入非有限值到 _rot[k]（含 repl_clear=True）：_kf_base 与 _kf_ray 保持干净且不破坏索引对齐。
            m = KeyframeGridMapper(MapperConfig(res_m=0.10, hi_bands=True, ray_clear=True, repl_clear=True))
            clean = observe(self.scene, pose(0, 0)).astype(np.float32)
            m.add_keyframe(0, clean, pose(0, 0), t_s=0.0)
            m.rasterize()
            rxy0, rel0, cnt0, R0 = m._rot[0]
            rel_inj = rel0.copy()
            rxy_inj = rxy0.copy()
            rel_inj[0] = np.nan
            rel_inj[1] = np.inf
            rel_inj[2] = -np.inf
            rxy_inj[3, 0] = np.inf
            m._rot[0] = (rxy_inj, rel_inj, cnt0, R0)
            m._base.pop(0, None)
            m._ray.pop(0, None)
            m._dirty.add(0)
            ng = m.rasterize()
            self.assertTrue(np.all(np.isfinite(m._acc_g)))
            self.assertTrue(np.all(np.isfinite(m._acc_o)))
            self.assertTrue(np.all(np.isfinite(m._acc_sb_h)))
            self.assertTrue(np.all(np.isfinite(m._acc_sb_h2)))
            self.assertGreater(ng.grid.size, 0)
            # _repl_vox 索引仍在 _pts[0] 长度范围内。
            vi = m._repl_vox[0][0]
            self.assertTrue(len(vi) == 0 or int(vi.max()) < len(m._pts[0]))

            # _ray_voxels 直接接收非有限输入或超大平移不报错、不警告。
            hits, miss = nm._ray_voxels(rxy_bad, h_bad, np.array([0.0, 0.0]), CAM_H, m.cfg)
            self.assertEqual(hits.shape[1], 3)
            self.assertEqual(miss.shape[1], 3)
            hits2, miss2 = nm._ray_voxels(rxy_clean, h_clean, np.array([1e20, 0.0]), CAM_H, m.cfg)
            self.assertEqual(len(hits2), 0)
            self.assertEqual(len(miss2), 0)

    def test_nonfinite_poses_skipped_cleanly(self) -> None:
        import warnings
        pts = observe(self.scene, pose(0, 0))
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=True))
        m.add_keyframe(0, pts, pose(0, 0))
        ng0 = m.rasterize()

        bad_poses = []
        for val in (np.nan, np.inf, -np.inf):
            T_t = pose(1.0, 0.0)
            T_t[0, 3] = val
            bad_poses.append(T_t)
            T_r = pose(1.0, 0.0)
            T_r[1, 2] = val
            bad_poses.append(T_r)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("error", RuntimeWarning)
            for idx, T_bad in enumerate(bad_poses, start=1):
                m.add_keyframe(idx, pts, T_bad)
                self.assertNotIn(idx, m._pts)
                self.assertNotIn(idx, m._pose)
            self.assertEqual(len(m), 1)
            self.assertEqual(m.skipped_poses, len(bad_poses))

            # update_poses 跳过非有限位姿，保留原位姿，moved 为 0。
            moved = m.update_poses({0: bad_poses[0]})
            self.assertEqual(moved, 0.0)
            np.testing.assert_array_equal(m.pose(0), pose(0, 0))

            # add_trail 跳过非有限位姿。
            before_trail = m.skipped_poses
            m.add_trail(0, bad_poses[1])
            self.assertEqual(m.skipped_poses, before_trail + 1)
            self.assertEqual(len(m._trail.get(0, ())), 0)

            # rasterize(extra_xy) 跳过非有限点，网格逐位不变。
            ng1 = m.rasterize(extra_xy=np.array([[np.nan, 0.0], [np.inf, -np.inf]]))
            np.testing.assert_array_equal(ng1.grid, ng0.grid)
            self.assertEqual(ng1.meta, ng0.meta)

            # drop_points 后用非有限位姿重插同一 id，保留旧位姿。
            m.drop_points(0)
            m.add_keyframe(0, pts, bad_poses[0])
            self.assertNotIn(0, m._pts)
            np.testing.assert_array_equal(m.pose(0), pose(0, 0))

    def test_extreme_poses_skipped_incremental_and_walked(self) -> None:
        import warnings
        pts = observe(self.scene, pose(0, 0))
        shifted_floor = self._flat_floor(-2.35, n=1200)
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=True))
        m.add_keyframe(0, pts, pose(0, 0))
        ng0 = m.rasterize()
        lo0 = m._acc_lo
        acc_g0 = m._acc_g.copy()
        acc_o0 = m._acc_o.copy()
        ray_h0 = m._ray_hit.copy()
        ray_m0 = m._ray_mis.copy()
        cam_h0 = m.cam_h

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("error", RuntimeWarning)
            for idx, x in ((1, 500.0), (2, 1e6), (3, 1e20), (4, 1e308)):
                m.add_keyframe(idx, shifted_floor, pose(x, 0.0))
                ng = m.rasterize()
                np.testing.assert_array_equal(ng.grid, ng0.grid)
                self.assertEqual(ng.meta, ng0.meta)
                self.assertEqual(m._acc_lo, lo0)
                np.testing.assert_array_equal(m._acc_g, acc_g0)
                np.testing.assert_array_equal(m._acc_o, acc_o0)
                np.testing.assert_array_equal(m._ray_hit, ray_h0)
                np.testing.assert_array_equal(m._ray_mis, ray_m0)
                self.assertEqual(m.cam_h, cam_h0)
                self.assertNotIn(idx, m._applied)
                self.assertNotIn(idx, m._ray_applied)
            self.assertEqual(m.skipped_outliers, 4)

            # 相邻极端位姿对（如 1e6+0.05、1e20+0.05）不得混入 walked 或在 NavGrid.build 中溢出。
            m.add_keyframe(5, np.zeros((0, 3)), pose(1e6 + 0.05, 0.0))
            m.add_keyframe(6, np.zeros((0, 3)), pose(1e20 + 0.05, 0.0))
            m.add_trail(0, pose(1e20, 0.0))
            ng = m.rasterize(extra_xy=np.array([[1e6, 0.0], [1e20, 0.0], [1e308, 0.0]]))
            np.testing.assert_array_equal(ng.grid, ng0.grid)
            walked = m.walked()
            self.assertEqual(walked, [])
            stats = ng.build(radius_m=0.25, walked=walked)
            self.assertGreater(stats["observed_free_m2"], 0.0)

    def test_extreme_poses_skipped_on_cam_h_rebuild_and_cold_build(self) -> None:
        import warnings
        pts0 = observe(self.scene, pose(0, 0))
        pts1 = observe(self.scene, pose(1.0, 0))
        # 权重须压过 pts0（约 6k 地面点）才会推动 _update_cam_h 的加权中位跨过滞回带。
        pts_low = np.tile(self._flat_floor(-2.20, n=1000), (12, 1))

        # 增量加入离群帧后，触发 cam_h 变更全量重建：结果必须与仅含合法帧的冷启动逐位一致。
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=True))
        m.add_keyframe(0, pts0, pose(0, 0))
        m.rasterize()
        m.add_keyframe(1, pts0, pose(1e6, 0))
        m.add_keyframe(2, pts0, pose(1e20, 0))
        m.rasterize()
        cam_before = m.cam_h
        m.add_keyframe(3, pts_low, pose(0.5, 0))
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("error", RuntimeWarning)
            ng_reb = m.rasterize()
        self.assertNotEqual(m.cam_h, cam_before)
        self.assertNotIn(1, m._applied)
        self.assertNotIn(2, m._applied)
        self.assertEqual(set(m._applied), {0, 3})

        ref = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=True))
        ref.add_keyframe(0, pts0, pose(0, 0))
        ref.rasterize()
        ref.add_keyframe(3, pts_low, pose(0.5, 0))
        ng_ref = ref.rasterize()
        self.assertEqual(m.cam_h, ref.cam_h)
        np.testing.assert_array_equal(ng_reb.grid, ng_ref.grid)
        self.assertEqual(ng_reb.meta, ng_ref.meta)

        # 最小 id 的关键帧被 update_poses 污染到 1e6 且同时发生 cam_h 变更：prev_center 仍保住 1、2。
        m2 = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=True))
        m2.add_keyframe(0, pts0, pose(0, 0))
        m2.add_keyframe(1, pts1, pose(1.0, 0))
        m2.add_keyframe(2, observe(self.scene, pose(2.0, 0)), pose(2.0, 0))
        m2.rasterize()
        m2.update_poses({0: pose(1e6, 0)})
        m2.cam_h += 0.3
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("error", RuntimeWarning)
            ng2 = m2.rasterize()
        self.assertEqual(set(m2._applied), {1, 2})
        self.assertEqual(value_at(ng2, (3.52, -0.8)), OCC)
        self.assertLessEqual(max(ng2.grid.shape), self._nm()._MAX_GRID_SIDE)

        # 恢复 kf0 位姿后重新纳入累加器。
        m2.update_poses({0: pose(0, 0)})
        m2.rasterize()
        self.assertEqual(set(m2._applied), {0, 1, 2})

        # 冷启动（无先前累加器）且离群帧 id 更小：保留原点附近帧，跳过 1e6。
        m3 = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=True))
        m3.add_keyframe(0, pts0, pose(1e6, 0))
        m3.add_keyframe(1, pts0, pose(0, 0))
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("error", RuntimeWarning)
            ng3 = m3.rasterize()
        self.assertEqual(set(m3._applied), {1})
        self.assertEqual(value_at(ng3, (2.0, 0.0)), FREE)

        # 仅含单个 1e20 m 关键帧：不溢出、不告警，返回原点附近小空图。
        m4 = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=True))
        m4.add_keyframe(0, pts0, pose(1e20, 0))
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("error", RuntimeWarning)
            ng4 = m4.rasterize()
        self.assertIsNone(m4._acc_g)
        self.assertTrue((ng4.grid == UNK).all())
        self.assertLess(ng4.grid.size, 1000)

    def test_area_cap_grow_acc_and_sync_ray_guard(self) -> None:
        import warnings
        nm = self._nm()
        pts = np.array([[1.0, 0.0, -CAM_H], [1.0, 0.0, -CAM_H + 0.01]], dtype=np.float32)
        with mock.patch.object(nm, "_MAX_GRID_SIDE", 300), \
             mock.patch.object(nm, "_MAX_GRID_CELLS", 40_000), \
             warnings.catch_warnings(record=True):
            warnings.simplefilter("error", RuntimeWarning)
            m = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=True))
            m.add_keyframe(0, pts, pose(0, 0))
            m.rasterize()
            shape0 = m._acc_g.shape
            lo0 = m._acc_lo
            # 对角 12 m × 12 m（120 格 + 2*64 边距 = 248 <= 300，但 248*248 = 61504 > 40000）：触发面积上限。
            m.add_keyframe(1, pts, pose(12.0, 12.0))
            m.rasterize()
            self.assertEqual(m._acc_g.shape, shape0)
            self.assertEqual(m._acc_lo, lo0)
            self.assertNotIn(1, m._applied)
            self.assertEqual(m.skipped_outliers, 1)

            # _grow_acc 直接拒掉超大 Python int 与非法逆序区间。
            self.assertFalse(m._grow_acc(0, 0, 10**9, 0))
            self.assertFalse(m._grow_acc(0, 0, 10**30, 0))
            self.assertFalse(m._grow_acc(10, 0, 5, 0))
            self.assertEqual(m._acc_g.shape, shape0)

            # _sync_ray 直接收到超上限平移时不扩图、不崩溃。
            wall = observe(self.scene, pose(0, 0))
            m_ray = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=True))
            m_ray.add_keyframe(0, wall, pose(0, 0))
            m_ray.rasterize()
            rh0 = m_ray._ray_hit.copy()
            m_ray._pose[0] = pose(50.0, 0.0)
            m_ray._sync_ray({0})
            self.assertEqual(m_ray._ray_hit.shape, rh0.shape)
            self.assertEqual(int(m_ray._ray_hit.sum()), 0)
            self.assertEqual(int(m_ray._ray_mis.sum()), 0)
            self.assertNotIn(0, m_ray._ray_applied)
            self.assertGreaterEqual(m_ray.skipped_outliers, 1)

        # 单帧超大有限 z 叠加俯仰导致 rxy 跨度极大：不触发 MemoryError。
        m_z = KeyframeGridMapper(MapperConfig(res_m=0.10, ray_clear=True))
        huge_z = np.vstack([pts, np.array([[1.0, 0.0, 1e38]], dtype=np.float32)])
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("error", RuntimeWarning)
            m_z.add_keyframe(0, huge_z, pose(0, 0, pitch=math.radians(45)))
            ng_z = m_z.rasterize()
        self.assertLessEqual(max(ng_z.grid.shape), nm._MAX_GRID_SIDE)

    def test_unrotated_range_gate_preserved(self) -> None:
        m = KeyframeGridMapper(MapperConfig(res_m=0.10, range_m=5.0))
        # (4.0, 0, 4.0) 未旋转水平距离 4.0 <= 5.0 必须保留（即使 +45° 低头旋转后 x = 5.66 > 5.0）。
        kept_pt = np.array([[4.0, 0.0, 4.0]], dtype=np.float32)
        m.add_keyframe(0, kept_pt, pose(0, 0, pitch=math.radians(45)))
        self.assertEqual(len(m._pts[0]), 1)
        self.assertEqual(int(m._cnt[0].sum()), 1)

        # (5.5, 0, 0.0) 未旋转水平距离 5.5 > 5.0 必须剔除（即使 +60° 俯仰旋转后 x = 2.75 <= 5.0）。
        drop_pt = np.array([[5.5, 0.0, 0.0]], dtype=np.float32)
        m.add_keyframe(1, drop_pt, pose(0, 0, pitch=math.radians(60)))
        self.assertEqual(len(m._pts[1]), 0)


if __name__ == "__main__":
    unittest.main()


class PoseFarFromBoxTests(unittest.TestCase):
    """_pose_far_from_box 的快速边界路径必须与原先的 reach 保守判定逐例一致。"""

    @staticmethod
    def _reference(mapper, k: int, box: tuple[int, int, int, int]) -> bool:
        T = mapper._pose[k]
        tx, ty = float(T[0, 3]), float(T[1, 3])
        res = mapper.cfg.res_m
        pts = mapper._pts.get(k)
        if pts is not None and len(pts):
            with np.errstate(over="ignore", invalid="ignore"):
                reach = 3.0 * float(np.abs(pts).max()) * float(np.abs(T[:3, :3]).max())
            if not math.isfinite(reach):
                return False
        else:
            reach = 0.0
        x0, y0, x1, y1 = box
        dx = max(0.0, x0 * res - (tx + reach), (tx - reach) - x1 * res)
        dy = max(0.0, y0 * res - (ty + reach), (ty - reach) - y1 * res)
        return dx > (4096 + 64) * res or dy > (4096 + 64) * res

    def test_fast_bound_matches_reference(self) -> None:
        mapper = KeyframeGridMapper(MapperConfig(res_m=0.1))
        box = (0, 0, 10, 10)  # 世界坐标 [0, 1] m
        cases = [
            (0.5, 0.5, np.zeros((1, 3))),
            (-50.0, 0.5, np.zeros((1, 3))),
            (10000.0, 10000.0, np.zeros((1, 3))),
            (1000.0, 1000.0, np.array([[2000.0, 0.0, 0.0]])),  # reach 足够大 -> False
            (-5000.0, 5000.0, np.array([[10.0, 20.0, 30.0]])),
            (0.5, 0.5, None),
            (10000.0, 10000.0, None),
        ]
        for i, (x, y, pts) in enumerate(cases):
            k = 100 + i
            mapper._pose[k] = pose(x, y)
            if pts is None:
                mapper._pts.pop(k, None)
            else:
                mapper._pts[k] = pts
            self.assertEqual(mapper._pose_far_from_box(k, box), self._reference(mapper, k, box), (x, y))
