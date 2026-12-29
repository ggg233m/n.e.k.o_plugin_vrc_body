from __future__ import annotations

import math
import random
import unittest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.nav_follow import (
    FollowConfig,
    FuserConfig,
    PathFollower,
    RelocFuser,
    _compose,
    _inverse,
    wrap,
)


class Se2Tests(unittest.TestCase):
    def test_inverse_compose_identity(self):
        a = (1.2, -0.4, 2.8)
        e = _compose(a, _inverse(a))
        for v in e:
            self.assertAlmostEqual(v, 0.0, places=9)


class FuserTests(unittest.TestCase):
    ALIGN = (3.0, -1.0, math.radians(40))   # 真 odom→map

    def reloc(self, f: RelocFuser, odom, dist, noise=(0.0, 0.0, 0.0)):
        m = _compose(self.ALIGN, odom)
        m = (m[0] + noise[0], m[1] + noise[1], m[2] + noise[2])
        f.predict(odom, dist)
        return f.add_reloc(m, odom, dist)

    def test_single_reloc_does_not_localize(self):
        f = RelocFuser()
        self.assertFalse(self.reloc(f, (0, 0, 0), 0.0))
        self.assertEqual(f.estimate()["state"], "unknown")

    def test_two_agreeing_relocs_localize(self):
        f = RelocFuser()
        self.reloc(f, (0, 0, 0), 0.0, (0.1, 0, 0))
        self.assertTrue(self.reloc(f, (1, 0, 0), 1.0, (-0.1, 0.05, 0.02)))
        est = f.estimate()
        true = _compose(self.ALIGN, (1, 0, 0))
        self.assertLess(math.hypot(est["xy"][0] - true[0], est["xy"][1] - true[1]), 0.15)

    def test_disagreeing_relocs_do_not_init(self):
        f = RelocFuser()
        self.reloc(f, (0, 0, 0), 0.0, (2.0, 0, 0))
        self.assertFalse(self.reloc(f, (1, 0, 0), 1.0))

    def test_outlier_rejected_after_init(self):
        f = RelocFuser()
        self.reloc(f, (0, 0, 0), 0.0)
        self.reloc(f, (1, 0, 0), 1.0)
        before = f.estimate()["xy"]
        self.assertFalse(self.reloc(f, (1, 0, 0), 1.0, (3.0, 0, 0)))
        self.assertEqual(f.rejected, 1)
        self.assertEqual(f.estimate()["xy"], before)

    def test_sigma_grows_with_distance_without_reloc(self):
        f = RelocFuser()
        self.reloc(f, (0, 0, 0), 0.0)
        self.reloc(f, (1, 0, 0), 1.0)
        s0 = f.estimate()["sigma_m"]
        f.predict((21, 0, 0), 21.0)
        self.assertAlmostEqual(f.estimate()["sigma_m"] - s0, 0.028 * 20, places=6)

    def test_noisy_stream_converges(self):
        rnd = random.Random(1)
        f = RelocFuser(FuserConfig())
        errs = []
        for k in range(60):
            odom = (0.3 * k, 0.1 * k, 0.02 * k)
            n = (rnd.gauss(0, 0.4), rnd.gauss(0, 0.4), rnd.gauss(0, 0.04))
            if rnd.random() < 0.3:
                n = (rnd.uniform(-3, 3), rnd.uniform(-3, 3), rnd.uniform(-0.5, 0.5))
            self.reloc(f, odom, 0.32 * k, n)
            e = f.estimate()
            if e["state"] == "localized" and k > 10:
                t = _compose(self.ALIGN, odom)
                errs.append(math.hypot(e["xy"][0] - t[0], e["xy"][1] - t[1]))
        errs.sort()
        self.assertLess(errs[len(errs) // 2], 0.35)


class FollowerTests(unittest.TestCase):
    def est(self, x, y, th, sigma=0.3):
        return {"state": "localized", "xy": (x, y), "theta": th, "sigma_m": sigma}

    def test_unknown_waits_and_scans(self):
        out = PathFollower([[0, 0], [5, 0]]).step({"state": "unknown"})
        self.assertEqual(out["state"], "wait_localization")
        self.assertEqual(out["forward"], 0.0)

    def test_local_stop_overrides(self):
        out = PathFollower([[0, 0], [5, 0]]).step(self.est(0, 0, 0), local_stop=True)
        self.assertEqual((out["state"], out["forward"]), ("stopped", 0.0))

    def test_high_sigma_stops(self):
        out = PathFollower([[0, 0], [5, 0]]).step(self.est(0, 0, 0, sigma=1.2))
        self.assertEqual(out["reason"], "localization_uncertain")

    def test_turn_in_place_when_facing_away(self):
        out = PathFollower([[0, 0], [5, 0]]).step(self.est(0, 0, math.pi))
        self.assertEqual(out["state"], "turning")
        self.assertEqual(out["forward"], 0.0)

    def test_steers_back_toward_path(self):
        out = PathFollower([[0, 0], [5, 0]]).step(self.est(1.0, 0.3, 0.0))
        self.assertEqual(out["state"], "following")
        self.assertLess(out["turn_rate"], 0.0)       # 在路径左侧 → 右转（顺时针）

    def test_off_path_requests_replan(self):
        out = PathFollower([[0, 0], [5, 0]]).step(self.est(2.0, 1.0, 0.0))
        self.assertEqual(out["state"], "replan")

    def test_arrives(self):
        out = PathFollower([[0, 0], [5, 0]]).step(self.est(4.85, 0.05, 0.0))
        self.assertEqual(out["state"], "arrived")

    def test_local_goal_is_body_frame(self):
        # 沿 +x 走、朝向 +x：前视点在正前方 0.8 m，机体系应是 (0, 0.8)。
        fol = PathFollower([[0, 0], [5, 0]])
        dx, dz = fol.local_goal((0.0, 0.0), 0.0)
        self.assertAlmostEqual(dx, 0.0, places=6)
        self.assertAlmostEqual(dz, 0.8, places=6)
        # 同一位置转 90°（朝 +y）：前视点变成「右」方向，dz 归零。
        dx, dz = fol.local_goal((0.0, 0.0), math.pi / 2)
        self.assertAlmostEqual(dx, 0.8, places=6)
        self.assertAlmostEqual(dz, 0.0, places=6)

    def test_closed_loop_kinematic(self):
        path = [[0, 0], [4, 0], [4, 3], [0, 3]]
        fol = PathFollower(path, FollowConfig())
        x, y, th, dt, v = 0.0, 0.0, 0.0, 0.1, 1.0
        for _ in range(600):
            out = fol.step(self.est(x, y, th, 0.2))
            if out["state"] == "arrived":
                break
            self.assertNotIn(out["state"], ("replan", "wait_localization"))
            th = wrap(th + out["turn_rate"] * dt)
            x += out["forward"] * v * dt * math.cos(th)
            y += out["forward"] * v * dt * math.sin(th)
        self.assertEqual(out["state"], "arrived")

    def test_turn_in_place_hysteresis_prevents_50deg_chatter(self):
        # 超过 50° 进入原地转向后，必须转正到 <=22° 才切回 following，避免 50° 边界反复起停切段。
        fol = PathFollower([[0, 0], [5, 0]])
        self.assertLessEqual(fol.cfg.max_turn_rate, math.radians(65.0) + 1e-6)
        out_enter = fol.step(self.est(0, 0, math.radians(60.0)))
        self.assertEqual((out_enter["state"], out_enter["forward"]), ("turning", 0.0))
        # 仍在 45° / 30° 时保持原地转向（不立刻跳成带大转角的前进）
        for deg in (45.0, 30.0):
            out_mid = fol.step(self.est(0, 0, math.radians(deg)))
            self.assertEqual((out_mid["state"], out_mid["forward"]), ("turning", 0.0))
        # 转正到 20° <= 22° 后顺滑切入前进
        out_go = fol.step(self.est(0, 0, math.radians(20.0)))
        self.assertEqual(out_go["state"], "following")
        self.assertGreater(out_go["forward"], 0.0)

    def test_speed_scale_keeps_approach_above_vrc_deadzone_and_walk_floor(self):
        # 回归实机 verify_92 停步脚滑主因：goto_speed_scale=0.36 / explore_speed_scale=0.33 时，
        # 靠终点前（remain=0.31..0.80 m）或高 sigma 降速绝不可把 forward 压成 0.08..0.14 掉进 VRChat 死区。
        for scale in (0.36, 0.33):
            fol = PathFollower([[0, 0], [3, 0]], FollowConfig(speed_scale=scale))
            # 1) 巡航与离终点 0.50 m 均保持稳定步速，不提前压进死区触发 ARDY 假刹车
            out_far = fol.step(self.est(1.0, 0.0, 0.0, sigma=0.2))
            self.assertEqual(out_far["state"], "following")
            self.assertAlmostEqual(out_far["forward"], scale, places=6)

            out_mid = fol.step(self.est(2.50, 0.0, 0.0, sigma=0.2))
            self.assertEqual(out_mid["state"], "following")
            self.assertAlmostEqual(out_mid["forward"], scale, places=6)

            # 2) 贴近 goal_tol_m=0.30 m 边缘（remain=0.31 m）仍保持 >= 0.28（~0.80 m/s）
            out_near = fol.step(self.est(2.69, 0.0, 0.0, sigma=0.2))
            self.assertEqual(out_near["state"], "following")
            self.assertGreaterEqual(out_near["forward"], 0.28)
            self.assertLessEqual(out_near["forward"], scale + 1e-6)

            # 3) 高 sigma 降速也受 min_forward=0.28 保护，不掉成 0.4 * 0.36 = 0.144
            out_sigma = fol.step(self.est(2.69, 0.0, 0.0, sigma=0.7))
            self.assertEqual(out_sigma["state"], "following")
            self.assertAlmostEqual(out_sigma["forward"], 0.28, places=6)

        # 4) 极小 speed_scale 自身巡航封顶不被 min_forward 越界抬高
        fol_tiny = PathFollower([[0, 0], [3, 0]], FollowConfig(speed_scale=0.20))
        out_tiny = fol_tiny.step(self.est(1.0, 0.0, 0.0, sigma=0.2))
        self.assertAlmostEqual(out_tiny["forward"], 0.20, places=6)

    def test_ardy_chase_snapshot_transforms_curve_and_goal_to_body_local(self):
        # L 形左拐路径：(0,0) -> (1,0) -> (1,1.5)
        f1 = PathFollower([[0.0, 0.0], [1.0, 0.0], [1.0, 1.5]])
        f2 = PathFollower([[0.0, 0.0], [1.0, 0.0], [1.0, 1.5]])
        self.assertGreater(f2.path_id, f1.path_id)

        snap = f1.ardy_chase_snapshot((0.0, 0.0), 0.0, horizon_m=3.6, sample_step_m=0.25)
        self.assertTrue(snap["reaches_goal"])
        self.assertAlmostEqual(snap["remaining_m"], 2.5, places=2)
        # 朝 +x 时左拐目标 (1.0, 1.5) 在机体系为 forward=+1.0, right=-1.5（左负右正）
        self.assertAlmostEqual(snap["goal_local"][0], 1.0, places=5)
        self.assertAlmostEqual(snap["goal_local"][1], -1.5, places=5)
        self.assertEqual(snap["goal_xy_m"], (1.0, 1.5))
        self.assertEqual(snap["points_local"][0], (0.0, 0.0))
        self.assertAlmostEqual(snap["points_local"][-1][0], 1.0, places=5)
        self.assertAlmostEqual(snap["points_local"][-1][1], -1.5, places=5)

        # 视野小于路径长度时 reaches_goal=False，且旋转朝向 +pi/2 时右侧符号正确
        snap_short = f1.ardy_chase_snapshot((0.0, 0.0), math.pi / 2.0, horizon_m=1.0, sample_step_m=0.25)
        self.assertFalse(snap_short["reaches_goal"])
        # 朝 +y 时 (1.0, 0.0) 在正右侧 -> forward=0, right=+1.0
        self.assertAlmostEqual(snap_short["points_local"][-1][0], 0.0, places=5)
        self.assertAlmostEqual(snap_short["points_local"][-1][1], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
