from __future__ import annotations

import json
import math
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from dataclasses import fields
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import nav_online
from neko_anyadance_body.backend import config
from neko_anyadance_body.backend.nav_loop import LoopConfig
from neko_anyadance_body.backend.nav_mapping import MapperConfig
from neko_anyadance_body.backend.nav_prior import PriorConfig
from neko_anyadance_body.backend.nav_online import (DeadReckoner, HeadingTrack, KeyframePolicy,
                                                    OnlineNavConfig, OnlineNavigator, RateMeter,
                                                    SessionRecorder, check_baseline, hmd_to_base_rotation,
                                                    near_obstacle)

S = 0.755
CAM_H = 1.73


def hmd_yaw(deg: float) -> np.ndarray:
    """SteamVR 站立系（x 右 y 上 z 后）绕 +y 转 deg：从上往下看是逆时针（左转）。"""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def osc(ts: float, vx: float, vz: float) -> dict:
    return {"timestamp": ts, "velocity_x": vx, "velocity_z": vz}


class RateMeterTest(unittest.TestCase):
    """实测频率必须能看出「配置 10 Hz、跑出来 7.94 Hz」这种缺口。

    2026-10-18：`stereo_period_s = 0.1` 的门写在 `tick >= next_stereo` 上，而 tick 是位姿
    循环的实际节拍。位姿跑 15.87 Hz（tick 0.063 s）时，0.1 s 只能等到第 2 个 tick ⇒
    实际步长 0.126 s = 7.94 Hz，比配置低 21%。此前没有任何字段报过这件事。
    """

    def test_navigation_and_pacer_use_same_gap_median(self) -> None:
        from neko_anyadance_body.backend import pacing

        for meter in (RateMeter(), pacing.RateMeter()):
            for stamp in (0.0, 0.05, 0.20):
                meter.mark(stamp)
            # 两个间隔时取中间两项的平均值，不能只取较大的 150 ms。
            self.assertAlmostEqual(meter.gap_p50_s(), 0.10)
            meter.mark(0.23)
            self.assertAlmostEqual(meter.gap_p50_s(), 0.05)
        self.assertIs(RateMeter, pacing.RateMeter)

    def test_hz_and_gap_from_regular_marks(self) -> None:
        m = RateMeter(16)
        for i in range(16):
            m.mark(i * 0.063)                 # 15.87 Hz 的位姿 tick
        self.assertAlmostEqual(m.hz(), 1.0 / 0.063, places=4)
        self.assertAlmostEqual(m.gap_p50_s(), 0.063, places=6)
        self.assertEqual(m.samples(), 16)

    def test_empty_and_single_mark_are_none_not_zero(self) -> None:
        """没测到要给 None —— 报 0 会被读成「卡死」，那是另一回事。"""
        m = RateMeter(8)
        self.assertIsNone(m.hz())
        self.assertIsNone(m.gap_p50_s())
        m.mark(1.0)
        self.assertIsNone(m.hz())
        self.assertIsNone(m.gap_p50_s())        # <3 个点算不出中位间隔

    def test_window_forgets_old_marks(self) -> None:
        """只报最近 N 次：换速度档后读数要跟着变，不能被全局平均糊住。"""
        m = RateMeter(4)
        for i in range(10):
            m.mark(i * 1.0)                     # 1 Hz
        self.assertAlmostEqual(m.hz(), 1.0, places=6)
        m.mark(10.0)
        m.mark(10.5)
        m.mark(11.0)
        m.mark(11.5)                            # 后四个是 2 Hz
        self.assertAlmostEqual(m.hz(), 2.0, places=6)

    def test_quantization_step_is_visible_as_integer_ticks(self) -> None:
        """核心判据：`stereo_gap / pose_gap` ≈ 整数 ⇒ 撞在量化台阶上，不是算不过来。"""
        tick = 0.063
        pose, stereo = RateMeter(64), RateMeter(64)
        for i in range(64):
            pose.mark(i * tick)
        for j in range(32):
            stereo.mark(j * 2 * tick)           # 每 2 个 tick 才等到门
            # 注意：stereo 的 mark 时刻必须落在 pose 的 tick 网格上（它们同源）
        ticks = stereo.gap_p50_s() / pose.gap_p50_s()
        self.assertAlmostEqual(ticks, 2.0, places=6)
        self.assertLess(stereo.hz(), 1.0 / 0.1)  # 7.94 < 10（配置的目标）

    def test_non_integer_ticks_means_really_too_slow(self) -> None:
        """反例：算不过来时步长不是整数个 tick —— 判据要能区分这两种病。"""
        tick = 0.063
        pose, stereo = RateMeter(64), RateMeter(64)
        for i in range(64):
            pose.mark(i * tick)
        for j in range(20):
            stereo.mark(j * 0.235)              # 1440 那种 235 ms，非 tick 整数倍
        ticks = stereo.gap_p50_s() / pose.gap_p50_s()
        self.assertGreater(abs(ticks - round(ticks)), 0.2)


class DeadReckonerTest(unittest.TestCase):
    def test_hmd_yaw_left_is_ccw_in_base(self) -> None:
        r = hmd_to_base_rotation(hmd_yaw(90.0))
        np.testing.assert_allclose(r[:2, 0], [0.0, 1.0], atol=1e-9)   # 前方转到 +y（左）

    def test_forward_walk_output_leads_by_velocity_times_lag(self) -> None:
        dr = DeadReckoner(S, osc_lag_s=0.13)
        r = hmd_to_base_rotation(np.eye(3))
        dr.update(0.0, r, [osc(0.0, 0.0, 1.0)])
        T = dr.update(1.0, r, [osc(0.0, 0.0, 1.0)])
        self.assertAlmostEqual(T[0, 3] * S, 1.13, places=6)   # 积分 1.0 + 1 m/s × 0.13 s
        self.assertAlmostEqual(T[1, 3], 0.0, places=9)
        self.assertAlmostEqual(dr.dist_m, 1.0, places=6)      # 路程不含超前量
        self.assertEqual(dr.samples, 1)                     # 重复样本不重复计

    def test_speed_scale_scales_position_lead_and_distance(self) -> None:
        r = hmd_to_base_rotation(np.eye(3))
        dr = DeadReckoner(S, osc_lag_s=0.1, speed_scale=0.8)
        dr.update(0.0, r, [osc(0.0, 0.0, 2.0)])
        T = dr.update(1.0, r, [])
        self.assertAlmostEqual(T[0, 3] * S, 0.8 * 2.0 * 1.1, places=6)   # 积分和超前都按 0.8 缩
        self.assertAlmostEqual(dr.dist_m, 1.6, places=6)

    def test_speed_scale_default_is_1(self) -> None:
        self.assertEqual(OnlineNavConfig().osc_speed_scale, 1.0)

    def test_stereo_subprocess_default_is_on(self) -> None:
        """默认走独立推理进程：LAS2 的 torch.compile 不能跑在位姿线程所在的进程里。"""
        self.assertIs(OnlineNavConfig().stereo_subprocess, True)
        nav = config.BodyConfig.from_mapping({"navmesh": {"stereo_subprocess": False}}).navmesh
        self.assertIs(OnlineNavConfig.from_plugin(nav).stereo_subprocess, False)

    def test_speed_scale_1_is_identity(self) -> None:
        r = hmd_to_base_rotation(np.eye(3))
        a, b = DeadReckoner(S, osc_lag_s=0.1), DeadReckoner(S, osc_lag_s=0.1, speed_scale=1.0)
        for dr in (a, b):
            dr.update(0.0, r, [osc(0.0, 0.5, 1.0)])
        np.testing.assert_array_equal(a.update(1.0, r, []), b.update(1.0, r, []))

    def test_lag_compensation_survives_late_samples(self) -> None:
        # 旧实现把积分终点推到 now+lag，迟到样本又从 now+lag 起生效，两者抵消：换 lag 输出不变。
        r = hmd_to_base_rotation(np.eye(3))
        out = []
        for lag in (0.0, 0.2):
            dr = DeadReckoner(S, osc_lag_s=lag)
            dr.update(0.0, r, [osc(0.0, 0.0, 0.0)])
            dr.update(1.0, r, [osc(0.95, 0.0, 2.0)])       # 每个样本都晚 50 ms 才到
            out.append(dr.update(2.0, r, [osc(1.95, 0.0, 2.0)])[0, 3] * S)
        self.assertAlmostEqual(out[1] - out[0], 2.0 * 0.2, places=6)

    def test_stop_removes_lead(self) -> None:
        dr = DeadReckoner(S, osc_lag_s=0.2)
        r = hmd_to_base_rotation(np.eye(3))
        dr.update(0.0, r, [osc(0.0, 0.0, 1.0)])
        T = dr.update(1.0, r, [osc(1.0, 0.0, 0.0)])
        self.assertAlmostEqual(T[0, 3] * S, 1.0, places=6)

    def test_strafe_right_goes_to_negative_y(self) -> None:
        dr = DeadReckoner(S, osc_lag_s=0.0)
        r = hmd_to_base_rotation(np.eye(3))
        dr.update(0.0, r, [osc(0.0, 1.0, 0.0)])
        T = dr.update(0.5, r, [])
        self.assertAlmostEqual(T[1, 3] * S, -0.5, places=6)

    def test_heading_rotates_velocity(self) -> None:
        dr = DeadReckoner(S, osc_lag_s=0.0)
        r = hmd_to_base_rotation(hmd_yaw(90.0))
        dr.update(0.0, r, [osc(0.0, 0.0, 2.0)])
        T = dr.update(1.0, r, [])
        np.testing.assert_allclose(T[:2, 3] * S, [0.0, 2.0], atol=1e-9)

    def test_velocity_change_mid_interval_and_late_sample_ignored(self) -> None:
        dr = DeadReckoner(S, osc_lag_s=0.0)
        r = hmd_to_base_rotation(np.eye(3))
        dr.update(0.0, r, [osc(0.0, 0.0, 1.0)])
        dr.update(1.0, r, [osc(0.5, 0.0, 0.0)])            # 0.5 s 时停下
        T = dr.update(2.0, r, [osc(0.2, 0.0, 5.0)])        # 迟到样本：不回改、不生效
        self.assertAlmostEqual(T[0, 3] * S, 0.5, places=6)
        self.assertEqual(dr.samples, 2)

    def test_non_finite_velocity_skipped(self) -> None:
        dr = DeadReckoner(S, osc_lag_s=0.0)
        r = hmd_to_base_rotation(np.eye(3))
        T = dr.update(1.0, r, [osc(0.1, float("nan"), 1.0)])
        self.assertEqual(float(T[0, 3]), 0.0)
        self.assertEqual(dr.samples, 0)

    # ---- 静默封顶：人站着不动，路程不能一直涨（2026-10 现场）----
    def test_silence_stops_extrapolating_instead_of_drifting_forever(self) -> None:
        # 复现现场：最后一个速度包丢了 0 之后 OSC 彻底静默，旧实现会 0.4 m/s 永远积分下去。
        dr = DeadReckoner(S, osc_lag_s=0.0, zoh_max_s=2.5, zoh_fade_s=1.0)
        r = hmd_to_base_rotation(np.eye(3))
        dr.update(0.0, r, [osc(0.0, 0.0, 0.4)])
        dr.update(3600.0, r, [])                       # 站了一小时，一个新包都没有
        self.assertLessEqual(dr.dist_m, 0.4 * 3.5 + 1e-9)   # 满速 2.5 s + 淡出 1 s 到顶
        self.assertLess(dr.dist_m, 1.5)
        self.assertAlmostEqual(float(dr.xy[0] * S), dr.dist_m, places=9)   # 位姿不再偷偷跑
        # 丢掉的那段照实记账，不假装本来就该是 0
        self.assertAlmostEqual(dr.holdout_m + dr.dist_m, 0.4 * 3600.0, places=3)
        self.assertAlmostEqual(dr.holdout_s, 3600.0 - 3.0, places=6)

    def test_short_silence_keeps_zoh_protocol_semantics(self) -> None:
        # 真实的匀速长走每 ~0.09 s 一个包；短空档必须照旧满速外推（协议语义：静默 = 速度没变）。
        dr = DeadReckoner(S, osc_lag_s=0.0, zoh_max_s=2.5, zoh_fade_s=1.0)
        r = hmd_to_base_rotation(np.eye(3))
        dr.update(0.0, r, [osc(0.0, 0.0, 1.0)])
        dr.update(0.9, r, [])
        self.assertAlmostEqual(dr.dist_m, 0.9, places=9)
        self.assertAlmostEqual(dr.holdout_m, 0.0, places=9)

    def test_jump_gap_up_to_observed_max_is_not_truncated(self) -> None:
        # 20260929 录制里最长的"真位移"空档是 2.03 s @ 4 m/s（滞空），默认上限必须放过它。
        dr = DeadReckoner(S, osc_lag_s=0.0)
        r = hmd_to_base_rotation(np.eye(3))
        dr.update(0.0, r, [osc(0.0, 0.0, 4.0)])
        dr.update(2.03, r, [])
        self.assertAlmostEqual(dr.dist_m, 4.0 * 2.03, places=6)
        self.assertAlmostEqual(dr.holdout_m, 0.0, places=9)

    def test_new_sample_after_silence_resumes_full_speed(self) -> None:
        dr = DeadReckoner(S, osc_lag_s=0.0, zoh_max_s=2.5, zoh_fade_s=1.0)
        r = hmd_to_base_rotation(np.eye(3))
        dr.update(0.0, r, [osc(0.0, 0.0, 0.4)])
        dr.update(600.0, r, [])                       # 静默很久：已经停下积分
        before = dr.dist_m
        dr.update(600.1, r, [osc(600.1, 0.0, 0.4)])   # 又走起来了，新速度从 600.1 起生效
        self.assertAlmostEqual(dr.dist_m, before, places=9)
        dr.update(600.2, r, [])                       # 之后照旧满速积分
        self.assertAlmostEqual(dr.dist_m - before, 0.4 * 0.1, places=6)
        self.assertAlmostEqual(dr.holdout_m, 0.4 * (600.2 - 3.0 - 0.1), places=6)

    def test_zero_speed_silence_is_never_counted_as_holdout(self) -> None:
        # 停住之后的静默是真的 0×Δt，不该被算成"被丢掉的位移"（否则现场噪音淹没真信号）。
        dr = DeadReckoner(S, osc_lag_s=0.0, zoh_max_s=2.5, zoh_fade_s=1.0)
        r = hmd_to_base_rotation(np.eye(3))
        dr.update(0.0, r, [osc(0.0, 0.0, 0.0)])
        dr.update(3600.0, r, [])
        self.assertEqual(dr.holdout_s, 0.0)
        self.assertEqual(dr.holdout_m, 0.0)
        self.assertEqual(dr.dist_m, 0.0)

    def test_legit_gap_is_measured_so_the_cap_can_be_checked_in_the_field(self) -> None:
        # "恒速不发包"这个前提要能被现场读数证伪：两端都非零的静默段最长多长，直接报出来。
        dr = DeadReckoner(S, osc_lag_s=0.0, zoh_max_s=2.5, zoh_fade_s=1.0)
        r = hmd_to_base_rotation(np.eye(3))
        dr.update(0.0, r, [osc(0.0, 0.0, 1.0)])
        dr.update(0.016, r, [osc(0.016, 0.0, 1.0)])
        self.assertAlmostEqual(dr.max_legit_gap_s, 0.016, places=6)
        dr.update(2.0, r, [osc(2.0, 0.0, 0.0)])       # 停住：两端不都非零，不计入
        self.assertAlmostEqual(dr.max_legit_gap_s, 0.016, places=6)
        dr.update(5.0, r, [osc(5.0, 0.0, 1.0)])       # 3 s 的"两端非零"空档被记下
        self.assertAlmostEqual(dr.max_legit_gap_s, 3.0, places=6)

    # ---- 朝向取样：局部系速度必须乘「被测量那一刻」的朝向（见 _basis_at）----

    def test_midpoint_heading_uses_the_segment_heading_not_the_current_one(self) -> None:
        # yaw 从 0 线性转到 90°，速度恒为前进 1 m/s，积分区间 [0,1]：
        #   旧行为：整段共用 t=1 的朝向 ⇒ 位移指向 90°
        #   中点：  用 t=0.5 的朝向 ⇒ 位移指向 45°
        def psi(t: float) -> float:
            return math.radians(90.0 * t)

        r0, r1 = hmd_to_base_rotation(hmd_yaw(0.0)), hmd_to_base_rotation(hmd_yaw(90.0))
        old = DeadReckoner(S, osc_lag_s=0.0)
        old.update(0.0, r0, [osc(0.0, 0.0, 1.0)])
        T_old = old.update(1.0, r1, [])
        new = DeadReckoner(S, osc_lag_s=0.0, heading_at=psi)
        new.update(0.0, r0, [osc(0.0, 0.0, 1.0)])
        T_new = new.update(1.0, r1, [])
        self.assertAlmostEqual(math.degrees(math.atan2(T_old[1, 3], T_old[0, 3])), 90.0, places=4)
        self.assertAlmostEqual(math.degrees(math.atan2(T_new[1, 3], T_new[0, 3])), 45.0, places=4)
        self.assertAlmostEqual(float(np.hypot(*T_new[:2, 3])) * S, 1.0, places=6)   # 中点保长度
        self.assertEqual(new.heading_segments, 1)
        self.assertEqual(new.heading_fallbacks, 0)

    def test_without_heading_provider_behaviour_is_bit_identical(self) -> None:
        # 关掉取样器（dr_heading_midpoint=False / 旧调用方）必须逐位等于旧实现：
        # 不能因为新增通路悄悄改了没打开它的路径。
        r = hmd_to_base_rotation(hmd_yaw(37.0))
        a = DeadReckoner(S, osc_lag_s=0.13)
        b = DeadReckoner(S, osc_lag_s=0.13, heading_at=None)
        for dr in (a, b):
            dr.update(0.0, r, [osc(0.0, 0.4, 1.2)])
            dr.update(0.5, r, [osc(0.4, 0.0, 2.0)])
        np.testing.assert_array_equal(a.update(1.0, r, []), b.update(1.0, r, []))
        self.assertEqual((b.heading_segments, b.heading_fallbacks), (0, 0))

    def test_heading_provider_returning_none_falls_back_and_is_counted(self) -> None:
        # 位姿历史还没喂上（启动头几帧）时按当前朝向算，并如实计数 —— 接线掉了
        # 表现为 heading_segments 恒 0，而不是静默换成另一套行为。
        r = hmd_to_base_rotation(hmd_yaw(20.0))
        plain = DeadReckoner(S, osc_lag_s=0.0)
        fallback = DeadReckoner(S, osc_lag_s=0.0, heading_at=lambda t: None)
        for dr in (plain, fallback):
            dr.update(0.0, r, [osc(0.0, 0.0, 1.0)])
        np.testing.assert_array_equal(plain.update(1.0, r, []), fallback.update(1.0, r, []))
        self.assertEqual(fallback.heading_segments, 0)
        self.assertEqual(fallback.heading_fallbacks, 1)

    def test_output_lead_still_uses_the_current_heading(self) -> None:
        # 超前项 v·lag 描述的是**现在**的位置，必须用当前朝向；只有积分段用中点。
        def psi(t: float) -> float:
            return math.radians(90.0 * t)

        r0, r1 = hmd_to_base_rotation(hmd_yaw(0.0)), hmd_to_base_rotation(hmd_yaw(90.0))
        base = DeadReckoner(S, osc_lag_s=0.0, heading_at=psi)
        lead = DeadReckoner(S, osc_lag_s=0.2, heading_at=psi)
        for dr in (base, lead):
            dr.update(0.0, r0, [osc(0.0, 0.0, 1.0)])
        d = (lead.update(1.0, r1, [])[:2, 3] - base.update(1.0, r1, [])[:2, 3]) * S
        self.assertAlmostEqual(math.degrees(math.atan2(d[1], d[0])), 90.0, places=4)
        self.assertAlmostEqual(float(np.hypot(*d)), 1.0 * 0.2, places=6)


class HeadingTrackTest(unittest.TestCase):
    """朝向历史：给积分器按区间中点插值用。"""

    def test_interpolates_and_reports_span(self) -> None:
        h = HeadingTrack()
        for i, yaw in enumerate((0.0, 10.0, 20.0)):
            h.push(float(i) * 0.5, math.radians(yaw))
        self.assertAlmostEqual(math.degrees(h.at(0.25)), 5.0, places=6)
        self.assertAlmostEqual(math.degrees(h.at(0.75)), 15.0, places=6)
        self.assertAlmostEqual(h.span_s(), 1.0, places=6)

    def test_outside_the_track_returns_none(self) -> None:
        h = HeadingTrack()
        self.assertIsNone(h.at(0.0))                       # 一个点都没有
        h.push(0.0, 0.0)
        self.assertIsNone(h.at(0.0))                       # 只有一个点：插不了，别猜
        h.push(1.0, 0.1)
        self.assertIsNone(h.at(-0.5))                      # 早于起点
        self.assertIsNone(h.at(1.5))                       # 晚于终点

    def test_unwraps_across_pi_so_interpolation_does_not_jump(self) -> None:
        # 展开存储：跨 ±π 的两点插出来必须是连续的中值，不是绕远的那条。
        h = HeadingTrack()
        h.push(0.0, math.radians(170.0))
        h.push(1.0, math.radians(-170.0))
        self.assertAlmostEqual(abs(math.degrees(h.at(0.5))), 180.0, places=6)

    def test_window_is_bounded_and_clock_rollback_overwrites(self) -> None:
        h = HeadingTrack(span_s=1.0)
        for i in range(40):                                # 20 s 的样本，窗口只留 1 s
            h.push(i * 0.5, math.radians(i))
        self.assertLessEqual(h.span_s(), 1.0 + 0.5)
        t_last, y_last = h._t[-1], h._y[-1]
        h.push(t_last - 0.1, math.radians(-90.0))          # 时钟回退：改最后一点，不新增
        self.assertEqual(len(h._t), len(h._y))
        self.assertAlmostEqual(h._t[-1], t_last - 0.1, places=9)
        self.assertNotAlmostEqual(h._y[-1], y_last, places=6)


def ground_and_wall(wall_x_track: float | None) -> np.ndarray:
    gx, gy = np.meshgrid(np.arange(0.3, 3.0, 0.05), np.arange(-1.5, 1.5, 0.05))
    pts = [np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -CAM_H)])]
    if wall_x_track is not None:
        wy, wz = np.meshgrid(np.arange(-0.5, 0.5, 0.03), np.arange(-CAM_H + 0.5, -CAM_H + 1.2, 0.05))
        pts.append(np.column_stack([np.full(wy.size, wall_x_track), wy.ravel(), wz.ravel()]))
    return np.vstack(pts).astype(np.float32)


class KeyframePolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.p = KeyframePolicy(OnlineNavConfig())
        self.assertEqual(self.p.decide(0.0, np.zeros(2), 0.0, 0.0), "new")

    def test_still_age_frame_is_refresh(self) -> None:
        self.assertIsNone(self.p.decide(1.0, np.zeros(2), 0.0, 0.0))
        self.assertEqual(self.p.decide(3.0, np.array([0.05, 0.0]), math.radians(5), 0.0), "refresh")
        # 慢慢挪了 0.2 m（没到 0.4 m 触发距离）：到龄补的帧是新视角，追加不替换。
        self.assertEqual(self.p.decide(6.0, np.array([0.05 + 0.2 / S, 0.0]), math.radians(5), 0.0), "new")

    def test_distance_triggers_new(self) -> None:
        self.assertEqual(self.p.decide(0.5, np.array([0.45 / S, 0.0]), 0.0, 0.0), "new")

    def test_fast_turn_defers_then_falls_back(self) -> None:
        yaw = math.radians(40)
        self.assertIsNone(self.p.decide(0.5, np.zeros(2), yaw, 90.0))
        self.assertIsNone(self.p.decide(1.0, np.zeros(2), yaw, 90.0))
        self.assertEqual(self.p.deferred, 2)
        # 转了 1 s 还没停：兜底照取。
        self.assertEqual(self.p.decide(1.6, np.zeros(2), yaw, 90.0), "new")
        # 转慢下来立刻取，推迟计时从头算。
        self.assertIsNone(self.p.decide(1.7, np.zeros(2), yaw * 2, 90.0))
        self.assertEqual(self.p.decide(1.8, np.zeros(2), yaw * 2, 10.0), "new")

    def test_defer_timeout_never_yields_refresh(self) -> None:
        """原地快摆头耗光推迟预算后必须按 new 取帧，不能判成 refresh。

        refresh 会替换上一关键帧的点云（nav_online:925-927），并连带删掉那一帧的
        回环词袋（nav_xsession.on_keyframe）与磁盘上的 kf npz / thumb jpg
        （nav_memory._write_kf）——删掉的东西找不回来。而 new 只是多一份噪声。

        触发形态：净位移 < kf_still_m、净转角 < kf_still_deg，但角速度持续超过
        kf_defer_dps（原地摆头/抖动就是这种：净变化很小、瞬时角速度很大）。
        注意 defer 分支只有到龄（kf_max_age_s=3.0）之后才进得去，所以时间点
        必须跨过 3 s。
        """
        self.assertIsNone(self.p.decide(1.0, np.zeros(2), 0.0, 0.0))
        self.assertIsNone(self.p.decide(3.0, np.zeros(2), math.radians(2.0), 90.0))
        self.assertIsNone(self.p.decide(3.5, np.zeros(2), math.radians(-2.0), 90.0))
        self.assertEqual(self.p.deferred, 2)
        # 净位移 0、净转角 1° —— 按旧逻辑这里恰好满足 refresh 的三个条件。
        self.assertEqual(self.p.decide(4.2, np.zeros(2), math.radians(1.0), 90.0), "new")

    def test_fast_turn_while_walking_falls_back_on_distance(self) -> None:
        self.assertIsNone(self.p.decide(0.2, np.array([0.5 / S, 0.0]), 0.0, 60.0))
        self.assertEqual(self.p.decide(0.4, np.array([0.85 / S, 0.0]), 0.0, 60.0), "new")

    def test_undo_makes_the_next_tick_retake(self) -> None:
        """解耦队列满、关键帧没送出去 ⇒ undo；下一拍还在原地附近就要立刻重取，
        不能从没落盘的位置再走满 kf_dist_m（20261025_202630：丢帧间隔中位 1.16 m vs 0.56 m）。"""
        self.assertEqual(self.p.decide(0.5, np.array([0.45 / S, 0.0]), 0.0, 0.0), "new")
        self.p.undo()
        self.assertEqual(self.p.decide(0.55, np.array([0.47 / S, 0.0]), 0.0, 0.0), "new")
        # 不撤的对照：同样的下一拍不取。
        p = KeyframePolicy(OnlineNavConfig())
        p.decide(0.0, np.zeros(2), 0.0, 0.0)
        p.decide(0.5, np.array([0.45 / S, 0.0]), 0.0, 0.0)
        self.assertIsNone(p.decide(0.55, np.array([0.47 / S, 0.0]), 0.0, 0.0))

    def test_undo_twice_is_a_noop(self) -> None:
        self.assertEqual(self.p.decide(0.5, np.array([0.45 / S, 0.0]), 0.0, 0.0), "new")
        self.p.undo()
        self.p.undo()                      # 不许退回到首帧之前（xy=None 会让下一拍当首帧）
        self.assertIsNotNone(self.p.xy)


class NearObstacleTest(unittest.TestCase):
    def test_mirror_intersections_preserve_distance_and_endpoint_padding(self) -> None:
        # 射线用米，镜后判定用起点至目标的比例，二者不能混用。
        near = {"a_xy": [2, -1], "b_xy": [2, 1]}
        far = {"a_xy": (4, -1), "b_xy": (4, 1)}
        mirrors = [{}, {"a_xy": [1], "b_xy": [1, 0]}, far, near]
        origin = (0.0, 0.0)
        self.assertEqual(nav_online.ray_hits_mirror(origin, 0.0, mirrors), (near, 2.0))
        self.assertIsNone(nav_online.ray_hits_mirror(origin, 0.0, mirrors, max_range_m=1.99))
        self.assertTrue(nav_online.point_behind_mirror(origin, (6.0, 0.0), mirrors))
        self.assertFalse(nav_online.point_behind_mirror(origin, (2.04, 0.0), mirrors))
        self.assertIsNotNone(nav_online.ray_hits_mirror((0.0, 1.07), 0.0, mirrors))
        self.assertIsNone(nav_online.ray_hits_mirror((0.0, 1.09), 0.0, mirrors))

    def test_safety_reuses_projection_without_changing_sampling(self) -> None:
        cfg = nav_online.OnlineNavConfig()
        rng = np.random.default_rng(17)
        r = cv2.Rodrigues(np.array([0.12, -0.21, 0.15]))[0]
        common = dict(cam_h=CAM_H, scale=S, ground_tol_m=cfg.mapper.ground_tol_m)
        for n in (0, 11, 4000, 4001, 8711):
            points = rng.uniform((-1, -1.5, -3), (4, 1.5, 0), (n, 3))
            for dtype in (np.float32, np.float64):
                with self.subTest(n=n, dtype=dtype):
                    pts = points.astype(dtype)
                    near, count = near_obstacle(
                        pts, r, **common, ahead_m=cfg.stop_ahead_m, half_width_m=0.26,
                        top_m=cfg.mapper.obst_top_m, min_pts=cfg.stop_min_pts)
                    clr = nav_online.local_clearance(
                        pts, r, **common, top_m=cfg.mapper.obst_top_m, center_half_w_m=0.26)
                    floor = nav_online.forward_floor_safe(pts, r, **common)
                    with mock.patch.object(nav_online, "_corridor_coords",
                                           wraps=nav_online._corridor_coords) as project:
                        actual = nav_online._stereo_safety(
                            pts, r, cfg, cam_h=CAM_H, scale=S, stop_hw=0.26, mirror_clearance=None)
                    self.assertEqual(actual, (near, count, clr, floor))
                    if dtype == np.float32 and n:
                        self.assertEqual(project.call_count, 1)

    def test_safety_keeps_full_resolution_stop_and_mirror_override(self) -> None:
        cfg = nav_online.OnlineNavConfig()
        pts = np.tile(np.array([1.1, 0, -2.7], np.float32), (4001, 1))
        # 只有抽稀会跳过的点是近障，抽中的点全是陡降。
        pts[1::4] = [0.2, 0, -0.7]
        kw = dict(cam_h=1.6, scale=1.0, stop_hw=0.26)
        near, count, clr, floor = nav_online._stereo_safety(
            pts, np.eye(3), cfg, **kw, mirror_clearance=None)
        self.assertTrue(near)
        self.assertEqual(count, 1000)
        self.assertEqual(clr, (2.8, 2.8, 2.8))
        self.assertEqual(floor, (False, 0, 1001, True))
        mirror = (0.1, 1.1, 1.2)
        near, count, clr, floor = nav_online._stereo_safety(
            pts[:0], np.eye(3), cfg, **kw, mirror_clearance=mirror)
        self.assertTrue(near)
        self.assertEqual(count, cfg.stop_min_pts)
        self.assertEqual(clr, mirror)
        self.assertEqual(floor, (False, 0, 0, False))

    def kw(self) -> dict:
        return dict(cam_h=CAM_H, scale=S, ahead_m=0.7, half_width_m=0.25, ground_tol_m=0.3,
                    top_m=2.0, min_pts=40)

    def test_wall_ahead_triggers_ground_does_not(self) -> None:
        r = np.eye(3)
        self.assertFalse(near_obstacle(ground_and_wall(None), r, **self.kw())[0])
        hit, n = near_obstacle(ground_and_wall(0.5 / S), r, **self.kw())
        self.assertTrue(hit)
        self.assertGreaterEqual(n, 40)

    def test_detection_follows_head_heading(self) -> None:
        # 点在 base 系（跟头走），头左转 90° 后正前方仍是这些点；近的触发、远的不触发。
        r = hmd_to_base_rotation(hmd_yaw(90.0))
        self.assertTrue(near_obstacle(ground_and_wall(0.5 / S), r, **self.kw())[0])
        far = near_obstacle(ground_and_wall(1.5 / S), r, **self.kw())
        self.assertFalse(far[0])


class _FakeMatcher:
    """替身视差后端（``make_stereo_backend`` 的返回值）：恒返回 4×4 零视差，不跑 SGBM / LAS2。"""

    def __init__(self, kind: str = "fake") -> None:
        self.kind = kind
        self.last_left = None
        self.last_right = None

    def compute(self, left, right):
        self.last_left = left
        self.last_right = right
        return np.zeros((4, 4), np.float32)

    def describe(self):
        return {"kind": self.kind}


class FakeSensors:
    fx, cx, cy, baseline_m = 202.5, 360.0, 202.5, 0.126

    def __init__(self) -> None:
        self.closed = False

    def open(self) -> dict:
        return {"size": [720, 405]}

    def hmd_rotation(self) -> np.ndarray:
        return np.eye(3)

    def read_stereo(self):
        z = np.zeros((4, 4), np.uint8)
        return z, z

    def snapshot_devices(self) -> list:
        return [{"i": 0, "c": 1, "r": 0, "v": True, "T": [[1, 0, 0, 0], [0, 1, 0, 1.5], [0, 0, 1, 0]]}]

    def close(self) -> None:
        self.closed = True


class Harness:
    def __init__(self, armed: bool = True, vz: float = 0.0, record_root: Path | None = None,
                 frozen_osc: bool = False, avatar: dict | None = None, decoupled: bool = True,
                 osc_dead_after: float | None = None,
                 osc_zoh_max_s: float = 2.5) -> None:
        self.armed = armed
        self.vz = vz
        self.frozen_osc = frozen_osc
        # 秒：启动后这么久**彻底停发** OSC 报文，模拟真实丢包/断流（20261026_184318 在
        # 368.7–403.4 s 断过 34.7 s）。None = 正常持续发。
        self.osc_dead_after = osc_dead_after
        self._osc_started: float | None = None
        self.moves: list[tuple[float, int]] = []
        self.turns: list[float] = []
        self.stops = 0
        self.sensors = FakeSensors()
        self._osc_ts: float | None = None
        # 默认后端是 las2：不钉 sgbm 的话没 mock make_stereo_backend 的用例会真去载 LAS2
        # （.venv 里退回 + 记错误；.venv_las 里首帧编译几分钟）。要测 las2 的用例自己改 cfg。
        cfg = OnlineNavConfig(map_min_interval_s=0.1, stereo_period_s=0.05, kf_max_age_s=0.3,
                              decoupled=decoupled, stereo_backend="sgbm",
                              osc_zoh_max_s=osc_zoh_max_s)
        self.nav = OnlineNavigator(
            motion_history=self._motion,
            send_move=lambda f, ms: self.moves.append((f, ms)),
            send_turn=lambda d: self.turns.append(d),
            stop_motion=self._stop,
            drive_block_reason=lambda: None if self.armed else "autonomy_not_armed",
            sensors_factory=lambda: self.sensors, cfg=cfg, record_root=record_root,
            vertical_history=self._vert,
            # 同一 bundle 两条共用时间戳：必须按 seq 去重，不能按 t。
            param_history=lambda: [{"seq": 1, "timestamp": 1.0, "name": "ScaleFactor", "value": 1.1131},
                                   {"seq": 2, "timestamp": 1.0, "name": "/avatar/eyeheight", "value": 1.4},
                                   {"seq": 3, "timestamp": 1.5, "name": "Upright", "value": 0.98}],
            # 默认不带眼高：world_scale 不随头像缩放（= S），其余用例的世界米断言才成立。
            avatar_snapshot=lambda: dict(avatar or {"avatar_id": "avtr_x"}))

    def _vert(self) -> list[dict]:
        # 与 navigator 默认 perf_counter 同域；首条为会话前旧样本（应被 vert.jsonl 过滤），
        # Grounded=True 后 VelocityY 附带的陈旧 grounded 字段不得覆盖（OR-6），且 |vy|<=0.5。
        t0 = self.nav._started_at or time.perf_counter()
        return [
            {"timestamp": t0 - 10.0, "source": "VelocityY", "velocity_y": 0.0, "grounded": True},
            {"timestamp": t0 + 0.001, "source": "Grounded", "velocity_y": None, "grounded": True},
            {"timestamp": t0 + 0.002, "source": "VelocityY", "velocity_y": 0.4, "grounded": False},
        ]

    def _motion(self) -> list[dict]:
        # 时间戳必须和 navigator 同一个 monotonic 时钟且**新鲜**：真实回传是变化驱动的，
        # 拿一个固定的 0.0 当时间戳等于宣称"最后一条速度报文是开机以来的"，航位推算
        # 会按静默封顶把它丢掉（见 DeadReckoner._hold_dt），测的就不是同一件事了。
        if self.frozen_osc:                      # 录制去重那条用：每拍都是同一个样本
            self._osc_ts = time.monotonic() if self._osc_ts is None else self._osc_ts
        else:
            now = time.monotonic()
            if self._osc_started is None:
                self._osc_started = now
            if self.osc_dead_after is not None and now - self._osc_started > self.osc_dead_after:
                # 断流：一条都不再报。DeadReckoner 靠最后样本时刻判定静默，超过
                # osc_zoh_max_s 后停止积分 ⇒ 位姿冻结而采集照常出帧（就是要测那个）。
                return []
            self._osc_ts = now if self._osc_ts is None else max(self._osc_ts + 1e-6, now)
        return [osc(self._osc_ts, 0.0, self.vz)]

    def _stop(self) -> None:
        self.stops += 1


class ControlTickTest(unittest.TestCase):
    def _follow_nav(self):
        h = Harness()
        self.prime(h)
        nav = h.nav
        nav._has_alive_threads = lambda: True
        nav._clearance = (2.8, 2.8, 2.8)
        player = {"id": "p", "tag": "Alice", "bearing_deg": 0.0}
        nav._players_provider = lambda: {"visible": [player]}
        self.assertTrue(nav.follow_player(target="Alice")["ok"])
        return h, player

    def test_cancel_during_initial_player_lookup(self) -> None:
        h, player = self._follow_nav()
        nav = h.nav

        def provider():
            nav.cancel()
            return {"visible": [player]}

        nav._players_provider = provider
        self.assertEqual(nav.follow_player(target="Alice"), {"ok": False, "reason": "goal_changed"})
        self.assertIsNone(nav._follow_goal)

    def test_follow_discards_observation_after_cancel_or_retarget(self) -> None:
        for change in ("cancel", "goto", "follow"):
            with self.subTest(change=change):
                h, player = self._follow_nav()
                nav = h.nav
                nav.mapper.add_keyframe(0, np.array([[2., 0., -1.2]], np.float32), np.eye(4))
                changes = []

                def provider():
                    # 读取玩家信息尚未返回时，另一条请求已完成目标切换。
                    if change == "cancel":
                        changes.append(nav.cancel())
                    elif change == "goto":
                        changes.append(nav.goto(4., 0.))
                        player["dist_m"] = 1.
                    else:
                        nav._players_provider = lambda: {"visible": []}
                        changes.append(nav.follow_player(target="Bob"))
                        player["bearing_deg"] = 40.
                    return {"visible": [player]}

                nav._players_provider = provider
                before = nav.event_seq()
                nav._control_tick(nav._clock())
                self.assertTrue(changes[0]["ok"])
                self.assertEqual((h.moves, h.turns), ([], []))
                events = nav.wait_events(since=before, wait_s=0.)["events"]
                self.assertNotIn("player_reached", [e["kind"] for e in events])
                if change == "goto":
                    self.assertEqual(nav.session.goal_xy(), (4., 0.))
                elif change == "follow":
                    self.assertEqual(nav._follow_goal["target"], "Bob")
                else:
                    self.assertIsNone(nav._follow_goal)

    def test_follow_creep_requires_fresh_safe_path_and_bearing(self) -> None:
        for case in ("clear", "near", "drop", "stale", "closer", "unknown", "nan"):
            with self.subTest(case=case):
                h, player = self._follow_nav()
                nav = h.nav

                def provider():
                    if case == "near":
                        nav._near = True
                    elif case == "drop":
                        nav._floor_safe = (False, 0, 0, True)
                    elif case == "stale":
                        nav._pose_at -= 5.
                    elif case == "closer":
                        nav._clearance = (1.8, 2.8, 2.8)
                    elif case == "unknown":
                        player.pop("bearing_deg")
                    elif case == "nan":
                        player["bearing_deg"] = math.nan
                    return {"visible": [player]}

                nav._players_provider = provider
                nav._moving = True
                nav._control_tick(nav._clock())
                self.assertEqual(h.moves, [(0.35, 400)] if case == "clear" else [])
                self.assertEqual(h.stops, int(case != "clear"))

    def test_follow_checks_before_and_after_player_lookup(self) -> None:
        h, player = self._follow_nav()
        nav = h.nav
        nav._players_provider = mock.Mock(return_value={"visible": [player]})
        nav._dashboard_visible = True
        nav._control_tick(nav._clock())
        nav._players_provider.assert_not_called()
        nav._dashboard_visible = False

        def provider():
            nav._dashboard_visible = True
            return {"visible": [dict(player, bearing_deg=40.)]}

        nav._players_provider = provider
        nav._control_tick(nav._clock())
        self.assertEqual((h.moves, h.turns), ([], []))
        self.assertEqual(nav._drive_block, "dashboard_visible")

    def test_follow_creep_resumes_after_clearance_then_stops_before_turn(self) -> None:
        h, player = self._follow_nav()
        nav = h.nav
        nav._near = True
        nav._control_tick(nav._clock())
        self.assertTrue(nav._avoid_stopped)
        self.assertEqual(h.moves, [])
        nav._near = False
        nav._control_tick(nav._clock())
        self.assertEqual(h.moves, [(0.35, 400)])
        player["bearing_deg"] = 40.
        nav._control_tick(nav._clock())
        self.assertEqual((len(h.moves), h.stops, len(h.turns)), (1, 1, 1))

    def test_legacy_rechecks_after_planning_and_handover(self) -> None:
        for case in ("near", "drop", "narrow", "cancel", "cancel_on_turn"):
            with self.subTest(case=case):
                h = Harness()
                self.prime(h)
                nav = h.nav
                nav._has_alive_threads = lambda: True
                nav.session.explore()
                nav._moving = True
                nav._clearance = (2.8, 2.8, 2.8)

                def step(est, local_stop=False):
                    if case == "near":
                        nav._near = True
                    elif case == "drop":
                        nav._floor_safe = (False, 0, 0, True)
                    elif case == "narrow":
                        nav._clearance = (0.45, 2., 2.)
                    return {"state": "following", "forward": 0.4,
                            "turn_rate": 0.2 if case.startswith("cancel") else 0.}

                nav.session.step = step
                if case == "cancel":
                    nav._unified_control_cb = lambda snap: nav.cancel() and False
                if case == "cancel_on_turn":
                    nav._send_turn = lambda deg: nav.cancel()
                nav._control_tick(nav._clock())
                self.assertEqual((h.moves, h.turns, h.stops), ([], [], 1))
                if not case.startswith("cancel"):
                    snap = nav._locomotion_snapshot
                    self.assertFalse(snap.translation_allowed)
                    self.assertEqual(snap.stop_reason, nav.motion_safety_snapshot()["stop_reason"])
                    self.assertEqual(nav._last_step["forward"], 0.)

    def test_turn_no_progress_stops_and_reports_current_goal_once(self) -> None:
        h = Harness()
        nav = h.nav
        nav._nav_goal_id = 7
        nav._moving = True
        before = nav.event_seq()

        # 旧回调不能停掉新目标，也不能提前消耗当前目标的事件。
        self.assertFalse(nav.report_turn_no_progress(6))
        self.assertEqual((h.stops, nav._nav_goal_id, nav.event_seq()), (0, 7, before))
        self.assertTrue(nav.report_turn_no_progress(7, {"elapsed_s": 1.5}))
        self.assertFalse(nav.report_turn_no_progress(7))
        self.assertEqual((h.stops, nav._nav_goal_id), (1, 0))
        events = nav.wait_events(since=before)["events"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["kind"], "turn_no_progress")
        self.assertEqual(events[0]["elapsed_s"], 1.5)

    def test_wander_requires_fresh_unobscured_stereo(self) -> None:
        nav = Harness().nav
        self.assertEqual(nav.wander_block_reason(), "stereo_unavailable")
        with mock.patch.object(nav, "_has_alive_threads", return_value=True):
            self.assertEqual(nav.wander_block_reason(), "stereo_unavailable")
            nav._stereo_at = nav._clock() - nav.cfg.stereo_stale_s - 1
            self.assertEqual(nav.wander_block_reason(), "stereo_unavailable")
            nav._stereo_at = nav._clock()
            self.assertIsNone(nav.wander_block_reason())
            nav._near = True
            self.assertEqual(nav.wander_block_reason(), "stereo_obstacle")
            nav._dashboard_visible = True
            self.assertEqual(nav.wander_block_reason(), "stereo_unavailable")
            nav._dashboard_visible = False
            nav._stop.set()
            self.assertEqual(nav.wander_block_reason(), "stereo_unavailable")

    def prime(self, h: Harness, stereo_age: float = 0.0) -> None:
        now = time.monotonic()
        h.nav._pose, h.nav._pose_at = np.eye(4), now
        h.nav._stereo_at = now - stereo_age

    def test_idle_sends_nothing(self) -> None:
        h = Harness()
        self.prime(h)
        h.nav._control_tick(time.monotonic())
        self.assertEqual((h.moves, h.turns, h.stops), ([], [], 0))

    def test_not_armed_blocks_and_stops_once(self) -> None:
        h = Harness(armed=False)
        self.prime(h)
        h.nav.session.explore()
        h.nav._moving = True
        h.nav._control_tick(time.monotonic())
        h.nav._control_tick(time.monotonic())
        self.assertEqual(h.nav._drive_block, "autonomy_not_armed")
        self.assertEqual(h.stops, 1)
        self.assertEqual(h.moves, [])

    def test_stale_stereo_blocks(self) -> None:
        h = Harness()
        self.prime(h, stereo_age=5.0)
        h.nav.session.explore()
        h.nav._control_tick(time.monotonic())
        self.assertEqual(h.nav._drive_block, "stereo_stale")
        self.assertEqual(h.moves, [])

    def test_stereo_block_priority_across_control_modes(self) -> None:
        # 双目已过期时，先保留外部禁行原因，其次报告遮挡。持续禁行只停车一次。
        for mode in ("explore", "follow", "respawn"):
            for armed, dashboard, expected in (
                (False, True, "autonomy_not_armed"),
                (True, True, "dashboard_visible"),
                (True, False, "stereo_stale"),
            ):
                with self.subTest(mode=mode, reason=expected):
                    h = Harness(armed=armed)
                    self.prime(h, stereo_age=5.0)
                    nav = h.nav
                    nav._moving = True
                    nav._dashboard_visible = dashboard
                    if mode == "respawn":
                        nav._respawn_reloc_pending = True
                        nav._respawn_reloc_since = nav._pose_at
                    elif mode == "follow":
                        nav._follow_goal = {"state": "following"}
                    else:
                        nav.session.explore()
                    nav._control_tick(nav._pose_at)
                    nav._control_tick(nav._pose_at + 0.05)
                    self.assertEqual(nav._drive_block, expected)
                    self.assertEqual((h.moves, h.turns, h.stops), ([], [], 1))

    def test_stale_pose_blocks(self) -> None:
        h = Harness()
        self.prime(h)
        h.nav._pose_at -= 5.0
        h.nav.session.explore()
        h.nav._control_tick(time.monotonic())
        self.assertEqual(h.nav._drive_block, "pose_stale")

    def test_follower_output_mapped_to_commands(self) -> None:
        h = Harness()
        self.prime(h)
        h.nav._has_alive_threads = lambda: True
        h.nav.session.explore()
        with mock.patch.object(h.nav.session, "step",
                               return_value={"state": "following", "forward": 0.6, "turn_rate": math.radians(30)}):
            h.nav._control_tick(time.monotonic())
        self.assertEqual(h.moves, [(0.6, 400)])
        self.assertAlmostEqual(h.turns[0], 3.0)          # 30°/s ÷ 10 Hz，正数 = 左转

    def test_goto_requires_running(self) -> None:
        self.assertEqual(Harness().nav.goto(1.0, 0.0)["reason"], "navmesh_not_running")
        self.assertFalse(Harness().nav.goto(float("nan"), 0.0)["ok"])

    def test_drive_disabled_removes_astar_from_control_tick(self) -> None:
        """VLA 独立接管后，A* 控制环不再执行路径、移动或转向。"""
        h = Harness()
        self.prime(h)
        h.nav.session.explore()
        h.nav.drive_enabled = False
        with mock.patch.object(h.nav.session, "step",
                               return_value={"state": "following", "forward": 0.6,
                                             "turn_rate": math.radians(30)}) as step:
            h.nav._control_tick(time.monotonic())
        self.assertFalse(step.called)
        self.assertEqual(h.moves, [])
        self.assertEqual(h.turns, [])
        self.assertNotIn("policy_hold", h.nav.status())
        self.assertEqual(h.nav._last_step["state"], "external_policy")

    def test_drive_disabled_does_not_hold_policy_on_astar_turn(self) -> None:
        """A* 原地转不再设置 VLA hold；转向完全由 VLA 动作块负责。"""
        h = Harness()
        self.prime(h)
        h.nav.session.explore()
        h.nav.drive_enabled = False
        with mock.patch.object(h.nav.session, "step",
                               return_value={"state": "turning", "forward": 0.0,
                                             "turn_rate": math.radians(45)}):
            h.nav._control_tick(time.monotonic())
        self.assertEqual(h.moves, [])
        self.assertEqual(h.turns, [])
        self.assertNotIn("policy_hold", h.nav.status())

    def test_drive_disabled_zero_turn_sends_nothing(self) -> None:
        h = Harness()
        self.prime(h)
        h.nav.session.explore()
        h.nav.drive_enabled = False
        with mock.patch.object(h.nav.session, "step",
                               return_value={"state": "following", "forward": 0.6,
                                             "turn_rate": 0.0}):
            h.nav._control_tick(time.monotonic())
        self.assertEqual((h.moves, h.turns), ([], []))
        self.assertNotIn("policy_hold", h.nav.status())

    def test_policy_waypoint_none_without_path(self) -> None:
        h = Harness()
        self.prime(h)
        self.assertIsNone(h.nav.policy_waypoint())

    def test_policy_waypoint_is_body_frame(self) -> None:
        from neko_anyadance_body.backend.nav_follow import PathFollower

        h = Harness()
        self.prime(h)
        with h.nav._nav_lock:
            h.nav.session.mode = "goto"
            h.nav.session.follower = PathFollower([[0.0, 0.0], [5.0, 0.0]])
        dx, dz = h.nav.policy_waypoint()
        self.assertAlmostEqual(dx, 0.0, places=6)
        self.assertAlmostEqual(dz, 0.8, places=6)

    def test_policy_guidance_is_soft_and_reports_quality(self) -> None:
        """A* 只提供可丢弃的先验，快照必须带质量字段。"""
        from neko_anyadance_body.backend.nav_follow import PathFollower

        h = Harness()
        self.prime(h)
        with h.nav._nav_lock:
            h.nav.session.mode = "goto"
            h.nav.session.follower = PathFollower([[0.0, 0.0], [5.0, 0.0]])
        h.nav.drive_enabled = False
        guide = h.nav.policy_guidance()
        self.assertTrue(guide["valid"])
        self.assertEqual(guide["source"], "astar_navmesh")
        self.assertGreaterEqual(guide["confidence"], 0.0)
        self.assertIsInstance(guide["path"], list)
        # A* 已被摘出动作出口，但不应因此消失为输入先验。
        self.assertEqual(h.moves, [])
        self.assertEqual(h.turns, [])

    def test_policy_guidance_is_absent_during_explore(self) -> None:
        """自由探索不请求 A*；VLA 只能依据画面和任务提示词行动。"""
        from neko_anyadance_body.backend.nav_follow import PathFollower

        h = Harness()
        self.prime(h)
        with h.nav._nav_lock:
            h.nav.session.mode = "explore"
            # 即使 frontier 规划器已经算出 follower，也不能泄漏给 VLA。
            h.nav.session.follower = PathFollower([[0.0, 0.0], [5.0, 0.0]])
        guide = h.nav.policy_guidance()
        self.assertFalse(guide["requested"])
        self.assertEqual(guide["control_mode"], "explore")
        self.assertFalse(guide["valid"])
        self.assertEqual(guide["reason"], "astar_not_requested")
        self.assertIsNone(guide["path"])

    def test_policy_guidance_drops_on_stale_pose(self) -> None:
        from neko_anyadance_body.backend.nav_follow import PathFollower

        h = Harness()
        self.prime(h)
        h.nav._pose_at -= 5.0
        with h.nav._nav_lock:
            h.nav.session.mode = "goto"
            h.nav.session.follower = PathFollower([[0.0, 0.0], [5.0, 0.0]])
        guide = h.nav.policy_guidance()
        self.assertFalse(guide["valid"])
        self.assertEqual(guide["reason"], "pose_stale")
        self.assertEqual(guide["confidence"], 0.0)


class SteamVROpenGuardTest(unittest.TestCase):
    """打开 SteamVR 的**前置自检**与**原生崩翻译**。

    2026-10-06 实况：`sensors_open: OSError: exception: access violation reading
    0x0000000000000000` —— `openvr.init()` 的错误码是 OK，但拿到的 IVRSystem 是空指针，
    直到第一次调用才在原生层崩。这里钉住三件事：① SteamVR 没在运行/没装时**不许去 init**
    （那正是崩的来源）；② init 成功过才允许 shutdown；③ 原生崩要翻成"该怎么办"，且**保留原始文本**。
    """

    class _FakeOpenVR:
        VRApplication_Background = 3
        Eye_Left, Eye_Right = 0, 1

        def __init__(self, *, installed=True, hmd=True, system="stub", init_exc=None,
                     call_exc=None):
            self.installed, self.hmd = installed, hmd
            self._system, self._init_exc, self._call_exc = system, init_exc, call_exc
            self.init_calls = self.shutdown_calls = 0

        def isRuntimeInstalled(self):
            return self.installed

        def isHmdPresent(self):
            return self.hmd

        def init(self, app_type, startup_info=None):
            self.init_calls += 1
            if self._init_exc is not None:
                raise self._init_exc
            return self._system

        def shutdown(self):
            self.shutdown_calls += 1

    def _open(self, fake):
        # 仅保存/还原 "openvr" 单键：避免 patch.dict 退出时从 sys.modules 删掉
        # 期间惰性导入的 openvr_mirror，留下孤儿包属性污染后续同进程单测。
        sentinel = object()
        prev = sys.modules.get("openvr", sentinel)
        sys.modules["openvr"] = fake
        try:
            sensors = nav_online.OpenVRSensors()
            try:
                sensors.open()
            finally:
                sensors.close()
        finally:
            if prev is sentinel:
                sys.modules.pop("openvr", None)
            else:
                sys.modules["openvr"] = prev

    def test_refuses_before_init_when_steamvr_is_not_running(self) -> None:
        fake = self._FakeOpenVR(hmd=False)
        with self.assertRaises(RuntimeError) as raised:
            self._open(fake)
        self.assertIn("SteamVR 没在运行", str(raised.exception))
        self.assertEqual(fake.init_calls, 0, "SteamVR 没开时不许去 init —— 那正是读空指针的来源")
        self.assertEqual(fake.shutdown_calls, 0)

    def test_refuses_when_runtime_is_missing(self) -> None:
        fake = self._FakeOpenVR(installed=False)
        with self.assertRaises(RuntimeError) as raised:
            self._open(fake)
        self.assertIn("未安装", str(raised.exception))
        self.assertEqual(fake.init_calls, 0)

    def test_null_system_is_reported_not_dereferenced(self) -> None:
        fake = self._FakeOpenVR(system=None)
        with self.assertRaises(RuntimeError) as raised:
            self._open(fake)
        self.assertIn("空对象", str(raised.exception))
        self.assertEqual(fake.init_calls, 1)
        self.assertEqual(fake.shutdown_calls, 0, "没 init 成功就不许 shutdown")

    def test_native_crash_becomes_actionable_and_keeps_raw_text(self) -> None:
        raw = "exception: access violation reading 0x0000000000000000"

        class DeadSystem:
            def getEyeToHeadTransform(self, eye):
                raise OSError(raw)

        fake = self._FakeOpenVR(system=DeadSystem())
        with self.assertRaises(RuntimeError) as raised:
            self._open(fake)
        msg = str(raised.exception)
        self.assertIn("access violation", msg, "原始文本是现场证据，不许吞")
        self.assertIn("先启动 SteamVR", msg)
        self.assertEqual(fake.shutdown_calls, 1, "init 成功过才允许 shutdown")

    def test_error_code_failure_is_translated(self) -> None:
        fake = self._FakeOpenVR(init_exc=RuntimeError("VRInitError_Init_HmdNotFound"))
        with self.assertRaises(RuntimeError) as raised:
            self._open(fake)
        self.assertIn("HmdNotFound", str(raised.exception))
        self.assertEqual(fake.shutdown_calls, 0, "init 抛错时不许 shutdown")


class SnapshotDevicesTest(unittest.TestCase):
    """devices.jsonl 的来源：读本拍 hmd_rotation() 填好的位姿数组，不再另取一次。"""

    class _Pose:
        def __init__(self, x: float, valid: bool = True) -> None:
            self.mDeviceToAbsoluteTracking = [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 1.5], [0.0, 0.0, 1.0, -0.3]]
            self.bPoseIsValid = valid

    class _System:
        # 槽位 → (类别, 角色, 序列号)；没列的槽位视为未连接。
        devs = {0: (1, 0, "HMD-SN"), 1: (2, 1, "LH-SN"), 2: (2, 2, ""), 5: (3, 0, "TRK-SN")}

        def __init__(self) -> None:
            self.pose_calls = 0
            self.prop_calls = 0

        def getDeviceToAbsoluteTrackingPose(self, origin, predict, poses):
            self.pose_calls += 1

        def isTrackedDeviceConnected(self, i):
            return i in self.devs

        def getTrackedDeviceClass(self, i):
            return self.devs[i][0]

        def getControllerRoleForTrackedDeviceIndex(self, i):
            return self.devs[i][1]

        def getStringTrackedDeviceProperty(self, i, prop):
            self.prop_calls += 1
            if prop == 7000:
                raise RuntimeError("TrackedProp_UnknownProperty")
            return self.devs[i][2] if prop == 1002 else ""

    def _sensors(self):
        fake_vr = mock.Mock(Prop_SerialNumber_String=1002, Prop_ModelNumber_String=1001,
                            Prop_TrackingSystemName_String=1000, Prop_ControllerType_String=7000)
        s = nav_online.OpenVRSensors()
        s._vr, s._system = fake_vr, self._System()
        s._poses = [self._Pose(0.1 * i, valid=i != 5) for i in range(8)]
        return s

    def test_lists_connected_devices_with_pose_and_role(self) -> None:
        s = self._sensors()
        d = s.snapshot_devices()
        self.assertEqual(s._system.pose_calls, 0, "必须复用本拍位姿，不许另取一次（时刻会错开）")
        self.assertEqual([x["i"] for x in d], [0, 1, 2, 5])
        self.assertEqual([(x["c"], x["r"]) for x in d], [(1, 0), (2, 1), (2, 2), (3, 0)])
        self.assertEqual(d[1]["serial"], "LH-SN")
        self.assertNotIn("serial", d[2], "空属性不记")
        self.assertNotIn("ctype", d[0], "取不到的属性跳过，不抛")
        self.assertFalse(d[3]["v"])
        self.assertEqual(np.array(d[1]["T"]).shape, (3, 4))
        self.assertAlmostEqual(d[1]["T"][0][3], 0.1)
        json.dumps(d)                                     # 能直接落 jsonl

    def test_static_props_are_cached_role_is_not(self) -> None:
        s = self._sensors()
        s.snapshot_devices()
        n = s._system.prop_calls
        s._system.devs = {**s._system.devs, 1: (2, 2, "LH-SN")}     # 两只手柄互换左右
        d = s.snapshot_devices()
        self.assertEqual(s._system.prop_calls, n, "型号/序列号每个设备只问一次")
        self.assertEqual(d[1]["r"], 2)



    def test_backlog_does_not_cause_full_rebuild_stall(self) -> None:
        """积压的关键帧必须分批消化，不能一批全灌完再建图（那会退化成全量重投）。

        回归点（2026-10-26 实机）：610 关键帧只建了 76 次图（平均每批 8 帧），
        面板「建图耗时 29551 ms」。根因是 _mapping_loop 把一批 pending 全灌进 mapper
        之后只 rasterize 一次 —— 积压越多，单次越慢，越慢又积压得越多（正反馈）。
        实测 418 帧一次性全量 build = 21.9 s，610 帧外推 ≈ 32 s，与 29551 吻合。
        """
        from backend.nav_online import OnlineNavConfig
        self.assertGreaterEqual(OnlineNavConfig.map_max_kf_per_batch, 1)
        # 上限要小到「单批代价有界」：一帧的全量投点约 50 ms，8 帧就 400 ms 起。
        self.assertLessEqual(
            OnlineNavConfig.map_max_kf_per_batch, 4,
            "每批吃太多帧会让单次 rasterize 退化成全量重投（实测 418 帧 21.9 s）")


    def test_adaptive_map_interval_uses_motion_only_during_navigation(self) -> None:
        nav = Batch0OnlineFixesTest._make_nav(cfg=OnlineNavConfig(loop_closure=False))
        obs = nav_online._MapObservation
        nav._map_observation = obs(3, 10.0, 2.0, math.radians(179))
        fast = obs(4, 10.2, 2.4, math.radians(-179))
        self.assertEqual(nav._map_interval(fast), 0.3)
        nav.session.mode = "goto"
        self.assertAlmostEqual(nav._map_interval(fast), 0.1)
        self.assertAlmostEqual(nav._map_interval(obs(4, 10.4, 2.4, math.pi)), 0.2)
        self.assertEqual(nav._map_interval(obs(4, 13.0, 2.0, math.pi)), 0.3)
        nav.session.mode = "explore"
        self.assertEqual(nav._map_interval(obs(4, 10.1, 2.0, 0.0)), 0.0)
        nav._last_step = {"state": "obstacle_escape"}
        self.assertEqual(nav._map_interval(fast), 0.0)
        nav._last_step = {}
        nav._near = True
        self.assertEqual(nav._map_interval(fast), 0.0)
        self.assertEqual(nav._map_interval(None), 0.3)
        nav.drive_enabled = False
        self.assertEqual(nav._map_interval(fast), 0.3)
        nav.drive_enabled = True
        nav.cfg.map_adaptive_refresh = False
        self.assertEqual(nav._map_interval(fast), 0.3)

    def test_map_freshness_advances_on_publication_only(self) -> None:
        # 同一段时序：第二帧等够 100 ms 就发布，再用旧观测重规划，观测时间不得被改写。
        now = [10.0]
        nav = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(loop_closure=False, stereo_backend="sgbm"), clock=lambda: now[0])
        pts = ground_and_wall(None)
        nav.session.mode = "goto"
        steps = iter(range(5))
        waits = []

        class Events(threading.Event):
            def wait(self, timeout=None):
                i = next(steps)
                waits.append((timeout, nav._map_published_kf))
                if i < 2:
                    now[0] = 10.0 + i * 0.05
                    # 第 0 帧耗时 200 ms，故第 1 帧只比上次发布晚 50 ms。
                    nav._commit_keyframe(i, pts, Batch0OnlineFixesTest._pose(i * 0.5),
                                         None, 9.8 + i * 0.2, "new", None, None, None, None,
                                         dist_m=i * 0.4, map_ev=self)
                elif i == 2:
                    now[0] = 10.11
                elif i == 3:
                    now[0] = 11.0
                    nav._request_map_update()
                else:
                    nav._stop.set()
                return True

        nav._mapping_loop(nav._gen, nav._stop, Events())
        self.assertEqual(nav._errors, [])
        self.assertEqual([kf for _, kf in waits], [-1, 0, 0, 1, 1])
        self.assertAlmostEqual(waits[2][0], 0.05)
        self.assertEqual(nav._map_updates, 3)
        nav.dr.dist_m = 1.1
        info = nav.status()["map_freshness"]
        self.assertEqual(info["accelerated_updates"], 1)
        self.assertEqual(info["publish_latency_ms"], 110.0)
        self.assertEqual((info["age_s"], info["travel_m"]), (1.0, 0.7))
        nav._reset()
        self.assertIsNone(nav.status()["map_freshness"]["age_s"])

    def test_backlog_skips_map_throttle(self) -> None:
        """OR-4：积压时跳过 map_min_interval_s 节流且计数递增；非积压仍节流且不空转。"""
        pts = ground_and_wall(None)
        g = np.zeros((4, 4), np.uint8)

        # 1) 批次截断积压：map_max_kf_per_batch=1、map_min_interval_s=5.0，3 帧必须远快于 5 s 全部建完。
        nav = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(map_min_interval_s=5.0, map_max_kf_per_batch=1,
                                loop_closure=False, stereo_backend="sgbm")
        )
        for k in range(3):
            nav._commit_keyframe(k, pts, Batch0OnlineFixesTest._pose(float(k), 0.0),
                                 None, float(k), "new", None, None, None, (g, g))
        th = threading.Thread(target=nav._mapping_loop, daemon=True)
        t0 = time.perf_counter()
        th.start()
        try:
            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline and nav._map_updates < 3:
                time.sleep(0.01)
            elapsed = time.perf_counter() - t0
            self.assertEqual(nav._map_updates, 3)
            self.assertLess(elapsed, 2.5)
            self.assertGreaterEqual(nav._map_throttle_skips, 2)
        finally:
            nav._stop.set()
            nav._map_event.set()
            th.join(timeout=2.0)
        self.assertEqual(nav._map_backlog_seen, 0)
        self.assertEqual(nav._errors, [])

        # 2) compute() 期间新帧入队（无截断）：第二轮同样跳过节流。
        nav_c = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(map_min_interval_s=5.0, map_max_kf_per_batch=4,
                                loop_closure=False, stereo_backend="sgbm")
        )
        orig_compute = nav_c.session.compute
        calls_c = [0]

        def _compute_push_second(est, snap):
            calls_c[0] += 1
            if calls_c[0] == 1:
                nav_c._commit_keyframe(1, pts, Batch0OnlineFixesTest._pose(1.0, 0.0),
                                       None, 1.0, "new", None, None, None, (g, g))
            return orig_compute(est, snap)

        nav_c._commit_keyframe(0, pts, Batch0OnlineFixesTest._pose(0.0, 0.0),
                               None, 0.0, "new", None, None, None, (g, g))
        with mock.patch.object(nav_c.session, "compute", side_effect=_compute_push_second):
            th_c = threading.Thread(target=nav_c._mapping_loop, daemon=True)
            th_c.start()
            try:
                deadline = time.perf_counter() + 3.0
                while time.perf_counter() < deadline and nav_c._map_updates < 2:
                    time.sleep(0.01)
                self.assertEqual(nav_c._map_updates, 2)
                self.assertGreaterEqual(nav_c._map_throttle_skips, 1)
            finally:
                nav_c._stop.set()
                nav_c._map_event.set()
                th_c.join(timeout=2.0)
        self.assertEqual(nav_c._map_backlog_seen, 0)

        # 3) 非积压态：节流窗口内不提前 compute，也不反复 set map_ev 造成 CPU 空转。
        class _CountingEvent(threading.Event):
            def __init__(self) -> None:
                super().__init__()
                self.waits: list[float | None] = []

            def wait(self, timeout: float | None = None) -> bool:
                self.waits.append(timeout)
                return super().wait(timeout)

        nav_t = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(map_min_interval_s=0.35, map_max_kf_per_batch=4,
                                loop_closure=False, stereo_backend="sgbm")
        )
        ev = _CountingEvent()
        nav_t._map_event = ev
        nav_t._commit_keyframe(0, pts, Batch0OnlineFixesTest._pose(0.0, 0.0),
                               None, 0.0, "new", None, None, None, (g, g), map_ev=ev)
        th_t = threading.Thread(target=nav_t._mapping_loop, args=(nav_t._gen, nav_t._stop, ev), daemon=True)
        th_t.start()
        try:
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline and nav_t._map_updates < 1:
                time.sleep(0.01)
            self.assertEqual(nav_t._map_updates, 1)
            waits_before = len(ev.waits)
            nav_t._commit_keyframe(1, pts, Batch0OnlineFixesTest._pose(1.0, 0.0),
                                   None, 0.05, "new", None, None, None, (g, g), map_ev=ev)
            time.sleep(0.15)
            self.assertEqual(nav_t._map_updates, 1)
            self.assertFalse(ev.is_set())
            self.assertLessEqual(len(ev.waits) - waits_before, 3)
            deadline = time.perf_counter() + 1.5
            while time.perf_counter() < deadline and nav_t._map_updates < 2:
                time.sleep(0.01)
            self.assertEqual(nav_t._map_updates, 2)
            self.assertEqual(nav_t._map_throttle_skips, 0)
        finally:
            nav_t._stop.set()
            ev.set()
            th_t.join(timeout=2.0)

    def test_throttle_counters_exist_and_reset(self) -> None:
        """两个自适应计数器必须在 _reset 里初始化（否则首次读取 AttributeError）。"""
        h = Harness(armed=False)
        self.assertEqual(h.nav._map_backlog_seen, 0)
        self.assertEqual(h.nav._map_throttle_skips, 0)
class ThreadsTest(unittest.TestCase):
    def test_slow_map_rebuild_does_not_block_status_or_control(self) -> None:
        # 实机：853 帧回环后一次重建 >1 s，旧实现握着 _nav_lock，status 请求 30 s 超时、控制线程停拍。
        h = Harness(armed=False, vz=0.5)
        real = nav_online.NavSession.compute
        gate = threading.Event()

        def slow(self, est, snap):
            gate.set()
            time.sleep(1.5)
            return real(self, est, snap)

        with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)),                 mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()),                 mock.patch.object(nav_online.NavSession, "compute", slow):
            h.nav.start()
            try:
                self.assertTrue(gate.wait(5.0))
                t0 = time.perf_counter()
                h.nav.status()
                h.nav._control_tick(time.monotonic())
                self.assertTrue(h.nav.cancel()["ok"])
                self.assertLess(time.perf_counter() - t0, 0.3)
            finally:
                h.nav.stop()

    def test_end_to_end_keyframes_map_and_shutdown(self) -> None:
        h = Harness(armed=False, vz=0.5)
        with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)),                 mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
            h.nav.start()
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and h.nav.status()["map_updates"] < 2:
                    time.sleep(0.05)
                self.assertTrue(h.nav.explore()["ok"])
                time.sleep(0.3)
                st = h.nav.status()
                cfg_used = h.nav.cfg
            finally:
                h.nav.stop()
        self.assertGreaterEqual(st["keyframes"], 2)
        self.assertGreaterEqual(st["map_updates"], 2)
        self.assertEqual(st["pose_source"], "dead_reckoning+loop_closure")
        self.assertEqual(st["loop_closure"]["keyframes"], st["keyframes"])
        self.assertEqual(st["pose_state"], "localized")
        self.assertGreater(st["odometry_distance_m"], 0.0)
        # 静默封顶的现场读数：有新报文在流 → 静默时长接近 0、丢弃量必须是 0。
        ho = st["odometry_holdout"]
        self.assertEqual((ho["zoh_max_s"], ho["zoh_fade_s"]), (2.5, 1.0))
        self.assertLess(ho["last_sample_age_s"], 0.5)
        self.assertEqual((ho["dropped_s"], ho["dropped_m"]), (0.0, 0.0))
        self.assertEqual(st["drive_block"], "autonomy_not_armed")
        self.assertEqual(h.moves, [])
        self.assertEqual(st["errors"], [])
        # 实测频率必须与「配置频率」**并排**出现在 status 里（声明值 != 生效值的第二例）。
        rt = st["rates"]
        # 目标值必须**跟着配置走**：测试台自己把 stereo_period_s 调成 0.05（20 Hz），
        # 这里写死 10.0 就会红 —— 而红得对，说明字段没被写死。
        self.assertEqual(rt["pose_hz_target"], cfg_used.pose_hz)
        self.assertEqual(rt["stereo_hz_target"], round(1.0 / cfg_used.stereo_period_s, 2))
        for k in ("pose_hz", "stereo_hz", "keyframe_hz", "pose_gap_p50_s",
                  "stereo_gap_p50_s", "stereo_ticks", "samples"):
            self.assertIn(k, rt, "status()[\"rates\"] 少了 %s" % k)
        # 跑起来了就三个表都该有样本；没样本说明打点位置挪了。
        self.assertGreaterEqual(rt["samples"]["pose"], 2)
        self.assertGreaterEqual(rt["samples"]["stereo"], 1)
        self.assertGreaterEqual(rt["samples"]["keyframe"], 1)
        self.assertIsNotNone(h.nav.grid_png())
        view, ng = h.nav.grid_view(), h.nav.session.ng
        self.assertEqual((view["rows"], view["cols"]), ng.grid.shape)
        # UI 用这套元数据把点击像素换成导航系世界米，必须与 NavGrid.to_world 一致。
        r, c = view["rows"] // 3, view["cols"] // 2
        o, res, s = view["origin_xy_track_m"], view["resolution_track_m"], view["world_scale"]
        ui_xy = ((o[0] + (c + 0.5) * res) * s, (o[1] + (view["rows"] - 1 - r + 0.5) * res) * s)
        self.assertEqual(tuple(round(v, 9) for v in ui_xy), tuple(round(v, 9) for v in ng.to_world((r, c))))
        self.assertEqual(ng.to_cell(ui_xy), (r, c))
    def test_grid_view_layers(self) -> None:
        """栅格底图图层。

        最要紧的一条是 **tristate 必须与加图层之前逐位一致** —— 这套东西是纯显示，
        改它绝不能动到既有那张图。golden 门管的是建图，本条管的是渲染。
        """
        import base64
        import cv2
        h = Harness(armed=False)
        with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
             mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
            h.nav.start()
            try:
                time.sleep(0.4)
            finally:
                h.nav.stop()

        def decode(view):
            return cv2.imdecode(np.frombuffer(base64.b64decode(view["png_base64"]), np.uint8),
                                cv2.IMREAD_COLOR)

        ng = h.nav.session.ng
        base = h.nav.grid_view()
        self.assertEqual(base["layer"], "tristate")
        # 与显式指定同名层必须一致
        self.assertTrue(np.array_equal(decode(base), decode(h.nav.grid_view("tristate"))))
        # 与手写的旧算法逐位一致 —— 只允许**覆盖层**那几个像素不同（位姿红点/目标绿点/
        # 路径蓝线是加图层之前就有的，画在底图之上）。逐格断言"只有这些像素不同"，
        # 而不是"完全相同"，否则这条测试在有位姿时必然失败。
        g = ng.grid
        expect = np.full(g.shape + (3,), 90, np.uint8)
        expect[g == nav_online.FREE] = (170, 170, 170)
        expect[g == nav_online.OCC] = (0, 0, 0)
        expect[ng.center] = (255, 255, 255)
        got = decode(base)
        diff = (got != expect).any(axis=2)
        overlay_bgr = {(0, 0, 255), (0, 200, 0), (255, 120, 0)}   # 位姿 / 目标 / 路径
        bad = [tuple(int(v) for v in got[r, c])
               for r, c in zip(*np.nonzero(diff)) if tuple(int(v) for v in got[r, c]) not in overlay_bgr]
        self.assertEqual(bad, [], f"tristate 底图被改了，共 {int(diff.sum())} 格不是覆盖层色：{bad[:6]}")

        for layer in ("surface", "bands", "clearance"):
            v = h.nav.grid_view(layer)
            self.assertIsNotNone(v, layer)
            self.assertEqual(v["layer"], layer)
            img = decode(v)
            self.assertEqual(img.shape, g.shape + (3,), layer)
            self.assertIn("ramp", v)
            # 不同图层必须画出不同的东西，否则说明图层接错了累加器
            self.assertFalse(np.array_equal(img, decode(base)), f"{layer} 与三态图相同")
            self.assertGreater(len(np.unique(img.reshape(-1, 3), axis=0)), 1, layer)

        with self.assertRaisesRegex(ValueError, "layer"):
            h.nav.grid_view("nope")

    def test_grid_view_layers_survive_nan(self) -> None:
        """NaN 必须在转 uint8 **之前**清掉：``(NaN*255).astype(uint8)`` 是未定义行为，
        会打出 ``invalid value encountered in cast`` 并写出垃圾像素。"""
        import warnings
        f = np.array([[0.0, np.nan, 1.0], [np.inf, 0.5, np.nan]], np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            img, ramp = nav_online._ramp_layer(
                f, 1.0, lambda v: np.isfinite(v), 0.0, 1.0, "m")
        self.assertEqual(img.shape, (2, 3, 3))
        # 有限值是 0.0 / 1.0 / 0.5 三格（nan 与 inf 都不算）
        self.assertEqual(ramp["valid_cells"], 3)
        self.assertEqual(tuple(img[0, 1]), (70, 70, 70))  # NaN → 灰，不是垃圾色
        self.assertEqual(tuple(img[1, 0]), (70, 70, 70))  # Inf → 灰

    def test_grid_view_layers_without_hmd(self) -> None:
        """未知图层必须**抛错**而不是静默回落到三态 —— 否则调用方以为自己看的是
        新图层，实际拿到旧图。回落白名单是 HTTP 层（process.py）的事，两者职责不同。"""
        h = Harness(armed=False)
        with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
             mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
            h.nav.start()
            try:
                time.sleep(0.3)
            finally:
                h.nav.stop()
        if h.nav.session.ng is None:
            self.skipTest("没有栅格，跳过")
        with self.assertRaises(ValueError):
            h.nav.grid_view("__definitely_not_a_layer__")

    def test_grid_view_layers_exposed_to_service(self) -> None:
        from neko_anyadance_body.backend.nav_online import _GRID_LAYERS
        self.assertIn("tristate", _GRID_LAYERS)
        self.assertIn("surface", _GRID_LAYERS)
        self.assertIn("prior", _GRID_LAYERS)
        # 图层名是白名单，HTTP 层按它回落；写成集合会丢顺序，这里只查内容
        self.assertEqual(set(_GRID_LAYERS) & {"tristate", "prior", "surface", "bands", "clearance"},
                         set(_GRID_LAYERS))

    def test_prior_layer_marks_what_the_prior_actually_filled(self) -> None:
        """``prior`` 图层：亮色 = 先验**真补进去**的格，暗色 = 先验有意见但 live 已有证据。

        这一层是"先验注入到底生效了没有"的唯一肉眼入口 —— 没有它，``applied_mask``
        只有 status 里的计数，看不出补在哪、跟 live 冲突在哪。
        """
        import base64 as b64
        import cv2
        from neko_anyadance_body.backend.nav_prior import PriorConsumer, PriorConfig, project_prior
        from tests.test_nav_prior import make_grid, sample_prior, cell_of, SAMPLE_XY
        import tempfile as _tf

        with _tf.TemporaryDirectory() as tmp:
            wdir = Path(tmp) / "wrld_x"
            h = Harness(armed=False)
            h.nav._prior = PriorConsumer(
                PriorConfig(), wdir, world_scale=S,
                pose_of=lambda k: None,
                pose_of_old=lambda sid, kf: None, table_base=lambda sid: None)
            ovl = project_prior(sample_prior(), np.eye(2), np.zeros(2))
            h.nav._prior._overlay = ovl
            h.nav.session.ng = make_grid(world_scale=S)      # 全 UNK 的会话帧栅格
            # live 先看了一格：先把先验唯一的 OCC 格改成 live FREE（先验不许动它）
            r, c = cell_of(h.nav.session.ng, *SAMPLE_XY[4])
            h.nav.session.ng.grid[r, c] = nav_online.FREE
            ovl.apply_into(h.nav.session.ng)
            view = h.nav.grid_view("prior")
            img = cv2.imdecode(np.frombuffer(b64.b64decode(view["png_base64"]), np.uint8),
                               cv2.IMREAD_COLOR)                       # BGR，与后端 _PRIOR_COLORS 同序
            self.assertTrue(view["ramp"]["available"])
            self.assertEqual(view["ramp"]["applied_free"], 4)
            self.assertEqual(view["ramp"]["applied_occ"], 0)           # 被 live free 挡住了
            self.assertEqual(view["ramp"]["not_applied"], 1)
            r, c = cell_of(h.nav.session.ng, *SAMPLE_XY[0])
            self.assertEqual(tuple(int(v) for v in img[r, c]), (150, 225, 150), "先验补 free 应是亮绿")
            r, c = cell_of(h.nav.session.ng, *SAMPLE_XY[4])
            self.assertEqual(tuple(int(v) for v in img[r, c]), (50, 50, 130), "未采纳的先验障碍应是暗红")
            r, c = cell_of(h.nav.session.ng, -1.5, -1.5)               # 先验范围外
            self.assertEqual(tuple(int(v) for v in img[r, c]), (90, 90, 90), "先验不知道的格保持 unknown 灰")

    def test_prior_layer_occ_color_is_red_not_blue(self) -> None:
        """BGR 陷阱回归：``cv2.imencode`` 认 BGR，写 RGB 会让"先验障碍"显示成蓝色。

        triatate / 灰阶那几层看不出来（对称色），彩色层才暴露 —— 用一组已知格把它钉住。
        """
        import base64 as b64
        import cv2
        from neko_anyadance_body.backend.nav_prior import (L_OCC, PriorMap, PriorConsumer,
                                                           PriorConfig, project_prior)
        from tests.test_nav_prior import make_grid, cell_of
        with tempfile.TemporaryDirectory() as tmp:
            h = Harness(armed=False)
            h.nav._prior = PriorConsumer(PriorConfig(), Path(tmp) / "w", world_scale=S,
                                         pose_of=lambda k: None)
            lab = np.zeros((40, 40), np.uint8)
            lab[15, 20] = L_OCC
            ovl = project_prior(PriorMap(labels=lab, origin_xy=np.array([-2.0, -2.0]), res_m=0.1,
                                         world_scale=S, base_sid="R", meta={}, path=Path("x")),
                                np.eye(2), np.zeros(2))
            h.nav._prior._overlay = ovl
            h.nav.session.ng = make_grid(world_scale=S)
            ovl.apply_into(h.nav.session.ng)
            img = cv2.imdecode(np.frombuffer(b64.b64decode(
                h.nav.grid_view("prior")["png_base64"]), np.uint8), cv2.IMREAD_COLOR)
            r, c = cell_of(h.nav.session.ng, 0.05, -0.45)
            b, g, rr = (int(v) for v in img[r, c])
            self.assertEqual((rr, g, b), (225, 60, 60), f"先验障碍应显示为红，实际 RGB=({rr},{g},{b})")

    def test_prior_layer_without_prior_is_honest(self) -> None:
        import base64 as b64
        import cv2
        h = Harness(armed=False)
        h.nav.session.ng = None                      # 未建图 → grid_view 直接 None
        h.nav._prior = None
        self.assertIsNone(h.nav.grid_view("prior"))
        from neko_anyadance_body.backend.nav_prior import PriorConsumer, PriorConfig
        from tests.test_nav_prior import make_grid
        h.nav._prior = PriorConsumer(PriorConfig(), Path("nowhere"), world_scale=S,
                                     pose_of=lambda k: None)
        h.nav.session.ng = make_grid(world_scale=S)
        # 还没跑过第一次栅格化 ⇒ 状态是 idle（建图线程一调 overlay() 就变 no_prior）
        self.assertEqual(h.nav.grid_view("prior")["ramp"]["reason"], "idle")
        self.assertIsNone(h.nav._prior.overlay())        # 没有先验文件 ⇒ 一格都不注入
        view = h.nav.grid_view("prior")
        self.assertFalse(view["ramp"]["available"])
        self.assertEqual(view["ramp"]["reason"], "no_prior")
        decoded = cv2.imdecode(np.frombuffer(b64.b64decode(view["png_base64"]), np.uint8),
                              cv2.IMREAD_COLOR)
        self.assertEqual(tuple(int(v) for v in decoded[0, 0]), (90, 90, 90))

    def test_session_is_persisted_to_world_memory(self) -> None:
        from neko_anyadance_body.backend.nav_memory import MemoryConfig, NavMemoryStore, world_dir_name
        with tempfile.TemporaryDirectory() as tmp:
            store = NavMemoryStore(Path(tmp), MemoryConfig(min_session_keyframes=1))
            h = Harness(armed=False, vz=0.5)
            h.nav.memory = store
            h.nav._world_identity = lambda: {"world_key": "wrld_test", "world_name": "t", "world_source": "manual"}
            with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)),                     mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
                h.nav.start()
                try:
                    self.assertEqual(h.nav.status()["memory"]["status"], "recording")
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and h.nav.status()["keyframes"] < 3:
                        time.sleep(0.05)
                    # ⚠️ 这里必须**当场**断言，不能等到下面 assertGreaterEqual。
                    # 原来的写法是：等 5s 拿不到 3 帧就静默退出循环，然后错误延后
                    # 两三个断言才爆出来，消息还与真因无关（曾经只剩 "+ complete"，
                    # 被 _run_tests.py 的 [:160] 截断 + GBK 控制台双重毁掉，
                    # 真实断言完全看不见）。一条 flaky 测试每复发一次就要重新
                    # 取证一次，这行断言就是把那笔账一次性付掉。
                    #
                    # 余量参考：隔离跑整条用例约 0.8s，预算 5.0s（6 倍）。
                    # **所以这条一旦触发就不是"机器慢"**，是建图线程真的卡住了。
                    n_kf = h.nav.status()["keyframes"]
                    self.assertGreaterEqual(
                        n_kf, 3,
                        f"等 5.0s 只产出 {n_kf} 个关键帧（隔离跑约 0.8s / 预算 5.0s）。"
                        "若确认非机器慢，用 research/tools/_flaky_nav_online.py 取证。")
                finally:
                    h.nav.stop()
            wid = world_dir_name("wrld_test")
            sessions = store.list_sessions(wid)
            self.assertEqual(len(sessions), 1)
            info = store.session(wid, sessions[0]["session_id"])
            # 把 error 带进断言消息：这条曾经只报 "'error' != 'complete'"，
            # 看不到写盘线程到底抛了什么（`SessionWriter._run` 把异常吞进 _meta["error"]）。
            self.assertEqual(info["status"], "complete",
                             f"会话状态异常，error={info.get('error')!r}")
            self.assertGreaterEqual(info["keyframes"], 3)
            self.assertEqual(info["baseline_m"], 0.126)
            self.assertEqual(info["world_scale"], S)
            poses = store.load_poses(wid, sessions[0]["session_id"])
            self.assertEqual(len(poses["ids"]), info["keyframes"])
            self.assertIsNone(store.active_status())

    def test_stop_hands_sid_to_align_thread_body(self) -> None:
        """stop() 顺序回归：``_end_memory`` 先把 ``_mem`` 清掉，采纳线程体必须收到 stop 捕获的 sid。

        2026-10-05 live 实测指纹：``xsession_align == {"ok": false, "reason": "memory_gone"}``
        ——采纳**从未真正跑过**（旧测试直接调线程体，绕开了真实 stop 顺序）。
        这里用 spy 替线程体、断言实参（无时序依赖）：sid 必须非空、world_dir 必须是 tracker 的目录。
        """
        import types as _types
        seen: dict = {}
        wd = Path("wrld_probe_dir")                  # 只作实参比对，不碰盘
        h = Harness(armed=False)
        # 模拟"内存会话还活着"：不接 memory store（少一层集成面，测的就是 stop 的顺序约定：
        # stop 必须在 _end_memory 清掉 _mem 之前把 sid 抓下来）。
        h.nav._mem = _types.SimpleNamespace(session_id="SID_PROBE")
        h.nav._xs = _types.SimpleNamespace(
            world_dir=wd, write_back=lambda *a, **k: {"written": True},
            status=lambda: {"active": True, "reason": "ok"})
        with mock.patch.object(h.nav, "_align_xsession",
                               side_effect=lambda sid, world_dir, *a, **kw: seen.update(
                                   sid=sid, wd=world_dir, kw=kw)):
            h.nav.stop()
        if h.nav._align_thread is not None:
            h.nav._align_thread.join(timeout=5.0)
        self.assertEqual(seen.get("sid"), "SID_PROBE", f"线程体没拿到 sid（memory_gone 的根因）：{seen}")
        self.assertEqual(seen.get("wd"), wd)
        self.assertEqual(seen["kw"].get("gen"), h.nav._gen)
        self.assertIsNot(seen["kw"].get("xsession_cfg"), h.nav.cfg.xsession)

    def test_unknown_world_runs_without_memory(self) -> None:
        from neko_anyadance_body.backend.nav_memory import NavMemoryStore
        with tempfile.TemporaryDirectory() as tmp:
            h = Harness(armed=False)
            h.nav.memory = NavMemoryStore(Path(tmp))
            h.nav._world_identity = lambda: {"world_key": None}
            h.nav.start()
            try:
                self.assertEqual(h.nav.status()["memory"], {"active": False, "reason": "world_unknown"})
            finally:
                h.nav.stop()
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_confirmed_constraints_feed_prior_consumer(self) -> None:
        """P0.3b 先验消费接线：建图线程把 ``on_keyframe`` 的确认约束喂进 PriorConsumer。

        先验（世界系）能不能注入，全靠这批约束估出的 gauge；旧实现把返回值丢了，
        这一步断了在线消费就永远是 no gauge（空转不报错，只有 status 能看出来）。
        """
        from neko_anyadance_body.backend.nav_memory import MemoryConfig, NavMemoryStore
        from neko_anyadance_body.backend.nav_prior import PriorConsumer

        class FakeTracker:
            def __init__(self, cfg, world_dir, sid, session_dir=None, world_scale=None):
                self.world_dir = Path(world_dir)
                self.seen: list[int] = []

            def status(self):
                return {"active": True, "reason": "ok"}

            def write_back(self, table):
                return {"written": False}

            def on_keyframe(self, k, feat, dist, R, refresh):
                self.seen.append(int(k))
                return [{"new_sid": "S", "new_kf": int(k), "old_sid": "O", "old_kf": 0,
                         "inliers": 40, "t_ab": [0.0, 0.0, 0.0], "R_ab": np.eye(3).tolist()}]

            def old_pose(self, sid, kf):
                return np.eye(3), np.zeros(2)

            def table_base(self, sid):
                return "O"

        with tempfile.TemporaryDirectory() as tmp:
            h = Harness(armed=False, vz=0.5)
            h.nav.memory = NavMemoryStore(Path(tmp), MemoryConfig(min_session_keyframes=1))
            h.nav._world_identity = lambda: {"world_key": "wrld_test", "world_name": "t",
                                             "world_source": "manual"}
            with mock.patch.object(nav_online, "XSessionTracker", FakeTracker),                     mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)),                     mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
                h.nav.start()
                try:
                    self.assertIsInstance(h.nav._prior, PriorConsumer)
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and h.nav.status()["prior"]["n_constraints"] < 1:
                        time.sleep(0.05)
                    st = h.nav.status()["prior"]
                finally:
                    h.nav.stop()
        self.assertGreaterEqual(st["n_constraints"], 1,
                                f"确认约束没进先验消费（n={st['n_constraints']}）：{st}")
        self.assertEqual(st["state"], "no_prior", "临时世界没有 prior/ ⇒ 如实报 no_prior")

    def test_external_hmd_yaw_snap_reported(self) -> None:
        h = Harness(armed=False)
        yaw = {"deg": 0.0}
        h.sensors.hmd_rotation = lambda: hmd_yaw(yaw["deg"])
        with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)),                 mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
            h.nav.start()
            try:
                time.sleep(0.3)
                self.assertEqual(h.nav.status()["hmd_yaw_jumps"], [])
                yaw["deg"] = 90.0
                time.sleep(0.3)
                jumps = h.nav.status()["hmd_yaw_jumps"]
            finally:
                h.nav.stop()
        self.assertEqual(len(jumps), 1)
        self.assertAlmostEqual(jumps[0]["delta_deg"], 90.0, delta=0.5)

    def test_sensor_open_failure_reported(self) -> None:
        h = Harness()

        class Broken(FakeSensors):
            def open(self) -> dict:
                raise RuntimeError("SteamVR not running")

        h.nav._sensors_factory = Broken
        h.nav.start()
        time.sleep(0.2)
        st = h.nav.status()
        h.nav.stop()
        self.assertTrue(any("SteamVR not running" in e for e in st["errors"]))
        self.assertEqual(st["pose_state"], "unknown")

    def test_baseline_mismatch_reported_but_keeps_running(self) -> None:
        h = Harness(armed=False)
        h.sensors.baseline_m = 0.063          # 发行版驱动
        with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)),                 mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
            h.nav.start()
            try:
                time.sleep(0.2)
                st = h.nav.status()
            finally:
                h.nav.stop()
        self.assertIs(st["baseline_check"]["ok"], False)
        self.assertTrue(any(e.startswith("baseline_mismatch") for e in st["errors"]))
        self.assertEqual(st["pose_state"], "localized")

    def test_baseline_ok_has_no_error(self) -> None:
        h = Harness(armed=False)
        with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)),                 mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
            h.nav.start()
            try:
                time.sleep(0.2)
                st = h.nav.status()
            finally:
                h.nav.stop()
        self.assertIs(st["baseline_check"]["ok"], True)
        self.assertFalse(any(e.startswith("baseline_mismatch") for e in st["errors"]))


class ConfigSurfaceTest(unittest.TestCase):
    def test_avatar_scale_factor(self) -> None:
        ref = 1.2577
        self.assertEqual(nav_online.avatar_scale_factor({}, ref), (1.0, "none"))
        self.assertEqual(nav_online.avatar_scale_factor({"/avatar/eyeheight": 1.4}, 0.0), (1.0, "disabled"))
        f, src = nav_online.avatar_scale_factor({"EyeHeightAsMeters": 1.4, "/avatar/eyeheight": 2.0,
                                                 "ScaleFactor": 3.0}, ref)
        self.assertEqual(src, "EyeHeightAsMeters")
        self.assertAlmostEqual(f, 1.4 / ref)
        self.assertEqual(nav_online.avatar_scale_factor({"ScaleFactor": 1.1131}, ref), (1.1131, "ScaleFactor"))
        # 坏值（非数、0、离谱倍数）跳过，落到下一个来源或不缩放。
        self.assertEqual(nav_online.avatar_scale_factor({"EyeHeightAsMeters": 0.0, "ScaleFactor": "x"}, ref),
                         (1.0, "none"))
        self.assertEqual(nav_online.avatar_scale_factor({"/avatar/eyeheight": float("nan"), "ScaleFactor": 2.0},
                                                        ref), (2.0, "ScaleFactor"))

    def test_avatar_scale_applied_once_per_start(self) -> None:
        snap = {"/avatar/eyeheight": 1.4}
        nav = Harness(armed=False, avatar=snap).nav
        nav._avatar_snapshot = lambda: dict(snap)
        base = nav.cfg.world_scale
        f = 1.4 / 1.2577
        for _ in range(2):                       # 重开会话不叠乘
            nav._apply_avatar_scale(dict(snap))
            self.assertAlmostEqual(nav.cfg.world_scale, base * f)
            self.assertAlmostEqual(nav.cfg.mapper.world_scale, base * f)
            self.assertAlmostEqual(nav.cfg.loop.world_scale, base * f)
        self.assertEqual(nav.cfg.osc_speed_scale, OnlineNavConfig().osc_speed_scale)   # DR 的 k 不动
        self.assertFalse(nav._read_avatar_scale()["changed"])
        snap["/avatar/eyeheight"] = 1.2577       # 会话中改回默认：报 changed，读数本身不改已用的尺度
        self.assertTrue(nav._read_avatar_scale()["changed"])
        snap["/avatar/eyeheight"] = 1.4 * 1.008  # 1% 以内不算变
        self.assertFalse(nav._read_avatar_scale()["changed"])
        self.assertAlmostEqual(nav.cfg.world_scale, base * f)
        nav._apply_avatar_scale({})              # 收不到眼高 ⇒ 回到配置原值
        self.assertEqual(nav.cfg.world_scale, base)
        nav.cfg = OnlineNavConfig(world_scale=0.9, avatar_ref_eye_height_m=0.0)   # 外部换 cfg 以新值为准；0 = 关
        nav._apply_avatar_scale(dict(snap))
        self.assertEqual(nav.cfg.world_scale, 0.9)

    def test_rescale_waits_for_settle_then_restarts(self) -> None:
        """会话中缩放偏离 >1%：读数稳住 2 s 才重开（拖动手势是连续变的），重开后 world_scale 跟新眼高。"""
        snap = {"/avatar/eyeheight": 1.4}
        nav = Harness(armed=False, avatar=snap).nav
        nav._avatar_snapshot = lambda: dict(snap)
        nav._apply_avatar_scale(dict(snap))
        calls: list[dict] = []
        with mock.patch.object(nav_online.threading, "Thread") as T:
            T.side_effect = lambda target, args, **kw: mock.Mock(start=lambda: calls.append(args[0]))
            nav._watch_avatar_scale(0.0)
            snap["/avatar/eyeheight"] = 1.30         # 拖动中
            nav._watch_avatar_scale(1.0)
            snap["/avatar/eyeheight"] = 1.2577
            nav._watch_avatar_scale(2.0)
            nav._watch_avatar_scale(3.0)
            self.assertEqual(calls, [])            # 1.2577 才看到 1 s
            self.assertTrue(nav.status()["avatar_scale"]["changed"])
            nav._watch_avatar_scale(4.0)
            self.assertEqual(len(calls), 1)
            nav._watch_avatar_scale(5.0)           # 重开进行中不再触发
            self.assertEqual(len(calls), 1)
        nav._rescaling = False
        # 真跑一次重开：stop+start，记录一条，world_scale 回到 S × 1.0。
        with mock.patch.object(type(nav), "running", new_callable=mock.PropertyMock, return_value=True),                 mock.patch.object(nav, "stop") as stop,                 mock.patch.object(nav, "start", side_effect=lambda **kw: nav._apply_avatar_scale(dict(snap))) as start:
            nav._start_args = {"record": True, "record_images": False}
            nav._rescale_restart(calls[0])
        stop.assert_called_once()
        start.assert_called_once_with(record=True, record_images=False)
        r = nav._rescales[-1]
        self.assertAlmostEqual(r["from_factor"], 1.4 / 1.2577, places=4)
        self.assertEqual((r["to_factor"], r["world_scale"]), (1.0, S))
        self.assertFalse(nav._rescaling)

    def test_rescale_skipped_if_user_stopped(self) -> None:
        nav = Harness(armed=False).nav
        nav._stop.set()
        with mock.patch.object(type(nav), "running", new_callable=mock.PropertyMock, return_value=True),                 mock.patch.object(nav, "start") as start:
            nav._rescale_restart({"factor": 1.0})
        start.assert_not_called()
        self.assertEqual(nav._rescales, [])

    def test_world_scale_single_source(self) -> None:
        c = OnlineNavConfig(world_scale=0.9)
        self.assertEqual((c.mapper.world_scale, c.loop.world_scale), (0.9, 0.9))
        c = OnlineNavConfig(world_scale=0.8, mapper=MapperConfig(world_scale=0.5))
        self.assertEqual(c.mapper.world_scale, 0.8)
        self.assertEqual(KeyframePolicy(c).scale, 0.8)

    def test_check_baseline(self) -> None:
        c = OnlineNavConfig()
        self.assertTrue(check_baseline(0.1262, c)["ok"])
        self.assertFalse(check_baseline(0.063, c)["ok"])
        self.assertFalse(check_baseline(float("nan"), c)["ok"])
        self.assertIsNone(check_baseline(0.063, OnlineNavConfig(expected_baseline_m=0.0))["ok"])

    def test_config_keys_match_backend_fields(self) -> None:
        for spec, cls in ((config.NAVMESH_ONLINE_KEYS, OnlineNavConfig), (config.NAVMESH_MAPPER_KEYS, MapperConfig),
                          (config.NAVMESH_LOOP_KEYS, LoopConfig), (config.NAVMESH_PRIOR_KEYS, PriorConfig)):
            names = {f.name: f for f in fields(cls)}
            for key, (kind, _lo, _hi) in spec.items():
                self.assertIn(key, names, f"{cls.__name__}.{key}")
                self.assertIsInstance(getattr(cls(), key), kind, f"{cls.__name__}.{key}")
            self.assertNotIn("world_scale", spec)

    def test_defaults_equal_backend_defaults(self) -> None:
        c = OnlineNavConfig.from_plugin(config.BodyConfig.from_mapping({}).navmesh)
        self.assertEqual(c, OnlineNavConfig())

    def test_body_toml_round_trip(self) -> None:
        with (Path(__file__).resolve().parents[1] / "body.toml").open("rb") as fh:
            nav = config.BodyConfig.from_mapping(tomllib.load(fh)).navmesh
        c = OnlineNavConfig.from_plugin(nav)
        self.assertEqual((c.world_scale, c.expected_baseline_m, c.mapper.range_m), (0.755, 0.126, 5.0))

    def test_overrides_and_validation(self) -> None:
        nav = config.BodyConfig.from_mapping({"navmesh": {
            "world_scale": 0.8, "kf_dist_m": 0.5, "stop_min_pts": 20, "loop_closure": False,
            "map_adaptive_refresh": False,
            "mapper": {"range_m": 4.0, "ray_clear": False}, "loop": {"min_inliers": 40},
            "prior": {"min_constraints": 12, "max_pos_med_m": 0.25}}}).navmesh
        c = OnlineNavConfig.from_plugin(nav)
        self.assertEqual((c.world_scale, c.kf_dist_m, c.stop_min_pts, c.loop_closure), (0.8, 0.5, 20, False))
        self.assertFalse(c.map_adaptive_refresh)
        self.assertEqual((c.mapper.range_m, c.mapper.ray_clear, c.mapper.world_scale), (4.0, False, 0.8))
        self.assertEqual((c.loop.min_inliers, c.loop.world_scale), (40, 0.8))
        self.assertEqual((c.prior.min_constraints, c.prior.max_pos_med_m), (12, 0.25))
        for bad in ({"world_scale": 0}, {"kf_dst_m": 0.5}, {"mapper": {"world_scale": 0.9}},
                    {"mapper": {"range_m": "far"}}, {"loop": {"min_inliers": 1.5}}, {"mapper": 3},
                    {"prior": {"max_pos_med_m": "tight"}}, {"prior": 1}):
            with self.assertRaises(ValueError, msg=str(bad)):
                config.BodyConfig.from_mapping({"navmesh": bad})


class RecorderTest(unittest.TestCase):
    def run_session(self, root: Path | None, record: bool, frozen_osc: bool = False,
                    record_images: bool = False, avatar: dict | None = None, decoupled: bool = True) -> dict:
        h = Harness(armed=False, vz=0.5, record_root=root, frozen_osc=frozen_osc, avatar=avatar,
                    decoupled=decoupled)
        with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)),                 mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
            h.nav.start(record=record, record_images=record_images)
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and h.nav.status()["keyframes"] < 3:
                    time.sleep(0.05)
            finally:
                st = h.nav.stop()
        return st

    def test_default_off_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            st = self.run_session(Path(d), record=False)
            self.assertIsNone(st["recording"])
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_recording_has_everything_needed_to_replay(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            st = self.run_session(Path(d), record=True, frozen_osc=True,
                                  avatar={"avatar_id": "avtr_x", "/avatar/eyeheight": 1.4})
            rec = st["recording"]
            self.assertEqual(rec["stopped"], "closed")
            out = Path(rec["dir"])
            self.assertEqual(out.parent, Path(d))
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertIn("mapper", meta["config"])
            ev = [json.loads(x) for x in (out / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            kfs = [e for e in ev if e["kind"] == "kf"]
            self.assertEqual(ev[0]["kind"], "sensors")
            self.assertAlmostEqual(ev[0]["baseline_m"], FakeSensors.baseline_m)
            # 录到的关键帧数与状态一致、id 连续，每个都有点云文件。
            self.assertEqual([e["k"] for e in kfs], list(range(st["keyframes"])))
            self.assertTrue(all(isinstance(e["refresh"], bool) for e in kfs))
            self.assertGreaterEqual(len(kfs), 3)
            for e in kfs:
                with np.load(out / "kf" / f"{e['k']:06d}.npz") as z:
                    self.assertEqual(z["pts"].shape, ground_and_wall(None).shape)
                    self.assertEqual(z["T_dr"].shape, (4, 4))
            # 每个关键帧都能按 t 逐位配上一行设备位姿（解耦路径拿不到 k，只靠 t）。
            dev = [json.loads(x) for x in (out / "devices.jsonl").read_text(encoding="utf-8").splitlines()]
            dev_t = {x["t"] for x in dev}
            self.assertTrue(all(e["t"] in dev_t for e in kfs), "有关键帧配不上设备位姿")
            self.assertEqual(dev[0]["d"], FakeSensors().snapshot_devices())
            hmd = (out / "hmd.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertGreater(len(hmd), len(kfs))
            self.assertEqual(np.array(json.loads(hmd[0])["R"]).shape, (3, 3))
            # 假 OSC 历史每拍都一样：同一时间戳只记一次。
            osc_lines = (out / "osc.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(osc_lines), 1)
            # VelocityY / Grounded 也落盘（按时间戳去重，且跳过会话开始前的旧缓存样本）。
            vert = [json.loads(x) for x in (out / "vert.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(vert), 2, vert)
            vt0 = float(meta["started_clock"])
            self.assertAlmostEqual(vert[0]["t"], vt0 + 0.001, places=6)
            self.assertEqual((vert[0]["src"], vert[0]["vy"], vert[0]["g"]), ("Grounded", None, True))
            self.assertAlmostEqual(vert[1]["t"], vt0 + 0.002, places=6)
            self.assertEqual((vert[1]["src"], vert[1]["vy"], vert[1]["g"]), ("VelocityY", 0.4, False))
            params = [json.loads(x) for x in (out / "params.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(params, [{"t": 1.0, "n": "ScaleFactor", "v": 1.1131},
                                      {"t": 1.0, "n": "/avatar/eyeheight", "v": 1.4},
                                      {"t": 1.5, "n": "Upright", "v": 0.98}])
            self.assertEqual(meta["avatar"], {"avatar_id": "avtr_x", "/avatar/eyeheight": 1.4})
            # 眼高 1.4 ⇒ world_scale 按 1.4/1.2577 放大，配置里的 S 原样留作基准。
            f = 1.4 / 1.2577
            self.assertEqual(meta["avatar_scale"]["source"], "/avatar/eyeheight")
            self.assertAlmostEqual(meta["avatar_scale"]["factor"], f, places=4)
            self.assertAlmostEqual(meta["avatar_scale"]["base_world_scale"], S)
            self.assertAlmostEqual(meta["config"]["world_scale"], S * f)
            self.assertAlmostEqual(meta["config"]["mapper"]["world_scale"], S * f)
            self.assertAlmostEqual(st["world_scale"], S * f)
            self.assertFalse(st["avatar_scale"]["changed"])
            with np.load(out / "final_poses.npz") as final:
                self.assertEqual(list(final["ids"]), [e["k"] for e in kfs])

    def test_pose_frozen_is_recorded_when_osc_goes_silent(self) -> None:
        """OSC 断流超过 ``osc_zoh_max_s`` 时，关键帧必须自带 ``pose_frozen``。

        现场依据（2026-10-28）：`20261026_184318` 在 368.7–403.4 s 断流 **34.7 s**，
        `T_dr` 逐位冻结（k=610..619 完全相同）、`dist_m` 恒为 408.7，但采集照常出帧。
        那些帧的画面在变、位姿不动 —— 是「位姿与画面错位」的直接证据，而改动前
        `kf/*.npz` 与 `events.jsonl` **没有任何字段**记录它，离线完全看不出来。

        断言四件事：① 断流后的关键帧被标 `pose_frozen`；② 它们的 `pose_gap_s` 超上限；
        ③ 断流前的关键帧不被误标（否则等于把整场都丢掉）；④ 被标的帧位姿真的不怎么动。
        """
        with tempfile.TemporaryDirectory() as d:
            # ZOH 缩到 0.3 s：默认 2.5 s 太长，测试要跑 3 s 以上才越过上限。
            h = Harness(armed=False, vz=0.5, record_root=Path(d), osc_dead_after=0.2,
                        osc_zoh_max_s=0.3)
            with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
                    mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
                h.nav.start(record=True)
                try:
                    deadline = time.monotonic() + 8.0
                    while time.monotonic() < deadline and h.nav.status()["keyframes"] < 8:
                        time.sleep(0.05)
                finally:
                    st = h.nav.stop()
            out = Path(st["recording"]["dir"])
            ev = [json.loads(x) for x in (out / "events.jsonl").read_text(encoding="utf-8").splitlines()
                  if x.strip()]
            kfs = [e for e in ev if e["kind"] == "kf"]

            # ① / ②：必须有被标记的帧，且它们的静默时长真的超上限
            frozen = [e for e in kfs if e.get("pose_frozen")]
            self.assertTrue(frozen, "断流 0.2 s 后仍无 pose_frozen；"
                                    f"共 {len(kfs)} 帧，gap 样例 "
                                    f"{[e.get('pose_gap_s') for e in kfs[-3:]]}")
            zoh = 0.3                       # 与上面 Harness 传的一致
            for e in frozen:
                self.assertGreater(e["pose_gap_s"], zoh, "标了 frozen 就必须真超过 zoh 上限")

            # ③：断流刚开始那几帧不许被误标（ZOH 还在有效期内）
            self.assertTrue(any(not e.get("pose_frozen") for e in kfs),
                            "全部都标成 frozen ⇒ 标记没有分辨力")

            # 状态里也要当场可见（面板/诊断用），不必等录制落盘
            self.assertIn("pose_frozen", st["odometry_holdout"])
            self.assertGreater(st["odometry_holdout"]["frozen_keyframes"], 0)

            # ④：被标的帧位姿必须**明显慢下来**（这才是「冻结」的意思）。
            #
            # ⚠️ 不能断言「完全不动」：`pose_frozen` 的判据是 `gap > zoh_max_s`，而
            # `zoh_max_s` 之后还有 `zoh_fade_s` 的**线性淡出**（DeadReckoner._hold_dt），
            # 那段速度不为 0、位姿仍在缓慢前移。真正完全静止要等 gap > zoh_max + fade。
            # 实测（本用例 zoh 0.3 / 默认 fade 1.0）：被标帧的相邻位移 0.11 m，
            # 而断流前正常帧是 0.5 m/s × 0.3 s ≈ 0.15 m 量级 —— 所以「慢下来」而非「停住」。
            if len(frozen) >= 2:
                xs = []
                for e in frozen:
                    with np.load(out / "kf" / f"{e['k']:06d}.npz") as z:
                        xs.append(np.asarray(z["T_dr"], float)[:2, 3])
                step = max(float(np.linalg.norm(xs[i + 1] - xs[i])) for i in range(len(xs) - 1))
                self.assertLess(step, 0.3, "标了 frozen 但位姿还在按原速移动 ⇒ 判据不对")

    def test_stationary_player_is_not_flagged_as_frozen(self) -> None:
        """**真正站住不动**时不许标 `pose_frozen` —— 这是本判据最容易犯的错。

        现场依据（2026-10-28 自我纠正）：第一版判据只看「OSC 静默 > zoh_max_s」，
        在 `20261026_184318` 上标出 **35 帧**；逐帧查最后一条 OSC 速度后发现
        **35 帧全部是 0.000** —— 玩家真的站住了。OSC 是变化驱动、静止本来就不发包，
        ZOH 把位姿保持住恰恰是**正确行为**。按「在动却被冻住」重判，该场是 **0 帧**。

        ⇒ 判据必须是「静默超上限 **且** 最后速度非零」。本用例用 `vz=0`（静止）+ 断流，
        断言一帧都不许被标；同时 `pose_gap_s` 仍要照实记录（静默是真的）。
        """
        with tempfile.TemporaryDirectory() as d:
            # vz=0：玩家不动。断流 0.2 s 后 OSC 彻底静默。
            h = Harness(armed=False, vz=0.0, record_root=Path(d), osc_dead_after=0.2,
                        osc_zoh_max_s=0.3)
            with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
                    mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
                h.nav.start(record=True)
                try:
                    deadline = time.monotonic() + 8.0
                    while time.monotonic() < deadline and h.nav.status()["keyframes"] < 8:
                        time.sleep(0.05)
                finally:
                    st = h.nav.stop()
            out = Path(st["recording"]["dir"])
            ev = [json.loads(x) for x in (out / "events.jsonl").read_text(encoding="utf-8").splitlines()
                  if x.strip()]
            kfs = [e for e in ev if e["kind"] == "kf"]

            # 前提真的成立：确实出现了远超上限的静默（否则这个用例什么都没验到）
            gaps = [e.get("pose_gap_s") for e in kfs if e.get("pose_gap_s") is not None]
            self.assertTrue(gaps and max(gaps) > 0.3,
                            f"静默没发生，用例无效：max gap = {max(gaps) if gaps else None}")

            flagged = [e for e in kfs if e.get("pose_frozen")]
            self.assertEqual(flagged, [],
                             f"静止玩家被误标 frozen：{[e.get('k') for e in flagged]}")
            self.assertEqual(st["odometry_holdout"]["frozen_keyframes"], 0)
            self.assertFalse(st["odometry_holdout"]["pose_frozen"])
    def test_recording_writes_devices_in_inline_stereo_path(self) -> None:
        """解耦路径 devices 行用 ``t`` 配对；非解耦路径关键帧号同步，也能配上。"""
        with tempfile.TemporaryDirectory() as d:
            st = self.run_session(Path(d), record=True, decoupled=False)
            out = Path(st["recording"]["dir"])
            ev = [json.loads(x) for x in (out / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            kfs = [e for e in ev if e["kind"] == "kf"]
            dev = [json.loads(x) for x in (out / "devices.jsonl").read_text(encoding="utf-8").splitlines()]
            dev_t = {x["t"] for x in dev}
            self.assertTrue(all(e["t"] in dev_t for e in kfs), "有关键帧配不上设备位姿")

    def test_device_snapshot_failure_stops_only_that_stream(self) -> None:
        calls = []

        def boom(self):
            calls.append(1)
            raise OSError("access violation")

        with tempfile.TemporaryDirectory() as d, mock.patch.object(FakeSensors, "snapshot_devices", boom):
            st = self.run_session(Path(d), record=True)
            out = Path(st["recording"]["dir"])
            self.assertGreaterEqual(st["keyframes"], 3, "设备读失败不许拖垮建图")
            self.assertEqual(len(calls), 1, "失败一次就停这一路，不每拍重试")
            self.assertFalse((out / "devices.jsonl").exists())
            self.assertIn("record_devices", json.dumps(st["errors"], ensure_ascii=False))

    def test_record_images_writes_keyframe_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            st = self.run_session(Path(d), record=True, record_images=True)
            out = Path(st["recording"]["dir"])
            kfs = sorted(int(p.stem) for p in (out / "kf").glob("*.npz"))
            self.assertGreaterEqual(len(kfs), 3)
            for k in kfs:
                for eye in "LR":
                    img = cv2.imread(str(out / "kf_img" / f"{k:06d}_{eye}.png"), cv2.IMREAD_UNCHANGED)
                    self.assertIsNotNone(img, f"{k}_{eye}")
                    self.assertEqual(img.shape, (4, 4))
            self.assertTrue(st["recording"]["images"])
            self.assertTrue(json.loads((out / "meta.json").read_text(encoding="utf-8"))["record_images"])

    def test_record_images_keep_the_sensor_colour_space(self) -> None:
        """存档原图必须跟采集端同一个颜色空间，彩色 PNG 的颜色要对（RGB→BGR 后 imwrite）。

        回归点：曾经上游递进来的是 read_stereo() 的灰度
        （3 通道 RGB 就在手边却被丢掉），落盘的永远是 L 型 PNG
        ⇒ 下游给点云上色时只能去猜颜色。
        同时钉住另一件同等重要的事：灰度输入仍然原样落灰度 ——
        所有既有读法（cv2.imread(..., IMREAD_GRAYSCALE)）在改动前后必须一致。
        """
        for name, has_rgb in (("rgb", True), ("gray", False)):
            with self.subTest(sensor=name), tempfile.TemporaryDirectory() as d:
                h = Harness(armed=False, vz=0.5, record_root=Path(d))
                if has_rgb:
                    def read_rgb():
                        # 三通道**各不相同**：全填同一个值就等于自己造了一张灰图，
                        # "三通道不全等"这条断言会永远为假。
                        left = np.zeros((4, 4, 3), np.uint8)
                        left[..., 0], left[..., 1], left[..., 2] = 7, 11, 13
                        right = left + 5
                        return left, right
                else:
                    read_rgb = None
                h.sensors.read_stereo_rgb = read_rgb
                with mock.patch.object(nav_online, "stereo_points",
                                       return_value=ground_and_wall(None)), \
                     mock.patch.object(nav_online, "make_stereo_backend",
                                       return_value=_FakeMatcher()):
                    h.nav.start(record=True, record_images=True)
                    try:
                        deadline = time.monotonic() + 5.0
                        while time.monotonic() < deadline and h.nav.status()["keyframes"] < 3:
                            time.sleep(0.05)
                    finally:
                        st = h.nav.stop()
                out = Path(st["recording"]["dir"])
                kfs = sorted(int(p.stem) for p in (out / "kf").glob("*.npz"))
                self.assertGreaterEqual(len(kfs), 3, f"{name}: 关键帧一个都没落")
                for k in kfs:
                    for eye in "LR":
                        p = out / "kf_img" / f"{k:06d}_{eye}.png"
                        raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                        self.assertIsNotNone(raw, f"{name} {k}_{eye}")
                        self.assertEqual(raw.shape[:2], (4, 4))
                        self.assertEqual(raw.ndim, 3 if has_rgb else 2,
                                         f"{name} {k}_{eye} 颜色空间被改掉了")
                        if has_rgb:
                            # 通道顺序也要钉：read_stereo_rgb 给 RGB，imwrite 把数组当 BGR ⇒
                            # 不转就红蓝互换（20261025_202630 就是这样落盘的）。正确落盘后
                            # imread（BGR）的像素应是 (13, 11, 7)，转回 RGB 才是传进去的 (7, 11, 13)。
                            px = raw.reshape(-1, raw.shape[-1])[0].tolist()
                            want = [13, 11, 7] if eye == "L" else [18, 16, 12]
                            self.assertEqual(px, want, f"{name} {k}_{eye} 红蓝反了（RGB 没转 BGR 就 imwrite）")
                        else:
                            # 灰度路径不能被我这次改动弄坏。
                            self.assertEqual(set(np.unique(raw).tolist()), {0})

    def test_las2_gets_rgb_sgbm_gets_gray(self) -> None:
        """LAS2 喂真彩（RGB 比 gray3 EPE 低 5.5–9.5%），SGBM 照旧吃灰度。

        回归点：选 las2 但没有记忆、没开录图时，``need_rgb`` 曾经为假 ⇒ 根本不读 RGB。
        """
        for kind in ("las2", "sgbm"):
            with self.subTest(backend=kind):
                h = Harness(armed=False, vz=0.5)
                h.nav.cfg.stereo_backend = kind

                def read_rgb():
                    left = np.zeros((4, 4, 3), np.uint8)
                    left[..., 0], left[..., 1], left[..., 2] = 7, 11, 13
                    return left, left + 5
                h.sensors.read_stereo_rgb = read_rgb
                spy = _FakeMatcher(kind)
                with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
                     mock.patch.object(nav_online, "make_stereo_backend", return_value=spy):
                    h.nav.start()
                    try:
                        deadline = time.monotonic() + 5.0
                        while time.monotonic() < deadline and spy.last_left is None:
                            time.sleep(0.02)
                    finally:
                        h.nav.stop()
                self.assertIsNotNone(spy.last_left, f"{kind}: 视差后端一帧都没收到")
                if kind == "las2":
                    self.assertEqual(spy.last_left.shape, (4, 4, 3))
                    self.assertEqual(spy.last_left[0, 0].tolist(), [7, 11, 13], "通道序必须是 RGB")
                    self.assertEqual(spy.last_right[0, 0].tolist(), [12, 16, 18])
                else:
                    self.assertEqual(spy.last_left.shape, (4, 4))

    def test_record_images_off_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            st = self.run_session(Path(d), record=True)
            self.assertFalse((Path(st["recording"]["dir"]) / "kf_img").exists())
            self.assertFalse(st["recording"]["images"])

    def test_size_limit_still_writes_final_poses(self) -> None:
        """size_limit 停录时必须照写 final_poses.npz。

        回归点（20261029_024332 实测）：772 帧 / 405 m / 1026 s 的多层录制在 476 s 打满
        2048 MB 上限，`close()` 里 `if final_poses and self.stopped is None` 把位姿表整个跳过 ⇒
        整个录制目录**没有任何位姿文件**，所有离线导出工具都得临时从 kf/*.npz 的 T_map 拼表。
        位姿表约 100 KB（一帧的 1/26），停录时照写才对 —— 它记录的是停录时刻的位姿图状态。
        """
        with tempfile.TemporaryDirectory() as d:
            r = SessionRecorder(Path(d) / "s", max_bytes=2000, meta={"x": 1})
            r.keyframe(0, np.zeros((500, 3), np.float32), np.eye(4), np.eye(4), 0.0, None)
            r.drain()
            self.assertEqual(r.status()["stopped"], "size_limit")
            r.close({0: np.eye(4)})
            fp = Path(d) / "s" / "final_poses.npz"
            self.assertTrue(fp.exists(), "size_limit 停录也必须写出位姿表")
            with np.load(fp) as z:
                self.assertEqual(z["ids"].tolist(), [0])
    def test_record_without_root_reports_error(self) -> None:
        st = self.run_session(None, record=True)
        self.assertIsNone(st["recording"])
        self.assertTrue(any("record_root_not_configured" in e for e in st["errors"]))


class CoverageViewTest(unittest.TestCase):
    """覆盖可视化快照：available 语义、指标口径、meta 同构、status()/grid_view() 契约不动。"""

    def run_nav(self, h, until, timeout=5.0):
        with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)),             mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
            h.nav.start()
            try:
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline and not until(h.nav):
                    time.sleep(0.05)
                return until(h.nav)
            finally:
                h.nav.stop()

    def test_coverage_view_none_before_map(self) -> None:
        h = Harness()
        self.assertIsNone(h.nav.coverage_view())
        self.assertIsNone(h.nav.grid_view())          # 既有行为不受影响

    def test_coverage_png_does_not_mutate_published_grid(self) -> None:
        nav = Harness().nav
        nav._cov = {"seq": 1, "grid": {"rows": 3}, "img": np.zeros((3, 4, 3), np.uint8)}
        with mock.patch.object(cv2, "imencode", wraps=cv2.imencode) as encode:
            first = nav.coverage_view()
            second = nav.coverage_view()
            self.assertEqual(first, second)
            self.assertEqual(encode.call_count, 1)
        self.assertEqual(nav._cov["grid"], {"rows": 3})
        self.assertIsNot(first["grid"], second["grid"])

    def test_coverage_png_reused_sequence_after_restart(self) -> None:
        nav = Harness().nav
        # 上一会话仍在编码时，新会话可以从同一序号开始发布不同图像。
        nav._cov = {"seq": 1, "grid": {}, "img": np.zeros((3, 4, 3), np.uint8)}
        first = nav.coverage_view()
        nav._cov = {"seq": 1, "grid": {}, "img": np.full((3, 4, 3), 255, np.uint8)}
        second = nav.coverage_view()
        self.assertNotEqual(first["grid"]["png_base64"], second["grid"]["png_base64"])

    def test_coverage_metrics(self) -> None:
        h = Harness(armed=False, vz=0.5)
        self.assertTrue(self.run_nav(h, lambda n: n.status()["map_updates"] >= 2))
        view = h.nav.coverage_view()
        self.assertTrue(view["available"])
        m = view["metrics"]
        self.assertGreater(m["hull_cells"], 0)        # 走过 → hull 非空
        self.assertGreater(m["observed_cells"], 0)    # 走过的走廊有观测
        self.assertTrue(0.0 <= m["coverage_ratio"] <= 1.0)
        self.assertGreaterEqual(m["hull_m2"], m["observed_m2"])
        self.assertEqual(m["hole_cells"], m["hull_cells"] - m["observed_cells"])
        g = view["grid"]                              # 与 grid_view 同构的 meta（前端坐标换算复用）
        for k in ("rows", "cols", "origin_xy_track_m", "resolution_track_m", "world_scale", "frame"):
            self.assertIn(k, g)
        self.assertEqual(g["resolution_track_m"], 0.30)
        self.assertTrue(g["png_base64"])
        self.assertTrue(view["trend"])
        self.assertAlmostEqual(view["trend"][-1]["coverage_ratio"], m["coverage_ratio"], places=3)

    def test_coverage_status_and_grid_untouched(self) -> None:
        h = Harness(armed=False, vz=0.5)
        self.assertTrue(self.run_nav(h, lambda n: n.status()["map_updates"] >= 1))
        keys = set(h.nav.status())
        self.assertFalse([k for k in keys if "coverage" in k or k.startswith("cov")])
        view = h.nav.grid_view()                      # PNG 输出契约不变：rows/cols 与主栅格一致
        self.assertEqual((view["rows"], view["cols"]), h.nav.session.ng.grid.shape)


class PolicyTapTest(unittest.TestCase):
    """VLA 头 A 的左目帧出口：只在 policy_frames=True 时采，且必须是左目彩色。"""

    def test_policy_frame_captures_left_rgb(self) -> None:
        h = Harness(armed=False, vz=0.5)
        calls: list[int] = []

        def read_rgb():
            left = np.zeros((4, 4, 3), np.uint8)
            left[..., 0], left[..., 1], left[..., 2] = 7, 11, 13
            calls.append(1)
            return left, left + 5

        h.sensors.read_stereo_rgb = read_rgb
        h.nav.policy_frames = True
        with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
             mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
            h.nav.start()
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and h.nav.policy_frame() is None:
                    time.sleep(0.02)
                time.sleep(0.5)       # 攒够 0.4 s 历史，供 policy_frame_before 取
            finally:
                h.nav.stop()
        latest = h.nav.policy_frame()
        self.assertIsNotNone(latest, "policy_frames=True 时 policy_frame() 必须有帧")
        rgb, at = latest
        self.assertTrue(at > 0.0)
        self.assertEqual(rgb[0, 0].tolist(), [7, 11, 13])     # 左目；右目是 +5
        older = h.nav.policy_frame_before(0.4)
        self.assertIsNotNone(older, "历史里必须有 0.4 s 前的帧")
        self.assertLess(older[1], at - 0.2)
        self.assertEqual(older[0][0, 0].tolist(), [7, 11, 13])
        self.assertTrue(calls)


class XSessionAlignTest(unittest.TestCase):
    """P0.3b：会话末自动采纳线程体（同步调用验证接线，不 spawn 真线程）。"""

    def test_align_thread_body_writes_result(self) -> None:
        import types
        from tests.test_nav_xsession import build_align_fixture
        from neko_anyadance_body.backend.nav_xsession import XSessionConfig

        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp) / "wrld_x-abc"
            build_align_fixture(wdir)
            nav = OnlineNavigator.__new__(OnlineNavigator)
            nav._state_lock = threading.Lock()
            nav._errors = []
            nav._align_out = None
            nav.cfg = OnlineNavConfig(xsession=XSessionConfig(align_min_constraints=8, align_tail_m=8.0))
            nav._align_xsession("NEW", wdir)          # 直接调线程体（sid/world_dir 由 stop 捕获后传入）
            out = nav._align_out
            self.assertIsNotNone(out)
            self.assertTrue(out["ok"], out)
            self.assertEqual(out["old_sid"], "OLD")
            self.assertTrue(Path(out["merged"]).is_file())
            # 逐对采纳之后必须再跑一次世界树：它才看得见"别的会话之间的桥"
            tree = out.get("world_tree")
            self.assertIsNotNone(tree, out)
            self.assertIn("aligned", tree)

    def test_world_tree_pass_runs_after_pairwise_align(self) -> None:
        seen: dict = {}

        nav = OnlineNavigator.__new__(OnlineNavigator)
        nav._state_lock = threading.Lock()
        nav._errors = []
        nav._align_out = None
        nav.cfg = OnlineNavConfig()
        wd = Path("wrld_probe")                       # 只作实参比对，不碰盘
        with mock.patch.object(nav_online, "align_into_auto",
                               return_value={"ok": True, "old_sid": "OLD"}), \
             mock.patch.object(nav_online, "align_world_tree",
                               side_effect=lambda d, c, **kw: seen.update(
                                   dir=d, world_scale=kw.get("world_scale")) or
                               {"ok": True, "aligned": 1, "skipped": 3, "refused": 0,
                                "components": [1], "report": "r"}):
            nav._align_xsession("NEW", wd)
        self.assertEqual(seen.get("dir"), wd, "并树必须作用在同一个世界目录上")
        self.assertEqual(seen.get("world_scale"), nav.cfg.world_scale)
        out = nav._align_out
        self.assertTrue(out["ok"], "并树不影响逐对采纳的结果字段")
        self.assertEqual(out["world_tree"]["aligned"], 1)
        self.assertEqual(out["world_tree"]["components"], 1)

    def test_world_tree_can_be_switched_off(self) -> None:
        from neko_anyadance_body.backend.nav_xsession import XSessionConfig
        nav = OnlineNavigator.__new__(OnlineNavigator)
        nav._state_lock = threading.Lock()
        nav._errors = []
        nav._align_out = None
        nav.cfg = OnlineNavConfig(xsession_world_tree=False)
        with mock.patch.object(nav_online, "align_into_auto", return_value={"ok": True}), \
             mock.patch.object(nav_online, "align_world_tree") as tree:
            nav._align_xsession("NEW", Path("wrld_probe"))
        tree.assert_not_called()
        self.assertNotIn("world_tree", nav._align_out)
        self.assertIsInstance(XSessionConfig(), XSessionConfig)

    def test_world_tree_failure_keeps_align_result_and_records_error(self) -> None:
        nav = OnlineNavigator.__new__(OnlineNavigator)
        nav._state_lock = threading.Lock()
        nav._errors = []
        nav._align_out = None
        nav.cfg = OnlineNavConfig()
        with mock.patch.object(nav_online, "align_into_auto", return_value={"ok": True, "old_sid": "OLD"}), \
             mock.patch.object(nav_online, "align_world_tree", side_effect=RuntimeError("boom")):
            nav._align_xsession("NEW", Path("wrld_probe"))
        self.assertTrue(nav._align_out["ok"], "并树炸了不能把采纳结果也带下去")
        self.assertFalse(nav._align_out["world_tree"]["ok"])
        self.assertIn("boom", nav._align_out["world_tree"]["reason"])
        self.assertTrue(any("xsession_tree" in e for e in nav._errors), nav._errors)


def _job(kf_kind: str | None, seq: int = 0) -> tuple:
    """_stereo_q 的任务元组，只有 [0] seq 和 [11] kf_kind 对交接槽有意义。"""
    return (seq, 0.0, None, None, None, None, None, 0.0, 0.0, 0.0, 0.0, kf_kind, None, 0.0)


class StereoKeyframeTest(unittest.TestCase):
    def test_stereo_job_legacy_defaults_and_named_fields(self) -> None:
        old = _job("new", 17)
        job = nav_online._StereoJob.from_item(old)
        self.assertEqual((job.seq, job.kf_kind), (17, "new"))
        self.assertIsNone(job.yaw_rate_dps)
        self.assertEqual(job.hand_caps, ())
        self.assertEqual(job[:len(old)], old)
        full = job._replace(yaw_rate_dps=32.0, rot_src="frame_timing", jump_seq=8, ft_ts=4.25)
        self.assertIs(nav_online._StereoJob.from_item(full), full)
        self.assertEqual(nav_online._StereoJob.from_item(tuple(full)), full)

    def test_relocation_publishes_frame_without_semantics(self) -> None:
        nav = Harness().nav
        nav._semantic = None
        nav._respawn_reloc_pending = True
        nav._respawn_reloc_since = 9.0
        nav._stop.clear()
        pose = np.eye(4)
        offset = np.array([0.2, 0.0, 0.0])
        loops = mock.Mock()
        loops.relocalize.return_value = {"a": 0, "inliers": 36, "yaw_offset_rad": 0.3}
        loops.attach_relocalized.return_value = True
        loops.pose.return_value = pose
        loops.poses.return_value = {1: pose}
        loops.offset.return_value = offset
        loops.status.return_value = {}
        nav.loops = loops
        nav.mapper = mock.MagicMock()
        nav.mapper.__len__.return_value = 1
        nav.mapper.update_poses.return_value = 0.0
        nav.mapper.cam_h = 1.6
        # 旧格式只有前九个字段，复位成功后也必须走正常发布，不能只更新重生状态。
        frame = (1, np.zeros((2, 3)), pose, 2.5, object(), 10.0, False, None, None)
        nav._pending.append(("kf", frame))
        event = mock.Mock()

        def wait_once(timeout=None):
            if event.wait.call_count > 1:
                nav._stop.set()
            return True

        event.wait.side_effect = wait_once
        with mock.patch.object(nav.session, "compute", return_value={"info": {}}), \
             mock.patch.object(nav.session, "apply") as apply, \
             mock.patch.object(nav, "_est", return_value={"state": "unknown"}), \
             mock.patch.object(nav, "_snapshot_height_layers", return_value=(None, None)), \
             mock.patch.object(nav, "_update_coverage"):
            nav._mapping_loop(gen=nav._gen, stop_ev=nav._stop, map_ev=event)
        self.assertFalse(nav._errors, nav._errors)
        apply.assert_called_once()
        self.assertEqual(nav._last_respawn["last_reason"], "ok")
        self.assertEqual(nav._map_published_kf, 1)
        self.assertAlmostEqual(nav._map_observation.yaw, 0.3)
        np.testing.assert_allclose(nav._offset, offset)

    def test_relocation_probes_and_rejected_poses_do_not_advance_policy(self) -> None:
        nav = Harness().nav
        policy = KeyframePolicy(nav.cfg)

        def select(tick: float, extreme: bool = False) -> tuple[str | None, float]:
            return nav._select_keyframe(
                policy, tick, np.zeros(2), 0.0, 0.0, extreme_pose=extreme, reloc_probe_at=0.0,
            )

        nav._respawn_reloc_pending = True
        nav._fall_active = True
        self.assertEqual(select(1.0), (None, 0.0))
        nav._fall_active = False
        self.assertEqual(select(0.44), (None, 0.0))
        self.assertEqual(select(0.45), ("new", 0.45))
        nav._respawn_reloc_pending = False
        nav._respawn_reloc_failed = True
        self.assertEqual(select(1.49), (None, 0.0))
        self.assertEqual(select(1.5), ("new", 1.5))
        self.assertIsNone(policy.xy)

        nav._respawn_reloc_failed = False
        self.assertEqual(select(2.0, extreme=True), (None, 0.0))
        self.assertIsNone(policy.xy)
        self.assertEqual(select(2.1), ("new", 0.0))

    def test_frozen_frame_allows_refresh_and_ignores_stale_session(self) -> None:
        nav = Harness().nav
        left = np.random.default_rng(7).integers(0, 256, (90, 160), dtype=np.uint8)
        frame = nav_online._StereoFrame((left, left), np.zeros_like(left), 100, 80, 45, 0.126)
        fp = nav_online.stereo_frame_fingerprint(left, left)
        self.assertIsNotNone(fp)
        nav._last_kf_stereo_fp = fp
        self.assertEqual(nav._validate_keyframe(frame, "new", nav._gen, nav._stop), (False, None))
        self.assertEqual(nav._validate_keyframe(frame, "refresh", nav._gen, nav._stop), (True, fp))
        self.assertIsNone(nav._validate_keyframe(frame, "new", nav._gen - 1, nav._stop))
        self.assertEqual(nav._kf_frozen_frame_skipped, 1)


class StereoHandoffTest(unittest.TestCase):
    """解耦交接槽（maxsize=1）：关键帧优先、其余取最新。"""

    def setUp(self) -> None:
        self.nav = Harness().nav

    def test_frame_replaces_stale_frame(self) -> None:
        nav = self.nav
        self.assertTrue(nav._offer_stereo(_job(None, 1), False))     # noqa: SLF001
        self.assertTrue(nav._offer_stereo(_job(None, 2), False))     # noqa: SLF001
        self.assertEqual(nav._stereo_q.get_nowait()[0], 2, "槽里应是更新鲜的那帧")  # noqa: SLF001
        self.assertEqual(nav.status()["rates"]["stereo_drops"], {"kf": 0, "frame": 0, "replaced": 1, "busy": 0})

    def test_keyframe_replaces_plain_frame(self) -> None:
        nav = self.nav
        nav._offer_stereo(_job(None, 1), False)                      # noqa: SLF001
        self.assertTrue(nav._offer_stereo(_job("new", 2), True))     # noqa: SLF001
        self.assertEqual(nav._stereo_q.get_nowait()[11], "new")      # noqa: SLF001

    def test_queued_keyframe_is_never_displaced(self) -> None:
        nav = self.nav
        nav._offer_stereo(_job("new", 1), True)                      # noqa: SLF001
        self.assertFalse(nav._offer_stereo(_job(None, 2), False))    # noqa: SLF001
        self.assertFalse(nav._offer_stereo(_job("new", 3), True))    # noqa: SLF001
        self.assertEqual(nav._stereo_q.get_nowait()[0], 1)           # noqa: SLF001
        self.assertEqual(nav.status()["rates"]["stereo_drops"], {"kf": 1, "frame": 1, "replaced": 0, "busy": 0})


class _SlowMatcher(_FakeMatcher):
    """视差慢过双目周期：逼出槽满（实机 1080 SGBM ≈ 86 ms/帧）。"""

    def __init__(self, delay_s: float) -> None:
        super().__init__()
        self.delay_s = delay_s

    def compute(self, left, right):
        time.sleep(self.delay_s)
        return super().compute(left, right)


class DecoupledDropRecordingTest(unittest.TestCase):
    def _run(self, root: Path, matcher, until_kf: int, mapping_delay_s: float = 0.0) -> dict:
        h = Harness(armed=False, vz=0.5, record_root=root)
        cls = nav_online.KeyframeGridMapper
        orig = cls.add_keyframe

        def slow_add(self, *a, **kw):             # start() 会 _reset() 换 mapper，只能打在类上
            time.sleep(mapping_delay_s)
            return orig(self, *a, **kw)

        with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
                mock.patch.object(nav_online, "make_stereo_backend", return_value=matcher), \
                mock.patch.object(cls, "add_keyframe", slow_add):
            h.nav.start(record=True)
            try:
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline and h.nav._kf_next_id < until_kf:  # noqa: SLF001
                    time.sleep(0.02)
            finally:
                t0 = time.monotonic()
                st = h.nav.stop()
                st["_stop_s"] = time.monotonic() - t0
        return st

    @staticmethod
    def _read(out: Path, name: str) -> list[dict]:
        p = out / f"{name}.jsonl"
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []

    def test_slow_stereo_leaves_no_orphan_device_rows(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            st = self._run(Path(d), _SlowMatcher(0.12), until_kf=4)
            out = Path(st["recording"]["dir"])
            kf_t = {e["t"] for e in self._read(out, "events") if e["kind"] == "kf"}
            dev_t = [x["t"] for x in self._read(out, "devices")]
            self.assertTrue(dev_t)
            self.assertEqual(set(dev_t), kf_t, "devices 行与关键帧必须一一对上：被丢的拍不许留孤行")

    def test_stop_writes_backlog_to_recording_without_mapping_it(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            st = self._run(Path(d), _FakeMatcher(), until_kf=6, mapping_delay_s=0.6)
            out = Path(st["recording"]["dir"])
            kfs = [e for e in self._read(out, "events") if e["kind"] == "kf"]
            unmapped = [e for e in kfs if e.get("unmapped")]
            self.assertTrue(unmapped, "建图积压时停止，剩下的关键帧应只写录制")
            self.assertEqual(len(kfs) - len(unmapped), st["keyframes"], "unmapped 的不计入入图数")
            self.assertEqual(len({e["k"] for e in kfs}), len(kfs))
            for e in kfs:
                self.assertTrue((out / "kf" / f"{e['k']:06d}.npz").exists())
            self.assertLess(st["_stop_s"], 1.5, "停止不能等积压建完")
            self.assertEqual(st["recording"]["stopped"], "closed")


class KeyframeDedupStatusTest(unittest.TestCase):
    """位置去重要**当场可读**：`kf_max_age_s` 让原地不动也每 3 s 补一帧，长停顿的会话
    会把同一地点反复计成独立关键帧。它同时污染离线拟合的权重与位姿图的 σ，
    所以不能再靠事后翻盘发现（实测 045615 有 41.5%，其余 15 场 ≤2%）。"""

    def _status(self, keyframes: int, unique: int, refreshed: int) -> dict:
        nav = OnlineNavigator(motion_history=lambda: [], send_move=lambda f, ms: None,
                              send_turn=lambda d: None, stop_motion=lambda: None,
                              drive_block_reason=lambda: None,
                              sensors_factory=lambda: FakeSensors(),
                              cfg=OnlineNavConfig(stereo_period_s=0.05),
                              avatar_snapshot=lambda: {"avatar_id": "avtr_x"})
        nav._keyframes = keyframes        # noqa: SLF001 - 直接摆状态，不跑线程
        nav._kf_unique = unique           # noqa: SLF001
        nav._kf_refreshed = refreshed     # noqa: SLF001
        return nav.status()

    def test_clean_session_reports_ok(self) -> None:
        st = self._status(10, 10, 0)
        self.assertEqual(st["keyframes_unique"], 10)
        self.assertEqual(st["keyframes_duplicate_frac"], 0.0)
        self.assertEqual(st["keyframe_dedup_reason"], "ok")

    def test_standing_still_is_named_as_the_cause(self) -> None:
        st = self._status(100, 55, 45)
        self.assertEqual(st["keyframes_unique"], 55)
        self.assertAlmostEqual(st["keyframes_duplicate_frac"], 0.45, places=4)
        self.assertEqual(st["keyframe_dedup_reason"], "standing_still_refresh",
                         "重复率高且几乎全来自补帧时必须点名补帧")

    def test_repeats_without_refresh_are_named_differently(self) -> None:
        st = self._status(100, 55, 0)
        self.assertEqual(st["keyframe_dedup_reason"], "refresh_and_repeat",
                         "补帧解释不了全部重复时不能把锅全给它")


class Batch0OnlineFixesTest(unittest.TestCase):
    @staticmethod
    def _pose(x: float = 0.0, y: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
        T = np.eye(4, dtype=float)
        a = math.radians(yaw_deg)
        T[0, 0], T[0, 1] = math.cos(a), -math.sin(a)
        T[1, 0], T[1, 1] = math.sin(a), math.cos(a)
        T[0, 3], T[1, 3] = x, y
        return T

    @staticmethod
    def _make_nav(cfg: OnlineNavConfig | None = None, **kw) -> OnlineNavigator:
        defaults = dict(
            motion_history=lambda: [],
            send_move=lambda f, ms: None,
            send_turn=lambda d: None,
            stop_motion=lambda: None,
            drive_block_reason=lambda: None,
            sensors_factory=lambda: FakeSensors(),
            cfg=cfg or OnlineNavConfig(stereo_backend="sgbm", stereo_period_s=0.05, map_min_interval_s=10.0),
            avatar_snapshot=lambda: {"avatar_id": "avtr_x"},
        )
        defaults.update(kw)
        return OnlineNavigator(**defaults)

    @staticmethod
    def _fake_pacer(ticks: list[float], on_tick=None):
        from types import SimpleNamespace

        class _Pacer:
            def __init__(self, *a, **kw) -> None:
                pass

            def reset(self) -> None:
                pass

            def ticks(self):
                for idx, ts in enumerate(ticks):
                    if on_tick is not None:
                        on_tick(idx, ts)
                    yield SimpleNamespace(stopped=False, actual=ts, index=idx)
                yield SimpleNamespace(stopped=True, actual=ticks[-1], index=len(ticks))

            def telemetry(self) -> dict:
                return {}

        return _Pacer

    def test_vertical_integration_uses_previous_speed_until_next_sample(self) -> None:
        now = [9.]
        samples = []

        def sample(idx, ts):
            now[0] = ts
            samples.append({"timestamp": ts, "velocity_y": 1. if idx == 0 else 0., "grounded": False})

        nav = self._make_nav(
            cfg=OnlineNavConfig(stereo_backend="sgbm", decoupled=True, enable_vertical=True),
            vertical_history=lambda: list(samples), clock=lambda: now[0],
        )
        with mock.patch.object(nav_online, "Pacer", self._fake_pacer([10., 10.2], sample)):
            nav._perception_loop()
        self.assertAlmostEqual(nav.dr.z_m, 0.2 * nav.dr.k)
        self.assertEqual(nav.dr.vy, 0.)

    def test_or6_vertical_source_filter_nan_and_status(self) -> None:
        vert_batches: list[list[dict]] = [
            [{"timestamp": 10.0, "source": "Grounded", "velocity_y": None, "grounded": False}],
            [{"timestamp": 11.5, "source": "VelocityY", "velocity_y": 0.1, "grounded": False}],
            [{"timestamp": 13.5, "source": "VelocityY", "velocity_y": float("nan"), "grounded": True}],
            [{"timestamp": 14.0, "source": None, "velocity_y": -1.2, "grounded": False}],
        ]
        cur_vert: list[dict] = []
        now = [9.0]

        def on_tick(idx: int, ts: float) -> None:
            now[0] = ts
            if idx < len(vert_batches):
                cur_vert.extend(vert_batches[idx])

        nav = self._make_nav(
            cfg=OnlineNavConfig(stereo_backend="sgbm", stereo_period_s=0.01, decoupled=True, kf_max_age_s=0.5),
            vertical_history=lambda: list(cur_vert),
            clock=lambda: now[0],
        )
        with mock.patch.object(nav_online, "Pacer", self._fake_pacer([10.0, 11.5, 13.5], on_tick)):
            nav._perception_loop()

        # VelocityY 样本不得刷新 _vert_grounded_at，且 NaN velocity_y 不得覆盖 _vert_vy。
        self.assertEqual(nav._vert_grounded_at, 10.0)
        self.assertFalse(nav._vert_grounded)
        self.assertFalse(nav._is_airborne(13.5))
        self.assertEqual(nav._vert_vy, 0.1)
        self.assertEqual(nav._vert_vy_at, 11.5)
        self.assertGreaterEqual(nav.status()["kf_airborne_skipped"], 2)

        # 直接写入非有限 vy 时 _is_airborne 不误判。
        nav._vert_grounded = True
        nav._vert_vy_at = 13.5
        for bad in (float("nan"), float("inf"), float("-inf")):
            nav._vert_vy = bad
            self.assertFalse(nav._is_airborne(13.5))

        # source=None 兼容旧单测：同时更新 grounded 与有限 vy。
        cur_vert.clear()
        now[0] = 13.8
        nav2 = self._make_nav(
            cfg=OnlineNavConfig(stereo_backend="sgbm", stereo_period_s=0.01, decoupled=True),
            vertical_history=lambda: [vert_batches[3][0]],
            clock=lambda: now[0],
        )
        with mock.patch.object(nav_online, "Pacer", self._fake_pacer([14.0])):
            nav2._perception_loop()
        self.assertFalse(nav2._vert_grounded)
        self.assertEqual(nav2._vert_grounded_at, 14.0)
        self.assertAlmostEqual(nav2._vert_vy, -1.2)
        self.assertEqual(nav2._vert_vy_at, 14.0)
        self.assertTrue(nav2._is_airborne(14.1))

    def test_or15_fd3_loop_has_features_refresh_guard_and_fast_turn(self) -> None:
        from types import SimpleNamespace
        from neko_anyadance_body.backend.nav_loop import KeyframeFeatures, LoopCloser

        def _feat(n_des: int, n_des3d: int) -> KeyframeFeatures:
            return KeyframeFeatures(
                uv=np.zeros((n_des, 2), np.float32),
                des=np.zeros((n_des, 32), np.uint8),
                xyz=np.zeros((n_des3d, 3), np.float32),
                des3d=np.zeros((n_des3d, 32), np.uint8),
                K=np.eye(3), size=(16, 16), eye_y=0.06,
            )

        lc = LoopCloser(LoopConfig(world_scale=S))
        self.assertFalse(lc.has_features(0))
        lc.add_keyframe(0, np.eye(4), 0.0, None)
        lc.add_keyframe(1, np.eye(4), 0.0, _feat(4, 0))
        lc.add_keyframe(2, np.eye(4), 0.0, _feat(0, 4))
        lc.add_keyframe(3, np.eye(4), 0.0, _feat(4, 2))
        self.assertEqual([lc.has_features(i) for i in range(4)], [False, False, False, True])

        def _run_batch(entries, *, with_has_features: bool = True):
            nav = self._make_nav(cfg=OnlineNavConfig(
                kf_defer_dps=45.0, kf_still_m=0.1, kf_still_deg=10.0,
                map_max_kf_per_batch=10, map_min_interval_s=10.0, stereo_backend="sgbm",
            ))
            loop_calls, mem_calls, xs_calls, dropped = [], [], [], []
            feats_by_k: dict[int, object] = {}

            class _Loops:
                def add_keyframe(self, k, T, dist, feat):
                    loop_calls.append((k, feat))
                    feats_by_k[k] = feat
                    return []
                def pose(self, k):
                    return np.eye(4)
                def status(self):
                    return {}
                def offset(self):
                    return np.zeros(2)

            if with_has_features:
                _Loops.has_features = lambda self, k: feats_by_k.get(int(k)) is not None  # type: ignore[attr-defined]

            class _Mem:
                cfg = SimpleNamespace(thumb_width=16, pose_flush_s=9999.0)
                def keyframe(self, k, feat, thumb, refresh):
                    mem_calls.append((k, feat, refresh))

            class _Xs:
                def on_keyframe(self, k, feat, dist, R_map, refresh):
                    xs_calls.append((k, feat, refresh))
                    return []

            class _Rec:
                images = False
                img_max_w = 0
                def keyframe(self, *a, **kw):
                    pass
                def line(self, *a, **kw):
                    pass
                def flush(self):
                    nav._stop.set()

            nav.loops = _Loops()  # type: ignore[assignment]
            nav._mem = _Mem()     # type: ignore[assignment]
            nav._xs = _Xs()       # type: ignore[assignment]
            nav.recorder = _Rec() # type: ignore[assignment]
            nav._mem_flushed_at = nav._clock()
            pts = np.zeros((1, 3), np.float32)
            g = np.zeros((16, 16), np.uint8)
            with mock.patch.object(nav.mapper, "add_keyframe"), \
                 mock.patch.object(nav.mapper, "drop_points", side_effect=dropped.append):
                for k, T, kind, feat, yr in entries:
                    nav._commit_keyframe(k, pts, T, feat, float(k), kind, nav._mem, None, None, (g, g), yaw_rate_dps=yr)
                nav._mapping_loop()
            return loop_calls, mem_calls, xs_calls, dropped

        f0, f1, f2, f3 = object(), object(), object(), object()
        # 1) 位移过大：refresh 降级为 False，不删上一帧点云且 mem/xs 同步 refresh=False。
        lc_c, m_c, x_c, dr = _run_batch([
            (0, self._pose(0.0, 0.0), "new", f0, 0.0),
            (1, self._pose(2.0, 0.0), "refresh", f1, 0.0),
        ])
        self.assertEqual(dr, [])
        self.assertEqual(lc_c, [(0, f0), (1, f1)])
        self.assertEqual(m_c[1], (1, f1, False))
        self.assertEqual(x_c[1], (1, f1, False))

        # 2) k=0 被 fast_turn 跳过后，k=1 静止 refresh 补回 feat；k=2 跨 ±180° 静止 refresh 时跳过 feat。
        lc_c, m_c, x_c, dr = _run_batch([
            (0, self._pose(0.0, 0.0, 178.0), "new", f0, 80.0),
            (1, self._pose(0.0, 0.0, 178.0), "refresh", f1, 0.0),
            (2, self._pose(0.0, 0.0, -179.0), "refresh", f2, 0.0),
        ])
        self.assertEqual(dr, [0, 1])
        self.assertEqual(lc_c, [(0, None), (1, f1), (2, None)])
        self.assertEqual(m_c[1], (1, f1, True))

        # 3) refresh 本身 fast_turn=True 与降级 new 且 fast_turn=True 均不得绕过 fast_turn。
        lc_c, m_c, _, dr = _run_batch([
            (0, self._pose(0.0, 0.0), "new", f0, 80.0),
            (1, self._pose(0.0, 0.0), "refresh", f1, 80.0),
            (2, self._pose(2.0, 0.0), "refresh", f2, 80.0),
            (3, self._pose(2.0, 0.0), "refresh", f3, 0.0),
        ])
        self.assertEqual(lc_c, [(0, None), (1, None), (2, None), (3, f3)])
        self.assertEqual(dr, [0, 2])
        self.assertEqual([r[1] for r in m_c[:3]], [None, None, None])

        # 4) 旧桩无 has_features 时默认 prev_has_feat=True。
        lc_c, _, _, dr = _run_batch([
            (0, self._pose(0.0, 0.0), "new", f0, 80.0),
            (1, self._pose(0.0, 0.0), "refresh", f1, 0.0),
        ], with_has_features=False)
        self.assertEqual(lc_c, [(0, None), (1, None)])
        self.assertEqual(dr, [0])

    def test_or15_stereo_busy_policy_undo_and_stale_seq(self) -> None:
        from neko_anyadance_body.backend.stereo_backend import StereoBusy

        nav = self._make_nav(cfg=OnlineNavConfig(stereo_backend="sgbm", stereo_min_period_s=0.0, decoupled=True))
        z = np.zeros((4, 4), np.uint8)
        job_kf = (7, 1.0, z, z, None, None, np.eye(3), 100.0, 2.0, 2.0, 0.126, "new", np.eye(4), 0.0, 0.0)
        job_plain = (8, 1.1, z, z, None, None, np.eye(3), 100.0, 2.0, 2.0, 0.126, None, np.eye(4), 0.0, 0.0)

        class _BusyMatcher:
            def __init__(self, target_nav: OnlineNavigator, bump_gen: bool = False, stop_on_err: bool = True) -> None:
                self.target_nav = target_nav
                self.bump_gen = bump_gen
                self.stop_on_err = stop_on_err
            def compute(self, left, right):
                if self.bump_gen:
                    self.target_nav._gen += 1
                if self.stop_on_err:
                    self.target_nav._stop.set()
                raise StereoBusy("busy")
            def describe(self):
                return {"kind": "fake"}

        # gen 匹配且未 stop 时写入 _policy_undo_seq；随后 stop 退出循环。
        nav._stereo_q.put(job_kf)
        nav._gen = 1
        orig_get = nav._stereo_q.get
        got = [0]
        def _get(timeout=None):
            got[0] += 1
            if got[0] == 1:
                return orig_get(timeout=timeout)
            nav._stop.set()
            raise __import__("queue").Empty()
        with mock.patch.object(nav, "_make_matcher", return_value=_BusyMatcher(nav, stop_on_err=False)), \
             mock.patch.object(nav._stereo_q, "get", side_effect=_get):
            nav._stereo_worker_loop()
        self.assertEqual(nav._stereo_drops["busy"], 1)
        self.assertEqual(nav._policy_undo_seq, 7)

        # 普通帧 / gen 变更 / stop 均不写入 _policy_undo_seq。
        for job, bump, stop_err in ((job_plain, False, False), (job_kf, True, True), (job_kf, False, True)):
            nav2 = self._make_nav(cfg=OnlineNavConfig(stereo_backend="sgbm", stereo_min_period_s=0.0, decoupled=True))
            nav2._stereo_q.put(job)
            og2 = nav2._stereo_q.get
            g2 = [0]
            def _get2(timeout=None, _og=og2, _g=g2, _n=nav2):
                _g[0] += 1
                if _g[0] == 1:
                    return _og(timeout=timeout)
                _n._stop.set()
                raise __import__("queue").Empty()
            with mock.patch.object(nav2, "_make_matcher", return_value=_BusyMatcher(nav2, bump_gen=bump, stop_on_err=stop_err)), \
                 mock.patch.object(nav2._stereo_q, "get", side_effect=_get2):
                nav2._stereo_worker_loop()
            self.assertIsNone(nav2._policy_undo_seq)

        # 感知线程：匹配 last_kf_seq 时调用 policy.undo()；已有更新 seq 时忽略旧 undo。
        nav3 = self._make_nav(
            cfg=OnlineNavConfig(stereo_backend="sgbm", stereo_period_s=0.05, decoupled=True,
                                kf_max_age_s=1.0, kf_dist_m=10.0),
            clock=lambda: 0.0,
        )
        undo_count = [0]
        orig_undo = KeyframePolicy.undo
        def _spy_undo(self_p):
            undo_count[0] += 1
            return orig_undo(self_p)

        def on_tick(idx: int, ts: float) -> None:
            while not nav3._stereo_q.empty():
                nav3._stereo_q.get_nowait()
            if idx == 1:
                nav3._policy_undo_seq = 1  # 匹配首帧 seq=1 -> 触发 undo（第 2 拍再取 seq=2）
            elif idx == 2:
                nav3._policy_undo_seq = 1  # 陈旧 seq=1 != last_kf_seq=2 -> 不触发 undo

        with mock.patch.object(KeyframePolicy, "undo", _spy_undo), \
             mock.patch.object(nav_online, "Pacer", self._fake_pacer([0.1, 0.2, 0.3], on_tick)):
            nav3._perception_loop()
        self.assertEqual(undo_count[0], 1)
        self.assertIsNone(nav3._policy_undo_seq)
        self.assertEqual(nav3._stereo_seq, 3)

    def test_or16_avoid_reset_gen_block_and_drive_disabled(self) -> None:
        blocked = [None]
        nav = self._make_nav(drive_block_reason=lambda: blocked[0])
        nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.2}  # type: ignore[method-assign]
        nav._stereo_at = 1.0
        nav._clearance = (3.0, 3.0, 3.0)
        nav.session.step = lambda est, local_stop=False: {"state": "following", "forward": 0.0, "turn_rate": 0.0}  # type: ignore[method-assign]

        nav._avoid_stopped = True
        nav._avoid_bias_ema = 0.6
        with mock.patch.object(OnlineNavigator, "running", new_callable=mock.PropertyMock, return_value=True), \
             mock.patch.object(type(nav.mapper), "__len__", return_value=1):
            self.assertTrue(nav.goto(1.0, 2.0)["ok"])
            self.assertEqual(nav._avoid_reset_gen, 1)
            self.assertTrue(nav._avoid_stopped)  # HTTP 线程不直接清空
            self.assertTrue(nav.explore()["ok"])
            self.assertEqual(nav._avoid_reset_gen, 2)

        nav.session.mode = "goto"
        nav._control_tick(1.0)
        self.assertEqual(nav._avoid_seen_gen, 2)
        self.assertFalse(nav._avoid_stopped)
        self.assertEqual(nav._avoid_bias_ema, 0.0)

        # block 分支复位避障态
        nav._avoid_stopped = True
        blocked[0] = "paused"
        nav._control_tick(1.1)
        self.assertFalse(nav._avoid_stopped)

        # drive_enabled=False 分支复位避障态
        nav._avoid_stopped = True
        blocked[0] = None
        nav.drive_enabled = False
        nav._control_tick(1.2)
        self.assertFalse(nav._avoid_stopped)

    def test_bump_barrier_pauses_while_ardy_awaiting_walk_start(self) -> None:
        nav = self._make_nav()
        awaiting = [True]
        bumps = []
        nav._awaiting_walk_start_fn = lambda: awaiting[0]
        nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.2}  # type: ignore[method-assign]
        nav._clearance = (3.0, 3.0, 3.0)
        nav.session.mode = "goto"
        nav.session.ng = object()  # type: ignore[assignment]
        nav.session.step = lambda est, local_stop=False: {"state": "following", "forward": 0.36, "turn_rate": 0.0}  # type: ignore[method-assign]
        nav.session.note_physical_bump = lambda x, y, **kw: bumps.append((x, y))  # type: ignore[method-assign]

        # 等待 ARDY 生成首段 walking 期间（3.0 s 未推杆）：绝不误打假 bump_barrier
        t = 10.0
        for _ in range(15):
            nav._stereo_at = t
            nav._control_tick(t)
            t += 0.2
        self.assertEqual(bumps, [])
        self.assertEqual(nav._push_stall_s, 0.0)

        # 开始真实推杆（awaiting=False）后若仍持续零位移 >= 1.8 s：照常触发空气墙碰壁检测
        awaiting[0] = False
        for _ in range(12):
            nav._stereo_at = t
            nav._control_tick(t)
            t += 0.2
        self.assertGreaterEqual(len(bumps), 1)

    def test_ardy_path_target_gates_on_safety_and_returns_live_path(self) -> None:
        from neko_anyadance_body.backend.nav_follow import PathFollower

        now = [50.0]
        nav = self._make_nav(clock=lambda: now[0])
        nav._has_alive_threads = lambda: True  # type: ignore[method-assign]
        nav._pose_at = 50.0
        nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.2}  # type: ignore[method-assign]
        nav.session.mode = "goto"
        nav.session.follower = PathFollower([[0.0, 0.0], [1.2, 0.0], [1.2, 1.0]])
        nav._last_step = {"state": "following"}

        snap = nav.ardy_path_target(cruise_speed_mps=1.30)
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertTrue(snap["reaches_goal"])
        self.assertAlmostEqual(snap["cruise_speed_mps"], 1.30, places=4)
        self.assertAlmostEqual(snap["goal_local"][0], 1.2, places=4)
        self.assertAlmostEqual(snap["goal_local"][1], -1.0, places=4)

        # 安全门：近障停、强避障偏航、avoid_clear、原地转向或位姿过期必须返回 None
        nav._avoid_stopped = True
        self.assertIsNone(nav.ardy_path_target())
        nav._avoid_stopped = False

        nav._avoid_bias_ema = 0.50
        self.assertIsNone(nav.ardy_path_target())
        nav._avoid_bias_ema = 0.0

        nav._last_step = {"state": "following", "avoid_clear": True}
        self.assertIsNone(nav.ardy_path_target())

        nav._last_step = {"state": "turning"}
        self.assertIsNone(nav.ardy_path_target())

        nav._last_step = {"state": "following"}
        now[0] = 60.0  # pose stale
        self.assertIsNone(nav.ardy_path_target())

    def test_or16_semantic_reproj_busy_and_accum(self) -> None:
        now = [100.0]
        nav = self._make_nav(clock=lambda: now[0])
        class _Loops:
            def poses(self):
                return {0: np.eye(4)}
        nav.loops = _Loops()  # type: ignore[assignment]

        started = threading.Event()
        release = threading.Event()
        class _BlockingSm:
            def update_poses(self, poses):
                started.set()
                release.wait(timeout=2.0)

        class _CountSm:
            def __init__(self) -> None:
                self.calls = 0
            def update_poses(self, poses):
                self.calls += 1

        old_sm = _BlockingSm()
        nav._semantic = old_sm  # type: ignore[assignment]
        nav._schedule_semantic_pose_update(0.20)
        self.assertTrue(started.wait(timeout=2.0))
        old_th = nav._semantic_reproj_thread
        # 切换新会话语义对象并置 busy=True；旧线程结束不得清零。
        nav._semantic = _CountSm()  # type: ignore[assignment]
        nav._semantic_reproj_busy = True
        release.set()
        old_th.join(timeout=2.0)
        self.assertTrue(nav._semantic_reproj_busy)

        # 连续两次 0.07 m 累计 >= 0.12 m 触发标脏，节流解除后重投影并清零累计。
        nav2 = self._make_nav(clock=lambda: now[0])
        nav2.loops = _Loops()  # type: ignore[assignment]
        sm2 = _CountSm()
        nav2._semantic = sm2  # type: ignore[assignment]
        nav2._semantic_loop_at = now[0]  # 处于 2.5 s 节流窗内
        nav2._schedule_semantic_pose_update(0.07)
        self.assertFalse(nav2._semantic_pose_dirty)
        nav2._schedule_semantic_pose_update(0.07)
        self.assertTrue(nav2._semantic_pose_dirty)
        now[0] += 3.0
        nav2._schedule_semantic_pose_update(0.0)
        nav2._semantic_reproj_thread.join(timeout=2.0)
        self.assertEqual(sm2.calls, 1)
        self.assertEqual(nav2._semantic_moved_accum_m, 0.0)

        # poses() 与 Thread.start() 抛异常时均不得永久卡死 _semantic_reproj_busy。
        nav3 = self._make_nav(clock=lambda: now[0])
        nav3._semantic = _CountSm()  # type: ignore[assignment]
        class _BadLoops:
            def poses(self):
                raise RuntimeError("boom")
        nav3.loops = _BadLoops()  # type: ignore[assignment]
        with self.assertRaises(RuntimeError):
            nav3._schedule_semantic_pose_update(0.20)
        self.assertFalse(nav3._semantic_reproj_busy)
        self.assertTrue(nav3._semantic_pose_dirty)

        nav3.loops = _Loops()  # type: ignore[assignment]
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("no_thread")):
            nav3._schedule_semantic_pose_update(0.0)
        self.assertFalse(nav3._semantic_reproj_busy)
        self.assertIsNone(nav3._semantic_reproj_thread)
        self.assertTrue(any("semantic_loop" in e for e in nav3._errors))

    def test_or16_align_landmark_race_and_stale_last_step(self) -> None:
        nav = self._make_nav()
        nav.session.mode = "idle"
        act = {"label": "chair", "state": "approaching", "entity_xy_world": [1.0, 0.0], "view_yaw_deg": 0.0}
        nav._active_landmark = act
        nav._last_step = {"state": "following", "reason": "ok", "forward": 0.5, "turn_rate": 0.0}

        enters = [0]
        real_lock = nav._nav_lock
        class _RacyLock:
            def __enter__(self):
                real_lock.acquire()
                enters[0] += 1
                if enters[0] == 2:
                    nav.session.mode = "goto"  # 重入锁前被并发切换为新目标
                return self
            def __exit__(self, *a):
                real_lock.release()

        nav._nav_lock = _RacyLock()  # type: ignore[assignment]
        nav._control_tick(1.0)
        self.assertEqual(act["state"], "approaching")

        # goto_landmark 设新目标时清理陈旧 _last_step 并递增 _avoid_reset_gen。
        nav._nav_lock = real_lock
        nav._last_step = {"state": "arrived", "reason": "ok", "forward": 0.0, "turn_rate": 0.0}
        class _Sm:
            def viewing_pose_world(self, eid):
                return {"entity_id": eid, "label": "chair", "view_xy_world": [1.0, 0.0],
                        "entity_xy_world": [2.0, 0.0], "view_yaw_deg": 0.0, "best_kf_id": 0}
        nav._semantic = _Sm()  # type: ignore[assignment]
        with mock.patch.object(OnlineNavigator, "running", new_callable=mock.PropertyMock, return_value=True), \
             mock.patch.object(type(nav.mapper), "__len__", return_value=1):
            res = nav.goto_landmark(entity_id="e1")
        self.assertTrue(res["ok"])
        self.assertEqual(nav._last_step, {})
        self.assertEqual(nav._avoid_reset_gen, 1)

        # avoid_* 回写时若 _avoid_reset_gen 已递增，不得覆盖新目标清空的 _last_step。
        nav2 = self._make_nav()
        nav2.session.mode = "goto"
        nav2._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.2}  # type: ignore[method-assign]
        nav2._stereo_at = 1.0
        nav2._clearance = (1.5, 3.0, 3.0)  # 触发 avoid_slow
        nav2.session.step = lambda est, local_stop=False: {"state": "following", "forward": 1.0, "turn_rate": 0.0}  # type: ignore[method-assign]
        l_cnt = [0]
        rl = nav2._nav_lock
        class _BumpLock:
            def __enter__(self):
                rl.acquire()
                l_cnt[0] += 1
                if l_cnt[0] == 3:
                    nav2._avoid_reset_gen += 1
                    nav2._last_step = {}
                return self
            def __exit__(self, *a):
                rl.release()
        nav2._nav_lock = _BumpLock()  # type: ignore[assignment]
        nav2._control_tick(1.0)
        self.assertEqual(l_cnt[0], 3)
        self.assertEqual(nav2._last_step, {})

    def test_new1_semantic_landmarks_frontier_path_dist(self) -> None:
        from neko_anyadance_body.backend.nav_mapping import Frontier

        nav = self._make_nav()
        class _Sm:
            revision = 3
            def list_landmarks(self, **kw):
                return []
        nav._semantic = _Sm()  # type: ignore[assignment]
        nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.2}  # type: ignore[method-assign]
        nav.session.ng = object()  # type: ignore[assignment]
        fr = Frontier(goal_xy_m=(1.5, 2.5), path_dist_m=3.45, size_m=0.8)
        with mock.patch.object(nav_online, "frontiers", return_value=[fr]):
            out = nav.semantic_landmarks()
        self.assertEqual(out["frontiers"], [{"goal_xy_m": [1.5, 2.5], "dist_m": 3.45, "size_m": 0.8, "near": None}])

    def test_fd4_nan_yaw_rate_hmd_rotation_carve_and_stamp_haz(self) -> None:
        from types import SimpleNamespace
        from neko_anyadance_body.backend.nav_online import OpenVRSensors

        # 1) KeyframePolicy.decide 遇 NaN 转速视作快转推迟，超时后取 new 而非 refresh。
        p = KeyframePolicy(OnlineNavConfig(kf_max_age_s=3.0, kf_defer_max_s=1.0, kf_defer_dps=45.0))
        self.assertEqual(p.decide(0.0, np.zeros(2), 0.0, 0.0), "new")
        self.assertIsNone(p.decide(3.0, np.zeros(2), 0.0, float("nan")))
        self.assertEqual(p.deferred, 1)
        self.assertEqual(p.decide(4.1, np.zeros(2), 0.0, float("nan")), "new")

        # 2) OpenVRSensors.hmd_rotation 遇 NaN 返回 None。
        sens = OpenVRSensors()
        sens._vr = SimpleNamespace(TrackingUniverseStanding=1, k_unTrackedDeviceIndex_Hmd=0)
        sens._system = SimpleNamespace(getDeviceToAbsoluteTrackingPose=lambda *a: None)
        mat_nan = [[1.0, float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        sens._poses = [SimpleNamespace(bPoseIsValid=True, mDeviceToAbsoluteTracking=mat_nan)]
        self.assertIsNone(sens.hmd_rotation())
        mat_ok = [[1.0, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 1.6], [0.0, 0.0, 1.0, -0.2]]
        sens._poses = [SimpleNamespace(bPoseIsValid=True, mDeviceToAbsoluteTracking=mat_ok)]
        rot = sens.hmd_rotation()
        self.assertIsNotNone(rot)
        np.testing.assert_allclose(rot, np.eye(3))

        # 3) carve_free_space 在 fast_turn=True 时跳过，fast_turn=False 时执行。
        for yr, expected in ((80.0, 0), (10.0, 1)):
            nav = self._make_nav(cfg=OnlineNavConfig(kf_defer_dps=45.0, loop_closure=False, map_min_interval_s=10.0))
            carved = []
            class _Sm:
                cfg = SimpleNamespace(enable_carve=True, min_luma=0.0, auto_save=False)
                def try_reserve_keyframe(self, *a, **kw):
                    return None
                def status(self):
                    return {"observations": 1}
                def carve_free_space(self, *a, **kw):
                    carved.append(a[0])
                def update_poses(self, *a, **kw):
                    pass
            class _Rec:
                images = False
                img_max_w = 0
                def keyframe(self, *a, **kw):
                    pass
                def line(self, *a, **kw):
                    pass
                def flush(self):
                    nav._stop.set()
            nav._semantic = _Sm()  # type: ignore[assignment]
            nav._semantic_carve_seq = 3
            nav.recorder = _Rec()  # type: ignore[assignment]
            rgb = np.full((8, 8, 3), 100, np.uint8)
            g = np.full((8, 8), 100, np.uint8)
            with mock.patch.object(nav.mapper, "add_keyframe"), \
                 mock.patch.object(nav_online, "is_dark_frame", return_value=False):
                nav._commit_keyframe(0, np.zeros((1, 3), np.float32), np.eye(4), None, 1.0, "new",
                                     None, rgb, (rgb, rgb), (g, g), intr=(100.0, 4.0, 4.0, 8, 8), yaw_rate_dps=yr)
                nav._mapping_loop()
            self.assertEqual(len(carved), expected)

        # 4) _stamp_haz 传入 walked_half_m=max(0.20, radius_m)。
        for radius, exp_half in ((0.35, 0.35), (0.10, 0.20)):
            seen_kw: dict = {}
            class _SpySm:
                revision = 0
                def __init__(self, *a, **kw):
                    pass
                def stamp_hard_hazards(self, ng, **kw):
                    seen_kw.update(kw)
                    return 0
            nav = self._make_nav(cfg=OnlineNavConfig(radius_m=radius), semantic_vlm_fn=lambda *a, **kw: [])
            with mock.patch.object(nav_online, "resolve_vlm_config", return_value=("", "", "", "")), \
                 mock.patch.object(nav_online, "IncrementalSemanticMap", _SpySm), \
                 mock.patch.object(nav_online, "SemanticVlmWorker", lambda *a, **kw: object()):
                nav._begin_semantic(override=True)
            nav.session.hazard_stamper(object())
            self.assertAlmostEqual(seen_kw["walked_half_m"], exp_half)


class Batch1LifecycleTests(unittest.TestCase):
    """OR-1（运行中拒绝切换世界）与 OR-2（stop 超时保活/代号隔离/每会话独立事件与队列）。"""

    @staticmethod
    def _make_service(tmp: str):
        from neko_anyadance_body.backend.service import BackendService

        svc = BackendService(
            {"world_model": {"enabled": True, "persist": True},
             "navmesh": {"stereo_backend": "sgbm", "stereo_prewarm": False}},
            tmp,
            state_dir=tmp,
        )
        svc.navmesh = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(stereo_backend="sgbm", stereo_prewarm=False,
                                stereo_period_s=0.05, map_min_interval_s=10.0,
                                decoupled=True),
            world_identity=svc.world_model.identity,
            memory=svc.navmesh_memory,
        )
        svc._started = True
        return svc

    def test_or1_reject_world_switch_while_running_and_allow_idempotent(self) -> None:
        from neko_anyadance_body.backend.world_model import WorldModel

        with tempfile.TemporaryDirectory() as tmp:
            svc = self._make_service(tmp)
            id_path = svc.world_model.identity_path

            # 1) 启动前为 None；启动后 None -> A 必须拒绝且不落盘。
            with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
                 mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
                st_start = svc.navmesh_start()
                try:
                    self.assertTrue(st_start["ok"])
                    self.assertTrue(svc.navmesh.running)

                    rej_na = svc.world_model_set_world("wrld_a", "Alpha")
                    self.assertIs(rej_na["accepted"], False)
                    self.assertEqual(rej_na["reason"], "navmesh_running")
                    self.assertIn("停止", rej_na["error"])
                    self.assertIsNone(rej_na["world_key"])
                    self.assertIsNone(rej_na["world_name"])
                    self.assertEqual(rej_na["world_source"], "unknown")
                    self.assertIsNone(rej_na["memory_partition"])
                    self.assertIn("world_conflict_risk", rej_na)
                    self.assertIn("restored", rej_na)
                    self.assertFalse(id_path.exists())
                finally:
                    svc.navmesh_stop()

            # 2) 停止后切换 None -> A 正常落盘。
            ok_a = svc.world_model_set_world("wrld_a", "Alpha")
            self.assertIs(ok_a["accepted"], True)
            self.assertEqual(ok_a["world_key"], "wrld_a")
            self.assertTrue(id_path.exists())
            saved_before = id_path.read_text(encoding="utf-8")

            # 3) 再次运行中：A -> B 与 A -> None 均拒绝且不改状态/不改落盘；
            #    同世界 A -> "WRLD_A "（仅补 world_name）允许通过。
            with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
                 mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()), \
                 mock.patch.object(svc.world_model, "_save_identity", wraps=svc.world_model._save_identity) as spy_save:
                svc.navmesh_start()
                try:
                    rej_ab = svc.world_model_set_world("wrld_b", "Beta")
                    self.assertIs(rej_ab["accepted"], False)
                    self.assertEqual(rej_ab["reason"], "navmesh_running")
                    self.assertEqual(rej_ab["world_key"], "wrld_a")
                    self.assertEqual(rej_ab["world_name"], "Alpha")
                    self.assertEqual(rej_ab["world_source"], "manual_id")
                    self.assertEqual(rej_ab["memory_partition"], svc.world_model.memory_partition())
                    self.assertEqual(id_path.read_text(encoding="utf-8"), saved_before)
                    self.assertEqual(spy_save.call_count, 0)

                    rej_an = svc.world_model_set_world(None)
                    self.assertIs(rej_an["accepted"], False)
                    self.assertEqual(rej_an["reason"], "navmesh_running")
                    self.assertEqual(rej_an["world_key"], "wrld_a")
                    self.assertEqual(spy_save.call_count, 0)

                    # 同世界键幂等提交（大小写/空白归一化后一致，仅改可读名）允许。
                    ok_same = svc.world_model_set_world("  WRLD_A ", "Alpha Renamed")
                    self.assertIs(ok_same["accepted"], True)
                    self.assertEqual(ok_same["world_key"], "wrld_a")
                    self.assertEqual(svc.world_model.identity()["world_name"], "Alpha Renamed")
                    self.assertEqual(spy_save.call_count, 1)
                finally:
                    svc.navmesh_stop()

            # 4) 停止完成后 A -> B 正常通过。
            self.assertFalse(svc.navmesh.running)
            ok_b = svc.world_model_set_world("wrld_b", "Beta")
            self.assertIs(ok_b["accepted"], True)
            self.assertEqual(ok_b["world_key"], "wrld_b")
            self.assertEqual(json.loads(id_path.read_text(encoding="utf-8"))["world_key"], "wrld_b")

            # 5) stop() 超时仍有存活线程（running=True）时同样拒绝切换。
            entered = threading.Event()
            release = threading.Event()
            def _stuck_map(*_a, **_kw):
                entered.set()
                release.wait(timeout=5.0)
            stuck_t = threading.Thread(target=_stuck_map, name="navmesh-mapping", daemon=True)
            stuck_t.start()
            self.assertTrue(entered.wait(timeout=2.0))
            try:
                svc.navmesh._threads = [stuck_t]
                st_to = svc.navmesh.stop(timeout_s=0.02)
                self.assertTrue(st_to["running"])
                self.assertIs(st_to["ok"], False)
                st_re_svc = svc.navmesh_start()
                self.assertIs(st_re_svc["ok"], False)
                self.assertEqual(st_re_svc["reason"], "previous_session_threads_alive")
                with mock.patch.object(svc.navmesh, "stop", return_value=st_to):
                    self.assertIs(svc.navmesh_stop()["ok"], False)
                rej_to = svc.world_model_set_world("wrld_c")
                self.assertIs(rej_to["accepted"], False)
                self.assertEqual(rej_to["reason"], "navmesh_running")
                self.assertEqual(rej_to["world_key"], "wrld_b")
            finally:
                release.set()
                stuck_t.join(timeout=2.0)

            # 6) 无 navmesh 或独立 WorldModel.set_world 仍正常。
            svc.navmesh = None  # type: ignore[assignment]
            self.assertIs(svc.world_model_set_world("wrld_none_nav")["accepted"], True)
            wm_solo = WorldModel(enabled=False, persist=False, state_dir=Path(tmp))
            self.assertIs(wm_solo.set_world("wrld_solo")["accepted"], True)

    def test_or1_serializes_set_world_with_navmesh_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = self._make_service(tmp)
            svc.world_model.set_world("wrld_a")
            in_start = threading.Event()
            allow_finish = threading.Event()
            orig_avatar = svc.navmesh._avatar_snapshot

            def _slow_avatar():
                in_start.set()
                allow_finish.wait(timeout=3.0)
                return orig_avatar()

            svc.navmesh._avatar_snapshot = _slow_avatar
            set_result: list[dict] = []
            set_done = threading.Event()

            with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
                 mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
                t_start = threading.Thread(target=svc.navmesh_start, daemon=True)
                t_start.start()
                self.assertTrue(in_start.wait(timeout=2.0))
                t_set = threading.Thread(
                    target=lambda: (set_result.append(svc.world_model_set_world("wrld_b")), set_done.set()),
                    daemon=True,
                )
                t_set.start()
                # start 仍在锁内时 set_world 不得提前返回。
                self.assertFalse(set_done.wait(timeout=0.08))
                allow_finish.set()
                t_start.join(timeout=3.0)
                self.assertTrue(set_done.wait(timeout=3.0))
                try:
                    self.assertIs(set_result[0]["accepted"], False)
                    self.assertEqual(set_result[0]["reason"], "navmesh_running")
                    self.assertEqual(svc.world_model.identity()["world_key"], "wrld_a")
                    self.assertIsNotNone(svc.navmesh._mem)
                    self.assertEqual(svc.navmesh.status()["memory"].get("world_key"), "wrld_a")
                finally:
                    svc.navmesh_stop()

    def test_or2_stop_timeout_keeps_alive_thread_skips_loops_and_blocks_restart(self) -> None:
        from types import SimpleNamespace
        from neko_anyadance_body.backend.nav_memory import NavMemoryStore

        with tempfile.TemporaryDirectory() as tmp:
            mem_store = NavMemoryStore(Path(tmp))
            nav = Batch0OnlineFixesTest._make_nav(
                cfg=OnlineNavConfig(stereo_backend="sgbm", stereo_prewarm=False,
                                    stereo_period_s=0.05, map_min_interval_s=10.0,
                                    decoupled=True, loop_closure=True),
                memory=mem_store,
                world_identity=lambda: {"world_key": "wrld_or2"},
            )
            entered = threading.Event()
            release = threading.Event()

            def _blocked_mapping(gen=None, stop_ev=None, map_ev=None):
                entered.set()
                release.wait(timeout=5.0)

            with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
                 mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
                with mock.patch.object(nav, "_mapping_loop", side_effect=_blocked_mapping):
                    nav.start()
                try:
                    self.assertTrue(entered.wait(timeout=2.0))
                    old_gen = nav._gen
                    old_stop = nav._stop
                    old_q = nav._stereo_q
                    old_map_ev = nav._map_event
                    self.assertIsNotNone(nav._mem)
                    self.assertEqual(nav.status()["memory"].get("world_key"), "wrld_or2")

                    fake_rec = SimpleNamespace(
                        images=False, img_max_w=0, keyframes=0, dropped=0, bytes=0, stopped=None,
                        keyframe=mock.Mock(), line=mock.Mock(),
                        flush=mock.Mock(), close=mock.Mock(), write_meta_tail=mock.Mock(),
                        status=lambda: {"stopped": None},
                    )
                    nav.recorder = fake_rec  # type: ignore[assignment]
                    with mock.patch.object(nav.loops, "poses", wraps=nav.loops.poses) as spy_poses:
                        st_stop = nav.stop(timeout_s=0.25)
                        # stop 超时：存活建图线程仍在 _threads，running=True，且未碰 loops.poses / rec / memory。
                        self.assertTrue(nav.running)
                        self.assertTrue(st_stop["running"])
                        self.assertIs(st_stop["ok"], False)
                        self.assertEqual(st_stop["reason"], "threads_still_alive")
                        self.assertIs(st_stop["mapping_alive"], True)
                        self.assertEqual(st_stop["still_alive"], ["navmesh-mapping"])
                        self.assertEqual([t.name for t in nav._threads], ["navmesh-mapping"])
                        self.assertTrue(old_stop.is_set())
                        self.assertGreater(nav._gen, old_gen)
                        spy_poses.assert_not_called()
                        fake_rec.close.assert_not_called()
                        fake_rec.write_meta_tail.assert_not_called()
                        self.assertIsNotNone(nav._mem)

                    # 仍有存活线程时再 start() 必须被拒：不 _reset()、不清空旧 stop_ev、不换队列。
                    with mock.patch.object(nav, "_reset", wraps=nav._reset) as spy_reset:
                        st_rej = nav.start()
                        self.assertIs(st_rej["ok"], False)
                        self.assertIs(st_rej["started"], False)
                        self.assertEqual(st_rej["reason"], "previous_session_threads_alive")
                        self.assertEqual(st_rej["still_alive"], ["navmesh-mapping"])
                        spy_reset.assert_not_called()
                        self.assertIs(nav._stop, old_stop)
                        self.assertTrue(old_stop.is_set())
                        self.assertIs(nav._stereo_q, old_q)

                    # _rescale_restart 在 stop() 超时后同样安全中止，不重开也不追加 _rescales。
                    with mock.patch.object(nav, "start") as spy_start, \
                         mock.patch.object(nav, "stop", return_value={"still_alive": ["navmesh-mapping"], "ok": False}):
                        # 模拟重开线程在旧线程存活且未设 _stop 的窗口进入：stop 超时返回 still_alive。
                        saved_stop = nav._stop
                        nav._stop = threading.Event()
                        try:
                            nav._rescale_restart({"factor": 1.0})
                        finally:
                            nav._stop = saved_stop
                        spy_start.assert_not_called()
                        self.assertEqual(nav._rescales, [])

                    # 放行旧建图线程后，running 变 False；再次 start() 成功且先于 _reset() 自增 _gen。
                    stuck_th = nav._threads[0]
                    release.set()
                    stuck_th.join(timeout=2.0)
                    self.assertFalse(nav.running)

                    gen_before_restart = nav._gen
                    gen_at_reset: list[int] = []
                    orig_reset = nav._reset
                    def _spy_reset():
                        gen_at_reset.append(nav._gen)
                        return orig_reset()

                    with mock.patch.object(nav, "_reset", side_effect=_spy_reset):
                        st_re = nav.start()
                    self.assertTrue(st_re["running"])
                    self.assertNotIn("ok", st_re)
                    self.assertEqual(len(gen_at_reset), 1)
                    self.assertGreater(gen_at_reset[0], gen_before_restart)
                    self.assertEqual(nav._gen, gen_at_reset[0])
                    self.assertTrue(old_stop.is_set())
                    self.assertIsNot(nav._stop, old_stop)
                    self.assertIsNot(nav._stereo_q, old_q)
                    self.assertIsNot(nav._map_event, old_map_ev)
                    # 延迟收尾已关闭上一场记忆会话，新会话能正常开启记忆而非 session_already_active。
                    fake_rec.close.assert_called_once()
                    self.assertIsNotNone(nav._mem)
                    self.assertEqual(st_re["memory"].get("world_key"), "wrld_or2")
                finally:
                    release.set()
                    nav.stop(timeout_s=1.0)

    def test_or2_stereo_worker_stale_isolation(self) -> None:
        import queue as _queue
        from neko_anyadance_body.backend.stereo_backend import StereoBusy, StereoWorkerError

        z = np.zeros((4, 4), np.uint8)
        job_old = (11, 1.0, z, z, None, None, np.eye(3), 100.0, 2.0, 2.0, 0.126, "new", np.eye(4), 0.0, 0.0)
        job_new = (22, 2.0, z, z, None, None, np.eye(3), 100.0, 2.0, 2.0, 0.126, "new", np.eye(4), 0.0, 0.0)

        for outcome in ("worker_error", "busy", "runtime_error", "ok"):
            nav = Batch0OnlineFixesTest._make_nav(
                cfg=OnlineNavConfig(stereo_backend="sgbm", stereo_min_period_s=0.0, decoupled=True)
            )
            entered = threading.Event()
            release = threading.Event()

            class _SlowMatcher:
                def __init__(self, mode: str) -> None:
                    self.mode = mode
                def compute(self, left, right):
                    entered.set()
                    release.wait(timeout=3.0)
                    if self.mode == "worker_error":
                        raise StereoWorkerError("crashed")
                    if self.mode == "busy":
                        raise StereoBusy("compiling")
                    if self.mode == "runtime_error":
                        raise RuntimeError("bad frame")
                    return np.zeros((4, 4), np.float32)
                def describe(self):
                    return {"kind": "fake"}

            old_gen = nav._gen
            old_stop = nav._stop
            old_q = nav._stereo_q
            old_q.put(job_old)

            with mock.patch.object(nav, "_make_matcher", return_value=_SlowMatcher(outcome)), \
                 mock.patch.object(nav, "_commit_keyframe") as spy_commit:
                th = threading.Thread(
                    target=nav._stereo_worker_loop,
                    args=(old_gen, old_stop, old_q, nav._map_event),
                    daemon=True,
                )
                th.start()
                self.assertTrue(entered.wait(timeout=2.0), msg=f"outcome={outcome}")

                # 模拟旧会话 stop() + 新会话替换事件/队列并放入新帧。
                old_stop.set()
                nav._gen += 1
                new_stop = threading.Event()
                new_q: _queue.Queue = _queue.Queue(maxsize=1)
                new_q.put(job_new)
                nav._stop = new_stop
                nav._stereo_q = new_q
                nav._stereo_degraded = False
                nav._policy_undo_seq = None
                nav._stereo_drops["busy"] = 0
                nav._errors.clear()

                release.set()
                th.join(timeout=2.0)
                self.assertFalse(th.is_alive(), msg=f"outcome={outcome}")

                self.assertFalse(nav._stereo_degraded, msg=f"outcome={outcome}")
                self.assertIsNone(nav._policy_undo_seq, msg=f"outcome={outcome}")
                self.assertEqual(nav._stereo_drops["busy"], 0, msg=f"outcome={outcome}")
                self.assertEqual(nav._errors, [], msg=f"outcome={outcome}")
                spy_commit.assert_not_called()
                # 旧线程不得从新会话的 _stereo_q 偷帧。
                self.assertEqual(new_q.qsize(), 1, msg=f"outcome={outcome}")
                self.assertEqual(new_q.get_nowait()[0], 22)

        # _make_matcher 慢返回且已 stale 时不得覆写新会话 self._matcher。
        nav_m = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(stereo_backend="sgbm", stereo_min_period_s=0.0, decoupled=True)
        )
        new_matcher = object()
        stale_matcher = object()
        old_stop = nav_m._stop
        old_gen = nav_m._gen
        def _slow_make(*_a, **_kw):
            old_stop.set()
            nav_m._gen += 1
            nav_m._matcher = new_matcher
            return stale_matcher
        with mock.patch.object(nav_online, "make_stereo_backend", side_effect=_slow_make):
            ret = nav_m._make_matcher(100.0, (4, 4), gen=old_gen, stop_ev=old_stop)
        self.assertIs(ret, stale_matcher)
        self.assertIs(nav_m._matcher, new_matcher)


class Batch2OnlineFixesTest(unittest.TestCase):
    """OR-5 / OR-7 / OR-8 / ST-7 / FD-5 / FD-6 回归测试。"""

    def test_stereo_safety_precedes_features_in_both_paths(self) -> None:
        pts = np.tile(np.array([0.53, 0., -0.65], np.float32), (360, 1))
        for decoupled in (False, True):
            for outcome in ("ok", "rejected", "error"):
                with self.subTest(decoupled=decoupled, outcome=outcome):
                    nav = Batch0OnlineFixesTest._make_nav(
                        cfg=OnlineNavConfig(stereo_backend="sgbm", decoupled=decoupled, stereo_period_s=0.01,
                                            stereo_min_period_s=0., stereo_prewarm=False, loop_closure=False),
                        clock=lambda: 0.9,
                    )
                    nav.loops = mock.Mock()
                    nav._make_matcher = mock.Mock(return_value=_FakeMatcher())
                    nav._select_keyframe = mock.Mock(return_value=("new", -math.inf))
                    nav._validate_keyframe = mock.Mock(return_value=(outcome != "rejected", None))
                    nav._keyframe_features = mock.Mock(
                        return_value=(None, None), side_effect=RuntimeError("ORB error") if outcome == "error" else None,
                    )
                    with mock.patch.object(nav_online, "Pacer", Batch0OnlineFixesTest._fake_pacer([1.])), \
                         mock.patch.object(nav_online._StereoFrame, "point_cloud", return_value=(pts, 0)):
                        nav._perception_loop()
                        if decoupled:
                            # 手动消费唯一的采集帧，下一次取帧时结束，不启动真实线程。
                            def get_job(timeout):
                                if nav._stereo_q.empty():
                                    nav._stop.set()
                                    return None
                                return nav._stereo_q.get_nowait()

                            nav._last_yaw_rate_dps = 123.0
                            nav._stereo_worker_loop(stereo_q=mock.Mock(get=get_job))
                            self.assertEqual(nav._near_obstacle_diag[-1]["yaw_rate_dps"], 0.0)
                    self.assertTrue(nav._near)
                    self.assertEqual(nav._stereo_at, 1.)
                    self.assertEqual(nav._keyframe_features.call_count, int(outcome != "rejected"))
                    self.assertEqual(nav._kf_next_id, int(outcome == "ok"))
                    self.assertEqual(nav._last_committed_kf, 0 if outcome == "ok" else -1)
                    self.assertEqual([item[0] for kind, item in nav._pending if kind == "kf"],
                                     [0] if outcome == "ok" else [])
                    self.assertEqual(bool(nav._errors), outcome == "error")

    def test_or5_commit_keyframe_uses_captured_dist_m(self) -> None:
        z = np.zeros((4, 4), np.uint8)
        pts = np.zeros((1, 3), np.float32)

        # 1) 直接调用 _commit_keyframe：显式 dist_m 覆盖漂移后的 self.dr.dist_m；省略则回退。
        nav = Batch0OnlineFixesTest._make_nav(cfg=OnlineNavConfig(loop_closure=False, stereo_backend="sgbm"))
        nav.dr.dist_m = 99.0
        nav._commit_keyframe(0, pts, np.eye(4), None, 1.0, "new", None, None, None, (z, z), dist_m=1.25)
        nav._commit_keyframe(1, pts, np.eye(4), None, 2.0, "new", None, None, None, (z, z))
        self.assertAlmostEqual(nav._pending[0][1][3], 1.25)
        self.assertAlmostEqual(nav._pending[1][1][3], 99.0)

        # 2) 解耦路径：_stereo_worker_loop 透传 job[13]（并兼容 15/16 元组 rot_src）。
        for extra, exp_src in ((), "hmd"), (("frame_timing",), "frame_timing"):
            nav_d = Batch0OnlineFixesTest._make_nav(
                cfg=OnlineNavConfig(decoupled=True, loop_closure=False,
                                    stereo_backend="sgbm", stereo_min_period_s=0.0)
            )
            nav_d.dr.dist_m = 50.0
            job = (1, 1.0, z, z, None, None, np.eye(3), 100.0, 2.0, 2.0,
                   0.126, "new", np.eye(4), 2.5, 0.0) + extra
            nav_d._stereo_q.put(job)
            orig_commit = nav_d._commit_keyframe

            def _commit_and_stop(*a, _orig=orig_commit, _nav=nav_d, **kw):
                _orig(*a, **kw)
                _nav._stop.set()

            with mock.patch.object(nav_d, "_make_matcher", return_value=_FakeMatcher()), \
                 mock.patch.object(nav_online, "stereo_points", return_value=pts), \
                 mock.patch.object(nav_d, "_commit_keyframe", side_effect=_commit_and_stop):
                nav_d._stereo_worker_loop()
            self.assertEqual(len(nav_d._pending), 1)
            self.assertAlmostEqual(nav_d._pending[0][1][3], 2.5)
            self.assertEqual(nav_d._pending[0][1][11], exp_src)

        # 3) 内联路径：_perception_loop 使用采集拍快照，不受 matcher.compute 期间 dr.dist_m 变化影响。
        nav_i = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(decoupled=False, loop_closure=False,
                                stereo_backend="sgbm", stereo_period_s=0.01),
            clock=lambda: 0.9,
        )
        nav_i.dr.dist_m = 3.5

        class _DriftMatcher(_FakeMatcher):
            def compute(self, left, right):
                nav_i.dr.dist_m = 88.0
                return super().compute(left, right)

        with mock.patch.object(nav_online, "Pacer", Batch0OnlineFixesTest._fake_pacer([1.0, 1.05])), \
             mock.patch.object(nav_i, "_make_matcher", return_value=_DriftMatcher()), \
             mock.patch.object(nav_online, "stereo_points", return_value=pts):
            nav_i._perception_loop()
        kf_items = [it for kd, it in nav_i._pending if kd == "kf"]
        self.assertGreaterEqual(len(kf_items), 1)
        self.assertAlmostEqual(kf_items[0][3], 3.5)

    def test_or7_http_reads_immutable_band_and_surface_snapshots(self) -> None:
        import base64

        pts = ground_and_wall(None)
        g = np.zeros((4, 4), np.uint8)
        nav = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(map_min_interval_s=0.05, loop_closure=False,
                                stereo_backend="sgbm", mapper=MapperConfig(hi_bands=True))
        )
        # 尚未建图时 status() 不碰活 mapper。
        with mock.patch.object(nav.mapper, "band_counts", side_effect=AssertionError("live call")), \
             mock.patch.object(nav.mapper, "band_grid", side_effect=AssertionError("live call")), \
             mock.patch.object(nav.mapper, "surface_grid", side_effect=AssertionError("live call")):
            self.assertIsNone(nav.status()["height_bands"])

        nav._commit_keyframe(0, pts, np.eye(4), None, 0.0, "new", None, None, None, (g, g))
        with mock.patch.object(nav.mapper, "band_counts", wraps=nav.mapper.band_counts) as spy_bc:
            th = threading.Thread(target=nav._mapping_loop, daemon=True)
            th.start()
            try:
                deadline = time.perf_counter() + 3.0
                while time.perf_counter() < deadline and nav._map_updates < 1:
                    time.sleep(0.01)
                self.assertGreaterEqual(nav._map_updates, 1)
            finally:
                nav._stop.set()
                nav._map_event.set()
                th.join(timeout=2.0)
            self.assertEqual(spy_bc.call_count, nav._map_updates)

        ng = nav.session.ng
        self.assertIsNotNone(ng)
        self.assertIsNotNone(nav._layer_snap)
        self.assertFalse(nav._layer_snap["surface"]["mean_h"].flags.writeable)
        self.assertFalse(nav._layer_snap["bands"].flags.writeable)

        # HTTP 侧调用 status() / grid_view("surface"|"bands") 绝不触碰活 mapper。
        with mock.patch.object(nav.mapper, "band_counts", side_effect=AssertionError("live call")), \
             mock.patch.object(nav.mapper, "band_grid", side_effect=AssertionError("live call")), \
             mock.patch.object(nav.mapper, "surface_grid", side_effect=AssertionError("live call")):
            st = nav.status()
            hb = st["height_bands"]
            self.assertIsNotNone(hb)
            orig_cells = hb["bands"]["below"]["cells"]
            hb["bands"]["below"]["cells"] = -999
            self.assertEqual(nav.status()["height_bands"]["bands"]["below"]["cells"], orig_cells)

            vs = nav.grid_view("surface")
            vb = nav.grid_view("bands")
        self.assertIsNotNone(vs)
        self.assertIsNotNone(vb)
        self.assertIs(vs["ramp"]["available"], True)
        self.assertIs(vb["ramp"]["available"], True)
        self.assertTrue(vb["ramp"]["edges_m"])
        for view in (vs, vb):
            img = cv2.imdecode(np.frombuffer(base64.b64decode(view["png_base64"]), np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(img.shape, ng.grid.shape + (3,))

        # hi_bands=False 时返回 None / hi_bands_disabled 且不调活 mapper。
        nav_off = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(map_min_interval_s=0.05, loop_closure=False,
                                stereo_backend="sgbm", mapper=MapperConfig(hi_bands=False))
        )
        nav_off._commit_keyframe(0, pts, np.eye(4), None, 0.0, "new", None, None, None, (g, g))
        th_off = threading.Thread(target=nav_off._mapping_loop, daemon=True)
        th_off.start()
        try:
            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline and nav_off._map_updates < 1:
                time.sleep(0.01)
        finally:
            nav_off._stop.set()
            nav_off._map_event.set()
            th_off.join(timeout=2.0)
        self.assertIsNone(nav_off.status()["height_bands"])
        self.assertIs(nav_off.grid_view("surface")["ramp"]["available"], False)
        self.assertIs(nav_off.grid_view("bands")["ramp"]["available"], False)

    def test_or8_loop_offset_atomic_publish_and_bypass_throttle(self) -> None:
        pts = ground_and_wall(None)
        g = np.zeros((4, 4), np.uint8)
        now = [10.0]

        class _FakeLoops:
            def __init__(self) -> None:
                self.off = np.zeros(2, dtype=float)
                self.found: list[dict] = []
                self._poses: dict[int, np.ndarray] = {}

            def add_keyframe(self, k, T, dist, feat):
                T_m = np.array(T, dtype=float, copy=True)
                T_m[0, 3] += self.off[0]
                T_m[1, 3] += self.off[1]
                self._poses[k] = T_m
                return list(self.found)

            def pose(self, k):
                return self._poses[k]

            def poses(self):
                return dict(self._poses)

            def offset(self):
                return self.off.copy()

            def status(self):
                return {"keyframes": len(self._poses), "loops": len(self.found)}

        nav = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(map_min_interval_s=10.0, loop_closure=False, stereo_backend="sgbm"),
            clock=lambda: now[0],
        )
        loops = _FakeLoops()
        nav.loops = loops  # type: ignore[assignment]
        nav._pose = np.eye(4, dtype=float)
        nav._pose_at = now[0]

        in_comp2 = threading.Event()
        rel_comp2 = threading.Event()
        seen_est: list[dict] = []
        off_during_apply2: list[np.ndarray] = []
        orig_compute = nav.session.compute
        orig_apply = nav.session.apply
        comp_n = [0]

        def _spy_compute(est, snap):
            comp_n[0] += 1
            seen_est.append(dict(est))
            if comp_n[0] == 2:
                in_comp2.set()
                rel_comp2.wait(timeout=3.0)
            return orig_compute(est, snap)

        def _spy_apply(res):
            if comp_n[0] == 2:
                off_during_apply2.append(nav._offset.copy())
            return orig_apply(res)

        nav._commit_keyframe(0, pts, np.eye(4), None, 10.0, "new", None, None, None, (g, g))
        with mock.patch.object(nav.session, "compute", side_effect=_spy_compute), \
             mock.patch.object(nav.session, "apply", side_effect=_spy_apply):
            th = threading.Thread(target=nav._mapping_loop, daemon=True)
            th.start()
            try:
                deadline = time.perf_counter() + 3.0
                while time.perf_counter() < deadline and nav._map_updates < 1:
                    time.sleep(0.01)
                self.assertEqual(nav._map_updates, 1)
                ng1 = nav.session.ng

                # 回环发生：在 10 s 节流窗口内立即触发 compute #2。
                now[0] = 10.1
                nav._pose_at = now[0]
                loops.off = np.array([2.0, -3.0], dtype=float)
                loops.found = [{"a": 0, "b": 1}]
                nav._commit_keyframe(1, pts, np.eye(4), None, 10.1, "new", None, None, None, (g, g))

                self.assertTrue(in_comp2.wait(timeout=2.0), "回环更新未绕过 map_min_interval_s 节流")
                # compute() 期间对外 _offset 仍是旧值，但 compute() 收到的是新 pending_offset。
                np.testing.assert_allclose(nav._offset, [0.0, 0.0])
                np.testing.assert_allclose(nav._est()["xy"], [0.0, 0.0])
                np.testing.assert_allclose(seen_est[1]["xy"], [2.0 * S, -3.0 * S])
                self.assertIs(nav.session.ng, ng1)

                rel_comp2.set()
                deadline = time.perf_counter() + 3.0
                while time.perf_counter() < deadline and nav._map_updates < 2:
                    time.sleep(0.01)
                self.assertEqual(nav._map_updates, 2)
                self.assertIsNot(nav.session.ng, ng1)
                np.testing.assert_allclose(off_during_apply2[0], [0.0, 0.0])
                np.testing.assert_allclose(nav._offset, [2.0, -3.0])
                np.testing.assert_allclose(nav._est()["xy"], [2.0 * S, -3.0 * S])
            finally:
                rel_comp2.set()
                nav._stop.set()
                nav._map_event.set()
                th.join(timeout=2.0)

        # 未进 compute() 即 stop_ev 退出：pending_offset 不得发布。
        nav._stop = threading.Event()
        nav._map_event = threading.Event()
        loops.off = np.array([9.0, 9.0], dtype=float)
        loops.found = [{"a": 1, "b": 2}]

        class _StopOnFlush:
            images = False
            img_max_w = 0
            def keyframe(self, *a, **kw): pass
            def line(self, *a, **kw): pass
            def flush(self): nav._stop.set()

        nav.recorder = _StopOnFlush()  # type: ignore[assignment]
        nav._commit_keyframe(2, pts, np.eye(4), None, 10.2, "new", None, None, None, (g, g))
        nav._mapping_loop()
        np.testing.assert_allclose(nav._offset, [2.0, -3.0])

    def test_st7_rejects_invalid_baseline_and_sanitizes_nonfinite(self) -> None:
        from types import SimpleNamespace

        # 1) OpenVRSensors.open() 拒绝 <= 0 / NaN / Inf 基线并调用 shutdown。
        for lx, rx in ((0.03, 0.03), (0.06, -0.06), (0.0, float("nan")),
                       (0.0, float("inf")), (float("-inf"), 0.0)):
            class _Sys:
                def getEyeToHeadTransform(self, eye, _lx=lx, _rx=rx):
                    x = _lx if eye == 0 else _rx
                    return [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 0]]

            fake_vr = SteamVROpenGuardTest._FakeOpenVR(system=_Sys())
            sentinel = object()
            prev = sys.modules.get("openvr", sentinel)
            sys.modules["openvr"] = fake_vr  # type: ignore[assignment]
            try:
                sens = nav_online.OpenVRSensors()
                with self.assertRaisesRegex(RuntimeError, "invalid stereo baseline_m"):
                    sens.open()
                self.assertEqual(fake_vr.shutdown_calls, 1)
                self.assertEqual(sens.baseline_m, 0.0)
            finally:
                if prev is sentinel:
                    sys.modules.pop("openvr", None)
                else:
                    sys.modules["openvr"] = prev

        # 2) check_baseline() 对 NaN/Inf 不输出 nan/inf（可通过 allow_nan=False 序列化）。
        cfg = OnlineNavConfig()
        for bad in (float("nan"), float("inf"), float("-inf")):
            res = check_baseline(bad, cfg)
            self.assertIs(res["ok"], False)
            self.assertIsNone(res["measured_m"])
            json.dumps(res, allow_nan=False)

            res_exp = check_baseline(0.126, OnlineNavConfig(expected_baseline_m=bad))
            self.assertIsNone(res_exp["ok"])
            self.assertIsNone(res_exp["expected_m"])
            json.dumps(res_exp, allow_nan=False)

        res_off = check_baseline(float("nan"), OnlineNavConfig(expected_baseline_m=0.0))
        self.assertIsNone(res_off["ok"])
        self.assertIsNone(res_off["measured_m"])
        json.dumps(res_off, allow_nan=False)

        # 3) _perception_loop 保护 mem.annotate / status() / events 不写入 nan/inf。
        class _BadSensors(FakeSensors):
            baseline_m = float("nan")
            def open(self) -> dict:
                return {"size": [4, 4], "baseline_m": float("inf")}

        annotated: list[dict] = []
        rec_lines: list[tuple[str, dict]] = []
        nav = Batch0OnlineFixesTest._make_nav(
            sensors_factory=_BadSensors,
            cfg=OnlineNavConfig(decoupled=False, stereo_backend="sgbm"),
        )
        nav._mem = SimpleNamespace(
            annotate=lambda **kw: annotated.append(kw),
            status=lambda: {"active": True},
        )  # type: ignore[assignment]
        nav.recorder = SimpleNamespace(
            images=False, line=lambda name, obj: rec_lines.append((name, obj)),
            status=lambda: {"stopped": None},
        )  # type: ignore[assignment]
        class _ImmediateStopPacer:
            def __init__(self, *a, **kw): pass
            def reset(self): pass
            def ticks(self): yield SimpleNamespace(stopped=True, actual=1.0, index=0)
            def telemetry(self): return {}

        with mock.patch.object(nav_online, "Pacer", _ImmediateStopPacer):
            nav._perception_loop()
        self.assertEqual(len(annotated), 1)
        self.assertIsNone(annotated[0]["baseline_m"])
        self.assertIsNone(annotated[0]["sensors"]["baseline_m"])
        self.assertIsNone(annotated[0]["baseline_check"]["measured_m"])
        json.dumps(annotated[0], allow_nan=False)
        st = nav.status()
        self.assertIsNone(st["sensors"]["baseline_m"])
        self.assertIsNone(st["baseline_check"]["measured_m"])
        json.dumps({"sensors": st["sensors"], "baseline_check": st["baseline_check"]}, allow_nan=False)
        self.assertIsNone(rec_lines[0][1]["baseline_m"])
        json.dumps(rec_lines[0][1], allow_nan=False)

    def test_fd5_read_stereo_rgb_flushes_before_frame_timing(self) -> None:
        events: list[str] = []

        class _Eye:
            def __init__(self, tag: str, with_flush: bool = True) -> None:
                self.tag = tag
                if with_flush:
                    self.flush = lambda: events.append(f"{self.tag}.flush")

            def copy(self) -> None:
                events.append(f"{self.tag}.copy")

            def map_rgb(self) -> np.ndarray:
                events.append(f"{self.tag}.map")
                return np.zeros((4, 4, 3), dtype=np.uint8)

        sens = nav_online.OpenVRSensors()
        sens._eyes = [_Eye("L"), _Eye("R")]
        rot = np.eye(3, dtype=float)
        with mock.patch.object(sens, "_capture_frame_timing_rotation",
                               side_effect=lambda: (events.append("getFrameTiming"), rot)[1]):
            pair = sens.read_stereo_rgb()
        self.assertIsNotNone(pair)
        self.assertEqual(events, ["L.copy", "R.copy", "R.flush", "getFrameTiming", "L.map", "R.map"])
        self.assertIs(sens.last_stereo_rotation, rot)

        # 旧/无 flush() 的 Eye 桩仍兼容。
        events.clear()
        sens._eyes = [_Eye("L", with_flush=False), _Eye("R", with_flush=False)]
        with mock.patch.object(sens, "_capture_frame_timing_rotation",
                               side_effect=lambda: (events.append("getFrameTiming"), None)[1]):
            self.assertIsNotNone(sens.read_stereo_rgb())
        self.assertEqual(events, ["L.copy", "R.copy", "getFrameTiming", "L.map", "R.map"])

    def test_fd6_policy_uses_r_img_yaw_and_records_fast_turn_rot_src(self) -> None:
        # 1) policy.decide 在解耦与内联两条路径均使用 r_img 的 yaw（而非 r_ob/T 的 yaw）。
        r_now_hmd = hmd_yaw(40.0)
        r_img_hmd = hmd_yaw(15.0)
        r_img_base = hmd_to_base_rotation(r_img_hmd)
        exp_yaw = math.atan2(r_img_base[1, 0], r_img_base[0, 0])
        r_ob_base = hmd_to_base_rotation(r_now_hmd)
        ob_yaw = math.atan2(r_ob_base[1, 0], r_ob_base[0, 0])
        self.assertNotAlmostEqual(exp_yaw, ob_yaw)

        for decoupled in (True, False):
            class _FtSensors(FakeSensors):
                def __init__(self) -> None:
                    super().__init__()
                    self.last_stereo_rotation: np.ndarray | None = None
                    self._calls = 0

                def hmd_rotation(self) -> np.ndarray:
                    return r_now_hmd.copy()

                def read_stereo(self):
                    self._calls += 1
                    self.last_stereo_rotation = r_img_hmd.copy() if self._calls == 1 else None
                    z = np.zeros((4, 4), np.uint8)
                    return z, z

            seen_yaws: list[float] = []
            orig_decide = KeyframePolicy.decide

            def _spy_decide(pol, t, xy, yaw, rate, _orig=orig_decide, _out=seen_yaws):
                _out.append(float(yaw))
                return _orig(pol, t, xy, yaw, rate)

            nav = Batch0OnlineFixesTest._make_nav(
                sensors_factory=_FtSensors,
                cfg=OnlineNavConfig(decoupled=decoupled, loop_closure=False,
                                    stereo_backend="sgbm", stereo_period_s=0.05),
                clock=lambda: 0.9,
            )
            with mock.patch.object(nav_online, "Pacer", Batch0OnlineFixesTest._fake_pacer([1.0, 1.06])), \
                 mock.patch.object(KeyframePolicy, "decide", _spy_decide), \
                 mock.patch.object(nav, "_make_matcher", return_value=_FakeMatcher()), \
                 mock.patch.object(nav_online, "stereo_points", return_value=np.zeros((1, 3), np.float32)):
                nav._perception_loop()
            self.assertEqual(len(seen_yaws), 2)
            self.assertAlmostEqual(seen_yaws[0], exp_yaw, places=6)
            self.assertAlmostEqual(seen_yaws[1], ob_yaw, places=6)
            if decoupled:
                job = nav._stereo_q.get_nowait()
                self.assertEqual(job[15], "frame_timing")
            else:
                kfs = [it for kd, it in nav._pending if kd == "kf"]
                self.assertEqual(kfs[0][11], "frame_timing")

        # 2) kf_fast_turn 在 status() / meta["final"] 递增，events.jsonl 含 fast_turn 与 rot_src（兼容旧元组）。
        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = Path(tmp) / "sess"
            nav_m = Batch0OnlineFixesTest._make_nav(
                cfg=OnlineNavConfig(kf_defer_dps=45.0, loop_closure=False,
                                    map_min_interval_s=10.0, map_max_kf_per_batch=8)
            )
            rec = SessionRecorder(rec_dir, 10e6, {"test": True}, images=False)
            nav_m.recorder = rec
            pts = np.zeros((1, 3), np.float32)
            g = np.zeros((4, 4), np.uint8)
            nav_m._commit_keyframe(0, pts, Batch0OnlineFixesTest._pose(0.0, 0.0), None, 1.0, "new",
                                   None, None, None, (g, g), yaw_rate_dps=10.0, rot_src="frame_timing")
            nav_m._commit_keyframe(1, pts, Batch0OnlineFixesTest._pose(1.0, 0.0), None, 2.0, "new",
                                   None, None, None, (g, g), yaw_rate_dps=80.0, rot_src="hmd")
            nav_m._commit_keyframe(2, pts, Batch0OnlineFixesTest._pose(2.0, 0.0), None, 3.0, "new",
                                   None, None, None, (g, g), yaw_rate_dps=float("nan"), rot_src="frame_timing")
            # 旧 9 元组：缺省 fast_turn=False, rot_src="hmd"。
            nav_m._pending.append(("kf", (3, pts, Batch0OnlineFixesTest._pose(3.0, 0.0), 0.0,
                                          None, 4.0, False, None, None)))
            nav_m._map_event.set()
            orig_flush = rec.flush
            with mock.patch.object(nav_m.mapper, "add_keyframe"), \
                 mock.patch.object(rec, "flush", side_effect=lambda: (orig_flush(), nav_m._stop.set())):
                nav_m._mapping_loop()
            self.assertEqual(nav_m.status()["kf_fast_turn"], 2)
            nav_m._stop_session(0.5)
            meta = json.loads((rec_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["final"]["kf_fast_turn"], 2)
            evs = [json.loads(line) for line in (rec_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            kf_evs = [e for e in evs if e["kind"] == "kf"]
            self.assertEqual([(e["k"], e["fast_turn"], e["rot_src"]) for e in kf_evs], [
                (0, False, "frame_timing"),
                (1, True, "hmd"),
                (2, True, "frame_timing"),
                (3, False, "hmd"),
            ])
            nav_m._reset()
            self.assertEqual(nav_m.status()["kf_fast_turn"], 0)


class Batch3OnlineFixesTest(unittest.TestCase):
    """OR-9（align 线程并发与配置快照）、ST-4（shutdown 顺序与预算）、ST-5（双目镜像失效检测与自愈）。"""

    def test_or9_align_captures_config_deepcopy_and_guards_gen(self) -> None:
        from types import SimpleNamespace
        from neko_anyadance_body.backend.nav_xsession import XSessionConfig

        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp) / "wrld_or9"
            h = Harness(armed=False)
            h.nav.cfg = OnlineNavConfig(world_scale=0.82, xsession=XSessionConfig(align_min_constraints=11),
                                        xsession_world_tree=True)
            h.nav._xs = SimpleNamespace(
                world_dir=wdir,
                write_back=lambda *a, **k: {"written": True},
                status=lambda: {"active": True, "reason": "ok"},
            )
            entered = threading.Event()
            release = threading.Event()
            seen_scales: list[float] = []
            seen_tree_scales: list[float] = []

            def _fake_align(wd, sid, cfg_xs):
                seen_scales.append(cfg_xs.loop.world_scale)
                entered.set()
                release.wait(timeout=3.0)
                return {"ok": True, "sid": sid, "scale": cfg_xs.loop.world_scale}

            def _fake_tree(wd, cfg_xs, *, world_scale=None):
                seen_tree_scales.append((cfg_xs.loop.world_scale, world_scale))
                raise RuntimeError("stale tree error")

            with mock.patch.object(nav_online, "align_into_auto", side_effect=_fake_align), \
                 mock.patch.object(nav_online, "align_world_tree", side_effect=_fake_tree):
                h.nav._end_xsession("S1")
                self.assertTrue(entered.wait(timeout=3.0))
                self.assertEqual(h.nav.status()["xsession_align"], {"state": "running"})
                # 在线程运行期间原地篡改 cfg.xsession、替换 cfg、关闭 world_tree、递增 _gen。
                h.nav.cfg.xsession.loop.world_scale = 9.99
                h.nav.cfg = OnlineNavConfig(world_scale=2.5, xsession_world_tree=False)
                sentinel = {"ok": True, "sid": "S2_NEWER"}
                with h.nav._state_lock:
                    h.nav._gen += 1
                    h.nav._align_out = sentinel
                th = h.nav._align_thread
                release.set()
                assert th is not None
                th.join(timeout=3.0)

            self.assertEqual(seen_scales, [0.82])
            self.assertEqual(seen_tree_scales, [(0.82, 0.82)], "世界树 pass 也必须沿用捕获时的开关与配置拷贝")
            self.assertIs(h.nav._align_out, sentinel, "旧代 align 线程不得覆写新会话的 _align_out")
            self.assertEqual(h.nav._errors, [], "旧代 align 线程错误不得污染新会话 _errors")

            # 同代完成时正常写回 _align_out。
            h.nav.cfg = OnlineNavConfig(world_scale=1.15, xsession_world_tree=False)
            with mock.patch.object(nav_online, "align_into_auto",
                                   side_effect=lambda wd, sid, c: {"ok": True, "sid": sid, "scale": c.loop.world_scale}):
                h.nav._end_xsession("S3")
                assert h.nav._align_thread is not None
                h.nav._align_thread.join(timeout=3.0)
            self.assertEqual(h.nav.status()["xsession_align"], {"ok": True, "sid": "S3", "scale": 1.15})

    def test_or9_align_serializes_same_world_dir_and_allows_parallel_different(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w_same_a = Path(tmp) / "World_Same"
            w_same_b = Path(str(w_same_a).lower())
            active = 0
            max_active = 0
            guard = threading.Lock()
            both_started = threading.Event()
            first_entered = threading.Event()
            release_first = threading.Event()

            def _fake_same(wd, sid, cfg_xs):
                nonlocal active, max_active
                with guard:
                    active += 1
                    max_active = max(max_active, active)
                if sid == "A":
                    first_entered.set()
                    release_first.wait(timeout=3.0)
                else:
                    both_started.set()
                with guard:
                    active -= 1
                return {"ok": True}

            h = Harness(armed=False)
            h.nav.cfg = OnlineNavConfig(xsession_world_tree=False)
            with mock.patch.object(nav_online, "align_into_auto", side_effect=_fake_same):
                t1 = threading.Thread(target=h.nav._align_xsession, args=("A", w_same_a))
                t2 = threading.Thread(target=h.nav._align_xsession, args=("B", w_same_b))
                t1.start()
                self.assertTrue(first_entered.wait(timeout=3.0))
                t2.start()
                self.assertFalse(both_started.wait(timeout=0.15), "同 world_dir（含大小写变体）必须串行")
                release_first.set()
                t1.join(timeout=3.0)
                t2.join(timeout=3.0)
            self.assertEqual(max_active, 1)

            # 不同 world_dir 可并发执行。
            barrier = threading.Barrier(2, timeout=3.0)
            w_diff_a = Path(tmp) / "World_1"
            w_diff_b = Path(tmp) / "World_2"
            with mock.patch.object(nav_online, "align_into_auto",
                                   side_effect=lambda wd, sid, c: (barrier.wait(), {"ok": True})[1]):
                t3 = threading.Thread(target=h.nav._align_xsession, args=("C", w_diff_a))
                t4 = threading.Thread(target=h.nav._align_xsession, args=("D", w_diff_b))
                t3.start()
                t4.start()
                t3.join(timeout=3.0)
                t4.join(timeout=3.0)
            self.assertFalse(t3.is_alive())
            self.assertFalse(t4.is_alive())

    def test_or9_align_threads_pruned_and_bounded_join_in_shutdown(self) -> None:
        from types import SimpleNamespace

        h = Harness(armed=False)
        h.nav.cfg = OnlineNavConfig(xsession_world_tree=False)
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp) / "wrld_join"
            h.nav._xs = SimpleNamespace(
                world_dir=wdir, write_back=lambda *a, **k: {"written": True},
                status=lambda: {"active": True, "reason": "ok"},
            )
            with mock.patch.object(nav_online, "align_into_auto", return_value={"ok": True}):
                h.nav._end_xsession("FAST")
                fast_th = h.nav._align_thread
                assert fast_th is not None
                fast_th.join(timeout=3.0)

            entered = threading.Event()
            release = threading.Event()

            def _slow_align(wd, sid, cfg_xs):
                entered.set()
                release.wait(timeout=5.0)
                return {"ok": True}

            with mock.patch.object(nav_online, "align_into_auto", side_effect=_slow_align), \
                 mock.patch.object(nav_online, "close_las2"), \
                 mock.patch.object(nav_online, "wait_prewarm_thread", return_value=True), \
                 mock.patch.object(nav_online, "_SHUTDOWN_BUDGET_S", 0.2), \
                 mock.patch.object(nav_online, "_SHUTDOWN_PREWARM_MAX_S", 0.1):
                h.nav._end_xsession("SLOW")
                slow_th = h.nav._align_thread
                assert slow_th is not None
                self.assertTrue(entered.wait(timeout=3.0))
                # 已结束的 fast_th 在新线程启动时被清理；_reset() 也不应丢弃仍在运行的 slow_th。
                self.assertNotIn(fast_th, h.nav._align_threads)
                self.assertIn(slow_th, h.nav._align_threads)
                h.nav._reset()
                self.assertIsNone(h.nav._align_thread)
                self.assertIn(slow_th, h.nav._align_threads)

                t0 = time.monotonic()
                h.nav.shutdown()
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 1.0, f"shutdown 应受预算约束，实际耗时 {elapsed:.3f}s")
                self.assertTrue(slow_th.is_alive())
                self.assertIn(slow_th, h.nav._align_threads)

                release.set()
                slow_th.join(timeout=3.0)
                h.nav.shutdown()
                self.assertEqual(h.nav._align_threads, [])

    def test_st4_shutdown_order_and_budget(self) -> None:
        h = Harness(armed=False)
        events: list[tuple[str, float | None]] = []

        def _close():
            events.append(("close_las2", None))
            time.sleep(0.05)

        def _wait(timeout_s: float):
            events.append(("wait_prewarm", float(timeout_s)))
            return True

        with mock.patch.object(nav_online, "close_las2", side_effect=_close), \
             mock.patch.object(nav_online, "wait_prewarm_thread", side_effect=_wait):
            h.nav.shutdown()

        self.assertEqual([e[0] for e in events], ["close_las2", "wait_prewarm"])
        wt = events[1][1]
        assert wt is not None
        self.assertGreaterEqual(wt, 0.0)
        self.assertLessEqual(wt, nav_online._SHUTDOWN_PREWARM_MAX_S)
        self.assertLess(nav_online._SHUTDOWN_BUDGET_S, 3.0)

        # close_las2 抛异常时仍继续 wait_prewarm_thread 并记录 stereo_close。
        events.clear()
        with mock.patch.object(nav_online, "close_las2", side_effect=RuntimeError("close boom")), \
             mock.patch.object(nav_online, "wait_prewarm_thread", side_effect=_wait):
            h.nav.shutdown()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], "wait_prewarm")
        self.assertTrue(any("stereo_close" in e for e in h.nav._errors), h.nav._errors)

        # close_las2 吃掉部分预算后，wait_prewarm_thread 只拿到剩余预算。
        events.clear()
        with mock.patch.object(nav_online, "_SHUTDOWN_BUDGET_S", 0.25), \
             mock.patch.object(nav_online, "_SHUTDOWN_PREWARM_MAX_S", 2.0), \
             mock.patch.object(nav_online, "close_las2", side_effect=lambda: time.sleep(0.1)), \
             mock.patch.object(nav_online, "wait_prewarm_thread", side_effect=_wait):
            h.nav.shutdown()
        assert events[0][1] is not None
        self.assertLessEqual(events[0][1], 0.2)

    def test_st5_openvr_sensors_errors_and_rebuild_eyes(self) -> None:
        from types import SimpleNamespace
        from neko_anyadance_body.backend import openvr_mirror, d3d11

        DevRemoved = openvr_mirror.D3D11DeviceRemovedError
        DescChanged = openvr_mirror.MirrorDescChangedError
        self.assertEqual(nav_online._mirror_error_types(), (DevRemoved, DescChanged))

        events: list[str] = []

        class _Eye:
            def __init__(self, tag: str, *, changed: bool = False, copy_exc=None, map_exc=None) -> None:
                self.tag = tag
                self._changed = changed
                self._copy_exc = copy_exc
                self._map_exc = map_exc
                self.closed = False

            def desc_changed(self) -> bool:
                return self._changed

            def copy(self) -> None:
                events.append(f"{self.tag}.copy")
                if self._copy_exc is not None:
                    raise self._copy_exc

            def flush(self) -> None:
                events.append(f"{self.tag}.flush")

            def map_rgb(self) -> np.ndarray:
                events.append(f"{self.tag}.map")
                if self._map_exc is not None:
                    raise self._map_exc
                return np.zeros((4, 4, 3), dtype=np.uint8)

            def close(self) -> None:
                self.closed = True
                events.append(f"{self.tag}.close")

        sens = nav_online.OpenVRSensors(target_width=720)
        # 空眼列表返回 None，不抛 IndexError。
        self.assertIsNone(sens.read_stereo_rgb())

        # 1) desc_changed() 为 False 时保持精确调用顺序。
        sens._eyes = [_Eye("L"), _Eye("R")]
        rot = np.eye(3)
        with mock.patch.object(sens, "_capture_frame_timing_rotation",
                               side_effect=lambda: (events.append("ft"), rot)[1]):
            self.assertIsNotNone(sens.read_stereo_rgb())
        self.assertEqual(events, ["L.copy", "R.copy", "R.flush", "ft", "L.map", "R.map"])
        self.assertIs(sens.last_stereo_rotation, rot)

        # 2) desc_changed() 为 True 时在 copy() 前抛真实 MirrorDescChangedError 并清空旋转。
        events.clear()
        sens._eyes = [_Eye("L"), _Eye("R", changed=True)]
        with self.assertRaises(DescChanged):
            sens.read_stereo_rgb()
        self.assertEqual(events, [])
        self.assertIsNone(sens.last_stereo_rotation)

        # 3) copy()/map_rgb() 抛真实 D3D11DeviceRemovedError 原样透传并清空旋转。
        sens.last_stereo_rotation = rot
        sens._eyes = [_Eye("L", map_exc=DevRemoved("tdr", hr=-2005270523, reason=-2005270522)), _Eye("R")]
        with self.assertRaises(DevRemoved) as ctx:
            sens.read_stereo_rgb()
        self.assertEqual(ctx.exception.hr, -2005270523)
        self.assertEqual(ctx.exception.reason, -2005270522)
        self.assertIsNone(sens.last_stereo_rotation)

        # 4) rebuild_eyes: recreate_device=False 与 True，以及非法基线 / 构造异常防泄漏。
        state = {"bl": 0.126, "w": 1280, "h": 720, "fx": 360.0, "fail_eye": None}
        created_devs: list[tuple[object, object]] = []
        created_eyes: list[object] = []

        class _Sys:
            def getEyeToHeadTransform(self, eye: int):
                half = state["bl"] * 0.5
                return [[1, 0, 0, -half if eye == 0 else half], [0, 1, 0, 0], [0, 0, 1, 0]]

        class _NewEye:
            def __init__(self, comp, dev, ctx, eye, gpu_downscale=None) -> None:
                if state["fail_eye"] == eye:
                    raise RuntimeError("eye init boom")
                self.eye = eye
                self.dev = dev
                self.desc = {"Width": state["w"], "Height": state["h"]}
                self.gpu_size = (state["w"] // 2, state["h"] // 2)
                self.closed = False
                created_eyes.append(self)

            def close(self) -> None:
                self.closed = True
                events.append(f"new{self.eye}.close")

        def _create_dev():
            d, c = object(), object()
            created_devs.append((d, c))
            events.append("create_device")
            return d, c

        old_dev, old_ctx = object(), object()
        sens._vr = SimpleNamespace(Eye_Left=0, Eye_Right=1, VRCompositor=lambda: object())
        sens._system = _Sys()
        sens._device, sens._context = old_dev, old_ctx
        old_l, old_r = _Eye("OL"), _Eye("OR")
        sens._eyes = [old_l, old_r]
        events.clear()

        with mock.patch.object(openvr_mirror, "MirrorEye", _NewEye), \
             mock.patch.object(openvr_mirror, "create_device", side_effect=_create_dev), \
             mock.patch.object(openvr_mirror, "projection_intrinsics",
                               side_effect=lambda *a: (state["fx"], state["fx"], 10.0, 20.0)), \
             mock.patch.object(d3d11, "_release", side_effect=lambda p: events.append("release")):
            # recreate_device=False
            self.assertTrue(sens.rebuild_eyes(recreate_device=False))
            self.assertTrue(old_l.closed and old_r.closed)
            self.assertIs(sens._device, old_dev)
            self.assertEqual(len(created_devs), 0)
            self.assertEqual(sens.size, (640, 360))
            self.assertEqual(sens.fx, 360.0)
            self.assertAlmostEqual(sens.baseline_m, 0.126)
            self.assertEqual(sens.rebuilds, 1)

            # recreate_device=True：先关眼，再 release context/device，再 create_device。
            events.clear()
            state.update(bl=0.14, w=1600, h=900, fx=420.0)
            self.assertTrue(sens.rebuild_eyes(recreate_device=True))
            self.assertEqual(events[:5], ["new0.close", "new1.close", "release", "release", "create_device"])
            self.assertIsNot(sens._device, old_dev)
            self.assertEqual(sens.size, (800, 450))
            self.assertEqual(sens.fx, 420.0)
            self.assertAlmostEqual(sens.baseline_m, 0.14)
            self.assertEqual(sens.rebuilds, 2)

            # 非法基线返回 False，不覆写旧基线/rebuilds。
            for bad_bl in (0.0, -0.05, float("nan"), float("inf")):
                state["bl"] = bad_bl
                self.assertFalse(sens.rebuild_eyes(recreate_device=False))
                self.assertAlmostEqual(sens.baseline_m, 0.14)
                self.assertEqual(sens.rebuilds, 2)
                self.assertEqual(sens._eyes, [])

            # 右眼构造失败时关闭已创建的左眼，不泄漏。
            state.update(bl=0.126, fail_eye=1)
            created_eyes.clear()
            self.assertFalse(sens.rebuild_eyes(recreate_device=False))
            self.assertEqual(len(created_eyes), 1)
            self.assertTrue(created_eyes[0].closed)
            self.assertEqual(sens._eyes, [])

    def test_st5_perception_loop_none_streak_and_rebuild_recovery(self) -> None:
        z = np.zeros((4, 4), dtype=np.uint8)
        plan: list[object] = [None, None, (z, z), None, None, None, (z, z)]
        rebuilds: list[bool] = []
        observed: list[tuple[int, int, float | None]] = []

        class _SeqSensors(FakeSensors):
            size = (32, 24)

            def __init__(self) -> None:
                super().__init__()
                self.i = 0

            def read_stereo(self):
                if self.i > 0:
                    st = nav.status()
                    observed.append((st["stereo_none_streak"], st["stereo_rebuilds"], nav._stereo_at))
                item = plan[self.i]
                self.i += 1
                return item

            def rebuild_eyes(self, *, recreate_device: bool = False) -> bool:
                rebuilds.append(recreate_device)
                self.size = (64, 48)
                self.fx = 250.0
                return True

        nav = Batch0OnlineFixesTest._make_nav(
            sensors_factory=_SeqSensors,
            cfg=OnlineNavConfig(decoupled=False, loop_closure=False, stereo_backend="sgbm", stereo_period_s=0.05),
            clock=lambda: 0.9,
        )
        ticks = [1.0 + 0.06 * k for k in range(len(plan))]
        with mock.patch.object(nav_online, "Pacer", Batch0OnlineFixesTest._fake_pacer(ticks)), \
             mock.patch.object(nav_online, "_STEREO_NONE_REBUILD_THRESHOLD", 3), \
             mock.patch.object(nav_online, "_STEREO_MAX_REBUILDS", 2), \
             mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()), \
             mock.patch.object(nav_online, "stereo_points", return_value=np.zeros((1, 3), np.float32)):
            nav._perception_loop()

        # 第 1、2 次 None：streak=1,2 且 _stereo_at 未刷新。
        self.assertEqual(observed[0], (1, 0, None))
        self.assertEqual(observed[1], (2, 0, None))
        # 第 3 次有效帧：streak 归零，_stereo_at 刷新为 ticks[2]。
        self.assertEqual(observed[2][0], 0)
        self.assertAlmostEqual(observed[2][2], ticks[2])
        # 第 4、5 次 None：streak=1,2 且 _stereo_at 保持 ticks[2] 不刷新。
        self.assertEqual(observed[3][0], 1)
        self.assertAlmostEqual(observed[3][2], ticks[2])
        self.assertEqual(observed[4][0], 2)
        self.assertAlmostEqual(observed[4][2], ticks[2])
        # 第 6 次 None（第 3 连续）：触发 rebuild_eyes(False)，成功后 streak 归零、rebuilds=1。
        self.assertEqual(observed[5][0], 0)
        self.assertEqual(observed[5][1], 1)
        self.assertAlmostEqual(observed[5][2], ticks[2])
        self.assertEqual(rebuilds, [False])
        st = nav.status()
        self.assertEqual(st["stereo_none_streak"], 0)
        self.assertEqual(st["stereo_rebuilds"], 1)
        self.assertEqual(st["sensors"]["size"], [64, 48])
        self.assertEqual(st["sensors"]["fx"], 250.0)
        self.assertEqual(st["errors"], [])

        nav._reset()
        self.assertEqual(nav.status()["stereo_none_streak"], 0)
        self.assertEqual(nav.status()["stereo_rebuilds"], 0)

        # 无 rebuild_eyes 且连续 None 达阈值：记录一次 stereo_capture 错误，不刷爆。
        class _NoneOnlySensors(FakeSensors):
            def read_stereo(self):
                return None

        nav2 = Batch0OnlineFixesTest._make_nav(
            sensors_factory=_NoneOnlySensors,
            cfg=OnlineNavConfig(decoupled=False, loop_closure=False, stereo_backend="sgbm", stereo_period_s=0.05),
            clock=lambda: 0.9,
        )
        with mock.patch.object(nav_online, "Pacer",
                               Batch0OnlineFixesTest._fake_pacer([1.0 + 0.06 * k for k in range(6)])), \
             mock.patch.object(nav_online, "_STEREO_NONE_REBUILD_THRESHOLD", 3):
            nav2._perception_loop()
        st2 = nav2.status()
        self.assertEqual(st2["stereo_none_streak"], 6)
        self.assertEqual(st2["stereo_rebuilds"], 0)
        self.assertIsNone(nav2._stereo_at)
        self.assertEqual(len([e for e in st2["errors"] if "stereo_capture" in e]), 1)

    def test_st5_perception_loop_mirror_error_caps_and_stop_guard(self) -> None:
        from neko_anyadance_body.backend import openvr_mirror

        DevRemoved = openvr_mirror.D3D11DeviceRemovedError
        DescChanged = openvr_mirror.MirrorDescChangedError

        calls: list[bool] = []
        seq: list[object] = [
            DescChanged("d1"),
            DescChanged("d2"),
            DescChanged("d3"),   # 超出 cap=2 -> 记错误，不再调用 rebuild_eyes
            DevRemoved("g1", hr=0x887A0005, reason=0x887A0006),    # rebuild 返回 False -> 记错误
            DevRemoved("g2", hr=0x887A0005, reason=0x887A0006),    # 超出 cap=1 -> 记错误，不再调用 rebuild_eyes
        ]

        class _ErrSensors(FakeSensors):
            size = (32, 24)

            def __init__(self) -> None:
                super().__init__()
                self.i = 0

            def read_stereo(self):
                item = seq[self.i]
                self.i += 1
                raise item

            def rebuild_eyes(self, *, recreate_device: bool = False) -> bool:
                calls.append(recreate_device)
                return not recreate_device

        nav = Batch0OnlineFixesTest._make_nav(
            sensors_factory=_ErrSensors,
            cfg=OnlineNavConfig(decoupled=False, loop_closure=False, stereo_backend="sgbm", stereo_period_s=0.05),
            clock=lambda: 0.9,
        )
        nav._stereo_at = 0.5
        ticks = [1.0 + 0.06 * k for k in range(len(seq))]
        with mock.patch.object(nav_online, "Pacer", Batch0OnlineFixesTest._fake_pacer(ticks)), \
             mock.patch.object(nav_online, "_STEREO_MAX_REBUILDS", 2), \
             mock.patch.object(nav_online, "_STEREO_MAX_DEVICE_REBUILDS", 1):
            nav._perception_loop()

        self.assertEqual(calls, [False, False, True])
        self.assertEqual(nav.status()["stereo_rebuilds"], 2)
        self.assertAlmostEqual(nav._stereo_at, 0.5, msg="采集异常不得刷新 _stereo_at")
        errs = nav.status()["errors"]
        self.assertEqual(len([e for e in errs if "stereo_rebuild" in e]), 3, errs)

        # read_stereo 内触发 stop_ev 后返回 None：不得递增 streak 或报错。
        class _StopOnReadSensors(FakeSensors):
            def read_stereo(self):
                nav_s._stop.set()
                return None

        nav_s = Batch0OnlineFixesTest._make_nav(
            sensors_factory=_StopOnReadSensors,
            cfg=OnlineNavConfig(decoupled=False, loop_closure=False, stereo_backend="sgbm", stereo_period_s=0.05),
            clock=lambda: 0.9,
        )
        with mock.patch.object(nav_online, "Pacer", Batch0OnlineFixesTest._fake_pacer([1.0, 1.1])), \
             mock.patch.object(nav_online, "_STEREO_NONE_REBUILD_THRESHOLD", 1):
            nav_s._perception_loop()
        self.assertEqual(nav_s.status()["stereo_none_streak"], 0)
        self.assertEqual(nav_s.status()["errors"], [])

    def test_st5_stop_during_rebuild_discards_new_calibration(self) -> None:
        class _StopOnRebuild(FakeSensors):
            def read_stereo(self):
                return None

            def rebuild_eyes(self, *, recreate_device: bool = False) -> bool:
                self.baseline_m = 0.9
                nav._stop.set()
                return True

        sensors = _StopOnRebuild()
        nav = Batch0OnlineFixesTest._make_nav(sensors_factory=lambda: sensors, clock=lambda: 0.9)
        with mock.patch.object(nav_online, "Pacer", Batch0OnlineFixesTest._fake_pacer([1.0, 1.1])), \
             mock.patch.object(nav_online, "_STEREO_NONE_REBUILD_THRESHOLD", 1):
            nav._perception_loop()
        self.assertTrue(nav._stop.is_set())
        self.assertEqual(sensors.baseline_m, 0.9)
        self.assertEqual(nav._sensor_info, {"size": [720, 405]})
        self.assertEqual(nav.status()["stereo_rebuilds"], 0)
        self.assertEqual(nav.status()["errors"], [])

    def test_st5_stereo_worker_recreates_matcher_on_shape_or_fx_change(self) -> None:
        import queue

        nav = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(decoupled=True, loop_closure=False, stereo_backend="sgbm", stereo_min_period_s=0.0),
        )
        q: queue.Queue = queue.Queue()
        z1 = np.zeros((4, 4), dtype=np.uint8)
        z2 = np.zeros((8, 8), dtype=np.uint8)
        q.put((1, 1.0, z1, z1, None, None, np.eye(3), 200.0, 2.0, 2.0, 0.126, None, np.eye(4), 0.0, 0.0, "hmd"))
        q.put((2, 1.1, z1, z1, None, None, np.eye(3), 200.0, 2.0, 2.0, 0.126, None, np.eye(4), 0.0, 0.0, "hmd"))
        q.put((3, 1.2, z2, z2, None, None, np.eye(3), 300.0, 4.0, 4.0, 0.126, None, np.eye(4), 0.0, 0.0, "hmd"))
        nav._stereo_q = q
        seen: list[tuple[float, tuple[int, int] | None]] = []

        def _mk(fx, shape=None, **kw):
            seen.append((float(fx), shape))
            return _FakeMatcher()

        count = 0

        def _sp(*a, **kw):
            nonlocal count
            count += 1
            if count >= 3:
                nav._stop.set()
            return np.zeros((1, 3), dtype=np.float32)

        with mock.patch.object(nav, "_make_matcher", side_effect=_mk), \
             mock.patch.object(nav_online, "stereo_points", side_effect=_sp):
            nav._stereo_worker_loop()
        self.assertEqual(seen, [(200.0, (4, 4)), (300.0, (8, 8))])

    def test_st5_null_device_guard_and_device_recreate_retry(self) -> None:
        import ctypes
        from types import SimpleNamespace
        from neko_anyadance_body.backend import openvr_mirror, d3d11

        DevRemoved = openvr_mirror.D3D11DeviceRemovedError
        DescChanged = openvr_mirror.MirrorDescChangedError

        class _Sys:
            def getEyeToHeadTransform(self, eye: int):
                return [[1, 0, 0, -0.063 if eye == 0 else 0.063], [0, 1, 0, 0], [0, 0, 1, 0]]

        # (a) create_device 失败或任一句柄为空指针（None / 0 / c_void_p(0)）时，
        # rebuild_eyes(recreate_device=False) 必须直接返回 False 且绝不调用 MirrorEye。
        sens = nav_online.OpenVRSensors(target_width=720)
        sens._vr = SimpleNamespace(Eye_Left=0, Eye_Right=1, VRCompositor=lambda: object())
        sens._system = _Sys()
        sens._device, sens._context = ctypes.c_void_p(0x100), ctypes.c_void_p(0x200)
        mirror_calls = 0

        def _forbid_mirror(*a, **kw):
            nonlocal mirror_calls
            mirror_calls += 1
            raise AssertionError("MirrorEye must not be called with a NULL device/context")

        released: list[object] = []
        with mock.patch.object(openvr_mirror, "MirrorEye", side_effect=_forbid_mirror), \
             mock.patch.object(openvr_mirror, "create_device", side_effect=RuntimeError("tdr busy")), \
             mock.patch.object(d3d11, "_release", side_effect=lambda p: released.append(p)):
            self.assertFalse(sens.rebuild_eyes(recreate_device=True))
            self.assertIsNone(sens._device)
            self.assertIsNone(sens._context)
            self.assertEqual(sens._eyes, [])
            self.assertFalse(sens.rebuild_eyes(recreate_device=False))

        for bad_dev, bad_ctx in (
            (None, ctypes.c_void_p(0x2)),
            (ctypes.c_void_p(0x1), None),
            (0, 1),
            (1, 0),
            (ctypes.c_void_p(0), ctypes.c_void_p(0x2)),
            (ctypes.c_void_p(0x1), ctypes.c_void_p(0)),
        ):
            sens._device, sens._context = bad_dev, bad_ctx
            with mock.patch.object(openvr_mirror, "MirrorEye", side_effect=_forbid_mirror):
                self.assertFalse(sens.rebuild_eyes(recreate_device=False))

        # create_device 返回半空句柄时，释放非空那一半并双双清 None，不调 MirrorEye。
        released.clear()
        half_dev = ctypes.c_void_p(0x300)
        with mock.patch.object(openvr_mirror, "MirrorEye", side_effect=_forbid_mirror), \
             mock.patch.object(openvr_mirror, "create_device", return_value=(half_dev, ctypes.c_void_p(0))), \
             mock.patch.object(d3d11, "_release", side_effect=lambda p: released.append(p)):
            self.assertFalse(sens.rebuild_eyes(recreate_device=True))
        self.assertIn(half_dev, released)
        self.assertIsNone(sens._device)
        self.assertIsNone(sens._context)
        self.assertEqual(mirror_calls, 0)

        # (b) 真实 OpenVRSensors + 真实 D3D11DeviceRemovedError / MirrorDescChangedError：
        # 第 1 次 create_device 失败后，后续连续 None 达到阈值走第 2 次 recreate_device=True 并恢复；
        # 恢复后再遇 MirrorDescChangedError 走 recreate_device=False（needs_device_recreate 已清除）。
        def _run_end_to_end(succeed_on_second: bool) -> tuple[nav_online.OnlineNavigator, list[bool], int, list[float]]:
            rebuild_flags: list[bool] = []
            mirror_dev_ptrs: list[int] = []
            create_attempt = 0
            trigger_desc_change = False

            class _FakeEye:
                def __init__(self, comp, dev, ctx, eye, gpu_downscale=None, *, initial: bool = False) -> None:
                    self.eye = eye
                    self.initial = initial
                    self.desc = {"Width": 8, "Height": 8}
                    self.gpu_size = (4, 4)
                    self.map_count = 0
                    if not initial:
                        self.dev_val = int(dev.value)
                        mirror_dev_ptrs.append(self.dev_val)

                def desc_changed(self) -> bool:
                    return (not self.initial) and trigger_desc_change and self.eye == 0 and self.map_count == 1

                def copy(self) -> None:
                    pass

                def flush(self) -> None:
                    pass

                def map_rgb(self) -> np.ndarray:
                    if self.initial and self.eye == 0:
                        raise DevRemoved("gpu tdr", hr=0x887A0005, reason=0x887A0006)
                    self.map_count += 1
                    return np.zeros((4, 4, 3), dtype=np.uint8)

                def close(self) -> None:
                    pass

            class _RealLikeSensors(nav_online.OpenVRSensors):
                def open(self) -> dict[str, object]:
                    self._vr = SimpleNamespace(Eye_Left=0, Eye_Right=1, VRCompositor=lambda: object())
                    self._system = _Sys()
                    self._compositor = object()
                    self._device = ctypes.c_void_p(0x11)
                    self._context = ctypes.c_void_p(0x22)
                    self._eyes = [
                        _FakeEye(self._compositor, self._device, self._context, 0, initial=True),
                        _FakeEye(self._compositor, self._device, self._context, 1, initial=True),
                    ]
                    self.fx, self.cx, self.cy = 200.0, 2.0, 2.0
                    self.baseline_m = 0.126
                    self.size = (4, 4)
                    self.rebuilds = 0
                    return {"size": [4, 4], "fx": 200.0, "cx": 2.0, "cy": 2.0, "baseline_m": 0.126}

                def hmd_rotation(self) -> np.ndarray:
                    return np.eye(3)

                def rebuild_eyes(self, *, recreate_device: bool = False) -> bool:
                    nonlocal trigger_desc_change
                    rebuild_flags.append(bool(recreate_device))
                    ok = super().rebuild_eyes(recreate_device=recreate_device)
                    if ok and recreate_device:
                        trigger_desc_change = True
                    return ok

                def close(self) -> None:
                    self._eyes = []
                    self._device = self._context = None
                    self._system = None

            def _create_device():
                nonlocal create_attempt
                create_attempt += 1
                if succeed_on_second and create_attempt >= 2:
                    return ctypes.c_void_p(0x33), ctypes.c_void_p(0x44)
                raise RuntimeError(f"create_device failed #{create_attempt}")

            n_ticks = 6 if succeed_on_second else 12
            ticks = [1.0 + 0.06 * k for k in range(n_ticks)]
            nav_i = Batch0OnlineFixesTest._make_nav(
                sensors_factory=_RealLikeSensors,
                cfg=OnlineNavConfig(decoupled=False, loop_closure=False, stereo_backend="sgbm", stereo_period_s=0.05),
                clock=lambda: 0.9,
            )
            with mock.patch.object(openvr_mirror, "MirrorEye", _FakeEye), \
                 mock.patch.object(openvr_mirror, "create_device", side_effect=_create_device), \
                 mock.patch.object(openvr_mirror, "projection_intrinsics",
                                   return_value=(210.0, 210.0, 2.0, 2.0)), \
                 mock.patch.object(d3d11, "_release"), \
                 mock.patch.object(nav_online, "Pacer", Batch0OnlineFixesTest._fake_pacer(ticks)), \
                 mock.patch.object(nav_online, "_STEREO_NONE_REBUILD_THRESHOLD", 2), \
                 mock.patch.object(nav_online, "_STEREO_MAX_DEVICE_REBUILDS", 2), \
                 mock.patch.object(nav_online, "_STEREO_MAX_REBUILDS", 5), \
                 mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()), \
                 mock.patch.object(nav_online, "stereo_points", return_value=np.zeros((1, 3), np.float32)):
                nav_i._perception_loop()
            return nav_i, rebuild_flags, len(mirror_dev_ptrs), ticks

        # 第 2 次 create_device 成功：
        # tick 0: DevRemoved -> rebuild(True) 失败 (dev=None, eyes=[])
        # tick 1, 2: None -> streak=2 -> rebuild(True) 成功 (dev=0x33)
        # tick 3: 有效帧 -> _stereo_at = ticks[3], streak=0
        # tick 4: DescChanged -> rebuild(False) 成功
        # tick 5: 有效帧 -> _stereo_at = ticks[5]
        nav_ok, flags_ok, n_mirrors_ok, ticks_ok = _run_end_to_end(succeed_on_second=True)
        self.assertEqual(flags_ok, [True, True, False])
        self.assertEqual(n_mirrors_ok, 4)
        st_ok = nav_ok.status()
        self.assertEqual(st_ok["stereo_rebuilds"], 2)
        self.assertEqual(st_ok["stereo_none_streak"], 0)
        self.assertAlmostEqual(nav_ok._stereo_at, ticks_ok[5])

        # (c) 两次 create_device 均失败：止步于 _STEREO_MAX_DEVICE_REBUILDS=2，
        # 不发起任何 recreate_device=False 调用，不构造任何 MirrorEye，不刷新 _stereo_at。
        nav_fail, flags_fail, n_mirrors_fail, _ = _run_end_to_end(succeed_on_second=False)
        self.assertEqual(flags_fail, [True, True])
        self.assertEqual(n_mirrors_fail, 0)
        self.assertIsNone(nav_fail._stereo_at)
        st_fail = nav_fail.status()
        self.assertEqual(st_fail["stereo_rebuilds"], 0)
        self.assertGreaterEqual(st_fail["stereo_none_streak"], 10)
        self.assertTrue(any("cap exhausted" in e and "recreate_device=True" in e for e in st_fail["errors"]),
                        st_fail["errors"])
        self.assertEqual(len([e for e in st_fail["errors"] if "stereo_rebuild" in e]), 3, st_fail["errors"])


class Batch4SemanticOnlineTests(unittest.TestCase):
    """Batch 4：SM-9 carve 透传、SM-10 指纹/重投影刷图、3 处语义落盘/回调/停机竞态与缺 read_stereo_rgb。"""

    @staticmethod
    def _make_rec(nav: OnlineNavigator):
        class _Rec:
            images = False
            img_max_w = 0

            def keyframe(self, *a, **kw):
                pass

            def line(self, *a, **kw):
                pass

            def flush(self):
                nav._stop.set()

        return _Rec()

    def test_sm9_carve_passes_raw_pts_and_fast_turn_is_dark(self) -> None:
        from types import SimpleNamespace

        for is_dark in (False, True):
            nav = Batch0OnlineFixesTest._make_nav(
                cfg=OnlineNavConfig(kf_defer_dps=45.0, loop_closure=False, map_min_interval_s=10.0),
            )
            calls: list[tuple[int, dict]] = []
            reserved: list[int] = []

            class _Sm:
                cfg = SimpleNamespace(enable_carve=True, min_luma=12.0, auto_save=False)

                def try_reserve_keyframe(self, k, *a, **kw):
                    reserved.append(k)
                    return None

                def status(self):
                    return {"observations": 2}

                def carve_free_space(self, kf_id, pts, T_map, intr, **kw):
                    calls.append((len(pts), dict(kw)))
                    return 0

                def update_poses(self, *a, **kw):
                    return {"rebuilt": False}

            nav._semantic = _Sm()  # type: ignore[assignment]
            nav._semantic_carve_seq = 3
            nav.recorder = self._make_rec(nav)  # type: ignore[assignment]
            pts = np.zeros((12000, 3), np.float32)
            rgb = np.full((8, 8, 3), 0 if is_dark else 140, np.uint8)
            g = np.full((8, 8), 0 if is_dark else 140, np.uint8)
            with mock.patch.object(nav.mapper, "add_keyframe"), \
                 mock.patch.object(nav_online, "is_dark_frame", return_value=is_dark):
                nav._commit_keyframe(
                    0, pts, np.eye(4), None, 1.0, "new", None, rgb, (rgb, rgb), (g, g),
                    intr=(100.0, 4.0, 4.0, 8, 8), yaw_rate_dps=5.0,
                )
                nav._mapping_loop()
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], 12000)
            self.assertEqual(calls[0][1], {"fast_turn": False, "is_dark": is_dark})
            self.assertEqual(reserved, [] if is_dark else [0])
            self.assertEqual(nav._semantic_dark_skipped, 1 if is_dark else 0)

    def test_sm10_fingerprint_geometry_stamp_clear_and_rebuilt_triggers(self) -> None:
        from types import SimpleNamespace

        nav = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(loop_closure=False, map_min_interval_s=10.0),
            semantic_vlm_fn=lambda *a, **kw: ("", [], {}),
        )
        self.assertIsNone(nav._semantic_last_hazards)

        fp_box: list[tuple] = [("e1", (1.0, 2.0))]
        clear_on_stamp = [False]

        class _FpSm:
            revision = 0
            cfg = SimpleNamespace(enable_carve=False, min_luma=0.0, auto_save=False)

            def __init__(self, *a, **kw) -> None:
                self._session_id = "g1"
                self.rebuilt_next = False

            def hazard_fingerprint(self) -> tuple:
                return tuple(fp_box)

            def stamp_hard_hazards(self, ng, **kw) -> int:
                if clear_on_stamp[0]:
                    fp_box.clear()
                    return 0
                return len(fp_box)

            def update_poses(self, poses):
                return {"rebuilt": self.rebuilt_next}

            def close_session(self) -> None:
                self._session_id = f"{self._session_id}__closed"

        with mock.patch.object(nav_online, "resolve_vlm_config", return_value=("", "", "", "")), \
             mock.patch.object(nav_online, "IncrementalSemanticMap", _FpSm), \
             mock.patch.object(nav_online, "SemanticVlmWorker", lambda *a, **kw: SimpleNamespace(shutdown=lambda **k: None)):
            nav._begin_semantic(override=True)
        sm = nav._semantic
        self.assertIsNone(nav._semantic_last_hazards)

        with mock.patch.object(nav, "_request_map_update") as req:
            # 1) 首次发现硬危险 -> 更新指纹并刷图；同指纹重复提交 -> 不刷图。
            nav._on_semantic_committed({"accepted": True, "added": 1})
            self.assertEqual(req.call_count, 1)
            self.assertEqual(nav._semantic_last_hazards, (("e1", (1.0, 2.0)),))
            nav._on_semantic_committed({"accepted": True, "added": 1})
            self.assertEqual(req.call_count, 1)

            # 2) 硬危险数量仍为 1 但几何坐标变化 -> 必须刷图。
            fp_box[:] = [("e1", (1.4, 2.1))]
            nav._on_semantic_committed({"accepted": True, "added": 1})
            self.assertEqual(req.call_count, 2)
            self.assertEqual(nav._semantic_last_hazards, (("e1", (1.4, 2.1)),))

            # 3) _stamp_haz 未清除时 -> 不刷图；walked_mask 否决清除后 -> 更新为 () 并刷图一次。
            nav.session.hazard_stamper(object())
            self.assertEqual(req.call_count, 2)
            clear_on_stamp[0] = True
            nav.session.hazard_stamper(object())
            self.assertEqual(nav._semantic_last_hazards, ())
            self.assertEqual(req.call_count, 3)
            nav.session.hazard_stamper(object())
            self.assertEqual(req.call_count, 3)

            # 4) 后台重投影线程 update_poses 返回 rebuilt=False 或 rebuilt=True 无危险 -> 不刷图；
            #    rebuilt=True 且存在硬危险（即使指纹数值相同）-> 刷图。
            now = [100.0]
            nav._clock = lambda: now[0]
            nav.loops = SimpleNamespace(poses=lambda: {0: np.eye(4)})  # type: ignore[assignment]
            sm.rebuilt_next = True
            nav._schedule_semantic_pose_update(0.20)
            nav._semantic_reproj_thread.join(timeout=2.0)
            self.assertEqual(req.call_count, 3)

            fp_box[:] = [("e2", (3.0, 0.0))]
            nav._on_semantic_committed({"accepted": True, "added": 1})
            self.assertEqual(req.call_count, 4)
            now[0] += 3.0
            sm.rebuilt_next = False
            nav._schedule_semantic_pose_update(0.20)
            nav._semantic_reproj_thread.join(timeout=2.0)
            self.assertEqual(req.call_count, 4)
            now[0] += 3.0
            sm.rebuilt_next = True
            nav._schedule_semantic_pose_update(0.20)
            nav._semantic_reproj_thread.join(timeout=2.0)
            self.assertEqual(req.call_count, 5)

            # 5) _mapping_loop 内 update_poses（无 sem_payload）rebuilt=True 且有硬危险 -> 刷图。
            nav.loops = None
            nav.recorder = self._make_rec(nav)  # type: ignore[assignment]
            g = np.zeros((4, 4), np.uint8)
            with mock.patch.object(nav.mapper, "add_keyframe"):
                nav._commit_keyframe(1, np.zeros((1, 3), np.float32), np.eye(4), None, 2.0, "new",
                                     None, None, None, (g, g), intr=(100.0, 2.0, 2.0, 4, 4), yaw_rate_dps=0.0)
                nav._mapping_loop()
            self.assertEqual(req.call_count, 6)

        nav._end_semantic()
        self.assertIsNone(nav._semantic_last_hazards)

    def test_sm10_fingerprint_fallback_without_method(self) -> None:
        nav = Batch0OnlineFixesTest._make_nav()
        haz = [0]

        class _LegacySm:
            def status(self):
                return {"hard_hazards": haz[0]}

        nav._semantic = _LegacySm()  # type: ignore[assignment]
        with mock.patch.object(nav, "_request_map_update") as req:
            nav._on_semantic_committed({"accepted": True, "added": 1})
            self.assertEqual(req.call_count, 0)
            self.assertEqual(nav._semantic_last_hazards, ())
            haz[0] = 2
            nav._on_semantic_committed({"accepted": True, "added": 1})
            self.assertEqual(req.call_count, 1)
            self.assertEqual(nav._semantic_last_hazards, (("hard_hazards_count", 2),))

    def test_save_semantic_uses_returned_rev_and_never_regresses(self) -> None:
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as td:
            nav = Batch0OnlineFixesTest._make_nav(clock=lambda: 10.0)
            nav.recorder = SimpleNamespace(dir=td, status=lambda: {})  # type: ignore[assignment]
            saved_calls: list[int] = []
            enter_slow = threading.Event()
            release_slow = threading.Event()

            class _RevSm:
                cfg = SimpleNamespace(auto_save=True)

                def __init__(self) -> None:
                    self.revision = 5
                    self.mode = "bump"

                def save(self, path) -> int | None:
                    snap = self.revision
                    saved_calls.append(snap)
                    if self.mode == "bump":
                        # 落盘期间并发提交推进 revision；返回值仍是快照 5。
                        self.revision = 8
                        return 5
                    if self.mode == "slow":
                        enter_slow.set()
                        release_slow.wait(timeout=2.0)
                        return 5
                    if self.mode == "legacy":
                        return None
                    return snap

            sm = _RevSm()
            nav._semantic = sm  # type: ignore[assignment]
            nav._save_semantic()
            self.assertEqual(nav._semantic_saved_rev, 5)
            # 后续 revision=8 > 5 会继续落盘，不会漏存。
            sm.mode = "normal"
            nav._save_semantic()
            self.assertEqual(nav._semantic_saved_rev, 8)
            self.assertEqual(saved_calls, [5, 8])

            # 并发乱序完成：旧快照 5 晚于新快照 9 返回，不得回退 _semantic_saved_rev。
            nav._semantic_saved_rev = -1
            sm.revision = 5
            sm.mode = "slow"
            t1 = threading.Thread(target=lambda: nav._save_semantic(force=True))
            t1.start()
            self.assertTrue(enter_slow.wait(timeout=2.0))
            sm.revision = 9
            sm.mode = "normal"
            nav._save_semantic(force=True)
            self.assertEqual(nav._semantic_saved_rev, 9)
            release_slow.set()
            t1.join(timeout=2.0)
            self.assertEqual(nav._semantic_saved_rev, 9)

            # 旧 stub 返回 None 时回退到 sm.revision；返回 0 不被当作 falsy。
            nav._semantic_saved_rev = -1
            sm.revision = 0
            sm.mode = "normal"
            nav._save_semantic(force=True)
            self.assertEqual(nav._semantic_saved_rev, 0)
            sm.revision = 4
            sm.mode = "legacy"
            nav._save_semantic(force=True)
            self.assertEqual(nav._semantic_saved_rev, 4)

    def test_end_semantic_closes_before_saving_and_clears_ref(self) -> None:
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as td:
            nav = Batch0OnlineFixesTest._make_nav()
            nav.recorder = SimpleNamespace(dir=td, status=lambda: {})  # type: ignore[assignment]
            nav.loops = SimpleNamespace(poses=lambda: {0: np.eye(4)})  # type: ignore[assignment]
            events: list[str] = []

            class _OrderWorker:
                def shutdown(self, wait=False):
                    events.append(f"shutdown:{wait}")

                def status(self):
                    return {"calls_ok": 1}

            class _OrderSm:
                cfg = SimpleNamespace(auto_save=True)
                revision = 3

                def __init__(self) -> None:
                    self.closed = False
                    self._session_id = "g1"

                def close_session(self) -> None:
                    self.closed = True
                    self._session_id = "g1__closed"
                    events.append("close_session")

                def update_poses(self, poses):
                    events.append(f"update_poses:closed={self.closed}")
                    return {"rebuilt": False}

                def save(self, path) -> int:
                    events.append(f"save:closed={self.closed}")
                    return 3

                def status(self) -> dict:
                    return {"entities": 2, "revision": 3, "session_id": self._session_id}

            sm = _OrderSm()
            nav._semantic = sm  # type: ignore[assignment]
            nav._semantic_vlm = _OrderWorker()  # type: ignore[assignment]
            nav._semantic_last_hazards = (("e1",),)
            nav.session.hazard_stamper = lambda ng: 0
            nav._end_semantic()

            self.assertEqual(events, ["shutdown:False", "close_session", "update_poses:closed=True", "save:closed=True"])
            self.assertIsNone(nav._semantic)
            self.assertIsNone(nav._semantic_vlm)
            self.assertIsNone(nav._semantic_last_hazards)
            self.assertIsNone(nav.session.hazard_stamper)
            st = nav.status()["semantic"]
            self.assertFalse(st["active"])
            self.assertEqual(st["reason"], "stopped")
            self.assertEqual(st["entities"], 2)
            self.assertEqual(Path(st["saved_path"]).name, "semantic_obbs.json")

            # _begin_semantic(False) 清理上次停机快照，不泄漏到下一会话。
            nav._begin_semantic(override=False)
            st2 = nav.status()["semantic"]
            self.assertEqual(st2["entities"], 0)
            self.assertEqual(st2["reason"], "disabled")

    def test_stale_vlm_callback_and_should_abort_ignored(self) -> None:
        from types import SimpleNamespace

        nav = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(loop_closure=False, map_min_interval_s=10.0),
        )
        submitted: list[dict] = []

        class _SpyWorker:
            def submit(self, tk, rgb, pts, intr, sm, *, on_committed=None, should_abort=None):
                submitted.append({"on_committed": on_committed, "should_abort": should_abort})
                return True

        class _Sm:
            cfg = SimpleNamespace(enable_carve=False, min_luma=0.0, auto_save=False)

            def __init__(self, sid: str) -> None:
                self._session_id = sid
                self.fp = (("e1", (1.0, 0.0)),)

            def try_reserve_keyframe(self, k, *a, **kw):
                return SimpleNamespace(kf_id=k, session_id=self._session_id)

            def release_ticket(self, tk) -> None:
                pass

            def hazard_fingerprint(self):
                return self.fp

            def viewing_pose_world(self, eid):
                raise AssertionError("stale callback must not query viewing_pose_world")

        sm1 = _Sm("g0")
        nav._semantic = sm1  # type: ignore[assignment]
        nav._semantic_vlm = _SpyWorker()  # type: ignore[assignment]
        nav._active_landmark = {"entity_id": "e1", "state": "approaching", "view_xy_world": [0.0, 0.0]}
        nav.session.mode = "goto"
        nav.recorder = self._make_rec(nav)  # type: ignore[assignment]
        stop_ev = threading.Event()
        map_ev = nav._map_event
        rgb = np.full((8, 8, 3), 120, np.uint8)
        g = np.full((8, 8), 120, np.uint8)
        with mock.patch.object(nav.mapper, "add_keyframe"), \
             mock.patch.object(nav_online, "is_dark_frame", return_value=False):
            nav._commit_keyframe(0, np.zeros((1, 3), np.float32), np.eye(4), None, 1.0, "new",
                                 None, rgb, (rgb, rgb), (g, g), intr=(100.0, 4.0, 4.0, 8, 8), yaw_rate_dps=0.0)
            nav.recorder.flush = stop_ev.set  # type: ignore[method-assign]
            nav._mapping_loop(gen=0, stop_ev=stop_ev, map_ev=map_ev)

        self.assertEqual(len(submitted), 1)
        cb = submitted[0]["on_committed"]
        abort = submitted[0]["should_abort"]
        self.assertIsNotNone(abort)
        self.assertTrue(abort())  # stop_ev 已置位
        stop_ev.clear()
        self.assertFalse(abort())

        with mock.patch.object(nav, "_request_map_update") as req:
            # 1) self._semantic 换成新对象 -> 忽略。
            sm2 = _Sm("g1")
            nav._semantic = sm2  # type: ignore[assignment]
            self.assertTrue(abort())
            cb({"accepted": True, "added": 1})
            self.assertIsNone(nav._semantic_last_hazards)
            self.assertEqual(req.call_count, 0)

            # 2) gen 变更 -> 忽略。
            nav._semantic = sm1  # type: ignore[assignment]
            nav._gen = 1
            self.assertTrue(abort())
            cb({"accepted": True, "added": 1})
            self.assertEqual(req.call_count, 0)

            # 3) _session_id 关闭 -> 忽略。
            nav._gen = 0
            sm1._session_id = "g0__closed"
            self.assertTrue(abort())
            cb({"accepted": True, "added": 1})
            self.assertEqual(req.call_count, 0)

            # 4) 仅 stop_ev 置位 -> 忽略。
            sm1._session_id = "g0"
            stop_ev.set()
            self.assertTrue(abort())
            cb({"accepted": True, "added": 1})
            self.assertEqual(req.call_count, 0)

        # 旧 worker.submit 不接收 should_abort 时仍可正常提交。
        legacy_called = []

        class _LegacyWorker:
            def submit(self, tk, rgb, pts, intr, sm, *, on_committed=None):
                legacy_called.append(on_committed)
                return True

        ok = nav._submit_semantic_vlm(
            _LegacyWorker(), object(), rgb, np.zeros((1, 3), np.float32),
            nav_online.PinholeIntrinsics(8, 8, 100.0, 100.0, 4.0, 4.0), sm1,
            on_committed=lambda r: None, should_abort=lambda: False,
        )
        self.assertTrue(ok)
        self.assertEqual(len(legacy_called), 1)

    def test_missing_read_stereo_rgb_marks_semantic_inactive(self) -> None:
        # 1) 传类且类上无 read_stereo_rgb：_begin_semantic 直接拒绝，不构造 VLM worker。
        nav_cls = Batch0OnlineFixesTest._make_nav(
            sensors_factory=FakeSensors,
            semantic_vlm_fn=lambda *a, **kw: ("", [], {}),
        )
        with mock.patch.object(nav_online, "SemanticVlmWorker") as w_cls:
            nav_cls._begin_semantic(override=True)
        w_cls.assert_not_called()
        st_cls = nav_cls.status()["semantic"]
        self.assertFalse(st_cls["active"])
        self.assertEqual(st_cls["reason"], "no_rgb_source")
        self.assertIsNone(nav_cls._semantic)
        self.assertIsNone(nav_cls._semantic_vlm)

        # 2) 传 lambda 返回无 read_stereo_rgb 的实例（含非 callable 属性）：_perception_loop 立即停用并关闭 worker/sm。
        for add_none_attr in (False, True):
            sens = FakeSensors()
            if add_none_attr:
                sens.read_stereo_rgb = None  # type: ignore[attr-defined]
            nav_inst = Batch0OnlineFixesTest._make_nav(
                sensors_factory=lambda s=sens: s,
                semantic_vlm_fn=lambda *a, **kw: ("", [], {}),
            )
            shutdown_calls: list[bool] = []
            closed_sm: list[bool] = []

            class _StubSm:
                revision = 0
                _session_id = "g0"

                def __init__(self, *a, **kw) -> None:
                    pass

                def close_session(self) -> None:
                    closed_sm.append(True)
                    self._session_id = "g0__closed"

            class _StubWorker:
                def __init__(self, *a, **kw) -> None:
                    pass

                def shutdown(self, wait=False) -> None:
                    shutdown_calls.append(bool(wait))

            with mock.patch.object(nav_online, "IncrementalSemanticMap", _StubSm), \
                 mock.patch.object(nav_online, "SemanticVlmWorker", _StubWorker):
                nav_inst._begin_semantic(override=True)
            self.assertIsNotNone(nav_inst._semantic)
            nav_inst._stop = threading.Event()
            stop_ev = nav_inst._stop

            with mock.patch.object(nav_online, "Pacer", Batch0OnlineFixesTest._fake_pacer([])):
                nav_inst._perception_loop(gen=0, stop_ev=stop_ev, stereo_q=nav_inst._stereo_q, map_ev=nav_inst._map_event)
            st_inst = nav_inst.status()["semantic"]
            self.assertFalse(st_inst["active"])
            self.assertEqual(st_inst["reason"], "no_rgb_source")
            self.assertIsNone(nav_inst._semantic)
            self.assertIsNone(nav_inst._semantic_vlm)
            self.assertEqual(shutdown_calls, [False])
            self.assertEqual(closed_sm, [True])


class Batch5AOnlineFixesTest(unittest.TestCase):
    """Batch 5A：events.jsonl 轻量 map_slow 日志（阈值、节流累计 batch_kf、loop_updated 与异常隔离）。"""

    def test_map_slow_event_threshold_batch_kf_and_loop_updated(self) -> None:
        from types import SimpleNamespace

        pts = ground_and_wall(None)
        g = np.zeros((4, 4), np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = Path(tmp) / "sess_slow"
            clk = [10.0]
            perf = [100.0]
            fake_time = SimpleNamespace(
                perf_counter=lambda: perf[0],
                monotonic=time.monotonic,
                sleep=time.sleep,
                thread_time=time.thread_time,
            )

            class _StubLoops:
                def __init__(self) -> None:
                    self._poses: dict[int, np.ndarray] = {}
                    self._off = np.zeros(2, dtype=float)

                def add_keyframe(self, k: int, T: np.ndarray, dist: float, feat):
                    self._poses[int(k)] = np.asarray(T, float).copy()
                    if int(k) == 3:
                        self._off = np.array([0.25, -0.10], dtype=float)
                        return [{"from": 3, "to": 0}]
                    return []

                def pose(self, k: int) -> np.ndarray:
                    return self._poses[int(k)]

                def poses(self) -> dict[int, np.ndarray]:
                    return dict(self._poses)

                def offset(self) -> np.ndarray:
                    return self._off

                def status(self) -> dict:
                    return {"count": 1 if np.any(self._off) else 0}

            nav = Batch0OnlineFixesTest._make_nav(
                cfg=OnlineNavConfig(map_min_interval_s=1.0, map_max_kf_per_batch=8,
                                    loop_closure=False, stereo_backend="sgbm"),
                clock=lambda: clk[0],
            )
            nav.loops = _StubLoops()  # type: ignore[assignment]
            rec = SessionRecorder(rec_dir, 10e6, {"test": True}, images=False)
            nav.recorder = rec

            # 编排 4 次循环：
            #   iter 0 (t=10.0): k=0 -> 快速 compute (120 ms) -> 不写 map_slow
            #   iter 1 (t=10.2): k=1 -> 节流跳过 compute，batch_kf 累计为 1
            #   iter 2 (t=10.4): k=2,3 (k=3 触发回环，绕过节流) -> 慢 compute (620 ms) -> 写 1 条 map_slow
            #                    (batch_kf=3, loop_updated=True)
            #   iter 3 (t=12.0): k=4 -> 慢 apply (520 ms)，无回环 -> 写第 2 条 map_slow
            #                    (batch_kf=1, loop_updated=False)，验证重置与非 compute 尖峰也能捕获
            stage = [0]

            class _StepEvent(threading.Event):
                def wait(self, timeout: float | None = None) -> bool:
                    s = stage[0]
                    stage[0] += 1
                    if s == 0:
                        clk[0] = 10.0
                        nav._commit_keyframe(0, pts, Batch0OnlineFixesTest._pose(0.0, 0.0),
                                             None, 0.0, "new", None, None, None, (g, g), map_ev=self)
                    elif s == 1:
                        clk[0] = 10.2
                        nav._commit_keyframe(1, pts, Batch0OnlineFixesTest._pose(1.0, 0.0),
                                             None, 1.0, "new", None, None, None, (g, g), map_ev=self)
                    elif s == 2:
                        clk[0] = 10.4
                        nav._commit_keyframe(2, pts, Batch0OnlineFixesTest._pose(2.0, 0.0),
                                             None, 2.0, "new", None, None, None, (g, g), map_ev=self)
                        nav._commit_keyframe(3, pts, Batch0OnlineFixesTest._pose(3.0, 0.0),
                                             None, 3.0, "new", None, None, None, (g, g), map_ev=self)
                    elif s == 3:
                        clk[0] = 12.0
                        nav._commit_keyframe(4, pts, Batch0OnlineFixesTest._pose(4.0, 0.0),
                                             None, 4.0, "new", None, None, None, (g, g), map_ev=self)
                    else:
                        nav._stop.set()
                    return True

            orig_compute = nav.session.compute
            orig_apply = nav.session.apply
            comp_calls = [0]

            def _fake_compute(est, snap):
                comp_calls[0] += 1
                res = orig_compute(est, snap)
                if comp_calls[0] == 1:
                    perf[0] += 0.120
                    nav.session.last_timing = {"rasterize": 80.0, "build": 35.0}
                elif comp_calls[0] == 2:
                    perf[0] += 0.620
                    nav.session.last_timing = {
                        "rasterize": 410.14, "build": 180.56, "plan": 19.26,
                        "rasterize_cpu": 150.0,
                        "bad_nan": float("nan"), "flag": True,
                    }
                else:
                    perf[0] += 0.015
                    nav.session.last_timing = {"rasterize": 10.0, "build": 5.0}
                return res

            def _fake_apply(res):
                if comp_calls[0] == 3:
                    perf[0] += 0.520
                return orig_apply(res)

            step_ev = _StepEvent()
            with mock.patch.object(nav_online, "time", fake_time), \
                 mock.patch.object(nav.session, "compute", side_effect=_fake_compute), \
                 mock.patch.object(nav.session, "apply", side_effect=_fake_apply):
                nav._mapping_loop(gen=nav._gen, stop_ev=nav._stop, map_ev=step_ev)
            self.assertEqual(nav._errors, [])
            self.assertEqual(nav._map_updates, 3)
            rec.close(None)

            evs = [json.loads(line) for line in (rec_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
                   if line.strip()]
            # 现有读者按 e["kind"] 索引不得抛出 KeyError
            self.assertEqual(len([e for e in evs if e["kind"] == "kf"]), 5)
            slow = [e for e in evs if e["kind"] == "map_slow"]
            self.assertEqual(len(slow), 2)

            first = slow[0]
            self.assertEqual(first["t"], 10.4)
            self.assertAlmostEqual(first["ms"], 620.0, places=1)
            self.assertEqual(first["batch_kf"], 3)
            self.assertIs(first["loop_updated"], True)
            self.assertEqual(first["seg"]["rasterize"], 410.1)
            self.assertEqual(first["seg"]["build"], 180.6)
            self.assertEqual(first["seg"]["plan"], 19.3)
            self.assertAlmostEqual(first["seg"]["comp_ms"], 620.0, places=1)
            # rasterize_cpu=150ms 与本线程 CPU 重复计量；unaccounted 必须只扣墙钟分段，
            # 不能因 *_cpu 计入 _measured 被钳成 0（真实剩余 = 620 - 609.96 = 10.04ms）。
            self.assertAlmostEqual(first["seg"]["unaccounted"], 10.04, places=1)
            self.assertAlmostEqual(first["seg"]["rasterize_cpu"], 150.0, places=1)
            self.assertTrue(math.isfinite(first["seg"]["compute_cpu_ms"]))
            self.assertIn("batch_ms", first["seg"])
            self.assertIn("flush_ms", first["seg"])
            self.assertNotIn("bad_nan", first["seg"])
            self.assertNotIn("flag", first["seg"])
            for k in ("wait_snap", "est", "apply", "unaccounted",
                      "batch_ms", "batch_cpu_ms", "flush_ms", "loop_sync_ms",
                      "loop_sync_cpu_ms", "compute_cpu_ms"):
                self.assertIn(k, first["seg"])
                self.assertTrue(math.isfinite(first["seg"][k]))
            json.dumps(first, allow_nan=False)

            second = slow[1]
            self.assertEqual(second["t"], 12.0)
            self.assertAlmostEqual(second["ms"], 535.0, places=1)
            self.assertEqual(second["batch_kf"], 1)
            self.assertIs(second["loop_updated"], False)
            self.assertAlmostEqual(second["seg"]["comp_ms"], 15.0, places=1)
            self.assertAlmostEqual(second["seg"]["apply"], 520.0, places=1)

        # rec.line 抛异常时不得拖垮建图线程或阻断 _map_updates 递增
        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = Path(tmp) / "sess_err"
            perf2 = [10.0]
            fake_time2 = SimpleNamespace(
                perf_counter=lambda: perf2[0],
                monotonic=time.monotonic,
                sleep=time.sleep,
                thread_time=time.thread_time,
            )
            nav2 = Batch0OnlineFixesTest._make_nav(
                cfg=OnlineNavConfig(map_min_interval_s=0.0, map_max_kf_per_batch=4,
                                    loop_closure=False, stereo_backend="sgbm"),
                clock=lambda: 1.0,
            )
            rec2 = SessionRecorder(rec_dir, 10e6, {"test": True}, images=False)
            nav2.recorder = rec2
            orig_line = rec2.line

            def _boom_on_slow(name: str, obj: dict) -> None:
                if name == "events" and obj.get("kind") == "map_slow":
                    raise RuntimeError("boom")
                orig_line(name, obj)

            fired = [False]

            class _OnceEvent(threading.Event):
                def wait(self, timeout: float | None = None) -> bool:
                    if not fired[0]:
                        fired[0] = True
                        nav2._commit_keyframe(0, pts, Batch0OnlineFixesTest._pose(0.0, 0.0),
                                              None, 0.0, "new", None, None, None, (g, g), map_ev=self)
                    else:
                        nav2._stop.set()
                    return True

            orig_comp2 = nav2.session.compute

            def _slow_comp2(est, snap):
                res = orig_comp2(est, snap)
                perf2[0] += 0.600
                return res

            with mock.patch.object(nav_online, "time", fake_time2), \
                 mock.patch.object(rec2, "line", side_effect=_boom_on_slow), \
                 mock.patch.object(nav2.session, "compute", side_effect=_slow_comp2):
                nav2._mapping_loop(gen=nav2._gen, stop_ev=nav2._stop, map_ev=_OnceEvent())
            rec2.close(None)
            self.assertEqual(nav2._errors, [])
            self.assertEqual(nav2._map_updates, 1)


class Batch5BOnlineFixesTest(unittest.TestCase):
    """Batch 5B 在线运行时修复回归：OR-14 / OR-20 / OR-13 / OR-11 / yaw_jump_seq / ST-8。"""

    def test_or14_mem_poses_flushes_when_recording_unless_same_dir(self) -> None:
        import os
        from types import SimpleNamespace

        pts = np.zeros((1, 3), np.float32)
        g = np.zeros((16, 16), np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                ("distinct_dirs", root / "rec_a", root / "mem_b", 1),
                ("same_dir_exact", root / "shared", root / "shared", 0),
                ("same_dir_normalized", root / "sub" / ".." / "SHARED", str(root / "shared") + os.sep, 0),
                ("both_empty_str", "", "", 1),
                ("both_none", None, None, 1),
                ("no_recorder", "NO_REC", root / "mem_only", 1),
            ]
            for label, rec_dir, mem_dir, expected_calls in cases:
                now = [10.0]
                nav = Batch0OnlineFixesTest._make_nav(
                    cfg=OnlineNavConfig(loop_closure=False, map_min_interval_s=99.0, stereo_backend="sgbm"),
                    clock=lambda _n=now: _n[0],
                )
                pose_calls: list[dict] = []

                class _Mem:
                    cfg = SimpleNamespace(thumb_width=16, pose_flush_s=1.0)
                    dir = mem_dir

                    def keyframe(self, k, feat, thumb, refresh):
                        pass

                    def poses(self, table, _calls=pose_calls):
                        _calls.append(table)

                nav._mem = _Mem()  # type: ignore[assignment]
                if rec_dir != "NO_REC":
                    class _Rec:
                        images = False
                        img_max_w = 0
                        dir = rec_dir

                        def keyframe(self, *a, **kw):
                            pass

                        def line(self, *a, **kw):
                            pass

                        def flush(self):
                            pass

                    nav.recorder = _Rec()  # type: ignore[assignment]

                nav._mem_flushed_at = 0.0
                nav._commit_keyframe(0, pts, np.eye(4), None, 10.0, "new", nav._mem, None, None, (g, g))

                fired = [False]

                class _OnceEvent(threading.Event):
                    def wait(self, timeout: float | None = None, _f=fired, _nav=nav) -> bool:
                        if not _f[0]:
                            _f[0] = True
                        else:
                            _nav._stop.set()
                        return True

                nav._mapping_loop(gen=nav._gen, stop_ev=nav._stop, map_ev=_OnceEvent())
                self.assertEqual(len(pose_calls), expected_calls, msg=label)
                self.assertAlmostEqual(nav._mem_flushed_at, 10.0, msg=label)

    def test_or20_perception_crash_stops_session_without_poisoning_new_gen(self) -> None:
        from neko_anyadance_body.backend.nav_memory import NavMemoryStore

        with tempfile.TemporaryDirectory() as tmp:
            rec_root = Path(tmp) / "rec"
            mem_store = NavMemoryStore(Path(tmp) / "mem")
            mode = {"kind": "open_fail"}
            close_calls: list[str] = []

            class _FlakySensors(FakeSensors):
                def open(self) -> dict:
                    if mode["kind"] == "open_fail":
                        raise RuntimeError("SteamVR offline")
                    return super().open()

                def hmd_rotation(self) -> np.ndarray | None:
                    if mode["kind"] == "runtime_fail":
                        raise RuntimeError("tracking exploded")
                    if mode["kind"] == "os_fail":
                        raise OSError("access violation")
                    return super().hmd_rotation()

                def close(self) -> None:
                    close_calls.append(mode["kind"])
                    super().close()

            nav = Batch0OnlineFixesTest._make_nav(
                cfg=OnlineNavConfig(stereo_backend="sgbm", stereo_prewarm=False,
                                    stereo_period_s=0.05, map_min_interval_s=30.0,
                                    decoupled=True, loop_closure=False),
                sensors_factory=_FlakySensors,
                record_root=rec_root,
                memory=mem_store,
                world_identity=lambda: {"world_key": "wrld_or20"},
            )
            try:
                # 1) sensors.open() 失败：停止当前会话所有线程，running -> False，可直接再次 start() 而不需 stop()。
                with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
                     mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
                    nav.start(record=True)
                    stop_1 = nav._stop
                    map_1 = nav._map_event
                    self.assertTrue(stop_1.wait(timeout=2.0))
                    self.assertTrue(map_1.is_set())
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline and nav.running:
                        time.sleep(0.02)
                    self.assertFalse(nav.running)
                    st1 = nav.status()
                    self.assertFalse(st1["running"])
                    self.assertTrue(any("sensors_open" in e for e in st1["errors"]), st1["errors"])

                    # 2) 不调 stop() 直接重开 -> runtime_fail：旧记忆已收尾，不报 session_already_active。
                    mode["kind"] = "runtime_fail"
                    close_calls.clear()
                    st2_start = nav.start(record=True)
                    self.assertNotIn("ok", st2_start)
                    self.assertEqual(st2_start["memory"].get("world_key"), "wrld_or20")
                    stop_2 = nav._stop
                    self.assertIsNot(stop_2, stop_1)
                    self.assertTrue(stop_2.wait(timeout=2.0))
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline and nav.running:
                        time.sleep(0.02)
                    self.assertFalse(nav.running)
                    self.assertEqual(close_calls, ["runtime_fail"])
                    self.assertTrue(any("perception" in e and "tracking exploded" in e
                                        for e in nav.status()["errors"]))

                    # 3) OSError 路径同样关闭传感器并置 stop_ev。
                    mode["kind"] = "os_fail"
                    close_calls.clear()
                    nav.start(record=False)
                    self.assertTrue(nav._stop.wait(timeout=2.0))
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline and nav.running:
                        time.sleep(0.02)
                    self.assertFalse(nav.running)
                    self.assertEqual(close_calls, ["os_fail"])
                    self.assertTrue(any("access violation" in e for e in nav.status()["errors"]))
                    nav.stop()

                    # 4) 若感知崩后仍有卡住的同代线程：start() 必须返回 ok=False (previous_session_threads_alive)。
                    entered = threading.Event()
                    release = threading.Event()

                    def _stuck_map(gen=None, stop_ev=None, map_ev=None):
                        entered.set()
                        release.wait(timeout=5.0)

                    mode["kind"] = "open_fail"
                    try:
                        with mock.patch.object(nav, "_mapping_loop", side_effect=_stuck_map):
                            nav.start()
                        self.assertTrue(entered.wait(timeout=2.0))
                        self.assertTrue(nav._stop.wait(timeout=2.0))
                        rej = nav.start()
                        self.assertIs(rej["ok"], False)
                        self.assertEqual(rej["reason"], "previous_session_threads_alive")
                        self.assertEqual({"ok": True, **rej}["ok"], False)
                    finally:
                        release.set()
                        nav.stop(timeout_s=2.0)
            finally:
                nav.stop(timeout_s=2.0)

        # 5) 过期代号（gen != self._gen）感知线程崩溃绝不触碰新会话 stop_ev / map_ev / _finalize_pending / _errors。
        class _OpenCrash(FakeSensors):
            def open(self) -> dict:
                raise RuntimeError("stale boom")

        nav_s = Batch0OnlineFixesTest._make_nav(sensors_factory=_OpenCrash)
        old_gen = nav_s._gen
        old_stop = threading.Event()
        old_map = threading.Event()
        new_stop = threading.Event()
        new_map = threading.Event()
        nav_s._gen = old_gen + 1
        nav_s._stop = new_stop
        nav_s._map_event = new_map
        nav_s._finalize_pending = False
        nav_s._errors.clear()
        nav_s._perception_loop(gen=old_gen, stop_ev=old_stop, stereo_q=nav_s._stereo_q, map_ev=old_map)
        self.assertFalse(new_stop.is_set())
        self.assertFalse(new_map.is_set())
        self.assertFalse(old_stop.is_set())
        self.assertFalse(old_map.is_set())
        self.assertFalse(nav_s._finalize_pending)
        self.assertEqual(nav_s._errors, [])

    def test_or13_dead_reckoner_decays_feedforward_while_keeping_v(self) -> None:
        dr = DeadReckoner(S, osc_lag_s=0.18, zoh_max_s=2.5, zoh_fade_s=1.0)
        r0 = hmd_to_base_rotation(hmd_yaw(0.0))
        dr.update(0.0, r0, [osc(0.0, 0.0, 4.0)])

        # u = 2.0 <= zoh_max_s -> w = 1.0，满额前馈。
        T2 = dr.update(2.0, r0, [])
        np.testing.assert_allclose(T2[:2, 3] - dr.xy, [4.0 * 0.18 / S, 0.0], atol=1e-9)

        # u = 3.0 -> 淡出中点 w = 0.5，前馈减半。
        T3 = dr.update(3.0, r0, [])
        np.testing.assert_allclose(T3[:2, 3] - dr.xy, [0.5 * 4.0 * 0.18 / S, 0.0], atol=1e-9)

        # u = 4.0 > 3.5 -> w = 0.0，原地旋转 0/90/180/270° 零假圆弧，且保留 self._v。
        T4 = dr.update(4.0, r0, [])
        frozen_xy = dr.xy.copy()
        np.testing.assert_allclose(T4[:2, 3], frozen_xy, atol=1e-12)
        for deg in (90.0, 180.0, 270.0, 0.0):
            Tr = dr.update(4.0 + deg / 360.0 + 0.1, hmd_to_base_rotation(hmd_yaw(deg)), [])
            np.testing.assert_allclose(Tr[:2, 3], frozen_xy, atol=1e-12)
        self.assertEqual(dr._v, (0.0, 4.0))

        # 与 _pose_trust 联动：保留 self._v 使其仍能判定 pose_frozen=True。
        nav = Batch0OnlineFixesTest._make_nav(cfg=OnlineNavConfig(osc_zoh_max_s=2.5, osc_zoh_fade_s=1.0))
        nav.dr = dr
        gap, frozen = nav._pose_trust(5.0)
        self.assertAlmostEqual(gap, 5.0)
        self.assertTrue(frozen)

        # zoh_fade_s=0 关闭封顶时与 _hold_dt 一致，前馈权重保持 1.0。
        dr_nocap = DeadReckoner(S, osc_lag_s=0.18, zoh_max_s=2.5, zoh_fade_s=0.0)
        dr_nocap.update(0.0, r0, [osc(0.0, 0.0, 2.0)])
        Tn = dr_nocap.update(10.0, r0, [])
        np.testing.assert_allclose(Tn[:2, 3] - dr_nocap.xy, [2.0 * 0.18 / S, 0.0], atol=1e-9)

    def test_or11_pose_trust_captured_at_capture_time_before_osc_recovery(self) -> None:
        from types import SimpleNamespace

        pts = ground_and_wall(None)
        z = np.zeros((16, 16), np.uint8)

        # 1) 解耦路径：采集拍冻结 -> OSC 恢复后双目/建图线程才消费 -> events 与 _kf_frozen 仍保留 frozen=True。
        nav = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(decoupled=True, loop_closure=False, stereo_backend="sgbm",
                                stereo_period_s=0.01, stereo_min_period_s=0.0,
                                map_min_interval_s=99.0, osc_zoh_max_s=0.5),
            clock=lambda: 4.9,
        )
        nav.dr._v = (0.0, 1.0)
        nav.dr._v_at = 0.0
        nav.dr._last_ts = 0.0
        nav.dr._t = 0.0
        with mock.patch.object(nav_online, "Pacer", Batch0OnlineFixesTest._fake_pacer([5.0])):
            nav._perception_loop()
        self.assertEqual(nav._stereo_q.qsize(), 1)
        job = nav._stereo_q.get_nowait()
        self.assertGreaterEqual(len(job), 17)
        self.assertAlmostEqual(job[16][0], 5.0)
        self.assertTrue(job[16][1])

        # 在双目消费前恢复 OSC 新包（速度 0，时间戳 5.1 > 5.0）。
        nav.dr.update(5.1, np.eye(3), [osc(5.1, 0.0, 0.0)])
        self.assertFalse(nav._pose_trust(5.0)[1])
        nav._stereo_q.put(job)
        orig_commit = nav._commit_keyframe

        def _commit_stop(*a, **kw):
            orig_commit(*a, **kw)
            nav._stop.set()

        with mock.patch.object(nav, "_make_matcher", return_value=_FakeMatcher()), \
             mock.patch.object(nav_online, "stereo_points", return_value=pts), \
             mock.patch.object(nav, "_commit_keyframe", side_effect=_commit_stop):
            nav._stereo_worker_loop()

        events: list[dict] = []

        class _Rec:
            images = False
            img_max_w = 0
            def keyframe(self, *a, **kw): pass
            def line(self, name, obj):
                if name == "events" and obj.get("kind") == "kf":
                    events.append(obj)
            def flush(self): pass

        nav.recorder = _Rec()  # type: ignore[assignment]
        nav._stop = threading.Event()
        fired = [False]

        class _OnceEvent(threading.Event):
            def wait(self, timeout: float | None = None) -> bool:
                if not fired[0]:
                    fired[0] = True
                else:
                    nav._stop.set()
                return True

        nav._mapping_loop(gen=nav._gen, stop_ev=nav._stop, map_ev=_OnceEvent())
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["pose_frozen"])
        self.assertAlmostEqual(events[0]["pose_gap_s"], 5.0)
        self.assertEqual(nav._kf_frozen, 1)

        # 2) 内联路径：matcher.compute 期间 OSC 恢复，仍保留采集拍 pose_trust。
        nav_i = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(decoupled=False, loop_closure=False, stereo_backend="sgbm",
                                stereo_period_s=0.01, osc_zoh_max_s=0.5),
            clock=lambda: 4.9,
        )
        nav_i.dr._v = (0.0, 2.0)
        nav_i.dr._v_at = 0.0
        nav_i.dr._last_ts = 0.0
        nav_i.dr._t = 0.0

        class _RecoverMatcher(_FakeMatcher):
            def compute(self, left, right):
                nav_i.dr.update(5.1, np.eye(3), [osc(5.1, 0.0, 0.0)])
                return super().compute(left, right)

        with mock.patch.object(nav_online, "Pacer", Batch0OnlineFixesTest._fake_pacer([5.0])), \
             mock.patch.object(nav_i, "_make_matcher", return_value=_RecoverMatcher()), \
             mock.patch.object(nav_online, "stereo_points", return_value=pts):
            nav_i._perception_loop()
        kf_items = [it for kd, it in nav_i._pending if kd == "kf"]
        self.assertEqual(len(kf_items), 1)
        self.assertAlmostEqual(kf_items[0][12][0], 5.0)
        self.assertTrue(kf_items[0][12][1])

        # 3) _finalize_stopped_session 积压路径 + 旧 12-tuple 回退。
        nav_f = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(loop_closure=False, osc_zoh_max_s=0.5),
            clock=lambda: 5.5,
        )
        nav_f.dr.update(5.1, np.eye(3), [osc(5.1, 0.0, 0.0)])
        fin_events: list[dict] = []
        nav_f.recorder = SimpleNamespace(
            images=False, img_max_w=0, keyframes=0, dropped=0, bytes=0, stopped="closed",
            keyframe=lambda *a, **kw: None,
            line=lambda name, obj: fin_events.append(obj) if name == "events" and obj.get("kind") == "kf" else None,
            flush=lambda: None, close=lambda *a: None, write_meta_tail=lambda *a: None,
        )  # type: ignore[assignment]
        nav_f._commit_keyframe(0, pts, np.eye(4), None, 5.0, "new", None, None, None, (z, z),
                               pose_trust=(5.0, True), yaw_jump_seq=2)
        # 旧 12-tuple（无 pose_trust 与 jump_seq）安全回退到 live _pose_trust(5.0) -> (0.0, False)。
        nav_f._pending.append(("kf", (1, pts, np.eye(4), 0.0, None, 5.0, False, None, None, None, False, "hmd")))
        nav_f._finalize_stopped_session()
        self.assertEqual(len(fin_events), 2)
        self.assertTrue(fin_events[0]["pose_frozen"])
        self.assertAlmostEqual(fin_events[0]["pose_gap_s"], 5.0)
        self.assertFalse(fin_events[1]["pose_frozen"])
        self.assertAlmostEqual(fin_events[1]["pose_gap_s"], 0.0)

        # 4) 旧 11-tuple / 15-tuple 向后兼容。
        nav_leg = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(decoupled=True, loop_closure=False, stereo_backend="sgbm",
                                stereo_min_period_s=0.0, osc_zoh_max_s=0.5),
        )
        nav_leg.dr._v = (0.0, 1.0)
        nav_leg.dr._v_at = 0.0
        old_job = (1, 5.0, z, z, None, None, np.eye(3), 100.0, 8.0, 8.0, 0.126, "new", np.eye(4), 0.0, 0.0)
        nav_leg._stereo_q.put(old_job)
        oc = nav_leg._commit_keyframe
        with mock.patch.object(nav_leg, "_make_matcher", return_value=_FakeMatcher()), \
             mock.patch.object(nav_online, "stereo_points", return_value=pts), \
             mock.patch.object(nav_leg, "_commit_keyframe", side_effect=lambda *a, **kw: (oc(*a, **kw), nav_leg._stop.set())):
            nav_leg._stereo_worker_loop()
        self.assertTrue(nav_leg._pending[0][1][12][1])
        self.assertEqual(nav_leg._pending[0][1][13], 0)

    def test_yaw_jump_seq_calls_break_segment_causally_and_disables_refresh(self) -> None:
        from neko_anyadance_body.backend.nav_loop import LoopCloser, LoopConfig
        from neko_anyadance_body.backend.stereo_backend import StereoBusy

        pts = np.zeros((1, 3), np.float32)
        z = np.zeros((16, 16), np.uint8)

        # 1) _perception_loop 检测到 yaw_jump 时递增 _yaw_jump_seq，并随 job[17] 捕获。
        yaws = [0.0, 0.0, 90.0]

        class _YawSensors(FakeSensors):
            def __init__(self) -> None:
                super().__init__()
                self.i = 0
            def hmd_rotation(self) -> np.ndarray | None:
                d = yaws[min(self.i, len(yaws) - 1)]
                self.i += 1
                return hmd_yaw(d)

        nav_p = Batch0OnlineFixesTest._make_nav(
            sensors_factory=_YawSensors,
            cfg=OnlineNavConfig(decoupled=True, loop_closure=False, stereo_backend="sgbm",
                                stereo_period_s=0.04, pose_hz=20.0,
                                yaw_jump_dps=400.0, yaw_jump_min_deg=10.0),
            clock=lambda: 0.99,
        )
        captured_jobs: list[tuple] = []
        with mock.patch.object(nav_online, "Pacer", Batch0OnlineFixesTest._fake_pacer([1.0, 1.05, 1.10])), \
             mock.patch.object(nav_p, "_offer_stereo", side_effect=lambda job, is_kf, stereo_q=None: (captured_jobs.append(job), True)[1]):
            nav_p._perception_loop()
        self.assertEqual(nav_p._yaw_jump_seq, 1)
        self.assertEqual([j[17] for j in captured_jobs], [0, 0, 1])

        # 2) StereoBusy 丢弃跳变后的首帧，后续帧仍携带 jump_seq=1 并触发 break_segment；
        #    跳变前已在途的帧（seq=0）不提前断段；跨 jump 的 refresh 被强制置 False。
        nav = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(decoupled=True, loop_closure=True, stereo_backend="sgbm",
                                stereo_min_period_s=0.0, map_max_kf_per_batch=10,
                                map_min_interval_s=99.0),
        )
        jobs = [
            (1, 1.0, z, z, None, None, np.eye(3), 100.0, 8.0, 8.0, 0.126, "new", np.eye(4), 0.0, 0.0, "hmd", (0.0, False), 0),
            (2, 1.1, z, z, None, None, np.eye(3), 100.0, 8.0, 8.0, 0.126, "new", np.eye(4), 0.5, 0.0, "hmd", (0.0, False), 0),
            (3, 1.2, z, z, None, None, np.eye(3), 100.0, 8.0, 8.0, 0.126, "new", np.eye(4), 1.0, 0.0, "hmd", (0.0, False), 1),  # StereoBusy 丢弃
            (4, 1.3, z, z, None, None, np.eye(3), 100.0, 8.0, 8.0, 0.126, "refresh", np.eye(4), 1.0, 0.0, "hmd", (0.0, False), 1),
            (5, 1.4, z, z, None, None, np.eye(3), 100.0, 8.0, 8.0, 0.126, "refresh", np.eye(4), 1.0, 0.0, "hmd", (0.0, False), 1),
            (6, 1.5, z, z, None, None, np.eye(3), 100.0, 8.0, 8.0, 0.126, "new", np.eye(4), 1.5, 0.0, "hmd", (0.0, False), 3),
        ]
        idx = [0]

        class _BusyThird(_FakeMatcher):
            def compute(self, left, right):
                if idx[0] == 3:
                    raise StereoBusy("busy")
                return super().compute(left, right)

        class _SeqQ:
            def get(self, timeout=None):
                if idx[0] >= len(jobs):
                    nav._stop.set()
                    return jobs[-1]
                j = jobs[idx[0]]
                idx[0] += 1
                return j

        with mock.patch.object(nav, "_make_matcher", return_value=_BusyThird()), \
             mock.patch.object(nav_online, "stereo_points", return_value=pts), \
             mock.patch.object(nav_online, "extract_features", return_value=None):
            nav._stereo_worker_loop(gen=nav._gen, stop_ev=nav._stop, stereo_q=_SeqQ(), map_ev=nav._map_event)

        self.assertEqual(nav._stereo_drops["busy"], 1)
        self.assertEqual(len(nav._pending), 5)

        call_log: list[str] = []
        dropped: list[int] = []
        real_lc = LoopCloser(LoopConfig())

        class _SpyLoops:
            def break_segment(self):
                call_log.append("break")
                real_lc.break_segment()
            def add_keyframe(self, k, T, dist, feat):
                call_log.append(f"kf:{k}")
                return real_lc.add_keyframe(k, T, dist, feat)
            def pose(self, k):
                return real_lc.pose(k)
            def status(self):
                return real_lc.status()
            def offset(self):
                return real_lc.offset()

        nav.loops = _SpyLoops()  # type: ignore[assignment]
        nav._stop = threading.Event()
        fired = [False]

        class _OnceEvent(threading.Event):
            def wait(self, timeout: float | None = None) -> bool:
                if not fired[0]:
                    fired[0] = True
                else:
                    nav._stop.set()
                return True

        with mock.patch.object(nav.mapper, "drop_points", side_effect=dropped.append):
            nav._mapping_loop(gen=nav._gen, stop_ev=nav._stop, map_ev=_OnceEvent())

        self.assertEqual(call_log, ["kf:0", "kf:1", "break", "kf:2", "kf:3", "break", "kf:4"])
        # kf:2 是跨跳变 refresh -> 强制 refresh=False，不得 drop_points(1)；
        # kf:3 是同段 refresh -> 保持 refresh=True，drop_points(2)。
        self.assertEqual(dropped, [2])
        self.assertEqual(nav._kf_refreshed, 1)
        self.assertEqual(nav._last_applied_jump_seq, 3)

        # 3) _reset() 归零计数器；无 break_segment 的桩 loops 不报错；loop_closure=False 同样推进序号并禁用跨跳 refresh。
        nav._reset()
        self.assertEqual(nav._yaw_jump_seq, 0)
        self.assertEqual(nav._last_applied_jump_seq, 0)
        nav.loops = None
        nav._commit_keyframe(0, pts, np.eye(4), None, 1.0, "new", None, None, None, (z, z), yaw_jump_seq=0)
        nav._commit_keyframe(1, pts, np.eye(4), None, 2.0, "refresh", None, None, None, (z, z), yaw_jump_seq=1)
        nav._commit_keyframe(2, pts, np.eye(4), None, 3.0, "refresh", None, None, None, (z, z), yaw_jump_seq=1)
        nav._stop = threading.Event()
        fired2 = [False]

        class _Once2(threading.Event):
            def wait(self, timeout: float | None = None) -> bool:
                if not fired2[0]:
                    fired2[0] = True
                else:
                    nav._stop.set()
                return True

        dropped2: list[int] = []
        with mock.patch.object(nav.mapper, "drop_points", side_effect=dropped2.append):
            nav._mapping_loop(gen=nav._gen, stop_ev=nav._stop, map_ev=_Once2())
        self.assertEqual(dropped2, [1])
        self.assertEqual(nav._last_applied_jump_seq, 1)

    def test_st8_openvr_sensors_validates_eye_pair_in_open_and_rebuild(self) -> None:
        import ctypes
        from types import SimpleNamespace
        from neko_anyadance_body.backend import openvr_mirror, d3d11

        class _Sys:
            def getEyeToHeadTransform(self, eye: int):
                return [[1, 0, 0, -0.063 if eye == 0 else 0.063], [0, 1, 0, 0], [0, 0, 1, 0]]

        def _make_fake_vr():
            vr = SteamVROpenGuardTest._FakeOpenVR(system=_Sys())
            vr.VRCompositor = lambda: object()
            vr.k_unMaxTrackedDeviceCount = 2
            vr.TrackedDevicePose_t = ctypes.c_byte
            return vr

        def _eye_factory(specs: list[dict], created: list[object]):
            class _Eye:
                def __init__(self, comp, dev, ctx, eye, gpu_downscale=None) -> None:
                    sp = specs[0 if eye == 0 else 1]
                    self.desc = {"Width": 640, "Height": 360}
                    self.gpu_size = (320, 180)
                    if "ptr" in sp:
                        self.texture_ptr = sp["ptr"]
                    if "stage" in sp:
                        self._stage_size = sp["stage"]
                    self.closed = False
                    created.append(self)

                def close(self) -> None:
                    self.closed = True
            return _Eye

        bad_cases = [
            ("dup_ptr", [{"ptr": 0x1000, "stage": (320, 180)}, {"ptr": 0x1000, "stage": (320, 180)}], "texture_ptr"),
            ("stage_mismatch", [{"ptr": 0x1000, "stage": (320, 180)}, {"ptr": 0x2000, "stage": (640, 360)}], "_stage_size"),
        ]
        for label, specs, pat in bad_cases:
            created: list[object] = []
            released: list[object] = []
            fake_vr = _make_fake_vr()
            sentinel = object()
            prev = sys.modules.get("openvr", sentinel)
            sys.modules["openvr"] = fake_vr  # type: ignore[assignment]
            try:
                sens = nav_online.OpenVRSensors()
                with mock.patch.object(openvr_mirror, "MirrorEye", _eye_factory(specs, created)), \
                     mock.patch.object(openvr_mirror, "create_device", return_value=(ctypes.c_void_p(1), ctypes.c_void_p(2))), \
                     mock.patch.object(openvr_mirror, "projection_intrinsics", return_value=(300.0, 300.0, 160.0, 90.0)), \
                     mock.patch.object(d3d11, "_release", side_effect=released.append):
                    # 若 openvr_mirror 尚未导出 validate_stereo_eyes，测 fallback；若已导出，测其契约。
                    with self.assertRaisesRegex(RuntimeError, pat, msg=label):
                        sens.open()
                self.assertEqual(len(created), 2, msg=label)
                self.assertTrue(all(e.closed for e in created), msg=label)
                self.assertEqual(len(released), 2, msg=label)
                self.assertEqual(fake_vr.shutdown_calls, 1, msg=label)
                self.assertEqual(sens._eyes, [], msg=label)
            finally:
                if prev is sentinel:
                    sys.modules.pop("openvr", None)
                else:
                    sys.modules["openvr"] = prev

        # 显式验证：openvr_mirror 存在 validate_stereo_eyes 时会被委托调用；缺失时 fallback 同样生效。
        delegate_calls: list[tuple[object, object]] = []

        def _fake_validate(left, right) -> None:
            delegate_calls.append((left, right))
            if int(left.texture_ptr) == int(right.texture_ptr):
                raise RuntimeError("delegated dup texture_ptr")

        for label, specs, pat in bad_cases:
            created_rb: list[object] = []
            sens_rb = nav_online.OpenVRSensors()
            sens_rb._vr = SimpleNamespace(Eye_Left=0, Eye_Right=1, VRCompositor=lambda: object())
            sens_rb._system = _Sys()
            sens_rb._device, sens_rb._context = object(), object()
            sens_rb.baseline_m, sens_rb.size, sens_rb.fx, sens_rb.rebuilds = 0.14, (800, 450), 420.0, 3
            with mock.patch.object(openvr_mirror, "MirrorEye", _eye_factory(specs, created_rb)), \
                 mock.patch.object(openvr_mirror, "projection_intrinsics", return_value=(300.0, 300.0, 160.0, 90.0)):
                self.assertFalse(sens_rb.rebuild_eyes(recreate_device=False), msg=label)
            self.assertEqual(len(created_rb), 2, msg=label)
            self.assertTrue(all(e.closed for e in created_rb), msg=label)
            self.assertEqual(sens_rb._eyes, [], msg=label)
            self.assertAlmostEqual(sens_rb.baseline_m, 0.14, msg=label)
            self.assertEqual(sens_rb.size, (800, 450), msg=label)
            self.assertEqual(sens_rb.fx, 420.0, msg=label)
            self.assertEqual(sens_rb.rebuilds, 3, msg=label)

        # 委托 validate_stereo_eyes（含成功与拒绝）+ 无属性桩跳过校验。
        sens_ok = nav_online.OpenVRSensors()
        sens_ok._vr = SimpleNamespace(Eye_Left=0, Eye_Right=1, VRCompositor=lambda: object())
        sens_ok._system = _Sys()
        sens_ok._device, sens_ok._context = object(), object()
        good_specs = [{"ptr": 0x1000, "stage": (320, 180)}, {"ptr": 0x2000, "stage": (320, 180)}]
        with mock.patch.object(openvr_mirror, "MirrorEye", _eye_factory(good_specs, [])), \
             mock.patch.object(openvr_mirror, "projection_intrinsics", return_value=(300.0, 300.0, 160.0, 90.0)), \
             mock.patch.object(openvr_mirror, "validate_stereo_eyes", _fake_validate, create=True):
            self.assertTrue(sens_ok.rebuild_eyes(recreate_device=False))
            self.assertEqual(len(delegate_calls), 1)

        stub_specs = [{}, {"ptr": None, "stage": None}]
        with mock.patch.object(openvr_mirror, "MirrorEye", _eye_factory(stub_specs, [])), \
             mock.patch.object(openvr_mirror, "projection_intrinsics", return_value=(300.0, 300.0, 160.0, 90.0)), \
             mock.patch.object(openvr_mirror, "validate_stereo_eyes", _fake_validate, create=True):
            self.assertTrue(sens_ok.rebuild_eyes(recreate_device=False))
            self.assertEqual(len(delegate_calls), 1)


class ExtremeHmdPoseGuardTest(unittest.TestCase):
    """头显大倾角（平躺/深鞠躬）、低蹲高度与大幅房间偏移必须暂停关键帧入图，且不影响正常行走/旧测试桩。"""

    @staticmethod
    def _rot_x(deg: float) -> np.ndarray:
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], float)

    @staticmethod
    def _rot_z(deg: float) -> np.ndarray:
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], float)

    def _make_nav(self) -> OnlineNavigator:
        return OnlineNavigator(
            cfg=OnlineNavConfig(decoupled=False, loop_closure=False),
            motion_history=lambda: (),
            send_move=lambda *a, **kw: None,
            send_turn=lambda *a, **kw: None,
            stop_motion=lambda: None,
            drive_block_reason=lambda: None,
        )

    def test_tilt_low_head_and_roomscale_offset_detection(self) -> None:
        from types import SimpleNamespace

        nav = self._make_nav()
        # 1) 启动时处于平躺看天花板（+85° 仰角，y=0.17）→ 立刻拦截且绝不把站立参考锁死在地板高度
        r_ceil = hmd_to_base_rotation(self._rot_x(85.0))
        sens = SimpleNamespace(last_hmd_position=np.array([0.0, 0.17, 0.0]))
        self.assertEqual(nav._is_extreme_hmd_pose(r_ceil, sens, 1.0), (True, "extreme_tilt"))
        self.assertIsNone(nav._hmd_standing_ref)

        # 2) 起身站直并偏航 45° → 通过并锁定站立参考 (0, 1.50, 0)
        r_stand = hmd_to_base_rotation(hmd_yaw(45.0))
        sens.last_hmd_position = np.array([0.0, 1.50, 0.0])
        self.assertEqual(nav._is_extreme_hmd_pose(r_stand, sens, 2.0), (False, None))
        assert nav._hmd_standing_ref is not None
        np.testing.assert_allclose(nav._hmd_standing_ref, [0.0, 1.50, 0.0])

        # 3) 正常行走/待机（25° 轻微低头 + 18 cm 重心晃动）→ 放行
        r_mild = hmd_to_base_rotation(hmd_yaw(-30.0) @ self._rot_x(-25.0))
        sens.last_hmd_position = np.array([0.15, 1.42, -0.10])
        self.assertEqual(nav._is_extreme_hmd_pose(r_mild, sens, 3.0), (False, None))

        # 4) 深鞠躬（-60° 俯角）与大侧倾（50° 滚转）→ extreme_tilt 暂停建图
        self.assertEqual(
            nav._is_extreme_hmd_pose(hmd_to_base_rotation(self._rot_x(-60.0)), sens, 4.0),
            (True, "extreme_tilt"),
        )
        self.assertEqual(
            nav._is_extreme_hmd_pose(hmd_to_base_rotation(self._rot_z(50.0)), sens, 4.5),
            (True, "extreme_tilt"),
        )

        # 5) 保持平视但深蹲/坐地（y=0.80 < 0.72 * 1.50 = 1.08）→ low_head 暂停建图
        sens.last_hmd_position = np.array([0.05, 0.80, 0.05])
        self.assertEqual(nav._is_extreme_hmd_pose(r_stand, sens, 5.0), (True, "low_head"))

        # 6) 表演大跨步水平偏移 > 0.40 m（SLAM DR 未叠加 playspace 平移）→ roomscale_offset 暂停建图
        sens.last_hmd_position = np.array([0.55, 1.48, 0.0])
        self.assertEqual(nav._is_extreme_hmd_pose(r_stand, sens, 6.0), (True, "roomscale_offset"))

        # 6b) 若在新 playspace 位置保持站直落地稳定 >= 3.0 s（如手动 Space Drag 拖出或 ARDY 重心迁移），自动重锚恢复建图
        self.assertEqual(nav._is_extreme_hmd_pose(r_stand, sens, 7.5), (True, "roomscale_offset"))
        self.assertEqual(nav._is_extreme_hmd_pose(r_stand, sens, 9.2), (False, None))
        assert nav._hmd_standing_ref is not None
        np.testing.assert_allclose(nav._hmd_standing_ref, [0.55, 1.48, 0.0])

        # 7) 缺失 last_hmd_position 的旧测试桩站立帧保持兼容放行
        self.assertEqual(nav._is_extreme_hmd_pose(r_stand, SimpleNamespace(), 10.0), (False, None))

        # 8) status() 外显诊断计数与当前原因
        st = nav.status()
        self.assertEqual(st["kf_extreme_pose_skipped"], 0)
        self.assertIsNone(st["extreme_pose_reason"])


class StereoWorkerFallbackAndRelaunchTest(unittest.TestCase):
    """回归：LAS2 抛 StereoWorkerError 时不得因缺 contextlib 杀死双目线程；
    且手动 relaunch_las2 在运行中应先走 SGBM 兜底，预热就绪后自动热切回 LAS2。"""

    def test_stereo_worker_error_falls_back_to_sgbm_and_relaunch_hot_switches(self) -> None:
        import queue as _queue

        nav = OnlineNavigator(
            cfg=OnlineNavConfig(
                decoupled=True,
                loop_closure=False,
                stereo_backend="las2",
                stereo_subprocess=True,
                stereo_prewarm=False,
                stereo_min_period_s=0.0,
            ),
            motion_history=lambda: (),
            send_move=lambda *a, **kw: None,
            send_turn=lambda *a, **kw: None,
            stop_motion=lambda: None,
            drive_block_reason=lambda: None,
        )

        closed_bad: list[bool] = []
        sgbm_calls = [0]
        las2_good_calls = [0]

        class _BadLas2:
            def describe(self):
                return {"kind": "las2", "subprocess": True, "alive": False}

            def compute(self, left, right):
                raise nav_online.StereoWorkerError("LAS2 worker stalled")

            def close(self):
                closed_bad.append(True)

        class _FakeSgbm:
            def describe(self):
                return {"kind": "sgbm", "num_disparities": 64}

            def compute(self, left, right):
                sgbm_calls[0] += 1
                return np.full(left.shape[:2], 8.0, np.float32)

        class _GoodLas2:
            def describe(self):
                return {"kind": "las2", "subprocess": True, "alive": True, "compiled": True}

            def compute(self, left, right):
                las2_good_calls[0] += 1
                return np.full(left.shape[:2], 12.0, np.float32)

        las2_builds = [0]

        def fake_make_backend(kind, **kw):
            if kind == "sgbm":
                return _FakeSgbm()
            las2_builds[0] += 1
            return _BadLas2() if las2_builds[0] == 1 else _GoodLas2()

        warm_state = {"state": "compiling", "gen": 2, "error": None}
        worker_state: list[dict | None] = [None]

        def fake_restart(shape, **kw):
            self.assertEqual(shape, (16, 24))
            return {"state": "compiling", "gen": 2, "already_starting": False}

        stop_ev = threading.Event()
        stereo_q: _queue.Queue = _queue.Queue(maxsize=4)
        map_ev = threading.Event()
        nav._stop = stop_ev
        nav._stereo_q = stereo_q
        nav._map_event = map_ev
        gen = nav._gen

        def _make_job(seq_i: int):
            g = np.zeros((16, 24), np.uint8)
            rgb = (np.zeros((16, 24, 3), np.uint8), np.zeros((16, 24, 3), np.uint8))
            return (seq_i, float(seq_i), g, g, g, rgb, np.eye(3), 200.0, 12.0, 8.0, 0.06, None, np.eye(4), 0.0)

        with mock.patch.object(nav_online, "make_stereo_backend", side_effect=fake_make_backend), \
                mock.patch.object(nav_online, "las2_restart", side_effect=fake_restart), \
                mock.patch.object(nav_online, "las2_prewarm_status", side_effect=lambda: dict(warm_state)), \
                mock.patch.object(nav_online, "las2_worker_status", side_effect=lambda: worker_state[0]), \
                mock.patch.object(nav_online, "stereo_points", return_value=np.zeros((0, 3), np.float32)), \
                mock.patch.object(nav_online, "near_obstacle", return_value=(False, 0)), \
                mock.patch.object(nav_online, "local_clearance", return_value=(9.0, 9.0, 9.0)), \
                mock.patch.object(nav_online, "forward_floor_safe", return_value=(True, 0, 0, True)):
            th = threading.Thread(target=nav._stereo_worker_loop, args=(gen, stop_ev, stereo_q, map_ev), daemon=True)
            nav._threads = [th]
            th.start()
            try:
                # 1) 帧 1：LAS2 抛 StereoWorkerError → 关闭旧 matcher 且双目线程绝不崩溃
                stereo_q.put(_make_job(1))
                # 2) 帧 2：自动退回 SGBM 正常出帧
                stereo_q.put(_make_job(2))
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and sgbm_calls[0] < 1:
                    time.sleep(0.01)
                self.assertTrue(th.is_alive(), "双目线程处理 StereoWorkerError 后意外退出")
                self.assertEqual(closed_bad, [True], "失效 LAS2 matcher 未被关闭回收")
                self.assertGreaterEqual(sgbm_calls[0], 1, "降级后未切到 SGBM 出帧")
                sb_deg = nav.stereo_backend_status()
                self.assertEqual(sb_deg["active"], "sgbm")
                self.assertTrue(sb_deg["degraded"])
                self.assertFalse(sb_deg["relaunching"])

                # 3) 用户点击「重新拉起 LAS2」：编译期继续跑 SGBM（零停机）
                r = nav.relaunch_las2()
                self.assertTrue(r["ok"])
                self.assertTrue(r["relaunching"])
                before_sgbm = sgbm_calls[0]
                stereo_q.put(_make_job(3))
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and sgbm_calls[0] <= before_sgbm:
                    time.sleep(0.01)
                self.assertGreater(sgbm_calls[0], before_sgbm)
                self.assertEqual(las2_good_calls[0], 0)

                # 4) 后台预热就绪 + worker 存活 → 下一帧自动热切回 LAS2
                warm_state["state"] = "ready"
                worker_state[0] = {"alive": True, "state": "ready", "pid": 999}
                stereo_q.put(_make_job(4))
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and las2_good_calls[0] < 1:
                    time.sleep(0.01)
                self.assertGreaterEqual(las2_good_calls[0], 1, "新 LAS2 就绪后未自动热切回")
                sb_ok = nav.stereo_backend_status()
                self.assertTrue(sb_ok["active"] == "las2")
                self.assertFalse(sb_ok["degraded"])
                self.assertFalse(sb_ok["relaunching"])
            finally:
                stop_ev.set()
                th.join(timeout=3.0)

    def test_yaw_jump_vs_respawn_preserve_offset_and_auto_prior_wiring(self) -> None:
        """纯原地 yaw_jump 调用 break_segment(preserve_offset=True)，夹带重生时为 False；
        会话末 _end_memory 落盘纯 live grid.npz，_world_tree_pass 自动触发先验滚动融合。"""
        from neko_anyadance_body.backend.nav_memory import MemoryConfig, NavMemoryStore

        nav = Batch0OnlineFixesTest._make_nav(
            cfg=OnlineNavConfig(decoupled=True, loop_closure=True, stereo_backend="sgbm"),
        )
        seen_preserve: list[bool] = []
        real_lc = nav.loops
        assert real_lc is not None
        orig_break = real_lc.break_segment

        def _spy_break(*, preserve_offset: bool = False):
            seen_preserve.append(bool(preserve_offset))
            orig_break(preserve_offset=preserve_offset)

        pts = np.array([[1.0, 0.0, 0.0], [1.2, 0.1, 0.0], [1.4, -0.1, 0.0]], dtype=np.float32)
        z = np.zeros((16, 16), np.uint8)
        with mock.patch.object(real_lc, "break_segment", side_effect=_spy_break):
            prog = nav_online.MappingProgress()
            # kf 0 正常入图
            nav._commit_keyframe(0, pts, np.eye(4), None, 1.0, "new", None, None, None, (z, z), yaw_jump_seq=0)
            nav._map_keyframe(nav._pending.pop(0)[1], prog, nav.cfg, None, nav._gen, nav._stop)
            # kf 1：纯 HMD yaw_jump（jump_seq=1，未重生）⇒ preserve_offset=True
            nav._yaw_jump_seq = 1
            nav._commit_keyframe(1, pts, np.eye(4), None, 2.0, "new", None, None, None, (z, z), yaw_jump_seq=1)
            nav._map_keyframe(nav._pending.pop(0)[1], prog, nav.cfg, None, nav._gen, nav._stop)
            # kf 2：夹带重生断段（_respawn_break_seq=2）⇒ preserve_offset=False
            nav._yaw_jump_seq = 2
            nav._respawn_break_seq = 2
            nav._commit_keyframe(2, pts, np.eye(4), None, 3.0, "new", None, None, None, (z, z), yaw_jump_seq=2)
            nav._map_keyframe(nav._pending.pop(0)[1], prog, nav.cfg, None, nav._gen, nav._stop)
        self.assertEqual(seen_preserve, [True, False])

        # _end_memory 落盘 grid.npz，_world_tree_pass 调用 rebuild_prior_from_tree
        with tempfile.TemporaryDirectory() as td:
            store = NavMemoryStore(Path(td), MemoryConfig(min_session_keyframes=1))
            nav.memory = store
            w, err = store.begin({"world_key": "wrld_t"}, {"world_scale": nav.cfg.world_scale})
            self.assertIsNone(err)
            assert w is not None
            sdir = w.dir
            nav._mem = w
            nav._mem_rows = {0: (np.eye(4), 0.0, 0.0), 1: (np.eye(4), 0.5, 1.0)}
            # 确认 mapper 有足够密集地面点并能产出非空栅格
            gx, gy = np.meshgrid(np.linspace(0.8, 1.8, 25), np.linspace(-0.5, 0.5, 25))
            floor_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.2)]).astype(np.float32)
            nav.mapper.add_keyframe(3, floor_pts, np.eye(4), osc_dist_m=1.5, t_s=4.0)
            nav._end_memory()
            self.assertTrue((sdir / "grid.npz").is_file())

            fake_tree = {"ok": True, "aligned": 1, "skipped": 0, "refused": 0,
                         "components": [{"root": "A", "nodes": ["A", "B"]}], "report": None}
            fake_prior = {"ok": True, "updated": True, "base_sid": "A", "sessions": 2}
            with mock.patch.object(nav_online, "align_world_tree", return_value=fake_tree), \
                    mock.patch.object(nav_online, "rebuild_prior_from_tree", return_value=fake_prior) as m_pr:
                res = nav._world_tree_pass(sdir.parents[1], nav.cfg.xsession)
            self.assertEqual(m_pr.call_count, 1)
            self.assertEqual(res.get("prior"), fake_prior)


if __name__ == "__main__":
    unittest.main()
