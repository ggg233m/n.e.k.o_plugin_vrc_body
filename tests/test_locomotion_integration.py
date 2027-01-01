"""使用真实的导航、控制器和 ARDY 桥接代码联测，所有运动指令只写入内存。"""
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import PropertyMock

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from tests.test_locomotion_controller import _make_open_nav_grid, _load_replay_fixture
from tests.test_scheduler import FakeTransport
from neko_anyadance_body.backend.config import BodyProfile, SafetyConfig
from neko_anyadance_body.backend.scheduler import BodyScheduler
from neko_anyadance_body.backend import ardy_bridge
from neko_anyadance_body.backend.ardy_bridge import ArdyMotionBridge, ArdyRuntimeSettings, MotionContext
from neko_anyadance_body.backend.locomotion import (
    ArdyMotionSample, LocomotionController, MotionFeedbackSample,
    NavLocomotionSnapshot, SchedulerHeadingSample, wrap_rad,
)
from neko_anyadance_body.backend.nav_follow import PathFollower
from neko_anyadance_body.backend.nav_online import OnlineNavigator, OnlineNavConfig, _MapObservation
from neko_anyadance_body.backend.service import BackendService


class MemoryOSC:
    def __init__(self):
        self.log = []

    def set_axes(self, axes, ttl):
        self.log.append((round(axes["move_vertical"], 4), round(axes["move_horizontal"], 4)))
        return True, None

    def stop_axes(self, keys=None):
        self.log.append((0.0, 0.0))
        return True, None

    def stop_all_axes(self):
        return self.stop_axes()


@pytest.fixture
def sim(tmp_path, monkeypatch):
    monkeypatch.setenv("VRC_NAVMESH_LOCOMOTION_MODE", "unified")
    clock = [100.0]
    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)
    svc.osc = MemoryOSC()
    turns = []
    svc.scheduler = SimpleNamespace(
        submit=lambda name, data: turns.append((name, data)) or {"accepted": True},
        snapshot=lambda: {"heading": {"yaw_deg": 0.0, "target_yaw_deg": 0.0}},
    )
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda fwd, ms: None, send_turn=lambda deg: None,
        stop_motion=svc.stop_movement, soft_stop_motion=svc.soft_stop_locomotion,
        drive_block_reason=lambda: None, sensors_factory=lambda: None,
        cfg=OnlineNavConfig(stereo_backend="sgbm", stereo_period_s=0.05, map_min_interval_s=10.0),
        clock=lambda: clock[0],
    )
    svc.navmesh = nav
    svc._sample_motion_feedback_perf = lambda *a: MotionFeedbackSample(
        available=True, horizontal_feedback_confirmed=True, horizontal_speed_mps=0.0, grounded=True,
    )
    # 保持上一段正常步态还在播放，重现导航已经要求停下而动作片段尚未结束的过渡。
    svc._sample_ardy_motion_proposal = lambda **kw: ArdyMotionSample(
        active=True, regime="walking", v_fwd_mps=1.2, path_chase_active=True,
        chunk_goal_id=1, chunk_path_id=nav.session.follower.path_id if nav.session.follower else 0,
    )
    nav._unified_control_cb = svc._on_navmesh_control_snapshot
    nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.2}
    nav._clearance = (2.8, 2.8, 2.8)
    nav._floor_safe = (True, 1, 0, False)
    nav._vert_grounded = True
    nav._vert_grounded_at = clock[0]
    nav.session._clock = lambda: clock[0]
    monkeypatch.setattr(OnlineNavigator, "running", PropertyMock(return_value=True))
    monkeypatch.setattr(type(nav.mapper), "__len__", lambda self: 1)
    nav.session.ng = _make_open_nav_grid()
    assert nav.goto(2.0, 0.0)["ok"]
    assert nav._nav_goal_id == 1
    nav.session.follower = PathFollower([(0.0, 0.0), (2.0, 0.0)])

    def tick(t):
        clock[0] = nav._stereo_at = nav._pose_at = t
        nav._control_tick(t)
        return svc._locomotion_controller._last_decision

    return SimpleNamespace(svc=svc, nav=nav, tick=tick, turns=turns, clock=clock)


@pytest.mark.parametrize("action", ["cancel", "soft", "goto", "explore", "respawn", "stop", "external_stop"])
def test_cancel_wakes_navigation_start_before_osc(sim, action):
    """预热持有发令锁，取消必须先打断等待，旧目标不能发出第一步。"""
    svc, nav = sim.svc, sim.nav
    started = threading.Event()
    svc.ardy = SimpleNamespace(is_standing_idle=lambda: True, notify_context_changed=started.set)
    svc._ardy_vel_drive_enabled = False
    svc._locomotion_start_anticipation_ms = 2000
    nav._send_move = lambda fwd, ms: svc.set_locomotion(fwd, 0., ms, navigation=True)
    nav._players_provider = lambda: {"visible": [{"id": "p", "tag": "Alice", "bearing_deg": 0.}]}
    assert nav.follow_player(target="Alice")["ok"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        tick = pool.submit(sim.tick, 100.)
        assert started.wait(timeout=1.)
        interrupt = {
            "cancel": nav.cancel, "soft": lambda: nav.cancel(soft=True),
            "goto": lambda: nav.goto(1.0, 0.0), "explore": nav.explore,
            "respawn": lambda: nav._on_respawn_landed(100.),
            "stop": nav.stop, "external_stop": svc.stop_movement,
        }[action]
        result = pool.submit(interrupt).result(timeout=0.5)
        if action in ("cancel", "soft", "goto", "explore"):
            assert result["ok"]
        tick.result(timeout=0.5)
    assert not nav._errors
    assert svc._locomotion_prewarm is None
    if action in ("cancel", "soft", "goto", "explore"):
        assert nav._follow_goal is None
    assert all(axes == (0., 0.) for axes in svc.osc.log)

    if action == "stop":
        assert nav.motion_safety_snapshot()["stop_reason"] == "not_running"
    if action in ("stop", "respawn", "external_stop"):
        return
    # 取消信号只针对上一目标，下一次启动仍能正常前进。
    svc.ardy = None
    assert nav.follow_player(target="Alice")["ok"]
    sim.tick(100.1)
    assert svc.osc.log[-1] == (0.35, 0.)


@pytest.mark.parametrize("navigation", [True, False])
@pytest.mark.parametrize("handover", [True, False])
def test_osc_rechecks_navigation_after_warmup_or_ardy_disconnect(sim, navigation, handover):
    svc, nav = sim.svc, sim.nav
    nav._pose_at = nav._stereo_at = sim.clock[0]
    nav._drive_block = None
    assert nav.motion_safety_snapshot()["translation_allowed"]
    svc._ardy_vel_drive_active = lambda: handover
    svc._should_anticipate_locomotion_start = lambda *args: True

    def obstacle_during_start(*args, **kwargs):
        nav._near = True
        return True

    svc._anticipate_locomotion_start = obstacle_during_start
    ok, reason = svc.set_locomotion(0.35, 0., 400, navigation=navigation)
    if handover:
        assert ok
        nav._near = True
        svc._ardy_vel_drive_active = lambda: False
        svc._vel_drive_last_axes = (0.35, 0.)
        svc._step_ardy_vel_drive()
    elif navigation:
        assert not ok and reason == "near_obstacle"
    else:
        assert ok
    assert svc.osc.log == ([(0., 0.)] if navigation else [(0.35, 0.)])


def test_map_lag_limits_ardy_until_fresh_observation(sim):
    nav = sim.nav
    nav._map_observation = _MapObservation(1, 99.0, 0.0, 0.0)
    # 仅时间久、仅地图坐标被回环修正都不能限速。
    nav._map_shift_rev += 1
    assert sim.tick(100.0).approved_v_fwd_mps == pytest.approx(1.2)
    nav.dr.dist_m = 1.3
    capped = sim.tick(100.1)
    assert capped.approved_v_fwd_mps == pytest.approx(0.8 / 1.1)
    assert "map_lag" in capped.reasons
    assert nav.locomotion_snapshot().desired_speed_mps == pytest.approx(0.8 / 1.1)
    # 50 Hz 控制器复用 10 Hz 路径时也要限制仍在播放的 ARDY 步态。
    sim.svc._step_unified_locomotion(now_perf=100.12)
    assert sim.svc._locomotion_controller._last_decision.approved_v_fwd_mps <= 0.8 / 1.1 + 1e-6
    nav._map_observation = _MapObservation(2, 100.15, 1.25, 0.0)
    assert sim.tick(100.2).approved_v_fwd_mps == pytest.approx(1.2)
    assert nav.locomotion_snapshot().map_speed_cap_mps is None


def test_map_lag_legacy_never_overrides_stop_or_boosts_slow_motion(sim):
    nav = sim.nav
    nav._unified_control_cb = None
    nav._vrc_fwd_max_mps_fn = lambda: 4.0
    nav._map_observation = _MapObservation(1, 95.0, 0.0, 0.0)
    nav.dr.dist_m = 1.0
    sent = []
    nav._send_move = lambda fwd, ms: sent.append(fwd)
    sim.tick(100.0)
    assert sent == pytest.approx([0.1 + 0.9 * 0.55 / 4.0])
    nav.session.step = lambda *a, **kw: {"state": "following", "forward": 0.15}
    sim.tick(100.1)
    assert sent[-1] == 0.15
    nav.session.step = lambda *a, **kw: {"state": "stopped", "forward": 0.0}
    nav._near = True
    sim.tick(100.2)
    assert len(sent) == 2
    assert nav._locomotion_snapshot.desired_forward_axis == 0.0


def test_map_lag_requires_both_time_and_distance_and_respects_opt_out(sim):
    nav = sim.nav
    nav._map_observation = _MapObservation(2, 99.7, 0.0, 0.0)
    nav.dr.dist_m = 1.5
    sim.tick(100.0)
    assert nav.locomotion_snapshot().map_speed_cap_mps is None
    nav.cfg.map_adaptive_refresh = False
    assert sim.tick(101.0).approved_v_fwd_mps == pytest.approx(1.2)
    assert nav.locomotion_snapshot().map_speed_cap_mps is None


def test_switch_goal_with_new_near_obstacle(sim):
    sim.svc.ardy = make_bridge(sim.clock)
    del sim.svc._sample_ardy_motion_proposal
    sim.tick(100.0)
    assert sim.svc.osc.log[-1][0] > 0
    assert sim.svc.navmesh_goto(-1.0, 0.0)["ok"]
    sim.nav._near = True
    sim.nav._clearance = (0.45, 2.5, 2.5)
    sim.clock[0] = 100.02
    # 切目标后，下一拍 10 Hz 导航尚未到来，50 Hz 控制环已读到新近障。
    safe = sim.nav.motion_safety_snapshot()
    assert safe["goal_id"] == 2 and not safe["translation_allowed"]
    assert sim.nav.locomotion_snapshot() is None
    sim.svc._step_unified_locomotion(now_perf=sim.clock[0])
    assert sim.svc.osc.log[-1] == (0.0, 0.0), sim.svc.osc.log


def test_bump_stops_the_current_step(sim):
    bridge = sim.svc.ardy = make_bridge(sim.clock)
    # 碰壁发生在首段末尾。备好续段，保证停杆只能由碰壁触发。
    bridge._next_chunk = replace(bridge._current_chunk, seq=2, started_at=None)
    del sim.svc._sample_ardy_motion_proposal
    for i in range(30):
        sim.tick(100.0 + 0.10 * i)
        if sim.nav._last_step.get("bump_barrier_added"):
            s = sim.nav.locomotion_snapshot()
            assert s.desired_forward_axis == 0 and sim.svc.ardy.sample_root_velocity()[2:] == ("walking", True)
            assert sim.svc.osc.log[-1] == (0.0, 0.0), (s.state, s.translation_allowed, sim.svc.osc.log[-1])
            return
    pytest.fail("未触发碰壁场景")


def test_no_plan_scan_does_not_drive_a_walking_chunk(sim):
    sim.tick(100.0)
    sim.nav.session.follower = None
    sim.nav.session._awaiting = False
    sim.nav.session.last = {"reason": "no_plan"}
    for i in range(1, 50):
        d = sim.tick(100.0 + 0.10 * i)
        if sim.nav._last_step.get("state") == "stalled_scan":
            assert sim.svc.osc.log[-1] == (0.0, 0.0), (d.phase, sim.svc.osc.log[-1])
            return
    pytest.fail("未进入无路径扫视")


@pytest.mark.parametrize("kind", ["flash", "persistent", "low"])
def test_near_eye_level_stops_immediately_without_spurious_pivot(sim, kind):
    """近眼遮挡仍单帧停车，短闪不绕行，持续遮挡和低处实体保留恢复转向。"""
    nav = sim.nav
    nav._cam_h = 1.75
    nav._sensor_info = dict(fx=300., cx=540., cy=303., baseline_m=.126)
    image = np.tile(np.arange(96, dtype=np.uint8), (64, 1))
    sim.tick(100.)
    triggered = []
    for i in range(1, 8):
        now = 100. + i * .1
        hit = kind != "flash" or i == 1
        pts = np.tile([.30, 0., -.70 if kind == "low" else -.08], (120 if hit else 0, 1))
        previous_pending = nav._near_defer_pivot
        near, n, clr = nav._filter_live_stereo_safety(
            raw_near=hit, raw_pts=len(pts), raw_clr=(.22 if hit else 2.8, 2.8, 2.8),
            tick=now, pts_eff=pts, r_ob=np.eye(3), left_img=image, right_img=image,
            stop_hw=.26, scale=.755,
        )
        # 同步路径在过滤和发布间还会做关键帧计算。控制线程此时必须读到完整的上一帧。
        assert nav._near_defer_pivot == previous_pending
        with nav._state_lock:
            nav._publish_stereo_safety_locked(near, n, clr, nav._floor_safe, now)
        sim.tick(now)
        triggered.append(bool(nav._last_step.get("avoid_pivot")))
        if i <= 3 or kind != "flash":
            assert near and sim.svc.osc.log[-1] == (0., 0.)
    diag = nav.status()["near_obstacle_diag"][0]
    assert diag["eye_level_cluster"] == (kind != "low")
    assert diag["left_hit_xyxy_px"][0] - diag["right_hit_xyxy_px"][0] == 126
    if kind == "flash":
        assert not any(triggered) and not nav._near and not nav._avoid_osc_times
    elif kind == "persistent":
        assert not any(triggered[:3]) and any(triggered[3:])
    else:
        assert triggered[0]


def test_clear_side_pivot_does_not_lose_turn(sim):
    sim.tick(100.0)
    sim.nav._near = True
    sim.nav._clearance = (0.52, 2.0, 0.42)
    pivots = 0
    for i in range(1, 22):
        sim.tick(100.0 + 0.10 * i)
        pivots += int(bool(sim.nav._last_step.get("avoid_pivot")))
        assert sim.svc.osc.log[-1] == (0.0, 0.0)
    assert pivots > 0
    allowed = [p for name, p in sim.turns if name == "turn" and p.get("correction_deg")]
    assert allowed, (pivots, len(sim.turns), "只收到停止指令，未收到转向")


def make_bridge(clock, contacts=(0, 0, 1, 1)):
    # 本地构造一段 2 秒的合法动作。全程不调用模型服务。
    eye = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]

    class Client:
        seq = 0

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": False}

        def step(self, payload, timeout_s=None):
            self.seq += 1
            pose = {
                "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
                "root_positions": [[0., .96, .06 * i] for i in range(40)],
                "root_heading": [0.] * 40, "foot_contacts": [list(contacts) for _ in range(40)],
            }
            return {"ok": True, "seq": self.seq, "fps": 20., "frames": 40, "generation_ms": 300, "pose": pose}

    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False), BodyProfile(), SafetyConfig(),
        client=Client(), clock=lambda: clock[0],
        context_provider=lambda: MotionContext(v_fwd_mps=1.2, nav_mode="walking", navigation=True),
    )
    assert bridge.step_once_for_test() and bridge.latest_frame() is not None
    return bridge


@pytest.mark.parametrize("contacts", [None, (0, 0, 0, 0), (1, 1, 1, 1), (1, 1, 0, 0)])
@pytest.mark.parametrize("takeover", [False, True])
def test_hard_stop_during_liftoff_lands_on_calibrated_floor(contacts, takeover):
    from neko_anyadance_body.backend.ardy_footwork import sole_height
    clock = [100.]
    b = make_bridge(clock)
    c = b._current_chunk
    c.goal_id = 4
    c.contacts_reliable = contacts is not None
    c.foot_contacts = (contacts,) * len(c.frames) if contacts else None
    # 逼近换脚时急停，制动末帧比当前画面高，甚至可能双脚接触标记同时为真。
    for i, f in enumerate(c.frames):
        for name, h in (("left_foot", .08), ("right_foot", 0. if i <= 10 else .07)):
            x, _, z = f.devices[name].position
            f.devices[name].position = x, .26 + h, z
        if i > 10:
            x, y, z = f.devices["hip"].position
            f.devices["hip"].position = x, y + .06, z
    clock[0] = 100.5
    before = b.latest_frame()
    if takeover:
        b.notify_turn_takeover()
    b.notify_hard_stop(keep_turning=takeover)
    for i in range(61):
        clock[0] = 100.5 + i / 120.
        f = b.latest_frame()
        assert b.sample_root_velocity()[:2] == (0., 0.)
        assert abs(sole_height(f, "right_foot", b.retargeter)) < .002
        assert f.devices["hip"].position[1] <= before.devices["hip"].position[1] + .005
        if i >= 24:
            assert abs(sole_height(f, "left_foot", b.retargeter)) < .002
    b.notify_locomotion_resumed(goal_id=4)
    assert b._hard_stop_brake is None
    assert b.latest_frame().devices["left_foot"].position == pytest.approx(f.devices["left_foot"].position)


@pytest.mark.parametrize("kind", ["walking", "turning"])
def test_exhausted_stride_lands_before_late_walk_blends_from_actual_pose(kind):
    from neko_anyadance_body.backend.ardy_footwork import sole_height
    clock = [100.]
    b = make_bridge(clock)
    c = b._current_chunk
    c.regime = kind
    c.frames[-1].devices["left_foot"].position = (-.09, .36, .1)
    clock[0] += c.duration_s
    assert sole_height(b.latest_frame(), "left_foot", b.retargeter) > .09
    clock[0] += .10
    assert .01 < sole_height(b.latest_frame(), "left_foot", b.retargeter) < .09
    clock[0] += .13
    landed = b.latest_frame()
    assert abs(sole_height(landed, "left_foot", b.retargeter)) < .002
    assert not b.sample_motion().chunk_valid
    b._next_chunk = replace(c, seq=2, started_at=None, seamless_seam=True, underrun_landing=None)
    assert b.latest_frame().devices["left_foot"].position == pytest.approx(landed.devices["left_foot"].position)
    assert b.sample_root_velocity(lead_s=0.)[:2] == (0., 0.)


@pytest.mark.parametrize("explicit", [False, True])
def test_underrun_only_lands_ordinary_motion_and_does_not_extend_ttl(explicit):
    clock = [100.]
    b = make_bridge(clock)
    c = b._current_chunk
    c.explicit = explicit
    for name in ("left_foot", "right_foot"):
        x, _, z = c.frames[-1].devices[name].position
        c.frames[-1].devices[name].position = (x, .30, z)
    clock[0] += c.duration_s + .30
    landed = b.latest_frame()
    for name in ("left_foot", "right_foot"):
        assert landed.devices[name].position[1] == pytest.approx(.30 if explicit else .26)
        assert c.frames[-1].devices[name].position[1] == .30
    clock[0] += b.settings.stale_after_s
    assert b.latest_frame() is None


def test_prefetch_uses_recent_p95_by_motion_kind():
    b = make_bridge([100.])
    walk = replace(b._current_chunk, path_chase=True)
    turn = replace(walk, regime="turning", path_chase=False)
    show = replace(walk, explicit=True, path_chase=False)
    base = [b._prefetch_lead(c) for c in (walk, turn, show)]
    for dt in [.33] * 16 + [.83, .84, .34, .33]:
        b._record_supply_time(turn, dt)
    assert b._prefetch_lead(turn) >= .9
    assert b._prefetch_lead(walk) == base[0]
    assert b._prefetch_lead(show) == base[2]
    for _ in range(40):
        b._record_supply_time(turn, .33)
    assert b._prefetch_lead(turn) <= .62
    for _ in range(10):
        b._record_supply_time(walk, 1.05)
    assert b._prefetch_lead(walk) > 1.1
    assert b._prefetch_lead(replace(walk, goal_approach=True)) <= .45


def test_held_pose_cannot_drive_during_prefetch_underrun(sim):
    b = sim.svc.ardy = make_bridge(sim.clock)
    del sim.svc._sample_ardy_motion_proposal
    assert sim.tick(100.).axis_vertical > 0
    end = 100. + b._current_chunk.duration_s
    sim.clock[0] = end - .11
    assert 0. < b.sample_root_velocity()[0] < .99
    sim.clock[0] = end
    held = b.latest_frame()
    assert held is not None
    for dt in (0., .1, .5, 1.49):
        sim.clock[0] = end + dt
        assert b.latest_frame() == held
        assert b.sample_root_velocity(lead_s=0.)[:2] == (0., 0.)
        assert not b.active_chunk_meta()["valid"]
        assert sim.tick(sim.clock[0]).axis_vertical == 0.
        assert sim.svc.osc.log[-1] == (0., 0.)


@pytest.mark.parametrize("delay", [2., 3.6])
def test_timed_walk_cannot_reissue_old_axes_after_playback_ends(sim, delay):
    svc = sim.svc
    b = svc.ardy = make_bridge(sim.clock)
    del svc._sample_ardy_motion_proposal
    assert svc.set_locomotion(.35, 0., 5000)[0]
    start = svc._locomotion_intent.created_at
    assert svc._step_ardy_vel_drive(now=start)
    assert svc.osc.log[-1][0] > 0.
    sim.clock[0] += delay
    b.latest_frame()
    assert not svc._step_ardy_vel_drive(now=start + delay)
    assert svc.osc.log[-1] == (0., 0.)
    assert svc._locomotion_intent is None


def test_late_continuation_starts_from_rest():
    clock = [100.]
    b = make_bridge(clock)
    cur = b._current_chunk
    clock[0] += cur.duration_s + .2
    assert b.latest_frame() is not None and not b.snapshot()["drive_valid"]
    b._next_chunk = replace(cur, seq=2, started_at=None, root_vels=[(.3, 0.)] * len(cur.frames))
    b.latest_frame()
    assert b.sample_motion(lead_s=0.).v_fwd_mps == 0.
    assert 0. < b.sample_motion().v_fwd_mps < .3
    clock[0] += .4
    assert b.sample_motion().v_fwd_mps == pytest.approx(.3)


def test_prefetch_failure_keeps_current_walk_until_its_end(sim, monkeypatch):
    b = sim.svc.ardy = make_bridge(sim.clock)
    del sim.svc._sample_ardy_motion_proposal
    assert sim.tick(100.).axis_vertical > 0.
    sim.clock[0] = 101.25

    def fail(*args, **kwargs):
        raise ConnectionError("预取失败")

    monkeypatch.setattr(b.client, "step", fail)
    assert not b.step_once_for_test()
    assert not b.snapshot()["service_ready"]
    assert b.latest_frame() is not None and sim.tick(101.25).axis_vertical > 0.
    assert sim.tick(102.).axis_vertical == 0.


def test_lookahead_matches_late_scheduler_tick_and_preserves_handoff():
    clock = [100.]
    b = make_bridge(clock)
    cur = b._current_chunk
    b._next_chunk = replace(
        cur, seq=2, started_at=None, cutover_at_elapsed_s=.8, start_offset_s=.1,
        root_vels=[(.02 * i, 0.) for i in range(40)], yaw_handoff_rad=.04,
    )
    clock[0] = 100.76
    predicted = b.sample_motion(lead_s=.06)
    assert predicted.chunk_seq == 2 and b._current_chunk is cur
    assert b._pending_yaw_handoff_rad == 0.
    clock[0] = 100.807
    assert b.latest_frame().yaw_handoff_rad == pytest.approx(.04)
    assert b.latest_frame().yaw_handoff_rad == 0.
    assert b.sample_motion(lead_s=.013).v_fwd_mps == pytest.approx(predicted.v_fwd_mps)


def test_prediction_and_playback_use_one_seam_and_one_path(sim):
    b = sim.svc.ardy = make_bridge(sim.clock)
    del sim.svc._sample_ardy_motion_proposal
    cur = b._current_chunk
    cur.goal_id, cur.path_id = 1, 7
    b._next_chunk = replace(
        cur, seq=2, started_at=None, path_id=8, path_chase=True, goal_approach=True,
        root_vels=[(.3, 0.)] * len(cur.frames), seamless_seam=False, start_offset_s=.1,
    )
    speeds = []
    for t in (101.88, 101.90, 101.94, 101.95, 101.96, 102.01, 102.25):
        sim.clock[0] = t
        assert b.latest_frame() is not None
        sample = sim.svc._sample_ardy_motion_proposal()
        speeds.append(sample.v_fwd_mps)
        if t >= 101.90:
            assert sample.chunk_seq == 2 and sample.chunk_path_id == 8
            assert sample.path_chase_active and sample.goal_approach_active
        if t < 101.95:
            assert b._current_chunk is cur
    assert speeds == sorted(speeds, reverse=True)
    assert speeds[-1] == pytest.approx(.3)
    assert max(a - b for a, b in zip(speeds, speeds[1:])) < .6


@pytest.mark.parametrize("invalid", [{"committed": False, "seq": 0}, {"committed": True, "seq": 0},
                                     {"session_id": "other"}])
def test_uncommitted_or_foreign_response_never_plays(sim, monkeypatch, invalid):
    b = make_bridge(sim.clock)
    b.reset()
    step = b.client.step
    monkeypatch.setattr(b.client, "step", lambda *a, **kw: {**step(*a, **kw), **invalid})
    assert not b.step_once_for_test()
    assert b.latest_frame() is None and b._server_head_seq == 0
    assert b._next_chunk is None and b._pending_reset


def test_stale_ardy_must_not_launch_new_movement(sim):
    b = sim.svc.ardy = make_bridge(sim.clock)
    del sim.svc._sample_ardy_motion_proposal
    sim.tick(100.0)
    first = sim.svc.osc.log[-1]
    assert first[0] > 0.0
    sim.clock[0] = 100.0 + b._current_chunk.duration_s + b.settings.stale_after_s + 0.05
    assert b.sample_root_velocity()[2:] == ("stale", False)
    d = sim.tick(sim.clock[0])
    assert sim.svc.osc.log[-1] == (0.0, 0.0), (first, sim.svc.osc.log[-1], d.approved_v_fwd_mps)
    # 调度器随后读取过期帧，桥接状态也变为 stale。此时仍不能退回开环推杆。
    assert b.latest_frame() is None and not b.is_active()
    assert sim.tick(sim.clock[0] + 0.02).axis_vertical == 0.0
    assert sim.svc._ardy_awaiting_walk_start()
    # 主动关闭模型依旧允许正常的无模型导航。
    b.set_enabled(False)
    assert sim.tick(sim.clock[0] + 0.02).axis_vertical > 0.0


@pytest.mark.parametrize("method", ["sample_motion", "_timeline_locked"])
def test_no_open_loop_drive_on_sampling_error(sim, monkeypatch, method):
    b = sim.svc.ardy = make_bridge(sim.clock)
    del sim.svc._sample_ardy_motion_proposal
    assert sim.tick(100.0).axis_vertical > 0.0

    def fail(*args, **kwargs):
        raise TimeoutError("本地采样超时")

    with monkeypatch.context() as ctx:
        ctx.setattr(b, method, fail)
        assert sim.tick(100.02).axis_vertical == 0.0
        assert sim.svc.osc.log[-1] == (0.0, 0.0)
    assert sim.tick(100.04).axis_vertical > 0.0


@pytest.mark.parametrize("condition", ["open", "near", "cancel"])
def test_control_cases(sim, condition):
    """对照组验证前进、同目标近障、硬取消，避免把全部故障归咎于输出替身。"""
    sim.svc.ardy = make_bridge(sim.clock)
    del sim.svc._sample_ardy_motion_proposal
    sim.tick(100.0)
    assert sim.svc.osc.log[-1][0] > 0
    if condition == "cancel":
        assert sim.svc.navmesh_cancel(soft=False)["ok"]
        assert sim.svc._unified_nav_snapshot is None
    elif condition == "near":
        sim.nav._near = True
        sim.nav._clearance = (0.45, 2.5, 2.5)
    sim.clock[0] = 100.02
    sim.svc._step_unified_locomotion(now_perf=sim.clock[0])
    if condition == "open":
        assert sim.svc.osc.log[-1][0] > 0
    else:
        assert sim.svc.osc.log[-1] == (0.0, 0.0)


def test_cancel_releases_unified_control(sim):
    sim.svc.ardy = make_bridge(sim.clock)
    del sim.svc._sample_ardy_motion_proposal
    sim.tick(100.0)
    assert sim.svc.navmesh_cancel(soft=True)["ok"]
    assert sim.nav.locomotion_snapshot() is None
    assert sim.svc.osc.log[-1] == (0.0, 0.0)
    assert sim.svc._locomotion_decel_tail is None
    stop_log = list(sim.svc.osc.log)
    for t in (100.02, 100.20, 100.42, 101.0):
        sim.clock[0] = t
        sim.svc._step_unified_locomotion(now_perf=t)
    assert sim.svc._unified_nav_snapshot is None, "取消一秒后，已失效的控制器仍持有旧目标"
    assert sim.svc.osc.log == stop_log


@pytest.mark.parametrize("change", ["direct", "soft", "hard"])
def test_new_goal_waits_for_fresh_walk_even_without_waypoints(sim, change):
    # 模型没有路点能力，旧步态没有目标编号。不能让它在切到同方向的新目标后继续驱动。
    b = sim.svc.ardy = make_bridge(sim.clock)
    del sim.svc._sample_ardy_motion_proposal
    assert sim.tick(100.).axis_vertical > 0.
    assert b.active_chunk_meta()["goal_id"] == 0
    if change != "direct":
        assert sim.svc.navmesh_cancel(soft=change == "soft")["ok"]
    assert sim.svc.navmesh_goto(1.65, 0.)["ok"]
    sim.nav.session.follower = PathFollower([(0., 0.), (1.65, 0.)])
    d = sim.tick(100.1)
    assert d.goal_id == 2
    assert d.axis_vertical == d.axis_horizontal == 0.
    assert b.latest_frame() is not None
    assert not b.active_chunk_meta()["valid"]
    assert b.step_once_for_test()
    assert b.client.seq == 2
    for i in range(1, 11):
        sim.clock[0] = 100.1 + .05 * i
        assert b.latest_frame() is not None
        d = sim.tick(sim.clock[0])
        if d.axis_vertical > 0.:
            assert b._current_chunk.seq == 2
            break
    else:
        pytest.fail("新步态未及时恢复前进")


def test_same_goal_replanning_preserves_compatible_walk(sim):
    b = sim.svc.ardy = make_bridge(sim.clock)
    del sim.svc._sample_ardy_motion_proposal
    assert sim.tick(100.).axis_vertical > 0.
    sim.nav.session.follower = PathFollower([(0., 0.), (1., 0.), (2., 0.)])
    assert sim.tick(100.1).axis_vertical > 0.
    assert b.active_chunk_meta()["valid"]
    assert b.client.seq == 1


def test_retired_curve_cannot_steer_or_shorten_next_goal():
    clock = [100.]
    b = make_bridge(clock)
    cur = b._current_chunk
    cur.path_chase = True
    cur.frame_anchors = [(math.radians(i * 2.), (0., 0.)) for i in range(40)]
    b._last_emitted_align_theta = 0.
    clock[0] += .1
    assert math.degrees(b.latest_frame().yaw_handoff_rad) == pytest.approx(4.)
    b.notify_locomotion_stopped(clear_style=True)
    clock[0] += .2
    assert b.latest_frame().yaw_handoff_rad == 0.
    assert not b.is_path_chase_active()
    assert b.sample_root_velocity()[:2] == (0., 0.)
    assert b.sample_root_yaw_delta()[0] == 0.
    target = {"remaining_m": 2., "points_local": ((0., 0.), (2., 0.)), "goal_local": (2., 0.)}
    projected, speed = ardy_bridge.project_path_target_for_branch(target, cur, .3, .7)
    assert projected == target and speed == 0.


def test_retired_turn_is_not_used_to_predict_new_turn():
    b = make_bridge([100.])
    cur = b._current_chunk
    cur.regime = "turning"
    cur.frame_anchors = [(math.radians(i * 2.), (0., 0.)) for i in range(40)]
    assert b.sample_upcoming_turn_yaw()[0] > 0.
    b.notify_locomotion_stopped(clear_style=True)
    assert b.sample_root_yaw_delta()[0] == 0.
    assert b.sample_upcoming_turn_yaw() == (0., False)


def test_waypoint_prediction_respects_explicit_zero_scales(monkeypatch):
    clock = [100.]
    b = make_bridge(clock)
    cur = b._current_chunk
    cur.path_chase, cur.goal_id, cur.path_id = True, 4, 1
    cur.frame_anchors = [(math.radians(i * 2.), (0., 0.)) for i in range(40)]
    b._path_waypoints_supported = True
    clock[0] += .5
    target = {
        "goal_id": 4, "path_id": 2, "points_local": ((0., 0.), (1., 0.), (1.85, 0.)),
        "goal_local": (1.85, 0.), "goal_xy_m": (1.85, 0.), "remaining_m": 1.85,
        "reaches_goal": True, "cruise_speed_mps": 1.2, "approved_vel_scale": 0., "approved_yaw_scale": 0.,
    }
    b._context_provider = lambda: MotionContext(
        v_fwd_mps=1.2, nav_mode="walking", navigation=True, path_target=target,
    )
    inputs = []
    build = ardy_bridge.build_chase_waypoints_local

    def capture(projected, **kwargs):
        inputs.append((projected, kwargs["cur_speed_mps"]))
        return build(projected, **kwargs)

    monkeypatch.setattr(ardy_bridge, "build_chase_waypoints_local", capture)
    assert b.step_once_for_test()
    projected, speed = inputs[0]
    assert projected["goal_local"] == pytest.approx((1.85, 0.))
    assert projected["remaining_m"] == pytest.approx(1.85)
    assert speed == 0.


def test_switch_during_ardy_sampling(sim):
    sim.tick(100.0)

    def switch(**kwargs):
        assert sim.svc.navmesh_goto(0., 1.)["ok"]
        return ArdyMotionSample(active=True, regime="walking", v_fwd_mps=1.2, chunk_goal_id=1)

    sim.svc._sample_ardy_motion_proposal = switch
    assert not sim.svc._step_unified_locomotion(100.02)
    assert sim.svc._unified_nav_snapshot is None
    assert sim.svc.osc.log[-1] == (0.0, 0.0)


def test_first_callback_failure_clears_axes(sim):
    def fail_after_output(snap):
        sim.svc._on_navmesh_control_snapshot(snap)
        raise RuntimeError("首次交接在发出运动指令后失败")

    sim.nav._unified_control_cb = fail_after_output
    sim.tick(100.0)
    assert sim.svc.osc.log[0][0] > 0
    assert sim.svc.osc.log[-1] == (0.0, 0.0)
    assert sim.svc._unified_nav_snapshot is None


def test_safety_read_error_halts_until_fresh_sample(sim, monkeypatch):
    def fail():
        raise TimeoutError("读取安全信息失败")

    assert sim.tick(100.0).axis_vertical > 0
    with monkeypatch.context() as ctx:
        ctx.setattr(sim.nav, "locomotion_snapshot", fail)
        sim.svc._step_unified_locomotion(100.02)
        assert sim.svc.osc.log[-1] == (0.0, 0.0)
        assert sim.turns[-1] == ("turn", {"halt": True})
        assert sim.svc._locomotion_controller._last_decision.hard_stop
        assert sim.svc._navmesh_safety_fault == "locomotion_snapshot_error:TimeoutError"
    assert sim.tick(100.1).axis_vertical > 0
    assert sim.svc._navmesh_safety_fault is None


@pytest.mark.parametrize("stale", ["pose_stale", "stereo_stale"])
def test_fresh_sensor_cannot_reauthorize_stale_snapshot(sim, stale):
    assert sim.tick(100.0).axis_vertical > 0
    sim.nav._locomotion_snapshot = replace(sim.nav._locomotion_snapshot, **{stale: True})
    sim.svc._step_unified_locomotion(100.02)
    assert sim.svc.osc.log[-1] == (0.0, 0.0)
    assert sim.tick(100.1).axis_vertical > 0


def test_explore_takes_over_without_late_unified_stop(sim):
    """goto 切入 explore 后由统一运动控制器无缝接管（不退回旧版直写，也无残留旧目标急停）。"""
    sim.tick(100.0)
    prev_goal_id = sim.svc._unified_nav_snapshot.goal_id
    assert sim.svc.navmesh_explore()["ok"]
    sim.nav.session.follower = PathFollower([(0., 0.), (1., 0.)])
    legacy_calls = []
    sim.nav._send_move = lambda *args: legacy_calls.append(sim.svc._unified_nav_snapshot)
    sim.tick(100.1)
    assert legacy_calls == []
    snap = sim.svc._unified_nav_snapshot
    assert snap is not None and snap.mode == "explore" and snap.goal_kind == "explore"
    assert snap.goal_id != prev_goal_id
    assert sim.svc._step_unified_locomotion(100.12) is True
    # 真正非统一模式（如 goto_route / follow）切入时，仍必须在旧版推杆前完整交还控制权。
    sim.nav._nav_goal_kind = "route"
    ownership = []
    sim.nav._send_move = lambda *args: ownership.append(sim.svc._unified_nav_snapshot)
    sim.tick(100.2)
    assert ownership == [None]
    assert sim.svc.osc.log[-1] == (0.0, 0.0)
    assert not sim.svc._step_unified_locomotion(101.)


@pytest.mark.parametrize("owner", ["follow_facing", "external_policy", "relocalizing"])
def test_handover_before_direct_turn_or_early_return(sim, owner):
    assert sim.tick(100.).axis_vertical > 0
    if owner == "follow_facing":
        sim.nav._players_provider = lambda: {"visible": [
            {"id": "p1", "tag": "p1", "xy_m": [0., 1.], "dist_m": 1., "bearing_deg": 90.},
        ]}
        assert sim.svc.navmesh_follow_player()["ok"]
    elif owner == "external_policy":
        sim.nav.drive_enabled = False
    else:
        sim.nav._respawn_reloc_pending = True
        sim.nav._respawn_reloc_since = 100.

    sim.nav._send_turn = lambda deg: sim.turns.append(("direct", deg))
    sim.tick(100.1)
    assert sim.nav._last_step["state"] == owner
    assert sim.svc._unified_nav_snapshot is None
    assert sim.svc.osc.log[-1] == (0., 0.)
    assert sim.turns[0] == ("turn", {"halt": True})
    if owner != "external_policy":
        assert sim.turns[-1][0] == "direct"
    after = list(sim.turns)
    assert not sim.svc._step_unified_locomotion(100.12)
    assert sim.turns == after


@pytest.mark.parametrize("fault", [
    {"steep_drop": True}, {"drive_enabled": False}, {"pose_stale": True},
    {"stereo_stale": True}, {"drive_block": "dashboard_visible"}, {"falling": True},
    {"safety_read_error": "read_failed"}, {"airborne": True}, {"grounded": False},
    {"near_obstacle": False, "state": "stalled_scan", "grounded": False},
    {"near_obstacle": False, "stop_reason": "respawn_relocalizing"},
    {"valid_until_s": 99.9}, {"reason": "heading_error"},
])
def test_recovery_cannot_bypass_safety(fault):
    s = NavLocomotionSnapshot(
        snapshot_at_s=100., valid_until_s=100.4, running=True, goal_id=1, goal_kind="goto",
        mode="goto", state="turning", reason="local_obstacle_turn", near_obstacle=True,
        requested_turn_rate_rps=1., avoid_turn_rate_rps=1., lookahead_err_rad=1.,
        pose_at_s=100., pose_theta_rad=0., pose_stale=False, stereo_stale=False,
        grounded=True, turning_in_place=True,
    )
    ctrl = LocomotionController()
    ardy = ArdyMotionSample(active=True, regime="turning", yaw_delta_rad=.08)
    fb, heading = MotionFeedbackSample(), SchedulerHeadingSample()
    assert ctrl.step(s, ardy, fb, heading, now_s=100.).turn_correction_deg > 0
    stopped = ctrl.step(replace(s, **fault), ardy, fb, heading, now_s=100.02)
    assert stopped.halt_turn and stopped.turn_correction_deg == 0
    assert stopped.axis_vertical == stopped.axis_horizontal == 0


def test_recovery_respects_latest_grounded_feedback(sim):
    sim.nav._near = True
    sim.nav._clearance = (0.52, 2., .42)
    sim.svc._sample_motion_feedback_perf = lambda *a: MotionFeedbackSample(available=True, grounded=False)
    sim.svc._sample_ardy_motion_proposal = lambda **kw: ArdyMotionSample(
        active=True, regime="turning", yaw_delta_rad=math.radians(3.0),
    )
    d = sim.tick(100.)
    assert d.halt_turn and d.axis_vertical == d.axis_horizontal == 0.
    assert sim.turns[-1] == ("turn", {"halt": True})


@pytest.mark.parametrize("sign", [-1., 1.])
def test_pivot_direction_reaches_ardy_and_scheduler(sim, sign):
    sim.nav._near = True
    sim.nav._clearance = (0.52, 2., .42) if sign > 0 else (0.52, .42, 2.)
    now = time.perf_counter()
    sim.svc._sample_ardy_motion_proposal = lambda **kwargs: ArdyMotionSample(
        active=True, regime="turning", yaw_delta_rad=sign * math.radians(3.0),
    )
    d = sim.tick(now)
    ctx = sim.svc._ardy_motion_context()
    assert d.phase == "recovery_turn" and d.axis_vertical == d.axis_horizontal == 0.
    assert ctx.nav_mode == "turning" and ctx.yaw_rate_rps * sign > 0.
    assert sim.turns[-1][1]["correction_deg"] == pytest.approx(sign * 3.)


@pytest.mark.parametrize("pending, speed", [(3., 30.), (3., 95.), (55., 95.), (-55., 95.)])
def test_pivot_replaces_only_mismatched_pending_turn(sim, pending, speed):
    sim.nav._near = True
    sim.nav._clearance = (0.52, 2., .42)
    sim.svc._sample_ardy_motion_proposal = lambda **kw: ArdyMotionSample(
        active=True, regime="turning", yaw_delta_rad=math.radians(3.),
    )
    sim.svc.scheduler.snapshot = lambda: {"heading": {
        "yaw_deg": 359., "target_yaw_deg": (359. + pending) % 360., "turning": True,
        "turn_speed_dps": speed,
    }}
    d = sim.tick(100.)
    assert not d.halt_turn and d.axis_vertical == d.axis_horizontal == 0.
    if pending == 3. and speed == 30.:
        assert not sim.turns
    else:
        assert sim.turns[-1][1]["correction_deg"] == pytest.approx(3.)
        assert sim.turns[-1][1]["speed_dps"] == pytest.approx(30.)


@pytest.mark.parametrize("rate", [-30., -12., 12., 30.])
def test_recovery_follows_ardy_speed_through_real_scheduler(sim, rate):
    # 10 Hz 导航、50 Hz 控制和 60 Hz 调度共用模拟时钟。直接推进调度器，不启动网络线程。
    transport = FakeTransport()
    scheduler = BodyScheduler(sim.svc.config, transport=transport)
    start_deg = 359. if rate > 0. else 1.
    scheduler._yaw_rad = math.radians(start_deg)
    scheduler._yaw_last_tick = 100.
    scheduler._apply_turn_command({"correction_deg": rate * .1, "speed_dps": 95.})

    def submit(kind, data):
        assert kind == "turn"
        scheduler._apply_turn_command(data)
        return {"accepted": True}

    sim.svc.scheduler = SimpleNamespace(
        submit=submit, snapshot=lambda: {"heading": scheduler._heading_snapshot()},
    )
    sim.nav._near = True
    sim.nav._clearance = (0.52, 2., .42) if rate > 0. else (0.52, .42, 2.)
    sim.svc._sample_ardy_motion_proposal = lambda **kw: ArdyMotionSample(
        active=True, regime="turning", yaw_delta_rad=math.radians(rate * .1),
    )
    for i in range(300):
        now = sim.clock[0] = 100. + i / 300.
        if i % 30 == 0:
            sim.tick(now)
        elif i % 6 == 0:
            sim.svc._step_unified_locomotion(now)
        if (i + 1) % 5 == 0:
            scheduler._advance_yaw(100. + (i + 1) / 300.)
    assert math.degrees(scheduler._yaw_rad) - start_deg == pytest.approx(rate)
    assert not any(x or y for x, y in sim.svc.osc.log)
    sim.nav._floor_safe = (False, 0, 1, True)
    sim.svc._step_unified_locomotion(101.)
    scheduler._advance_yaw(101.5)
    assert math.degrees(scheduler._yaw_rad) - start_deg == pytest.approx(rate)
    assert transport.count() == 0


def test_arrival_requires_uninterrupted_settle():
    c = LocomotionController(mode="unified")
    # 第 0 个样本和第 12 个样本是静止着地的，中间 11 个样本明确不满足到达条件。
    for i in range(24):
        t = 100.0 + i * .02
        interrupted = 1 <= i <= 11
        s = NavLocomotionSnapshot(
            snapshot_at_s=t, valid_until_s=t+.40, running=True, goal_id=1, goal_kind="goto",
            mode="goto", state="arriving", in_goal_tol=True, direct_goal_dist_m=.23, pose_at_s=t,
            pose_theta_rad=0., pose_xy_m=(.23, 0.), grounded=not interrupted, pose_stale=False,
            stereo_stale=interrupted, airborne=interrupted,
        )
        f = MotionFeedbackSample(available=True, grounded=not interrupted,
                                 horizontal_speed_mps=.8 if interrupted else 0.)
        d = c.step(s, ArdyMotionSample(), f, SchedulerHeadingSample(), now_s=t)
        if i < 22:
            assert not d.arrival_confirmed, (i, t, d.phase, "停稳的保持时间不应跨越中断")
    assert d.arrival_confirmed


def test_hard_stop_respects_reliable_double_support():
    clock = [100.]
    b = make_bridge(clock, (1, 1, 1, 1))
    chunk = b._current_chunk
    assert chunk.contacts_reliable
    for frame in chunk.frames:
        for name, h in (("left_foot", .357), ("right_foot", .278)):
            x, _, z = frame.devices[name].position
            frame.devices[name].position = x, h, z
    clock[0] = 100.5
    b.notify_hard_stop()
    clock[0] = 100.7
    fr = b.latest_frame()
    assert fr.devices["left_foot"].position[1] == pytest.approx(.357, abs=.002)


def test_real_near_obstacle_turn_not_vetoed_for_entire_sequence():
    f = _load_replay_fixture()["forward_avoid_stop"]
    c = LocomotionController(mode="unified")
    outputs, angles, timestamps = [], [], []
    for row in f["samples"]:
        st = row["last_step"]
        if st["reason"] != "local_obstacle_turn" or not row["near_obstacle"]["stop"]:
            continue
        x, y = row["pose_xy_m"]
        tx, ty = f["goal_xy_m"]
        t, h = row["t"], row["pose_theta_rad"]
        s = NavLocomotionSnapshot(
            snapshot_at_s=t, valid_until_s=t+.4, running=True, goal_id=1, goal_kind="goto",
            mode="goto", state=st["state"], reason=st["reason"], near_obstacle=True,
            requested_turn_rate_rps=st["turn_rate"], avoid_turn_rate_rps=st["turn_rate"],
            clearance_m=tuple(st["clearance_m"]), lookahead_err_rad=wrap_rad(math.atan2(ty-y, tx-x)-h),
            turning_in_place=True, direct_goal_dist_m=math.hypot(tx-x, ty-y),
            pose_theta_rad=h, pose_xy_m=(x, y), pose_at_s=t, grounded=True,
            pose_stale=False, stereo_stale=False,
        )
        # 有效动作建议是合成输入，只检验近障否决是否屏蔽全部转身，不预测实机轨迹。
        d = c.step(s, ArdyMotionSample(active=True, regime="turning", yaw_delta_rad=math.radians(5)),
                   MotionFeedbackSample(available=True, grounded=True, horizontal_speed_mps=0.),
                   SchedulerHeadingSample(), now_s=t)
        assert d.axis_vertical == 0.0 and d.axis_horizontal == 0.0
        outputs.append(d.halt_turn)
        angles.append(h)
        timestamps.append(t)
    assert len(outputs) == 21
    assert not any(outputs), (timestamps[0], timestamps[-1], sum(outputs), round(math.degrees(angles[-1]-angles[0]), 1))

@pytest.mark.parametrize("kind", ["route", "landmark"])
def test_idle_alignment_releases_nav_lock_before_turn(sim, kind):
    """模拟速度线程持锁读安全快照；锁反序时用超时退出，避免挂死测试进程。"""
    svc, nav = sim.svc, sim.nav
    nav.session.cancel()
    nav._last_step = {"state": "arrived"}
    if kind == "route":
        nav._route_look_at = {"xy_world": (0., 2.)}
    else:
        nav._active_landmark = {"state": "approaching", "entity_xy_world": (0., 2.), "label": "门"}
    held, turning = threading.Event(), threading.Event()

    def safety():
        with svc._vel_drive_lock:
            held.set()
            assert turning.wait(1)
            nav.motion_safety_snapshot()

    def turn(deg):
        turning.set()
        assert svc._vel_drive_lock.acquire(timeout=1)
        svc._vel_drive_lock.release()

    nav._send_turn = turn
    with ThreadPoolExecutor(max_workers=1) as pool:
        check = pool.submit(safety)
        assert held.wait(1)
        sim.tick(100.)
        check.result(timeout=1)
    assert nav._last_step["state"] == "align_" + kind


@pytest.mark.parametrize("terminal", ["confirm_goal_arrived", "abort_goal_unconfirmed", "report_turn_no_progress"])
def test_terminal_invalidates_plan_once_and_serializes_replacement(sim, terminal):
    nav = sim.nav
    goal, version = nav._nav_goal_id, nav._avoid_reset_gen
    callback = getattr(nav, terminal)
    args = (goal, "timeout") if terminal == "abort_goal_unconfirmed" else (goal,)
    entered, release = threading.Event(), threading.Event()
    emit = nav._emit_nav_event

    def paused_emit(*a, **kw):
        entered.set()
        assert release.wait(2)
        return emit(*a, **kw)

    nav._emit_nav_event = paused_emit
    with ThreadPoolExecutor(max_workers=2) as pool:
        completion = pool.submit(callback, *args)
        assert entered.wait(1)
        assert nav._avoid_reset_gen == version + 1
        replacement = pool.submit(nav.goto, 1., 0.)
        try:
            assert nav._cancel_pending.wait(1)
            assert not replacement.done()
        finally:
            release.set()
        assert completion.result(timeout=1)
        assert replacement.result(timeout=1)["ok"]
    assert not callback(*args)
    assert nav._avoid_reset_gen == version + 2
    assert nav._nav_goal_id > goal
    nav._send_move = lambda *_: pytest.fail("已失效的旧计划仍发步")
    assert not nav._send_safe_forward(0.5, planned=SimpleNamespace(goal_id=goal))

def test_stop_after_navigation_prewarm_before_osc(sim):
    svc = sim.svc
    svc._ardy_vel_drive_enabled = False
    svc._should_anticipate_locomotion_start = lambda *_: True
    svc._anticipate_locomotion_start = lambda *a, **kw: True

    def stop_before_send():
        svc.stop_movement()
        return False, None, None

    svc._navmesh_safety_check = stop_before_send
    assert not svc.set_locomotion(0.5, 0., 200, navigation=True)[0]
    assert svc.osc.log and all(axes == (0., 0.) for axes in svc.osc.log)

def test_http_turn_address_stays_on_request_thread(sim):
    svc = sim.svc
    barrier = threading.Barrier(2)

    def request(address):
        svc._http_client_addr = address
        barrier.wait(timeout=2)
        return svc._http_client_addr

    with ThreadPoolExecutor(max_workers=2) as workers:
        assert list(workers.map(request, ["a", "b"])) == ["a", "b"]
    assert svc._http_client_addr is None
