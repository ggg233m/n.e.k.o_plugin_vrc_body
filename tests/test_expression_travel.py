"""表演根位移从生成、重定向到 OSC 的闭环回归，不连接真实玩家。"""
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_ardy_bridge import (
    ArdyMotionBridge, ArdyRuntimeSettings, BackendService, BodyProfile,
    SafetyConfig, _FakeArdyClient,
)
from neko_anyadance_body.backend import nav_online


class Axes:
    def __init__(self):
        self.axes = {}

    def set_axes(self, axes, ttl):
        assert 0 < ttl <= 0.15
        self.axes = axes

    def stop_axes(self, keys):
        self.axes = {}

    def snapshot(self, **kwargs):
        return {"active_axes": {k: {"remaining_ms": 100, "value": v} for k, v in self.axes.items()}}

    def motion_feedback(self, **kwargs):
        return {"available": True, "velocity_z": 1.0, "velocity_x": 0.0}


@pytest.fixture
def scene(tmp_path):
    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)
    now = [100.]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(ArdyRuntimeSettings(enabled=True), BodyProfile(), SafetyConfig(),
                              client=client, clock=lambda: now[0])
    svc.ardy = bridge
    svc.osc = Axes()
    svc.navmesh = SimpleNamespace(running=True, drive_enabled=True, expression_motion_block=lambda f, r: None)
    svc._navmesh_drive_block = lambda: None
    assert bridge.step_once_for_test()
    bridge.latest_frame()
    original = client.step

    def play(dx, dz):
        def generate(*args, **kwargs):
            result = original(*args, **kwargs)
            for i, pos in enumerate(result["pose"]["root_positions"]):
                pos[0], pos[2] = dx*i/39, dz*i/39
            return result
        client.step = generate
        accepted = svc.ardy_set_prompt("A person wanders along the arc, then turns back.", duration_s=4.5)
        assert accepted["accepted"]
        assert bridge.step_once_for_test()
        for _ in range(25):
            now[0] += 0.05
            bridge.latest_frame()
            svc._step_ardy_vel_drive()
        return svc.osc.axes
    return svc, play


@pytest.mark.parametrize("dx,dz,signs", [(0, 1.4, (1, 0)), (0, -1, (-1, 0)),
                                          (-1, 0, (0, 1)), (1, 1, (1, -1))])
def test_travel_and_stop(scene, dx, dz, signs):
    svc, play = scene
    axes = play(dx, dz)
    assert (np.sign(axes["move_vertical"]), np.sign(axes["move_horizontal"])) == signs
    assert svc._ardy_motion_context().v_fwd_mps == 0
    svc._clear_ardy_vel_drive_state(stop_osc=True)
    assert not svc._step_ardy_vel_drive()
    assert not svc.osc.axes


def test_sway_stays_in_roomscale(scene):
    svc, play = scene
    assert not play(.09, .06)


def test_disarmed(scene):
    svc, play = scene
    svc._navmesh_drive_block = lambda: "autonomy_not_armed"
    assert not play(0, 1.4)


def test_obstacle_cancels_without_restarting(scene):
    svc, play = scene
    assert play(0, 1.4)
    svc.navmesh.expression_motion_block = lambda f, r: "corridor_blocked"
    svc._step_ardy_vel_drive()
    assert not svc.osc.axes
    assert svc.ardy.snapshot()["explicit_prompt"] is None
    svc.navmesh.expression_motion_block = lambda f, r: None
    assert not svc._step_ardy_vel_drive()
    assert not svc.osc.axes


def test_direction_and_guards():
    import threading
    from neko_anyadance_body.backend.nav_grid import FREE, OCC, GridMeta, NavGrid
    grid = NavGrid(np.full((80, 80), FREE, dtype=np.uint8), GridMeta(.05, (-2., -2.), 1.))
    grid.build(radius_m=.15)
    nav = SimpleNamespace(
        running=True, drive_enabled=True, _moving=False, _drive_block_reason=lambda: None,
        _nav_lock=threading.Lock(), _state_lock=threading.Lock(), _route_look_at=None,
        session=SimpleNamespace(mode="idle", ng=grid), _stereo_at=10, _near=False,
        _floor_safe=(True, 200, 0, False), _dashboard_visible=False, _clock=lambda: 10.1,
        cfg=SimpleNamespace(stereo_stale_s=.5), _fall_active=False, _recovering=False,
        _est=lambda: {"state": "localized", "xy": (0, 0), "theta": 0},
    )
    nav.expression_path_limit = nav_online.OnlineNavigator.expression_path_limit.__get__(nav)
    check = nav_online.OnlineNavigator.expression_motion_block
    nav._near = True
    assert check(nav, 1, 0) == "front_obstacle"
    assert check(nav, -1, 0) is None
    assert check(nav, 0, 1) is None
    nav._near = False
    nav._floor_safe = (False, 2, 10, True)
    assert check(nav, 1, 0) == "front_drop"
    nav._floor_safe = (True, 200, 0, False)
    assert check(nav, 0, 1) is None
    nav.session.mode = "done"
    assert check(nav, 0, 1) is None
    grid.grid[grid.to_cell((0., -.45))] = OCC
    grid.build(radius_m=.15)
    assert check(nav, 0, 1) == "corridor_blocked"
    assert check(nav, 0, -1) is None
    # 两端都在开阔区，但中间折线碰障，不能只检查终点。
    length, reason = nav.expression_path_limit([(0., .46), (.8, 0.)])
    assert reason == "corridor_blocked" and 0 < length < .46
    nav._est = lambda: {"state": "localized", "xy": (0., -.35), "theta": 0}
    assert check(nav, 0, -1) is None
    assert check(nav, 0, 1) == "corridor_blocked"
    nav._stereo_at = 9
    assert check(nav, 0, 1) == "stereo_unavailable"
    nav.session.mode = "goto"
    assert check(nav, 0, 1) == "navigation_busy"


def test_switch_to_new_prompt_during_safety_check(scene):
    svc, play = scene
    assert play(0, 1.4)
    old = svc._expression_generation

    def switch(fwd, right):
        svc.ardy_set_prompt("A person bows.")
        return None

    svc.navmesh.expression_motion_block = switch
    svc._step_ardy_vel_drive()
    assert svc._expression_generation != old
    assert not svc.osc.axes
    svc.ardy.cancel_expression_travel(old)
    assert svc.ardy.snapshot()["explicit_prompt"] == "A person bows."


def test_no_motion_after_expiry(scene):
    svc, play = scene
    assert play(0, 1.4)
    svc.ardy._clock = lambda: 110.
    svc._step_ardy_vel_drive()
    assert not svc.osc.axes
    assert svc._expression_generation is None


def test_navigation_preempts_expression(scene):
    svc, play = scene
    assert play(0, 1.4)
    svc.navmesh.expression_motion_block = lambda f, r: "navigation_busy"
    svc._step_ardy_vel_drive()
    assert not svc.osc.axes
    assert svc._expression_generation is None
    assert svc._expression_block == "navigation_busy"


def test_whole_body_brake_and_branch(scene):
    from dataclasses import replace
    svc, play = scene
    assert play(0, 1.4)
    b = svc.ardy
    cur = b._current_chunk
    for i, frame in enumerate(cur.frames):
        for name in ("left_foot", "right_controller", "hip"):
            device = frame.devices[name]
            frame.devices[name] = replace(device, position=(i * .01, *device.position[1:]))
    t = b._clock()
    svc.navmesh.expression_motion_block = lambda f, r: "corridor_blocked"
    svc._step_ardy_vel_drive()
    assert not svc.osc.axes
    before = b.latest_frame().devices["hip"].position[0]
    b._clock = lambda: t + .45
    frame = b.latest_frame()
    x = frame.devices["hip"].position[0]
    assert 0 < x - before < .014
    assert x == frame.devices["left_foot"].position[0] == frame.devices["right_controller"].position[0]
    assert b.step_once_for_test()
    command = b.client.calls[-1]
    assert command["branch_seq"] == cur.seq
    assert command["branch_frame"] == round(x * 100)
    assert command["constraint_mode"] == "waypoints"
    assert command["v_fwd_mps"] == command["v_right_mps"] == 0
    assert b._blend_from_chunk is None


def test_unsafe_candidate_never_plays(scene):
    svc, play = scene
    b = svc.ardy
    b._path_limit = lambda path: (1.05, "corridor_blocked")
    # 假模型无视缩短步幅请求，第二次仍穿墙；不能播放任一危险候选。
    assert not play(0, 1.8)
    retry = b.client.calls[-1]
    assert retry["constraint_mode"] == "waypoints"
    assert retry["branch_seq"] == b.client.calls[-2]["branch_seq"]
    assert 0 < retry["v_fwd_mps"] < .4
    assert b._current_chunk.travel_generation is None
    assert b.snapshot()["travel_plan"]["action"] == "cancel"


def test_free_path_retains_full_motion(scene):
    svc, play = scene
    svc.ardy._path_limit = lambda path: (5., None)
    assert play(-1., 0.)
    assert svc.ardy.client.calls[-1]["constraint_mode"] == "free"


def test_cancel_during_prediction_drops_stale_generation(scene):
    svc, play = scene
    b = svc.ardy

    def cancel(path):
        svc._clear_ardy_vel_drive_state(stop_osc=True)
        return .8, "corridor_blocked"

    b._path_limit = cancel
    assert not play(0, 1.8)
    assert len(b.client.calls) == 2
    assert b._current_chunk.travel_generation is None
    assert b._next_chunk is None


def test_replan_with_real_history_and_shortened_stride(scene):
    svc, play = scene
    b = svc.ardy
    lengths = []

    def limit(path):
        lengths.append(np.linalg.norm(path[-1]))
        if len(lengths) == 1:
            original = b.client.step

            def shorter(payload, **kwargs):
                result = original(payload, **kwargs)
                for pos in result["pose"]["root_positions"]:
                    pos[2] *= .32
                return result

            b.client.step = shorter
        return (1.2, "corridor_blocked") if lengths[-1] > 1.2 else (lengths[-1], None)

    b._path_limit = limit
    assert play(0, 1.8)
    assert lengths[0] > 1.2 > lengths[1]
    assert b._current_chunk.seq == 3
    assert b.client.calls[-1]["constraint_mode"] == "waypoints"
    assert b.client.calls[-1]["branch_seq"] == b.client.calls[-2]["branch_seq"]
