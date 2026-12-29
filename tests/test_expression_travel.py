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

    def play(dx, dz, prompt="A person wanders along the arc, then turns back."):
        def generate(*args, **kwargs):
            result = original(*args, **kwargs)
            for i, pos in enumerate(result["pose"]["root_positions"]):
                pos[0], pos[2] = dx*i/39, dz*i/39
            return result
        client.step = generate
        accepted = svc.ardy_set_prompt(prompt, duration_s=4.5)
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
    assert svc._step_ardy_vel_drive()


@pytest.mark.parametrize("operation", ["clear", "replace", "reset"])
def test_prompt_change_releases_old_axes_immediately(scene, operation):
    svc, play = scene
    assert play(0., 1.4)
    if operation == "reset":
        svc.ardy_reset()
    else:
        svc.ardy_set_prompt(None if operation == "clear" else "A person bows.")
    assert not svc.osc.axes
    assert svc._vel_drive_last_axes == (0., 0.)
    assert svc._expression_block is None
    svc._step_ardy_vel_drive()
    assert not svc.osc.axes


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


@pytest.fixture
def free_nav():
    import threading
    from neko_anyadance_body.backend.nav_grid import FREE, GridMeta, NavGrid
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
    return nav


def test_walked_center_allows_unobserved_ground_but_never_obstacles(free_nav):
    from neko_anyadance_body.backend.nav_grid import FREE, OCC, UNK
    nav = free_nav
    grid = nav.session.ng
    start, middle = (0., 0.), (.4, 0.)
    line = [np.array([(-.2, 0.), (1., 0.)])]
    def check():
        return nav.expression_path_limit([(.8, 0.)])[1]

    grid.grid[grid.to_cell(start)] = grid.grid[grid.to_cell(middle)] = UNK
    grid.build(radius_m=.15)
    assert check() == "start_not_free"
    grid.build(radius_m=.15, walked=line)
    assert grid.classify(start) == grid.classify(middle) == "free_center"
    assert check() is None
    nav._near = True
    assert check() == "front_obstacle"
    nav._near = False
    grid.grid[grid.to_cell(start)] = OCC
    grid.build(radius_m=.15, walked=line)
    assert check() == "start_not_free"
    grid.grid[grid.to_cell(start)] = FREE
    grid.grid[grid.to_cell(middle)] = OCC
    grid.build(radius_m=.15, walked=line)
    assert check() == "corridor_blocked"
    grid.grid[grid.to_cell(middle)] = UNK
    grid.build(radius_m=.15)
    assert check() == "corridor_blocked"


def test_direction_and_guards(free_nav):
    from neko_anyadance_body.backend.nav_grid import OCC
    nav = free_nav
    grid = nav.session.ng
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


def test_block_mid_wave_preserves_hand_and_finishes_brake(scene):
    svc, play = scene
    assert play(0, 1.4, "A person walks forward slowly while waving their right hand.")
    b = svc.ardy
    svc.navmesh.expression_motion_block = lambda f, r: "corridor_blocked"
    svc._step_ardy_vel_drive()
    assert not svc.osc.axes
    assert b.step_once_for_test()
    payload = b.client.calls[-1]
    assert "waving their right hand" in payload["prompt"] and "walk" not in payload["prompt"]
    assert payload["v_fwd_mps"] == payload["v_right_mps"] == payload["yaw_rate_rps"] == 0
    assert payload["constraint_mode"] == "waypoints"
    assert "wrist_targets" not in payload and payload["cfg_text"] == 2.0
    assert b.snapshot()["wrist_constraints"] is None
    assert b.snapshot()["settle_gesture_result"] == {"target": "wave_right", "hit": False}
    assert not svc._step_ardy_vel_drive() and not svc.osc.axes
    assert b._current_chunk.is_braking
    assert b._current_chunk.stabilize_mode == "expressive"
    count = len(b.client.calls)
    b.step_once_for_test()
    assert len(b.client.calls) == count


def test_block_mid_clap_keeps_model_rhythm(scene):
    svc, play = scene
    assert play(0, 1.4, "A person walks while clapping their hands.")
    b = svc.ardy
    assert b.client.calls[-1]["cfg_text"] == 2.0
    svc.navmesh.expression_motion_block = lambda f, r: "corridor_blocked"
    svc._step_ardy_vel_drive()
    assert not svc.osc.axes
    assert b.step_once_for_test()
    cmd = b.client.calls[-1]
    assert "clapping" in cmd["prompt"] and cmd["cfg_text"] == 2.0
    assert "wrist_targets" not in cmd
    assert b.snapshot()["settle_gesture_result"] == {"target": "clap", "hit": False}


def test_brake_uses_nearby_landing_and_same_history_frame(scene):
    from dataclasses import replace
    svc, play = scene
    assert play(0, 1.4)
    b = svc.ardy
    cur = b._current_chunk
    t = b._clock()
    landing = round((t - cur.started_at + .15) * cur.fps)
    for i, frame in enumerate(cur.frames):
        for key in ("left_foot", "right_foot"):
            foot = frame.devices[key]
            height = .1 if key == "left_foot" and i < landing else 0.
            frame.devices[key] = replace(foot, position=(0., height, 0.))
    svc.navmesh.expression_motion_block = lambda f, r: "corridor_blocked"
    svc._step_ardy_vel_drive()
    assert not svc.osc.axes
    assert .1 < cur.stop_span_s <= .18
    b._clock = lambda: t + .55
    assert b.latest_frame().devices["left_foot"].position[1] < .015
    assert b.step_once_for_test()
    assert b.client.calls[-1]["branch_frame"] == landing


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("stationary_hit", [True, False])
def test_stationary_wave_no_drive(scene, side, stationary_hit, monkeypatch):
    svc, play = scene
    b = svc.ardy
    from neko_anyadance_body.backend import ardy_bridge
    monkeypatch.setattr(ardy_bridge, "_gesture_hit", lambda *args: stationary_hit)
    def blocked(path):
        original = b.client.step
        def stationary(payload, **kwargs):
            result = original(payload, **kwargs)
            for pos in result["pose"]["root_positions"]:
                pos[2] = 0.
            return result
        b.client.step = stationary
        return 0., "front_obstacle"
    b._path_limit = blocked
    assert not play(0, 1.5, f"A person walks while waving their {side} hand.")
    assert f"waving their {side} hand" in b._current_chunk.prompt
    assert b.snapshot()["travel_plan"]["action"] == "stationary"
    assert b.snapshot()["travel_plan"]["path_retried"]
    assert b.snapshot()["gesture_result"]["retried"] == (not stationary_hit)
    assert len(b.client.calls) == (3 if stationary_hit else 4)
    assert b.client.calls[1]["v_fwd_mps"] > 0
    assert all(c["v_fwd_mps"] == c["v_right_mps"] == 0 for c in b.client.calls[2:])
    assert b.snapshot()["wrist_constraints"] is None
    assert all("wrist_targets" not in c and c["cfg_text"] == 2.0 for c in b.client.calls[1:])
    assert all(c["prompt"] == b._current_chunk.prompt for c in b.client.calls[2:])
    assert svc._expression_generation is None


def test_compound_retries_share_the_shortened_route(scene):
    svc, play = scene
    b = svc.ardy
    paths = []

    def limit(path):
        paths.append(path)
        return (1.1, "corridor_blocked") if len(paths) == 1 else (3., None)

    b._path_limit = limit
    assert play(0, 1.4, "A person walks forward while clapping their hands.")
    first, short, gesture = b.client.calls[1:]
    assert 0 < short["v_fwd_mps"] == gesture["v_fwd_mps"] < first["v_fwd_mps"]
    assert first["prompt"] == short["prompt"] == gesture["prompt"]
    assert all(c["cfg_text"] == 2.0 and "wrist_targets" not in c for c in b.client.calls[1:])
    assert len(paths) == 3
    assert b.snapshot()["gesture_result"]["retried"]
    assert b.snapshot()["travel_plan"]["path_retried"]


def test_gesture_retry_rechecks_route_and_cancels_unsafe_regeneration(scene):
    svc, play = scene
    b = svc.ardy
    checks = iter([(4., None), (0., "front_obstacle"), (0., "front_obstacle")])
    b._path_limit = lambda path: next(checks)
    # 模型最后一次无视零速路点继续向前走，应拒绝播放。
    assert not play(0, 1.4, "A person walks forward while pointing ahead with their right hand.")
    first, gesture, blocked = b.client.calls[1:]
    assert first["v_fwd_mps"] == gesture["v_fwd_mps"] > 0
    assert blocked["v_fwd_mps"] == blocked["v_right_mps"] == 0
    assert b.snapshot()["travel_plan"]["action"] == "cancel"
    assert b.snapshot()["gesture_result"]["retried"]
    assert not svc.osc.axes


def test_rejected_replan_never_reports_first_candidate_as_played(scene, monkeypatch):
    from neko_anyadance_body.backend import ardy_bridge
    svc, play = scene
    b = svc.ardy
    b._path_limit = lambda path: (0., "start_not_free")
    monkeypatch.setattr(ardy_bridge, "_gesture_hit", lambda *args: True)
    health = iter([(True, None, {}), (False, "hand_pos_jitter", {})])
    monkeypatch.setattr(ardy_bridge, "assess_chunk_health", lambda *args, **kwargs: next(health))
    assert not play(0, 1.4, "A person walks forward while waving their left hand.")
    snap = b.snapshot()
    assert snap["last_reject_reason"] == "hand_pos_jitter"
    assert snap["gesture_result"] is None and snap["gesture_playback"] == "cancelled"
    assert snap["travel_plan"]["action"] == "cancel"
    assert snap["explicit_prompt"] is None and not svc.osc.axes


@pytest.mark.parametrize("blocked", [True, False])
def test_side_retry_checks_map_and_reports_playback(scene, blocked):
    svc, play = scene
    b = svc.ardy
    paths = []
    def check(path):
        paths.append(path)
        if len(paths) == 1:
            return 0., "front_obstacle"
        return (0., "corridor_blocked") if blocked else (3., None)
    b._path_limit = check
    axes = play(1.4, 0, "A person takes two side steps to the left.")
    assert len(paths) == 2 and b.client.calls[-1]["v_right_mps"] < 0
    assert b.snapshot()["gesture_result"]["hit"]
    assert bool(axes) != blocked
    assert b.snapshot()["gesture_playback"] == ("cancelled" if blocked else "started")
    if axes:
        svc.navmesh.expression_motion_block = lambda f, r: "corridor_blocked"
        svc._step_ardy_vel_drive()
        assert b.snapshot()["gesture_playback"] == "interrupted"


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


def test_compound_shortened_replan_blocked_falls_back_to_stationary(scene, monkeypatch):
    """回归：复合步行首轮缩短步距后若仍遇走廊受阻，应兜底一次原地手势而非直接取消。"""
    from neko_anyadance_body.backend import ardy_bridge
    svc, play = scene
    b = svc.ardy
    monkeypatch.setattr(ardy_bridge, "_gesture_hit", lambda *args: True)

    calls = [0]
    def limit(path):
        calls[0] += 1
        if calls[0] == 1:
            return 1.35, "corridor_blocked"
        if calls[0] == 2:
            original = b.client.step
            def stay(payload, **kwargs):
                res = original(payload, **kwargs)
                for pos in res["pose"]["root_positions"]:
                    pos[0] = pos[2] = 0.0
                return res
            b.client.step = stay
            return 0.18, "corridor_blocked"
        return 0.0, "corridor_blocked"

    b._path_limit = limit
    assert not play(0, -1.4, "A person walks backward while clapping their hands.")
    first, short, stationary = b.client.calls[1:]
    assert first["v_fwd_mps"] < 0
    assert first["v_fwd_mps"] < short["v_fwd_mps"] < 0
    assert stationary["v_fwd_mps"] == stationary["v_right_mps"] == 0
    assert "clapping" in stationary["prompt"] and "walk" not in stationary["prompt"]
    assert all(c["cfg_text"] == 2.0 and "wrist_targets" not in c for c in (first, short, stationary))
    assert b.snapshot()["travel_plan"]["action"] == "stationary"
    assert b._current_chunk.travel_generation is None
    assert not svc.osc.axes


def test_sidestep_gesture_retry_allows_one_shortened_path_replan(scene, monkeypatch):
    """回归：纯侧移首段未命中手势重试后，若仍有安全步距空间，不得把未执行的路径重算直接取消。"""
    from neko_anyadance_body.backend import ardy_bridge
    svc, play = scene
    b = svc.ardy
    hits = iter([False, True, True])
    monkeypatch.setattr(ardy_bridge, "_gesture_hit", lambda *args: next(hits))

    checks = [0]
    def limit(path):
        checks[0] += 1
        if checks[0] == 1:
            original = b.client.step
            def shorter(payload, **kwargs):
                res = original(payload, **kwargs)
                for pos in res["pose"]["root_positions"]:
                    pos[0] *= 0.35
                return res
            b.client.step = shorter
            return 1.05, "corridor_blocked"
        return 3.0, None

    b._path_limit = limit
    axes = play(-1.4, 0, "A person takes two side steps to the right.")
    assert axes
    assert checks[0] == 2
    assert len(b.client.calls) == 4  # idle + initial(miss) + gesture_retry(blocked) + shortened(ok)
    assert b.client.calls[-1]["v_right_mps"] > 0
    assert b.snapshot()["travel_plan"]["path_retried"] is True
    assert b.snapshot()["gesture_playback"] == "started"
