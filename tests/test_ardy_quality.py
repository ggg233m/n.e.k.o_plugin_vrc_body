"""验证足部支撑、局部手腕修正、表演验收与生成时延隔离。"""
import numpy as np
import pytest

from tests.test_ardy_bridge import (
    ArdyMotionBridge, ArdyRuntimeSettings, BodyProfile, SafetyConfig, _FakeArdyClient,
    _ry, _make_fake_pose,
)
from neko_anyadance_body.backend import ardy_bridge
from neko_anyadance_body.backend.ardy_bridge import _gesture_target, _gesture_hit
from neko_anyadance_body.backend.ardy_retarget import _stance_offsets, repair_idle_wrists
from neko_anyadance_body.backend.model import neutral_frame
from neko_anyadance_body.backend.motion import euler_rotation


def test_toe_pivot_and_swing_release():
    joints = np.zeros((20, 27, 3))
    joints[:, 26, 0] = np.arange(20) * .002
    joints[:, 25, 0] = np.arange(20) * .02
    contact = np.zeros((20, 4))
    contact[:12, 1] = 1
    offsets = _stance_offsets(joints, contact, 1., 20)
    left = offsets["left_foot"]
    assert np.allclose(left[:7, 0] + joints[:7, 26, 0], 0)
    assert abs(left).max() <= .03
    assert not left[15:].any() and not offsets["right_foot"].any()
    assert np.abs(np.diff(left[11:, 0])).max() <= .008
    assert not _stance_offsets(joints, [], 1., 20)


def test_wrist_repair_retains_rest_of_body():
    frames = [neutral_frame() for _ in range(40)]
    for i, f in enumerate(frames):
        f.devices["right_controller"].rotation = euler_rotation(yaw_deg=(-1)**i * 6)
    original = [f.clone() for f in frames]
    assert repair_idle_wrists(frames, 20) == 1
    for f, old in zip(frames, original):
        assert f.devices["right_controller"].position == old.devices["right_controller"].position
        for name in set(f.devices) - {"right_controller"}:
            assert f.devices[name] == old.devices[name]
    assert frames[0] == original[0] and frames[-1] == original[-1]


def bridge_fixture():
    now = [10.]
    client = _FakeArdyClient()
    b = ArdyMotionBridge(ArdyRuntimeSettings(enabled=True), BodyProfile(), SafetyConfig(),
                         client=client, clock=lambda: now[0], path_limit=lambda path: (5., None))
    b.step_once_for_test()
    b.latest_frame()
    now[0] += .5
    return b, client, now


def test_replan_keeps_sampling_brake_until_new_segment_arrives(monkeypatch):
    b, client, now = bridge_fixture()
    cur = b._current_chunk
    cur.is_braking = True
    assert b._prefetch_lead(cur) >= 1.25
    now[0] = cur.started_at + cur.duration_s - .62
    b.set_prompt("A person walks forward while pointing ahead with their left hand.", allow_travel=True)
    original = client.step
    elapsed = []
    def delayed(payload, **kwargs):
        # 两次推理共用 964 ms，旧段原本会静止 344 ms。
        for _ in range(50):
            now[0] += .00964
            assert b.latest_frame() is not None
            elapsed.append(now[0] - cur.started_at)
        result = original(payload, **kwargs)
        assert payload["constraint_mode"] == "waypoints"
        if payload["v_fwd_mps"] > 0:
            for i, root in enumerate(result["pose"]["root_positions"]):
                root[2] = 1.6*i/39
        return result
    client.step = delayed
    # 隔离两次路径推理的切段耗时，此例假定指向动作本身通过。
    monkeypatch.setattr(ardy_bridge, "_gesture_hit", lambda *args: True)
    b._path_limit = lambda path: (0., "front_obstacle")
    assert b.step_once_for_test()
    assert len(elapsed) == 100
    assert np.all(np.diff(elapsed) > 0) and elapsed[-1] < cur.duration_s
    assert 0 < cur.tail_delay <= .55
    assert b._current_chunk is not cur
    assert "pointing ahead with their left hand" in b._current_chunk.prompt
    assert client.calls[-1]["prompt"] == b._current_chunk.prompt
    assert all(c["cfg_text"] == 2.0 and "wrist_targets" not in c for c in client.calls[1:])
    assert b._current_chunk.travel_generation is None


def test_tail_easing_is_bounded_and_excludes_locomotion():
    b, _, now = bridge_fixture()
    cur = b._current_chunk
    end = cur.started_at + cur.duration_s
    b.set_prompt("A person claps.")
    for field, value in [("explicit", True), ("regime", "walking"), ("travel_generation", 3)]:
        old = getattr(cur, field)
        setattr(cur, field, value)
        cur.ease_idle_tail(end - .5)
        assert cur.tail_start is None
        setattr(cur, field, old)
    now[0] = end - .5
    b.latest_frame()
    now[0] = end + .55 + b.settings.stale_after_s + .01
    assert b.latest_frame() is None
    assert cur.tail_delay == pytest.approx(.5)


@pytest.mark.parametrize("prompt", [
    "A person waves their left hand.",
    "A person claps their hands.",
    "A person points ahead with their right hand.",
    "A person walks without waving their left hand.",
    "A person gently rolls both shoulders.",
])
def test_native_gesture_preserves_prompt_without_wrist_targets(prompt):
    """未授权位移时，首段和重试都由原句驱动，不添加路径或手腕目标。"""
    b, client, _ = bridge_fixture()
    b.set_prompt(prompt, allow_travel=False)
    assert b.step_once_for_test()
    assert len(client.calls) >= 2
    for cmd in client.calls[1:]:
        assert cmd["constraint_mode"] == "free"
        assert cmd["cfg_text"] == 2.0
        assert cmd["prompt"] == prompt
        assert "wrist_targets" not in cmd
    assert b.snapshot()["wrist_constraints"] is None


def test_clap_and_forward_reach_need_visible_motion():
    frames = [neutral_frame() for _ in range(5)]
    for f, gap in zip(frames, [.4, .08, .06, .11, .15]):
        for side, sign in [("left", -1), ("right", 1)]:
            f.devices[side + "_controller"].position = (sign * gap/2, 1.2, -.3)
    assert _gesture_hit("clap", frames, {}, .83)
    # 停在 11 cm 处微颤（未明显张开）不算拍手，单帧经过也不算拍手
    assert not _gesture_hit("clap", frames[:-1], {}, .83)
    assert not _gesture_hit("clap", frames[::2], {}, .83)
    # 贴近后直接垂臂回腰间（不在胸前张开）不算拍手
    drop = [f.clone() for f in frames]
    for side, sign in [("left", -1), ("right", 1)]:
        drop[-1].devices[side + "_controller"].position = (sign * .20, .70, -.05)
    assert not _gesture_hit("clap", drop, {}, .83)
    # 胸前自然拍手（4.5 cm 拍合 -> 13.5 cm 张开）应命中；低位黏滞微动（6.6 cm -> 9.3 cm）应拒判
    natural_clap = [neutral_frame() for _ in range(5)]
    for f, gap in zip(natural_clap, [.42, .045, .052, .135, .054]):
        for side, sign in [("left", -1), ("right", 1)]:
            f.devices[side + "_controller"].position = (sign * gap/2, 1.18, -.28)
    assert _gesture_hit("clap", natural_clap, {}, .83)
    stuck_clap = [neutral_frame() for _ in range(5)]
    for f, gap in zip(stuck_clap, [.44, .074, .066, .082, .093]):
        for side, sign in [("left", -1), ("right", 1)]:
            f.devices[side + "_controller"].position = (sign * gap/2, 1.03, -.26)
    assert not _gesture_hit("clap", stuck_clap, {}, .83)
    for f in frames[:3]:
        f.devices["left_controller"].position = (-.2, 1.3, -.6)
    assert _gesture_hit("point_forward_left", frames, {}, .83)
    assert not _gesture_hit("point_forward_right", frames, {}, .83)
    assert not _gesture_hit("point_forward_left", frames[:2], {}, .83)


def test_moderate_rotation_keeps_history():
    bridge, client, now = bridge_fixture()
    original = client.step
    def jitter(*args, **kwargs):
        r = original(*args, **kwargs)
        for i, rotations in enumerate(r["pose"]["local_rot_mats"]):
            rotations[10] = _ry((-1)**i * 6)
        return r
    client.step = jitter
    now[0] += .8
    assert bridge.step_once_for_test()
    assert bridge.snapshot()["wrist_repairs"] == 1
    assert bridge.snapshot()["rejected_chunks"] == 0 and not bridge._pending_reset


@pytest.mark.parametrize("prompt,expected", [
    ("A person raises both hands overhead.", "overhead"),
    ("A person takes two side steps to the right.", "right"),
    ("A person steps left and then right.", None),
    ("A person waves without raising both hands overhead.", None),
    ("A person lowers both arms from above their head.", None),
])
def test_target(prompt, expected):
    assert _gesture_target(prompt) == expected


def test_overhead_needs_simultaneous_reach():
    frames = [neutral_frame() for _ in range(3)]
    for f in frames:
        f.devices["right_controller"].position = (0, 2, 0)
    assert not _gesture_hit("overhead", frames, {}, 1.)
    for f in frames[1:]:
        f.devices["left_controller"].position = (0, 2, 0)
    assert _gesture_hit("overhead", frames, {}, 1.)


def test_side_retry_uses_direction_and_map():
    bridge, client, now = bridge_fixture()
    calls = []
    original = client.step
    def move(payload, **kw):
        r = original(payload, **kw)
        if payload["constraint_mode"] == "waypoints":
            for i, pos in enumerate(r["pose"]["root_positions"]):
                pos[0] = -i * .022
        return r
    client.step = move
    bridge._path_limit = lambda path: (calls.append(path) or 5., None)
    bridge.set_prompt("A person takes two side steps to the right.", allow_travel=True)
    assert bridge.step_once_for_test()
    assert client.calls[-1]["v_right_mps"] > 0 and calls
    assert bridge.snapshot()["gesture_result"] == {"target":"right","hit":True,"retried":True}


def test_adaptive_lead_keeps_one_chunk_queue(monkeypatch):
    b, client, now = bridge_fixture()
    # 依次模拟发起请求、收到响应、重定向完成。第二次很快也不能立刻遗忘第一次慢请求。
    times = iter([30., 31., 31.1, 32., 32.15, 32.2])
    monkeypatch.setattr(ardy_bridge.time, "perf_counter", lambda: next(times))
    now[0] += .7
    assert b.step_once_for_test()
    assert b.snapshot()["prefetch_s"] == pytest.approx(1.28)
    assert not b.step_once_for_test()
    now[0] += .8
    b.latest_frame()
    now[0] += .8
    assert b.step_once_for_test()
    assert b.snapshot()["supply_p95_ms"]["idle"] == pytest.approx(1100.)
    assert b.snapshot()["prefetch_s"] == pytest.approx(1.28)
    assert not b.step_once_for_test()


def test_support_across_last_frame_has_no_snap():
    joints = np.zeros((40, 27, 3))
    joints[:, 26, 2] = np.arange(40) * .0005 + .005*np.sin(np.arange(40)*.5)
    original = joints[:, 26, 2].copy()
    offset = _stance_offsets(joints, np.ones((40, 4)), 1., 20)["left_foot"][:, 2]
    assert np.allclose(offset[[0, -1]], 0.)
    assert np.max(abs(np.diff(original + offset))) < np.max(abs(np.diff(original)))


def test_overhead_retries_once_and_reports_miss():
    bridge, client, _ = bridge_fixture()
    bridge.set_prompt("A person stretches both arms overhead.", duration_s=4.5)
    assert bridge.step_once_for_test()
    assert len(client.calls) == 3
    assert client.calls[-1]["prompt"] == "A person stretches both arms overhead."
    assert client.calls[-1]["cfg_text"] == 2.0
    assert bridge.snapshot()["gesture_result"] == {"target": "overhead", "hit": False, "retried": True}


@pytest.mark.parametrize("operation", ["clear", "replace", "reset", "expire", "disable"])
@pytest.mark.parametrize("travel", [False, True])
def test_invalidated_prompt_never_activates(operation, travel):
    b, _, now = bridge_fixture()
    prompt = "A person stretches both arms overhead."
    b.set_prompt(prompt, duration_s=.5 if operation == "expire" else 4., allow_travel=travel)
    assert b.step_once_for_test()
    assert b._next_chunk is not None and b._next_chunk.explicit
    assert b.snapshot()["gesture_playback"] == "candidate"
    if operation == "clear":
        b.clear_prompt()
    elif operation == "replace":
        b.set_prompt("A person bows.")
    elif operation == "reset":
        b.reset()
    elif operation == "disable":
        b.set_enabled(False)
        b.set_enabled(True)
    # 在下一次生成返回前，播放线程独立跨过旧分支时刻。
    now[0] += .65
    b.latest_frame()
    s = b.snapshot()
    assert s["active_prompt"] != prompt
    assert b._next_chunk is None and b._queued_after_next is None
    assert s["gesture_playback"] == ("expired" if operation == "expire" else None)
    if operation != "expire":
        assert s["gesture_result"] is None and s["travel_plan"] is None
    if operation == "replace":
        assert b.step_once_for_test()
        now[0] += .55
        b.latest_frame()
        assert b.snapshot()["active_prompt"] == "A person bows."


def test_gesture_finishes_on_idle_and_keeps_generation_result():
    b, _, now = bridge_fixture()
    b.set_prompt("A person stretches both arms overhead.", duration_s=2.)
    b.step_once_for_test()
    now[0] += .5
    b.latest_frame()
    assert b.snapshot()["gesture_playback"] == "started"
    now[0] += 1.2
    assert b.step_once_for_test()
    now[0] += .8
    b.latest_frame()
    assert b.snapshot()["gesture_playback"] == "finished"
    assert b.snapshot()["gesture_result"]["target"] == "overhead"


def test_moving_prefetch_covers_slow_round_trip_without_extra_queue():
    b, client, now = bridge_fixture()
    b.set_prompt("A person strolls forward.", duration_s=5., allow_travel=True)
    assert b.step_once_for_test()
    now[0] += .5
    b.latest_frame()
    now[0] += .75
    assert b.snapshot()["prefetch_s"] >= 1.2
    step = client.step

    def slow(*args, **kwargs):
        now[0] += 1.092
        return step(*args, **kwargs)

    client.step = slow
    assert b.step_once_for_test()
    assert now[0] < b._current_chunk.started_at + b._current_chunk.duration_s
    assert b._next_chunk and not b._queued_after_next
    assert not b.step_once_for_test()


def test_small_stride_continuity_and_unauthorized_roomscale():
    b, _, _ = bridge_fixture()
    def measure(span, travel=True):
        pose = _make_fake_pose(40)
        for i, pos in enumerate(pose["root_positions"]):
            pos[2] = span * i / 39
        anchors = []
        b.retargeter.retarget_pose_dict(
            pose, fps=20, stabilize_mode="expressive", preserve_relative_yaw=True,
            expressive_travel=travel, out_anchors=anchors,
        )
        return np.linalg.norm(np.subtract(anchors[-1][1], anchors[0][1])) * b.retargeter._scale

    assert measure(.15) == 0 and measure(.4, False) == 0
    values = [measure(s) for s in (.18, .22, .26, .299, .301, .36)]
    assert np.all(np.diff(values) > 0)
    assert values[4] - values[3] < .003


@pytest.mark.parametrize("gesture,expected", [
    ("waving with their left hand", "waving their left hand"),
    ("waving both hands", "waving both hands"),
    ("clapping their hands", "clapping their hands"),
    ("pointing ahead with their right hand", "pointing ahead with their right hand"),
    ("pointing to the left", "pointing to the left with one hand"),
])
def test_stationary_action_preserves_hand_and_direction(gesture, expected):
    text = ardy_bridge._stationary_prompt("A person walks to the right while " + gesture + ".")
    assert expected in text and "walks" not in text
    assert "waving" not in ardy_bridge._stationary_prompt("A person walks without waving.")


def test_wave_requires_raised_hand_and_reversal_relative_to_body():
    frames = [neutral_frame() for _ in range(9)]
    for i, f in enumerate(frames):
        d = f.devices
        d["hip"].position = (i * .05, .9, 0)
        d["right_controller"].position = (i * .05 + .3, 1.45, 0)
    assert not _gesture_hit("wave_right", frames, {}, .83)
    for i, f in enumerate(frames):
        f.devices["right_controller"].position = (i * .05 + .3 + abs(4-i) * .025, 1.45, 0)
    assert not _gesture_hit("wave_right", frames[:5], {}, .83)
    assert _gesture_hit("wave_right", frames, {}, .83)
    assert not _gesture_hit("wave_left", frames, {}, .83)
    for f in frames:
        hand = f.devices["right_controller"]
        hand.position = (hand.position[0], .6, 0)
    assert not _gesture_hit("wave_right", frames, {}, .83)


def test_solo_wave_retries_once_but_walk_keeps_its_path():
    b, client, _ = bridge_fixture()
    b.set_prompt("A person waves their right hand.", allow_travel=True)
    assert b.step_once_for_test()
    assert len(client.calls) == 3
    assert client.calls[-1]["prompt"] == "A person waves their right hand."
    assert client.calls[-1]["constraint_mode"] == "free"
    assert b.snapshot()["gesture_result"] == {"target": "wave_right", "hit": False, "retried": True}
    prompt = "A person walks forward slowly while waving with their left hand."
    b.set_prompt(prompt, allow_travel=True)
    assert b.step_once_for_test()
    assert len(client.calls) == 5
    first, retry = client.calls[-2:]
    assert first["constraint_mode"] == retry["constraint_mode"] == "waypoints"
    assert first["v_fwd_mps"] == retry["v_fwd_mps"] > 0
    assert first["v_right_mps"] == retry["v_right_mps"] == 0
    assert first["prompt"] == retry["prompt"] == prompt
    assert all(c["cfg_text"] == 2.0 and "wrist_targets" not in c for c in (first, retry))
    assert b.snapshot()["gesture_result"] == {"target": "wave_left", "hit": False, "retried": True}
    assert b.snapshot()["travel_plan"] is None


@pytest.mark.parametrize("text", [
    "A person walks without waving their left hand.",
    "A person walks forward then waves their right hand.",
    "A person turns left while waving their left hand.",
    "A person walks to the door while waving their left hand.",
    "A person waves their right hand while standing still.",
])
def test_compound_motion_does_not_invent_a_route(text):
    assert ardy_bridge._walk_gesture_velocity(text, _gesture_target(text)) is None


@pytest.mark.parametrize("text,expected,side", [
    ("A person walks slowly forward while waving their right hand.", (.62, 0.), "right"),
    ("A person takes two steps backwards while waving their left hand.", (-.62, 0.), "left"),
    ("A person takes two steps to the left while waving their left hand.", (0., -.55), "left"),
    ("A person waves their left hand while walking to the right.", (0., .55), "left"),
    ("A person walks forward and points ahead with their right hand.", (.90, 0.), "right"),
])
def test_walk_direction_is_independent_of_gesture_side(text, expected, side):
    b, client, _ = bridge_fixture()
    b.set_prompt(text, allow_travel=True)
    assert b.step_once_for_test()
    first = client.calls[1]
    assert first["constraint_mode"] == "waypoints"
    assert (first["v_fwd_mps"], first["v_right_mps"]) == expected
    assert first["prompt"] == text and f"{side} hand" in first["prompt"]
    assert first["cfg_text"] == 2.0 and "wrist_targets" not in first


@pytest.mark.parametrize("allow_travel,has_map", [(False, True), (True, False)])
def test_walk_constraints_require_travel_permission_and_map(allow_travel, has_map):
    b, client, _ = bridge_fixture()
    if not has_map:
        b._path_limit = None
    prompt = "A person walks forward while waving their right hand."
    b.set_prompt(prompt, allow_travel=allow_travel)
    assert b.step_once_for_test()
    assert len(client.calls) == 2
    assert client.calls[-1]["prompt"] == prompt
    assert client.calls[-1]["constraint_mode"] == "free"
    assert "wrist_targets" not in client.calls[-1]
