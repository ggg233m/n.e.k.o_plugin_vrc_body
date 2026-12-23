"""验证足部支撑、局部手腕修正、表演验收与生成时延隔离。"""
import numpy as np
import pytest

from tests.test_ardy_bridge import (
    ArdyMotionBridge, ArdyRuntimeSettings, BodyProfile, SafetyConfig, _FakeArdyClient,
    _ry,
)
from neko_anyadance_body.backend import ardy_bridge
from neko_anyadance_body.backend.ardy_bridge import _gesture_target, _gesture_hit
from neko_anyadance_body.backend.ardy_retarget import _stance_offsets, repair_idle_wrists
from neko_anyadance_body.model import neutral_frame
from neko_anyadance_body.motion import euler_rotation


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
    times = iter([30., 31.1, 32., 32.2])
    monkeypatch.setattr(ardy_bridge.time, "perf_counter", lambda: next(times))
    now[0] += .7
    assert b.step_once_for_test()
    assert b.snapshot()["prefetch_s"] == pytest.approx(1.28)
    assert not b.step_once_for_test()
    now[0] += .8
    b.latest_frame()
    now[0] += .8
    assert b.step_once_for_test()
    assert .9 < b.snapshot()["prefetch_s"] < 1.28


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
    assert "above their head" in client.calls[-1]["prompt"]
    assert bridge.snapshot()["gesture_result"] == {"target": "overhead", "hit": False, "retried": True}
