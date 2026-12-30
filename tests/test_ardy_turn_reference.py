"""逐帧联测 ARDY 转向、待机和服务异常恢复。全程使用合成骨架，不接触在线服务。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from tests.test_ardy_bridge import _FakeArdyClient, _make_fake_pose
from tests.test_ardy_retarget import _rest_pose, _ry
from neko_anyadance_body.backend.ardy_bridge import (
    ArdyMotionBridge, ArdyRuntimeSettings, MotionContext,
)
from neko_anyadance_body.backend.ardy_footwork import StanceAlignment, quat_yaw_rad
from neko_anyadance_body.backend.ardy_retarget import ArdyRetargeter, rotate_frame_yaw, sample_chunk_at
from neko_anyadance_body.backend.config import BodyProfile, BodyConfig, SafetyConfig
from neko_anyadance_body.backend.model import neutral_frame
from neko_anyadance_body.backend.protocol import validate_frame
from neko_anyadance_body.backend.scheduler import BodyScheduler


def _scheduler(yaw=0.0, offset=(0., 0.)):
    sched = BodyScheduler(BodyConfig(), clock=lambda: 0.)
    sched._enabled = True
    sched._state = "idle"
    sched._yaw_rad = sched._yaw_target_rad = math.radians(yaw)
    sched._yaw_pivot_offset_xz = offset
    sched._yaw_last_tick = 0.
    return sched


def _emit(sched, frame, t, yaw_deg):
    sched._output_frame = frame.clone()
    sched._yaw_target_rad = math.radians(yaw_deg)
    sched._advance_yaw(t)
    sched._apply_play_space_yaw()
    validate_frame(sched._output_frame, sched.config.safety)
    return sched._output_frame


def _turn(rt, start, end, origin, *, sway=0., count=41):
    rots, roots, headings = _rest_pose(frames=count)
    headings[:] = np.radians(np.linspace(start, end, count))
    roots[:, 0] = sway * np.sin(np.linspace(0, math.tau, count))
    for i, rad in enumerate(headings):
        rots[i, 0] = _ry(math.degrees(rad))
    anchors = []
    frames = rt.retarget_arrays(
        rots, roots, headings, stabilize_mode="turning", navigation_settle=True,
        anchor_origin_xz=origin, anchor_heading_rad=math.radians(start), out_anchors=anchors,
    )
    return frames, anchors


@pytest.mark.parametrize("distance,source,scheduler", [
    (.35, 90., 90.), (.60, 150., 52.5), (.90, 150., 150.), (.55, -135., -82.),
])
def test_stationary_pelvis_turn_is_independent_of_entry_offset(distance, source, scheduler):
    # 原骨盆完全不平移，调度器的目标转角可能小于原始片段。起始朝向跨越 ±π。
    # 新的枢轴预算是有限中心包络：大偏心时 HMD 不再完全钉死，但总平移有绝对上限且逐帧连续。
    rt = ArdyRetargeter(BodyProfile(height_m=1.5))
    frames, anchors = _turn(rt, 151., 151. + source, (0., -distance))
    sched = _scheduler(137., (.11, -.06))
    positions = []
    shifts = []
    for i in range(121):
        fr = sample_chunk_at(frames, i / 60., fps=20.)
        output = _emit(sched, fr, i / 60., 137. + scheduler * (i / 120.))
        positions.append(output.devices["hmd"].position)
        shifts.append(sched._yaw_translation())
    assert math.degrees(sched._yaw_rad) == pytest.approx(137. + scheduler)
    assert max(math.hypot(*s) for s in shifts) <= 0.220001
    assert max(math.dist(a, b) for a, b in zip(positions, positions[1:])) < .05
    assert anchors[-1][0] == pytest.approx(math.radians(151. + source))
    # 下一段只拿到模型的原点和角度。即便切在中段，手脚也不能跳回旧坐标系。
    for i in [13, 40]:
        a, o = anchors[i]
        idle = rt.retarget_arrays(
            *_rest_pose(frames=4, heading_deg=math.degrees(a)), stabilize_mode="idle",
            navigation_settle=True, anchor_heading_rad=a, anchor_origin_xz=o,
        )
        for key in ("left_foot", "right_foot", "hip"):
            assert idle[0].devices[key].position == pytest.approx(frames[i].devices[key].position, abs=1e-6)


def test_turn_keeps_natural_sway_and_never_changes_relative_pose():
    rt = ArdyRetargeter(BodyProfile(height_m=1.5))
    centered, _ = _turn(rt, 0., 110., (0., 0.), sway=.065)
    offset, _ = _turn(rt, 0., 110., (0., -.35), sway=.065)
    for a, b in zip(centered, offset):
        for key in a.devices:
            da, db = a.devices[key], b.devices[key]
            assert da.rotation == pytest.approx(db.rotation)
            assert np.subtract(da.position, a.devices["hip"].position) == pytest.approx(
                np.subtract(db.position, b.devices["hip"].position), abs=1e-6
            )
    xz = np.asarray([f.devices["hip"].position for f in offset])[:, [0, 2]]
    motion = np.linalg.norm(xz - xz[0], axis=1)
    assert .04 < max(motion) < .08


def test_explicit_performance_after_idle_retains_the_full_turn():
    class Performance(_FakeArdyClient):
        def step(self, payload, *, timeout_s=None):
            result = super().step(payload, timeout_s=timeout_s)
            if self.seq > 1:
                p = result["pose"] = _make_fake_pose()
                for j in range(40):
                    angle = j * 120. / 39.
                    p["root_heading"][j] = math.radians(angle)
                    p["local_rot_mats"][j][0] = _ry(angle).tolist()
            return result

    now = [0.]
    client = Performance()
    bridge = _make_bridge(client, now)
    assert bridge.step_once_for_test() and bridge.latest_frame() is not None
    now[0] += .35
    assert bridge.set_prompt("A person makes a theatrical turn.", duration_s=3.)["accepted"]
    assert bridge.step_once_for_test()
    action = bridge._next_chunk or bridge._current_chunk
    assert action.explicit
    assert client.calls[-1]["constraint_mode"] == "free"
    assert math.degrees(quat_yaw_rad(action.frames[-1].devices["hip"].rotation)) == pytest.approx(120.)


class _FaultingClient(_FakeArdyClient):
    def __init__(self):
        super().__init__()
        self.fails = 0
        self.probes = 0
        self.instance = "first"
        self.fault = True

    def health(self, *, timeout_s=1.0):
        self.probes += 1
        return dict(super().health(timeout_s=timeout_s), instance=self.instance)

    def step(self, payload, *, timeout_s=None):
        if self.fault:
            self.fails += 1
            raise RuntimeError("HTTP 500: generator_failed:RuntimeError:UR_RESULT_ERROR_OUT_OF_RESOURCES")
        return super().step(payload, timeout_s=timeout_s)


def _make_bridge(client, now, ctx=MotionContext):
    return ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(height_m=1.5), SafetyConfig(), context_provider=ctx,
        client=client, clock=lambda: now[0],
    )


def test_health_cannot_clear_an_inference_failure_or_bypass_backoff():
    now = [0.]
    client = _FaultingClient()
    bridge = _make_bridge(client, now)
    for i in range(1, 6):
        assert not bridge.step_once_for_test()
        assert client.fails == i
        snap = bridge.snapshot()
        assert not snap["service_ready"]
        assert "OUT_OF_RESOURCES" in snap["last_error"]
        assert not bridge.sample_root_velocity()[-1]
        now[0] += 1. + .5 * i - .01
        for _ in range(10):
            bridge.notify_context_changed()
            assert not bridge.step_once_for_test()
        assert client.fails == i
        assert client.probes == i
        now[0] += .02
    client.ready = False
    assert not bridge.step_once_for_test()
    assert "OUT_OF_RESOURCES" in bridge.snapshot()["last_error"]
    client.fault = False
    client.ready = True
    probes = client.probes
    for _ in range(20):
        bridge.notify_context_changed()
        assert not bridge.step_once_for_test()
    assert client.probes == probes
    now[0] += 5.1
    assert bridge.step_once_for_test()
    assert bridge.snapshot()["service_ready"]
    assert bridge.snapshot()["last_error"] is None
    assert bridge.latest_frame() is not None


@pytest.mark.parametrize("new_instance", [False, True])
def test_recovering_service_only_resets_missing_host_history(new_instance):
    now = [0.]
    client = _FaultingClient()
    client.fault = False
    bridge = _make_bridge(client, now)
    assert bridge.step_once_for_test()
    assert bridge.latest_frame() is not None
    client.fault = True
    now[0] += 1.5
    assert not bridge.step_once_for_test()
    assert not bridge.snapshot()["service_ready"]
    now[0] += 4.
    assert bridge.latest_frame() is None
    if new_instance:
        client.instance = "second"
        client.seq = 0
    client.fault = False
    assert bridge.step_once_for_test()
    assert client.calls[-1]["reset_history"] is new_instance
    if new_instance:
        assert "branch_frame" not in client.calls[-1]
        assert "history_frames" not in client.calls[-1]
    assert bridge.latest_frame() is not None
    assert bridge.snapshot()["state"] == "active"
    assert bridge.snapshot()["service_ready"]
    assert bridge.snapshot()["last_error"] is None


def test_repeated_off_center_turns_cannot_walk_out_of_the_room():
    # 每段在同一局部方向上多挪 15 厘米，即使每次都向同侧换重心也不能越过房间边界。
    rt = ArdyRetargeter(BodyProfile(height_m=1.5))
    pos, origin = np.zeros(2), np.asarray((0., -.82))
    last = None
    for i in range(12):
        rots, roots, headings = _rest_pose(frames=11)
        headings[:] = np.radians(np.linspace(i * 90., (i+1) * 90., 11))
        delta = np.asarray([math.sin(headings[-1]), math.cos(headings[-1])]) * .15
        for j, h in enumerate(headings):
            rots[j, 0] = _ry(math.degrees(h))
            roots[j, [0, 2]] = pos + delta * (j/10.)
        anchors = []
        frames = rt.retarget_arrays(
            rots, roots, headings, stabilize_mode="turning", navigation_settle=True,
            anchor_origin_xz=tuple(origin), anchor_heading_rad=headings[0], out_anchors=anchors,
        )
        if last is not None:
            assert frames[0].devices["hip"].position == pytest.approx(last, abs=1e-6)
        for j, (_, o) in enumerate(anchors):
            assert math.dist(roots[j, [0, 2]], o) <= 1.000001
        pos += delta
        origin = anchors[-1][1]
        last = frames[-1].devices["hip"].position


def test_turn_after_aligned_stop_retains_the_landing_transform_once():
    class TurnClient(_FakeArdyClient):
        def step(self, payload, *, timeout_s=None):
            resp = super().step(payload, timeout_s=timeout_s)
            if self.seq > 1:
                p = resp["pose"] = _make_fake_pose()
                for j in range(40):
                    a = 80. * j / 39.
                    p["local_rot_mats"][j][0] = _ry(a).tolist()
                    p["root_heading"][j] = math.radians(a)
            return resp

    now = [0.]
    ctx = [MotionContext()]
    bridge = _make_bridge(TurnClient(), now, lambda: ctx[0])
    assert bridge.step_once_for_test()
    idle = bridge._current_chunk
    idle.navigation = True
    stance = StanceAlignment(math.radians(17.), (.32, -.16), {}, {})
    idle.frames, idle.stance = stance.apply(idle.frames, bridge.retargeter, start_index=0)
    now[0] = .45
    before = bridge.latest_frame()
    ctx[0] = MotionContext(navigation=True, nav_mode="turning", yaw_rate_rps=.70)
    assert bridge.step_once_for_test()
    turn = bridge._next_chunk or bridge._current_chunk
    assert turn.regime == "turning" and turn.inherited_heading is not None
    assert not any(f or r for f, r in turn.root_vels)
    for frame in (turn.frames[0], turn.frames[-1]):
        after = rotate_frame_yaw(frame, turn.yaw_handoff_rad)
        for name in ("hip", "left_foot", "right_foot"):
            assert after.devices[name].position == pytest.approx(before.devices[name].position, abs=1e-6)
            assert after.devices[name].rotation == pytest.approx(before.devices[name].rotation, abs=1e-6)


def test_large_pivot_is_bounded_through_handoff_and_no_walk_decay():
    now = [0.]
    bridge = _make_bridge(_FakeArdyClient(), now)
    assert bridge.step_once_for_test()
    standing = bridge.latest_frame()
    assert standing.in_place
    for dev in standing.devices.values():
        x, y, z = dev.position
        dev.position = (x + .64, y, z - .26)
    sched = _scheduler()
    _emit(sched, standing, 0., 0.)
    for i in range(1, 31):
        before = _emit(sched, standing, i / 30., i * 6.)
    shift = sched._yaw_translation()
    shift_norm = math.hypot(*shift)
    assert shift_norm <= 0.220001
    assert shift_norm > 0.10

    class Source:
        def latest_frame(self):
            fr = rotate_frame_yaw(standing, -1.13)
            fr.yaw_handoff_rad = 1.13
            return fr

    sched._idle_frame_source = Source()
    sched._sample_idle_relay()
    angle = math.degrees(sched._yaw_rad)
    after = _emit(sched, sched._frame, 1.01, angle)
    for key in before.devices:
        assert before.devices[key].position == pytest.approx(after.devices[key].position, abs=1e-6)
    for i in range(1, 61):
        moving = sched._frame.clone()
        x, y, z = moving.devices["right_foot"].position
        moving.devices["right_foot"].position = (x + .04 * (i % 2), y, z)
        moving.in_place = i <= 30
        _emit(sched, moving, 1.01 + i / 30., angle)
        # 不再靠行走平移回中：无论 in_place 与否，总平移必须保持不变，否则会额外拖支撑脚。
        assert sched._yaw_translation() == pytest.approx(shift)
    sched._reset_yaw_pivot()
    assert sched._yaw_translation() == (0., 0.)


def test_pivot_compensation_respects_device_limits_as_one_body():
    # 半转后身体从大偏心处移开，随后伸展手臂。只能整体少平移，不能改变手臂长度。
    rt = ArdyRetargeter(BodyProfile(height_m=1.5))
    base = rt.retarget_arrays(*_rest_pose(frames=2), stabilize_mode="idle")[0]
    start = base.clone()
    for dev in start.devices.values():
        x, y, z = dev.position
        dev.position = (x + .80, y, z)
    sched = _scheduler()
    for i in range(31):
        _emit(sched, start, i/30., i*6.)
    reach = base.clone()
    reach.devices["left_controller"].position = (-1.65, 1.1, 0.)
    stretched = _emit(sched, reach, 1.03, 180.)
    assert math.hypot(*sched._yaw_translation()) <= 0.220001
    for name in reach.devices:
        before = math.dist(reach.devices["hip"].position, reach.devices[name].position)
        after = math.dist(stretched.devices["hip"].position, stretched.devices[name].position)
        assert after == pytest.approx(before, abs=1e-6)
    # 输入本身非法时维持安全拦截。
    reach.devices["left_controller"].position = (-4., 1.1, 0.)
    with pytest.raises(ValueError, match="safety bounds"):
        _emit(sched, reach, 1.06, 180.)


def test_pivot_budget_bounded_across_repeated_turns_and_diagnostics_split_layers():
    sched = _scheduler()
    frame = neutral_frame()
    frame.devices["hmd"].position = (0.30, 1.50, -0.24)
    frame.root_offset_xz = (0.42, -0.31)
    sched._frame = frame.clone()
    shift_max = 0.0
    for i in range(181):
        out = _emit(sched, frame, i / 60., 360. * i / 180.)
        shift_max = max(shift_max, math.hypot(*sched._yaw_translation()))
    assert shift_max <= 0.220001
    diag = sched.offset_diagnostics()
    assert diag["pivot_translation_norm_m"] <= 0.220001
    assert diag["recenter_local_xz"] == pytest.approx(list(sched._recenter_offset_local_xz()), abs=1e-9)
    assert diag["retarget_root_offset_xz"] == pytest.approx([0.42, -0.31])
    # 初始快照在构造时还没有 offset_diagnostics，首次发布后的快照必须有完整分层字段。
    sched._publish_snapshot()
    assert "offset_diagnostics" in sched.snapshot()


def test_recenter_target_planner_builds_sparse_backward_waypoints_and_landing_feet():
    from neko_anyadance_body.backend.ardy_footwork import plan_recenter_targets
    rt = ArdyRetargeter(BodyProfile(height_m=1.5))
    frame = rt.retarget_arrays(*_rest_pose(frames=2), stabilize_mode="idle")[-1]
    wps, joints = plan_recenter_targets(frame, rt, (0.0, 0.24), include_root_y=True)
    assert 3 <= len(wps) <= 5
    assert [w["frame"] for w in wps] == sorted(w["frame"] for w in wps)
    assert all(w["forward"] < 0.0 and w["right"] == 0.0 for w in wps)
    assert all(w["heading_delta"] == 0.0 and "root_y" in w for w in wps)
    assert {j["joint"] for j in joints} == {"LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"}
    assert len(joints) == 12
    assert all(-1.2 <= j["right"] <= 1.2 and -1.2 <= j["forward"] <= 1.2 for j in joints)


def test_recenter_steps_generated_from_residual_without_walking_translation():
    from neko_anyadance_body.backend.ardy_bridge import _RECENTER_PROMPT

    class Capable(_FakeArdyClient):
        def health(self, *, timeout_s: float = 1.0):
            d = super().health(timeout_s=timeout_s)
            d.update(pcvr_path_waypoints=True, pcvr_joint_targets=True, pcvr_root_y=True)
            return d

    now = [0.]
    ctx = [MotionContext(nav_mode="idle", recenter_offset_local_xz=(0.0, -0.40))]
    client = Capable()
    bridge = _make_bridge(client, now, lambda: ctx[0])
    assert bridge.step_once_for_test()
    cur = bridge._current_chunk
    assert cur is not None and not cur.recenter
    for fr in cur.frames:
        fr.root_offset_xz = (0.0, -0.40)
    cur.navigation = True
    cur.prompt = "A person stands calmly."
    ctx[0] = MotionContext(nav_mode="idle", recenter_offset_local_xz=(0.0, -0.40))
    now[0] = 1.5
    assert bridge.step_once_for_test()
    call = client.calls[-1]
    assert call["prompt"] == _RECENTER_PROMPT
    assert call["constraint_mode"] == "waypoints"
    assert call["v_fwd_mps"] == 0.0 and call["v_right_mps"] == 0.0
    assert call["cfg_text"] == 2.0 and call["branch_frame"] == 40
    assert any(w["forward"] < 0.0 for w in call["waypoints_local"])  # 输出局部 +Z 是后方，ARDY forward 目标为负
    assert len(call["joint_targets"]) == 12
    nxt = bridge._next_chunk
    assert nxt is not None and nxt.recenter and nxt.navigation
    assert not any(any(v) for v in (nxt.root_vels or ()))
    snap = bridge.snapshot()["recenter"]
    assert snap["attempts"] == 1 and snap["pending"] is False
    assert snap["last_distance_m"] == pytest.approx(0.32)
    assert snap["last_residual_m"] == pytest.approx(0.40)
    # 回中段开始播放后不能被普通待机 prompt 立刻截断；到最后一小段才预取正常待机。
    now[0] = 1.96
    bridge.latest_frame()
    assert bridge._current_chunk is not None and bridge._current_chunk.recenter
    calls_before = len(client.calls)
    now[0] = 2.2
    assert not bridge.step_once_for_test()
    assert len(client.calls) == calls_before
    now[0] = 3.05
    assert bridge.step_once_for_test()
    assert client.calls[-1]["prompt"] != _RECENTER_PROMPT
    normal = bridge._current_chunk or bridge._next_chunk or bridge._queued_after_next
    assert normal is not None and not normal.recenter


def test_generator_fault_during_quality_retry_drops_the_bad_candidate():
    class RetryClient(_FaultingClient):
        def step(self, payload, *, timeout_s=None):
            resp = super().step(payload, timeout_s=timeout_s)
            if self.seq == 2:
                for i, p in enumerate(resp["pose"]["root_positions"]):
                    p[0] = i / 25.
                self.fault = True
            return resp

    now = [1.]
    client = RetryClient()
    client.fault = False
    bridge = _make_bridge(client, now)
    assert bridge.step_once_for_test()
    now[0] += 1.5
    assert not bridge.step_once_for_test()
    assert client.fails == 1
    snap = bridge.snapshot()
    assert not snap["service_ready"]
    assert snap["chunks_generated"] == 1 and bridge._next_chunk is None
    assert "OUT_OF_RESOURCES" in snap["last_error"]
    now[0] += .4
    assert not bridge.step_once_for_test()
    assert client.fails == 1


def test_disconnect_and_stale_probes_cannot_poison_a_new_session():
    now = [1.]
    client = _FaultingClient()
    bridge = _make_bridge(client, now)
    client.online = False
    for _ in range(30):
        bridge.notify_context_changed()
        assert not bridge.step_once_for_test()
    assert client.probes == 1
    now[0] += 5.

    def late_probe(**kwargs):
        bridge.set_enabled(False)
        raise ConnectionError("old session")

    client.health = late_probe
    assert not bridge.step_once_for_test()
    snap = bridge.snapshot()
    assert snap["state"] == "disabled" and snap["last_error"] != "old session"


def test_reenabled_bridge_rejects_previously_issued_request():
    now = [0.]

    class Interrupted(_FakeArdyClient):
        def step(self, payload, *, timeout_s=None):
            bridge.set_enabled(False)
            bridge.set_enabled(True)
            return super().step(payload, timeout_s=timeout_s)

    bridge = _make_bridge(Interrupted(), now)
    assert not bridge.step_once_for_test()
    assert bridge.latest_frame() is None
    assert not bridge.snapshot()["service_ready"]


def test_incomplete_payload_cannot_clear_repeated_errors():
    now = [0.]

    class Incomplete(_FakeArdyClient):
        def step(self, payload, *, timeout_s=None):
            return {"ok": True, "pose": {}, "seq": 101}

    bridge = _make_bridge(Incomplete(), now)
    for _ in range(3):
        assert not bridge.step_once_for_test()
    snap = bridge.snapshot()
    assert not snap["service_ready"] and snap["retry_after_s"] > 0.
    assert "missing pose" in snap["last_error"]
    assert bridge._server_head_seq == 0 and bridge.latest_frame() is None
