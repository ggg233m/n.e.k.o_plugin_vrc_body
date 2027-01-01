"""Unit tests for backend.ardy_bridge, CompositeIdleSource, config [ardy], and BackendService wiring."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.ardy_bridge import (
    ArdyMotionBridge,
    ArdyRuntimeSettings,
    CompositeIdleSource,
    MotionContext,
    compile_motion_directive,
)
from neko_anyadance_body.backend.ardy_retarget import CORE27_NEUTRAL_JOINTS
from neko_anyadance_body.backend.service import BackendService
from neko_anyadance_body.backend.config import BodyProfile, BodyConfig, SafetyConfig
from neko_anyadance_body.backend.model import FrameState, neutral_frame
from neko_anyadance_body.backend.protocol import validate_frame


def _ry(deg: float) -> list[list[float]]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def _make_fake_pose(frames: int = 40, head_yaw_deg: float = 0.0) -> dict[str, Any]:
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    floor_y = float(min(CORE27_NEUTRAL_JOINTS[22, 1], CORE27_NEUTRAL_JOINTS[26, 1]))
    rots = []
    for _ in range(frames):
        frame_rots = [eye for _ in range(27)]
        frame_rots[6] = _ry(head_yaw_deg)
        rots.append(frame_rots)
    return {
        "local_rot_mats": rots,
        "root_positions": [[0.0, -floor_y, 0.0] for _ in range(frames)],
        "root_heading": [0.0 for _ in range(frames)],
        "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(frames)],
    }


class _FakeArdyClient:
    def __init__(self, *, online: bool = True, ready: bool = True) -> None:
        self.online = online
        self.ready = ready
        self.calls: list[dict[str, Any]] = []
        self.head_yaw_by_prompt: dict[str, float] = {}
        self.seq = 0

    def health(self, *, timeout_s: float = 1.0) -> dict[str, Any]:
        if not self.online:
            raise ConnectionError("offline")
        return {
            "ready": self.ready,
            "pcvr_supported": True,
            "text_encoder_mode": "minilm_onnx",
        }

    def step(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        if not self.online:
            raise ConnectionError("offline")
        self.calls.append(dict(payload))
        self.seq += 1
        prompt = str(payload.get("prompt") or "")
        yaw = self.head_yaw_by_prompt.get(prompt, 0.0)
        return {
            "ok": True,
            "session_id": payload.get("session_id"),
            "seq": self.seq,
            "fps": 20.0,
            "frames": 40,
            "branch_frame": payload.get("branch_frame"),
            "history_used": payload.get("history_frames", 20 if self.seq > 1 else 0),
            "generation_ms": 162.5,
            "text_encoder_mode": "minilm_onnx",
            "prompt": prompt,
            "pose": _make_fake_pose(40, head_yaw_deg=yaw),
        }


class _FakeFallbackSource:
    def __init__(self, frame: FrameState | None = None) -> None:
        self.frame = frame if frame is not None else neutral_frame()

    def latest_frame(self) -> FrameState | None:
        return self.frame.clone() if self.frame is not None else None

    def snapshot(self) -> dict[str, Any]:
        return {"enabled": True, "connection": "connected", "source_available": self.frame is not None}


def test_compile_motion_directive_regimes_and_slam_protection():
    p_idle, s_idle, r_idle = compile_motion_directive(MotionContext())
    assert r_idle == "idle" and s_idle == "idle" and "stands" in p_idle

    p_walk, s_walk, r_walk = compile_motion_directive(MotionContext(v_fwd_mps=1.2))
    assert r_walk == "walking" and s_walk == "walking" and "walks forward" in p_walk

    p_jog, s_jog, r_jog = compile_motion_directive(MotionContext(v_fwd_mps=2.8))
    assert r_jog == "walking" and s_jog == "walking" and "jogs" in p_jog

    p_turn, s_turn, r_turn = compile_motion_directive(MotionContext(yaw_rate_rps=0.8))
    assert r_turn == "turning" and s_turn == "turning" and "turns around to the left" in p_turn

    p_turn_r, s_turn_r, r_turn_r = compile_motion_directive(MotionContext(yaw_rate_rps=-0.8))
    assert r_turn_r == "turning" and s_turn_r == "turning" and "turns around to the right" in p_turn_r

    p_sr, s_sr, r_sr = compile_motion_directive(MotionContext(v_right_mps=1.0))
    assert r_sr == "walking" and s_sr == "walking" and "sidesteps to the right" in p_sr

    p_sl, s_sl, r_sl = compile_motion_directive(MotionContext(v_right_mps=-1.0))
    assert r_sl == "walking" and s_sl == "walking" and "sidesteps to the left" in p_sl

    # Explicit prompt while idle uses expressive HMD clamp; while walking keeps strict walking clamp!
    p_exp, s_exp, _ = compile_motion_directive(
        MotionContext(), explicit_prompt="A person waves cheerfully."
    )
    assert p_exp == "A person waves cheerfully." and s_exp == "expressive"

    p_walk_exp, s_walk_exp, _ = compile_motion_directive(
        MotionContext(v_fwd_mps=1.0), explicit_prompt="A person waves while walking."
    )
    assert p_walk_exp == "A person waves while walking." and s_walk_exp == "walking"

    from neko_anyadance_body.backend.ardy_bridge import _prompt_hand_pose
    assert _prompt_hand_pose("A person shadow boxes, throwing left and right punches.") == "fist"
    assert _prompt_hand_pose("A person throws a high kick.") == "fist"
    assert _prompt_hand_pose("A person raises both hands and waves enthusiastically.") == "open"
    assert _prompt_hand_pose("A person does jumping jacks.") == "open"
    assert _prompt_hand_pose("A person stands calmly with relaxed arms.") == "relaxed"


def test_ardy_bridge_prefetch_cutover_and_stale_fallback():
    now = [100.0]
    ctx = [MotionContext()]
    client = _FakeArdyClient()
    client.head_yaw_by_prompt["A person waves happily."] = 20.0

    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, crossfade_ms=200, prefetch_lead_s=0.9, stale_after_s=1.0),
        BodyProfile(),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    vmc = _FakeFallbackSource()
    composite = CompositeIdleSource(bridge, vmc, crossfade_ms=200, clock=lambda: now[0])

    # Before first chunk arrives, CompositeIdleSource falls back cleanly to VMC.
    f_vmc = composite.latest_frame()
    assert f_vmc is not None
    assert composite.snapshot()["active_source"] == "vmc"

    # First producer iteration fetches initial idle chunk.
    assert bridge.step_once_for_test() is True
    f_ardy = composite.latest_frame()
    assert f_ardy is not None
    validate_frame(f_ardy, SafetyConfig())
    snap = composite.snapshot()
    assert snap["active_source"] == "ardy"
    assert snap["ardy"]["text_encoder_mode"] == "minilm_onnx"
    assert snap["ardy"]["chunks_generated"] == 1

    # Explicit prompt triggers true ARDY 4-frame neural branching with adaptive arbitrary-frame lead!
    res = bridge.set_prompt("A person waves happily.", duration_s=3.0)
    assert res["accepted"] is True
    now[0] += 0.3  # cur at ~frame 6, gen_ms=162.5ms -> adaptive lead 6 frames -> branch_frame=11/12 (0.55-0.60s)
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["prompt"] == "A person waves happily."
    assert client.calls[-1]["constraint_mode"] == "free"
    assert client.calls[-1]["reset_history"] is False
    assert client.calls[-1]["history_frames"] == 4
    bf = client.calls[-1]["branch_frame"]
    assert bf in (11, 12)
    assert client.calls[-1]["branch_seq"] == 1
    # Arrived at t=0.3s BEFORE branch_frame: queued for exact neural handoff!
    assert bridge._next_chunk is not None
    assert bridge._next_chunk.seamless_seam is True
    assert abs((bridge._next_chunk.cutover_at_elapsed_s or 0.0) - (bf / 20.0)) < 1e-6

    # Advance past branch boundary -> promotes smoothly (idle -> expressive + 20 deg head yaw widens blend to 200ms)!
    now[0] += 0.40
    f_wave = composite.latest_frame()
    assert f_wave is not None
    validate_frame(f_wave, SafetyConfig())
    assert bridge.snapshot()["active_prompt"] == "A person waves happily."
    assert bridge._current_chunk is not None and bridge._current_chunk.reanchored is False
    assert abs(bridge._blend_duration_s - 0.20) < 1e-6

    # If motion-service goes offline and current chunk expires past stale_after_s,
    # bridge returns None and CompositeIdleSource smoothly falls back to VMC!
    client.online = False
    now[0] += 4.0  # > chunk duration (1.95s) + stale_after_s (1.0s)
    f_fb = composite.latest_frame()
    assert f_fb is not None
    assert composite.snapshot()["active_source"] == "vmc"
    assert bridge.snapshot()["state"] == "stale"


def test_config_parses_and_validates_ardy_section():
    cfg = BodyConfig.from_mapping({
        "ardy": {
            "enabled": True,
            "service_url": "http://127.0.0.1:2346",
            "timeout_s": 4.0,
            "hmd_stabilize": False,
            "crossfade_ms": 250,
            "default_prompt": "A person stands relaxed.",
        }
    })
    assert cfg.ardy.enabled is True
    assert cfg.ardy.service_url == "http://127.0.0.1:2346"
    assert cfg.ardy.hmd_stabilize is False
    assert cfg.ardy.crossfade_ms == 250

    with pytest.raises(ValueError, match="ardy.service_url"):
        BodyConfig.from_mapping({"ardy": {"service_url": "ftp://bad"}})


def test_backend_service_ardy_wiring_and_express_routing(tmp_path: Path):
    svc = BackendService(
        {"vmc_idle": {"enabled": False, "manage_host_output": False}, "vision": {"enabled": False}},
        config_dir=tmp_path,
        dry_run=True,
    )
    svc.start()
    try:
        # Default: disabled, zero background thread spawned
        st = svc.ardy_status()
        assert st["enabled"] is False
        assert st["state"] == "disabled"
        assert "ardy" in svc.snapshot()

        # Inject fake online ARDY client and enable
        assert svc.ardy is not None
        fake = _FakeArdyClient(online=True, ready=True)
        svc.ardy.client = fake
        # Set enabled & drive one synchronous poll so service_ready flips True cleanly
        svc.ardy.set_enabled(True)
        svc.ardy.step_once_for_test()
        assert svc.ardy_status()["service_ready"] is True

        # semantic_express with motion_prompt routes straight to ARDY
        res = svc.semantic_express({
            "intent": "greet",
            "motion_prompt": "A person waves cheerfully with their right hand.",
            "duration_ms": 3000,
        })
        assert res["accepted"] is True
        assert res["source"] == "ardy"
        assert res["motion_prompt"] == "A person waves cheerfully with their right hand."
    finally:
        svc.stop()


def test_end_to_end_loopback_http_feeds_body_scheduler(tmp_path: Path):
    """Real loopback HTTP stub motion-service -> ArdyMotionBridge -> BodyScheduler 60Hz packets."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    import threading
    import time

    step_calls: list[dict[str, Any]] = []

    class _StubHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def _send(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"ready": True, "pcvr_supported": True, "text_encoder_mode": "minilm_onnx"})
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(size) or b"{}")
            if self.path == "/pcvr/step":
                step_calls.append(data)
                self._send(200, {
                    "ok": True,
                    "session_id": data.get("session_id", "s"),
                    "seq": len(step_calls),
                    "fps": 20.0,
                    "frames": 40,
                    "generation_ms": 155.0,
                    "text_encoder_mode": "minilm_onnx",
                    "prompt": data.get("prompt", ""),
                    "pose": _make_fake_pose(40, head_yaw_deg=12.0),
                })
            elif self.path == "/pcvr/reset":
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "not_found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    svc = BackendService(
        {
            "vmc_idle": {"enabled": False, "manage_host_output": False},
            "vision": {"enabled": False},
            "ardy": {
                "enabled": True,
                "service_url": f"http://127.0.0.1:{port}",
                "timeout_s": 2.0,
                "crossfade_ms": 100,
            },
        },
        config_dir=tmp_path,
        dry_run=True,
    )
    try:
        svc.start()
        assert svc.scheduler is not None
        svc.scheduler.submit("enable", {})
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = svc.snapshot()
            if (
                snap["ardy"].get("state") == "active"
                and snap["idle_relay"].get("active_source") == "ardy"
                and snap["body"]["udp"]["sent_packets"] > 5
            ):
                break
            time.sleep(0.05)
        snap = svc.snapshot()
        assert snap["ardy"]["state"] == "active"
        assert snap["ardy"]["text_encoder_mode"] == "minilm_onnx"
        assert snap["idle_relay"]["active_source"] == "ardy"
        assert snap["body"]["idle_relay"]["applied"] is True
        assert snap["body"]["error_count"] == 0
        assert len(step_calls) >= 1
    finally:
        svc.stop()
        srv.shutdown()
        srv.server_close()


def test_periodic_reanchor_and_jitter_watchdog_self_heal():
    now = [100.0]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(
            enabled=True,
            max_idle_chain=2,
            crossfade_ms=200,
            reanchor_crossfade_ms=450,
            prefetch_lead_s=1.0,
        ),
        BodyProfile(),
        SafetyConfig(),
        client=client,
        clock=lambda: now[0],
    )

    # Chunk 1 (initial) -> chain_len=1
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    assert bridge.snapshot()["chain_len"] == 1
    assert client.calls[-1]["reset_history"] is False

    # Advance near end -> Chunk 2 prefetched -> chain_len=2
    now[0] += 1.2
    assert bridge.step_once_for_test() is True
    assert bridge.snapshot()["chain_len"] == 2
    assert client.calls[-1]["reset_history"] is False

    # Promote chunk 2, advance near end -> Chunk 3 hits max_idle_chain=2 -> periodic reanchor!
    now[0] += 0.9
    assert bridge.latest_frame() is not None
    now[0] += 1.2
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["reset_history"] is True
    assert bridge.snapshot()["chain_len"] == 1
    assert bridge.snapshot()["reanchor_count"] == 1

    # Now inject a twitching chunk -> watchdog rejects it and forces reset_history on next step!
    orig_step = client.step
    bad_once = [True]

    def _jitter_step(payload, *, timeout_s=None):
        resp = orig_step(payload, timeout_s=timeout_s)
        if bad_once[0]:
            bad_once[0] = False
            # Violent 80-deg alternating hand twist every 50ms
            for t in range(40):
                ang = 80.0 if (t % 2 == 0) else -80.0
                resp["pose"]["local_rot_mats"][t][10] = _ry(ang)
        return resp

    client.step = _jitter_step  # type: ignore[method-assign]
    now[0] += 0.9
    assert bridge.latest_frame() is not None
    now[0] += 1.2
    assert bridge.step_once_for_test() is True  # rejected bad chunk, armed _pending_reset
    assert bridge.snapshot()["rejected_chunks"] == 1
    assert "jitter" in (bridge.snapshot()["last_reject_reason"] or "")

    # Next tick immediately sends reset_history=True and recovers cleanly!
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["reset_history"] is True
    assert bridge.snapshot()["chain_len"] == 1


def test_locomotion_regime_and_direction_preempts_stale_prefetch():
    now = [500.0]
    ctx = [MotionContext()]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, max_idle_chain=2, prefetch_lead_s=0.9, branch_lead_frames=8),
        BodyProfile(),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    # Chunk 1 (idle) active, then prefetch Chunk 2 (idle) into _next_chunk
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    now[0] += 1.2
    assert bridge.step_once_for_test() is True
    assert len(client.calls) == 2 and bridge._next_chunk is not None and bridge._next_chunk.regime == "idle"

    # Start walking BEFORE Chunk 1 finishes -> MUST immediately preempt stale idle _next_chunk via branch_frame!
    ctx[0] = MotionContext(v_fwd_mps=1.5, nav_mode="walking")
    assert bridge.step_once_for_test() is True
    assert len(client.calls) == 3
    assert "walks forward" in client.calls[-1]["prompt"]
    assert client.calls[-1]["reset_history"] is False
    assert client.calls[-1]["history_frames"] == 4
    assert isinstance(client.calls[-1].get("branch_frame"), int)
    # Next poll with same walking ctx should NOT spam extra chunks while waiting for branch_frame cutover
    assert bridge.step_once_for_test() is False

    # Promote walking chunk, then flip direction walk_fwd -> walk_back -> MUST immediately branch!
    now[0] += 0.5
    assert bridge.latest_frame() is not None
    assert bridge.snapshot()["stabilize_mode"] == "walking"
    ctx[0] = MotionContext(v_fwd_mps=-1.2, nav_mode="walking")
    assert bridge.step_once_for_test() is True
    assert "walks backward" in client.calls[-1]["prompt"]
    assert isinstance(client.calls[-1].get("branch_frame"), int)

    # Stop walking (even though chain_len >= max_idle_chain=2!) -> MUST neural-branch back to idle without cold reset!
    now[0] += 0.5
    assert bridge.latest_frame() is not None
    ctx[0] = MotionContext()
    assert bridge.step_once_for_test() is True
    assert "stands calmly" in client.calls[-1]["prompt"]
    assert client.calls[-1]["reset_history"] is False
    assert client.calls[-1]["history_frames"] == 4
    assert isinstance(client.calls[-1].get("branch_frame"), int)
    # Option B fast cutover: idle <-> walking immediately activates with 140ms fast crossfade!
    assert bridge.snapshot()["stabilize_mode"] == "idle"
    assert bridge.is_standing_idle() is True

    # Standing turn uses pure text-only free mode with cfg_text=2.0 (matching ARDY web demo, no root2d twist trap)!
    ctx[0] = MotionContext(yaw_rate_rps=1.65, nav_mode="turning")
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["constraint_mode"] == "free"
    assert client.calls[-1]["cfg_text"] == 2.0
    assert abs(client.calls[-1]["yaw_rate_rps"]) <= 1.30 + 1e-6
    assert client.calls[-1]["v_right_mps"] == 0.0
    assert client.calls[-1]["prompt"] == "A person turns around to the left."


def test_option_b_standstill_locomotion_anticipation_and_cancel(tmp_path: Path):
    import threading
    import time

    svc = BackendService(
        {"vmc_idle": {"enabled": False, "manage_host_output": False}, "vision": {"enabled": False}},
        config_dir=tmp_path,
        dry_run=True,
    )
    try:
        # Stub minimal OSC + active standing-idle ARDY bridge
        class _StubOsc:
            def __init__(self) -> None:
                self.axes_calls: list[tuple[dict[str, float], float]] = []
                self.active: dict[str, dict[str, float]] = {}

            def snapshot(self, *, include_parameters: bool = True) -> dict[str, Any]:
                return {"active_axes": dict(self.active)}

            def motion_feedback(self, *, max_age_ms: int = 2000) -> dict[str, Any]:
                return {"available": False}

            def set_axes(self, axes: dict[str, float], duration_s: float) -> tuple[bool, str | None]:
                self.axes_calls.append((dict(axes), duration_s))
                for k, v in axes.items():
                    if abs(v) > 0.0:
                        self.active[k] = {"value": v, "remaining_ms": duration_s * 1000.0}
                return True, None

            def stop_all_axes(self) -> tuple[bool, str | None]:
                self.active.clear()
                return True, None

            def stop(self) -> None:
                return None

        osc = _StubOsc()
        svc.osc = osc  # type: ignore[assignment]
        observed_prewarm_ctx: list[MotionContext] = []

        class _StubArdy:
            def __init__(self) -> None:
                self.standing = True
                self.wake_count = 0

            def is_active(self) -> bool:
                return True

            def is_standing_idle(self) -> bool:
                return self.standing

            def notify_context_changed(self) -> None:
                self.wake_count += 1
                observed_prewarm_ctx.append(svc._ardy_motion_context())

            def stop(self) -> None:
                return None

        ardy = _StubArdy()
        svc.ardy = ardy  # type: ignore[assignment]
        svc._locomotion_start_anticipation_ms = 120

        # 1) Standstill start -> anticipates up to 120 ms, wakes ARDY with walking lookahead BEFORE OSC send!
        t0 = time.monotonic()
        ok, reason = svc.set_locomotion(0.6, 0.0, 1200)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert ok is True and reason is None
        assert elapsed_ms >= 90.0
        assert len(osc.axes_calls) == 1
        assert ardy.wake_count >= 1
        assert observed_prewarm_ctx[0].nav_mode == "walking"
        assert observed_prewarm_ctx[0].v_fwd_mps > 0.8

        # 2) Continuous walking steering (active_axes already non-empty) -> 0 ms anticipation!
        t1 = time.monotonic()
        ok2, reason2 = svc.set_locomotion(0.6, 0.3, 1000)
        elapsed2_ms = (time.monotonic() - t1) * 1000.0
        assert ok2 is True and reason2 is None
        assert elapsed2_ms < 40.0

        # 3) stop_movement() during standstill anticipation cancels immediately without sending stale OSC!
        svc.stop_movement()
        osc.axes_calls.clear()
        svc._locomotion_start_anticipation_ms = 250
        cancel_result: list[tuple[bool, str | None]] = []

        def _worker() -> None:
            cancel_result.append(svc.set_locomotion(0.7, 0.0, 1200))

        th = threading.Thread(target=_worker)
        th.start()
        time.sleep(0.04)
        svc.stop_movement()
        th.join(timeout=1.0)
        assert cancel_result and cancel_result[0][0] is False
        assert "cancelled" in (cancel_result[0][1] or "")
        assert len(osc.axes_calls) == 0

        # 4) Standing turn with active ARDY -> anticipates 120ms, wakes ARDY in 'turning' mode, passes speed_dps=115.0!
        turn_calls: list[tuple[str, dict[str, Any]]] = []

        class _StubSched:
            def submit(self, kind: str, params: dict[str, Any]) -> dict[str, Any]:
                turn_calls.append((kind, dict(params)))
                return {"accepted": True}

            def snapshot(self) -> dict[str, Any]:
                return {"heading": {"yaw_deg": 0.0, "target_yaw_deg": 81.0, "turning": True, "turn_speed_dps": 115.0}}

            def shutdown(self) -> None:
                return None

        svc.scheduler = _StubSched()  # type: ignore[assignment]
        svc._locomotion_start_anticipation_ms = 100
        observed_prewarm_ctx.clear()
        t_turn0 = time.monotonic()
        ok_t, reason_t = svc.set_turn(0.5, 900)
        turn_elapsed_ms = (time.monotonic() - t_turn0) * 1000.0
        assert ok_t is True and reason_t is None
        assert turn_elapsed_ms >= 75.0
        assert turn_calls and turn_calls[-1][0] == "turn"
        assert turn_calls[-1][1]["speed_dps"] == 95.0
        assert observed_prewarm_ctx[0].nav_mode == "turning"
        assert observed_prewarm_ctx[0].yaw_rate_rps > 1.4
    finally:
        svc.stop()


def test_unified_pre_stop_lead_for_timed_walk_and_standing_turn(tmp_path: Path):
    """Timed walks (duration >= 700ms) and standing turns pre-stop ~0.28s before completion so
    ARDY's settling idle chunk lands right as motion reaches zero, without breaking short nav pulses."""
    svc = BackendService(
        {"vmc_idle": {"enabled": False, "manage_host_output": False}, "vision": {"enabled": False}},
        config_dir=tmp_path,
        dry_run=True,
    )
    try:
        state = {
            "active_axes": {},
            "fb": {"available": True, "velocity_z": 1.6, "velocity_x": 0.0, "angular_speed": 0.0, "angular_age_ms": 20.0},
            "heading": {"yaw_deg": 0.0, "target_yaw_deg": 90.0, "turning": False, "turn_speed_dps": 95.0},
        }

        class _StubOsc:
            def snapshot(self, *, include_parameters: bool = True) -> dict[str, Any]:
                return {"active_axes": dict(state["active_axes"])}

            def motion_feedback(self, *, max_age_ms: int = 2000) -> dict[str, Any]:
                return dict(state["fb"])

            def stop(self) -> None:
                return None

        class _StubSched:
            def snapshot(self) -> dict[str, Any]:
                return {"heading": dict(state["heading"])}

            def shutdown(self) -> None:
                return None

        svc.osc = _StubOsc()  # type: ignore[assignment]
        svc.scheduler = _StubSched()  # type: ignore[assignment]

        # 1) Long timed walk (1200ms): at 600ms left -> walking; at 200ms left -> pre-stop idle!
        svc._locomotion_cmd_duration_ms = 1200.0
        state["active_axes"] = {"move_vertical": {"value": 0.8, "remaining_ms": 600.0}}
        ctx_mid = svc._ardy_motion_context()
        assert ctx_mid.nav_mode == "walking" and ctx_mid.v_fwd_mps > 1.0

        state["active_axes"] = {"move_vertical": {"value": 0.8, "remaining_ms": 200.0}}
        ctx_pre = svc._ardy_motion_context()
        assert ctx_pre.nav_mode == "idle" and ctx_pre.v_fwd_mps == 0.0

        # 2) Short continuous navigation heartbeat (500ms): at 200ms left -> stays walking!
        svc._locomotion_cmd_duration_ms = 500.0
        ctx_nav = svc._ardy_motion_context()
        assert ctx_nav.nav_mode == "walking"

        # 3) Standing turn (95 dps): at 50 deg remaining -> turning; at 18 deg remaining -> pre-stop idle
        #    even while stale VRChat AngularY feedback is still non-zero!
        state["active_axes"] = {}
        state["fb"] = {"available": True, "velocity_z": 0.0, "velocity_x": 0.0, "angular_speed": -1.6, "angular_age_ms": 20.0}
        state["heading"] = {"yaw_deg": 40.0, "target_yaw_deg": 90.0, "turning": True, "turn_speed_dps": 95.0}
        ctx_turn_mid = svc._ardy_motion_context()
        assert ctx_turn_mid.nav_mode == "turning" and ctx_turn_mid.yaw_rate_rps > 1.4

        state["heading"] = {"yaw_deg": 72.0, "target_yaw_deg": 90.0, "turning": True, "turn_speed_dps": 95.0}
        ctx_turn_pre = svc._ardy_motion_context()
        assert ctx_turn_pre.nav_mode == "idle" and ctx_turn_pre.yaw_rate_rps == 0.0

        # 4) Raw VRChat FBT AngularY self-echo (e.g. -24.0 deg/s while standing still) must NEVER
        #    hijack idle into bogus turning/spin!
        state["heading"] = {"yaw_deg": 90.0, "target_yaw_deg": 90.0, "turning": False, "turn_speed_dps": 360.0}
        state["fb"] = {"available": True, "velocity_z": 0.0, "velocity_x": 0.0, "angular_speed": -24.0, "angular_age_ms": 15.0}
        ctx_echo = svc._ardy_motion_context()
        assert ctx_echo.nav_mode == "idle" and ctx_echo.yaw_rate_rps == 0.0
    finally:
        svc.stop()


def test_stale_branch_frame_null_during_long_walk_prefetch_never_corrupts_origin_and_clamps_vel():
    """Reproduces the exact NavMesh long-walk prefetch + regime_changed scenario:
    server already advanced to seq=2 (+8m) and echoes branch_frame=None; bridge must NOT
    subtract cur's old (+3.2m) anchor and must clamp raw VRChat velocity spikes."""
    def _walk_pose(z_start: float, z_end: float, frames: int = 40) -> dict[str, Any]:
        pose = _make_fake_pose(frames=frames)
        for i in range(frames):
            z = z_start + (z_end - z_start) * (i / max(1, frames - 1))
            pose["root_positions"][i][2] = z
        return pose

    class _NavWalkClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._seq = 0

        def health(self, *, timeout_s: float = 1.0) -> dict[str, Any]:
            return {"ready": True, "pcvr_supported": True, "text_encoder_mode": "minilm_onnx"}

        def step(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
            self.calls.append(dict(payload))
            self._seq += 1
            if self._seq == 1:
                return {"ok": True, "seq": 1, "fps": 20.0, "branch_frame": None, "pose": _walk_pose(0.0, 4.0)}
            if self._seq == 2:
                return {"ok": True, "seq": 2, "fps": 20.0, "branch_frame": None, "pose": _walk_pose(4.0, 8.0)}
            # Seq 3: stale branch_seq=1 rejected by server -> echoes branch_frame=None, continues from 8.0m!
            return {"ok": True, "seq": 3, "fps": 20.0, "branch_frame": None, "pose": _walk_pose(8.0, 8.0)}

    now = [100.0]
    ctx = [MotionContext(v_fwd_mps=-5.5, v_right_mps=4.2, yaw_rate_rps=9.0, nav_mode="walking")]
    client = _NavWalkClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, prefetch_lead_s=0.9),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    # 1) Chunk 1 (0 -> 4m) with extreme raw velocity spikes -> clamped inside /pcvr/step bounds!
    assert bridge.step_once_for_test() is True
    assert -3.8 <= client.calls[0]["v_fwd_mps"] <= 5.2
    assert -3.8 <= client.calls[0]["v_right_mps"] <= 3.8
    assert -6.0 <= client.calls[0]["yaw_rate_rps"] <= 6.0

    # 2) Advance to prefetch window -> prefetches seq=2 (4 -> 8m) into _next_chunk
    now[0] = 101.2
    assert bridge.step_once_for_test() is True
    assert len(client.calls) == 2

    # 3) NavMesh suddenly stops (walking -> idle) while cur=seq 1 is still playing;
    #    server declines stale branch_seq=1 with branch_frame=None at 8.0m!
    ctx[0] = MotionContext(nav_mode="idle")
    now[0] = 101.3
    assert bridge.step_once_for_test() is True
    frame = bridge.latest_frame()
    assert frame is not None
    # Hip stays cleanly centered near (0, 0) instead of jumping +4.8m and tripping SafetyConfig!
    assert math.hypot(frame.devices["hip"].position[0], frame.devices["hip"].position[2]) < 0.08
    validate_frame(frame, SafetyConfig())


def test_dual_chunk_live_crossfade_and_stride_scale_velocity_compensation(tmp_path: Path):
    """Verify: (1) outgoing chunk keeps advancing during crossfade instead of freezing into a statue,
    (2) hand jump > 25cm widens crossfade to 340ms, (3) walking velocity sent to motion-service is
    compensated by 1 / stride_scale, and (4) service lookahead uses calibrated 3.8/2.85 gains."""
    # 1) Outgoing moving chunk continues advancing during crossfade (not frozen at cutover frame)
    now = [10.0]
    ctx = [MotionContext(v_fwd_mps=2.66, nav_mode="walking")]

    class _MovingClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._seq = 0

        def health(self, *, timeout_s: float = 1.0) -> dict[str, Any]:
            return {"ready": True, "pcvr_supported": True, "text_encoder_mode": "minilm_onnx"}

        def step(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
            self.calls.append(dict(payload))
            self._seq += 1
            pose = _make_fake_pose(frames=40)
            if self._seq == 1:
                # Outgoing chunk smoothly lifts right arm (joint 8) across frames 0..39
                for i in range(40):
                    ang = math.radians(-5.0 - 2.0 * i)
                    c, s = math.cos(ang), math.sin(ang)
                    pose["local_rot_mats"][i][8] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
            else:
                # Incoming chunk has right arm raised +90 deg -> >25 cm hand gap vs neutral!
                ang = math.radians(85.0)
                c, s = math.cos(ang), math.sin(ang)
                for i in range(40):
                    pose["local_rot_mats"][i][8] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
            return {"ok": True, "seq": self._seq, "fps": 20.0, "branch_frame": payload.get("branch_frame"), "pose": pose}

    client = _MovingClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, crossfade_ms=300),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    # Stride-scale compensation: 2.66 / 0.8314 ≈ 3.20 m/s, and jog prompt selected!
    assert 3.05 <= client.calls[0]["v_fwd_mps"] <= 3.35
    assert "jogs forward" in client.calls[0]["prompt"]
    f0 = bridge.latest_frame()
    assert f0 is not None

    # Switch to explicit prompt -> arrives before branch_frame, promotes at cutover,
    # hand jump > 25cm must widen blend to 340ms AND retain live _blend_from_chunk!
    bridge.set_prompt("A person waves happily.", duration_s=3.0)
    now[0] = 10.2
    assert bridge.step_once_for_test() is True
    now[0] = 10.95  # promote past branch_frame=16 (0.80s)
    f_cut = bridge.latest_frame()
    assert f_cut is not None
    assert bridge._blend_from_chunk is not None
    assert bridge._blend_duration_s >= 0.33

    # 2) Service lookahead defaults to VRChat calibrated 3.80/2.85 m/s gains and auto-calibrates on steady feedback
    svc = BackendService(
        {"vmc_idle": {"enabled": False, "manage_host_output": False}, "vision": {"enabled": False}},
        config_dir=tmp_path,
        dry_run=True,
    )
    try:
        class _SpeedOsc:
            def __init__(self) -> None:
                self.fb: dict[str, Any] = {"available": False}

            def snapshot(self, *, include_parameters: bool = True) -> dict[str, Any]:
                return {"active_axes": {"move_vertical": {"value": 0.7, "remaining_ms": 600.0}}}

            def motion_feedback(self, *, max_age_ms: int = 2000) -> dict[str, Any]:
                return dict(self.fb)

            def stop(self) -> None:
                return None

        osc = _SpeedOsc()
        svc.osc = osc  # type: ignore[assignment]
        # Before first velocity packet -> calibrated 4.0 * (0.7 - 0.1) / 0.9 = 2.6667 m/s!
        ctx_init = svc._ardy_motion_context()
        assert 2.60 <= ctx_init.v_fwd_mps <= 2.74
        # During early acceleration ramp (<0.40s or vz jumping 0.45 -> 1.40), EMA must NOT get poisoned!
        osc.fb = {"available": True, "velocity_z": 0.45, "velocity_x": 0.0}
        ctx_accel = svc._ardy_motion_context()
        assert 2.60 <= ctx_accel.v_fwd_mps <= 2.74
        g_before = svc._vrc_fwd_max_mps
        osc.fb = {"available": True, "velocity_z": 1.40, "velocity_x": 0.0}
        svc._ardy_motion_context()
        assert svc._vrc_fwd_max_mps == g_before
        # Steady slower world (>=0.40s elapsed & steady plateau vz=1.40 at axis=0.7 -> 2.10 m/s max) -> EMA adapts smoothly!
        svc._locomotion_cmd_started_mono -= 0.50
        svc._ardy_motion_context()
        assert svc._vrc_fwd_max_mps < g_before
    finally:
        svc.stop()


def test_ardy_root_velocity_closed_loop_joystick_drive(tmp_path: Path):
    """Verify exact VRChat deadzone/linear mapping, ARDY root velocity extraction with 60 ms
    feedforward, zero-slide standstill start, lateral sway gating, monotonic decel tail,
    wall-block guard, and instant emergency stop."""
    import time
    from neko_anyadance_body.backend.ardy_retarget import compute_local_root_velocities
    from neko_anyadance_body.backend.service import vrc_axis_to_speed_mps, vrc_speed_mps_to_axis

    # 1) Exact live-measured VRChat linear curve (deadzone 0.10, fwd max 4.0 m/s, right max 3.0 m/s)
    assert vrc_axis_to_speed_mps(0.08, 4.0) == 0.0
    assert abs(vrc_axis_to_speed_mps(0.20, 4.0) - (4.0 / 9.0)) < 1e-4
    assert abs(vrc_axis_to_speed_mps(0.70, 4.0) - (8.0 / 3.0)) < 1e-4
    assert abs(vrc_axis_to_speed_mps(1.00, 4.0) - 4.0) < 1e-4
    assert abs(vrc_axis_to_speed_mps(0.70, 3.0) - 2.0) < 1e-4
    assert vrc_speed_mps_to_axis(0.02, 4.0) == 0.0
    assert abs(vrc_speed_mps_to_axis(2.0, 4.0) - 0.55) < 1e-4
    assert abs(vrc_speed_mps_to_axis(-2.0, 3.0) - (-0.70)) < 1e-4

    # 2) Per-frame scaled local root velocity extraction (heading=0 and heading=+90 deg CCW)
    anchors_fwd = [(0.0, (0.0, i * 0.12)) for i in range(10)]  # +2.4 m/s along +Z at 20 Hz
    vels_fwd = compute_local_root_velocities(anchors_fwd, fps=20.0, scale=0.8314)
    assert abs(vels_fwd[5][0] - (2.4 * 0.8314)) < 1e-3
    assert abs(vels_fwd[5][1]) < 1e-6

    anchors_rot90 = [(math.pi / 2.0, (i * 0.10, 0.0)) for i in range(10)]  # heading +90° faces +X -> forward +2.0 m/s
    vels_rot90 = compute_local_root_velocities(anchors_rot90, fps=20.0, scale=1.0)
    assert abs(vels_rot90[5][0] - 2.0) < 1e-3
    assert abs(vels_rot90[5][1]) < 1e-6

    # 2b) Real ArdyMotionBridge.sample_root_velocity(lead_s=0.06) returns scaled velocity & blends on cutover
    now_b = [20.0]
    ctx_b = [MotionContext(v_fwd_mps=2.5, nav_mode="walking")]

    class _WalkVelClient:
        def health(self, *, timeout_s: float = 1.0) -> dict[str, Any]:
            return {"ready": True, "pcvr_supported": True, "text_encoder_mode": "minilm_onnx"}

        def step(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
            pose = _make_fake_pose(frames=40)
            for i in range(40):
                pose["root_positions"][i][2] = i * 0.15  # +3.0 m/s in ARDY source skeleton
            return {"ok": True, "seq": 1, "fps": 20.0, "branch_frame": None, "pose": pose}

    b_vel = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx_b[0],
        client=_WalkVelClient(),
        clock=lambda: now_b[0],
    )
    assert b_vel.step_once_for_test() is True
    vf_s, vr_s, reg_s, ok_s = b_vel.sample_root_velocity(lead_s=0.06)
    assert ok_s is True and reg_s == "walking"
    assert abs(vf_s - (3.0 * b_vel.retargeter._scale)) < 0.05
    assert abs(vr_s) < 1e-4

    # 3) Closed-loop follower with ArdyMotionBridge + BackendService
    svc = BackendService(
        {"vmc_idle": {"enabled": False, "manage_host_output": False}, "vision": {"enabled": False}},
        config_dir=tmp_path,
        dry_run=True,
    )
    try:
        class _RecordingOsc:
            def __init__(self) -> None:
                self.axes_calls: list[tuple[dict[str, float], float]] = []
                self.stop_calls: int = 0
                self.fb: dict[str, Any] = {"available": False}

            def snapshot(self, *, include_parameters: bool = True) -> dict[str, Any]:
                return {"active_axes": {}}

            def motion_feedback(self, *, max_age_ms: int = 2000) -> dict[str, Any]:
                return dict(self.fb)

            def set_axes(self, axes: dict[str, float], duration_s: float) -> tuple[bool, str | None]:
                self.axes_calls.append((dict(axes), duration_s))
                return True, None

            def stop_axes(self, axes: Any = None) -> tuple[bool, str | None]:
                self.stop_calls += 1
                return True, None

            def stop_all_axes(self) -> tuple[bool, str | None]:
                self.stop_calls += 1
                return True, None

            def stop(self) -> None:
                return None

        vel_state = {"vf": 0.0, "vr": 0.0, "regime": "idle", "active": True}

        class _LiveArdyStub:
            def __init__(self) -> None:
                self.wakes = 0

            def is_active(self) -> bool:
                return vel_state["active"]

            def is_standing_idle(self) -> bool:
                return vel_state["active"] and vel_state["regime"] == "idle"

            def notify_context_changed(self) -> None:
                self.wakes += 1

            def sample_root_velocity(self, *, lead_s: float = 0.06) -> tuple[float, float, str, bool]:
                return (vel_state["vf"], vel_state["vr"], vel_state["regime"], vel_state["active"])

            def snapshot(self) -> dict[str, Any]:
                return {"enabled": True, "state": "active" if vel_state["active"] else "offline"}

            def stop(self) -> None:
                return None

        osc = _RecordingOsc()
        ardy = _LiveArdyStub()
        svc.osc = osc  # type: ignore[assignment]
        svc.ardy = ardy  # type: ignore[assignment]

        # Start walk from standstill -> non-blocking (< 50 ms), keeps VRChat joystick 0.0 while ARDY is still idle!
        t0 = time.monotonic()
        ok, err = svc.set_locomotion(0.7, 0.0, 1000)
        assert ok is True and err is None
        assert (time.monotonic() - t0) < 0.05
        assert ardy.wakes >= 1
        # ARDY context immediately sees calibrated target speed ~2.67 m/s even though VRChat joystick is 0.0!
        ctx_wait = svc._ardy_motion_context()
        assert ctx_wait.nav_mode == "walking" and 2.60 <= ctx_wait.v_fwd_mps <= 2.74
        # Follower step while ARDY still idle -> zero OSC axes sent (zero premature slide!)
        t_base = time.monotonic()
        assert svc._step_ardy_vel_drive(t_base + 0.10) is True
        assert len(osc.axes_calls) == 0

        # ARDY transitions to walking with scaled root vel 2.0 m/s + spurious lateral hip sway 0.28 m/s
        vel_state.update({"vf": 2.0, "vr": 0.28, "regime": "walking"})
        assert svc._step_ardy_vel_drive(t_base + 0.30) is True
        assert len(osc.axes_calls) == 1
        axes_sent, ttl = osc.axes_calls[-1]
        assert abs(axes_sent["move_vertical"] - 0.55) < 1e-3  # 0.10 + 0.90*(2.0/4.0)
        assert axes_sent["move_horizontal"] == 0.0  # lateral sway strictly gated out!
        assert ttl <= 0.15

        # Status telemetry exposes live vel_drive readings
        st = svc.ardy_status()
        assert st["vel_drive"]["active"] is True
        assert abs(st["vel_drive"]["last_axis_vertical"] - 0.55) < 1e-3

        # Wall-block guard: pushing >= 0.45 s while VRChat VelocityZ stuck at 0.0 -> context drops to idle!
        svc._vel_drive_nonzero_since = time.monotonic() - 0.60
        osc.fb = {"available": True, "velocity_z": 0.02, "velocity_x": 0.0}
        ctx_wall = svc._ardy_motion_context()
        assert ctx_wall.nav_mode == "idle"

        # Natural expiry -> monotonic deceleration tail follows ARDY slowing down 1.0 -> 0.4 -> 0.0
        osc.fb = {"available": False}
        vel_state.update({"vf": 1.0, "vr": 0.0, "regime": "idle"})
        assert svc._step_ardy_vel_drive(t_base + 1.35) is True  # expires_at was t_base + 0.30 + 1.00 = +1.30
        assert svc._locomotion_intent is None
        assert svc._locomotion_decel_tail is not None
        assert abs(osc.axes_calls[-1][0]["move_vertical"] - 0.325) < 1e-3  # 0.10 + 0.90*(1.0/4.0)

        # Decel tail must NEVER re-accelerate even if ARDY spikes up!
        vel_state["vf"] = 2.4
        assert svc._step_ardy_vel_drive(t_base + 1.40) is True
        assert abs(osc.axes_calls[-1][0]["move_vertical"] - 0.325) < 1e-3

        # Emergency stop_movement() immediately wipes decel tail and zeroes OSC!
        stops_before = osc.stop_calls
        ok_stop, _ = svc.stop_movement()
        assert ok_stop is True
        assert svc._locomotion_decel_tail is None
        assert osc.stop_calls > stops_before
    finally:
        svc.stop()


def test_zero_freeze_prompt_switch_near_chunk_end_and_natural_braking_prompt():
    """Verify: (1) set_prompt near the end of cur preserves _next_chunk (zero playback freeze)
    and branches off _next_chunk seamlessly; (2) walking -> idle uses a natural braking prompt
    without self-interrupting mid-stop."""
    now = [10.0]
    ctx = [MotionContext(nav_mode="idle")]

    class _SeqClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._seq = 0

        def health(self, *, timeout_s: float = 1.0) -> dict[str, Any]:
            return {"ready": True, "pcvr_supported": True, "text_encoder_mode": "minilm_onnx"}

        def step(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
            self.calls.append(dict(payload))
            self._seq += 1
            return {
                "ok": True,
                "seq": self._seq,
                "fps": 20.0,
                "branch_frame": payload.get("branch_frame"),
                "pose": _make_fake_pose(frames=40),
            }

    client = _SeqClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, prefetch_lead_s=0.90),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    # 1) Chunk 1 (seq=1) + prefetch Chunk 2 (seq=2) into _next_chunk
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    now[0] = 11.20
    assert bridge.step_once_for_test() is True
    assert bridge._next_chunk is not None and bridge._next_chunk.seq == 2

    # 2) Trigger prompt switch with only 0.20s left on cur -> _next_chunk MUST NOT be wiped!
    now[0] = 11.80
    bridge.set_prompt("A person throws crisp boxing punches.", duration_s=4.0)
    assert bridge._next_chunk is not None and bridge._next_chunk.seq == 2
    # Producer branches off seq=2 (nxt) and queues chunk 3 in _queued_after_next while cur finishes!
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["branch_seq"] == 2
    assert bridge._queued_after_next is not None and bridge._queued_after_next.seq == 3

    # 3) Cur ends at t=12.05 -> promotes seq=2 smoothly (0 ms freeze!) and slides seq=3 into _next_chunk!
    now[0] = 12.05
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk is not None and bridge._current_chunk.seq == 2
    assert bridge._next_chunk is not None and bridge._next_chunk.seq == 3

    # 4) Walking -> idle generates a natural braking prompt (is_braking=True) and does not self-interrupt!
    bridge.clear_prompt()
    ctx[0] = MotionContext(v_fwd_mps=2.6, nav_mode="walking")
    now[0] = 12.10
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["constraint_mode"] == "waypoints"
    assert bridge._current_chunk is not None and bridge._current_chunk.regime == "walking"

    ctx[0] = MotionContext(nav_mode="idle")
    now[0] = 12.50
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["constraint_mode"] == "waypoints"
    assert client.calls[-1]["v_fwd_mps"] == 0.0
    assert 0.90 <= float(client.calls[-1].get("ramp_s") or 0.0) <= 1.15
    assert client.calls[-1]["cfg_text"] == 2.0
    assert "slows down from jogging" in client.calls[-1]["prompt"]
    assert bridge._current_chunk is not None and bridge._current_chunk.is_braking is True
    # Next poll 100ms later must NOT treat braking prompt as active_mismatch!
    now[0] = 12.60
    assert bridge.step_once_for_test() is False


def test_low_hip_natural_standup_transition_and_antistuck_reanchor():
    """Exiting lying/crouching expressive pose must generate natural free-mode rising chunks
    without hitting idle_crouch_drift watchdog, return smoothly to calm idle once upright,
    and trigger an 800 ms anti-stuck reanchor if still low after 2 rising chunks."""
    floor_y = float(min(CORE27_NEUTRAL_JOINTS[22, 1], CORE27_NEUTRAL_JOINTS[26, 1]))
    stand_y = -floor_y

    def _pose_with_root_y(y0: float, y1: float) -> dict[str, Any]:
        pose = _make_fake_pose(frames=40)
        for i in range(40):
            t = i / 39.0
            pose["root_positions"][i][1] = y0 + (y1 - y0) * t
        return pose

    class _ScriptedRiseClient:
        def __init__(self, y_pairs: list[tuple[float, float]]) -> None:
            self.calls: list[dict[str, Any]] = []
            self._pairs = list(y_pairs)
            self._seq = 0

        def health(self, *, timeout_s: float = 1.0) -> dict[str, Any]:
            return {"ready": True, "pcvr_supported": True, "text_encoder_mode": "minilm_onnx"}

        def step(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
            self.calls.append(dict(payload))
            idx = min(self._seq, len(self._pairs) - 1)
            self._seq += 1
            y0, y1 = self._pairs[idx]
            return {
                "ok": True,
                "seq": self._seq,
                "fps": 20.0,
                "branch_frame": payload.get("branch_frame"),
                "pose": _pose_with_root_y(y0, y1),
            }

    # Case A: lying -> 1st rise reaches crouch -> 2nd rise still crouched -> 3rd triggers anti-stuck reset
    now = [100.0]
    client_a = _ScriptedRiseClient([
        (stand_y, stand_y),  # seq 1: initial standing idle
        (stand_y, 0.0),      # seq 2: explicit lie-down (ends at hip_ratio ~ 0.26 < 0.45)
        (0.0, 0.45),         # seq 3: rising #1 (lying -> crouch, hip_ratio ~ 0.61 < 0.82)
        (0.45, 0.45),        # seq 4: rising #2 (stuck crouching)
        (stand_y, stand_y),  # seq 5: anti-stuck reanchor back to upright
    ])
    bridge_a = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, prefetch_lead_s=0.90),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        client=client_a,
        clock=lambda: now[0],
    )
    assert bridge_a.step_once_for_test() is True
    assert bridge_a.latest_frame() is not None

    # Lie down explicitly
    bridge_a.set_prompt("A person lies flat on their back on the floor.", duration_s=1.2)
    now[0] += 0.20
    assert bridge_a.step_once_for_test() is True
    # Promote lying chunk (branch_frame=16 -> 0.80 s)
    now[0] += 0.70
    assert bridge_a.latest_frame() is not None
    assert bridge_a._current_chunk is not None and bridge_a._current_chunk.seq == 2

    # Explicit prompt expires -> advance into prefetch window -> MUST generate lying-push-up rising chunk #1!
    now[0] += 1.25
    assert bridge_a.step_once_for_test() is True
    assert client_a.calls[-1]["reset_history"] is False
    assert client_a.calls[-1]["constraint_mode"] == "free"
    assert client_a.calls[-1]["history_frames"] == 4
    assert "lying on the floor" in client_a.calls[-1]["prompt"]
    assert bridge_a.snapshot()["rejected_chunks"] == 0
    assert bridge_a._next_chunk is not None and bridge_a._next_chunk.is_rising is True

    # Promote rising #1 -> must NOT self-interrupt while playing!
    now[0] += 0.80
    assert bridge_a.latest_frame() is not None
    assert bridge_a._current_chunk is not None and bridge_a._current_chunk.is_rising is True
    assert bridge_a.step_once_for_test() is False

    # Prefetch after rising #1 (ended crouching ~0.61) -> rising #2 uses crouching prompt!
    now[0] += 1.20
    assert bridge_a.step_once_for_test() is True
    assert client_a.calls[-1]["reset_history"] is False
    assert client_a.calls[-1]["constraint_mode"] == "free"
    assert "from crouching" in client_a.calls[-1]["prompt"]
    assert bridge_a._next_chunk is not None and bridge_a._next_chunk.is_rising is True

    # Promote rising #2 -> still crouched at end -> anti-stuck fallback resets cleanly!
    now[0] += 0.85
    assert bridge_a.latest_frame() is not None
    now[0] += 1.20
    assert bridge_a.step_once_for_test() is True
    assert client_a.calls[-1]["reset_history"] is True
    assert "stands calmly" in client_a.calls[-1]["prompt"]
    assert bridge_a._next_chunk is not None and bridge_a._next_chunk.reanchored is True
    assert bridge_a._next_chunk.is_rising is False
    assert bridge_a.snapshot()["reanchor_count"] == 1
    assert bridge_a._rising_chain_len == 0

    # Case B: lying -> 1st rise succeeds upright -> next chunk seamlessly resumes calm idle waypoints!
    now_b = [200.0]
    client_b = _ScriptedRiseClient([
        (stand_y, stand_y),  # seq 1: standing idle
        (stand_y, 0.0),      # seq 2: lying down
        (0.0, stand_y),      # seq 3: rising #1 reaches upright (hip_ratio = 1.0)
        (stand_y, stand_y),  # seq 4: calm idle waypoints
    ])
    bridge_b = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, prefetch_lead_s=0.90),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        client=client_b,
        clock=lambda: now_b[0],
    )
    assert bridge_b.step_once_for_test() is True
    assert bridge_b.latest_frame() is not None
    bridge_b.set_prompt("A person lies flat on the floor.", duration_s=1.2)
    now_b[0] += 0.20
    assert bridge_b.step_once_for_test() is True
    now_b[0] += 0.70
    assert bridge_b.latest_frame() is not None
    now_b[0] += 1.25
    assert bridge_b.step_once_for_test() is True
    assert bridge_b._next_chunk is not None and bridge_b._next_chunk.is_rising is True
    now_b[0] += 0.80
    assert bridge_b.latest_frame() is not None
    now_b[0] += 1.20
    assert bridge_b.step_once_for_test() is True
    assert client_b.calls[-1]["reset_history"] is False
    assert client_b.calls[-1]["constraint_mode"] == "free"
    assert client_b.calls[-1]["cfg_text"] == 2.0
    assert client_b.calls[-1]["history_frames"] == 4
    assert "stands calmly" in client_b.calls[-1]["prompt"]
    assert bridge_b._next_chunk is not None and bridge_b._next_chunk.is_rising is False
    assert bridge_b._next_chunk.stabilize_mode == "idle"
    assert bridge_b._rising_chain_len == 0
    assert bridge_b.snapshot()["rejected_chunks"] == 0


def test_native_ardy_alignment_midpoint_expiry_stooped_bow_and_arbitrary_branch():
    """Verify native-ARDY alignment:
    1) Steady idle uses constraint_mode='free', cfg_text=2.0, history_frames=4;
    2) Adaptive lead branches on arbitrary non-%4 frame based on measured gen_ms EMA;
    3) Normal prefetch checks expiry at next-chunk midpoint (no duplicate extra 2s bow chunk);
    4) Stooped waist-bow (high hip, tilted/low head) triggers back-straightening rising chunk."""
    now = [100.0]

    def _bow_pose(pitch_deg: float) -> dict[str, Any]:
        pose = _make_fake_pose(frames=40)
        r = math.radians(pitch_deg)
        c, s = math.cos(r), math.sin(r)
        rx = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
        for i in range(40):
            # Bend Spine (joint 1) forward by pitch_deg -> hips stay high (~1.07 m), head drops & tilts!
            pose["local_rot_mats"][i][1] = rx
        return pose

    class _NativeClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._seq = 0
            self.gen_ms = 210.0
            self.next_pitch = 0.0

        def health(self, *, timeout_s: float = 1.0) -> dict[str, Any]:
            return {"ready": True, "pcvr_supported": True, "text_encoder_mode": "minilm_onnx"}

        def step(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
            self.calls.append(dict(payload))
            self._seq += 1
            return {
                "ok": True,
                "seq": self._seq,
                "fps": 20.0,
                "generation_ms": self.gen_ms,
                "branch_frame": payload.get("branch_frame"),
                "pose": _bow_pose(self.next_pitch),
            }

    client = _NativeClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, prefetch_lead_s=0.90, branch_lead_frames=12),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        client=client,
        clock=lambda: now[0],
    )
    # 1) Initial calm idle -> free + cfg_text=2.0
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["constraint_mode"] == "free"
    assert client.calls[-1]["cfg_text"] == 2.0
    assert bridge.latest_frame() is not None

    # 2) Prefetch next idle chunk -> ALWAYS history_frames=4 (native DEFAULT_HISTORY_CROP_LENGTH=4)
    now[0] += 1.15
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["history_frames"] == 4
    assert client.calls[-1]["constraint_mode"] == "free"
    assert client.calls[-1]["cfg_text"] == 2.0
    now[0] += 0.90
    assert bridge.latest_frame() is not None  # promotes seq=2 with 0 ms native splice!
    assert bridge._blend_duration_s == 0.0

    # 3) Explicit bow prompt with duration_s=2.4 -> adaptive lead from gen_ms_ema=210ms (+110ms = 320ms -> 7 frames!)
    #    cur_frame at t+0.15s is 3 -> raw_bf = 3 + 7 = 10 (arbitrary non-%4 frame!)
    client.next_pitch = 65.0
    bridge.set_prompt("A person bows deeply politely.", duration_s=2.4)
    now[0] += 0.15
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["branch_frame"] == 10  # arbitrary non-%4 frame!
    assert client.calls[-1]["constraint_mode"] == "free"
    assert client.calls[-1]["cfg_text"] == 2.0  # 显式表演也使用网页默认权重。

    # Promote bow chunk at branch boundary t=0.50s (now = 102.55s; explicit expires at 104.45s)
    now[0] += 0.40
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk is not None and bridge._current_chunk.explicit is True
    # Cross-mode idle -> expressive smoothly widens blend instead of 0ms snap
    assert bridge._blend_duration_s >= 0.20

    # 4) Advance into prefetch window at t_bow + 1.15s (now = 103.75s, STILL 0.70s BEFORE expiry at 104.45s!):
    #    Next chunk midpoint is 103.75 + 0.80 + 0.975 = 105.525s >= 104.45s -> MUST NOT duplicate bow!
    #    AND because bow chunk has hip_y ~ 1.07 (high) but head bowed 65 deg -> MUST trigger stooped-torso rise!
    client.next_pitch = 0.0
    now[0] += 1.15
    assert bridge.step_once_for_test() is True
    assert "straightens their back" in client.calls[-1]["prompt"]
    assert client.calls[-1]["constraint_mode"] == "free"
    assert bridge._next_chunk is not None and bridge._next_chunk.is_rising is True


def test_atomic_yaw_handoff_bridge_composite_and_scheduler_end_to_end():
    """End-to-end Option 2 test: ARDY expressive spin (+65 deg) -> idle hands off +65 deg atomically
    via FrameState.yaw_handoff_rad into BodyScheduler._yaw_rad with 0.0 deg SteamVR output discontinuity
    (including across dual-chunk crossfade) and zero double-application."""
    from neko_anyadance_body.backend.ardy_retarget import _quat_angle_deg
    from neko_anyadance_body.backend.config import BodyConfig
    from neko_anyadance_body.backend.scheduler import BodyScheduler

    now = [100.0]

    def _spun_pose(yaw_deg: float) -> dict[str, Any]:
        pose = _make_fake_pose(frames=40)
        ry = _ry(yaw_deg)
        rad = math.radians(yaw_deg)
        for i in range(40):
            pose["local_rot_mats"][i][0] = ry
            pose["root_heading"][i] = rad
        return pose

    class _SpinClient:
        def __init__(self) -> None:
            self._seq = 0
            self.yaw_deg = 0.0

        def health(self, *, timeout_s: float = 1.0) -> dict[str, Any]:
            return {"ready": True, "pcvr_supported": True, "text_encoder_mode": "minilm_onnx"}

        def step(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
            self._seq += 1
            return {
                "ok": True,
                "seq": self._seq,
                "fps": 20.0,
                "generation_ms": 180.0,
                "branch_frame": payload.get("branch_frame"),
                "pose": _spun_pose(self.yaw_deg),
            }

    client = _SpinClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, prefetch_lead_s=0.90),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        client=client,
        clock=lambda: now[0],
    )
    composite = CompositeIdleSource(bridge, _FakeFallbackSource(), crossfade_ms=200, clock=lambda: now[0])
    sched = BodyScheduler(BodyConfig(), idle_frame_source=composite, clock=lambda: now[0])
    sched._enabled = True
    sched._state = "idle"

    def _tick_world() -> FrameState:
        sched._sample_idle_relay()
        sched._output_frame = sched._frame.clone()
        sched._apply_play_space_yaw()
        return sched._output_frame.clone()

    # 1) Initial idle at 0 deg
    assert bridge.step_once_for_test() is True
    w0 = _tick_world()
    assert abs(sched._yaw_rad) < 1e-6

    # 2) Expressive spin to +65 deg (no handoff during expressive!)
    client.yaw_deg = 65.0
    bridge.set_prompt("A person turns gracefully to the left.", duration_s=1.5)
    now[0] += 0.20
    assert bridge.step_once_for_test() is True
    now[0] += 0.50  # promote expressive chunk (starts 220ms mode crossfade)
    _tick_world()
    now[0] += 0.30  # crossfade finishes -> hip now at +65 deg
    w_exp = _tick_world()
    assert abs(sched._yaw_rad) < 1e-6  # still 0 during expressive!
    assert _quat_angle_deg(w0.devices["hip"].rotation, w_exp.devices["hip"].rotation) > 60.0

    # 3) Explicit expires -> prefetches calm idle at +65 deg -> emits +65 deg atomic yaw handoff!
    now[0] += 1.00
    assert bridge.step_once_for_test() is True
    assert bridge._next_chunk is not None
    assert abs(math.degrees(bridge._next_chunk.yaw_handoff_rad) - 65.0) < 1e-3

    # Right before cutover (still expressive) -> yaw_rad still 0
    now[0] += 0.60
    w_before = _tick_world()
    assert abs(sched._yaw_rad) < 1e-6

    # Cross cutover into idle -> scheduler atomically absorbs +65 deg on the EXACT cutover frame!
    now[0] += 0.25
    w_after = _tick_world()
    assert abs(math.degrees(sched._yaw_rad) - 65.0) < 1e-3
    assert abs(math.degrees(sched._yaw_target_rad) - 65.0) < 1e-3
    # SteamVR Frame-3 output is strictly continuous across the handoff (even during 220ms mode crossfade!)
    assert _quat_angle_deg(w_before.devices["hip"].rotation, w_after.devices["hip"].rotation) < 1e-2
    assert _quat_angle_deg(w_before.devices["hmd"].rotation, w_after.devices["hmd"].rotation) < 1e-2

    # Subsequent tick mid-crossfade & post-crossfade must NOT double-apply handoff or drift yaw!
    now[0] += 0.10
    w_mid = _tick_world()
    assert abs(math.degrees(sched._yaw_rad) - 65.0) < 1e-3
    assert _quat_angle_deg(w_before.devices["hip"].rotation, w_mid.devices["hip"].rotation) < 1e-2

    now[0] += 0.30
    w_done = _tick_world()
    assert abs(math.degrees(sched._yaw_rad) - 65.0) < 1e-3
    assert _quat_angle_deg(w_before.devices["hip"].rotation, w_done.devices["hip"].rotation) < 1e-2


def test_living_idle_interleaves_ambient_motion_and_returns_calmly():
    from neko_anyadance_body.backend.ardy_bridge import DEFAULT_ARDY_PROMPT, LIVING_IDLE_PROMPTS

    now = [100.0]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(
            enabled=True,
            living_idle=True,
            living_idle_interval_s=4.0,
            prefetch_lead_s=0.90,
        ),
        BodyProfile(),
        SafetyConfig(),
        context_provider=lambda: MotionContext(),
        client=client,
        clock=lambda: now[0],
    )
    bridge._living_idle_rng.seed(7)
    bridge._next_living_idle_wait_s = 4.0

    # Chunk 1: initial calm idle.
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["prompt"] == DEFAULT_ARDY_PROMPT
    assert bridge.latest_frame() is not None

    # Chunk 2 (at +1.5 s): still calm idle; starts calm-idle timer at t=101.5.
    now[0] += 1.5
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["prompt"] == DEFAULT_ARDY_PROMPT

    # Promote chunk 2 and advance past living_idle_interval_s (4.0 s).
    now[0] += 0.6
    assert bridge.latest_frame() is not None
    # Simulate calm chunks until calm timer exceeds 4.0 s.
    triggered_prompt = None
    for _ in range(5):
        now[0] += 1.3
        assert bridge.latest_frame() is not None
        if bridge.step_once_for_test():
            last_call = client.calls[-1]
            if last_call["prompt"] in LIVING_IDLE_PROMPTS:
                triggered_prompt = last_call["prompt"]
                assert last_call["constraint_mode"] == "free"
                assert last_call["cfg_text"] == 2.0
                break
        now[0] += 0.65
        assert bridge.latest_frame() is not None
    assert triggered_prompt in LIVING_IDLE_PROMPTS
    assert bridge.snapshot()["living_idle_count"] == 1

    # Promote the living-idle chunk and verify it is NOT interrupted mid-chunk!
    now[0] += 0.85
    assert bridge.latest_frame() is not None
    assert bridge.snapshot()["living_idle_active"] is True
    now[0] += 0.25
    assert bridge.step_once_for_test() is False  # does not trigger regime_changed!

    # Near end of living-idle chunk -> seamlessly prefetches calm standing idle again.
    now[0] += 1.00
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["prompt"] == DEFAULT_ARDY_PROMPT

    # Disabling living_idle suppresses future ambient triggers.
    snap_off = bridge.set_living_idle(False)
    assert snap_off["living_idle"] is False
    for _ in range(6):
        now[0] += 1.3
        assert bridge.latest_frame() is not None
        bridge.step_once_for_test()
        now[0] += 0.7
        assert bridge.latest_frame() is not None
    assert bridge.snapshot()["living_idle_count"] == 1


def test_navigator_turn_syncs_ardy_turning_and_vel_drive_fallback_is_gentle(tmp_path):
    """回归：NavMesh 10 Hz 原地转向必须平滑限速并把角速度喂给 ARDY（消除 360°/s 雕像打滑旋转），
    且 vel_drive 起步宽限超时后只能温和低速兜底而非爆冲 4 m/s。"""
    import time
    from neko_anyadance_body.backend.service import BackendService

    svc = BackendService(
        {"vmc_idle": {"enabled": False, "manage_host_output": False}, "vision": {"enabled": False}},
        config_dir=tmp_path,
        dry_run=True,
    )

    class _TurnSched:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def submit(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
            self.calls.append((kind, dict(payload)))
            return {"accepted": True}

        def snapshot(self) -> dict[str, Any]:
            return {"heading": {"yaw_deg": 0.0, "target_yaw_deg": 4.0, "turning": True, "turn_speed_dps": 100.0}}

    class _IdleArdy:
        def __init__(self) -> None:
            self.wakes = 0
            self.regime = "idle"

        def is_active(self) -> bool:
            return True

        def is_standing_idle(self) -> bool:
            return self.regime == "idle"

        def snapshot(self) -> dict[str, Any]:
            return {"stabilize_mode": self.regime}

        def notify_context_changed(self) -> None:
            self.wakes += 1

        def sample_root_velocity(self, *, lead_s: float = 0.06):
            return (0.0, 0.0, self.regime, True)

    class _FakeOsc:
        def __init__(self) -> None:
            self.axes_calls: list[tuple[dict[str, float], float]] = []

        def snapshot(self, include_parameters: bool = False) -> dict[str, Any]:
            return {"active_axes": {}}

        def motion_feedback(self, max_age_ms: int = 350) -> dict[str, Any]:
            return {"available": False}

        def set_axes(self, axes: dict[str, float], duration_s: float):
            self.axes_calls.append((dict(axes), duration_s))
            return True, None

        def stop_axes(self, names):
            return True, None

        def stop_all_axes(self):
            return True, None

    sched = _TurnSched()
    ardy = _IdleArdy()
    osc = _FakeOsc()
    svc.scheduler = sched  # type: ignore[assignment]
    svc.ardy = ardy  # type: ignore[assignment]
    svc.osc = osc  # type: ignore[assignment]

    # 1) NavMesh 10 Hz 原地发 9.0° 转向：ARDY 仍在 idle 时先唤醒并暂缓旋转（零转盘僵转），
    #    切入 turning 后立即以平滑 speed_dps（非默认 360°/s）提交给调度器；宽限超时亦自动放行防死锁。
    assert svc._navigator_send_turn(9.0) is True
    assert ardy.wakes >= 1
    assert len(sched.calls) == 0  # awaiting_turn_start: 静止待机中不硬转雕塑！
    ctx = svc._ardy_motion_context()
    assert ctx.nav_mode == "turning" and ctx.yaw_rate_rps > 0.8
    ardy.regime = "turning"
    assert svc._navigator_send_turn(9.0) is True
    assert sched.calls[-1][0] == "turn"
    assert "speed_dps" in sched.calls[-1][1]
    assert 65.0 <= sched.calls[-1][1]["speed_dps"] <= 72.0
    # 恢复 idle 状态后验证 0.85 s 宽限超时会自动放行
    ardy.regime = "idle"
    svc._nav_turn_last_mono = 0.0
    assert svc._navigator_send_turn(-9.0) is True
    assert len(sched.calls) == 1
    svc._nav_turn_wait_since = time.monotonic() - 0.90
    assert svc._navigator_send_turn(-9.0) is True
    assert len(sched.calls) == 2

    # 2) 起步宽限超时（>3.50 s）时 ARDY 仍未进入 walking -> 兜底摇杆限幅在 ~1.0 m/s（轴值 <= 0.35），绝不爆冲 1.0 满轴！
    ok, err = svc.set_locomotion(1.0, 0.0, 1000)
    assert ok is True and err is None
    t0 = time.monotonic()
    assert svc._step_ardy_vel_drive(t0 + 1.20) is True
    assert len(osc.axes_calls) == 0  # 1.20 s 仍在 3.50 s 宽限期内，0 滑步！
    assert svc._step_ardy_vel_drive(t0 + 3.60) is True
    assert len(osc.axes_calls) == 1
    assert osc.axes_calls[-1][0]["move_vertical"] <= 0.35

    # 3) 行走中避障减速（1.25 <-> 2.15 m/s 同向波动）绝不中途切段导致瘸腿；反向或停步才立刻切段
    now_b = [200.0]
    ctx_b = [MotionContext(v_fwd_mps=2.0, nav_mode="walking")]
    cli_b = _FakeArdyClient()
    br = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, prefetch_lead_s=0.6),
        BodyProfile(),
        SafetyConfig(),
        context_provider=lambda: ctx_b[0],
        client=cli_b,
        clock=lambda: now_b[0],
    )
    assert br.step_once_for_test() is True
    assert br.latest_frame() is not None
    # 同向减速至 1.25 m/s -> 不触发 mid-stride 急切（step_once_for_test 返回 False）
    now_b[0] += 0.3
    ctx_b[0] = MotionContext(v_fwd_mps=1.25, nav_mode="walking")
    assert br.step_once_for_test() is False
    assert len(cli_b.calls) == 1
    # 反向行走 -> 立即触发切段
    ctx_b[0] = MotionContext(v_fwd_mps=-1.2, nav_mode="walking")
    assert br.step_once_for_test() is True
    assert len(cli_b.calls) == 2


@pytest.mark.parametrize("navigation", [True, False])
@pytest.mark.parametrize("travel", [True, False])
def test_navigation_settle_inherits_only_until_expression(navigation, travel, monkeypatch):
    """导航收脚和待机共享落脚点，后续鞠躬或授权侧步均走原有表演路径。"""
    now = [100.]
    ctx = [MotionContext(v_fwd_mps=1.3, nav_mode="walking", navigation=navigation)]
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False), BodyProfile(), SafetyConfig(),
        context_provider=lambda: ctx[0], client=_FakeArdyClient(), clock=lambda: now[0],
    )
    recorded = []
    original = bridge.retargeter.retarget_pose_dict

    def observe(pose, **kwargs):
        recorded.append(kwargs)
        return original(pose, **kwargs)

    monkeypatch.setattr(bridge.retargeter, "retarget_pose_dict", observe)
    assert bridge.step_once_for_test()
    assert recorded[-1]["preserve_gait"]
    assert not bridge.snapshot()["navigation_settle"]
    ctx[0] = MotionContext()
    now[0] += .5
    assert bridge.step_once_for_test()
    assert recorded[-1]["is_braking"]
    assert not recorded[-1]["preserve_gait"]
    assert recorded[-1]["navigation_settle"] is navigation
    now[0] += 1.3
    assert bridge.latest_frame() is not None
    assert bridge.snapshot()["navigation_settle"] is navigation
    assert bridge.step_once_for_test()
    assert not recorded[-1]["is_braking"]
    assert recorded[-1]["navigation_settle"] is navigation
    now[0] += 1.
    assert bridge.latest_frame() is not None
    assert bridge.snapshot()["navigation_settle"] is navigation
    prompt = "A person takes two side steps." if travel else "A person bows deeply."
    bridge.set_prompt(prompt, allow_travel=travel)
    assert bridge.step_once_for_test()
    assert not recorded[-1]["navigation_settle"]
    assert recorded[-1]["preserve_relative_yaw"]
    assert not recorded[-1]["preserve_gait"]
    assert recorded[-1]["expressive_travel"] is travel


@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize("sideways", [False, True])
def test_brake_output_cannot_restart_walk(tmp_path, monkeypatch, timed, sideways):
    """真实摇杆快照会包含自己的制动输出。仅隔离发包，不把快照替换成空字典。"""
    import time
    from neko_anyadance_body.backend.config import VrchatOscConfig
    from neko_anyadance_body.backend.osc import VrchatOscBridge

    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)
    osc = VrchatOscBridge(VrchatOscConfig(), clock=lambda: now[0])
    monkeypatch.setattr(osc, "_send", lambda *args: (True, None))
    svc.osc = osc
    svc._vrc_fwd_max_mps = 4.11
    svc._vrc_right_max_mps = 3.
    monkeypatch.setattr(svc, "_navmesh_near_obstacle_stop", lambda: False)
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False), BodyProfile(), SafetyConfig(),
        context_provider=svc._ardy_motion_context, client=_FakeArdyClient(), clock=lambda: now[0],
    )
    svc.ardy = bridge
    assert bridge.step_once_for_test()
    def axes(speed):
        return (0., -speed) if sideways else (speed, 0.)

    def sample(speed, mode):
        from neko_anyadance_body.backend.locomotion import ArdyMotionSample
        vf, vr = axes(speed)
        monkeypatch.setattr(bridge, "sample_motion", lambda **kw: ArdyMotionSample(
            active=True, regime=mode, v_fwd_mps=vf, v_right_mps=vr, is_braking_or_walking=True,
        ))

    sample(1.4, "walking")
    if sideways:
        assert svc.set_locomotion(*axes(.58), 400)[0]
    else:
        assert svc.navmesh._send_move(.58, 400)[0]
    assert svc._ardy_motion_context().navigation == (not sideways)
    assert svc._step_ardy_vel_drive()
    assert svc._ardy_motion_context().nav_mode == "walking"
    if timed:
        now[0] += .41
        assert svc._step_ardy_vel_drive()
    else:
        assert svc.soft_stop_locomotion()[0]

    # 复现直走样本。制动维持时间长于原来的 450 ms 反馈屏蔽窗口。
    now[0] += .55
    sample(.267, "idle")
    assert svc._step_ardy_vel_drive()
    assert svc._locomotion_decel_tail is not None
    assert svc._ardy_motion_context().navigation == (not sideways)
    active = osc.snapshot()["active_axes"]
    assert active["move_vertical"]["value"] == pytest.approx(0. if sideways else .15847, abs=.00001)
    assert active["move_horizontal"]["value"] == pytest.approx(-.1801 if sideways else 0.)
    assert svc._ardy_motion_context().nav_mode == "idle"
    monkeypatch.setattr(osc, "motion_feedback", lambda **kw: {"available": True, "velocity_z": .36})
    now[0] += .02
    sample(.16, "idle")
    assert not svc._step_ardy_vel_drive()
    assert not osc.snapshot()["active_axes"]
    assert svc._ardy_motion_context().nav_mode == "idle"
    assert svc.set_locomotion(*axes(.58), 400)[0]
    assert svc._ardy_motion_context().nav_mode == "walking"
    assert not svc._ardy_motion_context().navigation


@pytest.mark.parametrize("stop", ["context", "soft", "hard"])
def test_delayed_walk_cannot_interrupt_braking(monkeypatch, stop):
    """行走段返回时指令已撤销。即使立即重新起步，旧结果也不能抢占当前收脚段。"""
    now = [100.0]
    walk = MotionContext(v_fwd_mps=1.2, nav_mode="walking")
    ctx = [walk]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False), BodyProfile(), SafetyConfig(),
        context_provider=lambda: ctx[0], client=client, clock=lambda: now[0],
    )
    assert bridge.step_once_for_test()
    now[0] += .5
    ctx[0] = MotionContext()
    assert bridge.step_once_for_test()
    now[0] += .4
    assert bridge.latest_frame() is not None
    braking = bridge._current_chunk
    assert braking.is_braking
    real_step = client.step

    def delayed_step(*args, **kwargs):
        result = real_step(*args, **kwargs)
        now[0] += .553
        ctx[0] = MotionContext()
        if stop == "soft":
            bridge.notify_locomotion_stopped()
            ctx[0] = walk
        elif stop == "hard":
            bridge.notify_hard_stop()
        return result

    ctx[0] = walk
    monkeypatch.setattr(client, "step", delayed_step)
    assert bridge.step_once_for_test()
    assert bridge._current_chunk is braking
    assert bridge._next_chunk is None
    monkeypatch.setattr(client, "step", real_step)
    ctx[0] = walk
    assert bridge.step_once_for_test()
    now[0] += .5
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk.regime == "walking"
    assert bridge._current_chunk.seq == 4


@pytest.mark.parametrize("hard", [False, True])
def test_stop_drops_prefetched_walk_without_cutting_current_step(hard):
    """停车不能再接上预取的行走续段，也不能提前切掉当前帧。"""
    now = [100.]
    ctx = [MotionContext(v_fwd_mps=1.2, nav_mode="walking")]
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False), BodyProfile(), SafetyConfig(),
        context_provider=lambda: ctx[0], client=_FakeArdyClient(), clock=lambda: now[0],
    )
    assert bridge.step_once_for_test()
    current = bridge._current_chunk
    now[0] += 1.1
    assert bridge.step_once_for_test()
    assert bridge._next_chunk.regime == "walking"
    ctx[0] = MotionContext()
    if hard:
        bridge.notify_hard_stop()
    else:
        bridge.notify_locomotion_stopped()
    assert bridge._next_chunk is None
    assert bridge._current_chunk is current
    assert bridge.step_once_for_test()
    now[0] += .5
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk.regime == "idle"
    assert bridge._current_chunk.is_braking == (not hard)


def test_soft_stop_decel_tail_prevents_walk_to_stop_foot_slide_and_hard_stop_guard(tmp_path):
    """回归：正常到达软停（soft_stop_locomotion）必须启动减速尾迹 1:1 跟随 ARDY 收脚步落地，
    不因行走态单步波谷永久锁低上限、不产生 OSC 速度回声死循环，且近障或硬急停立即 0 ms 清零。"""
    import time
    from neko_anyadance_body.backend.service import BackendService

    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)

    class _OscStub:
        def __init__(self):
            self.axes_calls = []
            self.stop_calls = 0
            self.fb = {"available": True, "velocity_z": 1.4, "velocity_x": 0.0}

        def snapshot(self, include_parameters=False):
            return {"active_axes": {}}

        def motion_feedback(self, max_age_ms=350):
            return dict(self.fb)

        def set_axes(self, axes, duration_s):
            self.axes_calls.append((dict(axes), float(duration_s)))
            return True, None

        def stop_axes(self, names):
            self.stop_calls += 1
            return True, None

        def stop_all_axes(self):
            self.stop_calls += 1
            return True, None

    class _ArdyStub:
        def __init__(self):
            self.vf = 1.4
            self.regime = "walking"
            self.braking = True
            self.hard_stops = 0
            self.wakes = 0

        def is_active(self):
            return True

        def is_standing_idle(self):
            return False

        def is_braking_or_walking(self):
            return self.braking

        def snapshot(self):
            return {"stabilize_mode": self.regime}

        def notify_context_changed(self):
            self.wakes += 1

        def notify_hard_stop(self):
            self.hard_stops += 1

        def sample_root_velocity(self, *, lead_s=0.06):
            self.last_lead_s = float(lead_s)
            return (self.vf, 0.0, self.regime, True)

    osc = _OscStub()
    ardy = _ArdyStub()
    svc.osc = osc
    svc.ardy = ardy
    svc._navmesh_near_obstacle_stop = lambda: False  # type: ignore[method-assign]

    # 1) 正常巡航行走建立 _locomotion_intent 并进入 walking
    ok, _ = svc.set_locomotion(0.58, 0.0, 400)
    assert ok is True
    t0 = time.monotonic()
    assert svc._step_ardy_vel_drive(t0 + 0.02) is True
    assert svc._vel_drive_last_ardy_vel[0] > 1.2

    # 2) NavMesh 正常到达触发软停 -> 立即启动减速尾迹，幂等重复调用绝不误清！
    ok_soft, _ = svc.soft_stop_locomotion()
    assert ok_soft is True
    assert svc._locomotion_intent is None
    assert svc._locomotion_decel_tail is not None
    ok_soft2, _ = svc.soft_stop_locomotion()
    assert ok_soft2 is True
    assert svc._locomotion_decel_tail is not None

    # 3) 软停期间即便 OSC 回传 1.4 m/s 残速，_ardy_motion_context 必须汇报 idle（零自激循环！）
    ctx_decel = svc._ardy_motion_context()
    assert ctx_decel.nav_mode == "idle"

    # 4) GPU 生成刹车段前（仍处 regime="walking"）单步波谷 0.55 m/s 不能把上限锁死，随后蹬地 1.15 m/s 正常跟出！
    ardy.vf = 0.55
    ardy.regime = "walking"
    assert svc._step_ardy_vel_drive(t0 + 0.10) is True
    ardy.vf = 1.15
    assert svc._step_ardy_vel_drive(t0 + 0.16) is True
    assert svc._vel_drive_last_ardy_vel[0] >= 1.10

    # 5) 切入 braking idle 后使用 140 ms 制动前馈平稳减速，并在落脚阈值（< 0.20 m/s）干脆松杆归零！
    ardy.regime = "idle"
    ardy.vf = 0.65
    assert svc._step_ardy_vel_drive(t0 + 0.35) is True
    assert ardy.last_lead_s >= 0.13
    assert abs(svc._vel_drive_last_ardy_vel[0] - 0.65) < 1e-3
    ardy.vf = 0.16
    ardy.braking = True
    assert svc._step_ardy_vel_drive(t0 + 0.45) is False
    assert svc._locomotion_decel_tail is None

    # 6) 近障守卫立即硬切归零，硬急停 stop_movement() 通知 ARDY notify_hard_stop()
    ardy.regime = "walking"
    ardy.vf = 1.3
    ardy.braking = True
    svc.set_locomotion(0.58, 0.0, 400)
    t1 = time.monotonic()
    assert svc._step_ardy_vel_drive(t1 + 0.02) is True
    svc.soft_stop_locomotion()
    assert svc._locomotion_decel_tail is not None
    svc._navmesh_near_obstacle_stop = lambda: True  # type: ignore[method-assign]
    assert svc._step_ardy_vel_drive(t1 + 0.08) is False
    assert svc._locomotion_decel_tail is None

    svc.stop_movement()
    assert ardy.hard_stops >= 1


def test_mood_aware_living_idle_walk_style_and_hard_stop_prompt():
    from neko_anyadance_body.backend.ardy_bridge import (
        LIVING_IDLE_PROMPTS,
        MOOD_LIVING_IDLE_PROMPTS,
        WALK_STYLE_PROMPTS,
    )

    now = [300.0]
    ctx = [MotionContext(v_fwd_mps=1.4, nav_mode="walking", mood="curious")]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=True, living_idle_interval_s=5.0, prefetch_lead_s=0.9),
        BodyProfile(),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    bridge._living_idle_rng.seed(3)

    # 1) 好奇心情起步 -> 选中 curious 步态风格，且连续走路期间不中途切段
    assert bridge.step_once_for_test() is True
    assert client.calls[-1]["prompt"] in WALK_STYLE_PROMPTS["curious"]
    assert bridge.latest_frame() is not None

    # 2) 硬急停（撞墙/急停）-> 跳过 2 步前冲刹车段，走原位即停 free 模式！
    bridge.notify_hard_stop()
    now[0] += 0.25
    ctx[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", mood="curious")
    assert bridge.step_once_for_test() is True
    assert "stops promptly in place" in client.calls[-1]["prompt"]
    assert client.calls[-1]["constraint_mode"] == "free"
    active_stop = bridge._next_chunk or bridge._current_chunk
    assert active_stop is not None and active_stop.is_braking is False

    # 3) 情绪化活人待机微动作命中 curious/relaxed 池并全部属于 LIVING_IDLE_PROMPTS
    chosen = bridge._next_living_idle_prompt_locked("curious")
    assert chosen in LIVING_IDLE_PROMPTS
    assert chosen in MOOD_LIVING_IDLE_PROMPTS["curious"] or chosen in MOOD_LIVING_IDLE_PROMPTS["relaxed"]


def test_notify_hard_stop_time_brakes_walking_legs_and_clears_or_resumes_cleanly():
    """回归：硬急停瞬间必须对在播行走段施加 65 ms 时间制动（彻底消灭原地空跑 350–450 ms），
    根速度立即归零，新停步段从制动落帧分支并即刻激活；若中途立刻恢复行走则无缝解冻不跳帧。"""
    now = [100.0]
    ctx = [MotionContext(v_fwd_mps=1.5, nav_mode="walking", mood="neutral")]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.9),
        BodyProfile(),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )

    assert bridge.step_once_for_test() is True
    assert bridge._current_chunk is not None
    # 给行走段每帧赋予线性递增的左脚 Z 坐标，便于精确量化播放时间推进量
    for idx, fr in enumerate(bridge._current_chunk.frames):
        fr.devices["left_foot"].position = (0.0, 0.08, idx * 0.02)
    bridge._current_chunk.root_vels = [(1.5, 0.0) for _ in bridge._current_chunk.frames]

    # 推进 0.50 s（第 10 帧，z = 0.20）并触发硬急停
    now[0] += 0.50
    f_before = bridge.latest_frame()
    assert f_before is not None
    assert abs(f_before.devices["left_foot"].position[2] - 0.20) < 1e-4

    bridge.notify_hard_stop()
    # 根速度立即归零并报 idle，防止反驱再推杆
    vf, vr, reg, active = bridge.sample_root_velocity(lead_s=0.06)
    assert (vf, vr, reg, active) == (0.0, 0.0, "idle", True)

    # 350 ms 后（GPU 尚未返回新段时），脚部只平滑推进 <= 65 ms（<= 1.3 帧 = 0.026 m），绝不空跑 7 帧（0.14 m）！
    now[0] += 0.35
    f_braked = bridge.latest_frame()
    assert f_braked is not None
    z_braked = f_braked.devices["left_foot"].position[2]
    assert 0.220 <= z_braked <= 0.228, f"expected smooth 65ms brake near 0.226, got {z_braked}"

    # 生成硬急停新段：必须从制动落帧（~11 帧 = round(0.565*20)）分支，并立即激活（不排队 _next_chunk）！
    ctx[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", mood="neutral")
    assert bridge.step_once_for_test() is True
    last_call = client.calls[-1]
    assert "stops promptly in place" in last_call["prompt"]
    assert 10 <= int(last_call["branch_frame"]) <= 12
    assert bridge._current_chunk.seq == 2
    assert bridge._next_chunk is None
    assert bridge._hard_stop_brake is None
    # 跨段淡入不得挂载被硬制动的旧段，只能从冻结快照 _blend_from 淡入，防止旧段跳回未来帧
    assert bridge._blend_from_chunk is None

    # 场景 2：硬急停后 120 ms 导航立刻恢复行走 -> 自动解冻 _hard_stop_brake 且 started_at 平滑对齐制动落点
    now[0] += 0.20
    ctx[0] = MotionContext(v_fwd_mps=1.5, nav_mode="walking", mood="neutral")
    assert bridge.step_once_for_test() is True
    assert bridge._current_chunk is not None and bridge._current_chunk.regime == "walking"
    for idx, fr in enumerate(bridge._current_chunk.frames):
        fr.devices["left_foot"].position = (0.0, 0.08, idx * 0.02)
    now[0] += 0.40  # frame 8, z = 0.16
    bridge.latest_frame()
    bridge.notify_hard_stop()
    now[0] += 0.12
    f_mid_brake = bridge.latest_frame()
    assert f_mid_brake is not None
    z_mid = f_mid_brake.devices["left_foot"].position[2]
    # 恢复行走并触发 producer 刷新
    ctx[0] = MotionContext(v_fwd_mps=1.5, nav_mode="walking", mood="neutral")
    bridge.step_once_for_test()
    assert bridge._hard_stop_brake is None
    f_resumed = bridge.latest_frame()
    assert f_resumed is not None
    assert abs(f_resumed.devices["left_foot"].position[2] - z_mid) < 1e-3


def test_low_speed_walk_stop_enters_braking_and_stationary_expression_preserves_floor(monkeypatch):
    """回归 walk 低速末段跳过刹车 & clap 结束回 idle 拖滑双脚：
    1) 0.25..0.349 m/s 慢走停步必须与 >=0.35 m/s 一样进 braking_from_walk；
    2) 导航停稳后做原地拍手（<=0.75 m 封顶内，含实测 0.61 m）再回 idle，必须继承落脚点（0 cm 滑脚）；
       若超出 0.75 m 封顶（如 0.82 m）则仍交普通 idle 温和回中。"""
    for speed, expect_brake in ((0.24, False), (0.25, True), (0.30, True), (0.349, True), (0.35, True)):
        now = [100.0]
        ctx = [MotionContext(v_fwd_mps=speed, nav_mode="walking", navigation=True)]
        client = _FakeArdyClient()
        bridge = ArdyMotionBridge(
            ArdyRuntimeSettings(enabled=True, living_idle=False),
            BodyProfile(),
            SafetyConfig(),
            context_provider=lambda: ctx[0],
            client=client,
            clock=lambda: now[0],
        )
        assert bridge.step_once_for_test() is True
        ctx[0] = MotionContext(navigation=True)
        now[0] += 0.55
        bridge.notify_locomotion_stopped()
        assert bridge.step_once_for_test() is expect_brake
        cur = bridge._next_chunk or bridge._current_chunk
        assert cur is not None
        assert cur.is_braking is expect_brake, (speed, cur.is_braking)
        if expect_brake:
            assert client.calls[-1]["constraint_mode"] == "waypoints"
            assert client.calls[-1]["v_fwd_mps"] == 0.0
            assert 0.55 <= float(client.calls[-1].get("ramp_s") or 0.0) <= 1.15
            assert client.calls[-1]["cfg_text"] == 2.0

    # 2) 原地拍手（无论 allow_travel=False/True，偏移 <=1.00 m 含实测 0.61/0.85 m）结束回 idle 保持落脚点不拖滑；越界仍温和回中
    for allow_travel, offset_m, expect_settle in (
        (False, 0.20, True),
        (True, 0.20, True),
        (True, 0.45, True),
        (True, 0.61, True),
        (True, 0.85, True),
        (True, 1.08, False),
    ):
        now = [200.0]
        ctx = [MotionContext(navigation=False)]
        client = _FakeArdyClient()
        orig_step = client.step

        def shifted_step(payload, *, timeout_s=None):
            resp = orig_step(payload, timeout_s=timeout_s)
            for row in resp["pose"]["root_positions"]:
                row[0] = offset_m
            return resp

        client.step = shifted_step
        bridge = ArdyMotionBridge(
            ArdyRuntimeSettings(enabled=True, living_idle=False),
            BodyProfile(height_m=1.50),
            SafetyConfig(),
            context_provider=lambda: ctx[0],
            client=client,
            clock=lambda: now[0],
        )
        recorded = []
        orig_retarget = bridge.retargeter.retarget_pose_dict

        def observe(pose, **kwargs):
            recorded.append(kwargs)
            return orig_retarget(pose, **kwargs)

        monkeypatch.setattr(bridge.retargeter, "retarget_pose_dict", observe)
        assert bridge.step_once_for_test() is True
        assert bridge.latest_frame() is not None
        # 模拟停稳时已有 offset_m 偏移
        assert bridge._current_chunk is not None and bridge._current_chunk.frame_anchors is not None
        bridge._current_chunk.frame_anchors = [(h, (0.0, 0.0)) for h, _ in bridge._current_chunk.frame_anchors]
        bridge.set_prompt("A person claps their hands.", duration_s=1.5, allow_travel=allow_travel)
        now[0] += 0.20
        assert bridge.step_once_for_test() is True
        assert recorded[-1]["navigation_settle"] is False
        now[0] += 0.50
        assert bridge.latest_frame() is not None
        assert bridge._current_chunk is not None and bridge._current_chunk.explicit is True
        # 拍手过期回 idle
        now[0] += 1.40
        assert bridge.latest_frame() is not None
        assert bridge.step_once_for_test() is True
        assert recorded[-1]["navigation_settle"] is expect_settle, (allow_travel, offset_m)
        nxt = bridge._next_chunk or bridge._current_chunk
        assert nxt is not None
        foot_slide = math.dist(nxt.frames[0].devices["left_foot"].position, nxt.frames[-1].devices["left_foot"].position)
        if expect_settle:
            assert foot_slide < 1e-6, (allow_travel, offset_m, foot_slide)
        else:
            assert foot_slide > 0.10, (allow_travel, offset_m, foot_slide)


def test_notify_hard_stop_while_calm_idle_preserves_navigation_settle():
    """回归实测 Round 3 clip1 Stop #1 (c=443)：已停稳进入平静待机（navigation_settle=True）后，
    外围周期性取消/急停再调用 notify_hard_stop() 不得触发抢占切段或清掉 navigation_settle 导致双脚回中拖滑 25 cm。"""
    now = [300.0]
    ctx = [MotionContext(v_fwd_mps=1.2, nav_mode="walking", navigation=True)]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.9),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    # 1) 导航行走 -> 刹车 -> 稳态待机（navigation_settle=True）
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    ctx[0] = MotionContext(navigation=True)
    now[0] += 0.50
    bridge.notify_locomotion_stopped()
    assert bridge.step_once_for_test() is True
    now[0] += 0.40
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk is not None and bridge._current_chunk.is_braking is True
    # 推进至刹车段播完、进入平静待机段
    now[0] += 1.00
    assert bridge.step_once_for_test() is True
    now[0] += 1.10
    assert bridge.latest_frame() is not None
    calm_cur = bridge._current_chunk
    assert calm_cur is not None and calm_cur.regime == "idle" and not calm_cur.is_braking
    assert bridge.snapshot()["navigation_settle"] is True

    # 2) 此时外围调用 notify_hard_stop()：不得置位抢占切段，也不得让下一段丢失 navigation_settle
    calls_before = len(client.calls)
    bridge.notify_hard_stop()
    assert bridge._urgent_cutover is False
    assert bridge.step_once_for_test() is False
    assert len(client.calls) == calls_before
    # 等到正常预取窗口生成下一段平静待机，依然保持 navigation_settle=True
    now[0] += 1.25
    assert bridge.step_once_for_test() is True
    nxt = bridge._next_chunk
    assert nxt is not None and nxt.navigation is True


def test_gait_speed_curve_turn_cap_pending_soft_stop_and_stale_turn_discard(tmp_path, monkeypatch):
    """回归 Round 3 走路/转身步态修复：
    1) 1.85 m/s 即切慢跑词（对应 ARDY 源速 ~2.22 m/s），不强撑 walks 劈叉步；
    2) _navigator_send_turn 限制原地转身 <=85°/s、<=1.25 rad/s，边走小纠偏(<15°/s)忽略、大弯道 <=0.35 rad/s；
    3) awaiting_walk_start 期间调用 soft_stop_locomotion 只清意图，不降级发 notify_hard_stop()；
    4) 推理中的 turning 段若在返回前实时意图已切为 walking，直接丢弃不再卡住起步。"""
    from neko_anyadance_body.backend.service import BackendService

    p_walk, _, _ = compile_motion_directive(MotionContext(v_fwd_mps=1.2, nav_mode="walking"))
    p_jog, _, _ = compile_motion_directive(MotionContext(v_fwd_mps=1.9, nav_mode="walking"))
    assert "walks" in p_walk and "jogs" in p_jog

    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)

    class _Sched:
        def __init__(self):
            self.calls = []

        def submit(self, cmd, payload):
            self.calls.append((cmd, dict(payload)))
            return {"accepted": True}

        def snapshot(self):
            return {"heading": {"turning": False}}

    class _Osc:
        def __init__(self):
            self.stop_calls = 0

        def snapshot(self, include_parameters=False):
            return {"active_axes": {}}

        def motion_feedback(self, max_age_ms=350):
            return {"available": False}

        def stop_all_axes(self):
            self.stop_calls += 1
            return True, None

    class _Ardy:
        def __init__(self):
            self.hard_stops = 0
            self.soft_stops = 0

        def is_active(self):
            return True

        def is_standing_idle(self):
            return False

        def snapshot(self):
            return {"stabilize_mode": "turning"}

        def sample_root_velocity(self, *, lead_s=0.06):
            return (0.0, 0.0, "turning", True)

        def notify_context_changed(self):
            pass

        def notify_locomotion_stopped(self):
            self.soft_stops += 1

        def notify_hard_stop(self):
            self.hard_stops += 1

    sched, osc, ardy = _Sched(), _Osc(), _Ardy()
    svc.scheduler = sched  # type: ignore[assignment]
    svc.osc = osc  # type: ignore[assignment]
    svc.ardy = ardy  # type: ignore[assignment]
    svc._navmesh_near_obstacle_stop = lambda: False  # type: ignore[method-assign]

    # 2) 原地转向 1:1 匹配限速（无 18° 压速，65°/s 导航直接对应 ~68°/s 与 <=1.15 rad/s）
    assert svc._navigator_send_turn(6.5) is True
    assert 65.0 <= sched.calls[-1][1]["speed_dps"] <= 72.0
    assert abs(svc._nav_turn_rate_rps - math.radians(65.0)) < 0.03
    assert svc._navigator_send_turn(9.0) is True
    assert sched.calls[-1][1]["speed_dps"] <= 72.0
    assert abs(svc._nav_turn_rate_rps) <= 1.15 + 1e-6

    # 3) 从 turning 切入 set_locomotion（awaiting_walk_start=True，未推杆）
    ok, _ = svc.set_locomotion(0.36, 0.0, 400, navigation=True)
    assert ok is True and svc._locomotion_intent is not None
    assert svc._locomotion_intent.awaiting_walk_start is True
    # 边走小纠偏 1.2°（12°/s）不写弯道角速度；大弯道 6.0°（60°/s）限幅 <=0.35 rad/s
    svc._nav_curve_yaw_rps = 0.0
    assert svc._navigator_send_turn(1.2) is True
    assert svc._nav_curve_yaw_rps == 0.0
    assert svc._navigator_send_turn(6.0) is True
    assert 0.0 < svc._nav_curve_yaw_rps <= 0.35 + 1e-6

    # 未推杆时软停：清掉意图但绝不发 notify_hard_stop() 也不 halt 正在转身的 scheduler
    ok_s, _ = svc.soft_stop_locomotion()
    assert ok_s is True
    assert svc._locomotion_intent is None
    assert ardy.soft_stops >= 1
    assert ardy.hard_stops == 0
    assert osc.stop_calls == 0

    # 4) 推理中的 turning 段返回时上下文已切 walking -> 丢弃旧 turning 段
    now = [400.0]
    ctx = [MotionContext(yaw_rate_rps=-1.1, nav_mode="turning")]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.9),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    cur_turn = bridge._current_chunk
    assert cur_turn is not None and cur_turn.regime == "turning"
    # 推进至预取窗，在推理 turning 续段期间外部切为 walking
    now[0] += 1.25
    real_step = client.step

    def switch_mid_turn(*args, **kwargs):
        res = real_step(*args, **kwargs)
        ctx[0] = MotionContext(v_fwd_mps=1.15, nav_mode="walking", navigation=True)
        return res

    monkeypatch.setattr(client, "step", switch_mid_turn)
    assert bridge.step_once_for_test() is True
    assert bridge._next_chunk is None  # 过时 turning 续段已丢弃，不会卡住起步！

    # 5) 推理中的右转 turning 段返回时上下文已反转左转 -> 同样丢弃，不能落地继续反向拧脚
    ctx[0] = MotionContext(yaw_rate_rps=-1.1, nav_mode="turning")
    monkeypatch.setattr(client, "step", real_step)
    now[0] += 1.0
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    now[0] += 1.25

    def flip_turn_dir(*args, **kwargs):
        res = real_step(*args, **kwargs)
        ctx[0] = MotionContext(yaw_rate_rps=+1.1, nav_mode="turning")
        return res

    monkeypatch.setattr(client, "step", flip_turn_dir)
    assert bridge.step_once_for_test() is True
    assert bridge._next_chunk is None  # 反转方向的过时 turning 续段已丢弃！


def test_discarded_chunk_reanchors_server_head_and_drops_stale_idle_prefetch(monkeypatch):
    """复现并守护第 6 轮 clip3 Stop#3 根因：
    1) 客户端丢弃过时推理段后，服务端 head 已推进到废弃 seq；下一段普通末帧预取必须显式传
       branch_seq=cur.seq, branch_frame=len(cur.frames)，避免从废弃段续接导致 30+ cm / 110° 跳变；
    2) 普通 idle 预取在 GPU 推理期间外部已切入 turning/walking -> 立刻丢弃该过时 idle 段，
       不再覆盖排队拖慢原地转身起步；
    3) 导航站定 idle(navigation=True) 切入 turning 时保留 navigation_settle=True，消除横向回中拖脚。"""
    now = [500.0]
    ctx = [MotionContext(v_fwd_mps=0.0, nav_mode="idle", navigation=True)]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.9),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    # 1) 先生成一段导航站定 idle（seq=1）
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    cur_idle = bridge._current_chunk
    assert cur_idle is not None and cur_idle.seq == 1
    cur_idle.navigation = True  # 模拟导航停步后的站定态

    # 2) 进入预取窗，触发普通 idle 预取（seq=2），推理途中外部切为 turning -> 必须丢弃 seq=2 并记录 _server_head_seq=2
    now[0] += 1.25
    real_step = client.step

    def start_turn_during_idle_prefetch(*args, **kwargs):
        res = real_step(*args, **kwargs)
        ctx[0] = MotionContext(yaw_rate_rps=+1.13, nav_mode="turning")
        return res

    monkeypatch.setattr(client, "step", start_turn_during_idle_prefetch)
    assert bridge.step_once_for_test() is True
    assert bridge._next_chunk is None  # 过时 idle 预取被丢弃
    assert bridge._server_head_seq == 2
    assert bridge._current_chunk is cur_idle and cur_idle.seq == 1

    # 3) 若此时又回到 idle 并做普通末帧预取（urgent=False, regime_changed=False）：
    #    因为 _server_head_seq(2) != cur_idle.seq(1)，必须显式传 branch_seq=1, branch_frame=len(cur_idle.frames)！
    ctx[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", navigation=True)
    monkeypatch.setattr(client, "step", real_step)
    assert bridge.step_once_for_test() is True
    last_payload = client.calls[-1]
    assert last_payload.get("branch_seq") == cur_idle.seq
    assert last_payload.get("branch_frame") == len(cur_idle.frames)
    assert bridge._next_chunk is not None and bridge._next_chunk.seq == 3
    assert bridge._server_head_seq == 3

    # 4) 从站定 idle(navigation=True) 切入 turning：保留 navigation_settle=True 且跳过静态准备前摇
    now[0] += 0.1
    ctx[0] = MotionContext(yaw_rate_rps=-1.13, nav_mode="turning")
    assert bridge.step_once_for_test() is True
    cur_turn = bridge._current_chunk
    assert cur_turn is not None and cur_turn.regime == "turning"
    assert cur_turn.navigation is True
    assert cur_turn.start_offset_s == pytest.approx(2.0 / cur_turn.fps)


def test_turning_onset_trim_and_closed_loop_yaw_drive(tmp_path):
    """验证原地转身静态前摇自动裁剪 + 1:1 偏航闭环反驱 + 行走不串扰残余转向角速度。"""
    import time
    from neko_anyadance_body.backend.ardy_bridge import _turning_onset_offset_s
    from neko_anyadance_body.backend.service import BackendService

    # 1) 静态准备 24 帧（0..23 偏航 0°），第 24..39 帧左转至 +75° -> 裁剪到第 21 帧（1.05 s）
    anchors = [(0.0, (0.0, 0.0))] * 24 + [
        (math.radians((i - 23) * 5.0), (0.0, 0.0)) for i in range(24, 40)
    ]
    assert _turning_onset_offset_s(anchors, +1.14, 20.0) == pytest.approx(21 / 20.0)
    # 方向相反（右转需求但段只在左转）或晚启段（仅转 2° < 4°）-> 裁至末 10 帧（1.50 s）立刻触发续段
    assert _turning_onset_offset_s(anchors, -1.14, 20.0) == pytest.approx(30 / 20.0)
    late_bloomer = [(math.radians(2.0 * i / 39.0), (0.0, 0.0)) for i in range(40)]
    assert _turning_onset_offset_s(late_bloomer, +1.14, 20.0) == pytest.approx(30 / 20.0)
    # 纯零噪声静态合成段（单测默认桩）-> 保留 2/fps
    flat_stub = [(0.0, (0.0, 0.0)) for _ in range(40)]
    assert _turning_onset_offset_s(flat_stub, +1.14, 20.0) == pytest.approx(2 / 20.0)

    # 2) sample_root_yaw_delta 精确积分跨 pi 边界与跨段接力
    now = [100.0]
    ctx = [MotionContext(yaw_rate_rps=+1.14, nav_mode="turning")]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    cur = bridge._current_chunk
    assert cur is not None
    # 构造跨越 +pi/-pi 边界、每帧 +5°（100°/s）的锚点序列
    base = math.radians(175.0)
    cur.frame_anchors = [
        (((base + math.radians(5.0 * i) + math.pi) % (2.0 * math.pi)) - math.pi, (0.0, 0.0))
        for i in range(40)
    ]
    dy, reg, ok = bridge.sample_root_yaw_delta(window_s=0.10, lead_s=0.0)
    assert ok is True and reg == "turning"
    assert math.degrees(dy) == pytest.approx(10.0, abs=0.2)

    # 3) _navigator_send_turn 1:1 偏航反驱：
    #    - 同向 11°/105ms -> 精确按 11° 与 110°/s 驱动 scheduler；
    #    - 换重心停顿（0°）-> 0.85 s 内暂停发 turn（0 地板空转），超时后温和兜底；
    #    - 行走期间（has_cmd_move=True）即使 scheduler 仍有 >3° 残余转向，也不向 walking 泄漏大 yaw_rate！
    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)

    class _Sched:
        def __init__(self):
            self.calls = []

        def submit(self, kind, params):
            self.calls.append((kind, dict(params)))
            return {"accepted": True}

        def snapshot(self):
            return {"heading": {"turning": True, "yaw_deg": 0.0, "target_yaw_deg": 20.0, "turn_speed_dps": 70.0}}

    class _YawArdy:
        def __init__(self):
            self.dy_deg = 11.0

        def is_active(self):
            return True

        def sample_root_velocity(self, *, lead_s=0.0):
            return (0.0, 0.0, "turning", True)

        def sample_root_yaw_delta(self, *, window_s=0.105, lead_s=0.0):
            return (math.radians(self.dy_deg), "turning", True)

        def notify_context_changed(self):
            pass

    sched = _Sched()
    ardy = _YawArdy()
    svc.scheduler = sched  # type: ignore[assignment]
    svc.ardy = ardy  # type: ignore[assignment]

    assert svc._navigator_send_turn(+6.5) is True
    assert len(sched.calls) == 1
    assert sched.calls[-1][1]["correction_deg"] == pytest.approx(11.0, abs=0.1)
    assert sched.calls[-1][1]["speed_dps"] == pytest.approx(110.0, abs=1.0)

    # 双脚落稳停顿/拍手后自然放手起转（dy=0.0°）-> 1.45 s 内暂缓发送 turn（0 地板空转），超时后温和兜底
    ardy.dy_deg = 0.0
    assert svc._navigator_send_turn(+6.5) is True
    assert len(sched.calls) == 1
    svc._nav_turn_zero_omega_since = time.monotonic() - 0.90
    assert svc._navigator_send_turn(+6.5) is True
    assert len(sched.calls) == 1
    svc._nav_turn_zero_omega_since = time.monotonic() - 1.50
    assert svc._navigator_send_turn(+6.5) is True
    assert len(sched.calls) == 2
    assert sched.calls[-1][1]["speed_dps"] <= 55.0

    # 行走意图激活时，scheduler 残余 turning 不得向 walking 注入 yaw_rate
    from neko_anyadance_body.backend.service import _LocomotionIntent
    class _StubOsc:
        def snapshot(self, *, include_parameters=False):
            return {"active_axes": {}}

        def motion_feedback(self, *, max_age_ms=350):
            return {"available": False}

    svc.osc = _StubOsc()  # type: ignore[assignment]
    now_t = time.monotonic()
    svc._locomotion_intent = _LocomotionIntent(
        navigation=True, vertical=0.36, horizontal=0.0, duration_s=1.0, duration_ms=1000.0,
        created_at=now_t, started_at=now_t, expires_at=now_t + 1.0,
        awaiting_walk_start=False, entered_walking=True,
    )
    svc._nav_turn_last_mono = 0.0
    svc._nav_curve_last_mono = 0.0
    walk_ctx = svc._ardy_motion_context()
    assert walk_ctx.nav_mode == "walking"
    assert abs(walk_ctx.yaw_rate_rps) < 1e-6


def test_walk_start_uses_natural_ramp_and_never_double_starts_on_mood_prompt_flip(monkeypatch):
    """起步修复回归守护：
    1) 静止/原地转首次切入 walking 必须带 ramp_s=0.36（对齐 0.40s 首路点），稳态 walking 续段不再带 ramp_s；
    2) 随机行走风味句式（WALK_STYLE_PROMPTS）在同一方向切换时，排队中的 walking 预取段绝不被二次覆盖重启！"""
    from neko_anyadance_body.backend import ardy_bridge

    now = [200.0]
    ctx = [MotionContext(yaw_rate_rps=+1.14, nav_mode="turning")]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, branch_lead_frames=8),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk is not None and bridge._current_chunk.regime == "turning"

    # 强制 random.choice 交替返回两条同向行走风味句式，模拟真实 mood="curious" 起步场景
    prompts = list(ardy_bridge.WALK_STYLE_PROMPTS["curious"])
    assert len(prompts) >= 2
    idx = [0]
    def alternating_choice(seq):
        if tuple(seq) == ardy_bridge.WALK_STYLE_PROMPTS["curious"]:
            val = prompts[idx[0] % len(prompts)]
            idx[0] += 1
            return val
        return seq[0]

    monkeypatch.setattr(ardy_bridge.random, "choice", alternating_choice)

    # 模拟真实 ~100 ms GPU 推理耗时，使 cutover_elapsed - cur_elapsed_now = 0.10 s <= 0.15 s，
    # 精准复现线上 walking 首段排入 _next_chunk 等待精确 branch_frame 切入的窗口！
    orig_step = client.step
    def timed_step(payload, **kwargs):
        now[0] += 0.10
        return orig_step(payload, **kwargs)
    monkeypatch.setattr(client, "step", timed_step)

    # 切入 walking -> 触发首段带 ramp_s=0.36 并排队到 _next_chunk 等待精确 branch_frame 切入
    now[0] += 0.20
    ctx[0] = MotionContext(v_fwd_mps=1.15, nav_mode="walking", mood="curious", navigation=True)
    assert bridge.step_once_for_test() is True
    assert client.calls[-1].get("ramp_s") == pytest.approx(0.36)
    first_walk_calls = len(client.calls)
    assert bridge._next_chunk is not None and bridge._next_chunk.regime == "walking"

    # 20 ms 后再次轮询：即使 random.choice 抽到另一条同向句式，nxt_already_matches 必须为 True，绝不发第二段！
    now[0] += 0.02
    assert bridge.step_once_for_test() is False
    assert len(client.calls) == first_walk_calls

    # 推进到 branch_frame 切入 walking 段，再播 1.0 s 进入预取窗 -> 稳态续段不再带 ramp_s
    now[0] += 0.20
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk is not None and bridge._current_chunk.regime == "walking"
    now[0] += 1.00
    assert bridge.step_once_for_test() is True
    assert "ramp_s" not in client.calls[-1]


def test_runaway_free_turn_and_idle_seeds_retry_cleanly():
    """回归 offline_verify_87 clip1 Stop #2 (seq=15) & clip3 Turn #4 (seq=34)：
    1) free 原地转身抽到画大圈坏种子（span=0.90 m > 0.45 m）时，自动从同一分支源重采样 1 次并采用紧凑转身；
    2) free 平静待机抽到狂飘坏种子（span=1.60 m > 0.32 m）时，自动改用 waypoints(v=0) 重采样 1 次停稳。"""
    now = [200.0]
    ctx = [MotionContext(nav_mode="idle", navigation=True)]

    class _RunawayClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._seq = 0
            self.turn_calls = 0
            self.idle_drift_injected = False

        def health(self, *, timeout_s: float = 1.0) -> dict[str, Any]:
            return {"ready": True, "pcvr_supported": True, "text_encoder_mode": "minilm_onnx"}

        def step(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
            self.calls.append(dict(payload))
            self._seq += 1
            pose = _make_fake_pose(frames=40)
            mode = payload.get("constraint_mode")
            prompt = str(payload.get("prompt") or "")
            if "turns around" in prompt:
                self.turn_calls += 1
                if self.turn_calls == 1:
                    # 第 1 次转身抽到画大圈坏种子（0.90 m 漂移 + 正常右转 -60°）
                    for i in range(40):
                        pose["root_positions"][i][2] = 0.90 * (i / 39.0)
                        pose["root_heading"][i] = math.radians(-60.0 * (i / 39.0))
                elif self.turn_calls == 2:
                    # 重试抽到正常原地右转（0.12 m, -65°）
                    for i in range(40):
                        pose["root_positions"][i][2] = 0.12 * (i / 39.0)
                        pose["root_heading"][i] = math.radians(-65.0 * (i / 39.0))
                elif self.turn_calls == 3:
                    # 下一次左转抽到反向/哑火坏种子（请求左转却右转 -35°）
                    for i in range(40):
                        pose["root_positions"][i][2] = 0.05 * (i / 39.0)
                        pose["root_heading"][i] = math.radians(-35.0 * (i / 39.0))
                else:
                    # 重试抽到正常原地左转（0.10 m, +75°）
                    for i in range(40):
                        pose["root_positions"][i][2] = 0.10 * (i / 39.0)
                        pose["root_heading"][i] = math.radians(75.0 * (i / 39.0))
            elif mode == "free" and "stands calmly" in prompt and self._seq >= 4 and not self.idle_drift_injected:
                # 首次切回平静待机时注入狂飘坏种子（1.60 m 漂移）
                self.idle_drift_injected = True
                for i in range(40):
                    pose["root_positions"][i][2] = 1.60 * (i / 39.0)
            return {
                "ok": True,
                "seq": self._seq,
                "fps": 20.0,
                "branch_frame": payload.get("branch_frame"),
                "pose": pose,
            }

    client = _RunawayClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.90),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    # 1) 初始待机段 (seq=1)
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None

    # 2) 原地右转 -> 第 1 次画大圈（0.90 m）被拦截，自动同分支重采样（0.12 m）并采用
    now[0] += 0.25
    ctx[0] = MotionContext(yaw_rate_rps=-1.14, nav_mode="turning", navigation=True)
    assert bridge.step_once_for_test() is True
    assert client.turn_calls == 2
    assert client.calls[-1]["constraint_mode"] == "free"
    assert client.calls[-1]["branch_seq"] == 1
    assert bridge._current_chunk is not None and bridge._current_chunk.seq == 3

    # 3) 转完回平静待机 -> 第 1 次 free 待机狂飘 1.60 m 被拦截，自动切 waypoints(v=0) 重采样停稳
    now[0] += 0.30
    ctx[0] = MotionContext(nav_mode="idle", navigation=True)
    assert bridge.step_once_for_test() is True
    assert client.calls[-2]["constraint_mode"] == "free"
    assert client.calls[-1]["constraint_mode"] == "waypoints"
    assert client.calls[-1]["v_fwd_mps"] == 0.0
    assert client.calls[-1]["branch_seq"] == 3
    active_idle = bridge._next_chunk or bridge._current_chunk
    assert active_idle is not None and active_idle.seq == 5

    # 4) 切入原地左转 -> 第 1 次反向转（-35°）被拦截，自动同分支重采样并采用正确左转（+75°）
    now[0] += 0.35
    assert bridge.latest_frame() is not None
    ctx[0] = MotionContext(yaw_rate_rps=+1.14, nav_mode="turning", navigation=True)
    assert bridge.step_once_for_test() is True
    assert client.turn_calls == 4
    assert bridge._current_chunk is not None and bridge._current_chunk.seq == 7


def test_turning_onset_trim_and_fast_cutover_protect_lowering_hands():
    """回归鼓掌转起转/起走手被拉下：
    1) _turning_onset_offset_s 遇到前摇期间双手自然放下（>8 cm 位移）时不得跳帧裁掉放手过程；
    2) fast_cutover 在手部存在明显高度差时自动放宽融合时长（260-420 ms），不走 100 ms 暴力拽手。"""
    from neko_anyadance_body.backend.ardy_bridge import _MotionChunk, _turning_onset_offset_s
    from neko_anyadance_body.backend.model import neutral_frame

    anchors = [(0.0, (0.0, 0.0))] * 24 + [(math.radians(5.0 * (i + 1)), (0.0, 0.0)) for i in range(16)]
    # 垂手静态待机 -> 正常裁掉 21 帧前摇
    static_frames = [neutral_frame() for _ in range(40)]
    assert _turning_onset_offset_s(anchors, +1.14, 20.0, frames=static_frames) == pytest.approx(21 / 20.0)

    # 双手从胸前 1.15 m 放回体侧 0.62 m -> 帧 3 时位移已 >8 cm，必须停在帧 2（绝不跳到帧 21！）
    lowering_frames = []
    for i in range(40):
        f = neutral_frame()
        frac = min(1.0, i / 12.0)
        y = 1.15 - 0.53 * frac
        for dev in ("left_controller", "right_controller"):
            p = f.devices[dev].position
            f.devices[dev].position = (p[0], y, p[2])
        lowering_frames.append(f)
    assert _turning_onset_offset_s(anchors, +1.14, 20.0, frames=lowering_frames) <= 0.15

    # fast_cutover 手部大落差保护：50 cm 落差放宽到 400+ ms，垂手小落差保持 100 ms
    now = [50.0]
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, crossfade_ms=300, locomotion_crossfade_ms=100),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        client=_FakeArdyClient(),
        clock=lambda: now[0],
    )
    high = neutral_frame()
    low = neutral_frame()
    for dev in ("left_controller", "right_controller"):
        p = high.devices[dev].position
        high.devices[dev].position = (p[0], 1.15, p[2])
        low.devices[dev].position = (p[0], 0.65, p[2])
    bridge._last_sampled_frame = high
    c_big = _MotionChunk(seq=2, prompt="walk", stabilize_mode="walking", fps=20.0, frames=[low] * 10, regime="walking", fast_cutover=True)
    bridge._activate_chunk_locked(c_big, now[0])
    assert bridge._blend_duration_s >= 0.38

    bridge._last_sampled_frame = low
    c_small = _MotionChunk(seq=3, prompt="walk", stabilize_mode="walking", fps=20.0, frames=[low] * 10, regime="walking", fast_cutover=True)
    bridge._activate_chunk_locked(c_small, now[0] + 1.0)
    assert bridge._blend_duration_s == pytest.approx(0.10)


@pytest.mark.parametrize(
    "allow_travel,offset_m,expect_settle",
    [(False, 0.40, True), (True, 0.70, True), (True, 1.08, False)],
)
def test_expressive_to_turning_inherits_navigation_settle_without_foot_slide(
    allow_travel, offset_m, expect_settle, monkeypatch
):
    """回归实机 verify_92 clip2 (c=201 clap -> c=202 turning)：
    偏心站位（如 0.40 m）鼓掌后直接触发导航原地转身时，必须在 <= 1.00 m 合法封顶半径内继承
    navigation_settle=True，严禁触发 turning_roomscale 缩圈回中在双手垂落期间把静止双脚硬拖滑冰。"""
    now = [600.0]
    ctx = [MotionContext(navigation=False)]
    client = _FakeArdyClient()
    orig_step = client.step

    def shifted_step(payload, *, timeout_s=None):
        resp = orig_step(payload, timeout_s=timeout_s)
        for row in resp["pose"]["root_positions"]:
            row[2] = -offset_m
        return resp

    client.step = shifted_step
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    recorded = []
    orig_retarget = bridge.retargeter.retarget_pose_dict

    def observe(pose, **kwargs):
        recorded.append(kwargs)
        return orig_retarget(pose, **kwargs)

    monkeypatch.setattr(bridge.retargeter, "retarget_pose_dict", observe)
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk is not None and bridge._current_chunk.frame_anchors is not None
    bridge._current_chunk.frame_anchors = [(h, (0.0, 0.0)) for h, _ in bridge._current_chunk.frame_anchors]

    # 1) 触发原地鼓掌（explicit）
    bridge.set_prompt(
        "A person claps their hands happily in front of their chest.",
        duration_s=1.5,
        allow_travel=allow_travel,
    )
    now[0] += 0.20
    assert bridge.step_once_for_test() is True
    assert recorded[-1]["navigation_settle"] is False
    now[0] += 0.50
    assert bridge.latest_frame() is not None
    assert bridge._current_chunk is not None and bridge._current_chunk.explicit is True

    # 2) 鼓掌结束瞬间立刻触发原地转身（直接跳过中间 idle）
    now[0] += 1.40
    ctx[0] = MotionContext(yaw_rate_rps=+1.10, nav_mode="turning")
    assert bridge.latest_frame() is not None
    assert bridge.step_once_for_test() is True
    assert recorded[-1]["stabilize_mode"] == "turning"
    assert recorded[-1]["navigation_settle"] is expect_settle, offset_m
    nxt = bridge._next_chunk or bridge._current_chunk
    assert nxt is not None and nxt.regime == "turning"
    assert nxt.navigation is expect_settle
    foot_slide = math.dist(nxt.frames[0].devices["left_foot"].position, nxt.frames[-1].devices["left_foot"].position)
    if expect_settle:
        assert foot_slide < 1e-6, (offset_m, foot_slide)
    else:
        assert foot_slide > 0.10, (offset_m, foot_slide)


def test_vel_drive_braking_under_low_intent_and_trough_soft_stop_never_clamps_stopping_step(tmp_path):
    """回归实机 verify_92 停步脚滑：
    1) 巡航波谷瞬时调用 soft_stop_locomotion() 时，decel_tail 上限继承巡航峰值而非锁死在低谷；
    2) 若上层把残余 intent.vertical 压进 <0.25 m/s 区间而 ARDY 已切入自然刹停段，
       vel_drive 必须继续按入刹前步速 1:1 跟随 ARDY 收脚步（绝不夹死在 0.05 m/s 原地搓脚），
       并在收步低于落脚阈值或站稳后干脆归零。"""
    import time
    from neko_anyadance_body.backend.service import BackendService

    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)

    class _OscStub:
        def __init__(self):
            self.axes_calls = []
            self.stop_calls = 0

        def snapshot(self, include_parameters=False):
            return {"active_axes": {}}

        def motion_feedback(self, max_age_ms=350):
            return {"available": False}

        def set_axes(self, axes, duration_s):
            self.axes_calls.append((dict(axes), float(duration_s)))
            return True, None

        def stop_axes(self, names):
            self.stop_calls += 1
            return True, None

        def stop_all_axes(self):
            self.stop_calls += 1
            return True, None

    class _ArdyStub:
        def __init__(self):
            self.vf = 1.15
            self.regime = "walking"
            self.braking = True

        def is_active(self):
            return True

        def is_standing_idle(self):
            return False

        def is_braking_or_walking(self):
            return self.braking

        def snapshot(self):
            return {"stabilize_mode": self.regime}

        def notify_context_changed(self):
            pass

        def notify_locomotion_stopped(self):
            pass

        def sample_root_velocity(self, *, lead_s=0.06):
            return (self.vf, 0.0, self.regime, True)

    osc = _OscStub()
    ardy = _ArdyStub()
    svc.osc = osc
    svc.ardy = ardy
    svc._navmesh_near_obstacle_stop = lambda: False  # type: ignore[method-assign]

    # 1) 巡航 0.36 (~1.16 m/s) -> 恰逢双支撑波谷 0.55 m/s 时触发 soft_stop_locomotion()
    svc.set_locomotion(0.36, 0.0, 400, navigation=True)
    t0 = time.monotonic()
    assert svc._step_ardy_vel_drive(t0 + 0.02) is True
    ardy.vf = 0.55
    assert svc._step_ardy_vel_drive(t0 + 0.04) is True
    ok_soft, _ = svc.soft_stop_locomotion()
    assert ok_soft is True
    assert svc._locomotion_decel_tail is not None
    assert svc._locomotion_decel_tail.max_fwd_mps >= 1.40
    # 刹车段尚未激活（仍在 walking 尾拍）时最后一步蹬地 1.18 m/s 完整跟出，不被 0.55 m/s 波谷截断
    ardy.vf = 1.18
    assert svc._step_ardy_vel_drive(t0 + 0.08) is True
    assert abs(svc._vel_drive_last_ardy_vel[0] - 1.18) < 1e-3

    # 2) 防御性纵深：巡航后若外部发 0.12（tgt_fwd=0.089 m/s < 0.25）且 ARDY 已进入 braking idle，
    #    vel_drive 仍按 0.65 m/s 完整跟随收脚步，随后低于 0.20 m/s 或站定后干脆归零
    svc._locomotion_decel_tail = None
    ardy.regime = "walking"
    ardy.vf = 1.15
    ardy.braking = True
    svc.set_locomotion(0.36, 0.0, 400, navigation=True)
    t1 = time.monotonic()
    assert svc._step_ardy_vel_drive(t1 + 0.02) is True
    svc.set_locomotion(0.12, 0.0, 400, navigation=True)
    ardy.regime = "idle"
    ardy.vf = 0.65
    ardy.braking = True
    assert svc._step_ardy_vel_drive(t1 + 0.06) is True
    assert abs(svc._vel_drive_last_ardy_vel[0] - 0.65) < 1e-3
    # 落脚 <0.20 m/s -> 干脆归零，不再发 0.11 死区爬行
    ardy.vf = 0.15
    assert svc._step_ardy_vel_drive(t1 + 0.10) is True
    assert svc._vel_drive_last_axes == (0.0, 0.0)
    # 站定后（braking=False）即使残余 0.12 意图仍挂着也不再推杆
    ardy.vf = 0.30
    ardy.braking = False
    assert svc._step_ardy_vel_drive(t1 + 0.14) is True
    assert svc._vel_drive_last_axes == (0.0, 0.0)


def test_walk_start_grace_waits_for_slow_gpu_without_skating_and_exposes_awaiting_flag(tmp_path):
    """回归真机 verify_93 Leg 1 起步滑冰：
    turning -> set_locomotion 后若首次 waypoints GPU 编译或抖动耗时 2.5 s，
    vel_drive 在 3.50 s 起步宽限内保持 awaiting_walk_start=True 且零推杆（绝不在原地平推 1.0 m/s 滑冰），
    待 ARDY 切入 walking 同帧立即 1:1 推杆；极端超时 (>3.50 s) 仍温和兜底防死锁。"""
    import time
    from neko_anyadance_body.backend.service import BackendService

    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)

    class _OscStub:
        def __init__(self):
            self.axes_calls = []

        def snapshot(self, include_parameters=False):
            return {"active_axes": {}}

        def motion_feedback(self, max_age_ms=350):
            return {"available": False}

        def set_axes(self, axes, ttl):
            self.axes_calls.append((dict(axes), ttl))
            return True, None

        def stop_axes(self, axes=None):
            return True, None

        def stop_all_axes(self):
            return True, None

    class _ArdyStub:
        def __init__(self):
            self.regime = "turning"
            self.vf = 0.0

        def is_active(self):
            return True

        def is_standing_idle(self):
            return False

        def snapshot(self):
            return {"stabilize_mode": self.regime}

        def notify_context_changed(self):
            pass

        def notify_locomotion_stopped(self):
            pass

        def sample_root_velocity(self, *, lead_s=0.06):
            return (self.vf, 0.0, self.regime, True)

    osc = _OscStub()
    ardy = _ArdyStub()
    svc.osc = osc  # type: ignore[assignment]
    svc.ardy = ardy  # type: ignore[assignment]
    svc._navmesh_near_obstacle_stop = lambda: False  # type: ignore[method-assign]

    ok, _ = svc.set_locomotion(0.36, 0.0, 400, navigation=True)
    assert ok is True
    assert svc._ardy_awaiting_walk_start() is True
    t0 = svc._locomotion_intent.created_at

    # 1.5 s 与 2.6 s 时 GPU 仍在生成 walking 段：零推杆、不滑冰
    assert svc._step_ardy_vel_drive(t0 + 1.50) is True
    assert svc._ardy_awaiting_walk_start() is True
    assert osc.axes_calls == []
    assert svc._step_ardy_vel_drive(t0 + 2.60) is True
    assert svc._ardy_awaiting_walk_start() is True
    assert osc.axes_calls == []

    # 2.75 s ARDY 切入 walking -> 当帧立刻 1:1 推杆
    ardy.regime = "walking"
    ardy.vf = 1.05
    assert svc._step_ardy_vel_drive(t0 + 2.75) is True
    assert svc._ardy_awaiting_walk_start() is False
    assert len(osc.axes_calls) == 1
    assert abs(svc._vel_drive_last_ardy_vel[0] - 1.05) < 1e-3

    # 极端卡死场景 (>3.50 s 仍未进 walking) 依然安全兜底防死锁
    svc._locomotion_intent = None
    svc._vel_drive_last_axes = (0.0, 0.0)
    osc.axes_calls.clear()
    ardy.regime = "idle"
    ardy.vf = 0.0
    ardy.is_standing_idle = lambda: True  # type: ignore[method-assign]
    svc.set_locomotion(0.36, 0.0, 400, navigation=True)
    t1 = svc._locomotion_intent.created_at
    assert svc._step_ardy_vel_drive(t1 + 3.55) is True
    assert svc._ardy_awaiting_walk_start() is False
    assert len(osc.axes_calls) == 1


def test_build_chase_waypoints_local_cruising_curve_and_goal_decel():
    """稀疏追目标路点编译器：巡航弯道每 8 帧给点+0.36s 起步斜坡；终点进视野时自带减速与站稳锚点。"""
    from neko_anyadance_body.backend.ardy_bridge import build_chase_waypoints_local

    # 1) 4 m 长弯道（左拐），从静止起步
    curve_pts = [(0.0, 0.0)]
    for i in range(1, 21):
        s = i * 0.20
        ang = min(math.radians(40.0), s * 0.25)
        curve_pts.append((s * math.cos(ang * 0.5), -s * math.sin(ang * 0.5)))
    wps, reaches, peak, net_deg, max_lat = build_chase_waypoints_local(
        {
            "path_id": 7,
            "points_local": tuple(curve_pts),
            "remaining_m": 4.0,
            "reaches_goal": False,
            "cruise_speed_mps": 1.35,
        },
        stride_scale=0.8314,
        cur_speed_mps=0.0,
        is_starting=True,
    )
    assert reaches is False
    assert [w["frame"] for w in wps] == [7, 15, 23, 31, 39]
    assert net_deg > 15.0  # 左拐为正
    assert max_lat > 0.20
    # 稀疏路点附带平滑限速（<=85°/s）的切向朝向引导，避免偏角起步横着螃蟹走
    assert all("heading_delta" in w for w in wps)
    assert 0.0 < wps[0]["heading_delta"] <= math.radians(36.0)
    assert wps[-1]["heading_delta"] >= wps[0]["heading_delta"]
    # 起步首段受 0.36 s 斜坡柔化，首 0.4 s 世界位移远小于满速 0.54 m
    d0_world = math.hypot(wps[0]["forward"], wps[0]["right"]) * 0.8314
    assert 0.12 < d0_world < 0.42

    # 2) 1.2 m 目标抵近（巡航中进入终点视野）：必须自带减速并把精确终点钉在到达帧与末帧 39
    goal_pts = [(0.0, 0.0), (0.4, -0.05), (0.8, -0.15), (1.15, -0.30)]
    wps_g, reaches_g, _, _, _ = build_chase_waypoints_local(
        {
            "path_id": 8,
            "points_local": tuple(goal_pts),
            "remaining_m": 1.20,
            "reaches_goal": True,
            "cruise_speed_mps": 1.30,
        },
        stride_scale=0.8314,
        cur_speed_mps=1.30,
        is_starting=False,
    )
    assert reaches_g is True
    assert wps_g[-1]["frame"] == 39
    # 倒数最后两个锚点均钉在同一精确终点（源骨架米）且站稳朝向保持恒定，防原地自由乱拧
    assert abs(wps_g[-1]["forward"] * 0.8314 - 1.15) < 0.01
    assert abs(wps_g[-1]["right"] * 0.8314 - (-0.30)) < 0.01
    assert abs(wps_g[-2]["forward"] - wps_g[-1]["forward"]) < 1e-4
    assert abs(wps_g[-2]["right"] - wps_g[-1]["right"]) < 1e-4
    assert abs(wps_g[-2]["heading_delta"] - wps_g[-1]["heading_delta"]) < 1e-4


def _run_path_chase_yaw_telescoping_check(
    *,
    relax_open_straight: bool,
    path_target: dict[str, Any],
    expected_waypoint_heading: bool,
    curve_delta_deg: float,
) -> tuple[list[dict[str, Any]], float]:
    """共享辅助：验证指定 waypoint_heading 模式下追目标路点载荷与跨段 yaw_handoff 严格伸缩连续性。"""
    from neko_anyadance_body.backend.ardy_bridge import _sample_anchor_yaw

    def _ry_mat(deg: float) -> list[list[float]]:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]

    def _pose_chunk(start_x: float, start_z: float, start_deg: float, delta_deg: float, step_m: float):
        eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        rots, roots, hdgs = [], [], []
        x, z = start_x, start_z
        for t in range(40):
            u = t / 39.0
            deg = start_deg + delta_deg * u
            h = math.radians(deg)
            if t > 0 and step_m > 0.0:
                x += step_m * math.sin(h)
                z += step_m * math.cos(h)
            r_list = [eye for _ in range(27)]
            r_list[0] = _ry_mat(deg)
            rots.append(r_list)
            roots.append([x, 0.96, z])
            hdgs.append(h)
        return {
            "local_rot_mats": rots,
            "root_positions": roots,
            "root_heading": hdgs,
            "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
        }

    class _PathClient:
        def __init__(self, support_wp: bool):
            self.support_wp = support_wp
            self.payloads: list[dict[str, Any]] = []
            self.seq = 0
            self.end_pose = (0.0, 0.0, 0.0)

        def health(self, timeout_s=None):
            return {
                "ready": True,
                "pcvr_supported": True,
                "pcvr_path_waypoints": self.support_wp,
                "text_encoder_mode": "minilm_onnx",
            }

        def step(self, payload, timeout_s=None):
            self.payloads.append(dict(payload))
            self.seq += 1
            x0, z0, d0 = self.end_pose
            if payload.get("waypoints_local"):
                pose = _pose_chunk(x0, z0, d0, curve_delta_deg, 0.055)
            else:
                pose = _pose_chunk(x0, z0, d0, 0.0, 0.0)
            lp = pose["root_positions"][-1]
            lh = math.degrees(pose["root_heading"][-1])
            self.end_pose = (lp[0], lp[2], lh)
            return {
                "ok": True,
                "seq": self.seq,
                "fps": 20.0,
                "frames": 40,
                "generation_ms": 120.0,
                "pose": pose,
            }

    now = [100.0]
    ctx_box = [
        MotionContext(
            v_fwd_mps=1.30,
            nav_mode="walking",
            navigation=True,
            path_target=dict(path_target),
        )
    ]
    client = _PathClient(support_wp=True)
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(
            enabled=True,
            service_url="http://127.0.0.1:2346",
            living_idle=False,
            relax_open_straight_heading=relax_open_straight,
        ),
        BodyProfile(),
        SafetyConfig(),
        client=client,  # type: ignore[arg-type]
        context_provider=lambda: ctx_box[0],
        clock=lambda: now[0],
    )
    # 第一段（起步）：无论是否开启直路放松，起步段均保留朝向引导
    assert bridge.step_once_for_test() is True
    assert len(client.payloads) == 1
    p0 = client.payloads[0]
    assert p0["constraint_mode"] == "waypoints"
    assert p0["waypoint_heading"] is True
    assert isinstance(p0.get("waypoints_local"), list) and len(p0["waypoints_local"]) in (2, 5)

    f_start = bridge.latest_frame()
    assert f_start is not None
    assert bridge.is_path_chase_active() is True
    assert bridge.snapshot()["path_chase_active"] is True
    sched_yaw = float(getattr(f_start, "yaw_handoff_rad", 0.0) or 0.0)
    cur0 = bridge._current_chunk
    assert cur0 is not None and cur0.frame_anchors
    base_diff = sched_yaw - cur0.frame_anchors[0][0]

    # 推进至预取窗，生成稳态续段并验证目标朝向选项（True 或 False）
    for step_i in range(1, 24):
        now[0] += 0.05
        fr = bridge.latest_frame()
        assert fr is not None
        sched_yaw += float(getattr(fr, "yaw_handoff_rad", 0.0) or 0.0)
        el = now[0] - cur0.started_at
        expected_align = _sample_anchor_yaw(cur0.frame_anchors, el, cur0.fps)
        err = ((sched_yaw - expected_align - base_diff + math.pi) % (2.0 * math.pi)) - math.pi
        assert abs(err) < 1e-4, f"chunk0 step {step_i} yaw drift {math.degrees(err):.4f} deg"

    assert bridge.step_once_for_test() is True
    assert len(client.payloads) == 2
    p1 = client.payloads[1]
    assert p1["waypoint_heading"] is expected_waypoint_heading
    # 无论开启还是关闭 waypoint_heading，稳态续段均保持标准 5 点 root_indices 结构
    assert [w["frame"] for w in p1["waypoints_local"]] == [7, 15, 23, 31, 39]

    # 跨段切入第 2 段并继续验证逐帧与跨段偏航伸缩连续性
    for step_i in range(24, 52):
        now[0] += 0.05
        fr = bridge.latest_frame()
        assert fr is not None
        sched_yaw += float(getattr(fr, "yaw_handoff_rad", 0.0) or 0.0)
        cur_now = bridge._current_chunk
        assert cur_now is not None and cur_now.frame_anchors and cur_now.started_at is not None
        el = min(cur_now.duration_s, now[0] - cur_now.started_at)
        expected_align = _sample_anchor_yaw(cur_now.frame_anchors, el, cur_now.fps)
        err = ((sched_yaw - expected_align - base_diff + math.pi) % (2.0 * math.pi)) - math.pi
        assert abs(err) < 1e-4, f"chunk1 step {step_i} yaw drift {math.degrees(err):.4f} deg"

    # 切回 idle 并接续下一段：跨段边界余量自动补齐（0° 掉角、0° 跳变）
    ctx_box[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", navigation=True)
    assert bridge.step_once_for_test() is True
    now[0] += 0.50
    f_idle = bridge.latest_frame()
    assert f_idle is not None
    sched_yaw += float(getattr(f_idle, "yaw_handoff_rad", 0.0) or 0.0)
    cur_end = bridge._current_chunk
    assert cur_end is not None and cur_end.frame_anchors
    err_end = ((sched_yaw - cur_end.frame_anchors[0][0] - base_diff + math.pi) % (2.0 * math.pi)) - math.pi
    assert abs(err_end) < 1e-4
    expected_total_deg = math.degrees(cur_end.frame_anchors[0][0] - cur0.frame_anchors[0][0])
    assert abs(math.degrees(sched_yaw) - expected_total_deg) < 0.5
    return client.payloads, math.degrees(sched_yaw)


def test_path_chase_sends_waypoints_heading_enabled_and_telescopes_yaw_handoff():
    """朝向引导开启模式（弯道/默认）：
    1) 发送 waypoints_local + waypoint_heading=True；
    2) 弯道播放及跨段切入 idle 全程，累计 yaw_handoff_rad 与 align_theta 严格伸缩抵消（0° 漂移/跳变）；
    3) 旧版 motion-service 未宣告 pcvr_path_waypoints 时自动退回常规速度路点。"""
    payloads, total_deg = _run_path_chase_yaw_telescoping_check(
        relax_open_straight=False,
        path_target={
            "path_id": 11,
            "points_local": ((0.0, 0.0), (0.8, -0.12), (1.6, -0.45), (2.4, -0.95)),
            "remaining_m": 4.2,
            "reaches_goal": False,
            "cruise_speed_mps": 1.30,
        },
        expected_waypoint_heading=True,
        curve_delta_deg=36.0,
    )
    assert payloads[0]["waypoint_heading"] is True
    assert payloads[1]["waypoint_heading"] is True
    assert all("heading_delta" in w for w in payloads[0]["waypoints_local"])
    assert total_deg > 45.0

    # 旧版 motion-service（pcvr_path_waypoints=False）自动退回常规速度路点
    class _OldClient:
        def __init__(self):
            self.payloads: list[dict[str, Any]] = []

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": False}

        def step(self, payload, timeout_s=None):
            self.payloads.append(dict(payload))
            eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            return {
                "ok": True,
                "seq": 1,
                "fps": 20.0,
                "frames": 40,
                "generation_ms": 100.0,
                "pose": {
                    "local_rot_mats": [[eye for _ in range(27)] for _ in range(40)],
                    "root_positions": [[0.0, 0.96, 0.05 * t] for t in range(40)],
                    "root_heading": [0.0 for _ in range(40)],
                    "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
                },
            }

    client_old = _OldClient()
    bridge_old = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, service_url="http://127.0.0.1:2346", living_idle=False),
        BodyProfile(),
        SafetyConfig(),
        client=client_old,  # type: ignore[arg-type]
        context_provider=lambda: MotionContext(
            v_fwd_mps=1.20,
            nav_mode="walking",
            navigation=True,
            path_target={"path_id": 1, "points_local": ((0.0, 0.0), (1.5, -0.3)), "remaining_m": 2.0, "reaches_goal": False},
        ),
        clock=lambda: 200.0,
    )
    assert bridge_old.step_once_for_test() is True
    assert "waypoints_local" not in client_old.payloads[0]
    assert bridge_old.latest_frame() is not None
    assert bridge_old.is_path_chase_active() is False


def test_path_chase_open_straight_heading_disabled_and_telescopes_yaw_handoff():
    """P2 朝向放松对照模式（开阔、已对正、非起步直路）：
    1) 开启 relax_open_straight_heading 时，开阔直路稳态续段整段发送 waypoint_heading=False，
       保持相同 root_indices/root_xz，且跨段 yaw_handoff 依然 0° 漂移/跳变；
    2) 遇到弯道、窄道或抵近终点时立即恢复 waypoint_heading=True，并保留 1 段稳定恢复迟滞。"""
    payloads, total_deg = _run_path_chase_yaw_telescoping_check(
        relax_open_straight=True,
        path_target={
            "goal_id": 7,
            "path_id": 12,
            "points_local": ((0.0, 0.0), (1.2, 0.0), (2.4, 0.0), (3.6, 0.0)),
            "remaining_m": 4.5,
            "reaches_goal": False,
            "lookahead_err_rad": 0.03,
            "clearance_m": (2.8, 2.2, 2.2),
            "avoid_bias_ema": 0.02,
            "cruise_speed_mps": 1.30,
        },
        expected_waypoint_heading=False,
        curve_delta_deg=8.0,
    )
    assert payloads[0]["waypoint_heading"] is True
    assert payloads[1]["waypoint_heading"] is False
    assert total_deg > 8.0

    # 窄道或弯道场景下即使开关开启，也必须保持 waypoint_heading=True
    narrow_payloads, _ = _run_path_chase_yaw_telescoping_check(
        relax_open_straight=True,
        path_target={
            "goal_id": 8,
            "path_id": 13,
            "points_local": ((0.0, 0.0), (1.2, 0.0), (2.4, 0.0), (3.6, 0.0)),
            "remaining_m": 4.5,
            "reaches_goal": False,
            "lookahead_err_rad": 0.03,
            "clearance_m": (2.2, 0.75, 2.2),  # 左侧窄道 < 1.2 m
            "avoid_bias_ema": 0.02,
            "cruise_speed_mps": 1.30,
        },
        expected_waypoint_heading=True,
        curve_delta_deg=4.0,
    )
    assert narrow_payloads[1]["waypoint_heading"] is True


def test_service_path_chase_defers_open_loop_turn_and_tracks_curved_lateral_vel_drive(tmp_path):
    """service 耦合闭环验收：
    1) path_chase 行走中 _navigator_send_turn 绝不再向 scheduler 下发开环 turn 造成双倍拧脚；
    2) 过弯/斜步时 _step_ardy_vel_drive 1:1 透传显著侧向速度（>=0.16 m/s）；
    3) goal_approach 落脚降至 <0.20 m/s 时立刻松杆归零。"""
    from neko_anyadance_body.backend.service import BackendService

    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)
    svc._started = True

    class _SchedStub:
        def __init__(self):
            self.turns = []

        def submit(self, kind, params):
            self.turns.append((kind, dict(params)))
            return {"accepted": True}

    class _OscStub:
        def __init__(self):
            self.axes_calls = []
            self.stops = 0

        def motion_feedback(self, max_age_ms=350):
            return {"available": False}

        def set_axes(self, axes, ttl):
            self.axes_calls.append(dict(axes))
            return True, None

        def stop_axes(self, axes=None):
            self.stops += 1
            return True, None

        def stop_all_axes(self):
            self.stops += 1
            return True, None

    class _ArdyChaseStub:
        def __init__(self):
            self.regime = "walking"
            self.vf = 1.05
            self.vr = -0.32
            self.path_chase = True
            self.goal_approach = False

        def is_active(self):
            return True

        def is_standing_idle(self):
            return self.regime == "idle"

        def is_path_chase_active(self):
            return self.path_chase

        def is_goal_approach_active(self):
            return self.goal_approach

        def snapshot(self):
            return {"stabilize_mode": self.regime}

        def notify_context_changed(self):
            pass

        def notify_locomotion_stopped(self):
            pass

        def sample_root_velocity(self, *, lead_s=0.06):
            return (self.vf, self.vr, self.regime, True)

    sched = _SchedStub()
    osc = _OscStub()
    ardy = _ArdyChaseStub()
    svc.scheduler = sched  # type: ignore[assignment]
    svc.osc = osc  # type: ignore[assignment]
    svc.ardy = ardy  # type: ignore[assignment]
    svc._navmesh_near_obstacle_stop = lambda: False  # type: ignore[method-assign]
    svc._start_ardy_vel_drive_thread = lambda: None  # type: ignore[method-assign]

    ok, _ = svc.set_locomotion(0.36, 0.0, 400, navigation=True)
    assert ok is True
    t0 = svc._locomotion_intent.created_at

    # 1) path_chase 行走中（及 awaiting_walk_start 等待起步首段期间）_navigator_send_turn 直接让位，不重复向 scheduler 发开环 turn
    assert svc._navigator_send_turn(4.5) is True
    assert sched.turns == []
    ardy.path_chase = False
    ardy.regime = "idle"
    svc._locomotion_intent.awaiting_walk_start = True
    assert svc._navigator_send_turn(4.5) is True
    assert sched.turns == []
    svc._locomotion_intent.awaiting_walk_start = False
    ardy.regime = "walking"
    ardy.path_chase = True

    # 2) 过弯时 1:1 透传前向与显著侧向速度（|v_right| = 0.32 >= 0.16）
    assert svc._step_ardy_vel_drive(t0 + 0.05) is True
    assert len(osc.axes_calls) == 1
    assert osc.axes_calls[-1]["move_vertical"] > 0.20
    assert osc.axes_calls[-1]["move_horizontal"] < -0.10

    # 3) goal_approach 落脚降至 <0.20 m/s 时干脆归零松杆
    ardy.goal_approach = True
    ardy.vf = 0.12
    ardy.vr = -0.05
    assert svc._step_ardy_vel_drive(t0 + 0.10) is True
    assert osc.stops >= 1
    assert svc._vel_drive_last_axes == (0.0, 0.0)


def test_goal_approach_urgent_upgrades_fallback_walk_and_resumes_early_plant():
    """回归实机 verify_96_v2 Clip 1 两处边界：
    1) 出发瞬时遇障退回直行（path_chase=False）后路径恢复畅通且距终点 <= 1.25 m，
       立即触发 goal_approach_urgent 切入精准停步，避免巡航直冲过终点；
    2) goal_approach 在前半段提前落稳停步（如定位回跳）但导航仍在 walking，
       落稳 0.18 s 后立即按静止起步（is_starting=True）补迈步，不原地空等 1.4 s；
       而正常到达切回 idle 时保持 goal_landing_in_progress 绝不打断。"""
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    def _pose_seq(move_frames: int, step_m: float):
        rots = [[eye for _ in range(27)] for _ in range(40)]
        roots = []
        z = 0.0
        for t in range(40):
            if 0 < t <= move_frames:
                z += step_m
            roots.append([0.0, 0.96, z])
        return {
            "local_rot_mats": rots,
            "root_positions": roots,
            "root_heading": [0.0 for _ in range(40)],
            "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
        }

    class _EdgeClient:
        def __init__(self):
            self.payloads: list[dict] = []
            self.seq = 0

        def health(self, timeout_s=None):
            return {
                "ready": True,
                "pcvr_supported": True,
                "pcvr_path_waypoints": True,
                "text_encoder_mode": "minilm_onnx",
            }

        def step(self, payload, timeout_s=None):
            self.payloads.append(dict(payload))
            self.seq += 1
            # 第 1 段为纯直行巡航；后续 goal_approach 段在前 10 帧走完、后 30 帧原地站稳
            if payload.get("waypoints_local"):
                pose = _pose_seq(move_frames=10, step_m=0.055)
            else:
                pose = _pose_seq(move_frames=39, step_m=0.065)
            return {
                "ok": True,
                "seq": self.seq,
                "fps": 20.0,
                "frames": 40,
                "generation_ms": 110.0,
                "pose": pose,
            }

    now = [300.0]
    ctx_box = [MotionContext(v_fwd_mps=1.30, nav_mode="walking", navigation=True, path_target=None)]
    client = _EdgeClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, service_url="http://127.0.0.1:2346", living_idle=False),
        BodyProfile(),
        SafetyConfig(),
        client=client,  # type: ignore[arg-type]
        context_provider=lambda: ctx_box[0],
        clock=lambda: now[0],
    )
    # 1) 初始瞬时遇障（path_target=None）生成降级直行段（path_chase=False, goal_approach=False）
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    assert bridge.is_path_chase_active() is False
    assert bridge.is_goal_approach_active() is False

    # 0.25 s 后前方开阔且距终点 0.90 m：即使 cur.path_chase=False 也必须立刻升级为 goal_approach！
    now[0] += 0.25
    ctx_box[0] = MotionContext(
        v_fwd_mps=1.30,
        nav_mode="walking",
        navigation=True,
        path_target={
            "path_id": 21,
            "points_local": ((0.0, 0.0), (0.45, -0.05), (0.90, -0.10)),
            "remaining_m": 0.90,
            "reaches_goal": True,
            "cruise_speed_mps": 1.30,
        },
    )
    assert bridge.step_once_for_test() is True
    assert len(client.payloads) == 2
    assert isinstance(client.payloads[1].get("waypoints_local"), list)
    # 激活该 goal_approach 段并验证 goal_arrive_s 已准确标出（~0.55 s）
    now[0] += 0.20
    assert bridge.latest_frame() is not None
    assert bridge.is_goal_approach_active() is True
    ga_chunk = bridge._current_chunk
    assert ga_chunk is not None and ga_chunk.goal_arrive_s is not None
    assert 0.40 <= ga_chunk.goal_arrive_s <= 0.75

    # 2a) 正常到达切回 idle 时：落稳后继续保持站立收尾，绝不打断生成额外段
    now[0] = ga_chunk.started_at + ga_chunk.goal_arrive_s + 0.25
    ctx_box[0] = MotionContext(v_fwd_mps=0.0, nav_mode="idle", navigation=True, path_target=None)
    assert bridge.step_once_for_test() is False
    assert len(client.payloads) == 2

    # 2b) 若定位回跳导致导航仍处于 walking（还剩 > 0.55 s 尾帧）：立即触发 goal_undershoot_resume 补迈步！
    ctx_box[0] = MotionContext(
        v_fwd_mps=1.00,
        nav_mode="walking",
        navigation=True,
        path_target={
            "path_id": 22,
            "points_local": ((0.0, 0.0), (0.35, 0.05), (0.65, 0.12)),
            "remaining_m": 0.66,
            "reaches_goal": True,
            "cruise_speed_mps": 1.20,
        },
    )
    assert bridge.step_once_for_test() is True
    assert len(client.payloads) == 3
    # 补迈步必须按静止起步（0.36 s 柔化斜坡），首路点世界位移明显小于满速 0.48 m
    wps_resume = client.payloads[2]["waypoints_local"]
    assert isinstance(wps_resume, list) and len(wps_resume) >= 2
    d0_w = math.hypot(wps_resume[0]["forward"], wps_resume[0]["right"]) * float(bridge.retargeter._scale)
    assert d0_w < 0.42


def test_decel_tail_bounds_walk_wait_and_cuts_quickly_on_walk_to_turn(tmp_path):
    """回归实机飞车：
    1) 非 goal_approach 巡航段软停后若 ARDY 因预取/慢帧超 0.35 s 仍滞留 regime='walking'，
       _DecelTail 必须在 0.35..0.63 s 平滑收零，绝不再满速 1.45 m/s 飞出 1.5 s；
    2) 行走切入原地转向（_nav_turn_rate_rps 活跃）时，立即清侧向速度并在 0.25 s 内收零，绝不飞过弯口。"""
    import time
    from neko_anyadance_body.backend.service import BackendService

    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)

    class _OscStub:
        def __init__(self):
            self.axes = []
            self.stops = 0

        def snapshot(self, include_parameters=False):
            return {"active_axes": {}}

        def motion_feedback(self, max_age_ms=350):
            return {"available": False}

        def set_axes(self, axes, ttl):
            self.axes.append(dict(axes))
            return True, None

        def stop_axes(self, axes=None):
            self.stops += 1
            return True, None

        def stop_all_axes(self):
            self.stops += 1
            return True, None

    class _WalkStub:
        def __init__(self):
            self.vf = 1.45
            self.vr = 0.35
            self.regime = "walking"
            self.path_chase = False
            self.goal_approach = False

        def is_active(self):
            return True

        def is_standing_idle(self):
            return False

        def is_braking_or_walking(self):
            return True

        def is_path_chase_active(self):
            return self.path_chase

        def is_goal_approach_active(self):
            return self.goal_approach

        def snapshot(self):
            return {"stabilize_mode": self.regime}

        def notify_context_changed(self):
            pass

        def notify_locomotion_stopped(self):
            pass

        def sample_root_velocity(self, *, lead_s=0.06):
            return (self.vf, self.vr, self.regime, True)

    svc.osc = _OscStub()  # type: ignore[assignment]
    ardy = _WalkStub()
    svc.ardy = ardy  # type: ignore[assignment]
    svc._navmesh_near_obstacle_stop = lambda: False  # type: ignore[method-assign]
    svc._start_ardy_vel_drive_thread = lambda: None  # type: ignore[method-assign]

    # 1) 正常停止但 ARDY 滞留 walking：0.20 s 内 1:1 跟随，0.50 s 已明显衰减，0.65 s 彻底归零
    svc.set_locomotion(0.45, 0.0, 400, navigation=True)
    t0 = time.monotonic()
    assert svc._step_ardy_vel_drive(t0 + 0.02) is True
    svc.soft_stop_locomotion()
    t_s = svc._locomotion_decel_tail.started_at
    assert svc._step_ardy_vel_drive(t_s + 0.20) is True
    assert svc._vel_drive_last_ardy_vel[0] >= 1.35
    assert svc._step_ardy_vel_drive(t_s + 0.50) is True
    assert 0.30 < svc._vel_drive_last_ardy_vel[0] < 0.90
    assert svc._step_ardy_vel_drive(t_s + 0.65) is False
    assert svc._locomotion_decel_tail is None
    assert svc._vel_drive_last_axes == (0.0, 0.0)

    # 2) 行走切原地转向：侧向立刻清零，0.125 s 半速，0.26 s 彻底归零
    ardy.path_chase = True
    svc.set_locomotion(0.45, 0.0, 400, navigation=True)
    t1 = time.monotonic()
    assert svc._step_ardy_vel_drive(t1 + 0.02) is True
    svc.soft_stop_locomotion()
    t_turn = svc._locomotion_decel_tail.started_at
    svc._nav_turn_rate_rps = 1.10
    svc._nav_turn_last_mono = t_turn + 0.01
    assert svc._step_ardy_vel_drive(t_turn + 0.125) is True
    assert abs(svc._vel_drive_last_ardy_vel[1]) < 1e-6  # 侧向速度立刻清零
    assert 0.50 < svc._vel_drive_last_ardy_vel[0] < 0.90
    assert svc._step_ardy_vel_drive(t_turn + 0.26) is False
    assert svc._locomotion_decel_tail is None
    assert svc._vel_drive_last_axes == (0.0, 0.0)


def test_idle_runaway_catches_post_turn_momentum_spin_and_retries():
    """回归 verify_96_v2 clip1 t=8.85：turning 切回 free idle 时若原地不漂但惯性空拧 +52°，
    idle_runaway 必须拦截并自动改用 waypoints(v=0, yaw_rate=0) 重采样停稳。"""
    now = [400.0]
    ctx = [MotionContext(yaw_rate_rps=+1.10, nav_mode="turning", navigation=True)]

    class _SpinIdleClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._seq = 0
            self.idle_tries = 0

        def health(self, *, timeout_s: float = 1.0) -> dict[str, Any]:
            return {"ready": True, "pcvr_supported": True, "text_encoder_mode": "minilm_onnx"}

        def step(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
            self.calls.append(dict(payload))
            self._seq += 1
            pose = _make_fake_pose(frames=40)
            prompt = str(payload.get("prompt") or "")
            if "turns around" in prompt:
                for i in range(40):
                    pose["root_heading"][i] = math.radians(60.0 * (i / 39.0))
            elif "stands calmly" in prompt:
                self.idle_tries += 1
                if self.idle_tries == 1:
                    # 原地几乎无位移（0.02 m），但惯性猛拧 +52°
                    for i in range(40):
                        pose["root_heading"][i] = math.radians(60.0 + 52.0 * (i / 39.0))
                else:
                    # 重试后 waypoints(v=0, yaw=0) 稳住仅微晃 2°
                    for i in range(40):
                        pose["root_heading"][i] = math.radians(60.0 + 2.0 * (i / 39.0))
            return {
                "ok": True,
                "seq": self._seq,
                "fps": 20.0,
                "branch_frame": payload.get("branch_frame"),
                "pose": pose,
            }

    client = _SpinIdleClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    now[0] += 0.30
    ctx[0] = MotionContext(nav_mode="idle", navigation=True)
    assert bridge.step_once_for_test() is True
    assert client.idle_tries == 2
    assert client.calls[-2]["constraint_mode"] == "free"
    assert client.calls[-1]["constraint_mode"] == "waypoints"
    assert client.calls[-1]["yaw_rate_rps"] == 0.0


def test_hard_stop_brake_never_teleports_past_1_2s_and_resumes_immediately_on_walk():
    """回归 verify_97 Clip 2 t=6.34s & Clip 1 t=7.85-8.92s：
    1) 硬急停时间制动超过 1.2 s 后绝不脱落跳回 +1.2 s 未来帧（消灭 1 帧瞬移）；
    2) 瞬态近障解除调用 notify_locomotion_resumed() 后 0 ms 立即解冻并恢复根速度，不干等后台 GPU 推理返回。"""
    now = [200.0]
    ctx = [MotionContext(v_fwd_mps=1.35, nav_mode="walking", navigation=True)]
    client = _FakeArdyClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, stale_after_s=4.0),
        BodyProfile(),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    chunk = bridge._current_chunk
    assert chunk is not None
    for idx, fr in enumerate(chunk.frames):
        fr.devices["left_foot"].position = (0.0, 0.08, idx * 0.025)
    chunk.root_vels = [(1.35, 0.0) for _ in chunk.frames]

    # 推进 0.50 s（frame 10, z=0.25）后触发硬急停
    now[0] += 0.50
    f0 = bridge.latest_frame()
    assert f0 is not None and abs(f0.devices["left_foot"].position[2] - 0.25) < 1e-4
    bridge.notify_hard_stop()

    # 即使 GPU 重试耗时 1.50 s（超过旧 1.2 s 阈值），仍然稳稳锁在制动落点（~0.2825），绝不瞬移到末帧！
    now[0] += 1.50
    f_late = bridge.latest_frame()
    assert f_late is not None
    z_late = f_late.devices["left_foot"].position[2]
    assert 0.275 <= z_late <= 0.290, f"hard-stop teleported at dt_b=1.50s: z={z_late}"
    assert bridge.sample_root_velocity(lead_s=0.06) == (0.0, 0.0, "idle", True)

    # 瞬态近障解除：调用 notify_locomotion_resumed() 0 ms 立即解冻（无需等 step_once_for_test！）
    bridge.notify_locomotion_resumed()
    assert bridge._hard_stop_brake is None
    f_res0 = bridge.latest_frame()
    assert f_res0 is not None and abs(f_res0.devices["left_foot"].position[2] - z_late) < 1e-3
    vf_r, vr_r, reg_r, act_r = bridge.sample_root_velocity(lead_s=0.06)
    assert act_r is True and reg_r == "walking" and vf_r > 1.0
    # 再推进 0.20 s，脚部平滑继续前进 4 帧（+0.10 m）
    now[0] += 0.20
    f_res1 = bridge.latest_frame()
    assert f_res1 is not None
    assert abs((f_res1.devices["left_foot"].position[2] - z_late) - 0.10) < 0.015


def test_project_path_target_for_branch_eliminates_goal_overshoot_and_same_goal_replan():
    """回归 verify_97 Leg 2/4/7：
    1) project_path_target_for_branch 按当前段在 [cur_elapsed, cutover] 间的真实前移与偏航
       把目标折线变换到分支时刻机体系，消除 GPU 0.4 s 前瞻窗造成的 0.4-0.55 m 终点过冲；
    2) 已在 goal_approach 落脚时，同终点（<0.30 m）的常规地图刷新 path_id 递增不得打断正在停步的段，
       而新终点（>=0.30 m）改道仍立即打断。"""
    from neko_anyadance_body.backend.ardy_bridge import (
        _MotionChunk,
        build_chase_waypoints_local,
        project_path_target_for_branch,
    )

    # 1a) 直行 1.25 m/s，分支前瞻 0.40 s -> 扣除 0.50 m 行程（1.30 m -> 0.80 m）
    base_fr = neutral_frame()
    dummy_frames = [base_fr for _ in range(40)]
    straight_chunk = _MotionChunk(
        seq=1,
        prompt="walk",
        stabilize_mode="walking",
        fps=20.0,
        frames=dummy_frames,
        regime="walking",
        root_vels=[(1.25, 0.0) for _ in range(40)],
        path_chase=False,
    )
    pt_in = {
        "path_id": 5,
        "points_local": ((0.0, 0.0), (0.65, 0.0), (1.30, 0.0)),
        "goal_local": (1.30, 0.0),
        "goal_xy_m": (-1.95, -0.75),
        "remaining_m": 1.30,
        "reaches_goal": True,
        "cruise_speed_mps": 1.35,
    }
    pt_proj, v_cut = project_path_target_for_branch(pt_in, straight_chunk, 0.50, 0.90)
    assert v_cut is not None and abs(v_cut - 1.25) < 1e-3
    assert abs(pt_proj["remaining_m"] - 0.80) < 0.03
    assert abs(pt_proj["points_local"][-1][0] - 0.80) < 0.03
    assert abs(pt_proj["goal_local"][0] - 0.80) < 0.03

    # 1a-2) 弯道 path_chase 旋转符号校验：原地左转 +90° 后，原正前方 (1.0, 0.0) 应落在新机体系正右侧 (0.0, +1.0)
    curved_anchors = [(math.radians(90.0 * min(1.0, i / 10.0)), (0.0, 0.0)) for i in range(40)]
    curved_chunk = _MotionChunk(
        seq=2,
        prompt="walk",
        stabilize_mode="walking",
        fps=20.0,
        frames=dummy_frames,
        regime="walking",
        root_vels=[(0.0, 0.0) for _ in range(40)],
        frame_anchors=curved_anchors,
        path_chase=True,
    )
    pt_rot, _ = project_path_target_for_branch(
        {
            "path_id": 6,
            "points_local": ((0.0, 0.0), (1.0, 0.0)),
            "goal_local": (1.0, 0.0),
            "remaining_m": 1.0,
            "reaches_goal": True,
        },
        curved_chunk,
        0.0,
        0.50,
    )
    assert abs(pt_rot["goal_local"][0]) < 0.02
    assert abs(pt_rot["goal_local"][1] - 1.0) < 0.02

    # 1b) 极端贴近终点（分支投影后 <0.25 m）必须输出短刹停 goal_approach，绝不回退全速直走
    pt_near, _ = project_path_target_for_branch(
        {**pt_in, "points_local": ((0.0, 0.0), (0.55, 0.0)), "goal_local": (0.55, 0.0), "remaining_m": 0.55},
        straight_chunk,
        0.50,
        0.90,
    )
    assert pt_near["remaining_m"] < 0.15
    wps_short, ga_short, _, _, _ = build_chase_waypoints_local(
        pt_near, stride_scale=0.83, cur_speed_mps=1.25, is_starting=False, allow_short_stop=True
    )
    assert ga_short is True and len(wps_short) >= 2
    assert wps_short[-1]["forward"] * 0.83 <= 0.26

    # 2) 已在 goal_approach 落脚时：同终点 path_id 刷新不打断；新终点改道立刻打断
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    def _walk_pose(step_m: float = 0.055):
        rots = [[eye for _ in range(27)] for _ in range(40)]
        roots = [[0.0, 0.96, min(20, t) * step_m] for t in range(40)]
        return {
            "local_rot_mats": rots,
            "root_positions": roots,
            "root_heading": [0.0 for _ in range(40)],
            "foot_contacts": [[1.0, 1.0, 1.0, 1.0] for _ in range(40)],
        }

    class _GoalClient:
        def __init__(self):
            self.calls: list[dict] = []
            self.seq = 0

        def health(self, timeout_s=None):
            return {"ready": True, "pcvr_supported": True, "pcvr_path_waypoints": True, "text_encoder_mode": "minilm_onnx"}

        def step(self, payload, timeout_s=None):
            self.calls.append(dict(payload))
            self.seq += 1
            return {
                "ok": True,
                "seq": self.seq,
                "fps": 20.0,
                "frames": 40,
                "generation_ms": 120.0,
                "pose": _walk_pose(),
            }

    now = [400.0]
    ctx = [
        MotionContext(
            v_fwd_mps=1.20,
            nav_mode="walking",
            navigation=True,
            path_target={
                "path_id": 10,
                "points_local": ((0.0, 0.0), (0.60, 0.0), (1.15, 0.0)),
                "goal_local": (1.15, 0.0),
                "goal_xy_m": (-3.10, -0.50),
                "remaining_m": 1.15,
                "reaches_goal": True,
                "cruise_speed_mps": 1.25,
            },
        )
    ]
    gc = _GoalClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, living_idle=False, prefetch_lead_s=0.6),
        BodyProfile(),
        SafetyConfig(),
        client=gc,  # type: ignore[arg-type]
        context_provider=lambda: ctx[0],
        clock=lambda: now[0],
    )
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    assert bridge.is_goal_approach_active() is True
    assert len(gc.calls) == 1

    # 0.45 s 后常规 SLAM 刷新递增 path_id=11 但 goal_xy_m 仅漂 5 cm -> 不得打断当前 goal_approach！
    now[0] += 0.45
    ctx[0] = MotionContext(
        v_fwd_mps=1.20,
        nav_mode="walking",
        navigation=True,
        path_target={
            "path_id": 11,
            "points_local": ((0.0, 0.0), (0.40, 0.0), (0.75, 0.0)),
            "goal_local": (0.75, 0.0),
            "goal_xy_m": (-3.07, -0.52),
            "remaining_m": 0.75,
            "reaches_goal": True,
            "cruise_speed_mps": 1.25,
        },
    )
    assert bridge.step_once_for_test() is False
    assert len(gc.calls) == 1

    # 换成全新终点（>1.0 m 外）且 path_id=12 -> 必须立刻打断改道！
    ctx[0] = MotionContext(
        v_fwd_mps=1.20,
        nav_mode="walking",
        navigation=True,
        path_target={
            "path_id": 12,
            "points_local": ((0.0, 0.0), (0.90, -0.30), (1.80, -0.60)),
            "goal_local": (1.80, -0.60),
            "goal_xy_m": (-1.50, -2.00),
            "remaining_m": 1.80,
            "reaches_goal": True,
            "cruise_speed_mps": 1.25,
        },
    )
    assert bridge.step_once_for_test() is True
    assert len(gc.calls) == 2


def test_posture_collapse_retries_and_decel_tail_never_rebounds_on_late_idle(tmp_path):
    """回归实机 verify_98：
    1) goal_approach 行走段若抽到骨盆塌陷/前扑趴地坏种子（root Y 掉 <72%），必须在入队前同分支重采样 1 次，
       替换为直立段，绝不让角色在 VRChat 中趴地；
    2) _DecelTail 在非 goal_approach 超过 0.35 s 开始衰减后，若迟到的刹车段于 0.50 s 才切入 idle，
       输出速度严禁反向回弹加速，必须在 0.65 s 前平稳收零。"""
    import time
    from neko_anyadance_body.backend.service import BackendService

    # 1) posture_collapse 1-retry guard
    now = [900.0]
    ctx = [
        MotionContext(
            v_fwd_mps=1.20,
            nav_mode="walking",
            navigation=True,
            path_target={
                "path_id": 20,
                "points_local": ((0.0, 0.0), (0.60, 0.0), (1.20, 0.0)),
                "goal_local": (1.20, 0.0),
                "goal_xy_m": (1.20, 0.0),
                "remaining_m": 1.20,
                "reaches_goal": True,
                "cruise_speed_mps": 1.25,
            },
        )
    ]

    class _CollapseOnceClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self._seq = 0
            self.walk_tries = 0

        def health(self, timeout_s: float = 1.0) -> dict[str, Any]:
            return {"ready": True, "pcvr_path_waypoints": True}

        def step(self, payload: dict[str, Any], timeout_s: float = 3.0) -> dict[str, Any]:
            self.calls.append(dict(payload))
            self._seq += 1
            eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            rots = [[eye for _ in range(27)] for _ in range(40)]
            if payload.get("waypoints_local"):
                self.walk_tries += 1
                if self.walk_tries == 1:
                    # 模拟 verify_98 clip2 leg6 前扑趴地坏种子：root Y 从 0.96 暴跌到 0.05
                    roots = [[0.0, max(0.05, 0.96 - 0.91 * (t / 39.0)), min(1.44, 1.44 * (t / 28.0))] for t in range(40)]
                else:
                    # 重采样后的正常直立抵近停稳段
                    roots = [[0.0, 0.96, min(1.44, 1.44 * (t / 30.0))] for t in range(40)]
            else:
                roots = [[0.0, 0.96, 0.0] for _ in range(40)]
            return {
                "ok": True,
                "seq": self._seq,
                "fps": 20.0,
                "generation_ms": 220.0,
                "branch_frame": payload.get("branch_frame"),
                "pose": {
                    "local_rot_mats": rots,
                    "root_positions": roots,
                    "root_heading": [0.0] * 40,
                },
            }

        def reset(self, session_id: str, timeout_s: float = 1.5) -> dict[str, Any]:
            return {"ok": True}

    client = _CollapseOnceClient()
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, hmd_stabilize=True),
        BodyProfile(height_m=1.50),
        SafetyConfig(),
        context_provider=lambda: ctx[0],
        client=client,
        clock=lambda: now[0],
    )
    # 先起一段 calm idle 建立历史，再切 goal_approach 触发非 reset 路径
    idle_ctx = MotionContext(nav_mode="idle", navigation=False)
    orig_ctx = ctx[0]
    ctx[0] = idle_ctx
    assert bridge.step_once_for_test() is True
    assert bridge.latest_frame() is not None
    ctx[0] = orig_ctx
    now[0] += 0.30
    assert bridge.step_once_for_test() is True
    assert client.walk_tries == 2
    assert bridge.snapshot()["rejected_chunks"] == 0
    # 选中直立重采样段：末帧 hip Y 必须保持直立（> 0.85 m）
    nxt = bridge._next_chunk or bridge._current_chunk
    assert nxt is not None
    assert min(f.devices["hip"].position[1] for f in nxt.frames) > 0.85

    # 2) _DecelTail late-idle transition must not rebound speed
    svc = BackendService({}, config_dir=tmp_path, state_dir=tmp_path)

    class _OscStub:
        def snapshot(self, include_parameters=False):
            return {"active_axes": {}}

        def motion_feedback(self, max_age_ms=350):
            return {"available": False}

        def set_axes(self, axes, ttl):
            return True, None

        def stop_axes(self, axes=None):
            return True, None

        def stop_all_axes(self):
            return True, None

    class _LateIdleStub:
        def __init__(self):
            self.vf = 1.23
            self.regime = "walking"

        def is_active(self):
            return True

        def is_standing_idle(self):
            return False

        def is_braking_or_walking(self):
            return True

        def is_path_chase_active(self):
            return False

        def is_goal_approach_active(self):
            return False

        def snapshot(self):
            return {"stabilize_mode": self.regime}

        def notify_context_changed(self):
            pass

        def notify_locomotion_stopped(self):
            pass

        def sample_root_velocity(self, *, lead_s=0.06):
            return (self.vf, 0.0, self.regime, True)

    ardy_stub = _LateIdleStub()
    svc.osc = _OscStub()  # type: ignore[assignment]
    svc.ardy = ardy_stub  # type: ignore[assignment]
    svc._navmesh_near_obstacle_stop = lambda: False  # type: ignore[method-assign]
    svc._start_ardy_vel_drive_thread = lambda: None  # type: ignore[method-assign]

    svc.set_locomotion(0.38, 0.0, 400, navigation=True)
    t0 = time.monotonic()
    assert svc._step_ardy_vel_drive(t0 + 0.02) is True
    svc.soft_stop_locomotion()
    t_s = svc._locomotion_decel_tail.started_at
    # 0.50 s 时仍在 walking，已衰减到 ~0.57 m/s
    assert svc._step_ardy_vel_drive(t_s + 0.50) is True
    v_at_50 = svc._vel_drive_last_ardy_vel[0]
    assert 0.35 < v_at_50 < 0.70
    # 0.55 s 迟到刹车段切入 idle 且新段初速 0.82 m/s -> 严禁从 v_at_50 反弹到 0.82！
    ardy_stub.regime = "idle"
    ardy_stub.vf = 0.82
    svc._step_ardy_vel_drive(t_s + 0.55)
    assert svc._vel_drive_last_ardy_vel[0] <= v_at_50
    # 0.65 s 必须彻底收零
    assert svc._step_ardy_vel_drive(t_s + 0.65) is False
    assert svc._locomotion_decel_tail is None




















