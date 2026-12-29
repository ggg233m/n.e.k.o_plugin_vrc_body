# -*- coding: utf-8 -*-
"""Offline real-ARDY closed-loop evaluator (no VRChat / no backend restart / no OBS).

Talks directly to the local ARDY motion-service (default http://127.0.0.1:2346)
using fresh isolated session_ids and runs the REAL production ArdyMotionBridge,
ArdyRetargeter, and LocomotionController through the 5 high-risk online scenarios:

  1. behind_back_turn_walk : Behind-back -> ordinary_turn unclasp -> ordinary_walk arm swing + trim buffer floor
  2. recovery_turn_race    : Mid-walk turning_in_place interrupted mid-GPU-step by recovery_turn notify_hard_stop(keep_turning=True)
  3. curve_right_overshoot : Curved path_target (~38 deg right bend) yaw-rate & overshoot retry guard
  4. post_turn_halt_turn   : Turning -> walking handoff with real LocomotionController halt_turn verification
  5. soft_cancel_foot_slide: Mid-stride soft cancel -> 60 Hz support-foot horizontal drift & landing audit

Usage:
    .\\.venv\\Scripts\\python.exe tools\\ardy_offline_eval.py [--url http://127.0.0.1:2346] [--trials 3]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import threading
import time
import types
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
if "neko_anyadance_body" not in sys.modules:
    _pkg = types.ModuleType("neko_anyadance_body")
    _pkg.__path__ = [str(_REPO_ROOT)]  # type: ignore[attr-defined]
    sys.modules["neko_anyadance_body"] = _pkg

from neko_anyadance_body.backend.ardy_bridge import (
    ArdyHttpClient,
    ArdyMotionBridge,
    ArdyRuntimeSettings,
    MotionContext,
    _pose_chase_yaw_metrics,
    _pose_drift_metrics,
    _yaw_span_rad,
)
from neko_anyadance_body.backend.ardy_footwork import InPlaceStop, _point, sole_height
from neko_anyadance_body.backend.locomotion import (
    ArdyMotionSample,
    LocomotionController,
    MotionFeedbackSample,
    NavLocomotionSnapshot,
    SchedulerHeadingSample,
)
from neko_anyadance_body.config import BodyProfile, SafetyConfig


class _TracingClient:
    """Thin proxy around real ArdyHttpClient that records every /pcvr/step call and optional mid-flight hook."""

    def __init__(self, inner: ArdyHttpClient) -> None:
        self.inner = inner
        self.calls: list[dict[str, Any]] = []
        self.mid_step_hook: Any = None
        self._hook_fired = False

    def health(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        return self.inner.health(timeout_s=timeout_s)

    def reset(self, session_id: str, *, timeout_s: float = 1.5) -> dict[str, Any]:
        return self.inner.reset(session_id, timeout_s=timeout_s)

    def step(self, payload: Mapping[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self.mid_step_hook is not None and not self._hook_fired:
            self._hook_fired = True
            threading.Timer(0.12, self.mid_step_hook).start()
        resp = self.inner.step(payload, timeout_s=timeout_s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        pose = resp.get("pose") if isinstance(resp, Mapping) else None
        span_m, tail_spd, _, hdg_deg = (0.0, 0.0, None, 0.0)
        peak_dps = 0.0
        if isinstance(pose, Mapping):
            try:
                span_m, tail_spd, _, hdg_deg = _pose_drift_metrics(
                    pose,
                    stride_scale=0.8314,
                    fps=float(resp.get("fps") or 20.0),
                    inherited_origin=None,
                )
                wps = payload.get("waypoints_local")
                if isinstance(wps, list) and wps:
                    _, _, _, peak_dps, _ = _pose_chase_yaw_metrics(pose, wps, fps=float(resp.get("fps") or 20.0))
            except Exception as exc:
                print(f"  [trace warn] metric error: {exc}")
        self.calls.append(
            {
                "seq": resp.get("seq") if isinstance(resp, Mapping) else None,
                "prompt": payload.get("prompt"),
                "constraint_mode": payload.get("constraint_mode"),
                "wp_hdg": payload.get("waypoint_heading"),
                "joint_target_count": len(payload.get("joint_targets") or ()),
                "cfg_text": payload.get("cfg_text"),
                "bf_req": payload.get("branch_frame"),
                "bf_used": resp.get("branch_frame") if isinstance(resp, Mapping) else None,
                "rt_ms": round(dt_ms, 1),
                "gen_ms": round(float(resp.get("generation_ms") or 0.0), 1) if isinstance(resp, Mapping) else None,
                "hdg_deg": round(hdg_deg, 1),
                "span_m": round(span_m, 3),
                "tail_spd": round(tail_spd, 2),
                "peak_dps": round(peak_dps, 1),
            }
        )
        return resp


def _frame_hand_metrics(frame: Any) -> tuple[float, float, float]:
    """Return (dLR_xz_m, left_z_rel_hip, right_z_rel_hip) in AnyaDance frame (+Z back, -Z front)."""
    lh = frame.devices["left_controller"].position
    rh = frame.devices["right_controller"].position
    hip = frame.devices["hip"].position
    dlr = math.hypot(lh[0] - rh[0], lh[2] - rh[2])
    return dlr, lh[2] - hip[2], rh[2] - hip[2]


def _make_bridge(url: str, ctx_box: list[MotionContext], now_box: list[float]) -> tuple[ArdyMotionBridge, _TracingClient]:
    cli = _TracingClient(ArdyHttpClient(url, timeout_s=8.0))
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, service_url=url, living_idle=False, timeout_s=8.0),
        BodyProfile(),
        SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: ctx_box[0],
        clock=lambda: now_box[0],
    )
    return bridge, cli


def _cleanup_session(bridge: ArdyMotionBridge, cli: _TracingClient) -> None:
    try:
        cli.reset(bridge._session_id, timeout_s=2.0)
    except Exception:
        pass


def _step_ok(bridge: ArdyMotionBridge, label: str) -> None:
    if not bridge.step_once_for_test():
        snap = bridge.snapshot()
        raise RuntimeError(f"step_once_for_test failed at {label}: state={snap.get('state')} err={snap.get('last_error')}")


def _advance_and_sample(
    bridge: ArdyMotionBridge, now_box: list[float], dur_s: float, hz: float = 20.0
) -> list[tuple[float, Any]]:
    out: list[tuple[float, Any]] = []
    n = max(1, int(round(dur_s * hz)))
    dt = dur_s / n
    for _ in range(n):
        now_box[0] += dt
        fr = bridge.latest_frame()
        if fr is not None:
            out.append((now_box[0], fr))
    return out


def scenario_behind_back_turn_walk(url: str, trials: int) -> dict[str, Any]:
    print(f"\n[1/5] behind_back_turn_walk ({trials} trials, real ARDY @ {url})")
    rows = []
    for k in range(trials):
        now = [100.0]
        ctx = [MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=True)]
        bridge, cli = _make_bridge(url, ctx, now)
        try:
            # 1) Deliberately put hands behind back
            bridge.set_prompt(
                "A person puts hands lightly behind their back and stands still.",
                duration_s=2.0,
                immediate=True,
            )
            _step_ok(bridge, "bb_prompt")
            frames_bb = _advance_and_sample(bridge, now, 1.50)
            dlr_bb_end = _frame_hand_metrics(frames_bb[-1][1])[0]

            # Expire explicit prompt cleanly and immediately enter right in-place turn
            now[0] += 0.60
            bridge.latest_frame()
            ctx[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=-1.13, nav_mode="turning", navigation=True)
            calls_before_t1 = len(cli.calls)
            _step_ok(bridge, "turn_1")
            t1_calls = cli.calls[calls_before_t1:]
            t1_chunk = bridge._current_chunk
            assert t1_chunk is not None
            t1_rem_after_trim = round(t1_chunk.duration_s - t1_chunk.start_offset_s, 3)
            t1_prompt = t1_calls[0]["prompt"] if t1_calls else ""
            t1_retries = max(0, len(t1_calls) - 1)
            frames_t1 = _advance_and_sample(bridge, now, max(0.4, t1_rem_after_trim - 0.15))
            dlr_after_t1 = _frame_hand_metrics(frames_t1[-1][1])[0]
            t1_yaw_deg = round(math.degrees(_yaw_span_rad(t1_chunk.frame_anchors, t1_chunk.start_offset_s, t1_chunk.duration_s, t1_chunk.fps)), 1)

            # 2) Transition straight into 2 chunks of walking
            straight_pt = {
                "goal_id": 100 + k,
                "path_id": 1,
                "points_local": ((0.0, 0.0), (1.8, 0.0), (3.6, 0.0), (5.0, 0.0)),
                "remaining_m": 5.0,
                "reaches_goal": False,
                "cruise_speed_mps": 1.25,
            }
            ctx[0] = MotionContext(v_fwd_mps=1.25, nav_mode="walking", navigation=True, mood="curious", path_target=straight_pt)
            calls_before_w1 = len(cli.calls)
            assert bridge.step_once_for_test()
            w1_prompt = cli.calls[calls_before_w1]["prompt"]
            # Activate w1 if queued for exact branch
            if bridge._next_chunk is not None:
                _advance_and_sample(bridge, now, 0.25)
            frames_w = _advance_and_sample(bridge, now, 1.35)
            # Prefetch & play w2
            assert bridge.step_once_for_test()
            frames_w.extend(_advance_and_sample(bridge, now, 2.20))

            w_dlrs = [_frame_hand_metrics(f)[0] for _, f in frames_w]
            w_lz = [_frame_hand_metrics(f)[1] for _, f in frames_w]
            w_rz = [_frame_hand_metrics(f)[2] for _, f in frames_w]
            w_lr_diff = [a - b for a, b in zip(w_lz, w_rz)]
            row = {
                "trial": k + 1,
                "dlr_bb_end_m": round(dlr_bb_end, 3),
                "t1_unclasp_prompt": ("arms at their sides" in str(t1_prompt) or "lowers their hands" in str(t1_prompt)),
                "t1_rem_buf_s": t1_rem_after_trim,
                "t1_retries": t1_retries,
                "t1_yaw_deg": t1_yaw_deg,
                "dlr_after_t1_m": round(dlr_after_t1, 3),
                "w1_prompt": w1_prompt,
                "walk_dlr_p50_m": round(statistics.median(w_dlrs), 3),
                "walk_dlr_max_m": round(max(w_dlrs), 3),
                "walk_arm_swing_span_m": round(max(w_lr_diff) - min(w_lr_diff), 3),
            }
            rows.append(row)
            print(
                f"  trial {k+1}: bb_dLR={row['dlr_bb_end_m']:.2f}m -> T1(unclasp={row['t1_unclasp_prompt']}, "
                f"buf={row['t1_rem_buf_s']:.2f}s, retries={row['t1_retries']}, yaw={row['t1_yaw_deg']:+.1f}deg, "
                f"dLR={row['dlr_after_t1_m']:.2f}m) -> Walk(dLR_p50={row['walk_dlr_p50_m']:.2f}m, "
                f"max={row['walk_dlr_max_m']:.2f}m, arm_swing={row['walk_arm_swing_span_m']:.2f}m)"
            )
        finally:
            _cleanup_session(bridge, cli)

    ok = all(
        r["t1_rem_buf_s"] >= 0.84
        and abs(r["t1_yaw_deg"]) >= 12.0
        and r["walk_dlr_max_m"] >= 0.35
        and r["walk_arm_swing_span_m"] >= 0.15
        for r in rows
    )
    return {"pass": ok, "trials": rows}


def scenario_recovery_turn_race(url: str) -> dict[str, Any]:
    print(f"\n[2/5] recovery_turn_race (mid-flight notify_hard_stop(keep_turning=True) concurrency test)")
    now = [200.0]
    pt = {
        "goal_id": 201,
        "path_id": 1,
        "points_local": ((0.0, 0.0), (1.8, 0.0), (3.6, 0.0)),
        "remaining_m": 4.0,
        "reaches_goal": False,
        "cruise_speed_mps": 1.25,
    }
    ctx = [MotionContext(v_fwd_mps=1.25, nav_mode="walking", navigation=True, mood="curious", path_target=pt)]
    bridge, cli = _make_bridge(url, ctx, now)
    try:
        assert bridge.step_once_for_test()
        _advance_and_sample(bridge, now, 0.45)

        # Enter turning_in_place + notify_turn_takeover(), then 120 ms into the live GPU /pcvr/step
        # fire recovery_turn's notify_hard_stop(clear_style=False, keep_turning=True)
        bridge.notify_turn_takeover()
        ctx[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=1.13, nav_mode="turning", navigation=True)
        hook_state = {"fired": False, "tgen_before": bridge._turn_generation, "tgen_after": None}

        def _inject_recovery_hard_stop() -> None:
            bridge.notify_hard_stop(clear_style=False, keep_turning=True)
            hook_state["fired"] = True
            hook_state["tgen_after"] = bridge._turn_generation

        cli.mid_step_hook = _inject_recovery_hard_stop
        calls_before = len(cli.calls)
        t0 = time.perf_counter()
        assert bridge.step_once_for_test()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        turn_calls = cli.calls[calls_before:]
        cur = bridge._current_chunk
        # Check revoked-chunk activation emitted 0 handoff
        fr_now = bridge.latest_frame()
        handoff_deg = math.degrees(float(getattr(fr_now, "yaw_handoff_rad", 0.0))) if fr_now is not None else 0.0

        ok = bool(
            hook_state["fired"]
            and hook_state["tgen_after"] == hook_state["tgen_before"]
            and cur is not None
            and cur.regime == "turning"
            and bridge._hard_stop_brake is None
            and abs(handoff_deg) < 1e-6
        )
        print(
            f"  hook_fired={hook_state['fired']}, turn_gen_preserved={hook_state['tgen_after']==hook_state['tgen_before']}, "
            f"active_regime={cur.regime if cur else None}, wall={wall_ms:.0f}ms, calls={len(turn_calls)}, "
            f"hard_stop_brake_cleared={bridge._hard_stop_brake is None}, revoked_handoff={handoff_deg:.2f}deg -> {'PASS' if ok else 'FAIL'}"
        )
        return {
            "pass": ok,
            "wall_ms": round(wall_ms, 1),
            "calls": len(turn_calls),
            "turn_gen_preserved": hook_state["tgen_after"] == hook_state["tgen_before"],
            "active_regime": cur.regime if cur else None,
            "revoked_handoff_deg": round(handoff_deg, 3),
        }
    finally:
        _cleanup_session(bridge, cli)


def scenario_curve_right_overshoot(url: str, trials: int) -> dict[str, Any]:
    print(f"\n[3/5] curve_right_overshoot ({trials} trials, ~38 deg right bend)")
    rows = []
    for k in range(trials):
        now = [300.0]
        straight_pt = {
            "goal_id": 300 + k,
            "path_id": 1,
            "points_local": ((0.0, 0.0), (1.8, 0.0), (3.6, 0.0)),
            "remaining_m": 5.0,
            "reaches_goal": False,
            "cruise_speed_mps": 1.25,
        }
        ctx = [MotionContext(v_fwd_mps=1.25, nav_mode="walking", navigation=True, mood="curious", path_target=straight_pt)]
        bridge, cli = _make_bridge(url, ctx, now)
        try:
            assert bridge.step_once_for_test()
            _advance_and_sample(bridge, now, 1.15)
            # Now present a ~38 deg right curve
            curve_pt = {
                "goal_id": 300 + k,
                "path_id": 2,
                "points_local": ((0.0, 0.0), (0.85, 0.12), (1.65, 0.62), (2.25, 1.45)),
                "remaining_m": 4.2,
                "reaches_goal": False,
                "cruise_speed_mps": 1.25,
            }
            ctx[0] = MotionContext(v_fwd_mps=1.25, nav_mode="walking", navigation=True, mood="curious", path_target=curve_pt)
            calls_before = len(cli.calls)
            assert bridge.step_once_for_test()
            c_calls = cli.calls[calls_before:]
            # Advance to activate the new curved chunk if it waited for exact branch
            if bridge._next_chunk is not None:
                _advance_and_sample(bridge, now, 0.45)
            cur = bridge._current_chunk
            assert cur is not None
            net_deg = round(math.degrees(_yaw_span_rad(cur.frame_anchors, 0.0, cur.duration_s, cur.fps)), 1)
            # Compute peak 0.25s yaw rate on accepted chunk
            win = max(1, int(round(0.25 * cur.fps)))
            peak_dps = 0.0
            for i in range(0, max(1, len(cur.frame_anchors) - win)):
                d = abs(math.degrees(_yaw_span_rad(cur.frame_anchors, i / cur.fps, (i + win) / cur.fps, cur.fps))) / (win / cur.fps)
                peak_dps = max(peak_dps, d)
            retried = len(c_calls) > 1
            row = {
                "trial": k + 1,
                "calls": len(c_calls),
                "retried": retried,
                "initial_peak_dps": c_calls[0]["peak_dps"],
                "final_peak_dps": round(peak_dps, 1),
                "final_net_deg": net_deg,
                "final_prompt": cur.prompt,
                "final_wp_hdg": cur.waypoint_heading,
            }
            rows.append(row)
            print(
                f"  trial {k+1}: calls={row['calls']} (retried={retried}), init_peak={row['initial_peak_dps']}d/s -> "
                f"final_peak={row['final_peak_dps']}d/s, net={row['final_net_deg']:+.1f}deg, wp_hdg={row['final_wp_hdg']}"
            )
        finally:
            _cleanup_session(bridge, cli)

    ok = all(r["final_peak_dps"] <= 185.0 and -75.0 <= r["final_net_deg"] <= 15.0 for r in rows)
    return {"pass": ok, "trials": rows}


def scenario_post_turn_halt_turn(url: str) -> dict[str, Any]:
    print(f"\n[4/5] post_turn_halt_turn (real LocomotionController + real ARDY turn->walk handoff)")
    now = [400.0]
    ctx = [MotionContext(v_fwd_mps=0.0, yaw_rate_rps=1.13, nav_mode="turning", navigation=True)]
    bridge, cli = _make_bridge(url, ctx, now)
    ctrl = LocomotionController(mode="unified")
    try:
        assert bridge.step_once_for_test()
        _advance_and_sample(bridge, now, 0.50)

        # Simulate scheduler actively turning toward goal, then heading enters following cone (8 deg err)
        # while ARDY is still in regime='turning' waiting for the walking chunk.
        nav_follow = NavLocomotionSnapshot(
            snapshot_at_s=10.0, valid_until_s=10.5, running=True,
            goal_id=401, goal_kind="goto", path_id=1, mode="goto", state="following",
            remaining_path_m=3.5, direct_goal_dist_m=3.5, in_goal_tol=False,
            desired_forward_axis=0.5, desired_speed_mps=1.2, lookahead_err_rad=math.radians(8.0),
            clearance_m=(2.5, 2.5, 2.5), translation_allowed=True,
            pose_xy_m=(0.0, 0.0), pose_theta_rad=0.0, pose_at_s=10.0,
            pose_stale=False, stereo_stale=False, grounded=True,
        )
        vf, vr, reg, valid = bridge.sample_root_velocity(lead_s=0.06)
        dec_wait = ctrl.step(
            nav_follow,
            ArdyMotionSample(active=True, regime=reg, v_fwd_mps=vf, v_right_mps=vr, chunk_valid=valid),
            MotionFeedbackSample(available=True, horizontal_speed_mps=0.0, grounded=True),
            SchedulerHeadingSample(turning=True, yaw_deg=0.0, target_yaw_deg=35.0),
            now_s=10.0,
        )
        # Now switch ARDY to walking and confirm clean adoption
        ctx[0] = MotionContext(
            v_fwd_mps=1.2, nav_mode="walking", navigation=True, mood="curious",
            path_target={
                "goal_id": 401, "path_id": 1,
                "points_local": ((0.0, 0.0), (1.8, 0.0), (3.5, 0.0)),
                "remaining_m": 3.5, "reaches_goal": False, "cruise_speed_mps": 1.2,
            },
        )
        t0 = time.perf_counter()
        assert bridge.step_once_for_test()
        walk_gen_ms = (time.perf_counter() - t0) * 1000.0
        if bridge._next_chunk is not None:
            _advance_and_sample(bridge, now, 0.20)
        _advance_and_sample(bridge, now, 0.15)
        vf2, vr2, reg2, valid2 = bridge.sample_root_velocity(lead_s=0.06)
        dec_walk = ctrl.step(
            nav_follow,
            ArdyMotionSample(active=True, regime=reg2, v_fwd_mps=vf2, v_right_mps=vr2, chunk_valid=valid2),
            MotionFeedbackSample(available=True, horizontal_speed_mps=0.1, grounded=True),
            SchedulerHeadingSample(turning=False, yaw_deg=0.0, target_yaw_deg=0.0),
            now_s=10.4,
        )
        ok = bool(dec_wait.halt_turn and dec_wait.axis_vertical == 0.0 and reg2 == "walking" and dec_walk.phase == "cruise")
        print(
            f"  during_wait: phase={dec_wait.phase}, halt_turn={dec_wait.halt_turn}, ax_v={dec_wait.axis_vertical:.2f} | "
            f"after_walk({walk_gen_ms:.0f}ms): reg={reg2}, phase={dec_walk.phase}, ax_v={dec_walk.axis_vertical:.2f} -> {'PASS' if ok else 'FAIL'}"
        )
        return {
            "pass": ok,
            "halt_turn_on_wait": dec_wait.halt_turn,
            "walk_gen_ms": round(walk_gen_ms, 1),
            "walk_phase": dec_walk.phase,
            "walk_axis_v": round(dec_walk.axis_vertical, 3),
        }
    finally:
        _cleanup_session(bridge, cli)


def scenario_soft_cancel_foot_slide(url: str, trials: int) -> dict[str, Any]:
    print(f"\n[5/5] soft_cancel_foot_slide ({trials} trials, 60 Hz sole-contact & settle handoff audit)")
    rows = []
    for k in range(trials):
        now = [500.0]
        pt = {
            "goal_id": 500 + k,
            "path_id": 1,
            "points_local": ((0.0, 0.0), (1.8, 0.0), (3.6, 0.0)),
            "remaining_m": 4.5,
            "reaches_goal": False,
            "cruise_speed_mps": 1.25,
        }
        ctx = [MotionContext(v_fwd_mps=1.25, nav_mode="walking", navigation=True, mood="curious", path_target=pt)]
        bridge, cli = _make_bridge(url, ctx, now)
        try:
            assert bridge.step_once_for_test()
            _advance_and_sample(bridge, now, 0.70, hz=60.0)
            # Soft cancel mid-stride (exact unified locomotion soft cancel path)
            ctx[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=False)
            bridge.notify_locomotion_stopped(clear_style=True, axes_zeroed=True)
            plan = bridge._hard_stop_footdown
            stop_spec = plan[7] if plan and len(plan) >= 8 and isinstance(plan[7], InPlaceStop) else None
            f0 = bridge.latest_frame()
            assert f0 is not None
            support_dev = (
                stop_spec.support.name
                if stop_spec is not None
                else (
                    "left_foot"
                    if sole_height(f0, "left_foot", bridge.retargeter)
                    <= sole_height(f0, "right_foot", bridge.retargeter)
                    else "right_foot"
                )
            )
            sup_pivot = (
                stop_spec.support.pivot
                if stop_spec is not None
                else bridge.retargeter.sole_offsets[support_dev][1]
            )
            sup_p0 = _point(f0.devices[support_dev], sup_pivot)
            t_cancel = now[0]

            # Sample 0.35 s while GPU generates settle chunk, then install settle chunk and sample 1.2 s
            samples_brake = _advance_and_sample(bridge, now, 0.35, hz=60.0)
            calls_before_settle = len(cli.calls)
            assert bridge.step_once_for_test()
            settle_call = cli.calls[calls_before_settle] if len(cli.calls) > calls_before_settle else {}
            samples_settle = _advance_and_sample(bridge, now, 1.20, hz=60.0)

            # 1) Beat-1 (0..0.24 s) support-foot ground contact pivot drift (should be ~0 cm)
            # 2) Brake window (0..0.35 s) grounded toe slide while sole_height < 1.5 cm
            beat1_pivot_cm = 0.0
            prev_toe = {
                nm: _point(f0.devices[nm], bridge.retargeter.sole_offsets[nm][1])
                for nm in ("left_foot", "right_foot")
            }
            prev_sole = {nm: sole_height(f0, nm, bridge.retargeter) for nm in ("left_foot", "right_foot")}
            brake_slide = {"left_foot": 0.0, "right_foot": 0.0}
            for t_s, fr in samples_brake:
                dt = t_s - t_cancel
                if dt <= 0.24:
                    pp = _point(fr.devices[support_dev], sup_pivot)
                    beat1_pivot_cm = max(beat1_pivot_cm, math.hypot(pp[0] - sup_p0[0], pp[2] - sup_p0[2]) * 100.0)
                for nm in ("left_foot", "right_foot"):
                    tp = _point(fr.devices[nm], bridge.retargeter.sole_offsets[nm][1])
                    sh = sole_height(fr, nm, bridge.retargeter)
                    if sh < 0.015 and prev_sole[nm] < 0.015:
                        brake_slide[nm] += math.hypot(tp[0] - prev_toe[nm][0], tp[2] - prev_toe[nm][2]) * 100.0
                    prev_toe[nm] = tp
                    prev_sole[nm] = sh

            # 3) Post-landing settle handoff (0.50..1.55 s) net toe displacement & >=0.8 s sole lift
            post_ref: dict[str, tuple[float, float, float]] | None = None
            max_settle_toe_cm = 0.0
            max_sole_after_08 = 0.0
            for t_s, fr in samples_settle:
                dt = t_s - t_cancel
                if dt >= 0.50:
                    cur_toes = {
                        nm: _point(fr.devices[nm], bridge.retargeter.sole_offsets[nm][1])
                        for nm in ("left_foot", "right_foot")
                    }
                    if post_ref is None:
                        post_ref = cur_toes
                    else:
                        for nm in ("left_foot", "right_foot"):
                            d_cm = math.hypot(cur_toes[nm][0] - post_ref[nm][0], cur_toes[nm][2] - post_ref[nm][2]) * 100.0
                            max_settle_toe_cm = max(max_settle_toe_cm, d_cm)
                if dt >= 0.80:
                    max_sole_after_08 = max(
                        max_sole_after_08,
                        sole_height(fr, "left_foot", bridge.retargeter),
                        sole_height(fr, "right_foot", bridge.retargeter),
                    )
            st = bridge.snapshot()
            row = {
                "trial": k + 1,
                "support_foot": support_dev,
                "joint_targets_sent": bool(settle_call.get("joint_target_count")),
                "rejected": int(st.get("rejected_chunks") or 0),
                "beat1_pivot_drift_cm": round(beat1_pivot_cm, 2),
                "brake_grounded_slide_cm": round(max(brake_slide.values()), 2),
                "settle_toe_slide_cm": round(max_settle_toe_cm, 2),
                "max_sole_after_08s_m": round(max_sole_after_08, 3),
            }
            rows.append(row)
            print(
                f"  trial {k+1}: support={support_dev}, jt={row['joint_targets_sent']}, rej={row['rejected']}, "
                f"beat1_pivot={row['beat1_pivot_drift_cm']:.2f}cm, brake_slide={row['brake_grounded_slide_cm']:.2f}cm, "
                f"settle_0.50..1.55s={row['settle_toe_slide_cm']:.2f}cm, sole@>=0.8s={row['max_sole_after_08s_m']:+.3f}m"
            )
        finally:
            _cleanup_session(bridge, cli)

    ok = all(
        r["rejected"] == 0
        and r["beat1_pivot_drift_cm"] <= 1.0
        and r["brake_grounded_slide_cm"] <= 4.0
        and r["settle_toe_slide_cm"] <= 5.0
        and r["max_sole_after_08s_m"] <= 0.04
        for r in rows
    )
    return {"pass": ok, "trials": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:2346")
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    t_start = time.perf_counter()
    health = ArdyHttpClient(args.url, timeout_s=3.0).health()
    print(
        f"ARDY health: ready={health.get('ready')}, encoder={health.get('text_encoder_mode')}, "
        f"waypoints={health.get('pcvr_path_waypoints')}, joint_targets={health.get('pcvr_joint_targets')}, "
        f"root_y={health.get('pcvr_root_y')}"
    )
    if not health.get("ready"):
        raise SystemExit("ARDY motion-service is not ready!")

    summary = {
        "behind_back_turn_walk": scenario_behind_back_turn_walk(args.url, args.trials),
        "recovery_turn_race": scenario_recovery_turn_race(args.url),
        "curve_right_overshoot": scenario_curve_right_overshoot(args.url, args.trials),
        "post_turn_halt_turn": scenario_post_turn_halt_turn(args.url),
        "soft_cancel_foot_slide": scenario_soft_cancel_foot_slide(args.url, args.trials),
    }
    elapsed = time.perf_counter() - t_start
    passed = sum(1 for v in summary.values() if v["pass"])
    print(f"\n================ SUMMARY ({passed}/{len(summary)} PASS in {elapsed:.1f}s) ================")
    for name, res in summary.items():
        print(f"  [{'PASS' if res['pass'] else 'FAIL'}] {name}")
    if passed != len(summary):
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
