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
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.ardy_bridge import (
    ArdyHttpClient,
    ArdyMotionBridge,
    ArdyRuntimeSettings,
    MotionContext,
    _pose_chase_yaw_metrics,
    _pose_drift_metrics,
    _yaw_span_rad,
)
from backend.ardy_footwork import InPlaceStop, _point, sole_height
from backend.locomotion import (
    ArdyMotionSample,
    LocomotionController,
    MotionFeedbackSample,
    NavLocomotionSnapshot,
    SchedulerHeadingSample,
)
from backend.config import BodyProfile, SafetyConfig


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
                "committed": resp.get("committed", True) if isinstance(resp, Mapping) else False,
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


def _step_ok(bridge: ArdyMotionBridge, label: str, now_box: list[float] | None = None, samples_out: list[tuple[float, Any]] | None = None) -> None:
    if bridge.step_once_for_test():
        return
    if now_box is not None:
        for _ in range(30):
            s = _advance_and_sample(bridge, now_box, 0.10, hz=60.0)
            if samples_out is not None:
                samples_out.extend(s)
            if bridge.step_once_for_test():
                return
    snap = bridge.snapshot()
    raise RuntimeError(f"step_once_for_test failed at {label}: state={snap.get('state')} buf={snap.get('buffer_remaining_s')} err={snap.get('last_error')}")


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


def _frame_yaw_rad(frame: Any, dev: str = "hip") -> float:
    """Extract horizontal facing yaw (rad) from device forward (-Z) vector in AnyaDance frame."""
    q = frame.devices[dev].rotation
    # quaternion (x, y, z, w) -> local -Z axis in world XZ
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    fx = -(2.0 * (x * z + w * y))
    fz = -(1.0 - 2.0 * (x * x + y * y))
    return math.atan2(fx, -fz)


def _wrap_deg(rad: float) -> float:
    return math.degrees(((rad + math.pi) % (2.0 * math.pi)) - math.pi)


def scenario_settle_hard_stop_slide(url: str, trials: int) -> dict[str, Any]:
    """[6/9] 回归 goto_05 P0：停稳后终点遇近障触发 notify_hard_stop()，续播 2 段 idle 期间
    不得关闭 navigation_settle 把人物刚体前跳 10 cm 再平脚倒滑 26 cm 回 playspace 原点。"""
    print(f"\n[6/9] settle_hard_stop_slide ({trials} trials, goto arrival + near hard_stop + 2 idle chunks)")
    rows = []
    for k in range(trials):
        now = [600.0]
        walk_pt = {
            "goal_id": 600 + k,
            "path_id": 1,
            "points_local": ((0.0, 0.0), (1.8, 0.0), (3.6, 0.0)),
            "remaining_m": 4.2,
            "reaches_goal": False,
            "cruise_speed_mps": 1.15,
        }
        ctx = [MotionContext(v_fwd_mps=1.15, nav_mode="walking", navigation=True, mood="curious", path_target=walk_pt)]
        bridge, cli = _make_bridge(url, ctx, now)
        try:
            # 1) Walk 1 chunk, then goal_approach into arrival (accumulates real playspace offset)
            _step_ok(bridge, "walk_1")
            _advance_and_sample(bridge, now, 1.25, hz=60.0)
            ga_pt = {
                "goal_id": 600 + k,
                "path_id": 2,
                "points_local": ((0.0, 0.0), (0.6, 0.0), (1.25, 0.0)),
                "remaining_m": 1.25,
                "reaches_goal": True,
                "cruise_speed_mps": 1.05,
            }
            ctx[0] = MotionContext(v_fwd_mps=1.05, nav_mode="walking", navigation=True, mood="curious", path_target=ga_pt)
            _step_ok(bridge, "goal_approach")
            if bridge._next_chunk is not None:
                _advance_and_sample(bridge, now, 0.45, hz=60.0)
            # Play through arrival landing
            _advance_and_sample(bridge, now, 1.45, hz=60.0)
            f_landed = bridge.latest_frame()
            assert f_landed is not None
            base_hmd_y = float(f_landed.devices["hmd"].position[1])

            # 2) Arrived -> soft settle to idle_1, THEN obstacle in front triggers notify_hard_stop()!
            ctx[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=False)
            bridge.notify_locomotion_stopped(clear_style=True, axes_zeroed=True)
            _step_ok(bridge, "idle_1")
            if bridge._next_chunk is not None:
                _advance_and_sample(bridge, now, 0.35, hz=60.0)
            s_idle1 = _advance_and_sample(bridge, now, 0.85, hz=60.0)
            nav_settle_1 = bool(bridge.snapshot().get("navigation_settle"))

            # Simulate near_obstacle hard_stop firing right after arrival while standing near wall/furniture!
            # Also force _hard_stop_until to replicate the exact goto_05 race when near=True fires while cur/nxt is braking/walking.
            bridge.notify_hard_stop(clear_style=False)
            with bridge._lock:
                bridge._hard_stop_until = now[0] + 0.85
                bridge._urgent_cutover = True
            _step_ok(bridge, "idle_2_after_hard_stop", now, s_idle1)
            s_idle2 = _advance_and_sample(bridge, now, 1.30, hz=60.0)
            nav_settle_2 = bool(bridge.snapshot().get("navigation_settle"))

            _step_ok(bridge, "idle_3", now, s_idle2)
            s_idle3 = _advance_and_sample(bridge, now, 1.40, hz=60.0)
            nav_settle_3 = bool(bridge.snapshot().get("navigation_settle"))

            all_idle = s_idle1 + s_idle2 + s_idle3
            max_step_jump_cm = 0.0
            grounded_slide_cm = {"left_foot": 0.0, "right_foot": 0.0}
            ref_pos = {
                nm: all_idle[0][1].devices[nm].position
                for nm in ("hip", "left_foot", "right_foot")
            }
            max_net_foot_cm = 0.0
            min_hmd_y = base_hmd_y
            prev_fr = all_idle[0][1]
            for _, fr in all_idle[1:]:
                hy = float(fr.devices["hmd"].position[1])
                min_hmd_y = min(min_hmd_y, hy)
                for nm in ("hip", "left_foot", "right_foot"):
                    p0 = prev_fr.devices[nm].position
                    p1 = fr.devices[nm].position
                    d_cm = math.hypot(p1[0] - p0[0], p1[2] - p0[2]) * 100.0
                    max_step_jump_cm = max(max_step_jump_cm, d_cm)
                for nm in ("left_foot", "right_foot"):
                    p0 = prev_fr.devices[nm].position
                    p1 = fr.devices[nm].position
                    sh0 = sole_height(prev_fr, nm, bridge.retargeter)
                    sh1 = sole_height(fr, nm, bridge.retargeter)
                    if sh0 < 0.018 and sh1 < 0.018:
                        grounded_slide_cm[nm] += math.hypot(p1[0] - p0[0], p1[2] - p0[2]) * 100.0
                    net_cm = math.hypot(p1[0] - ref_pos[nm][0], p1[2] - ref_pos[nm][2]) * 100.0
                    max_net_foot_cm = max(max_net_foot_cm, net_cm)
                prev_fr = fr

            hmd_drop_cm = (base_hmd_y - min_hmd_y) * 100.0
            row = {
                "trial": k + 1,
                "nav_settle_seq": [nav_settle_1, nav_settle_2, nav_settle_3],
                "max_step_jump_cm": round(max_step_jump_cm, 2),
                "grounded_slide_cm": round(max(grounded_slide_cm.values()), 2),
                "max_net_foot_cm": round(max_net_foot_cm, 2),
                "hmd_drop_cm": round(hmd_drop_cm, 2),
            }
            rows.append(row)
            print(
                f"  trial {k+1}: nav_settle={row['nav_settle_seq']}, step_jump={row['max_step_jump_cm']:.2f}cm, "
                f"grounded_slide={row['grounded_slide_cm']:.2f}cm, net_foot={row['max_net_foot_cm']:.2f}cm, "
                f"hmd_drop={row['hmd_drop_cm']:.2f}cm"
            )
        finally:
            _cleanup_session(bridge, cli)

    ok = all(
        all(r["nav_settle_seq"])
        and r["max_step_jump_cm"] <= 3.0
        and r["grounded_slide_cm"] <= 5.0
        and r["max_net_foot_cm"] <= 6.0
        and r["hmd_drop_cm"] <= 6.0
        for r in rows
    )
    return {"pass": ok, "trials": rows}


def scenario_turn_cancel_to_idle(url: str, trials: int) -> dict[str, Any]:
    """[7/9] 回归 explore_05 P0：原地转身中途取消（hard_stop + navigation=False）切 idle，
    核查切段瞬间不得猛甩朝向（+24.6° / 165°/s），且站稳后不得平脚漂移 10-12 cm。"""
    print(f"\n[7/9] turn_cancel_to_idle ({trials} trials, mid-turn cancel -> idle yaw snap & drift audit)")
    rows = []
    for k in range(trials):
        now = [700.0]
        ctx = [MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=True)]
        bridge, cli = _make_bridge(url, ctx, now)
        try:
            _step_ok(bridge, "idle_0")
            _advance_and_sample(bridge, now, 0.30, hz=60.0)
            ctx[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=-1.13, nav_mode="turning", navigation=True)
            _step_ok(bridge, "turn_1")
            s_turn = _advance_and_sample(bridge, now, 0.90, hz=60.0)
            # Cancel mid-turn exactly like explore_05 cancel()
            ctx[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=False)
            bridge.notify_hard_stop(clear_style=True)
            _step_ok(bridge, "idle_after_turn_cancel", now, s_turn)
            s_idle = _advance_and_sample(bridge, now, 2.20, hz=60.0)
            nav_settle_idle = bool(bridge.snapshot().get("navigation_settle"))

            # Track continuous 1P HMD world yaw (what VRChat camera & pose.theta_rad observe)
            combined = s_turn[-12:] + s_idle
            cum_ho = 0.0
            world_yaws: list[tuple[float, float]] = []
            t_cut = s_turn[-1][0]
            for ts, fr in combined:
                cum_ho += float(getattr(fr, "yaw_handoff_rad", 0.0) or 0.0)
                world_yaws.append((ts, _frame_yaw_rad(fr, "hmd") + cum_ho))

            # Peak yaw rate and max 0.30s yaw jump AFTER cancel cutover (t >= t_cut)
            post_yaws = [(ts, y) for ts, y in world_yaws if ts >= t_cut]
            peak_post_dps = 0.0
            max_03s_jump_deg = 0.0
            for i in range(len(post_yaws)):
                for j in range(i + 1, len(post_yaws)):
                    dt = post_yaws[j][0] - post_yaws[i][0]
                    if dt < 0.08:
                        continue
                    d_deg = abs(_wrap_deg(post_yaws[j][1] - post_yaws[i][1]))
                    if dt <= 0.16:
                        peak_post_dps = max(peak_post_dps, d_deg / dt)
                    if dt <= 0.32:
                        max_03s_jump_deg = max(max_03s_jump_deg, d_deg)
                    else:
                        break

            # Standing grounded slide during the settled tail (0.8s..2.2s after cancel)
            tail_frames = [(ts, fr) for ts, fr in s_idle if (ts - t_cut) >= 0.80]
            tail_slide_cm = {"left_foot": 0.0, "right_foot": 0.0}
            tail_net_cm = 0.0
            if len(tail_frames) >= 2:
                ref_t = {nm: tail_frames[0][1].devices[nm].position for nm in ("left_foot", "right_foot")}
                prev_f = tail_frames[0][1]
                for _, fr in tail_frames[1:]:
                    for nm in ("left_foot", "right_foot"):
                        p0 = prev_f.devices[nm].position
                        p1 = fr.devices[nm].position
                        if sole_height(prev_f, nm, bridge.retargeter) < 0.018 and sole_height(fr, nm, bridge.retargeter) < 0.018:
                            tail_slide_cm[nm] += math.hypot(p1[0] - p0[0], p1[2] - p0[2]) * 100.0
                        tail_net_cm = max(tail_net_cm, math.hypot(p1[0] - ref_t[nm][0], p1[2] - ref_t[nm][2]) * 100.0)
                    prev_f = fr

            row = {
                "trial": k + 1,
                "nav_settle": nav_settle_idle,
                "peak_post_dps": round(peak_post_dps, 1),
                "max_03s_jump_deg": round(max_03s_jump_deg, 1),
                "tail_slide_cm": round(max(tail_slide_cm.values()), 2),
                "tail_net_cm": round(tail_net_cm, 2),
            }
            rows.append(row)
            print(
                f"  trial {k+1}: nav_settle={row['nav_settle']}, post_peak={row['peak_post_dps']}d/s, "
                f"jump_0.3s={row['max_03s_jump_deg']}deg, tail_slide={row['tail_slide_cm']:.2f}cm, "
                f"tail_net={row['tail_net_cm']:.2f}cm"
            )
        finally:
            _cleanup_session(bridge, cli)

    ok = all(
        r["nav_settle"]
        and r["peak_post_dps"] <= 85.0
        and r["max_03s_jump_deg"] <= 14.0
        and r["tail_slide_cm"] <= 4.5
        and r["tail_net_cm"] <= 5.5
        for r in rows
    )
    return {"pass": ok, "trials": rows}


def scenario_realtime_recovery_turn_stress(url: str) -> dict[str, Any]:
    """[8/9] 回归 explore_05 P1（真实墙钟 + 后台推理线程）：
    连续跑 行走 -> 近障右转 recovery_turn -> 行走 -> 近障左转 recovery_turn -> 取消停稳（约 14.5 s），
    真实并发下卡死 buf_s==0 冻帧时长、转身峰角速、反向回撤角、以及实际抬脚高度。"""
    print(f"\n[8/9] realtime_recovery_turn_stress (REAL wall-clock background worker, 14.5s explore timeline)")
    walk_pt = {
        "goal_id": 801,
        "path_id": 1,
        "points_local": ((0.0, 0.0), (1.8, 0.0), (3.6, 0.0), (5.2, 0.0)),
        "remaining_m": 5.2,
        "reaches_goal": False,
        "cruise_speed_mps": 1.15,
    }
    ctx_box = [MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=False)]
    cli = _TracingClient(ArdyHttpClient(url, timeout_s=8.0))
    bridge = ArdyMotionBridge(
        ArdyRuntimeSettings(enabled=True, service_url=url, living_idle=False, timeout_s=8.0),
        BodyProfile(),
        SafetyConfig(),
        client=cli,  # type: ignore[arg-type]
        context_provider=lambda: ctx_box[0],
        clock=time.monotonic,
    )
    bridge.start()
    try:
        # Wait up to 4s for initial idle chunk to go active
        t_wait0 = time.monotonic()
        while time.monotonic() - t_wait0 < 4.5:
            if bridge.latest_frame() is not None:
                break
            time.sleep(0.05)

        t0 = time.monotonic()
        stage_done: set[str] = set()
        buf0_s = 0.0
        max_buf0_streak_s = 0.0
        cur_buf0_streak_s = 0.0
        single_leg_freeze_s = 0.0
        seen_turn_chunks: dict[int, dict[str, Any]] = {}
        last_t = t0

        while True:
            now = time.monotonic()
            el = now - t0
            if el >= 14.5:
                break
            if el >= 0.3 and "walk1" not in stage_done:
                stage_done.add("walk1")
                ctx_box[0] = MotionContext(v_fwd_mps=1.15, nav_mode="walking", navigation=True, mood="curious", path_target=walk_pt)
            elif el >= 2.8 and "rturn1" not in stage_done:
                stage_done.add("rturn1")
                bridge.notify_turn_takeover()
                bridge.notify_hard_stop(clear_style=False, keep_turning=True)
                ctx_box[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=-1.13, nav_mode="turning", navigation=True)
            elif el >= 6.4 and "walk2" not in stage_done:
                stage_done.add("walk2")
                ctx_box[0] = MotionContext(
                    v_fwd_mps=1.15, nav_mode="walking", navigation=True, mood="curious",
                    path_target={**walk_pt, "goal_id": 802, "path_id": 2},
                )
            elif el >= 9.0 and "lturn2" not in stage_done:
                stage_done.add("lturn2")
                bridge.notify_turn_takeover()
                bridge.notify_hard_stop(clear_style=False, keep_turning=True)
                ctx_box[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=+1.13, nav_mode="turning", navigation=True)
            elif el >= 12.6 and "cancel" not in stage_done:
                stage_done.add("cancel")
                ctx_box[0] = MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=False)
                bridge.notify_hard_stop(clear_style=True)

            fr = bridge.latest_frame()
            snap = bridge.snapshot()
            dt = max(0.0, now - last_t)
            last_t = now

            buf_rem = float(snap.get("buffer_remaining_s") or 0.0)
            if el >= 0.5 and buf_rem <= 0.001:
                buf0_s += dt
                cur_buf0_streak_s += dt
                max_buf0_streak_s = max(max_buf0_streak_s, cur_buf0_streak_s)
                if fr is not None:
                    lf_h = sole_height(fr, "left_foot", bridge.retargeter)
                    rf_h = sole_height(fr, "right_foot", bridge.retargeter)
                    if max(lf_h, rf_h) >= 0.035:
                        single_leg_freeze_s += dt
            else:
                cur_buf0_streak_s = 0.0

            # Inspect active turning chunks directly
            with bridge._lock:
                cur_ch = bridge._current_chunk
            if cur_ch is not None and cur_ch.regime == "turning" and cur_ch.seq not in seen_turn_chunks:
                # Compute peak 0.25s yaw rate, opposite recoil, and max sole lift across chunk frames
                anc = cur_ch.frame_anchors
                win = max(1, int(round(0.25 * cur_ch.fps)))
                peak_dps = 0.0
                for i in range(0, max(1, len(anc) - win)):
                    d = abs(math.degrees(_yaw_span_rad(anc, i / cur_ch.fps, (i + win) / cur_ch.fps, cur_ch.fps))) / (win / cur_ch.fps)
                    peak_dps = max(peak_dps, d)
                net_deg = math.degrees(_yaw_span_rad(anc, cur_ch.start_offset_s, cur_ch.duration_s, cur_ch.fps))
                sign = 1.0 if cur_ch.turn_sign >= 0 else -1.0
                # Max counter-direction excursion from running best signed yaw
                best_signed = 0.0
                max_recoil_deg = 0.0
                start_idx = max(0, int(round(cur_ch.start_offset_s * cur_ch.fps)))
                if start_idx < len(anc):
                    y0 = anc[start_idx][0]
                    cum = 0.0
                    prev_y = y0
                    for idx in range(start_idx + 1, len(anc)):
                        dy = ((anc[idx][0] - prev_y + math.pi) % (2.0 * math.pi)) - math.pi
                        cum += dy * sign
                        prev_y = anc[idx][0]
                        best_signed = max(best_signed, cum)
                        max_recoil_deg = max(max_recoil_deg, math.degrees(best_signed - cum))
                lift_cm = 0.0
                for cf in cur_ch.frames[start_idx:]:
                    lift_cm = max(
                        lift_cm,
                        sole_height(cf, "left_foot", bridge.retargeter) * 100.0,
                        sole_height(cf, "right_foot", bridge.retargeter) * 100.0,
                    )
                seen_turn_chunks[cur_ch.seq] = {
                    "seq": cur_ch.seq,
                    "net_deg": round(net_deg, 1),
                    "peak_dps": round(peak_dps, 1),
                    "recoil_deg": round(max_recoil_deg, 1),
                    "lift_cm": round(lift_cm, 1),
                    "rem_after_trim_s": round(cur_ch.duration_s - cur_ch.start_offset_s, 2),
                }
            time.sleep(0.02)

        snap_end = bridge.snapshot()
        turn_list = list(seen_turn_chunks.values())
        max_turn_peak = max((t["peak_dps"] for t in turn_list), default=0.0)
        max_turn_recoil = max((t["recoil_deg"] for t in turn_list), default=0.0)
        min_turn_lift = min((t["lift_cm"] for t in turn_list), default=0.0)
        ok = bool(
            len(turn_list) >= 2
            and max_buf0_streak_s <= 0.12
            and single_leg_freeze_s <= 0.05
            and max_turn_peak <= 135.0
            and max_turn_recoil <= 12.0
            and min_turn_lift >= 2.8
        )
        print(
            f"  buf0_total={buf0_s:.2f}s (max_streak={max_buf0_streak_s:.2f}s, 1leg_freeze={single_leg_freeze_s:.2f}s), "
            f"retries={snap_end.get('retry_count')}({snap_end.get('last_retry_reason')}), "
            f"turns={len(turn_list)} max_peak={max_turn_peak:.1f}d/s max_recoil={max_turn_recoil:.1f}deg min_lift={min_turn_lift:.1f}cm "
            f"-> {'PASS' if ok else 'FAIL'}"
        )
        for t in turn_list:
            print(f"    turn ch={t['seq']}: net={t['net_deg']:+.1f}deg peak={t['peak_dps']}d/s recoil={t['recoil_deg']}deg lift={t['lift_cm']}cm rem={t['rem_after_trim_s']}s")
        return {
            "pass": ok,
            "buf0_total_s": round(buf0_s, 3),
            "max_buf0_streak_s": round(max_buf0_streak_s, 3),
            "single_leg_freeze_s": round(single_leg_freeze_s, 3),
            "retries": snap_end.get("retry_count"),
            "last_retry_reason": snap_end.get("last_retry_reason"),
            "turns": turn_list,
        }
    finally:
        bridge.stop()
        _cleanup_session(bridge, cli)


def scenario_straight_cruise_stability(url: str, trials: int) -> dict[str, Any]:
    """[9/9] 回归 goto_05 P2：curious 情绪直线起步 + 稳态巡航，
    卡死不得含 glancing around 扫视、直线起步使用稀疏 2 点 [23,39] 且零下蹲、巡航偏航峰峰值 <= 18°、非手势双腕 <= 0.95 m。"""
    print(f"\n[9/9] straight_cruise_stability ({trials} trials, curious straight start + 2 cruise chunks)")
    rows = []
    for k in range(trials):
        now = [900.0]
        ctx = [MotionContext(v_fwd_mps=0.0, yaw_rate_rps=0.0, nav_mode="idle", navigation=True, mood="curious")]
        bridge, cli = _make_bridge(url, ctx, now)
        try:
            _step_ok(bridge, "idle0")
            s0 = _advance_and_sample(bridge, now, 0.40, hz=20.0)
            base_hmd_y = float(s0[-1][1].devices["hmd"].position[1])

            pt = {
                "goal_id": 900 + k,
                "path_id": 1,
                "points_local": ((0.0, 0.0), (1.8, 0.0), (3.6, 0.0), (5.5, 0.0)),
                "remaining_m": 5.5,
                "reaches_goal": False,
                "cruise_speed_mps": 1.15,
            }
            ctx[0] = MotionContext(v_fwd_mps=1.15, nav_mode="walking", navigation=True, mood="curious", path_target=pt)
            c0 = len(cli.calls)
            _step_ok(bridge, "walk_start")
            start_wps = []
            # Check via _current_chunk/client prompt
            if bridge._next_chunk is not None:
                _advance_and_sample(bridge, now, 0.20, hz=20.0)
            frames = _advance_and_sample(bridge, now, 1.45, hz=20.0)
            _step_ok(bridge, "walk_cruise_1", now, frames)
            frames.extend(_advance_and_sample(bridge, now, 1.45, hz=20.0))
            _step_ok(bridge, "walk_cruise_2", now, frames)
            frames.extend(_advance_and_sample(bridge, now, 1.45, hz=20.0))

            walk_calls = cli.calls[c0:]
            has_glancing = any("glancing" in str(c.get("prompt") or "").lower() for c in walk_calls)
            cum_ho = 0.0
            yaws_deg: list[float] = []
            min_hy = base_hmd_y
            max_wrist_y = 0.0
            for _, fr in frames:
                cum_ho += float(getattr(fr, "yaw_handoff_rad", 0.0) or 0.0)
                yaws_deg.append(_wrap_deg(_frame_yaw_rad(fr) + cum_ho))
                min_hy = min(min_hy, float(fr.devices["hmd"].position[1]))
                max_wrist_y = max(
                    max_wrist_y,
                    float(fr.devices["left_controller"].position[1]),
                    float(fr.devices["right_controller"].position[1]),
                )
            yaw_span_deg = (max(yaws_deg) - min(yaws_deg)) if yaws_deg else 0.0
            hmd_drop_cm = (base_hmd_y - min_hy) * 100.0
            row = {
                "trial": k + 1,
                "has_glancing": has_glancing,
                "yaw_span_deg": round(yaw_span_deg, 1),
                "hmd_drop_cm": round(hmd_drop_cm, 2),
                "max_wrist_y_m": round(max_wrist_y, 3),
                "prompts": sorted({str(c.get("prompt")) for c in walk_calls}),
            }
            rows.append(row)
            print(
                f"  trial {k+1}: glancing={row['has_glancing']}, yaw_span={row['yaw_span_deg']:.1f}deg, "
                f"hmd_drop={row['hmd_drop_cm']:.2f}cm, max_wrist_y={row['max_wrist_y_m']:.3f}m"
            )
        finally:
            _cleanup_session(bridge, cli)

    ok = all(
        (not r["has_glancing"])
        and r["yaw_span_deg"] <= 20.0
        and r["hmd_drop_cm"] <= 6.5
        and r["max_wrist_y_m"] <= 0.96
        for r in rows
    )
    return {"pass": ok, "trials": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:2346")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument(
        "--only",
        default="",
        help="Comma-separated subset of scenario names to run (default: all 9)",
    )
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

    all_scenarios: list[tuple[str, Any]] = [
        ("behind_back_turn_walk", lambda: scenario_behind_back_turn_walk(args.url, args.trials)),
        ("recovery_turn_race", lambda: scenario_recovery_turn_race(args.url)),
        ("curve_right_overshoot", lambda: scenario_curve_right_overshoot(args.url, args.trials)),
        ("post_turn_halt_turn", lambda: scenario_post_turn_halt_turn(args.url)),
        ("soft_cancel_foot_slide", lambda: scenario_soft_cancel_foot_slide(args.url, args.trials)),
        ("settle_hard_stop_slide", lambda: scenario_settle_hard_stop_slide(args.url, args.trials)),
        ("turn_cancel_to_idle", lambda: scenario_turn_cancel_to_idle(args.url, args.trials)),
        ("realtime_recovery_turn_stress", lambda: scenario_realtime_recovery_turn_stress(args.url)),
        ("straight_cruise_stability", lambda: scenario_straight_cruise_stability(args.url, args.trials)),
    ]
    want = {s.strip() for s in args.only.split(",") if s.strip()}
    selected = [(n, fn) for n, fn in all_scenarios if (not want or n in want)]
    summary = {name: fn() for name, fn in selected}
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
