#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""供 dsh / 高层 agent 操控在线 navmesh 导航的极薄 CLI 包装（纯标准库，无第三方依赖）。

只通过 ``backend/process.py`` 的本机 HTTP IPC 通信，不读写代码、不碰进程、不落盘凭据。

凭据传入（任选其一，优先级：命令行 > 环境变量；绝不写入仓库或打印到输出）：
    $env:NEKO_BACKEND_URL   = "http://127.0.0.1:48912"   # 或直接贴浏览器 URL（含 #token=...）
    $env:NEKO_BACKEND_TOKEN = "<token>"

常用命令（均输出紧凑 JSON）：
    python research/tools/dsh_nav_ctl.py status
    python research/tools/dsh_nav_ctl.py landmarks -q "sofa"
    python research/tools/dsh_nav_ctl.py goto-landmark --id ent_00056 --wait --timeout 60
    python research/tools/dsh_nav_ctl.py goto 3.2 -4.5 --wait
    python research/tools/dsh_nav_ctl.py explore --wait --timeout 45
    python research/tools/dsh_nav_ctl.py snap --out .tmp/dsh_snap.jpg
    python research/tools/dsh_nav_ctl.py grid --out .tmp/dsh_grid.png
    python research/tools/dsh_nav_ctl.py cancel
    python research/tools/dsh_nav_ctl.py estop
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DEFAULT_URL = "http://127.0.0.1:48912"


def _resolve_endpoint(
    raw_url: str | None,
    raw_token: str | None,
    token_file: str | None,
    allow_remote: bool,
) -> tuple[str, str]:
    url_in = (raw_url or os.environ.get("NEKO_BACKEND_URL") or _DEFAULT_URL).strip()
    parts = urllib.parse.urlsplit(url_in)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"invalid backend URL (scheme/host required): {parts.scheme}://{parts.netloc}")
    host = (parts.hostname or "").lower()
    if not allow_remote and host not in _LOOPBACK_HOSTS:
        raise ValueError(f"refusing non-loopback host {host!r} (pass --allow-remote to override)")

    frag_token: str | None = None
    if parts.fragment:
        fq = urllib.parse.parse_qs(parts.fragment)
        if "token" in fq and fq["token"]:
            frag_token = fq["token"][0]
    if not frag_token and parts.query:
        qq = urllib.parse.parse_qs(parts.query)
        if "token" in qq and qq["token"]:
            frag_token = qq["token"][0]

    base_url = urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))

    tok = raw_token or os.environ.get("NEKO_BACKEND_TOKEN") or frag_token or ""
    if not tok and token_file:
        for line in Path(token_file).read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                tok = s
                break
    return base_url, tok.strip()


class NavClient:
    def __init__(self, base_url: str, token: str, *, timeout_s: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token
        self.timeout_s = float(timeout_s)

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None, *, timeout_s: float | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {"Accept": "application/json"}
        if self._token:
            headers["X-Neko-Backend-Token"] = self._token
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s if timeout_s is None else float(timeout_s)) as resp:
                raw = resp.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                detail = json.loads(raw.decode("utf-8"))
            except Exception:
                detail = {"raw": raw.decode("utf-8", errors="replace")[:300]}
            return {"ok": False, "http_status": int(exc.code), "error": detail}
        except urllib.error.URLError as exc:
            return {"ok": False, "error": f"connection_failed: {exc.reason}"}
        except TimeoutError:
            return {"ok": False, "error": "request_timeout"}

    def get(self, path: str, params: dict[str, Any] | None = None, *, timeout_s: float | None = None) -> dict[str, Any]:
        if params:
            q = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
            if q:
                path = f"{path}?{q}"
        return self._req("GET", path, None, timeout_s=timeout_s)

    def post(self, path: str, body: dict[str, Any] | None = None, *, timeout_s: float | None = None) -> dict[str, Any]:
        return self._req("POST", path, {} if body is None else body, timeout_s=timeout_s)

    def get_bytes(self, path: str, params: dict[str, Any] | None = None, *, timeout_s: float | None = None) -> bytes | None:
        if params:
            q = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
            if q:
                path = f"{path}?{q}"
        headers = {"Accept": "*/*"}
        if self._token:
            headers["X-Neko-Backend-Token"] = self._token
        req = urllib.request.Request(f"{self.base_url}{path}", headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s if timeout_s is None else float(timeout_s)) as resp:
                return resp.read() or None
        except Exception:
            return None


def _compact_status(st: dict[str, Any]) -> dict[str, Any]:
    if st.get("ok") is False and "running" not in st:
        return st
    pose = st.get("pose") or {}
    theta = pose.get("theta_rad")
    lc = st.get("loop_closure") or {}
    sem = st.get("semantic") or {}
    rec = st.get("recording")
    sb = st.get("stereo_backend") or {}
    pre = sb.get("prewarm") or {}
    errs = st.get("errors") or []
    return {
        "running": bool(st.get("running")),
        "mode": st.get("mode"),
        "pose_state": st.get("pose_state"),
        "xy_m": pose.get("xy_m"),
        "yaw_deg": None if theta is None else round(math.degrees(float(theta)), 1),
        "dist_m": st.get("odometry_distance_m"),
        "goal_xy_m": st.get("goal_xy_m"),
        "drive_block": st.get("drive_block"),
        "falling": st.get("falling"),
        "respawn_count": st.get("respawn_count"),
        "respawn": st.get("respawn"),
        "near_obstacle": st.get("near_obstacle"),
        "last_step": st.get("last_step"),
        "last_plan": st.get("last_plan"),
        "keyframes": st.get("keyframes"),
        "kf_lr_mismatch_skipped": st.get("kf_lr_mismatch_skipped"),
        "kf_dashboard_skipped": st.get("kf_dashboard_skipped"),
        "dashboard_visible": st.get("dashboard_visible"),
        "ft": {"used": st.get("ft_used"), "fallback": st.get("ft_fallback")},
        "loops": lc.get("loops") if lc else None,
        "stereo": {
            "active": sb.get("active"),
            "prewarm": pre.get("state"),
            "age_s": st.get("stereo_age_s"),
            "ms": st.get("stereo_ms"),
        },
        "semantic": {
            "active": sem.get("active"),
            "entities": sem.get("entities"),
            "in_flight": (sem.get("vlm") or {}).get("in_flight") if isinstance(sem.get("vlm"), dict) else sem.get("in_flight"),
            "committed_kfs": sem.get("committed_kfs"),
            "vlm_landmarks_total": sem.get("vlm_landmarks_total"),
            "rejected_total": sem.get("rejected_total"),
            "rejected_reasons": sem.get("rejected_reasons"),
            "breaker_open": (sem.get("vlm") or {}).get("breaker_open") if isinstance(sem.get("vlm"), dict) else None,
            "last_error": (sem.get("vlm") or {}).get("last_error") if isinstance(sem.get("vlm"), dict) else None,
            "active_landmark": sem.get("active_landmark"),
        },
        "mirror_guard": st.get("mirror_guard"),
        "follow_goal": st.get("follow_goal"),
        "vrchat_log": st.get("vrchat_log"),
        "recording": None if not isinstance(rec, dict) else {
            "keyframes": rec.get("keyframes"),
            "images": rec.get("images"),
            "mb": rec.get("mb"),
            "stopped": rec.get("stopped"),
        },
        "errors_tail": errs[-3:],
    }


def _compact_landmarks(res: dict[str, Any], limit: int) -> dict[str, Any]:
    if not res.get("available"):
        return res
    ents = list(res.get("entities") or [])
    ents.sort(key=lambda e: (
        float("inf") if e.get("dist_m") is None else float(e["dist_m"]),
        -len(e.get("kf_ids") or []),
        str(e.get("entity_id") or ""),
    ))
    short = []
    for e in ents[: max(1, int(limit))]:
        cw = e.get("center_map_world") or []
        sz = e.get("size_lwh") or []
        rec_e: dict[str, Any] = {
            "id": e.get("entity_id"),
            "label": e.get("label"),
            "cat": e.get("category"),
            "tier": str(e.get("tier") or "major"),
            "nkf": len(e.get("kf_ids") or []),
            "best_kf": e.get("best_kf_id"),
            "dist_m": e.get("dist_m"),
            "xy_m": [round(float(cw[0]), 2), round(float(cw[1]), 2)] if len(cw) >= 2 else None,
            "sz_m": [round(float(v), 2) for v in sz[:3]] if sz else None,
            "neighbors": e.get("neighbors") or [],
            "ov": bool(e.get("is_overhead", False)),
            "blk": bool(e.get("blocks_nav", False)),
        }
        if e.get("affordances"):
            rec_e["aff"] = list(e["affordances"])
        if e.get("note"):
            rec_e["note"] = str(e["note"])[:60]
        short.append(rec_e)
    return {
        "available": True,
        "revision": res.get("revision"),
        "total": len(ents),
        "shown": len(short),
        "entities": short,
        "frontiers": res.get("frontiers") or [],
        "active_landmark": res.get("active_landmark"),
    }


def _angle_diff_deg(a_rad: float, b_rad: float) -> float:
    d = math.degrees(a_rad - b_rad)
    return abs((d + 180.0) % 360.0 - 180.0)


_FATAL_BLOCKED_REASONS = frozenset({
    "goal_too_narrow",
    "goal_obstacle",
    "goal_disconnected",
    "start_obstacle",
    "start_too_narrow",
    "start_unknown",
    "no_path",
    "unreachable",
})


def _maybe_cancel(cli: NavClient, auto_cancel: bool) -> bool:
    if not auto_cancel:
        return False
    res = cli.post("/worldmodel/navmesh/cancel", {})
    return res.get("ok") is not False


def _wait_loop(
    cli: NavClient,
    *,
    timeout_s: float,
    poll_s: float,
    stall_s: float,
    blocked_s: float = 4.0,
    auto_cancel: bool = True,
    expect_landmark: bool = False,
    stop_on_landmark: bool = False,
    initial_entities: int | None = None,
) -> dict[str, Any]:
    t_start = time.monotonic()
    last_move_t = t_start
    last_pos_t = t_start
    start_xy: list[float] | None = None
    ref_xy: list[float] | None = None
    pos_ref_xy: list[float] | None = None
    ref_th: float | None = None
    blocked_streak = 0
    plan_blocked_since: float | None = None
    blind_exit_moved_at: float | None = None
    esc_moved_at: float | None = None
    seen_active = False
    last_st: dict[str, Any] = {}

    poll_dt = max(0.25, float(poll_s))
    while True:
        st = cli.get("/worldmodel/navmesh")
        last_st = st
        now = time.monotonic()
        elapsed = round(now - t_start, 2)
        if st.get("ok") is False and "running" not in st:
            return {"ok": False, "done_reason": "http_error", "elapsed_s": elapsed, "detail": st}
        if not st.get("running"):
            return {"ok": False, "done_reason": "not_running", "elapsed_s": elapsed, "status": _compact_status(st)}

        pose = st.get("pose") or {}
        xy = pose.get("xy_m")
        th = pose.get("theta_rad")
        if isinstance(xy, list) and len(xy) >= 2:
            if start_xy is None:
                start_xy = [float(xy[0]), float(xy[1])]
                ref_xy = list(start_xy)
                pos_ref_xy = list(start_xy)
                ref_th = None if th is None else float(th)
            elif ref_xy is not None:
                dm = math.hypot(float(xy[0]) - ref_xy[0], float(xy[1]) - ref_xy[1])
                dyaw = 0.0 if (th is None or ref_th is None) else _angle_diff_deg(float(th), ref_th)
                if dm >= 0.12 or dyaw >= 8.0:
                    last_move_t = now
                    ref_xy = [float(xy[0]), float(xy[1])]
                    ref_th = None if th is None else float(th)
                if pos_ref_xy is not None and math.hypot(float(xy[0]) - pos_ref_xy[0], float(xy[1]) - pos_ref_xy[1]) >= 0.15:
                    last_pos_t = now
                    pos_ref_xy = [float(xy[0]), float(xy[1])]

        moved = (
            None if (start_xy is None or not isinstance(xy, list) or len(xy) < 2)
            else round(math.hypot(float(xy[0]) - start_xy[0], float(xy[1]) - start_xy[1]), 2)
        )

        db = st.get("drive_block")
        if db:
            blocked_streak += 1
            if blocked_streak >= 3:
                return {
                    "ok": False, "done_reason": "drive_blocked", "drive_block": db,
                    "elapsed_s": elapsed, "moved_m": moved, "status": _compact_status(st),
                }
        else:
            blocked_streak = 0

        if stop_on_landmark and initial_entities is not None:
            cur_ents = (st.get("semantic") or {}).get("entities")
            if isinstance(cur_ents, int) and cur_ents > initial_entities:
                return {
                    "ok": True, "done_reason": "new_landmark",
                    "entities_before": initial_entities, "entities_after": cur_ents,
                    "elapsed_s": elapsed, "moved_m": moved, "status": _compact_status(st),
                }

        mode = str(st.get("mode") or "").lower()
        step_obj = st.get("last_step") or {}
        step_state = str(step_obj.get("state") or "").lower()
        step_reason = str(step_obj.get("reason") or "").lower()
        plan = st.get("last_plan") or {}
        plan_state = str(plan.get("state") or plan.get("status") or plan.get("reason") or "").lower()
        plan_reason = str(plan.get("reason") or "").lower()
        act_lm = (st.get("semantic") or {}).get("active_landmark")
        act_state = str((act_lm or {}).get("state") or "").lower() if isinstance(act_lm, dict) else ""

        still_aligning = (step_state == "relocalizing") or (
            (act_state not in ("arrived", "arrived_view", "aborted")) and (
                (step_state == "align_landmark") or (expect_landmark and act_state == "approaching")
            )
        )
        is_terminal_mode = mode in ("idle", "done")

        if not is_terminal_mode or still_aligning:
            seen_active = True

        # Wait at least 1 poll (or until active observed) and finish landmark alignment before returning
        if is_terminal_mode and not still_aligning and (seen_active or elapsed >= 0.8):
            if step_state in ("no_path", "unreachable", "failed") or "no_path" in plan_state or "unreachable" in plan_state:
                reason = "no_path"
                ok = False
            elif act_state == "aborted":
                reason = f"aborted:{step_state or 'unknown'}"
                ok = False
            elif act_state == "arrived_view":
                reason = "arrived_view"
                ok = True
            elif mode == "done" and (plan_reason == "explore_saturated" or step_reason == "explore_saturated"):
                reason = "explore_saturated"
                ok = True
            elif mode == "done" and (plan_state == "no_frontier" or step_state == "explore_done"):
                reason = "no_frontier"
                ok = True
            elif act_state == "arrived" or step_state in ("arrived", "done") or (expect_landmark and act_lm is None and step_state != "cancelled"):
                reason = "arrived"
                ok = True
            else:
                reason = f"{mode}:{step_state or 'unknown'}"
                ok = step_state in ("", "idle", "arrived", "done")
            out_end: dict[str, Any] = {
                "ok": ok, "done_reason": reason,
                "elapsed_s": elapsed, "moved_m": moved, "status": _compact_status(st),
            }
            if not ok and (reason == "no_path" or reason.startswith("aborted:")):
                out_end["cancelled"] = _maybe_cancel(cli, auto_cancel)
            return out_end

        if step_state == "blind_spot_exit":
            blind_exit_moved_at = now
        elif step_reason == "blind_exit_wait_map" and blind_exit_moved_at is None:
            blind_exit_moved_at = now
        elif step_state == "obstacle_escape":
            esc_moved_at = now
        elif step_reason == "obstacle_escape_wait_map" and esc_moved_at is None:
            esc_moved_at = now
        elif step_state in ("following", "turning"):
            blind_exit_moved_at = None
            esc_moved_at = None

        fatal_reason = (
            step_reason if (step_state == "blocked" and step_reason in _FATAL_BLOCKED_REASONS)
            else (
                step_reason[6:]
                if (step_state == "stalled_scan" and step_reason.startswith("stall_") and step_reason[6:] in _FATAL_BLOCKED_REASONS)
                else ""
            )
        )
        in_blind_grace = (
            fatal_reason == "start_unknown"
            and blind_exit_moved_at is not None
            and (now - blind_exit_moved_at) < 12.0
        )
        in_esc_grace = (
            fatal_reason in ("start_obstacle", "start_too_narrow")
            and esc_moved_at is not None
            and (now - esc_moved_at) < 8.0
        )
        if blocked_s > 0 and fatal_reason and not in_blind_grace and not in_esc_grace:
            if plan_blocked_since is None:
                plan_blocked_since = now
            elif (now - plan_blocked_since) >= float(blocked_s):
                cancelled = _maybe_cancel(cli, auto_cancel)
                out_blk: dict[str, Any] = {
                    "ok": False, "done_reason": f"blocked:{fatal_reason}",
                    "blocked_for_s": round(now - plan_blocked_since, 1),
                    "cancelled": cancelled,
                    "elapsed_s": elapsed, "moved_m": moved, "status": _compact_status(st),
                }
                if fatal_reason == "start_unknown":
                    out_blk["hint"] = "nudge_forward_to_clear_blind_spot"
                elif fatal_reason in ("start_obstacle", "start_too_narrow"):
                    out_blk["hint"] = "nudge_toward_open_space_to_clear_obstacle"
                return out_blk
        else:
            plan_blocked_since = None

        if stall_s > 0 and (now - last_move_t) >= float(stall_s):
            cancelled = _maybe_cancel(cli, auto_cancel)
            return {
                "ok": False, "done_reason": "stalled",
                "stalled_for_s": round(now - last_move_t, 1),
                "cancelled": cancelled,
                "elapsed_s": elapsed, "moved_m": moved, "status": _compact_status(st),
            }
        pos_stall_s = max(float(stall_s), 15.0)
        if stall_s > 0 and not still_aligning and pos_ref_xy is not None and (now - last_pos_t) >= pos_stall_s:
            cancelled = _maybe_cancel(cli, auto_cancel)
            return {
                "ok": False, "done_reason": "stalled",
                "in_place": True,
                "stalled_for_s": round(now - last_pos_t, 1),
                "cancelled": cancelled,
                "elapsed_s": elapsed, "moved_m": moved, "status": _compact_status(st),
            }
        if (now - t_start) >= float(timeout_s):
            cancelled = _maybe_cancel(cli, auto_cancel)
            return {
                "ok": False, "done_reason": "timeout",
                "cancelled": cancelled,
                "elapsed_s": elapsed, "moved_m": moved, "status": _compact_status(last_st),
            }
        time.sleep(poll_dt)


def _clamp(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v):
        raise ValueError(f"non-finite numeric argument: {v!r}")
    return max(lo, min(hi, float(v)))


def _emit(obj: dict[str, Any]) -> int:
    print(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
    return 0 if obj.get("ok") is not False and obj.get("accepted") is not False else 1


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="N.E.K.O. navmesh thin CLI for dsh / agent control")
    p.add_argument("--url", default=None, help="Backend base URL or UI URL with #token=... (env: NEKO_BACKEND_URL)")
    p.add_argument("--token", default=None, help="Backend auth token (env: NEKO_BACKEND_TOKEN)")
    p.add_argument("--token-file", default=None, help="Path to file containing auth token on first line")
    p.add_argument("--allow-remote", action="store_true", help="Allow non-loopback backend host")
    p.add_argument("--http-timeout", type=float, default=10.0, help="HTTP request timeout seconds (default: 10)")

    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health", help="Check backend /health and basic navmesh state")

    sp = sub.add_parser("status", help="Get compact navmesh status")
    sp.add_argument("--raw", action="store_true", help="Print raw /worldmodel/navmesh JSON")

    sp = sub.add_parser("landmarks", help="List or query semantic landmarks and frontiers")
    sp.add_argument("-q", "--query", default=None, help="English query string")
    sp.add_argument("-c", "--category", default=None, help="Filter category (furniture/prop/decor/mirror/doorway/hazard_zone)")
    sp.add_argument("--navigable-only", action="store_true")
    sp.add_argument("--include-overhead", action="store_true")
    sp.add_argument("--major-only", action="store_true", help="Exclude small props and list only major landmarks")
    sp.add_argument("-a", "--affordance", default=None, help="Filter by affordance (sit/mirror/portal/door/screen/interact)")
    sp.add_argument("--limit", type=int, default=60)
    sp.add_argument("--raw", action="store_true")

    sub.add_parser("coverage", help="Get coverage summary")

    sp = sub.add_parser("frontiers", help="List deduplicated numbered major frontiers (F1..Fk)")
    sp.add_argument("--limit", type=int, default=8)

    sp = sub.add_parser("zones", help="List origin and deduplicated explored open-space waypoints (Z1..Zk)")
    sp.add_argument("--limit", type=int, default=6)

    sp = sub.add_parser("context", help="Get compact L0 spatial context digest (static/dynamic split + optional query RAG)")
    sp.add_argument("-q", "--query", default=None, help="Optional query string for local/history landmark RAG")
    sp.add_argument("--refresh", action="store_true", help="Force recomputing frontiers and zones before building digest")
    sp.add_argument("--no-history", action="store_true", help="Exclude past-session label index and history matches")
    sp.add_argument("--near-m", type=float, default=8.0, help="Near landmark radius in world meters (default: 8.0)")
    sp.add_argument("--text", action="store_true", help="Print combined plain text digest instead of JSON")

    sp = sub.add_parser("brief", help="One-hop decision packet (KV-cache static_rev, delta, recovery options, optional 3D SoM/overview)")
    sp.add_argument("--since-rev", dest="since_rev", default=None, help="Last static_rev; omits static_text if unchanged")
    sp.add_argument("--since-entity", dest="since_entity", type=int, default=0, help="Last entity_seq cursor for new_landmarks delta")
    sp.add_argument("--since-event", dest="since_event", type=int, default=0, help="Last event_seq cursor for nav events delta")
    sp.add_argument("-q", "--query", default=None, help="Optional query string for landmark RAG")
    sp.add_argument("--refresh", action="store_true")
    sp.add_argument("--no-history", action="store_true")
    sp.add_argument("--som-out", default=None, help="Include 3D SoM first-person JPEG and save to path")
    sp.add_argument("--ov-out", default=None, help="Include annotated overview PNG and save to path")
    sp.add_argument("--max-width", type=int, default=640)
    sp.add_argument("--text", action="store_true", help="Print prompt_text instead of JSON")

    sp = sub.add_parser("events", help="Long-poll navigation event stream (zero-polling async wakeup)")
    sp.add_argument("--since", type=int, default=0, help="Return events with seq > since")
    sp.add_argument("--wait-s", dest="wait_s", type=float, default=0.0, help="Long-poll wait seconds (0..30)")
    sp.add_argument("--kinds", default=None, help="Comma-separated event kinds filter")

    sp = sub.add_parser("recall-kf", help="Recall keyframe thumbnails by landmark, query, frontier, zone, (x, y), or kf id")
    g_rc = sp.add_mutually_exclusive_group(required=True)
    g_rc.add_argument("--id", dest="entity_id", help="Exact landmark entity_id")
    g_rc.add_argument("-q", "--query", help="English landmark query string")
    g_rc.add_argument("--frontier", dest="frontier_id", help="Numbered frontier id (e.g. F1 or 1)")
    g_rc.add_argument("--zone", dest="zone_id", help="Open-space waypoint id (e.g. origin, Z1, or 1)")
    g_rc.add_argument("--xy", nargs=2, type=float, metavar=("X", "Y"), help="World-meter coordinate (current session only)")
    g_rc.add_argument("-k", "--kf", type=int, dest="kf_id", help="Direct keyframe index")
    sp.add_argument("--limit", type=int, default=3)
    sp.add_argument("--radius", type=float, default=8.0, help="Search radius in world meters for --xy/--frontier")
    sp.add_argument("--history", action="store_true", help="Also search past sessions' semantic_obbs.json (for --id/-q)")
    sp.add_argument("--world", default=None, help="Optional world_id or world_key (for --history or -k)")
    sp.add_argument("--session", default=None, help="Optional session_id (for direct -k fetch)")
    sp.add_argument("--out-dir", default=None, help="Optional directory to download recalled JPEG thumbnails")

    sp = sub.add_parser("start", help="Start online navmesh session")
    sp.add_argument("--record", action="store_true", help="Record session to navmesh_recordings/")
    sp.add_argument("--no-images", action="store_true", help="Skip saving lossless kf_img PNGs when recording")
    grp_sem = sp.add_mutually_exclusive_group()
    grp_sem.add_argument("--semantic", action="store_true", help="Enable cloud VLM semantic 3D mapping")
    grp_sem.add_argument("--no-semantic", action="store_true", help="Disable semantic 3D mapping")

    sub.add_parser("stop-session", help="Stop online navmesh session and flush recording")

    sp = sub.add_parser("arm", help="Arm autonomous movement")
    sp.add_argument("--ttl", type=float, default=300.0, help="TTL seconds (default: 300)")

    sp = sub.add_parser("disarm", help="Disarm autonomous movement")
    sp.add_argument("--reason", default="dsh_nav_ctl_disarm")

    def _add_wait_args(s: argparse.ArgumentParser, def_timeout: float = 90.0, def_stall: float = 12.0) -> None:
        s.add_argument("--wait", action="store_true", help="Poll until arrived/blocked/stalled/timeout")
        s.add_argument("--timeout", type=float, default=def_timeout)
        s.add_argument("--poll", type=float, default=1.0)
        s.add_argument("--stall", type=float, default=def_stall, help="Seconds without >=0.12m or >=8deg movement (0=disable)")
        s.add_argument("--blocked-s", type=float, default=4.0, help="Early exit after N seconds of fatal blocked state (0=disable)")
        s.add_argument("--keep-goal", action="store_true", help="Do not auto-cancel active goal on stall/timeout/blocked")

    sp = sub.add_parser("goto-landmark", help="Navigate to a semantic landmark viewing pose")
    g_lm = sp.add_mutually_exclusive_group(required=True)
    g_lm.add_argument("--id", dest="entity_id", help="Exact entity_id (recommended)")
    g_lm.add_argument("-q", "--query", help="English query string")
    _add_wait_args(sp, 90.0, 12.0)

    sp = sub.add_parser("goto-frontier", help="Navigate to a numbered major frontier (e.g. F1)")
    sp.add_argument("frontier_id", help="Frontier id returned by frontiers/overview (e.g. F1 or 1)")
    _add_wait_args(sp, 90.0, 12.0)

    sp = sub.add_parser("goto-zone", help="Navigate to origin or a numbered open-space zone (e.g. origin, Z1)")
    sp.add_argument("zone_id", help="Zone id returned by zones/overview (e.g. origin, Z1, or 1)")
    _add_wait_args(sp, 90.0, 12.0)

    sp = sub.add_parser("goto-dir", help="Safely advance along a relative or compass direction within known FREE space")
    g_dir = sp.add_mutually_exclusive_group(required=True)
    g_dir.add_argument("--dir", dest="direction", help="Relative (front/left/right/back/front-left/...) or compass (N/NE/E/SE/S/SW/W/NW)")
    g_dir.add_argument("--bearing", dest="bearing_deg", type=float, help="Relative bearing in degrees (+left / -right)")
    sp.add_argument("dist_m", type=float, nargs="?", default=3.0, help="Desired travel distance in meters (default: 3.0)")
    _add_wait_args(sp, 60.0, 12.0)

    sp = sub.add_parser("goto", help="Navigate to world-meter (x, y) coordinate")
    sp.add_argument("x", type=float)
    sp.add_argument("y", type=float)
    sp.add_argument("--clamp", action="store_true", help="If target is in UNKNOWN/OCC, clamp back along the ray to the farthest connected FREE center cell")
    _add_wait_args(sp, 90.0, 12.0)

    sp = sub.add_parser("explore", help="Start frontier exploration")
    _add_wait_args(sp, 60.0, 15.0)
    sp.add_argument("--stop-on-landmark", action="store_true", help="Return once semantic entity count increases")

    sp = sub.add_parser("find-goto", help="Composite skill: go directly if landmark known, else explore and switch seamlessly on discovery")
    sp.add_argument("-q", "--query", default=None, help="English landmark query")
    sp.add_argument("-a", "--affordance", default=None, help="Affordance filter (sit/mirror/portal/door/screen/interact)")
    sp.add_argument("-c", "--category", default=None, help="Category filter")
    sp.add_argument("--no-explore", action="store_true", help="Fail immediately if not yet in semantic map")
    sp.add_argument("--wait", action="store_true", help="Server-side event-driven wait with full arrival receipt")
    sp.add_argument("--timeout", type=float, default=75.0)
    sp.add_argument("--som-out", default=None, help="With --wait, save arrival 3D SoM JPEG to path")
    sp.add_argument("--ov-out", default=None, help="With --wait, save arrival overview PNG to path")
    sp.add_argument("--keep-goal", action="store_true")

    sp = sub.add_parser("follow", help="Social follow (10 Hz local loop keeping comfortable distance, facing, and corner reacquire)")
    sp.add_argument("target", nargs="?", default=None, help="Player name, P1/P2, track id, or omit for nearest")
    sp.add_argument("--stop-dist", dest="stop_dist", type=float, default=1.6, help="Social comfort stop distance in meters (default: 1.6)")
    sp.add_argument("--resume-dist", dest="resume_dist", type=float, default=None, help="Distance to resume chasing after holding (default: stop+0.6)")
    sp.add_argument("--max-lost", dest="max_lost", type=float, default=12.0, help="Seconds before emitting player_lost (default: 12)")
    sp.add_argument("--once", action="store_true", help="Approach player once, face them, then stop instead of continuous follow")
    sp.add_argument("--wait-s", dest="wait_s", type=float, default=0.0, help="0=async immediate; >0=wait for player_reached/arrived/player_lost")
    sp.add_argument("--som-out", default=None, help="With --wait-s>0, save 3D SoM JPEG to path")
    sp.add_argument("--keep-goal", action="store_true")

    sp = sub.add_parser("act", help="Unified coarse-grained high-level nav facade (goto/find_and_goto/follow/approach_player/explore/cancel)")
    sp.add_argument("intent", choices=["goto", "find_and_goto", "follow", "approach_player", "explore", "cancel"])
    sp.add_argument("--mark", default=None, help="3D SoM mark (e.g. #1)")
    sp.add_argument("--player", default=None, help="Player name, P1/P2, or id (for follow/approach_player/goto)")
    sp.add_argument("--stop-dist", dest="stop_dist", type=float, default=1.6)
    sp.add_argument("--resume-dist", dest="resume_dist", type=float, default=None)
    sp.add_argument("--max-lost", dest="max_lost", type=float, default=12.0)
    sp.add_argument("--once", action="store_true")
    sp.add_argument("--id", dest="entity_id", default=None, help="Exact entity_id")
    sp.add_argument("-q", "--query", default=None)
    sp.add_argument("-a", "--affordance", default=None)
    sp.add_argument("-c", "--category", default=None)
    sp.add_argument("--zone", default=None)
    sp.add_argument("--frontier", default=None)
    sp.add_argument("--dir", dest="direction", default=None)
    sp.add_argument("--bearing", dest="bearing_deg", type=float, default=None)
    sp.add_argument("--dist", dest="dist_m", type=float, default=3.0)
    sp.add_argument("--xy", nargs=2, type=float, metavar=("X", "Y"), default=None)
    sp.add_argument("--clamp", action="store_true")
    sp.add_argument("--no-explore", action="store_true")
    sp.add_argument("--wait-s", dest="wait_s", type=float, default=0.0, help="0=async immediate (<50ms); >0=server event wait + receipt")
    sp.add_argument("--since-rev", dest="since_rev", default=None)
    sp.add_argument("--som-out", default=None, help="Save receipt 3D SoM JPEG to path")
    sp.add_argument("--ov-out", default=None, help="Save receipt overview PNG to path")
    sp.add_argument("--keep-goal", action="store_true")

    sp = sub.add_parser("wait", help="Wait for current navigation goal to finish")
    sp.add_argument("--timeout", type=float, default=60.0)
    sp.add_argument("--poll", type=float, default=1.0)
    sp.add_argument("--stall", type=float, default=12.0)
    sp.add_argument("--blocked-s", type=float, default=4.0)
    sp.add_argument("--keep-goal", action="store_true")

    sub.add_parser("cancel", help="Cancel current navigation goal (keeps session running)")

    sp = sub.add_parser("estop", help="Emergency stop: cancel goal + stop autonomy + stop OSC movement")
    sp.add_argument("--disarm", action="store_true", help="Also disarm autonomous movement")

    sp = sub.add_parser("turn", help="Turn in place via OSC (rate in [-1, 1], ms in [50, 3000])")
    sp.add_argument("rate", type=float)
    sp.add_argument("--ms", type=int, default=600)

    sp = sub.add_parser("nudge", help="Move forward/backward/strafe via OSC (values in [-1, 1], ms in [50, 3000])")
    sp.add_argument("forward", type=float)
    sp.add_argument("--strafe", type=float, default=0.0)
    sp.add_argument("--ms", type=int, default=500)

    sp = sub.add_parser("snap", help="Save latest vision JPEG frame (use --annotate for 3D Set-of-Mark overlay)")
    sp.add_argument("--out", default=".tmp/dsh_snap.jpg")
    sp.add_argument("--overlay", action="store_true")
    sp.add_argument("--annotate", "--som", dest="annotate", action="store_true", help="Overlay 3D landmarks (#1..#k), distances, players, and clearances")
    sp.add_argument("--max-width", type=int, default=640)
    sp.add_argument("--max-age-ms", type=int, default=3000)

    sp = sub.add_parser("grid", help="Save latest 2D NavGrid PNG")
    sp.add_argument("--out", default=".tmp/dsh_grid.png")
    sp.add_argument("--layer", default="tristate")
    sp.add_argument("--annotate", action="store_true", help="Overlay 2m grid, heading arrow, walked trail, landmarks, and F1..Fk frontiers")

    sp = sub.add_parser("overview", help="Save annotated global map PNG and list matching F1..Fk frontiers (optional thumbnails)")
    sp.add_argument("--out", default=".tmp/dsh_overview.png")
    sp.add_argument("--layer", default="tristate")
    sp.add_argument("--thumbs-dir", default=None, help="Optional directory to save each frontier's nearest facing keyframe JPEG")

    sp = sub.add_parser("chat", help="Send text to VRChat chatbox")
    sp.add_argument("text")

    return p


def main(argv: list[str] | None = None) -> int:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                pass
    args = _build_parser().parse_args(argv)
    try:
        base_url, token = _resolve_endpoint(args.url, args.token, args.token_file, args.allow_remote)
    except Exception as exc:
        return _emit({"ok": False, "error": str(exc)})
    cli = NavClient(base_url, token, timeout_s=args.http_timeout)

    cmd = args.cmd
    if cmd == "health":
        h = cli.get("/health")
        if h.get("ok") is not True:
            return _emit(h)
        st = cli.get("/worldmodel/navmesh")
        return _emit({
            "ok": True,
            "pid": h.get("pid"),
            "stopping": h.get("stopping"),
            "navmesh_running": st.get("running"),
            "mode": st.get("mode"),
            "drive_block": st.get("drive_block"),
        })

    if cmd == "status":
        st = cli.get("/worldmodel/navmesh")
        return _emit(st if args.raw else _compact_status(st))

    if cmd == "landmarks":
        params = {
            "q": args.query,
            "category": args.category,
            "navigable_only": "1" if args.navigable_only else "0",
            "include_overhead": "1" if args.include_overhead else "0",
            "include_props": "0" if args.major_only else "1",
            "affordance": args.affordance,
        }
        res = cli.get("/worldmodel/navmesh/landmarks", params)
        if res.get("ok") is False:
            return _emit(res)
        return _emit(res if args.raw else _compact_landmarks(res, args.limit))

    if cmd == "coverage":
        return _emit(cli.get("/worldmodel/navmesh/coverage"))

    if cmd == "frontiers":
        return _emit(cli.get("/worldmodel/navmesh/frontiers", {"limit": max(1, min(16, int(args.limit)))}))

    if cmd == "zones":
        return _emit(cli.get("/worldmodel/navmesh/zones", {"limit": max(1, min(16, int(args.limit)))}))

    if cmd == "context":
        res = cli.get("/worldmodel/navmesh/context", {
            "q": args.query,
            "refresh": "1" if args.refresh else None,
            "history": "0" if args.no_history else "1",
            "near_m": _clamp(args.near_m, 1.0, 30.0),
        })
        if args.text and isinstance(res.get("text"), str):
            print(res["text"])
            return 0
        return _emit(res)

    def _save_embedded_images(pkt: dict[str, Any], som_out: str | None, ov_out: str | None) -> None:
        sf = pkt.get("som_frame")
        if isinstance(sf, dict):
            b64 = sf.pop("data_base64", None)
            if isinstance(b64, str) and b64 and som_out:
                raw = base64.b64decode(b64)
                op = Path(som_out).resolve()
                op.parent.mkdir(parents=True, exist_ok=True)
                op.write_bytes(raw)
                sf["path"] = str(op)
                sf["bytes"] = len(raw)
        ov = pkt.get("overview")
        if isinstance(ov, dict):
            b64 = ov.pop("png_base64", None)
            if isinstance(b64, str) and b64 and ov_out:
                raw = base64.b64decode(b64)
                op = Path(ov_out).resolve()
                op.parent.mkdir(parents=True, exist_ok=True)
                op.write_bytes(raw)
                ov["path"] = str(op)
                ov["bytes"] = len(raw)

    if cmd == "brief":
        img_mode = "both" if (args.som_out and args.ov_out) else ("som" if args.som_out else ("overview" if args.ov_out else "none"))
        res = cli.get("/worldmodel/navmesh/brief", {
            "since_static_rev": args.since_rev,
            "since_entity_seq": max(0, int(args.since_entity)),
            "since_event_seq": max(0, int(args.since_event)),
            "with_image": img_mode,
            "q": args.query,
            "refresh": "1" if args.refresh else None,
            "history": "0" if args.no_history else "1",
            "max_width": max(240, min(1280, int(args.max_width))),
        })
        _save_embedded_images(res, args.som_out, args.ov_out)
        if args.text and isinstance(res.get("prompt_text"), str):
            print(res["prompt_text"])
            return 0
        return _emit(res)

    if cmd == "events":
        ws = _clamp(float(args.wait_s), 0.0, 30.0)
        res = cli.get(
            "/worldmodel/navmesh/events",
            {"since": max(0, int(args.since)), "wait_s": ws, "kinds": args.kinds},
            timeout_s=max(args.http_timeout, ws + 10.0),
        )
        return _emit(res)

    if cmd == "find-goto":
        img_mode = "both" if (args.som_out and args.ov_out) else ("som" if args.som_out else ("overview" if args.ov_out else "none"))
        if args.wait:
            ws = _clamp(float(args.timeout), 1.0, 90.0)
            body_fg: dict[str, Any] = {
                "action": "find_and_goto",
                "query": args.query,
                "affordance": args.affordance,
                "category": args.category,
                "auto_explore": not args.no_explore,
                "wait_s": ws,
                "with_image": img_mode,
                "auto_cancel": not args.keep_goal,
            }
            res = cli.post("/worldmodel/navmesh/act", body_fg, timeout_s=max(args.http_timeout, ws + 15.0))
            if isinstance(res.get("receipt"), dict):
                _save_embedded_images(res["receipt"], args.som_out, args.ov_out)
            return _emit(res)
        return _emit(cli.post("/worldmodel/navmesh/find_and_goto", {
            "query": args.query,
            "affordance": args.affordance,
            "category": args.category,
            "auto_explore": not args.no_explore,
        }))

    if cmd == "follow":
        ws = _clamp(float(args.wait_s), 0.0, 90.0)
        if ws > 0.0:
            img_mode = "som" if args.som_out else "none"
            body_fl: dict[str, Any] = {
                "action": "approach_player" if args.once else "follow",
                "player": args.target,
                "stop_dist_m": args.stop_dist,
                "resume_dist_m": args.resume_dist,
                "max_lost_s": args.max_lost,
                "approach_once": bool(args.once),
                "wait_s": ws,
                "with_image": img_mode,
                "auto_cancel": not args.keep_goal,
            }
            res = cli.post("/worldmodel/navmesh/act", body_fl, timeout_s=max(args.http_timeout, ws + 15.0))
            if isinstance(res.get("receipt"), dict):
                _save_embedded_images(res["receipt"], args.som_out, None)
            return _emit(res)
        return _emit(cli.post("/worldmodel/navmesh/follow", {
            "target": args.target,
            "stop_dist_m": args.stop_dist,
            "resume_dist_m": args.resume_dist,
            "max_lost_s": args.max_lost,
            "approach_once": bool(args.once),
        }))

    if cmd == "act":
        img_mode = "both" if (args.som_out and args.ov_out) else ("som" if args.som_out else ("overview" if args.ov_out else "none"))
        ws = _clamp(float(args.wait_s), 0.0, 90.0)
        body_a: dict[str, Any] = {
            "action": args.intent,
            "mark": args.mark,
            "player": args.player,
            "stop_dist_m": args.stop_dist,
            "resume_dist_m": args.resume_dist,
            "max_lost_s": args.max_lost,
            "approach_once": bool(args.once),
            "entity_id": args.entity_id,
            "query": args.query,
            "affordance": args.affordance,
            "category": args.category,
            "zone": args.zone,
            "frontier": args.frontier,
            "direction": args.direction,
            "bearing_deg": args.bearing_deg,
            "dist_m": args.dist_m,
            "clamp": bool(args.clamp),
            "auto_explore": not args.no_explore,
            "wait_s": ws,
            "with_image": img_mode,
            "since_static_rev": args.since_rev,
            "auto_cancel": not args.keep_goal,
        }
        if args.xy is not None:
            body_a["x"] = _clamp(args.xy[0], -500.0, 500.0)
            body_a["y"] = _clamp(args.xy[1], -500.0, 500.0)
        res = cli.post("/worldmodel/navmesh/act", body_a, timeout_s=max(args.http_timeout, ws + 15.0))
        if isinstance(res.get("receipt"), dict):
            _save_embedded_images(res["receipt"], args.som_out, args.ov_out)
        return _emit(res)

    if cmd == "recall-kf":
        params: dict[str, Any] = {
            "id": args.entity_id,
            "q": args.query,
            "frontier": args.frontier_id,
            "zone": args.zone_id,
            "x": None if not args.xy else _clamp(args.xy[0], -500.0, 500.0),
            "y": None if not args.xy else _clamp(args.xy[1], -500.0, 500.0),
            "k": args.kf_id,
            "limit": max(1, min(12, int(args.limit))),
            "radius": _clamp(args.radius, 0.5, 50.0),
            "history": "1" if args.history else None,
            "world": args.world,
            "session": args.session,
        }
        res = cli.get("/worldmodel/navmesh/recall_kf", params)
        if args.out_dir and res.get("ok") and isinstance(res.get("keyframes"), list):
            odir = Path(args.out_dir).resolve()
            odir.mkdir(parents=True, exist_ok=True)
            for idx, item in enumerate(res["keyframes"], 1):
                turl = item.get("thumb_url")
                if not isinstance(turl, str) or not turl:
                    continue
                jpg = cli.get_bytes(turl)
                if jpg:
                    src = str(item.get("source") or "kf")
                    sid = str(item.get("session_id") or "s")
                    ki = int(item.get("k", 0))
                    tp = odir / f"{idx:02d}_{src}_{sid}_kf{ki}.jpg"
                    tp.write_bytes(jpg)
                    item["path"] = str(tp)
                    item["bytes"] = len(jpg)
        return _emit(res)

    if cmd == "start":
        body: dict[str, Any] = {
            "record": bool(args.record),
            "record_images": bool(args.record and not args.no_images),
        }
        if args.semantic:
            body["semantic"] = True
        elif args.no_semantic:
            body["semantic"] = False
        res = cli.post("/worldmodel/navmesh/start", body, timeout_s=max(20.0, args.http_timeout))
        return _emit(res if res.get("ok") is False else {"ok": True, "status": _compact_status(res)})

    if cmd == "stop-session":
        res = cli.post("/worldmodel/navmesh/stop", {}, timeout_s=max(15.0, args.http_timeout))
        return _emit(res if res.get("ok") is False else {"ok": True, "status": _compact_status(res)})

    if cmd == "arm":
        return _emit(cli.post("/autonomy/arm", {"ttl_s": _clamp(args.ttl, 5.0, 3600.0)}))

    if cmd == "disarm":
        return _emit(cli.post("/autonomy/disarm", {"reason": str(args.reason)}))

    if cmd == "goto-landmark":
        body = {"entity_id": args.entity_id} if args.entity_id else {"query": args.query}
        res = cli.post("/worldmodel/navmesh/goto_landmark", body)
        if not res.get("ok"):
            if res.get("reason") == "landmark_not_found":
                st = cli.get("/worldmodel/navmesh")
                sem = st.get("semantic") or {}
                vlm = sem.get("vlm") or {}
                if sem.get("entities") == 0:
                    res = {
                        **res,
                        "hint": "no_landmarks_available_yet",
                        "entities": 0,
                        "vlm_breaker_open": vlm.get("breaker_open"),
                        "vlm_last_error": vlm.get("last_error"),
                    }
            return _emit(res)
        if not args.wait:
            return _emit(res)
        w = _wait_loop(
            cli, timeout_s=args.timeout, poll_s=args.poll, stall_s=args.stall,
            blocked_s=args.blocked_s, auto_cancel=not args.keep_goal, expect_landmark=True,
        )
        out = {**w, "landmark": res.get("landmark"), "goal_xy_m": res.get("goal_xy_m")}
        if res.get("goal_snapped_m") is not None:
            out["goal_snapped_m"] = res.get("goal_snapped_m")
        return _emit(out)

    if cmd == "goto-frontier":
        res = cli.post("/worldmodel/navmesh/goto_frontier", {"id": str(args.frontier_id)})
        if not res.get("ok") or not args.wait:
            return _emit(res)
        w = _wait_loop(
            cli, timeout_s=args.timeout, poll_s=args.poll, stall_s=args.stall,
            blocked_s=args.blocked_s, auto_cancel=not args.keep_goal,
        )
        return _emit({**w, "frontier": res.get("frontier"), "goal_xy_m": res.get("goal_xy_m")})

    if cmd == "goto-zone":
        res = cli.post("/worldmodel/navmesh/goto_zone", {"id": str(args.zone_id)})
        if not res.get("ok") or not args.wait:
            return _emit(res)
        w = _wait_loop(
            cli, timeout_s=args.timeout, poll_s=args.poll, stall_s=args.stall,
            blocked_s=args.blocked_s, auto_cancel=not args.keep_goal,
        )
        return _emit({**w, "zone": res.get("zone"), "goal_xy_m": res.get("goal_xy_m")})

    if cmd == "goto-dir":
        body = {"dist_m": _clamp(args.dist_m, 0.35, 30.0)}
        if args.direction:
            body["direction"] = str(args.direction)
        else:
            body["bearing_deg"] = _clamp(args.bearing_deg, -360.0, 360.0)
        res = cli.post("/worldmodel/navmesh/goto_relative", body)
        if not res.get("ok") or not args.wait:
            return _emit(res)
        w = _wait_loop(
            cli, timeout_s=args.timeout, poll_s=args.poll, stall_s=args.stall,
            blocked_s=args.blocked_s, auto_cancel=not args.keep_goal,
        )
        return _emit({
            **w, "direction": res.get("direction"), "goal_xy_m": res.get("goal_xy_m"),
            "actual_dist_m": res.get("actual_dist_m"), "clamped": res.get("clamped"),
            "clamp_reason": res.get("clamp_reason"),
        })

    if cmd == "goto":
        body = {"x": _clamp(args.x, -500.0, 500.0), "y": _clamp(args.y, -500.0, 500.0)}
        if args.clamp:
            body["clamp"] = True
        res = cli.post("/worldmodel/navmesh/goto", body)
        if not res.get("ok") or not args.wait:
            return _emit(res)
        w = _wait_loop(
            cli, timeout_s=args.timeout, poll_s=args.poll, stall_s=args.stall,
            blocked_s=args.blocked_s, auto_cancel=not args.keep_goal,
        )
        if args.clamp:
            w = {**w, "clamped": res.get("clamped"), "clamp_reason": res.get("clamp_reason"), "goal_xy_m": res.get("goal_xy_m")}
        return _emit(w)

    if cmd == "explore":
        init_ents: int | None = None
        if args.wait and args.stop_on_landmark:
            pre = cli.get("/worldmodel/navmesh")
            ce = (pre.get("semantic") or {}).get("entities")
            if isinstance(ce, int):
                init_ents = ce
        res = cli.post("/worldmodel/navmesh/explore", {})
        if not res.get("ok") or not args.wait:
            return _emit(res)
        return _emit(_wait_loop(
            cli, timeout_s=args.timeout, poll_s=args.poll, stall_s=args.stall,
            blocked_s=args.blocked_s, auto_cancel=not args.keep_goal,
            stop_on_landmark=args.stop_on_landmark, initial_entities=init_ents,
        ))

    if cmd == "wait":
        return _emit(_wait_loop(
            cli, timeout_s=args.timeout, poll_s=args.poll, stall_s=args.stall,
            blocked_s=args.blocked_s, auto_cancel=not args.keep_goal,
        ))

    if cmd == "cancel":
        return _emit(cli.post("/worldmodel/navmesh/cancel", {}))

    if cmd == "estop":
        r_can = cli.post("/worldmodel/navmesh/cancel", {})
        r_aut = cli.post("/autonomy/stop", {"reason": "dsh_nav_ctl_estop"})
        r_osc = cli.post("/osc/stop_movement", {})
        out: dict[str, Any] = {"ok": True, "cancel": r_can, "autonomy_stop": r_aut, "osc_stop": r_osc}
        if args.disarm:
            out["disarm"] = cli.post("/autonomy/disarm", {"reason": "dsh_nav_ctl_estop"})
        return _emit(out)

    if cmd == "turn":
        ms = int(_clamp(float(args.ms), 50.0, 3000.0))
        return _emit(cli.post("/osc/turn", {"horizontal": _clamp(args.rate, -1.0, 1.0), "duration_ms": ms}))

    if cmd == "nudge":
        ms = int(_clamp(float(args.ms), 50.0, 3000.0))
        return _emit(cli.post("/osc/locomotion", {
            "vertical": _clamp(args.forward, -1.0, 1.0),
            "horizontal": _clamp(args.strafe, -1.0, 1.0),
            "duration_ms": ms,
        }))

    if cmd == "snap":
        if args.annotate:
            res = cli.get("/worldmodel/navmesh/som", {
                "max_width": max(240, min(1280, int(args.max_width))),
                "max_age_ms": int(_clamp(float(args.max_age_ms), 250.0, 30000.0)),
            })
        else:
            res = cli.get("/vision/frame", {
                "max_age_ms": int(_clamp(float(args.max_age_ms), 250.0, 30000.0)),
                "overlay": "1" if args.overlay else "0",
            })
        b64 = res.pop("data_base64", None)
        if not res.get("available") or not isinstance(b64, str):
            return _emit({"ok": False, **res})
        raw = base64.b64decode(b64)
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(raw)
        res["ok"] = True
        res["path"] = str(out_p)
        res["bytes"] = len(raw)
        return _emit(res)

    if cmd == "grid":
        params = {"grid": "1", "layer": str(args.layer)}
        if args.annotate:
            params["annotate"] = "1"
        res = cli.get("/worldmodel/navmesh", params)
        b64 = res.get("grid_png_base64")
        if not isinstance(b64, str) or not b64:
            return _emit({"ok": False, "error": "no_grid_available", "running": res.get("running")})
        raw = base64.b64decode(b64)
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(raw)
        return _emit({"ok": True, "path": str(out_p), "bytes": len(raw), "grid_meta": res.get("grid_meta")})

    if cmd == "overview":
        res = cli.get("/worldmodel/navmesh", {"grid": "1", "layer": str(args.layer), "annotate": "1"})
        b64 = res.get("grid_png_base64")
        if not isinstance(b64, str) or not b64:
            return _emit({"ok": False, "error": "no_grid_available", "running": res.get("running")})
        raw = base64.b64decode(b64)
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(raw)
        gm = res.get("grid_meta") or {}
        flist = list(gm.get("frontiers") or ())
        zlist = list(gm.get("zones") or ())
        mem = res.get("memory") or {}
        world_k = mem.get("world_id") or mem.get("world_key")
        sess_id = mem.get("session_id")
        if args.thumbs_dir and sess_id and not mem.get("world_id") and mem.get("world_key"):
            msum = cli.get("/worldmodel/navmesh/memory", {"sizes": "0"})
            for w in (msum.get("world_list") or ()):
                if w.get("world_key") == mem.get("world_key") and w.get("world_id"):
                    world_k = str(w["world_id"])
                    break
        thumbs: dict[str, str] = {}
        if args.thumbs_dir and world_k and sess_id:
            tdir = Path(args.thumbs_dir).resolve()
            tdir.mkdir(parents=True, exist_ok=True)
            for item in flist + zlist:
                tkf = item.get("thumb_kf")
                if tkf is None:
                    continue
                jpg = cli.get_bytes("/worldmodel/navmesh/memory/thumb", {"world": world_k, "session": sess_id, "k": int(tkf)})
                if jpg:
                    tp = tdir / f"{item['id']}_kf{int(tkf)}.jpg"
                    tp.write_bytes(jpg)
                    thumbs[str(item["id"])] = str(tp)
        lp_grid = (res.get("last_plan") or {}).get("grid") or {}
        return _emit({
            "ok": True,
            "path": str(out_p),
            "bytes": len(raw),
            "pose": res.get("pose"),
            "observed_free_m2": lp_grid.get("observed_free_m2"),
            "frontier_revision": gm.get("frontier_revision"),
            "frontiers": flist,
            "zone_revision": gm.get("zone_revision"),
            "zones": zlist,
            "thumbs": thumbs,
            "image_size": gm.get("image_size"),
        })

    if cmd == "chat":
        return _emit(cli.post("/osc/chatbox", {"text": str(args.text), "immediate": True}))

    return _emit({"ok": False, "error": f"unknown command: {cmd}"})


if __name__ == "__main__":
    raise SystemExit(main())
