# -*- coding: utf-8 -*-
"""零 API 费用：在线增量 3D 语义 OBB 建图引擎（``backend/nav_semantic.py``）四轨压测脚本。

验证项目：
1. **Track 1 — 画室 466 帧 × 3 圈（+ 第 4 圈 TTL 过期）全量流式门控压测**（共 1,864 帧）：
   模拟每圈新 ``kf_id``（防走 ``same_kf`` 捷径）、``refresh`` 补帧、20–30 s 随机异步乱序延迟、
   10% 超时回滚 ``release_ticket``、验证 VLM 派发次数在第 2/3 圈是否彻底封顶，且 TTL 过期后受 ``<=1/min`` 限速。
2. **Track 2 — 画室 16 帧真 VLM 缓存 × 3 圈流式增量 vs 离线两趟批量对照**：
   带 18–32 s 乱序返回、在线曼哈顿主轴收敛与历史框自动回正、第 2/3 圈重访抖动（±0.15 m / ±4°），
   对比实体数、歪斜数、木凳最大尺寸（防拉胖）、``rebuild_ms``、``save/load`` 一致性，以及
   ``carve_free_space`` 在真实静态帧上的误删率；输出 6 格 2D 演变图。
3. **Track 3 — 故意注入 ``+1.8 m`` 漂移 → ``update_poses()`` 回环拉回 + ``entity_id`` 稳定性检验**；
   输出 3 格漂移拉回对比图。
4. **Track 4 — 霓虹大厅 8 帧真 VLM 缓存 × 3 圈 + ``stamp_hard_hazards`` 验证**（确认曲面世界不强行曼哈顿对齐）。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.nav_grid import FREE, OCC, NavGrid
from backend.nav_semantic import IncrementalSemanticMap, SemanticConfig
from research.tools.nav_v1.replay import NavmeshRecording, RecordingFrame, make_contact_sheet
from research.tools.nav_v1.semantic_map import build_slam_grid


_CAT_COLORS = {
    "hazard_zone": (55, 65, 245),
    "soft_ground": (105, 175, 115),
    "mirror": (245, 220, 40),
    "portal": (235, 95, 215),
    "doorway": (55, 225, 110),
    "furniture": (35, 165, 255),
    "prop": (225, 230, 55),
    "decor": (250, 155, 90),
}


def _color(ent: dict[str, Any]) -> tuple[int, int, int]:
    hl = ent.get("hazard_level", "none")
    if hl == "hard":
        return _CAT_COLORS["hazard_zone"]
    if hl == "soft":
        return _CAT_COLORS["soft_ground"]
    return _CAT_COLORS.get(ent.get("category", "furniture"), (35, 165, 255))


def _render_map_panel(
    grid: NavGrid,
    entities: list[dict[str, Any]],
    title: str,
    *,
    size_px: int = 520,
    traj_xy: list[tuple[float, float]] | None = None,
    ws: float = 0.755,
) -> np.ndarray:
    g = grid.grid
    h, w = g.shape
    scale = max(2, int(size_px / max(h, w, 1)))
    img = np.full((h, w, 3), (32, 35, 42), dtype=np.uint8)
    img[g == FREE] = (210, 215, 222)
    img[g == OCC] = (38, 42, 58)
    canvas = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    def w2p(xw: float, yw: float) -> tuple[int, int]:
        r, c = grid.to_cell((xw, yw))
        return int((c + 0.5) * scale), int((r + 0.5) * scale)

    if traj_xy and len(traj_xy) >= 2:
        pts_px = np.array([w2p(x * ws, y * ws) for x, y in traj_xy], dtype=np.int32)
        cv2.polylines(canvas, [pts_px], False, (175, 145, 40), 1, cv2.LINE_AA)

    layer_ord = {"floor_patch": 0, "wall_plane": 1, "solid_obb": 2}
    for e in sorted(entities, key=lambda x: layer_ord.get(x["fit_mode"], 2)):
        col = _color(e)
        poly = np.array([w2p(x, y) for x, y in e["footprint_map_world"]], dtype=np.int32)
        alpha = 0.16 if e.get("hazard_level") == "soft" else 0.45
        ov = canvas.copy()
        cv2.fillConvexPoly(ov, poly, col)
        cv2.addWeighted(ov, alpha, canvas, 1.0 - alpha, 0, canvas)
        cv2.polylines(canvas, [poly], True, col, 1 if e.get("hazard_level") == "soft" else 2, cv2.LINE_AA)

    bar = np.full((26, canvas.shape[1], 3), (18, 22, 30), dtype=np.uint8)
    cv2.putText(bar, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (238, 244, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, canvas])


def _count_tilted(entities: list[dict[str, Any]], manh_deg: float | None) -> int:
    if manh_deg is None:
        return 0
    cnt = 0
    for e in entities:
        fp = np.asarray(e["footprint_map_world"], dtype=np.float64)
        e0, e1 = fp[1] - fp[0], fp[2] - fp[1]
        v = e0 if np.hypot(*e0) >= np.hypot(*e1) else e1
        ang = math.degrees(math.atan2(v[1], v[0])) % 90.0
        if abs(((ang - manh_deg + 45.0) % 90.0) - 45.0) > 8.0:
            cnt += 1
    return cnt


def _jitter_pose(T: np.ndarray, ws: float, dx_m: float, dy_m: float, dyaw_deg: float) -> np.ndarray:
    out = np.asarray(T, dtype=np.float64).copy()
    r = math.radians(dyaw_deg)
    Rz = np.array([[math.cos(r), -math.sin(r), 0.0], [math.sin(r), math.cos(r), 0.0], [0.0, 0.0, 1.0]])
    out[:3, :3] = Rz @ out[:3, :3]
    out[0, 3] += dx_m / ws
    out[1, 3] += dy_m / ws
    return out


def run_benchmark() -> dict[str, Any]:
    out_dir = Path(".tmp/nav_v1_semmap/inc_bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    # ------------------------------------------------------------------ 准备画室数据
    paint_rec = NavmeshRecording("navmesh_recordings/20261031_001200")
    paint_cache = json.loads(Path(".tmp/nav_v1_semmap/paint_dense/vlm_cache.json").read_text("utf-8"))
    batch_ref = json.loads(Path(".tmp/nav_v1_semmap/paint_dense/semantic_obb.json").read_text("utf-8"))
    print(f"[setup] Building Paint Studio SLAM grid ({len(paint_rec)} kfs)...", flush=True)
    paint_grid, paint_poses, paint_traj = build_slam_grid(paint_rec, step_kf=2)
    ws = paint_rec.world_scale

    # 预读全部 466 帧点云与位姿（仅 npz，不读图）供 Track 1 快速跑 4 圈
    all_kfs = list(paint_rec.kf_indices)
    all_pts: dict[int, np.ndarray] = {}
    for k in all_kfs:
        z = np.load(paint_rec.kf_dir / f"{k:06d}.npz", allow_pickle=True)
        all_pts[k] = np.asarray(z["pts"], dtype=np.float32)

    # ------------------------------------------------------------------ Track 1: 466 帧 × 4 圈流式门控压测
    print("[Track 1] Running 466-kf x 3 laps (+ TTL Lap 4 at t+600s) streaming gate test...", flush=True)
    rng = random.Random(42)
    cfg1 = SemanticConfig(
        world_scale=ws,
        default_eye_height_m=paint_rec.eye_height_m,
        min_dist_world_m=1.25,
        min_yaw_deg=35.0,
        min_novel_ratio=0.22,
        revisit_ttl_s=300.0,
        max_revisits_per_min=1.0,
        max_in_flight=6,
    )
    sm1 = IncrementalSemanticMap(cfg1, session_id="paint_track1")
    cached_frames = {int(k): paint_rec.load_frame(int(k), stereo_source="npz") for k in paint_cache.keys()}
    cached_k_list = sorted(cached_frames.keys())
    dummy_intr = cached_frames[0].intrinsics

    pending: list[tuple[float, Any, np.ndarray, list[dict[str, Any]]]] = []
    lap_stats: list[dict[str, Any]] = []
    sim_t = 0.0
    dt_kf = 0.25  # 4 Hz 关键帧（466 帧 ≈ 116 s/圈）

    for lap in range(4):
        if lap == 3:
            # 跳到 10 分钟后验证低频 TTL 复检与 <=1/min 限速
            sim_t += 600.0
            # 先把上一圈未飞完的 VLM 全部清空
            for _, tk, pts_snap, lms in sorted(pending, key=lambda x: x[0]):
                sm1.commit_vlm_result(tk, lms, pts_snap, dummy_intr, now_s=sim_t - 500.0)
            pending.clear()

        res_before = sm1.status()["reserved_total"]
        rev_before = sm1.status()["reserved_revisit"]
        rel_before = sm1.status()["released_tickets"]
        t_lap0 = time.perf_counter()

        for idx, k in enumerate(all_kfs):
            sim_t += dt_kf
            # 排出已到达的异步在途 VLM 请求（模拟 18..32 s 乱序返回 + 10% 超时回滚）
            still = []
            for due_t, tk, pts_snap, lms in pending:
                if due_t <= sim_t:
                    if rng.random() < 0.10:
                        sm1.release_ticket(tk)
                    else:
                        sm1.commit_vlm_result(tk, lms, pts_snap, dummy_intr, now_s=sim_t)
                else:
                    still.append((due_t, tk, pts_snap, lms))
            pending = still

            synth_kf = lap * 1000 + k
            is_refresh = (idx % 5 == 4)
            T = paint_poses[k]
            if lap >= 1:
                # 注入逼真重访微小位姿抖动（±0.12 m, ±3°）
                T = _jitter_pose(T, ws, rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), rng.uniform(-3.0, 3.0))
            pts = all_pts[k]
            tk = sm1.try_reserve_keyframe(synth_kf, pts, T, refresh=is_refresh, now_s=sim_t)
            if tk is not None:
                delay = rng.uniform(18.0, 32.0)
                lms = paint_cache[str(k)]["landmarks"] if str(k) in paint_cache else []
                pending.append((sim_t + delay, tk, pts.copy(), lms))

        # 本圈结束等待所有在途回包（仅统计 Lap 3 / 4）
        if lap in (0, 2, 3):
            for due_t, tk, pts_snap, lms in sorted(pending, key=lambda x: x[0]):
                sm1.commit_vlm_result(tk, lms, pts_snap, dummy_intr, now_s=max(sim_t, due_t))
            pending.clear()

        st = sm1.status()
        lap_stats.append(
            {
                "lap": lap + 1,
                "sim_t_end_s": round(sim_t, 1),
                "wall_s": round(time.perf_counter() - t_lap0, 2),
                "new_vlm_reserved": st["reserved_total"] - res_before,
                "revisit_reserved": st["reserved_revisit"] - rev_before,
                "released_timeouts": st["released_tickets"] - rel_before,
                "cov_cells": st["cov_cells"],
                "manhattan_deg": st["manhattan_deg"],
                "manhattan_refits": st["manhattan_refits"],
            }
        )
        print(f"  Lap {lap+1}: reserved={lap_stats[-1]['new_vlm_reserved']} (revisit={lap_stats[-1]['revisit_reserved']}, timeout_rel={lap_stats[-1]['released_timeouts']}) cov={st['cov_cells']} manh={st['manhattan_deg']}", flush=True)

    # 再测一次：如果 3 圈总时长压在 < 300s 内（如 60s/圈，dt=0.12s），第 2/3 圈零 TTL 过期
    cfg1b = SemanticConfig(
        world_scale=ws, default_eye_height_m=paint_rec.eye_height_m,
        revisit_ttl_s=None, max_in_flight=16,
    )
    sm1b = IncrementalSemanticMap(cfg1b, session_id="paint_track1_nottl")
    nottl_laps = []
    for lap in range(3):
        b = sm1b.status()["reserved_total"]
        for k in all_kfs:
            T = paint_poses[k] if lap == 0 else _jitter_pose(paint_poses[k], ws, rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), rng.uniform(-3.0, 3.0))
            tk = sm1b.try_reserve_keyframe(lap * 1000 + k, all_pts[k], T, now_s=lap * 100.0 + k * 0.2)
            if tk is not None:
                sm1b.commit_vlm_result(tk, [], all_pts[k], dummy_intr, now_s=lap * 100.0 + k * 0.2 + 0.1)
        nottl_laps.append(sm1b.status()["reserved_total"] - b)
    print(f"  No-TTL 3-lap (466 kf/lap) reserved per lap: {nottl_laps}", flush=True)
    report["track1_full_466kf_gate"] = {
        "laps_with_ttl300_async25s": lap_stats,
        "laps_no_ttl_sync_reserved": nottl_laps,
        "final_status": sm1.status(),
    }

    # ------------------------------------------------------------------ Track 2: 16 帧真 VLM 缓存 × 3 圈流式增量 vs 离线批量
    print("[Track 2] Running 16 real cached VLM kfs x 3 laps streaming (out-of-order + online Manhattan)...", flush=True)
    cfg2 = SemanticConfig(
        world_scale=ws,
        default_eye_height_m=paint_rec.eye_height_m,
        revisit_ttl_s=None,  # 验证无 TTL 时第 2/3 圈绝对零重复派发
        max_in_flight=16,
    )
    sm2 = IncrementalSemanticMap(cfg2, session_id="paint_track2")
    evo_panels: list[np.ndarray] = []
    lap_vlm2: list[int] = []
    t2 = 0.0
    in_flight2: list[tuple[float, Any, RecordingFrame, list[dict[str, Any]]]] = []
    # 故意打乱第 1 圈各帧的返回延迟，测试乱序 commit
    delays2 = [28.0, 19.0, 31.0, 22.0, 25.0, 18.0, 30.0, 21.0, 27.0, 20.0, 32.0, 23.0, 26.0, 19.0, 29.0, 24.0]
    committed_snap_marks = {4, 8, 12, 16}

    def _drain_until(limit_t: float) -> None:
        nonlocal in_flight2
        in_flight2.sort(key=lambda x: x[0])
        rest = []
        for due_t, tk, fr, lms in in_flight2:
            if due_t <= limit_t:
                sm2.commit_vlm_result(tk, lms, fr.pts_cam_track, fr.intrinsics, now_s=due_t)
                ck = sm2.status()["committed_kfs"]
                if ck in committed_snap_marks:
                    committed_snap_marks.remove(ck)
                    st = sm2.status()
                    ents = sm2.list_landmarks()
                    evo_panels.append(
                        _render_map_panel(
                            paint_grid, ents,
                            f"Lap1 committed={ck}/16 | ent={len(ents)} tilt={_count_tilted(ents, batch_ref['summary']['map_manhattan_deg'])} wall={st['manhattan_deg']}",
                        )
                    )
            else:
                rest.append((due_t, tk, fr, lms))
        in_flight2 = rest

    for lap in range(3):
        b = sm2.status()["reserved_total"]
        for i, k in enumerate(cached_k_list):
            t2 += 8.0
            _drain_until(t2)
            fr = cached_frames[k]
            T = paint_poses[k] if lap == 0 else _jitter_pose(paint_poses[k], ws, rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(-4.0, 4.0))
            tk = sm2.try_reserve_keyframe(
                lap * 1000 + k, fr.pts_cam_track, T, now_s=t2,
                skip_novelty_gate=(lap == 0),  # 第 1 圈强制全部 16 帧入库做 apples-to-apples 对照；第 2/3 圈开全门控
            )
            if tk is not None:
                in_flight2.append((t2 + delays2[i % len(delays2)], tk, fr, paint_cache[str(k)]["landmarks"]))
        _drain_until(t2 + 100.0)
        lap_vlm2.append(sm2.status()["reserved_total"] - b)
        if lap in (1, 2):
            ents = sm2.list_landmarks()
            evo_panels.append(
                _render_map_panel(
                    paint_grid, ents,
                    f"Lap{lap+1} end | new_vlm={lap_vlm2[-1]} ent={len(ents)} tilt={_count_tilted(ents, batch_ref['summary']['map_manhattan_deg'])}",
                )
            )

    ents_inc = sm2.list_landmarks()
    st2 = sm2.status()
    ref_manh = batch_ref["summary"]["map_manhattan_deg"]
    stools_inc = [e["size_lwh"][0] for e in ents_inc if e["canonical_family"] == "stool"]
    stools_ref = [e["size_lwh"][0] for e in batch_ref["entities"] if e["canonical_family"] == "stool"]

    # 检验 save / load 无损往返
    save_p = out_dir / "paint_inc_saved.json"
    sm2.save(save_p)
    sm2_reloaded = IncrementalSemanticMap.load(save_p, cfg2)
    ents_rel = sm2_reloaded.list_landmarks()
    reload_exact = (
        len(ents_rel) == len(ents_inc)
        and all(
            a["entity_id"] == b["entity_id"]
            and a["label"] == b["label"]
            and np.allclose(a["center_map_world"], b["center_map_world"], atol=1e-2)
            and np.allclose(a["size_lwh"], b["size_lwh"], atol=1e-2)
            for a, b in zip(ents_inc, ents_rel)
        )
    )

    # 检验 carve_free_space 在真实 100 帧静态画室上的误删率（副本上测试不污染 sm2）
    sm2_carve = IncrementalSemanticMap.load(save_p, cfg2)
    props_before = sum(1 for e in sm2_carve.list_landmarks() if e["category"] == "prop")
    carved_total = 0
    for k in all_kfs[::5]:
        carved_total += sm2_carve.carve_free_space(2000 + k, all_pts[k], paint_poses[k], dummy_intr, now_s=t2 + 500.0)
    props_after = sum(1 for e in sm2_carve.list_landmarks() if e["category"] == "prop")

    cv2.imwrite(str(out_dir / "paint_incremental_evolution.png"), make_contact_sheet(evo_panels, cols=3))
    report["track2_16kf_3lap_vs_batch"] = {
        "reserved_per_lap": lap_vlm2,
        "batch_ref": {
            "entities": batch_ref["summary"]["entities"],
            "fused": batch_ref["summary"]["multi_view_fused"],
            "manhattan_deg": ref_manh,
            "tilted_gt8": _count_tilted(batch_ref["entities"], ref_manh),
            "stool_max_len_m": round(max(stools_ref), 3) if stools_ref else 0.0,
        },
        "incremental": {
            "entities": len(ents_inc),
            "fused": st2["multi_view_fused"],
            "manhattan_deg": st2["manhattan_deg"],
            "manhattan_refits": st2["manhattan_refits"],
            "tilted_gt8": _count_tilted(ents_inc, ref_manh),
            "stool_max_len_m": round(max(stools_inc), 3) if stools_inc else 0.0,
            "rebuild_ms": st2["rebuild_ms"],
        },
        "save_load_exact": reload_exact,
        "static_carve_test": {
            "frames_checked": len(all_kfs[::5]),
            "props_before": props_before,
            "props_after": props_after,
            "obs_carved_false_positive": carved_total,
        },
        "saved_json_kb": round(save_p.stat().st_size / 1024.0, 1),
    }
    print("  Track 2:", json.dumps(report["track2_16kf_3lap_vs_batch"], ensure_ascii=False), flush=True)

    # ------------------------------------------------------------------ Track 3: +1.8m 漂移 → update_poses 回环拉回
    print("[Track 3] Running +1.8m drift injection -> update_poses() loop snapback...", flush=True)
    sm3 = IncrementalSemanticMap(SemanticConfig(world_scale=ws, default_eye_height_m=paint_rec.eye_height_m, revisit_ttl_s=None), session_id="paint_drift")
    true_poses_16 = {k: paint_poses[k] for k in cached_k_list}
    for i, k in enumerate(cached_k_list):
        fr = cached_frames[k]
        T = paint_poses[k].copy()
        if k >= 220:
            T[0, 3] += 1.8 / ws
            T[1, 3] -= 0.4 / ws
        tk = sm3.try_reserve_keyframe(k, fr.pts_cam_track, T, now_s=i * 5.0, skip_novelty_gate=True)
        if tk is not None:
            sm3.commit_vlm_result(tk, paint_cache[str(k)]["landmarks"], fr.pts_cam_track, fr.intrinsics, now_s=i * 5.0 + 1.0)
    ents_drifted = sm3.list_landmarks()
    old_eids = [e["entity_id"] for e in ents_drifted]
    upd_res = sm3.update_poses(true_poses_16)
    ents_snapped = sm3.list_landmarks()
    resolved_ok = sum(1 for eid in old_eids if sm3.resolve_entity_id(eid) is not None)
    survived_exact = sum(1 for eid in old_eids if eid in {e["entity_id"] for e in ents_snapped})
    merged_away = resolved_ok - survived_exact

    snap_panels = [
        _render_map_panel(paint_grid, ents_inc, f"Clean Incremental ({len(ents_inc)} ent)"),
        _render_map_panel(paint_grid, ents_drifted, f"Drifted +1.8m kf>=220 ({len(ents_drifted)} ent)"),
        _render_map_panel(paint_grid, ents_snapped, f"After Loop Closure ({len(ents_snapped)} ent, {upd_res.get('rebuild_ms')}ms)"),
    ]
    cv2.imwrite(str(out_dir / "paint_drift_loop_snapback.png"), make_contact_sheet(snap_panels, cols=3))
    report["track3_drift_snapback"] = {
        "entities_drifted": len(ents_drifted),
        "entities_after_loop": len(ents_snapped),
        "entities_clean_inc": len(ents_inc),
        "old_eids_total": len(old_eids),
        "survived_same_eid": survived_exact,
        "absorbed_via_merged_into": merged_away,
        "unresolved_eids": len(old_eids) - resolved_ok,
        "update_poses_result": upd_res,
    }
    print("  Track 3:", json.dumps(report["track3_drift_snapback"], ensure_ascii=False), flush=True)

    # ------------------------------------------------------------------ Track 4: 霓虹大厅 8 帧 × 3 圈 + 硬危险区刷栅格
    print("[Track 4] Running Neon Hub 8 cached VLM kfs x 3 laps + hazard stamping...", flush=True)
    nh_rec = NavmeshRecording("navmesh_recordings/20261029_060258")
    nh_cache = json.loads(Path(".tmp/nav_v1_semmap/neon_hub/vlm_cache.json").read_text("utf-8"))
    nh_grid, nh_poses, _ = build_slam_grid(nh_rec, step_kf=3)
    sm4 = IncrementalSemanticMap(SemanticConfig(world_scale=nh_rec.world_scale, default_eye_height_m=nh_rec.eye_height_m, revisit_ttl_s=None), session_id="nh")
    nh_kfs = sorted(int(k) for k in nh_cache.keys())
    nh_frames = {k: nh_rec.load_frame(k, stereo_source="npz") for k in nh_kfs}
    nh_laps = []
    for lap in range(3):
        b = sm4.status()["reserved_total"]
        for i, k in enumerate(nh_kfs):
            fr = nh_frames[k]
            T = nh_poses[k] if lap == 0 else _jitter_pose(nh_poses[k], nh_rec.world_scale, rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(-4.0, 4.0))
            tk = sm4.try_reserve_keyframe(lap * 2000 + k, fr.pts_cam_track, T, now_s=lap * 100.0 + i * 5.0, skip_novelty_gate=(lap == 0))
            if tk is not None:
                sm4.commit_vlm_result(tk, nh_cache[str(k)]["landmarks"], fr.pts_cam_track, fr.intrinsics, now_s=lap * 100.0 + i * 5.0 + 1.0)
        nh_laps.append(sm4.status()["reserved_total"] - b)
    stamped_cells = sm4.stamp_hard_hazards(nh_grid, into_grid=True)
    st4 = sm4.status()
    report["track4_neon_hub"] = {
        "reserved_per_lap": nh_laps,
        "entities": st4["entities"],
        "hard_hazards": st4["hard_hazards"],
        "manhattan_deg": st4["manhattan_deg"],
        "stamped_hazard_cells": stamped_cells,
        "rebuild_ms": st4["rebuild_ms"],
    }
    print("  Track 4:", json.dumps(report["track4_neon_hub"], ensure_ascii=False), flush=True)

    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Report saved to {out_dir / 'report.json'}", flush=True)
    return report


if __name__ == "__main__":
    run_benchmark()
