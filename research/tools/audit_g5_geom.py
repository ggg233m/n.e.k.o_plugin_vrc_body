# -*- coding: utf-8 -*-
r"""G5 阶段 1A：几何真值审计 + 三类任务板数据盘点（2026-12-10）。

**只读数据，不改数据集布丁**。输出 .tmp/g5_geom_audit/report.json。

做什么：
  1. 位姿源核查：HMD 四元数（有朝向、无位置）+ OSC 速度（有位移、机体系）
     -> 复用 build_policy_dataset.build_dr_path 重建 DR 世界轨迹；
     统计 10 场覆盖率、速度空缺、跳变比例。
  2. GOTO 203 段（4918 帧）逐帧几何 az / rem_dist，两种终点口径，
     并做**强制符号自检**（az<0 -> omega<0，az>0 -> omega>0）。
  3. 82 个 eval onset 帧：az 覆盖率、|az| 分位、sign(X) 与 sign(az) 一致率
     （全量 / |az|>=10 / |az|>=20，并按 turn_in_place 与移动转向拆开）。
  4. 全量 10 场 ~23k 帧：FOLLOW_PATH / PASS_BY 可挖掘规模（train/eval 分开）。

用法::

    .venv_xpu\Scripts\python.exe research\tools\audit_g5_geom.py
    .venv_xpu\Scripts\python.exe research\tools\audit_g5_geom.py --sessions 20261031_024251
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_policy_dataset as B  # noqa: E402  只读复用，不修改

DS = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
REC = Path(r"G:/vrc_recording")
PACK = ROOT / ".tmp" / "_clause_pack" / "answer_key_v3.json"
SPLIT = ROOT / ".tmp" / "_split_goto_v3.npz"
OUT = ROOT / ".tmp" / "g5_geom_audit" / "report.json"

# 跳变判定：单步位移 >1.2 m 且 dt 内隐含速度 > 6 m/s（跑速上限 4 m/s）
JUMP_DISP_M = 1.2
JUMP_SPEED = 6.0
# FOLLOW_PATH 口径
FP_MIN_M, FP_MAX_M = 3.0, 8.0
FP_STRAIGHT = 0.85          # chord / arc >= 0.85 视为"基本直走"
# PASS_BY 口径
PB_WIN_S = (3.0, 6.0)
PB_MIN_ARC = 2.5
PB_DETOUR = 0.85            # chord / arc < 0.85 视为绕行


def pct(a, b):
    return (100.0 * a / b) if b else float("nan")


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def fnum(p):
    m = re.search(r"(\d+)_L\.jpg$", str(p))
    return int(m.group(1)) if m else None


def sid_of(p):
    m = re.search(r"m0_policy_448_v11rpos_v2[\\/]([0-9_]+)[\\/]", str(p))
    return m.group(1) if m else None


# ------------------------------------------------------------------ 位姿
def session_pose(sess: Path):
    """-> dict(t, p, s, yaw_t, yaw, fwd_t, fwd, stats)"""
    st = B.load_streams(sess)
    st["fwd"] = B.hmd_forward(st["quat"])
    yaw = np.unwrap(B.yaw_from_quat(st["quat"]))
    path = B.build_dr_path(st)
    t, p, s = path["t"], path["p"], path["s"]
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    dt = np.diff(t)
    spd = np.where(dt > 1e-9, seg / np.maximum(dt, 1e-9), 0.0)
    jump = (seg > JUMP_DISP_M) & (spd > JUMP_SPEED)
    speed = np.hypot(st["vx_m"], st["vz_m"])
    stats = dict(
        n_path=int(len(t)),
        dur_s=float(t[-1] - t[0]),
        arc_m=float(s[-1]),
        n_jump=int(jump.sum()),
        jump_ratio=pct(int(jump.sum()), len(seg)),
        max_step_m=float(seg.max()) if len(seg) else 0.0,
        speed_p50=float(np.median(speed)) if len(speed) else 0.0,
        speed_p90=float(np.percentile(speed, 90)) if len(speed) else 0.0,
        moving_ratio=pct(int((speed > 0.1).sum()), len(speed)),
        n_hmd=int(len(st["h_t"])),
        hmd_pos_constant=True,   # 实测 position_xyz 恒为 (0,1.5,0)
        n_osc_merged=int(len(t)),
    )
    return dict(t=t, p=p, s=s, yaw_t=st["h_t"], yaw=yaw,
                fwd_t=st["h_t"], fwd=st["fwd"], stats=stats)


def at(path_pose, tq):
    """时间插值 -> (p(2,), s, fwd(2,))"""
    t, p, s = path_pose["t"], path_pose["p"], path_pose["s"]
    if len(t) < 2 or tq < t[0] or tq > t[-1]:
        return None
    j = int(np.searchsorted(t, tq, side="right") - 1)
    j = max(0, min(j, len(t) - 2))
    frac = (tq - t[j]) / max(t[j + 1] - t[j], 1e-9)
    pos = p[j] + frac * (p[j + 1] - p[j])
    sc = float(s[j] + frac * (s[j + 1] - s[j]))
    ht, fw = path_pose["fwd_t"], path_pose["fwd"]
    k = int(np.searchsorted(ht, tq, side="right") - 1)
    k = max(0, min(k, len(ht) - 1))
    return pos, sc, fw[k]


def az_of(pos, fwd, target):
    """世界系 -> 相对方位角（度，右正）。"""
    d = np.asarray(target, float) - np.asarray(pos, float)
    fx, fz = float(fwd[0]), float(fwd[1])
    n = float(np.hypot(fx, fz)) or 1.0
    fx, fz = fx / n, fz / n
    dx, dz = float(d[0]), float(d[1])
    fcomp = dx * fx + dz * fz          # 前向分量
    rcomp = dx * fz - dz * fx          # 右向分量（右 = (fz, -fx)）
    return float(np.degrees(np.arctan2(rcomp, fcomp)))


# ------------------------------------------------------------------ 数据索引
def load_obs(sid):
    """-> ({frame_i: t}, [sorted frame_i])

    policy_obs.jsonl 里的 split 字段是逐帧的 val 标记（每场末 20% 标 val），
    不是 GOTO 的 session 划分。所以这里不返回 split，
    session 归属统一由 GOTO split 决定（见 main 里的 eval_sids）。
    """
    rows = B.read_jsonl(DS / sid / "policy_obs.jsonl")
    m = {int(r["i"]): float(r["t"]) for r in rows}
    return m, sorted(m)


def load_labels(sid):
    """-> {frame_i: (omega, X5, W)}"""
    rows = B.read_jsonl(DS / sid / "policy_labels.jsonl")
    obs = B.read_jsonl(DS / sid / "policy_obs.jsonl")
    out = {}
    for r, o in zip(rows, obs):
        if r.get("cls") == "none":
            continue
        act = np.asarray(r["act"], np.float64)
        mask = np.asarray(r["mask"], np.float64)
        om = act[:2, 2]
        valid = mask[:2] > 0
        omega = float(np.sum(om[valid]) / max(int(valid.sum()), 1)) if valid.any() else 0.0
        out[int(o["i"])] = omega
    return out


# ------------------------------------------------------------------ 1A.2 GOTO
def audit_goto(sessions, pose_map, obs_map, lab_map):
    segs = json.loads(PACK.read_text(encoding="utf-8"))
    valid = [s for s in segs if s.get("goal_variants")]

    frames = []          # 每帧一条
    seg_rows = []
    miss = 0
    for seg in valid:
        sid = seg["sid"]
        if sid not in pose_map:
            miss += 1
            continue
        pose = pose_map[sid]
        obsm = obs_map[sid]
        rows = []
        for c in seg.get("clauses", []):
            for k, im in enumerate(c.get("imgs", [])):
                fi = fnum(im)
                if fi is None or fi not in obsm:
                    continue
                rows.append(dict(fi=fi, kind=c.get("kind"), X=int(c["X"][k]),
                                 W=int(c["W"][k]), deg=float(c.get("deg", 0.0))))
        if not rows:
            continue
        rows.sort(key=lambda r: r["fi"])
        t_end = obsm[rows[-1]["fi"]]
        end = at(pose, t_end)
        if end is None:
            miss += 1
            continue
        end_pos, end_s, end_fwd = end
        # 口径 B：段末再沿末帧朝向前推 1.0 m
        f = np.asarray(end_fwd, float)
        n = float(np.hypot(*f)) or 1.0
        end_pos_b = end_pos + (f / n) * 1.0

        seg_az_a, seg_az_b, seg_rem, seg_arc = [], [], [], []
        for r in rows:
            tq = obsm[r["fi"]]
            cur = at(pose, tq)
            if cur is None:
                continue
            pos, sc, fwd = cur
            a = az_of(pos, fwd, end_pos)
            b = az_of(pos, fwd, end_pos_b)
            rem = float(np.linalg.norm(end_pos - pos))
            arc = float(max(end_s - sc, 0.0))
            seg_az_a.append(a); seg_az_b.append(b); seg_rem.append(rem); seg_arc.append(arc)
            frames.append(dict(
                sid=sid, fi=r["fi"], seg=seg["file"], kind=r["kind"], X=r["X"],
                deg_seg=r["deg"], az=round(a, 2), az_b=round(b, 2),
                rem_dist=round(rem, 3), rem_arc=round(arc, 3),
                omega=round(float(lab_map[sid].get(r["fi"], 0.0)), 4)))
        if seg_az_a:
            seg_rows.append(dict(
                sid=sid, seg=seg["file"], landmark=seg.get("target_landmark"),
                n_frames=len(seg_az_a),
                az_abs_med=float(np.median(np.abs(seg_az_a))),
                az_abs_max=float(np.max(np.abs(seg_az_a))),
                rem_first=round(seg_rem[0], 2), rem_last=round(seg_rem[-1], 2),
                arc_first=round(seg_arc[0], 2),
                az_b_abs_med=float(np.median(np.abs(seg_az_b)))))

    # ---- 符号自检：只用 |az|>=THR 的帧 ----
    def sign_check(thr):
        sub = [f for f in frames if abs(f["az"]) >= thr]
        om = np.array([f["omega"] for f in sub])
        az = np.array([f["az"] for f in sub])
        neg = om[az < 0]
        pos = om[az > 0]
        # 某一侧没有样本时，只校验有样本的那一侧（单场抽样常见，别把"没样本"算成失败）
        ok_neg = bool(neg.mean() < 0) if len(neg) else None
        ok_pos = bool(pos.mean() > 0) if len(pos) else None
        sides = [v for v in (ok_neg, ok_pos) if v is not None]
        passed = bool(sides) and all(sides)
        return dict(
            thr=thr, n=len(sub),
            n_neg_az=int((az < 0).sum()), n_pos_az=int((az > 0).sum()),
            mean_omega_when_az_neg=float(neg.mean()) if len(neg) else float("nan"),
            mean_omega_when_az_pos=float(pos.mean()) if len(pos) else float("nan"),
            frac_omega_neg_when_az_neg=pct(int((neg < 0).sum()), len(neg)),
            frac_omega_pos_when_az_pos=pct(int((pos > 0).sum()), len(pos)),
            ok_neg_side=ok_neg, ok_pos_side=ok_pos,
            pass_=bool(passed))

    checks = [sign_check(t) for t in (5.0, 15.0, 30.0)]
    # 同时与 5 档 X 符号对一次（X>0 = 右转 = az>0）
    xs = np.array([f["X"] for f in frames]); azs = np.array([f["az"] for f in frames])
    nz = np.abs(azs) >= 15.0
    x_agree = pct(int((np.sign(xs[nz]) == np.sign(azs[nz])).sum()), int(nz.sum()))

    cover = pct(len(frames), sum(len(c["imgs"]) for s in valid for c in s.get("clauses", [])))
    az_abs = np.abs([f["az"] for f in frames])
    return dict(
        n_segments=len(valid), n_frames=len(frames),
        frame_coverage_pct=cover, n_missing_segments=miss,
        az_abs_pct=dict(p25=float(np.percentile(az_abs, 25)), p50=float(np.percentile(az_abs, 50)),
                        p75=float(np.percentile(az_abs, 75)), p90=float(np.percentile(az_abs, 90))),
        rem_dist_pct=dict(p25=float(np.percentile([f["rem_dist"] for f in frames], 25)),
                          p50=float(np.percentile([f["rem_dist"] for f in frames], 50)),
                          p75=float(np.percentile([f["rem_dist"] for f in frames], 75))),
        endpoint_B_shift_deg=float(np.median([abs(r["az_b_abs_med"] - r["az_abs_med"]) for r in seg_rows])),
        sign_selfcheck=checks,
        sign_selfcheck_pass=all(c["pass_"] for c in checks),
        x_vs_az_sign_agree_pct=float(x_agree),
        segments=seg_rows,
        frames=frames)


# ------------------------------------------------------------------ 1A.3 onset
def audit_onset(pose_map, obs_map, lab_map, pack_frames):
    ev = [int(x) for x in np.load(SPLIT)["eval"]]
    ev_sids = sorted({pack_frames[i]["sid"] for i in range(len(pack_frames)) if i in set(ev)}) \
        if len(ev) < len(pack_frames) else None
    # 直接由 GOTO 帧推出 onset（与 .tmp/_eval_*.json 同口径）
    by = defaultdict(list)
    for f in pack_frames:
        by[f["sid"]].append(f)
    onsets = []
    for sid, rows in by.items():
        rows.sort(key=lambda r: r["fi"])
        for k in range(1, len(rows)):
            if rows[k - 1]["X"] == 0 and rows[k]["X"] != 0:
                onsets.append(dict(sid=sid, fi=rows[k]["fi"], X=rows[k]["X"],
                                   kind=rows[k]["kind"], az=rows[k]["az"],
                                   rem=rows[k]["rem_dist"], seg=rows[k]["seg"]))
    # 只保留 eval session 的 onset
    eval_sids = set()
    for sid, rows in by.items():
        n = len(rows)
        if n in (357, 749):      # 实测两个 eval session 的 GOTO 帧数
            eval_sids.add(sid)
    if not eval_sids:
        eval_sids = set(by)
    ev_on = [o for o in onsets if o["sid"] in eval_sids]

    def agree(rows):
        if not rows:
            return dict(n=0)
        k = sum(1 for r in rows if np.sign(r["X"]) == np.sign(r["az"]))
        return dict(n=len(rows), agree=k, pct=pct(k, len(rows)))

    # ⚠️ 核心口径修正（2026-12-10 实测）：
    #   turn_in_place 帧的人**已经站在段末**（rem_dist≈0），到段末的 az 恒为 0，
    #   几何 az 在这族帧上**天然退化**，不能用来判"该不该转"。
    #   所以一致率必须拆成两族报，且必须排除 rem_dist 极小的退化帧。
    tip = [r for r in ev_on if (r["kind"] or "").startswith("turn_")]
    mov = [r for r in ev_on if r["kind"] in ("left", "right")]
    rem_min = lambda rows, m: [r for r in rows if r["rem"] >= m]
    nz = lambda rows: [r for r in rows if abs(r["az"]) > 0.5]
    a10 = [r for r in ev_on if abs(r["az"]) >= 10]
    a20 = [r for r in ev_on if abs(r["az"]) >= 20]
    meaningful = rem_min(ev_on, 1.0)          # 真的要"走过去"的帧
    return dict(
        eval_sids=sorted(eval_sids), n_onset=len(ev_on),
        # 退化帧统计：站在段末 / 已在目标点
        degenerate=dict(rem_lt_0p3=pct(sum(1 for r in ev_on if r["rem"] < 0.3), len(ev_on)),
                        rem_lt_1p0=pct(sum(1 for r in ev_on if r["rem"] < 1.0), len(ev_on)),
                        n_rem_lt_1p0=sum(1 for r in ev_on if r["rem"] < 1.0)),
        az_coverage_pct=pct(len(nz(ev_on)), len(ev_on)),
        az_abs_pct=dict(p25=float(np.percentile([abs(r["az"]) for r in ev_on], 25)),
                        p50=float(np.percentile([abs(r["az"]) for r in ev_on], 50)),
                        p75=float(np.percentile([abs(r["az"]) for r in ev_on], 75))) if ev_on else {},
        all_=agree(ev_on), ge10=agree(a10), ge20=agree(a20),
        turn_in_place=agree(tip), move_turn=agree(mov),
        turn_in_place_ge10=agree([r for r in tip if abs(r["az"]) >= 10]),
        move_turn_ge10=agree([r for r in mov if abs(r["az"]) >= 10]),
        # ⭐ 推荐口径：rem>=1m 的"真移动"onset
        rem_ge1p0=agree(meaningful),
        rem_ge1p0_ge10=agree([r for r in meaningful if abs(r["az"]) >= 10]),
        move_turn_rem_ge1p0=agree([r for r in mov if r["rem"] >= 1.0]),
        rows=ev_on)


# ------------------------------------------------------------------ 1A.4 可挖掘规模
def windows(pose, obs, split):
    """在 5 Hz 观测网格上滑窗，产出 FOLLOW_PATH / PASS_BY 计数。"""
    fp_seg = fp_frames = 0
    pb_seg = pb_frames = 0
    pb_left = pb_right = 0
    t, p, s = pose["t"], pose["p"], pose["s"]
    obs_t = np.array([obs[i] for i in sorted(obs)], float)
    if len(obs_t) < 8:
        return dict(split=split, fp_segments=0, fp_frames=0, pb_segments=0, pb_frames=0,
                    pb_left=0, pb_right=0)
    # 预先插值出 5 Hz 网格上的位置
    grid_p = np.full((len(obs_t), 2), np.nan)
    grid_s = np.full(len(obs_t), np.nan)
    for n_, tq in enumerate(obs_t):
        cur = at(pose, tq)
        if cur is None:
            continue
        grid_p[n_] = cur[0]
        grid_s[n_] = cur[1]
    ok = ~np.isnan(grid_s)

    def arc(i, j, arr_s):
        return float(abs(arr_s[j] - arr_s[i]))

    def chord(i, j, arr_p):
        return float(np.linalg.norm(arr_p[j] - arr_p[i]))

    # FOLLOW_PATH：3~8 m 直线窗（5 Hz 下 3-8m 约 1-3 s，按位移找）
    used = set()
    for i in range(len(obs_t)):
        if not ok[i]:
            continue
        for j in range(i + 2, min(i + 25, len(obs_t))):
            if not ok[j]:
                break
            c = chord(i, j, grid_p); a_ = arc(i, j, grid_s)
            if c < FP_MIN_M:
                continue
            if c > FP_MAX_M:
                break
            if a_ <= 1e-6 or c / a_ < FP_STRAIGHT:
                continue
            if any(k in used for k in range(i, j + 1)):
                break
            fp_seg += 1
            used.update(range(i, j + 1))
            fp_frames += (j - i + 1)
            break
    # PASS_BY：3~6 s 窗，弧长 >=2.5 m，chord/arc < 0.85
    used2 = set()
    step = 5.0
    wmin = int(PB_WIN_S[0] * 5); wmax = int(PB_WIN_S[1] * 5)
    for i in range(len(obs_t)):
        if not ok[i]:
            continue
        for j in range(i + wmin, min(i + wmax + 1, len(obs_t))):
            if not ok[j]:
                break
            a_ = arc(i, j, grid_s)
            if a_ < PB_MIN_ARC:
                continue
            c = chord(i, j, grid_p)
            if a_ <= 1e-6 or c / a_ >= PB_DETOUR:
                continue
            if any(k in used2 for k in range(i, j + 1)):
                break
            pb_seg += 1
            used2.update(range(i, j + 1))
            pb_frames += (j - i + 1)
            # 左右绕判定：中点相对起终连线的横向偏移（右正）
            mid = (i + j) // 2
            d = grid_p[j] - grid_p[i]
            f = d / (np.linalg.norm(d) + 1e-9)
            right = np.array([f[1], -f[0]])
            off = float(np.dot(grid_p[mid] - grid_p[i], right))
            if off > 0.5:
                pb_right += 1
            elif off < -0.5:
                pb_left += 1
            break
    return dict(split=split, fp_segments=fp_seg, fp_frames=fp_frames,
                pb_segments=pb_seg, pb_frames=pb_frames, pb_left=pb_left, pb_right=pb_right)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--sessions", default="")
    ap.add_argument("--skip-window", action="store_true")
    a = ap.parse_args(argv)

    sids = [p.name for p in sorted(DS.iterdir())
            if p.is_dir() and (p / "policy_obs.jsonl").exists()]
    if a.sessions:
        keep = set(a.sessions.split(","))
        sids = [s for s in sids if s in keep]

    rep = dict(meta=dict(sessions=sids, dataset=str(DS), pack=str(PACK),
                         started=time.strftime("%Y-%m-%dT%H:%M:%S"),
                         jump_criteria=dict(disp_m=JUMP_DISP_M, speed_mps=JUMP_SPEED),
                         fp_criteria=dict(min_m=FP_MIN_M, max_m=FP_MAX_M, straight=FP_STRAIGHT),
                         pb_criteria=dict(win_s=PB_WIN_S, min_arc_m=PB_MIN_ARC, detour=PB_DETOUR)))

    # ---------- 1A.1 位姿源 ----------
    pose_map, obs_map, lab_map, split_of = {}, {}, {}, {}
    per_session = {}
    t0 = time.time()
    for sid in sids:
        try:
            pose = session_pose(REC / sid)
        except Exception as e:  # noqa: BLE001
            per_session[sid] = dict(error=repr(e)[:160])
            continue
        pose_map[sid] = pose
        obs_map[sid], idx = load_obs(sid)
        split_of[sid] = None      # 稍后由 GOTO session 划分统一填充
        try:
            lab_map[sid] = load_labels(sid)
        except Exception:  # noqa: BLE001
            lab_map[sid] = {}
        # 覆盖率：policy_obs 的 t 落在 DR 时间范围内且非 NaN
        ts = np.array([obs_map[sid][i] for i in idx], float)
        cov = int(((ts >= pose["t"][0]) & (ts <= pose["t"][-1])).sum())
        per_session[sid] = dict(n_obs=len(idx), n_obs_in_path=cov,
                                obs_coverage_pct=pct(cov, len(idx)), **pose["stats"])
        print("[pose] %s %.1fs  arc=%.1fm jumps=%d cov=%.0f%%"
              % (sid, time.time() - t0, pose["stats"]["arc_m"],
                 pose["stats"]["n_jump"], per_session[sid]["obs_coverage_pct"]), flush=True)

    rep["pose"] = dict(per_session=per_session,
                       hmd_has_position=False,
                       hmd_position_note="hmd_frames.jsonl 的 position_xyz 实测恒为 (0,1.5,0)，"
                                         "因此世界系位置只能由 OSC 速度 + HMD 朝向 DR 重建",
                       yaw_source="HMD rotation_xyzw -> build_policy_dataset.yaw_from_quat (右正)",
                       total_obs=sum(v.get("n_obs", 0) for v in per_session.values()),
                       total_obs_in_path=sum(v.get("n_obs_in_path", 0) for v in per_session.values()))

    # ---------- 1A.2 GOTO 几何 ----------
    print("[goto] computing az / rem_dist ...", flush=True)
    goto = audit_goto(sids, pose_map, obs_map, lab_map)
    pack_frames = goto.pop("frames")
    rep["goto"] = goto
    # 逐帧明细单独落 JSONL：阶段 2 构造蒸馏集时直接当几何锚用，不塞进 report
    side = Path(a.out).parent / "goto_frames.jsonl"
    with side.open("w", encoding="utf-8") as f:
        for fr_ in pack_frames:
            f.write(json.dumps(fr_, ensure_ascii=False) + "\n")
    rep["goto"]["per_frame_file"] = str(side)
    rep["goto"]["per_frame_rows"] = len(pack_frames)
    print("[goto] %d segs / %d frames  sign_pass=%s  X-az agree=%.1f%%"
          % (goto["n_segments"], goto["n_frames"], goto["sign_selfcheck_pass"],
             goto["x_vs_az_sign_agree_pct"]), flush=True)

    # ---------- 1A.3 onset ----------
    print("[onset] ...", flush=True)
    rep["onset"] = audit_onset(pose_map, obs_map, lab_map, pack_frames)
    print("[onset] n=%d  all=%.0f%%  |az|>=10: %.0f%%  |az|>=20: %.0f%%"
          % (rep["onset"]["n_onset"], rep["onset"]["all_"]["pct"],
             rep["onset"]["ge10"]["pct"], rep["onset"]["ge20"]["pct"]), flush=True)

    # ---------- session 划分（以 GOTO split 为准）----------
    # GOTO split 按 session 划分，eval 集全部是 GOTO 帧，故
    # 「两场 GOTO 帧数之和 == len(split[eval])」的两人组就是 eval session。
    ev_n = int(len(np.load(SPLIT)["eval"]))
    goto_n = {s: sum(1 for f in pack_frames if f["sid"] == s) for s in pose_map}
    eval_sids = set()
    cand = sorted(goto_n, key=lambda s: goto_n[s])
    for ii in range(len(cand)):
        for jj in range(ii + 1, len(cand)):
            if goto_n[cand[ii]] + goto_n[cand[jj]] == ev_n:
                eval_sids = {cand[ii], cand[jj]}
                break
        if eval_sids:
            break
    for sid in split_of:
        split_of[sid] = "eval" if sid in eval_sids else "train"
    rep["split"] = dict(eval_sids=sorted(eval_sids), rule="GOTO split by session",
                        goto_frames_per_session=goto_n,
                        note="policy_obs.jsonl 的 split 是逐帧 val 标记（末 20%），与本划分不同")

    # ---------- 1A.4 可挖掘规模 ----------
    if not a.skip_window:
        print("[windows] FOLLOW_PATH / PASS_BY ...", flush=True)
        rows = []
        for sid in sids:
            if sid not in pose_map:
                continue
            r = windows(pose_map[sid], obs_map[sid], split_of[sid])
            r["sid"] = sid
            rows.append(r)
            print("  %s %-6s fp=%d pb=%d" % (sid, r["split"], r["fp_segments"], r["pb_segments"]),
                  flush=True)
        agg = {}
        for sp in ("train", "eval"):
            sub = [r for r in rows if r["split"] == sp]
            agg[sp] = dict(
                sessions=len(sub),
                fp_segments=sum(r["fp_segments"] for r in sub),
                fp_frames=sum(r["fp_frames"] for r in sub),
                pb_segments=sum(r["pb_segments"] for r in sub),
                pb_frames=sum(r["pb_frames"] for r in sub),
                pb_left=sum(r["pb_left"] for r in sub),
                pb_right=sum(r["pb_right"] for r in sub))
        rep["minable"] = dict(per_session=rows, agg=agg)

    rep["meta"]["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] -> %s (%.0fs)" % (out, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
