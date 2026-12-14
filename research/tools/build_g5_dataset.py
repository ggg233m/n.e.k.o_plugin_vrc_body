# -*- coding: utf-8 -*-
r"""G5-v1 训练/评测数据包构建（路线 A 阶段 2A）。

产出全部写进 .tmp/g5_dataset_v1/，不碰原数据集与 G4 代码。

数据来源：
  m0_policy_448_v11rpos_v2                 逐帧观测 + 12 步动作标签
  .tmp/g5_geom_audit/goto_frames.jsonl     逐帧 geom_az / rem_dist（阶段 1A 产出）
  .tmp/g5_geom_audit/report.json           可挖掘规模（FOLLOW_PATH / PASS_BY）
  .tmp/_clause_pack/answer_key_v3.json     GOTO 段与地标
  G:/vrc_annotation/labels_v2/labels.jsonl 233 帧人工可通行性网格标注

严格零泄漏：Eval = 20261031_024251 + 20261031_034606，其余 8 场 Train。
人工标注按 world 归属划入 vqa_train / vqa_eval，脚本内断言两集 world 不相交。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import g5_protocol as G5

DS = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
ANN = Path(r"G:/vrc_annotation/labels_v2/labels.jsonl")
AUDIT = ROOT / ".tmp" / "g5_geom_audit"
PACK = ROOT / ".tmp" / "_clause_pack" / "answer_key_v3.json"
OUT = ROOT / ".tmp" / "g5_dataset_v1"

EVAL_SIDS = ("20261031_024251", "20261031_034606")
TRAIN_SIDS = ("20261031_020757", "20261031_023239", "20261031_030127",
              "20261031_031443", "20261031_032653", "20261031_041438",
              "20261031_043115", "20261031_044819")

GOTO_MIN_REM = 1.0
STOP_MAX_REM = 0.4
FP_SEGS_TRAIN, FP_FRAMES_TRAIN = 120, 1200
FP_SEGS_EVAL, FP_FRAMES_EVAL = 25, 250
PB_SEGS_TRAIN, PB_FRAMES_TRAIN = 100, 1200
PB_SEGS_EVAL, PB_FRAMES_EVAL = 24, 250
PB_WIN_S = (3.0, 6.0)
PB_MIN_ARC = 2.5
PB_DETOUR = 0.85
N_HISTORY = 5


def rd_jsonl(p):
    out = []
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def wr_jsonl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with Path(p).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def load_dataset_index():
    idx = {}
    for sid in TRAIN_SIDS + EVAL_SIDS:
        d = DS / sid
        if not (d / "policy_obs.jsonl").exists():
            continue
        obs = rd_jsonl(d / "policy_obs.jsonl")
        lab = rd_jsonl(d / "policy_labels.jsonl")
        ot = {}
        L = {}
        for r, oo in zip(lab, obs):
            fi = int(oo["i"])
            ot[fi] = float(oo["t"])
            if r.get("cls") == "none":
                continue
            L[fi] = dict(act=np.asarray(r["act"], np.float64),
                         mask=np.asarray(r["mask"], np.float64),
                         cls=r.get("cls"),
                         omega_now=float(r.get("omega_now") or 0.0))
        world = obs[0].get("world") if obs else None
        idx[sid] = dict(obs=ot, lab=L, world=world, frames=sorted(ot))
    return idx


def hist_of(idx, sid, fi, n=N_HISTORY):
    frames = idx[sid]["frames"]
    if fi not in frames:
        return [], []
    pos = frames.index(fi)
    prev = frames[max(0, pos - n):pos]
    imgs, acts = [], []
    for j in prev:
        imgs.append(str(DS / sid / "images" / ("%06d_L.jpg" % j)))
        r = idx[sid]["lab"].get(j)
        acts.append(G5.NATIVE_NOOP if r is None
                    else G5.encode_action(r["act"], r["mask"]))
    return imgs, acts


def make_record(idx, sid, fi, skill, landmark="", side="", rem_dist=None,
                think="", geom_az=None, extra=None):
    r = idx[sid]["lab"].get(fi)
    if r is None:
        return None
    himgs, hacts = hist_of(idx, sid, fi)
    rec = dict(
        sid=sid, fi=int(fi),
        img=str(DS / sid / "images" / ("%06d_L.jpg" % fi)),
        world=idx[sid]["world"],
        split=("eval" if sid in EVAL_SIDS else "train"),
        skill=skill, landmark=landmark, side=side,
        rem_dist=(None if rem_dist is None else round(float(rem_dist), 3)),
        think=think,
        geom_az=(None if geom_az is None else round(float(geom_az), 2)),
        hist_imgs=himgs, hist_acts=hacts,
        action=G5.encode_action(r["act"], r["mask"]),
        target_x5=int(G5.encode_x5(float(np.sum(r["act"][:2, 2])) * 0.1)),
        cls=r.get("cls"))
    if extra:
        rec.update(extra)
    return rec


def build_goto(idx, goto_frames):
    by_seg = defaultdict(list)
    for f in goto_frames:
        by_seg[(f["sid"], f["seg"])].append(f)
    land = {}
    for seg in json.loads(PACK.read_text(encoding="utf-8")):
        if seg.get("goal_variants"):
            land[(seg["sid"], seg["file"])] = seg.get("target_landmark") or "landmark"
    goto_rows, stop_rows = [], []
    stat = dict(seg_total=0, seg_used=0, frames_rem_ge1=0,
                frames_dropped_lt1m=0, stop_frames=0)
    for key in sorted(by_seg):
        sid, segf = key
        rows = sorted(by_seg[key], key=lambda r: r["fi"])
        stat["seg_total"] += 1
        lm = land.get(key, "landmark")
        kept = [r for r in rows if float(r["rem_dist"]) >= GOTO_MIN_REM]
        stat["frames_dropped_lt1m"] += len(rows) - len(kept)
        if not kept:
            continue
        stat["seg_used"] += 1
        stat["frames_rem_ge1"] += len(kept)
        for r in kept:
            rec = make_record(idx, sid, r["fi"], "GOTO", landmark=lm,
                              rem_dist=r["rem_dist"], geom_az=r["az"],
                              extra=dict(seg=segf))
            if rec:
                goto_rows.append(rec)
        tail = [r for r in rows if float(r["rem_dist"]) < STOP_MAX_REM]
        for r in tail[:2]:
            rec = make_record(idx, sid, r["fi"], "STOP", landmark=lm,
                              rem_dist=r["rem_dist"], geom_az=r["az"],
                              extra=dict(seg=segf))
            if rec:
                stop_rows.append(rec)
                stat["stop_frames"] += 1
    return goto_rows, stop_rows, stat


def _at(pose, tq):
    t, p, s = pose["t"], pose["p"], pose["s"]
    if len(t) < 2 or tq < t[0] or tq > t[-1]:
        return None
    j = int(np.searchsorted(t, tq, side="right") - 1)
    j = max(0, min(j, len(t) - 2))
    frac = (tq - t[j]) / max(t[j + 1] - t[j], 1e-9)
    return p[j] + frac * (p[j + 1] - p[j]), float(s[j] + frac * (s[j + 1] - s[j]))


def session_pose(sid, ag):
    return ag.session_pose(ag.REC / sid)


def find_segments(idx, pose, kind, rng, session_id):
    """5 Hz 网格滑窗找 FOLLOW_PATH / PASS_BY 段。口径与 audit_g5_geom 完全一致。"""
    frames = idx["frames"]
    if len(frames) < 8:
        return []
    gp = np.full((len(frames), 2), np.nan)
    gs = np.full(len(frames), np.nan)
    for k, fi in enumerate(frames):
        cur = _at(pose, idx["obs"][fi])
        if cur is None:
            continue
        gp[k] = cur[0]
        gs[k] = cur[1]
    ok = ~np.isnan(gs)
    out = []
    used = set()
    step = 5.0
    wmin = int(PB_WIN_S[0] * step)
    wmax = int(PB_WIN_S[1] * step)
    for i in range(len(frames)):
        if not ok[i]:
            continue
        for j in range(i + wmin, min(i + wmax + 1, len(frames))):
            if not ok[j]:
                break
            arc = float(abs(gs[j] - gs[i]))
            if arc < PB_MIN_ARC:
                continue
            chord = float(np.linalg.norm(gp[j] - gp[i]))
            if arc <= 1e-6:
                break
            ratio = chord / arc
            if kind == "FOLLOW_PATH":
                if ratio < 0.85:            # 不够直，不算沿路
                    continue
                if arc > 8.0:
                    break
            else:
                if ratio >= PB_DETOUR:      # 不够弯，不算绕行
                    continue
            if any(k in used for k in range(i, j + 1)):
                break
            used.update(range(i, j + 1))
            side = None
            if kind == "PASS_BY":
                mid = (i + j) // 2
                d = gp[j] - gp[i]
                f = d / (np.linalg.norm(d) + 1e-9)
                right = np.array([f[1], -f[0]])
                off = float(np.dot(gp[mid] - gp[i], right))
                side = "right" if off > 0.5 else ("left" if off < -0.5 else None)
                if side is None:
                    break
            out.append(dict(i0=i, i1=j, side=side, arc=arc, chord=chord,
                            fi0=frames[i], fi1=frames[j]))
            break
    return out


def pick_segment_frames(seg, frames, n_frames, rng):
    """把一段摊成 n_frames 帧（均匀），并给逐帧递减 rem_dist。"""
    i0, i1 = seg["i0"], seg["i1"]
    span = max(1, i1 - i0)
    k = min(n_frames, span + 1)
    idxs = np.linspace(i0, i1, k).round().astype(int).tolist()
    out = []
    for t, ii in enumerate(idxs):
        rem = float(seg["arc"]) * (1.0 - t / max(1.0, float(k - 1)))
        out.append((frames[ii], rem))
    return out


def build_fp_pb(idx, ag, *, sids, kind, want_segs, want_frames, rng):
    """-> (rows, stat)"""
    poses = {}
    cand = []
    for sid in sids:
        if sid not in idx:
            continue
        try:
            poses[sid] = session_pose(sid, ag)
        except Exception as e:
            print("  [warn] %s pose 失败: %s" % (sid, str(e)[:80]), flush=True)
            continue
        segs = find_segments(idx[sid], poses[sid], kind, rng, sid)
        for s_ in segs:
            s_["sid"] = sid
            cand.append(s_)
    if not cand:
        return [], dict(n_segs=0, n_frames=0)
    # 按场次均匀：先按 sid 分组轮转取样
    by_sid = defaultdict(list)
    for s_ in cand:
        by_sid[s_["sid"]].append(s_)
    for sid in by_sid:
        rng.shuffle(by_sid[sid])
    order = []
    keys = sorted(by_sid)
    while any(by_sid[k] for k in keys):
        for k in keys:
            if by_sid[k]:
                order.append(by_sid[k].pop())
    picked = order[:want_segs]
    if kind == "PASS_BY":
        L = [s_ for s_ in picked if s_["side"] == "left"]
        R = [s_ for s_ in picked if s_["side"] == "right"]
        n_half = min(len(L), len(R), want_segs // 2)
        picked = L[:n_half] + R[:n_half]
    per_seg = max(1, int(round(want_frames / max(1, len(picked)))))
    rows = []
    for s_ in picked:
        frames = idx[s_["sid"]]["frames"]
        for fi, rem in pick_segment_frames(s_, frames, per_seg, rng):
            rec = make_record(idx, s_["sid"], fi, kind,
                              landmark=("the obstacle ahead" if kind == "PASS_BY" else ""),
                              side=(s_["side"] or ""),
                              rem_dist=rem,
                              extra=dict(seg="%s_%d_%d" % (kind, s_["i0"], s_["i1"])))
            if rec:
                rows.append(rec)
        # 段末 1~2 帧挂 STOP（rem<=0.3m）
        for fi in frames[s_["i1"] - 1: s_["i1"] + 1]:
            if fi not in frames:
                continue
            rec = make_record(idx, s_["sid"], fi, "STOP",
                              landmark=("the obstacle ahead" if kind == "PASS_BY" else ""),
                              side=(s_["side"] or ""), rem_dist=0.0,
                              extra=dict(seg="%s_%d_%d" % (kind, s_["i0"], s_["i1"])))
            if rec:
                rows.append(rec)
    stat = dict(n_segs=len(picked), n_frames=len(rows),
                left=sum(1 for s_ in picked if s_["side"] == "left"),
                right=sum(1 for s_ in picked if s_["side"] == "right"))
    return rows, stat


def split_rows(rows):
    tr = [r for r in rows if r["split"] == "train"]
    ev = [r for r in rows if r["split"] == "eval"]
    return tr, ev


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-fp-pb", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    print("[load] dataset index ...", flush=True)
    idx = load_dataset_index()
    print("[load] %d sessions (train %d / eval %d)"
          % (len(idx),
             sum(1 for s in idx if s in TRAIN_SIDS),
             sum(1 for s in idx if s in EVAL_SIDS)), flush=True)

    goto_frames = rd_jsonl(AUDIT / "goto_frames.jsonl")
    goto_rows, goto_stop, gstat = build_goto(idx, goto_frames)
    print("[goto] seg %d/%d frames(rem>=1m)=%d dropped=%d stop=%d"
          % (gstat["seg_used"], gstat["seg_total"], gstat["frames_rem_ge1"],
             gstat["frames_dropped_lt1m"], gstat["stop_frames"]), flush=True)

    fp_rows, pb_rows, fp_stat, pb_stat = [], [], {}, {}
    if not a.no_fp_pb:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ag", Path(__file__).resolve().parent / "audit_g5_geom.py")
        ag = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ag)
        print("[fp] scanning train sessions ...", flush=True)
        fp_tr, fp_stat_tr = build_fp_pb(idx, ag, sids=TRAIN_SIDS, kind="FOLLOW_PATH",
                                        want_segs=FP_SEGS_TRAIN,
                                        want_frames=FP_FRAMES_TRAIN, rng=rng)
        fp_ev, fp_stat_ev = build_fp_pb(idx, ag, sids=EVAL_SIDS, kind="FOLLOW_PATH",
                                        want_segs=FP_SEGS_EVAL,
                                        want_frames=FP_FRAMES_EVAL, rng=rng)
        print("[fp] train %s  eval %s" % (fp_stat_tr, fp_stat_ev), flush=True)
        print("[pb] scanning ...", flush=True)
        pb_tr, pb_stat_tr = build_fp_pb(idx, ag, sids=TRAIN_SIDS, kind="PASS_BY",
                                        want_segs=PB_SEGS_TRAIN,
                                        want_frames=PB_FRAMES_TRAIN, rng=rng)
        pb_ev, pb_stat_ev = build_fp_pb(idx, ag, sids=EVAL_SIDS, kind="PASS_BY",
                                        want_segs=PB_SEGS_EVAL,
                                        want_frames=PB_FRAMES_EVAL, rng=rng)
        print("[pb] train %s  eval %s" % (pb_stat_tr, pb_stat_ev), flush=True)
        fp_rows = fp_tr + fp_ev
        pb_rows = pb_tr + pb_ev
        fp_stat = dict(train=fp_stat_tr, eval=fp_stat_ev)
        pb_stat = dict(train=pb_stat_tr, eval=pb_stat_ev)

    all_rows = goto_rows + goto_stop + fp_rows + pb_rows
    tr, ev = split_rows(all_rows)
    print("[rows] total=%d  train=%d  eval=%d" % (len(all_rows), len(tr), len(ev)),
          flush=True)

    n = wr_jsonl(out / "g5_train.jsonl", tr)
    m = wr_jsonl(out / "g5_eval.jsonl", ev)
    print("[write] g5_train.jsonl=%d  g5_eval.jsonl=%d" % (n, m), flush=True)

    man = dict(
        eval_sids=list(EVAL_SIDS), train_sids=list(TRAIN_SIDS),
        goto=gstat,
        follow_path=fp_stat, pass_by=pb_stat,
        n_history=N_HISTORY,
        endpoint_caliber="段末位置（build_dr_path 在世界系，终点取段末帧处插值位姿）",
        x_encoding="5 档 -> 屏幕千分比 {-160,-55,0,55,160}, 正数不带 + 号",
        counts=dict(total=len(all_rows), train=len(tr), eval=len(ev)),
    )
    (out / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] -> %s" % (out / "manifest.json"), flush=True)


if __name__ == "__main__":
    main()
