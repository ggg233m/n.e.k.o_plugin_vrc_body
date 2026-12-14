# -*- coding: utf-8 -*-
r"""阶段 2 种子帧清单：82 个 onset + 30 个 PASS_BY（2026-12-10）。

只读数据，把「要送去 VLM 盲测的帧」抽出来，写成清单供子代理标注用。
**绝不把几何 az / 人类 X 写进清单**（盲测纪律）。

用法::

    .venv_xpu\Scripts\python.exe research\tools\g5_seed_frames.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

DS = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
OUT_DIR = ROOT / ".tmp" / "g5_vlm_seed"

PB_WIN_S = (3.0, 6.0)
PB_MIN_ARC = 2.5
PB_DETOUR = 0.85
PB_SAMPLE_AFTER_S = 1.25     # 进入绕行后 1.0~1.5 s 取中点


def load_audit():
    spec = importlib.util.spec_from_file_location(
        "ag", Path(__file__).resolve().parent / "audit_g5_geom.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fno_of(p):
    m = re.search(r"(\d+)_L\.jpg$", str(p))
    return int(m.group(1)) if m else None


def _goto_frames():
    """读审计产出的逐帧几何明细（.tmp/g5_geom_audit/goto_frames.jsonl）。"""
    p = ROOT / ".tmp" / "g5_geom_audit" / "goto_frames.jsonl"
    if not p.exists():
        raise SystemExit("缺 %s，先跑 audit_g5_geom.py" % p)
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def onset_frames(ag, report):
    """82 个 eval onset 帧（盲测清单：只给 sid/fi/图片/地标）。"""
    rows = report["onset"]["rows"]
    out = []
    for r in rows:
        sid = r["sid"]
        img = DS / sid / "images" / ("%06d_L.jpg" % r["fi"])
        if not img.exists():
            continue
        out.append(dict(
            sid=sid, fi=int(r["fi"]), img=str(img),
            landmark=None,          # 由 pack 补
            rem=r["rem"],           # ⚠️ 只用于分组，不发给 VLM
            kind=r["kind"],
        ))
    # 补地标（从 answer_key 里取该帧所属段的 target_landmark）
    pack = json.loads((ROOT / ".tmp" / "_clause_pack" / "answer_key_v3.json")
                      .read_text(encoding="utf-8"))
    want = {(o["sid"], o["fi"]) for o in out}
    for seg in pack:
        if not seg.get("goal_variants"):
            continue
        lm = seg.get("target_landmark")
        for c in seg.get("clauses", []):
            for im in c.get("imgs", []):
                k = (seg["sid"], fno_of(im))
                if k in want:
                    for o in out:
                        if (o["sid"], o["fi"]) == k:
                            o["landmark"] = lm
    return out


def passby_frames(ag, report, n_per_side=15, seed=0):
    """从绕障段里抽 n_per_side 左右各若干，取进入绕行后 ~1.25 s 的帧。"""
    rng = np.random.default_rng(seed)
    sids = [s for s in report["split"]["goto_frames_per_session"]]
    picked = {"left": [], "right": []}
    step = 5.0
    wmin = int(PB_WIN_S[0] * step)
    wmax = int(PB_WIN_S[1] * step)
    after = int(PB_SAMPLE_AFTER_S * step)

    for sid in sids:
        pose = ag.session_pose(ag.REC / sid)
        obs, idx = ag.load_obs(sid)
        obs_t = np.array([obs[i] for i in sorted(obs)], float)
        if len(obs_t) < 8:
            continue
        gp = np.full((len(obs_t), 2), np.nan)
        gs = np.full(len(obs_t), np.nan)
        for n_, tq in enumerate(obs_t):
            cur = ag.at(pose, tq)
            if cur is None:
                continue
            gp[n_] = cur[0]
            gs[n_] = cur[1]
        ok = ~np.isnan(gs)
        used = set()
        for i in range(len(obs_t)):
            if not ok[i]:
                continue
            for j in range(i + wmin, min(i + wmax + 1, len(obs_t))):
                if not ok[j]:
                    break
                arc = float(abs(gs[j] - gs[i]))
                if arc < PB_MIN_ARC:
                    continue
                chord = float(np.linalg.norm(gp[j] - gp[i]))
                if arc <= 1e-6 or chord / arc >= PB_DETOUR:
                    continue
                if any(k in used for k in range(i, j + 1)):
                    break
                used.update(range(i, j + 1))
                mid = (i + j) // 2
                d = gp[j] - gp[i]
                f = d / (np.linalg.norm(d) + 1e-9)
                right = np.array([f[1], -f[0]])
                off = float(np.dot(gp[mid] - gp[i], right))
                side = "right" if off > 0.5 else ("left" if off < -0.5 else None)
                if side is None:
                    break
                k = min(i + after, j)
                fi = int(sorted(obs)[k])
                img = DS / sid / "images" / ("%06d_L.jpg" % fi)
                if img.exists():
                    picked[side].append(dict(sid=sid, fi=fi, img=str(img),
                                             turn_side_truth=side))   # ⚠️ 内部用
                break
    out = []
    for side in ("left", "right"):
        arr = picked[side]
        if len(arr) <= n_per_side:
            out += arr
        else:
            sel = sorted(rng.choice(len(arr), n_per_side, replace=False).tolist())
            out += [arr[k] for k in sel]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--passby-per-side", type=int, default=15)
    a = ap.parse_args(argv)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ag = load_audit()
    report = json.loads((ROOT / ".tmp" / "g5_geom_audit" / "report.json")
                        .read_text(encoding="utf-8"))

    onset = onset_frames(ag, report)
    passby = passby_frames(ag, report, a.passby_per_side)

    # ---- 盲测清单：**只留 VLM 该看的东西** ----
    onset_blind = [dict(sid=o["sid"], fi=o["fi"], img=o["img"], landmark=o["landmark"])
                   for o in onset]
    passby_blind = [dict(sid=o["sid"], fi=o["fi"], img=o["img"]) for o in passby]

    # ---- 对账用真值：单独落盘，子代理看不到 ----
    # 对账需要 az（rem>=1m 的几何基准）与 X（rem<1m 的人类起转真值），
    # 两者都只在 _truth.json 里出现，盲测清单绝不包含。
    seg_az = {(f["sid"], f["fi"]): f for f in _goto_frames()}
    onset_truth = [dict(sid=o["sid"], fi=o["fi"], rem=o["rem"], kind=o["kind"],
                        landmark=o["landmark"],
                        az=seg_az.get((o["sid"], o["fi"]), {}).get("az"),
                        X=seg_az.get((o["sid"], o["fi"]), {}).get("X")) for o in onset]
    passby_truth = [dict(sid=o["sid"], fi=o["fi"], turn_side_truth=o["turn_side_truth"])
                    for o in passby]

    (out / "onset82_blind.json").write_text(
        json.dumps(onset_blind, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "passby30_blind.json").write_text(
        json.dumps(passby_blind, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "_truth.json").write_text(
        json.dumps(dict(onset=onset_truth, passby=passby_truth),
                   ensure_ascii=False, indent=1), encoding="utf-8")

    print("[seed] onset %d frames, passby %d frames (%d L / %d R)"
          % (len(onset_blind), len(passby_blind),
             sum(1 for p in passby_truth if p["turn_side_truth"] == "left"),
             sum(1 for p in passby_truth if p["turn_side_truth"] == "right")))
    print("[seed] blind -> %s" % (out / "onset82_blind.json"))
    print("[seed] blind -> %s" % (out / "passby30_blind.json"))
    print("[seed] truth  -> %s (子代理不可见)" % (out / "_truth.json"))
    miss = [o for o in onset_blind if not o["landmark"]]
    print("[seed] 缺地标 %d 帧" % len(miss))


if __name__ == "__main__":
    main()
