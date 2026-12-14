# -*- coding: utf-8 -*-
"""补充检查（2026-11-20）：
  3) 方向准确率的样本量与置信区间，并按步数分开（前 2 步单列）
  4) AngularY 相对 HMD 的滞后方向：±80ms 各平移一次，看哪边对得齐
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def yaw_of(q):
    x, y, z, w = q
    fx = 2.0 * (x * z + w * y)
    fz = 1.0 - 2.0 * (x * x + y * y)
    return np.arctan2(fx, -fz)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=r".venv_xpu\runs\v7hmd_3ch_seed0\dump")
    ap.add_argument("--root", default=r"G:\vrc_recording")
    ap.add_argument("--session", default="20261031_020757")
    ap.add_argument("--out", default=r".venv_xpu\runs\omega_extra")
    a = ap.parse_args(argv)

    # ---------- 3) 按步数的方向准确率 ----------
    files = sorted(Path(a.dump).glob("*_fold*.npz"))
    if not files:
        print("no dump")
        return
    ok = np.zeros(12, dtype=np.int64)
    tot = np.zeros(12, dtype=np.int64)
    for f in files:
        z = np.load(f, allow_pickle=True)
        pred = np.asarray(z["pred_raw"], np.float32)
        act = np.asarray(z["act_raw"], np.float32)
        mk = np.asarray(z["mask"], np.float32)
        for k in range(12):
            sel = (mk[:, k] > 0) & (np.abs(act[:, k, 2]) > 0.2)
            tot[k] += int(sel.sum())
            ok[k] += int((np.sign(pred[sel, k, 2]) == np.sign(act[sel, k, 2])).sum())

    print("=== direction accuracy on |omega|>0.2, by step ===")
    for k in range(12):
        if tot[k] == 0:
            continue
        p = ok[k] / tot[k]
        se = np.sqrt(p * (1 - p) / tot[k])
        ci = 1.96 * se
        print("  step %2d: %.1f%%  95%%CI +-%.1f%%  n=%d" % (k, 100 * p, 100 * ci, tot[k]))
    P = ok.sum() / max(tot.sum(), 1)
    SE = np.sqrt(P * (1 - P) / max(tot.sum(), 1))
    print()
    print("  合并 12 步: %.1f%%  95%%CI +-%.1f%%  n=%d" % (100 * P, 100 * 1.96 * SE, tot.sum()))
    print("  前 2 步   : %.1f%%  n=%d" % (100 * ok[:2].sum() / max(tot[:2].sum(), 1), tot[:2].sum()))

    # ---------- 4) 滞后方向复核 ----------
    sess = Path(a.root) / a.session
    ts, yaws = [], []
    with (sess / "hmd_frames.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            q = d["hmd"]["rotation_xyzw"]
            if q == [0.0, 0.0, 0.0, 1.0]:
                continue
            ts.append(float(d["t"]))
            yaws.append(yaw_of(q))
    ts = np.asarray(ts); yaws = np.unwrap(np.asarray(yaws))
    ats, av = [], []
    with (sess / "avatar_params.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("name") == "AngularY":
                ats.append(float(d["t"])); av.append(float(d["value"]))
    ats = np.asarray(ats); av = np.asarray(av)

    def rate_at(tq, half=0.15):
        i0 = np.searchsorted(ts, tq - half); i1 = np.searchsorted(ts, tq + half)
        if i1 - i0 < 4 or i1 >= len(ts):
            return None
        dt = ts[i1] - ts[i0]
        return np.degrees((yaws[i1] - yaws[i0]) / dt) if dt > 0 else None

    sel = np.abs(av) >= 30
    print()
    print("=== AngularY vs HMD yaw-rate: shift sweep (ms) ===")
    for shift in (-160, -80, 0, 80, 160):
        x, y = [], []
        for v, t in zip(av[sel], ats[sel]):
            r = rate_at(t + shift / 1000.0)
            if r is None:
                continue
            x.append(v); y.append(r)
        if len(x) < 100:
            continue
        print("  shift %+4d ms: corr = %+.4f  n=%d" % (shift, np.corrcoef(x, y)[0, 1], len(x)))
    print()
    print("  解读：AngularY 若**滞后**，把 HMD 往前挪(shift>0 时对齐更差)/AngularY 往后挪才对齐；")
    print("        相关系数最大处的 shift 表示「AngularY 相对 HMD 的时间偏移」。")


if __name__ == "__main__":
    main()