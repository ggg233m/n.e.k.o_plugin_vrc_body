# -*- coding: utf-8 -*-
"""AngularY 滞后与幅度校准（2026-11-20）。

问题：符号已确认（corr=0.70），但样例显示
  HMD 已 212->514 deg/s 时 omega 只有 0.57->5.4 rad/s；
  最后一行 HMD 几乎停(3 deg/s)，omega 反顶到 9.17（满量程）。
=> 疑似 AngularY **滞后 + 饱和**。

本脚本做三件事：
  1. 互相关扫 lag（-50..+50 采样，按 AngularY 的 ~30-50 Hz）
  2. 线性拟合 omega = a*AngularY + b 与 omega = a*yaw_rate + b，看斜率/截距/R2
  3. 报告饱和比例（|AngularY| 接近 1024 的占比）

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_omega_lag.py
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
    ap.add_argument("--root", default=r"G:\vrc_recording")
    ap.add_argument("--session", default="20261031_020757")
    ap.add_argument("--out", default=r".venv_xpu\runs\omega_lag")
    a = ap.parse_args(argv)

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
    ts = np.asarray(ts)
    yaws = np.unwrap(np.asarray(yaws))

    ats, av = [], []
    with (sess / "avatar_params.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("name") == "AngularY":
                ats.append(float(d["t"]))
                av.append(float(d["value"]))
    ats = np.asarray(ats)
    av = np.asarray(av)

    # HMD 偏航角速率（中心差分，窗口 ±0.15 s）
    def yaw_rate_at(tq, half=0.15):
        i0 = np.searchsorted(ts, tq - half)
        i1 = np.searchsorted(ts, tq + half)
        if i1 - i0 < 4 or i1 >= len(ts):
            return None
        dt = ts[i1] - ts[i0]
        if dt <= 0:
            return None
        return np.degrees((yaws[i1] - yaws[i0]) / dt)

    print("[data] hmd=%d (%.1f Hz)  angularY=%d (%.1f Hz)"
          % (len(ts), len(ts) / (ts[-1] - ts[0]), len(ats), len(ats) / (ats[-1] - ats[0])), flush=True)

    # ---- 1) 互相关扫 lag ----
    sel = np.abs(av) >= 30
    a_sel, t_sel = av[sel], ats[sel]
    print("[sel] |AngularY|>=30: %d / %d" % (sel.sum(), len(av)), flush=True)

    lags = np.arange(-20, 21)
    best = None
    for lag in lags:
        x, y = [], []
        for v, t in zip(a_sel, t_sel):
            yr = yaw_rate_at(t + lag * 0.02)      # 采样约 20ms 步进（AngularY ~50Hz 上限）
            if yr is None:
                continue
            x.append(v)
            y.append(yr)
        if len(x) < 100:
            continue
        c = np.corrcoef(x, y)[0, 1]
        if best is None or c > best[1]:
            best = (lag, c, len(x))
    print()
    print("=== 互相关扫 lag（正 = AngularY 落后于 HMD）===")
    print("  best lag = %+d x 20ms = %+.0f ms   corr=%.4f  n=%d"
          % (best[0], best[0] * 20, best[1], best[2]), flush=True)

    # ---- 2) 拟合 ----
    x, y, om = [], [], []
    K = -0.008953
    for v, t in zip(a_sel, t_sel):
        yr = yaw_rate_at(t + best[0] * 0.02)
        if yr is None:
            continue
        x.append(yr)
        y.append(v)
        om.append(-K * v)
    x, y, om = np.asarray(x), np.asarray(y), np.asarray(om)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print()
    print("=== 拟合 AngularY = a*yaw_rate + b ===")
    print("  a=%.4f  b=%+.2f  R2=%.4f" % (coef[0], coef[1], r2))
    print("  配置用的 K 等价 a = %.4f（-0.008953 rad/unit => 1 deg/s = %.4f unit）"
          % (1 / 0.008953 / 57.2958, 1 / (0.008953 * 57.2958)), flush=True)

    # ---- 3) 饱和 ----
    sat = np.abs(av) >= 1000
    print()
    print("=== 饱和 ===")
    print("  |AngularY|>=1000 占比 = %.2f%%  (%d/%d)" % (100 * sat.mean(), sat.sum(), len(av)))
    print("  |AngularY|>=900  占比 = %.2f%%" % (100 * (np.abs(av) >= 900).mean()))

    res = dict(session=a.session, best_lag_samples=int(best[0]),
               best_lag_ms=float(best[0] * 20), best_corr=float(best[1]),
               fit=dict(a=float(coef[0]), b=float(coef[1]), r2=float(r2)),
               sat_1000_pct=float(100 * sat.mean()),
               sat_900_pct=float(100 * (np.abs(av) >= 900).mean()))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "lag.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    print("[done] %s" % (Path(a.out) / "lag.json"))


if __name__ == "__main__":
    main()