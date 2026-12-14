# -*- coding: utf-8 -*-
"""分通道 R² 诊断（2026-11-19）。

把 mse12 这个一直被 vz 主导的指标拆开：vx / vz / omega 各算 R²。

基线用每折训练集的均值（不是全量、不是零预测）：
  R² = 1 - SSE / SST,  SST = sum((y - mean_train)^2)
零预测的错误：vz 的均值约 +0.96（一直往前走），用 0 当基线会虚高 R²。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\diag_per_channel_r2.py --dump <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CH = ("vx", "vz", "omega")


def r2_per_channel(pred, act, mask, train_mean):
    """返回每通道 R² 与 MSE。pred/act: (n,12,3)；train_mean: (3,)"""
    out = {}
    m = mask > 0
    for i, name in enumerate(CH):
        p = pred[:, :, i][m]
        a = act[:, :, i][m]
        sse = float(((p - a) ** 2).sum())
        sst = float(((a - train_mean[i]) ** 2).sum())
        sst0 = float((a ** 2).sum())
        out[name] = dict(
            mse=float(((p - a) ** 2).mean()),
            r2_mean=1.0 - sse / sst if sst > 0 else None,
            r2_zero=1.0 - sse / sst0 if sst0 > 0 else None,
            act_var=float(a.var()),
            act_mean=float(a.mean()),
            act_e2=float((a ** 2).mean()),
        )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="run_fold 的 dump 目录")
    ap.add_argument("--train-mean", default="",
                    help="JSON: {fold: [mu_vx, mu_vz, mu_omega]}; 缺省退回测试折均值并记录")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    d = Path(a.dump)
    files = sorted(d.glob("*_fold*.npz"))
    if not files:
        raise SystemExit("没有找到 *_fold*.npz: %s" % d)

    tm = {}
    if a.train_mean and Path(a.train_mean).exists():
        tm = json.loads(Path(a.train_mean).read_text(encoding="utf-8"))

    res = {"dump": str(d), "folds": [], "caveat": []}
    agg = {c: {"r2_mean": [], "r2_zero": [], "mse": []} for c in CH}
    for f in files:
        z = np.load(f, allow_pickle=True)
        fold = int(z["fold"])
        key = str(fold)
        if key in tm:
            base = np.asarray(tm[key], dtype=np.float32)
        else:
            base = np.asarray(z["act_raw"], dtype=np.float32).reshape(-1, 3).mean(0)
            res["caveat"].append("fold %d 未提供训练集均值，退回测试折均值" % fold)
        r = r2_per_channel(np.asarray(z["pred_raw"], np.float32),
                           np.asarray(z["act_raw"], np.float32),
                           np.asarray(z["mask"], np.float32), base)
        r["fold"] = fold
        r["baseline"] = base.tolist()
        res["folds"].append(r)
        for c in CH:
            agg[c]["r2_mean"].append(r[c]["r2_mean"])
            agg[c]["r2_zero"].append(r[c]["r2_zero"])
            agg[c]["mse"].append(r[c]["mse"])

    res["summary"] = {c: {k: (float(np.mean([x for x in v if x is not None]))
                             if any(x is not None for x in v) else None)
                          for k, v in agg[c].items()} for c in CH}

    print("%-8s %10s %10s %10s" % ("channel", "R2(mean)", "R2(zero)", "MSE"))
    for c in CH:
        s = res["summary"][c]
        print("%-8s %10.4f %10.4f %10.4f" % (c, s["r2_mean"], s["r2_zero"], s["mse"]))
    print()
    print("注: R2(mean) 是主口径(基线=每折训练集均值); R2(zero) 仅作对照")
    for w in res["caveat"]:
        print("[warn] " + w)

    outdir = Path(a.out) if a.out else d
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "per_channel_r2.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] %s" % (outdir / "per_channel_r2.json"))


if __name__ == "__main__":
    main()