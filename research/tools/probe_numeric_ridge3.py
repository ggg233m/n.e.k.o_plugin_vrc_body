# -*- coding: utf-8 -*-
"""纯数值(含路点) ridge，三通道（2026-11-20）。

目的：判断 v9 的提升是不是**全部来自路点**。
  numeric8 = wp(dx,dz) + topo(3) + body(vx,vz) + omega_t
  路点现在非零，所以这个 ridge **已经能吃路点**。

若 ridge ≈ 模型 => 提升全来自路点，视觉仍没用上。
若 模型 明显 > ridge => 视觉有净贡献。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_numeric_ridge3.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

CH = ("vx", "vz", "omega")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v9wp")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.0, 1.0, 10.0])
    ap.add_argument("--out", default=r".venv_xpu\runs\numeric_ridge3")
    a = ap.parse_args(argv)

    import train_policy_lora as T
    from probe_s1_baselines import load_world_map, make_folds, numeric7

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    worlds = np.array([load_world_map(ds).get(s["sid"], s["sid"]) for s in samples])
    act = np.stack([s["act"] for s in samples]).astype(np.float32)
    mask = np.stack([s["mask"] for s in samples]).astype(np.float32)
    X = np.array([numeric7(s) for s in samples], dtype=np.float32)
    print("[data] n=%d  numeric_dim=%d  wp_std=%.3f/%.3f"
          % (len(X), X.shape[1], X[:,0].std(), X[:,1].std()), flush=True)

    folds = make_folds(worlds, 5, 0)
    results = {}
    for alpha in a.alpha:
        per = {c: [] for c in CH}
        for k in range(12):
            for ci, ch in enumerate(CH):
                sse = sst = 0.0
                for fi, tw in enumerate(folds):
                    te = np.where(np.isin(worlds, tw))[0]
                    tra = np.where(~np.isin(worlds, tw))[0]
                    hold = sorted(set(worlds[tra].tolist()))[0]
                    inner = tra[np.where(worlds[tra] == hold)[0]]
                    tr = np.setdiff1d(tra, inner)
                    mtr = mask[tr, k] > 0
                    if int(mtr.sum()) < 50:
                        continue
                    mu_x, sd_x = X[tr].mean(0), X[tr].std(0) + 1e-8
                    A = np.concatenate([(X[tr]-mu_x)/sd_x, np.ones((len(tr),1))], 1)
                    B = np.concatenate([(X[te]-mu_x)/sd_x, np.ones((len(te),1))], 1)
                    yk = act[tr, k, ci]
                    if yk[mtr].std() < 1e-9:
                        continue
                    mu_y = float((yk*mtr).sum()/mtr.sum())
                    if alpha > 0:
                        reg = alpha*np.eye(A.shape[1]); reg[-1,-1] = 0.0
                        w = np.linalg.solve(A.T@(A*mtr[:,None]) + reg, A.T@(yk*mtr))
                    else:
                        w, *_ = np.linalg.lstsq(A[mtr], yk[mtr], rcond=None)
                    sel = mask[te, k] > 0
                    if not sel.any():
                        continue
                    y = act[te, k, ci][sel]
                    p = B[sel] @ w
                    sse += float(((p-y)**2).sum())
                    sst += float(((y-mu_y)**2).sum())
                per[ch].append(1.0 - sse/sst if sst > 0 else None)
        print("alpha=%-6g" % alpha, end="  ")
        for ch in CH:
            v = [x for x in per[ch] if x is not None]
            print("%s=%+.4f" % (ch, np.mean(v)), end="  ")
        print(flush=True)
        results[alpha] = {ch: float(np.mean([x for x in per[ch] if x is not None])) for ch in CH}

    best = max(results, key=lambda k: results[k]["vz"])
    print()
    print("=== best alpha=%g ===" % best)
    print("  ridge(数值+路点，无视觉): " + "  ".join("%s=%+.4f" % (c, results[best][c]) for c in CH))
    print("  模型(v9wp, 5seed 均值)  : vx=-0.0368  vz=+0.2758  omega=+0.0836")
    print()
    for c in CH:
        d = results[best][c]
        print("  %-6s 模型-ridge = %+.4f" % (c, {"vx":-0.0368,"vz":0.2758,"omega":0.0836}[c] - d))

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out)/"ridge3.json").write_text(json.dumps({str(k):v for k,v in results.items()}, indent=1),
                                           encoding="utf-8")
    print("[done]")


if __name__ == "__main__":
    main()