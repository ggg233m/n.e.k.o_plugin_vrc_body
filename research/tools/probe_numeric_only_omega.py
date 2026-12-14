# -*- coding: utf-8 -*-
"""数值旁路-only 健全性检查（2026-11-20）。

问题：模型对 omega 第 0 步只有 R2=0.104，而最优缩放 persistence = 0.211。
差一半不正常 —— 除非输入那一路有问题。

本脚本**完全不接视觉**，只用数值旁路（含 omega_now）训 ridge，按步数报 R2。
若第 0 步拿不到 ~0.21，说明输入/标准化/接线有问题，先修它再谈视觉贡献。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_numeric_only_omega.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v8omnow")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.0, 1e-3, 1e-1, 1.0, 10.0])
    ap.add_argument("--out", default=r".venv_xpu\runs\numeric_only")
    a = ap.parse_args(argv)

    import train_policy_lora as T
    from probe_s1_baselines import load_world_map, make_folds, numeric7

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    worlds = np.array([load_world_map(ds).get(s["sid"], s["sid"]) for s in samples])
    act = np.stack([s["act"] for s in samples]).astype(np.float32)
    mask = np.stack([s["mask"] for s in samples]).astype(np.float32)
    X = np.array([numeric7(s) for s in samples], dtype=np.float32)
    print("[data] n=%d  numeric_dim=%d  (含 body_omega: %s)"
          % (len(X), X.shape[1], X.shape[1] == 8), flush=True)

    folds = make_folds(worlds, 5, 0)
    best = None
    for alpha in a.alpha:
        r2_step = []
        for k in range(12):
            sse, sst = 0.0, 0.0
            for fi, tw in enumerate(folds):
                te = np.where(np.isin(worlds, tw))[0]
                tra = np.where(~np.isin(worlds, tw))[0]
                hold = sorted(set(worlds[tra].tolist()))[0]
                inner = tra[np.where(worlds[tra] == hold)[0]]
                tr = np.setdiff1d(tra, inner)
                mu_x, sd_x = X[tr].mean(0), X[tr].std(0) + 1e-8
                A = np.concatenate([(X[tr] - mu_x) / sd_x, np.ones((len(tr), 1))], 1)
                B = np.concatenate([(X[te] - mu_x) / sd_x, np.ones((len(te), 1))], 1)
                m_tr = mask[tr, k] > 0      # 只取第 k 步的 mask（1 维）
                y_tr = act[tr, k, 2]
                if (int(m_tr.sum()) < 50) or y_tr[m_tr].std() < 1e-9:
                    continue
                mu_y = float((y_tr * m_tr).sum() / m_tr.sum())
                if alpha > 0:
                    reg = alpha * np.eye(A.shape[1]); reg[-1, -1] = 0.0
                    w = np.linalg.solve(A.T @ (A * m_tr[:, None]) + reg,
                                        A.T @ (y_tr * m_tr))
                else:
                    w, *_ = np.linalg.lstsq(A[m_tr], y_tr[m_tr], rcond=None)
                sel = mask[te, k] > 0
                if not sel.any():
                    continue
                y = act[te, k, 2][sel]
                p = B[sel] @ w
                sse += float(((p - y) ** 2).sum())
                sst += float(((y - mu_y) ** 2).sum())
            r2_step.append(1.0 - sse / sst if sst > 0 else None)

        tag = "alpha=%g" % alpha
        line = " ".join(("%+.3f" % (v or 0)) for v in r2_step[:6])
        print("%-12s step0..5: %s" % (tag, line), flush=True)
        if best is None or (r2_step[0] or -9) > (best[1][0] or -9):
            best = (alpha, r2_step)

    alpha, r2 = best
    print()
    print("=== best alpha=%g, per-step R2 ===" % alpha)
    for k in range(12):
        print("  step %2d: %s" % (k, "%.4f" % r2[k] if r2[k] is not None else "-"))
    print()
    print("  参考：最优缩放 persistence  step0=0.2112  step1=0.0782  step2=0.0369")

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "numeric_only.json").write_text(
        json.dumps(dict(best_alpha=alpha, r2_by_step=r2), indent=1), encoding="utf-8")
    print("[done]")


if __name__ == "__main__":
    main()