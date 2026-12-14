# -*- coding: utf-8 -*-
"""omega: model per-step R2 vs persistence per-step R2 (2026-11-20)."""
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
    ap.add_argument("--dump", default=r".venv_xpu\runs\v8_om_seed0\dump")
    ap.add_argument("--out", default=r".venv_xpu\runs\omega_perstep")
    a = ap.parse_args(argv)

    import train_policy_lora as T
    from probe_s1_baselines import load_world_map, make_folds

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    worlds = np.array([load_world_map(ds).get(s["sid"], s["sid"]) for s in samples])
    act = np.stack([s["act"] for s in samples]).astype(np.float32)
    mask = np.stack([s["mask"] for s in samples]).astype(np.float32)
    ts = np.array([float(s["t"]) for s in samples])
    sids = np.array([s["sid"] for s in samples])
    folds = make_folds(worlds, 5, 0)

    # 每折训练集均值（omega）
    mu_by_fold = {}
    for fi, tw in enumerate(folds):
        tra = np.where(~np.isin(worlds, tw))[0]
        hold = sorted(set(worlds[tra].tolist()))[0]
        inner = tra[np.where(worlds[tra] == hold)[0]]
        tr = np.setdiff1d(tra, inner)
        m = mask[tr] > 0
        mu_by_fold[fi] = float((act[tr, :, 2] * m).sum() / m.sum())

    # persistence 输入：t-0.2 的 act[0][2]
    hist_om = np.zeros(len(samples), dtype=np.float32)
    for i, s in enumerate(samples):
        ip = np.searchsorted(ts, float(s["t"]) - 0.2, side="right") - 1
        if ip >= 0 and sids[ip] == s["sid"] and abs(ts[ip] - (float(s["t"]) - 0.2)) <= 0.15:
            hist_om[i] = float(act[ip, 0, 2])

    per_step = {k: [] for k in range(12)}
    for fi, tw in enumerate(folds):
        te = np.where(np.isin(worlds, tw))[0]
        mu = mu_by_fold[fi]
        for k in range(12):
            sel = mask[te, k] > 0
            if not sel.any():
                continue
            y = act[te, k, 2][sel]
            p = hist_om[te][sel]
            sse = float(((p - y) ** 2).sum())
            sst = float(((y - mu) ** 2).sum())
            per_step[k].append(1.0 - sse / sst if sst > 0 else None)
    persist = [float(np.mean([x for x in per_step[k] if x is not None])) if per_step[k] else None
               for k in range(12)]

    # 模型逐窗 R2（用 dump 里的 pred_raw，按折分组）
    files = sorted(Path(a.dump).glob("*_fold*.npz"))
    model_step = {}
    for f in files:
        z = np.load(f, allow_pickle=True)
        fi = int(z["fold"])
        pred = np.asarray(z["pred_raw"], np.float32)[:, :, 2]
        a_true = np.asarray(z["act_raw"], np.float32)[:, :, 2]
        mk = np.asarray(z["mask"], np.float32)
        mu = mu_by_fold[fi]
        for k in range(12):
            sel = mk[:, k] > 0
            if not sel.any():
                continue
            y = a_true[sel, k]
            p = pred[sel, k]
            sse = float(((p - y) ** 2).sum())
            sst = float(((y - mu) ** 2).sum())
            model_step.setdefault(k, []).append(1.0 - sse / sst if sst > 0 else None)
    model = [float(np.mean([x for x in model_step.get(k, []) if x is not None]))
             if model_step.get(k) else None for k in range(12)]

    print("%-6s %12s %12s" % ("step", "persistence", "model"))
    for k in range(12):
        print("%-6d %12.4f %12.4f" % (k, persist[k] or float("nan"), model[k] or float("nan")))

    res = dict(persistence=persist, model=model)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "perstep.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print()
    print("[done]")


if __name__ == "__main__":
    main()