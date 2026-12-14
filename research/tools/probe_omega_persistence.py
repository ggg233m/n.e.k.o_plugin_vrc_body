# -*- coding: utf-8 -*-
"""omega persistence baseline + direction accuracy (2026-11-20)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v7hmd")
    ap.add_argument("--dump", default=r".venv_xpu\runs\v7hmd_3ch_seed0\dump")
    ap.add_argument("--out", default=r".venv_xpu\runs\omega_persist")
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

    hist_om = np.zeros(len(samples), dtype=np.float32)
    for i, s in enumerate(samples):
        ip = np.searchsorted(ts, float(s["t"]) - 0.2, side="right") - 1
        if ip >= 0 and sids[ip] == s["sid"] and abs(ts[ip] - (float(s["t"]) - 0.2)) <= 0.15:
            hist_om[i] = float(act[ip, 0, 2])

    per_step = {k: [] for k in range(12)}
    for fi, tw in enumerate(folds):
        te = np.where(np.isin(worlds, tw))[0]
        tra = np.where(~np.isin(worlds, tw))[0]
        hold = sorted(set(worlds[tra].tolist()))[0]
        inner = tra[np.where(worlds[tra] == hold)[0]]
        tr = np.setdiff1d(tra, inner)
        m_tr = mask[tr] > 0
        mu = (act[tr, :, 2] * m_tr).sum() / m_tr.sum()
        for k in range(12):
            sel = mask[te, k] > 0
            if not sel.any():
                continue
            y = act[te, k, 2][sel]
            p = hist_om[te][sel]
            sse = float(((p - y) ** 2).sum())
            sst = float(((y - mu) ** 2).sum())
            per_step[k].append(1.0 - sse / sst if sst > 0 else None)

    print("=== persistence R2 (pred = omega at t-0.2s), by step ===")
    r2_by_step = []
    for k in range(12):
        v = [x for x in per_step[k] if x is not None]
        r = float(np.mean(v)) if v else None
        r2_by_step.append(r)
        print("  step %2d: R2 = %+.4f" % (k, r if r is not None else float("nan")))

    d = Path(a.dump)
    files = sorted(d.glob("*_fold*.npz"))
    dir_res = None
    if files:
        tot, ok = 0, 0
        tot_all, ok_all = 0, 0
        for f in files:
            z = np.load(f, allow_pickle=True)
            pred = np.asarray(z["pred_raw"], np.float32)
            a_true = np.asarray(z["act_raw"], np.float32)
            mk = np.asarray(z["mask"], np.float32)
            p, t2 = pred[:, :, 2], a_true[:, :, 2]
            sel = (mk > 0) & (np.abs(t2) > 0.2)
            sel_all = mk > 0
            tot_all += int(sel_all.sum())
            ok_all += int((np.sign(p[sel_all]) == np.sign(t2[sel_all])).sum())
            tot += int(sel.sum())
            ok += int((np.sign(p[sel]) == np.sign(t2[sel])).sum())
        print()
        print("=== direction accuracy (sign of regression pred) ===")
        print("  all windows   : %.1f%%  (%d/%d)" % (100 * ok_all / max(tot_all, 1), ok_all, tot_all))
        print("  |omega|>0.2   : %.1f%%  (%d/%d)   <- key" % (100 * ok / max(tot, 1), ok, tot))
        dir_res = dict(acc_all=float(ok_all / max(tot_all, 1)),
                       acc_turning=float(ok / max(tot, 1)), n_turning=int(tot))
    else:
        print("  (no dump found)")

    res = dict(r2_by_step=r2_by_step, direction=dir_res)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "persist.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    print()
    print("[done] %s" % (Path(a.out) / "persist.json"))


if __name__ == "__main__":
    main()