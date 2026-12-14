# -*- coding: utf-8 -*-
"""omega: correlation-based (optimally-scaled) persistence baseline (2026-11-20).

原样照抄的 persistence 会被拉负（没有最优缩放），不能拿来和模型比。
正确基线：每一步 corr(omega_t, omega_t+k)^2 = 最优线性缩放下的 R2。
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
    ap.add_argument("--out", default=r".venv_xpu\runs\omega_corrbase")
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

    hist = np.zeros(len(samples), dtype=np.float32)
    for i, s in enumerate(samples):
        ip = np.searchsorted(ts, float(s["t"]) - 0.2, side="right") - 1
        if ip >= 0 and sids[ip] == s["sid"] and abs(ts[ip] - (float(s["t"]) - 0.2)) <= 0.15:
            hist[i] = float(act[ip, 0, 2])

    print("%-6s %10s %10s" % ("step", "corr", "corr^2 (=best-scaled R2)"))
    out = []
    for k in range(12):
        xs, ys = [], []
        for fi, tw in enumerate(folds):
            te = np.where(np.isin(worlds, tw))[0]
            sel = mask[te, k] > 0
            xs.append(hist[te][sel])
            ys.append(act[te, k, 2][sel])
        x = np.concatenate(xs); y = np.concatenate(ys)
        if len(x) < 50 or x.std() < 1e-9 or y.std() < 1e-9:
            print("%-6d %10s %10s" % (k, "-", "-"))
            out.append(None)
            continue
        c = float(np.corrcoef(x, y)[0, 1])
        print("%-6d %10.4f %10.4f" % (k, c, c * c))
        out.append(c * c)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "corrbase.json").write_text(json.dumps({"corr2": out}, indent=1), encoding="utf-8")
    print()
    print("[done]")


if __name__ == "__main__":
    main()