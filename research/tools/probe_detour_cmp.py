# -*- coding: utf-8 -*-
"""detour 子集：数值 vs 视觉（2026-11-21）—— 重写版，逻辑更直白。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--detour", default=r".venv_xpu\runs\detour_subset\detour.json")
    ap.add_argument("--num-dump", default=r".venv_xpu\runs\v11num_seed0\dump")
    ap.add_argument("--vq-dump", default=r".venv_xpu\runs\v11vq_seed0\dump")
    ap.add_argument("--out", default=r".venv_xpu\runs\detour_subset\cmp.json")
    a = ap.parse_args(argv)

    import train_policy_lora as T
    from probe_s1_baselines import load_world_map, make_folds

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    worlds = np.array([load_world_map(ds).get(s["sid"], s["sid"]) for s in samples])
    act = np.stack([s["act"] for s in samples]).astype(np.float32)
    mask = np.stack([s["mask"] for s in samples]).astype(np.float32)
    det = {int(k): v for k, v in
           json.loads(Path(a.detour).read_text(encoding="utf-8")).items()}
    folds = make_folds(worlds, 5, 0)

    def load_pred(dump_dir):
        """{(fold, local_row): pred}，并返回 fold -> te 索引（用于对齐）。"""
        per_fold = {}
        for fi, tw in enumerate(folds):
            cand = list(Path(dump_dir).glob("*_fold%d.npz" % fi))
            if not cand:
                continue
            z = np.load(cand[0], allow_pickle=True)
            pr = np.asarray(z["pred_raw"], np.float32)
            te = np.where(np.isin(worlds, tw))[0]
            if pr.shape[0] != len(te):
                print("  [warn] fold%d %d != te %d" % (fi, pr.shape[0], len(te)))
                continue
            per_fold[fi] = (te, pr)
        return per_fold

    PF = {"numeric": load_pred(a.num_dump), "vision": load_pred(a.vq_dump)}
    for k, v in PF.items():
        print("[%s] folds loaded: %s" % (k, sorted(v.keys())))

    # 每折的训练集均值（R2 基线）
    mu_by = {}
    for fi, tw in enumerate(folds):
        tra = np.where(~np.isin(worlds, tw))[0]
        hold = sorted(set(worlds[tra].tolist()))[0]
        inner = tra[np.where(worlds[tra] == hold)[0]]
        tr = np.setdiff1d(tra, inner)
        m = mask[tr] > 0
        mu_by[fi] = (act[tr] * m[:, :, None]).sum(axis=(0, 1)) / m.sum()

    def r2_subset(name, keep_idx, ch):
        """在 keep_idx（全局样本索引集合）上算 channel ch 的 R2。"""
        keep = set(int(i) for i in keep_idx)
        pf = PF[name]
        sse = sst = 0.0
        for fi, (te, pr) in pf.items():
            loc = [j for j, g in enumerate(te) if int(g) in keep]
            if not loc:
                continue
            idxs = te[loc]
            p = pr[loc][:, :, ch]
            y = act[idxs][:, :, ch]
            mk = mask[idxs] > 0
            sse += float((((p - y) ** 2) * mk).sum())
            sst += float((((y - mu_by[fi][ch]) ** 2) * mk).sum())
        return 1 - sse / sst if sst > 0 else None

    all_idx = [i for i in range(len(samples)) if det.get(i) is not None]
    print("[detour] %d samples have detour value" % len(all_idx))
    print()
    print("%-12s %6s %12s %12s" % ("subset", "n", "numeric_vz", "vision_vz"))
    rows = []
    for thr in (1.01, 0.99, 0.97, 0.95, 0.92, 0.90):
        keep = [i for i in all_idx if det[i] < thr]
        if len(keep) < 300:
            print("%-12s %6d (too few)" % ("det<%.2f" % thr, len(keep)))
            continue
        nv = r2_subset("numeric", keep, 1)
        vv = r2_subset("vision", keep, 1)
        print("%-12s %6d %12s %12s" % (
            "det<%.2f" % thr, len(keep),
            ("%+.4f" % nv) if nv is not None else "-",
            ("%+.4f" % vv) if vv is not None else "-"))
        rows.append(dict(thr=thr, n=len(keep), num_vz=nv, vis_vz=vv))

    print()
    print("%-12s %6s %12s %12s" % ("subset", "n", "numeric_omega", "vision_omega"))
    for r in rows:
        keep = [i for i in all_idx if det[i] < r["thr"]]
        nw = r2_subset("numeric", keep, 2)
        vw = r2_subset("vision", keep, 2)
        r["num_omega"] = nw
        r["vis_omega"] = vw
        print("%-12s %6d %12s %12s" % (
            "det<%.2f" % r["thr"], len(keep),
            ("%+.4f" % nw) if nw is not None else "-",
            ("%+.4f" % vw) if vw is not None else "-"))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(rows=rows, n_total=len(samples)), indent=1),
                           encoding="utf-8")
    print()
    print("[done] %s" % a.out)


if __name__ == "__main__":
    main()