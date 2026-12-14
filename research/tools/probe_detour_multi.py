# -*- coding: utf-8 -*-
"""detour 子集：多 seed 复核（2026-11-21）。

单 seed 的 +0.066 可能有噪声，这里用全部 GPU seed 复核。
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
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--detour", default=r".venv_xpu\runs\detour_subset\detour.json")
    ap.add_argument("--num-prefix", default="v11numg")
    ap.add_argument("--vq-prefix", default="v11vqg")
    ap.add_argument("--out", default=r".venv_xpu\runs\detour_subset\cmp_multi.json")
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
    folds = make_folds(worlds, 5, 0)   # 与训练脚本 --fold-seed 默认 0 一致

    mu_by = {}
    for fi, tw in enumerate(folds):
        tra = np.where(~np.isin(worlds, tw))[0]
        hold = sorted(set(worlds[tra].tolist()))[0]
        inner = tra[np.where(worlds[tra] == hold)[0]]
        tr = np.setdiff1d(tra, inner)
        m = mask[tr] > 0
        mu_by[fi] = (act[tr] * m[:, :, None]).sum(axis=(0, 1)) / m.sum()

    def load_pred(prefix, seed):
        out = {}
        # 目录命名有两种历史格式：<prefix>_seed<N> 与 <prefix>_<N>
        cand_dirs = [Path(".venv_xpu/runs/%s_seed%d/dump" % (prefix, seed)),
                     Path(".venv_xpu/runs/%s_%d/dump" % (prefix, seed))]
        d = next((x for x in cand_dirs if x.exists()), cand_dirs[0])
        if not d.exists():
            return None
        for fi, tw in enumerate(folds):
            cand = list(d.glob("*_fold%d.npz" % fi))
            if not cand:
                return None
            z = np.load(cand[0], allow_pickle=True)
            pr = np.asarray(z["pred_raw"], np.float32)
            te = np.where(np.isin(worlds, tw))[0]
            if pr.shape[0] != len(te):
                return None
            out[fi] = (te, pr)
        return out

    def r2(PF, keep, ch):
        keep = set(int(i) for i in keep)
        sse = sst = 0.0
        for fi, (te, pr) in PF.items():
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

    seeds_num = [s for s in range(5) if load_pred(a.num_prefix, s) is not None]
    seeds_vq = [s for s in range(5) if load_pred(a.vq_prefix, s) is not None]
    print("[seeds] numeric=%s vision=%s" % (seeds_num, seeds_vq))
    both = [s for s in seeds_num if s in seeds_vq]
    print("[paired seeds] %s" % both)

    all_idx = [i for i in range(len(samples)) if det.get(i) is not None]
    for ch, nm in ((1, "vz"), (2, "omega")):
        print()
        print("=== %s ===" % nm)
        print("%-10s %6s %10s %10s %10s" % ("thr", "n", "numeric", "vision", "delta"));
        for thr in (1.01, 0.97, 0.95, 0.92, 0.90, 0.85):
            keep = [i for i in all_idx if det[i] < thr]
            if len(keep) < 300:
                continue
            nv, vv = [], []
            for s in both:
                nv.append(r2(load_pred(a.num_prefix, s), keep, ch))
                vv.append(r2(load_pred(a.vq_prefix, s), keep, ch))
            nv = np.array([x for x in nv if x is not None])
            vv = np.array([x for x in vv if x is not None])
            if len(nv) == 0 or len(vv) == 0:
                continue
            d = vv.mean() - nv.mean()
            print("%-10s %6d %10.4f %10.4f %+10.4f" % (
                "det<%.2f" % thr, len(keep), nv.mean(), vv.mean(), d));
    print()
    print("[note] delta>0 表示视觉更好；每格是 %d 个 seed 的均值" % len(both))


if __name__ == "__main__":
    main()