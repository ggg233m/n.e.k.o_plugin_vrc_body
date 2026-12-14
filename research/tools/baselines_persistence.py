# -*- coding: utf-8 -*-
"""动作预测的强基线（2026-11-19）。

为什么必须先跑这个：
  数值旁路 7 维里含 body_vx / body_vz = **上一拍本体速度**。
  要预测未来 1.2 s 的动作块，最简单的策略就是「保持当前速度」。
  如果视觉读出比不过这个基线，说明「读图」这件事本身没有贡献，
  之后所有读出结构的比较都只是在噪声里比。

三个基线（都按 5 折 world-held-out，与主实验同折）：
  1. persistence : pred[t+k] = body[t]            （纯保持，0 参数）
  2. mean        : pred[t+k] = 训练折均值          （常数预测）
  3. body7_mlp   : 7 维数值 -> 12x3 的小 MLP       （不看图，有学习能力）

报分通道 R² / MSE（vx, vz, omega），口径与 diag_per_channel_r2.py 一致：
  基线 = 每折训练集均值。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\baselines_persistence.py ^
        --dataset G:\\...\\m0_policy_448_v6peak
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

CH = ("vx", "vz", "omega")


def r2(pred, act, mask, base_mean):
    """pred/act: (n,12,3)；返回每通道 R2 与 MSE（基线=训练折均值）。"""
    out = {}
    m = mask > 0
    for i, name in enumerate(CH):
        p, a = pred[:, :, i][m], act[:, :, i][m]
        sse = float(((p - a) ** 2).sum())
        sst = float(((a - base_mean[i]) ** 2).sum())
        out[name] = dict(mse=float(((p - a) ** 2).mean()),
                         r2=1.0 - sse / sst if sst > 0 else None)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default=r".venv_xpu\runs\baselines")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mlp-hidden", type=int, default=128)
    ap.add_argument("--mlp-epochs", type=int, default=300)
    a = ap.parse_args(argv)

    import torch
    import torch.nn as nn
    import train_policy_lora as T
    from probe_s1_baselines import load_world_map, make_folds, numeric7

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    worlds = np.array([load_world_map(ds).get(s["sid"], s["sid"]) for s in samples])
    act = np.stack([s["act"] for s in samples]).astype(np.float32)
    mask = np.stack([s["mask"] for s in samples]).astype(np.float32)
    num = np.array([numeric7(s) for s in samples], dtype=np.float32)
    # body_vx, body_vz 是 numeric7 的第 6、7 位（0-based 5, 6）
    body = num[:, 5:7]
    print("[data] n=%d worlds=%d" % (len(samples), len(set(worlds.tolist()))), flush=True)

    folds = make_folds(worlds, a.folds, a.seed)
    res = {"persistence": [], "mean": [], "body7_mlp": []}
    for fi, tw in enumerate(folds):
        te = np.where(np.isin(worlds, tw))[0]
        tra = np.where(~np.isin(worlds, tw))[0]
        hold = sorted(set(worlds[tra].tolist()))[0]
        inner = tra[np.where(worlds[tra] == hold)[0]]
        tr = np.setdiff1d(tra, inner)
        if len(te) == 0 or len(tr) == 0:
            continue
        mtr = mask[tr] > 0
        base_mean = (act[tr] * mtr[:, :, None]).sum(axis=(0, 1)) / mtr.sum()

        # 1) persistence：每步都填当前 body
        P1 = np.broadcast_to(body[te][:, None, :2], (len(te), 12, 2))
        P1 = np.concatenate([P1, np.zeros((len(te), 12, 1), np.float32)], axis=-1)
        res["persistence"].append(dict(fold=fi, **r2(P1, act[te], mask[te], base_mean)))

        # 2) mean
        P2 = np.broadcast_to(base_mean[None, None, :], (len(te), 12, 3)).copy()
        res["mean"].append(dict(fold=fi, **r2(P2, act[te], mask[te], base_mean)))

        # 3) 7 维 -> 12x3 小 MLP（不看图）
        torch.manual_seed(a.seed + fi)
        net = nn.Sequential(nn.Linear(7, a.mlp_hidden), nn.SiLU(),
                            nn.Linear(a.mlp_hidden, a.mlp_hidden), nn.SiLU(),
                            nn.Linear(a.mlp_hidden, 36))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=1e-4)
        mu, sd = num[tr].mean(0), num[tr].std(0) + 1e-8
        Xtr = torch.from_numpy(((num[tr] - mu) / sd).astype(np.float32))
        Ytr = torch.from_numpy(act[tr].reshape(len(tr), -1))
        Wtr = torch.from_numpy(mask[tr].astype(np.float32))
        for _ in range(a.mlp_epochs):
            perm = torch.randperm(len(tr))
            for s0 in range(0, len(tr), 512):
                b = perm[s0:s0 + 512]
                pred = net(Xtr[b]).view(-1, 12, 3)
                err = ((pred - Ytr[b].view(-1, 12, 3)) ** 2).sum(-1)
                loss = (err * Wtr[b]).sum() / (Wtr[b].sum() + 1e-8)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            Xte = torch.from_numpy(((num[te] - mu) / sd).astype(np.float32))
            P3 = net(Xte).view(-1, 12, 3).numpy()
        res["body7_mlp"].append(dict(fold=fi, **r2(P3, act[te], mask[te], base_mean)))
        print("[fold %d] persistence vz=%.4f  mean vz=%.4f  mlp vz=%.4f"
              % (fi, res["persistence"][-1]["vz"]["r2"],
                 res["mean"][-1]["vz"]["r2"], res["body7_mlp"][-1]["vz"]["r2"]), flush=True)

    summary = {}
    for k, rows in res.items():
        summary[k] = {ch: dict(r2_mean=float(np.mean([r[ch]["r2"] for r in rows])),
                               mse=float(np.mean([r[ch]["mse"] for r in rows])))
                      for ch in CH}
    print()
    print("%-14s %10s %10s %10s" % ("baseline", "vx R2", "vz R2", "omega R2"))
    for k in ("persistence", "mean", "body7_mlp"):
        s = summary[k]
        print("%-14s %10.4f %10.4f %10.4f"
              % (k, s["vx"]["r2_mean"], s["vz"]["r2_mean"], s["omega"]["r2_mean"]))

    out = dict(dataset=a.dataset, folds=a.folds, seed=a.seed,
               mlp=dict(hidden=a.mlp_hidden, epochs=a.mlp_epochs),
               folds_detail=res, summary=summary)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "baselines.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] %s" % (Path(a.out) / "baselines.json"))


if __name__ == "__main__":
    main()