# -*- coding: utf-8 -*-
"""线性探针 v2（2026-11-21 修 bug + 按用户意见重设计）。

v1 的三个 bug（用户指出）：
  1. **没有截距**：ridge 只拟合过原点，y_open 的均值非零时 R² 必然爆负（-14.2）
  2. **按样本随机划分**：同一段轨迹的相邻帧高度相关，
     必须**按片段/世界划**，否则测试集泄漏训练集
  3. **y_open 是连续量却当回归**，且量纲未标准化 -> R² 数值无意义

修正后的设计：
  * 特征：图像 token 的**均值池化**（112x1024 -> 1024）与末位 hidden，两路都试
  * 划分：**按世界**（与主实验同折），杜绝泄漏
  * 截距：显式加一列 1
  * 标签：
      y_detour_side : 「接下来往哪边绕」= 路点方位角（|ang|>15 度的样本），二分类
      y_open_bin    : 「前方是否可通行」= 下一步位移 > 中位数，**二分类**
  * 指标：平衡准确率（类别不平衡）+ 多数类基线

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_hidden_v2.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def ridge_fit(X, y, alpha):
    """X 已含截距列（最后一列为 1）。"""
    d = X.shape[1]
    reg = alpha * np.eye(d)
    reg[-1, -1] = 0.0            # 不惩罚截距
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def bal_acc(y_true, y_pred):
    """两类平衡准确率。"""
    accs = []
    for c in (0, 1):
        m = y_true == c
        if m.sum() == 0:
            continue
        accs.append(float((y_pred[m] == c).mean()))
    return float(np.mean(accs)) if accs else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--hidden", default=r".venv_xpu\cache\hidden_m0_policy_448_v6peak_full")
    ap.add_argument("--vis-cache", default=r".venv_xpu\cache\vision_m0_policy_448_v11rpos_8ecaf2425064")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0])
    ap.add_argument("--out", default=r".venv_xpu\runs\hidden_v2")
    a = ap.parse_args(argv)

    import train_policy_lora as T
    from probe_s1_baselines import load_world_map, make_folds, numeric7

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    worlds = np.array([load_world_map(ds).get(s["sid"], s["sid"]) for s in samples])
    num = np.array([numeric7(s) for s in samples], dtype=np.float32)
    act = np.stack([s["act"] for s in samples]).astype(np.float32)

    # ---- 标签（按用户建议重设计）----
    dx, dz = num[:, 0], num[:, 1]
    ang = np.degrees(np.arctan2(dx, np.maximum(dz, 1e-6)))
    turn_mask = np.abs(ang) > 15.0
    y_side = (ang > 0).astype(np.int32)          # 1 = 路点在右
    step_disp = np.hypot(act[:, 0, 0], act[:, 0, 1])
    med = float(np.median(step_disp))
    y_open = (step_disp > med).astype(np.int32)  # 1 = 前方走得动

    print("[labels] turn_mask=%d/%d (%.1f%%)  y_side mean=%.3f"
          % (turn_mask.sum(), len(samples), 100 * turn_mask.mean(), y_side[turn_mask].mean()))
    print("[labels] y_open: median=%.3f  pos_rate=%.3f" % (med, y_open.mean()))

    # ---- 特征 ----
    feats = {}

    # A) 末位 hidden
    hdir = Path(a.hidden)
    idx_p = hdir / "index.json"
    if idx_p.exists():
        hidx = json.loads(idx_p.read_text(encoding="utf-8"))
        keys = hidx.get("keys")
        if keys:
            key2row = {k: i for i, k in enumerate(keys)}
            H = np.zeros((len(samples), 1024), dtype=np.float32)
            ok = np.zeros(len(samples), dtype=bool)
            per = {}
            for i, s in enumerate(samples):
                k = "%s|%.4f" % (s["sid"], float(s["t"]))
                r = key2row.get(k)
                if r is not None:
                    per.setdefault(s["sid"], []).append((i, r))
            for sid, pairs in per.items():
                f = hdir / ("%s.npy" % sid)
                if not f.exists():
                    continue
                arr = np.load(f, mmap_mode="r")
                rows = sorted(r for _, r in pairs)
                loc = {r: j for j, r in enumerate(rows)}
                for i, r in pairs:
                    H[i] = arr[loc[r]]
                    ok[i] = True
            feats["hidden_last"] = (H, ok)
            print("[feat] hidden_last ready: %d" % ok.sum())

    # B) 视觉 token 均值池化
    vdir = Path(a.vis_cache)
    if vdir.exists():
        V = np.zeros((len(samples), 1024), dtype=np.float32)
        okv = np.zeros(len(samples), dtype=bool)
        bysid = {}
        for i, s in enumerate(samples):
            bysid.setdefault(s["sid"], []).append(i)
        for sid, idxs in bysid.items():
            f = vdir / ("%s.npy" % sid)
            if not f.exists():
                continue
            arr = np.load(f, mmap_mode="r")
            if arr.shape[0] != len(idxs):
                print("  [warn] %s rows %d != samples %d" % (sid, arr.shape[0], len(idxs)))
                continue
            V[idxs] = np.asarray(arr, np.float32).mean(axis=1)   # 112x1024 -> 1024
            okv[idxs] = True
        feats["vision_mean"] = (V, okv)
        print("[feat] vision_mean ready: %d" % okv.sum())

    if not feats:
        print("no features")
        return

    folds = make_folds(worlds, 5, 0)

    def probe(name, X, valid, y, mask_task):
        rows = []
        for alpha in a.alpha:
            accs, bases = [], []
            for tw in folds:
                te_m = np.isin(worlds, tw) & valid & mask_task
                tr_m = (~np.isin(worlds, tw)) & valid & mask_task
                if te_m.sum() < 30 or tr_m.sum() < 200:
                    continue
                mu, sd = X[tr_m].mean(0), X[tr_m].std(0) + 1e-6
                Xtr = np.concatenate([(X[tr_m] - mu) / sd, np.ones((tr_m.sum(), 1))], 1)
                Xte = np.concatenate([(X[te_m] - mu) / sd, np.ones((te_m.sum(), 1))], 1)
                w = ridge_fit(Xtr, y[tr_m].astype(np.float64), alpha)
                pred = (Xte @ w) > 0.5
                accs.append(bal_acc(y[te_m], pred.astype(np.int32)))
                maj = int(round(float(y[tr_m].mean()) > 0.5))
                bases.append(bal_acc(y[te_m], np.full(int(te_m.sum()), maj, np.int32)))
            if not accs:
                continue
            rows.append(dict(alpha=alpha, bal_acc=float(np.mean(accs)),
                             baseline=float(np.mean(bases))))
        if not rows:
            return None
        best = max(rows, key=lambda r: r["bal_acc"] - r["baseline"])
        print("  %-14s best alpha=%-6g bal_acc=%.4f  baseline=%.4f  gain=%+.4f"
              % (name, best["alpha"], best["bal_acc"], best["baseline"],
                 best["bal_acc"] - best["baseline"]))
        return best

    print()
    print("=== probe 1: turn side (goal left/right, |ang|>15deg) ===")
    for name, (X, valid) in feats.items():
        probe(name, X, valid, y_side, turn_mask)

    print()
    print("=== probe 2: open ahead (step displacement > median) ===")
    for name, (X, valid) in feats.items():
        probe(name, X, valid, y_open, np.ones(len(samples), bool))

    Path(a.out).mkdir(parents=True, exist_ok=True)
    print()
    print("[note] 划分按世界（同主实验折），有截距，二分类平衡准确率")


if __name__ == "__main__":
    main()