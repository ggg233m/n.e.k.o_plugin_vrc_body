# -*- coding: utf-8 -*-
"""线性探针：LM 隐藏状态能否预测「往哪边绕」（2026-11-21）。

背景（用户 2026-11-21 的判断）：
  GameScaling 的「动作头」其实就是 LM head 输出动作文本，**没有单独的头**。
  现在 LM 冻着、只从隐藏层接一个小读出，等于没用上它在游戏里学到的操控能力。
  「视觉没增益」可能正是因为这一点。

本探针回答：**特征里有没有避障信息**。
  能预测 -> 问题在读出结构（还有救，改读出即可）
  不能     -> 问题在特征本身（要换编码器 / 开 LoRA）

标签（都从轨迹自动生成，不需要人工标）：
  y_turn : 「要往哪边绕」= 路点方位角符号（左/右，二分类，只用 |方位角|>15° 的样本）
  y_open : 「前方是否可通行」= 未来 1.2s 实际走了多远（连续回归）

特征：末位 token 的 hidden（1024 维），来自 --extract-hidden 缓存。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_hidden_turn.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def ridge_fit(X, y, alpha=1.0):
    d = X.shape[1]
    A = X.T @ X + alpha * np.eye(d)
    b = X.T @ y
    return np.linalg.solve(A, b)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--hidden", default=r".venv_xpu\cache\hidden_m0_policy_448_v6peak")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0])
    ap.add_argument("--out", default=r".venv_xpu\runs\hidden_turn")
    a = ap.parse_args(argv)

    import train_policy_lora as T
    from probe_s1_baselines import load_world_map, make_folds, numeric7

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    worlds = np.array([load_world_map(ds).get(s["sid"], s["sid"]) for s in samples])
    num = np.array([numeric7(s) for s in samples], dtype=np.float32)
    act = np.stack([s["act"] for s in samples]).astype(np.float32)
    mask = np.stack([s["mask"] for s in samples]).astype(np.float32)

    # 隐藏缓存（按 manifest 子集）
    hdir = Path(a.hidden)
    idx_p = hdir / "index.json"
    if not idx_p.exists():
        print("no hidden cache at %s" % hdir)
        return
    hidx = json.loads(idx_p.read_text(encoding="utf-8"))
    keys = hidx.get("keys")
    if keys is None:
        print("hidden index 缺 keys，无法对齐");
        return
    key2row = {k: i for i, k in enumerate(keys)}
    # 拼 hidden 矩阵
    parts, order = [], []
    for i, s in enumerate(samples):
        k = "%s|%.4f" % (s["sid"], float(s["t"]))
        r = key2row.get(k)
        if r is None:
            continue
        parts.append((s["sid"], r))
        order.append(i)
    print("[align] %d / %d samples have hidden" % (len(order), len(samples)))
    if not order:
        return
    H = np.zeros((len(order), 1024), dtype=np.float32)
    per_sess = {}
    for (sid, r), _ in zip(parts, order):
        per_sess.setdefault(sid, []).append(r)
    # ⚠️ keys 是**全局顺序**，每场 .npy 是**该场局部行号**（按 keys 里该场出现的次序）。
    # 早先直接用全局行号索引局部文件 => IndexError。
    for sid, rows in per_sess.items():
        f = hdir / ("%s.npy" % sid)
        if not f.exists():
            print("  missing %s" % f)
            continue
        arr = np.load(f, mmap_mode="r")
        loc = {r3: k for k, r3 in enumerate(sorted(rows))}
        sel = [j for j, (s2, _) in enumerate(parts) if s2 == sid]
        for jj, r3 in zip(sel, sorted(rows)):
            H[jj] = arr[loc[r3]]
    X = H
    xs = X.std(0) + 1e-6
    Xn = (X - X.mean(0)) / xs

    sub = np.array(order)
    dx = num[sub, 0]
    dz = num[sub, 1]
    ang = np.degrees(np.arctan2(dx, np.maximum(dz, 1e-6)))
    # y_turn: 只用 |方位角|>15 的样本
    turn_mask = np.abs(ang) > 15.0
    y_turn = (ang > 0).astype(np.float32)     # 1 = 目标在右
    # y_open: 未来 1.2s 前两步的实际位移量
    y_open = np.hypot(act[sub, 0, 0], act[sub, 0, 1]).astype(np.float32)

    w_sub = worlds[sub]
    folds = make_folds(w_sub, 5, 0)
    print()
    print("=== y_turn (目标在左/右, |方位角|>15 deg) ===")
    best = None
    for alpha in a.alpha:
        accs, base_accs = [], []
        for tw in folds:
            te = np.isin(w_sub, tw) & turn_mask
            tr = (~np.isin(w_sub, tw)) & turn_mask
            if te.sum() < 30 or tr.sum() < 100:
                continue
            w = ridge_fit(Xn[tr], y_turn[tr], alpha)
            p = (Xn[te] @ w) > 0.5
            accs.append(float((p == (y_turn[te] > 0.5)).mean()))
            _maj = y_turn[tr].mean() > 0.5
            base_accs.append(float((_maj == (y_turn[te] > 0.5)).mean()))
        if not accs:
            continue
        acc = float(np.mean(accs));
        bacc = float(np.mean(base_accs))
        print("  alpha=%-6g acc=%.4f  majority_baseline=%.4f  gain=%+.4f"
              % (alpha, acc, bacc, acc - bacc))
        if best is None or acc - bacc > best[1]:
            best = (alpha, acc - bacc, acc, bacc)
    if best:
        print("  best: alpha=%g acc=%.4f base=%.4f" % (best[0], best[2], best[3]))

    print()
    print("=== y_open (未来 0.1s 位移量, 回归 R2) ===")
    for alpha in a.alpha:
        r2s = []
        for tw in folds:
            te = np.isin(w_sub, tw)
            tr = ~te
            if te.sum() < 30 or tr.sum() < 100:
                continue
            w = ridge_fit(Xn[tr], y_open[tr], alpha)
            p = Xn[te] @ w
            sse = float(((p - y_open[te]) ** 2).sum())
            sst = float(((y_open[te] - y_open[tr].mean()) ** 2).sum())
            r2s.append(1 - sse / sst if sst > 0 else 0.0)
        if r2s:
            print("  alpha=%-6g R2=%.4f" % (alpha, float(np.mean(r2s))))
    print()
    print("解读：")
    print("  y_turn 明显高于多数类基线 => 隐藏状态里有「往哪边绕」的信息")
    print("  y_open R2 明显 > 0      => 有「前方是否可通行」的信息")
    print("  两者都不行 => 特征本身缺避障信息，要换编码器或开 LoRA")

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "probe.json").write_text(json.dumps(dict(
        n=len(order), best_turn=(None if not best else dict(
            alpha=best[0], acc=best[2], baseline=best[3]))), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()