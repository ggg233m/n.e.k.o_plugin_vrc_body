# -*- coding: utf-8 -*-
"""动作可解码性探针（2026-11-19）。

回答：冻结视觉 token 里，**到底有没有 vx / vz / omega 的信息**？

这和 per_channel_r2 不同：那个测的是「训好的读出预测得好不好」，
这个测的是「特征里有没有信息」——如果探针都解不出来，换架构也没用。

口径：
  * 特征：视觉 token 池化（mean / max），**减样本内均值后**再拼（去共享大分量）
  * 目标：该窗口的 body 速度（body_vx / body_vz）与下一拍 omega 标签均值
  * 切分：按会话（session）留出，杜绝同场泄漏
  * 对照：打乱标签，应 ≈ 0

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_action_decodability.py ^
        --cache .venv_xpu\\cache\\vision_m0_policy_448_v6peak_05160a804eb4 --n-samples 1500
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_data(dataset, cache, n_max, n_sessions):
    import train_policy_lora as T
    from probe_s1_baselines import sample_key
    samples = T.build_index(Path(dataset), None)
    idx = json.loads((Path(cache) / "index.json").read_text(encoding="utf-8"))
    key2row = {k: i for i, k in enumerate(idx["keys"])}
    # 必须读**全部** session：key2row 是相对整个 big 数组的索引（只读前几个会错位）
    all_sess = list(idx["sessions"].keys())
    parts = []
    for s in all_sess:
        a = np.load(Path(cache) / idx["sessions"][s]["file"], mmap_mode="r")
        parts.append(np.asarray(a, dtype=np.float32))
    big = np.concatenate(parts, axis=0)
    # 按 session 分层取：否则 n_max 会被第一个 session 吃光，留出集为空
    idxs = []
    by_sess = {}
    for i, s in enumerate(samples):
        if sample_key(s) in key2row:
            by_sess.setdefault(s["sid"], []).append(i)
    n_sess = len(by_sess)
    per = max(1, n_max // max(1, n_sess))
    for s, lst in by_sess.items():
        idxs.extend(lst[:per])
    idxs = sorted(idxs)
    rows = np.asarray([key2row[sample_key(samples[i])] for i in idxs])
    sel = [samples[i] for i in idxs]
    return big[rows], sel, big.shape


def featurize(X):
    """(n,112,1024) -> (n,2048)：减样本内均值后的 mean+max 池化。"""
    Z = X - X.mean(axis=1, keepdims=True)
    return np.concatenate([Z.mean(axis=1), Z.max(axis=1)], axis=1)


def ridge(Xtr, Ytr, Xte, Yte, alpha=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd
    B = (Xte - mu) / sd
    W = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ Ytr)
    P = B @ W
    sse = float(((Yte - P) ** 2).sum())
    sst = float(((Yte - Yte.mean(0)) ** 2).sum())
    return 1.0 - sse / sst, P


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=r".venv_xpu\runs\action_probe")
    ap.add_argument("--n-samples", type=int, default=1500)
    ap.add_argument("--n-sessions", type=int, default=5, help="留出几个 session 做测试")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    X, samples, shape = load_data(a.dataset, a.cache, a.n_samples, a.n_sessions)
    print("[data] tokens=%s samples=%d" % (shape, len(samples)), flush=True)

    F = featurize(X)
    sess = np.array([s["sid"] for s in samples], dtype=object)

    # 目标：本体速度（vx, vz）与下一拍 omega 的块均值
    vx = np.array([float((s.get("body") or (0.0, 0.0))[0]) for s in samples], np.float64)
    vz = np.array([float((s.get("body") or (0.0, 0.0))[1]) for s in samples], np.float64)
    om = np.array([float(np.asarray(s["act"])[:, 2].mean()) for s in samples], np.float64)
    Y = np.stack([vx, vz, om], 1)

    usess = np.array(sorted(set(sess.tolist())), dtype=object)
    print("[split] sessions in sample = %d, n=%d" % (len(usess), len(sess)), flush=True)
    rng = np.random.default_rng(a.seed)
    rng.shuffle(usess)
    k = max(1, len(usess) // 5)
    te_sess = set(usess[:k].tolist())
    is_te = np.array([s in te_sess for s in sess])

    res = {}
    for i, name in enumerate(["vx", "vz", "omega"]):
        y = Y[:, i:i+1]
        ym, ys = y[~is_te].mean(), y[~is_te].std() + 1e-8
        yn = (y - ym) / ys
        r2, _ = ridge(F[~is_te], yn[~is_te], F[is_te], yn[is_te])
        # 打乱对照
        r2s, _ = ridge(F[~is_te], yn[~is_te][rng.permutation(int((~is_te).sum()))],
                       F[is_te], yn[is_te])
        res[name] = dict(r2=float(r2), r2_shuffled=float(r2s),
                         target_std=float(y.std()), target_mean=float(y.mean()))
        print("  %-6s R2=%+.4f  (shuffled %+.4f)  target std=%.4f"
              % (name, r2, r2s, y.std()), flush=True)

    out = dict(config=dict(dataset=a.dataset, cache=a.cache, n_samples=int(len(samples)),
                           sessions=int(len(usess)), seed=a.seed,
                           feats="demean + mean/max pool (2048d)"),
               probe=res,
               verdict=("特征里有动作信息" if res["vx"]["r2"] > 0.05 or res["omega"]["r2"] > 0.05
                        else "vx/omega 在冻结特征里基本不可解码"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[verdict] %s" % out["verdict"], flush=True)


if __name__ == "__main__":
    main()