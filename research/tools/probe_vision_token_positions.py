# -*- coding: utf-8 -*-
r"""视觉 token 位置可解码性探针（2026-11-19）。

回答一个问题：ViT 输出的 112 个 token 里，**空间位置 (row, col) 还能不能线性解码出来**？

为什么必须先减样本内均值再算 cos：
  ViT 输出常有一个**所有 token 共享的大分量**（outlier 维度）。不减均值时，
  任意两个 token 的余弦相似度都会被这个大分量抬高，看起来「空间信息被混没了」，
  但那个高相似度可能只来自共享偏移。所以三口径一起报：
    raw        —— 不减均值（会被共享分量污染，仅作对照）
    demean     —— 减掉每个样本内 112 个 token 的均值
    demean_pca —— 减均值后再 PCA 去掉前 k 个主成分（进一步去公共分量）

为什么用线性探针而不是看 cos：
  cos 高不代表位置不可解码。只要存在**任何线性方向**把 token 映射到 (row, col)，
  位置信息就还在，问题就落在读出头「没用上」而不是 ViT「没提供」。

判据：
  * probe R² 明显 > 打乱标签的对照 ⇒ 位置线性可解码，位置信息在 token 里
  * probe R² ≈ 打乱对照      ⇒ 位置信息确实已被 ViT 混合掉

用法::
    .venv_xpu\Scripts\python.exe research\tools\probe_vision_token_positions.py ^
        --cache .venv_xpu\cache\vision_m0_policy_448_v6peak_05160a804eb4 ^
        --n-samples 2000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

GRID_H, GRID_W = 8, 14


def load_tokens(cache_dir: Path, n_max: int, n_sessions: int):
    """按会话顺序 mmap 读取前 n_max 个样本的 token，返回 (X, sess_of_row)。"""
    idx = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    sess = list(idx["sessions"].keys())[:n_sessions]
    parts, sess_of = [], []
    got = 0
    for s in sess:
        info = idx["sessions"][s]
        a = np.load(cache_dir / info["file"], mmap_mode="r")
        take = min(a.shape[0], max(1, n_max // max(1, len(sess))))
        parts.append(np.asarray(a[:take], dtype=np.float32))
        sess_of.append(np.full(take, s, dtype=object))
        got += take
        if got >= n_max:
            break
    X = np.concatenate(parts, axis=0)[:n_max]
    S = np.concatenate(sess_of, axis=0)[:n_max]
    return X, S


def cos_stats(X: np.ndarray) -> dict:
    """样本内 token 两两 cos 的三口径统计。"""
    out = {}
    n = min(len(X), 200)
    for tag, arr in (("raw", X),):
        V = arr.reshape(-1, arr.shape[-1])
        Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
        S = np.stack([Vn[i * 112:(i + 1) * 112] @ Vn[i * 112:(i + 1) * 112].T for i in range(n)])
        off = S[:, ~np.eye(112, dtype=bool)]
        out[tag] = dict(mean=float(off.mean()), p50=float(np.percentile(off, 50)),
                        p95=float(np.percentile(off, 95)), max=float(off.max()))
    Z = X - X.mean(axis=1, keepdims=True)
    V = Z.reshape(-1, Z.shape[-1])
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
    S = np.stack([Vn[i * 112:(i + 1) * 112] @ Vn[i * 112:(i + 1) * 112].T for i in range(n)])
    off = S[:, ~np.eye(112, dtype=bool)]
    out["demean"] = dict(mean=float(off.mean()), p50=float(np.percentile(off, 50)),
                         p95=float(np.percentile(off, 95)), max=float(off.max()))
    return out, Z


def outlier_dims(X: np.ndarray, top: int = 8) -> dict:
    """找出「所有 token 共享的大分量」维度：跨 token 均值远大于偏离幅度。"""
    m = X.mean(axis=(0, 1))                       # (D,)
    s = X.std(axis=(0, 1))                        # (D,)
    ratio = np.abs(m) / (s + 1e-8)
    order = np.argsort(-ratio)[:top]
    return dict(top_dims=[int(i) for i in order],
                mean_abs=[float(np.abs(m[i])) for i in order],
                std=[float(s[i]) for i in order],
                ratio=[float(ratio[i]) for i in order],
                frac_dims_ratio_gt2=int((ratio > 2).sum()))


def ridge_probe(Xtr, Ytr, Xte, Yte, alpha: float = 1.0):
    """闭式 ridge。返回 (R², 预测)。Y 已标准化。"""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd
    B = (Xte - mu) / sd
    d = A.shape[1]
    W = np.linalg.solve(A.T @ A + alpha * np.eye(d), A.T @ Ytr)
    P = B @ W
    ss_res = float(((Yte - P) ** 2).sum())
    ss_tot = float(((Yte - Yte.mean(0)) ** 2).sum())
    return 1.0 - ss_res / (ss_tot + 1e-12), P


def position_probe(Z: np.ndarray, S, seed: int = 0, n_pca: int = 128) -> dict:
    """从 token 向量回归 (row, col)。**按会话切分**训练/测试，杜绝同场泄漏。

    token 顺序 = 行优先（k = row*W + col），已由 qwen3_5 get_vision_position_ids 的
    indexing='ij' + reshape 确认。
    """
    n = len(Z)
    rows = np.repeat(np.arange(GRID_H), GRID_W)
    cols = np.tile(np.arange(GRID_W), GRID_H)
    F = Z.reshape(-1, Z.shape[-1])                        # (n*112, D)
    Y = np.stack([rows, cols], 1).astype(np.float64)      # (112, 2)
    Y = np.tile(Y, (n, 1))                                # (n*112, 2)
    grp = np.repeat(np.arange(n), 112)

    # 按会话切分：留出整个 session
    usess = np.array(sorted(set(S.tolist())), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(usess)
    k = max(1, len(usess) // 5)
    te_sess = set(usess[:k].tolist())
    is_te = np.array([s in te_sess for s in S], dtype=bool)
    te_rows = np.repeat(is_te, 112)
    tr_rows = ~te_rows

    # 只用训练集拟合 PCA，避免任何形式的泄漏
    from numpy.linalg import svd
    mu = F[tr_rows].mean(0)
    Xc = F[tr_rows] - mu
    # 用训练集协方差的 top-k 主成分
    C = (Xc.T @ Xc) / max(1, len(Xc))
    w, Vv = np.linalg.eigh(C)
    order = np.argsort(-w)[:n_pca]
    P = Vv[:, order]

    Atr = (F[tr_rows] - mu) @ P
    Ate = (F[te_rows] - mu) @ P
    ytr = Y[tr_rows].copy()
    yte = Y[te_rows].copy()
    ym, ys = ytr.mean(0), ytr.std(0) + 1e-8
    r2, _ = ridge_probe(Atr, (ytr - ym) / ys, Ate, (yte - ym) / ys, alpha=1.0)

    # 对照：打乱标签（同分布下应 ≈ 0）
    rng2 = np.random.default_rng(seed + 1)
    ytr_s = ytr[rng2.permutation(len(ytr))]
    ym2, ys2 = ytr_s.mean(0), ytr_s.std(0) + 1e-8
    r2_shuf, _ = ridge_probe(Atr, (ytr_s - ym2) / ys2, Ate, (yte - ym2) / ys2, alpha=1.0)

    return dict(r2=r2, r2_shuffled_labels=r2_shuf,
                n_train=int(tr_rows.sum()), n_test=int(te_rows.sum()),
                test_sessions=sorted(te_sess), n_pca=n_pca)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=r".venv_xpu\runs\vision_token_probe")
    ap.add_argument("--n-samples", type=int, default=2000)
    ap.add_argument("--n-sessions", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-pca", type=int, default=128)
    a = ap.parse_args(argv)

    X, S = load_tokens(Path(a.cache), a.n_samples, a.n_sessions)
    print("[data] X=%s sessions=%d" % (X.shape, len(set(S.tolist()))), flush=True)

    cos, Z = cos_stats(X)
    outl = outlier_dims(X)
    print("[cos] raw    mean=%.4f p95=%.4f" % (cos["raw"]["mean"], cos["raw"]["p95"]), flush=True)
    print("[cos] demean mean=%.4f p95=%.4f" % (cos["demean"]["mean"], cos["demean"]["p95"]), flush=True)
    print("[outlier] top dims=%s  dims(|mean|/std>2)=%d"
          % (outl["top_dims"], outl["frac_dims_ratio_gt2"]), flush=True)

    pr = position_probe(Z, S, seed=a.seed, n_pca=a.n_pca)
    print("[probe] R2 = %.4f   (shuffled labels R2 = %.4f)  train=%d test=%d"
          % (pr["r2"], pr["r2_shuffled_labels"], pr["n_train"], pr["n_test"]), flush=True)

    res = dict(config=dict(cache=a.cache, n_samples=int(len(X)),
                           n_sessions=int(len(set(S.tolist()))),
                           grid=[GRID_H, GRID_W], seed=a.seed, n_pca=a.n_pca,
                           token_order="row-major: k = row*W + col "
                                       "(qwen3_5 get_vision_position_ids, indexing='ij')"),
               cos=cos, outlier_dims=outl, position_probe=pr,
               verdict=("POSITION_DECODABLE: 位置线性可解码（R2 远高于打乱对照），"
                        "位置信息在 token 里，瓶颈在读出头没用上"
                        if pr["r2"] > 0.10 and pr["r2"] > 3 * max(pr["r2_shuffled_labels"], 1e-3)
                        else "POSITION_MIXED: 位置线性不可解码，ViT 输出确实已把空间混合掉") )
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "probe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[verdict] %s" % res["verdict"], flush=True)
    print("[done] %s" % (Path(a.out) / "probe.json"), flush=True)


if __name__ == "__main__":
    main()
