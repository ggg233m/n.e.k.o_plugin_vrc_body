# -*- coding: utf-8 -*-
r"""视觉 token 消融（代理实验 B）：训练好的 vision_query 读出，在**缓存的视觉 token** 上做
黑化 / 空间置换 / 跨样本打乱 / 部分遮挡，测动作块的退化幅度。

为什么这是代理而不是真 black 图：
  真 black 图要重跑主干前向（23068 窗 x ~123 ms ~ 47 min）。本脚本直接在缓存 token 上干预，
  回答的是「读出到底有没有在用这些 token 的内容/结构」，不是「主干看到黑图会怎样」。
  两者不等价，结论必须按代理口径写。

为什么空间置换几乎必然无影响（可当自检）：
  VisionQueryReadout = vis_proj(Linear) -> softmax 注意力池化 -> LayerNorm，
  **没有任何位置编码**，对 112 个 token 是置换不变的。所以：
    * spatial_perm（样本内打乱 token 顺序）预期 == real  -> 用来验证「确实置换不变」
    * cross_shuffle（跨样本换 token）预期 << real          -> 说明它读的是内容不是存在性

用法::
    .venv_xpu\Scripts\python.exe research\tools\probe_vision_tokens_ablation.py ^
        --dataset G:\vrc_recording\vrc_model\dataset\m0_policy_448_v6peak ^
        --cache .venv_xpu\cache\vision_m0_policy_448_v6peak_05160a804eb4 ^
        --out .venv_xpu\runs\vision_ablation_v6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_readout_s2 as S2  # noqa: E402
from probe_s1_baselines import make_folds, numeric7  # noqa: E402


def build(a):
    samples = S2.T.build_index(Path(a.dataset), None if a.sessions == "all" else a.sessions.split(","))
    world_map = S2.load_world_map(Path(a.dataset))
    worlds = np.array([world_map.get(s["sid"], s["sid"]) for s in samples])
    cls = np.array([s["cls"] for s in samples])
    cache_index = json.loads((Path(a.cache) / "index.json").read_text(encoding="utf-8"))
    tokens = S2.load_tokens(Path(a.cache), cache_index, samples)
    num = np.array([numeric7(s) for s in samples], dtype=np.float32)
    act = np.stack([s["act"] for s in samples]).astype(np.float32)
    mask = np.stack([s["mask"] for s in samples]).astype(np.float32)
    return samples, worlds, cls, tokens, num, act, mask, cache_index


def ablate(kind: str, vis: np.ndarray, idx: np.ndarray, seed: int = 0) -> np.ndarray:
    """只对 idx 这批窗口做干预，返回 fp16 副本（不改原数组）。

    ⚠️ 2026-11-18：早先版本对整个 (23068,112,1024) 做 astype(float32) = 9.86 GiB 直接 OOM。
    现在**先按 idx 取子集再干预**：测试折约 4.6k 窗，fp16 约 1 GiB。模型内部自己 .float()。
    """
    rng = np.random.default_rng(seed)
    n, N, D = vis.shape
    if kind == "real":
        return np.ascontiguousarray(vis[idx])
    if kind == "zero":                      # 全黑：视觉整体缺失
        return np.zeros((len(idx), N, D), dtype=np.float16)
    if kind == "cross_shuffle":             # 内容错位：换成别的窗口的 token
        perm = rng.permutation(n)
        return np.ascontiguousarray(vis[perm[idx]])
    if kind == "spatial_perm":              # 样本内打乱 token 顺序（置换不变性自检）
        sub = np.ascontiguousarray(vis[idx])
        perm = np.stack([rng.permutation(N) for _ in range(len(idx))])
        return np.take_along_axis(sub, perm[:, :, None], axis=1)
    if kind == "token_mean":                # 换成该窗均值（保留幅度，去逐 token 变化）
        mu = vis[idx].mean(axis=1, keepdims=True)
        return np.repeat(mu.astype(np.float16), N, axis=1)
    if kind.startswith("zero_frac:"):       # 随机置零比例 p
        p = float(kind.split(":")[1])
        sub = np.ascontiguousarray(vis[idx])
        keep = (rng.random((len(idx), N)) >= p)[:, :, None]
        return (sub * keep).astype(np.float16)
    raise SystemExit("未知干预 %r" % kind)


def eval_subset(model, vis, num, act, mask, cls) -> dict:
    """在已经切好的子集上评估（vis/num/act/mask/cls 长度一致）。

    与 S2.evaluate 同口径（mse12_raw = 12 步 x vx/vz masked mse），
    但索引用局部 0..n-1，避免把全局测试折索引套到子集数组上。
    """
    local = np.arange(len(act))
    pred, _logit = S2.predict_all(model, vis, num, local)
    by_cls = {c: S2.mse_masked(pred[cls == c], act[cls == c], mask[cls == c], ch=2)
              for c in sorted(set(cls.tolist()))}
    idle_sel = cls == "idle"
    rec = (float((np.abs(pred[idle_sel][:, :S2.STOP_STEPS]).max(-1).max(-1) < S2.V_STILL).mean())
           if idle_sel.any() else None)
    return dict(mse12_raw=S2.mse_masked(pred, act, mask, ch=2),
                mse12_raw_3ch=S2.mse_masked(pred, act, mask, ch=3),
                by_class=by_cls, idle_mse12_raw=by_cls.get("idle"),
                stop_recall_raw=rec)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=r".venv_xpu\runs\vision_ablation_v6")
    ap.add_argument("--sessions", default="all")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--stop-hidden", type=int, default=64)
    ap.add_argument("--stop-weight", type=float, default=1.0)
    ap.add_argument("--q-dim", type=int, default=256)
    ap.add_argument("--n-query", type=int, default=4)
    ap.add_argument("--readout", default="vision_query",
                    choices=["vision_query", "spatial_grid"],
                    help="读出类型。spatial_grid 保留 8x14 空间槽位（等参数对照）")
    ap.add_argument("--grid-proj-dim", type=int, default=32,
                    help="spatial_grid 的逐槽位降维宽度（32≈等参数，128=不压维）")
    ap.add_argument("--grid-oh", type=int, default=8)
    ap.add_argument("--grid-slot-dropout", type=float, default=0.0,
                    help="spatial_grid 的整槽位 dropout 比例")
    ap.add_argument("--grid-ow", type=int, default=14)
    ap.add_argument("--vision-pos-emb-on", dest="vision_pos_emb", action="store_true",
                    default=False, help="开启视觉 token 位置编码（默认关）")
    ap.add_argument("--no-vision-pos-emb", dest="vision_pos_emb", action="store_false",
                    default=False,
                    help="关掉视觉 token 位置编码（复现旧行为）。默认开启")
    ap.add_argument("--n-windows", type=int, default=0)
    a = ap.parse_args(argv)

    t_all = time.perf_counter()
    samples, worlds, cls, tokens, num, act, mask, cache_index = build(a)
    row = tokens["row_of"]
    vis_b = tokens["big"] if np.array_equal(row, np.arange(len(row))) else tokens["big"][row]
    print("[data] n=%d cache_keys=%d vis=%s" % (len(samples), len(cache_index["keys"]), vis_b.shape), flush=True)

    folds = make_folds(worlds, a.folds, a.seed)
    n = len(samples)

    # 干预条件：real 是基准，其余都相对它报 Δ
    conds = ["real", "zero", "cross_shuffle", "spatial_perm", "token_mean",
             "zero_frac:0.25", "zero_frac:0.5", "zero_frac:0.75"]

    per_fold = []
    for fi, test_worlds in enumerate(folds):
        te = np.where(np.isin(worlds, test_worlds))[0]
        tr_all = np.where(~np.isin(worlds, test_worlds))[0]
        hold = sorted(set(worlds[tr_all].tolist()))[0]
        inner = tr_all[np.where(worlds[tr_all] == hold)[0]]
        tr = np.setdiff1d(tr_all, inner)
        if len(te) == 0 or len(tr) == 0 or len(inner) == 0:
            print("[fold %d] 空折，跳过" % fi, flush=True)
            continue

        mu, sd = num[tr].mean(0), num[tr].std(0) + 1e-8
        num_std = (num - mu) / sd
        cfg = dict(fold=fi, worlds_test=list(test_worlds), seed=a.seed + fi,
                   epochs=a.epochs, patience=a.patience, batch=a.batch, lr=a.lr,
                   weight_decay=a.weight_decay, stop_hidden=a.stop_hidden,
                   stop_weight=a.stop_weight, q_dim=a.q_dim, n_query=a.n_query,
                   use_stop=True, num_dim=int(num.shape[1]),
                   pos_emb=bool(a.vision_pos_emb),
                   grid_proj_dim=int(a.grid_proj_dim),
                   grid_oh=int(a.grid_oh), grid_ow=int(a.grid_ow),
                   grid_slot_dropout=float(a.grid_slot_dropout))

        # 只用 real 训练（与线上一致），再在测试折上做干预
        r = S2.train_one(a.readout, vis_b, num_std, act, mask, cls,
                         tr, te, inner, cfg)
        model, thresh = r["model"], r["stop_thresh"]

        # 训练后可学习权重的范数：判断「梯度到底想不想用这份参数」
        _wn = {}
        _rd = getattr(model, "readout", None)
        if _rd is not None and getattr(_rd, "pos_emb", None) is not None:
            _pe = _rd.pos_emb.detach()
            _wn["pos_emb_norm"] = float(_pe.norm())
            _wn["pos_emb_per_token_norm"] = float(_pe.norm(dim=1).mean())
            _wn["pos_emb_mean"] = float(_pe.mean())
            _wn["pos_emb_std"] = float(_pe.std())
        if _rd is not None and hasattr(_rd, "vis_proj"):
            _wn["vis_proj_weight_norm"] = float(_rd.vis_proj.weight.detach().norm())
        if _rd is not None and hasattr(_rd, "proj"):
            _wn["grid_proj_weight_norm"] = float(_rd.proj.weight.detach().norm())
            _wn["grid_fc_weight_norm"] = float(_rd.fc.weight.detach().norm())
        res = dict(fold=fi, worlds_test=list(test_worlds), n_eval=int(len(te)),
                   best_epoch=r["best_epoch"], params=r["params"], weight_norms=_wn, conds={})
        for ci, cond in enumerate(conds):
            v = ablate(cond, vis_b, te, seed=a.seed * 100 + ci)
            # ⚠️ v 只是 te 子集，索引必须用 0..len(te)-1（不能直接交给 evaluate 用全局 te）
            m = eval_subset(model, v, num_std[te], act[te], mask[te], cls[te])
            res["conds"][cond] = dict(
                mse12_raw=m["mse12_raw"],
                mse12_raw_3ch=m["mse12_raw_3ch"],
                by_class=m.get("by_class"),
                stop_recall_raw=m.get("stop_recall_raw"))
        base = res["conds"]["real"]["mse12_raw"]
        for cond in conds:
            res["conds"][cond]["delta"] = res["conds"][cond]["mse12_raw"] - base
            res["conds"][cond]["pct"] = (100.0 * res["conds"][cond]["delta"] / base) if base else None
        per_fold.append(res)
        print("[fold %d] real=%.4f zero=%.4f(+%.1f%%) cross=%.4f(+%.1f%%) spatial=%.4f(+%.1f%%) "
              "mean=%.4f(+%.1f%%) z25=%.4f z50=%.4f z75=%.4f  %.1fs"
              % (fi, base,
                 res["conds"]["zero"]["mse12_raw"], res["conds"]["zero"]["pct"],
                 res["conds"]["cross_shuffle"]["mse12_raw"], res["conds"]["cross_shuffle"]["pct"],
                 res["conds"]["spatial_perm"]["mse12_raw"], res["conds"]["spatial_perm"]["pct"],
                 res["conds"]["token_mean"]["mse12_raw"], res["conds"]["token_mean"]["pct"],
                 res["conds"]["zero_frac:0.25"]["mse12_raw"], res["conds"]["zero_frac:0.5"]["mse12_raw"],
                 res["conds"]["zero_frac:0.75"]["mse12_raw"],
                 time.perf_counter() - t_all), flush=True)

    # 汇总
    agg = {}
    for cond in conds:
        vals = [f["conds"][cond]["mse12_raw"] for f in per_fold]
        pcts = [f["conds"][cond]["pct"] for f in per_fold if f["conds"][cond]["pct"] is not None]
        deltas = [f["conds"][cond]["delta"] for f in per_fold]
        _c3 = [f["conds"][cond].get("mse12_raw_3ch") for f in per_fold]
        _c3 = [v for v in _c3 if v is not None]
        agg[cond] = dict(mse12_mean=float(np.mean(vals)), mse12_std=float(np.std(vals)),
                         mse12_raw_3ch_mean=float(np.mean(_c3)) if _c3 else None,
                         mse12_raw_3ch_folds=_c3 if _c3 else None,
                         delta_mean=float(np.mean(deltas)),
                         pct_mean=float(np.mean(pcts)) if pcts else None,
                         # 5/5 折方向一致 = 每折都比 real 差
                         n_folds_worse=int(sum(1 for d in deltas if d > 0)),
                         folds=vals)
        if cond != "real":
            # 配对 t（逐折配对，样本量只有 5，只作参考不写"显著"）
            d = np.array(deltas, dtype=np.float64)
            agg[cond]["paired"] = dict(mean=float(d.mean()),
                                       std=float(d.std(ddof=1)) if len(d) > 1 else None,
                                       n=len(d))

    out = dict(config=dict(dataset=a.dataset, cache=a.cache,
                           cache_hash=cache_index.get("hash"), n_windows=n,
                           readout=a.readout, q_dim=a.q_dim, n_query=a.n_query,
                           vision_pos_emb=bool(a.vision_pos_emb),
                           grid_proj_dim=int(a.grid_proj_dim),
                           grid_oh=int(a.grid_oh), grid_ow=int(a.grid_ow),
                           grid_slot_dropout=float(a.grid_slot_dropout),
                           seed=a.seed, folds=a.folds,
                           method="cache-level token intervention (PROXY, not real black image)"),
               conds=conds, arms=agg, folds=per_fold,
               caveats=[
                   "代理实验：干预发生在缓存 token 上，不是真的把图置黑后重跑主干",
                   "spatial_perm 对 vision_query(无 pos_emb) 精确 == real（整链置换等变+池化）；"
                   "对 spatial_grid / pos_emb 应显著偏离 —— 偏离即证明位置结构生效",
                   "token_mean 保留每窗幅度、去掉逐 token 变化，是「内容 vs 结构」的分界",
                   "只有 5 折，paired t 不作显著性结论",
               ],
               elapsed_s=round(time.perf_counter() - t_all, 1))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] %s" % (Path(a.out) / "ablation.json"), flush=True)
    print("[summary] %-16s %8s %8s %6s" % ("cond", "mse12", "delta", "worse"))
    for cond in conds:
        v = agg[cond]
        print("[summary] %-16s %8.4f %+8.4f %3d/5"
              % (cond, v["mse12_mean"], v["delta_mean"], v["n_folds_worse"]), flush=True)


if __name__ == "__main__":
    main()
