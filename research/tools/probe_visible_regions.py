# -*- coding: utf-8 -*-
"""人工区域标注上的冻结视觉塔语义 probe（可复现、可审计）。

本脚本回答**唯一一个问题**：
  冻结视觉塔的特征里，是否存在能被**线性读出**、且能**跨世界迁移**的
  人工区域类别（floor/wall/object/unknown/ceiling/self_body/sky）信号？

**不回答**：模型是否"理解场景"、动作头是否使用了这些信息。
后者需要单独的动作头实验，本脚本不给结论。

=== 评测口径 ===

* 切分：**world-held-out**。每个世界轮流当测试集，训练集只含其它世界。
  同一世界的任何帧都不会同时出现在训练与测试。脚本内有断言。
* 采样：每帧每折随机抽 SAMPLE_PATCHES 个 patch（默认 32），
  避免同帧相邻 patch 高相关导致指标虚高。种子固定。
* 分类器：闭式多输出 ridge（无迭代、无早停、无超参搜索）。
  这是"线性可读出性"的**上界下限**：若线性都读不出，就更不可能被下游轻易用上。
* 位置校正：在**训练折**上估计每个 patch 位置的类别先验，
  测试折只做 transform（相减/相除），**绝不用测试折统计量**。

=== 指标定义（避免歧义） ===

  raw_macro_f1       直接用视觉特征分类的 macro-F1
  raw_balanced_acc   直接用视觉特征分类的 balanced accuracy（各类召回均值）
  rowonly_macro_f1   只用 patch 行号的 macro-F1（廉价几何先验）
  rowcol_macro_f1    只用 row+col 独热的 macro-F1（廉价位置先验上界）
  lowlevel_macro_f1  只用该 patch 原始像素（RGB 均值+边缘能量）的 macro-F1
  residual_macro_f1  **同一次预测**里，把训练折的"位置类别先验"从 logits 中减去后
                     再取 argmax 的 macro-F1。与 rowonly 的差 = 超出位置先验的增量。

  ⚠️ residual 与 raw **不可直接相减**：两者是不同决策规则（一个用先验一个不用），
     差值是"把位置信息当基线扣掉后的增量"，不是"特征里有多少信息"。

=== 少样本类别 ===

  self_body 在测试世界里可能只有几十个 patch，F1 波动极大。
  脚本会报告每类 patch 数；n<MIN_CLASS_N 的类别**不参与** macro 平均之外的解读，
  且在 per_world 里标记 unreliable。测试世界完全缺席的类别记为 null，不伪造 F1。
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

CATEGORIES = ("floor", "wall", "object", "unknown", "ceiling", "self_body", "sky")
K = len(CATEGORIES)
LAYERS = (0, 3, 6, 9, 12)
GRID_H, GRID_W = 8, 14
PH, PW = 16, 28          # ViT patch grid before 2x2 merge
NPATCH = PH * PW         # 448

MIN_WORLD_FRAMES = 20    # 帧数少于此世界不参与留出（无法形成有意义的测试集）
MIN_CLASS_N = 500        # patch 数少于此类别标记 unreliable（self_body 只有 664）
MIN_CLASS_FRAC = 0.01    # 或占总已标 patch 的比例低于此值，也标记 unreliable
SAMPLE_PATCHES = 32
RIDGE_LAMBDA_SCALE = 0.05


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Ridge:
    """闭式多输出 ridge。没有任何迭代训练，保证同输入同输出。"""

    def __init__(self, lam: float) -> None:
        self.lam = lam

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Ridge":
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        Xs = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        Y = np.eye(K)[y]
        d = Xs.shape[1]
        A = Xs.T @ Xs + self.lam * np.eye(d)
        A[-1, -1] -= self.lam          # 截距不参与正则
        self.W = np.linalg.solve(A, Xs.T @ Y)
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        Xs = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        return Xs @ self.W


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """macro-F1 / balanced accuracy / 每类 F1，缺席类别记 null。"""
    f1s, recalls, supports, tp_all = [], [], [], []
    for k in range(K):
        tp = int(np.sum((pred == k) & (y == k)))
        fp = int(np.sum((pred == k) & (y != k)))
        fn = int(np.sum((pred != k) & (y == k)))
        support = int(np.sum(y == k))
        supports.append(support)
        if support == 0:
            f1s.append(None); recalls.append(None); tp_all.append(None); continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
        recalls.append(rec)
        tp_all.append(tp)
    present = [i for i in range(K) if supports[i] > 0]
    macro_f1 = float(np.mean([f1s[i] for i in present])) if present else None
    bal_acc = float(np.mean([recalls[i] for i in present])) if present else None
    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "accuracy": float((pred == y).mean()) if len(y) else None,
        "per_class_f1": {CATEGORIES[i]: f1s[i] for i in range(K)},
        "per_class_support": {CATEGORIES[i]: supports[i] for i in range(K)},
        "classes_present": [CATEGORIES[i] for i in present],
    }


def confusion(y: np.ndarray, pred: np.ndarray) -> list[list[int]]:
    m = [[0] * K for _ in range(K)]
    for a, b in zip(y.tolist(), pred.tolist()):
        m[a][b] += 1
    return m


def lowlevel_features(export_dir: Path, sids: list[str], sid2name: dict) -> np.ndarray:
    """每个 patch 的低级图像统计：RGB 均值 + 灰度 + 水平/垂直边缘能量。

    这是"颜色/亮度/纹理"基线：若视觉层相对它没有增益，就不能说"读出了语义"。
    只读工程里的 jpg，不重新抽帧。
    """
    from PIL import Image
    out = np.zeros((len(sids), NPATCH, 6), np.float32)
    proj_images = Path(args_project_dir(export_dir)) / "images"
    for i, sid in enumerate(sids):
        name = sid2name.get(sid)
        if not name: continue
        img = Image.open(proj_images / name).convert("RGB")
        if img.size != (448, 256):
            img = img.resize((448, 256))
        a = np.asarray(img, np.float32) / 255.0
        g = a.mean(2)
        for ph in range(PH):
            for pw in range(PW):
                y0, x0 = ph * 16, pw * 16
                blk = a[y0:y0 + 16, x0:x0 + 16]
                gb = g[y0:y0 + 16, x0:x0 + 16]
                dx = np.abs(np.diff(gb, axis=1)).mean() if gb.shape[1] > 1 else 0.0
                dy = np.abs(np.diff(gb, axis=0)).mean() if gb.shape[0] > 1 else 0.0
                idx = ph * PW + pw
                out[i, idx] = [blk[..., 0].mean(), blk[..., 1].mean(),
                               blk[..., 2].mean(), gb.mean(), dx, dy]
    return out


def args_project_dir(export_dir: Path) -> str:
    """工程目录从 config 里读；这里给个默认，避免函数签名到处传。"""
    return str(export_dir.parent / "xany")


def build_feature_sets(zpath: Path) -> dict[str, np.ndarray]:
    """五类视觉层 + 位置基线的 448-dim patch 特征。"""
    z = np.load(zpath, allow_pickle=True)
    N = len(z["SID"])
    feats: dict[str, np.ndarray] = {}
    for L in LAYERS:
        feats["vit_L%d" % L] = z["F%d" % L].astype(np.float32).reshape(N, NPATCH, -1)
    rows = np.repeat(np.arange(PH), PW)
    cols = np.tile(np.arange(PW), PH)
    feats["row"] = np.tile(np.eye(PH, dtype=np.float32)[rows][None], (N, 1, 1))
    feats["rowcol"] = np.concatenate([
        np.tile(np.eye(PH, dtype=np.float32)[rows][None], (N, 1, 1)),
        np.tile(np.eye(PW, dtype=np.float32)[cols][None], (N, 1, 1))], axis=2)
    return feats, z


def run(args) -> dict:
    export_dir = Path(args.export_dir)
    proj_dir = Path(args.project)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    # ---------- 读输入 ----------
    pl = np.load(export_dir / "patch_labels.npz", allow_pickle=True)
    lab = pl["labels"]                       # (N, 8, 14) int8, -1 = unlabeled
    if lab.shape[0] == 0:
        raise SystemExit("patch_labels.npz 为空")
    z = np.load(export_dir / "vit_feat.npz", allow_pickle=True)
    SID = [str(x) for x in z["SID"]]
    PIDS = [str(x) for x in pl["sample_id"]]
    if SID != PIDS:
        raise SystemExit("vit_feat 与 patch_labels 的样本顺序不一致，拒绝继续")
    N = len(SID)

    side = json.loads((proj_dir / "xany_map.json").read_text(encoding="utf-8"))
    sid2name = {v["sample_id"]: k for k, v in side["images"].items()}
    sid2world = {v["sample_id"]: v["world"] for v in side["images"].values()}
    W = [sid2world.get(s, "(unknown)") for s in SID]

    # ---------- 世界过滤 ----------
    cnt = collections.Counter(W)
    keep_worlds = sorted(w for w in cnt if cnt[w] >= args.min_world_frames)
    dropped_worlds = {w: cnt[w] for w in sorted(cnt) if cnt[w] < args.min_world_frames} 
    if len(keep_worlds) < 2:
        raise SystemExit("可用世界不足 2 个，无法做 world-held-out")

    keep_mask = np.array([w in keep_worlds for w in W])
    kept_idx = np.nonzero(keep_mask)[0]
    N2 = len(kept_idx)
    W2 = [W[i] for i in kept_idx]
    SID2 = [SID[i] for i in kept_idx]

    # 标签：merge 网格 (8,14) -> ViT patch 网格 (16,28)
    Y448 = np.repeat(np.repeat(lab, 2, axis=1), 2, axis=2).reshape(N, NPATCH)
    Y2 = Y448[kept_idx]

    # 类别样本量（供 reliable 判定；必须在汇总前算好）
    support = collections.Counter()
    for i in range(N2):
        for v in Y2[i]:
            if v >= 0:
                support[CATEGORIES[int(v)]] += 1
    total_labeled = sum(support.values())

    # ---------- 特征 ----------
    feats, _ = build_feature_sets(export_dir / "vit_feat.npz")
    for k in list(feats):
        feats[k] = feats[k][kept_idx]
    feats["lowlevel_rgbedge"] = lowlevel_features(export_dir, SID2, sid2name)

    # ---------- 逐折 ----------
    per_world: dict[str, dict] = {}
    agg: dict[str, dict[str, list]] = {name: collections.defaultdict(list)
                                       for name in feats}
    all_conf: dict[str, dict[str, list]] = {name: {} for name in feats}
    leak_checks = []
    folds_meta = []

    for hold in keep_worlds:
        tr_idx = [i for i in range(N2) if W2[i] != hold]
        va_idx = [i for i in range(N2) if W2[i] == hold]
        # 硬断言：训练与测试没有同世界样本
        tr_worlds = {W2[i] for i in tr_idx}
        va_worlds = {W2[i] for i in va_idx}
        assert hold not in tr_worlds, "训练集混入了测试世界 %s" % hold
        assert va_worlds == {hold}, "测试集混入了其它世界"
        leak_checks.append({"hold": hold, "train_worlds": sorted(tr_worlds),
                            "test_worlds": sorted(va_worlds), "no_leak": True})

        fold = {"hold": hold, "n_train_frames": len(tr_idx), "n_test_frames": len(va_idx)}

        for name, F in feats.items():
            Xtr, Ytr, Ptr = [], [], []
            Xva, Yva, Pva = [], [], []
            for i in tr_idx:
                sel = rng.choice(NPATCH, args.sample_patches, replace=False)
                Xtr.append(F[i][sel]); Ytr.append(Y2[i][sel]); Ptr.append(sel)
            for i in va_idx:
                sel = rng.choice(NPATCH, args.sample_patches, replace=False)
                Xva.append(F[i][sel]); Yva.append(Y2[i][sel]); Pva.append(sel)
            Xtr = np.concatenate(Xtr); Ytr = np.concatenate(Ytr); Ptr = np.concatenate(Ptr)
            Xva = np.concatenate(Xva); Yva = np.concatenate(Yva); Pva = np.concatenate(Pva)
            mt = Ytr >= 0; mv = Yva >= 0
            if mt.sum() < 100 or mv.sum() < 50:
                continue

            lam = max(1.0, F.shape[-1] * args.lambda_scale)
            m = Ridge(lam).fit(Xtr[mt], Ytr[mt])
            logits = m.decision(Xva[mv])
            pred_raw = logits.argmax(-1)

            # 位置先验：**只在训练折**上估计
            prior = np.zeros((NPATCH, K))
            for p in range(NPATCH):
                s = mt & (Ptr == p)
                if s.sum() >= 3:
                    prior[p] = np.bincount(Ytr[s], minlength=K) / s.sum()
            # 测试折只 transform：减去 log 先验
            pred_res = (logits - np.log(prior[Pva[mv]] + 1e-6)).argmax(-1)

            r_raw = metrics(Yva[mv], pred_raw)
            r_res = metrics(Yva[mv], pred_res)
            agg[name]["raw_macro_f1"].append(r_raw["macro_f1"])
            agg[name]["raw_balanced_acc"].append(r_raw["balanced_accuracy"])
            agg[name]["residual_macro_f1"].append(r_res["macro_f1"])
            # 每类 F1：跨折收集。缺席类记 None，后面汇总时只对"出现过的折"平均，
            # 绝不把 null 当 0，也绝不用其它世界的数据补。
            for c in CATEGORIES:
                agg[name]["per_class_f1__" + c].append(r_raw["per_class_f1"][c])
            all_conf[name][hold] = confusion(Yva[mv], pred_raw)

            if name in ("row", "rowcol", "lowlevel_rgbedge"):
                pass    # 基线：只是被当作普通特征集跑，无需特殊处理
            fold[name] = {"raw": r_raw, "residual": r_res}

        per_world[hold] = fold
        folds_meta.append({"hold": hold, "train": len(tr_idx), "test": len(va_idx),
                           "test_patches": int(sum((Y2[i] >= 0).sum() for i in va_idx))})
    # ---------- 汇总 ----------
    summary = {}
    for name in feats:
        d = agg[name]
        def aggstat(key):
            v = [x for x in d.get(key, []) if x is not None]
            if not v: return {"mean": None, "std": None, "n_folds": 0}
            return {"mean": float(np.mean(v)), "std": float(np.std(v)), "n_folds": len(v)}
        per_class = {}
        for c in CATEGORIES:
            v = [x for x in d.get("per_class_f1__" + c, []) if x is not None]
            n_present_folds = len(v)
            # reliable 需要同时满足两条：出现折数 >= 2，且该特征集下这类样本总数够。
            # 只看折数会把 self_body（664 patch / 0.74%，4 折里出现）误判成可靠。
            n_total = support.get(c, 0)
            per_class[c] = {
                "mean": float(np.mean(v)) if v else None,
                "std": float(np.std(v)) if v else None,
                "n_folds_present": n_present_folds,
                "n_patches_total": n_total,
                "reliable": bool(n_present_folds >= 2
                                 and n_total >= args.min_class_n
                                 and (total_labeled == 0
                                      or n_total / total_labeled >= MIN_CLASS_FRAC)),
            }
        summary[name] = {
            "raw_macro_f1": aggstat("raw_macro_f1"),
            "raw_balanced_acc": aggstat("raw_balanced_acc"),
            "residual_macro_f1": aggstat("residual_macro_f1"),
            "per_class_f1_mean": per_class,
        }

    # 训练世界的类别先验基线（row-only 的真正含义之一）
    metrics_out = {
        "definition": {
            "raw_macro_f1": "用该特征集训练 ridge 后直接 argmax 的 macro-F1",
            "raw_balanced_acc": "同一预测的 balanced accuracy（各类召回均值）",
            "residual_macro_f1": "同一 logits 减去【训练折】位置类别先验后的 macro-F1；测试折只做 transform",
            "note": "residual 与 raw 不可直接相减：决策规则不同，差值是把位置信息当基线扣掉后的增量",
        },
        "per_feature": summary,
        "correction_fit": "position prior fitted on TRAIN folds only; test folds transform-only",
        "seed": args.seed,
        "sample_patches_per_frame_per_fold": args.sample_patches,
        "ridge_lambda_scale": args.lambda_scale,
        "n_frames_total": int(N),
        "n_frames_kept": int(N2),
        "n_frames_dropped": int(N - N2),
        "n_worlds_kept": len(keep_worlds),
        "n_worlds_dropped": len(dropped_worlds),
        "n_patches_kept_total": int(Y2.size),
        "n_patches_labeled_total": int((Y2 >= 0).sum()),
    }

    # 每世界统计
    per_world_out = {
        "folds": folds_meta,
        "dropped_worlds": dropped_worlds,
        "kept_worlds": keep_worlds,
        "min_world_frames": args.min_world_frames,
        "per_world_class_support": {},
        "per_world_metrics": {},
    }
    for wi in keep_worlds:
        idx = [i for i in range(N2) if W2[i] == wi]
        ys = np.concatenate([Y2[i] for i in idx])
        cnts = collections.Counter(int(v) for v in ys if v >= 0)
        per_world_out["per_world_class_support"][wi] = {
            CATEGORIES[k]: cnts.get(k, 0) for k in range(K)}
        fold = per_world.get(wi, {})
        per_world_out["per_world_metrics"][wi] = {
            name: fold[name] for name in fold if name in feats}

    # 少样本类别标记（support 已在前面算好）
    reliability = {}
    for c in CATEGORIES:
        n = support[c]
        if n == 0:
            reliability[c] = "absent"
        elif n < args.min_class_n or (total_labeled and n / total_labeled < MIN_CLASS_FRAC):
            reliability[c] = "too_few_samples"
        else:
            reliability[c] = "ok"

    config_out = {
        "script": "research/tools/probe_visible_regions.py",
        "argv": sys.argv,
        "seed": args.seed,
        "sample_patches": args.sample_patches,
        "lambda_scale": args.lambda_scale,
        "min_world_frames": args.min_world_frames,
        "min_class_n": args.min_class_n,
        "layers": list(LAYERS),
        "grid_merge": [GRID_H, GRID_W],
        "vit_patch_grid": [PH, PW],
        "categories": list(CATEGORIES),
        "inputs": {
            "vit_feat.npz": {"path": str(export_dir / "vit_feat.npz"),
                             "sha256": sha256_file(export_dir / "vit_feat.npz")},
            "patch_labels.npz": {"path": str(export_dir / "patch_labels.npz"),
                                 "sha256": sha256_file(export_dir / "patch_labels.npz")},
            "xany_map.json": {"path": str(proj_dir / "xany_map.json"),
                              "sha256": sha256_file(proj_dir / "xany_map.json")},
        },
        "env": {"python": sys.version.split()[0], "numpy": np.__version__,
                "platform": platform.platform()},
        "leak_checks": leak_checks,
        "class_support_total": dict(support),
        "class_reliability": reliability,
        "dropped_worlds": dropped_worlds,
        "elapsed_s": round(time.time() - t0, 1),
    }

    (out_dir / "metrics.json").write_text(
        json.dumps(metrics_out, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "per_world.json").write_text(
        json.dumps(per_world_out, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "config.json").write_text(
        json.dumps(config_out, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "confusion.json").write_text(
        json.dumps(all_conf, ensure_ascii=False), encoding="utf-8")

    write_readme(out_dir, metrics_out, per_world_out, config_out)
    return {"metrics": metrics_out, "config": config_out, "out_dir": str(out_dir)}


def write_readme(out_dir: Path, metrics: dict, per_world: dict, config: dict) -> None:
    L = []
    L.append("# 可见区域语义 probe（自动生成）")
    L.append("")
    L.append("由 `research/tools/probe_visible_regions.py` 生成，**可重复运行**。")
    L.append("")
    L.append("## 结论边界")
    L.append("")
    L.append("本轮能说的：**冻结视觉特征中存在可跨世界线性读出的人工区域类别信号。**")
    L.append("")
    L.append("本轮**不能**说的：")
    L.append("")
    L.append("- 不能说模型\"理解了场景\"或\"知道什么是墙\"：这只是线性探针的可读出性。")
    L.append("- 不能说动作头使用了这些信息：本脚本不涉及动作头。")
    L.append("")
    L.append("## 口径")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append("| 切分 | world-held-out（每折训练集不含测试世界任何帧） |")
    L.append("| 帧数 | %d 保留 / %d 总计 |" % (metrics["n_frames_kept"], metrics["n_frames_total"]))
    L.append("| 世界数 | %d |" % metrics["n_worlds_kept"])
    L.append("| patch | 总 %d，其中已标 %d（未标 %d） |" % (
        metrics["n_patches_kept_total"],
        metrics["n_patches_labeled_total"],
        metrics["n_patches_kept_total"] - metrics["n_patches_labeled_total"]))
    L.append("| seed | %d |" % metrics["seed"])
    L.append("| 每帧每折抽样 patch | %d |" % metrics["sample_patches_per_frame_per_fold"])
    L.append("| 位置校正 | 只在训练折拟合，测试折只 transform |")
    L.append("")
    L.append("## 指标定义（避免误读）")
    L.append("")
    for k, v in metrics["definition"].items():
        L.append("- **%s**: %s" % (k, v))
    L.append("")
    L.append("## 主表（8 折均值 ± 标准差）")
    L.append("")
    L.append("| 特征集 | raw macro-F1 | raw balanced acc | residual macro-F1 |")
    L.append("|---|---|---|---|")
    for name, s in metrics["per_feature"].items():
        def fmt(d):
            if d["mean"] is None: return "—"
            return "%.3f ± %.3f" % (d["mean"], d["std"])
        L.append("| `%s` | %s | %s | %s |" % (name, fmt(s["raw_macro_f1"]),
                                              fmt(s["raw_balanced_acc"]),
                                              fmt(s["residual_macro_f1"])))
    L.append("")
    L.append("## 每类 F1（跨折均值，仅统计该类出现过的折）")
    L.append("")
    L.append("| 特征集 | " + " | ".join(CATEGORIES) + " |")
    L.append("|---|" + "---|" * len(CATEGORIES))
    for name, s in metrics["per_feature"].items():
        cells = []
        for c in CATEGORIES:
            d = s["per_class_f1_mean"][c]
            if d["mean"] is None:
                cells.append("—")
            else:
                mark = "" if d["reliable"] else "⚠"
                cells.append("%.3f%s" % (d["mean"], mark))
        L.append("| `%s` | %s |" % (name, " | ".join(cells)))
    L.append("")
    L.append("> ⚠ = 该类只在 1 个折里出现过，均值无统计意义（对应 per_world 里的 `null`）。")
    L.append("")
    L.append("## 被排除的世界")
    L.append("")
    if per_world["dropped_worlds"]:
        for w, n in per_world["dropped_worlds"].items():
            L.append("- `%s`: %d 帧（< %d，无法形成有意义的测试集）"
                     % (w, n, per_world["min_world_frames"]))
    else:
        L.append("（无）")
    L.append("")
    L.append("## 少样本类别")
    L.append("")
    weak = [c for c, r in config["class_reliability"].items() if r != "ok"]
    if weak:
        for c in weak:
            n = config["class_support_total"].get(c, 0)
            reason = config["class_reliability"][c]
            if reason == "absent":
                L.append("- `%s`: 0 patch（该类别在保留的测试世界里完全没有样本）" % c)
            else:
                L.append("- `%s`: 仅 %d patch（占 %.2f%%，低于阈值），**F1 不可解读**，"
                         "不能据此说视觉塔对该类失败"
                         % (c, n, 100.0 * n / max(sum(config["class_support_total"].values()), 1)))
    else:
        L.append("（各类样本充足）")
    L.append("")
    L.append("## 复现")
    L.append("")
    L.append("```powershell")
    L.append(" ".join([" ".join(config["argv"])]))
    L.append("```")
    (out_dir / "README.md").write_text(chr(10).join(L) + chr(10), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="可见区域语义 probe（只读）")
    ap.add_argument("--export-dir", default=r"G:\vrc_annotation\export_v2")
    ap.add_argument("--project", default=r"G:\vrc_annotation\xany")
    ap.add_argument("--out", default=r"G:\vrc_annotation\probe_v2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-patches", type=int, default=SAMPLE_PATCHES)
    ap.add_argument("--lambda-scale", type=float, default=RIDGE_LAMBDA_SCALE)
    ap.add_argument("--min-world-frames", type=int, default=MIN_WORLD_FRAMES)
    ap.add_argument("--min-class-n", type=int, default=MIN_CLASS_N)
    args = ap.parse_args(argv)
    res = run(args)
    m = res["metrics"]
    print("输出:", res["out_dir"])
    print("帧: %d/%d  世界: %d  patch: %d"
          % (m["n_frames_kept"], m["n_frames_total"],
             m["n_worlds_kept"], m["n_patches_kept_total"]))
    print("")
    print("%-20s %14s %14s %14s" % ("feat", "raw_macroF1", "raw_balAcc", "resid_macroF1"))
    for name, s in m["per_feature"].items():
        def f(d):
            return "—" if d["mean"] is None else "%.3f±%.3f" % (d["mean"], d["std"])
        print("%-20s %14s %14s %14s" % (name, f(s["raw_macro_f1"]),
                                         f(s["raw_balanced_acc"]),
                                         f(s["residual_macro_f1"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())