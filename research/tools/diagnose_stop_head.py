# -*- coding: utf-8 -*-
r"""B 臂 stop head 诊断：只读已落盘的逐窗 logits，**不重训、不再跑前向**。

输入：``train_readout_s2.py --dump-stop <dir>`` 产出的 ``<arm>_fold<k>.npz``，
每个样本一条（``sample_id / world / cls / stop_logit / thresh / fold``）。

输出（同一目录）：
  * ``diag.json``       —— 全部指标（每折 + 合并 + 稳定性 + 判读）
  * ``pr_curves.csv``   —— 每折 PR 曲线点（fold,threshold,recall,precision,fsr,prevalence）

口径纪律
--------
* 阈值流程**不在这里重选**：每折内部阈值直接取 npz 里的值（只在训练折内留出世界选出的）。
* 合并指标用**逐窗 micro**（各折窗口数几乎相同），另外单列**逐折 macro 均值**，两者都报。
* ``always-stop`` 基线 = 全停：recall 1.0、precision = idle 基准率、move 假停 1.0。
* 代价 ``risk = C_FN × FN + C_FP × FP``；比值 ``C_FN : C_FP`` 越大，越把「该停没停」当重罪。

用法::

    .venv_xpu/Scripts/python.exe research/tools/diagnose_stop_head.py \
        --dump-dir .venv_xpu/runs/s2_readout/stop_dump --arm B
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)
FSR_TARGETS = (0.05, 0.10, 0.20, 0.30, 0.50)
COST_RATIOS = (1, 5, 10, 20)          # C_FN : C_FP
STABILITY_LIMITS = (0.05, 0.10, 0.20, 0.30)


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    ranks = np.empty(len(a), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def roc_auc(score: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney（含并列平均秩）。y=1 为 idle（应当停）。"""
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    if n0 == 0 or n1 == 0:
        return float("nan")
    r = _rankdata(score)
    return float((r[y > 0.5].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pr_auc(score: np.ndarray, y: np.ndarray):
    """average precision（sklearn 口径的阶梯积分）+ 稀疏曲线点。"""
    n1 = float(y.sum())
    if n1 == 0:
        return float("nan"), []
    order = np.argsort(-score, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1.0 - ys)
    rec = tp / n1
    prec = tp / np.maximum(tp + fp, 1e-9)
    ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    k = max(1, len(rec) // 300)
    pts = [(float(rec[i]), float(prec[i])) for i in range(0, len(rec), k)]
    pts.append((float(rec[-1]), float(prec[-1])))
    return ap, pts


def _conf(score, y, t):
    pred = score >= t
    pos = y > 0.5
    tp = float((pred & pos).sum())
    fp = float((pred & ~pos).sum())
    fn = float((~pred & pos).sum())
    tn = float((~pred & ~pos).sum())
    rec = tp / (tp + fn) if tp + fn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    fsr = fp / (fp + tn) if fp + tn else float("nan")
    return dict(t=float(t), tp=tp, fp=fp, fn=fn, tn=tn, recall=rec,
                precision=prec, false_stop_rate=fsr)


def eval_at(score, y, thresholds):
    return [_conf(score, y, t) for t in thresholds]


def recall_at_fsr(score, y, fsr):
    """在「假停率 ≤ fsr」约束下取最大召回（遍历候选阈值）。"""
    cand = np.unique(np.r_[GRID, np.quantile(score, np.linspace(0, 1, 201))])
    best = None
    for t in cand:
        c = _conf(score, y, t)
        if c["false_stop_rate"] is None or np.isnan(c["false_stop_rate"]):
            continue
        if c["false_stop_rate"] <= fsr:
            if best is None or c["recall"] > best["recall"]:
                best = c
    return best


def cost_optimal(score, y, ratio):
    """risk = ratio × FN + FP 最小点。"""
    cand = np.unique(np.r_[GRID, np.quantile(score, np.linspace(0, 1, 201))])
    best = None
    for t in cand:
        c = _conf(score, y, t)
        risk = ratio * c["fn"] + c["fp"]
        if best is None or risk < best[0]:
            best = (risk, c)
    return dict(cost_ratio="%d:1" % ratio, risk=float(best[0]), **best[1])


def stability_table(folds, limits=STABILITY_LIMITS):
    """跨折固定阈值：约束「每折假停率 ≤ limit」下能做到的最差折召回。"""
    out = []
    for lim in limits:
        best = None
        for t in GRID:
            recs, fsrs = [], []
            for f in folds:
                c = _conf(f["score"], f["y"], t)
                recs.append(c["recall"])
                fsrs.append(c["false_stop_rate"])
            if any(np.isnan(fsrs)) or max(fsrs) > lim:
                continue
            cand = dict(thresh=float(t), min_recall=float(np.min(recs)),
                        max_fsr=float(np.max(fsrs)),
                        mean_recall=float(np.mean(recs)),
                        per_fold_recall=[float(x) for x in recs],
                        per_fold_fsr=[float(x) for x in fsrs])
            if best is None or cand["min_recall"] > best["min_recall"]:
                best = cand
        out.append(dict(limit=lim, feasible=best is not None, best=best))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--arm", default="B")
    ap.add_argument("--thresh-override", default="",
                    help="逗号分隔的每折内部阈值（概率尺度，按 fold0..k）；"
                         "npz 里的 thresh 若是 logit 尺度（早期 bug）则不可用，必须用本参数覆盖")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    d = Path(a.dump_dir)
    files = sorted(d.glob("%s_fold*.npz" % a.arm))
    if not files:
        raise SystemExit("没有找到 %s_fold*.npz（先跑 --dump-stop）于 %s" % (a.arm, d))

    ov = [float(x) for x in a.thresh_override.split(",") if x.strip()] if a.thresh_override else []
    folds, all_s, all_y, csv_rows = [], [], [], []
    for f in files:
        z = np.load(f, allow_pickle=False)
        # 统一到**概率尺度**（AUC/PR 对单调变换不变，阈值才可比）
        score = 1.0 / (1.0 + np.exp(-z["stop_logit"].astype(np.float64)))
        y = (z["cls"] == "idle").astype(np.float64)
        fi = int(z["fold"])
        raw_t = float(z["thresh"])
        inner_t = ov[fi] if fi < len(ov) else raw_t
        t_ok = bool(0.0 < inner_t < 1.0)
        auc = roc_auc(score, y)
        ap, pts = pr_auc(score, y)
        n = int(len(y))
        n_pos = int(y.sum())
        prev = n_pos / n
        for (rec, prec) in pts:
            csv_rows.append((fi, "", rec, prec, ""))
        fold = dict(
            fold=fi, npz=str(f), bytes=int(f.stat().st_size), n=n, n_idle=n_pos,
            n_nonidle=n - n_pos, prevalence=float(prev),
            world=sorted(set(z["world"].tolist())),
            roc_auc=auc, pr_auc=ap,
            always_stop=dict(recall=1.0, precision=float(prev), false_stop_rate=1.0),
            internal_thresh=inner_t, internal_thresh_valid=t_ok,
            npz_thresh=raw_t,
            internal=_conf(score, y, inner_t) if t_ok else None,
            recall_at_fsr={("%.2f" % fsr): recall_at_fsr(score, y, fsr)
                           for fsr in FSR_TARGETS},
            cost={("%d:1" % r): cost_optimal(score, y, r) for r in COST_RATIOS},
            fixed_grid=eval_at(score, y, GRID),
            score=score, y=y)
        folds.append(fold)
        all_s.append(score)
        all_y.append(y)
        it = fold["internal"]
        print("[fold %d] %s n=%d idle=%.3f AUC=%.4f PR-AUC=%.4f 内部阈值=%.2f%s "
              "R=%s P=%s FSR=%s"
              % (fi, ",".join(fold["world"]), n, prev, auc, ap, inner_t,
                 "" if t_ok else "(logit尺度，作废)",
                 "%.3f" % it["recall"] if it else "-",
                 "%.3f" % it["precision"] if it else "-",
                 "%.3f" % it["false_stop_rate"] if it else "-"), flush=True)

    S = np.concatenate(all_s)
    Y = np.concatenate(all_y)
    pooled = dict(n=int(len(Y)), n_idle=int(Y.sum()), prevalence=float(Y.mean()),
                  roc_auc=roc_auc(S, Y), pr_auc=pr_auc(S, Y)[0],
                  always_stop=dict(recall=1.0, precision=float(Y.mean()),
                                   false_stop_rate=1.0),
                  recall_at_fsr={("%.2f" % fsr): recall_at_fsr(S, Y, fsr)
                                 for fsr in FSR_TARGETS},
                  cost={("%d:1" % r): cost_optimal(S, Y, r) for r in COST_RATIOS},
                  fixed_grid=eval_at(S, Y, GRID),
                  internal_any=None)
    macro = dict(roc_auc=float(np.nanmean([f["roc_auc"] for f in folds])),
                 pr_auc=float(np.nanmean([f["pr_auc"] for f in folds])))
    stab = stability_table(folds)

    rep = dict(
        source=dict(dump_dir=str(d), arm=a.arm,
                    files=[dict(file=f["npz"], bytes=f["bytes"], n=f["n"]) for f in folds],
                    total_bytes=int(sum(f["bytes"] for f in folds)),
                    pooled_ordering="按折顺序拼接（逐窗 micro）；各折窗口数见 folds.n"),
        folds=[{k: v for k, v in f.items() if k not in ("score", "y")} for f in folds],
        pooled=pooled, fold_macro=macro, stability=stab)
    out = Path(a.out) if a.out else (d / "diag.json")
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    with (d / "pr_curves.csv").open("w", encoding="utf-8") as fh:
        fh.write("fold,threshold,recall,precision,false_stop_rate\n")
        for (fi, _, rec, prec, _) in csv_rows:
            fh.write("%d,,%.6f,%.6f,\n" % (fi, rec, prec))

    print("\n合并（逐窗 micro）：AUC=%.4f  PR-AUC=%.4f  prevalence=%.3f  n=%d"
          % (pooled["roc_auc"], pooled["pr_auc"], pooled["prevalence"], pooled["n"]))
    print("逐折 macro：AUC=%.4f  PR-AUC=%.4f" % (macro["roc_auc"], macro["pr_auc"]))
    print("\n代价最优阈值（risk = C_FN × FN + C_FP × FP）：")
    for r in COST_RATIOS:
        c = pooled["cost"]["%d:1" % r]
        print("  合并 %2d:1  t=%.2f  R=%.3f  P=%.3f  FSR=%.3f  risk=%.0f"
              % (r, c["t"], c["recall"], c["precision"], c["false_stop_rate"], c["risk"]))
    print("\n跨折固定阈值稳定性（约束每折 FSR）：")
    for s in stab:
        if s["feasible"]:
            b = s["best"]
            print("  FSR≤%.2f  t=%.2f  最差折召回=%.3f  平均召回=%.3f  折内FSR=%s"
                  % (s["limit"], b["thresh"], b["min_recall"], b["mean_recall"],
                     np.round(b["per_fold_fsr"], 3).tolist()))
        else:
            print("  FSR≤%.2f  无可行阈值" % s["limit"])
    print("\n[done] %s" % out)


if __name__ == "__main__":
    main()
