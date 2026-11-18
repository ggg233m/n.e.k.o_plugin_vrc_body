# -*- coding: utf-8 -*-
r"""停止条件探针：「当前正在移动」的窗口里，stop head 还能分辨「即将停」吗？

为什么要这个探针
----------------
全量 AUC 0.777 里可能混着大量「本来就静止」的窗口——那样 head 只是在识别
「当前低速」这种惯性状态。本探针只看 ``|body| ≥ 0.5 m/s`` 的子集，
并用 **speed-only** 基线（只用 ``|body|`` 打分）作对照，把「惯性」与
「正在移动但即将停止」区分开。

判读规则（写进报告）
--------------------
* 条件 AUC ≈ 0.5–0.6 且接近 speed-only ⇒ 只学到低速惯性，**不能只换标签**，
  要先补近场射线/深度或更明确的时间上下文；
* 条件 AUC > ≈0.7 ⇒ 输入里已有「正在移动但即将停」的信息，可尝试 brake target；
* 中间区 ⇒ 先加连续目标（未来位移/减速幅度），再决定是否改二分类。

用法::

    .venv_xpu/Scripts/python.exe research/tools/probe_stop_conditional.py \
        --dump-dir .venv_xpu/runs/s2_readout/stop_dump_b2 --arm B
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_stop_head import pr_auc, recall_at_fsr, roc_auc  # noqa: E402

MOVING_DEFAULT = 0.5
SENS = (0.3, 0.5, 1.0)


def _subset_metrics(score, y):
    n = int(len(y))
    n_idle = int(y.sum())
    if n_idle == 0 or n_idle == n:
        return dict(n=n, n_idle=n_idle, prevalence=float(n_idle / n) if n else None,
                    roc_auc=None, pr_auc=None, recall_at_fsr10=None)
    ap, _ = pr_auc(score, y)
    r10 = recall_at_fsr(score, y, 0.10)
    return dict(n=n, n_idle=n_idle, prevalence=float(n_idle / n),
                roc_auc=roc_auc(score, y), pr_auc=ap,
                recall_at_fsr10=(r10 if r10 else None))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--arm", default="B")
    ap.add_argument("--moving-thresh", type=float, default=MOVING_DEFAULT)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    d = Path(a.dump_dir)
    files = sorted(d.glob("%s_fold*.npz" % a.arm))
    if not files:
        raise SystemExit("找不到 %s_fold*.npz：%s" % (a.arm, d))

    probe = next((np.load(f) for f in files), None)
    if probe is not None and "body_speed" not in probe.files:
        print("[缺列] npz 没有 body_speed —— 需要带 body 列的 --dump-stop 重跑，"
              "本探针无法回连（不做猜测性补齐）")
        return

    folds, all_rec = [], []
    for f in files:
        z = np.load(f)
        score = 1.0 / (1.0 + np.exp(-z["stop_logit"].astype(np.float64)))
        y = (z["cls"] == "idle").astype(np.float64)
        spd = z["body_speed"].astype(np.float64)
        prev = z["prev_body_speed"].astype(np.float64)
        world = z["world"]
        fi = int(z["fold"])

        rec = dict(fold=fi, worlds=sorted(set(world.tolist())), n=int(len(y)),
                   prevalence_all=float(y.mean()))
        # 各世界「移动窗 / 其中 idle」分布
        wdist = {}
        for w in rec["worlds"]:
            m = world == w
            wdist[w] = dict(n=int(m.sum()),
                            n_moving=int((m & (spd >= a.moving_thresh)).sum()),
                            n_moving_idle=int((m & (spd >= a.moving_thresh) & (y > 0.5)).sum()))
        rec["world_dist"] = wdist

        for thr in SENS:
            m = spd >= thr
            if m.sum() == 0:
                continue
            rec["moving@%.1f" % thr] = dict(
                head=_subset_metrics(score[m], y[m]),
                speed_only=_subset_metrics(-spd[m], y[m]),
                speed_plus_decel=_subset_metrics(-2.0 * spd[m] + prev[m], y[m]))
        # 主口径（默认阈值）留一份顶层别名
        k = "moving@%.1f" % a.moving_thresh
        if k in rec:
            rec["main"] = dict(thr=a.moving_thresh, **rec[k])
        folds.append(rec)
        all_rec.append((score, y, spd, prev))

    # 合并（逐窗 micro）
    S = np.concatenate([x[0] for x in all_rec])
    Y = np.concatenate([x[1] for x in all_rec])
    SP = np.concatenate([x[2] for x in all_rec])
    PV = np.concatenate([x[3] for x in all_rec])
    pooled = {}
    for thr in SENS:
        m = SP >= thr
        if m.sum():
            pooled["moving@%.1f" % thr] = dict(
                head=_subset_metrics(S[m], Y[m]),
                speed_only=_subset_metrics(-SP[m], Y[m]),
                speed_plus_decel=_subset_metrics(-2.0 * SP[m] + PV[m], Y[m]))
    pooled["main"] = pooled.get("moving@%.1f" % a.moving_thresh)

    def gain(fold_rec, key="head"):
        m = fold_rec.get("main")
        if not m or not m[key]["roc_auc"] or not m["speed_only"]["roc_auc"]:
            return None
        r10h = m[key]["recall_at_fsr10"]
        r10s = m["speed_only"]["recall_at_fsr10"]
        return dict(auc_diff=float(m[key]["roc_auc"] - m["speed_only"]["roc_auc"]),
                    recall10_diff=(float(r10h["recall"] - r10s["recall"])
                                   if (r10h and r10s) else None))

    rep = dict(
        source=dict(dump_dir=str(d), arm=a.arm,
                    files=[dict(file=str(f), bytes=int(f.stat().st_size)) for f in files],
                    total_bytes=int(sum(f.stat().st_size for f in files)),
                    moving_definition="|body| at t_obs ≥ thresh（m/s）",
                    score_direction="高 = 更可能停；speed_only = −|body|",
                    note="子集 prevalence 才是 PR-AUC 的基准率，不与全量 0.421 比"),
        moving_thresh=a.moving_thresh, sensitivities=list(SENS),
        folds=folds, pooled=pooled,
        gain_per_fold=[gain(f) for f in folds],
        gain_pooled=gain(pooled) if pooled.get("main") else None)
    out = Path(a.out) if a.out else (d / "conditional_probe.json")
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")

    print("移动阈值 |body| ≥ %.1f m/s（敏感性 %.1f / %.1f / %.1f）"
          % (a.moving_thresh, SENS[0], SENS[1], SENS[2]))
    for f in folds:
        m = f.get("main")
        if not m:
            continue
        h, s = m["head"], m["speed_only"]
        print("  fold%d  n=%d idle=%.3f(prev=%.3f)  head AUC=%.4f PR=%.4f R@FPR10=%s"
              " | speed AUC=%.4f R@FPR10=%s | AUC差=%s"
              % (f["fold"], h["n"], h["prevalence"], f["prevalence_all"],
                 h["roc_auc"], h["pr_auc"],
                 "%.3f" % h["recall_at_fsr10"]["recall"] if h["recall_at_fsr10"] else "-",
                 s["roc_auc"],
                 "%.3f" % s["recall_at_fsr10"]["recall"] if s["recall_at_fsr10"] else "-",
                 ("%+.4f" % (h["roc_auc"] - s["roc_auc"])
                  if h["roc_auc"] and s["roc_auc"] else "-")))
    m = pooled.get("main")
    if m:
        h, s, sd = m["head"], m["speed_only"], m["speed_plus_decel"]
        print("\n合并  n=%d idle=%.3f  head AUC=%.4f PR=%.4f  speed AUC=%.4f"
              "  speed+decel AUC=%.4f"
              % (h["n"], h["prevalence"], h["roc_auc"], h["pr_auc"],
                 s["roc_auc"], sd["roc_auc"]))
    print("[done] %s" % out)


if __name__ == "__main__":
    main()
