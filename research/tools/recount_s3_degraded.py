# -*- coding: utf-8 -*-
"""只读复算：修复前 random_control_mask 在 k>56 时会退化成全空对照的帧数。

用途：把 README 里「修复前 floor 有 N 帧受害」这个数字变成**可从导出文件独立复算**的，
不再依赖重跑 XPU 推理。帧集与 probe_s3_occlusion.py 完全一致（同样映射到数据集窗口、
同样只保留能进报告的帧），只是不跑主干。
"""
import json
import sys
from pathlib import Path

import numpy as np

# 本文件在 research/tools/ 下，仓库根要往上两级（parents[2]）
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_policy_lora as T  # noqa: E402
import probe_s3_occlusion as OCC  # noqa: E402

DS = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v6peak")
EXP = Path(r"G:/vrc_annotation/export_v2")


def main() -> int:
    z = np.load(EXP / "patch_labels.npz")
    labels = z["labels"]
    cats = [str(x) for x in z["categories"]]
    sample_ids = [str(x) for x in z["sample_id"]]
    cat_idx = {c: cats.index(c) + 1 for c in OCC.CATS}

    samples = T.build_index(DS, None)
    samples = [s for s in samples
               if int(np.asarray(s["mask"]).sum()) > 0 and s["act"].shape[0] >= T.K_STEPS]
    samples.sort(key=lambda s: (s["sid"], float(s["t"])))
    by_key = {}
    for s in samples:
        stem = Path(s["img"]).stem
        if stem.endswith("_L"):
            stem = stem[:-2]
        by_key.setdefault((s["sid"], stem), s)

    recs = []
    for i, sid in enumerate(sample_ids):
        parts = sid.split("/")
        if len(parts) != 3:
            continue
        world, sess, stem = parts
        if (sess, stem) not in by_key:
            continue
        recs.append(dict(idx=i, world=world, labels=labels[i]))
    print("映射到数据集窗口的标注帧 =", len(recs))

    # 与 probe 相同的折定义：从 summary.json 读，保证帧集一致
    run = ROOT / ".venv_xpu" / "runs" / "s3_free_explore_adprime"
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    folds = summary["worlds_test_folds"]

    out = {}
    for c in OCC.CATS:
        n_all = 0
        n_k_gt_half = 0
        n_in_report = 0
        n_k_gt_half_in_report = 0
        for r in recs:
            k = int(OCC.grid_of_mask(r["labels"], cat_idx[c]).sum())
            if k <= 0:
                continue
            n_all += 1
            bad = k > (OCC.GRID_H * OCC.GRID_W) - k      # 修复前的退化条件
            if bad:
                n_k_gt_half += 1
            # 是否落在某个测试折（= 会被报告统计到的帧）
            in_test = any(r["world"] in set(tw) for tw in folds)
            if in_test:
                n_in_report += 1
                if bad:
                    n_k_gt_half_in_report += 1
        out[c] = dict(frames_with_this_category=n_all,
                      frames_k_gt_half=n_k_gt_half,
                      frames_in_report=n_in_report,
                      frames_k_gt_half_in_report=n_k_gt_half_in_report)
        print("%-7s 有标注帧=%3d  k>56 帧=%3d  进报告帧=%3d  进报告且 k>56=%3d"
              % (c, n_all, n_k_gt_half, n_in_report, n_k_gt_half_in_report))

    p = run / "occlusion" / "degraded_recount.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done]", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())