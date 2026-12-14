# -*- coding: utf-8 -*-
"""「路点直线不可达」子集：离线比数值 vs 视觉（2026-11-21）。

为什么不能直接用闭环的 dev_max：
  dev_max 高 == 已经撞了 == 到达率必然 0，子集退化成「谁撞了」，
  是循环论证，测不出避障能力。

正确做法（用户建议）：**按训练轨迹本身的弯曲度切子集**。
  detour = 起点到路点的直线距离 / 该区间实际走过的弧长
  detour 接近 1 -> 直线可达；detour 明显 < 1 -> 中间必须拐弯
  在 detour < 0.95 的子集上比「数值 vs 视觉」的离线动作 R²。
  这个子集上视觉**仍然**没有优势，才说明它没学到障碍信息。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\probe_detour_subset.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"G:\vrc_recording")
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--out", default=r".venv_xpu\runs\detour_subset")
    a = ap.parse_args(argv)

    import build_policy_dataset as B
    import train_policy_lora as T

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    root = Path(a.root)

    # 按 sid 分组，算每个样本的 detour（沿 hindsight 路点区间）
    rows = []
    by_sid = {}
    for i, s in enumerate(samples):
        by_sid.setdefault(s["sid"], []).append(i)

    for sid, idxs in by_sid.items():
        sess = root / sid
        if not (sess / "meta.json").exists():
            continue
        try:
            st = B.load_streams(sess)
            st["fwd"] = B.hmd_forward(st["quat"])
            path = B.build_dr_path(st)
            anchor, _ = B.load_anchor(sess)
        except Exception:
            continue
        pt, ps = path["t"], path["p"]
        arc = path["s"]

        def at(tt):
            j = int(np.searchsorted(pt, tt, side="right") - 1)
            j = max(0, min(j, len(pt) - 2))
            f = (tt - pt[j]) / max(pt[j + 1] - pt[j], 1e-9)
            return ps[j] + f * (ps[j + 1] - ps[j]), arc[j] + f * (arc[j + 1] - arc[j])

        for i in idxs:
            s = samples[i]
            wp = s.get("wp") or (0.0, 0.0)
            dist = float(np.hypot(*wp))
            if dist < 0.5:
                rows.append((i, None))       # 近处 / 停着，无信息
                continue
            t0 = float(s["t"])
            # 反推路点对应时刻：用 |wp| 与平均速度近似 -> 直接取 2~5s 中点太粗，
            # 改为在 [t0+1.5, t0+6] 内找「距离最接近 dist」的时刻
            best = None
            for hz in (2.0, 3.0, 4.0, 5.0):
                t1 = t0 + hz
                if t1 > pt[-1]:
                    continue
                p0, s0 = at(t0)
                p1, s1 = at(t1)
                d = float(np.hypot(*(p1 - p0)))
                if best is None or abs(d - dist) < abs(best[2] - dist):
                    best = (s0, s1, d)
            if best is None:
                rows.append((i, None))
                continue
            s0, s1, chord = best
            arclen = abs(s1 - s0)
            if chord < 1e-6 or arclen < 1e-6:
                rows.append((i, None))
                continue
            rows.append((i, float(chord / arclen)))

    det = {i: d for i, d in rows if d is not None}
    vals = np.array(list(det.values()))
    print("[n] %d / %d samples with detour" % (len(det), len(samples)))
    print("  detour: p10=%.3f p25=%.3f p50=%.3f p75=%.3f"
          % tuple(np.percentile(vals, [10, 25, 50, 75])))
    for thr in (0.99, 0.95, 0.90, 0.85):
        m = vals < thr
        print("  detour < %.2f : %5d (%.1f%%)" % (thr, m.sum(), 100 * m.mean()))

    # 保存，供离线 R² 分组使用
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "detour.json").write_text(
        json.dumps({str(k): v for k, v in det.items()}), encoding="utf-8")
    print()
    print("[done] %s" % (Path(a.out) / "detour.json"))


if __name__ == "__main__":
    main()