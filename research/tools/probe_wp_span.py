# -*- coding: utf-8 -*-
"""路点跨度与「路点隔着障碍」的样本占比（2026-11-20）。

目的：检查 hindsight 路点是否**太短、已经绕好了障碍**。
  若是，模型只是照着走，闭环里上层给的「墙角后的点」就分布外了。

判据（不需要占据栅格，用轨迹本身的弯曲度当代理）：
  detour = 直线距离 / 轨迹弧长
  detour 接近 1 => 直线可达（无障碍或已绕开）
  detour 明显 < 1 => 中间要拐弯（有障碍 / 走廊折角）

同时报 horizon 与 |wp| 的关系，确认跨度不是「几帧就走到了」。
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
    ap.add_argument("--out", default=r".venv_xpu\runs\wp_span")
    a = ap.parse_args(argv)

    import build_policy_dataset as B

    root = Path(a.root)
    sess = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("2026"))
    rng = np.random.default_rng(0)
    rows = []
    for s in sess[:5]:
        st = B.load_streams(s)
        st["fwd"] = B.hmd_forward(st["quat"])
        path = B.build_dr_path(st)
        anchor, _ = B.load_anchor(s)
        fa = st["f_t"] + anchor
        g = np.arange(fa[0] + 0.5, fa[-1] - 6.0, 0.2)
        if len(g) == 0:
            continue
        sel = rng.choice(len(g), size=min(200, len(g)), replace=False)
        pt, ps = path["t"], path["p"]
        arc = path["s"]
        for i in sorted(sel):
            t0 = g[i]
            hz = float(rng.uniform(*B.HINDSIGHT_HORIZON_S))
            t1 = min(t0 + hz, float(pt[-1]))
            if t1 <= t0 + 1e-6:
                continue
            def at(tt):
                j = int(np.searchsorted(pt, tt, side="right") - 1)
                j = max(0, min(j, len(pt) - 2))
                f = (tt - pt[j]) / max(pt[j+1]-pt[j], 1e-9)
                return ps[j] + f*(ps[j+1]-ps[j])
            p0, p1 = at(t0), at(t1)
            chord = float(np.hypot(*(p1 - p0)))
            # 弧长差（直接用 s 的一维查找）
            j0 = int(np.searchsorted(arc, 0))  # placeholder
            # 用 path 的 t->s 映射
            def sofat(tt):
                j = int(np.searchsorted(pt, tt, side="right") - 1)
                j = max(0, min(j, len(pt) - 2))
                f = (tt - pt[j]) / max(pt[j+1]-pt[j], 1e-9)
                return path["s"][j] + f*(path["s"][j+1]-path["s"][j])
            s0, s1 = sofat(t0), sofat(t1)
            pathlen = abs(s1 - s0)
            if chord < 1e-6 or pathlen < 1e-6:
                continue
            rows.append(dict(sid=s.name, hz=hz, chord=chord, pathlen=pathlen,
                             detour=chord / pathlen))

    if not rows:
        print("no samples")
        return
    hz = np.array([r["hz"] for r in rows])
    ch = np.array([r["chord"] for r in rows])
    pl = np.array([r["pathlen"] for r in rows])
    dt = np.array([r["detour"] for r in rows])
    print("[n] %d  (5 sessions)" % len(rows))
    print()
    print("=== horizon（秒）===")
    print("  p10=%.2f p50=%.2f p90=%.2f" % tuple(np.percentile(hz,[10,50,90])))
    print()
    print("=== 直线距离 chord（米）===")
    print("  p10=%.2f p50=%.2f p90=%.2f" % tuple(np.percentile(ch,[10,50,90])))
    print()
    print("=== 轨迹弧长 pathlen（米）===")
    print("  p10=%.2f p50=%.2f p90=%.2f" % tuple(np.percentile(pl,[10,50,90])))
    print()
    print("=== detour = chord / pathlen（1=直线，越小越弯）===")
    print("  p10=%.3f p25=%.3f p50=%.3f p75=%.3f p90=%.3f"
          % tuple(np.percentile(dt,[10,25,50,75,90])))
    for thr in (0.99, 0.95, 0.90, 0.80, 0.70):
        print("  detour < %.2f : %.1f%%" % (thr, 100*(dt < thr).mean()))
    print()
    print("解读：detour<0.95 表示这段时间内需要明显拐弯（走廊折角/绕障），")
    print("      占比高 => 路点不是「一览无余的直线」，训练分布已含绕障情形。")

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out)/"span.json").write_text(json.dumps(dict(
        n=len(rows), hz_p50=float(np.percentile(hz,50)),
        chord_p50=float(np.percentile(ch,50)), pathlen_p50=float(np.percentile(pl,50)),
        detour_p50=float(np.percentile(dt,50)),
        frac_detour_lt_095=float((dt < 0.95).mean()),
        frac_detour_lt_090=float((dt < 0.90).mean())), indent=1), encoding="utf-8")
    print("[done]")


if __name__ == "__main__":
    main()