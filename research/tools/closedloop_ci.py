# -*- coding: utf-8 -*-
"""闭环结果的置信区间 + 「偏离直线」子集分析（2026-11-21）。

两件事：
  1. 给 obstacle 子集的到达率加 Wilson 95% 置信区间；
     代理闭环只有几十回合，46.4% 与 33.9% 未必分得开。
  2. 挑出「实际路径明显偏离直线」的回合，单独比数值/视觉。
     这是「路点在墙后」的离线近似 —— 直线不可行时，
     只有看画面才能知道往哪绕。

⚠️ 注意：第 2 项的数据已经由 closedloop_eval 记录（dev_max / decisions），
   这里只做统计切分，不重跑。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson score interval (proportion)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r".venv_xpu\runs\closedloop")
    ap.add_argument("--pattern", default="fold")
    ap.add_argument("--out", default=r".venv_xpu\runs\closedloop\ci.json")
    a = ap.parse_args(argv)

    files = sorted(Path(a.dir).glob("*%s*.json" % a.pattern))
    files = [f for f in files if "fixedsign" in f.name or "ci" in f.name]
    pool = {}
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        res = d.get("results")
        if not res:
            continue
        for name, r in res.items():
            pool.setdefault(name, []).extend(r.get("episodes", []))

    if not pool:
        print("no data")
        return

    print("folds pooled from %d files" % len(files))
    print()
    print("%-10s %-10s %5s %9s %-20s %9s" % (
        "controller", "task", "n", "arrival", "95% CI (Wilson)", "collision"))
    for name in ("heuristic", "numeric", "vision"):
        eps = pool.get(name, [])
        if not eps:
            continue
        for task in ("straight", "obstacle", "all"):
            sub = eps if task == "all" else [e for e in eps if e["task"] == task]
            n = len(sub)
            if n == 0:
                continue
            k = sum(1 for e in sub if e["reached"])
            lo, hi = wilson(k, n)
            col = sum(1 for e in sub if e["collided"]) / n
            print("%-10s %-10s %5d %8.1f%%  [%5.1f%%, %5.1f%%] %8.1f%%" % (
                name, task, n, 100 * k / n, 100 * lo, 100 * hi, 100 * col))
        print()

    # 「偏离直线」子集：用 dev_max 当代理
    print("=" * 72)
    print("subset: dev_max (max distance from corridor centerline)")
    print("=" * 72)
    for name in ("heuristic", "numeric", "vision"):
        eps = [e for e in pool.get(name, []) if e["task"] == "obstacle"]
        if not eps:
            continue
        devs = sorted(e["dev_max"] for e in eps)
        med = devs[len(devs) // 2]
        hi_sub = [e for e in eps if e["dev_max"] >= med]
        lo_sub = [e for e in eps if e["dev_max"] < med]
        print("  %-10s median dev=%.2fm" % (name, med))
        for lab, sub in (("dev>=med", hi_sub), ("dev< med", lo_sub)):
            n = len(sub)
            if n == 0:
                continue
            k = sum(1 for e in sub if e["reached"])
            lo, hi = wilson(k, n)
            print("    %-10s n=%3d arrival=%5.1f%% CI[%5.1f,%5.1f]" % (
                lab, n, 100 * k / n, 100 * lo, 100 * hi))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"files": [f.name for f in files]}, indent=1),
                           encoding="utf-8")


if __name__ == "__main__":
    main()