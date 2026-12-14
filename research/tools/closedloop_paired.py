# -*- coding: utf-8 -*-
"""闭环配对检验（2026-11-21）。

用户意见：0.2 个点的 CI 不重叠只能算勉强。
两个控制器跑的是**同一批任务**，应该用配对检验。

做法：按回合配对，对「到达」这个 0/1 结果算差值，用 bootstrap 求置信区间；
      同时报 McNemar 精确检验（两控制器不一致的回合数）。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def mcnemar_exact(b: int, c: int):
    """b/c = 两控制器不一致的回合数。返回双尾 p（精确二项）。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # 双尾：2 * P(X <= k | n, 0.5)，截断到 1
    s = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * s)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r".venv_xpu\runs\closedloop")
    ap.add_argument("--prefix", default="v11_fold")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out", default=r".venv_xpu\runs\closedloop\paired.json")
    a = ap.parse_args(argv)

    files = sorted(Path(a.dir).glob("%s*.json" % a.prefix))
    if not files:
        print("no files");
        return
    # 收集每个控制器的 (task, reached) 序列，按 (fold, sid, task, s0) 做配对键
    per_ctrl = {}
    key_order = []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        fold = d.get("fold")
        for name, r in d["results"].items():
            ep_list = r.get("episodes", [])
            # ⚠️ 回合键必须用「该控制器内的序号」，不能用浮点量（progress_m/decisions）——
            # 不同控制器的同一回合数值必然不同，早先用浮点做键导致配对数为 0。
            per_sid = {}
            for k, ep in enumerate(ep_list):
                sid = ep.get("sid")
                j = per_sid.get((sid, ep.get("task")), 0)
                per_sid[(sid, ep.get("task"))] = j + 1
                key = (fold, sid, ep.get("task"), j)
                if name not in per_ctrl:
                    per_ctrl[name] = {}
                per_ctrl[name][key] = bool(ep.get("reached"))
    names = sorted(per_ctrl.keys())
    print("controllers: %s" % names)
    for n in names:
        print("  %-10s %d episodes" % (n, len(per_ctrl[n])))

    # 只保留所有控制器都有的键（严格配对）
    common = set(per_ctrl[names[0]].keys())
    for n in names[1:]:
        common &= set(per_ctrl[n].keys())
    common = sorted(common)
    print("  paired keys: %d" % len(common))
    if not common:
        print("  (no exact pairing keys; falling back to counts)")
        for n in names:
            v = list(per_ctrl[n].values())
            print("  %-10s n=%d arrival=%.1f%%" % (n, len(v), 100 * np.mean(v)))
        return

    # 按任务拆
    def subset(task):
        return [k for k in common if k[2] == task]

    rng = np.random.default_rng(0)
    print()
    print("=== paired comparisons (bootstrap over episodes) ===")
    for task in ("obstacle", "straight", "all"):
        keys = common if task == "all" else subset(task)
        if len(keys) < 10:
            continue
        print("  task=%s n=%d" % (task, len(keys)))
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                A = np.array([per_ctrl[names[i]][k] for k in keys], dtype=float)
                B = np.array([per_ctrl[names[j]][k] for k in keys], dtype=float)
                d = B - A
                idx = rng.integers(0, len(d), size=(a.n_boot, len(d)))
                boots = d[idx].mean(axis=1)
                lo, hi = np.percentile(boots, [2.5, 97.5])
                b01 = int(((A == 0) & (B == 1)).sum())
                c10 = int(((A == 1) & (B == 0)).sum())
                p = mcnemar_exact(b01, c10)
                print("    %-10s -> %-10s  delta=%+.3f  boot95%%=[%+.3f,%+.3f]  "
                      "b=%d c=%d  McNemar p=%.4f"
                      % (names[i], names[j], d.mean(), lo, hi, b01, c10, p))
        print()

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(n_paired=len(common), controllers=names), indent=1),
                           encoding="utf-8")


if __name__ == "__main__":
    main()