# -*- coding: utf-8 -*-
"""端到端方向测试：左路点必须左转（2026-11-21）。

为什么必须有这个测试：
  2026-11-20 发现 omega 的符号链在**四处不一致**：
    标签(左正) -> 执行器(反号) -> service(左正)  净结果 = 右转
  单看任何一处都"有注释解释"，只有端到端跑一遍才暴露。
  本测试把「输入语义 -> 输出方向」钉死，任何一处再改错都会红。

测三层（由内到外）：
  1. 标签层  : 数据里「目标在左」时 omega 应为正（右正约定下应为负）
  2. 执行层  : omega_to_delta_deg 的符号必须与 service 约定一致
  3. 闭环层  : 给一个左侧路点，模拟执行 1 秒，航向必须朝左变化

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\test_omega_end_to_end.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

OMEGA_RIGHT_POSITIVE = True   # 全系统的约定：ω>0 = 右转


def check(name: str, ok: bool, detail: str) -> bool:
    print("  [%s] %-42s %s" % ("PASS" if ok else "FAIL", name, detail))
    return bool(ok)


def main():
    import policy_executor as E
    import closedloop_sim as C

    results = []
    print("=" * 72)
    print("1) executor: omega -> delta_deg (service is left-positive)")
    print("=" * 72)
    w_max = 1.57
    d_pos = float(E.omega_to_delta_deg(1.0, w_max, 100))
    d_neg = float(E.omega_to_delta_deg(-1.0, w_max, 100))
    # omega>0 = 右转；service delta_deg>0 = 左转 => omega>0 必须给 delta_deg<0
    results.append(check("omega>0 -> delta_deg<0", d_pos < 0, "delta_deg=%+.3f" % d_pos))
    results.append(check("omega<0 -> delta_deg>0", d_neg > 0, "delta_deg=%+.3f" % d_neg))

    print()
    print("=" * 72)
    print("2) simulator: omega>0 must turn RIGHT")
    print("=" * 72)
    ag = C.Agent(xy=np.array([0.0, 0.0]), fwd=np.array([0.0, 1.0]))   # 面朝 +Z
    right0 = ag.right().copy()
    act = np.array([0.0, 0.0, +1.0])       # 纯右转
    ag.step(act, dt=0.5)
    moved = float(np.dot(ag.fwd - np.array([0.0, 1.0]), right0))
    results.append(check("omega>0 turns toward right vector", moved > 1e-3,
                          "dot(d_fwd, right)=%+.4f" % moved))
    ag2 = C.Agent(xy=np.array([0.0, 0.0]), fwd=np.array([0.0, 1.0]))
    right0 = ag2.right().copy()
    ag2.step(np.array([0.0, 0.0, -1.0]), dt=0.5)
    moved2 = float(np.dot(ag2.fwd - np.array([0.0, 1.0]), right0))
    results.append(check("omega<0 turns toward left (away from right)", moved2 < -1e-3,
                          "dot(d_fwd, right)=%+.4f" % moved2))

    print()
    print("=" * 72)
    print("3) end-to-end: left waypoint => turn left")
    print("=" * 72)
    for name, ctrl in (("heuristic", C.HeuristicController()),):
        ag = C.Agent(xy=np.array([0.0, 0.0]), fwd=np.array([0.0, 1.0]))
        right0 = ag.right().copy()
        wp = np.array([-3.0, 3.0], np.float32)      # 左前方
        blk = ctrl.act(wp_body=wp)
        om = float(blk[0][2])
        # ω>0 = 右转，所以「左路点」应得到 ω<0
        results.append(check("%s: left wp -> omega<0" % name, om < 0,
                              "omega=%+.3f" % om))
        for k in range(4):
            ag.step(blk[k])
        turned = float(np.dot(ag.fwd - np.array([0.0, 1.0]), right0));
        results.append(check("%s: actual motion is leftward" % name, turned < -1e-3,
                              "dot(d_fwd, right)=%+.4f" % turned));

    print()
    print("=" * 72)
    n_ok = sum(results)
    print("%d/%d checks passed" % (n_ok, len(results)))
    print("=" * 72)
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())