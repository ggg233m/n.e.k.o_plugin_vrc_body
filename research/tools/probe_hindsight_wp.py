# -*- coding: utf-8 -*-
"""hindsight waypoint (2026-11-20).

为什么需要它：
  causal 模式下 wp 恒为 [0,0]（build_policy_dataset.py:687），
  **模型完全没有目标输入** ⇒ 同一画面左转右转都合理，ω 天然多峰。
  没有目标，闭环里也没法指挥它往哪走，到达率测不出来。

为什么这次不算泄漏：
  旧 waypoint_body 的 horizon = K_STEPS*STEP_S = 1.2s，**与动作块严格等长**，
  等于把「接下来 1.2 秒怎么走」直接告诉了模型 ⇒ 那才是泄漏。
  这里改成 **2~5 秒跨度的稀疏目标点**（可由上层规划器提供），
  只给「往哪走」，不给「怎么走」。

关键设计：
  * horizon 从 [2, 5] 秒里**随机取**（每个样本一个），避免固定跨度被当成捷径
  * 目标点取「t + horizon 时刻的实际位置」，转到**机体系**（右正/前正）
  * 距离上限 LOOKAHEAD_MAX_M，超了截断（远处一个点没意义）
  * 训练/测试同一套规则；部署时由规划器给目标

用法（在 build_labels 内部调用，或单独验证）::
    .venv_xpu\\Scripts\\python.exe research\\tools\probe_hindsight_wp.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

HORIZON_MIN_S = 2.0
HORIZON_MAX_S = 5.0
LOOKAHEAD_MAX_M = 8.0


def hindsight_wp(t_obs: float, path: dict, fwd: np.ndarray,
                 horizon_s: float, max_m: float = LOOKAHEAD_MAX_M) -> list[float] | None:
    """t_obs + horizon_s 时刻的实际位置，转到机体系 (dx 右正, dz 前正)。

    与旧 waypoint_body 的根本区别：**horizon 是秒级（2~5s），不是动作块长度（1.2s）**。
    给出的是「目标在哪」，不是「下一步怎么动」。
    """
    t, p = path["t"], path["p"]
    if len(t) < 2 or t_obs < t[0]:
        return None
    tq = min(t_obs + float(horizon_s), float(t[-1]))
    if tq <= t_obs + 1e-6:
        return None

    def at(tt: float):
        j = int(np.searchsorted(t, tt, side="right") - 1)
        j = max(0, min(j, len(t) - 2))
        frac = (tt - t[j]) / max(t[j + 1] - t[j], 1e-9)
        return p[j] + frac * (p[j + 1] - p[j])

    p0 = at(t_obs)
    target = at(tq)
    d = np.asarray(target) - np.asarray(p0)
    n = float(np.hypot(*d))
    if n > max_m:
        d = d * (max_m / n)
        n = max_m
    if n < 1e-6:
        return [0.0, 0.0]
    fx, fz = fwd
    dx = float(d[0] * fz + d[1] * -fx)   # 右向
    dz = float(d[0] * fx + d[1] * fz)    # 前向
    return [round(dx, 4), round(dz, 4)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v8omnow")
    ap.add_argument("--root", default=r"G:\vrc_recording")
    ap.add_argument("--out", default=r".venv_xpu\runs\hindsight_wp")
    a = ap.parse_args(argv)

    import build_policy_dataset as B
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from probe_s1_baselines import load_world_map

    root = Path(a.root)
    sess = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("2026"))[0]
    print("[sess]", sess.name, flush=True)
    st = B.load_streams(sess)
    st["fwd"] = B.hmd_forward(st["quat"])
    path = B.build_dr_path(st)
    anchor, _ = B.load_anchor(sess)
    frame_abs = st["f_t"] + anchor

    rng = np.random.default_rng(0)
    g = np.arange(frame_abs[0] + 0.5, frame_abs[-1] - 5.0, 0.2)
    sel = rng.choice(len(g), size=min(400, len(g)), replace=False)
    ys = []
    for i in sorted(sel):
        t_obs = g[i]
        j = int(np.searchsorted(st["h_t"], t_obs, side="right") - 1)
        j = max(0, min(j, len(st["fwd"]) - 1))
        hz = float(rng.uniform(HORIZON_MIN_S, HORIZON_MAX_S))
        w = hindsight_wp(t_obs, path, st["fwd"][j], hz)
        if w is not None:
            ys.append(w)
    Y = np.asarray(ys)
    print("[wp] n=%d" % len(Y), flush=True)
    print("  dx(右): mean=%+.2f std=%.2f  p5=%+.2f p95=%+.2f"
          % (Y[:,0].mean(), Y[:,0].std(), np.percentile(Y[:,0],5), np.percentile(Y[:,0],95)))
    print("  dz(前): mean=%+.2f std=%.2f  p5=%+.2f p95=%+.2f"
          % (Y[:,1].mean(), Y[:,1].std(), np.percentile(Y[:,1],5), np.percentile(Y[:,1],95)))
    d = np.hypot(Y[:,0], Y[:,1])
    print("  |wp|  : p50=%.2f p90=%.2f  >%.0fm 占比=%.1f%%"
          % (np.percentile(d,50), np.percentile(d,90), LOOKAHEAD_MAX_M, 100*(d>=LOOKAHEAD_MAX_M*0.99).mean()))
    print()
    print("  对照：旧 near 模式 |wp| p50=0.37m（horizon=1.2s 与动作块等长 -> 泄漏）")

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "wp_stats.json").write_text(json.dumps(dict(
        n=len(Y), dx_mean=float(Y[:,0].mean()), dz_mean=float(Y[:,1].mean()),
        dist_p50=float(np.percentile(d,50)), dist_p90=float(np.percentile(d,90)),
        horizon=(HORIZON_MIN_S, HORIZON_MAX_S), max_m=LOOKAHEAD_MAX_M), indent=1), encoding="utf-8")
    print("[done]")


if __name__ == "__main__":
    main()