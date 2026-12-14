# -*- coding: utf-8 -*-
"""闭环诊断：ω 缩放能否救回来（2026-11-20）。

假设：模型对 ω 的幅度收缩了（pred std 0.88 vs true 1.47 => 只到 60%），
闭环里「转不够 -> 冲出去」是主要失败原因。
做法：把模型输出的 ω 乘一个系数再执行，看到达率怎么变。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closedloop_sim as C  # noqa: E402
import closedloop_eval as E  # noqa: E402


class Scaled:
    def __init__(self, base, k_omega=1.0, k_vz=1.0):
        self.base = base
        self.k_omega = float(k_omega)
        self.k_vz = float(k_vz)
        self.kind = base.kind
        self.name = base.name

    def act(self, **kw):
        a = self.base.act(**kw).copy()
        a[:, 1] *= self.k_vz
        a[:, 2] *= self.k_omega
        return a


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"G:\vrc_recording")
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v9wp")
    ap.add_argument("--cache", default=r".venv_xpu\cache\vision_m0_policy_448_v9wp_491012250ffb")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--which", default="numeric")
    ap.add_argument("--out", default=r".venv_xpu\runs\closedloop\scale_diag.json")
    a = ap.parse_args(argv)

    ds = Path(a.dataset)
    root = Path(a.root)
    ctx = E.build_fold_context(ds, a.fold, 0)
    ctx["cache_dir"] = a.cache
    vis = E.build_vis_lookup(ds, ctx)

    ck = (r".venv_xpu\runs\v9num_long\dump\numeric_fold%d.pt" % a.fold
          if a.which == "numeric"
          else r".venv_xpu\runs\v9vq_long\dump\vision_query_fold%d.pt" % a.fold)
    kind = "numeric" if a.which == "numeric" else "vision_query"
    base = C.ModelController(ck, kind, E._act_norm(ck), ctx["mu"], ctx["sd"])

    out = {}
    for scale in (1.0, 1.5, 2.0, 2.5):
        ctrl = Scaled(base, k_omega=scale)
        res = []
        for sid in ctx["sids"]:
            sess = root / sid
            if not (sess / "meta.json").exists():
                continue
            world = C.load_world(sess, ds / sid)
            world["vis"] = vis.get(sid)
            for t in C.make_tasks(world["cor"], a.episodes, seed=0):
                r = C.run_episode(ctrl, world, t["s0"], t["goal_s"], t["task"])
                r["sid"] = sid
                res.append(r)
        s = C.summarize(res)
        out[str(scale)] = s
        print("omega x %.1f : all arrival=%.1f%% collision=%.1f%% | obstacle arrival=%.1f%% | straight arrival=%.1f%%"
              % (scale, 100 * s["all"]["arrival"], 100 * s["all"]["collision"],
                 100 * s.get("obstacle", {}).get("arrival", float("nan")),
                 100 * s.get("straight", {}).get("arrival", float("nan"))), flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(which=a.which, fold=a.fold, results=out),
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done]")


if __name__ == "__main__":
    main()