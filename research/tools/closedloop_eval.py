# -*- coding: utf-8 -*-
"""闭环评测：在 fold 留出世界上跑 heuristic / numeric / vision（2026-11-20）。

只用手上已有的东西：
  * 走廊 = DR 轨迹（人类走过的 = 已知可走）
  * 观测 = 缓存里的视觉 token（按虚拟时刻取最近行，不渲染新视角）
  * 归一化 = 与训练完全一致（本折 train 折的 mean/std）

⚠️ 本仿真是**代理**，不是真机：
   - 碰撞判据是「离开走廊中心线 > CORRIDOR_M」，保守但不对应真实几何
   - 画面是最近录制帧，不是新视角
   - 无物理、无其他玩家
结论只能用来**排序控制器**，不能当绝对性能。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\closedloop_eval.py \\
        --fold 0 --controllers heuristic,numeric,vision
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closedloop_sim as C  # noqa: E402


def build_fold_context(ds: Path, fold: int, seed: int = 0):
    import train_policy_lora as T
    from probe_s1_baselines import load_world_map, make_folds, numeric7
    samples = T.build_index(ds, None)
    wm = load_world_map(ds)
    worlds = np.array([wm.get(s["sid"], s["sid"]) for s in samples])
    num = np.array([numeric7(s) for s in samples], dtype=np.float32)
    folds = make_folds(worlds, 5, seed)
    tw = folds[fold]
    te = np.where(np.isin(worlds, tw))[0]
    tr_all = np.where(~np.isin(worlds, tw))[0]
    hold = sorted(set(worlds[tr_all].tolist()))[0]
    inner = tr_all[np.where(worlds[tr_all] == hold)[0]]
    tr = np.setdiff1d(tr_all, inner)
    mu, sd = num[tr].mean(0), num[tr].std(0) + 1e-8
    sids = sorted({samples[i]["sid"] for i in te})
    return dict(samples=samples, num=num, mu=mu, sd=sd, te=te, sids=sids,
                worlds=list(tw))


def build_vis_lookup(ds: Path, ctx) -> dict:
    """sid -> VisLookup(按时刻取缓存 token 行)。"""
    import train_policy_lora as T
    cache = ctx.get("cache_dir")
    if cache is None:
        return {}
    out = {}
    ts = np.array([float(s["t"]) for s in ctx["samples"]])
    sids = np.array([s["sid"] for s in ctx["samples"]])
    for sid in ctx["sids"]:
        f = Path(cache) / ("%s.npy" % sid)
        if not f.exists():
            continue
        arr = np.load(f, mmap_mode="r")
        idx = np.where(sids == sid)[0]
        if len(idx) != arr.shape[0]:
            continue
        out[sid] = C.VisLookup(times=ts[idx], rows=arr)
    return out


class NumLookup:
    def __init__(self, times, rows):
        self.t = np.asarray(times, np.float64)
        self.rows = np.asarray(rows, np.float32)
        o = np.argsort(self.t)
        self.t = self.t[o]
        self.order = o

    def at(self, tq: float):
        j = int(np.searchsorted(self.t, tq))
        j = max(0, min(j, len(self.t) - 1))
        if j > 0 and (tq - self.t[j - 1]) <= (self.t[j] - tq):
            j -= 1
        return self.rows[int(self.order[j])]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"G:\vrc_recording")
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v9wp")
    ap.add_argument("--cache", default=r".venv_xpu\cache\vision_m0_policy_448_v9wp_491012250ffb")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--controllers", default="heuristic,numeric,vision")
    ap.add_argument("--numeric-ckpt", default=r".venv_xpu\runs\v9num_long\dump\numeric_fold0.pt")
    ap.add_argument("--vision-ckpt", default=r".venv_xpu\runs\v9vq_long\dump\vision_query_fold0.pt")
    ap.add_argument("--out", default=r".venv_xpu\runs\closedloop\fold0.json")
    a = ap.parse_args(argv)

    ds = Path(a.dataset)
    root = Path(a.root)
    ctx = build_fold_context(ds, a.fold, a.seed)
    ctx["cache_dir"] = a.cache
    vis = build_vis_lookup(ds, ctx)
    times = np.array([float(s["t"]) for s in ctx["samples"]])
    sids = np.array([s["sid"] for s in ctx["samples"]])
    numlu = {}
    for sid in ctx["sids"]:
        idx = np.where(sids == sid)[0]
        numlu[sid] = NumLookup(times[idx], ctx["num"][idx])

    print("[fold %d] test worlds=%s" % (a.fold, ctx["worlds"]), flush=True)
    print("          sessions=%s" % ctx["sids"], flush=True)

    wanted = [x.strip() for x in a.controllers.split(",") if x.strip()]
    results = {}
    for name in wanted:
        if name == "heuristic":
            ctrl = C.HeuristicController()
        elif name == "numeric":
            ctrl = C.ModelController(a.numeric_ckpt, "numeric",
                                     act_norm=_act_norm(a.numeric_ckpt),
                                     num_mu=ctx["mu"], num_sd=ctx["sd"])
        elif name == "vision":
            ctrl = C.ModelController(a.vision_ckpt, "vision_query",
                                     act_norm=_act_norm(a.vision_ckpt),
                                     num_mu=ctx["mu"], num_sd=ctx["sd"])
        else:
            continue
        res = []
        for sid in ctx["sids"]:
            sess = root / sid
            if not (sess / "meta.json").exists():
                continue
            world = C.load_world(sess, ds / sid)
            world["vis"] = vis.get(sid)
            tasks = C.make_tasks(world["cor"], a.episodes, seed=a.seed)
            for t in tasks:
                r = C.run_episode(ctrl, world, t["s0"], t["goal_s"], t["task"])
                r["sid"] = sid
                res.append(r)
        results[name] = dict(summary=C.summarize(res), episodes=res)
        s = results[name]["summary"]
        print("[%s] all: arrival=%.1f%% collision=%.1f%%  (n=%d)"
              % (name, 100 * s["all"]["arrival"], 100 * s["all"]["collision"], s["all"]["n"]),
              flush=True)

    print()
    print("%-10s %-10s %5s %9s %9s" % ("controller", "task", "n", "arrival", "collision"))
    for name, d in results.items():
        for k in ("straight", "obstacle", "all"):
            if k not in d["summary"]:
                continue
            v = d["summary"][k]
            print("%-10s %-10s %5d %8.1f%% %8.1f%%"
                  % (name, k, v["n"], 100 * v["arrival"], 100 * v["collision"]))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(fold=a.fold, worlds=ctx["worlds"],
                                        sessions=ctx["sids"], results=results),
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    print("[done] %s" % a.out)


def _act_norm(ckpt: str) -> dict:
    import torch
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    return ck["act_norm"]


if __name__ == "__main__":
    main()