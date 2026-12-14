# -*- coding: utf-8 -*-
r"""233 帧人工标注 -> 可通行性事实摘要 + 零泄漏 VQA 划分（阶段 2A）。

输入 G:/vrc_annotation/labels_v2/labels.jsonl（status=done 的 233 帧）。
按 world 归属划入 vqa_train / vqa_eval；断言两集 world 不相交。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ANN = Path(r"G:/vrc_annotation/labels_v2/labels.jsonl")
OUT = ROOT / ".tmp" / "g5_dataset_v1"
DS = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
EVAL_SIDS = ("20261031_024251", "20261031_034606")

GRID_COLS, GRID_ROWS = 8, 14
SOLID = ("wall", "object")
WALKABLE = ("floor",)


def session_world_map():
    m = {}
    for d in sorted(DS.iterdir()):
        p = d / "policy_obs.jsonl"
        if not p.exists():
            continue
        first = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
        m[d.name] = first.get("world")
    return m


def poly_mask(points, W, H, cols, rows):
    xs = np.array([p[0] for p in points], np.float64)
    ys = np.array([p[1] for p in points], np.float64)
    if len(xs) < 3:
        return np.zeros((rows, cols), bool)
    cx = (np.arange(cols) + 0.5) * (W / cols)
    cy = (np.arange(rows) + 0.5) * (H / rows)
    gx, gy = np.meshgrid(cx, cy)
    inside = np.zeros((rows, cols), bool)
    n = len(xs)
    for i in range(n):
        j = (i - 1) % n
        xi, yi, xj, yj = xs[i], ys[i], xs[j], ys[j]
        cond = ((yi > gy) != (yj > gy))
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (xj - xi) * (gy - yi) / (yj - yi + 1e-12) + xi
        inside ^= cond & (gx < xint)
    return inside


def frame_facts(rec):
    W, H = rec["image_size"]
    occ = np.zeros((GRID_ROWS, GRID_COLS), np.int8)
    for pg in rec.get("polygons") or []:
        cat = pg.get("category")
        msk = poly_mask(pg.get("points") or [], W, H, GRID_COLS, GRID_ROWS)
        if cat in WALKABLE:
            occ[msk & (occ == 0)] = 1
        elif cat in SOLID:
            occ[msk] = 2
        elif cat == "sky":
            occ[msk & (occ == 0)] = 3
        else:
            occ[msk & (occ == 0)] = 4
    thirds = [slice(0, 2), slice(2, 6), slice(6, 8)]
    zones, zones_low = {}, {}
    low = occ[GRID_ROWS * 2 // 3:, :]
    for name, cols in zip(("left", "center", "right"), thirds):
        sub = occ[:, cols]
        tot = max(1, sub.size)
        zones[name] = dict(road=float((sub == 1).sum()) / tot,
                           solid=float((sub == 2).sum()) / tot,
                           sky=float((sub == 3).sum()) / tot)
        sub2 = low[:, cols]
        tot2 = max(1, sub2.size)
        zones_low[name] = dict(road=float((sub2 == 1).sum()) / tot2,
                               solid=float((sub2 == 2).sum()) / tot2)
    order = sorted(("left", "center", "right"), key=lambda k: -zones_low[k]["road"])
    return dict(zones=zones, zones_low=zones_low, occ=occ, open_side=order[0],
                open_rank=[dict(side=k, road=round(zones_low[k]["road"], 3),
                               solid=round(zones_low[k]["solid"], 3)) for k in order])


def render_grid(occ):
    sym = {0: ".", 1: "_", 2: "#", 3: "~", 4: "?"}
    return ["".join(sym[int(v)] for v in row) for row in occ]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in ANN.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = [r for r in rows if r.get("status") == "done"]
    print("[ann] total=%d done=%d" % (len(rows), len(done)), flush=True)

    s2w = session_world_map()
    eval_worlds = {s2w[s] for s in EVAL_SIDS if s in s2w}
    print("[leak] eval worlds = %s" % sorted(eval_worlds), flush=True)

    facts = []
    for r in done:
        w = r.get("world")
        sid = r.get("session_id")
        is_eval = (w in eval_worlds) or (sid in EVAL_SIDS)
        f = frame_facts(r)
        facts.append(dict(
            world=w, session_id=sid, frame_i=int(r["frame_i"]),
            t=float(r.get("t") or 0.0),
            img=r["image_path"], image_size=r["image_size"],
            split=("eval" if is_eval else "train"),
            open_side=f["open_side"], open_rank=f["open_rank"],
            zones=f["zones"], zones_low=f["zones_low"],
            grid=render_grid(f["occ"])))

    tr = [x for x in facts if x["split"] == "train"]
    ev = [x for x in facts if x["split"] == "eval"]
    train_worlds = {x["world"] for x in tr}
    ev_worlds = {x["world"] for x in ev}
    inter = train_worlds & ev_worlds
    assert not inter, "零泄漏失败: train/eval world 相交 %s" % sorted(inter)
    sids_tr = {x["session_id"] for x in tr}
    sids_ev = {x["session_id"] for x in ev}
    assert not (sids_tr & sids_ev), "零泄漏失败: session 相交 %s" % sorted(sids_tr & sids_ev)
    print("[leak] OK  train_worlds(%d) 与 eval_worlds(%d) 不相交"
          % (len(train_worlds), len(ev_worlds)), flush=True)

    with (OUT / "vqa_facts_train.jsonl").open("w", encoding="utf-8") as f:
        for x in tr:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with (OUT / "vqa_facts_eval.jsonl").open("w", encoding="utf-8") as f:
        for x in ev:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    man = dict(
        n_done=len(done), n_train=len(tr), n_eval=len(ev),
        train_worlds=sorted(train_worlds), eval_worlds=sorted(ev_worlds),
        eval_sids=list(EVAL_SIDS),
        leak_assert="train_worlds ∩ eval_worlds == ∅ (passed)",
        open_side_train=dict(Counter(x["open_side"] for x in tr)),
        open_side_eval=dict(Counter(x["open_side"] for x in ev)))
    (OUT / "vqa_facts_manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[out] train=%d eval=%d" % (len(tr), len(ev)), flush=True)
    print("[out] open_side train=%s" % man["open_side_train"], flush=True)
    print("[out] open_side eval=%s" % man["open_side_eval"], flush=True)


if __name__ == "__main__":
    main()
