# -*- coding: utf-8 -*-
r"""26 帧盲测验货对账（阶段 2A 步骤 3.1）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEED = ROOT / ".tmp" / "g5_vlm_seed"
OUT = ROOT / ".tmp" / "g5_dataset_v1"
POS_TO_POL = {"left": -1, "right": 1}
TURN_TO_POL = {"left": -1, "right": 1, "straight": 0}


def main():
    truth = json.loads((SEED / "_truth.json").read_text(encoding="utf-8"))
    far = {t["fi"]: t for t in truth["onset"] if t["rem"] >= 1.0}
    ann = {}
    for f in sorted(OUT.glob("blind26_out_b*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                r = json.loads(line)
                ann[r["fi"]] = r
    print("[data] truth=%d  annot=%d" % (len(far), len(ann)), flush=True)

    def pol(v):
        return 0 if v == 0 else (1 if v > 0 else -1)

    rows = []
    for fi, t in far.items():
        a = ann.get(fi)
        if not a:
            continue
        rows.append(dict(fi=fi, sid=t["sid"], az=t["az"], landmark=t["landmark"],
                         pos=a["pos"], turn=a["suggested_turn"],
                         visible=bool(a["visible"]), dist=a["dist"],
                         think=a.get("think_en", "")))

    ev = [r for r in rows if r["pos"] in ("left", "right")]
    k = sum(1 for r in ev if POS_TO_POL[r["pos"]] == pol(np.sign(r["az"])))
    ev2 = [r for r in rows if r["turn"] in ("left", "right")]
    k2 = sum(1 for r in ev2 if TURN_TO_POL[r["turn"]] == pol(np.sign(r["az"])))
    nvis = sum(1 for r in rows if r["visible"] and r["pos"] != "not_visible")

    out = dict(
        n_truth=len(far), n_annot=len(ann), n_used=len(rows),
        pos_agree=k, pos_eval=len(ev), pos_pct=(100.0 * k / len(ev) if ev else None),
        turn_agree=k2, turn_eval=len(ev2),
        turn_pct=(100.0 * k2 / len(ev2) if ev2 else None),
        visible=nvis, visible_pct=(100.0 * nvis / len(rows) if rows else None),
        pos_dist={p: sum(1 for r in rows if r["pos"] == p)
                  for p in ("left", "center", "right", "not_visible")},
        rows=rows)
    (OUT / "hy4_blind26.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    print("[blind26] visible %.0f%% (%d/%d)" % (100.0 * nvis / len(rows), nvis, len(rows)))
    print("[blind26] pos 一致 %d/%d = %.0f%%" % (k, len(ev), 100.0 * k / max(1, len(ev))))
    print("[blind26] turn 一致 %d/%d = %.0f%%"
          % (k2, len(ev2), 100.0 * k2 / max(1, len(ev2))))
    print("[blind26] pos 分布 %s" % out["pos_dist"])
    print("[out] -> %s" % (OUT / "hy4_blind26.json"))


if __name__ == "__main__":
    main()
