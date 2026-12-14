# -*- coding: utf-8 -*-
r"""112 帧盲测对账（阶段 2 起步，2026-12-10）。

把 VLM 子代理的盲测标注与几何真值对账，输出 audit_summary.json。
三条账：
  1. 26 帧 rem>=1.0m（几何 100% 真值基准）上 pos/suggested_turn 与 az 的一致率；
  2. 56 帧 rem<1.0m（含 49 帧 turn_in_place）上方向与人类 sign(X) 的一致率；
  3. 30 帧 PASS_BY 上 open_side 与人类实际绕行方向的一致率 + think 质量。
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEED = ROOT / ".tmp" / "g5_vlm_seed"
WORD_RE = re.compile(r"[A-Za-z0-9_\u0027\-]+")


def read_jsonl(p):
    rows = []
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def pct(a, b):
    return (100.0 * a / b) if b else float("nan")


def pol_of(v):
    return 0 if v == 0 else (1 if v > 0 else -1)


def word_count(s):
    return len(WORD_RE.findall(s or ""))


TURN_TO_POL = {"left": -1, "right": 1, "straight": 0}
POS_TO_POL = {"left": -1, "right": 1}


def main():
    truth = json.loads((SEED / "_truth.json").read_text(encoding="utf-8"))
    on_truth = {(t["sid"], t["fi"]): t for t in truth["onset"]}
    pb_truth = {(t["sid"], t["fi"]): t for t in truth["passby"]}

    annot, pb_annot = {}, []
    for f in sorted(SEED.glob("annot_onset_*.jsonl")):
        for r in read_jsonl(f):
            annot[(r["sid"], int(r["fi"]))] = r
    for f in sorted(SEED.glob("annot_passby_*.jsonl")):
        pb_annot += read_jsonl(f)
    print("[data] onset truth=%d annot=%d | passby truth=%d annot=%d"
          % (len(on_truth), len(annot), len(pb_truth), len(pb_annot)), flush=True)

    far = [(k, v) for k, v in on_truth.items() if v["rem"] >= 1.0]
    near = [(k, v) for k, v in on_truth.items() if v["rem"] < 1.0]

    rows_far = []
    for k, v in far:
        a = annot.get(k)
        if not a:
            continue
        rows_far.append(dict(sid=k[0], fi=k[1], az=v.get("az"), rem=v["rem"],
                             kind=v["kind"], pos=a["pos"], turn=a["suggested_turn"],
                             visible=bool(a["visible"]), dist=a["dist"]))
    # ⚠️ 分母口径（2026-12-10 修）：pos=center / not_visible 是**不表态**，
    # 不能当"猜错"计入分母（否则会把 88% 可见率下的 58% 压成 30%）。
    # 一致率只在"明确给了左右"的帧上算。
    ev = [r for r in rows_far if r["pos"] in ("left", "right") and r["az"] is not None]
    k1 = sum(1 for r in ev if POS_TO_POL[r["pos"]] == pol_of(np.sign(r["az"])))
    evv = [r for r in ev if abs(r["az"]) >= 10]
    k1v = sum(1 for r in evv if POS_TO_POL[r["pos"]] == pol_of(np.sign(r["az"])))
    nvis = sum(1 for r in rows_far if r["visible"] and r["pos"] != "not_visible")

    rows_near = []
    for k, v in near:
        a = annot.get(k)
        if not a:
            continue
        rows_near.append(dict(sid=k[0], fi=k[1], X=v.get("X"), rem=v["rem"],
                             kind=v["kind"], pos=a["pos"], turn=a["suggested_turn"],
                             visible=bool(a["visible"]), dist=a["dist"]))
    n2 = [r for r in rows_near if POS_TO_POL.get(r["pos"]) is not None
          and r.get("X") is not None]
    k2 = sum(1 for r in n2 if POS_TO_POL[r["pos"]] == pol_of(np.sign(r["X"])))
    n2t = [r for r in n2 if (r["kind"] or "").startswith("turn_")]
    k2t = sum(1 for r in n2t if POS_TO_POL[r["pos"]] == pol_of(np.sign(r["X"])))

    pb_rows = []
    for a in pb_annot:
        k = (a["sid"], int(a["fi"]))
        t = pb_truth.get(k)
        if not t:
            continue
        pb_rows.append(dict(sid=k[0], fi=k[1], truth=t["turn_side_truth"],
                            open_side=a["open_side"], obstacle=a["obstacle"],
                            obstacle_pos=a["obstacle_pos"], think=a["think_en"]))
    ident = [r for r in pb_rows if (r["obstacle"] or "").strip().lower() not in ("none", "")]
    side = [r for r in pb_rows if r["open_side"] in ("left", "right")]
    k3 = sum(1 for r in side if r["open_side"] == r["truth"])

    all_think = [a.get("think_en", "") for a in annot.values()]
    all_think += [a.get("think_en", "") for a in pb_annot]
    wc = [word_count(t) for t in all_think]
    inrange = sum(1 for w in wc if 15 <= w <= 40)
    lore = sum(1 for t in all_think if re.search(
        r"\b(quest|boss|inventory|mana|health bar|player character)\b", t, re.I))
    tag = sum(1 for t in all_think if "<" in t or ">" in t)
    conf = sum(1 for t in all_think if re.search(
        r"\b(probabl|confidence|certainly|i guess)\b", t, re.I))
    cnt = Counter(t.strip().lower() for t in all_think)
    dup = sum(c - 1 for c in cnt.values() if c > 1)

    out = {}
    out["meta"] = dict(
        note="会话策略只允许父路由，实际标注模型是 workbuddy/deepseek-v4.1-flash（非 hy4-preview）",
        n_onset=len(annot), n_passby=len(pb_annot),
        blind="标注员未获 az / X / 绕行方向")
    out["onset_rem_ge1"] = dict(
        n=len(rows_far), n_visible=nvis, visible_pct=pct(nvis, len(rows_far)),
        n_eval=len(ev), agree_pct=pct(k1, len(ev)),
        n_eval_vis=len(evv), agree_vis_pct=pct(k1v, len(evv)),
        not_visible=sum(1 for r in rows_far if r["pos"] == "not_visible"),
        center=sum(1 for r in rows_far if r["pos"] == "center"), rows=rows_far)
    out["onset_rem_lt1"] = dict(
        n=len(rows_near),
        n_turn_in_place=sum(1 for r in rows_near if (r["kind"] or "").startswith("turn_")),
        n_eval=len(n2), agree_pct=pct(k2, len(n2)),
        n_eval_tip=len(n2t), agree_tip_pct=pct(k2t, len(n2t)),
        pos_dist=dict(Counter(r["pos"] for r in rows_near)), rows=rows_near)
    out["passby"] = dict(
        n=len(pb_rows), identified_pct=pct(len(ident), len(pb_rows)),
        n_side_eval=len(side), side_agree_pct=pct(k3, len(side)),
        open_side_dist=dict(Counter(r["open_side"] for r in pb_rows)),
        truth_dist=dict(Counter(r["truth"] for r in pb_rows)), rows=pb_rows)
    out["think_quality"] = dict(
        n=len(all_think),
        words_p50=float(np.median(wc)) if wc else 0.0,
        words_min=int(min(wc)) if wc else 0,
        words_max=int(max(wc)) if wc else 0,
        in_15_40_pct=pct(inrange, len(wc)),
        rpg_lore_pct=pct(lore, len(all_think)),
        has_angle_bracket_pct=pct(tag, len(all_think)),
        confidence_words_pct=pct(conf, len(all_think)),
        exact_duplicates=dup)

    dst = SEED / "audit_summary.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[out] %s" % dst, flush=True)
    print("[1] rem>=1m agree %d/%d=%.0f%% | |az|>=10 %d/%d=%.0f%% | visible %.0f%%"
          % (k1, len(ev), pct(k1, len(ev)), k1v, len(evv), pct(k1v, len(evv)),
             pct(nvis, len(rows_far))), flush=True)
    print("    not_visible %d/%d = %.0f%%"
          % (sum(1 for r in rows_far if r["pos"] == "not_visible"), len(rows_far),
             pct(sum(1 for r in rows_far if r["pos"] == "not_visible"), len(rows_far))),
          flush=True)
    print("[2] rem<1m agree %d/%d=%.0f%% | turn_in_place %d/%d=%.0f%%"
          % (k2, len(n2), pct(k2, len(n2)), k2t, len(n2t), pct(k2t, len(n2t))), flush=True)
    print("[3] passby identified %.0f%% | side agree %d/%d=%.0f%%"
          % (pct(len(ident), len(pb_rows)), k3, len(side), pct(k3, len(side))), flush=True)
    print("[4] think words p50=%.0f range=%d-%d in15-40=%.0f%% lore=%.0f%% dups=%d"
          % (out["think_quality"]["words_p50"], out["think_quality"]["words_min"],
             out["think_quality"]["words_max"], out["think_quality"]["in_15_40_pct"],
             out["think_quality"]["rpg_lore_pct"], dup), flush=True)


if __name__ == "__main__":
    main()
