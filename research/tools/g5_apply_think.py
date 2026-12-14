# -*- coding: utf-8 -*-
r"""把蒸馏出的 think 注入 g5_dataset_v1 并做质量校验（阶段 2A 步骤 3.2 收尾）。"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".tmp" / "g5_dataset_v1"

FORBID = ("<|action_start|>", "<|action_end|>", "<think>", "</think>")
LORE_PAT = r"\b(quest|boss|inventory|mana|health bar|rpg|player character|npc|dialogue)\b"
CONF_PAT = r"\b(probabl|maybe|perhaps|i guess|might be|could be|seems like)\b"
LEFT_PAT = r"\bleft\b"
RIGHT_PAT = r"\bright\b"
STRAIGHT_PAT = r"\b(straight|ahead|forward|onward|continue)\b"
WORD_PAT = r"[A-Za-z0-9_\u0027\-]+"


def wc(s):
    return len(re.findall(WORD_PAT, s or ""))


def _strip_nonlateral(t):
    """去掉 "right overhead" / "right in front" / "right at" 这类非方位用法。

    实测坑：模型常写 "rings glow right overhead"（= 正上方），若按 right 判定
    会被误判为方向冲突。这里先把这些短语抹掉再统计方位词。
    """
    pats = [
        r"\bright (overhead|in front|ahead|there|next|after|before|at|behind|now|side of the|up|down|on|off|away|past|through|beside|along|by|from|into|out)\b",
        r"\b(just|straight|right) (overhead|above)\b",
    ]
    for p in pats:
        t = re.sub(p, " ", t, flags=re.I)
    return t


def dir_ok(think, az, side, skill):
    t = _strip_nonlateral(think)
    has_l = bool(re.search(LEFT_PAT, t, re.I))
    has_r = bool(re.search(RIGHT_PAT, t, re.I))
    if skill == "PASS_BY" and side in ("left", "right"):
        return (has_l and not has_r) if side == "left" else (has_r and not has_l)
    if az is None:
        return True
    if az < -10:
        return has_l and not has_r
    if az > 10:
        return has_r and not has_l
    # |az|<=10：目标基本正前。此时出现左右词只允许是**局部避障**语境
    # （"slip past on the left"、"step around the right side"），
    # 不能是"目标在左/右"（那会与几何真值矛盾）。
    if not has_l and not has_r:
        return True
    avoidance = re.search(
        r"\b(past|around|avoid|block\w*|skirt|slip|ease|dodge|clear|step\w*|sidestep|move\w*)\b",
        think, re.I)
    return bool(avoidance)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default=str(OUT / "g5_train.jsonl"))
    ap.add_argument("--out", default=str(OUT / "g5_train_think.jsonl"))
    a = ap.parse_args(argv)

    rows = [json.loads(l) for l in Path(a.jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    ann = {}
    for f in sorted(OUT.glob("th_out_b*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                r = json.loads(line)
                ann[(r["sid"], int(r["fi"]))] = r
    print("[in] %d rows, %d annotated" % (len(rows), len(ann)), flush=True)

    stats = Counter()
    bad = []
    for r in rows:
        k = (r["sid"], int(r["fi"]))
        t = ann.get(k)
        if not t or not (t.get("think_en") or "").strip():
            stats["no_think"] += 1
            r["think"] = ""
            r.pop("landmark_seen", None)
            continue
        th = " ".join(t["think_en"].split())
        reasons = []
        n = wc(th)
        if not (12 <= n <= 45):
            reasons.append("words=%d" % n)
        if any(b in th for b in FORBID) or "<" in th or ">" in th:
            reasons.append("tags")
        if re.search(LORE_PAT, th, re.I):
            reasons.append("lore")
        if re.search(CONF_PAT, th, re.I):
            reasons.append("hedge")
        if not dir_ok(th, r.get("geom_az"), r.get("side"), r["skill"]):
            reasons.append("dir")
        if reasons:
            bad.append(dict(sid=r["sid"], fi=r["fi"], skill=r["skill"],
                            why=reasons, think=th[:110]))
            stats["rejected:" + ",".join(reasons)] += 1
            r["think"] = ""
        else:
            r["think"] = th
            r["landmark_seen"] = (t.get("landmark_seen") or "").strip()
            stats["ok"] += 1

    with Path(a.out).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_think = sum(1 for r in rows if r["think"])
    print()
    print("[result] think=%d/%d = %.1f%%" % (n_think, len(rows), 100.0 * n_think / len(rows)))
    print("[result] stats: %s" % dict(stats))
    if bad:
        print("[result] 前 8 条被拒:")
        for x in bad[:8]:
            print("   %s/%d %s %s :: %s" % (x["sid"][-6:], x["fi"], x["skill"],
                                             x["why"], x["think"][:70]))
    (OUT / "think_quality.json").write_text(json.dumps(dict(
        n_rows=len(rows), n_think=n_think,
        think_ratio=round(100.0 * n_think / len(rows), 2),
        stats=dict(stats), rejected=bad[:60]), ensure_ascii=False, indent=1),
        encoding="utf-8")
    print("[out] -> %s" % a.out)


if __name__ == "__main__":
    main()

