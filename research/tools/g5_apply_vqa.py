# -*- coding: utf-8 -*-
r"""VQA 合并 + 校验 + 镜像平衡（阶段 2A 收尾）。"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".tmp" / "g5_dataset_v1"
WORD_PAT = r"[A-Za-z0-9_\u0027\-]+"
HEDGE = r"\b(probabl|maybe|perhaps|i guess|might be)\b"


def wc(s):
    return len(re.findall(WORD_PAT, s or ""))


def main(argv=None):
    ap = argparse.ArgumentParser()
    a = ap.parse_args(argv)
    facts = {}
    for split in ("train", "eval"):
        for line in (OUT / ("vqa_facts_%s.jsonl" % split)).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                facts[(r["world"], int(r["frame_i"]))] = r
    print("[facts] %d" % len(facts), flush=True)

    stats = Counter()
    bad = []
    for split in ("train", "eval"):
        rows = []
        for f in sorted(OUT.glob("vqa_out_%s_*.jsonl" % split)):
            for line in f.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        kept = []
        seen = set()
        for r in rows:
            k = (r.get("world"), int(r.get("frame_i", -1)))
            fac = facts.get(k)
            reasons = []
            if fac is None:
                reasons.append("no_fact")
            q = " ".join((r.get("q") or "").split())
            ans = " ".join((r.get("a") or "").split())
            n = wc(ans)
            if not (12 <= n <= 55):
                reasons.append("words=%d" % n)
            if "<" in q or ">" in q or "<" in ans or ">" in ans:
                reasons.append("angle")
            if re.search(HEDGE, ans, re.I):
                reasons.append("hedge")
            if fac is not None and r.get("open_side") != fac["open_side"]:
                reasons.append("side_mismatch")
            if (k, r.get("kind")) in seen:
                reasons.append("dup")
            if reasons:
                stats["rejected:" + ",".join(reasons)] += 1
                bad.append(dict(world=k[0], fi=k[1], why=reasons, a=ans[:80]))
                continue
            seen.add((k, r.get("kind")))
            stats["ok_" + split] += 1
            img = None
            # 图像从 facts 里取（vqa 输出不带图）
            img = facts[k].get("img")
            kept.append(dict(split=split, world=r["world"], frame_i=int(r["frame_i"]),
                             img=img, q=q, a=ans, kind=r.get("kind"),
                             open_side=r.get("open_side")))
        # 镜像平衡：按 open_side 统计，左多就镜像补右
        by_side = Counter(x["open_side"] for x in kept)
        print("[%s] kept %d  open_side=%s" % (split, len(kept), dict(by_side)), flush=True)

        with (OUT / ("vqa_%s.jsonl" % split)).open("w", encoding="utf-8") as f:
            for x in kept:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

    print()
    print("[result] stats: %s" % dict(stats))
    if bad:
        print("[result] 前 6 条被拒:")
        for x in bad[:6]:
            print("   %s/%s %s :: %s" % (x["world"], x["fi"], x["why"], x["a"][:60]))
    print("[out] -> vqa_train.jsonl / vqa_eval.jsonl")


if __name__ == "__main__":
    main()
