"""G5-v1 数据清洗（阶段 3 开训前）：STOP 锁空动作 + FOLLOW_PATH 末帧剔除。"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import g5_protocol as G5

OUT = ROOT / ".tmp" / "g5_dataset_v1"
NOOP = G5.NATIVE_NOOP


def rd(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def clean(rows, tag):
    out = []
    st = Counter()
    for r in rows:
        sk = r["skill"]
        if sk == "STOP":
            if r["action"] != NOOP:
                st["stop_relocked"] += 1
            r = dict(r, action=NOOP)
        if sk == "FOLLOW_PATH":
            rem = r.get("rem_dist")
            if rem is not None and float(rem) < 0.3:
                st["fp_dropped_tail"] += 1
                continue
        st["kept"] += 1
        out.append(r)
    print("[%s] in=%d out=%d  %s" % (tag, len(rows), len(out), dict(st)), flush=True)
    return out, st


def main():
    for src, dst in (("g5_train_v1.jsonl", "g5_train_v1_clean.jsonl"),
                     ("g5_eval_v1.jsonl", "g5_eval_v1_clean.jsonl")):
        rows = rd(OUT / src)
        out, st = clean(rows, src)
        with (OUT / dst).open("w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + chr(10))
        print("[write] %s" % (OUT / dst), flush=True)

    # 复核
    tr = rd(OUT / "g5_train_v1_clean.jsonl")
    sk = Counter(r["skill"] for r in tr)
    bad_stop = sum(1 for r in tr if r["skill"] == "STOP" and r["action"] != NOOP)
    bad_fp = sum(1 for r in tr if r["skill"] == "FOLLOW_PATH"
                 and r.get("rem_dist") is not None and float(r["rem_dist"]) < 0.3)
    print()
    print("[check] skills=%s" % dict(sk))
    print("[check] STOP 非空动作残留 = %d" % bad_stop)
    print("[check] FOLLOW_PATH rem<0.3 残留 = %d" % bad_fp)
    assert bad_stop == 0 and bad_fp == 0, "清洗未生效"
    print("[ok] 清洗断言通过")


if __name__ == "__main__":
    main()
