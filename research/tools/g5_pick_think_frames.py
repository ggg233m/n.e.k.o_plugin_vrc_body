# -*- coding: utf-8 -*-
r"""从 g5_dataset_v1 抽关键决策帧做 <think> 蒸馏（阶段 2A 步骤 3.2）。

选帧规则（每段 2~3 帧，覆盖 20% 左右）：
  * GOTO：段内首帧（起步决策）、几何 |az| 最大帧（起转/转向）、末帧（接近到达）
  * FOLLOW_PATH：段内首帧、中点、末帧
  * PASS_BY：段内首帧、绕行切入帧（几何侧别确定处）、末帧
  * STOP：段内第一帧
其余平稳帧 think=""，保持原生稀疏思考节奏。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".tmp" / "g5_dataset_v1"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default=str(OUT / "g5_train.jsonl"))
    ap.add_argument("--target", type=int, default=620, help="目标关键帧数")
    ap.add_argument("--out", default=str(OUT / "think_frames.jsonl"))
    a = ap.parse_args(argv)

    rows = []
    for line in Path(a.jsonl).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    print("[in] %d rows" % len(rows), flush=True)

    by_seg = defaultdict(list)
    for r in rows:
        key = (r["skill"], r.get("seg") or "%s_%s" % (r["sid"], r["fi"]))
        by_seg[key].append(r)
    print("[in] %d groups" % len(by_seg), flush=True)

    picked = []
    for (skill, seg), rs in by_seg.items():
        rs.sort(key=lambda x: x["fi"])
        n = len(rs)
        if skill == "GOTO":
            azs = [abs(x.get("geom_az") or 0.0) for x in rs]
            cand = {0, int(np.argmax(azs)), n - 1}
        elif skill == "STOP":
            cand = {0}
        else:
            cand = {0, n // 2, n - 1}
        for k in sorted(cand):
            if 0 <= k < n:
                picked.append(rs[k])

    # 去重 + 若超目标就均匀抽
    seen, uniq = set(), []
    for r in picked:
        k = (r["sid"], r["fi"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    if len(uniq) > a.target:
        idx = np.linspace(0, len(uniq) - 1, a.target).round().astype(int)
        uniq = [uniq[int(i)] for i in idx]

    print("[pick] %d key frames / %d rows = %.1f%%"
          % (len(uniq), len(rows), 100.0 * len(uniq) / len(rows)), flush=True)
    from collections import Counter
    print("[pick] by skill %s" % dict(Counter(r["skill"] for r in uniq)), flush=True)

    with Path(a.out).open("w", encoding="utf-8") as f:
        for r in uniq:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("[out] -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()
