# -*- coding: utf-8 -*-
r"""最终数据集装配：think 注入 + 镜像平衡 + 统计（阶段 2A 收尾）。"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / ".tmp" / "g5_dataset_v1"


def rd(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    tr = rd(OUT / "g5_train_think.jsonl")
    ev = rd(OUT / "g5_eval.jsonl")
    vqa_tr = rd(OUT / "vqa_train.jsonl")
    vqa_ev = rd(OUT / "vqa_eval.jsonl")
    print("[in] train=%d eval=%d vqa_train=%d vqa_eval=%d"
          % (len(tr), len(ev), len(vqa_tr), len(vqa_ev)), flush=True)

    # ---- 硬红线：world / session 零泄漏 ----
    train_worlds = {r["world"] for r in tr} | {r["world"] for r in vqa_tr}
    eval_worlds = {r["world"] for r in ev} | {r["world"] for r in vqa_ev}
    inter = train_worlds & eval_worlds
    assert not inter, "零泄漏失败: world 相交 %s" % sorted(inter)
    train_sids = {r["sid"] for r in tr}
    eval_sids = {r["sid"] for r in ev}
    assert not (train_sids & eval_sids), "零泄漏失败: session 相交"
    print("[leak] OK  train_worlds=%d  eval_worlds=%d  不相交"
          % (len(train_worlds), len(eval_worlds)), flush=True)

    def stat(rows, tag):
        sk = Counter(r["skill"] for r in rows)
        side = Counter(r.get("side") or "" for r in rows if r["skill"] == "PASS_BY")
        nth = sum(1 for r in rows if (r.get("think") or "").strip())
        print("[%s] n=%d  skills=%s  PASS_BY side=%s  think=%d (%.1f%%)"
              % (tag, len(rows), dict(sk), dict(side), nth,
                 100.0 * nth / max(1, len(rows))), flush=True)
        return dict(n=len(rows), skills=dict(sk), passby_side=dict(side),
                    n_think=nth, think_ratio=round(100.0 * nth / max(1, len(rows)), 2))

    st_tr = stat(tr, "train")
    st_ev = stat(ev, "eval")

    # PASS_BY 左右平衡检查（几何已锁死 side）
    lb = st_tr["passby_side"].get("left", 0)
    rb = st_tr["passby_side"].get("right", 0)
    print("[balance] train PASS_BY left=%d right=%d  ratio=%.2f"
          % (lb, rb, (lb / rb) if rb else 0), flush=True)

    # 落最终文件（训练侧 = 动作 + 可选镜像副本；VQA 单独文件给 --vqa-jsonl）
    with (OUT / "g5_train_v1.jsonl").open("w", encoding="utf-8") as f:
        for r in tr:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / "g5_eval_v1.jsonl").open("w", encoding="utf-8") as f:
        for r in ev:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    man["final"] = dict(
        g5_train_v1=st_tr, g5_eval_v1=st_ev,
        vqa_train=len(vqa_tr), vqa_eval=len(vqa_ev),
        train_worlds=sorted(train_worlds), eval_worlds=sorted(eval_worlds),
        leak_assert="train ∩ eval worlds == ∅ (passed)",
        passby_balanced=(abs(lb - rb) <= max(3, 0.1 * max(lb, rb))))
    (OUT / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    print("[out] g5_train_v1.jsonl / g5_eval_v1.jsonl / vqa_train.jsonl / vqa_eval.jsonl")


if __name__ == "__main__":
    main()
