# -*- coding: utf-8 -*-
r"""VQA 左右镜像平衡（阶段 2A 收尾）。"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import g5_protocol as G5

OUT = ROOT / ".tmp" / "g5_dataset_v1"
MIRROR_DIR = OUT / "img_mirror"


def rd(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def mirror_record(r, out_dir):
    src = Path(r["img"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / ("m_" + src.name)
    if not dst.exists():
        im = Image.open(src).convert("RGB").transpose(Image.FLIP_LEFT_RIGHT)
        im.save(dst, quality=92)
    side = {"left": "right", "right": "left"}.get(r["open_side"], r["open_side"])
    return dict(r, img=str(dst),
                q=G5.swap_left_right(r["q"]),
                a=G5.swap_left_right(r["a"]),
                open_side=side, mirrored=True)


def main():
    for split in ("train", "eval"):
        p = OUT / ("vqa_%s.jsonl" % split)
        rows = rd(p)
        before = Counter(x["open_side"] for x in rows)
        nl, nr = before.get("left", 0), before.get("right", 0)
        print("[%s] before: %s" % (split, dict(before)), flush=True)
        if nl == nr:
            print("[%s] already balanced, skip" % split, flush=True)
            continue
        # 就地替换：把多的一侧里的 n_mirror 条**换成镜像版**（open_side 会翻到另一侧）
        # ⚠️ 不能"追加"——追加只是让两侧都变多，差额不变（2026-12-11 实测踩到）
        big = "left" if nl > nr else "right"
        n_mirror = abs(nl - nr) // 2
        picked_idx = []
        for i, x in enumerate(rows):
            if x["open_side"] == big and len(picked_idx) < n_mirror:
                picked_idx.append(i)
        rows2 = list(rows)
        for i in picked_idx:
            rows2[i] = mirror_record(rows[i], MIRROR_DIR / split)
        extra = [rows2[i] for i in picked_idx]
        after = Counter(x["open_side"] for x in rows2)
        with p.open("w", encoding="utf-8") as f:
            for x in rows2:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print("[%s] mirrored %d (%s->other); after: %s total=%d"
              % (split, len(extra), big, dict(after), len(rows2)), flush=True)
        assert after.get("left", 0) == after.get("right", 0), dict(after)
    print("[done]")


if __name__ == "__main__":
    main()
