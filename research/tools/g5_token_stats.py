# -*- coding: utf-8 -*-
r"""统计 g5_dataset_v1 的 token 长度分布，给出推荐 --fixed-len（阶段 2A）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import g5_protocol as G5

OUT = ROOT / ".tmp" / "g5_dataset_v1"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default=str(OUT / "g5_train.jsonl"))
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--n", type=int, default=300, help="抽样条数（0=全量）")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from transformers import AutoProcessor
    from PIL import Image
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer

    rows = []
    for line in Path(a.jsonl).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    if a.n and len(rows) > a.n:
        rng = np.random.default_rng(a.seed)
        sel = sorted(rng.choice(len(rows), a.n, replace=False).tolist())
        rows = [rows[i] for i in sel]
    print("[len] %d samples" % len(rows), flush=True)

    lens = []
    for k, r in enumerate(rows):
        hist_imgs = list(r.get("hist_imgs") or [])[-5:]
        hist_acts = list(r.get("hist_acts") or [])[-5:]
        task = G5.Task(skill=r["skill"], landmark=r.get("landmark") or "landmark",
                       rem_dist=r.get("rem_dist"), side=r.get("side") or "")
        msgs = [{"role": "system", "content": G5.build_system_prompt(task)}]
        for p, act in zip(hist_imgs, hist_acts):
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": G5.USER_TURN_TEXT},
                {"type": "image", "image": Image.open(p).convert("RGB")}]})
            msgs.append({"role": "assistant",
                         "content": G5.THINK_OPEN + "\n\n" + G5.THINK_CLOSE + "\n\n" + act})
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": G5.user_text_for(task)},
            {"type": "image", "image": Image.open(r["img"]).convert("RGB")}]})
        msgs.append({"role": "assistant", "content": r["action"]})
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        n = len(tok(txt, add_special_tokens=False)["input_ids"])
        # 图片 token 数：448x256 -> grid 28x16 -> patches 112 / merge 4 = 28? 用 processor 实测
        lens.append(n)
        if (k + 1) % 50 == 0:
            print("  %d/%d" % (k + 1, len(rows)), flush=True)

    a_ = np.asarray(lens)
    # 单张图的视觉 token 数（Qwen3-VL: grid 28x16, merge 2x2 -> 28*16/4 = 112）
    IMG_TOKENS = 112
    total = a_ + (a.n and 0 or 0)
    print()
    print("[len] 文本 token 分布（不含图片展开）:")
    for q in (50, 95, 99):
        print("   p%-2d  %d" % (q, int(np.percentile(a_, q))))
    print("   max   %d" % int(a_.max()))
    print()
    print("[len] 历史图数分布: %s" % dict(__import__("collections").Counter(
        len(r.get("hist_imgs") or []) for r in rows)), flush=True)
    # 每条样本的图片张数 = 历史图(<=5) + 当前图(1)
    nimg = np.asarray([min(5, len(r.get("hist_imgs") or [])) + 1 for r in rows])
    full = a_ + nimg * IMG_TOKENS
    print()
    print("[len] 含图片 token（每张 %d）后的真实序列长度:" % IMG_TOKENS)
    for q in (50, 95, 99):
        print("   p%-2d  %d" % (q, int(np.percentile(full, q))))
    print("   max   %d" % int(full.max()))
    rec = int(np.percentile(full, 99)) + 32
    rec = int(np.ceil(rec / 64.0) * 64)
    print()
    print("[len] 推荐 --fixed-len = %d  (p99+32 向上对齐到 64)" % rec)
    print("[len] 若用 p95 单桶 = %d（省显存但 5%% 样本会退化到第二桶）"
          % (int(np.ceil((np.percentile(full, 95) + 32) / 64.0) * 64)))
    (OUT / "token_len_stats.json").write_text(json.dumps(dict(
        n=len(lens), text_p50=int(np.percentile(a_, 50)),
        text_p95=int(np.percentile(a_, 95)), text_p99=int(np.percentile(a_, 99)),
        text_max=int(a_.max()), img_tokens=IMG_TOKENS,
        full_p50=int(np.percentile(full, 50)), full_p95=int(np.percentile(full, 95)),
        full_p99=int(np.percentile(full, 99)), full_max=int(full.max()),
        recommended_fixed_len=rec), ensure_ascii=False, indent=1), encoding="utf-8")
    print("[out] -> %s" % (OUT / "token_len_stats.json"))


if __name__ == "__main__":
    main()
