# -*- coding: utf-8 -*-
"""语言空间理解 v2：**直接比较三个选项的 logprob**，不生成（2026-11-21）。

v1 的 harness 问题（用户指出）：
  * 要求模型输出 "LEFT/CENTER/RIGHT"，但 GameScaling 按选择题格式答 A/B/C/D；
  * 原版 Qwen 生成崩成重复 token（"RIGHTHole</convoy>..."），
    这不是它「不会」，而是无约束生成的退化 —— 用「可解析率」比不公平。

v2 做法：把答案限定成三个 token（"left"/"center"/"right"），
在**答案位置**取三个候选的 logprob 做 softmax，argmax 就是选择。
完全绕开格式问题。

⚠️ 仍然没有真值。本脚本只报「两模型的选择分布是否一致」；
   要正确率必须人工标（--truth 传入标注文件）。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_lang_space2.py --n 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

QUESTION = ("Look at this image. Where is the most prominent object or region? "
            "Answer with one word:")
OPTIONS = ["left", "center", "right"]


def option_logprobs(model, proc, img, device, suffix_prefix=" "):
    """答案位置取三个候选 token 的 logprob，返回 softmax 后的概率。"""
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": QUESTION},
        {"type": "image"},
    ]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[prompt], images=[img], return_tensors="pt")
    inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    n_in = inputs["input_ids"].shape[1]
    tok = proc.tokenizer

    probs = []
    for opt in OPTIONS:
        # 用「选项的一个前导空格 + 词」的 token id 序列，取第一个 token 的 logprob
        ids = tok.encode(suffix_prefix + opt, add_special_tokens=False)
        if not ids:
            probs.append(None)
            continue
        first = ids[0]
        with torch.no_grad():
            o = model(**inputs)
        logits = o.logits[0, -1, :]
        logp = torch.log_softmax(logits.float(), dim=-1)[first].item()
        probs.append(logp)
    arr = np.array([p for p in probs], dtype=np.float64)
    m = arr.max()
    w = np.exp(arr - m)
    w = w / w.sum()
    return w.tolist()


def run(model_dir, images, device):
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(device)
    model.eval()
    rows = []
    for i, p in enumerate(images):
        img = Image.open(p).convert("RGB")
        w = option_logprobs(model, proc, img, device)
        pick = OPTIONS[int(np.argmax(w))]
        rows.append(dict(i=i, probs=w, pick=pick))
        if (i + 1) % 5 == 0:
            print("    %d/%d" % (i + 1, len(images)), flush=True)
    return rows


def summarize(rows, tag):
    cnt = {k: sum(1 for r in rows if r["pick"] == k) for k in OPTIONS}
    conf = float(np.mean([max(r["probs"]) for r in rows]))
    print("  [%s] left=%d center=%d right=%d  mean_conf=%.3f"
          % (tag, cnt["left"], cnt["center"], cnt["right"], conf))
    return dict(counts=cnt, mean_conf=conf, rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gs", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--qwen", default=r"G:\vrc_recording\vrc_model\weights\Qwen3.5-0.8B")
    ap.add_argument("--imgs", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=r".venv_xpu\runs\lang_space")
    a = ap.parse_args(argv)

    root = Path(a.imgs)
    cand = sorted(root.glob("*/images/*_L.jpg"))
    rng = np.random.default_rng(0)
    sel = rng.choice(len(cand), size=min(a.n, len(cand)), replace=False)
    images = [cand[i] for i in sorted(sel)]
    print("[data] %d images" % len(images), flush=True)

    res = {}
    print("[GameScaling-0.8B-S3]", flush=True)
    res["gamescaling"] = summarize(run(a.gs, images, a.device), "gs")
    print("[Qwen3.5-0.8B]", flush=True)
    res["qwen"] = summarize(run(a.qwen, images, a.device), "qwen")

    # 两模型选择一致率
    agree = sum(1 for x, y in zip(res["gamescaling"]["rows"], res["qwen"]["rows"])
                if x["pick"] == y["pick"])
    print()
    print("  agreement: %d/%d = %.1f%%" % (agree, len(images), 100 * agree / max(len(images), 1)))
    res["agreement"] = agree / max(len(images), 1)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "lang_space2.json").write_text(
        json.dumps(dict(images=[str(p) for p in images], results=res),
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    print("[done]")


if __name__ == "__main__":
    main()