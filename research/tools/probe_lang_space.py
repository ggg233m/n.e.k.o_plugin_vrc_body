# -*- coding: utf-8 -*-
"""语言空间理解测试：GameScaling-0.8B vs 原版 Qwen3.5-0.8B（2026-11-21）。

背景：部署时没有人给路点，VLA 得自己把「去红门那」这类意图对应到画面位置。
      这一段需要「文本 <-> 目标」的能力，属于语言+空间理解。
      但 GameScaling 是**游戏动作数据**微调的，语言理解可能退化。

做法（便宜、无需训练）：
  抽 N 帧 VRChat 画面，问「画面里最主要的物体/区域 在左边、中间还是右边」。
  模型三选一作答。

⚠️ 关键限制（必须先说清）：
  * **没有人工标注的真值**。本脚本只能测「回答是否稳定/可解析」，
    不能测「答得对不对」。要测正确率必须人工标几十帧。
  * 因此本脚本只做**两模型对比**：同一批帧、同一问题，看两者的答案分布
    与可解析率。若 GameScaling 的答案显著更乱或更单一，说明语言/空间理解退化。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_lang_space.py --n 20
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

QUESTION = ("Look at this image. Report the single most prominent object or region. "
            "Then answer with exactly one word for where it is: LEFT, CENTER, or RIGHT.")


def parse_side(text: str):
    t = text.upper()
    for w in ("LEFT", "CENTER", "RIGHT"):
        if w in t:
            return w.lower()
    return None


def run_model(model_dir: str, images, device: str, max_new: int = 48):
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    proc = AutoProcessor.from_pretrained(model_dir)
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(device)
    model.eval()

    out = []
    for i, img_path in enumerate(images):
        img = Image.open(img_path).convert("RGB")
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": QUESTION},
            {"type": "image"},
        ]}]
        try:
            prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            prompt = proc.apply_chat_template(msgs, tokenize=False)
        inputs = proc(text=[prompt], images=[img], return_tensors="pt")
        inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        n_in = inputs["input_ids"].shape[1]
        torch.manual_seed(0)
        with torch.no_grad():
            o = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        txt = proc.tokenizer.decode(o[0][n_in:], skip_special_tokens=True)
        out.append(dict(i=i, raw=txt[:200].strip(), side=parse_side(txt)))
        if (i + 1) % 5 == 0:
            print("    %d/%d" % (i + 1, len(images)), flush=True)
    return out


def summarize(rows, tag):
    sides = [r["side"] for r in rows]
    ok = sum(1 for s in sides if s is not None)
    cnt = {k: sum(1 for s in sides if s == k) for k in ("left", "center", "right")}
    print("  [%s] parseable=%d/%d  left=%d center=%d right=%d"
          % (tag, ok, len(rows), cnt["left"], cnt["center"], cnt["right"]))
    return dict(n=len(rows), parseable=ok, counts=cnt)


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
    if not cand:
        print("no images under %s" % root)
        return
    rng = np.random.default_rng(0)
    sel = rng.choice(len(cand), size=min(a.n, len(cand)), replace=False)
    images = [cand[i] for i in sorted(sel)]
    print("[data] %d images" % len(images), flush=True)

    res = {}
    print("[GameScaling-0.8B-S3]", flush=True)
    rows_gs = run_model(a.gs, images, a.device)
    res["gamescaling"] = summarize(rows_gs, "gs")
    res["gamescaling"]["rows"] = rows_gs

    if Path(a.qwen).exists():
        print("[Qwen3.5-0.8B]", flush=True)
        rows_q = run_model(a.qwen, images, a.device)
        res["qwen"] = summarize(rows_q, "qwen")
        res["qwen"]["rows"] = rows_q
    else:
        print("[skip] Qwen backbone not found: %s" % a.qwen)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "lang_space.json").write_text(
        json.dumps(dict(images=[str(p) for p in images], results=res),
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    print("[done] %s" % (Path(a.out) / "lang_space.json"))


if __name__ == "__main__":
    main()