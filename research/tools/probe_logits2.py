# -*- coding: utf-8 -*-
"""logits probe v2: 精确探测 </think>\n\n 之后的位置（2026-11-21）。

v1 的错：探测点在 `</think>` 之后，但模型会先自己生成 `\n\n`，
真正该看的是 `</think>\n\n` 之后 —— 那里才是「该不该写 <|action_start|>」的决策点。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def show(tok, lg, pr, label):
    v, i = torch.topk(lg.float(), 10)
    print("  %s" % label, flush=True)
    for vv, ii in zip(v.tolist(), i.tolist()):
        print("     %8.2f  p=%.5f  %r" % (vv, float(pr[int(ii)]), tok.decode([int(ii)])), flush=True)


def rank_of(tok, lg, s):
    ids = tok.encode(s, add_special_tokens=False)
    if not ids:
        return None
    t = ids[0]
    return dict(probe=s, logit=float(lg[t]), rank=int((lg > lg[t]).sum().item()) + 1,
                p=float(torch.softmax(lg.float(), -1)[t]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--ex-dir", default=r".tmp\gamescaling_ex")
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    ex = Path(a.ex_dir)
    system = (ex / "example_doom_battle1.txt").read_text(encoding="utf-8").rstrip("\n")
    img = Image.open(ex / "doom_battle1.jpg").convert("RGB")
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    m.to(a.device)
    m.eval()

    base = [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": "current game screen"},
                                          {"type": "image"}]}]

    tails = [
        ("A_after_think", "<think>\n\n</think>"),
        ("B_after_think_nl", "<think>\n\n</think>\n\n"),
        ("C_after_action_start", "<think>\n\n</think>\n\n<|action_start|>"),
    ]
    for tag, assist in tails:
        p = proc.apply_chat_template(
            base + [{"role": "assistant", "content": assist}],
            tokenize=False, continue_final_message=True, add_generation_prompt=False)
        enc = proc(text=[p], images=[img], return_tensors="pt")
        enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        with torch.no_grad():
            o = m(**enc)
        lg = o.logits[0, -1, :]
        pr = torch.softmax(lg.float(), -1)
        print("=== %s ===" % tag, flush=True)
        print("   tail=%r" % assist[-30:], flush=True)
        show(tok, lg, pr, "top10:")
        for probe in ("<", "<|", " 0", "0", "-", "Correct", " correct"):
            d = rank_of(tok, lg, probe)
            if d:
                print("   [rank] %-10r logit=%8.2f p=%.5f rank=%d/%d"
                      % (d["probe"], d["logit"], d["p"], d["rank"], int(lg.shape[0])), flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()