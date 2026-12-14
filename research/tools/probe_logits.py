# -*- coding: utf-8 -*-
"""logits probe: does the model WANT to enter action mode (2026-11-21)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def topk(tok, logits, k=10):
    v, i = torch.topk(logits.float(), k)
    return [(round(float(vv), 2), tok.decode([int(ii)])) for vv, ii in zip(v.tolist(), i.tolist())]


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

    p1 = proc.apply_chat_template(base, tokenize=False, add_generation_prompt=True)
    p2 = proc.apply_chat_template(
        base + [{"role": "assistant", "content": "<think>\n\n</think>\n\n"}],
        tokenize=False, continue_final_message=True, add_generation_prompt=False)
    p3 = proc.apply_chat_template(
        base + [{"role": "assistant", "content": "<think>\n\n</think>\n\n<|action_start|>"}],
        tokenize=False, continue_final_message=True, add_generation_prompt=False)

    stages = [("1_after_user", p1), ("2_after_think", p2), ("3_after_action_start", p3)]
    for tag, prompt in stages:
        enc = proc(text=[prompt], images=[img], return_tensors="pt")
        enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        with torch.no_grad():
            o = m(**enc)
        lg = o.logits[0, -1, :]
        pr = torch.softmax(lg.float(), dim=-1)
        print("=== %s ===" % tag, flush=True)
        print("   tail=%r" % prompt[-60:], flush=True)
        for vv, ss in topk(tok, lg, 8):
            print("     top logit=%8.2f  %r" % (vv, ss), flush=True)
        for probe in ("<", "0", "The", "W", "-"):
            ids = tok.encode(probe, add_special_tokens=False)
            if not ids:
                continue
            tid = ids[0]
            rank = int((lg > lg[tid]).sum().item()) + 1
            print("     [rank] %-8r logit=%8.2f p=%.5f rank=%d/%d"
                  % (probe, float(lg[tid]), float(pr[tid]), rank, int(lg.shape[0])), flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()