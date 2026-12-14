# -*- coding: utf-8 -*-
"""图像分辨率对生成的影响（2026-11-21）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

AS_ = "<|action_start|>"
AE_ = "<|action_end|>"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r".tmp\gs2b\GameScaling-2B-S3")
    ap.add_argument("--ex-dir", default=r".tmp\gamescaling_ex")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from transformers import StoppingCriteria, StoppingCriteriaList

    ex = Path(a.ex_dir)
    system = (ex / "example_doom_battle1.txt").read_text(encoding="utf-8").rstrip("\n")
    img = Image.open(ex / "doom_battle1.jpg").convert("RGB")
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    END_IDS = tok.encode(AE_, add_special_tokens=False)

    class StopEnd(StoppingCriteria):
        def __call__(self, ids, scores, **kw):
            if not END_IDS:
                return False
            return ids[0][-len(END_IDS):].tolist() == END_IDS

    m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    m.to(a.device)
    m.eval()

    base = [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": "current game screen"},
                                          {"type": "image"}]},
            {"role": "assistant", "content": "<think>"}]
    p0 = proc.apply_chat_template(base, tokenize=False, continue_final_message=True,
                                  add_generation_prompt=False)
    tail = "</think>\n\n" + AS_

    # 官方 vLLM 不限制像素；我们试几个上限，看 token 数与输出是否变化
    cfgs = [
        ("default(880tok)", {}),
        ("max=448*28*28", dict(max_pixels=448 * 28 * 28)),
        ("max=256*28*28", dict(max_pixels=256 * 28 * 28)),
        ("max=1024*28*28", dict(max_pixels=1024 * 28 * 28)),
    ]
    for tag, kw in cfgs:
        enc = proc(text=[p0 + tail], images=[img], return_tensors="pt", **kw)
        n_img = int((enc["input_ids"][0] == tok.convert_tokens_to_ids("<|image_pad|>")).sum())
        enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]
        torch.manual_seed(0)
        with torch.no_grad():
            o = m.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                          pad_token_id=tok.pad_token_id,
                          stopping_criteria=StoppingCriteriaList([StopEnd()]))
        gen = tok.decode(o[0][n_in:], skip_special_tokens=False)
        print("[%-16s] img_tok=%4d  %r" % (tag, n_img, gen[:120]), flush=True)


if __name__ == "__main__":
    main()