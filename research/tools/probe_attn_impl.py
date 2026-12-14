# -*- coding: utf-8 -*-
"""eager vs sdpa 复现（2026-11-21）。

已知结论（用户排查）：
  torch 2.14.1+xpu 的 **SDPA bf16 decode kernel 算错**，偏差从第 4 层
  （第一个 full_attention 层）开始放大 60 倍；线性注意力层 1-3 两种实现完全相同。
  修复：attn_implementation="eager"（只慢 17%）。

本脚本验证：同一 prompt、同一图，eager 能否产出合法动作。
"""
from __future__ import annotations

import argparse
import re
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

    base = [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": "current game screen"},
                                          {"type": "image"}]},
            {"role": "assistant", "content": "<think>"}]
    p0 = proc.apply_chat_template(base, tokenize=False, continue_final_message=True,
                                  add_generation_prompt=False)
    tail = "</think>\n\n" + AS_

    for attn in ("sdpa", "eager"):
        try:
            m = AutoModelForImageTextToText.from_pretrained(
                a.model, dtype=torch.bfloat16, attn_implementation=attn)
            m.to(a.device)
            m.eval()
        except Exception as e:
            print("[%s] LOAD FAIL: %s" % (attn, e), flush=True)
            continue
        enc = proc(text=[p0 + tail], images=[img], return_tensors="pt")
        enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]
        torch.manual_seed(0)
        with torch.no_grad():
            o = m.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                          pad_token_id=tok.pad_token_id,
                          stopping_criteria=StoppingCriteriaList([StopEnd()]))
        gen = tok.decode(o[0][n_in:], skip_special_tokens=False)
        ns = 0
        mm = re.search(re.escape(AS_) + r"(.*?)" + re.escape(AE_), AS_ + gen, re.S)
        if mm:
            ns = len(mm.group(1).split(";"))
        print("[%-5s] segs=%d  %r" % (attn, ns, gen[:150]), flush=True)
        del m
        torch.xpu.empty_cache()


if __name__ == "__main__":
    main()