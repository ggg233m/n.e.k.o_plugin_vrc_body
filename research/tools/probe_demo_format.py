# -*- coding: utf-8 -*-
"""按官方演示截图的确切格式测（2026-11-21）。

演示截图里 0.8B-S3 的输出是：
    <think></think><|action_start|>-16 -14 0 ; S ; S ; S ; S ; S ; S<|action_end|>

⚠️ 注意 `<think></think>` **紧贴无换行**，而官方 PolicyConfig 的
   NO_THINK_PREFILL 是 "<think>\n\n</think>"（带两个换行）。
   两者都试，看哪个能让模型进入动作模式。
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


def nseg(text):
    m = re.search(re.escape(AS_) + r"(.*?)" + re.escape(AE_), text, re.S)
    if not m:
        return 0
    return len([x for x in m.group(1).split(";")])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r".tmp\gs2b\GameScaling-2B-S3")
    ap.add_argument("--ex-dir", default=r".tmp\gamescaling_ex")
    ap.add_argument("--max-new", type=int, default=120)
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
    print("[model] %s" % a.model, flush=True)

    base = [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": "current game screen"},
                                          {"type": "image"}]},
            {"role": "assistant", "content": "<think>"}]
    p0 = proc.apply_chat_template(base, tokenize=False, continue_final_message=True,
                                  add_generation_prompt=False)

    VARIANTS = {
        "tight": "</think>" + AS_,                 # 截图样式：紧贴
        "nl2": "</think>\n\n" + AS_,              # 官方 prefill 风格
        "tight_no_as": "</think>",                  # 只到 think 闭合，让模型自己写 action_start
        "nl2_no_as": "</think>\n\n",
    }

    for tag, tail in VARIANTS.items():
        for temp in (0.0, 1.0):
            ok = 0
            best = ""
            for t in range(2):
                full = p0 + tail
                enc = proc(text=[full], images=[img], return_tensors="pt")
                enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
                n_in = enc["input_ids"].shape[1]
                torch.manual_seed(t)
                with torch.no_grad():
                    o = m.generate(**enc, max_new_tokens=a.max_new,
                                  do_sample=(temp > 0.01),
                                  temperature=max(temp, 0.01), top_p=1.0, top_k=0,
                                  pad_token_id=tok.pad_token_id,
                                  stopping_criteria=StoppingCriteriaList([StopEnd()]))
                gen = tok.decode(o[0][n_in:], skip_special_tokens=False)
                whole = "<think>" + tail + gen
                ns = nseg(whole)
                if ns == 7:
                    ok += 1
                if len(gen) > len(best):
                    best = gen
            print("[%-12s T%.1f] 合法 %d/2" % (tag, temp, ok), flush=True)
            print("    gen=%r" % best[:170], flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()