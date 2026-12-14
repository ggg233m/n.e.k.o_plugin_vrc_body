# -*- coding: utf-8 -*-
"""fp32 vs bf16 生成对比（2026-11-21）。

新发现：fp32 下 sdpa 与 eager 一致（2.3e-04），
但 bf16 下两者都偏离 fp32 约 0.4 —— 说明 **bf16 本身在 XPU 上精度不足**，
eager 只是恰好让误差累积方式不那么致命。

本脚本验证：fp32 能否产出正确动作（若可以，就是最稳的方案）。
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

AS_ = "<|action_start|>"
AE_ = "<|action_end|>"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r".tmp\gs2b\GameScaling-2B-S3")
    ap.add_argument("--ex-dir", default=r".tmp\gamescaling_ex")
    ap.add_argument("--max-new", type=int, default=48)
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

    for tag, dt, attn in (("bf16+eager", torch.bfloat16, "eager"),
                          ("fp32+sdpa", torch.float32, "sdpa"),
                          ("fp32+eager", torch.float32, "eager")):
        try:
            m = AutoModelForImageTextToText.from_pretrained(
                a.model, dtype=dt, attn_implementation=attn)
            m.to(a.device)
            m.eval()
        except Exception as e:
            print("[%-11s] LOAD FAIL %s" % (tag, str(e)[:70]), flush=True)
            continue
        enc = proc(text=[p0 + tail], images=[img], return_tensors="pt")
        enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]
        t0 = time.time()
        torch.manual_seed(0)
        try:
            with torch.no_grad():
                o = m.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                              pad_token_id=tok.pad_token_id,
                              stopping_criteria=StoppingCriteriaList([StopEnd()]))
        except Exception as e:
            print("[%-11s] GEN FAIL %s" % (tag, str(e)[:70]), flush=True)
            del m; torch.xpu.empty_cache(); continue
        gen = tok.decode(o[0][n_in:], skip_special_tokens=False)
        ns = 0
        mm = re.search(re.escape(AS_) + r"(.*?)" + re.escape(AE_), AS_ + gen, re.S)
        if mm:
            ns = len(mm.group(1).split(";"))
        print("[%-11s] %.1fs segs=%d %r" % (tag, time.time() - t0, ns, gen[:110]), flush=True)
        del m; torch.xpu.empty_cache()


if __name__ == "__main__":
    main()