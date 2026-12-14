# -*- coding: utf-8 -*-
"""batch 扩展性测试（2026-11-22）。

问题：「是算子太小吗」——若 kernel launch 开销主导，增大 batch 后总耗时应几乎不涨。
本脚本测 batch=1/2/4，报 ms/sample 与相对 batch1 的倍率。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import action_text as AT
import train_sft_native as S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--batches", default="1,2,4")
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    import train_policy_lora as T

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    s = samples[0]
    msgs, tgt = S.build_messages(s)
    body = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "")
    p0 = proc.apply_chat_template(
        msgs[:2] + [{"role": "assistant", "content": "<think>"}],
        tokenize=False, continue_final_message=True, add_generation_prompt=False)
    full = p0 + "\n\n</think>\n\n" + AT.ACTION_START + body + "<|im_end|>"
    img = Image.open(s["img"]).convert("RGB")

    m = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation="eager").to(a.device)
    m.eval()

    base = None
    for b in [int(x) for x in a.batches.split(",")]:
        try:
            enc = proc(text=[full] * b, images=[img] * b, return_tensors="pt", padding=True)
            enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
            Lx = enc["input_ids"].shape[1]
            with torch.no_grad():
                for _ in range(2):
                    m(**enc)
            torch.xpu.synchronize()
            reps = 3
            t0 = time.time()
            with torch.no_grad():
                for _ in range(reps):
                    m(**enc)
            torch.xpu.synchronize()
            dt = (time.time() - t0) / reps
            if base is None:
                base = dt
            print("[batch=%d] L=%d  %6.1f ms total  %5.1f ms/sample  相对b1=%.2fx"
                  % (b, Lx, dt * 1000, dt * 1000 / b, dt / base), flush=True)
            del enc
            torch.xpu.empty_cache()
        except Exception as e:
            print("[batch=%d] FAIL %s" % (b, str(e)[:90]), flush=True)
            torch.xpu.empty_cache()


if __name__ == "__main__":
    main()