# -*- coding: utf-8 -*-
"""记忆检查：在**训练样本**上看能否复现（2026-11-21）。

分别报三件事，避免"能解析"掩盖"内容错"：
  1. 格式合法率（能解出 7 段）
  2. **逐字完全匹配率**（生成 == target）；
  3. 按「target 是否空动作」拆开看（训练集 26% 是空动作）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import action_text as AT
import train_sft_native as S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--lora", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import PeftModel
    import train_policy_lora as T

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    # 与训练一致：fp32 + eager
    base = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.float32, attn_implementation="eager")
    model = PeftModel.from_pretrained(base, a.lora).to(a.device)
    model.eval()

    # 从训练集前 N 个样本里，取一半空动作、一半非空，各占一半，
    # 这样"全是 0"的退化解不会因为样本大多是空动作而虚高。
    pool = samples[:4000]
    empt, nonempt = [], []
    for i, s in enumerate(pool):
        aa = np.asarray(s["act"], np.float64)[:2]
        (empt if np.all(np.abs(aa) < 0.1) else nonempt).append(i)
    rng = np.random.default_rng(0)
    half = a.n // 2
    sel = list(rng.choice(empt, min(half, len(empt)), replace=False)) + \
          list(rng.choice(nonempt, min(half, len(nonempt)), replace=False))
    print("[data] train-sample eval: empty=%d nonempty=%d" % (half, half), flush=True)

    n_parse = n_exact = 0
    by_kind = {"empty": [0, 0], "nonempty": [0, 0]}   # [parse_ok, exact_ok]
    for i in sel:
        s = samples[int(i)]
        msgs, tgt = S.build_messages(s)
        is_empty = bool(np.all(np.abs(np.asarray(s["act"], np.float64)[:2]) < 0.1))
        kind = "empty" if is_empty else "nonempty"
        p0 = proc.apply_chat_template(
            msgs[:2] + [{"role": "assistant", "content": "<think>"}],
            tokenize=False, continue_final_message=True, add_generation_prompt=False)
        pre = p0 + "\n\n</think>\n\n" + AT.ACTION_START
        img = Image.open(s["img"]).convert("RGB")
        enc = proc(text=[pre], images=[img], return_tensors="pt")
        enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                              pad_token_id=tok.pad_token_id)
        gen = tok.decode(o[0][n_in:], skip_special_tokens=False)
        gen_full = AT.ACTION_START + gen
        dec = AT.decode_action_text(gen_full, require_end=False)
        ok = dec is not None
        n_parse += int(ok)
        by_kind[kind][0] += int(ok)
        # 逐字匹配：只比「X Y Z ; 6 组」这段，忽略 action_end
        exp_body = tgt.replace(AT.ACTION_END, "").strip()
        got_body = ("<|action_start|>" + gen).replace(AT.ACTION_START, "").split("<|action_end|>")[0]
        exact = (got_body.strip() == exp_body)
        n_exact += int(exact)
        by_kind[kind][1] += int(exact)
        if len(sel) <= 12 or not exact:
            print("  i=%-6d kind=%-8s parse=%s exact=%s" % (i, kind, ok, exact))
            print("      gen=%r" % got_body[:80])
            print("      exp=%r" % exp_body[:80])

    total = len(sel)
    print()
    print("=== 训练样本复现 ===")
    print("  格式合法: %d/%d = %.1f%%" % (n_parse, total, 100 * n_parse / max(total, 1)))
    print("  逐字匹配: %d/%d = %.1f%%" % (n_exact, total, 100 * n_exact / max(total, 1)))
    for k, v in by_kind.items():
        n = max(v[0], 1)
        print("    %-9s parse=%d/%d  exact=%d/%d" % (k, v[0], half, v[1], half))


if __name__ == "__main__":
    main()