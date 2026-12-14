# -*- coding: utf-8 -*-
"""训练单步的逐层归因（2026-11-22）。

目的：回答「1986 ms/step 到底花在哪」。
按 FLOPs 估算：853M 参数 * L335 * (2 fwd + 4 bwd) ≈ 0.7 TFLOPs，
A770 bf16 峰值 ~39 TFLOPS，理论应 <0.1 s。实测 2 s => 差 20x+。

做法：给 vision tower / embedding / 每个 decoder layer 挂 hook，
hook 内 synchronize 以保证归因准确（绝对值会略偏高，但归因可用）。
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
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
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model
    import train_policy_lora as T

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    IM_END = tok.encode("<|im_end|>", add_special_tokens=False)

    # 用**真实训练样本**（VRChat 448x256），不用 Doom
    s = samples[0]
    msgs, tgt = S.build_messages(s)
    body = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "")
    p0 = proc.apply_chat_template(
        msgs[:2] + [{"role": "assistant", "content": "<think>"}],
        tokenize=False, continue_final_message=True, add_generation_prompt=False)
    pre = p0 + "\n\n</think>\n\n" + AT.ACTION_START
    full = pre + body + "<|im_end|>"
    img = Image.open(s["img"]).convert("RGB")
    enc = proc(text=[full], images=[img], return_tensors="pt")
    Ltot = int(enc["attention_mask"][0].sum())
    n_img = int((enc["input_ids"][0] == tok.convert_tokens_to_ids("<|image_pad|>")).sum())
    enc["labels"] = enc["input_ids"].clone()
    enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
    print("[data] L=%d  image_tokens=%d  text_tokens=%d" % (Ltot, n_img, Ltot - n_img), flush=True)

    m = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation="eager").to(a.device)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    m = get_peft_model(m, cfg)
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)

    # ---- 挂 hook 做逐段归因 ----
    buckets = defaultdict(float)
    hooks = []

    def wrap(name):
        st = {}
        def pre(mod, inp):
            torch.xpu.synchronize(); st["t"] = time.time()
        def post(mod, inp, out):
            torch.xpu.synchronize(); buckets[name] += time.time() - st.get("t", time.time())
        return pre, post

    lm = m.base_model.model.model.language_model
    for i, blk in enumerate(lm.layers):
        attn = getattr(blk, "self_attn", None) or getattr(blk, "attn", None)
        kind = "full" if (attn is not None and hasattr(attn, "q_proj")) else "linear"
        p_, q_ = wrap("layer%d.%s" % (i, kind))
        hooks.append(blk.register_forward_pre_hook(p_))
        hooks.append(blk.register_forward_hook(q_))
    if hasattr(m.base_model.model.model, "visual"):
        p_, q_ = wrap("vision")
        hooks.append(m.base_model.model.model.visual.register_forward_pre_hook(p_))
        hooks.append(m.base_model.model.model.visual.register_forward_hook(q_))

    def one_step():
        o = m(**enc)
        o.loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)

    one_step(); torch.xpu.synchronize()      # warmup
    buckets.clear()
    t0 = time.time()
    for _ in range(a.reps):
        one_step()
    torch.xpu.synchronize()
    wall = (time.time() - t0) / a.reps

    for h in hooks:
        h.remove()

    tot = sum(buckets.values()) / a.reps
    print()
    print("[wall] %.0f ms/step   hook 归因合计 %.0f ms (%.0f%%)"
          % (wall * 1000, tot * 1000, 100 * tot / wall), flush=True)
    print()
    agg = defaultdict(float)
    for k, v in buckets.items():
        agg[k.split(".")[-1]] += v / a.reps
    for kind in ("vision", "full", "linear"):
        if kind in agg:
            print("  %-8s %7.0f ms  %5.1f%%" % (kind, agg[kind] * 1000,
                                                  100 * agg[kind] / wall), flush=True)

    # ---- 算 achieved TFLOPs ----
    n_par = sum(p.numel() for p in m.parameters())
    flops = 3 * 2 * n_par * Ltot          # fwd 2NL + bwd 4NL ≈ 3x fwd
    print()
    print("[flops] params=%.1fM  L=%d  est=%.2f TFLOPs  achieved=%.2f TFLOPS"
          % (n_par / 1e6, Ltot, flops / 1e12, flops / 1e12 / wall), flush=True)
    print("[flops] A770 bf16 峰值约 39 TFLOPS => 利用率 %.1f%%"
          % (100 * (flops / 1e12 / wall) / 39), flush=True)


if __name__ == "__main__":
    main()