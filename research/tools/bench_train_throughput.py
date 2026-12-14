# -*- coding: utf-8 -*-
"""训练吞吐 micro-benchmark（2026-12-01）。

目的：G3 正在跑（batch=1, eager, 1.5 s/step），不能改配置。
先离线测清楚三个变量的收益，供下一轮用：
  1. batch 1 / 2 / 4（固定 fixed-len=2560，看显存峰值与 s/step）
  2. attn_implementation: eager vs sdpa
  3. UR_L0_USE_IMMEDIATE_COMMANDLISTS 由外部环境变量控制

做法：直接复用 sft_train.py 的模型构建与 batch 构造，只替换配置，
跑固定 20 步（前 5 步 warmup 含 compile），报稳态 s/step 与峰值显存。

⚠️ 与 G3 并行会争显存。所以这个脚本设计成**G3 结束后手动跑**，
现在只写不跑。
"""
import argparse
import gc
import os
import sys
import time

sys.path.insert(0, r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\research\tools")

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--dataset", default=r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    ap.add_argument("--split", default=r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_split_goto_v3.npz")
    ap.add_argument("--goto-pack", default=r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_clause_pack\answer_key_v3.json")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--fixed-len", type=int, default=2560)
    ap.add_argument("--mem-frac", type=float, default=0.90)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--compile-layers", action="store_true")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    a = ap.parse_args()

    dev = "xpu"
    torch.xpu.set_per_process_memory_fraction(a.mem_frac)

    from pathlib import Path
    import train_policy_lora as T
    from sft_corpus import attach_pitch_delta, attach_history, build_messages
    from sft_goto import attach_goto
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from peft import LoraConfig, get_peft_model

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    attach_pitch_delta(samples)
    attach_history(samples, 20)
    attach_goto(samples, a.goto_pack, verbose=False)
    sp = np.load(a.split)
    tr = [int(x) for x in sp["train"]]

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer

    # 只用前 N 条，固定长度 pad
    N = a.steps + a.warmup
    tr = tr[:N]

    texts, imgss, tails = [], [], []
    for i in tr:
        s = samples[i]
        msgs, tgt = build_messages(s, n_history=20, hist_img=3, numeric_dropout=0.5)
        th = (s.get("think") or "").strip()
        full = ("<think>%s</think>\n\n%s" % (th, tgt)) if th else tgt
        fm = msgs[:-1] + [{"role": "assistant", "content": full}]
        txt = proc.apply_chat_template(fm, tokenize=False, add_generation_prompt=False)
        imgs = []
        from PIL import Image
        for m in msgs:
            if m["role"] != "user":
                continue
            c = m["content"]
            if isinstance(c, str):
                continue
            for p in c:
                if p.get("type") == "image":
                    imgs.append(Image.open(p["image"]).convert("RGB"))
        texts.append(txt)
        imgss.append(imgs)
        tails.append(tgt)

    print("[bench] batch=%d attn=%s fixed_len=%d compile=%s ckpt=%s"
          % (a.batch, a.attn, a.fixed_len, a.compile_layers, not a.no_grad_ckpt), flush=True)

    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation=a.attn)
    model.to(dev)
    if not a.no_grad_ckpt:
        model.gradient_checkpointing_enable()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})         if not a.no_grad_ckpt else None

    # 与 sft_train.py L527-529 完全一致（去掉 in_proj_a/b：输出仅 16 维，rank 退化）
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                      target_modules=["in_proj_qkv", "in_proj_z", "out_proj",
                                      "q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)

    if a.compile_layers:
        lm = model.base_model.model.model.language_model
        for i in range(len(lm.layers)):
            lm.layers[i] = torch.compile(lm.layers[i], dynamic=False)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0, foreach=True)
    model.train()

    # 预先把所有 batch 编好（避免把 processor 时间算进 step 时间）
    batches = []
    n = len(tr)
    for s0 in range(0, n - a.batch + 1, a.batch):
        sl = slice(s0, s0 + a.batch)
        enc = proc(text=texts[sl], images=imgss[sl], return_tensors="pt", padding=True)
        # 固定长度 pad
        ids = enc["input_ids"]
        L = ids.shape[1]
        if a.fixed_len > L:
            pad_id = tok.pad_token_id or 0
            nn = a.fixed_len - L
            ids = torch.cat([ids, torch.full((ids.shape[0], nn), pad_id, dtype=ids.dtype)], 1)
            am = enc["attention_mask"]
            am = torch.cat([am, torch.zeros((am.shape[0], nn), dtype=am.dtype)], 1)
            enc["input_ids"] = ids
            enc["attention_mask"] = am
        batches.append(enc)

    torch.xpu.synchronize()
    torch.xpu.reset_peak_memory_stats()

    times = []
    for k, enc in enumerate(batches):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        out = model(**{kk: (v.to(dev) if torch.is_tensor(v) else v) for kk, v in enc.items()
                       if kk in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")},
                    labels=enc["input_ids"].to(dev))
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.xpu.synchronize()
        dt = time.time() - t0
        if k >= a.warmup:
            times.append(dt)
        print("[bench] step %d  %.3fs  loss=%.4f" % (k, dt, float(loss)), flush=True)

    peak = torch.xpu.max_memory_allocated() / 1e9
    res = torch.xpu.memory_reserved() / 1e9
    med = float(np.median(times)) if times else 0.0
    print()
    print("RESULT batch=%d attn=%s compile=%d ckpt=%d  median=%.3fs/step  peak_alloc=%.2fGB reserved=%.2fGB"
          % (a.batch, a.attn, int(a.compile_layers), int(not a.no_grad_ckpt), med, peak, res), flush=True)


if __name__ == "__main__":
    main()
