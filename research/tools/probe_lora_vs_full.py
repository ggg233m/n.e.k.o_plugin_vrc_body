# -*- coding: utf-8 -*-
"""LoRA 训练 vs 全参训练的单步开销（2026-11-22）。

现象：全参反传时 Copy 91%、Compute 98%、共享显存溢出 9.2 GB。
本脚本对比：
  A. 全参（所有参数 requires_grad=True）
  B. LoRA（r=16，只训 10.8M 参数）
并报显存峰值与共享显存占用。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def mem_gb():
    a = torch.xpu.memory_allocated() / 1e9
    r = torch.xpu.memory_reserved() / 1e9
    return a, r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    MD = a.model
    proc = AutoProcessor.from_pretrained(MD)
    img = Image.open(r".tmp\gamescaling_ex\doom_battle1.jpg").convert("RGB")
    base = [{"role": "system", "content": "You are a gaming expert."},
            {"role": "user", "content": [{"type": "text", "text": "current game screen"},
                                          {"type": "image"}]},
            {"role": "assistant", "content": "<think></think><|action_start|>10 1 0 ; LB ; LB ; LB ; LB ; LB ; LB<|action_end|>"}]
    full = proc.apply_chat_template(base, tokenize=False, add_generation_prompt=False)
    enc = proc(text=[full], images=[img], return_tensors="pt")
    enc["labels"] = enc["input_ids"].clone()
    enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
    print("[data] L=%d" % enc["input_ids"].shape[1], flush=True)

    def bench(tag, make_model):
        torch.xpu.empty_cache()
        torch.xpu.reset_peak_memory_stats()
        m = make_model()
        m.train()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
        n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
        for _ in range(2):
            o = m(**enc)
            o.loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
        torch.xpu.synchronize()
        t0 = time.time()
        for _ in range(a.steps):
            o = m(**enc)
            o.loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
        torch.xpu.synchronize()
        dt = (time.time() - t0) / a.steps
        al, rs = mem_gb()
        pk = torch.xpu.max_memory_allocated() / 1e9
        print("[%-10s] %.0f ms/step  trainable=%.1fM  peak=%.2f GB  reserved=%.2f GB"
              % (tag, dt * 1000, n_tr / 1e6, pk, rs), flush=True)
        del m, opt
        torch.xpu.empty_cache()
        return dt

    def full_model():
        return AutoModelForImageTextToText.from_pretrained(
            MD, dtype=torch.bfloat16, attn_implementation="eager").to(a.device)

    def lora_model():
        from peft import LoraConfig, get_peft_model
        base = AutoModelForImageTextToText.from_pretrained(
            MD, dtype=torch.bfloat16, attn_implementation="eager").to(a.device)
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                         task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"])
        return get_peft_model(base, cfg)

    bench("full", full_model)
    bench("lora_r16", lora_model)


if __name__ == "__main__":
    main()