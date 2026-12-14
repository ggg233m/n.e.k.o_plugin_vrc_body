# -*- coding: utf-8 -*-
"""SFT 单步耗时拆解（2026-11-22）。

现象：Compute 40%、Copy 2-4%、3D 11%、温度 51C —— GPU 在等 CPU。
本脚本把一步拆成：
  A. proc(text=..., images=...)   <- 图像 resize/normalize + 分词 + image_pad 展开
  B. forward
  C. backward
  D. optimizer.step
"""
from __future__ import annotations

import argparse
import sys
import time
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
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--batch", type=int, default=2)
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

    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(a.device)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.train()

    # 预先构造 8 个样本的 (full_text, PIL image)
    THINK_CLOSE = "\n\n</think>\n\n"
    preps = []
    for i in range(a.batch * a.steps):
        s = samples[i]
        msgs, tgt = S.build_messages(s)
        body = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "")
        p0 = proc.apply_chat_template(
            msgs[:2] + [{"role": "assistant", "content": "<think>"}],
            tokenize=False, continue_final_message=True, add_generation_prompt=False)
        pre = p0 + THINK_CLOSE + AT.ACTION_START
        preps.append((pre + body + "<|im_end|>", Image.open(s["img"]).convert("RGB"),
                      body + "<|im_end|>"))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    acc = dict(A=0.0, B=0.0, C=0.0, D=0.0)
    for st in range(a.steps):
        batch = preps[st * a.batch:(st + 1) * a.batch]

        t0 = time.time()
        texts = [b[0] for b in batch]
        imgs = [b[1] for b in batch]
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        t1 = time.time()

        lab = torch.full_like(enc["input_ids"], -100)
        for bi, b in enumerate(batch):
            L = int(enc["attention_mask"][bi].sum())
            bid = tok.encode(b[2], add_special_tokens=False)
            ans = list(bid)
            while ans and ans[-1] in (198, 201, IM_END[0]):
                ans.pop()
            n_tail = len(bid) - len(ans)
            start = L - n_tail - len(ans)
            if start >= 0:
                lab[bi, start:start + len(ans)] = torch.tensor(ans, dtype=lab.dtype)
        enc["labels"] = lab

        t2 = time.time()
        out = model(**enc)
        loss = out.loss
        torch.xpu.synchronize()
        t3 = time.time()
        loss.backward();
        torch.xpu.synchronize()
        t4 = time.time()
        opt.step(); opt.zero_grad(set_to_none=True)
        torch.xpu.synchronize()
        t5 = time.time()

        acc["A"] += t1 - t0; acc["B"] += t3 - t2; acc["C"] += t4 - t3; acc["D"] += t5 - t4

    n = a.steps
    tot = sum(acc.values())
    print("RESULT batch=%d  steps=%d  total=%.2fs  per_step=%.3fs" % (a.batch, n, tot, tot / n))
    for k, name in (("A", "proc (image+tokenize)"), ("B", "forward"),
                    ("C", "backward"), ("D", "optimizer")):
        print("RESULT %s %-24s %.3f s/step  %5.1f%%" % (k, name, acc[k] / n, 100 * acc[k] / tot))


if __name__ == "__main__":
    main()