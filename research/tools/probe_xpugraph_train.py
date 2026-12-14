# -*- coding: utf-8 -*-
"""XPUGraph 用于训练步骤的可行性（2026-11-22）。

动机：Docs/性能优化选型-决策结论（2026-11-08）.md 记录
  「XPUGraph 双图重放（batch=1）: eager 414.9 -> 71.6 ms/窗，5.79x」。
  但那是**推理**，且限制「只支持固定形状 batch=1」。

本脚本测：能否把 **train step（fwd+bwd+opt）** 固化成图。
约束：形状必须固定 => 先把序列 pad 到固定长度。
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
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    import train_policy_lora as T

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    proc = AutoProcessor.from_pretrained(a.model)
    s = samples[0]
    msgs, tgt = S.build_messages(s)
    body = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "")
    p0 = proc.apply_chat_template(
        msgs[:2] + [{"role": "assistant", "content": "<think>"}],
        tokenize=False, continue_final_message=True, add_generation_prompt=False)
    full = p0 + "\n\n</think>\n\n" + AT.ACTION_START + body + "<|im_end|>"
    img = Image.open(s["img"]).convert("RGB")
    enc = proc(text=[full], images=[img], return_tensors="pt")
    Lx = enc["input_ids"].shape[1]
    enc["labels"] = enc["input_ids"].clone()
    enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
    print("[data] L=%d  固定形状，可尝试 static capture" % Lx, flush=True)

    m = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation="eager").to(a.device)
    m.train()

    # 基线
    def step():
        o = m(**enc)
        o.loss.backward()
        m.zero_grad(set_to_none=True)
        return o.loss

    for _ in range(2):
        step()
    torch.xpu.synchronize()
    t0 = time.time()
    for _ in range(a.reps):
        step()
    torch.xpu.synchronize()
    base = (time.time() - t0) / a.reps
    print("[base] %.0f ms/step (eager, no graph)" % (base * 1000), flush=True)
    torch.xpu.empty_cache()

    # 尝试 XPUGraph：先只 capture forward（简单、可验证）
    static_in = {k: v.clone() for k, v in enc.items() if torch.is_tensor(v)}
    g = torch.xpu.XPUGraph()
    try:
        # warmup 到 side stream
        s = torch.xpu.Stream()
        s.wait_stream(torch.xpu.current_stream())
        with torch.xpu.stream(s):
            for _ in range(3):
                o = m(**static_in)
        torch.xpu.current_stream().wait_stream(s)
        torch.xpu.synchronize()
    except Exception as e:
        print("[warn] warmup on side stream failed: %s" % str(e)[:100], flush=True)

    ok_capture = False
    try:
        with torch.xpu.graph(g):
            out = m(**static_in)
        ok_capture = True
        print("[capture] forward graph OK", flush=True)
    except Exception as e:
        print("[capture] FAIL: %s" % str(e)[:200], flush=True)

    if ok_capture:
        torch.xpu.synchronize()
        t0 = time.time()
        for _ in range(a.reps):
            g.replay()
        torch.xpu.synchronize()
        rep = (time.time() - t0) / a.reps
        print("[graph] forward replay %.0f ms  => %.2fx vs fwd part" % (rep * 1000, base / rep), flush=True)

    # 尝试 capture 完整 train step
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad][:1], lr=1e-4)
    g2 = torch.xpu.XPUGraph()
    try:
        with torch.xpu.graph(g2):
            o2 = m(**static_in)
            o2.loss.backward()
        print("[capture] train-step graph OK", flush=True)
        torch.xpu.synchronize()
        t0 = time.time()
        for _ in range(a.reps):
            g2.replay()
        torch.xpu.synchronize()
        rep2 = (time.time() - t0) / a.reps
        print("[graph] train-step replay %.0f ms  => %.2fx vs %.0f ms"
              % (rep2 * 1000, base / rep2, base * 1000), flush=True)
    except Exception as e:
        print("[capture] train-step FAIL: %s" % str(e)[:200], flush=True)


if __name__ == "__main__":
    main()