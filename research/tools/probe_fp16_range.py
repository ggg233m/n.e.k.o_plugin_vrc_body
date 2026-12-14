# -*- coding: utf-8 -*-
"""fp16 动态范围检查（2026-11-22）。

问题：fp16 最大 65504，而 bf16 与 fp32 同范围（3.4e38）。fp16 会不会溢出？

本脚本挂 hook 统计：
  * 每个 block 输出的 max|value|
  * attention 内部的 QK^T logits 范围（最容易溢出的地方）
  * 是否出现 inf / nan
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--img", default=r".tmp\gamescaling_ex\doom_battle1.jpg")
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    proc = AutoProcessor.from_pretrained(a.model)
    img = Image.open(a.img).convert("RGB")
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "describe"}, {"type": "image"}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = proc(text=[prompt], images=[img], return_tensors="pt")
    enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}

    for tag, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        m = AutoModelForImageTextToText.from_pretrained(
            a.model, dtype=dt, attn_implementation="eager")
        m.to(a.device)
        m.eval()

        stats = []
        hooks = []

        def mk_hook(name):
            def h(mod, inp, out):
                t = out[0] if isinstance(out, (tuple, list)) else out
                if torch.is_tensor(t) and t.is_floating_point():
                    x = t.detach().float()
                    stats.append((name, float(x.abs().max()),
                                  bool(torch.isinf(t).any()), bool(torch.isnan(t).any())))
            return h

        layers = m.model.language_model.layers
        for i, blk in enumerate(layers):
            hooks.append(blk.register_forward_hook(mk_hook("blk%d" % i)))

        with torch.no_grad():
            m(**enc)
        for h in hooks:
            h.remove()

        mx = max(s[1] for s in stats) if stats else 0.0
        n_inf = sum(1 for s in stats if s[2])
        n_nan = sum(1 for s in stats if s[3])
        print("[%s] blocks=%d  max|act|=%.2f  inf_blocks=%d  nan_blocks=%d"
              % (tag, len(stats), mx, n_inf, n_nan), flush=True)
        # 最危险的几层
        top = sorted(stats, key=lambda s: -s[1])[:5]
        print("        top5: " + ", ".join("%s=%.1f" % (t[0], t[1]) for t in top), flush=True)
        print("        fp16 headroom: %.1fx" % (65504.0 / max(mx, 1e-9)), flush=True)

        del m
        torch.xpu.empty_cache()


if __name__ == "__main__":
    main()