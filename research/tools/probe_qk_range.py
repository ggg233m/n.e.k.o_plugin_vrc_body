# -*- coding: utf-8 -*-
"""attention 内部 QK^T 范围检查（2026-11-22）。

fp16 上限 65504。block 输出 max|act|=9.66 没问题，但 attention 的 QK^T
理论可达 d*|Q|*|K|，必须单独查。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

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

        qk = []
        hooks = []
        for i, blk in enumerate(m.model.language_model.layers):
            attn = getattr(blk, "self_attn", None) or getattr(blk, "attn", None)
            if attn is None:
                continue
            if not hasattr(attn, "q_proj"):
                continue   # 线性注意力层，跳过
            def mk(name):
                def h(mod, inp, out):
                    t = out[0] if isinstance(out, (tuple, list)) else out
                    if torch.is_tensor(t):
                        qk.append((name, float(t.detach().float().abs().max()),
                                   bool(torch.isinf(t).any())));
                return h
            hooks.append(attn.q_proj.register_forward_hook(mk("L%d.q" % i)))
            hooks.append(attn.k_proj.register_forward_hook(mk("L%d.k" % i)))

        with torch.no_grad():
            m(**enc)
        for h in hooks:
            h.remove()

        if not qk:
            print("[%s] 未找到 full_attention 层" % tag, flush=True)
            del m; torch.xpu.empty_cache(); continue

        qmax = max(v for n, v, _ in qk if n.endswith(".q"))
        kmax = max(v for n, v, _ in qk if n.endswith(".k"))
        n_inf = sum(1 for _, _, f in qk if f)
        d = getattr(m.config.text_config, "head_dim", 128)
        bound = d * qmax * kmax
        print("[%s] full_attn_layers=%d  |Q|max=%.2f  |K|max=%.2f"
              % (tag, len(qk) // 2, qmax, kmax), flush=True)
        print("        QK^T 上界 = d*|Q|*|K| = %d*%.2f*%.2f = %.3e   fp16上限=65504  %s"
              % (d, qmax, kmax, bound,
                 "⚠️ 可能溢出" if bound > 65504 else "OK"), flush=True)
        print("        inf_tensors=%d" % n_inf, flush=True)

        del m
        torch.xpu.empty_cache()


if __name__ == "__main__":
    main()