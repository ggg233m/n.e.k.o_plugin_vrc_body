# -*- coding: utf-8 -*-
"""视觉特征是否受 SDPA bug 影响（2026-11-21）。

已知 bug 在 decode 阶段的 full_attention 层。但**视觉塔前向**也是一次 full attention。
若视觉 token 也受影响，那之前所有 vision cache 都要重抽。

测法：同一张图，sdpa vs eager 取视觉 token，比 max|diff| 与余弦。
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
    ap.add_argument("--model", default=r".tmp\gs2b\GameScaling-2B-S3")
    ap.add_argument("--img", default=r".tmp\gamescaling_ex\doom_battle1.jpg")
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    img = Image.open(a.img).convert("RGB")
    proc = AutoProcessor.from_pretrained(a.model)

    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "describe"}, {"type": "image"}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = proc(text=[prompt], images=[img], return_tensors="pt")
    enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}

    outs = {}
    for attn in ("sdpa", "eager"):
        m = AutoModelForImageTextToText.from_pretrained(
            a.model, dtype=torch.bfloat16, attn_implementation=attn)
        m.to(a.device)
        m.eval()
        cap = {}
        vis = m.model.visual
        def hook(mod, inp, out):
            t = out if torch.is_tensor(out) else (out[0] if isinstance(out, (tuple, list)) else None)
            if t is not None:
                cap["v"] = t.detach().float().cpu().numpy()
        h = vis.register_forward_hook(hook)
        with torch.no_grad():
            m(**enc)
        h.remove()
        outs[attn] = cap.get("v")
        print("[%s] visual out shape=%s" % (attn, None if outs[attn] is None else outs[attn].shape), flush=True)
        del m
        torch.xpu.empty_cache()

    s, e = outs.get("sdpa"), outs.get("eager")
    if s is None or e is None:
        print("hook 未捕获到视觉输出")
        return
    d = np.abs(s - e)
    print()
    print("=== 视觉 token: sdpa vs eager ===")
    print("  max|diff| = %.6e" % float(d.max()))
    print("  mean|diff|= %.6e" % float(d.mean()))
    print("  |sdpa| max = %.4f" % float(np.abs(s).max()))
  
    # 去均值余弦（消除 outlier dim）
    ss = s.reshape(-1, s.shape[-1]); ee = e.reshape(-1, e.shape[-1])
    ss = ss - ss.mean(axis=1, keepdims=True); ee = ee - ee.mean(axis=1, keepdims=True)
    num = (ss * ee).sum(1)
    den = np.linalg.norm(ss, axis=1) * np.linalg.norm(ee, axis=1) + 1e-12
    cos = num / den
    print("  cosine(demeaned) mean=%.8f  min=%.8f" % (cos.mean(), cos.min()))
    print()
    print("判定：cos≈1 且 max|diff| 极小 => 视觉塔不受影响，旧缓存可用")


if __name__ == "__main__":
    main()