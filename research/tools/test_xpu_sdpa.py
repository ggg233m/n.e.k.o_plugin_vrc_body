# -*- coding: utf-8 -*-
"""XPU attention 数值回归测试（2026-11-21）。

实测结论：
  fp32: sdpa vs eager = 2.3e-04   OK
  bf16: sdpa vs eager = 4.1e-01   FAIL
  bf16(eager/sdpa) 与 fp32 都差 ~0.4  => **bf16 本身在 XPU 上精度不足**，
  不是 SDPA 单独坏了；eager 只是恰好让 decode 误差累积方式不致命。

本测试检查两件事：
  (1) fp32 下 sdpa 与 eager 是否一致  —— 检验 kernel 本身
  (2) bf16 下 sdpa 与 eager 是否一致  —— 检验是否踩到已知问题

退出码：0 = 全部正常；1 = 检测到 bf16 不一致（已知问题）；2 = 环境问题
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_MODEL = r".tmp\gs2b\GameScaling-2B-S3"
DEFAULT_IMG = r".tmp\gamescaling_ex\doom_battle1.jpg"


def logits_for(model_dir, prompt, img_path, dt, attn, device):
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(model_dir)
    img = Image.open(img_path).convert("RGB")
    enc = proc(text=[prompt], images=[img], return_tensors="pt")
    enc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}
    m = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=dt, attn_implementation=attn)
    m.to(device)
    m.eval()
    with torch.no_grad():
        o = m(**enc)
    lg = o.logits[0, -1, :].float().cpu().numpy()
    del m
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    return lg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--img", default=DEFAULT_IMG)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--tol-fp32", type=float, default=1e-2)
    ap.add_argument("--tol-bf16", type=float, default=1e-2)
    a = ap.parse_args(argv)

    if not Path(a.model).exists() or not Path(a.img).exists():
        print("[SKIP] model/image missing")
        return 2

    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "describe"}, {"type": "image"}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    print("[test] torch=%s device=%s" % (torch.__version__, a.device))

    ok = True
    # ---- (1) fp32 ----
    try:
        f_s = logits_for(a.model, prompt, a.img, torch.float32, "sdpa", a.device)
        f_e = logits_for(a.model, prompt, a.img, torch.float32, "eager", a.device)
        d32 = float(np.abs(f_s - f_e).max())
        good32 = d32 <= a.tol_fp32
        print("[fp32] sdpa vs eager = %.4e  %s" % (d32, "OK" if good32 else "FAIL"))
        ok = ok and good32
    except Exception as e:
        print("[fp32] ERROR %s" % str(e)[:90])
        ok = False

    # ---- (2) bf16 ----
    try:
        b_s = logits_for(a.model, prompt, a.img, torch.bfloat16, "sdpa", a.device)
        b_e = logits_for(a.model, prompt, a.img, torch.bfloat16, "eager", a.device)
        d16 = float(np.abs(b_s - b_e).max())
        good16 = d16 <= a.tol_bf16
        print("[bf16] sdpa vs eager = %.4e  %s" % (d16, "OK" if good16 else "FAIL(known)"))
    except Exception as e:
        print("[bf16] ERROR %s" % str(e)[:90])
        d16, good16 = float("nan"), False

    print()
    if not ok:
        print(">>> fp32 下两种实现不一致，说明 kernel 本身有问题（不是 bf16 精度）")
        return 1
    if not good16:
        print(">>> bf16 不一致（已知）：XPU 上 bf16 精度不足")
        print(">>> 推荐：推理用 **fp32 + eager**（实测 2B 上 7.6s，比 bf16+eager 的 13.7s 更快）")
        return 1
    print(">>> 全部一致，可安全使用默认 sdpa")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())