# -*- coding: utf-8 -*-
"""精度对比：fp32 / fp16 / bf16 在**动作层面**的一致性（2026-11-21）。

用户意见（都对）：
  1. 研究用 fp32+eager 当标准答案，数字可信第一；
  2. 部署要量化（1G 显存：0.8B bf16=1.6G / fp32=3.2G），
     **fp16 尾数比 bf16 多 3 位，很可能够用** —— 本脚本验证；
  3. 别只比 logits 差，**要比动作**：Mouse X 符号一致率、按键一致率；
  4. 显存要实测峰值（权重 + 图像 token + KV cache）；
  5. 速度对比必须**预热后**再测（上次 bf16 13.7s 是冷启动）。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_precision.py --n 12
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import action_text as AT


def load_parser():
    import importlib.util
    p = Path(".tmp/gamescaling_ex/gamescaling_action.py")
    spec = importlib.util.spec_from_file_location("gs_action", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["gs_action"] = m
    spec.loader.exec_module(m)
    return m


def gen_action(model, proc, prompt, img, device, max_new, stop_ids):
    from transformers import StoppingCriteria, StoppingCriteriaList
    class StopEnd(StoppingCriteria):
        def __call__(self, ids, scores, **kw):
            if not stop_ids:
                return False
            return ids[0][-len(stop_ids):].tolist() == stop_ids
    enc = proc(text=[prompt], images=[img], return_tensors="pt")
    enc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}
    n_in = enc["input_ids"].shape[1]
    with torch.no_grad():
        o = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                          pad_token_id=proc.tokenizer.pad_token_id,
                          stopping_criteria=StoppingCriteriaList([StopEnd()]))
    return proc.tokenizer.decode(o[0][n_in:], skip_special_tokens=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r".tmp\gs2b\GameScaling-2B-S3")
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=r".venv_xpu\runs\precision")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    import train_policy_lora as T
    from policy_text import build_policy_text

    GS = load_parser()
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    STOP = tok.encode(AT.ACTION_END, add_special_tokens=False)

    samples = T.build_index(Path(a.dataset), None)
    rng = np.random.default_rng(0)
    idxs = rng.choice(len(samples), size=a.n, replace=False)

    SYSTEM = ("You are controlling a character in VRChat. Based on the image and the "
              "navigation card, output the next 200ms of movement.\n"
              "**Output Format**\n"
              "<|action_start|>X Y Z ; g1 ; g2 ; g3 ; g4 ; g5 ; g6<|action_end|>")

    prompts, imgs = [], []
    for i in idxs:
        s = samples[int(i)]
        card = build_policy_text(s.get("wp"), s.get("topo"), s.get("body"))
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "text", "text": card},
                                              {"type": "image"}]},
                {"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(msgs, tokenize=False, continue_final_message=True,
                                      add_generation_prompt=False)
        prompts.append(p0 + "</think>\n\n" + AT.ACTION_START)
        imgs.append(Image.open(s["img"]).convert("RGB"))

    print("[data] %d frames" % len(prompts), flush=True)

    CONFIGS = [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)]
    results = {}
    for tag, dt in CONFIGS:
        torch.xpu.empty_cache(); torch.xpu.reset_peak_memory_stats()
        try:
            m = AutoModelForImageTextToText.from_pretrained(
                a.model, dtype=dt, attn_implementation="eager")
            m.to(a.device)
            m.eval()
        except Exception as e:
            print("[%s] LOAD FAIL: %s" % (tag, str(e)[:80]), flush=True)
            continue

        # 预热 2 次（用户第 5 点：速度必须预热后测）
        for w in range(2):
            gen_action(m, proc, prompts[0], imgs[0], a.device, 8, STOP)

        t0 = time.time()
        gens = []
        for p, im in zip(prompts, imgs):
            gens.append(gen_action(m, proc, p, im, a.device, a.max_new, STOP))
        elapsed = time.time() - t0
        peak = torch.xpu.max_memory_allocated() / 1e9

        acts = [GS.parse_action(g, lenient=True) for g in gens]
        n_ok = sum(1 for x in acts if x.parsed)
        results[tag] = dict(gens=gens, elapsed=elapsed, peak_gb=peak, n_parsed=n_ok,
                            acts=[(x.mouse, x.steps) for x in acts])
        print("[%-4s] %.2fs total (%.2fs/frame)  peak=%.2f GB  parsed=%d/%d"
              % (tag, elapsed, elapsed / len(gens), peak, n_ok, len(gens)), flush=True)
        del m
        torch.xpu.empty_cache()

    # ---- 动作层面对比（用户第 3 点）----
    if "fp32" not in results:
        print("no fp32 reference")
        return
    ref = results["fp32"]["acts"]
    print()
    print("=== 与 fp32 的动作一致性（n=%d）===" % len(ref))
    for tag in ("fp16", "bf16"):
        if tag not in results:
            continue
        cur = results[tag]["acts"]
        mx_ok = mx_tot = 0
        key_ok = key_tot = 0
        both_parsed = 0
        for (rm, rs), (cm, cs) in zip(ref, cur):
            if not rs and not cs:
                continue
            both_parsed += 1
            # Mouse X 符号一致（死区 ±1 视为 0）
            def sgn(v):
                return 0 if abs(v) <= 1 else (1 if v > 0 else -1)
            mx_tot += 1
            if sgn(rm[0]) == sgn(cm[0]):
                mx_ok += 1
            # 按键集合一致
            kt = set(k for g in rs for k in g)
            kc = set(k for g in cs for k in g)
            key_tot += 1
            if kt == kc:
                key_ok += 1
        print("  %-4s  MouseX 符号一致 %d/%d = %.0f%%  按键一致 %d/%d = %.0f%%"
              % (tag, mx_ok, mx_tot, 100 * mx_ok / max(mx_tot, 1),
                 key_ok, key_tot, 100 * key_ok / max(key_tot, 1)), flush=True)

    print()
    print("=== 显存峰值 ===")
    for tag, r in results.items():
        print("  %-4s %.2f GB" % (tag, r["peak_gb"]))

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "precision.json").write_text(
        json.dumps({k: dict(elapsed=v["elapsed"], peak_gb=v["peak_gb"],
                        n_parsed=v["n_parsed"], gens=v["gens"]) for k, v in results.items()},
                   ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()