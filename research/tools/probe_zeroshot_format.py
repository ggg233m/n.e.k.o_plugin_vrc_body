# -*- coding: utf-8 -*-
"""零样本格式能力测试：基座模型到底会不会输出原生动作格式（2026-11-21）。

核心问题（用户）：GameScaling 在 1600h 游戏数据上训过这个格式，
  它的知识**应该**能复用，我们为什么要从零教它格式？

本脚本区分三种 prompt，看基座（**不加任何 LoRA**）能否直接产出合法格式：
  A. 我们的记忆卡 + 最简系统提示（当前 SFT 用的）
  B. 官方完整 system prompt 骨架 + 记忆卡作为目标
  C. 官方完整 system prompt + 用「游戏规则」措辞描述 VRChat 导航

判据：抽出 <|action_start|>...</<|action_end|> 后能否解析成 7 段。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import action_text as AT

OPENING = ("You are a gaming expert, and you are currently playing {name}. You are "
           "proficient in keyboard and mouse operations. Based on the current screen, "
           "plan the next 200ms of actions, consisting of 6 steps spaced 33ms apart. "
           "If the current situation continues the previous strategy, output the action "
           "directly. Think only when the situation changes significantly.")

RULES = """You are navigating a virtual world to a target waypoint.
## What you see on screen
- First-person view from a head-mounted display.
- A navigation card in text form gives the waypoint in body frame.
- [wp] dx dz = target position: dx>0 right, dz>0 forward (metres).
- [topo] progress lateral remain = corridor topology (metres).
- [self] vx vz = current body velocity (m/s).
## Rules
- Reach the waypoint without colliding with walls.
- If the waypoint is off to one side, turn toward it first.
- Hold W to move forward; release when you should stop."""

KEYS = ("- W -> Move forward\n- A -> Strafe left\n- S -> Move backward\n- D -> Strafe right\n"
        "- Mouse X Y -> aim / rotate the camera (X>0 right, Y>0 down)")

OUTPUT_FORMAT = ("**Output Format**\n"
                 "<|action_start|>X Y Z ; k1 k2 k3 ; k4 k5 ; k6 ; k7 ; k8 ; k9 k10<|action_end|>")


def sysp(mode: str) -> str:
    if mode == "A_minimal":
        return ("You are controlling a character in VRChat. Based on the image and the "
                "navigation card, output the next 200ms of movement.\n" + OUTPUT_FORMAT)
    base = OPENING.format(name="VRChat") + "\n**Game Rules**\n" + RULES
    base += "\n**Common Keys in VRChat**\n" + KEYS
    if mode == "B_official":
        return base + "\n" + OUTPUT_FORMAT
    # C_official_full：加官方 TAIL 的解释段
    tail = ("**Explanation**\n"
            "1. **Mouse Movement**: First, specify the relative displacement X, Y "
            "(X>0 means move right, Y>0 means move down) and scroll Z.\n"
            "2. **Key Sequence**: Then list 6 groups of keys; within each group, keys are "
            "separated by spaces, and groups are separated by semicolons.\n"
            "3. Only output a plain string — no line breaks and no quotation marks.")
    return base + "\n" + OUTPUT_FORMAT + "\n" + tail


def parse7(text: str):
    m = re.search(re.escape(AT.ACTION_START) + r"(.*?)" + re.escape(AT.ACTION_END), text, re.S)
    body = m.group(1) if m else text
    parts = [p.strip() for p in body.split(";")]
    if len(parts) < 7:
        return None, len(parts)
    try:
        [float(v) for v in parts[0].split()]
    except ValueError:
        return None, len(parts)
    return True, len(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=r".venv_xpu\runs\zeroshot_format")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    import train_policy_lora as T
    from policy_text import build_policy_text

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    rng = np.random.default_rng(0)
    idxs = rng.choice(len(samples), size=a.n, replace=False)

    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(a.device)
    model.eval()
    print("[model] base GameScaling, NO LoRA", flush=True)

    for mode in ("A_minimal", "B_official", "C_official_full"):
        ok, parts_seen, gens = 0, [], []
        for i in idxs:
            s = samples[int(i)]
            card = build_policy_text(s.get("wp"), s.get("topo"), s.get("body"))
            msgs = [{"role": "system", "content": sysp(mode)},
                    {"role": "user", "content": [{"type": "text", "text": card},
                                                  {"type": "image"}]}]
            # ⚠️ 用 continue_final_message=True，否则模板会把 assistant 轮
            # 重新渲染一遍（实测生成开头多出 `<|im_start|>assistant\n`），格式被打乱。
            pre = proc.apply_chat_template(
                msgs + [{"role": "assistant",
                         "content": "<think>\n\n</think>\n\n" + AT.ACTION_START}],
                tokenize=False, continue_final_message=True,
                add_generation_prompt=False)
            img = Image.open(s["img"]).convert("RGB")
            enc = proc(text=[pre], images=[img], return_tensors="pt")
            enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
            n_in = enc["input_ids"].shape[1]
            with torch.no_grad():
                o = model.generate(**enc, max_new_tokens=40, do_sample=False,
                                  pad_token_id=proc.tokenizer.pad_token_id)
            gen = proc.tokenizer.decode(o[0][n_in:], skip_special_tokens=False)
            full = "<|action_start|>" + gen
            good, nparts = parse7(full)
            if good:
                ok += 1
            parts_seen.append(nparts)
            gens.append(gen[:120])
        print("[%s] 合法格式 %d/%d   分号段数分布=%s"
              % (mode, ok, len(idxs), sorted(parts_seen)), flush=True)
        for g in gens[:2]:
            print("    %r" % g)
        print(flush=True)

    Path(a.out).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()