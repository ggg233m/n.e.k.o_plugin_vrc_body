# -*- coding: utf-8 -*-
"""GameScaling 阳性对照 v4（2026-11-20 按用户四点重做）。

前几版的三处方法错误：
  1. 只预填空 think 块 => 模型在 </think> 后接着写推理。**没测到「预填 <|action_start|>」这条路径**
  2. 只喂 1 帧 => 官方要求 5 帧历史，单帧是分布外输入
  3. 把 len(gen) 当 token 数 —— 那是**字符数**，「被预算截断」的推断不成立

本版：
  * 预填 "<think>\n\n</think>\n\n<|action_start|>"，greedy，max_new_tokens=32
    => 模型除了接着出数字没有别的选择，这是最直接的检验
  * 历史帧用「当前帧重复 5 次」补足（官方 history_len=5）
  * 同时打印真实 token 数（不是字符数）
  * 附一条「图像是否真的被看见」的自检：让模型描述画面

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_gs_v4.py --prefill action
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_gs_v4.py --prefill think
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_gs_v4.py --describe
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--ex-dir", default=r".tmp\gamescaling_ex")
    ap.add_argument("--history", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--prefill", choices=["action", "think"], default="action")
    ap.add_argument("--describe", action="store_true", help="让模型描述画面，自检图像是否真被看见")
    ap.add_argument("--out", default=r".venv_xpu\runs\gs_v4")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    ex = Path(a.ex_dir)
    ACT = load_module("gs_action", ex / "gamescaling_action.py")
    system = (ex / "example_doom_battle1.txt").read_text(encoding="utf-8").rstrip("\n")
    img = Image.open(ex / "doom_battle1.jpg").convert("RGB")
    expect = (ex / "doom_battle1_action.txt").read_text(encoding="utf-8").strip()
    USER_TURN_TEXT = "current game screen"
    THINK_OPEN = ACT.THINK_OPEN
    ACTION_START = ACT.ACTION_START
    NO_THINK = "<think>\n\n</think>"

    prefill = (NO_THINK + "\n\n" + ACTION_START) if a.prefill == "action" else THINK_OPEN
    print("[cfg] prefill=%r history=%d max_new=%d describe=%s"
          % (prefill, a.history, a.max_new_tokens, a.describe), flush=True)

    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(a.device)
    model.eval()

    def build_msgs(hist, cur, prefill_text):
        msgs = [{"role": "system", "content": system}]
        for h in hist:
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": USER_TURN_TEXT}, {"type": "image"}]})
            msgs.append({"role": "assistant",
                         "content": NO_THINK + "\n\n" + ACT.NOOP_ACTION_TEXT})
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": USER_TURN_TEXT}, {"type": "image"}]})
        if prefill_text is not None:
            msgs.append({"role": "assistant", "content": prefill_text})
        return msgs

    # ---------- 图像自检 ----------
    if a.describe:
        msgs = build_msgs([], img, None)
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[prompt], images=[img], return_tensors="pt")
        inputs = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        n_img = int((inputs["input_ids"][0] == proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())
        torch.manual_seed(0)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=120, do_sample=False)
        d = proc.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print("[describe] image_pad=%d  in_ids=%d" % (n_img, inputs["input_ids"].shape[1]), flush=True)
        print("[describe] %r" % d[:600], flush=True)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "describe.json").write_text(json.dumps(dict(desc=d), ensure_ascii=False, indent=1),
                                                   encoding="utf-8")
        return

    # ---------- 动作检验 ----------
    hist = [img] * a.history
    results = []
    for trial in range(a.trials):
        msgs = build_msgs(hist, img, prefill)
        prompt = proc.apply_chat_template(msgs, tokenize=False,
                                          continue_final_message=True,
                                          add_generation_prompt=False)
        n_imgs = len(hist) + 1
        inputs = proc(text=[prompt], images=[img] * n_imgs, return_tensors="pt")
        inputs = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
        n_in = inputs["input_ids"].shape[1]
        n_img = int((inputs["input_ids"][0] == proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())
        torch.manual_seed(trial)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
        new_ids = out[0][n_in:]
        gen = proc.tokenizer.decode(new_ids, skip_special_tokens=False)
        text = prefill + gen
        act = ACT.parse_action(text, lenient=True)
        results.append(dict(trial=trial, n_in=int(n_in), n_image_pad=n_img,
                            n_new_tokens=int(len(new_ids)), gen=gen[:200],
                            parsed=act.parsed, mouse=list(act.mouse), steps=act.steps))
        print("--- trial %d  in_ids=%d image_pad=%d new_tokens=%d parsed=%s"
              % (trial, n_in, n_img, len(new_ids), act.parsed), flush=True)
        print("    gen=%r" % gen[:200], flush=True)
        if act.parsed:
            print("    mouse=%s steps=%s" % (act.mouse, act.steps), flush=True)

    exp = ACT.parse_action(expect)
    n_ok = sum(1 for r in results if r["parsed"])
    print()
    print("[expect] mouse=%s steps=%s" % (exp.mouse, exp.steps))
    print("[result] parsed %d/%d" % (n_ok, len(results)))
    res = dict(prefill=a.prefill, history=a.history, trials=results,
               expect_mouse=list(exp.mouse), expect_steps=exp.steps, n_parsed=n_ok,
               verdict=("FORMAT_OK" if n_ok else "FORMAT_FAIL"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / ("%s.json" % a.prefill)).write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[verdict] %s" % res["verdict"])


if __name__ == "__main__":
    main()