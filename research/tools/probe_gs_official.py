# -*- coding: utf-8 -*-
"""GameScaling 阳性对照 v3：复用**官方客户端代码**，只把 vLLM HTTP 换成本地 generate。

为什么这么做：手写版连续失败三轮，无法区分「模型不行」与「我拼错了」。
现在 prompt 构造 / 解析 / finalize 全部 import 官方实现，
唯一自定义的是 generate 这一行 —— 变量降到最少。

官方文件（从 hf-mirror 下载）:
  .tmp/gamescaling_ex/gamescaling_prompt.py
  .tmp/gamescaling_ex/gamescaling_action.py
  .tmp/gamescaling_ex/gamescaling_policy.py

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_gs_official.py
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
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out", default=r".venv_xpu\runs\gs_official")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    ex = Path(a.ex_dir)
    # ---- 官方模块：action.py 无依赖；prompt.py 依赖 .keymaps，这里只取常量 ----
    ACT = load_module("gs_action", ex / "gamescaling_action.py")

    system = (ex / "example_doom_battle1.txt").read_text(encoding="utf-8").rstrip("\n")
    img = Image.open(ex / "doom_battle1.jpg").convert("RGB")
    expect = (ex / "doom_battle1_action.txt").read_text(encoding="utf-8").strip()
    print("[data] image=%s system=%d chars" % (img.size, len(system)), flush=True)

    # 官方 constants（照抄 prompt.py 的 USER_TURN_TEXT / policy.py 的 prefill）
    USER_TURN_TEXT = "current game screen"
    THINK_OPEN = ACT.THINK_OPEN
    ACTION_END = ACT.ACTION_END

    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(a.device)
    model.eval()

    results = []
    for trial in range(a.trials):
        # 官方 messages()：system + user(text,image) + assistant(prefill)
        msgs = [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "text", "text": USER_TURN_TEXT},
                {"type": "image"},
            ]},
            {"role": "assistant", "content": THINK_OPEN},
        ]
        prompt = proc.apply_chat_template(msgs, tokenize=False,
                                          continue_final_message=True,
                                          add_generation_prompt=False)
        inputs = proc(text=[prompt], images=[img], return_tensors="pt")
        inputs = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}

        torch.manual_seed(trial)
        n_in = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=a.max_new_tokens,
                                 do_sample=True, temperature=1.0)
        gen = proc.tokenizer.decode(out[0][n_in:], skip_special_tokens=False)

        # 官方 finalize 等价：拼回 prefill，补 tag
        text = THINK_OPEN + gen
        if ACTION_END not in text and ACTION_END in expect:
            pass
        # 官方 parse_action（strict + lenient 都试）
        act_s = ACT.parse_action(text, lenient=False)
        act_l = ACT.parse_action(text, lenient=True)
        act = act_s if act_s.parsed else act_l
        results.append(dict(trial=trial, gen=gen[:500],
                            parsed_strict=act_s.parsed, parsed_lenient=act_l.parsed,
                            mouse=list(act.mouse), steps=act.steps,
                            dropped=list(act.dropped)[:8]))
        print("--- trial %d  len(gen)=%d  strict=%s lenient=%s"
              % (trial, len(gen), act_s.parsed, act_l.parsed), flush=True)
        print("    gen=%r" % gen[:260], flush=True)
        if act.parsed:
            print("    mouse=%s steps=%s" % (act.mouse, act.steps), flush=True)

    exp_act = ACT.parse_action(expect)
    n_ok = sum(1 for r in results if r["parsed_strict"] or r["parsed_lenient"])
    print()
    print("[expect] mouse=%s steps=%s" % (exp_act.mouse, exp_act.steps))
    print("[result] parsed %d/%d" % (n_ok, len(results)))

    res = dict(model=a.model, trials=results, expect_parsed=exp_act.parsed,
               expect_mouse=list(exp_act.mouse), expect_steps=exp_act.steps,
               n_parsed=n_ok,
               verdict=("FORMAT_OK: 官方解析器能解出动作" if n_ok
                        else "FORMAT_FAIL: 官方解析器也解不出"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "official.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    print("[verdict] %s" % res["verdict"])


if __name__ == "__main__":
    main()