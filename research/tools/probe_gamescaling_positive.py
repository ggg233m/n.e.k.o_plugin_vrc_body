# -*- coding: utf-8 -*-
"""GameScaling 阳性对照（2026-11-19，按官方协议重写）。

早先版本失败的三个原因（对照 gamescaling/policy.py 逐条修）：
  1. user 轮文本写错：官方是 USER_TURN_TEXT = "current game screen"
  2. 内容顺序错：官方 text 在前、image 在后（user_turn() 的定义）
  3. 预填错：官方只预填 "<think>\n\n</think>"，**不预填 <|action_start|>**，
     且用 continue_final_message=True + add_generation_prompt=False

另外官方的 finalize() 会补缺失的 <|action_start|> / <|action_end|>，
这里照抄，否则模型输出对了也解析不出来。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_gamescaling_positive.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"
THINK_OPEN = "<think>"
USER_TURN_TEXT = "current game screen"
NO_THINK_PREFILL = "<think>\n\n</think>"


def split_reasoning(text: str):
    """-> (reasoning, tail, closed)。照抄 action.split_reasoning 的语义。"""
    if THINK_OPEN not in text:
        return "", text, False
    i = text.find(THINK_OPEN)
    j = text.find("</think>", i)
    if j < 0:
        return text[i + len(THINK_OPEN):], "", False
    return text[i + len(THINK_OPEN):j], text[j + len("</think>"):], True


def finalize(text: str, finish_reason, prefill: str) -> str:
    """官方 finalize 的等价实现。"""
    text = text or ""
    if not text.lstrip().startswith(THINK_OPEN):
        text = prefill + text
    _, tail, closed = split_reasoning(text)
    if closed and ACTION_START not in tail:
        bare = tail.strip()
        if re.match(r"^-?\d", bare) and ";" in bare:
            text = text[: len(text) - len(tail)] + ACTION_START + bare
    if (finish_reason == "stop" and ACTION_START in text
            and ACTION_END not in text[text.rfind(ACTION_START):]):
        text += ACTION_END
    return text


def parse_action(s: str):
    m = re.search(re.escape(ACTION_START) + r"(.*?)" + re.escape(ACTION_END), s, re.S)
    body = m.group(1).strip() if m else s.strip()
    parts = [p.strip() for p in body.split(";")]
    if len(parts) != 7:
        return None
    try:
        xyz = [float(v) for v in parts[0].split()]
    except ValueError:
        return None
    if len(xyz) != 3:
        return None
    keys = [p.split() if p else [] for p in parts[1:]]
    if len(keys) != 6:
        return None
    return dict(mouse=xyz, keys=keys)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--ex-dir", default=r".tmp\gamescaling_ex")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=r".venv_xpu\runs\gs_positive")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    ex = Path(a.ex_dir)
    system = (ex / "example_doom_battle1.txt").read_text(encoding="utf-8").rstrip("\n")
    img = Image.open(ex / "doom_battle1.jpg").convert("RGB")
    expect = (ex / "doom_battle1_action.txt").read_text(encoding="utf-8").strip()
    print("[data] image=%s system_chars=%d" % (img.size, len(system)), flush=True)

    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(a.device)
    model.eval()

    # 官方 user_turn(): text 在前、image 在后
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": [
            {"type": "text", "text": USER_TURN_TEXT},
            {"type": "image"},
        ]},
        # 官方默认 reasoning=True：只预填 "<think>"，让它先思考再出动作。
        # 空 think 块（NO_THINK_PREFILL）在 0.8B 上不守约束 —— 实测会在 </think>
        # 之后继续写推理，所以改用 reasoning=True。
        {"role": "assistant", "content": THINK_OPEN},
    ]
    try:
        prompt = proc.apply_chat_template(messages, tokenize=False,
                                          continue_final_message=True,
                                          add_generation_prompt=False)
        mode = "continue_final_message/think"
    except TypeError:
        prompt = proc.apply_chat_template(messages[:2], tokenize=False,
                                          add_generation_prompt=True) + THINK_OPEN
        mode = "manual_splice/think"
    print("[tmpl] mode=%s  tail=%r" % (mode, prompt[-80:]), flush=True)

    inputs = proc(text=[prompt], images=[img], return_tensors="pt")
    inputs = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    # 官方 stop = ["<|action_end|>"]：见动作结束就停，不必等满 max_new_tokens。
    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopOnActionEnd(StoppingCriteria):
        def __init__(self, tok):
            self.tok = tok
            self.n = len(tok.encode(ACTION_END, add_special_tokens=False))

        def __call__(self, ids, scores, **kw):
            tail = ids[0][-self.n:].tolist()
            return tail == self.tok.encode(ACTION_END, add_special_tokens=False)

    # 官方 PolicyConfig 默认 temperature=1.0（采样），run_example 说明：
    # "Sampling is at temperature 1.0 ... a live reply will differ in detail."
    # greedy 在 0.8B 上容易陷入重复退化，这里对齐官方设置。
    torch.manual_seed(0)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=a.max_new_tokens,
                             do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                             stopping_criteria=StoppingCriteriaList(
                                 [StopOnActionEnd(proc.tokenizer)]))
    gen = proc.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    print("[gen] %r" % gen[:400], flush=True)

    full = finalize(THINK_OPEN + gen, "stop", THINK_OPEN)
    parsed = parse_action(full)
    print("[full] %r" % full[:300], flush=True)
    print("[parsed] %s" % ("OK" if parsed else "FAIL"), flush=True)
    if parsed:
        print("         mouse=%s" % parsed["mouse"])
        print("         keys =%s" % parsed["keys"])

    exp = parse_action(expect)
    print()
    print("[expect] %r" % expect[:120])
    if exp:
        print("         mouse=%s keys=%s" % (exp["mouse"], exp["keys"]))

    # 与标准答案的粗对比（鼠标符号 + 按键集合）
    agree = None
    if parsed and exp:
        import math
        same_w = ("W" in [k for g in parsed["keys"] for k in g]) == (
            "W" in [k for g in exp["keys"] for k in g])
        same_s = ("S" in [k for g in parsed["keys"] for k in g]) == (
            "S" in [k for g in exp["keys"] for k in g])
        same_mx = (parsed["mouse"][0] > 0) == (exp["mouse"][0] > 0)
        agree = dict(move_dir_w=same_w, move_dir_s=same_s, mouse_x_sign=same_mx)

    res = dict(model=a.model, tmpl_mode=mode, gen=gen, full=full,
               parsed=parsed, expect=expect, expect_parsed=exp, agree=agree,
               verdict=("FORMAT_OK: 能解析出合法动作 => 可用于零样本检验" if parsed else
                        "FORMAT_FAIL: 仍解析不出 => 模板/采样仍有问题"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "positive.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    print()
    print("[verdict] %s" % res["verdict"])


if __name__ == "__main__":
    main()