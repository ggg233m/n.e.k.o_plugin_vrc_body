# -*- coding: utf-8 -*-
"""严格按官方 build_request 口径复现 Doom 示例（2026-11-21）。

官方 tests/test_core.py 的断言给出了**确切**的请求体：
  messages[-1] = {"role":"assistant", "content":"<think>"}      (reasoning=True)
  continue_final_message=True, add_generation_prompt=False
  stop = ["<|action_end|>"], skip_special_tokens=False

⚠️ 关键差异（我们之前做的）：
  我们预填到了 `<|action_start|>`，而官方**只预填到 `<think>`**，
  由 finalize() 在生成后补 action_start。预填过头会让模型从数字直接开始，
  打乱它的正常节奏。

本脚本用 Doom 官方示例（有标准答案）验证框架；若通过，说明框架无问题，
VRChat 上的失败属域外行为。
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


def finalize(text, prefill, finish="stop"):
    """官方 finalize 的等价实现。"""
    t = text or ""
    if not t.lstrip().startswith("<think>"):
        t = prefill + t
    if "</think>" in t:
        tail = t.rpartition("</think>")[2]
        if ACTION_START not in tail:
            bare = tail.strip()
            if re.match(r"^-?\d", bare) and ";" in bare:
                t = t.replace(tail, ACTION_START + bare, 1)
    if finish == "stop" and ACTION_START in t and ACTION_END not in t[t.rfind(ACTION_START):]:
        t += ACTION_END
    return t


def parse_ok(text):
    m = re.search(re.escape(ACTION_START) + r"(.*?)" + re.escape(ACTION_END), text, re.S)
    if not m:
        return False, 0
    parts = [p.strip() for p in m.group(1).split(";")]
    if len(parts) != 7:
        return False, len(parts)
    try:
        xyz = [float(v) for v in parts[0].split()]
    except ValueError:
        return False, len(parts)
    return (len(xyz) == 3), len(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--ex-dir", default=r".tmp\gamescaling_ex")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=r".venv_xpu\runs\doom_official")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from transformers import StoppingCriteria, StoppingCriteriaList

    ex = Path(a.ex_dir)
    system = (ex / "example_doom_battle1.txt").read_text(encoding="utf-8").rstrip("\n")
    expect = (ex / "doom_battle1_action.txt").read_text(encoding="utf-8").strip()
    img = Image.open(ex / "doom_battle1.jpg").convert("RGB")

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    END_IDS = tok.encode(ACTION_END, add_special_tokens=False)

    class StopEnd(StoppingCriteria):
        def __call__(self, ids, scores, **kw):
            if not END_IDS:
                return False
            return ids[0][-len(END_IDS):].tolist() == END_IDS

    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(a.device)
    model.eval()
    print("[cfg] official: prefill=<think>, stop=<|action_end|>, skip_special=False", flush=True)

    ok = 0
    rows = []
    for t in range(a.trials):
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": [{"type": "text", "text": "current game screen"},
                                              {"type": "image"}]},
                {"role": "assistant", "content": "<think>"}]
        pre = proc.apply_chat_template(msgs, tokenize=False,
                                      continue_final_message=True,
                                      add_generation_prompt=False)
        enc = proc(text=[pre], images=[img], return_tensors="pt")
        enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]
        torch.manual_seed(t)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True,
                              temperature=1.0, top_p=1.0, top_k=0,
                              pad_token_id=tok.pad_token_id,
                              stopping_criteria=StoppingCriteriaList([StopEnd()]))
        gen = tok.decode(o[0][n_in:], skip_special_tokens=False)
        full = finalize(gen, "<think>")
        good, nparts = parse_ok(full)
        ok += 1 if good else 0
        print("[trial %d] parsed=%s 段数=%d  len=%d" % (t, good, nparts, len(o[0]) - n_in), flush=True)
        print("   gen=%r" % gen[:220], flush=True)
        print("   full=%r" % full[:260], flush=True)
        rows.append(dict(trial=t, parsed=good, nparts=nparts, gen=gen, full=full))

    print()
    print("[result] %d/%d 通过" % (ok, a.trials))
    print("[expect] %r" % expect[:120])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "doom.json").write_text(json.dumps(dict(rows=rows, ok=ok),
                                              ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()