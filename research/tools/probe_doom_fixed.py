# -*- coding: utf-8 -*-
"""修复版零样本测试：手工拼接 prompt 绕过 strip（2026-11-21）。

根因（本文档最重要的一条 infra bug）：
  `apply_chat_template(..., continue_final_message=True)` 会 **strip 结尾空白**。
  因此 "<think>\n\n</think>\n\n" 被渲染成 "...<think>\n\n</think>"，
  模型下一步自然预测 "\n\n"（p=0.997），于是又写一遍 </think>，
  从此错位 —— 表现为我们一直看到的 "\n\n</think>\n\n correct, ..."。

实测对比（Doom 官方图）：
  经模板  : </think>\n\n 之后  top1 = "<" p=0.0028
  手工拼接: </think>\n\n 之后  top1 = "<" p=0.99991  rank=1

修复：用 apply_chat_template 只渲染到 <think> 为止，然后**手工追加**尾部。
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


def render_prefix(proc, msgs, tail_assistant):
    """先渲染到 assistant 轮开头，再手工追加 tail_assistant（保留空白的唯一办法）。"""
    p = proc.apply_chat_template(msgs, tokenize=False,
                                 continue_final_message=True,
                                 add_generation_prompt=False)
    return p


def finalize(text, prefill="<think>"):
    t = text or ""
    if not t.lstrip().startswith("<think>"):
        t = prefill + t
    if "</think>" in t:
        tail = t.rpartition("</think>")[2]
        if ACTION_START not in tail:
            bare = tail.strip()
            if re.match(r"^-?\d", bare) and ";" in bare:
                t = t.replace(tail, ACTION_START + bare, 1)
    if ACTION_START in t and ACTION_END not in t[t.rfind(ACTION_START):]:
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
        [float(v) for v in parts[0].split()]
    except ValueError:
        return False, len(parts)
    return True, len(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--ex-dir", default=r".tmp\gamescaling_ex")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=r".venv_xpu\runs\doom_fixed")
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

    m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    m.to(a.device)
    m.eval()
    print("[cfg] FIXED: manual tail append (no whitespace strip)", flush=True)

    base = [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": "current game screen"},
                                          {"type": "image"}]}]
    p0 = proc.apply_chat_template(base + [{"role": "assistant", "content": "<think>"}],
                                  tokenize=False, continue_final_message=True,
                                  add_generation_prompt=False)

    ok = 0
    rows = []
    for t in range(a.trials):
        full = p0 + "\n\n</think>\n\n"      # 手工追加，保留空白
        enc = proc(text=[full], images=[img], return_tensors="pt")
        enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]
        torch.manual_seed(t)
        with torch.no_grad():
            o = m.generate(**enc, max_new_tokens=a.max_new, do_sample=True,
                          temperature=1.0, top_p=1.0, top_k=0,
                          pad_token_id=tok.pad_token_id,
                          stopping_criteria=StoppingCriteriaList([StopEnd()]))
        gen = tok.decode(o[0][n_in:], skip_special_tokens=False)
        whole = "<think>\n\n</think>\n\n" + gen
        good, nparts = parse_ok(finalize(whole))
        ok += 1 if good else 0
        print("[trial %d] parsed=%s 段数=%d" % (t, good, nparts), flush=True)
        print("   gen=%r" % gen[:200], flush=True)
        rows.append(dict(trial=t, parsed=good, nparts=nparts, gen=gen));

    print()
    print("[result] %d/%d" % (ok, a.trials))
    print("[expect] %r" % expect[:130])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "fixed.json").write_text(json.dumps(dict(rows=rows, ok=ok),
                                              ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()