# -*- coding: utf-8 -*-
"""带历史动作复现 Doom（2026-11-21）。

官方 README: "Each call takes the current game frame (plus a short history of
past frames and actions)" —— 历史动作是**硬需求**，不是可选。

之前所有零样本测试都只喂单帧，模型无法知道「我上一刻在做什么」，
这解释了它为什么在 </think> 之后退回描述画面或输出乱码。

本脚本补 1~5 轮历史（图 + 动作文本），看 Doom 能否解析出合法动作。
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
NOOP = ACTION_START + "0 0 0 ; ; ; ; ; ; " + ACTION_END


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
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=r".venv_xpu\runs\doom_hist")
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
    print("[model] base, official params, with history", flush=True)

    results = {}
    for n_hist in (0, 1, 3, 5):
        ok, nparts, gens = 0, [], []
        for t in range(2):
            msgs = [{"role": "system", "content": system}]
            for h in range(n_hist):
                msgs.append({"role": "user", "content": [
                    {"type": "text", "text": "current game screen"},
                    {"type": "image"}]})
                msgs.append({"role": "assistant", "content": NOOP})
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": "current game screen"},
                {"type": "image"}]})
            msgs.append({"role": "assistant", "content": "<think>"})
            pre = proc.apply_chat_template(msgs, tokenize=False,
                                          continue_final_message=True,
                                          add_generation_prompt=False)
            enc = proc(text=[pre], images=[img] * (n_hist + 1), return_tensors="pt")
            enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
            n_in = enc["input_ids"].shape[1]
            torch.manual_seed(t)
            with torch.no_grad():
                o = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True,
                                  temperature=1.0, top_p=1.0, top_k=0,
                                  pad_token_id=tok.pad_token_id,
                                  stopping_criteria=StoppingCriteriaList([StopEnd()]))
            gen = tok.decode(o[0][n_in:], skip_special_tokens=False)
            good, np_ = parse_ok(gen)
            ok += 1 if good else 0
            nparts.append(np_)
            gens.append(gen)
        results[n_hist] = dict(ok=ok, nparts=nparts, gens=gens)
        print("[hist=%d] 合法 %d/2  段数=%s" % (n_hist, ok, nparts), flush=True)
        for g in gens[:1]:
            print("   %r" % g[:220])
        print(flush=True)

    print("[expect] %r" % expect[:120])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "hist.json").write_text(json.dumps(results, ensure_ascii=False, indent=1),
                                      encoding="utf-8")


if __name__ == "__main__":
    main()