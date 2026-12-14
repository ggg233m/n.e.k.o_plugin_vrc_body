# -*- coding: utf-8 -*-
"""Doom 完整修复版：手工 prefill + 历史帧 + 多温度（2026-11-21）。

两个已确认的修复点之前从未同时生效：
  1. 手工追加尾部（绕过 apply_chat_template 的 strip 空白 bug）
  2. 带历史动作帧（官方说 5 轮，之前测历史时用的还是错 prefill）

另加温度扫描：官方 temp=1.0，但 0.8B 在高温下容易在分号处走偏。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

AS_ = "<|action_start|>"
AE_ = "<|action_end|>"
NOOP = AS_ + "0 0 0 ; ; ; ; ; ; " + AE_


def parse_n(text):
    m = re.search(re.escape(AS_) + r"(.*?)" + re.escape(AE_), text, re.S)
    if not m:
        return 0
    return len([x for x in m.group(1).split(";")])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--ex-dir", default=r".tmp\gamescaling_ex")
    ap.add_argument("--max-new", type=int, default=100)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=r".venv_xpu\runs\doom_full")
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
    END_IDS = tok.encode(AE_, add_special_tokens=False)

    class StopEnd(StoppingCriteria):
        def __call__(self, ids, scores, **kw):
            if not END_IDS:
                return False
            return ids[0][-len(END_IDS):].tolist() == END_IDS

    m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    m.to(a.device)
    m.eval()

    def build_prompt(n_hist, tail):
        msgs = [{"role": "system", "content": system}]
        for _ in range(n_hist):
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": "current game screen"}, {"type": "image"}]})
            msgs.append({"role": "assistant", "content": NOOP})
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": "current game screen"}, {"type": "image"}]})
        msgs.append({"role": "assistant", "content": "<think>"})
        p = proc.apply_chat_template(msgs, tokenize=False,
                                     continue_final_message=True,
                                     add_generation_prompt=False)
        return p + tail

    TAILS = {
        "t_think": "\n\n</think>",
        "t_nl": "\n\n</think>\n\n",
        "t_as": "\n\n</think>\n\n" + AS_,
    }

    print("[cfg] manual tail + history + temp sweep", flush=True)
    out = {}
    for n_hist in (0, 5):
        for tname in ("t_nl", "t_as"):
            for temp in (1.0, 0.3):
                key = "h%d_%s_T%.1f" % (n_hist, tname, temp)
                score, gens = 0, []
                n_img = n_hist + 1
                for t in range(3):
                    full = build_prompt(n_hist, TAILS[tname])
                    enc = proc(text=[full], images=[img] * n_img, return_tensors="pt")
                    enc = {k: (v.to(a.device) if torch.is_tensor(v) else v)
                           for k, v in enc.items()}
                    n_in = enc["input_ids"].shape[1]
                    torch.manual_seed(t)
                    with torch.no_grad():
                        o = m.generate(**enc, max_new_tokens=a.max_new,
                                      do_sample=(temp > 0.01),
                                      temperature=max(temp, 0.01), top_p=1.0, top_k=0,
                                      pad_token_id=tok.pad_token_id,
                                      stopping_criteria=StoppingCriteriaList([StopEnd()]))
                    gen = tok.decode(o[0][n_in:], skip_special_tokens=False)
                    whole = TAILS[tname] + gen
                    nseg = parse_n(whole)
                    if nseg == 7:
                        score += 1
                    gens.append((nseg, gen[:100]))
                out[key] = dict(score=score, gens=gens)
                print("[%s] 合法 %d/3  段数=%s" % (key, score, [g[0] for g in gens]), flush=True)
                best = next((g for g in gens if g[0] == 7), gens[0])
                print("     %r" % best[1], flush=True)

    print()
    print("[expect] %r" % expect[:130])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "full.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                       encoding="utf-8")


if __name__ == "__main__":
    main()