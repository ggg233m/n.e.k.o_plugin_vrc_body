# -*- coding: utf-8 -*-
"""Doom：预填到 action_start（模型只需出数字）。"""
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--ex-dir", default=r".tmp\gamescaling_ex")
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=r".venv_xpu\runs\doom_prefill_as")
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

    base = [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": "current game screen"},
                                          {"type": "image"}]},
            {"role": "assistant", "content": "<think>"}]
    p0 = proc.apply_chat_template(base, tokenize=False, continue_final_message=True,
                                  add_generation_prompt=False)
    TAIL = "\n\n</think>\n\n" + AS_

    print("[cfg] prefill through <|action_start|>", flush=True)
    ok = 0
    for t in range(a.trials):
        full = p0 + TAIL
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
        whole = TAIL + gen
        mm = re.search(re.escape(AS_) + r"(.*?)" + re.escape(AE_), whole, re.S)
        np_ = 0
        if mm:
            np_ = len([x for x in mm.group(1).split(";")])
        good = (np_ == 7)
        ok += 1 if good else 0
        print("[trial %d] parsed=%s 段数=%d" % (t, good, np_), flush=True)
        print("   gen=%r" % gen[:180], flush=True)

    print()
    print("[result] %d/%d" % (ok, a.trials))
    print("[expect] %r" % expect[:130])
    Path(a.out).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()