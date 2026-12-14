# -*- coding: utf-8 -*-
"""chunk_size 对生成的影响（2026-11-21）。

`torch_chunk_gated_delta_rule` 的默认 chunk_size=64；vLLM 的 XPU kernel 用不同的分块。
若数值差异足够大，0.8B 的生成会从「合法动作」退化为「乱码」——这能解释
「官方演示正常、我们乱码」的差距。
"""
from __future__ import annotations

import argparse
import functools
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

AS_ = "<|action_start|>"
AE_ = "<|action_end|>"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r".tmp\gs2b\GameScaling-2B-S3")
    ap.add_argument("--ex-dir", default=r".tmp\gamescaling_ex")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--device", default="xpu")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from transformers import StoppingCriteria, StoppingCriteriaList

    ex = Path(a.ex_dir)
    system = (ex / "example_doom_battle1.txt").read_text(encoding="utf-8").rstrip("\n")
    img = Image.open(ex / "doom_battle1.jpg").convert("RGB")
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    END_IDS = tok.encode(AE_, add_special_tokens=False)

    class StopEnd(StoppingCriteria):
        def __call__(self, ids, scores, **kw):
            if not END_IDS:
                return False
            return ids[0][-len(END_IDS):].tolist() == END_IDS

    base = [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": "current game screen"},
                                          {"type": "image"}]},
            {"role": "assistant", "content": "<think>"}]
    p0 = proc.apply_chat_template(base, tokenize=False, continue_final_message=True,
                                  add_generation_prompt=False)
    tail = "</think>\n\n" + AS_

    for chunk in (0, 16, 32, 64, 128):
        if chunk == 0:
            import transformers.models.qwen3_5.modeling_qwen3_5 as mq
            mq.torch_chunk_gated_delta_rule = mq._orig_cgr if hasattr(mq, "_orig_cgr") else mq.torch_chunk_gated_delta_rule
            tag = "default"
        else:
            import transformers.models.qwen3_5.modeling_qwen3_5 as mq
            if not hasattr(mq, "_orig_cgr"):
                mq._orig_cgr = mq.torch_chunk_gated_delta_rule
            mq.torch_chunk_gated_delta_rule = functools.partial(
                mq._orig_cgr, chunk_size=int(chunk))
            tag = "chunk=%d" % chunk
        m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
        m.to(a.device)
        m.eval()
        enc = proc(text=[p0 + tail], images=[img], return_tensors="pt")
        enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]
        torch.manual_seed(0)
        with torch.no_grad():
            o = m.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                          pad_token_id=tok.pad_token_id,
                          stopping_criteria=StoppingCriteriaList([StopEnd()]))
        gen = tok.decode(o[0][n_in:], skip_special_tokens=False)
        print("[%-10s] %r" % (tag, gen[:140]), flush=True)
        del m
        torch.xpu.empty_cache()


if __name__ == "__main__":
    main()