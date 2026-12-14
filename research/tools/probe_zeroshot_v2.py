# -*- coding: utf-8 -*-
"""零样本格式测试 v2：严格对齐官方 harness 参数（2026-11-21）。

官方 README §6 说解析失败通常来自四项 harness 问题：
  replaced chat template / stripped special tokens / missing prefill / too-small max_tokens
前两项已排除（模板逐字节相同、skip_special_tokens=False），
prefill 已修正（continue_final_message=True）。**本脚本排除最后一项：**
  max_tokens 40 -> 2048，并按官方设 stop=["<|action_end|>"]，skip_special_tokens=False。

若这样仍解析不出，就说明不是 harness 问题，而是域外行为。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import action_text as AT
import probe_zeroshot_format as Z


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=r".venv_xpu\runs\zeroshot_v2")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from transformers import StoppingCriteria, StoppingCriteriaList
    import train_policy_lora as T
    from policy_text import build_policy_text

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    rng = np.random.default_rng(0)
    idxs = rng.choice(len(samples), size=a.n, replace=False)

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    END_IDS = tok.encode(AT.ACTION_END, add_special_tokens=False)

    class StopOnEnd(StoppingCriteria):
        """官方 stop = ["<|action_end|>"]：见到动作结束立即停，不续写。"""
        def __call__(self, ids, scores, **kw):
            if len(END_IDS) == 0:
                return False
            tail = ids[0][-len(END_IDS):].tolist()
            return tail == END_IDS

    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(a.device)
    model.eval()
    print("[model] base, NO LoRA; max_new=%d, stop=<|action_end|>" % a.max_new, flush=True)

    res = {}
    for mode in ("A_minimal", "B_official", "C_official_full"):
        ok, nparts, gens, lens = 0, [], [], []
        for i in idxs:
            s = samples[int(i)]
            card = build_policy_text(s.get("wp"), s.get("topo"), s.get("body"))
            msgs = [{"role": "system", "content": Z.sysp(mode)},
                    {"role": "user", "content": [{"type": "text", "text": card},
                                                  {"type": "image"}]},
                    {"role": "assistant",
                     "content": "<think>\n\n</think>\n\n" + AT.ACTION_START}]
            pre = proc.apply_chat_template(msgs, tokenize=False,
                                          continue_final_message=True,
                                          add_generation_prompt=False)
            img = Image.open(s["img"]).convert("RGB")
            enc = proc(text=[pre], images=[img], return_tensors="pt")
            enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
            n_in = enc["input_ids"].shape[1]
            with torch.no_grad():
                o = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                  pad_token_id=tok.pad_token_id,
                                  stopping_criteria=StoppingCriteriaList([StopOnEnd()]))
            gen = tok.decode(o[0][n_in:], skip_special_tokens=False)
            full = AT.ACTION_START + gen
            good, np_ = Z.parse7(full)
            ok += 1 if good else 0
            nparts.append(np_)
            lens.append(len(o[0]) - n_in)
            gens.append(gen)
        print("[%s] 合法 %d/%d  段数=%s  生成长度=%s"
              % (mode, ok, len(idxs), sorted(nparts), lens), flush=True)
        for g in gens[:2]:
            print("    %r" % g[:260])
        res[mode] = dict(ok=ok, n=len(idxs), nparts=nparts, lens=lens, gens=gens[:3])
        print(flush=True)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "v2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                    encoding="utf-8")


if __name__ == "__main__":
    main()