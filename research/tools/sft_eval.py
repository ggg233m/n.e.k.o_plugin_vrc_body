# -*- coding: utf-8 -*-
"""SFT eval: action-level metrics (2026-11-22)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import action_text as AT
from gpu_accel import default_device
from sft_corpus import attach_history, build_messages

THINK_CLOSE = "\n\n</think>\n\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos_v2")
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--lora", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n-history", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out", default=r".venv_xpu\runs\sft_eval")
    a = ap.parse_args(argv)

    import train_policy_lora as T
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from transformers import StoppingCriteria, StoppingCriteriaList
    from peft import PeftModel

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    if a.n_history > 0:
        attach_history(samples, a.n_history)

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    # ⚠️ 2026-11-22 关键修复：stop 必须用 `<|im_end|>`（单 token 248046），
    # **不是** `<|action_end|>`（6 个普通 token [27,91,1265,6018,91,29]）。
    # 训练 label 里 `<|action_end|>` 被去掉（学不会），模型只学到「动作体后输出 im_end」。
    # 用 action_end 当 stop => 永远不触发 => 模型无限续写 "0 0 0 ; ; ; ; ..." 到 max_new。
    END_IDS = tok.encode("<|im_end|>", add_special_tokens=False)

    class StopEnd(StoppingCriteria):
        def __call__(self, ids, scores, **kw):
            if not END_IDS:
                return False
            return ids[0][-len(END_IDS):].tolist() == END_IDS

    base_m = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.float32, attn_implementation="eager")
    model = PeftModel.from_pretrained(base_m, a.lora).to(a.device)
    model.eval()

    rng = np.random.default_rng(0)
    sel = rng.choice(len(samples), size=min(a.n, len(samples)), replace=False)

    rows = []
    for j, i in enumerate(sel):
        s = samples[int(i)]
        msgs, tgt = build_messages(s, n_history=a.n_history)
        head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False,
                                      continue_final_message=True,
                                      add_generation_prompt=False)
        pre = p0 + THINK_CLOSE + AT.ACTION_START
        images = []
        for m in msgs:
            if m["role"] != "user":
                continue
            for part in m["content"]:
                if part.get("type") == "image":
                    images.append(Image.open(part["image"]).convert("RGB"))
        enc = proc(text=[pre], images=images, return_tensors="pt")
        enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                              pad_token_id=tok.pad_token_id,
                              stopping_criteria=StoppingCriteriaList([StopEnd()]))
        gen = AT.ACTION_START + tok.decode(o[0][n_in:], skip_special_tokens=False)
        dec = AT.decode_action_text(gen, require_end=False)
        aa = np.asarray(s["act"], np.float64)[:2]
        rows.append(dict(i=int(i), parsed=dec is not None,
                         pred_x=(float(dec[0, 2]) if dec is not None else None),
                         true_x=float((aa[0, 2] + aa[1, 2]) * 0.1),
                         true_vz=float(aa[:, 1].mean()), gen=gen[:120]))
        if (j + 1) % 20 == 0:
            print("  %d/%d" % (j + 1, len(sel)), flush=True)

    ok = [r for r in rows if r["parsed"]]
    n = len(rows)
    print()
    print("=== parsed %d/%d = %.1f%% ===" % (len(ok), n, 100 * len(ok) / max(n, 1)))
    if ok:
        px = np.array([r["pred_x"] for r in ok])
        tx = np.array([r["true_x"] for r in ok])
        m = np.abs(tx) > 0.05
        if int(m.sum()) > 5:
            acc = float((np.sign(px[m]) == np.sign(tx[m])).mean())
            print("=== X sign acc (|true|>0.05, n=%d) = %.1f%% ===" % (int(m.sum()), 100 * acc))
        if np.std(px) > 1e-9 and np.std(tx) > 1e-9:
            print("=== X corr = %+.3f ===" % float(np.corrcoef(px, tx)[0, 1]))
        print("=== X MAE = %.4f rad ===" % float(np.abs(px - tx).mean()))

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "eval.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()