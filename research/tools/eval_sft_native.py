# -*- coding: utf-8 -*-
"""SFT eval: generate action text -> decode -> compare (2026-11-21)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import action_text as AT
import train_sft_native as S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--lora", default=r".venv_xpu\runs\sft_native\lora")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--prefill-action-start", action="store_true",
                    help="与训练一致：预填 <|action_start|>")
    ap.add_argument("--train-set", action="store_true",
                    help="在训练集上评估（记忆能力检查，不算指标）")
    ap.add_argument("--out", default=r".venv_xpu\runs\sft_native_eval")
    a = ap.parse_args(argv)

    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import PeftModel
    import train_policy_lora as T
    from probe_s1_baselines import load_world_map, make_folds

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    worlds = np.array([load_world_map(ds).get(s["sid"], s["sid"]) for s in samples])
    folds = make_folds(worlds, 5, a.fold_seed)
    tw = folds[0]
    te = np.where(np.isin(worlds, tw))[0]
    tr = np.where(~np.isin(worlds, tw))[0]
    rng = np.random.default_rng(a.fold_seed)
    # --train-set：在**训练集**上评估，用于区分「泛化不足」与「解码失败」。
    # 若训练集能复现、测试集不行 => 数据量问题；若训练集也不行 => 解码/框架问题。
    if a.train_set:
        pool_idx = tr
        print("[data] TRAIN-SET eval (memory check)", flush=True)
    else:
        pool_idx = te
    sel = rng.choice(pool_idx, size=min(a.n, len(pool_idx)), replace=False)
    print("[data] eval n=%d test=%s" % (len(sel), list(tw)), flush=True)

    act = np.stack([s["act"] for s in samples]).astype(np.float32)
    mask = np.stack([s["mask"] for s in samples]).astype(np.float32)
    m_tr = mask[tr] > 0
    mu_om = float((act[tr, :, 2] * m_tr).sum() / m_tr.sum())

    proc = AutoProcessor.from_pretrained(a.model)
    # 与训练一致：fp32 + eager
    base = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.float32, attn_implementation="eager")
    model = PeftModel.from_pretrained(base, a.lora)
    model.to(a.device)
    model.eval()
    print("[model] loaded", flush=True)

    rows = []
    t0 = time.time()
    for j, i in enumerate(sel):
        s = samples[i]
        msgs, tgt = S.build_messages(s)
        # 与训练完全一致：只渲染到 <think>，其余手工拼（避免 strip 空白 / im_end 粘连）
        p0 = proc.apply_chat_template(
            msgs[:2] + [{"role": "assistant", "content": "<think>"}],
            tokenize=False, continue_final_message=True, add_generation_prompt=False)
        pre = p0 + "\n\n</think>\n\n" + AT.ACTION_START
        img = Image.open(s["img"]).convert("RGB")
        enc = proc(text=[pre], images=[img], return_tensors="pt")
        enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                              pad_token_id=proc.tokenizer.pad_token_id)
        gen = proc.tokenizer.decode(o[0][n_in:], skip_special_tokens=False)
        if a.prefill_action_start:
            gen = AT.ACTION_START + gen
        dec = AT.decode_action_text(gen, require_end=False)
        aa = np.asarray(s["act"], np.float64)
        rows.append(dict(i=int(i), gen=gen[:200], target=tgt,
                         parsed=bool(dec is not None),
                         true_om=float(np.mean(aa[:2, 2])),
                         pred_om=(float(dec[0, 2]) if dec is not None else None),
                         true_vz=float(np.mean(aa[:2, 1])),
                         pred_vz=(float(np.mean(dec[:, 1])) if dec is not None else None)))
        if (j + 1) % 20 == 0:
            print("   %d/%d %.0fs" % (j + 1, len(sel), time.time() - t0), flush=True)

    ok = [r for r in rows if r["parsed"]]
    print()
    print("=== parseable %d/%d = %.1f%% ===" % (len(ok), len(rows), 100 * len(ok) / max(len(rows), 1)))
    if ok:
        om_t = np.array([r["true_om"] for r in ok], np.float64)
        om_p = np.array([r["pred_om"] for r in ok], np.float64)
        sse = float(((om_p - om_t) ** 2).sum())
        sst = float(((om_t - mu_om) ** 2).sum())
        r2 = 1 - sse / sst if sst > 0 else float("nan")
        print("=== omega R2 = %+.4f (baseline mean %.4f) ===" % (r2, mu_om))
        s2 = np.abs(om_t) > 0.2
        if int(s2.sum()) > 10:
            acc = float((np.sign(om_p[s2]) == np.sign(om_t[s2])).mean())
            print("=== omega dir acc (|om|>0.2, n=%d) = %.1f%% ===" % (int(s2.sum()), 100 * acc))
        vz_t = np.array([r["true_vz"] for r in ok], np.float64)
        vz_p = np.array([r["pred_vz"] for r in ok], np.float64)
        if vz_p.std() > 1e-9:
            print("=== vz corr = %+.4f ===" % float(np.corrcoef(vz_p, vz_t)[0, 1]))
    print()
    print("=== samples ===")
    for r in rows[:3]:
        print("  i=%d parsed=%s" % (r["i"], r["parsed"]))
        print("    gen=%r" % r["gen"][:140])
        print("    tgt=%r" % r["target"][:140])

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "eval.json").write_text(
        json.dumps(dict(rows=rows, test_worlds=list(tw), n=len(rows)),
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    print("[done]")


if __name__ == "__main__":
    main()