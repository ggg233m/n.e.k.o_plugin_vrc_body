"""sft_v6 评测：16 档编码的实际效果（2026-11-23）。

指标：
  1. 生成格式是否合法（能否解析出 6 组）
  2. X 的档位准确率（含非零档单独统计）
  3. X 的 MAE（换算成度）
  4. 与「永远输出 0」基线对比
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "tools"))


def main():
    import numpy as np, torch, functools
    from PIL import Image
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import PeftModel
    import train_policy_lora as T
    import action_text as AT
    from sft_corpus import attach_history, build_messages

    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    TC = "\n\n</think>\n\n"
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_history(samples, 5)
    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer

    base = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager")
    m = PeftModel.from_pretrained(base, r".venv_xpu\runs\sft_v6\lora").to("xpu")
    m.eval()
    print("RESULT loaded sft_v6", flush=True)

    rng = np.random.default_rng(99)
    sel = rng.choice(len(samples), size=40, replace=False)

    ok_parse = 0
    x_pred, x_true = [], []
    nonzero_pred, nonzero_true = [], []
    for k, i in enumerate(sel):
        s = samples[int(i)]
        msgs, tgt = build_messages(s, n_history=5)
        body = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "")
        head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False,
                                      continue_final_message=True,
                                      add_generation_prompt=False)
        full = p0 + TC + AT.ACTION_START
        imgs = []
        for mm in msgs:
            if mm["role"] != "user":
                continue
            for part in mm["content"]:
                if part.get("type") == "image":
                    imgs.append(Image.open(part["image"]).convert("RGB"))
        enc = proc(text=[full], images=imgs, return_tensors="pt", padding=True)
        Lx = int(enc["attention_mask"][0].sum())
        enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=32, do_sample=False,
                           eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        txt = tok.decode(g[0, Lx:], skip_special_tokens=False)
        dec = AT.decode_action_text(AT.ACTION_START + txt)
        # 真值 X
        info_true = AT.to_action_text(s["act"], s["mask"])[1]
        if dec is None:
            print("RESULT [%2d] PARSE FAIL %r" % (k, txt[:50]), flush=True)
            continue
        ok_parse += 1
        # 从生成里取 X（第一个数字）
        first = txt.replace(AT.ACTION_START, "").strip().split(" ")[0]
        try:
            px = int(first)
        except Exception:
            px = 0
        tx = int(info_true["mouse_x"])
        x_pred.append(px); x_true.append(tx)
        if tx != 0 or px != 0:
            nonzero_pred.append(px); nonzero_true.append(tx)

    xp = np.array(x_pred); xt = np.array(x_true)
    print()
    print("RESULT === 格式 ===", flush=True)
    print("RESULT 可解析 %d/%d = %.0f%%" % (ok_parse, len(sel), 100*ok_parse/len(sel)), flush=True)
    print()
    print("RESULT === X 准确率（全部）===", flush=True)
    print("RESULT 完全命中 = %.1f%%" % (100*np.mean(xp == xt)), flush=True)
    print("RESULT ±1 档   = %.1f%%" % (100*np.mean(np.abs(xp - xt) <= 1)), flush=True)
    print("RESULT MAE     = %.2f 档 = %.1f deg" % (
        np.abs(xp - xt).mean(), np.degrees(np.abs(xp - xt).mean() * AT.X_STEP_RAD)), flush=True)
    print("RESULT 基线（永远输出0）命中 = %.1f%%" % (100*np.mean(xt == 0)), flush=True)
    print()
    print("RESULT === X 准确率（只看非零真值）===", flush=True)
    if nonzero_true:
        nzp = np.array(nonzero_pred); nzt = np.array(nonzero_true)
        print("RESULT n=%d" % len(nzt), flush=True)
        print("RESULT 完全命中 = %.1f%%" % (100*np.mean(nzp == nzt)), flush=True)
        print("RESULT ±1 档   = %.1f%%" % (100*np.mean(np.abs(nzp - nzt) <= 1)), flush=True)
        print("RESULT 符号正确 = %.1f%%" % (100*np.mean(np.sign(nzp) == np.sign(nzt))), flush=True)


if __name__ == "__main__":
    main()