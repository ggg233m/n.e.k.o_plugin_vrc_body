"""更敏感的提示词测试（2026-11-23）。

之前测首 token 的 KL 只有 0.0004，可能是：
  1. 首 token 是数字，由画面主导，prompt 影响小
  2. 我的替换位置在 system prompt 开头，离输出太远

本脚本：
  * 用**官方底模**（不挂 LoRA）
  * 把强指令放在**最靠近输出的位置**（user 消息末尾）
  * 测**前 5 个 token** 的 logits 差异（不只首 token）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "tools"))


def main():
    import numpy as np, torch, functools
    from PIL import Image
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers import AutoProcessor, AutoModelForImageTextToText
    import train_policy_lora as T
    import action_text as AT
    from sft_corpus import attach_history, build_messages, build_system

    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    TC = "\n\n</think>\n\n"
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_history(samples, 5)
    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer
    m = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager").to("xpu")
    m.eval()
    print("RESULT 底模（无 LoRA）", flush=True)

    s = samples[50]
    msgs, tgt = build_messages(s, n_history=5)
    imgs = []
    for mm in msgs:
        if mm["role"] != "user": continue
        for part in mm["content"]:
            if part.get("type") == "image": imgs.append(Image.open(part["image"]).convert("RGB"))

    sp = build_system(5)

    def build(extra_last):
        """在最后一条 user 文本末尾追加指令。"""
        msgs2 = [{"role": "system", "content": sp}] + [dict(x) for x in msgs[1:]]
        # 找到最后一条 user，追加文本
        for k in range(len(msgs2) - 1, -1, -1):
            if msgs2[k]["role"] == "user":
                c = [dict(p) for p in msgs2[k]["content"]]
                for p in c:
                    if p.get("type") == "text":
                        p["text"] = p["text"] + extra_last
                        break
                else:
                    c.append({"type": "text", "text": extra_last})
                msgs2[k]["content"] = c
                break
        head = msgs2 + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False,
                                      continue_final_message=True,
                                      add_generation_prompt=False)
        return p0 + TC + AT.ACTION_START

    conds = {
        "A 基线": "",
        "B 强制左转": "\n\nIMPORTANT: You must turn LEFT as much as possible. X must be strongly negative.",
        "C 强制右转": "\n\nIMPORTANT: You must turn RIGHT as much as possible. X must be strongly positive.",
        "D 强制不动": "\n\nIMPORTANT: You must not move or turn. Output X=0 and all key groups empty.",
    }

    outs = {}
    for name, extra in conds.items():
        full = build(extra)
        enc = proc(text=[full], images=[imgs], return_tensors="pt", padding=True)
        Lx = int(enc["attention_mask"][0].sum())
        enc = {k: (v.to("xpu") if torch.is_tensor(v) else v) for k, v in enc.items()}
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=28, do_sample=False,
                           eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        txt = tok.decode(g[0, Lx:], skip_special_tokens=False)
        outs[name] = txt
        print("RESULT [%s] %r" % (name, txt), flush=True)

    print()
    print("RESULT === 输出是否不同 ===")
    base_t = outs["A 基线"]
    for name in conds:
        if name == "A 基线": continue
        same = (outs[name] == base_t)
        print("RESULT A vs %-10s %s" % (name, "完全相同" if same else "不同 ✅"), flush=True)


if __name__ == "__main__":
    main()