"""原生底模有没有指令理解能力（2026-11-23）。

测三种指令，看输出动作是否不同：
  A. 无指令（官方默认 prompt）
  B. "Turn left"
  C. "Turn right"
  D. "Move forward"
  E. 纯语言提问（不看图）："What do you see in this image?"

若 B/C 输出不同 => 底模保留指令理解；若相同 => 继续预训练抹掉了。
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
    print("RESULT 底模已加载（无 LoRA）", flush=True)

    s = samples[50]
    msgs, tgt = build_messages(s, n_history=5)
    imgs = []
    for mm in msgs:
        if mm["role"] != "user": continue
        for part in mm["content"]:
            if part.get("type") == "image": imgs.append(Image.open(part["image"]).convert("RGB"))

    sp = build_system(5)
    conds = {
        "A 无指令": sp,
        "B Turn left": sp + "\n\n**Instruction**: Turn left." ,
        "C Turn right": sp + "\n\n**Instruction**: Turn right." ,
        "D Move forward": sp + "\n\n**Instruction**: Move forward." ,
    }

    for name, spp in conds.items():
        msgs2 = [{"role": "system", "content": spp}] + msgs[1:]
        head = msgs2[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False,
                                      continue_final_message=True,
                                      add_generation_prompt=False)
        full = p0 + TC + AT.ACTION_START
        enc = proc(text=[full], images=[imgs], return_tensors="pt", padding=True)
        Lx = int(enc["attention_mask"][0].sum())
        enc = {k: (v.to("xpu") if torch.is_tensor(v) else v) for k, v in enc.items()}
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=32, do_sample=False,
                           eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        txt = tok.decode(g[0, Lx:], skip_special_tokens=False)
        print("RESULT [%s] %r" % (name, txt), flush=True)

    # 纯语言能力测试（不给动作格式，问描述）
    print()
    print("RESULT === 纯语言能力（问画面内容）===", flush=True)
    q = [{"role": "user", "content": [
        {"type": "image", "image": imgs[-1]},
        {"type": "text", "text": "Describe what you see in this image in one sentence."},
    ]}]
    p0 = proc.apply_chat_template(q, tokenize=False, add_generation_prompt=True)
    enc = proc(text=[p0], images=[imgs[-1]], return_tensors="pt", padding=True)
    Lx = int(enc["attention_mask"][0].sum())
    enc = {k: (v.to("xpu") if torch.is_tensor(v) else v) for k, v in enc.items()}
    with torch.no_grad():
        g = m.generate(**enc, max_new_tokens=60, do_sample=False)
    print("RESULT 描述: %r" % tok.decode(g[0, Lx:], skip_special_tokens=True), flush=True)


if __name__ == "__main__":
    main()