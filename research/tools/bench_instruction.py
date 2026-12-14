"""指令跟随测试：给高层指令，VLA 能否响应（2026-11-23）。

三种条件对比（同一帧画面）：
  A. 无指令（当前训练的默认形态）
  B. 给明确指令「turn left」
  C. 给相反指令「turn right」

若 B 和 C 输出不同 => 模型能读指令（哪怕是零样本泛化）
若 B 和 C 输出相同 => 模型完全忽略指令文本
"""
import sys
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

    base = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager")
    m = PeftModel.from_pretrained(base, r".venv_xpu\runs\sft_v4fix\lora").to("xpu")
    m.eval()
    print("RESULT loaded sft_v4fix", flush=True)

    idx = 50
    s = samples[idx]
    msgs, tgt = build_messages(s, n_history=5)
    body = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "")
    imgs = []
    for mm in msgs:
        if mm["role"] != "user": continue
        for part in mm["content"]:
            if part.get("type") == "image": imgs.append(Image.open(part["image"]).convert("RGB"))

    sys_prompt = build_system(5)
    conds = {
        "A 无指令": sys_prompt,
        "B 左转": sys_prompt + "\n\n**Task**: Walk to the table on your LEFT and face the window.",
        "C 右转": sys_prompt + "\n\n**Task**: Walk to the table on your RIGHT and face the window.",
        "D 直走": sys_prompt + "\n\n**Task**: Walk straight ahead along the path.",
    }

    print("RESULT target body = %r" % body, flush=True)

    for name, sp in conds.items():
        msgs2 = [{"role": "system", "content": sp}] + msgs[1:]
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

    print()
    print("RESULT === 判据 ===", flush=True)
    print("RESULT B 与 C 的 X 不同 => 模型读指令；相同 => 完全忽略", flush=True)


if __name__ == "__main__":
    main()