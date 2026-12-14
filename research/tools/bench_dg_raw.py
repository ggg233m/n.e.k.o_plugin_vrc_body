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
    from sft_corpus import attach_history, attach_intent, build_messages

    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    TC = "\n\n</think>\n\n"
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_history(samples, 5)
    attach_intent(samples)
    sp = np.load(".tmp/_split_world.npz")
    ev = [int(i) for i in sp["eval"]]
    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer
    base = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager")
    m = PeftModel.from_pretrained(base, ".venv_xpu/runs/sft_Dg/lora").to("xpu")
    m.eval()
    print("RESULT start", flush=True)
    shown = 0
    for i in ev:
        s = samples[i]
        tx = int(AT.to_action_text(s["act"], s["mask"])[1]["mouse_x"])
        if tx == 0:
            continue
        msgs, tgt = build_messages(s, n_history=5)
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
            g = m.generate(**enc, max_new_tokens=24, do_sample=False,
                           eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        txt = tok.decode(g[0, Lx:], skip_special_tokens=False)
        print("RESULT [%4d] target=%s(%+d) intent=%-8s gen=%r" % (
            i, AT.X_LETTER_OF[tx], tx, s.get("intent"), txt[:40]), flush=True)
        shown += 1
        if shown >= 8:
            break


if __name__ == "__main__":
    main()