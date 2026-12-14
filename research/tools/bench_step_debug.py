import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "tools"))


def main():
    import numpy as np, torch, functools
    import torch.nn.functional as F
    from PIL import Image
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model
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
    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer

    # 取一个 target 非零的样本
    idx = None
    for i in range(20000, 23000):
        v = AT.to_action_text(samples[i]["act"], samples[i]["mask"])[1]["mouse_x"]
        if v == 2:
            idx = i
            break
    print("RESULT sample=%d target X=%+d" % (idx, AT.to_action_text(samples[idx]["act"], samples[idx]["mask"])[1]["mouse_x"]), flush=True)

    s = samples[idx]
    msgs, tgt = build_messages(s, n_history=5)
    body = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "")
    head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
    p0 = proc.apply_chat_template(head, tokenize=False, continue_final_message=True, add_generation_prompt=False)
    full = p0 + TC + AT.ACTION_START + body + "<|im_end|>"
    imgs = []
    for mm in msgs:
        if mm["role"] != "user":
            continue
        for part in mm["content"]:
            if part.get("type") == "image":
                imgs.append(Image.open(part["image"]).convert("RGB"))
    enc = proc(text=[full], images=imgs, return_tensors="pt", padding=True)
    Lx = int(enc["attention_mask"][0].sum())
    bid = tok.encode(body + "<|im_end|>", add_special_tokens=False)
    ans = list(bid)
    while ans and ans[-1] in (198, 201):
        ans.pop()
    nt = len(bid) - len(ans)
    st = Lx - nt - len(ans)
    lab = torch.full_like(enc["input_ids"], -100)
    lab[0, st:st+len(ans)] = torch.tensor(ans, dtype=lab.dtype)
    enc["labels"] = lab
    print("RESULT L=%d st=%d len(ans)=%d" % (Lx, st, len(ans)), flush=True)

    m = AutoModelForImageTextToText.from_pretrained(MD, dtype=torch.bfloat16, attn_implementation="eager").to("xpu")
    m.gradient_checkpointing_enable(); m.requires_grad_(False)
    tm = ["in_proj_qkv","in_proj_z","out_proj","q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=tm, task_type="CAUSAL_LM"))
    m.enable_input_require_grads(); m.train()

    enc2 = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
    out = m(**enc2)
    lg = out.logits
    lb = enc2["labels"]
    sh = lg[..., :-1, :].contiguous()
    tl = lb[..., 1:].contiguous()
    fl = F.cross_entropy(sh.view(-1, sh.size(-1)), tl.view(-1), ignore_index=-100, reduction="none").view(tl.shape)
    valid = (tl != -100)
    print("RESULT === 逐 token loss（前 6 个有效位置）===", flush=True)
    n = 0
    for b in range(tl.shape[0]):
        idxs = valid[b].nonzero().squeeze(-1)
        for j in idxs[:6].tolist():
            tgt_tok = tok.decode([int(tl[b, j])])
            print("RESULT   pos=%d loss=%.4f target_token=%r" % (j, float(fl[b, j]), tgt_tok), flush=True)
            n += 1
    w = valid.to(fl.dtype)
    for b in range(tl.shape[0]):
        idxs = valid[b].nonzero().squeeze(-1)
        if idxs.numel() > 0:
            w[b, idxs[:1]] = 8.0
    lx = (fl * w).sum() / w.sum()
    print("RESULT === 汇总 ===", flush=True)
    print("RESULT 总 loss（加权8，分母正确）= %.6f" % float(lx), flush=True)
    print("RESULT w.sum() = %.1f  有效 token = %d" % (float(w.sum()), int(valid.sum())), flush=True)
    xloss = float(fl[b, valid[b].nonzero().squeeze(-1)[0]])
    print("RESULT X 段 loss（未加权）= %.6f" % xloss, flush=True)


if __name__ == "__main__":
    main()