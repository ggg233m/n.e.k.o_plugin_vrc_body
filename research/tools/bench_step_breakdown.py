"""定位当前训练步的时间构成（2026-11-25）。

已知：0.9 s/step、GPU compute 74.6%、profile wall 757 / device 658 / matmul 330。
本脚本分段计时：数据准备（proc+图像）、forward、backward、optimizer。
"""
import sys, time, functools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "tools"))


def main():
    import numpy as np, torch
    from PIL import Image
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model
    import train_policy_lora as T
    import action_text as AT
    from sft_corpus import attach_history, attach_intent, attach_pitch_delta, build_messages

    torch.xpu.set_per_process_memory_fraction(0.95)
    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    TC = "\n\n</think>\n\n"
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_pitch_delta(samples)
    attach_history(samples, 5)
    attach_intent(samples)
    sp = np.load(".tmp/_split_world.npz")
    tr = [int(i) for i in sp["train"]][:8]
    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer

    def prep(i):
        s = samples[i]
        msgs, tgt = build_messages(s, n_history=5)
        body = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "")
        head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False, continue_final_message=True, add_generation_prompt=False)
        imgs = []
        for mm in msgs:
            if mm["role"] != "user": continue
            for part in mm["content"]:
                if part.get("type") == "image": imgs.append(Image.open(part["image"]).convert("RGB"))
        return p0 + TC + AT.ACTION_HEAD, imgs, body + "<|im_end|>"
    C = [prep(i) for i in tr]
    print("RESULT 预处理完成", flush=True)

    # --- 分析 A：proc 调用耗时（含图像预处理）---
    t0 = time.time()
    for _ in range(5):
        enc = proc(text=[C[0][0]], images=[C[0][1]], return_tensors="pt", padding=True)
    ta = (time.time() - t0) / 5
    print("RESULT A) proc(1 样本 6 图) 耗时 = %.1f ms" % (ta*1000), flush=True)

    # --- 分析 B：只文本（无图）---
    t0 = time.time()
    for _ in range(5):
        _ = proc(text=[C[0][0]], return_tensors="pt", padding=True)
    tb = (time.time() - t0) / 5
    print("RESULT B) proc 仅文本 耗时 = %.1f ms" % (tb*1000), flush=True)
    print("RESULT    => 图像预处理占 %.1f ms/样本" % ((ta-tb)*1000), flush=True)

    # --- 模型 ---
    base = AutoModelForImageTextToText.from_pretrained(MD, dtype=torch.bfloat16, attn_implementation="eager").to("xpu")
    base.gradient_checkpointing_enable(); base.requires_grad_(False)
    tm = ["in_proj_qkv","in_proj_z","out_proj","q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    m = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=tm, task_type="CAUSAL_LM"))
    m.enable_input_require_grads(); m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, foreach=True)

    def mk(i):
        txt, imgs, bt = C[i]
        enc = proc(text=[txt], images=[imgs], return_tensors="pt", padding=True)
        Lx = int(enc["attention_mask"][0].sum())
        lab = torch.full_like(enc["input_ids"], -100)
        bid = [tok.encode(AT.ACTION_START[-1], add_special_tokens=False)[0]] + tok.encode(bt, add_special_tokens=False)
        st = Lx - len(bid)
        lab[0, st:st+len(bid)] = torch.tensor(bid, dtype=lab.dtype)
        enc["labels"] = lab
        return {k: (v.to("xpu") if torch.is_tensor(v) else v) for k, v in enc.items()}

    # warmup
    e = mk(0)
    o = m(**e); o.loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.xpu.synchronize()

    # 分段计时（10 次平均）
    t_prep = t_fwd = t_bwd = t_opt = 0.0
    N = 10
    for k in range(N):
        torch.xpu.synchronize(); a = time.time()
        e = mk(k % len(C))
        torch.xpu.synchronize(); b = time.time()
        o = m(**e)
        torch.xpu.synchronize(); c = time.time()
        o.loss.backward()
        torch.xpu.synchronize(); d = time.time()
        opt.step(); opt.zero_grad(set_to_none=True)
        torch.xpu.synchronize(); f = time.time()
        t_prep += b-a; t_fwd += c-b; t_bwd += d-c; t_opt += f-d
    print()
    print("RESULT === 分段耗时（%d 次平均，batch=1）===" % N)
    print("RESULT   数据准备(proc+6图) = %6.1f ms  (%.0f%%)" % (t_prep/N*1000, 100*t_prep/(t_prep+t_fwd+t_bwd+t_opt)))
    print("RESULT   forward           = %6.1f ms  (%.0f%%)" % (t_fwd/N*1000, 100*t_fwd/(t_prep+t_fwd+t_bwd+t_opt)))
    print("RESULT   backward          = %6.1f ms  (%.0f%%)" % (t_bwd/N*1000, 100*t_bwd/(t_prep+t_fwd+t_bwd+t_opt)))
    print("RESULT   optimizer         = %6.1f ms  (%.0f%%)" % (t_opt/N*1000, 100*t_opt/(t_prep+t_fwd+t_bwd+t_opt)))
    tot = (t_prep+t_fwd+t_bwd+t_opt)/N*1000
    print("RESULT   合计              = %6.1f ms" % tot)

    print()
    print("RESULT === 若去掉图像预处理（只用文本占位）===")
    print("RESULT   可省 %.1f ms/步 = %.0f%%" % (
        (ta-tb)*1000, 100*(ta-tb)*1000/tot))


if __name__ == "__main__":
    main()