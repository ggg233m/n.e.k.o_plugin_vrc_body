"""视觉缓存 + 增大 batch：能否提升 XMX 利用率（2026-11-23）。

逻辑链：
  * matmul 微基准 M=2048 时 80.8 TFLOPS（XMX 在跑）
  * 训练 b=1 时 M=1，XMX 吃不到 => 只有 8.85 TFLOPS
  * 视觉缓存能省 ~1.5 GB（pixel_values + ViT 中间激活）
  * 若 b=2 能塞下且不慢，M=2 仍太小；关键看 b=4/8

本脚本：视觉缓存 + 梯度检查点，扫描 batch=1/2/4，记录显存与速度。
"""
import sys, functools, time, gc
sys.path.insert(0, "research/tools")


def main():
    import torch
    from PIL import Image
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model
    import train_policy_lora as T
    import action_text as AT
    from sft_corpus import attach_history, build_messages
    from pathlib import Path

    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    TC = "\n\n</think>\n\n"
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_history(samples, 5)
    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer

    def prep(i):
        s = samples[int(i)]
        msgs, tgt = build_messages(s, n_history=5)
        body = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "")
        head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False,
                                      continue_final_message=True,
                                      add_generation_prompt=False)
        full = p0 + TC + AT.ACTION_START + body + "<|im_end|>"
        imgs = []
        for mm in msgs:
            if mm["role"] != "user":
                continue
            for part in mm["content"]:
                if part.get("type") == "image":
                    imgs.append(Image.open(part["image"]).convert("RGB"))
        return full, imgs, body + "<|im_end|>"

    def lp(n, bt):
        bid = tok.encode(bt, add_special_tokens=False)
        a = list(bid)
        while a and a[-1] in (198, 201):
            a.pop()
        nt = len(bid) - len(a)
        st = n - nt - len(a)
        lab = [-100] * n
        if st >= 0 and st + len(a) <= n:
            lab[st:st + len(a)] = a
        return lab

    CACHE = [prep(50 + k) for k in range(8)]

    def make_batch(k, B, bucket=64):
        texts, imgs, tails = [], [], []
        for i in range(k, k + B):
            f, im, bt = CACHE[i % len(CACHE)]
            texts.append(f); imgs.append(im); tails.append(bt)
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        ids, am = enc["input_ids"], enc["attention_mask"]
        lab = torch.full_like(ids, -100)
        for b in range(B):
            Lx = int(am[b].sum())
            lab[b, :Lx] = torch.tensor(lp(Lx, tails[b]), dtype=lab.dtype)
        enc["labels"] = lab
        Ls = ids.shape[1]
        tgt = ((Ls + bucket - 1) // bucket) * bucket
        n = tgt - Ls
        if n > 0:
            for kk, fill in (("input_ids", 0), ("attention_mask", 0),
                             ("labels", -100), ("mm_token_type_ids", 0)):
                v = enc.get(kk)
                if v is None or not torch.is_tensor(v) or v.dim() != 2:
                    continue
                p = torch.full((v.shape[0], n), fill, dtype=v.dtype, device=v.device)
                enc[kk] = torch.cat([v, p], dim=1)
        return {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}

    for B in (1, 2, 4):
        torch.xpu.empty_cache(); gc.collect(); torch.xpu.reset_peak_memory_stats()
        try:
            m = AutoModelForImageTextToText.from_pretrained(
                MD, dtype=torch.bfloat16, attn_implementation="eager").to("xpu")
            m.gradient_checkpointing_enable()
            m.requires_grad_(False)
            tm = ["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj",
                  "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                            bias="none", target_modules=tm,
                                            task_type="CAUSAL_LM"))
            m.enable_input_require_grads()
            m.train()
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                                    lr=5e-4, foreach=True)

            enc = make_batch(0, B)
            L = enc["input_ids"].shape[1]

            # 缓存视觉
            vis = m.base_model.model.model.visual
            with torch.no_grad():
                cv = vis(enc["pixel_values"], grid_thw=enc["image_grid_thw"]).pooler_output.detach().clone()

            class FO:
                def __init__(self, p):
                    self.pooler_output = p
                    self.last_hidden_state = None
            vis.forward = lambda hidden_states=None, grid_thw=None, **kw: FO(cv)
            enc.pop("pixel_values", None)

            def step():
                o = m(**enc); o.loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in m.parameters() if p.requires_grad], 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
            step(); torch.xpu.synchronize()
            torch.xpu.reset_peak_memory_stats()
            for _ in range(2): step()
            torch.xpu.synchronize()
            t0 = time.time()
            for _ in range(3): step()
            torch.xpu.synchronize()
            dt = (time.time() - t0) / 3
            fl = 2575.5e9 * 3 * B * (L / 1673.0)
            print("RESULT B=%d L=%d  step=%.0f ms  %.0f ms/sample  peak=%.2f GB  %.2f TFLOPS"
                  % (B, L, dt * 1000, dt * 1000 / B,
                     torch.xpu.max_memory_allocated() / 1e9, fl / 1e12 / dt), flush=True)
            del m, opt, enc
        except Exception as e:
            print("RESULT B=%d FAIL %s" % (B, str(e)[:90]), flush=True)
        torch.xpu.empty_cache(); gc.collect()


if __name__ == "__main__":
    main()