"""compile 后：matmul 效率 vs 整体效率（2026-11-23）。

问题：b=1 显存顶死 15G，无法增 batch。那算力利用率还有余地吗？
关键要分清：
  * **matmul 本身**是否已经高效（M=1*L=1673，其实不小）
  * 低效来自 matmul 慢，还是来自非 matmul 占比高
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
    s = samples[50]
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
    enc = proc(text=[full], images=imgs, return_tensors="pt", padding=True)
    Lx = int(enc["attention_mask"][0].sum())
    bid = tok.encode(body + "<|im_end|>", add_special_tokens=False)
    ans = list(bid)
    while ans and ans[-1] in (198, 201):
        ans.pop()
    nt = len(bid) - len(ans)
    st = Lx - nt - len(ans)
    lab = torch.full_like(enc["input_ids"], -100)
    lab[0, st:st + len(ans)] = torch.tensor(ans, dtype=lab.dtype)
    enc["labels"] = lab
    Ls = enc["input_ids"].shape[1]
    tgtL = ((Ls + 63) // 64) * 64
    n = tgtL - Ls
    if n > 0:
        for kk, fill in (("input_ids", 0), ("attention_mask", 0),
                         ("labels", -100), ("mm_token_type_ids", 0)):
            v = enc.get(kk)
            if v is None or not torch.is_tensor(v) or v.dim() != 2:
                continue
            p = torch.full((v.shape[0], n), fill, dtype=v.dtype, device=v.device)
            enc[kk] = torch.cat([v, p], dim=1)
    enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
    L = enc["input_ids"].shape[1]
    print("RESULT L=%d" % L, flush=True)

    torch.xpu.empty_cache(); gc.collect()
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
    _lm = m.base_model.model.model.language_model
    for i in range(len(_lm.layers)):
        _lm.layers[i] = torch.compile(_lm.layers[i], dynamic=False)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                            lr=5e-4, foreach=True)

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
        opt.step(); opt.zero_grad(set_to_none=True)
    for _ in range(3):
        step()
    torch.xpu.synchronize()
    t0 = time.time()
    for _ in range(3):
        step()
    torch.xpu.synchronize()
    wall = (time.time() - t0) / 3

    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        step()
    torch.xpu.synchronize()

    gemm = other = 0.0
    gn = on = 0
    for e in prof.key_averages():
        d = getattr(e, "self_device_time_total", 0) or 0
        n = getattr(e, "count", 0) or 0
        if d <= 0:
            continue
        k = e.key.lower()
        if any(t in k for t in ("gemm", "mm", "bmm", "addmm", "dot")):
            gemm += d; gn += n
        else:
            other += d; on += n
    tot = gemm + other

    # 纯 matmul 的 FLOPs（用权重反推：fwd+bwd 约 3x fwd）
    fl_matmul = 2575.5e9 * 3 * (L / 1673.0) * 0.72   # 约 72% 的 FLOPs 是 matmul

    print("RESULT wall = %.0f ms" % (wall * 1000), flush=True)
    print("RESULT device 总 = %.0f ms" % (tot / 1000), flush=True)
    print("RESULT   matmul : %6.0f ms  (%.0f%%)  n=%d" % (gemm/1000, 100*gemm/tot, gn), flush=True)
    print("RESULT   其他   : %6.0f ms  (%.0f%%)  n=%d" % (other/1000, 100*other/tot, on), flush=True)
    print()
    print("RESULT matmul 效率 = %.1f TFLOPS（若只算 matmul 时间）" % (fl_matmul/1e12/(gemm/1000)), flush=True)
    print("RESULT 端到端效率  = %.1f TFLOPS" % (fl_matmul/1e12/wall), flush=True)
    print("RESULT 参考：微基准 80.8 TFLOPS，向量单元上限 34.4 TFLOPS", flush=True)


if __name__ == "__main__":
    main()