"""loss 曲线验证：eager vs 分桶+compile（2026-11-23）。

⚠️ 结构要求：**所有重活都必须在 main() 里**。
   因为 TORCHINDUCTOR_WORKER_START=spawn 会让子进程重新 import 本模块；
   顶层若有 load model / 读数据，子进程会重复执行并 OOM 崩溃。

用法: python bench_loss_curve.py eager|compile <out.json> <steps>
"""
import sys, json, time, gc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    import numpy as np
    import torch
    from PIL import Image
    import functools
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model
    import train_policy_lora as T
    import action_text as AT
    from sft_corpus import attach_history, build_messages

    MODE = sys.argv[1] if len(sys.argv) > 1 else "eager"
    OUT = sys.argv[2] if len(sys.argv) > 2 else ".tmp\_curve_%s.json" % MODE
    STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    SEED = 1234
    BUCKET = 64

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

    rng0 = np.random.default_rng(SEED)
    empt, non = [], []
    for i, s in enumerate(samples):
        aa = np.asarray(s["act"], np.float64)[:2]
        (empt if np.all(np.abs(aa) < 0.1) else non).append(i)
    half = min(25, len(empt), len(non))
    sel = np.concatenate([rng0.choice(empt, size=half, replace=False),
                          rng0.choice(non, size=half, replace=False)])
    print("RESULT [%s] samples=%d" % (MODE, len(sel)), flush=True)

    CACHE = [prep(i) for i in sel]

    def make_batch(k):
        f, im, bt = CACHE[k % len(CACHE)]
        enc = proc(text=[f], images=[im], return_tensors="pt", padding=True)
        Lx = int(enc["attention_mask"][0].sum())
        lab = torch.full_like(enc["input_ids"], -100)
        lab[0, :Lx] = torch.tensor(lp(Lx, bt), dtype=lab.dtype)
        enc["labels"] = lab
        Ls = enc["input_ids"].shape[1]
        tgt = ((Ls + BUCKET - 1) // BUCKET) * BUCKET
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

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.xpu.empty_cache()
    gc.collect()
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

    if MODE == "compile":
        _lm = m.base_model.model.model.language_model
        for i in range(len(_lm.layers)):
            _lm.layers[i] = torch.compile(_lm.layers[i], dynamic=False)
        print("RESULT [compile] wrapped %d layers" % len(_lm.layers), flush=True)

    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.0, foreach=True)

    order = (np.random.default_rng(SEED + 1).permutation(STEPS) % len(CACHE)).astype(int)

    losses = []
    t_all = time.time()
    for step in range(STEPS):
        enc = make_batch(int(order[step]))
        out = m(**enc)
        loss = out.loss
        lv = float(loss.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(lv)
        del enc, out, loss
        if (step + 1) % 25 == 0:
            el = time.time() - t_all
            print("RESULT [%s] step%d  loss=%.5f  %.0fs  (%.2f s/step)"
                  % (MODE, step + 1, float(np.mean(losses[-25:])), el,
                     el / (step + 1)), flush=True)

    json.dump({"mode": MODE, "steps": STEPS, "losses": losses, "seed": SEED},
              open(OUT, "w", encoding="utf-8"))
    print("RESULT [%s] DONE  final=%.5f  mean_last50=%.5f  saved=%s"
          % (MODE, losses[-1], float(np.mean(losses[-50:])), OUT), flush=True)


if __name__ == "__main__":
    main()