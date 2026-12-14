"""硬过拟合复测：当前管线能否「背下」50 条（2026-11-23）。

⚠️ 结构要求：**所有重活都在 main() 里**。
   TORCHINDUCTOR_WORKER_START=spawn 会让子进程重新 import 本模块，
   顶层若有 load model / 读数据，子进程会重复执行并崩溃。

用法: python bench_overfit_now.py <epochs> <n_samples> <out.json>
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

    EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    OUT = sys.argv[3] if len(sys.argv) > 3 else r".tmp\_overfit_report.json"
    BUCKET = 64
    SEED = 7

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
        # ⚠️ 生成必须用**只有 prompt** 的版本（到 <|action_start|> 为止）；
        # 若用 full（含答案）再 generate，等于在答案之后续写，结果无意义。
        prompt_only = p0 + TC + AT.ACTION_START
        imgs = []
        for mm in msgs:
            if mm["role"] != "user":
                continue
            for part in mm["content"]:
                if part.get("type") == "image":
                    imgs.append(Image.open(part["image"]).convert("RGB"))
        return full, imgs, body + "<|im_end|>", body, prompt_only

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

    rng = np.random.default_rng(SEED)
    empt, non = [], []
    for i, s in enumerate(samples):
        aa = np.asarray(s["act"], np.float64)[:2]
        (empt if np.all(np.abs(aa) < 0.1) else non).append(i)
    half = min(N // 2, len(empt), len(non))
    sel = np.concatenate([rng.choice(empt, size=half, replace=False),
                          rng.choice(non, size=half, replace=False)])
    print("RESULT samples=%d (empty=%d nonempty=%d)" % (len(sel), half, half), flush=True)

    CACHE = [prep(i) for i in sel]

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    # 2026-11-23：限制分配器预留。不加时 reserved 涨到 24.99 GB（物理 16.71），
    # 溢出共享内存后 driver 报 UR_RESULT_ERROR_UNKNOWN。fraction=0.9 后稳定 9.36 GB。
    try:
        torch.xpu.set_per_process_memory_fraction(0.9)
        print("RESULT gpu fraction=0.90", flush=True)
    except Exception as _e:
        print("RESULT gpu fraction 设置失败: %s" % str(_e)[:60], flush=True)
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

    # ---- 视觉缓存（ViT 冻结 + 无随机增强，已验证 loss/grad diff=0）----
    USE_VC = "--no-vision-cache" not in sys.argv
    _vis = m.base_model.model.model.visual
    _cvs = []
    t0 = time.time()
    for k in (range(len(CACHE)) if USE_VC else []):
        _f, _im, _bt, _bd, _ = CACHE[k]
        _e = proc(text=[_f], images=[_im], return_tensors="pt", padding=True)
        _e = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in _e.items()}
        with torch.no_grad():
            _cvs.append(_vis(_e["pixel_values"],
                             grid_thw=_e["image_grid_thw"]).pooler_output.detach())
        del _e
    print("RESULT vision cached: %d  (%.0fs)" % (len(_cvs), time.time() - t0), flush=True)

    class _FO:
        __slots__ = ("pooler_output", "last_hidden_state")

        def __init__(self, p):
            self.pooler_output = p
            self.last_hidden_state = None

    _cur_cv = [None]

    def _fake(hidden_states=None, grid_thw=None, **kw):
        return _FO(_cur_cv[0])

    if USE_VC:
        _vis.forward = _fake

    # ---- 编译 24 层（可用 --no-compile 关掉做对照）----
    DO_COMPILE = "--no-compile" not in sys.argv
    _lm = m.base_model.model.model.language_model
    if DO_COMPILE:
        t0 = time.time()
        for i in range(len(_lm.layers)):
            _lm.layers[i] = torch.compile(_lm.layers[i], dynamic=False)
        print("RESULT compiled %d layers  (%.0fs)" % (len(_lm.layers), time.time() - t0), flush=True)
    else:
        print("RESULT compile DISABLED", flush=True)

    def make_batch(k):
        f, im, bt, body, _po = CACHE[k % len(CACHE)]
        enc = proc(text=[f], images=[im], return_tensors="pt", padding=True)
        if USE_VC:
            _cur_cv[0] = _cvs[k % len(CACHE)]
            enc.pop("pixel_values", None)
        Lx = int(enc["attention_mask"][0].sum())
        lab = torch.full_like(enc["input_ids"], -100)
        lab[0, :Lx] = torch.tensor(lp(Lx, bt), dtype=lab.dtype)
        enc["labels"] = lab
        Ls = enc["input_ids"].shape[1]
        # 2026-11-23：**固定单桶 1792**。多桶时每遇新长度 reserved 突增
        # （8.81 -> 14.09 GB），free 掉到 1.69 GB 后原生崩溃 0xC0000005。
        tgt = max(1792, Ls)
        n = tgt - Ls
        if n > 0:
            for kk, fill in (("input_ids", 0), ("attention_mask", 0),
                             ("labels", -100), ("mm_token_type_ids", 0)):
                v = enc.get(kk)
                if v is None or not torch.is_tensor(v) or v.dim() != 2:
                    continue
                p = torch.full((v.shape[0], n), fill, dtype=v.dtype, device=v.device)
                enc[kk] = torch.cat([v, p], dim=1)
        return {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}, lab

    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.0, foreach=True)

    hist = []
    t_all = time.time()
    for ep in range(EPOCHS):
        order = rng.permutation(len(CACHE))
        tot = 0.0
        xloss_sum = 0.0
        xn = 0
        for k in order:
            enc, lab = make_batch(int(k))
            out = m(**enc)
            loss = out.loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += float(loss.detach())
            with torch.no_grad():
                lg = out.logits[0].detach()
                sl = lab[0, 1:].to("xpu")
                idx = (sl != -100).nonzero().squeeze(-1)
                kk = min(5, idx.numel())
                if kk > 0:
                    ii = idx[:kk]
                    lpp = torch.log_softmax(lg[ii, :].float(), -1)
                    xloss_sum += float((-lpp.gather(1, sl[ii].unsqueeze(1))
                                        .squeeze(1)).mean())
                    xn += 1
            del enc, out, loss, lab
        avg = tot / len(order)
        xl = xloss_sum / max(xn, 1)
        # 显存快照（2026-11-23）：driver 在长跑时会 UR_RESULT_ERROR_UNKNOWN，
        # 每 epoch 打印一次以便定位是「缓慢增长」还是「突发」。
        torch.xpu.synchronize()
        _al = torch.xpu.memory_allocated() / 1e9
        _rs = torch.xpu.memory_reserved() / 1e9
        _pk = torch.xpu.max_memory_allocated() / 1e9
        _fr = torch.xpu.mem_get_info()[0] / 1e9
        # 2026-11-23：**epoch 边界清缓存**。实测 reserved 会涨到 24.99 GB
        # （peak 只用 9.40 GB），free 只剩 0.02 GB，然后 driver 报
        # UR_RESULT_ERROR_UNKNOWN。逐 batch 清会 DEVICE_LOST（旧记录），
        # 但 epoch 边界安全。
        # 2026-11-23：**不要在这里 empty_cache()**。实测在 epoch 边界调用后，
        # 下一个 epoch 第一次 backward 就原生崩溃（0xC0000005）。
        # 而 _step_trace.py（不调用 empty_cache）连跑 50 步零崩溃。
        # 之前记录「per-batch empty_cache 会 DEVICE_LOST」也是同一类问题。
        _rs2 = torch.xpu.memory_reserved() / 1e9
        _fr2 = torch.xpu.mem_get_info()[0] / 1e9
        hist.append({"epoch": ep, "loss": avg, "x_loss": xl,
                     "t": time.time() - t_all,
                     "alloc_gb": _al, "reserved_gb": _rs,
                     "peak_gb": _pk, "free_gb": _fr})
        print("RESULT ep%-2d  loss=%.6f  X_loss=%.4f  %.0fs  "
              "alloc=%.2f reserved=%.2f->%.2f peak=%.2f free=%.2f->%.2f GB"
              % (ep, avg, xl, time.time() - t_all, _al, _rs, _rs2, _pk, _fr, _fr2),
              flush=True)
        if avg < 0.01:
            print("RESULT CONVERGED at ep%d" % ep, flush=True)
            break

    # ---- 自由生成 ----
    print()
    print("RESULT === 自由生成（greedy）vs target ===", flush=True)
    m.eval()
    exact = 0
    checked = 0
    report = []
    for k in range(min(8, len(CACHE))):
        f, im, bt, body, po = CACHE[k]
        enc = proc(text=[po], images=[im], return_tensors="pt", padding=True)
        if USE_VC:
            _cur_cv[0] = _cvs[k]
            enc.pop("pixel_values", None)
        Lx = int(enc["attention_mask"][0].sum())
        enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
        with torch.no_grad():
            gen = m.generate(**enc, max_new_tokens=40, do_sample=False,
                             eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        new_ids = gen[0, Lx:]
        txt = tok.decode(new_ids, skip_special_tokens=False)
        ok = (txt.strip() == bt.strip())
        exact += int(ok)
        checked += 1
        print("RESULT [%d] %s" % (k, "MATCH" if ok else "diff"), flush=True)
        print("RESULT    target: %r" % bt, flush=True)
        print("RESULT    gen   : %r" % txt, flush=True)
        report.append({"k": k, "target": bt, "gen": txt, "match": ok})

    print()
    print("RESULT === 汇总 ===", flush=True)
    print("RESULT final_loss   = %.6f" % hist[-1]["loss"], flush=True)
    print("RESULT final_X_loss = %.4f" % hist[-1]["x_loss"], flush=True)
    print("RESULT 完全匹配     = %d/%d" % (exact, checked), flush=True)
    json.dump({"hist": hist, "gen": report, "exact": exact, "checked": checked},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()