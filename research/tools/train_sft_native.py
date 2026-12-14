# -*- coding: utf-8 -*-
"""原生格式 + LoRA SFT（2026-11-21）。

要验证的假设（用户 2026-11-21）：
  GameScaling 的「动作头」其实就是 **LM head 输出动作文本**，没有单独的头。
  现在 LM 冻着、只从隐藏层接一个小读出 => 没用上它在游戏里学到的操控能力。
  这可能是「视觉在 ω 上 0/5 全输」的真正原因。

做法：把标签转成**官方原生 200ms 动作块文本**（见 action_text.py），
直接在 LM 上做 SFT（只训 LoRA + lm_head），loss 只算动作 token。

与现有读出的关键差异：
  * 输出走 **lm_head 词表**（离散 token），不是外挂 Linear(1024->36)
  * prompt 是**自定义卡 + 原生动作格式要求**（不是 GameScaling 的完整游戏 system prompt）
  * 动作块 **200ms**（vs 我们的 1.2s），与部署的执行长度一致

⚠️ 已知偏离（用户已记录，属第一版有意简化）：
  * 历史帧 0 轮（官方 5 轮）—— 分布偏移，后续对照 1-2 轮
  * pitch（Mouse Y）固定 0
  * system prompt 非官方完整版（没有游戏规则/键位表）

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\train_sft_native.py \\
        --epochs 2 --out .venv_xpu\\runs\\sft_native
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import action_text as AT

# 2026-11-22：语料构造迁到 sft_corpus / sft_card 模块。
#   卡片 = [self] vz / omega / heading(8方位) / pitch(3档)
#   messages = 5 帧历史(图+动作) + 当前帧
#   system prompt 含 Game Rules / Keys / Format / Telemetry 四节
from sft_corpus import attach_history, build_messages, build_system
from sft_card import build_card


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos")
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--out", default=r".venv_xpu\runs\sft_native")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--prefill-action-start", action="store_true",
                    help="预填 <|action_start|>（6 个普通 token，小数据下学不会），"
                         "让模型只学生成 X Y Z ; k... 与 <|action_end|>")
    ap.add_argument("--empty-cache-every", type=int, default=20,
                    help="每 N 批检查一次显存，超过 75%% 才 empty_cache（逐批调用会 DEVICE_LOST）")
    ap.add_argument("--balance", action="store_true", default=True,
                    help="按「空/非空动作」分层采样，各占一半（默认开）。"
                         "训练集 63%% 是空动作，不平衡会让模型只会输出 0")
    ap.add_argument("--no-balance", dest="balance", action="store_false")
    ap.add_argument("--grad-ckpt", action="store_true", default=True,
                    help="梯度检查点。5 帧历史下把峰值显存从 16.9 GB 降到 7.8 GB，"
                         "且因不再溢出共享显存而更快（默认开）")
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--n-history", type=int, default=5,
                    help="每样本的历史帧数（0=纯单帧）。默认 5，对齐官方 harness")
    ap.add_argument("--card-dropout", type=float, default=0.0,
                    help="随机把卡片的 [self] 整段换成 (no telemetry) 的概率，逼模型用视觉")
    ap.add_argument("--dry-run", action="store_true", help="只构造样本、不训练")
    a = ap.parse_args(argv)

    import train_policy_lora as T
    from probe_s1_baselines import load_world_map, make_folds

    ds = Path(a.dataset)
    t0 = time.time()
    samples = T.build_index(ds, None)
    worlds = np.array([load_world_map(ds).get(s["sid"], s["sid"]) for s in samples])
    folds = make_folds(worlds, 5, a.fold_seed)
    tw = folds[0]
    te_idx = np.where(np.isin(worlds, tw))[0]
    tr_idx = np.where(~np.isin(worlds, tw))[0]
    rng = np.random.default_rng(a.fold_seed)
    # 2026-11-21：**平衡采样**（默认开）。
    # 实测训练集 63.1% 是空动作（vz≈0 且无转向），若按自然分布采样，
    # 模型学会「一直输出 0 0 0 ; ; ; ; ; ;」就能拿到 63% 的正确率、loss 很低，
    # 但剩下 37% 全错 —— 与之前 ω 双峰问题的同一病根。
    # 这里按「空 / 非空」分层抽，各占一半，让梯度真正看到非空样本。
    if a.balance:
        def is_empty(i):
            s0 = samples[int(i)]
            aa = np.asarray(s0["act"], np.float64)[:2]
            return bool(np.all(np.abs(aa) < 0.1))
        empt = [i for i in tr_idx if is_empty(i)]
        nonempt = [i for i in tr_idx if not is_empty(i)]
        print("[balance] empty=%d nonempty=%d (natural %.1f%% empty)"
              % (len(empt), len(nonempt), 100 * len(empt) / max(len(tr_idx), 1)), flush=True)
        half = min(a.n_train // 2, len(empt), len(nonempt))
        tr_sel = np.concatenate([rng.choice(empt, size=half, replace=False),
                                 rng.choice(nonempt, size=half, replace=False)])
        rng.shuffle(tr_sel)
    else:
        tr_sel = rng.choice(tr_idx, size=min(a.n_train, len(tr_idx)), replace=False)
    te_sel = rng.choice(te_idx, size=min(a.n_eval, len(te_idx)), replace=False)
    print("[data] load %.1fs  train=%d eval=%d  test worlds=%s"
          % (time.time() - t0, len(tr_sel), len(te_sel), list(tw)), flush=True)

    print("[sample] 构造 3 条示例：")
    for i in tr_sel[:3]:
        msgs, tgt = build_messages(samples[i])
        print("   user=%r" % msgs[1]["content"][0]["text"][:80])
        print("   target=%r" % tgt)

    if a.dry_run:
        print("[dry-run] 不训练")
        return

    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model
    from PIL import Image

    proc = AutoProcessor.from_pretrained(a.model)
    # 2026-11-22 显存权衡：
    #   fp32 训练会把 15.6 GB 专用显存打满并溢出到共享显存（实测 Compute 仅 29%、3.5s/step）；
    #   **训练走的是 prefill 路径（一次完整前向），不受 sdpa bf16 decode bug 影响**
    #   （实测训练 loss 在 sdpa/eager 下只差 0.007）。
    #   所以训练用 bf16 + eager（安全），**评估用 fp32 + eager**（数字可信）。
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(a.device)

    # 2026-11-22：**梯度检查点**。5 帧历史把序列从 636 顶到 1673，
    # eager 下激活占满显存（实测无检查点 16.87 GB，b=2 即 OOM）。
    # 开检查点后：7.75 GB（省 54%），而且**更快**（5890 -> 4006 ms/step），
    # 因为不再溢出到共享显存。b=4 仍会 DEVICE_LOST，b=1 是安全余量最大的一档。
    print("  [dbg] grad_ckpt=%s" % a.grad_ckpt, flush=True)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
    # 验证是否真的生效
    _ck_on = getattr(model, "is_gradient_checkpointing", None)
    print("  [dbg] is_gradient_checkpointing=%s" % _ck_on, flush=True)
    _lm = model.model.language_model if hasattr(model, "model") else None
    print("  [dbg] lm._attn_implementation=%s" % getattr(getattr(_lm, "config", None), "_attn_implementation", "?"), flush=True)
    print("  [dbg] inner._attn_implementation=%s" % getattr(getattr(getattr(model, "base_model", None), "model", None), "_attn_implementation", "?"), flush=True)
    print("  [dbg] peft_config=%s" % (getattr(model, "peft_config", {}) or {}).keys(), flush=True)
    model.requires_grad_(False)
    # 只给 LM 挂 LoRA（视觉塔冻着）：这是「用上游戏操控能力」的关键通路
    tgt_mods = ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=a.lora_r * 2, lora_dropout=0.05, bias="none",
        target_modules=tgt_mods, task_type="CAUSAL_LM"))
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if a.grad_ckpt:
        # 检查点要求输入带 requires_grad，否则整条链路无梯度
        model.enable_input_require_grads()
    print("[model] 可训练参数 %d (LoRA r=%d)" % (n_train_p, a.lora_r), flush=True)

    tok = proc.tokenizer
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=0.0)

    IM_END = tok.encode("<|im_end|>", add_special_tokens=False)   # [248046]

    def label_positions(n_total, body_text):
        """在 **processor 展开后的序列** 上定位答案段（2026-11-21 重写）。

        ⚠️ 关键 bug（旧实现）：`proc(text=..., images=...)` 会把 1 个 `<|image_pad|>`
        展开成 **112 个**，序列比 `tok.encode(full)` 长 111。旧代码用后者的长度去贴
        前者的位置 => **整体错位 111 token**。后果：训练 loss 能降到 0.13（学会错位模式），
        但推理完全对不上 —— 实测连**训练集**复现率都是 0/10。

        正确做法：答案里没有图像，所以它的 token 展开长度 == 纯文本 token 长度；
        从**序列末尾**倒推即可：start = n_total - n_tail - n_ans。
        """
        # 只要「动作体」本身（不含 <|im_end|> / 换行）。
        body_ids = tok.encode(body_text, add_special_tokens=False)
        ans = list(body_ids)
        while ans and ans[-1] in (198, 201, IM_END[0]):
            ans.pop()
        n_ans = len(ans)
        # ⚠️ 2026-11-21 修：**不要**手工推算尾部长度。
        # 早先按 `n_tail = (len(tail_ids)-n_ans) + 1` 算，多加了 1，
        # 导致 start 落在 `<|action_start|>` 的最后一个字符 `>` 上（307 而非 308），
        # label 整体左移 1：模型学成「预测空格」，实测推理 top1 从 base 的 "'0'"(23.2)
        # 退化为 LoRA 的 "' '"(20.0)——SFT 把模型训坏了。
        # 正确做法：**从序列末尾逐位对齐**，即答案段紧贴 index n_total-1 的结尾，
        # 扣掉尾部被剥掉的 token 数即可。
        n_tail = len(body_ids) - n_ans
        start = n_total - n_tail - n_ans
        lab = [-100] * n_total
        if start >= 0 and start + n_ans <= n_total:
            lab[start:start + n_ans] = ans
        return lab

    # 2026-11-21：可选的「预填 action_start」。
    # <|action_start|> 是 **6 个普通 token** 的序列（实测 [27,91,1265,4747]...），
    # 400 样本下模型学不会（生成出 "|action|action|action..."）。
    # 预填后模型只需学 "X Y Z ; k...<|action_end|>"，学习难度显著降低。
    # 与官方一致：GameScaling 客户端也预填（NO_THINK_PREFILL / THINK_PREFILL）。
    PREFILL = (AT.ACTION_START if a.prefill_action_start else "")

    # ---- 预处理缓存（2026-11-21）----
    # 实测 GPU Compute 只有 31~40%，瓶颈是 CPU 串行做「模板渲染 + 分词 + 图像解码」。
    # 这些对每个样本都是**确定的一次性工作**，训练前算好即可。
    # 注意：proc(text=..., images=...) 的视觉 tokenize 仍每批做（它依赖 pad 后的形状），
    # 但最贵的 PIL 解码 + resize 已提前完成。
    # 2026-11-21 修（关键 infra bug）：**手工拼接尾部**，不用模板渲染 assistant 内容。
    # 两个坑：
    #   1. `apply_chat_template(continue_final_message=True)` 会 **strip 尾随空白**，
    #      导致 "<think>\n\n</think>\n\n" 变成 "<think>\n\n</think>"；
    #   2. 若整段 assistant 内容交给模板，纯 prefill 会被渲染成
    #      "<|action_start|><|im_end|>" —— 等于教模型「到这里立即结束」。
    # 正确做法：只渲染到 `<think>` 为止，其余（think 闭合 + action_start + 动作体）手工拼。
    THINK_CLOSE = "\n\n</think>\n\n"

    def prepare(i):
        """-> (full_text, [PIL images...], label_tail)。

        2026-11-22：支持 N 帧历史。images 顺序 = 历史正序 + 当前帧，
        与 messages 里 <image> 占位符的出现顺序一致。
        """
        s = samples[i]
        msgs, tgt = build_messages(s, n_history=a.n_history,
                                   card_dropout=a.card_dropout)
        body = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "")

        # 历史轮全部原样交给模板（它们本来就是完整 user/assistant 对）；
        # 只把**最后一个** assistant 换成 "<think>"，其余手工拼。
        msgs_head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(
            msgs_head, tokenize=False, continue_final_message=True,
            add_generation_prompt=False)
        pre = p0 + THINK_CLOSE + AT.ACTION_START
        full = pre + body + "<|im_end|>"

        # 按出现顺序收集图像：历史帧（正序）+ 当前帧
        images = []
        for m in msgs:
            if m["role"] != "user":
                continue
            for part in m["content"]:
                if part.get("type") == "image":
                    images.append(Image.open(part["image"]).convert("RGB"))
        return full, images, body + "<|im_end|>"

    # 2026-11-22：先挂 5 帧历史（只在**被选中的样本**上算，省内存）
    if a.n_history > 0:
        # ⚠️ 2026-11-22：必须在**全部样本**上算历史，因为一个样本的历史帧可能
        # 落在另一个 sid 的尾部；只对 tr_sel 算会缺帧。但为了省时间，
        # 这里先按完整列表算一次（实测 23068 个样本约 20 s、纯 CPU，不占显存）。
        _st = attach_history(samples, a.n_history)
        print("[hist] attached  n_history=%d  %s" % (a.n_history, _st), flush=True)

    print("[prep] 预处理 %d 个训练样本..." % len(tr_sel), flush=True)
    t_prep = time.time()
    print("  [prep-dbg] before: alloc=%.2f GB" % (torch.xpu.memory_allocated()/1e9), flush=True)
    CACHE = [prepare(int(i)) for i in tr_sel]
    print("  [prep-dbg] after: alloc=%.2f GB peak=%.2f GB"
          % (torch.xpu.memory_allocated()/1e9, torch.xpu.max_memory_allocated()/1e9), flush=True)
    print("[prep] done %.0fs (%.2fs/sample)" % (time.time() - t_prep,
                                                (time.time() - t_prep) / max(len(tr_sel), 1)), flush=True)
    pos_of = {int(sid): k for k, sid in enumerate(tr_sel)}

    def make_batch(idxs):
        """把一个 batch 的样本编码成 (inputs, labels)。labels 只在动作 token 上有效。"""
        texts, imgs, labs = [], [], []
        for i in idxs:
            full, img_list, bodytail = CACHE[pos_of[int(i)]]
            texts.append(full)
            imgs.append(img_list)      # 每个样本是一**组**图（历史 + 当前）
            labs.append(bodytail)
        # proc 接受 images=[ [img1..imgN], [img1..imgN] ] 的嵌套列表，
        # 按每个样本内 <image> 占位符出现顺序展开。
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        ids = enc["input_ids"]
        am = enc["attention_mask"]
        lab = torch.full_like(ids, -100)
        for b, bodytail in enumerate(labs):
            # right padding：有效 token 从 0 开始，长度 = attention_mask 求和
            L = int(am[b].sum())
            lb = label_positions(L, bodytail)
            lab[b, :L] = torch.tensor(lb, dtype=lab.dtype)
        enc["labels"] = lab
        return {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}

    step = 0
    for ep in range(a.epochs):
        order = rng.permutation(tr_sel)
        acc_loss = 0.0
        nb = 0
        for s0 in range(0, len(order), a.batch):
            bidx = order[s0:s0 + a.batch]
            # 2026-11-22：原来写死 `< 2`，导致 batch=1 时所有批次被跳过（0 batches / loss=0）。
            # 5 帧历史 + 梯度检查点下 b=1 才是安全配置，这里改成按实际 batch 比较。
            if len(bidx) < 1:
                continue
            try:
                enc = make_batch(bidx)
            except Exception as e:
                print("  [skip batch] %s" % e, flush=True)
                continue
            _m0 = torch.xpu.memory_allocated() / 1e9
            if nb < 2:
                for _k, _v in enc.items():
                    if torch.is_tensor(_v):
                        print("  [enc] %-20s %s %s" % (_k, tuple(_v.shape), _v.dtype), flush=True)
            out = model(**enc)
            _m1 = torch.xpu.memory_allocated() / 1e9
            _pk1 = torch.xpu.max_memory_allocated() / 1e9
            loss = out.loss
            if nb < 3:
                print("  [dbg] after fwd: alloc %.2f -> %.2f  peak=%.2f GB"
                      % (_m0, _m1, _pk1), flush=True)
            if loss is None or not torch.isfinite(loss):
                continue
            _loss_val = float(loss)
            opt.zero_grad(set_to_none=True)
            # 2026-11-22：先释放 out（含完整 logits (1,1673,248320)=0.83 GB fp32 时 1.66 GB），
            # 再 backward。否则 logits 与反向图同时驻留，峰值会翻倍。
            _logits_ref = out.logits
            del _logits_ref
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            # 2026-11-21：**不要逐批 empty_cache()**。
            # 实测逐批调用直接 UR_RESULT_ERROR_DEVICE_LOST（设备丢失），
            # 比 OOM 更糟：Level-Zero 的分配/释放对高频调用异常脆弱
            # （项目文档《CPU派发开销剖析》§13.1 也记了 V2 适配器的同类问题）。
            # 正确做法是**按需**清理：只在实际接近上限时释放一次。
            if (nb % a.empty_cache_every == 0) and hasattr(torch, "xpu"):
                try:
                    _used = torch.xpu.memory_allocated()
                    _total = torch.xpu.get_device_properties(0).total_memory
                    if _used > 0.75 * _total:
                        torch.xpu.empty_cache()
                except Exception:
                    pass
            # 2026-11-22：显式释放本批的编码结果与计算图。
            # 串行 b=1 时上一批的 enc 会一直活到下一次赋值，累积成显存泄漏。
            del enc, out, loss
            acc_loss += float(_loss_val)
            nb += 1
            step += 1
            if nb <= 5 or nb % 10 == 0:
                print("  [mem] step%d alloc=%.2f res=%.2f peak_alloc=%.2f"
                      % (nb, torch.xpu.memory_allocated() / 1e9,
                         torch.xpu.memory_reserved() / 1e9,
                         torch.xpu.max_memory_allocated() / 1e9), flush=True)
                print("  ep%d step%d loss=%.4f elapsed=%.0fs"
                      % (ep, nb, acc_loss / nb, time.time() - t0), flush=True)
        print("[ep%d] mean loss = %.4f  (%d batches)" % (ep, acc_loss / max(nb, 1), nb), flush=True)
        # 每个 epoch 存一次：中途 kill 也不会白跑
        _out_ep = Path(a.out) / "lora"
        _out_ep.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(_out_ep))
        print("  [ckpt] saved -> %s" % _out_ep, flush=True)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(Path(a.out) / "lora"))
    (Path(a.out) / "config.json").write_text(json.dumps(dict(
        epochs=a.epochs, lr=a.lr, lora_r=a.lora_r, batch=a.batch,
        n_train=int(len(tr_sel)), test_worlds=list(tw), fold_seed=a.fold_seed,
        chunk="200ms native", yaw_full=AT.YAW_FULL_RAD, vz_full=AT.VZ_FULL,
        camera_pitch="fixed 0 (TODO)", history_turns=0), ensure_ascii=False, indent=1),
        encoding="utf-8")
    print("[done] %s" % (Path(a.out) / "lora"))


if __name__ == "__main__":
    main()