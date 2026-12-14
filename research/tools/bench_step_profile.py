# -*- coding: utf-8 -*-
"""训练步时间分解（2026-12-02）。

背景：G3 现在 1.5 s/step，seq 2560。反推有效 8.2-10.9 TFLOPS = 峰值 18-24%。
纯 GEMM 前向能到 44-64%，前向+反向 27-49%。差的 20 多个点在哪儿，要分段测。

分段：
  1. processor + 图像预处理（数据侧）
  2. 视觉 encoder 前向（已用 cache，应≈0）
  3. LM 前向
  4. 反向
  5. optimizer step
  6. 各 decoder layer 的耗时分布（找出哪类层最慢）

关键对照：18 个 GatedDeltaNet 层 vs 6 个 Attention 层。
GatedDeltaNet 的核心是 chunk_gated_delta_rule，可能成为瓶颈。
"""
import os
import sys
import time
import functools
from pathlib import Path

sys.path.insert(0, r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\research\tools")

import numpy as np
import torch

MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
DS = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
PACK = r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_clause_pack\answer_key_v3.json"
SPLIT = r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_split_goto_v3.npz"
SEQ = 2560

torch.xpu.set_per_process_memory_fraction(0.90)
dev = "xpu"

from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model
import train_policy_lora as T
from sft_corpus import attach_pitch_delta, attach_history, build_messages
from sft_goto import attach_goto

samples = T.build_index(DS, None)
attach_pitch_delta(samples)
attach_history(samples, 20)
attach_goto(samples, PACK, verbose=False)
sp = np.load(SPLIT)
tr = [int(x) for x in sp["train"]][:8]

proc = AutoProcessor.from_pretrained(MD)
tok = proc.tokenizer

# --- 1) 数据侧计时 ---
t0 = time.time()
texts, imgss = [], []
for i in tr:
    s = samples[i]
    msgs, tgt = build_messages(s, n_history=20, hist_img=3, numeric_dropout=0.5)
    th = (s.get("think") or "").strip()
    full = ("<think>%s</think>\n\n%s" % (th, tgt)) if th else tgt
    fm = msgs[:-1] + [{"role": "assistant", "content": full}]
    txt = proc.apply_chat_template(fm, tokenize=False, add_generation_prompt=False)
    from PIL import Image
    imgs = []
    for m in msgs:
        if m["role"] != "user":
            continue
        c = m["content"]
        if isinstance(c, str):
            continue
        for p in c:
            if p.get("type") == "image":
                imgs.append(Image.open(p["image"]).convert("RGB"))
    texts.append(txt)
    imgss.append(imgs)
t_data = (time.time() - t0) / len(tr)
print("RESULT [data] 模板+图像加载 %.0f ms/条" % (t_data * 1000), flush=True)

t0 = time.time()
enc = proc(text=texts, images=imgss, return_tensors="pt", padding=True)
t_proc = (time.time() - t0) / len(tr)
print("RESULT [proc] processor 编码 %.0f ms/条" % (t_proc * 1000), flush=True)

# 固定长度 pad
ids = enc["input_ids"]
L = ids.shape[1]
print("RESULT [proc] 原始序列长度 %d（target %d）" % (L, SEQ), flush=True)
if SEQ > L:
    nn = SEQ - L
    ids = torch.cat([ids, torch.full((ids.shape[0], nn), tok.pad_token_id or 0, dtype=ids.dtype)], 1)
    am = torch.cat([enc["attention_mask"], torch.zeros((enc["attention_mask"].shape[0], nn),
                                                      dtype=enc["attention_mask"].dtype)], 1)
    enc["input_ids"] = ids
    enc["attention_mask"] = am

# --- 2) 模型 ---
t0 = time.time()
model = AutoModelForImageTextToText.from_pretrained(MD, dtype=torch.bfloat16,
                                                    attn_implementation="eager")
model.to(dev)
print("RESULT [model] 加载 %.1f s" % (time.time() - t0), flush=True)

model.gradient_checkpointing_enable()
model.requires_grad_(False)

lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                  target_modules=["in_proj_qkv", "in_proj_z", "out_proj",
                                  "q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lcfg)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0, foreach=True)
model.train()

lm = model.base_model.model.model.language_model
n_layers = len(lm.layers)
types = [type(l).__name__ for l in lm.layers]
import collections
tc = collections.Counter(types)
print("RESULT [model] %d 层: %s" % (n_layers, dict(tc)), flush=True)

# --- 3) 给每层挂计时 ---
layer_t = {}
orig_fwd = {}
for k in range(n_layers):
    _l = lm.layers[k]
    if hasattr(_l, "_bench_wrapped"):
        continue
    _f = _l.forward
    _k = k
    def _mk(f, kk):
        def _w(*a, **kw):
            t = time.time()
            r = f(*a, **kw)
            torch.xpu.synchronize()
            layer_t[kk] = layer_t.get(kk, 0.0) + (time.time() - t)
            return r
        return _w
    _l.forward = _mk(_f, _k)
    _l._bench_wrapped = True

# --- 4) 分段计时 ---
def one_step(tag):
    t = {}
    torch.xpu.synchronize()
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    torch.xpu.synchronize()
    t["zero"] = time.time() - t0

    inp = {"input_ids": enc["input_ids"].to(dev),
           "attention_mask": enc["attention_mask"].to(dev),
           "labels": enc["input_ids"].to(dev)}
    if "pixel_values" in enc:
        inp["pixel_values"] = enc["pixel_values"].to(dev)
    if "image_grid_thw" in enc:
        inp["image_grid_thw"] = enc["image_grid_thw"].to(dev)

    torch.xpu.synchronize()
    t0 = time.time()
    out = model(**inp)
    loss = out.loss
    torch.xpu.synchronize()
    t["fwd"] = time.time() - t0

    torch.xpu.synchronize()
    t0 = time.time()
    loss.backward()
    torch.xpu.synchronize()
    t["bwd"] = time.time() - t0

    torch.xpu.synchronize()
    t0 = time.time()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    torch.xpu.synchronize()
    t["opt"] = time.time() - t0

    t["total"] = t["zero"] + t["fwd"] + t["bwd"] + t["opt"]
    print("RESULT [%s] zero=%.0f fwd=%.0f bwd=%.0f opt=%.0f total=%.0f ms  loss=%.4f" % (
        tag, t["zero"]*1000, t["fwd"]*1000, t["bwd"]*1000, t["opt"]*1000,
        t["total"]*1000, float(loss)), flush=True)
    return t

# warmup（含 compile / 首次分配）
for w in range(3):
    layer_t.clear()
    one_step("warm%d" % w)

layer_t.clear()
ts = []
for r in range(5):
    ts.append(one_step("run%d" % r))

print()
print("RESULT === 稳态平均（5 次）===")
for k in ("zero", "fwd", "bwd", "opt", "total"):
    v = np.mean([x[k] for x in ts]) * 1000
    print("RESULT   %-6s %7.0f ms  (%.0f%%)" % (k, v, 100*v/np.mean([x["total"] for x in ts])/1000*1000/1000*1000))

print()
print("RESULT === 每类层的耗时（3 次 warmup + 5 次运行累计）===")
att_t = sum(layer_t.get(k, 0.0) for k in range(n_layers) if "Attention" in types[k])
dn_t = sum(layer_t.get(k, 0.0) for k in range(n_layers) if "DeltaNet" in types[k])
print("RESULT   Attention 层（%d 层） 合计 %.0f ms/step  每层 %.1f ms" % (
    types.count("Qwen3_5Attention") if "Qwen3_5Attention" in types else
    sum(1 for x in types if "Attention" in x),
    att_t*1000/8, att_t*1000/8/max(1, sum(1 for x in types if "Attention" in x))))
print("RESULT   DeltaNet 层（%d 层） 合计 %.0f ms/step  每层 %.1f ms" % (
    sum(1 for x in types if "DeltaNet" in x),
    dn_t*1000/8, dn_t*1000/8/max(1, sum(1 for x in types if "DeltaNet" in x))))

print()
print("RESULT === 单层耗时 top 8 ===")
for k, v in sorted(layer_t.items(), key=lambda x: -x[1])[:8]:
    print("RESULT   layer %2d  %-24s %.0f ms/step" % (k, types[k], v*1000/8))
