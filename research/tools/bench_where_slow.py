# -*- coding: utf-8 -*-
"""定位训练慢在哪（2026-12-02）。四个正交实验，都不需要改训练代码。

E1  fp32 代价：torch_chunk_gated_delta_rule 内部把 q/k/v/beta/g 全部 .to(torch.float32)
    （modeling_qwen3_5.py:324-327）。A770 的 XMX 只吃 bf16/fp16/tf32，fp32 matmul
    走 vector FP32 通路，理论吞吐差 8-16 倍。18/24 层是 DeltaNet，如果这块是 fp32，
    就是「有效 TFLOPS 只有 18-24%」的最直接解释。
    测法：单独跑 chunk rule（bf16 输入），对比 (a) 库默认 fp32 路径 (b) 强制 bf16 的等价实现。

E2  chunk_size 扫描：384 是序列 1673 时定的。现在 2560，看 256/384/512/768 哪个快。

E3  graph break：TORCH_LOGS=graph_breaks 跑一次 forward，数 chunk rule 里断了几次。
    functools.partial + Python for 循环 + solve_triangular，几乎必然断。

E4  attn eager vs sdpa：只影响 6 层，但顺手。

输出：每项的毫秒数，最后给占比。
"""
import os, sys, time, functools, json
sys.path.insert(0, r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\research\tools")

import numpy as np
import torch

dev = "xpu"
SEQ = 2560
torch.xpu.set_per_process_memory_fraction(0.90)

from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

# A770 参数
PEAK_BF16 = 39.3 * 2438.0 / 2100.0   # 45.6 TFLOPS @2438MHz
PEAK_FP32 = PEAK_BF16 / 16           # Xe-HPG fp32 vector 通路，相比 XMX 差约 16x


def sync():
    torch.xpu.synchronize()


def bench(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    sync()
    t0 = time.time()
    for _ in range(iters):
        fn()
    sync()
    return (time.time() - t0) / iters


def delta_rule_inputs(chunk_size_for_shape=None):
    """构造 Qwen3.5 DeltaNet 的实际形状。"""
    b = 1
    heads = 16
    kd = 128
    vd = 128
    q = torch.randn(b, SEQ, heads, kd, dtype=torch.bfloat16, device=dev)
    k = torch.randn(b, SEQ, heads, kd, dtype=torch.bfloat16, device=dev)
    v = torch.randn(b, SEQ, heads, vd, dtype=torch.bfloat16, device=dev)
    g = -torch.rand(b, SEQ, heads, dtype=torch.float32, device=dev)
    beta = torch.rand(b, SEQ, heads, dtype=torch.float32, device=dev)
    return q, k, v, g, beta


def flops_delta_rule(chunk):
    """粗算 chunk rule 的 FLOPs（每层每步）。"""
    n_chunks = (SEQ + chunk - 1) // chunk
    heads = 16
    kd = vd = 128
    per_head_chunk = (
        2 * chunk * chunk * kd          # ut_system
        + 2 * chunk * chunk * kd        # intra_chunk_attn
        + 2 * chunk * kd * kd           # k_cumdecay @ state
        + 2 * chunk * kd * kd           # query @ state
        + 2 * kd * chunk * vd           # key^T @ v_new
        + chunk * chunk * kd / 2 * 2    # solve_triangular x2 (前代)
    )
    # 加上 pairwise_decay 的 exp/mask 等逐元素操作，按 3 次近似折算
    elem = 3 * chunk * chunk * heads * n_chunks
    return (per_head_chunk * heads * n_chunks), elem


print("RESULT === E2: chunk_size 扫描（保持库默认 fp32 路径）===", flush=True)
print("RESULT %-10s %-12s %-14s %s" % ("chunk", "ms/layer", "TFLOPS", "占 bf16 峰值"))
for cs in (128, 256, 384, 512, 768, 1024):
    q, k, v, g, beta = delta_rule_inputs()
    fn = functools.partial(mq.torch_chunk_gated_delta_rule, chunk_size=cs)
    ms = bench(lambda: fn(q, k, v, g=g, beta=beta)) * 1000
    f, _ = flops_delta_rule(cs)
    tf = f / (ms / 1000) / 1e12
    print("RESULT %-10d %-12.2f %-14.2f %.1f%%" % (cs, ms, tf, 100 * tf / PEAK_BF16), flush=True)

print()
print("RESULT === E2b: 18 层 DeltaNet 的理论总时间 ===", flush=True)
q, k, v, g, beta = delta_rule_inputs()
for cs in (384, 512, 768):
    fn = functools.partial(mq.torch_chunk_gated_delta_rule, chunk_size=cs)
    ms = bench(lambda: fn(q, k, v, g=g, beta=beta)) * 1000
    # fwd + bwd 约 3x；18 层
    print("RESULT   chunk=%-4d  单层fwd %.1f ms  -> 18层 fwd+bwd ≈ %.0f ms  (占 1500ms 的 %.0f%%)" % (
        cs, ms, ms * 18 * 3, 100 * ms * 18 * 3 / 1500), flush=True)

print()
print("RESULT === E1: fp32 vs bf16（手写等价实现，只测主 matmul 部分）===", flush=True)


def delta_rule_bf16(q, k, v, g, beta, chunk=384, dtype=torch.bfloat16):
    """与库版本同结构，但全程 dtype 可控（库版本强制 fp32）。"""
    b, L, _, kd = k.shape
    vd = v.shape[-1]
    heads = v.shape[-2]
    q = q.transpose(1, 2).to(dtype, memory_format=torch.contiguous_format)
    k = k.transpose(1, 2).to(dtype, memory_format=torch.contiguous_format)
    v = v.transpose(1, 2).to(dtype, memory_format=torch.contiguous_format)
    beta = beta.transpose(1, 2).to(dtype, memory_format=torch.contiguous_format)
    dec = g.transpose(1, 2).to(dtype, memory_format=torch.contiguous_format)
    q = q * (q.shape[-1] ** -0.5)
    pad = (chunk - L % chunk) % chunk
    if pad:
        import torch.nn.functional as F
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        beta, dec = (F.pad(x, (0, pad)) for x in (beta, dec))
    tot = L + pad
    n = tot // chunk
    vb = v * beta.unsqueeze(-1)
    kb = k * beta.unsqueeze(-1)
    q, k, kb, vb = (x.reshape(x.shape[0], x.shape[1], -1, chunk, x.shape[-1]) for x in (q, k, kb, vb))
    dec = dec.reshape(dec.shape[0], dec.shape[1], -1, chunk)
    upper = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu(1)
    cd = dec.cumsum(dim=3)
    pd = (cd.unsqueeze(4) - cd.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    ut = (kb @ k.transpose(-1, -2)) * pd
    ica = (q @ k.transpose(-1, -2)) * pd
    dkb = kb * cd.exp().unsqueeze(-1)
    nv = torch.linalg.solve_triangular(ut, vb, upper=False, unitriangular=True)
    kcd = torch.linalg.solve_triangular(ut, dkb, upper=False, unitriangular=True)
    st = torch.zeros((b, heads, kd, vd), dtype=dtype, device=q.device)
    out = torch.zeros_like(nv)
    q = q * cd.exp().unsqueeze(-1)
    k = k * (cd[..., -1:] - cd).exp().unsqueeze(-1)
    cdec = cd[..., -1].exp()[..., None, None]
    for i in range(n):
        v_new = nv[:, :, i] - kcd[:, :, i] @ st
        out[:, :, i] = q[:, :, i] @ st + ica[:, :, i] @ v_new
        st = st * cdec[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new
    return out


q, k, v, g, beta = delta_rule_inputs()
for dt, nm in ((torch.float32, "fp32(库同款)"), (torch.bfloat16, "bf16")):
    fs = functools.partial(delta_rule_bf16, chunk=384, dtype=dt)
    ms = bench(lambda: fs(q, k, v, g, beta)) * 1000
    f, _ = flops_delta_rule(384)
    tf = f / (ms / 1000) / 1e12
    print("RESULT   %-14s %7.2f ms  %6.2f TFLOPS  (bf16峰值 %.0f%%, fp32峰值 %.0f%%)" % (
        nm, ms, tf, 100 * tf / PEAK_BF16, 100 * tf / PEAK_FP32), flush=True)

print()
print("RESULT === E4: 6 层全注意力 eager vs sdpa（seq 2560, 8 heads, 2 kv, head_dim 256）===", flush=True)


def attn_bench(impl, ms_=1, iters=6):
    from transformers import AutoModelForImageTextToText
    # 只测单层，避免加载整个模型
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    cfg = Qwen3_5TextConfig.from_pretrained(r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3",
                                            subfolder="", **{})
    cfg._attn_implementation = impl
    layer = Qwen3_5Attention(cfg, layer_idx=3).to(dev, dtype=torch.bfloat16)
    x = torch.randn(ms_, SEQ, cfg.hidden_size, dtype=torch.bfloat16, device=dev)
    pe = (torch.randn(ms_, SEQ, cfg.head_dim, dtype=torch.bfloat16, device=dev),
          torch.randn(ms_, SEQ, cfg.head_dim, dtype=torch.bfloat16, device=dev))
    fn = lambda: layer(x, position_embeddings=pe)
    try:
        return bench(fn, iters=iters)
    except Exception as e:
        return -1.0

try:
    for impl in ("eager", "sdpa"):
        t = attn_bench(impl)
        if t > 0:
            print("RESULT   %-8s %8.2f ms/层  -> 6层 fwd+bwd ≈ %.0f ms" % (impl, t*1000, t*1000*6*3), flush=True)
        else:
            print("RESULT   %-8s 失败" % impl, flush=True)
except Exception as e:
    print("RESULT   E4 跳过: %s" % str(e)[:120], flush=True)
