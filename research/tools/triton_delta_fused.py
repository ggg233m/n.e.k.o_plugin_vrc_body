# -*- coding: utf-8 -*-
"""Triton kernel：融合 chunk_gated_delta_rule 的逐元素链（2026-11-22）。

动机（实测）：训练 step 的 kernel 时间 1654 ms 里，**60.2% 是 12361 次逐元素操作**
（mul/add/sub/exp，平均 80 μs/次）。而 matmul 只占 29.3%。

这些逐元素操作主要来自 delta rule 的这几行：
    pairwise_decay = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(mask, -inf).exp()
    ut_system       = (k_beta @ key^T) * pairwise_decay
    intra_chunk_attn= (query @ key^T) * pairwise_decay
    decayed_k_beta  = k_beta * cum.exp().unsqueeze(-1)

前 3 行里，(a-b)->exp->乘 的链条可以融合成**一次** kernel：
    out[i,j] = A[i,j] * exp(cum[i] - cum[j])   (i>=j)，否则 0

本文件只做**数值等价验证 + 单算子 benchmark**，先确认可行再接入模型。
"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def fused_decay_mul_kernel(
    A_ptr, cum_ptr, out_ptr,
    NC, CH,
    stride_a_n, stride_a_i, stride_a_j,
    stride_c_n, stride_c_i,
    stride_o_n, stride_o_i, stride_o_j,
    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr,
):
    """out[n,i,j] = A[n,i,j] * exp(cum[n,i] - cum[n,j]) 若 i>=j 否则 0。"""
    pid_n = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)

    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mask_i = offs_i < CH
    mask_j = offs_j < CH
    m2 = mask_i[:, None] & mask_j[None, :]

    a_ptr = A_ptr + pid_n * stride_a_n + offs_i[:, None] * stride_a_i + offs_j[None, :] * stride_a_j
    a = tl.load(a_ptr, mask=m2, other=0.0)

    c_i = tl.load(cum_ptr + pid_n * stride_c_n + offs_i * stride_c_i, mask=mask_i, other=0.0)
    c_j = tl.load(cum_ptr + pid_n * stride_c_n + offs_j * stride_c_i, mask=mask_j, other=0.0)

    # exp(cum_i - cum_j)；i<j 时置 0（等价于原实现的 masked_fill(-inf).exp()）
    d = c_i[:, None] - c_j[None, :]
    valid = m2 & (offs_i[:, None] >= offs_j[None, :])
    w = tl.where(valid, tl.exp(tl.minimum(d, 0.0)), 0.0)
    out = a * w

    o_ptr = out_ptr + pid_n * stride_o_n + offs_i[:, None] * stride_o_i + offs_j[None, :] * stride_o_j
    tl.store(o_ptr, out, mask=m2)


def torch_ref(A, cum):
    """参考实现：与 transformers 里那三行等价。"""
    CH = cum.shape[-1]
    up = torch.ones(CH, CH, dtype=torch.bool, device=cum.device).triu(1)
    pd = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(up, float("-inf")).exp()
    return A * pd


def triton_impl(A, cum, BI=64, BJ=64):
    """A: (N, CH, CH)  cum: (N, CH)。"""
    N, CH, _ = A.shape
    out = torch.empty_like(A)
    grid = (N, triton.cdiv(CH, BI), triton.cdiv(CH, BJ))
    fused_decay_mul_kernel[grid](
        A, cum, out, N, CH,
        A.stride(0), A.stride(1), A.stride(2),
        cum.stride(0), cum.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        BLOCK_I=BI, BLOCK_J=BJ,
    )
    return out


def main():
    torch.manual_seed(0)
    N, CH = 16 * 5, 384   # (heads*nchunk, chunk)
    A = torch.randn(N, CH, CH, device="xpu", dtype=torch.float32)
    cum = (-torch.rand(N, CH, device="xpu", dtype=torch.float32).cumsum(-1))

    ref = torch_ref(A, cum)
    got = triton_impl(A, cum)
    d = (ref - got).abs().max().item()
    print("RESULT shape=%s  max|diff| = %.3e" % (tuple(A.shape), d), flush=True)

    for tag, fn in (("torch", lambda: torch_ref(A, cum)), ("triton", lambda: triton_impl(A, cum))):
        fn(); torch.xpu.synchronize()
        t0 = time.time()
        for _ in range(20): fn()
        torch.xpu.synchronize()
        dt = (time.time() - t0) / 20
        print("RESULT %-7s %.3f ms" % (tag, dt * 1000), flush=True)


if __name__ == "__main__":
    main()