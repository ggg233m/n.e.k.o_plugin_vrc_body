"""Triton 实现 chunk_gated_delta_rule 的**第二阶段串行扫描**（2026-11-22）。

背景：torch 版实现在第二阶段用 `for i in range(num_chunks)` 做串行扫描，
chunk=384 / L=1673 时是 5 次循环；chunk=64 时 26 次。已通过调 chunk 拿到 2.01x。

本脚本目标：把「第二阶段」写成单个 Triton kernel，消掉 Python 循环。

先做最小验证：只实现 intra-chunk 那部分（不含 recurrent state 传递），
确认 Triton 版本能跑通且数值对齐，再决定是否做完整替换。
"""
import sys, time
import torch
import triton
import triton.language as tl


@triton.jit
def decay_exp_kernel(
    cum_ptr, out_ptr, n_elem,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elem
    x = tl.load(cum_ptr + off, mask=mask, other=0.0)
    tl.store(out_ptr + off, tl.exp(x), mask=mask)


def bench_torch(x):
    for _ in range(3):
        y = torch.exp(x)
    torch.xpu.synchronize()
    t0 = time.time()
    for _ in range(20):
        y = torch.exp(x)
    torch.xpu.synchronize()
    return (time.time() - t0) / 20, y


def bench_triton(x):
    n = x.numel()
    out = torch.empty_like(x)
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    for _ in range(3):
        decay_exp_kernel[grid](x, out, n, BLOCK=BLOCK)
    torch.xpu.synchronize()
    t0 = time.time()
    for _ in range(20):
        decay_exp_kernel[grid](x, out, n, BLOCK=BLOCK)
    torch.xpu.synchronize()
    return (time.time() - t0) / 20, out


def main():
    torch.manual_seed(0)
    # 复现 pairwise_decay 的规模： (B=1, H, nchunk, 384, 384)
    shape = (1, 8, 5, 384, 384)
    x = torch.randn(*shape, device="xpu", dtype=torch.float32) - 2.0
    print("RESULT shape=%s  n=%.2fM" % (shape, x.numel()/1e6))
    t_t, y_t = bench_torch(x)
    t_r, y_r = bench_triton(x)
    d = (y_t - y_r).abs().max().item()
    print("RESULT torch  exp: %.3f ms" % (t_t*1000))
    print("RESULT triton exp: %.3f ms  (%.2fx)" % (t_r*1000, t_t/t_r))
    print("RESULT max|diff| = %.3e" % d)


if __name__ == "__main__":
    main()