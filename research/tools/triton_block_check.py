import sys, time
import torch
import triton
import triton.language as tl

@triton.jit
def k1(
    q_ptr, k_ptr, kb_ptr, cum_ptr, ut_ptr, ia_ptr,
    CS, s_n, s_i, s_j,
    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr, BLOCK_K: tl.constexpr,
    DK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    oi = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    oj = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mi = oi < CS
    mj = oj < CS
    m2 = mi[:, None] & mj[None, :]
    base = pid_n * s_n
    acc_q = tl.zeros((BLOCK_I, BLOCK_J), dtype=tl.float32)
    acc_k = tl.zeros((BLOCK_I, BLOCK_J), dtype=tl.float32)
    # DK 是编译期常量，range 边界必须是 constexpr
    for kk in tl.static_range(0, DK, BLOCK_K):  # DK 必须是 constexpr
        ok = kk + tl.arange(0, BLOCK_K)
        off_ik = base + oi[:, None] * s_i + ok[None, :] * s_j
        off_jk = base + oj[:, None] * s_i + ok[None, :] * s_j
        qi = tl.load(q_ptr + off_ik, mask=mi[:, None], other=0.0)
        ki = tl.load(kb_ptr + off_ik, mask=mi[:, None], other=0.0)
        kj = tl.load(k_ptr + off_jk, mask=mj[:, None], other=0.0)
        kjt = tl.trans(kj)
        acc_q += tl.dot(qi, kjt, input_precision="ieee")
        acc_k += tl.dot(ki, kjt, input_precision="ieee")
    cbase = pid_n * CS
    ci = tl.load(cum_ptr + cbase + oi, mask=mi, other=0.0)
    cj = tl.load(cum_ptr + cbase + oj, mask=mj, other=0.0)
    valid = m2 & (oi[:, None] >= oj[None, :])
    pd = tl.where(valid, tl.exp(tl.minimum(ci[:, None] - cj[None, :], 0.0)), 0.0)
    off2 = base + oi[:, None] * s_i + oj[None, :] * s_j
    tl.store(ut_ptr + off2, acc_k * pd, mask=m2)
    tl.store(ia_ptr + off2, acc_q * pd, mask=m2)


def ref(q, k, kb, cum, CS):
    up = torch.ones(CS, CS, dtype=torch.bool, device=q.device).triu(1)
    pd = (cum[:, :, None] - cum[:, None, :]).masked_fill(up, float("-inf")).exp()
    return (kb @ k.transpose(-1, -2)) * pd, (q @ k.transpose(-1, -2)) * pd


def main():
    torch.manual_seed(0)
    N, CS, DK = 1, 384, 128
    BI = BJ = BK = 64
    q = torch.randn(N, CS, DK, device="xpu", dtype=torch.float32)
    k = torch.randn(N, CS, DK, device="xpu", dtype=torch.float32)
    kb = torch.randn(N, CS, DK, device="xpu", dtype=torch.float32)
    cum = (-torch.rand(N, CS, device="xpu", dtype=torch.float32).cumsum(-1))
    ut = torch.zeros(N, CS, CS, device="xpu", dtype=torch.float32)
    ia = torch.zeros_like(ut)
    # 只跑一个 program 验证 (0,0) 块
    grid = (1, 1, 1)
    k1[grid](q, k, kb, cum, ut, ia, CS,
             q.stride(0), q.stride(1), q.stride(2),
             BLOCK_I=BI, BLOCK_J=BJ, BLOCK_K=BK, DK=DK)
    torch.xpu.synchronize()
    r_ut, r_ia = ref(q, k, kb, cum, CS)
    d_ut = (r_ut[:, :64, :64] - ut[:, :64, :64]).abs().max().item()
    d_ia = (r_ia[:, :64, :64] - ia[:, :64, :64]).abs().max().item()
    print("RESULT single program (0,0) block:  ut diff=%.3e  ia diff=%.3e" % (d_ut, d_ia), flush=True)

    # 全 grid
    ut2 = torch.zeros_like(ut); ia2 = torch.zeros_like(ia)
    grid2 = (N, triton.cdiv(CS, BI), triton.cdiv(CS, BJ))
    k1[grid2](q, k, kb, cum, ut2, ia2, CS,
              q.stride(0), q.stride(1), q.stride(2),
              BLOCK_I=BI, BLOCK_J=BJ, BLOCK_K=BK, DK=DK)
    torch.xpu.synchronize()
    print("RESULT full grid %s:  ut diff=%.3e  ia diff=%.3e" % (
        grid2, (r_ut-ut2).abs().max().item(), (r_ia-ia2).abs().max().item()), flush=True)


if __name__ == "__main__":
    main()