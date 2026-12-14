"""单 block 对拍：先保证 kernel 算对（2026-11-23）。

策略：N=1, CS=64, DK=64, BLOCK_I=BLOCK_J=BLOCK_K=64 => 只有 1 个 program。
这样能排除分块逻辑，只看 kernel 本体是否正确。
同时对比 input_precision = ieee / tf32 / default 三种。
"""
import sys, time
import torch
import triton
import triton.language as tl

PREC = sys.argv[1] if len(sys.argv) > 1 else "ieee"


@triton.jit
def k1(
    q_ptr, k_ptr, kb_ptr, cum_ptr, ut_ptr, ia_ptr, dkb_ptr,
    CS, DK,
    s_n, s_i, s_j,
    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr, BLOCK_K: tl.constexpr,
    PREC: tl.constexpr,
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
    cbase = pid_n * CS

    acc_q = tl.zeros((BLOCK_I, BLOCK_J), dtype=tl.float32)
    acc_k = tl.zeros((BLOCK_I, BLOCK_J), dtype=tl.float32)
    for kk in range(0, DK, BLOCK_K):
        ok = kk + tl.arange(0, BLOCK_K)
        mk2 = (ok < DK)[None, :]
        off_ik = base + oi[:, None] * s_i + ok[None, :] * s_j
        off_jk = base + oj[:, None] * s_i + ok[None, :] * s_j
        qi = tl.load(q_ptr + off_ik, mask=mi[:, None] & mk2, other=0.0)
        ki = tl.load(kb_ptr + off_ik, mask=mi[:, None] & mk2, other=0.0)
        kj = tl.load(k_ptr + off_jk, mask=mj[:, None] & mk2, other=0.0)
        kjt = tl.trans(kj)
        acc_q += tl.dot(qi, kjt, input_precision=PREC)
        acc_k += tl.dot(ki, kjt, input_precision=PREC)

    ci = tl.load(cum_ptr + cbase + oi, mask=mi, other=0.0)
    cj = tl.load(cum_ptr + cbase + oj, mask=mj, other=0.0)
    valid = m2 & (oi[:, None] >= oj[None, :])
    pd = tl.where(valid, tl.exp(tl.minimum(ci[:, None] - cj[None, :], 0.0)), 0.0)
    off2 = base + oi[:, None] * s_i + oj[None, :] * s_j
    tl.store(ut_ptr + off2, acc_k * pd, mask=m2)
    tl.store(ia_ptr + off2, acc_q * pd, mask=m2)

    if pid_j == 0:
        cd = tl.load(cum_ptr + cbase + oi, mask=mi, other=0.0)
        for d0 in range(0, DK, BLOCK_K):
            od = d0 + tl.arange(0, BLOCK_K)
            mdd = (od < DK)[None, :]
            off3 = base + oi[:, None] * s_i + od[None, :] * s_j
            kbv = tl.load(kb_ptr + off3, mask=mi[:, None] & mdd, other=0.0)
            tl.store(dkb_ptr + off3, kbv * tl.exp(cd)[:, None], mask=mi[:, None] & mdd)


def ref(q, k, kb, cum, CS):
    up = torch.ones(CS, CS, dtype=torch.bool, device=q.device).triu(1)
    pd = (cum[:, :, None] - cum[:, None, :]).masked_fill(up, float("-inf")).exp()
    return ((kb @ k.transpose(-1, -2)) * pd,
            (q @ k.transpose(-1, -2)) * pd,
            kb * cum.exp()[:, :, None])


def main():
    torch.manual_seed(0)
    N, CS, DK = 1, 64, 64
    BI = BJ = BK = 64
    q = torch.randn(N, CS, DK, device="xpu", dtype=torch.float32)
    k = torch.randn(N, CS, DK, device="xpu", dtype=torch.float32)
    kb = torch.randn(N, CS, DK, device="xpu", dtype=torch.float32)
    cum = (-torch.rand(N, CS, device="xpu", dtype=torch.float32).cumsum(-1))
    ut = torch.empty(N, CS, CS, device="xpu", dtype=torch.float32)
    ia = torch.empty_like(ut)
    dkb = torch.empty_like(kb)
    grid = (N, triton.cdiv(CS, BI), triton.cdiv(CS, BJ))
    k1[grid](q, k, kb, cum, ut, ia, dkb, CS, DK,
             q.stride(0), q.stride(1), q.stride(2),
             BLOCK_I=BI, BLOCK_J=BJ, BLOCK_K=BK, PREC=PREC)
    torch.xpu.synchronize()
    r_ut, r_ia, r_dkb = ref(q, k, kb, cum, CS)
    print("RESULT prec=%s  grid=%s" % (PREC, grid), flush=True)
    print("RESULT ut  max|diff|=%.3e  rel=%.3e" % (
        (r_ut-ut).abs().max().item(), ((r_ut-ut).abs().max()/(r_ut.abs().max()+1e-12)).item()), flush=True)
    print("RESULT ia  max|diff|=%.3e  rel=%.3e" % (
        (r_ia-ia).abs().max().item(), ((r_ia-ia).abs().max()/(r_ia.abs().max()+1e-12)).item()), flush=True)
    print("RESULT dkb max|diff|=%.3e" % (r_dkb-dkb).abs().max().item(), flush=True)


if __name__ == "__main__":
    main()