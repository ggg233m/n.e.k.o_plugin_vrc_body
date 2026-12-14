"""delta rule 逐元素三合一融合（2026-11-23）。

目标：把下面这段的 mul + add_ + copy_ 融成一次 kernel：
    pd        = exp(cum_i - cum_j) 掩码后
    ut_system = (kb @ k^T) * pd          <- mul [1,16,5,384,384] 60ms
    ia        = (q  @ k^T) * pd          <- mul
    dkb       = kb * exp(cum_i)          <- mul
    core[i]   = inter + ia[i] @ v_new    <- add_ [1,16,5,384,128] 47ms

本次只做「pd 与 mul 的完全融合」+「dkb」，验证收益；scan 的 add_ 需另测。
无 dot => 不吃共享内存，block 可以开大。
"""
import time
import torch
import triton
import triton.language as tl


@triton.jit
def fuse_pd_mul_kernel(
    ut_ptr, ia_ptr, kb_ptr, cum_ptr, out_ut, out_ia, out_dkb,
    CH, DK, s_n, s_i, s_j, o_n, o_i, o_j,
    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    oi = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    oj = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    mi = oi < CH
    mj = oj < CH
    m2 = mi[:, None] & mj[None, :]
    cbase = pid_n * CH
    ci = tl.load(cum_ptr + cbase + oi, mask=mi, other=0.0)
    cj = tl.load(cum_ptr + cbase + oj, mask=mj, other=0.0)
    valid = m2 & (oi[:, None] >= oj[None, :])
    pd = tl.where(valid, tl.exp(tl.minimum(ci[:, None] - cj[None, :], 0.0)), 0.0)
    obase = pid_n * o_n
    off = obase + oi[:, None] * o_i + oj[None, :] * o_j
    u = tl.load(ut_ptr + off, mask=m2, other=0.0)
    a = tl.load(ia_ptr + off, mask=m2, other=0.0)
    tl.store(out_ut + off, u * pd, mask=m2)
    tl.store(out_ia + off, a * pd, mask=m2)
    if pid_j == 0:
        bbase = pid_n * s_n
        cd = tl.load(cum_ptr + cbase + oi, mask=mi, other=0.0)
        e = tl.exp(cd)
        for d0 in range(0, DK, BLOCK_K):
            od = d0 + tl.arange(0, BLOCK_K)
            md = od < DK
            off2 = bbase + oi[:, None] * s_i + od[None, :] * s_j
            kbv = tl.load(kb_ptr + off2, mask=mi[:, None] & md[None, :], other=0.0)
            tl.store(out_dkb + off2, kbv * e[:, None], mask=mi[:, None] & md[None, :])


def ref(ut, ia, kb, cum, CH, DK):
    up = torch.ones(CH, CH, dtype=torch.bool, device=ut.device).triu(1)
    pd = (cum[:, :, None] - cum[:, None, :]).masked_fill(up, float("-inf")).exp()
    return ut * pd, ia * pd, kb * cum.exp()[:, :, None]


def fused(ut, ia, kb, cum, CH, DK, BI=128, BJ=128, BK=128):
    N = ut.shape[0]
    ou = torch.empty_like(ut); oa = torch.empty_like(ia); od = torch.empty_like(kb)
    grid = (N, triton.cdiv(CH, BI), triton.cdiv(CH, BJ))
    fuse_pd_mul_kernel[grid](
        ut, ia, kb, cum, ou, oa, od, CH, DK,
        kb.stride(0), kb.stride(1), kb.stride(2),
        ut.stride(0), ut.stride(1), ut.stride(2),
        BLOCK_I=BI, BLOCK_J=BJ, BLOCK_K=BK)
    return ou, oa, od


def main():
    torch.manual_seed(0)
    N, CH, DK = 80, 384, 128
    ut = torch.randn(N, CH, CH, device="xpu", dtype=torch.float32)
    ia = torch.randn(N, CH, CH, device="xpu", dtype=torch.float32)
    kb = torch.randn(N, CH, DK, device="xpu", dtype=torch.float32)
    cum = (-torch.rand(N, CH, device="xpu", dtype=torch.float32).cumsum(-1))
    r1, r2, r3 = ref(ut, ia, kb, cum, CH, DK)
    t1, t2, t3 = fused(ut, ia, kb, cum, CH, DK)
    print("RESULT diff ut=%.2e ia=%.2e dkb=%.2e" % (
        (r1-t1).abs().max().item(), (r2-t2).abs().max().item(), (r3-t3).abs().max().item()), flush=True)
    def bench(fn, n=20):
        for _ in range(3): fn()
        torch.xpu.synchronize()
        t0 = time.time()
        for _ in range(n): fn()
        torch.xpu.synchronize()
        return (time.time()-t0)/n
    a = bench(lambda: ref(ut, ia, kb, cum, CH, DK))
    b = bench(lambda: fused(ut, ia, kb, cum, CH, DK))
    print("RESULT torch  = %.3f ms" % (a*1000), flush=True)
    print("RESULT triton = %.3f ms  (%.2fx)" % (b*1000, a/b), flush=True)


if __name__ == "__main__":
    main()