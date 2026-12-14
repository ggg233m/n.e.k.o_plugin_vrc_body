"""单 chunk 第一阶段融合 —— 修正 stride bug 后（2026-11-23）。

⚠️ 之前的 bug：ut/ia 是 (N,CS,CS)，stride=(CS*CS,CS,1)；
   但我把 q 的 stride (CS*DK,DK,1) 传给了它们，写到了错误位置。
"""
import time
import torch
import triton
import triton.language as tl


@triton.jit
def phase1_kernel(
    q_ptr, k_ptr, kb_ptr, cum_ptr, ut_ptr, ia_ptr, dkb_ptr,
    CS, s_n, s_i, s_j,
    o_n, o_i, o_j,
    BI: tl.constexpr, BJ: tl.constexpr, BK: tl.constexpr, DK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    oi = pid_i * BI + tl.arange(0, BI)
    oj = pid_j * BJ + tl.arange(0, BJ)
    mi = oi < CS
    mj = oj < CS
    m2 = mi[:, None] & mj[None, :]
    base = pid_n * s_n
    cbase = pid_n * CS
    acc_q = tl.zeros((BI, BJ), dtype=tl.float32)
    acc_k = tl.zeros((BI, BJ), dtype=tl.float32)
    for kk in tl.static_range(0, DK, BK):
        ok = kk + tl.arange(0, BK)
        off_ik = base + oi[:, None] * s_i + ok[None, :] * s_j
        off_jk = base + oj[:, None] * s_i + ok[None, :] * s_j
        qi = tl.load(q_ptr + off_ik, mask=mi[:, None], other=0.0)
        ki = tl.load(kb_ptr + off_ik, mask=mi[:, None], other=0.0)
        kj = tl.load(k_ptr + off_jk, mask=mj[:, None], other=0.0)
        kjt = tl.trans(kj)
        acc_q += tl.dot(qi, kjt, input_precision="ieee")
        acc_k += tl.dot(ki, kjt, input_precision="ieee")
    ci = tl.load(cum_ptr + cbase + oi, mask=mi, other=0.0)
    cj = tl.load(cum_ptr + cbase + oj, mask=mj, other=0.0)
    valid = m2 & (oi[:, None] >= oj[None, :])
    pd = tl.where(valid, tl.exp(tl.minimum(ci[:, None] - cj[None, :], 0.0)), 0.0)
    # ⚠️ ut/ia 的 stride 与 q 不同，必须单独传
    obase = pid_n * o_n
    off2 = obase + oi[:, None] * o_i + oj[None, :] * o_j
    tl.store(ut_ptr + off2, acc_k * pd, mask=m2)
    tl.store(ia_ptr + off2, acc_q * pd, mask=m2)
    if pid_j == 0:
        cd = tl.load(cum_ptr + cbase + oi, mask=mi, other=0.0)
        for d0 in tl.static_range(0, DK, BK):
            od = d0 + tl.arange(0, BK)
            off3 = base + oi[:, None] * s_i + od[None, :] * s_j
            kbv = tl.load(kb_ptr + off3, mask=mi[:, None], other=0.0)
            tl.store(dkb_ptr + off3, kbv * tl.exp(cd)[:, None], mask=mi[:, None])


def ref(q, k, kb, cum, CS):
    up = torch.ones(CS, CS, dtype=torch.bool, device=q.device).triu(1)
    pd = (cum[:, :, None] - cum[:, None, :]).masked_fill(up, float("-inf")).exp()
    return ((kb @ k.transpose(-1, -2)) * pd,
            (q @ k.transpose(-1, -2)) * pd,
            kb * cum.exp()[:, :, None])


def tri(q, k, kb, cum, CS, DK, BI=128, BJ=128, BK=128):
    N = q.shape[0]
    ut = torch.empty(N, CS, CS, device=q.device, dtype=q.dtype)
    ia = torch.empty_like(ut)
    dkb = torch.empty_like(kb)
    grid = (N, triton.cdiv(CS, BI), triton.cdiv(CS, BJ))
    phase1_kernel[grid](
        q, k, kb, cum, ut, ia, dkb, CS,
        q.stride(0), q.stride(1), q.stride(2),
        ut.stride(0), ut.stride(1), ut.stride(2),
        BI=BI, BJ=BJ, BK=BK, DK=DK)
    return ut, ia, dkb


def main():
    torch.manual_seed(0)
    for N, CS, DK in ((1, 384, 128), (16, 384, 128)):
        q = torch.randn(N, CS, DK, device="xpu", dtype=torch.float32)
        k = torch.randn(N, CS, DK, device="xpu", dtype=torch.float32)
        kb = torch.randn(N, CS, DK, device="xpu", dtype=torch.float32)
        cum = (-torch.rand(N, CS, device="xpu", dtype=torch.float32).cumsum(-1))
        r1, r2, r3 = ref(q, k, kb, cum, CS)
        t1, t2, t3 = tri(q, k, kb, cum, CS, DK)
        print("RESULT N=%d CS=%d  ut=%.2e ia=%.2e dkb=%.2e" % (
            N, CS, (r1-t1).abs().max().item(), (r2-t2).abs().max().item(),
            (r3-t3).abs().max().item()), flush=True)
        def bench(fn, n=20):
            for _ in range(3): fn()
            torch.xpu.synchronize()
            t0 = time.time()
            for _ in range(n): fn()
            torch.xpu.synchronize()
            return (time.time() - t0) / n
        a = bench(lambda: ref(q, k, kb, cum, CS))
        b = bench(lambda: tri(q, k, kb, cum, CS, DK))
        print("RESULT torch=%.3f ms  triton=%.3f ms  (%.2fx)" % (a*1000, b*1000, a/b), flush=True)


if __name__ == "__main__":
    main()
