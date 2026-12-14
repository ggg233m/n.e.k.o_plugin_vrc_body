import torch, triton
import triton.language as tl

@triton.jit
def pd_kernel(cum_ptr, out_ptr, CS, s_n,
              BI: tl.constexpr, BJ: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    oi = pid_i * BI + tl.arange(0, BI)
    oj = pid_j * BJ + tl.arange(0, BJ)
    mi = oi < CS
    mj = oj < CS
    m2 = mi[:, None] & mj[None, :]
    cbase = pid_n * CS
    ci = tl.load(cum_ptr + cbase + oi, mask=mi, other=0.0)
    cj = tl.load(cum_ptr + cbase + oj, mask=mj, other=0.0)
    valid = m2 & (oi[:, None] >= oj[None, :])
    pd = tl.where(valid, tl.exp(tl.minimum(ci[:, None] - cj[None, :], 0.0)), 0.0)
    off2 = pid_n * (CS * CS) + oi[:, None] * CS + oj[None, :]
    tl.store(out_ptr + off2, pd, mask=m2)


def main():
    torch.manual_seed(0)
    N, CS = 1, 384
    BI = BJ = 64
    cum = (-torch.rand(N, CS, device="xpu", dtype=torch.float32).cumsum(-1))
    out = torch.zeros(N, CS, CS, device="xpu", dtype=torch.float32)
    grid = (N, triton.cdiv(CS, BI), triton.cdiv(CS, BJ))
    pd_kernel[grid](cum, out, CS, cum.stride(0), BI=BI, BJ=BJ)
    torch.xpu.synchronize()
    up = torch.ones(CS, CS, dtype=torch.bool, device="xpu").triu(1)
    ref = (cum[:, :, None] - cum[:, None, :]).masked_fill(up, float("-inf")).exp()
    d = (ref - out).abs()
    print("RESULT pd max|diff|=%.3e" % d.max().item(), flush=True)
    print("RESULT ref[0,0,:4]=%s" % ref[0,0,:4].tolist(), flush=True)
    print("RESULT got[0,0,:4]=%s" % out[0,0,:4].tolist(), flush=True)
    print("RESULT ref[0,100,:4]=%s" % ref[0,100,:4].tolist(), flush=True)
    print("RESULT got[0,100,:4]=%s" % out[0,100,:4].tolist(), flush=True)


if __name__ == "__main__":
    main()