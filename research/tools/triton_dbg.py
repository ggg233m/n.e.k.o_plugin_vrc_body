import torch, triton
import triton.language as tl

@triton.jit
def dbg(q_ptr, k_ptr, acc_ptr, CS, s_n, s_i, s_j,
        BI: tl.constexpr, BJ: tl.constexpr, BK: tl.constexpr, DK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_j = tl.program_id(2)
    oi = pid_i * BI + tl.arange(0, BI)
    oj = pid_j * BJ + tl.arange(0, BJ)
    mi = oi < CS
    mj = oj < CS
    base = pid_n * s_n
    acc = tl.zeros((BI, BJ), dtype=tl.float32)
    for kk in tl.static_range(0, DK, BK):
        ok = kk + tl.arange(0, BK)
        off_ik = base + oi[:, None] * s_i + ok[None, :] * s_j
        off_jk = base + oj[:, None] * s_i + ok[None, :] * s_j
        qi = tl.load(q_ptr + off_ik, mask=mi[:, None], other=0.0)
        kj = tl.load(k_ptr + off_jk, mask=mj[:, None], other=0.0)
        acc += tl.dot(qi, tl.trans(kj), input_precision="ieee")
    off2 = pid_n * (CS * CS) + oi[:, None] * CS + oj[None, :]
    tl.store(acc_ptr + off2, acc, mask=(mi[:, None] & mj[None, :]))


def main():
    torch.manual_seed(0)
    N, CS, DK = 1, 384, 128
    BI = BJ = BK = 64
    q = torch.randn(N, CS, DK, device="xpu", dtype=torch.float32)
    k = torch.randn(N, CS, DK, device="xpu", dtype=torch.float32)
    acc = torch.zeros(N, CS, CS, device="xpu", dtype=torch.float32)
    grid = (N, triton.cdiv(CS, BI), triton.cdiv(CS, BJ))
    dbg[grid](q, k, acc, CS, q.stride(0), q.stride(1), q.stride(2),
              BI=BI, BJ=BJ, BK=BK, DK=DK)
    torch.xpu.synchronize()
    ref = q @ k.transpose(-1, -2)
    d = (ref - acc).abs()
    print("RESULT q@k^T  max|diff|=%.3e" % d.max().item(), flush=True)
    # 分块检查：哪一块错
    for i in range(0, CS, 64):
        row = []
        for j in range(0, CS, 64):
            row.append("%.1e" % d[0, i:i+64, j:j+64].max().item())
        print("RESULT  block row %3d: %s" % (i, " ".join(row)), flush=True)


if __name__ == "__main__":
    main()