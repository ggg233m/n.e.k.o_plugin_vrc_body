import torch, triton
import triton.language as tl

@triton.jit
def mm_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
              sa_i, sa_k, sb_k, sb_j, sc_i, sc_j,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    om = pid_m * BM + tl.arange(0, BM)
    on = pid_n * BN + tl.arange(0, BN)
    mm = om < M
    mn = on < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.static_range(0, KK, BK):
        ok = kk + tl.arange(0, BK)
        a = tl.load(a_ptr + om[:, None] * sa_i + ok[None, :] * sa_k,
                    mask=mm[:, None] & (ok[None, :] < K), other=0.0)
        b = tl.load(b_ptr + ok[:, None] * sb_k + on[None, :] * sb_j,
                    mask=(ok[:, None] < K) & mn[None, :], other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
    tl.store(c_ptr + om[:, None] * sc_i + on[None, :] * sc_j, acc, mask=mm[:, None] & mn[None, :])


def main():
    torch.manual_seed(0)
    for M, N, K in ((384, 384, 128), (384, 384, 64), (64, 64, 128)):
        a = torch.randn(M, K, device="xpu", dtype=torch.float32)
        b = torch.randn(K, N, device="xpu", dtype=torch.float32)
        c = torch.zeros(M, N, device="xpu", dtype=torch.float32)
        BM = BN = BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        mm_kernel[grid](a, b, c, M, N, K,
                        a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                        c.stride(0), c.stride(1),
                        BM=BM, BN=BN, BK=BK, KK=K)
        torch.xpu.synchronize()
        ref = a @ b
        d = (ref - c).abs().max().item()
        print("RESULT %dx%dx%d  max|diff| = %.3e" % (M, N, K, d), flush=True)


if __name__ == "__main__":
    main()