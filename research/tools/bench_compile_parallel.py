"""spawn 模式并行编译测试（2026-11-23）。

Windows 下 spawn 要求子进程能重新导入主模块 => 必须放在真实 .py 文件里，
且顶层代码要有 __main__ 保护。
"""
import sys, functools, time, os
sys.path.insert(0, "research/tools")


def build():
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers import AutoModelForImageTextToText
    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    m = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager").to("xpu")
    m.eval()
    return torch, m


def main():
    torch, m = build()
    lm = m.model.language_model
    Lx = 1673
    h = torch.randn(1, Lx, 1024, device="xpu", dtype=torch.bfloat16)
    cos = torch.randn(1, Lx, 128, device="xpu", dtype=torch.bfloat16)
    sin = torch.randn(1, Lx, 128, device="xpu", dtype=torch.bfloat16)
    am = torch.ones(1, Lx, device="xpu", dtype=torch.bool)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    print("RESULT N=%d threads=%s start=%s" % (
        N, os.environ.get("TORCHINDUCTOR_COMPILE_THREADS"),
        os.environ.get("TORCHINDUCTOR_WORKER_START")), flush=True)
    mods = [torch.compile(lm.layers[i], dynamic=False) for i in range(N)]
    t0 = time.time()
    x = h
    with torch.no_grad():
        for md in mods:
            o = md(x, position_embeddings=(cos, sin), attention_mask=am)
            x = o[0] if isinstance(o, (tuple, list)) else o
    torch.xpu.synchronize()
    dt = time.time() - t0
    print("RESULT compile %d layers = %.1f s  (%.1f s/layer)" % (N, dt, dt/N), flush=True)


if __name__ == "__main__":
    main()