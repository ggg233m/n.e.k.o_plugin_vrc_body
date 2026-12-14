"""纯推理速度测试（2026-11-23）。

区分三件事：
  * **训练步**（fwd+bwd+opt）：~900 ms
  * **纯前向**（fwd only）：?
  * **单次生成**（generate 1 个动作 chunk）：?  <-- 生产推理关心这个
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    import torch, functools
    from PIL import Image
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers import AutoProcessor, AutoModelForImageTextToText
    import train_policy_lora as T
    import action_text as AT
    from sft_corpus import attach_history, build_messages

    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    TC = "\n\n</think>\n\n"
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_history(samples, 5)
    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer
    s = samples[50]
    msgs, tgt = build_messages(s, n_history=5)
    body = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "")
    head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
    p0 = proc.apply_chat_template(head, tokenize=False,
                                  continue_final_message=True,
                                  add_generation_prompt=False)
    full = p0 + TC + AT.ACTION_START
    imgs = []
    for mm in msgs:
        if mm["role"] != "user":
            continue
        for part in mm["content"]:
            if part.get("type") == "image":
                imgs.append(Image.open(part["image"]).convert("RGB"))
    enc = proc(text=[full], images=imgs, return_tensors="pt", padding=True)
    Lx = int(enc["attention_mask"][0].sum())
    enc = {k: (v.to("xpu") if torch.is_tensor(v) else v) for k, v in enc.items()}
    print("RESULT prompt tokens = %d" % Lx, flush=True)

    m = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager").to("xpu")
    m.eval()

    # 1) 纯前向
    with torch.no_grad():
        for _ in range(2):
            m(**enc)
        torch.xpu.synchronize()
        t0 = time.time()
        for _ in range(3):
            m(**enc)
        torch.xpu.synchronize()
    t_fwd = (time.time() - t0) / 3
    print("RESULT 纯前向          = %6.0f ms" % (t_fwd * 1000), flush=True)

    # 2) 生成（greedy，1 个动作 chunk ~20 token）
    for _ in range(2):
        with torch.no_grad():
            m.generate(**enc, max_new_tokens=24, do_sample=False)
    torch.xpu.synchronize()
    t0 = time.time(); N = 3
    for _ in range(N):
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=24, do_sample=False)
    torch.xpu.synchronize()
    t_gen = (time.time() - t0) / N
    print("RESULT 生成 24 token   = %6.0f ms  (%.1f ms/token)"
          % (t_gen * 1000, t_gen * 1000 / 24), flush=True)

    # 3) 只算 prefill + 1 token（模拟 200ms 节拍下的一次决策）
    for _ in range(2):
        with torch.no_grad():
            m.generate(**enc, max_new_tokens=1, do_sample=False)
    torch.xpu.synchronize()
    t0 = time.time(); N = 5
    for _ in range(N):
        with torch.no_grad():
            m.generate(**enc, max_new_tokens=1, do_sample=False)
    torch.xpu.synchronize()
    t_pre = (time.time() - t0) / N
    print("RESULT prefill+1token  = %6.0f ms" % (t_pre * 1000), flush=True)

    print()
    print("RESULT === 对比训练 ===", flush=True)
    print("RESULT 训练步（fwd+bwd+opt）约 900 ms", flush=True)
    print("RESULT 200 ms 节拍要求每步 < 200 ms => %s"
          % ("满足" if t_gen * 1000 < 200 else "不满足（需 %0.f ms）" % (t_gen * 1000)), flush=True)


if __name__ == "__main__":
    main()