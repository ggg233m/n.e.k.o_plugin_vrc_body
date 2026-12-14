"""检查 B 组模型首 token 概率分布（2026-11-24）。

问题：B 组贪心解码从不输出负数，但模型是否学到了「该往左」？
方法：看首 token 概率，「-」在 intent=LEFT 时是否升高。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "tools"))


def main():
    import numpy as np, torch, functools
    from PIL import Image
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import PeftModel
    import train_policy_lora as T
    import action_text as AT
    from sft_corpus import attach_history, attach_intent, build_messages

    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    TC = "\n\n</think>\n\n"
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_history(samples, 5)
    attach_intent(samples)
    sp = np.load(".tmp/_split_world.npz")
    ev = [int(i) for i in sp["eval"]]

    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer
    base = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager")
    m = PeftModel.from_pretrained(base, ".venv_xpu/runs/sft_Bw/lora").to("xpu")
    m.eval()
    print("RESULT loaded sft_Bw", flush=True)

    ID_MINUS = tok.encode("-", add_special_tokens=False)[0]
    ID_0 = tok.encode("0", add_special_tokens=False)[0]
    ID_1 = tok.encode("1", add_special_tokens=False)[0]
    print("RESULT token ids: -=%d 0=%d 1=%d" % (ID_MINUS, ID_0, ID_1), flush=True)

    # 按 intent 分组统计
    groups = {"LEFT": [], "STRAIGHT": [], "RIGHT": []}
    n = 0
    for i in ev:
        s = samples[i]
        it = s.get("intent")
        if it not in groups:
            continue
        msgs, tgt = build_messages(s, n_history=5)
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
        enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
        with torch.no_grad():
            out = m(**enc)
        lg = out.logits[0, -1, :].float()
        pr = torch.softmax(lg, -1)
        groups[it].append((float(pr[ID_MINUS]), float(pr[ID_0]), float(pr[ID_1])))
        n += 1
        if n >= 180:
            break
        if n % 20 == 0:
            print("RESULT   %d" % n, flush=True)

    print()
    print("RESULT === 首 token 概率（按 intent 分组）===")
    print("RESULT %-10s %6s %10s %10s %10s" % ("intent", "n", "P('-')", "P('0')", "P('1')"));
    for k in ("LEFT", "STRAIGHT", "RIGHT"):
        v = groups[k]
        if not v:
            continue
        a = np.array(v)
        print("RESULT %-10s %6d %10.4f %10.4f %10.4f" % (
            k, len(v), a[:,0].mean(), a[:,1].mean(), a[:,2].mean()), flush=True)

    print()
    print("RESULT === 判据 ===")
    L_ = np.array(groups["LEFT"]) if groups["LEFT"] else None
    R_ = np.array(groups["RIGHT"]) if groups["RIGHT"] else None
    if L_ is not None and R_ is not None:
        print("RESULT P('-') LEFT=%.4f  RIGHT=%.4f  差=%+.4f" % (
            L_[:,0].mean(), R_[:,0].mean(), L_[:,0].mean()-R_[:,0].mean()))
        print("RESULT 若 LEFT 明显高于 RIGHT => 模型学到了方向，只是贪心被 0 压住")


if __name__ == "__main__":
    main()