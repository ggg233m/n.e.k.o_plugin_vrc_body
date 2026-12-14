"""反事实检验：intent 有没有被读进去（2026-11-24）。

同一条样本，把卡片里的 intent 分别换成 LEFT / STRAIGHT / RIGHT，
看 X 首 token 的 logits 变不变。不变 => 模型没读 intent。
"""
import sys, re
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
    from sft_corpus import attach_history, attach_intent, attach_pitch_delta, build_messages

    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    TC = "\n\n</think>\n\n"
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_pitch_delta(samples)
    attach_history(samples, 5)
    attach_intent(samples)
    sp = np.load(".tmp/_split_world.npz")
    ev = [int(i) for i in sp["eval"]]

    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer
    base = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager")
    m = PeftModel.from_pretrained(base, ".venv_xpu/runs/sft_H/lora").to("xpu")
    m.eval()
    print("RESULT loaded sft_H", flush=True)

    # X 首 token 的候选 id（符号）
    IDS = {}
    for ch in ("+", "-"):
        t = tok.encode(ch, add_special_tokens=False)
        if len(t) == 1: IDS[ch] = t[0]
    print("RESULT sign token ids: %s" % IDS, flush=True)

    def card_with_intent(s, want):
        new = None
        msgs, tgt = build_messages(s, n_history=5)
        # ⚠️ 2026-11-24 修：卡片在 **msgs[-2]**（最后一条是 assistant target）。
        # 之前注入到 msgs[-1] 等于改 target，KL 当然恒为 0。
        cur = msgs[-2]
        lu = cur["content"]
        if isinstance(lu, str):
            cur["content"] = [{"type": "text", "text": lu}]
            lu = cur["content"]
        for part in lu:
            if isinstance(part, dict) and part.get("type") == "text":
                txt = part["text"]
                if "intent=" in txt:
                    new = re.sub(r"intent=\w+", "intent=" + want, txt)
                else:
                    new = txt.replace("last_x=", "intent=" + want + " last_x=")
                part["text"] = new
        head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False,
                                      continue_final_message=True,
                                      add_generation_prompt=False)
        imgs = []
        for mm in msgs:
            if mm["role"] != "user":
                continue
            for part in mm["content"]:
                if part.get("type") == "image":
                    imgs.append(Image.open(part["image"]).convert("RGB"))
        return p0 + TC + AT.ACTION_START, imgs, new

    # 找一个 intent 非 STRAIGHT 的样本
    picks = [i for i in ev if samples[i].get("intent") in ("LEFT", "RIGHT")][:12]
    print("RESULT 测试 %d 条样本，每条 3 种 intent" % len(picks), flush=True)

    kls, deltas, tops = [], [], []
    first_card = None
    for k, i in enumerate(picks):
        s = samples[i]
        dists = {}
        for want in ("LEFT", "STRAIGHT", "RIGHT"):
            full, imgs, cardtxt = card_with_intent(s, want)
            if first_card is None:
                first_card = cardtxt
            enc = proc(text=[full], images=imgs, return_tensors="pt", padding=True)
            enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
            with torch.no_grad():
                out = m(**enc)
            lg = out.logits[0, -1, :].float()
            dists[want] = lg
        # KL(LEFT || RIGHT)
        la = torch.log_softmax(dists["LEFT"], -1)
        lr = torch.log_softmax(dists["RIGHT"], -1)
        kl = float((la.exp() * (la - lr)).sum())
        # 符号概率差
        def pr(lg, ch):
            return float(torch.softmax(lg, -1)[IDS[ch]])
        dl = (pr(dists["LEFT"], "-") - pr(dists["RIGHT"], "-"))
        kls.append(kl); deltas.append(dl)
        tt = torch.topk(torch.softmax(dists["LEFT"], -1), 3)
        tops.append([tok.decode([int(x)]) for x in tt.indices])
        if k < 5:
            print("RESULT [%4d] KL(L||R)=%.5f  P(-|L)=%.4f P(-|S)=%.4f P(-|R)=%.4f" % (
                i, kl, pr(dists["LEFT"], "-"), pr(dists["STRAIGHT"], "-"),
                pr(dists["RIGHT"], "-")), flush=True)

    print()
    print("RESULT === 汇总 ===", flush=True)
    print("RESULT KL(LEFT||RIGHT): 中位=%.6f 均值=%.6f max=%.6f" % (
        np.median(kls), np.mean(kls), np.max(kls)), flush=True)
    print("RESULT P('-') LEFT-RIGHT 差: 中位=%+.6f 均值=%+.6f max|.|=%.6f" % (
        np.median(deltas), np.mean(deltas), np.max(np.abs(deltas))), flush=True)
    print("RESULT top3(first, LEFT条件): %s" % tops[:3], flush=True)
    print()
    print("RESULT 卡片样例: %r" % first_card, flush=True)
    print()
    print("RESULT 判据：KL 全为 0 且 P('-') 差为 0 => 模型完全没读 intent", flush=True)


if __name__ == "__main__":
    main()