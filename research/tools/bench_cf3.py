"""反事实 v3：测第二个 token 位置的 +/- 概率（2026-11-24）。"""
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

    RUN = sys.argv[1] if len(sys.argv) > 1 else "sft_K"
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
    m = PeftModel.from_pretrained(base, ".venv_xpu/runs/%s/lora" % RUN).to("xpu")
    m.eval()
    print("RESULT loaded %s" % RUN, flush=True)

    ID_GT = tok.encode(">", add_special_tokens=False)[0]
    ID_PLUS = tok.encode("+", add_special_tokens=False)[0]
    ID_MINUS = tok.encode("-", add_special_tokens=False)[0]
    print("RESULT ids: >=%d +=%d -=%d" % (ID_GT, ID_PLUS, ID_MINUS), flush=True)

    def build(s, want):
        msgs, tgt = build_messages(s, n_history=5)
        cur = msgs[-2]
        lu = cur["content"]
        if isinstance(lu, str):
            cur["content"] = [{"type": "text", "text": lu}]
            lu = cur["content"]
        for part in lu:
            if isinstance(part, dict) and part.get("type") == "text":
                t = part["text"]
                if "intent=" in t:
                    part["text"] = re.sub(r"intent=\w+", "intent=" + want, t)
                else:
                    part["text"] = t.replace("last_x=", "intent=" + want + " last_x=")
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
        enc = proc(text=[p0 + TC + AT.ACTION_HEAD], images=[imgs],
                   return_tensors="pt", padding=True)
        return enc

    picks = [i for i in ev if samples[i].get("intent") in ("LEFT", "RIGHT")][:16]
    print("RESULT 测试 %d 条 x 3 种 intent（两步前向）" % len(picks), flush=True)

    kls, dminus, pgt, tops1, tops2 = [], [], [], [], []
    for k, i in enumerate(picks):
        s = samples[i]
        lg1, lg2 = {}, {}
        for want in ("LEFT", "STRAIGHT", "RIGHT"):
            enc = build(s, want)
            enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
            with torch.no_grad():
                o1 = m(**enc)
            l1 = o1.logits[0, -1, :].float()
            lg1[want] = l1
            # 强制第二步：把 `>` 拼上去再前向
            cur = enc["input_ids"]
            am = enc["attention_mask"]
            nxt = torch.full((cur.shape[0], 1), ID_GT, dtype=cur.dtype, device=cur.device)
            enc2 = dict(enc)
            enc2["input_ids"] = torch.cat([cur, nxt], dim=1)
            enc2["attention_mask"] = torch.cat([am, torch.ones_like(nxt)], dim=1)
            if "mm_token_type_ids" in enc2:
                enc2["mm_token_type_ids"] = torch.cat(
                    [enc2["mm_token_type_ids"], torch.zeros_like(nxt)], dim=1)
            with torch.no_grad():
                o2 = m(**enc2)
            lg2[want] = o2.logits[0, -1, :].float()

        la = torch.log_softmax(lg2["LEFT"], -1)
        lr = torch.log_softmax(lg2["RIGHT"], -1)
        kls.append(float((la.exp() * (la - lr)).sum()))
        s2f = lambda x: torch.softmax(x, -1)
        dminus.append(float(s2f(lg2["LEFT"])[ID_MINUS] - s2f(lg2["RIGHT"])[ID_MINUS]))
        pgt.append(float(torch.softmax(lg1["LEFT"], -1)[ID_GT]))
        t1 = torch.topk(torch.softmax(lg1["LEFT"], -1), 3)
        t2 = torch.topk(torch.softmax(lg2["LEFT"], -1), 3)
        tops1.append([tok.decode([int(x)]) for x in t1.indices])
        tops2.append([tok.decode([int(x)]) for x in t2.indices])
        if k < 6:
            f = lambda x: float(torch.softmax(x, -1)[ID_MINUS])
            print("RESULT [%4d] P(>)@1=%.3f  |-|L=%.4f S=%.4f R=%.4f  KL2=%.5f" % (
                i, pgt[-1], f(lg2["LEFT"]), f(lg2["STRAIGHT"]), f(lg2["RIGHT"]),
                kls[-1]), flush=True)

    print()
    print("RESULT === 汇总 ===", flush=True)
    print("RESULT 位置1 P(>): 中位=%.4f（训练数据 100%%）" % np.median(pgt), flush=True)
    print("RESULT 位置2 KL(LEFT||RIGHT): 中位=%.6f 均值=%.6f max=%.6f" % (
        np.median(kls), np.mean(kls), np.max(kls)), flush=True)
    print("RESULT 位置2 P(-) LEFT-RIGHT 差: 中位=%+.6f max|.|=%.6f" % (
        np.median(dminus), np.max(np.abs(dminus))), flush=True)
    print("RESULT 位置1 top3: %s" % tops1[:3], flush=True)
    print("RESULT 位置2 top3: %s" % tops2[:3], flush=True)


if __name__ == "__main__":
    main()