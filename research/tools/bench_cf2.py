"""反事实检验 v2：修复对齐后，intent 是否被读进去（2026-11-24）。"""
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

    RUN = sys.argv[1] if len(sys.argv) > 1 else "sft_K1k"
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

    ID_PLUS = tok.encode("+", add_special_tokens=False)[0]
    ID_MINUS = tok.encode("-", add_special_tokens=False)[0]
    ID_GT = tok.encode(">", add_special_tokens=False)[0]
    print("RESULT ids: +=%d  -=%d  >=%d" % (ID_PLUS, ID_MINUS, ID_GT), flush=True)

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

    picks = [i for i in ev if samples[i].get("intent") in ("LEFT", "RIGHT")][:12]
    print("RESULT 测试 %d 条 x 3 种 intent" % len(picks), flush=True)

    kls, dminus, dplus, tops = [], [], [], []
    for k, i in enumerate(picks):
        s = samples[i]
        lg = {}
        for want in ("LEFT", "STRAIGHT", "RIGHT"):
            enc = build(s, want)
            enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
            with torch.no_grad():
                o = m(**enc)
            lg[want] = o.logits[0, -1, :].float()
        la = torch.log_softmax(lg["LEFT"], -1)
        lr = torch.log_softmax(lg["RIGHT"], -1)
        kl = float((la.exp() * (la - lr)).sum())
        kls.append(kl)
        pr = lambda x, tid: float(torch.softmax(x, -1)[tid])
        dminus.append(pr(lg["LEFT"], ID_MINUS) - pr(lg["RIGHT"], ID_MINUS))
        dplus.append(pr(lg["LEFT"], ID_PLUS) - pr(lg["RIGHT"], ID_PLUS))
        tp = torch.topk(torch.softmax(lg["LEFT"], -1), 3)
        tops.append([tok.decode([int(x)]) for x in tp.indices])
        if k < 6:
            print("RESULT [%4d] KL=%8.5f  P(-)|L=%.4f S=%.4f R=%.4f  P(>)|L=%.3f" % (
                i, kl, pr(lg["LEFT"], ID_MINUS), pr(lg["STRAIGHT"], ID_MINUS),
                pr(lg["RIGHT"], ID_MINUS), pr(lg["LEFT"], ID_GT)), flush=True)

    print()
    print("RESULT === 汇总 ===", flush=True)
    print("RESULT KL(LEFT||RIGHT): 中位=%.6f 均值=%.6f max=%.6f" % (
        np.median(kls), np.mean(kls), np.max(kls)), flush=True)
    print("RESULT P(-) LEFT-RIGHT 差: 中位=%+.6f max|.|=%.6f" % (
        np.median(dminus), np.max(np.abs(dminus))), flush=True)
    print("RESULT P(+) LEFT-RIGHT 差: 中位=%+.6f max|.|=%.6f" % (
        np.median(dplus), np.max(np.abs(dplus))), flush=True)
    print("RESULT top3: %s" % tops[:4], flush=True)
    print()
    print("RESULT 判据: KL > 0.05 且 P(-) 差 > 0.01 => intent 生效", flush=True)


if __name__ == "__main__":
    main()