"""只跑条件 P(-|intent) 反事实（纯前向，快）2026-11-25。"""
import sys, re, json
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

    RUN = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 120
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
    ID_P = tok.encode("+", add_special_tokens=False)[0]
    ID_M = tok.encode("-", add_special_tokens=False)[0]

    def is_start(i):
        h = samples[i].get("hist") or []
        if not h: return False
        t = (h[-1] or {}).get("act_text") or ""
        v = t.replace("<|action_start|>", "").strip().split(" ")[0]
        return AT.parse_x_token(v) == 0 and samples[i].get("intent") in ("LEFT", "RIGHT")

    def build(i, want):
        s = samples[i]
        msgs, tgt = build_messages(s, n_history=5)
        cur = msgs[-2]
        lu = cur["content"]
        if isinstance(lu, str):
            cur["content"] = [{"type": "text", "text": lu}]
            lu = cur["content"]
        for part in lu:
            if isinstance(part, dict) and part.get("type") == "text":
                part["text"] = re.sub(r"intent=\w+", "intent=" + want, part["text"])
        head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False, continue_final_message=True, add_generation_prompt=False)
        imgs = []
        for mm in msgs:
            if mm["role"] != "user": continue
            for part in mm["content"]:
                if part.get("type") == "image": imgs.append(Image.open(part["image"]).convert("RGB"))
        return proc(text=[p0 + TC + AT.ACTION_START], images=[imgs], return_tensors="pt", padding=True)

    picks = [i for i in ev if is_start(i)][:N]
    print("RESULT run=%s n=%d（全为转弯起始）" % (RUN, len(picks)), flush=True)
    piv = {"LEFT": [], "STRAIGHT": [], "RIGHT": []}
    for k, i in enumerate(picks):
        for want in ("LEFT", "STRAIGHT", "RIGHT"):
            enc = build(i, want)
            Lx = int(enc["attention_mask"][0].sum())
            enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
            with torch.no_grad():
                o = m(**enc)
            lg = o.logits[0, Lx-1, :].float()
            piv[want].append(float(torch.softmax(lg, -1)[ID_M]))
        if (k+1) % 30 == 0:
            print("RESULT   %d/%d" % (k+1, len(picks)), flush=True)

    DATA = {"LEFT": (0.425, 0.829), "STRAIGHT": (0.084, 0.535), "RIGHT": (0.070, 0.133)}
    print()
    print("RESULT %-10s %10s %12s %10s" % ("intent", "模型P(-)", "数据P(X<0)", "差"));
    for it in ("LEFT", "STRAIGHT", "RIGHT"):
        mp = float(np.mean(piv[it]))
        print("RESULT %-10s %10.4f %12.3f %+10.4f" % (it, mp, DATA[it][0], mp-DATA[it][0]), flush=True)
    d = float(np.mean(piv["LEFT"]) - np.mean(piv["RIGHT"]))
    print()
    print("RESULT 区分度: 模型 %+.4f  vs  数据 %+.3f  (%.0f%%)" % (d, 0.355, 100*d/0.355))
    print("RESULT 判据：越接近 100%% 越好")
    json.dump({k: v for k, v in piv.items()}, open(".tmp/_piv_%s.json" % RUN, "w"))


if __name__ == "__main__":
    main()