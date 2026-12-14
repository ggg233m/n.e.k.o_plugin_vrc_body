import sys, re, json, os
os.environ["PYTORCH_ENABLE_XPU_FALLBACK"] = "1"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "tools"))


def main():
    import numpy as np, torch, functools, collections
    from PIL import Image
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import PeftModel
    import train_policy_lora as T
    import action_text as AT
    from sft_corpus import attach_history, attach_intent, attach_pitch_delta, build_messages

    RUN = sys.argv[1]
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
    print("RESULT run=%s" % RUN, flush=True)

    def code_of(i):
        tgt = build_messages(samples[i], n_history=5)[1]
        b = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "").strip()
        return AT.parse_x_token(b.split(" ")[0])
    def is_start(i):
        h = samples[i].get("hist") or []
        if not h: return False
        t = (h[-1] or {}).get("act_text") or ""
        v = t.replace("<|action_start|>", "").strip().split(" ")[0]
        return AT.parse_x_token(v) == 0 and samples[i].get("intent") in ("LEFT", "RIGHT")
    def parse_x(raw):
        s = raw.replace("<|action_start|>", "").replace("<|action_end|>", "").strip()
        if s.startswith(">"): s = s[1:]
        f = s.split(";")[0].split()
        if not f: return None
        return AT.parse_x_token(f[0])

    def build(i):
        s = samples[i]
        msgs, tgt = build_messages(s, n_history=5)
        head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False, continue_final_message=True, add_generation_prompt=False)
        imgs = []
        for mm in msgs:
            if mm["role"] != "user": continue
            for part in mm["content"]:
                if part.get("type") == "image": imgs.append(Image.open(part["image"]).convert("RGB"))
        return proc(text=[p0 + TC + AT.ACTION_START], images=[imgs], return_tensors="pt", padding=True)

    recs = []
    for k, i in enumerate(ev):
        enc = build(i)
        Lp = enc["input_ids"].shape[1]
        enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=40, do_sample=False,
                           eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        txt = tok.decode(g[0, Lp:], skip_special_tokens=False)
        recs.append(dict(px=parse_x(txt), tx=code_of(i),
                         intent=samples[i].get("intent"), start=is_start(i), raw=txt[:45]))
        if (k+1) % 100 == 0:
            print("RESULT   %d/%d" % (k+1, len(ev)), flush=True)

    def stat(name, sub):
        v = [r for r in sub if r["px"] is not None]
        if not v:
            print("RESULT %-22s (n=0)" % name); return
        pr = np.array([r["px"] for r in v]); tr = np.array([r["tx"] for r in v])
        nz = tr != 0
        line = "RESULT %-22s n=%-4d 命中=%.1f%% +-1=%.1f%% 基线0=%.1f%%" % (
            name, len(v), 100*np.mean(pr==tr), 100*np.mean(np.abs(pr-tr)<=1), 100*np.mean(tr==0))
        if nz.sum() > 0:
            line += " [非零n=%d 命中=%.1f%% 符号=%.1f%%]" % (
                int(nz.sum()), 100*np.mean(pr[nz]==tr[nz]), 100*np.mean(np.sign(pr[nz])==np.sign(tr[nz])))
        print(line, flush=True)

    print()
    stat("全部", recs)
    stat("转弯起始子集", [r for r in recs if r["start"]])
    for it in ("LEFT", "STRAIGHT", "RIGHT"):
        stat("intent=" + it, [r for r in recs if r["intent"] == it])

    print()
    print("RESULT === 生成的 P(-|intent) vs 数据 ===")
    DATA = {"LEFT": (0.425, 0.088, 0.829), "STRAIGHT": (0.084, 0.073, 0.535), "RIGHT": (0.070, 0.453, 0.133)}
    for it in ("LEFT", "STRAIGHT", "RIGHT"):
        sub = [r for r in recs if r["intent"] == it and r["px"] is not None]
        if not sub: continue
        n = len(sub); neg = sum(1 for r in sub if r["px"] < 0); pos = sum(1 for r in sub if r["px"] > 0)
        d = DATA[it]
        print("RESULT %-10s n=%-4d 生成P(-)=%.3f (数据 %.3f) 生成P(+)=%.3f (数据 %.3f)" % (
            it, n, neg/n, d[0], pos/n, d[1]), flush=True)

    print()
    cx = collections.Counter(r["px"] for r in recs if r["px"] is not None)
    ct = collections.Counter(r["tx"] for r in recs)
    print("RESULT 预测 X: %s" % dict(sorted(cx.items())))
    print("RESULT 真值 X: %s" % dict(sorted(ct.items())))
    json.dump(recs, open(".tmp/_gen_%s.json" % RUN, "w"), ensure_ascii=False)
    print("RESULT saved")


if __name__ == "__main__":
    main()