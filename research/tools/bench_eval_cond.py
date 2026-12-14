"""按「条件频率」标尺评测（2026-11-25）。

核心指标（用户定的）：模型的 P(-|intent) vs 数据里的条件频率。
  数据: LEFT P(X<0)=42.5%, RIGHT P(X<0)=7.0%（全量）
        非零样本: LEFT 82.9%, RIGHT 13.3%

另附：全量 800 条生成评测，转弯起始 280 条单独报告。
"""
import sys, re, json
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
    N_CF = int(sys.argv[2]) if len(sys.argv) > 2 else 120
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
    print("RESULT run=%s eval=%d held=%s" % (RUN, len(ev), [str(x) for x in sp["held"]]), flush=True)

    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer
    base = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager")
    m = PeftModel.from_pretrained(base, ".venv_xpu/runs/%s/lora" % RUN).to("xpu")
    m.eval()
    ID_P = tok.encode("+", add_special_tokens=False)[0]
    ID_M = tok.encode("-", add_special_tokens=False)[0]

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

    def build(i, want=None, gen=False):
        s = samples[i]
        msgs, tgt = build_messages(s, n_history=5)
        if want is not None:
            cur = msgs[-2]
            lu = cur["content"]
            if isinstance(lu, str):
                cur["content"] = [{"type": "text", "text": lu}]
                lu = cur["content"]
            for part in lu:
                if isinstance(part, dict) and part.get("type") == "text":
                    part["text"] = re.sub(r"intent=\w+", "intent=" + want, part["text"])
        head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False,
                                      continue_final_message=True,
                                      add_generation_prompt=False)
        imgs = []
        for mm in msgs:
            if mm["role"] != "user": continue
            for part in mm["content"]:
                if part.get("type") == "image":
                    imgs.append(Image.open(part["image"]).convert("RGB"))
        tail = AT.ACTION_START if gen else AT.ACTION_START
        enc = proc(text=[p0 + TC + tail], images=[imgs], return_tensors="pt", padding=True)
        return enc, tgt

    # ---- 1) 条件 P(-|intent) 反事实 ----
    print()
    print("RESULT === 1) 条件 P(-|intent)：模型 vs 数据 ===", flush=True)
    starts = [i for i in ev if is_start(i)][:N_CF]
    others = [i for i in ev if not is_start(i)][:max(0, N_CF - len(starts))]
    picks = starts + others
    print("RESULT   样本 %d 条（转弯起始 %d + 其他 %d）" % (len(picks), len(starts), len(others)), flush=True)

    piv = {"LEFT": [], "STRAIGHT": [], "RIGHT": []}
    for k, i in enumerate(picks):
        for want in ("LEFT", "STRAIGHT", "RIGHT"):
            enc, _ = build(i, want)
            Lx = int(enc["attention_mask"][0].sum())
            enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
            with torch.no_grad():
                o = m(**enc)
            lg = o.logits[0, Lx-1, :].float()
            piv[want].append(float(torch.softmax(lg, -1)[ID_M]))
        if (k+1) % 20 == 0:
            print("RESULT     %d/%d" % (k+1, len(picks)), flush=True)

    print()
    print("RESULT %-10s %10s %10s %10s %10s" % ("intent", "模型P(-)", "数据P(X<0)", "差", "数据非零P(<0)"));
    DATA = {"LEFT": (0.425, 0.829), "STRAIGHT": (0.084, 0.535), "RIGHT": (0.070, 0.133)}
    for it in ("LEFT", "STRAIGHT", "RIGHT"):
        mp = np.mean(piv[it])
        dp, dn = DATA[it]
        print("RESULT %-10s %10.4f %10.3f %+10.4f %10.3f" % (it, mp, dp, mp-dp, dn), flush=True)
    print()
    print("RESULT 核心判据：模型 P(-|LEFT) 应接近 0.425，P(-|RIGHT) 应接近 0.070")
    print("RESULT   模型差 P(-|LEFT)-P(-|RIGHT) = %+.4f   数据差 = %+.3f" % (
        np.mean(piv["LEFT"]) - np.mean(piv["RIGHT"]), 0.425-0.070))

    # ---- 2) 全量生成评测 ----
    print()
    print("RESULT === 2) 全量生成评测（%d 条）===" % len(ev), flush=True)
    recs = []
    def parse_x(raw):
        s = raw.replace("<|action_start|>", "").replace("<|action_end|>", "").strip()
        if s.startswith(">"): s = s[1:]
        f = s.split(";")[0].split()
        if not f: return None
        return AT.parse_x_token(f[0])

    for k, i in enumerate(ev):
        enc, tgt = build(i, None)
        Lp = enc["input_ids"].shape[1]
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=40, do_sample=False,
                           eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        txt = tok.decode(g[0, Lp:], skip_special_tokens=False)
        tx = code_of(i)
        recs.append(dict(px=parse_x(txt), tx=tx, intent=samples[i].get("intent"),
                         start=is_start(i), raw=txt[:45]))
        if (k+1) % 100 == 0:
            print("RESULT   %d/%d" % (k+1, len(ev)), flush=True)

    def stat(name, sub):
        v = [r for r in sub if r["px"] is not None]
        if not v:
            print("RESULT %-22s (n=0)" % name); return
        pr = np.array([r["px"] for r in v]); tr = np.array([r["tx"] for r in v])
        nz = tr != 0
        line = "RESULT %-22s n=%-4d 命中=%.1f%% +-1=%.1f%% 基线0=%.1f%%" % (
            name, len(v), 100*np.mean(pr==tr), 100*np.mean(np.abs(pr-tr)<=1),
            100*np.mean(tr==0))
        if nz.sum() > 0:
            line += " [非零n=%d 命中=%.1f%% 符号=%.1f%%]" % (
                int(nz.sum()), 100*np.mean(pr[nz]==tr[nz]),
                100*np.mean(np.sign(pr[nz])==np.sign(tr[nz])))
        print(line, flush=True)

    print()
    stat("全部", recs)
    stat("转弯起始子集", [r for r in recs if r["start"]])
    for it in ("LEFT", "STRAIGHT", "RIGHT"):
        stat("intent=" + it, [r for r in recs if r["intent"] == it])
    print()
    print("RESULT === 3) 生成的 P(-|intent) vs 数据 ===")
    for it in ("LEFT", "STRAIGHT", "RIGHT"):
        sub = [r for r in recs if r["intent"] == it and r["px"] is not None]
        if not sub: continue
        n = len(sub)
        neg = sum(1 for r in sub if r["px"] < 0)
        pos = sum(1 for r in sub if r["px"] > 0)
        print("RESULT %-10s n=%-4d 生成P(-)=%.3f (数据 %.3f)  P(+)=%.3f (数据 %.3f)" % (
            it, n, neg/n, DATA[it][0], pos/n,
            {"LEFT": 0.088, "STRAIGHT": 0.073, "RIGHT": 0.453}[it]), flush=True)

    # ---- 4) 首 token 与符号分布 ----
    print()
    print("RESULT === 4) 预测 X 分布 ===")
    cx = collections.Counter(r["px"] for r in recs if r["px"] is not None)
    print("RESULT 预测: %s" % dict(sorted(cx.items())))
    ct = collections.Counter(r["tx"] for r in recs)
    print("RESULT 真值: %s" % dict(sorted(ct.items())))

    json.dump(recs, open(".tmp/_evalc_%s.json" % RUN, "w"), ensure_ascii=False)
    print("RESULT saved")


if __name__ == "__main__":
    main()