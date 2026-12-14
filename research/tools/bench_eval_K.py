"""K 组完整评测（2026-11-24）。

一次输出你要求的 5 项：
  1. `>` 后一位上 LEFT/RIGHT 的 P(-) 差
  2. 各 intent 下的符号准确率
  3. 转弯起始子集表现
  4. 首 token 分布
  5. X token 的边际熵 vs X_loss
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

    RUN = sys.argv[1] if len(sys.argv) > 1 else "sft_K"
    N_CF = int(sys.argv[2]) if len(sys.argv) > 2 else 40   # 反事实样本数
    N_EV = int(sys.argv[3]) if len(sys.argv) > 3 else 300  # 评测样本数
    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    TC = "\n\n</think>\n\n"
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_pitch_delta(samples)
    attach_history(samples, 5)
    attach_intent(samples)
    sp = np.load(".tmp/_split_world.npz")
    held = [str(x) for x in sp["held"]]
    ev = [int(i) for i in sp["eval"]]
    print("RESULT run=%s held=%s eval=%d" % (RUN, held, len(ev)), flush=True)

    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer
    base = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager")
    m = PeftModel.from_pretrained(base, ".venv_xpu/runs/%s/lora" % RUN).to("xpu")
    m.eval()
    ID_GT = tok.encode(">", add_special_tokens=False)[0]
    ID_PLUS = tok.encode("+", add_special_tokens=False)[0]
    ID_MINUS = tok.encode("-", add_special_tokens=False)[0]
    print("RESULT ids: >=%d +=%d -=%d" % (ID_GT, ID_PLUS, ID_MINUS), flush=True)

    def img_of(msgs):
        out = []
        for mm in msgs:
            if mm["role"] != "user":
                continue
            for part in mm["content"]:
                if part.get("type") == "image":
                    out.append(Image.open(part["image"]).convert("RGB"))
        return out

    def build(s, want=None, raw=False):
        msgs, tgt = build_messages(s, n_history=5)
        if want is not None:
            cur = msgs[-2]
            lu = cur["content"]
            if isinstance(lu, str):
                cur["content"] = [{"type": "text", "text": lu}]
                lu = cur["content"]
            for part in lu:
                if isinstance(part, dict) and part.get("type") == "text":
                    t = part["text"]
                    part["text"] = (re.sub(r"intent=\w+", "intent=" + want, t)
                                    if "intent=" in t
                                    else t.replace("last_x=", "intent=" + want + " last_x="))
        head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False,
                                      continue_final_message=True,
                                      add_generation_prompt=False)
        imgs = img_of(msgs)
        enc = proc(text=[p0 + TC + AT.ACTION_HEAD], images=[imgs],
                   return_tensors="pt", padding=True)
        enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
        return enc, tgt

    def fwd2(enc):
        """返回 (首位置 logits, 强制 `>` 后第二位 logits)。"""
        with torch.no_grad():
            o1 = m(**enc)
        l1 = o1.logits[0, -1, :].float()
        cur, am = enc["input_ids"], enc["attention_mask"]
        nxt = torch.full((cur.shape[0], 1), ID_GT, dtype=cur.dtype, device=cur.device)
        e2 = dict(enc)
        e2["input_ids"] = torch.cat([cur, nxt], dim=1)
        e2["attention_mask"] = torch.cat([am, torch.ones_like(nxt)], dim=1)
        if "mm_token_type_ids" in e2:
            e2["mm_token_type_ids"] = torch.cat([e2["mm_token_type_ids"], torch.zeros_like(nxt)], dim=1)
        with torch.no_grad():
            o2 = m(**e2)
        return l1, o2.logits[0, -1, :].float()

    # e3=expected code (int)，y=target code
    def code_of(tgt):
        body = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "").strip()
        return AT.parse_x_token(body.split(" ")[0])

    def is_start(s):
        h = s.get("hist") or []
        if not h: return False
        t = (h[-1] or {}).get("act_text") or ""
        v = t.replace("<|action_start|>", "").strip().split(" ")[0]
        return AT.parse_x_token(v) == 0 and s.get("intent") in ("LEFT", "RIGHT")

    # ---------- 1) 反事实：P(-) 差 ----------
    print()
    print("RESULT === 1) 反事实：`>` 后一位的 P(+/-) 按 intent ===", flush=True)
    picks = [i for i in ev if samples[i].get("intent") in ("LEFT", "RIGHT")][:N_CF]
    kls, dminus = [], []
    pminus_by = {"LEFT": [], "STRAIGHT": [], "RIGHT": []}
    for i in picks:
        s = samples[i]
        lg2 = {}
        for want in ("LEFT", "STRAIGHT", "RIGHT"):
            enc, _ = build(s, want)
            _, l2 = fwd2(enc)
            lg2[want] = l2
        a = torch.log_softmax(lg2["LEFT"], -1)
        b = torch.log_softmax(lg2["RIGHT"], -1)
        kls.append(float((a.exp() * (a - b)).sum()))
        for k in ("LEFT", "STRAIGHT", "RIGHT"):
            pminus_by[k].append(float(torch.softmax(lg2[k], -1)[ID_MINUS]))
        dminus.append(pminus_by["LEFT"][-1] - pminus_by["RIGHT"][-1])
    print("RESULT n=%d" % len(picks))
    print("RESULT KL(LEFT||RIGHT) 中位=%.6f 均值=%.6f max=%.6f" % (
        np.median(kls), np.mean(kls), np.max(kls)))
    print("RESULT P(-) 按 intent: L=%.4f S=%.4f R=%.4f" % (
        np.mean(pminus_by["LEFT"]), np.mean(pminus_by["STRAIGHT"]),
        np.mean(pminus_by["RIGHT"])))
    print("RESULT P(-) LEFT-RIGHT 差: 中位=%+.6f 均值=%+.6f" % (
        np.median(dminus), np.mean(dminus)))
    print("RESULT 判据: 差 > +0.02 => intent 生效")

    # ---------- 2/3/4) 生成评测 ----------
    print()
    print("RESULT === 2/3/4) 生成评测（%d 条）===" % N_EV, flush=True)
    ev2 = ev[:N_EV]
    recs = []
    for k, i in enumerate(ev2):
        s = samples[i]
        enc, tgt = build(s, None, raw=True)
        Lp = enc["input_ids"].shape[1]
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=40, do_sample=False,
                           eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        txt = tok.decode(g[0, Lp:], skip_special_tokens=False)
        body = txt.replace(AT.ACTION_START, "").replace(AT.ACTION_END, "").strip()
        p = body.split(";")[0].split()
        px = AT.parse_x_token(p[0]) if p else None
        recs.append(dict(i=i, px=px, tx=code_of(tgt),
                         intent=s.get("intent"), start=is_start(s), raw=txt[:40]))
        if (k+1) % 50 == 0:
            print("RESULT   %d/%d" % (k+1, len(ev2)), flush=True)

    def stat(name, sub):
        v = [r for r in sub if r["px"] is not None]
        if not v:
            print("RESULT %-20s (n=0)" % name); return
        pr = np.array([r["px"] for r in v]); tr = np.array([r["tx"] for r in v])
        nz = tr != 0
        line = "RESULT %-20s n=%-4d 命中=%.1f%% +-1=%.1f%% 基线0=%.1f%%" % (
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

    # ---------- 4) 首 token 分布 ----------
    print()
    print("RESULT === 4) 首 token 分布（预测 vs 真值）===")
    cp = collections.Counter(r["raw"][:1] for r in recs)
    ct = collections.Counter(); 
    for r in recs:
        t = r["tx"]
        ct["+" if t > 0 else ("-" if t < 0 else "0")] += 1
    print("RESULT 预测首字符: %s" % dict(cp.most_common(6)))
    print("RESULT 真值符号分布: %s" % dict(ct))

    # ---------- 5) 边际熵 ----------
    print()
    print("RESULT === 5) X token 的边际熵（先验）===")
    codes = []
    for i in ev:
        codes.append(code_of(build_messages(samples[i], n_history=5)[1]))
    cc = collections.Counter(codes)
    n = len(codes)
    H = -sum((v/n) * np.log(v/n) for v in cc.values())
    print("RESULT 预测集 X 分布: %s" % dict(sorted(cc.items())))
    print("RESULT 边际熵 H(X) = %.4f nat = %.4f bit" % (H, H/np.log(2)))
    print("RESULT 若模型的 X_loss ≈ H，说明只学到先验")
    print("RESULT 注意：X 是 2 token（符号+数字），X_loss 是 token 级 CE，不能直接和 H(X) 比")
    # token 级熵
    sign_c = collections.Counter("+" if c > 0 else ("-" if c < 0 else "+") for c in codes)
    digit_c = collections.Counter(str(abs(c)) for c in codes)
    H1 = -sum((v/n)*np.log(v/n) for v in sign_c.values())
    H2 = -sum((v/n)*np.log(v/n) for v in digit_c.values())
    print("RESULT 符号位 (label[1]) 分布: %s  H=%.4f" % (dict(sign_c), H1))
    print("RESULT 数字位 (label[2]) 分布: %s  H=%.4f" % (dict(sorted(digit_c.items())), H2))
    print("RESULT token 级先验下界 ≈ (H1+H2)/2 = %.4f" % ((H1+H2)/2))

    json.dump(recs, open(".tmp/_evalK.json", "w"), ensure_ascii=False)
    print("RESULT saved .tmp/_evalK.json")


if __name__ == "__main__":
    main()