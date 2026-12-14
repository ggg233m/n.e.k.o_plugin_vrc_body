"""H 组评测：留出世界 + 官方格式解析（2026-11-24）。"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "tools"))


def main():
    import numpy as np, torch, functools, re
    from PIL import Image
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import PeftModel
    import train_policy_lora as T
    import action_text as AT
    from sft_corpus import attach_history, attach_intent, attach_pitch_delta, build_messages

    RUN = sys.argv[1] if len(sys.argv) > 1 else "sft_H"
    BS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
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

    def is_start(s):
        h = s.get("hist") or []
        if not h: return False
        t = (h[-1] or {}).get("act_text") or ""
        body = t.replace("<|action_start|>", "").strip()
        v = body.split(" ")[0]
        xv = AT.parse_x_token(v)
        return xv == 0 and s.get("intent") in ("LEFT", "RIGHT")

    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer
    # 预构建 prompt
    t0 = __import__("time").time()
    items = []
    for i in ev:
        s = samples[i]
        msgs, tgt = build_messages(s, n_history=5)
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
        tx = int(AT.to_action_text(s["act"], s["mask"], total_pitch_rad=s["dpitch"])[1]["mouse_x"])
        ty = int(AT.to_action_text(s["act"], s["mask"], total_pitch_rad=s["dpitch"])[1]["mouse_y"])
        # 必须与训练一致：ACTION_START 后换行（否则 label 错位，见 action_text 注释）
        items.append((i, p0 + TC + AT.ACTION_PREFIX, imgs, tx, ty, is_start(s)))
    print("RESULT 预处理 %.1fs" % (__import__("time").time()-t0), flush=True)

    base = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager")
    m = PeftModel.from_pretrained(base, ".venv_xpu/runs/%s/lora" % RUN).to("xpu")
    m.eval()

    recs = []
    t1 = __import__("time").time()
    for b0 in range(0, len(items), BS):
        chunk = items[b0:b0+BS]
        enc = proc(text=[c[1] for c in chunk], images=[c[2] for c in chunk],
                   return_tensors="pt", padding=True, padding_side="left")
        Lp = enc["input_ids"].shape[1]
        enc = {x:(v.to("xpu") if torch.is_tensor(v) else v) for x,v in enc.items()}
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=40, do_sample=False,
                           eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        for k in range(len(chunk)):
            txt = tok.decode(g[k, Lp:], skip_special_tokens=False)
            body = txt.replace(AT.ACTION_START, "").replace(AT.ACTION_END, "").strip()
            parts = body.split(";")
            head = parts[0].split() if parts else []
            px = AT.parse_x_token(head[0]) if len(head) > 0 else None
            py = AT.parse_x_token(head[1]) if len(head) > 1 else None
            # 6 组键
            kg = [p.strip() for p in parts[1:7]]
            recs.append(dict(i=chunk[k][0], px=px, py=py, tx=chunk[k][3], ty=chunk[k][4],
                            kg=kg, start=chunk[k][5], raw=txt[:60]))
        if (b0//BS+1) % 10 == 0:
            print("RESULT   %d/%d %.0fs" % (len(recs), len(items), __import__("time").time()-t1), flush=True)

    def stat(name, sub, pk, tk):
        v = [r for r in sub if r[pk] is not None]
        if not v:
            print("RESULT %-20s (n=0)" % name); return
        pred = np.array([r[pk] for r in v]); true = np.array([r[tk] for r in v])
        nz = true != 0
        line = "RESULT %-20s n=%-4d 命中=%.1f%% +-1=%.1f%% MAE=%.2f 基线0=%.1f%%" % (
            name, len(v), 100*np.mean(pred==true), 100*np.mean(np.abs(pred-true)<=1),
            np.abs(pred-true).mean(), 100*np.mean(true==0))
        if nz.sum() > 0:
            line += " [非零n=%d 命中=%.1f%% +-1=%.1f%% 符号=%.1f%%]" % (
                int(nz.sum()), 100*np.mean(pred[nz]==true[nz]),
                100*np.mean(np.abs(pred[nz]-true[nz])<=1),
                100*np.mean(np.sign(pred[nz])==np.sign(true[nz])))
        print(line, flush=True)

    n = len(recs)
    ok = sum(1 for r in recs if r["px"] is not None)
    print("RESULT === 格式 === 可解析 %d/%d = %.1f%%" % (ok, n, 100*ok/n))
    print("RESULT === X（转向）===")
    stat("全部", recs, "px", "tx")
    stat("转弯起始(口径)", [r for r in recs if r["start"]], "px", "tx")
    print("RESULT === Y（上下视角）===")
    stat("全部", recs, "py", "ty")

    # 预测值分布
    from collections import Counter
    cx = Counter(r["px"] for r in recs if r["px"] is not None)
    cy = Counter(r["py"] for r in recs if r["py"] is not None)
    print("RESULT X 预测分布: %s" % dict(sorted(cx.items())[:12]))
    print("RESULT Y 预测分布: %s" % dict(sorted(cy.items())[:12]))
    # 键模式
    kp = Counter()
    for r in recs:
        kp["".join("W" if "W" in g else ("S" if "S" in g else ".") for g in r["kg"])] += 1
    print("RESULT 键模式前 6: %s" % dict(kp.most_common(6)))
    json.dump([{k:v for k,v in r.items()} for r in recs],
              open(".tmp/_eval_%s.json" % RUN, "w"), ensure_ascii=False)
    print("RESULT saved")


if __name__ == "__main__":
    main()