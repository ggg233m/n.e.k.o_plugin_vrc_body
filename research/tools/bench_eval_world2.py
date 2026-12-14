"""留出世界评测（批量版，2026-11-24）。

优化：
  * 预先构建全部 prompt 和图片（避免 generate 循环里做 CPU 工作）
  * 分批 generate（batch=4），提高 GPU 利用率
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "tools"))


def main():
    import numpy as np, torch, functools, time
    from PIL import Image
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import PeftModel
    import train_policy_lora as T
    import action_text as AT
    from sft_corpus import attach_history, attach_intent, build_messages

    RUN = sys.argv[1] if len(sys.argv) > 1 else "sft_Bw"
    BS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    TC = "\n\n</think>\n\n"
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_history(samples, 5)
    attach_intent(samples)
    sp = np.load(".tmp/_split_world.npz")
    ev = [int(i) for i in sp["eval"]]
    print("RESULT run=%s eval=%d held=%s" % (RUN, len(ev), [str(x) for x in sp["held"]]), flush=True)

    def is_start(s):
        # 2026-11-24：X 编码改成希腊字母，用 LETTER_TO_X 解析；
        # 之前用 int() 会全部失败，导致转弯起始子集 n=0。
        h = s.get("hist") or []
        if not h:
            return False
        t = (h[-1] or {}).get("act_text") or ""
        v = t.replace("<|action_start|>", "").strip().split(" ")[0]
        if v in AT.LETTER_TO_X:
            lx = AT.LETTER_TO_X[v]
        else:
            try:
                lx = int(v)
            except Exception:
                return False
        return lx == 0 and s.get("intent") in ("LEFT", "RIGHT")

    t0 = time.time()
    items = []
    for i in ev:
        s = samples[i]
        msgs, tgt = build_messages(s, n_history=5)
        head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc_holder[0].apply_chat_template(head, tokenize=False,
                                               continue_final_message=True,
                                               add_generation_prompt=False)
        imgs = []
        for mm in msgs:
            if mm["role"] != "user":
                continue
            for part in mm["content"]:
                if part.get("type") == "image":
                    imgs.append(Image.open(part["image"]).convert("RGB"))
        items.append((i, p0 + TC + AT.ACTION_START, imgs,
                      int(AT.to_action_text(s["act"], s["mask"])[1]["mouse_x"]),
                      is_start(s)))
    print("RESULT 预处理 %.1fs" % (time.time() - t0), flush=True)

    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer
    base = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager")
    m = PeftModel.from_pretrained(base, ".venv_xpu/runs/%s/lora" % RUN).to("xpu")
    m.eval()
    
    recs = []
    t1 = time.time()
    for b0 in range(0, len(items), BS):
        chunk = items[b0:b0 + BS]
        texts = [c[1] for c in chunk]
        imgs_list = [c[2] for c in chunk]
        enc = proc(text=texts, images=imgs_list, return_tensors="pt",
                   padding=True, padding_side="left")
        Lp = enc["input_ids"].shape[1]
        enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=32, do_sample=False,
                           eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        for k in range(len(chunk)):
            txt = tok.decode(g[k, Lp:], skip_special_tokens=False)
            dec = AT.decode_action_text(AT.ACTION_START + txt)
            first = txt.replace(AT.ACTION_START, "").strip().split(" ")[0]
            if first in AT.LETTER_TO_X:
                px = AT.LETTER_TO_X[first]
            else:
                try:
                    px = int(first)
                except Exception:
                    px = None
            recs.append(dict(i=chunk[k][0], px=px, tx=chunk[k][3],
                            ok=(dec is not None), start=chunk[k][4]))
        if (b0 // BS + 1) % 10 == 0:
            print("RESULT   %d/%d  %.0fs" % (len(recs), len(items), time.time() - t1), flush=True)

    n = len(recs)
    nok = sum(1 for r in recs if r["ok"])
    print("RESULT === 格式 === 可解析 %d/%d = %.1f%%" % (nok, n, 100 * nok / n))

    def stat(name, sub):
        v = [r for r in sub if r["px"] is not None]
        if not v:
            print("RESULT %-18s (n=0)" % name)
            return
        pred = np.array([r["px"] for r in v]); true = np.array([r["tx"] for r in v])
        nz = true != 0
        line = "RESULT %-18s n=%-4d 命中=%.1f%% +-1=%.1f%% MAE=%.2f 基线0=%.1f%%" % (
            name, len(v), 100*np.mean(pred==true), 100*np.mean(np.abs(pred-true)<=1),
            np.abs(pred-true).mean(), 100*np.mean(true==0))
        if nz.sum() > 0:
            line += " [非零n=%d 命中=%.1f%% +-1=%.1f%% 符号=%.1f%%]" % (
                int(nz.sum()), 100*np.mean(pred[nz]==true[nz]),
                100*np.mean(np.abs(pred[nz]-true[nz])<=1),
                100*np.mean(np.sign(pred[nz])==np.sign(true[nz])))
        print(line, flush=True)

    print()
    print("RESULT === X 准确率（留出世界）===")
    stat("全部", recs)
    stat("转弯起始子集", [r for r in recs if r["start"]])
    stat("非转弯起始", [r for r in recs if not r["start"]])
    json.dump(recs, open(".tmp/_eval_%s.json" % RUN, "w"), ensure_ascii=False)
    print("RESULT 已保存 .tmp/_eval_%s.json" % RUN)


proc_holder = [None]
if __name__ == "__main__":
    from transformers import AutoProcessor
    proc_holder[0] = AutoProcessor.from_pretrained(
        r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    main()