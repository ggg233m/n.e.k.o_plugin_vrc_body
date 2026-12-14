"""留出世界评测（2026-11-24）。"""
import sys, json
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

    RUN = sys.argv[1] if len(sys.argv) > 1 else "sft_Bw"
    SPLIT = sys.argv[2] if len(sys.argv) > 2 else ".tmp/_split_world.npz"

    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    TC = "\n\n</think>\n\n"
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_history(samples, 5)
    attach_intent(samples)
    sp = np.load(SPLIT)
    ev = [int(i) for i in sp["eval"]]
    print("RESULT run=%s  eval=%d  held=%s" % (RUN, len(ev), list(sp["held"])), flush=True)

    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer
    base = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager")
    m = PeftModel.from_pretrained(base, ".venv_xpu/runs/%s/lora" % RUN).to("xpu")
    m.eval()

    def is_start(s):
        h = s.get("hist") or []
        lx = None
        if h:
            t = (h[-1] or {}).get("act_text") or ""
            v = t.replace("<|action_start|>", "").strip().split(" ")[0]
            try:
                lx = int(v)
            except Exception:
                lx = None
        return lx == 0 and s.get("intent") in ("LEFT", "RIGHT")

    recs = []
    for k, i in enumerate(ev):
        s = samples[i]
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
            g = m.generate(**enc, max_new_tokens=32, do_sample=False,
                           eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        txt = tok.decode(g[0, Lx:], skip_special_tokens=False)
        dec = AT.decode_action_text(AT.ACTION_START + txt)
        tx = int(AT.to_action_text(s["act"], s["mask"])[1]["mouse_x"])
        first = txt.replace(AT.ACTION_START, "").strip().split(" ")[0]
        try:
            px = int(first)
        except Exception:
            px = None
        recs.append(dict(i=i, px=px, tx=tx, ok=(dec is not None),
                        start=is_start(s), sid=s["sid"]))
        if (k + 1) % 100 == 0:
            print("RESULT   %d/%d" % (k + 1, len(ev)), flush=True)

    n = len(recs)
    nok = sum(1 for r in recs if r["ok"])
    print()
    print("RESULT === 格式 ===")
    print("RESULT 可解析 %d/%d = %.1f%%" % (nok, n, 100 * nok / n))

    def stat(name, sub):
        if not sub:
            print("RESULT %-22s (n=0)" % name)
            return
        v = [r for r in sub if r["px"] is not None]
        if not v:
            print("RESULT %-22s (n=0 可解析)" % name)
            return
        pred = np.array([r["px"] for r in v])
        true = np.array([r["tx"] for r in v])
        exact = np.mean(pred == true)
        near = np.mean(np.abs(pred - true) <= 1)
        mae = np.abs(pred - true).mean()
        nz = true != 0
        base0 = np.mean(true == 0)
        line = "RESULT %-22s n=%-4d 命中=%.1f%% +-1=%.1f%% MAE=%.2f 基线0=%.1f%%" % (
            name, len(v), 100*exact, 100*near, mae, 100*base0)
        if nz.sum() > 0:
            sign = np.mean(np.sign(pred[nz]) == np.sign(true[nz]))
            enz = np.mean(pred[nz] == true[nz])
            nnz = np.mean(np.abs(pred[nz] - true[nz]) <= 1)
            line += " [非零n=%d 命中=%.1f%% +-1=%.1f%% 符号=%.1f%%]" % (
                int(nz.sum()), 100*enz, 100*nnz, 100*sign)
        print(line, flush=True)

    print()
    print("RESULT === X 准确率（留出世界）===")
    stat("全部", recs)
    stat("转弯起始子集", [r for r in recs if r["start"]])
    stat("非转弯起始", [r for r in recs if not r["start"]])

    json.dump(recs, open(".tmp/_eval_%s.json" % RUN, "w"), ensure_ascii=False)
    print("RESULT 已保存 .tmp/_eval_%s.json" % RUN)


if __name__ == "__main__":
    main()