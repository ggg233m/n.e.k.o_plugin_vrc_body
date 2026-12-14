"""B 方案闭环：接真实 VLA 跑推理（2026-11-25）。

这是 B 方案闭环的第一步：用 M1 ep2 权重做真实推理，验证：
  1. 模型能从真实帧推理出动作块
  2. 符号规则能在真实输出上正确覆盖
  3. 闭环指标能采集

不接 VRChat（先不发送动作），只验证推理链路。
"""
import sys, time, json, re 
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
    from policy_b_mode import parse_block, apply_intent_rule, to_axes
    from policy_b_controller import FileIntentBoard
    from loop_metrics import MetricsRecorder

    RUN = sys.argv[1] if len(sys.argv) > 1 else "sft_M1_ep2"
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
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
    print("RESULT run=%s n=%d" % (RUN, N), flush=True)

    def build(i):
        msgs, tgt = build_messages(samples[i], n_history=5)
        head = msgs[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False, continue_final_message=True, add_generation_prompt=False)
        imgs = []
        for mm in msgs:
            if mm["role"] != "user": continue
            for part in mm["content"]:
                if part.get("type") == "image": imgs.append(Image.open(part["image"]).convert("RGB"))
        return proc(text=[p0 + TC + AT.ACTION_START], images=[imgs], return_tensors="pt", padding=True)

    # 黑板指向临时文件
    BP = ".tmp/_board_live.json"
    Path(BP).unlink(missing_ok=True)
    board = FileIntentBoard(BP, fallback="STRAIGHT")
    met = MetricsRecorder()
    sent = []

    # 模拟 LLM：每 10 步换一次 intent
    INTENTS = ["STRAIGHT", "LEFT", "STRAIGHT", "RIGHT"]
    seq = [0]
    def put(k):
        seq[0] += 1
        it = INTENTS[(k // 10) % len(INTENTS)]
        FileIntentBoard.write(BP, it, "", 30, seq[0])
        return it

    rows = []
    print("RESULT === 逐样本推理 + 符号规则 ===", flush=True)
    for k, i in enumerate(ev[:N]):
        it = put(k)
        enc = build(i)
        Lp = enc["input_ids"].shape[1]
        enc = {x: (v.to("xpu") if torch.is_tensor(v) else v) for x, v in enc.items()}
        t0 = time.perf_counter()
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=40, do_sample=False,
                           eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        dt = time.perf_counter() - t0
        txt = tok.decode(g[0, Lp:], skip_special_tokens=False)
        blk = parse_block(txt)
        if blk is None:
            print("RESULT   [%d] 解析失败 raw=%r" % (k, txt[:40]), flush=True)
            continue
        ruled = apply_intent_rule(blk, it)
        ax = to_axes(ruled)
        met.step(pos=None, vz_cmd=ax["vz"])
        # 真值
        tgt = build_messages(samples[i], n_history=5)[1]
        tb = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "").strip()
        tx = AT.parse_x_token(tb.split(" ")[0])
        rows.append(dict(k=k, i=i, intent=it, vla_x=blk["x"], applied_x=ruled["x"],
                         turn=ax["turn_deg"], vz=ax["vz"], tx=tx, dt=dt))
        if k < 8 or k % 10 == 0:
            print("RESULT   [%2d] intent=%-9s vla_x=%+d -> applied=%+d  turn=%+6.1f  vz=%.2f  tx=%+d  %.0f ms" % (
                k, it, blk["x"], ruled["x"], ax["turn_deg"], ax["vz"], tx, dt*1000), flush=True)

    print()
    print("RESULT === 汇总 ===")
    import numpy as np2
    dts = [r["dt"] for r in rows]
    print("RESULT   推理 %d 条, 平均 %.0f ms/条" % (len(rows), 1000*np2.mean(dts)))
    print("RESULT   平均 vz = %.2f m/s" % np2.mean([r["vz"] for r in rows]))
    for it in ("STRAIGHT", "LEFT", "RIGHT"):
        sub = [r for r in rows if r["intent"] == it]
        if not sub: continue
        print("RESULT   intent=%-9s n=%-2d  VLA输出x 平均=%+.2f  生效x 平均=%+.2f" % (
            it, len(sub), np2.mean([r["vla_x"] for r in sub]),
            np2.mean([r["applied_x"] for r in sub])))
    print()
    print("RESULT === 符号规则是否生效 ===")
    for it, sign in (("LEFT", -1), ("RIGHT", 1)):
        sub = [r for r in rows if r["intent"] == it]
        if not sub: continue
        ok = sum(1 for r in sub if np2.sign(r["applied_x"]) == sign)
        print("RESULT   %-6s 生效符号正确 %d/%d" % (it, ok, len(sub)))
    print()
    print("RESULT 指标:", json.dumps(met.snap(), ensure_ascii=False))


if __name__ == "__main__":
    main()