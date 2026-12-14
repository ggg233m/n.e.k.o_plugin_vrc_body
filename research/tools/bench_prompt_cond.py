"""提示词条件化测试：模型到底读不读 prompt（2026-11-23）。

关键对照（按敏感度递增）：
  A. GAME_NAME = VRChat（基线）
  B. GAME_NAME = Doom Battle-1（换游戏名）
  C. GAME_NAME = Minecraft（换游戏名）
  D. 加任务 "turn left"
  E. 加任务 "turn right"

度量：
  1. 首 token 的 top-5 分布（比完整生成更敏感）
  2. 首 token logits 的 KL 散度（量化差异）
  3. 完整生成的动作串

若 A vs B 有差异 => 模型确实条件化 prompt（我的「完全忽略」结论就错了）
若 D vs E 无差异 => 任务级指令不起作用（游戏级条件化存在，任务级不存在）
"""
import sys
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
    from sft_corpus import attach_history, build_messages, build_system

    mq.torch_chunk_gated_delta_rule = functools.partial(
        mq.torch_chunk_gated_delta_rule, chunk_size=384)
    TC = "\n\n</think>\n\n"
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_history(samples, 5)
    MD = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
    proc = AutoProcessor.from_pretrained(MD)
    tok = proc.tokenizer

    base = AutoModelForImageTextToText.from_pretrained(
        MD, dtype=torch.bfloat16, attn_implementation="eager")
    m = PeftModel.from_pretrained(base, r".venv_xpu\runs\sft_v4fix\lora").to("xpu")
    m.eval()

    s = samples[50]
    msgs, tgt = build_messages(s, n_history=5)
    imgs = []
    for mm in msgs:
        if mm["role"] != "user": continue
        for part in mm["content"]:
            if part.get("type") == "image": imgs.append(Image.open(part["image"]).convert("RGB"))

    sp0 = build_system(5)
    def rep(name):
        return sp0.replace("currently playing VRChat", "currently playing " + name)

    conds = {
        "A VRChat": rep("VRChat"),
        "B Doom": rep("Doom Battle-1"),
        "C Minecraft": rep("Minecraft"),
        "D +left": rep("VRChat").replace("**Game Rules**", "**Game Rules**\n- The goal is to turn LEFT immediately."),
        "E +right": rep("VRChat").replace("**Game Rules**", "**Game Rules**\n- The goal is to turn RIGHT immediately."),
        "F +straight": rep("VRChat").replace("**Game Rules**", "**Game Rules**\n- The goal is to walk STRAIGHT forward."),
    }

    first_logits = {}
    for name, sp in conds.items():
        msgs2 = [{"role": "system", "content": sp}] + msgs[1:]
        head = msgs2[:-1] + [{"role": "assistant", "content": "<think>"}]
        p0 = proc.apply_chat_template(head, tokenize=False,
                                      continue_final_message=True,
                                      add_generation_prompt=False)
        full = p0 + TC + AT.ACTION_START
        enc = proc(text=[full], images=[imgs], return_tensors="pt", padding=True)
        Lx = int(enc["attention_mask"][0].sum())
        enc = {k: (v.to("xpu") if torch.is_tensor(v) else v) for k, v in enc.items()}
        with torch.no_grad():
            out = m(**enc)
        lg = out.logits[0, -1, :].float().cpu()
        first_logits[name] = lg
        top = torch.topk(lg, 5)
        toks = [repr(tok.decode([int(i)])) for i in top.indices]
        print("RESULT [%s] top5: %s" % (name, " ".join(toks)), flush=True)

        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=28, do_sample=False,
                           eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        txt = tok.decode(g[0, Lx:], skip_special_tokens=False)
        print("RESULT [%s] gen : %r" % (name, txt), flush=True)
        print(flush=True)

    def kl(a, b):
        pa = torch.log_softmax(first_logits[a], -1)
        pb = torch.log_softmax(first_logits[b], -1)
        return float((pa.exp() * (pa - pb)).sum())

    print("RESULT === 首 token 分布的 KL 散度 ===")
    print("RESULT A vs B (换游戏名) = %.4f" % kl("A VRChat", "B Doom"), flush=True)
    print("RESULT A vs C (换游戏名) = %.4f" % kl("A VRChat", "C Minecraft"), flush=True)
    print("RESULT D vs E (换任务)   = %.4f" % kl("D +left", "E +right"), flush=True)
    print("RESULT D vs F (换任务)   = %.4f" % kl("D +left", "F +straight"), flush=True)


if __name__ == "__main__":
    main()