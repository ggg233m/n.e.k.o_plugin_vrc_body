# -*- coding: utf-8 -*-
"""G2 在 G4 的 215 误起帧上的 think（2026-12-02）。

目的：区分两种可能
  A) G2 也写 turn  -> think 问题一直都在，dropout 只是暴露
  B) G2 写的是对的 -> think 依赖历史动作判断「刚才在转没转」，dropout 拿走了线索
"""
import sys, json, collections, base64, urllib.request, re
sys.path.insert(0, r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\research\tools")
from pathlib import Path
import numpy as np
import action_text as AT
from sft_corpus import attach_pitch_delta, attach_history, build_messages
from sft_goto import attach_goto
import train_policy_lora as T

DS = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
PACK = r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_clause_pack\answer_key_v3.json"
SPLIT = r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_split_goto_v3.npz"
PORT = 18100

fp = json.loads(Path(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_fp215.json").read_text())
print("RESULT 待测误起帧 %d" % len(fp), flush=True)

samples = T.build_index(DS, None)
attach_pitch_delta(samples); attach_history(samples, 20)
attach_goto(samples, PACK, verbose=False)

def b64(p): return base64.b64encode(Path(p).read_bytes()).decode()

def build(i, prefill):
    msgs, _ = build_messages(samples[i], n_history=20, hist_img=3, numeric_dropout=0.0)
    n = len(msgs)
    out = [{"role": "system", "content": msgs[0]["content"]}]
    for k in range(1, n-1):
        mm = msgs[k]; c = mm["content"]
        if isinstance(c, str):
            out.append({"role": mm["role"], "content": c})
        else:
            parts = []
            for p in c:
                if p.get("type") == "text":
                    parts.append({"type": "text", "text": p["text"]})
                elif p.get("type") == "image":
                    parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64(p["image"])}})
            out.append({"role": mm["role"], "content": parts})
    out.append({"role": "assistant", "content": prefill})
    return out

def ask(i, prefill="<think>"):
    body = dict(messages=build(i, prefill), n_predict=80, temperature=0.0, cache_prompt=False)
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT,
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"].strip()

TURN_V = ("turn", "swing", "rotate", "steer", "angle")
SW_V = ("walk", "move", "continue", "stand", "hold", "pause")
def verb(s):
    s = (s or "").strip().lower()
    if s.startswith("<think>"): s = s[7:]
    w = s.split()[0] if s.split() else ""
    if w in TURN_V: return "TURN"
    if w in SW_V: return "SW"
    return "(other)"

res = []
for k, i in enumerate(fp):
    lab = (samples[i].get("think") or "").strip()
    try:
        raw = ask(i, "<think>")
        full = "<think>" + raw
        mt = re.search(r"<think>(.*?)</think>", full, re.S)
        th = mt.group(1).strip() if mt else raw[:60]
        m = re.search(r"<\|action_start\|>\s*([+-]?\d+)", full)
        p = AT.parse_x_token(m.group(1)) if m else None
        res.append(dict(idx=i, label=lab, gen=th, pred=p))
    except Exception as e:
        res.append(dict(idx=i, label=lab, gen="(ERR)", pred=None))
    if (k+1) % 50 == 0:
        print("RESULT   %d/%d" % (k+1, len(fp)), flush=True)

print()
print("RESULT === G2 在 215 误起帧上的 think 动词 ===", flush=True)
c = collections.Counter((verb(r["label"]), verb(r["gen"])) for r in res)
for (a, b_), n in c.most_common():
    print("RESULT   label=%-6s G2 gen=%-6s  %d" % (a, b_, n), flush=True)
n_turn = sum(n for (a, b_), n in c.items() if b_ == "TURN")
n_sw = sum(n for (a, b_), n in c.items() if b_ == "SW")
print()
print("RESULT   G2 生成 TURN = %d (%.0f%%)" % (n_turn, 100*n_turn/len(res)), flush=True)
print("RESULT   G2 生成 SW   = %d (%.0f%%)" % (n_sw, 100*n_sw/len(res)), flush=True)
print()
print("RESULT === 判据 ===", flush=True)
if n_turn >= 0.8*len(res):
    print("RESULT   G2 也大写 turn -> think 问题一直都在，dropout 只是暴露", flush=True)
elif n_sw >= 0.5*len(res):
    print("RESULT   G2 多写 SW -> think 依赖历史动作，dropout 拿走了线索", flush=True)
else:
    print("RESULT   混合，需细分", flush=True)

print()
print("RESULT === 样例 ===", flush=True)
for r in res[:8]:
    print("RESULT   idx=%-6d label=%-6s gen=%-6s pred=%s" % (
        r["idx"], verb(r["label"]), verb(r["gen"]), r["pred"]), flush=True)
    print("RESULT     label=%r" % r["label"][:56], flush=True)
    print("RESULT     gen2 =%r" % r["gen"][:56], flush=True)

Path(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_g2_on_fp215.json").write_text(
    json.dumps(res), encoding="utf-8")
print()
print("RESULT done", flush=True)
