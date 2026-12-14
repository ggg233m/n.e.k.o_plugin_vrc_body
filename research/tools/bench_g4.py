# -*- coding: utf-8 -*-
"""G4 评测（2026-12-02）。部署条件：dropout=0，完整历史，free 模式预填 <think>。"""
import sys, json, re, base64, urllib.request, collections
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

samples = T.build_index(DS, None)
attach_pitch_delta(samples); attach_history(samples, 20)
attach_goto(samples, PACK, verbose=False)
sp = np.load(SPLIT)
ev = [int(x) for x in sp["eval"]]
print("RESULT eval %d" % len(ev), flush=True)

def X_of(i):
    b = build_messages(samples[i], n_history=0)[1]
    b = b[len(AT.ACTION_START):].replace(AT.ACTION_END, "").strip()
    return AT.parse_x_token(b.split(" ")[0])
def lastx(i):
    h = samples[i].get("hist") or []
    if not h: return None
    t = (h[-1] or {}).get("act_text") or ""
    return AT.parse_x_token(t.replace("<|action_start|>", "").strip().split(" ")[0])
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
    body = dict(messages=build(i, prefill), n_predict=90, temperature=0.0, cache_prompt=False)
    req = urllib.request.Request("http://127.0.0.1:18100/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"].strip()

VERB = re.compile(r"^(walk forward|turn left in place|turn right in place|turn left|turn right|stand still|hold position|pause here|continue forward|move straight ahead|steer left|steer right|angle left|angle right|swing left|swing right|rotate left|rotate right|walk on)", re.I)
SW = ("walk forward","continue forward","move straight ahead","walk on","stand still","hold position","pause here")
def verb_of(s):
    m = VERB.match((s or "").strip().lower())
    return m.group(1).lower() if m else "(other)"

rows = []
fail = 0
for k, i in enumerate(ev):
    t = X_of(i)
    if t is None: continue
    l = lastx(i)
    try:
        raw = ask(i, "<think>")
        full = "<think>" + raw
        m = re.search(r"<\|action_start\|>\s*([+-]?\d+)", full)
        p = AT.parse_x_token(m.group(1)) if m else None
        if p is None:
            fail += 1; continue
        mt = re.search(r"<think>(.*?)</think>", full, re.S)
        rows.append(dict(pred=int(p), true=int(t), last=(None if l is None else int(l)),
                         kind=samples[i].get("clause_kind"), gen_think=(mt.group(1).strip() if mt else "")))
    except Exception:
        fail += 1
    if (k+1) % 200 == 0:
        print("RESULT   %d/%d (fail %d)" % (k+1, len(ev), fail), flush=True)

print()
print("RESULT 解析失败 %d / %d ; 成功 %d" % (fail, len(ev), len(rows)), flush=True)
n = len(rows)
a = np.array([r["pred"] for r in rows]); b = np.array([r["true"] for r in rows])
lm = np.array([r["last"] if r["last"] is not None else 0 for r in rows])
base0 = float(np.mean(b == 0)); acc = float(np.mean(a == b)); accc = float(np.mean(lm == b))

print()
print("RESULT ======== 主表（n=%d）========" % n, flush=True)
print("RESULT   G4 free      命中=%.1f%%" % (100*acc), flush=True)
print("RESULT   照抄 last_x  命中=%.1f%%" % (100*accc), flush=True)
print("RESULT   全猜 0       命中=%.1f%%" % (100*base0), flush=True)
print("RESULT   G4 相对照抄  %+.1f 点" % (100*(acc-accc)), flush=True)
nz = b != 0
print("RESULT   非零 n=%d  G4符号=%.1f%%  照抄符号=%.1f%%" % (
    int(nz.sum()), 100*np.mean(np.sign(a[nz])==np.sign(b[nz])), 100*np.mean(np.sign(lm[nz])==np.sign(b[nz]))), flush=True)

print()
print("RESULT ======== 三指标 ========", flush=True)
onset=(lm==0)&(b!=0); keep0=(lm==0)&(b==0); keep1=(lm!=0)&(b!=0); offset=(lm!=0)&(b==0)
print("RESULT 1) 起转率 onset n=%d   G4=%.1f%%   照抄=0.0%%" % (int(onset.sum()), 100*np.mean(a[onset]!=0)), flush=True)
print("RESULT 2) 保持不动误起率 keep0 n=%d  G4=%.1f%%  照抄=0.0%%" % (int(keep0.sum()), 100*np.mean(a[keep0]!=0)), flush=True)
print("RESULT 3) 总分             G4=%.1f%%   照抄=%.1f%%" % (100*acc, 100*accc), flush=True)
print("RESULT 附 offset n=%d G4=%.1f%%  keep1 n=%d G4=%.1f%% 照抄=%.1f%%" % (
    int(offset.sum()), 100*np.mean(a[offset]==0),
    int(keep1.sum()), 100*np.mean(a[keep1]==b[keep1]), 100*np.mean(lm[keep1]==b[keep1])), flush=True)

print()
print("RESULT ======== onset 生成的 think 动词 ========", flush=True)
on = [r for r in rows if (r["last"] or 0)==0 and r["true"]!=0 and r["gen_think"]]
if on:
    cc = collections.Counter(verb_of(r["gen_think"]) for r in on)
    sw = sum(cc.get(v,0) for v in SW)
    print("RESULT   n=%d  still/walk=%.1f%%  turn=%.1f%%" % (len(on), 100*sw/len(on), 100*(len(on)-sw)/len(on)), flush=True)
    for v, c in cc.most_common(6):
        print("RESULT     %-22s %d" % (v, c), flush=True)
    tr = [r for r in on if verb_of(r["gen_think"]) not in SW]
    if tr:
        print("RESULT   写 turn 的 %d 条里动作也转 = %.1f%%" % (len(tr), 100*np.mean([r["pred"]!=0 for r in tr])), flush=True)

Path(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_g4_eval.json").write_text(
    json.dumps(rows, ensure_ascii=False), encoding="utf-8")
print()
print("RESULT done", flush=True)
