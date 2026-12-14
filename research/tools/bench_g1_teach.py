import sys, json, base64, urllib.request, re
sys.path.insert(0, r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\research\tools")
from pathlib import Path
import numpy as np
import action_text as AT
from sft_corpus import attach_pitch_delta, attach_history, build_messages
from sft_goto import attach_goto
import train_policy_lora as T

ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
samples = T.build_index(ds, None)
attach_pitch_delta(samples)
attach_history(samples, 20)
attach_goto(samples, r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_clause_pack\answer_key_final.json", verbose=False)
sp = np.load(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_split_goto.npz")
ev = [int(x) for x in sp["eval"]]
print("RESULT eval %d" % len(ev))

def b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode()

def build(i, prefill):
    msgs, tgt = build_messages(samples[i], n_history=20, hist_img=3, numeric_dropout=0.5)
    n = len(msgs)
    out = [{"role": "system", "content": msgs[0]["content"]}]
    for k in range(1, n - 1):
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
    return out, tgt

def ask(i, prefill, n=90):
    ms, tgt = build(i, prefill)
    body = dict(messages=ms, n_predict=n, temperature=0.0, cache_prompt=False)
    req = urllib.request.Request("http://127.0.0.1:18100/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"].strip(), tgt

def px(t):
    m = re.search(r"<\|action_start\|>\s*([+-]?\d+)", t)
    return AT.parse_x_token(m.group(1)) if m else None

def tx(tgt):
    b = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "").strip()
    return AT.parse_x_token(b.split(" ")[0])

def lastx(i):
    h = samples[i].get("hist") or []
    if not h:
        return None
    t = (h[-1] or {}).get("act_text") or ""
    return AT.parse_x_token(t.replace("<|action_start|>", "").strip().split(" ")[0])

N = 400
pick = ev[::max(1, len(ev)//N)][:N]
print("RESULT 每组评 %d 条（含全部起转/停转）" % len(pick), flush=True)

# 先挑出 onset/offset，确保被包含
onset_idx, offset_idx = [], []
for i in ev:
    l = lastx(i); t = tx(build_messages(samples[i], n_history=0)[1])
    if l is None or t is None:
        continue
    if int(l) == 0 and int(t) != 0:
        onset_idx.append(i)
    elif int(l) != 0 and int(t) == 0:
        offset_idx.append(i)
print("RESULT 全 eval: onset %d, offset %d" % (len(onset_idx), len(offset_idx)), flush=True)
pick = sorted(set(pick) | set(onset_idx) | set(offset_idx))
print("RESULT 实际评 %d 条" % len(pick), flush=True)

MODES = [
    ("A_free", "<think>"),
    ("B_teach", None),   # 用训练标签的 think
]
res = {m: [] for m, _ in MODES}
for k, i in enumerate(pick):
    l = lastx(i)
    t = tx(build_messages(samples[i], n_history=0)[1])
    if t is None:
        continue
    th = (samples[i].get("think") or "").strip()
    for m, pf in MODES:
        pre = pf if pf is not None else ("<think>%s</think>\n\n<|action_start|>" % th)
        try:
            out, _ = ask(i, pre)
            if pf is None:
                p = px(out)
            else:
                p = px("<|action_start|>" + out) if not out.startswith("<|action_start|>") else px(out)
                if p is None:
                    p = px(out)
            if p is None:
                continue
            res[m].append(dict(pred=int(p), true=int(t), last=(None if l is None else int(l)),
                               think=th, goal=samples[i].get("goal")))
        except Exception:
            pass
    if (k+1) % 100 == 0:
        print("RESULT   %d/%d" % (k+1, len(pick)), flush=True)

def rep(name, rows):
    if len(rows) < 20:
        print("RESULT %-10s n=%d 太少" % (name, len(rows))); return
    a = np.array([r["pred"] for r in rows]); b = np.array([r["true"] for r in rows])
    lm = np.array([r["last"] if r["last"] is not None else 0 for r in rows])
    base = float(np.mean(b == 0)); acc = float(np.mean(a == b))
    print("RESULT %-10s n=%-4d 命中=%.1f%% 全0=%.1f%% 增益=%+.1f ±1=%.1f%%" % (
        name, len(rows), 100*acc, 100*base, 100*(acc-base), 100*np.mean(np.abs(a-b) <= 1)))
    for nm, m in (("onset", (lm==0)&(b!=0)), ("offset", (lm!=0)&(b==0)),
                  ("keep0", (lm==0)&(b==0)), ("keep1", (lm!=0)&(b!=0))):
        if m.sum() < 5:
            continue
        print("RESULT   %-8s n=%-3d 命中=%.1f%%" % (nm, int(m.sum()), 100*np.mean(a[m]==b[m])))

print()
for m, _ in MODES:
    rep(m, res[m])
