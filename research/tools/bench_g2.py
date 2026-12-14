import sys, json, re, base64, urllib.request, collections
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
attach_goto(samples, r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_clause_pack\answer_key_v3.json", verbose=False)
sp = np.load(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_split_goto_v3.npz")
ev = [int(x) for x in sp["eval"]]
print("RESULT eval %d" % len(ev), flush=True)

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
    if prefill:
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

# 全量 1410 帧，两种模式
res = {"free": [], "teach": []}
think_out = 0
for k, i in enumerate(ev):
    t = tx(build_messages(samples[i], n_history=0)[1])
    if t is None:
        continue
    l = lastx(i)
    th = (samples[i].get("think") or "").strip()
    kind = samples[i].get("clause_kind")
    # free: 预填 <think> 让它自己写
    try:
        out, _ = ask(i, "<think>")
        full = "<think>" + out
        if "<think>" in full:
            think_out += 1
        p = px(out)
        if p is None:
            p = px(full)
        if p is not None:
            res["free"].append(dict(pred=int(p), true=int(t),
                                    last=(None if l is None else int(l)), kind=kind,
                                    gen_think=full[:80]))
    except Exception:
        pass
    # teach: 喂正确 think
    try:
        pre = "<think>%s</think>\n\n<|action_start|>" % th
        out, _ = ask(i, pre)
        m = re.search(r"([+-]?\d+)", out)
        p = AT.parse_x_token(m.group(1)) if m else None
        if p is not None:
            res["teach"].append(dict(pred=int(p), true=int(t),
                                     last=(None if l is None else int(l)), kind=kind))
    except Exception:
        pass
    if (k+1) % 150 == 0:
        print("RESULT   %d/%d" % (k+1, len(ev)), flush=True)

print()
print("RESULT === 格式 ===")
print("RESULT   自由生成写 think: %d/%d" % (think_out, len(ev)))

def rep(name, rows):
    if len(rows) < 30:
        print("RESULT %-8s n=%d 太少" % (name, len(rows))); return
    a = np.array([r["pred"] for r in rows]); b = np.array([r["true"] for r in rows])
    lm = np.array([r["last"] if r["last"] is not None else 0 for r in rows])
    base = float(np.mean(b == 0)); acc = float(np.mean(a == b))
    print("RESULT %-8s n=%-4d 命中=%.1f%% 全0=%.1f%% 增益=%+.1f ±1=%.1f%%" % (
        name, len(rows), 100*acc, 100*base, 100*(acc-base), 100*np.mean(np.abs(a-b) <= 1)))
    nz = b != 0
    if nz.sum() >= 10:
        print("RESULT %-8s       非零 n=%-3d 符号=%.1f%%" % (
            "", int(nz.sum()), 100*np.mean(np.sign(a[nz]) == np.sign(b[nz]))))
    for nm, m in (("onset", (lm==0)&(b!=0)), ("offset", (lm!=0)&(b==0)),
                  ("keep0", (lm==0)&(b==0)), ("keep1", (lm!=0)&(b!=0))):
        if m.sum() < 10:
            continue
        print("RESULT   %-8s n=%-3d 命中=%.1f%%" % (nm, int(m.sum()), 100*np.mean(a[m]==b[m])))

print()
for m in ("free", "teach"):
    rep(m, res[m])

# free 模式下 onset 的 think 动词分布
print()
print("RESULT === free 模式：onset 帧生成的 think 动词 ===")
VERB = re.compile(r"^(walk forward|turn left in place|turn right in place|turn left|turn right|stand still|hold position|pause here|continue forward|move straight ahead|steer left|steer right|angle left|angle right|swing left|swing right|rotate left|rotate right|walk on)", re.I)
def verb_of(s):
    m = VERB.match((s or "").strip().lower())
    return m.group(1).lower() if m else "(other)"
SW = ("walk forward","continue forward","move straight ahead","walk on","stand still","hold position","pause here")
onset_rows = [r for r in res["free"] if (r["last"] or 0) == 0 and r["true"] != 0]
cc = collections.Counter(verb_of(r["gen_think"].replace("<think>","")) for r in onset_rows)
n_sw = sum(cc.get(v,0) for v in SW)
print("RESULT   onset n=%d" % len(onset_rows))
print("RESULT   still/walk 类 = %d (%.0f%%)  <- 关键：越低越好" % (n_sw, 100.0*n_sw/max(len(onset_rows),1)))
for v, c in cc.most_common(8):
    print("RESULT     %-24s %d" % (v, c))
