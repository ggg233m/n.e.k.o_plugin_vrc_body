import json, re, sys, base64, urllib.request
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

def build(i):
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
    return out, tgt

def ask(i, n=80):
    ms, tgt = build(i)
    body = dict(messages=ms, n_predict=n, temperature=0.0, cache_prompt=False)
    req = urllib.request.Request("http://127.0.0.1:18100/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"].strip(), tgt

def px(t):
    m = re.search(r"<\|action_start\|>\s*([+-]?\d+)", t)
    if m:
        return AT.parse_x_token(m.group(1))
    return None

def tx(tgt):
    b = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "").strip()
    return AT.parse_x_token(b.split(" ")[0])

def lastx(i):
    h = samples[i].get("hist") or []
    if not h:
        return None
    t = (h[-1] or {}).get("act_text") or ""
    return AT.parse_x_token(t.replace("<|action_start|>", "").strip().split(" ")[0])

N = 300
pick = ev[::max(1, len(ev)//N)][:N]
print("RESULT 评 %d 条" % len(pick), flush=True)
rows = []
n_as = 0
n_think = 0
for k, i in enumerate(pick):
    try:
        out, tgt = ask(i)
        p = px(out); t = tx(tgt); l = lastx(i)
        if p is None or t is None:
            continue
        if "<|action_start|>" in out: n_as += 1
        if "<think>" in out: n_think += 1
        rows.append(dict(pred=int(p), true=int(t), last=(None if l is None else int(l)),
                         kind=samples[i].get("clause_kind"), goal=samples[i].get("goal"),
                         raw=out[:70]))
    except Exception as e:
        pass
    if (k+1) % 60 == 0:
        print("RESULT   %d/%d" % (k+1, len(pick)), flush=True)

print()
print("RESULT === 关键1: 格式 ===")
print("RESULT   action_start: %d/%d" % (n_as, len(pick)))
print("RESULT   think 输出  : %d/%d" % (n_think, len(pick)))
print("RESULT   解析成功    : %d/%d" % (len(rows), len(pick)))

if not rows:
    sys.exit()

a = np.array([r["pred"] for r in rows])
b = np.array([r["true"] for r in rows])
lm = np.array([r["last"] if r["last"] is not None else 0 for r in rows])

def rep(name, m=None):
    aa = a if m is None else a[m]
    bb = b if m is None else b[m]
    if len(aa) < 10:
        print("RESULT %-20s n=%d 太少" % (name, len(aa))); return
    base = float(np.mean(bb == 0))
    acc = float(np.mean(aa == bb))
    nz = bb != 0
    print("RESULT %-20s n=%-4d 命中=%.1f%% 全0基线=%.1f%% 增益=%+.1f ±1=%.1f%%" % (
        name, len(aa), 100*acc, 100*base, 100*(acc-base), 100*np.mean(np.abs(aa-bb) <= 1)))
    if nz.sum() >= 10:
        print("RESULT %-20s      非零 n=%-3d 符号=%.1f%%" % (
            "", int(nz.sum()), 100*np.mean(np.sign(aa[nz]) == np.sign(bb[nz]))))

print()
print("RESULT === 主分：全量 vs 基线 ===")
rep("模型")
print("RESULT %-20s n=%-4d 命中=78.8%% (照抄 last_x 基线)" % ("照抄基线", len(rows)))
print("RESULT %-20s n=%-4d 命中=61.3%% (全0基线)" % ("全0基线", len(rows)))

print()
print("RESULT === 四个子集 ===")
onset = (lm == 0) & (b != 0)
offset = (lm != 0) & (b == 0)
keep0 = (lm == 0) & (b == 0)
keep1 = (lm != 0) & (b != 0)
for nm, m, bl in (("起转 onset", onset, "0.0%"), ("停转 offset", offset, "0.0%"),
                  ("保持不动", keep0, "100%"), ("保持转", keep1, "70.7%")):
    rep(nm, m)
    print("RESULT %-20s      照抄基线 %s" % ("", bl))

print()
print("RESULT === 样例 ===")
for r in rows[:8]:
    print("RESULT   pred=%+d true=%+d last=%s kind=%s" % (
        r["pred"], r["true"], r["last"], r["kind"]))
    print("RESULT     %r" % r["raw"])
