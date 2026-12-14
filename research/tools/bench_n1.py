"""N1 评测：32 档 + 新 label 的完整检验（2026-11-26）。"""
import sys, json, re
sys.path.insert(0, r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\research\tools")
from pathlib import Path
import numpy as np
import action_text as AT
from sft_corpus import attach_pitch_delta, attach_history, attach_intent, build_messages
import train_policy_lora as T

ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
samples = T.build_index(ds, None)
attach_pitch_delta(samples)
attach_history(samples, 5)
attach_intent(samples)
sp = np.load(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_split_world.npz")
ev = [int(x) for x in sp["eval"]]

def b64(p): return __import__("base64").b64encode(Path(p).read_bytes()).decode()

def build(i, keep=3):
    """新 prompt 结构：不预填，让模型自己生成 think + action_start。"""
    msgs, tgt = build_messages(samples[i], n_history=5)
    out = [{"role": "system", "content": msgs[0]["content"]}]
    users = [k for k, mm in enumerate(msgs[1:-1], start=1) if mm["role"] == "user"]
    cut = set(users[:max(0, len(users) - keep)])
    for k, mm in enumerate(msgs[1:-1], start=1):
        c = mm["content"]
        if isinstance(c, str):
            out.append({"role": mm["role"], "content": c})
            continue
        drop = (k in cut)
        parts = []
        for p in c:
            if p.get("type") == "text":
                parts.append({"type": "text", "text": p["text"]})
            elif p.get("type") == "image":
                if drop: continue
                parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64(p["image"])}})
        out.append({"role": mm["role"], "content": parts})
    return out, tgt

def ask(i, port=18100, keep=3, n=60):
    import urllib.request
    ms, tgt = build(i, keep)
    body = dict(messages=ms, n_predict=n, temperature=0.0, cache_prompt=False)
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"].strip(), d.get("timings", {}), tgt

def px(txt):
    m = re.search(r"<\|action_start\|>\s*([+-]?\d+)", txt)
    if m:
        return AT.parse_x_token(m.group(1))
    s = txt.split("<|im_end|>")[0].strip()
    if s.startswith(">"): s = s[1:]
    f = s.split(";")[0].split()
    return AT.parse_x_token(f[0]) if f else None

def tx_of(tgt):
    b = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "").strip()
    return AT.parse_x_token(b.split(" ")[0])

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 18100
rows = []
print("RESULT 评测 %d 条 (port=%d)" % (N, PORT), flush=True)
has_action_start = 0
for k, i in enumerate(ev[:N]):
    try:
        out, t, tgt = ask(i, PORT)
        x = px(out); tx = tx_of(tgt)
        if "<|action_start|>" in out: has_action_start += 1
        rows.append(dict(px=x, tx=tx, intent=samples[i].get("intent"), raw=out[:60]))
    except Exception as e:
        rows.append(dict(px=None, tx=None, intent=None, raw="ERR"))
    if (k+1) % 25 == 0:
        print("RESULT   %d/%d" % (k+1, N), flush=True)

ok = [r for r in rows if r["px"] is not None and r["tx"] is not None]
print()
print("RESULT === 关键1: 能否自己输出 <|action_start|> ===")
print("RESULT   %d/%d = %.0f%%" % (has_action_start, N, 100*has_action_start/N))
print()
print("RESULT === 关键2: X 命中 ===")
print("RESULT   解析成功 %d/%d" % (len(ok), len(rows)))
if ok:
    pr = np.array([r["px"] for r in ok]); tr = np.array([r["tx"] for r in ok])
    print("RESULT   X 命中   = %.1f%%" % (100*np.mean(pr==tr)))
    print("RESULT   X +-1    = %.1f%%" % (100*np.mean(np.abs(pr-tr)<=1)))
    print("RESULT   X +-2    = %.1f%%" % (100*np.mean(np.abs(pr-tr)<=2)))
    print("RESULT   基线全0  = %.1f%%" % (100*np.mean(tr==0)))
    nz = tr != 0
    if nz.sum() > 0:
        print("RESULT   非零 n=%d 符号=%.1f%% 命中=%.1f%%" % (
            int(nz.sum()), 100*np.mean(np.sign(pr[nz])==np.sign(tr[nz])), 100*np.mean(pr[nz]==tr[nz])))
print()
print("RESULT === 关键3: 按 intent ===")
for it in ("LEFT", "STRAIGHT", "RIGHT"):
    sub = [r for r in ok if r["intent"] == it]
    if not sub: continue
    a = np.array([r["px"] for r in sub]); b = np.array([r["tx"] for r in sub])
    print("RESULT   %-9s n=%-3d 命中=%.1f%% 符号=%.1f%% P(pred<0)=%.2f P(true<0)=%.2f" % (
        it, len(sub), 100*np.mean(a==b), 100*np.mean(np.sign(a)==np.sign(b)), np.mean(a<0), np.mean(b<0)))
print()
print("RESULT === 样例 ===")
for r in rows[:5]:
    print("RESULT   pred=%s true=%s  %r" % (r["px"], r["tx"], r["raw"]))