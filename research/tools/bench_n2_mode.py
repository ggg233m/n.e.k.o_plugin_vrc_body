"""按 mode 分组评测 N2：有目标导航 vs 自由漫游（2026-11-26）。

数据事实：
  mode=0, cls=move  8240 条（35.7%），wp 非零，是「朝航点走」的导航段
  mode=3, cls=idle/trans 14842 条（64.3%），自由漫游/过渡

假设：若 mode=0 的 X 精度明显更高 => 乱逛数据确实是瓶颈，GOTO 有底。
"""
import json, urllib.request, sys, base64, re
sys.path.insert(0, r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\research\tools")
from pathlib import Path
import numpy as np
import action_text as AT
from sft_corpus import attach_pitch_delta, attach_history, attach_intent, build_messages
import train_policy_lora as T

ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
samples = T.build_index(ds, None)
attach_pitch_delta(samples)
attach_history(samples, 20)
attach_intent(samples)
sp = np.load(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_split_world.npz")
ev = [int(x) for x in sp["eval"]]

def b64(p): return base64.b64encode(Path(p).read_bytes()).decode()

def build(i):
    msgs, tgt = build_messages(samples[i], n_history=20, hist_img=3)
    out = [{"role": "system", "content": msgs[0]["content"]}]
    for mm in msgs[1:-1]:
        c = mm["content"]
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

def ask(i):
    ms, tgt = build(i)
    body = dict(messages=ms, n_predict=60, temperature=0.0, cache_prompt=False)
    req = urllib.request.Request("http://127.0.0.1:18100/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"].strip(), tgt

def px(txt):
    m = re.search(r"<\|action_start\|>\s*([+-]?\d+)", txt)
    if m: return AT.parse_x_token(m.group(1))
    s = txt.split("<|im_end|>")[0].strip()
    if s.startswith(">"): s = s[1:]
    f = s.split(";")[0].split()
    return AT.parse_x_token(f[0]) if f else None

def tx(tgt):
    b = tgt[len(AT.ACTION_START):].replace(AT.ACTION_END, "").strip()
    return AT.parse_x_token(b.split(" ")[0])

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rows = []
print("RESULT 评测 %d 条，按 mode 分组" % N, flush=True)
for k, i in enumerate(ev[:N]):
    try:
        out, tgt = ask(i)
        p = px(out); t = tx(tgt)
        s = samples[i]
        if p is None or t is None: continue
        wp = s.get("wp") or [0, 0]
        rows.append(dict(px=p, tx=t, mode=int(s.get("mode") or 0), cls=s.get("cls"),
                         intent=s.get("intent"), wpn=float(np.hypot(wp[0], wp[1])),
                         topo0=float((s.get("topo") or (0,0,0))[0])));
    except Exception:
        pass
    if (k+1) % 50 == 0:
        print("RESULT   %d/%d" % (k+1, N), flush=True)

def rep(name, sub):
    if len(sub) < 10:
        print("RESULT %-26s n=%d 太少" % (name, len(sub))); return
    a = np.array([r["px"] for r in sub]); b = np.array([r["tx"] for r in sub])
    nz = b != 0
    base = np.mean(b == 0)
    print("RESULT %-26s n=%-4d X命中=%5.1f%%  基线=%5.1f%%  增益=%+5.1f  ±1=%5.1f%%" % (
        name, len(sub), 100*np.mean(a==b), 100*base, 100*(np.mean(a==b)-base),
        100*np.mean(np.abs(a-b)<=1)))
    if nz.sum() > 5:
        print("RESULT %-26s      非零 n=%-3d 符号=%.1f%% 命中=%.1f%%" % (
            "", int(nz.sum()), 100*np.mean(np.sign(a[nz])==np.sign(b[nz])), 100*np.mean(a[nz]==b[nz])))

print()
print("RESULT === 按 mode 分组 ===")
rep("全部", rows)
rep("mode=0 (导航, wp非零)", [r for r in rows if r["mode"] == 0])
rep("mode=3 (自由漫游)", [r for r in rows if r["mode"] == 3])

print()
print("RESULT === 按 cls 分组 ===")
for c in ("move", "idle", "trans"):
    rep("cls=%s" % c, [r for r in rows if r["cls"] == c])

print()
print("RESULT === mode=0 内按 wp 大小分 ===")
m0 = [r for r in rows if r["mode"] == 0]
if len(m0) >= 20:
    th = np.median([r["wpn"] for r in m0])
    rep("wp小 (<=%.2f)" % th, [r for r in m0 if r["wpn"] <= th])
    rep("wp大 (>%.2f)" % th, [r for r in m0 if r["wpn"] > th])

print()
print("RESULT === 动作分布对比 ===")
for nm, sub in (("mode=0", [r for r in rows if r["mode"] == 0]), ("mode=3", [r for r in rows if r["mode"] == 3])):
    if len(sub) < 10: continue
    b = np.array([r["tx"] for r in sub]); a = np.array([r["px"] for r in sub])
    print("RESULT %s  n=%d  真值X均值=%+.2f 预测X均值=%+.2f  真值零占比=%.0f%%" % (
        nm, len(sub), b.mean(), a.mean(), 100*np.mean(b==0)))