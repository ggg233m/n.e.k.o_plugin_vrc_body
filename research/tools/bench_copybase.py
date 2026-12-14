"""照抄基线 + 按 last_x 已知/? 分组评测（2026-11-26）。

用户第 3 点：
  「模型学不会取绝对值」不成立 —— last_x 是离散 token，+3/-3 都是「在转」；
  线性探针学不会不代表 transformer 学不会。
  要验证就：算「照抄上一块」基线，再把 N2 按 last_x 已知/? 分开评。
  已知那半还赶不上照抄基线，才说明有别的问题。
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

def ask(i):
    ms, tgt = build(i)
    body = dict(messages=ms, n_predict=60, temperature=0.0, cache_prompt=False)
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

def lastx_card(i):
    """从卡片里读 last_x（可能是 ?）"""
    m, _ = build_messages(samples[i], n_history=20, hist_img=3)
    c = [p["text"] for p in m[-2]["content"] if isinstance(p, dict) and p.get("type") == "text"][0]
    mm = re.search(r"last_x=([+-]?\d+|\?)", c)
    return mm.group(1) if mm else "?"

N = 200
print("RESULT 评测 %d 条" % N, flush=True)
rows = []
for k, i in enumerate(ev[:N]):
    try:
        out, tgt = ask(i)
        p = px(out); t = tx(tgt)
        if p is None or t is None: continue
        lxs = lastx_card(i)
        lxv = None if lxs == "?" else AT.parse_x_token(lxs)
        rows.append(dict(i=i, pred=p, true=t, lxs=lxs, lxv=lxv));
    except Exception:
        pass
    if (k+1) % 50 == 0:
        print("RESULT   %d/%d" % (k+1, N), flush=True)

print()
print("RESULT === 样本构成 ===")
known = [r for r in rows if r["lxv"] is not None]
unk = [r for r in rows if r["lxv"] is None]
print("RESULT   last_x 已知 %d 条 (%.0f%%)，为 ? %d 条 (%.0f%%)" % (
    len(known), 100*len(known)/len(rows), len(unk), 100*len(unk)/len(rows)))

def rep(name, sub):
    if len(sub) < 10:
        print("RESULT %-24s n=%d 太少" % (name, len(sub))); return
    a = np.array([r["pred"] for r in sub]); b = np.array([r["true"] for r in sub])
    nz = b != 0
    base = float(np.mean(b == 0))
    acc = float(np.mean(a == b))
    print("RESULT %-24s n=%-3d 命中=%.1f%% 基线=%.1f%% 增益=%+.1f ±1=%.1f%%" % (
        name, len(sub), 100*acc, 100*base, 100*(acc-base), 100*np.mean(np.abs(a-b)<=1)))
    if nz.sum() >= 10:
        print("RESULT %-24s      非零 n=%-3d 符号=%.1f%%" % (
            "", int(nz.sum()), 100*np.mean(np.sign(a[nz])==np.sign(b[nz]))))

print()
print("RESULT === 模型表现 ===")
rep("全部", rows)
rep("last_x 已知", known)
rep("last_x = ?", unk)

print()
print("RESULT === 照抄基线（pred = last_x）===")
if known:
    a = np.array([r["lxv"] for r in known]); b = np.array([r["true"] for r in known])
    nz = b != 0
    print("RESULT %-24s n=%-3d 命中=%.1f%% 基线=%.1f%% 增益=%+.1f ±1=%.1f%%" % (
        "照抄 last_x（已知集）", len(known), 100*np.mean(a==b), 100*np.mean(b==0),
        100*(np.mean(a==b)-np.mean(b==0)), 100*np.mean(np.abs(a-b)<=1)))
    if nz.sum() >= 10:
        print("RESULT %-24s      非零 n=%-3d 符号=%.1f%%" % (
            "", int(nz.sum()), 100*np.mean(np.sign(a[nz])==np.sign(b[nz]))))
    # 直接对比
    mp = np.array([r["pred"] for r in known])
    print()
    print("RESULT === 已知集上：模型 vs 照抄 ===")
    print("RESULT   模型命中 = %.1f%%" % (100*np.mean(mp==b)))
    print("RESULT   照抄命中 = %.1f%%" % (100*np.mean(a==b)))
    print("RESULT   差 = %+.1f 点" % (100*(np.mean(mp==b)-np.mean(a==b))))
    # 该不该动
    print()
    print("RESULT === 已知集上：转不转的二分类 ===")
    yb = (b != 0).astype(int)
    for nm, pr in (("模型", mp), ("照抄", a)):
        pb = (pr != 0).astype(int)
        tp = int(np.sum((pb==1)&(yb==1))); tn = int(np.sum((pb==0)&(yb==0)))
        fp = int(np.sum((pb==1)&(yb==0))); fn = int(np.sum((pb==0)&(yb==1)))
        tpr = tp/max(tp+fn,1); tnr = tn/max(tn+fp,1)
        print("RESULT   %-6s 转recall=%.2f  停recall=%.2f  bal_acc=%.3f" % (
            nm, tpr, tnr, (tpr+tnr)/2))