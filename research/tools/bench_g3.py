# -*- coding: utf-8 -*-
"""G3 评测（2026-12-01）。

评测口径（用户指定，等价于部署条件）：
  * 全量 eval 帧（answer_key_v3 过滤后的 1106 帧）
  * numeric_dropout = 0.0（部署时遥测是全的）
  * 完整 20 轮历史（不做任何 dropout）
  * free 模式：预填 <think> 让模型自己写，再出动作

必须报告的三个指标：
  1. 起转率（onset：last_x==0 且 true X!=0，预测非零的比例）
  2. 保持不动的误起率（keep0：last_x==0 且 true X==0，预测非零的比例）
  3. 总分（全量命中）

对照：
  * 照抄 last_x 基线
  * 全 0 基线
  * G2（无历史 dropout）的同类数字

同时统计 free 模式下 onset 帧生成的 think 动词里 still/walk 的占比
——这是「think 有没有学会写转向」的直接检验。
"""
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
PORT = 18100
OUT = Path(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_g3_eval.json")

samples = T.build_index(DS, None)
attach_pitch_delta(samples)
attach_history(samples, 20)
attach_goto(samples, PACK, verbose=False)
sp = np.load(SPLIT)
ev = [int(x) for x in sp["eval"]]
print("RESULT eval %d 帧" % len(ev), flush=True)


def X_of(i):
    b = build_messages(samples[i], n_history=0)[1]
    b = b[len(AT.ACTION_START):].replace(AT.ACTION_END, "").strip()
    return AT.parse_x_token(b.split(" ")[0])


def lastx(i):
    h = samples[i].get("hist") or []
    if not h:
        return None
    t = (h[-1] or {}).get("act_text") or ""
    return AT.parse_x_token(t.replace("<|action_start|>", "").strip().split(" ")[0])


def b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode()


def build(i, prefill):
    """部署条件：numeric_dropout=0，完整历史。"""
    msgs, _ = build_messages(samples[i], n_history=20, hist_img=3, numeric_dropout=0.0)
    n = len(msgs)
    out = [{"role": "system", "content": msgs[0]["content"]}]
    for k in range(1, n - 1):
        mm = msgs[k]
        c = mm["content"]
        if isinstance(c, str):
            out.append({"role": mm["role"], "content": c})
        else:
            parts = []
            for p in c:
                if p.get("type") == "text":
                    parts.append({"type": "text", "text": p["text"]})
                elif p.get("type") == "image":
                    parts.append({"type": "image_url",
                                  "image_url": {"url": "data:image/jpeg;base64," + b64(p["image"])}})
            out.append({"role": mm["role"], "content": parts})
    out.append({"role": "assistant", "content": prefill})
    return out


def ask(i, prefill="<think>"):
    body = dict(messages=build(i, prefill), n_predict=90, temperature=0.0, cache_prompt=False)
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT,
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"].strip()


VERB = re.compile(r"^(walk forward|turn left in place|turn right in place|turn left|turn right|"
                  r"stand still|hold position|pause here|continue forward|move straight ahead|"
                  r"steer left|steer right|angle left|angle right|swing left|swing right|"
                  r"rotate left|rotate right|walk on)", re.I)
STILLWALK = ("walk forward", "continue forward", "move straight ahead", "walk on",
             "stand still", "hold position", "pause here")


def verb_of(s):
    m = VERB.match((s or "").strip().lower())
    return m.group(1).lower() if m else "(other)"


rows = []
fail = 0
for k, i in enumerate(ev):
    t = X_of(i)
    if t is None:
        continue
    l = lastx(i)
    kind = samples[i].get("clause_kind")
    try:
        raw = ask(i, "<think>")
        full = "<think>" + raw
        m = re.search(r"<\|action_start\|>\s*([+-]?\d+)", full)
        p = AT.parse_x_token(m.group(1)) if m else None
        if p is None:
            fail += 1
            continue
        th = ""
        mt = re.search(r"<think>(.*?)</think>", full, re.S)
        if mt:
            th = mt.group(1).strip()
        rows.append(dict(pred=int(p), true=int(t),
                         last=(None if l is None else int(l)),
                         kind=kind, gen_think=th))
    except Exception:
        fail += 1
    if (k + 1) % 200 == 0:
        print("RESULT   %d/%d  (fail %d)" % (k + 1, len(ev), fail), flush=True)

print()
print("RESULT === 解析失败 %d / %d ===" % (fail, len(ev)), flush=True)
n = len(rows)
a = np.array([r["pred"] for r in rows])
b = np.array([r["true"] for r in rows])
lm = np.array([r["last"] if r["last"] is not None else 0 for r in rows])

base0 = float(np.mean(b == 0))
acc = float(np.mean(a == b))
acc_copy = float(np.mean(lm == b))

print()
print("RESULT ======== 主表（部署条件，n=%d）========" % n)
print("RESULT   G3 free      命中=%.1f%%" % (100 * acc))
print("RESULT   照抄 last_x  命中=%.1f%%" % (100 * acc_copy))
print("RESULT   全猜 0       命中=%.1f%%" % (100 * base0))
print("RESULT   G3 相对照抄  %+.1f 个点" % (100 * (acc - acc_copy)))
nz = b != 0
if nz.sum() >= 10:
    print("RESULT   非零子集 n=%d  G3符号=%.1f%%  照抄符号=%.1f%%" % (
        int(nz.sum()), 100 * np.mean(np.sign(a[nz]) == np.sign(b[nz])),
        100 * np.mean(np.sign(lm[nz]) == np.sign(b[nz]))))

print()
print("RESULT ======== 三个必报指标 ========")
onset = (lm == 0) & (b != 0)
keep0 = (lm == 0) & (b == 0)
keep1 = (lm != 0) & (b != 0)
offset = (lm != 0) & (b == 0)
if onset.sum():
    print("RESULT   1) 起转率（onset n=%d）        G3=%.1f%%   照抄=0.0%%" % (
        int(onset.sum()), 100 * np.mean(a[onset] != 0)))
if keep0.sum():
    print("RESULT   2) 保持不动误起率（keep0 n=%d） G3=%.1f%%  照抄=0.0%%" % (
        int(keep0.sum()), 100 * np.mean(a[keep0] != 0)))
print("RESULT   3) 总分                     G3=%.1f%%   照抄=%.1f%%" % (100 * acc, 100 * acc_copy))
print()
print("RESULT   附：停转 offset n=%d  G3正确=%.1f%%  照抄=0.0%%" % (
    int(offset.sum()), 100 * np.mean(a[offset] == 0) if offset.sum() else 0))
print("RESULT   附：保持转 keep1 n=%d  G3正确=%.1f%%  照抄=%.1f%%" % (
    int(keep1.sum()), 100 * np.mean(a[keep1] == b[keep1]) if keep1.sum() else 0,
    100 * np.mean(lm[keep1] == b[keep1]) if keep1.sum() else 0))

print()
print("RESULT ======== onset 帧生成的 think 动词 ========")
on_rows = [r for r in rows if (r["last"] or 0) == 0 and r["true"] != 0 and r["gen_think"]]
if on_rows:
    cc = collections.Counter(verb_of(r["gen_think"]) for r in on_rows)
    sw = sum(cc.get(v, 0) for v in STILLWALK)
    print("RESULT   n=%d  still/walk 类=%.1f%%  turn 类=%.1f%%" % (
        len(on_rows), 100 * sw / len(on_rows), 100 * (len(on_rows) - sw) / len(on_rows)))
    for v, c in cc.most_common(8):
        print("RESULT     %-24s %d" % (v, c))
    # 附带：think 说 turn 的样本里，动作真的转了吗
    turn_rows = [r for r in on_rows if verb_of(r["gen_think"]) not in STILLWALK]
    if turn_rows:
        print("RESULT   think 写了 turn 的 %d 条里，动作也转的占 %.1f%%" % (
            len(turn_rows), 100 * np.mean([r["pred"] != 0 for r in turn_rows])))
    sw_rows = [r for r in on_rows if verb_of(r["gen_think"]) in STILLWALK]
    if sw_rows:
        print("RESULT   think 写 still/walk 的 %d 条里，动作真的不转的占 %.1f%%" % (
            len(sw_rows), 100 * np.mean([r["pred"] == 0 for r in sw_rows])))

OUT.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
print()
print("RESULT 明细已存 %s" % OUT)
