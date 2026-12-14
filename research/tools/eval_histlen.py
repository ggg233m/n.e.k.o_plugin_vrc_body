# -*- coding: utf-8 -*-
"""单 slot 统一评测（2026-12-02）。

一套代码、一个口径，跑 G2 和 G4，输出用户要求的表：
  起转率 / 误起率 / 总分 / keep0 的 think 写 turn 比例 / 照抄基线 / 全 0 基线

部署条件：numeric_dropout=0，完整 20 轮历史，free 模式预填 <think>，单 slot 顺序发。
"""
import sys, json, base64, urllib.request, urllib.error, re, collections, argparse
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

TURN_V = ("turn","swing","rotate","steer","angle")
SW_V = ("walk","move","continue","stand","hold","pause")

def verb(s):
    s = (s or "").strip()
    if s.lower().startswith("<think>"): s = s[7:]
    w = s.strip().lower().split()
    if not w: return "(empty)"
    if w[0] in TURN_V: return "TURN"
    if w[0] in SW_V: return "SW"
    return "(other)"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="模型标签，用于输出文件名")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", default="")
    ap.add_argument("--nhist", type=int, default=20)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--shard", default="", help="i/N")
    a = ap.parse_args()

    samples = T.build_index(DS, None)
    attach_pitch_delta(samples); attach_history(samples, a.nhist)
    attach_goto(samples, PACK, verbose=False)
    sp = np.load(SPLIT); ev = [int(x) for x in sp["eval"]]
    if a.shard:
        si, sn = a.shard.split("/")
        si, sn = int(si), int(sn)
        ev = ev[si::sn]
        print("RESULT shard %d/%d -> %d samples" % (si, sn, len(ev)), flush=True)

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

    def build(i):
        msgs, _ = build_messages(samples[i], n_history=a.nhist, hist_img=3, numeric_dropout=0.0)
        n = len(msgs)
        out = [{"role":"system","content":msgs[0]["content"]}]
        for k in range(1, n-1):
            mm = msgs[k]; c = mm["content"]
            if isinstance(c, str):
                out.append({"role": mm["role"], "content": c})
            else:
                parts=[]
                for p in c:
                    if p.get("type")=="text": parts.append({"type":"text","text":p["text"]})
                    elif p.get("type")=="image": parts.append({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+b64(p["image"])}})
                out.append({"role":mm["role"],"content":parts})
        out.append({"role":"assistant","content":"<think>"})
        return out

    def ask(i):
        body = dict(messages=build(i), n_predict=90, temperature=0.0, cache_prompt=False)
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % a.port,
                                     data=json.dumps(body).encode(), headers={"Content-Type":"application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read())
        except urllib.error.HTTPError as e:
            return None, None
        raw = d["choices"][0]["message"]["content"].strip()
        full = "<think>" + raw
        mt = re.search(r"<think>(.*?)</think>", full, re.S)
        th = mt.group(1).strip() if mt else raw[:60]
        m = re.search(r"<\|action_start\|>\s*([+-]?\d+)", full)
        p = AT.parse_x_token(m.group(1)) if m else None
        return th, p

    rows = []
    fail = 0
    import concurrent.futures as cf
    def work(i):
        t = X_of(i)
        if t is None: return None
        l = lastx(i)
        th, p = ask(i)
        if p is None: return ("FAIL", i)
        return dict(idx=i, pred=int(p), true=int(t),
                    last=(None if l is None else int(l)),
                    kind=samples[i].get("clause_kind"), gen=th)
    done = 0
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(work, ev):
            done += 1
            if res is None: continue
            if isinstance(res, tuple) and res[0] == "FAIL":
                fail += 1
            else:
                rows.append(res)
            if done % 150 == 0:
                print("RESULT   %s %d/%d (fail %d)" % (a.tag, done, len(ev), fail), flush=True)

    out = Path(a.out or (r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_eval_" + a.tag + ".json"))
    out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    n = len(rows)
    pr = np.array([r["pred"] for r in rows]); tr = np.array([r["true"] for r in rows])
    lm = np.array([r["last"] if r["last"] is not None else 0 for r in rows])
    onset = (lm==0)&(tr!=0); keep0 = (lm==0)&(tr==0)
    keep1 = (lm!=0)&(tr!=0); offset = (lm!=0)&(tr==0)

    on_rate = float(np.mean(pr[onset]!=0)) if onset.sum() else 0.0
    fp_rate = float(np.mean(pr[keep0]!=0)) if keep0.sum() else 0.0
    acc = float(np.mean(pr==tr))
    acc_copy = float(np.mean(lm==tr))
    base0 = float(np.mean(tr==0))
    k0_turn = float(np.mean([verb(r["gen"])=="TURN" for r in rows if (r["last"] or 0)==0 and r["true"]==0])) if keep0.sum() else 0.0

    print()
    print("RESULT ==== %s ====" % a.tag, flush=True)
    print("RESULT   n=%d  fail=%d" % (n, fail), flush=True)
    print("RESULT   onset n=%-4d 起转率=%.1f%%" % (int(onset.sum()), 100*on_rate), flush=True)
    print("RESULT   keep0 n=%-4d 误起率=%.1f%%  think写TURN=%.1f%%" % (int(keep0.sum()), 100*fp_rate, 100*k0_turn), flush=True)
    print("RESULT   keep1 n=%-4d 命中=%.1f%% (照抄 %.1f%%)" % (
        int(keep1.sum()), 100*np.mean(pr[keep1]==tr[keep1]), 100*np.mean(lm[keep1]==tr[keep1])), flush=True)
    print("RESULT   offset n=%-4d 命中=%.1f%%" % (int(offset.sum()), 100*np.mean(pr[offset]==0)), flush=True)
    print("RESULT   总分=%.1f%%   照抄=%.1f%%   全0=%.1f%%" % (100*acc, 100*acc_copy, 100*base0), flush=True)
    print("RESULT   JSON %s" % out.name, flush=True)
    print("RESULT done", flush=True)

if __name__ == "__main__":
    main()
