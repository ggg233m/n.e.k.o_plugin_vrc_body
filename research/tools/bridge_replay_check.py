# -*- coding: utf-8 -*-
"""闭环 bridge 的最小版 + 回放自检（2026-12-02）。

设计原则（用户 2026-12-02 指定）：
  1. 先不接鼠标，只验证链路：遥测 -> 组 prompt -> 请求模型 -> 打印 X
  2. **回放自检**：拿录好的数据过一遍 bridge，组出的 prompt 和算出的 X
     必须与离线评测逐帧一致，不一致就是预处理有差异

三个易踩的坑（用户明确要求复用训练代码）：
  ① 朝向 yaw_from_quat 直接 import，不重写
  ② vz / omega 的平滑窗口与单位用同一实现
  ③ 图像用采集时的 img_L（不是窗口截图）

用法：
  # 回放自检（不需要 VRChat）
  python research/tools/bridge_replay_check.py --replay 20

前置：
  ; 服务端 llama-server 需在 localhost:18100 运行（-np 1）
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "tools"))

import numpy as np

import action_text as AT
import train_policy_lora as T
from sft_corpus import attach_pitch_delta, attach_history, build_messages
from sft_goto import attach_goto

# ---- 复用训练侧实现（坑 ① ②）----
from build_policy_dataset import yaw_from_quat, omega_now_causal  # noqa: E402

DS = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
PACK = str(ROOT / ".tmp" / "_clause_pack" / "answer_key_v3.json")
SPLIT = str(ROOT / ".tmp" / "_split_goto_v3.npz")
PORT = 18100


# ---------------------------------------------------------------- 遥测层
class Telemetry:
    """运行时的遥测快照。回放模式下由录好的数据喂入。

    字段与训练用的 policy_labels / policy_obs 保持同名同义：
      yaw_now     HMD 世界系偏航（rad，右正）——yaw_from_quat 直接产出
      omega_now   最近 0.2 s 的偏航角速率（rad/s，右正）
      vz          身体前向速度（m/s）
      last_x      上一次模型输出的 X 档位（0/±1/±2）
    """

    def __init__(self):
        self.yaw_now = 0.0
        self.omega_now = 0.0
        self.vz = 0.0
        self.pitch_now = 0.0
        self.last_x = 0
        self.img = None          # 448x256 image path or PIL
        self.hist = []           # [(card_text, act_text), ...] 已产出的 20 轮

    @classmethod
    def from_yaw_quat(cls, quat_xyzw: np.ndarray, **kw):
        t = cls()
        q = np.asarray(quat_xyzw, dtype=np.float64).reshape(1, 4)
        t.yaw_now = float(yaw_from_quat(q)[0])
        for k, v in kw.items():
            setattr(t, k, v)
        return t


# ---------------------------------------------------------------- 组 prompt
def build_prompt(sample, hist_acts, last_x):
    """用与训练完全相同的 build_messages，只覆盖运行时字段。

    sample 需要：img / body / body_omega / yaw_now / pitch_now / goal / think / hist
    """
    s = dict(sample)
    s["hist"] = sample["hist"]          # 20 轮，每轮 {card, img, act_text}
    msgs, tgt = build_messages(s, n_history=20, hist_img=3, numeric_dropout=0.0)
    # 覆盖最后一条 assistant 的 prefill 由调用方负责
    return msgs, tgt


def to_api_messages(msgs, prefill="<think>"):
    out = [{"role": "system", "content": msgs[0]["content"]}]
    for k in range(1, len(msgs) - 1):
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
                    parts.append({"type": "image_url", "image_url": {
                        "url": "data:image/jpeg;base64,"
                               + base64.b64encode(Path(p["image"]).read_bytes()).decode()}})
            out.append({"role": mm["role"], "content": parts})
    out.append({"role": "assistant", "content": prefill})
    return out


# ---------------------------------------------------------------- 推理
def infer(api_msgs, port=PORT, n_predict=90):
    body = dict(messages=api_msgs, n_predict=n_predict, temperature=0.0,
                cache_prompt=False)
    req = urllib.request.Request(
        "http://127.0.0.1:%d/v1/chat/completions" % port,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return None, "HTTP%d: %s" % (e.code, e.read()[:200].decode(errors="ignore"))
    raw = d["choices"][0]["message"]["content"].strip()
    full = "<think>" + raw
    import re
    mt = re.search(r"<think>(.*?)</think>", full, re.S)
    think = mt.group(1).strip() if mt else ""
    mx = re.search(r"<\|action_start\|>\s*([+-]?\d+)", full)
    x = AT.parse_x_token(mx.group(1)) if mx else None
    return dict(think=think, x=x, raw=full), None


# ---------------------------------------------------------------- 回放自检
def replay(n_frames: int):
    samples = T.build_index(DS, None)
    attach_pitch_delta(samples)
    attach_history(samples, 20)
    attach_goto(samples, PACK, verbose=False)
    sp = np.load(SPLIT)
    ev = [int(x) for x in sp["eval"]]

    def X_of(i):
        b = build_messages(samples[i], n_history=0)[1]
        b = b[len(AT.ACTION_START):].replace(AT.ACTION_END, "").strip()
        return AT.parse_x_token(b.split(" ")[0])

    rows = []
    fail = 0
    for k, i in enumerate(ev[:n_frames]):
        t = X_of(i)
        if t is None:
            continue
        s = samples[i]
        msgs, _ = build_messages(s, n_history=20, hist_img=3, numeric_dropout=0.0)
        api = to_api_messages(msgs, "<think>")
        res, err = infer(api)
        if err:
            fail += 1
            print("  [%d] idx=%d ERR %s" % (k, i, err))
            continue
        rows.append(dict(idx=i, true=int(t), pred=res["x"], think=res["think"]))
        print("  [%d] idx=%-6d true=%+d pred=%+s  %r"
              % (k, i, t, res["x"], res["think"][:44]))

    ok = [r for r in rows if r["pred"] is not None]
    if not ok:
        print("RESULT 无有效样本 fail=%d" % fail)
        return
    a = np.array([r["pred"] for r in ok])
    b = np.array([r["true"] for r in ok])
    print()
    print("RESULT n=%d fail=%d  命中=%.1f%%" % (len(ok), fail, 100 * np.mean(a == b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=int, default=0, help="回放前 N 帧做自检")
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    if a.replay:
        replay(a.replay)
    else:
        print("最小版：仅提供 Telemetry / build_prompt / infer 三个组件。")
        print("回放自检: --replay 20")


if __name__ == "__main__":
    main()
