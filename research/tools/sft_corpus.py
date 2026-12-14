# -*- coding: utf-8 -*-
"""SFT corpus builder v3: 5-frame history + game rules + telemetry spec (2026-11-22)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

import action_text as AT
from sft_card import CARD_SPEC, build_card, heading_label, pitch_label

N_HISTORY = 5

# 2026-11-26：**去掉 system prompt 里的重复内容**（609 -> ~380 token）。
#
# 原文有 4 处重复（实测全文比对）：
#   1. W/S/A/D 键位在 **Game Rules** 和 **Common Keys** 各说一遍，措辞还不一致
#      （`A/D strafe (they do NOT turn you)` vs `A strafe-left, D strafe-right`）；
#   2. `X>0 right` 在 Rules 和 Output Format 各说一遍；
#   3. 「按 W 但 vz=0 = 被挡」在 Rules 和 Telemetry 各说一遍；
#   4. **History** 段纯冗余（模型从 5 组图文自然能看出是历史）。
#
# 重复不只是浪费 token，更会让模型困惑：`A strafe-left` 听起来像「A 能转向」，
# 与 Rules 的「只有鼠标能转」冲突。
SYS_BASE = (
    "You are playing VRChat in first person. Based on the current screen, "
    "plan the next 200 ms of actions: 6 steps of 33 ms each. "
    "If the situation continues the previous strategy, output the action directly."
)

RULES = """
**Game Rules**
First-person VR view; the camera is your head.
- W forward, S back, A/D strafe sideways. **They do NOT turn you** — only mouse X turns.
- W accelerates to ~4 m/s; releasing stops you in ~0.4 s.
- Hitting a wall keeps heading but kills speed. Holding W while the view stops
  advancing means you are blocked: turn before pressing W again.
"""

# 只保留 Rules 里没有的两条键位；W/S/A/D 不再重复。
KEYS = """
**Other keys**: Shift = sprint. LB = left mouse button (interact).
"""

FMT = """
**Output Format**
<|action_start|>X Y Z ; k1 ; k2 ; k3 ; k4 ; k5 ; k6<|action_end|>
- X: yaw delta in per-mille of a full turn; **positive = right**.
- Y: pitch delta, positive = down.  Z: scroll.
- Exactly 6 key groups, space-separated keys, semicolon-separated groups,
  empty groups keep their `;`. Plain string only.
"""


def build_system(n_history: int) -> str:
    """2026-11-26：删掉 **History** 段（30 token 纯冗余）。

    n_history 仍参与签名（下游按它决定放几轮），但不再影响文案 ——
    5 组「图 + 动作」摆在那里，模型自然能看出是历史。
    """
    return "\n".join([SYS_BASE, RULES, KEYS, FMT, CARD_SPEC])


def attach_pitch_delta(samples):
    """就地加 sample["dpitch"]（rad）：**未来** 200ms 的俯仰变化。

    2026-11-24：`act` 里没有 pitch 列（col0 是全零的 vx），所以 Y 只能从
    `pitch_now` 的相邻帧差算。必须用**未来**版本 `pitch[t+1] - pitch[t]`，
    与 X 的「未来 200ms 动作」因果方向一致（过去版本 std 相同但方向错）。
    实测：std=4.29 deg，量程 ±38 deg，量化 MAE 0.53 deg。
    """
    by = defaultdict(list)
    for i, s in enumerate(samples):
        by[s["sid"]].append(i)
    n_ok = 0
    for sid, idxs in by.items():
        idxs.sort(key=lambda i: float(samples[i]["t"]))
        for k, i in enumerate(idxs):
            if k + 1 < len(idxs):
                p0 = samples[i].get("pitch_now")
                p1 = samples[idxs[k + 1]].get("pitch_now")
                if p0 is not None and p1 is not None:
                    samples[i]["dpitch"] = float(np.radians(float(p1) - float(p0)))
                    n_ok += 1
                    continue
            samples[i]["dpitch"] = 0.0
    return dict(n_ok=n_ok, total=len(samples))


def attach_history(samples, n_history: int = N_HISTORY):
    """就地给每个 sample 加 sample["hist"]。dt 严格 0.2s 且单调，直接取前 k 个。"""
    by = defaultdict(list)
    for i, s in enumerate(samples):
        by[s["sid"]].append(i)
    n_pad = 0
    for sid, idxs in by.items():
        idxs.sort(key=lambda i: float(samples[i]["t"]))
        pos = {i: k for k, i in enumerate(idxs)}
        for i in idxs:
            k = pos[i]
            prev = idxs[max(0, k - n_history):k]
            if len(prev) < n_history:
                n_pad += 1
                prev = [idxs[0]] * (n_history - len(prev)) + prev
            samples[i]["hist"] = [
                dict(img=samples[j]["img"],
                     act_text=AT.to_action_text(samples[j]["act"], samples[j]["mask"],
                                           total_pitch_rad=samples[j].get("dpitch"))[0],
                     card=build_card(samples[j]))
                for j in prev]
    return dict(sessions=len(by), padded=n_pad)


def attach_intent(samples, horizon: int = 5, thr_deg: float = 8.0):
    """就地给每个 sample 加 sample["intent"]（LEFT / STRAIGHT / RIGHT）。

    从**未来 horizon 帧**（默认 5 帧 = 1 秒）的累计 Δyaw 反推方向，
    这是 hindsight relabeling：训练时从轨迹算，运行时由高层 LLM 下发。

    为什么是「未来 1 秒」而不是「当前 200ms」：
      实测 intent 在「转弯起始」子集（|last_x|<0.02 且 |intent|>0.15，占 9.9%）上
      增益 +0.331（R2 0.049 -> 0.380）；全样本上只 +0.027。
      1 秒窗口比 200ms 更稳，能覆盖「刚开始转」的那几帧。
    """
    by = defaultdict(list)
    for i, s in enumerate(samples):
        by[s["sid"]].append(i)
    n_ok = 0
    for sid, idxs in by.items():
        idxs.sort(key=lambda i: float(samples[i]["t"]))
        for k, i in enumerate(idxs):
            fut = idxs[k + 1:k + 1 + horizon]
            if len(fut) < horizon:
                # 末尾样本没有完整未来，标 STRAIGHT（保守，且这类样本很少）
                samples[i]["intent"] = "STRAIGHT"
                continue
            tot = 0.0
            for j in fut:
                a = np.asarray(samples[j]["act"], np.float64)[:2]
                tot += float((a[0, 2] + a[1, 2]) * 0.1)
            deg = float(np.degrees(tot))
            samples[i]["intent"] = ("LEFT" if deg < -thr_deg
                                    else ("RIGHT" if deg > thr_deg else "STRAIGHT"))
            n_ok += 1
    from collections import Counter
    c = Counter(s.get("intent") for s in samples)
    return dict(horizon=horizon, thr_deg=thr_deg, ok=n_ok, dist=dict(c))


def _hist_action_dropout(hist, rng_key, whole_prob, turn_prob, keep_zero=True):
    """历史 action dropout（2026-12-01）。

    动机（实测）：历史轮 assistant 里是明文动作串，模型**照抄上一步**——
      * 历史 action 全替成 0：保持转命中 95.0% -> 5.8%（几乎全丢）
      * 不给历史轮：起转率 1.9% -> 80.2%（但保持不动误起 1.7% -> 15.0%）
    结论：25k token 的历史动作信息量远大于「单帧画面 + 一句 goal」，
    必须训练时随机破坏这条捷径。

    两种破坏方式（按用户 2026-12-01 要求混着做）：
      1. `whole_prob`：**整段历史全丢**（所有轮动作替成占位符）-> 逼模型只看画面+goal
      2. `turn_prob` ：**随机丢几轮**，保留其余 -> 让模型知道「历史可能不完整」

    占位符用 `[action_start]` 之外的纯文本，避免和真实格式混淆；
    这里用语义占位 `(no previous action)`，模型能理解「这一步没有记录」。
    """
    import hashlib as _hl
    no = "(no previous action)"
    if not hist:
        return hist
    h = int(_hl.md5(("%s|histdrop" % rng_key).encode()).hexdigest()[:8], 16)
    u = (h % 10000) / 10000.0
    out = []
    if u < whole_prob:
        for x in hist:
            y = dict(x)
            y["act_text"] = no
            out.append(y)
        return out
    # 逐轮丢：用同一个哈希继续派生，保证可复现
    for k, x in enumerate(hist):
        hh = int(_hl.md5(("%s|histdrop|%d" % (rng_key, k)).encode()).hexdigest()[:8], 16)
        if (hh % 10000) / 10000.0 < turn_prob:
            y = dict(x)
            y["act_text"] = no
            out.append(y)
        else:
            out.append(x)
    return out


def build_messages(sample, *, n_history: int = N_HISTORY, card_dropout: float = 0.0,
                   lastx_dropout: float = 0.0, numeric_dropout: float = 0.0,
                   hist_img: int = -1, hist_action_dropout: float = 0.0,
                   hist_whole_dropout: float = 0.0, evict: int = 0):
    """-> (messages, target_text)。

    `numeric_dropout`（2026-11-26）：只把当前帧卡片里的 vz/omega/last_x 写成 `?`，
    intent 与 pitch 保留。用来堵「抄历史数值、不看画面」的捷径。

    `hist_img`（2026-11-26）：**只给最后 K 轮历史留图**，更早的历史轮退化成纯文本
    （卡片 + 动作仍在）。-1 = 全部留图。

    为什么需要：20 轮 × 21 张图 = 4224 token，实测 OOM（需 1.96 GiB 而只剩 0.99 GiB）。
    而我们已实测「3 帧与 6 帧动作 100% 一致」，说明历史图超过 3 张没有额外信息量；
    真正随轮数增长价值的是**动作文本**（惯性序列）。所以「20 轮文本 + 3 张图」
    既拿到论文的历史长度，又保住显存。
    """
    keep = True
    if card_dropout > 0:
        h = abs(hash((sample.get("sid", ""), round(float(sample.get("t", 0.0)), 3))))
        keep = (h % 1000) / 1000.0 >= card_dropout

    target, _ = AT.to_action_text(sample["act"], sample["mask"],
                                 total_pitch_rad=sample.get("dpitch"))
    msgs = [{"role": "system", "content": build_system(n_history)}]
    # 2026-11-22 修：旧代码无条件遍历 sample["hist"]，n_history=0 时仍塞进 6 张图。
    _full = (sample.get("hist") or [])
    if n_history <= 0:
        _hist = []
    elif evict > 0:
        # 2026-12-14: 批量淘汰。窗口在 [n_history, n_history+evict) 间浮动，
        # 满了才一次删 evict 帧。淘汰间隔内前缀不变，前缀缓存可复用。
        _pos = len(_full)
        _win = n_history + ((_pos - n_history) % (evict + 1)) if _pos > n_history else _pos
        _win = min(_win, len(_full))
        _hist = _full[len(_full) - _win:]
    else:
        _hist = _full[-n_history:]
    # 2026-12-01：历史 action dropout（整段或逐轮）
    if hist_action_dropout > 0 or hist_whole_dropout > 0:
        _key = "%s|%.3f" % (sample.get("sid", ""), float(sample.get("t", 0.0)))
        _hist = _hist_action_dropout(_hist, _key, hist_whole_dropout, hist_action_dropout)
    # 只有最后 hist_img 轮留图（-1 = 全留）
    _n_img = len(_hist) if hist_img < 0 else max(0, min(hist_img, len(_hist)))
    _img_from = len(_hist) - _n_img
    for _k, h in enumerate(_hist):
        if _k >= _img_from:
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": h["card"]},
                {"type": "image", "image": h["img"]},
            ]})
        else:
            # 纯文本历史轮：卡片仍在，图去掉
            msgs.append({"role": "user", "content": h["card"]})
        msgs.append({"role": "assistant", "content": h["act_text"]})
    msgs.append({"role": "user", "content": [
        {"type": "text", "text": build_card(sample, use_card=keep,
                                              lastx_dropout=lastx_dropout,
                                              numeric_dropout=numeric_dropout)},
        {"type": "image", "image": sample.get("img")},
    ]})
    msgs.append({"role": "assistant", "content": target})
    return msgs, target