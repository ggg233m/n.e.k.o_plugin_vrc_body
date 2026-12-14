# -*- coding: utf-8 -*-
"""卡片与 system prompt（2026-11-22）。

设计依据（全部来自实测）：
  * wp    = hindsight 反推未来轨迹 -> 标签泄漏，删
  * topo  = topo[0] 饱和在 6.00 / topo[2] 恒 0 / topo[1] 与动作相关 ~0，删
  * body.vx std=0.081（99%% 是 0），删
  * heading = 8 方位字母，分布 8.3%%~18.1%% 均衡
  * pitch   = 3 档，level 77.7%% / up 15.8%% / down 6.5%%
  * blocked **不进卡片** —— 那是要学的，不是要抄的
  * last_x 进卡片（2026-11-23）—— 实测 X 的方差 51% 由「上一帧的 X」解释，
    而卡片里的 omega 只解释 20%。模型要从 12 条历史消息里找 last_x 太远，
    写进卡片后紧邻当前帧。实测分工：X 靠 last_x（R2≈0.49），
    vz/Y/按键靠视觉（R2≈0.40~0.45），两者互不干扰。
"""
from __future__ import annotations

import numpy as np

from action_text import X_MAX, X_MIN, encode_x, format_x, parse_x_token

COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def heading_label(yaw_rad) -> str:
    """绝对朝向（rad, right+，相对会话起点）-> 8 方位字母。0 = N，顺时针增大。"""
    if yaw_rad is None:
        return "?"
    deg = float(np.degrees(yaw_rad)) % 360.0
    return COMPASS[int((deg + 22.5) // 45.0) % 8]


def pitch_label(pitch_deg) -> str:
    """俯仰角（度，正=抬头）-> down / level / up。阈值 ±15°。"""
    if pitch_deg is None:
        return "?"
    p = float(pitch_deg)
    if p < -15.0:
        return "down"
    if p > 15.0:
        return "up"
    return "level"


def build_card(sample, use_card: bool = True, lastx_dropout: float = 0.0,
               numeric_dropout: float = 0.0) -> str:
    """-> "[self] vz=.. omega=.. last_x=.. [intent=..] pitch=.."。

    2026-11-26 `numeric_dropout`：**堵住「抄历史数值」这条捷径**。

    动机：图像反事实实测（换黑图 / 换别世界帧）动作几乎不变，首 token KL 只有
    9.5e-06，而换 intent 的 KL 是 5.5e-02 —— 差 370 倍。即模型在动作决策上完全
    不看画面，是纯粹的「惯性 + intent」反射（模仿学习里的 causal confusion /
    copycat：`last_x`/`vz`/`omega` 比读图便宜得多，抄它们就够了）。

    做法：以 `numeric_dropout` 的概率把 vz / omega / last_x **三个值同时写成 `?`**，
    但**字段名一个不删** —— 格式固定，模型明确知道「这些值未知」，只能从历史帧
    推断自己在怎么动，视觉被迫启用。运行时若要「不给状态」，用同一种写法即可。

    ⚠️ `intent` 与 `pitch` **不参与** numeric dropout：intent 是好不容易学出来的
    高层命令，丢掉一半样本会把它又稀释回去。
    """
    if not use_card:
        return "(no telemetry)"

    def f2(v):
        v = float(v or 0.0)
        return 0.0 if abs(v) < 5e-3 else v

    b = sample.get("body") or [0.0, 0.0]
    # last_x：上一帧的 X（Δyaw 换算成 per-mille）。取 hist 最后一帧的 act_text。
    last_x = _last_x_from_hist(sample)
    # numeric_dropout：三个数值字段**同时**写成 `?`（字段名保留）。
    # 用与 lastx_dropout 相同的 (sid, t) 稳定哈希，保证同一样本每次决定一致。
    _num_hide = False
    if numeric_dropout > 0:
        import hashlib
        _k2 = "%s|%.3f|num" % (sample.get("sid", ""), float(sample.get("t", 0.0)))
        _h2 = int(hashlib.md5(_k2.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        _num_hide = (_h2 < numeric_dropout)
    # last_x dropout（2026-11-23）：运行时 last_x 是模型自己上一步的输出，
    # 错了会一路滚下去。训练时随机置 "?" 可减轻对它的依赖。
    if lastx_dropout > 0:
        import hashlib
        _key = "%s|%.3f" % (sample.get("sid", ""), float(sample.get("t", 0.0)))
        _h = int(hashlib.md5(_key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        if _h < lastx_dropout:
            last_x = "?"
    # intent（2026-11-23）：高层下发的方向命令，3 档。
    # 实测价值集中在「转弯起始」（|last_x|<0.02 且 |intent|>0.15，占 9.9%）：
    #   该子集上 仅历史 R2=0.049 -> 历史+intent R2=0.380（增益 +0.331）；
    #   全样本上只加 +0.027（平稳转弯时 intent 与 last_x 重复）。
    # 训练时由 `attach_intent()` 从未来 1 秒轨迹 hindsight 注入；
    # 运行时由高层 LLM 给。缺失时不显示该字段（保持与旧 prompt 兼容）。
    it = sample.get("intent")
    if _num_hide:
        parts = ["vz=?", "omega=?", "last_x=?"]
    else:
        parts = ["vz=%.2f" % f2(b[1]), "omega=%.2f" % f2(sample.get("body_omega")),
                 "last_x=%s" % last_x]
    # 2026-11-27：**删掉 intent**。
    #
    # 它是 `attach_intent()` 从**未来 1 秒轨迹**反推的 oracle —— 训练时把答案写进卡片，
    # 等于直接告诉模型「接下来往哪转」，视觉与 goal 都被绕过。
    # 而且它与新的 goal 语义冲突（样例里 intent=STRAIGHT 但 goal=go to the lake）。
    #
    # 运行时也没有这个字段（高层 LLM 只给 goal）。所以训练/推理本就不一致。
    # 保留 `it` 变量只为兼容旧调用；不再写入卡片。
    _ = it  # noqa: F841
    # goal（2026-11-27）：**运行时高层 LLM 下发的目标**，如 "go to the camp sign"。
    #
    # 与 intent 的区别：
    #   intent = 未来 1 秒方向的 hindsight oracle（训练时从轨迹反推，运行时不存在）
    #   goal   = 高层给的语义目标（运行时 LLM 给，训练时从末句地标反推）
    #
    # ⚠️ **不参与 numeric dropout**（同 intent）：这是输入条件，丢了模型就无从响应。
    # ⚠️ 也不参与 lastx_dropout。
    g = sample.get("goal")
    if g:
        parts.append("goal=%s" % g)
    # 2026-11-23：**删掉 heading**。留一世界验证：视觉预测 yaw 的 R2 从随机划分的
    # +0.75 掉到 -9.87，说明它靠的是记住这个世界的朝向分布，跨世界完全失效。
    # 留在卡片里会让模型去抄它，而不是学真正的信号。
    parts.append("pitch=%s" % pitch_label(sample.get("pitch_now")))
    return "[self] " + " ".join(parts)


def _last_x_from_hist(sample) -> str:
    """从 hist 最后一帧的 act_text 里取 X（固定 2 token 的 `±数字`）。缺失返回 "?"。

    2026-11-24：X 编码 = `+3` / `-2`（正数必须带 `+`），每档都 2 个 token。
    这里返回同样格式（含符号），与模型要输出的形状一致。
    """
    h = sample.get("hist") or []
    if not h:
        return "?"
    t = (h[-1] or {}).get("act_text") or ""
    s = t.replace("<|action_start|>", "").strip()
    if not s:
        return "?"
    v = parse_x_token(s.split(" ")[0])
    if v is None:
        return "?"
    return format_x(v)


# 2026-11-26：精简（225 -> ~150 token）。删掉与 Game Rules 重复的「撞墙」段，
# 压缩 intent 描述。新增 `?` 语义说明（配合 --numeric-dropout）。
CARD_SPEC = """
**Telemetry card** (text before each image):
`[self] vz=<m/s> omega=<rad/s> last_x=<+N|-N> [intent=<LEFT|STRAIGHT|RIGHT>] pitch=<level|up|down>`
- vz: forward speed; 0 = not moving.
- omega: yaw rate, positive = turning right.
- last_x: previous 200 ms turn code, same `±N` form as X. Turning has strong
  inertia: the next X is usually close to last_x.
- intent: direction command from a higher-level planner (NOT from the screen).
  It matters when last_x is near 0 and you are about to start turning; when
  last_x already points the same way, follow inertia.
- pitch: level = horizon (±15°), up, down.
- **Any of vz / omega / last_x may be `?`, meaning unknown.** When they are `?`,
  infer your motion from the history frames instead.
"""