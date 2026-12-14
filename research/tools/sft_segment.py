# -*- coding: utf-8 -*-
"""子句切分 v3（2026-11-27）：与 5 档 X 统一 + turn in place 带方向 + 最短时长。

三处改动（全部有实测依据）：
  1. **阈值与 X 的 5 档统一**：判「停」用 |X5|==0（即 |deg| < 2.5°），
     而不是旧的 |deg| < 3°。旧阈值会造成「think 写 still、X 却是 ±1」的矛盾样本。
  2. **turn_in_place 带方向**：拆成 turn_left_in_place / turn_right_in_place，
     方向取 deg 符号（已断言与 X 同号，10069 条 100% 一致）。
     旧的 turn_in_place 没有方向，模型只能猜（实测准确率仅 22.7%）。
  3. **最短时长 + 滞回**：子句 < MIN_DUR 的并入相邻同类；
     转向符号需连续 FLIP_HOLD 帧才切换，避免左右抖动切出碎子句。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TURN_DEG = 2.5          # 与 X 5 档死区一致
STOP_VZ = 0.4
MIN_DUR = 0.5           # 子句最短 0.5s（约 2-3 帧）
FLIP_HOLD = 2           # 转向方向需连续 2 帧才切换


def _kind_of(vz: float, deg: float) -> str:
    """逐帧分类。

    ⚠️ 2026-11-27 关键：`deg` **必须**是「前 2 步累计转向角」，与 `to_action_text` 里
    真值 X 的口径完全一致（`sum(om[:2]) * STEP_S`）。

    之前用单步 `om[0] * 0.2 * 57.2958`，导致起转那一帧 `om[0]` 还很小被判成 forward，
    而真值 X 已经因为 `om[0]+om[1]` 够大而是 ±2 —— 两边口径不同，边界必然偏晚。
    实测：修正前严格 onset（|X|>=2）上 still/walk 占 48%，目标 <=15%。
    """
    moving = vz >= STOP_VZ
    turning = abs(deg) >= TURN_DEG
    if moving and turning:
        return "left" if deg < 0 else "right"
    if moving:
        return "forward"
    if turning:
        return "turn_left_in_place" if deg < 0 else "turn_right_in_place"
    return "pause"


def segment(kind_seq, t_seq, deg_seq):
    """把逐帧 kind 序列切成子句（含最短时长与滞回）。"""
    n = len(kind_seq)
    if n == 0:
        return []

    # --- 滞回：转向方向连续 FLIP_HOLD 帧才认 ---
    kinds = list(kind_seq)
    last_turn = None
    streak = 0          # 当前确认方向连续帧数
    cand = None         # 反方向候选
    streak_b = 0        # 候选方向连续帧数（与 streak 独立）
    for k in range(n):
        kd = kinds[k]
        if kd in ("left", "right", "turn_left_in_place", "turn_right_in_place"):
            d = "L" if ("left" in kd) else "R"
            if last_turn is None or d == last_turn:
                last_turn, streak = d, streak + 1
            else:
                # ⚠️ 2026-12-10 修 bug：反方向候选必须**用自己的 streak** 计数，
                # 不能沿用上一方向的 streak 继续累加。
                # 旧实现 streak += 1 后判断 streak < FLIP_HOLD —— 因为 streak 里混着
                # 上一方向已经攒的帧数，稳态转向（streak 早已 >= FLIP_HOLD）时
                # **1 帧反向抖动就立刻翻转**，滞回完全失效。
                # 现在：候选方向连续 streak_b 帧才确认，<FLIP_HOLD 一律沿用旧方向。
                if d == cand:
                    streak_b += 1
                else:
                    cand, streak_b = d, 1
                if streak_b < FLIP_HOLD:
                    # 还没确认反转，先沿用上一方向
                    if kd.startswith("turn_"):
                        kinds[k] = "turn_left_in_place" if last_turn == "L" else "turn_right_in_place"
                    else:
                        kinds[k] = "left" if last_turn == "L" else "right"
                else:
                    last_turn, streak = d, streak_b
                    cand, streak_b = None, 0
        else:
            streak = 0
            cand, streak_b = None, 0     # 非转向帧清掉候选，避免跨空白累积

    # --- 合并连续同类 ---
    segs = []
    k0 = 0
    for k in range(1, n + 1):
        if k == n or kinds[k] != kinds[k0]:
            segs.append(dict(kind=kinds[k0], i0=k0, i1=k - 1,
                             t0=float(t_seq[k0]), t1=float(t_seq[k - 1]),
                             dur=float(t_seq[k - 1] - t_seq[k0]),
                             deg=float(np.sum(deg_seq[k0:k]))))
            k0 = k

    # --- 最短时长：过短的并入相邻同类 ---
    #
    # ⚠️ 2026-11-27 关键修正：**转向子句的起点不能被吞**。
    # 旧实现无条件把短子句并入「前一个」，导致 `forward` 吃掉后面转向子句的开头，
    # 起转那一帧的 think 变成 forward —— 实测严格 onset 上 still/walk 残留 19%。
    # 新规则：
    #   * 短子句是**转向类** -> 保留（不并入前一个），因为它标记了起转时刻
    #   * 短子句是非转向 -> 并入前一个（同向才并，否则并入后一个）
    TURN_KINDS = ("left", "right", "turn_left_in_place", "turn_right_in_place")
    TURN_MIN = 0.2     # 转向子句最短 0.2s（1 帧）——保留起转起点
    MOVE_MIN = MIN_DUR  # 非转向 0.5s

    # ① 先把「短 pause 夹在同向转向中间」的情况并进去
    merged = []
    k = 0
    while k < len(segs):
        s = segs[k]
        # 短 pause 且前后都是同向转向 -> 并入转向
        if (s["kind"] == "pause" and s["dur"] < MOVE_MIN
                and merged and merged[-1]["kind"] in TURN_KINDS
                and k + 1 < len(segs) and segs[k + 1]["kind"] == merged[-1]["kind"]):
            prev = merged[-1]
            nxt = segs[k + 1]
            prev["i1"] = nxt["i1"]
            prev["t1"] = nxt["t1"]
            prev["dur"] = prev["t1"] - prev["t0"]
            prev["deg"] += s["deg"] + nxt["deg"]
            k += 2
            continue
        merged.append(dict(s))
        k += 1

    # ② 最短时长：转向 >= TURN_MIN 保留，非转向 >= MOVE_MIN 保留
    out = []
    for s in merged:
        need = TURN_MIN if s["kind"] in TURN_KINDS else MOVE_MIN
        if s["dur"] >= need:
            out.append(dict(s))
            continue
        # 非转向短子句：并入前一个同类，否则等后一个
        if out and out[-1]["kind"] == s["kind"]:
            prev = out[-1]
            prev["i1"] = s["i1"]
            prev["t1"] = s["t1"]
            prev["dur"] = prev["t1"] - prev["t0"]
            prev["deg"] += s["deg"]
        else:
            s["_pending"] = True
            out.append(dict(s))

    # ③ 清理 _pending：并入后一个同类
    cleaned = []
    k = 0
    while k < len(out):
        s = out[k]
        if s.get("_pending") and k + 1 < len(out) and out[k + 1]["kind"] == s["kind"]:
            nxt = out[k + 1]
            nxt["i0"] = s["i0"]
            nxt["t0"] = s["t0"]
            nxt["dur"] = nxt["t1"] - nxt["t0"]
            nxt["deg"] += s["deg"]
            k += 1
            continue
        s.pop("_pending", None)
        cleaned.append(s)
        k += 1
    return cleaned
