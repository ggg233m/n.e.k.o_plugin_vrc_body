# -*- coding: utf-8 -*-
"""把 (12,3) 标签转成**官方原生的 200ms 动作块文本**（2026-11-21 定稿）。

格式（严格按官方）：
    <|action_start|>X Y Z ; g1 ; g2 ; g3 ; g4 ; g5 ; g6<|action_end|>

⚠️ 与上一版的关键区别：**一个块 = 200ms**，6 组各 33ms，整个块**只有一个 X**。
   上一版把 6 组 x 200ms = 1200ms 塞进一个块，组间 omega 标准差 p90=1.268
   （与整体 std 1.191 同量级）=> 共用一个 X 会丢掉 31% 的转向信息，
   而这个实验要测的恰好是 omega，等于先给自己设了个上限。

为什么 200ms 内共用一个 X 是合理的：
  相邻 0.1s 步的 |d omega| 中位数 0.050 rad/s，官方 33ms 组内 std ~0.072，
   转向在这个尺度上近似恒定。

数据来源：我们只有 100ms 粒度的标签 (12,3)，因此：
  * **X** = 前两步 omega 的累计 Δyaw = (om[0]+om[1]) * 0.1s
  * **6 组键**：每个 100ms 标签**复制成 3 组**（33ms x 3 ≈ 100ms），不插值
    n = round(|vz|/vz_full*6) 个 W（或 S），组内重复
  * **Y** = 0（pitch 待接回，见 TODO）
  * **Z** = 0（不滚轮）
  * 不使用 vx（95.6%% 落在 +-0.1，纯噪声）

执行对齐：执行器本来就只执行前 200ms（EXEC_STEPS=2 / 2Hz 重规划），
  所以「只预测下一块」与现有部署节奏完全一致，也正是 GameScaling 的用法。
"""
from __future__ import annotations

import re

import numpy as np

ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"

# ---- label 与推理前缀的对齐（2026-11-24，重要）----
#
# **根因**：`<|action_start|>` 的最后一个 token `'>'` 会与 X 的首字符合并：
#   编码 `"<|action_start|>+1 ..."` -> [..., '|', '>+', '1', ...]
#   即 `'>'` 与 `'+'` **合并成单个 token `'>+'`**（`'-` 同理 -> `'>-'`）。
# 而 label 若按 `encode(body)` 的边界（`['+', '1', ...]`）来贴，就**整体错位一格**：
#   `labels[st]` 期望 `'+'`，序列里那个位置却是 `'>+'`。
# 后果（实测 B/D/H 组）：模型从未学过「在 `'|'` 之后输出 `'+'`」，
#   推理时首 token 全落在数字上，`P('-')` 恒为 0，非零样本符号准确率 0.7%（低于随机）。
#
# **修复**：prompt 与 body **分开 encode 再拼 id**，让 label 从 `'>+'` 开始——
# 这与官方数据本身的形态一致（官方示例 `-37 -3 0 ; ...` 也是 `'>-'` 起头），
# 不引入官方没有的分隔符。
#
#   prompt_ids = encode(p0 + TC) + encode(ACTION_START)[:-1]   # 切在 `'>'` 之前
#   label_ids  = encode(ACTION_START)[-1:] + encode(body + "<|im_end|>")
#
# 实测：`manual == full_ids[:len(manual)]` 为 True（前缀严格一致），
# label 首 token = `'>+'`，与官方形态吻合。
#
# **不变量断言**（训练时必须校验，防止以后改格式再踩坑）：
#   train_ids[:len(prompt_ids)] == prompt_ids
ACTION_HEAD = ACTION_START[:-1]    # '<|action_start' 去掉结尾的 '>'

CHUNK_STEPS = 6          # 官方 6 组
CHUNK_S = 0.2            # 官方 200ms
STEP_S = 0.1             # 我们的标签粒度
STEPS_IN_CHUNK = 2       # 200ms / 100ms = 2 步
GROUPS_PER_STEP = 3      # 6 组 / 2 步 = 3（单个 100ms 标签复制成 3 组）

YAW_FULL_RAD = 1.0       # delta_yaw 满量程（p99 = 0.915）
VZ_FULL = 4.295          # vz 满量程（p99）
MOUSE_LIMIT = 1000

# ---- Y（上下视角）的 16 档编码（2026-11-24）----
# 数据来源：`pitch_now` 的相邻帧差（`act` 里没有 pitch 列）。
# **必须用未来版本** `pitch[t+1]-pitch[t]`，与 X 的「未来 200ms 动作」一致：
#   过去 pitch[t]-pitch[t-1]: std=4.29 deg
#   未来 pitch[t+1]-pitch[t]: std=4.29 deg（同分布，但因果方向对）
# 量程取 p0.1/p99.9 = ±38.0 deg，档宽 4.75 deg，量化 MAE 0.53 deg，超量程 0.10%。
# 档位分布：0 档 83.2%（远比 X 的 60% 更不平衡——人很少抬头低头）。
# 为什么值得编：视觉对 Y 的 R2 = **0.398**（远高于 X 的 0.026），是视觉真正有贡献的目标。
PITCH_FULL_RAD = float(np.radians(38.0))
Y_BINS = 16
Y_STEP_RAD = (PITCH_FULL_RAD * 2.0) / Y_BINS      # 0.0830 rad = 4.75 deg
Y_MIN = -(Y_BINS // 2)
Y_MAX = Y_BINS // 2 - 1


def encode_y(total_pitch_rad):
    """累计 dpitch(rad) -> -8..+7 的整数档位。"""
    v = float(total_pitch_rad) / Y_STEP_RAD
    return int(np.clip(np.round(v), Y_MIN, Y_MAX))


def format_y(code):
    """-8..+7 档位 -> 固定 2 token 字符串（正数带 `+`），与 X 同形。"""
    v = int(np.clip(code, Y_MIN, Y_MAX))
    return ("+%d" % v) if v >= 0 else str(v)

# ---- X 的 16 档离散编码（2026-11-23）----
# 为什么离散：逐位十进制 X 在 0.8B 上不可学。实测「复制 last_x」的 token 命中率
# 只有 24.8%，对应 loss 卡在 0.61——那是数学上限，不是训练不足。
# 16 档（每档 7.16 deg）下：复制 last_x 完全命中 63.3%、±1 档 87.8%，
# 纯量化误差仅 MAE 1.29 deg，p95 3.32 deg。2Hz 闭环可修正残余。
# 编码范围 -8..+7（16 个值），其中 0 占 61.2%（不转向）。
# 2026-11-26：**16 档 -> 32 档**，步长 7.16° -> 5.00°，覆盖 ±80°。
#
# 依据（5000 条训练样本实测）：
#   16 档：step 7.16°，0 档 ±3.58°，非零 63.9%，截断 0.9%（47 条），H=2.109 nat
#   32 档：step 5.00°，0 档 ±2.50°，非零 67.7%，截断 0.0%，      H=2.453 nat
#
# 收益：非零样本 +3.8 点、熵 +16%、消灭截断（数据真实范围 -80.8~+72.3°）。
# 代价：每档样本从 188 条降到 113 条；token 长度 2 -> 2~3（`+15` 是 3 token）。
#
# ⚠️ 覆盖范围**故意只到 ±80°**而不是全圈：数据 1%/99% 分位是 -46.4/+45.3°，
# ±80° 已完全覆盖，再宽只会摊薄每档样本。
# 2026-11-27：**32 档 -> 5 档**（0 / ±小 / ±大）。
#
# 依据（5000 条训练样本实测）：
#   32 档：31 个非零档位，平均 72 条/档；最少的档位只有 1 条（X=±14），
#          9 个档位 <10 条 —— 这些档位实际学不到，是噪声。
#    5 档：不动 55.5% / 小左 9.6% / 小右 9.8% / 大左 11.9% / 大右 13.2%，
#          四个非零档平均 556 条/档（7.7 倍）。
#
# 死区选 **±2.5 度**（即 X=0 就是死区），不是 ±7.5/±12.5：
#   | 死区 | 不动 | 小转 | 大转 |
#   | ±2.5 | 55.5% | 19.4% | 25.1% |  <- 小/大接近平衡
#   | ±7.5 | 74.9% | 15.2% | 10.0% |  <- 大转样本不足
#   |±12.5 | 84.1% | 11.4% |  4.5% |  <- 更糟
# 32 档量化本身已有 ±2.5 度死区（X=0 表示 |转角|<2.5 度），再扩大会丢信息。
#
# 语义映射：
#   X=0        不动（|转角| < 2.5 度）
#   X=±1       小转（原来 32 档的 ±1，约 2.5~7.5 度）
#   X=±2       大转（原来 32 档的 |X|>=2，即 >=7.5 度）
X_BINS = 5
X_STEP_RAD = float(np.radians(5.0))              # 保留：5 档「小转」= 原 32 档 1 档 = 5 度
X_MIN = -2
X_MAX = 2

# 32 档 -> 5 档的原始档位阈值（供 to_5bin 用）
X5_SMALL_MAX = 1        # |32档| <= 1 -> 小转；>= 2 -> 大转

# ---- X 的**固定 2-token** 编码：「符号 + 数字」（2026-11-24）----
#
# 演变过程（全部有实测依据）：
#   1. 逐位十进制 `-1000..1000`：负数是 1~4 个 token，复制 last_x 命中率仅 24.8%
#   2. 16 档整数 `-8..+7`：负数 2 token（`-`+数字），0 和正数 1 token。
#      B 组实测在 284 个非零真值样本上：pred=0 有 235 条、pred=1 有 49 条、
#      **pred 为负 0 条**、pred>=2 0 条——模型从未输出过 `-`。
#      根因：符号是首 token 的「二选一」，而 `0` 只需 1 个 token，贪心永远选它。
#   3. 希腊字母单 token：解决了长度不一，但实测 embedding 有序性极差
#      （Spearman(下标距离, 余弦相似) = **−0.145**，数字是 **−0.870**），
#      等于放弃模型自带的数值先验。
#   4. **当前方案：固定 2 token，正数带 `+`**。
#      所有 16 档都是 `["+","0"]..["+","7"], ["-","1"]..["-","8"]`，
#      动作串总长恒定 **18 token**（实测单一值）。
#      好处：第 1 个 token 只决定方向（+/−），第 2 个只决定大小（0~7），
#      两个决策位置固定且都有强先验，不再是「要不要出负号」的二选一。
X_SYMBOLS = ("+", "-")


def to_5bin(x32):
    """32 档原始档位 -> 5 档。**只在编码阶段用**（旧数据是 32 档）。

    x32=0 -> 0；|x32|<=1 -> ±1；|x32|>=2 -> ±2。
    """
    v = int(x32)
    if v == 0:
        return 0
    s = 1 if v > 0 else -1
    return s * (1 if abs(v) <= X5_SMALL_MAX else 2)


def from_5bin(x5):
    """5 档 -> 近似的 32 档代表值（用于与旧评测对齐/反解角度）。"""
    v = int(np.clip(x5, X_MIN, X_MAX))
    if v == 0:
        return 0
    s = 1 if v > 0 else -1
    return s * (1 if abs(v) == 1 else 2)


def format_x(code):
    """档位 -> 字符串（正数带 `+`）。5 档下恒为 2 token：`+0`..`+2` / `-1`..`-2`。"""
    v = int(np.clip(code, X_MIN, X_MAX))
    return ("+%d" % v) if v >= 0 else str(v)


def x_token_len(code):
    """5 档下恒为 2 token（符号 + 1 位数字）。保留函数以兼容旧调用点。"""
    return 2


def parse_x_token(text):
    """从动作串首段解析档位。兼容 `+15` / `-16` / `3` 等写法（32 档含两位数）。"""
    t = (text or "").strip()
    if not t:
        return None
    try:
        return int(np.clip(int(t), X_MIN, X_MAX))
    except Exception:
        return None


def encode_x_32(total_yaw_rad):
    """累计 Δyaw(rad) -> 原始 32 档（-16..+15，步长 5°）。**内部用，不直接进 label。**"""
    v = float(total_yaw_rad) / X_STEP_RAD
    return int(np.clip(np.round(v), -16, 15))


def encode_x(total_yaw_rad):
    """累计 Δyaw(rad) -> **5 档**（-2..+2）。

    2026-11-27：先按 5 度量化到 32 档，再按 to_5bin 合并：
      |转角| < 2.5°        -> 0   (不动)
      2.5° ~ 7.5°          -> ±1  (小转)
      >= 7.5°              -> ±2  (大转)
    """
    return to_5bin(encode_x_32(total_yaw_rad))


def decode_x(code, yaw_full=YAW_FULL_RAD):
    """5 档（或字符串）-> 累计 Δyaw(rad) 的**代表值**。

    注意：5 档是有损量化，无法精确反解。这里返回每档的中心近似值：
      0 -> 0 rad;  ±1 -> ±5°;  ±2 -> ±10°
    """
    if isinstance(code, str):
        code = parse_x_token(code)
        if code is None:
            code = 0
    v = int(np.clip(code, X_MIN, X_MAX))
    return float(from_5bin(v)) * X_STEP_RAD


def chunk_from_labels(act_12x3, mask_12):
    """取前 200ms（前 2 步）作为要预测的原生块。返回 (om2, vz2, valid2)。"""
    a = np.asarray(act_12x3, np.float64)
    m = np.asarray(mask_12, np.float64)
    vz = a[:STEPS_IN_CHUNK, 1]
    om = a[:STEPS_IN_CHUNK, 2]
    valid = m[:STEPS_IN_CHUNK] > 0
    return om, vz, valid


def to_action_text(act_12x3, mask_12, yaw_full=YAW_FULL_RAD, vz_full=VZ_FULL,
                  total_pitch_rad=None):
    """(12,3)+(12,) -> 官方 200ms 动作块文本。返回 (text, info)。"""
    om, vz, valid = chunk_from_labels(act_12x3, mask_12)
    yf = float(yaw_full)
    vf = float(vz_full)

    # --- X：前 200ms 的累计 Δyaw -> 16 档（2026-11-23）---
    total_yaw = float(np.sum(om[valid])) * STEP_S if valid.any() else 0.0
    mx = encode_x(total_yaw)

    # --- 6 组键：**严格按官方格式**（2026-11-24 最终版）---
    #
    # 官方 README 原文：
    #   "Then list 6 groups of keys; within each group, keys are separated by
    #    spaces, and groups are separated by semicolons.
    #    - Each group can contain up to 4 keys.
    #    - If a group has no keys, leave it empty but keep the `;`."
    #   "6 steps of 33 ms each"
    #
    # 所以每个 `;` = 一个 33ms 时间步，组内列出**这一步要按的键**。
    # `act` 有 12 步 × 16.7ms，正好每 2 步合并成 1 个 33ms 组。
    #
    # 演进记录（前面几种都被实测否决）：
    #   * `W W W`（重复 W 表示按 3 帧）：长度 18~48 共 11 种，且语义错
    #   * `3W`（数字+W）：长度 30 恒定，但 `3W` 不是按键名，官方格式里没有意义
    #   * 只用前 2 步复制 3 次：6 组只有 1~2 个不同值（实测 {1:1358, 2:642}）
    # 正确做法：真实 12 步降采样成 6 个「按/不按」，实测 36 种真实模式
    #   （...... 38.7% / WWWWWW 15.3% / ...WWW 3.9% / WW.... 3.8% / .....W 3.3%）。
    # 关键好处：长度**天然恒定 18 token**（空组的 ` ; ` 与 ` W` 都是 2 token）。
    a_all = np.asarray(act_12x3, np.float64)
    m_all = np.asarray(mask_12, np.float64)
    groups = []
    for k in range(CHUNK_STEPS):
        i0, i1 = 2 * k, 2 * k + 1
        if i1 >= a_all.shape[0] or (m_all[i0] <= 0 and m_all[i1] <= 0):
            groups.append("")
            continue
        v = float((a_all[i0, 1] + a_all[i1, 1]) / 2.0)
        if abs(v) > 0.1:
            groups.append("W" if v >= 0 else "S")
        else:
            groups.append("")

    # X/Y/Z 各固定 2 token（`±N`），6 组键按官方格式，整串恒定 18 token。
    xc = format_x(int(mx))
    # Y：上下视角。传 None 时保持旧行为（`+0`），保证老调用点不破。
    if total_pitch_rad is None:
        yc = "+0"
    else:
        yc = format_y(encode_y(total_pitch_rad))
    # Z：滚轮。数据里完全没有这一列，恒为 0（但仍占 2 token 以保持定长）。
    zc = "+0"
    # 2026-11-24：**严格照官方格式拼接**。
    #
    # 官方示例（README）：
    #   `<|action_start|>-37 -3 0 ; LB S ; LB ; LB ; LB ; LB ; LB<|action_end|>`
    #   `<|action_start|>0 0 0 ; ; ; ; ; ; <|action_end|>`   <- 空组是相邻 `; ;`
    # 即：组间分隔是 ` ;`（分号前有空格、分号后没有），空组就是两个 `;` 相邻，
    # **不额外填空格**。
    #
    # 原本想让长度恒定，试了几种 padding 写法，结果都偏离官方格式。
    # 如实测：官方写法下 full 长度随 W 个数在 **24~30 之间变化**（7 种），
    # 这是官方数据本身就有的性质（`<|action_start|>`/`<|action_end|>` 是 6 个
    # **普通 token**，不是 special token，所以相邻字符会影响切分）。
    # 训练时 `--fixed-len 1792` 已经把 batch 内序列长度统一，label 长度变化无害。
    _g = "".join([((" " + g) if g else "") + " ;" for g in groups])
    body = "%s %s %s ;%s" % (xc, yc, zc, _g)
    return ACTION_START + body + ACTION_END, dict(
        mouse_x=mx, mouse_y=(0 if total_pitch_rad is None
                           else encode_y(total_pitch_rad)),
        x_char=xc, y_char=yc, groups=groups, body=body, total_yaw=total_yaw)


def decode_action_text(text, yaw_full=YAW_FULL_RAD, vz_full=VZ_FULL, require_end=False):
    """动作文本 -> (6,3) 组级动作，单位 (vx, vz m/s, omega rad/s)。

    2026-11-21：默认 **不要求 `<|action_end|>`**。
    理由：`<|action_start|>` / `<|action_end|>` 都是 **6 个普通 token**（实测），
    0.8B 在有限样本下学不会；官方 `finalize()` 也是「由代码补 end」而不是让模型生成。
    所以这里只要拿到「X Y Z ; 6 组」即可，end 缺失不算失败。
    """
    m = re.search(re.escape(ACTION_START) + r"(.*?)" + re.escape(ACTION_END), text, re.S)
    if m:
        body = m.group(1)
    else:
        if require_end:
            return None
        i = text.rfind(ACTION_START)
        body = text[i + len(ACTION_START):] if i >= 0 else text
        body = body.split(ACTION_END)[0]
    parts = [p.strip() for p in body.split(";")]
    if len(parts) < 1 + CHUNK_STEPS:
        return None
    # 2026-11-24：首段是 "<希腊字母> 0 0"，字母 -> 档位
    head = parts[0].split()
    if not head:
        return None
    # 首段现在是 `±3` 这种整体（一个 part），直接解析
    _v = parse_x_token(head[0])
    if _v is None:
        return None
    mx = float(_v)
    # 整个块共用一个 X => 摊成常数角速度（Δyaw / 块时长）
    # 2026-11-23：mx 现在是 -8..+7 的档位（不是 per-mille）
    total_yaw = decode_x(mx, yaw_full)
    om = total_yaw / CHUNK_S
    out = np.zeros((CHUNK_STEPS, 3), np.float64)
    for k in range(CHUNK_STEPS):
        grp = parts[k + 1].split() if k + 1 < len(parts) else []
        nW = sum(1 for t in grp if t.upper() == "W")
        nS = sum(1 for t in grp if t.upper() == "S")
        out[k, 1] = (nW - nS) / 6.0 * float(vz_full)
        out[k, 2] = om
    return out


# TODO(2026-11-21)：接回 pitch —— Mouse Y 用绝对俯仰角分 3~5 档，
# 见文档 §9.7（非水平占 25.8% 时间，水平档停留 p50=4.76s，低头 6.5%/抬头 17.1%）。