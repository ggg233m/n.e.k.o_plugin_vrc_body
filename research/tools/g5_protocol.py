# -*- coding: utf-8 -*-
r"""G5 训练与运行时**唯一共享**的原生协议层（2026-12-10）。

设计原则（每一条都有实测依据，见 Docs/GOTO数据与历史dropout阶段结论 §4.2、§8.6）：

1. system prompt 逐字复用官方 6 段骨架。G4 的失败一半来自自造 prompt：
   官方 checkpoint 只在它自己的 **...** 段标题下行为正常，改标题会掉格式。
2. user 轮只有 "current game screen" + 图。G4 的 [self] vz/omega/last_x
   遥测卡片让模型学会抄 last_x（实测：不给历史轮时起转率 1.9% -> 80.2%，
   说明它一直在抄而不是看图）。G5 彻底删掉这张卡。
3. 动作码严格 200 ms。action_text 的 X 是 5 档整数，官方是屏幕千分比整数；
   这里的映射 {-2:-160, -1:-55, 0:0, +1:55, +2:160} 让 |X|*90/1000 度数
   与 5 档语义（±2.5 / ±7.5 边界）对齐。
4. 6 组键只取前 2 步。训练标签 act 是 12 步 × 100 ms = 1.2 s，
   而官方一个块就是 200 ms。G5 把映射写成显式常量，避免再出现 6 倍时间错位。
5. 历史动作 dropout 的哈希必须含 epoch。G4 的 key 是 sid|t，
   结果同一批 14% 的样本每个 epoch 都丢同样的历史 —— 那是固定子集，不是增强。
6. 镜像必须往返一致。mirror(mirror(s)) == s，且方位词替换走词边界，
   不能把 straight 变成 sleft。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EX_DIR = ROOT / ".tmp" / "gamescaling_ex"

# ---------------------------------------------------------------- 常量
ACTION_START = "<|action_start|>"
ACTION_END = "<|action_end|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
USER_TURN_TEXT = "current game screen"      # 官方常量，逐字不动

CHUNK_MS = 200.0
CHUNK_STEPS = 6
STEP_MS = CHUNK_MS / CHUNK_STEPS            # 33.33 ms
MAX_KEYS_PER_STEP = 4

# 我们的 5 档 X / Y -> 官方屏幕千分比代表值（X>0 右转, Y>0 低头）
X5_TO_MILLE = {-2: -160, -1: -55, 0: 0, 1: 55, 2: 160}
MILLE_TO_X5 = {v: k for k, v in X5_TO_MILLE.items()}
Y5_TO_MILLE = {-2: -160, -1: -55, 0: 0, 1: 55, 2: 160}
MILLE_TO_Y5 = {v: k for k, v in Y5_TO_MILLE.items()}
X_STEP_DEG = 5.0                            # action_text：1 档 = 5 度
YAW_FULL_RAD = 1.0
VZ_FULL = 4.295

# 5 档边界（度，绝对值）
X5_DEAD_DEG = 2.5
X5_SMALL_MAX_DEG = 7.5
Y5_DEAD_DEG = 2.5
Y5_SMALL_MAX_DEG = 7.5

# 官方原生空动作（历史 dropout 用它，不能塞英文占位符）
NATIVE_NOOP = ACTION_START + "0 0 0 ;  ;  ;  ;  ;  ;" + ACTION_END

# 官方 74 token 键位词表（与 gamescaling_action.KEY_VOCAB 一致）
LETTER_KEYS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGIT_KEYS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
FUNCTION_KEYS = ("One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
                 "Nine", "Ten", "Eleven", "Twelve")
MOUSE_BUTTON_KEYS = ("LB", "RB", "MB")
ARROW_KEYS = ("Up", "Down", "Left", "Right")
SPECIAL_KEYS = ("Shift", "Ctrl", "Alt", "Tab", "Caps", "Esc", "Space", "Enter", "Back",
                "Delete", "Insert", "Home", "End", "Pause")
PUNCTUATION_KEYS = ("Equal", "Minus", "Period", "Slash", "Quote")
KEY_VOCAB = frozenset(LETTER_KEYS + DIGIT_KEYS + FUNCTION_KEYS + MOUSE_BUTTON_KEYS
                      + ARROW_KEYS + SPECIAL_KEYS + PUNCTUATION_KEYS)

# 支持的 6 类技能
SKILLS = ("GOTO", "FOLLOW_PATH", "PASS_BY", "LOOK_AT", "STOP", "EXPLORE")


# ---------------------------------------------------------------- 官方模块加载
def load_official(ex_dir=None):
    """把官方包按 gsx.* 装进 sys.modules，返回 (action, prompt)。

    官方内部是相对 import，缺 keymaps.py 会失败；这里补一个空映射 stub
    （translate_controls 我们不用，模块级正则用空映射仍可编译）。
    """
    import importlib.util
    import sys
    import types

    ex = Path(ex_dir or EX_DIR)
    if "gsx.action" in sys.modules:
        return sys.modules["gsx.action"], sys.modules["gsx.prompt"]

    pkg = types.ModuleType("gsx")
    pkg.__path__ = [str(ex)]
    sys.modules["gsx"] = pkg
    km = types.ModuleType("gsx.keymaps")
    km.PLAYWRIGHT_TO_TOKEN = {}
    sys.modules["gsx.keymaps"] = km

    def _load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    action = _load("gsx.action", ex / "gamescaling_action.py")
    prompt = _load("gsx.prompt", ex / "gamescaling_prompt.py")
    return action, prompt


# ---------------------------------------------------------------- 任务板
VRC_RULES_HEAD = (
    "You are playing VRChat, a social VR sandbox, in first person. You see the world "
    "through your own eyes and move with the keyboard and mouse.\n"
    "\n"
    "## What you see on screen\n"
    "- First-person view; the camera is your head and turns with the mouse.\n"
    "- The world is a large walkable space with tents, signs, lanterns, paths, tables "
    "and other landmarks laid out around you.\n"
    "- Objects close to the camera look large; distant ones look small. Objects that "
    "are not in view are to your left, right or behind you.\n"
    "\n"
    "## Rules\n"
    "- W walks forward, S walks backward.\n"
    "- A and D step sideways; they do NOT turn you.\n"
    "- Mouse X turns your view horizontally (negative left, positive right).\n"
    "- Mouse Y pitches your view vertically (negative looks up, positive looks down); "
    "keep the horizon near center when walking.\n"
    "- Holding W while the view stops advancing means you are blocked by something "
    "and should turn before pressing W again.\n"
    "- You move at walking speed, so you may need several seconds to reach a landmark.\n"
)

VRC_KEY_BINDINGS = [
    ("W", "Move forward"),
    ("S", "Move backward"),
    ("A", "Strafe left"),
    ("D", "Strafe right"),
    ("Shift", "Sprint"),
]


@dataclass
class Task:
    """一条任务板描述。"""

    skill: str = "GOTO"
    landmark: str = ""
    rem_dist: float | None = None      # 有米制剩余距离时才进 user 轮
    # PASS_BY 专用：绕行侧。"" | "left" | "right"。
    # 有值时写进 objective，镜像时要跟着互换（否则镜像样本任务板自相矛盾）。
    side: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.skill not in SKILLS:
            raise ValueError("skill 必须是 %s 之一，收到 %r" % (SKILLS, self.skill))
        if self.side not in ("", "left", "right"):
            raise ValueError("side 必须是 \"\"|left|right，收到 %r" % (self.side,))


# 复数地标表：让 "until the X are centered" 主谓一致（v6 修复 v5 视觉审计 P2-2）。
# 只列实测出现过的复数地标 + 常见复数名词，其余按启发式（s/es 结尾且不在白名单）判定。
PLURAL_LANDMARKS = frozenset({
    "pine trees", "beige couches", "windows", "lanterns", "curtains", "stairs",
    "rocks", "cushions", "lights", "cubes", "flowers", "beams", "pillars", "signs",
    "tables", "chairs", "panels", "stones", "steps", "posters", "pictures",
    "railings", "glass windows", "wooden beams", "string lights", "neon lights",
    "festival stalls", "stone steps", "round tables", "bookshelves", "shelves",
    "potted plants", "palms", "trees", "bushes", "boats", "benches", "boxes",
})
# 单数但以 s 结尾的词，避免被误判成复数
SINGULAR_S_WORDS = frozenset({
    "glass", "grass", "moss", "boss", "bus", "canvas", "lens", "atlas", "iris",
    "chaos", "kiosk", "desk", "mask", "disk", "whisk", "basilisk",
})


def landmark_is_plural(lm):
    """-> True 表示该地标在英文里是复数（用 are centered / toward them）。"""
    t = (lm or "").strip().lower()
    if not t:
        return False
    # 去掉前导冠词，只留名词短语
    t = re.sub(r"^(?:the|a|an)\s+", "", t).strip()
    if t in PLURAL_LANDMARKS:
        return True
    last = t.split()[-1] if t.split() else t
    if last in SINGULAR_S_WORDS:
        return False
    if last in PLURAL_LANDMARKS:
        return True
    # 启发式：以 s / es 结尾，且不是 -ss / -us / -is
    if re.search(r"(?:ch|sh|x|z)es$", last):
        return True
    if re.search(r"[^su]s$", last):
        return True
    return False


def objective_text(task):
    """-> ## Current Objective 的内容（自然英文游戏规则风格）。"""
    lm = (task.landmark or "landmark").strip()
    s = task.skill
    _pl = landmark_is_plural(lm)
    _are = "are" if _pl else "is"
    _them = "them" if _pl else "it"
    if s == "GOTO":
        return ("Walk to the %s and stop when close. Turn the camera with Mouse X and Mouse Y "
                "until the %s %s centered on screen, then hold W to move toward %s."
                % (lm, lm, _are, _them))
    if s == "FOLLOW_PATH":
        return ("Follow this path forward. Keep the walkable ground centered on screen "
                "with Mouse X and hold W; turn before pressing W again if the way ahead "
                "is blocked.")
    if s == "PASS_BY":
        subj = (lm[0].upper() + lm[1:]) if re.match(r"^(?:the|a|an)\s+", lm, re.I) else ("A " + lm)
        blk = "blocks the path." if re.search(r"\bahead\b", subj, re.I) else "blocks the way ahead."
        if task.side in ("left", "right"):
            # 明确写出绕哪一侧：这是镜像增强必须同步 side 的原因
            return ("%s %s Steer around it on its %s side with "
                    "Mouse X and keep W held to walk past, then continue forward."
                    % (subj, blk, task.side))
        return ("%s %s Steer around it with Mouse X and keep W held "
                "to walk past, then continue forward." % (subj, blk))
    if s == "LOOK_AT":
        return ("Turn in place with Mouse X and Mouse Y until the %s %s centered on screen, "
                "then stop turning and stand still." % (lm, _are))
    if s == "STOP":
        return "You have arrived. Stop moving immediately and stand still."
    if s == "EXPLORE":
        return ("Look around and move through the space to find somewhere interesting. "
                "Keep the open ground ahead visible and walk toward it.")
    raise ValueError(s)


# ---------------------------------------------------------------- v7 自然英文目标改写
# 每技能 6~8 种变体，全英文、复数主谓一致、保留 side 以便镜像互换。
_OBJ_V7 = {
    "GOTO": [
        "Head for the {lm}. Turn with Mouse X and Mouse Y until the {lm} {are} centered, then hold W to close the distance and stop once you are near.",
        "Make your way to the {lm}. Keep it centered with Mouse X and Mouse Y, press W to approach, and halt when you get close.",
        "Walk toward the {lm}. Use Mouse X and Mouse Y to bring the {lm} to the middle of the screen, hold W, and stop on arrival.",
        "Approach the {lm} and stop when near. Center the {lm} with Mouse X and Mouse Y, then hold W to move in.",
        "Go to the {lm}. Line the {lm} up with Mouse X and Mouse Y, walk forward with W, and stop once you reach {them}.",
        "Move to the {lm}. Use Mouse X and Mouse Y to aim at the {lm}, hold W to advance, and come to a halt nearby.",
        "Close in on the {lm}. Center it with Mouse X and Mouse Y, keep W held while approaching, and stop when you are close.",
    ],
    "FOLLOW_PATH": [
        "Follow the path forward. Keep the clear ground centered with Mouse X and hold W; ease off W before turning if something blocks the way.",
        "Keep walking along this path. Center the open ground with Mouse X, hold W to advance, and turn first when the way ahead is blocked.",
        "Stay on the route ahead. Use Mouse X to keep the walkable ground centered, hold W, and release W before steering around an obstacle.",
        "Walk forward along the path. Center the open floor with Mouse X and Mouse Y, hold W, and turn before pressing W again if blocked.",
        "Continue down this path. Keep the clear ground in the middle with Mouse X, hold W to move, and stop pressing W when blocked.",
        "Track the path ahead. Keep the open ground centered with Mouse X, hold W while it is clear, and ease off W to turn when blocked.",
        "Move along the path. Center the walkable ground with Mouse X and Mouse Y, hold W, and loosen W before turning at an obstacle.",
    ],
    "PASS_BY": [
        "The {lm} blocks the way ahead. Steer around it on its {side} side with Mouse X, keep W held to walk past, then continue forward.",
        "A {lm} is in your path. Move around it to the {side} with Mouse X, keep W pressed to get past, and carry on.",
        "Something blocks ahead: the {lm}. Slide around its {side} side using Mouse X, hold W to pass, then keep going.",
        "The {lm} stands in the way. Go around it on the {side} with Mouse X, hold W to clear it, and resume forward travel.",
        "An obstacle, the {lm}, is ahead. Pass it on the {side} side with Mouse X, keep W held, and continue once clear.",
        "The {lm} obstructs the path. Route around its {side} side with Mouse X, keep W down to slip past, then move on.",
        "You need to get past the {lm}. Steer to its {side} side with Mouse X, hold W while passing, and continue ahead.",
    ],
    "LOOK_AT": [
        "Turn in place with Mouse X and Mouse Y until the {lm} {are} centered on screen, then stop turning and stand still.",
        "Rotate on the spot with Mouse X and Mouse Y to bring the {lm} to the middle, then hold still without walking.",
        "Face the {lm} by turning with Mouse X and Mouse Y, and stop turning once {them} {are} centered. Do not walk.",
        "Pivot in place with Mouse X and Mouse Y until the {lm} {are} centered, then stay put and stop turning.",
        "Swing your view with Mouse X and Mouse Y to center the {lm}, then stand still and stop turning.",
        "Aim at the {lm} using Mouse X and Mouse Y, stop once {them} {are} centered, and remain motionless.",
        "Turn your head with Mouse X and Mouse Y until the {lm} {are} in the middle, then freeze in place.",
    ],
    "STOP": [
        "You have arrived. Stop moving immediately and stand still.",
        "You are there. Release every key and stay motionless.",
        "Arrival reached. Press nothing and remain still.",
        "You have reached the spot. Stop all movement and hold still.",
        "You are close enough. Let go of the keys and do not move.",
        "Destination reached. Stop walking and keep still.",
        "You have made it. Release W and stand motionless.",
    ],
    "EXPLORE": [
        "Look around and move through the space to find somewhere interesting. Keep the open ground ahead visible and walk toward it.",
        "Wander the area. Keep the clear ground in view with Mouse X and walk toward whatever looks open and interesting.",
        "Explore freely. Center the open space with Mouse X and Mouse Y and head toward it at a walk.",
        "Roam the surroundings. Keep the open ground visible and move toward it to discover something new.",
        "Survey the space and walk into the open. Use Mouse X to keep clear ground centered and head that way.",
        "Look about and pick a direction. Keep the walkable ground in view and stroll toward it.",
        "Wander and take in the scene. Keep the open ground ahead visible and walk toward it.",
    ],
}


def objective_text_v7(task, variant=0):
    """6 技能 x 6~8 种自然英文目标改写（复数主谓一致；保留 side 供镜像互换）。"""
    lm = (task.landmark or "landmark").strip()
    s = task.skill
    if s not in _OBJ_V7:
        raise ValueError(s)
    tmpl = _OBJ_V7[s]
    t = tmpl[int(variant) % len(tmpl)]
    pl = landmark_is_plural(lm)
    side = task.side if task.side in ("left", "right") else "left"
    # ⚠️ 模板里已经写了 "the {lm}" / "A {lm}"，故这里只做冠词归一：
    #   - 若 lm 自带 the/a/an，先剥掉（模板会重新加）
    #   - 剥完再用裸名词替换，避免出现 "the the X" / "A the X"
    lm_bare = re.sub(r"^(?:the|a|an)\s+", "", lm, flags=re.I).strip() or "landmark"
    return (t.replace("{lm}", lm_bare)
             .replace("{are}", "are" if pl else "is")
             .replace("{them}", "them" if pl else "it")
             .replace("{side}", side))


def objective_variant_count(skill):
    return len(_OBJ_V7.get(skill, ()))


def build_system_prompt(task, prompt_mod=None, cadence_ms=200,
                        objective_override=None):
    """官方 6 段骨架 + 任务板目标（只写进 Game Rules 的 ## Current Objective）。

    cadence_ms=400 时：
      - 官方第一句里的 "200ms" -> "400ms"、"33ms" -> "66ms"（只替换这两个数字，
        官方 6 段 **...** 标题骨架一字不改）；
      - 把抑制思考的那句改成鼓励简短决策思考；
      - 目标文本改用 objective_override（通常是 objective_text_v7）。
    """
    if prompt_mod is None:
        _, prompt_mod = load_official()
    obj = objective_override if objective_override is not None else objective_text(task)
    rules = VRC_RULES_HEAD + "\n## Current Objective\n" + obj + "\n"
    txt = prompt_mod.build_system_prompt(
        "VRChat", rules=rules, key_bindings=VRC_KEY_BINDINGS, mouse_aim=True)
    if int(cadence_ms) == 400:
        txt = txt.replace("200ms", "400ms").replace("33ms", "66ms")
        txt = _v7_encourage_think(txt)
    return txt


_THINK_SUPPRESS_PAT = re.compile(
    r"If the current situation continues the previous strategy,\s*output the action directly\.\s*"
    r"Think only when[^.]*\.", re.I)


def _v7_encourage_think(text):
    """400ms 下把"抑制思考"改成"鼓励一句简短决策思考"。"""
    repl = ("Briefly state the target or obstacle state in one short sentence before "
            "outputting the action.")
    new = _THINK_SUPPRESS_PAT.sub(repl, text)
    if new == text and "output the action directly" in text:
        # 正则没匹配上时做保守替换
        new = text.replace("output the action directly", "briefly state the situation first")
    return new


def user_text_for(task):
    """user 轮文本：官方常量，仅当有米制距离时附极短提示。"""
    if task.rem_dist is None:
        return USER_TURN_TEXT
    return "%s (remaining distance: %.1fm)" % (USER_TURN_TEXT, float(task.rem_dist))


# ---------------------------------------------------------------- 动作编码
def encode_x5(total_yaw_rad):
    """累计 dyaw(rad) -> 5 档（右正）。

    |deg| < 2.5 -> 0；2.5~7.5 -> ±1；>= 7.5 -> ±2
    """
    deg = float(np.degrees(float(total_yaw_rad)))
    a = abs(deg)
    if a < X5_DEAD_DEG:
        return 0
    s = 1 if deg > 0 else -1
    return s * (1 if a < X5_SMALL_MAX_DEG else 2)


def x5_to_mille(x5):
    v = int(np.clip(int(x5), -2, 2))
    return X5_TO_MILLE[v]


def format_mille(v):
    """官方写法：整数、正数不带 + 号。"""
    return "%d" % int(v)


def encode_y5(total_pitch_rad, dead_deg=Y5_DEAD_DEG, small_max_deg=Y5_SMALL_MAX_DEG):
    """累计 dpitch(rad) -> 5 档（下正上负，与官方 Y>0 向下完全同号）。

    实测核验（2026-12-12）：
      四元数 fy=2(yz-wx) -> pitch_deg：低头看脚 +53.9°、抬头看天花板 -71.4°。
      故 dpitch = pitch(t+0.2s) - pitch(t) > 0 为低头 -> Y > 0；< 0 为抬头 -> Y < 0。
    |deg| < 2.5 -> 0；2.5~7.5 -> ±1；>= 7.5 -> ±2。
    """
    if total_pitch_rad is None:
        return 0
    deg = float(np.degrees(float(total_pitch_rad)))
    a = abs(deg)
    if a < float(dead_deg):
        return 0
    s = 1 if deg > 0 else -1
    return s * (1 if a < float(small_max_deg) else 2)


def y5_to_mille(y5):
    v = int(np.clip(int(y5), -2, 2))
    return Y5_TO_MILLE[v]


def format_y(rad, dead_deg=Y5_DEAD_DEG):
    """俯仰变化 -> 官方 5 档整数量（{-160,-55,0,55,160}，下正上负，不带 + 号）。"""
    return y5_to_mille(encode_y5(rad, dead_deg=dead_deg))


def w_groups_from_two_steps(act_12x3, mask_12, batch="auto"):
    """只取前 2 步（0~200 ms）的 vz -> 6 组键。

    G5 修复点：绝不读 act[2:12]。
      act[0, 1]（0~100 ms）  -> g1 g2 g3
      act[1, 1]（100~200 ms）-> g4 g5 g6

    batch 有两种口径：
      * "auto"（默认，推荐）—— 整块用一个状态，6 组一致；
      * "stitch" —— 按上面的前3/后3 边界拼，块内允许换向。
    实测 VRChat 200 ms 内键位几乎不变，auto 更接近真实数据。
    """
    a = np.asarray(act_12x3, np.float64)
    m = np.asarray(mask_12, np.float64)
    v0 = float(a[0, 1]) if a.shape[0] > 0 and (m.shape[0] == 0 or m[0] > 0) else 0.0
    v1 = float(a[1, 1]) if a.shape[0] > 1 and (m.shape[0] <= 1 or m[1] > 0) else v0

    def key_of(v, thr=0.1):
        if abs(v) <= thr:
            return ""
        return "W" if v >= 0 else "S"

    if batch == "stitch":
        k0, k1 = key_of(v0), key_of(v1)
        return [k0, k0, k0, k1, k1, k1]
    return [key_of((v0 + v1) / 2.0)] * CHUNK_STEPS


def encode_action(act_12x3, mask_12, dpitch_rad=None, batch="auto"):
    """(12,3)+(12,) -> 官方原生动作串（严格 6 个分号、无尾分号）。

    格式：<|action_start|>X Y Z ; g1 ; g2 ; g3 ; g4 ; g5 ; g6<|action_end|>
    X 是屏幕千分比整数（正数不带 +），Y/Z 同理。
    """
    a = np.asarray(act_12x3, np.float64)
    m = np.asarray(mask_12, np.float64)
    om = a[:2, 2]
    valid = m[:2] > 0 if m.shape[0] >= 2 else np.ones(min(a.shape[0], 2), bool)
    total_yaw = float(np.sum(om[valid])) * 0.1 if valid.any() else 0.0   # 2 步 x 0.1 s
    x5 = encode_x5(total_yaw)
    x = format_mille(x5_to_mille(x5))
    y = format_mille(format_y(dpitch_rad))
    groups = w_groups_from_two_steps(a, m, batch=batch)
    body = "%s %s 0 ; %s" % (x, y, " ; ".join(groups))
    return ACTION_START + body + ACTION_END


# ================================================================ G5-v7 400ms 协议
# 2026-12-14：A770 实机推理 ~330ms，400ms 节拍刚好零卡顿；
# 5 帧历史按 stride=2 覆盖率 99.2%，时间记忆翻倍至 2.0s。
# ⚠️ 既有 200ms 常量（CHUNK_MS/STEP_MS/X5_TO_MILLE/Y5_TO_MILLE...）一律不动。
V7_CHUNK_MS = 400.0
V7_CHUNK_STEPS = 6
V7_STEP_MS = V7_CHUNK_MS / V7_CHUNK_STEPS      # 66.67 ms
V7_HIST_STRIDE = 2                              # 5 帧历史隔帧取，覆盖 2.0s

# 400ms 5 档 X（实测非零转角中位数 16.7°）：死区 4.0° / 大小档 16.0°
V7_X5_DEAD_DEG = 4.0
V7_X5_SMALL_MAX_DEG = 16.0
V7_X5_TO_MILLE = {-2: -265, -1: -90, 0: 0, 1: 90, 2: 265}
V7_MILLE_TO_X5 = {v: k for k, v in V7_X5_TO_MILLE.items()}

# 400ms 5 档 Y（实测非零俯仰中位数 6.4°）：死区 3.5° / 大小档 10.0°
V7_Y5_DEAD_DEG = 3.5
V7_Y5_SMALL_MAX_DEG = 10.0
V7_Y5_TO_MILLE = {-2: -165, -1: -65, 0: 0, 1: 65, 2: 165}
V7_MILLE_TO_Y5 = {v: k for k, v in V7_Y5_TO_MILLE.items()}


def encode_x5_v7(total_yaw_rad, dead_deg=V7_X5_DEAD_DEG,
                 small_max_deg=V7_X5_SMALL_MAX_DEG):
    """400ms 累计 dyaw(rad) -> 5 档（右正）。|deg|<4 -> 0；4~16 -> ±1；>=16 -> ±2。"""
    deg = float(np.degrees(float(total_yaw_rad)))
    a = abs(deg)
    if a < float(dead_deg):
        return 0
    s = 1 if deg > 0 else -1
    return s * (1 if a < float(small_max_deg) else 2)


def encode_y5_v7(total_pitch_rad, dead_deg=V7_Y5_DEAD_DEG,
                 small_max_deg=V7_Y5_SMALL_MAX_DEG):
    """400ms 累计 dpitch(rad) -> 5 档（下正上负）。|deg|<3.5 -> 0；3.5~10 -> ±1；>=10 -> ±2。"""
    if total_pitch_rad is None:
        return 0
    deg = float(np.degrees(float(total_pitch_rad)))
    a = abs(deg)
    if a < float(dead_deg):
        return 0
    s = 1 if deg > 0 else -1
    return s * (1 if a < float(small_max_deg) else 2)


def x5_to_mille_v7(x5):
    return V7_X5_TO_MILLE[int(np.clip(int(x5), -2, 2))]


def y5_to_mille_v7(y5):
    return V7_Y5_TO_MILLE[int(np.clip(int(y5), -2, 2))]


def w_steps_from_act400(act_12x3, mask_12, chunk_steps=V7_CHUNK_STEPS):
    """从 act[:4]（4x100ms=400ms）按 6 个步长中心采样真实 W 步数 0..6。

    ⚠️ v6 的 200ms 口径把速度二值化成"非 0 即 6"；这里按步长中心
    （0.5/6, 1.5/6, ... 5.5/6 的 400ms 位置 = act 的 0.033/0.100/... 秒）
    取真实 vz>0 的步数，得到 0..6 的真实占空比。
    """
    a = np.asarray(act_12x3, np.float64)
    m = np.asarray(mask_12, np.float64)
    n = int(a.shape[0])
    if n == 0:
        return 0
    cnt = 0
    for k in range(int(chunk_steps)):
        # 第 k 个步长中心：400ms * (k+0.5)/6 -> 以 100ms 为单位的索引
        t_ms = V7_CHUNK_MS * (k + 0.5) / float(chunk_steps)
        idx = int(t_ms // 100.0)
        idx = max(0, min(idx, n - 1))
        if m.shape[0] > idx and m[idx] <= 0:
            continue
        if float(a[idx, 1]) > 0.1:      # vz > 0 -> 该步按 W
            cnt += 1
    return cnt


def encode_action_v7(act_12x3=None, mask_12=None, dyaw_rad=None, dpitch_rad=None,
                     w_steps=None, chunk_steps=V7_CHUNK_STEPS):
    """400ms 官方动作串：<|action_start|>X Y 0 ; g1..g6<|action_end|>

    - X 来自 dyaw_rad（显式传入优先；否则从 act[:4] 积分）
    - Y 来自 dpitch_rad
    - W 步数：显式 w_steps 优先；否则 w_steps_from_act400 采样真实 0..6
      前 w_steps 组填 W，其余留空 —— 实现 7 档柔和调速。
    """
    if dyaw_rad is None:
        a = np.asarray(act_12x3 if act_12x3 is not None else np.zeros((12, 3)), np.float64)
        m = np.asarray(mask_12 if mask_12 is not None else np.ones(12), np.float64)
        om = a[:4, 2]
        valid = m[:4] > 0 if m.shape[0] >= 4 else np.ones(min(a.shape[0], 4), bool)
        dyaw_rad = float(np.sum(om[valid])) * 0.1 if valid.any() else 0.0
    x5 = encode_x5_v7(dyaw_rad)
    x = format_mille(x5_to_mille_v7(x5))
    y5 = encode_y5_v7(dpitch_rad)
    y = format_mille(y5_to_mille_v7(y5))

    if w_steps is None:
        if act_12x3 is not None:
            w_steps = w_steps_from_act400(act_12x3, mask_12 if mask_12 is not None
                                          else np.ones(12), chunk_steps)
        else:
            w_steps = 0
    w_steps = int(np.clip(int(w_steps), 0, int(chunk_steps)))
    groups = (["W"] * w_steps) + ([""] * (int(chunk_steps) - w_steps))
    body = "%s %s 0 ; %s" % (x, y, " ; ".join(groups))
    return ACTION_START + body + ACTION_END


def w_steps_of_action(action, chunk_steps=V7_CHUNK_STEPS):
    """从动作串数出按了 W 的组数（0..6）。"""
    m = re.match(re.escape(ACTION_START) + r"(.*?)" + re.escape(ACTION_END),
                 action or "", re.S)
    if not m:
        return 0
    parts = m.group(1).split(";")
    if len(parts) < 2:
        return 0
    groups = parts[1:]
    return int(sum(1 for g in groups[:chunk_steps] if "W" in g))


def parse_action_strict(text):
    """官方严格解析（lenient=False）。返回 Action 对象。"""
    action, _ = load_official()
    return action.parse_action(text, lenient=False)


def action_is_valid(text):
    return bool(parse_action_strict(text).parsed)


# ---------------------------------------------------------------- 历史 dropout
def _hash_u(key, mod=10000):
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)
    return (h % mod) / float(mod)


def hist_dropout_flags(n_hist, sid, t, epoch, whole_prob=0.0, turn_prob=0.0):
    """-> (整段是否丢, 每轮是否丢)。哈希必须含 epoch（G4 的 bug 就是漏了它）。"""
    if n_hist <= 0:
        return False, []
    base = "%s|%.3f|e%d" % (sid, float(t), int(epoch))
    whole = _hash_u(base + "|whole") < float(whole_prob)
    flags = [_hash_u("%s|turn|%d" % (base, k)) < float(turn_prob) for k in range(n_hist)]
    return whole, flags


def apply_hist_dropout(hist_acts, sid, t, epoch, whole_prob=0.0, turn_prob=0.0):
    """把要丢的历史轮动作换成官方原生空动作（不塞英文占位符）。"""
    whole, flags = hist_dropout_flags(len(hist_acts), sid=sid, t=t, epoch=epoch,
                                      whole_prob=whole_prob, turn_prob=turn_prob)
    if whole:
        return [NATIVE_NOOP] * len(hist_acts)
    return [NATIVE_NOOP if flags[k] else h for k, h in enumerate(hist_acts)]


# ---------------------------------------------------------------- 镜像
# 词边界：不能把 straight -> sleft、bright -> bleft
_LR_PATTERNS = [
    (re.compile(r"\bleft\b", re.I), "right"),
    (re.compile(r"\bright\b", re.I), "left"),
    (re.compile(r"\bleftward\b", re.I), "rightward"),
    (re.compile(r"\brightward\b", re.I), "leftward"),
]


def _match_case(src, rep):
    if src.isupper():
        return rep.upper()
    if src[:1].isupper():
        return rep[:1].upper() + rep[1:]
    return rep


# 英文习语里的 "right" 不是方位词，镜像时绝不能翻成 left。
# 例："right in front of me" -> 翻成 "left in front of me" 是错的。
# 按最长优先匹配，避免 "right in front" 被更短的习语先吃掉。
_LR_IDIOMS = (
    # left 形态也要保护：否则第一次 swap 把 "left in front" 变成
    # "right in front"，第二次就被当习语不再换回，往返恒等被破坏。
    "left in front",
    "left ahead",
    "left here",
    "left now",
    "left there",
    "left next",
    "left away",
    "left in the middle",
    "left behind",
    "left above",
    "left below",
    "right in front",
    "right ahead",
    "right here",
    "right now",
    "right there",
    "right next",
    "right away",
    "right in the middle",
    "right behind",
    "right above",
    "right below",
)
_IDIOM_PAT = re.compile(
    r"\b(?:" + "|".join(re.escape(x) for x in sorted(_LR_IDIOMS, key=len, reverse=True))
                      + r")\b",
    re.I)


def swap_left_right(text):
    """安全互换 left/right（单遍替换，保留原词首字母/全大写格式）。

    ⚠️ 英文习语里的 right（right in front / right here / right now ...）不是方位词，
    先整体挖掉做占位，替换完再放回，保证 swap(swap(s)) == s 仍然成立。
    """
    if not text:
        return text
    # 1) 把习语换成不会与 left/right 冲突的占位符
    holes = []

    def _stash(m):
        holes.append(m.group(0))
        return "\x00IDIOM%d\x00" % (len(holes) - 1)

    masked = _IDIOM_PAT.sub(_stash, text)

    # 2) 正常做单遍替换
    spans = []
    for pat, rep in _LR_PATTERNS:
        for m in pat.finditer(masked):
            spans.append((m.start(), m.end(),
                          _match_case(masked[m.start():m.end()], rep)))
    if not spans:
        out = masked
    else:
        spans.sort()
        pieces, last = [], 0
        for s, e, rep in spans:
            if s < last:
                continue
            pieces.append(masked[last:s])
            pieces.append(rep)
            last = e
        pieces.append(masked[last:])
        out = "".join(pieces)

    # 3) 放回习语原文
    if holes:
        out = re.sub(r"\x00IDIOM(\d+)\x00",
                     lambda m: holes[int(m.group(1))], out)
    return out


# ---------------------------------------------------------------- G6 自然语言目标
def normalize_g6_objective(text):
    """G6 自然语言目标的规范化：清空白、首字母大写、句末标点。

    供 build_g6_dataset 的 objective_text 与 build_system_prompt(objective_override=) 复用。
    - 去掉首尾空白/换行、把内部连续空白压成单空格
    - 首字母大写（已是大写则保持）
    - 句末没有 . ! ? 时补一个句号
    - 空输入返回 ""（调用方据此判定"无目标"）
    """
    if text is None:
        return ""
    s = " ".join(str(text).split())
    if not s:
        return ""
    s = s[0].upper() + s[1:]
    if s[-1] not in ".!?":
        s = s + "."
    return s


def mirror_action_text(text):
    """把官方动作串首段的屏幕千分比取反（其余 Y/Z/键位不变）。

    JSONL 数据集里只存了动作串（没有 act/mask），镜像时必须走这条路。
    """
    m = re.match(re.escape(ACTION_START) + r"(\s*-?\d+)(.*?)"
                 + re.escape(ACTION_END), text or "", re.S)
    if not m:
        return text
    return ACTION_START + "%d%s" % (-int(m.group(1)), m.group(2)) + ACTION_END


def mirror_task(task):
    """任务板镜像：地标方位词互换 + PASS_BY 侧别互换。"""
    side = {"left": "right", "right": "left"}.get(task.side, task.side)
    return replace(task, landmark=swap_left_right(task.landmark), side=side)


def mirror_x(x5):
    return -int(x5)


@dataclass
class Sample:
    """一条训练样本。图像用 ndarray（H,W,3 uint8）或 PIL Image。"""

    sid: str
    t: float
    img: object
    act: np.ndarray
    mask: np.ndarray
    task: Task = field(default_factory=Task)
    think: str = ""
    hist_imgs: list = field(default_factory=list)
    hist_acts: list = field(default_factory=list)
    dpitch: float | None = None
    hist_x5: list = field(default_factory=list)   # 镜像时要一起取反


def replace_img(s, img):
    """返回把 s.img 换成 img 的副本（训练侧加载 PIL 用）。"""
    return replace(s, img=img)


def _flip_img(img, where=""):
    """图像左右翻转。**路径一律报错** —— 静默跳过翻转会产生反向毒标签。

    G5 训练器的真实坑（2026-12-10 修）：若 s.img 还是 str 路径，
    mirror_sample 的旧实现走 else 分支原样返回，随后训练器才 Image.open，
    结果「X 与文字已取反、画面没翻转」，50% 镜像样本变成反向标签。
    现在从源头抛 TypeError，强制调用方先打开图像。
    """
    from PIL import Image as _Image

    if isinstance(img, str) or isinstance(img, Path):
        raise TypeError(
            "mirror_sample 需要已打开的图像（PIL.Image / ndarray），收到路径 %r%s。"
            "请先 Image.open(...).convert(\"RGB\") 再镜像。" % (img, where))
    if isinstance(img, np.ndarray):
        if img.ndim != 3:
            raise TypeError("ndarray 图像必须是 (H,W,C)，收到 shape=%s" % (img.shape,))
        return np.ascontiguousarray(img[:, ::-1, :])
    if isinstance(img, _Image.Image):
        return img.transpose(_Image.FLIP_LEFT_RIGHT)
    raise TypeError("不支持的图像类型: %s" % type(img).__name__)


def mirror_sample(s):
    """水平镜像增强：图像翻转、X 取反、方位词互换。mirror(mirror(s)) == s。

    ⚠️ 只反**偏航**（act[:,2] 与历史 X）。俯仰 dpitch 是上下方向，
    左右镜像**绝不能**动它 —— 旧实现把 dpitch 取反是物理错误。
    """
    mimg = _flip_img(s.img, "（当前帧）")

    mhist_imgs = [_flip_img(h, "（历史帧）") for h in s.hist_imgs]

    mhist_acts = []
    for ha in s.hist_acts:
        m = re.match(re.escape(ACTION_START) + r"\s*(-?\d+)(.*?)" + re.escape(ACTION_END),
                     ha or "", re.S)
        if m:
            mhist_acts.append(ACTION_START + "%d%s" % (-int(m.group(1)), m.group(2)) + ACTION_END)
        else:
            mhist_acts.append(ha)

    mact = np.array(s.act, np.float64, copy=True)
    if mact.ndim == 2 and mact.shape[1] >= 3:
        mact[:, 2] = -mact[:, 2]
    _side = {"left": "right", "right": "left"}.get(s.task.side, s.task.side)
    mtask = replace(s.task, landmark=swap_left_right(s.task.landmark), side=_side)
    return Sample(
        sid=s.sid, t=s.t, img=mimg, act=mact,
        mask=np.array(s.mask, np.float64, copy=True),
        task=mtask, think=swap_left_right(s.think),
        hist_imgs=mhist_imgs, hist_acts=mhist_acts,
        # dpitch 保持不变：左右镜像不改变上下俯仰
        dpitch=s.dpitch,
        hist_x5=[-int(v) for v in s.hist_x5],
    )


# ---------------------------------------------------------------- 组 prompt
def build_messages(s, n_history=5, epoch=0, whole_dropout=0.0, turn_dropout=0.0,
                   prompt_mod=None, cadence_ms=200, objective_override=None):
    """-> (messages, target_text)。user 轮绝不含 [self] 遥测。

    cadence_ms=400 / objective_override：v7 400ms 节拍下切 v7 目标改写与 400ms prompt。
    """
    if prompt_mod is None:
        _, prompt_mod = load_official()
    sys_txt = build_system_prompt(s.task, prompt_mod=prompt_mod,
                                  cadence_ms=int(cadence_ms),
                                  objective_override=objective_override)

    hist_imgs = list(s.hist_imgs)[-n_history:] if n_history > 0 else []
    hist_acts = list(s.hist_acts)[-n_history:] if n_history > 0 else []
    if len(hist_acts) < len(hist_imgs):
        hist_acts = [NATIVE_NOOP] * (len(hist_imgs) - len(hist_acts)) + hist_acts
    hist_acts = apply_hist_dropout(hist_acts, sid=s.sid, t=s.t, epoch=epoch,
                                   whole_prob=whole_dropout, turn_prob=turn_dropout)

    msgs = [{"role": "system", "content": sys_txt}]
    for img, ha in zip(hist_imgs, hist_acts):
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": USER_TURN_TEXT},
            {"type": "image", "image": img},
        ]})
        msgs.append({"role": "assistant",
                     "content": THINK_OPEN + "\n\n" + THINK_CLOSE + "\n\n" + ha})
    msgs.append({"role": "user", "content": [
        {"type": "text", "text": user_text_for(s.task)},
        {"type": "image", "image": s.img},
    ]})
    target = encode_action(s.act, s.mask, dpitch_rad=s.dpitch)
    return msgs, target


def build_assistant_target(s, target):
    """训练标签：稀疏自然 think（可空）+ 动作串。硬断言 think 内无动作标签。"""
    think = (s.think or "").strip()
    if think:
        for bad in (ACTION_START, ACTION_END):
            if bad in think:
                raise AssertionError("think 里不能出现 %s: %r" % (bad, think[:120]))
        return THINK_OPEN + "\n" + think + "\n" + THINK_CLOSE + "\n\n" + target
    return THINK_OPEN + "\n\n" + THINK_CLOSE + "\n\n" + target


ALL_SKILLS = SKILLS
