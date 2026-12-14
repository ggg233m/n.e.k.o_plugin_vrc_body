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


def build_system_prompt(task, prompt_mod=None):
    """官方 6 段骨架 + 任务板目标（只写进 Game Rules 的 ## Current Objective）。"""
    if prompt_mod is None:
        _, prompt_mod = load_official()
    rules = VRC_RULES_HEAD + "\n## Current Objective\n" + objective_text(task) + "\n"
    return prompt_mod.build_system_prompt(
        "VRChat", rules=rules, key_bindings=VRC_KEY_BINDINGS, mouse_aim=True)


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


def swap_left_right(text):
    """安全互换 left/right（单遍替换，不来回改，保留原词首字母/全大写格式）。"""
    if not text:
        return text
    spans = []
    for pat, rep in _LR_PATTERNS:
        for m in pat.finditer(text):
            spans.append((m.start(), m.end(), _match_case(text[m.start():m.end()], rep)))
    if not spans:
        return text
    spans.sort()
    out, last = [], 0
    for s, e, rep in spans:
        if s < last:
            continue
        out.append(text[last:s])
        out.append(rep)
        last = e
    out.append(text[last:])
    return "".join(out)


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
                   prompt_mod=None):
    """-> (messages, target_text)。user 轮绝不含 [self] 遥测。"""
    if prompt_mod is None:
        _, prompt_mod = load_official()
    sys_txt = build_system_prompt(s.task, prompt_mod=prompt_mod)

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
