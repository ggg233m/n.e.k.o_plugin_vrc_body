# -*- coding: utf-8 -*-
r"""G5-v5 实时推理运行时（2026-12-14）。

把 G5-v5 GGUF（inferzero / Level Zero `serverz.exe`）包成一条「2 Hz 级、200 ms 一块」的
策略运行时，供独立测试 UI 与后续高层接入共用。

设计边界（与 `policy_goto_runtime.py` 的关系）
-------------------------------------------
`policy_goto_runtime.py` 是 **G4 时代的 legacy 文件，只读参考、禁止修改**。本模块不 import 它，
而是把其中仍然成立的口径（`__raw_prompt` 逐字节对齐、`max_tokens`/`presence_penalty=0.0`、
batch_evict 分块淘汰）重新实现一遍，理由有两条：

1. 那个文件依赖 `action_text` / `sft_corpus` / `build_policy_dataset`（后者 import cv2），
   而本模块按硬约束**只依赖 标准库 + numpy + Pillow + 仓库既有纯 Python 模块**，
   要能在主 `.venv`(Py3.12) 与 `.venv_xpu`(Py3.14) 里都直接跑；
2. G5 的 user 轮**没有** `[self]` 遥测卡片（G4 有），两者 prompt 结构不同，硬套会静默漂移。

⚠️ `render_raw_qwen_prompt()` 必须与 legacy 实现**逐字节一致** —— 这一点由
`tests/test_g5_runtime.py::test_raw_prompt_matches_legacy` 直接对拍锁死，不是靠注释承诺。

serverz.exe 六条硬约定（任何一条破了都会静默降质，不是报错）
----------------------------------------------------------
1. 启动环境变量 `ARC_140T=0`（A770 走 DP4a 快速路径）—— 由 `server_command()/server_env()` 提供；
2. 启动参数 `--image-min-tokens 112 --image-max-tokens 112`（与 448x256 训练分辨率一致）；
3. 请求长度上限**只传 `max_tokens`**，绝不传 `n_predict`（inferzero 忽略后者，会静默截断/不截断）；
4. 显式传 `presence_penalty=0.0`（serverz 默认给 `<think>` 段注入 1.5 惩罚，会把贪心口径改掉），
   同时 `frequency_penalty=0.0` / `repeat_penalty=1.0`；`temperature>0` 时默认配 `top_k=40`
   （248K 词表在 CPU 上全量排序会肉眼可见地拖慢）；
5. 必须传 `__raw_prompt = render_raw_qwen_prompt(messages, prefill=...)`，`messages` 保留
   `image_url` 列表供服务端抽图，且 **`messages` 末尾绝不附加 assistant 预填轮**
   （动作模式 `prefill=THINK_OPEN`，VQA 模式 `prefill=""`）；
6. 动作模式 `stop` **只传 `[ACTION_END]`**（绝不传 `EARLY_STOP_WORDS`）；VQA 模式不传 `stop`。

历史策略：`batch_evict [n_history, max_turns]`
-------------------------------------------
前缀缓存（prompt cache / img_cache_）只在「上一步的整段 prompt 是本步的逐字节前缀」时才命中。
于是：

* 平时严格**只追加**：已写入轮次的消息结构与 base64 图**一字不改**（追加时带不带图由
  `append_hist_img` 决定，决定之后直到淘汰前不再变）；
* 历史 assistant 轮只存**纯正规化动作串**，`render_raw_qwen_prompt` 会自动补空思考块
  `<think>\n\n</think>\n\n` —— 这样历史 think 既不会污染后续推理，也不会撑爆上下文；
* 达到 `max_turns` 时**一次性**淘汰最老的若干轮、保留最近 `n_history` 轮（不归零、不丢运动惯性），
  并在这一刻按 `hist_img` 裁掉较老保留轮的图片；之后再回到逐字节稳定。

`history_mode="append_only"` 到顶时整段清空（锯齿重置 / SASH），`"sliding"` 保留旧的左填充窗口
行为，两者都只为对照实验保留。
"""
from __future__ import annotations

import base64
import http.client
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

# ---------------------------------------------------------------- 路径与常量
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import g5_protocol as G5  # noqa: E402  （纯 numpy + 标准库，无 torch）

POLICY_SIZE = (448, 256)          # (W, H)：内容 448x252（16:9）+ 上下各 2 行黑边
ACTION_START = G5.ACTION_START
ACTION_END = G5.ACTION_END
THINK_OPEN = G5.THINK_OPEN
THINK_CLOSE = G5.THINK_CLOSE

HISTORY_MODES = ("append_only", "batch_evict", "sliding", "stateless")

# 「历史动作怎么填」的三档（2026-12-14 实机加的，解决自回归动作抄袭锁死）：
#
# 真实原因（留出世界 20261031_034606 连续 30 帧回放实测）：
#   带真实历史动作 + batch_evict[5,16] -> 右转彻底锁死（L=0, R=30）；
#   同一批帧把历史动作换成 G5.NATIVE_NOOP -> 立刻解锁（L=18, R=12），稳态 211 ms。
#
# 为什么会锁死：模型在训练时见过「历史动作 = 全零 NOOP」这种分布（--hist-whole-dropout），
# 但只在**普通技能**上见过；它会把上一拍的真实动作当成「我打算继续这么做」的强先验，
# 而 5 档 X 是**累计**偏航，连续同号会一路累加，于是「上一拍右转」被抄成「一直右转」。
# 2026-12-15（G6）：连 LOOK_AT 也取消例外 —— 原地扫视同样会开环抄历史死转，
# auto 档下**所有技能**统一写 NATIVE_NOOP。需要真实历史做对照实验时显式传
# hist_action_mode="real"。
HIST_ACTION_MODES = ("auto", "noop", "real")
# auto 档下保留真实历史动作的技能（已清空：auto == 全 NOOP）。
HIST_ACTION_REAL_SKILLS = ()

# X 转向解码模式（2026-12-16 实测 5-Bin 诊断新增）：
#   * greedy —— 原版单次贪心（类默认，保持既有契约/单测逐位不变）；
#   * map5   —— 条件触发式精确 5-bin 联合概率 MAP 解码（面向 G6 等空 <think> 模型）。
#               修复 Qwen3.5 BPE 把 '>' (0/+90/+265 = 72.2%) 与 '>-' (-90/-265 = 27.8%)
#               合并造成的贪心池化右偏，并支持用 neg_x_bias 补偿镜像残余偏置（实测中位 +0.23 nats）。
X_DECODE_MODES = ("greedy", "map5")
DEFAULT_NEG_X_BIAS = 0.23
EMPTY_ACTION_PREFILL = THINK_OPEN + "\n\n" + THINK_CLOSE + "\n\n" + ACTION_START[:-1]

# 5 档 X（屏幕千分比）-> 累计偏航角。**右正**（X>0 = 右转）。
# 200ms 口径（v5/v6 默认）：边界 ±2.5 / ±7.5 度，代表值 ±5 / ±12 度。
DEFAULT_YAW_TABLE = {-2: -12.0, -1: -5.0, 0: 0.0, 1: 5.0, 2: 12.0}
DEFAULT_PITCH_TABLE = {-2: -10.0, -1: -4.0, 0: 0.0, 1: 4.0, 2: 10.0}
# 400ms 口径（v7）：边界 ±4 / ±16 度（X）与 ±3.5 / ±10 度（Y），代表值 ±8 / ±24 与 ±6 / ±15 度。
V7_YAW_TABLE = {-2: -24.0, -1: -8.0, 0: 0.0, 1: 8.0, 2: 24.0}
V7_PITCH_TABLE = {-2: -15.0, -1: -6.0, 0: 0.0, 1: 6.0, 2: 15.0}

# 平视防抖：|pitch_deg| 小于它直接归零，避免模型在 0 附近来回抖出一串 ±1 档。
DEFAULT_PITCH_DEADBAND_DEG = 0.6
# 运行时软限幅（桥接层还有一层硬限幅 [-45, +45]，这里是「策略自己别过冲」）。
DEFAULT_PITCH_SOFT_LIMIT_DEG = 30.0

INFERZERO_EXE = _REPO / "tools" / "inferzero" / "2026.12.13.02-win64" / "bin" / "serverz.exe"
DEFAULT_GGUF_DIR = _REPO / "tools" / "llama.cpp" / "gguf"
DEFAULT_MODEL_GGUF = DEFAULT_GGUF_DIR / "g5v5-q8_0.gguf"
DEFAULT_MMPROJ_GGUF = DEFAULT_GGUF_DIR / "g5v5-mmproj-q8.gguf"


# ---------------------------------------------------------------- 图像口径
def _to_policy_rgb(rgb, size=POLICY_SIZE):
    """全分辨率 RGB -> policy 图（448x256）。

    **不与训练侧各写一套**：优先用 `policy_resize.to_policy_rgb`（numpy+PIL，torch-free，
    与 `policy_runtime` 同一份实现）；那个模块缺失时才用本地等价实现。
    几何是「中心裁 16:9 -> 缩到 Wx内容高 -> 对称补黑边」，两边逐像素同几何。
    """
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("image must be (H, W, 3), got %r" % (arr.shape,))
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    try:
        from policy_resize import to_policy_rgb as _impl
    except Exception:  # noqa: BLE001 - 模块缺失时退回等价实现
        _impl = None
    if _impl is not None:
        return _impl(arr, size)
    w, h = int(size[0]), int(size[1])
    content_h = min(h, int(round(w * 9 / 16)))
    content_h -= content_h % 2
    top = (h - content_h) // 2
    src_h, src_w = arr.shape[:2]
    crop_w = min(int(round(src_h * 16 / 9)), src_w)
    left = (src_w - crop_w) // 2
    crop = arr[:, left:left + crop_w]
    im = Image.fromarray(crop).resize((w, content_h), Image.BILINEAR)
    out = np.zeros((h, w, 3), np.uint8)
    out[top:top + content_h] = np.asarray(im)
    return out


def encode_image_data_url(rgb, *, image_format="jpeg", jpeg_quality=92) -> str:
    """policy 图（或任意 RGB）-> data URL。服务端靠 `image_url` 抽图。"""
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    fmt = str(image_format or "jpeg").strip().lower()
    if fmt == "png":
        Image.fromarray(arr).save(buf, format="PNG")
        mime = "image/png"
    else:
        Image.fromarray(arr).save(buf, format="JPEG", quality=int(jpeg_quality))
        mime = "image/jpeg"
    return "data:%s;base64," % mime + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------- raw prompt
def render_raw_qwen_prompt(messages, *, prefill=THINK_OPEN) -> str:
    r"""逐字节还原 GGUF 内嵌 `tokenizer.chat_template`，供 `__raw_prompt` 使用。

    与 `policy_goto_runtime.render_raw_qwen_prompt` **逐字节一致**（由单测对拍锁死）。
    三条口径：

      * `image_url` / `image` 渲染为 `<|vision_start|><|image_pad|><|vision_end|>`；
      * 不含 `<think>` 的历史 assistant 轮补空思考块 `<think>\n\n</think>\n\n`；
      * 末尾按 `prefill` 续写（动作模式 `"<think>"`；VQA 模式 `""`）。

    ⚠️ 调用方**不得**把 assistant 预填轮塞进 `messages` —— 预填只走这里的 prefill。
    """
    out: list[str] = []
    for m in messages:
        role = m["role"]
        c = m["content"]
        if isinstance(c, str):
            text = c.strip()
        else:
            segs: list[str] = []
            for p in c:
                if p.get("type") == "text":
                    segs.append(p["text"])
                elif p.get("type") in ("image_url", "image"):
                    segs.append("<|vision_start|><|image_pad|><|vision_end|>")
            text = "".join(segs).strip()
        if role == "system":
            out.append("<|im_start|>system\n%s<|im_end|>\n" % text)
        elif role == "user":
            out.append("<|im_start|>user\n%s<|im_end|>\n" % text)
        elif role == "assistant":
            if "<think>" in text or "</think>" in text:
                out.append("<|im_start|>assistant\n%s<|im_end|>\n" % text)
            else:
                out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n%s<|im_end|>\n" % text)
    out.append("<|im_start|>assistant\n%s" % (prefill or ""))
    return "".join(out)


# ---------------------------------------------------------------- serverz 启动
def server_command(*, model=DEFAULT_MODEL_GGUF, mmproj=DEFAULT_MMPROJ_GGUF,
                   port=18100, ctx=8192, image_tokens=112, exe=INFERZERO_EXE) -> list[str]:
    """构造经 A770 实测验证的 `serverz.exe` 启动命令（硬约定 2）。"""
    return [
        str(exe),
        "-m", str(model),
        "--mmproj", str(mmproj),
        "--port", str(int(port)),
        "--ctx", str(int(ctx)),
        "--image-min-tokens", str(int(image_tokens)),
        "--image-max-tokens", str(int(image_tokens)),
    ]


def server_env(base_env=None, *, arc_140t="0") -> dict:
    """构造 inferzero 运行环境（硬约定 1：`ARC_140T=0`）。"""
    env = dict(os.environ if base_env is None else base_env)
    env["ARC_140T"] = str(arc_140t)
    return env


# ---------------------------------------------------------------- 解析工具
def split_reasoning(text: str):
    r"""`text` -> (reasoning, tail, closed)。与官方 `gamescaling_action.split_reasoning` 同义。

    未闭合的 `<think>` 表示「思考还没结束就没 token 了」，此时 tail 为空。
    """
    text = text or ""
    if THINK_CLOSE in text:
        head, _, tail = text.rpartition(THINK_CLOSE)
        return head.split(THINK_OPEN)[-1].strip(), tail, True
    if THINK_OPEN in text:
        return text.split(THINK_OPEN)[-1].strip(), "", False
    return "", text, True


_BARE_ACTION_RE = re.compile(r"^-?\d")


def finalize(text: str, finish_reason=None, prefill: str = THINK_OPEN) -> str:
    """把「服务端对回复做过的两件事」还原回去（与官方 `gamescaling_policy.finalize` 同义）。

    1. 预填内容不在返回文本里 -> 补回 `prefill`；
    2. stop 词 `<|action_end|>` 被服务端剥掉 -> 补回。

    额外宽松一条（2026-12-14）：只要出现了 `ACTION_START` 但没 `ACTION_END`，就补 `ACTION_END`，
    不看 `finish_reason` —— inferzero 在 `max_tokens` 用尽时报 `length`，但那时更可能
    已经写完了动作串、只是 stop 词被吃掉，不补会让整块解析失败退化成空动作。
    """
    text = text or ""
    if prefill and not text.lstrip().startswith(prefill):
        text = prefill + text
    _, tail, closed = split_reasoning(text)
    if closed and ACTION_START not in tail:
        bare = tail.strip()
        if bare and _BARE_ACTION_RE.match(bare) and ";" in bare:
            text = text[: len(text) - len(tail)] + ACTION_START + bare
    if ACTION_START in text and ACTION_END not in text[text.rfind(ACTION_START):]:
        text += ACTION_END
    return text


def normalize_action_text(raw: str) -> str:
    """模型输出 -> **纯正规化动作串**（不含 think，保证历史轮前缀干净）。

    解析不出来时回退官方 `NATIVE_NOOP`：把模型自己的失败写回上下文会教它继续失败。
    """
    m = re.search(re.escape(ACTION_START) + r"(.*?)" + re.escape(ACTION_END),
                  raw or "", re.S)
    if m:
        body = m.group(1).strip()
        if body.split(";")[0].strip():
            return ACTION_START + body + ACTION_END
    return G5.NATIVE_NOOP


def _nearest_step(mille: float, *, table=None) -> int:
    """屏幕千分比 -> 5 档整数（{-2,-1,0,1,2}）。按最近代表值取，超出量程自然落到 ±2。"""
    try:
        v = float(mille)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(v):
        return 0
    tab = G5.X5_TO_MILLE if table is None else table
    best, best_d = 0, abs(v)
    for k, rep in tab.items():
        d = abs(v - float(rep))
        if d < best_d:
            best, best_d = int(k), d
    return best


def _lookup(table, step: int, default: float = 0.0) -> float:
    try:
        return float(table[int(step)])
    except (KeyError, TypeError, ValueError):
        return float(default)


def _apply_deadband(value: float, deadband: float) -> float:
    """平视防抖：|value| < deadband 直接归零（避免在 0 附近来回抖出一串 ±1 档）。"""
    if deadband and abs(float(value)) < float(deadband):
        return 0.0
    return float(value)


def _clamp(value: float, limit: float) -> float:
    if limit and limit > 0.0:
        return float(max(-limit, min(limit, value)))
    return float(value)


_REC_PAT = re.compile(
    r"\b(?:take|go|stay|keep|follow|move|walk|steer|head|choose|pick|use|hold|hug|"
    r"commit\s+to|stick\s+to)\b[^.;!?]{0,30}?\b(left|right|center|middle|"
    r"straight(?:\s+ahead)?|central)\b",
    re.I,
)
_NEG_CTX_PAT = re.compile(
    r"\b(?:blocked|walled|wall|walls|blockage|zero|nothing|no\s+walkable|0%|"
    r"fully\s+blocked|obstructed|obstacle|closed|cut\s+off|press(?:es|ing)?\s+in)\b",
    re.I,
)
_VQA_SIDE_PATS = (
    (re.compile(r"\b(?:center|middle|straight\s+ahead|straight|central|midline)\b", re.I), "center"),
    (re.compile(r"\b(?:left|leftward|left-hand)\b", re.I), "left"),
    (re.compile(r"\b(?:right|rightward|right-hand)\b", re.I), "right"),
)


def extract_vqa_side(text: str) -> str:
    """从自然语言回答里抽「推荐/开阔」方向：left | center | right | unknown。

    与 `eval_g5_gates.extract_vqa_side` 同口径（同一套正则与否定上下文判据），
    在这里独立实现是为了让运行时不必 import 那个评测脚本（它只服务离线评测）。
    两者一致性由 `tests/test_g5_runtime.py::test_vqa_side_matches_eval_script` 对拍。
    """
    t = (text or "").strip().lower()
    if not t:
        return "unknown"
    t = re.sub(r"\bright\s+(now|in front|ahead|there|here|away|next)\b", " ", t)
    m = _REC_PAT.search(t)
    if m:
        w = m.group(1)
        if w.startswith("left"):
            return "left"
        if w.startswith("right"):
            return "right"
        return "center"
    s1 = re.split(r"[.!?]", t)[0]
    head = re.split(r"\b(?:while|whereas|but|however|against|since)\b", s1)[0]
    for zone in (head, s1, t):
        hits = []
        for pat, lab in _VQA_SIDE_PATS:
            for mm in pat.finditer(zone):
                ctx = zone[max(0, mm.start() - 24):min(len(zone), mm.end() + 28)]
                if _NEG_CTX_PAT.search(ctx):
                    continue
                hits.append((mm.start(), lab))
        if hits:
            hits.sort()
            return hits[0][1]
    return "unknown"


_PROMPT_MOD_CACHE = []


def _prompt_module():
    """缓存官方 `gamescaling_prompt`（`G5.load_official()` 走 sys.modules，幂等但别每拍调）。"""
    if not _PROMPT_MOD_CACHE:
        _, prompt_mod = G5.load_official()
        _PROMPT_MOD_CACHE.append(prompt_mod)
    return _PROMPT_MOD_CACHE[0]


def build_system_prompt(task, *, custom_objective=None, custom_system_prompt=None,
                        cadence_ms=200) -> str:
    """三层提示词：完全自定义 > 官方骨架 + 自定义 Objective > 官方骨架 + 标准 Objective。

    `custom_objective` **只替换** `## Current Objective` 那一行，其余 6 段骨架逐字保留 ——
    官方 checkpoint 只在它自己的 `**...**` 段标题下行为正常，改标题会掉格式。
    """
    if custom_system_prompt:
        return str(custom_system_prompt)
    prompt_mod = _prompt_module()
    cad = int(cadence_ms or 200)
    if custom_objective:
        objective = str(custom_objective).strip()
    elif cad == 400:
        objective = G5.objective_text_v7(task, 0)
    else:
        objective = G5.objective_text(task)
    return G5.build_system_prompt(task, prompt_mod=prompt_mod,
                                  cadence_ms=cad, objective_override=objective)


# ---------------------------------------------------------------- 运行时
class G5Runtime:
    """G5-v5 的 200 ms 决策环。一次 `act()` = 一次推理 = 一块动作。

    参数：
      server_url        `serverz.exe` 的 base url（默认 `http://127.0.0.1:18100`）
      history_mode      `batch_evict`（默认，推荐）/ `append_only` / `sliding`
      n_history         batch_evict 淘汰后保留的轮数（也是 sliding 的窗口大小）
      max_turns         batch_evict 触发批量淘汰的轮数上限（append_only 的锯齿重置上限）
      hist_img          淘汰/滑窗时「最后 K 轮保留图片」（-1 = 全留）
      append_hist_img   追加历史轮时是否带图（写入后到淘汰前不再改，前缀稳定的前提）
      temperature       0.0 = 纯贪心（与训练/评测同口径）
      max_tokens        单次生成长度上限（硬约定 3：只传它，不传 n_predict）
      image_format/jpeg_quality  送服务端的图像编码（jpeg/92 与 eval_g5_gates 一致）
      timeout           HTTP 超时（秒）
      yaw_table/pitch_table  5 档标定表（度）；x/y 千分比 -> 物理角度的唯一映射
    """

    def __init__(self, *, server_url="http://127.0.0.1:18100",
                 history_mode="batch_evict", n_history=3, max_turns=6, hist_img=3,
                 hist_action_mode="auto",
                 append_hist_img=True, temperature=0.0, max_tokens=160,
                 image_format="jpeg", jpeg_quality=92, timeout=15.0,
                 cadence_ms=200,
                 yaw_table=None, pitch_table=None,
                 pitch_deadband_deg=DEFAULT_PITCH_DEADBAND_DEG,
                 pitch_soft_limit_deg=DEFAULT_PITCH_SOFT_LIMIT_DEG,
                 top_k=40,
                 vqa_temperature=0.0,
                 vqa_presence_penalty=1.0,
                 vqa_repeat_penalty=1.1,
                 vqa_top_p=0.8,
                 vqa_top_k=20,
                 forward_scale=1.0,
                 x_decode_mode="greedy",
                 neg_x_bias=0.0,
                 hard_turn_forward_scale=1.0):
        if history_mode not in HISTORY_MODES:
            raise ValueError("history_mode 必须是 %s 之一，收到 %r"
                             % (HISTORY_MODES, history_mode))
        if hist_action_mode not in HIST_ACTION_MODES:
            raise ValueError("hist_action_mode 必须是 %s 之一，收到 %r"
                             % (HIST_ACTION_MODES, hist_action_mode))
        if x_decode_mode not in X_DECODE_MODES:
            raise ValueError("x_decode_mode 必须是 %s 之一，收到 %r"
                             % (X_DECODE_MODES, x_decode_mode))
        if history_mode == "batch_evict" and int(max_turns) <= int(n_history):
            raise ValueError("batch_evict 要求 max_turns (%d) > n_history (%d)"
                             % (int(max_turns), int(n_history)))
        if history_mode == "stateless":
            # 0-history 纯单帧视觉：不发任何历史轮。把窗口钉成 0 而不是让它藏着，
            # 这样 stats() 与 UI 都不会把「有配置但没生效」误报成「历史为空」。
            n_history = 0
            max_turns = 0
        self.server_url = str(server_url).rstrip("/")
        u = urllib.parse.urlparse(self.server_url)
        self._host = u.hostname or "127.0.0.1"
        self._port = int(u.port or (443 if u.scheme == "https" else 80))
        self._scheme = (u.scheme or "http").lower()
        self._base_path = u.path.rstrip("/")

        self.history_mode = str(history_mode)
        self.n_history = int(n_history)
        self.max_turns = int(max_turns)
        self.hist_img = int(hist_img)
        self.hist_action_mode = str(hist_action_mode)
        self.append_hist_img = bool(append_hist_img)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.image_format = str(image_format)
        self.jpeg_quality = int(jpeg_quality)
        self.timeout = float(timeout)
        self.top_k = int(top_k)
        # VQA 通道**独立**采样参数（2026-12-14 实机加的）：
        #
        # 实测：UI 把动作通道 temperature 调到 0.3 后，ask_vqa 复用同一组
        # (presence_penalty=0.0, repeat_penalty=1.0, top_p=1.0, top_k=40) 会让 0.8B
        # 在开放/中文问答下直接掉进复读死循环；同一张图改成
        # (presence_penalty=1.0, repeat_penalty=1.1, top_p=0.8, top_k=20) 后，
        # 无论 T=0.0 还是 T=0.7 输出都立刻恢复流畅且零复读。
        #
        # 注意：这组参数**绝不能**回流到动作通道 —— 惩罚项会污染动作的 X/Y/0/W 数字，
        # 那是 6 条 serverz 硬约定里的第 4 条，破了会静默改变贪心口径。
        self.vqa_temperature = float(vqa_temperature)
        self.vqa_presence_penalty = float(vqa_presence_penalty)
        self.vqa_repeat_penalty = float(vqa_repeat_penalty)
        self.vqa_top_p = float(vqa_top_p)
        self.vqa_top_k = int(vqa_top_k)
        # 室内前进速度倍率（2026-12-15 新增）：
        #
        # W=6 映射 forward_axis=1.0，而 VRChat 满轴是 2.67~4 m/s；400ms 一拍
        # 就会冲 1.1+ 米，室内极易过冲怼墙。UI 侧默认 0.55（对齐
        # backend/navigator.py:111 的实机校准），这里**类默认必须是 1.0**，
        # 这样纯 runtime 的既有行为/单测 100% 不变，只有 UI 显式传 0.55。
        #
        # 只乘 forward_axis，不动 strafe / yaw / pitch；0.0 * scale 仍为 0.0，
        # stop 判定在乘之前就按原始按键算完，不受影响。
        self.forward_scale = float(forward_scale)
        # X 解码模式 + 负 X 先验校准 + 大转原地降速（2026-12-16 软参数）：
        # 类默认 (greedy / 0.0 / 1.0) 保证既有单测 100% zero-diff；
        # UI 侧默认 (map5 / 0.23 / 0.0) 对 G6 真机开箱即用。
        self.x_decode_mode = str(x_decode_mode)
        self.neg_x_bias = float(neg_x_bias)
        self.hard_turn_forward_scale = float(hard_turn_forward_scale)
        self.cadence_ms = int(cadence_ms or 200)
        _def_yaw = V7_YAW_TABLE if self.cadence_ms == 400 else DEFAULT_YAW_TABLE
        _def_pitch = V7_PITCH_TABLE if self.cadence_ms == 400 else DEFAULT_PITCH_TABLE
        self.yaw_table = dict(_def_yaw if yaw_table is None else yaw_table)
        self.pitch_table = dict(_def_pitch if pitch_table is None else pitch_table)
        self.pitch_deadband_deg = float(pitch_deadband_deg)
        self.pitch_soft_limit_deg = float(pitch_soft_limit_deg)

        # 任务板（当前生效的 system prompt 的唯一来源）
        self.task = G5.Task(skill="GOTO", landmark="", rem_dist=None)
        self.custom_objective = None
        self.custom_system_prompt = None
        self._sys_prompt = build_system_prompt(self.task, cadence_ms=self.cadence_ms)

        # 历史：batch_evict / append_only 自己控制淘汰时机，不用 deque maxlen
        self.hist = []
        self._last_x = 0
        self._last_y = 0

        # 遥测
        self.n_calls = 0
        self.n_resets = 0
        self.n_evictions = 0
        self.n_map5_probed = 0
        self.n_map5_flipped = 0
        self.latencies = []
        self.last_timings = {}
        self._cache_hit_tokens = 0
        self._prompt_total_tokens = 0
        self._conn = None
        self._conn_key = None

    # ------------------------------------------------------------ 生效窗口
    @property
    def effective_n_history(self) -> int:
        """实际生效的保留轮数。`stateless` 恒为 0（不写也不发历史）。

        为什么不直接在构造时改 `n_history` 的公开值：UI 可以在运行中热切模式，
        若把它真的改成 0，切回 `batch_evict` 时 `max_turns > n_history` 会变成
        `8 > 0` 之外的非法组合（用户填的窗口意图就丢了）。所以**配置值保持用户意图**，
        这里只暴露「当前实际生效多少」，读代码的人不会把配置误当成行为。
        """
        return 0 if self.history_mode == "stateless" else int(self.n_history)

    @property
    def effective_max_turns(self) -> int:
        """实际生效的淘汰阈值。`stateless` 恒为 0。"""
        return 0 if self.history_mode == "stateless" else int(self.max_turns)


    # ------------------------------------------------------------ 任务板
    def preview_prompt(self) -> dict:
        """当前生效的 `system_prompt` 与 `user_text`，供测试 UI 实时预览。"""
        return {
            "system_prompt": self._sys_prompt,
            "user_text": G5.user_text_for(self.task),
            "task": {
                "skill": self.task.skill,
                "landmark": self.task.landmark,
                "side": self.task.side,
                "rem_dist": self.task.rem_dist,
            },
            "custom_objective": self.custom_objective,
            "custom_system_prompt": self.custom_system_prompt,
            "history_len": len(self.hist),
            "history_mode": self.history_mode,
            "hist_action_mode": self.hist_action_mode,
            "n_history": self.effective_n_history,
            "max_turns": self.effective_max_turns,
        }

    def set_task(self, task, *, custom_objective=None, custom_system_prompt=None,
                 reset_history=None) -> dict:
        """切换任务板 / 提示词覆写。

        **智能缓存判定**（这是本函数唯一的非平凡点）：`reset_history is None` 时，
        只有当渲染后的 `system_prompt` **逐字节变化**才清空历史；仅更新 `rem_dist`
        时 system prompt 一字不动（rem_dist 只进 user 轮），历史与前缀缓存全部保留。

        `custom_objective` / `custom_system_prompt` 不传（None）表示**保持现状**而不是清除；
        要恢复默认请显式传 `custom_objective=""` / `custom_system_prompt=""`。
        """
        if task is not None:
            if not isinstance(task, G5.Task):
                raise TypeError("task 必须是 g5_protocol.Task，收到 %r" % (type(task).__name__,))
            self.task = task
        if custom_objective is not None:
            self.custom_objective = (str(custom_objective).strip() or None)
        if custom_system_prompt is not None:
            self.custom_system_prompt = (str(custom_system_prompt) or None)
        new_prompt = build_system_prompt(
            self.task,
            custom_objective=self.custom_objective,
            custom_system_prompt=self.custom_system_prompt,
            cadence_ms=self.cadence_ms,
        )
        changed = (new_prompt != self._sys_prompt)
        self._sys_prompt = new_prompt
        do_reset = bool(changed if reset_history is None else reset_history)
        if do_reset:
            self.reset_history()
        return {
            "ok": True,
            "system_prompt_changed": bool(changed),
            "history_reset": bool(do_reset),
            "history_len": len(self.hist),
        }

    def reset_history(self) -> None:
        """清空历史（换任务板 / 用户手点「重置历史缓存」都走这里）。"""
        self.hist.clear()
        self._last_x = 0
        self._last_y = 0
        self.n_resets += 1

    # ------------------------------------------------------------ 历史维护
    def _maybe_evict(self) -> None:
        """到顶时的两种处理：batch_evict 分批淘汰 / append_only 锯齿清空。

        `stateless` / `sliding` 不走这里：前者恒不发历史，后者靠窗口裁剪。
        """
        if self.history_mode in ("sliding", "stateless"):
            return
        if int(self.max_turns) <= 0 or len(self.hist) < self.max_turns:
            return
        if self.history_mode == "append_only":
            self.reset_history()
            return
        # batch_evict：一次性淘汰最老批次，保留最近 n_history 轮（不归零、丢惯性）
        keep = self.hist[-self.n_history:] if self.n_history > 0 else []
        if self.hist_img >= 0 and keep:
            n_kept = len(keep)
            img_from = n_kept - min(self.hist_img, n_kept)
            for k, h in enumerate(keep):
                keep_img = bool(h.get("has_img")) and (k >= img_from)
                h["has_img"] = keep_img
                if not keep_img:
                    h["b64"] = None
        self.hist = list(keep)
        self.n_evictions += 1

    def _history_window(self) -> list:
        """当前要写进 messages 的历史轮。

        `append_only` / `batch_evict` 恒为恒等映射（**禁用填充**）：一旦左填充，
        第 t 步的 `messages[1]` 就会从上一步的「第 0 轮」变成别的副本，前缀立刻错位。
        `sliding` 保留旧的左填充 + 后 K 轮窗口，只为对照实验。

        `stateless` 恒返回空：每步只发 `system + 当前 user`（0-history 纯单帧视觉）。
        这条路径实测用于「历史本身就是干扰源」的排查与最省事的基线对照。
        """
        if self.history_mode == "stateless":
            return []
        if self.history_mode != "sliding":
            return list(self.hist)
        cur = list(self.hist)
        if not cur:
            return []
        if len(cur) >= self.n_history:
            return cur[-self.n_history:]
        return [cur[0]] * (self.n_history - len(cur)) + cur

    def _resolve_hist_action_text(self, real_act_text: str):
        """按当前 `hist_action_mode` 决定这一轮历史里 assistant 该写什么。

        **写入即冻结**：结果被 `_push_history` 存进记录，之后直到下次批量淘汰都不再改。
        这是 `batch_evict` 稳态周期内前缀 100% 逐字节命中的前提 —— 如果每步按当前模式
        重新算，中途改一次配置就会让整段历史错位、缓存全废。

        三档语义：
          * `noop`  —— 所有技能一律 `G5.NATIVE_NOOP`（留图但抹动作）；
          * `real`  —— 一律保留模型真实动作（原行为，对照实验用）；
          * `auto`  —— 所有技能一律 `NOOP`（2026-12-15 G6 起取消 LOOK_AT 例外：
                       原地扫视同样会开环抄历史死转）。等价于 `noop`。
        """
        mode = self.hist_action_mode
        if mode == "real":
            return real_act_text
        if mode == "noop":
            return G5.NATIVE_NOOP
        skill = str(getattr(self.task, "skill", "") or "")
        if skill in HIST_ACTION_REAL_SKILLS:
            return real_act_text
        return G5.NATIVE_NOOP

    def _push_history(self, b64: str, act_text: str) -> None:
        """追加一轮历史。`has_img` 与 `act_text` 都在这一刻冻结，直到下次批量淘汰不再改。

        `act_text` 传的是模型这一步的**真实**动作；是否落成 NOOP 由
        `hist_action_mode` 在**这一刻**决定（见 `_resolve_hist_action_text`）。
        `stateless` 恒不写历史。
        """
        if self.history_mode == "stateless":
            return
        self.hist.append(dict(
            b64=b64,
            act_text=self._resolve_hist_action_text(act_text),
            real_act_text=act_text,
            has_img=bool(self.append_hist_img),
        ))

    # ------------------------------------------------------------ HTTP
    def _close_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None
        self._conn_key = None

    def close(self) -> None:
        self._close_conn()

    def _post(self, body: dict) -> dict:
        """POST `/v1/chat/completions`。keep-alive 复用连接，失败重连一次。"""
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        path = (self._base_path or "") + "/v1/chat/completions"
        last_exc = None
        for attempt in range(2):
            if self._conn is None or self._conn_key != (self._host, self._port):
                self._close_conn()
                if self._scheme == "https":
                    import ssl
                    self._conn = http.client.HTTPSConnection(
                        self._host, self._port, timeout=self.timeout,
                        context=ssl.create_default_context())
                else:
                    self._conn = http.client.HTTPConnection(
                        self._host, self._port, timeout=self.timeout)
                self._conn_key = (self._host, self._port)
            try:
                self._conn.request("POST", path, body=payload, headers=headers)
                resp = self._conn.getresponse()
                data = resp.read()
                if resp.status != 200:
                    raise RuntimeError("inferzero HTTP %d %s: %r"
                                       % (resp.status, resp.reason, data[:300]))
                return json.loads(data.decode("utf-8"))
            except (http.client.HTTPException, ConnectionError, BrokenPipeError,
                    OSError) as exc:
                last_exc = exc
                self._close_conn()
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable: %r" % (last_exc,))

    def health(self) -> dict:
        """轻量健康检查：先试 `/health`，再退到 `/v1/models`，都失败才算不可用。"""
        for suffix in ("/health", "/v1/models"):
            url = self.server_url + suffix
            try:
                with urllib.request.urlopen(url, timeout=min(self.timeout, 5.0)) as r:
                    raw = r.read(400).decode("utf-8", "replace")
                    return {"ok": True, "url": url, "status": int(r.status),
                            "body": raw[:200]}
            except urllib.error.HTTPError as exc:
                if exc.code < 500:
                    return {"ok": True, "url": url, "status": int(exc.code),
                            "body": ""}
            except Exception:  # noqa: BLE001 - 换下一个路径重试
                continue
        return {"ok": False, "url": self.server_url, "error": "unreachable"}

    def _record_timings(self, timings) -> None:
        if not isinstance(timings, dict) or not timings:
            self.last_timings = {}
            return
        self.last_timings = dict(timings)
        cn = int(timings.get("cache_n") or 0)
        pn = int(timings.get("prompt_n") or 0)
        if cn > 0 or pn > 0:
            self._cache_hit_tokens += cn
            self._prompt_total_tokens += (cn + pn)

    # ------------------------------------------------------------ 组 prompt
    def _history_messages(self) -> list:
        """历史轮 -> messages。图用 base64 直连，**不重新编码**（重编会改字节、废缓存）。"""
        out = []
        window = self._history_window()
        for h in window:
            if h.get("has_img") and h.get("b64"):
                out.append({"role": "user", "content": [
                    {"type": "text", "text": G5.USER_TURN_TEXT},
                    {"type": "image_url", "image_url": {"url": h["b64"]}},
                ]})
            else:
                out.append({"role": "user", "content": G5.USER_TURN_TEXT})
            # 历史 assistant 轮**只放纯动作串**：render_raw_qwen_prompt 会自动补
            # <think>\n\n</think>\n\n，既不带历史 think 污染，也不会撑爆上下文。
            out.append({"role": "assistant", "content": h["act_text"]})
        return out

    def build_messages(self, cur_b64: str) -> list:
        """当前步的完整 messages。末尾**没有** assistant 预填轮（硬约定 5）。"""
        msgs = [{"role": "system", "content": self._sys_prompt}]
        msgs.extend(self._history_messages())
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": G5.user_text_for(self.task)},
            {"type": "image_url", "image_url": {"url": cur_b64}},
        ]})
        return msgs

    def _request_body(self, msgs: list, *, prefill: str, max_tokens: int,
                      temperature: float | None = None, with_stop: bool = True,
                      presence_penalty: float = 0.0,
                      frequency_penalty: float = 0.0,
                      repeat_penalty: float = 1.0,
                      top_p: float | None = None,
                      top_k: int | None = None,
                      logprobs: bool = False,
                      top_logprobs: int | None = None) -> dict:
        """组装请求体。**六条硬约定全部在这一处落地**（单测按字面核对本函数输出）。

        默认实参就是动作通道的硬约定取值（`presence_penalty=0.0` / `repeat_penalty=1.0`），
        调用方**不改**这些默认值即等于守住硬约定 4。VQA 通道会显式传入自己的一套采样参数，
        但绝不影响 `act()` 的任何一次调用。

        `top_k` 只在真的采样（`temperature > 0`）时才落进请求体 —— 贪心下传它会让
        248K 词表在 CPU 上白做一次全量排序。
        """
        temp = self.temperature if temperature is None else float(temperature)
        body = dict(
            messages=msgs,
            # 硬约定 5：逐字节 raw prompt；messages 保留 image_url 供服务端抽图，
            # 且 messages 末尾绝不附加 assistant 预填轮。
            __raw_prompt=render_raw_qwen_prompt(msgs, prefill=prefill),
            # 硬约定 3：只用 max_tokens，绝不出现 n_predict。
            max_tokens=int(max_tokens),
            cache_prompt=True,
            # 硬约定 4：显式关掉 serverz 对 <think> 默认注入的 1.5 presence 惩罚。
            # 动作通道一律用默认实参（0.0 / 0.0 / 1.0），VQA 通道自己传值。
            presence_penalty=float(presence_penalty),
            frequency_penalty=float(frequency_penalty),
            repeat_penalty=float(repeat_penalty),
        )
        body["temperature"] = float(temp)
        if temp > 0.0:
            # 248K 词表在 CPU 上全量排序肉眼可见地拖慢；采样时限定 top_k。
            body["top_k"] = int(self.top_k if top_k is None else top_k)
            body["top_p"] = 1.0 if top_p is None else float(top_p)
        if with_stop:
            # 硬约定 6：动作模式 stop 只传 ACTION_END（绝不传 EARLY_STOP_WORDS）。
            body["stop"] = [ACTION_END]
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = int(8 if top_logprobs is None else top_logprobs)
        return body

    @staticmethod
    def _extract_content_logprobs(payload: dict) -> list[tuple[str, dict[str, float]]]:
        """从 OpenAI 兼容响应里抽取每个生成 token 的 `(chosen_tok, {tok: logprob})`。"""
        choices = payload.get("choices") or []
        if not choices:
            return []
        lp = choices[0].get("logprobs") or {}
        content = lp.get("content") or []
        out: list[tuple[str, dict[str, float]]] = []
        for entry in content:
            if not isinstance(entry, dict):
                continue
            tok = str(entry.get("token", ""))
            mp: dict[str, float] = {}
            val = entry.get("logprob")
            if val is not None:
                mp[tok] = float(val)
            for cand in entry.get("top_logprobs") or []:
                if not isinstance(cand, dict):
                    continue
                ct = str(cand.get("token", ""))
                cv = cand.get("logprob")
                if cv is not None and (ct not in mp or float(cv) > mp[ct]):
                    mp[ct] = float(cv)
            out.append((tok, mp))
        return out

    def _act_map5(self, msgs: list) -> tuple[str, dict, dict]:
        """条件触发式精确 5-Bin 联合概率 MAP 解码（面向空 `<think>` 模型，T=0）。

        算法（零近似、精确分支定界）：
          1. Call 1：预填 `<think>\\n\\n</think>\\n\\n<|action_start|`，`logprobs=True, top_logprobs=8`，
             直接生成完整动作。同时拿到首 token（`>` vs `>-`）与所选分支的首位数字概率。
          2. 精确剪枝：因为所有数字 token 满足 `log P(d|sign) <= 0`，若已选分支最优 bin 的得分
             `chosen_best >= opposite_branch_upper_bound`，则对侧分支**数学上不可能反超**，
             直接复用 Call 1 完整结果（0 次额外请求，0ms 开销）。
          3. 仅在有竞争时发 1 次 KV 缓存探针（`max_tokens=1`，约 35ms）查对侧分支首位数字；
             若 5 档全局最优仍等于贪心选中的 bin，仍复用 Call 1 结果；
             仅在真的发生反超（池化反转或偏置纠偏）时，才发 1 次短补全续写 `Y + W`（约 40ms）。
        """
        x_tab = G5.V7_X5_TO_MILLE if self.cadence_ms == 400 else G5.X5_TO_MILLE
        pos_digits = {str(abs(int(v)))[0]: int(v) for v in x_tab.values() if int(v) >= 0}
        neg_digits = {str(abs(int(v)))[0]: int(v) for v in x_tab.values() if int(v) < 0}
        try:
            delta = float(getattr(self, "neg_x_bias", 0.0))
        except (TypeError, ValueError):
            delta = 0.0
        if not math.isfinite(delta):
            delta = 0.0

        cap1 = min(max(16, int(self.max_tokens)), 48)
        body1 = self._request_body(
            msgs, prefill=EMPTY_ACTION_PREFILL, max_tokens=cap1, temperature=0.0,
            with_stop=True, presence_penalty=0.0, frequency_penalty=0.0,
            repeat_penalty=1.0, logprobs=True, top_logprobs=8,
        )
        payload1 = self._post(body1)
        choice1 = (payload1.get("choices") or [{}])[0]
        content1 = (choice1.get("message") or {}).get("content") or ""
        if content1.lstrip().startswith(ACTION_START):
            raw1 = THINK_OPEN + "\n\n" + THINK_CLOSE + "\n\n" + content1
        else:
            raw1 = EMPTY_ACTION_PREFILL + content1
        meta = dict(
            x_decode_mode="map5",
            map5_probed=False,
            map5_flipped=False,
            map5_greedy_x=None,
            map5_scores=None,
        )

        lp_seq = self._extract_content_logprobs(payload1)
        if len(lp_seq) < 2:
            # 后端未返回 logprobs（例如老服务或 mock）：无缝退回 Call 1 结果
            return raw1, payload1, meta

        tok0, lp0 = lp_seq[0]
        tok1, lp1 = lp_seq[1]
        if tok0 not in (">", ">-"):
            return raw1, payload1, meta

        unseen_ub = min(lp0.values()) if lp0 else -30.0
        lp_gt = lp0.get(">", unseen_ub)
        lp_gtm = lp0.get(">-", unseen_ub)

        scores: dict[int, float] = {}
        if tok0 == ">":
            for d, xv in pos_digits.items():
                scores[xv] = lp_gt + lp1.get(d, -30.0)
            chosen_best = max(scores.values())
            greedy_x = pos_digits.get(tok1)
            opp_ub = lp_gtm + delta
            opp_branch = ">-"
            opp_digits = neg_digits
            opp_base = lp_gtm + delta
        else:
            for d, xv in neg_digits.items():
                scores[xv] = lp_gtm + lp1.get(d, -30.0) + delta
            chosen_best = max(scores.values())
            greedy_x = neg_digits.get(tok1)
            opp_ub = lp_gt
            opp_branch = ">"
            opp_digits = pos_digits
            opp_base = lp_gt

        meta["map5_greedy_x"] = greedy_x

        # 精确分支定界剪枝：若对侧分支上界都不高于当前最优，且 Call 1 首位数字合法，0 额外开销直接返回
        if greedy_x is not None and chosen_best >= opp_ub:
            meta["map5_scores"] = {str(k): round(v, 3) for k, v in sorted(scores.items())}
            return raw1, payload1, meta

        # 仅在真正存在跨分支竞争时，查对侧分支首位数字（1 token，KV 缓存命中）
        body2 = self._request_body(
            msgs, prefill=EMPTY_ACTION_PREFILL + opp_branch, max_tokens=1,
            temperature=0.0, with_stop=True, presence_penalty=0.0,
            frequency_penalty=0.0, repeat_penalty=1.0, logprobs=True, top_logprobs=8,
        )
        payload2 = self._post(body2)
        lp_opp_seq = self._extract_content_logprobs(payload2)
        lp_opp = lp_opp_seq[0][1] if lp_opp_seq else {}
        for d, xv in opp_digits.items():
            scores[xv] = opp_base + lp_opp.get(d, -30.0)

        meta["map5_probed"] = True
        meta["map5_scores"] = {str(k): round(v, 3) for k, v in sorted(scores.items())}
        self.n_map5_probed += 1

        best_x = max(scores, key=scores.get)
        if greedy_x is not None and best_x == greedy_x:
            return raw1, payload1, meta

        # 真的发生反超：从选定的 X 前缀续写剩余 Y + W（同样命中整段图像/历史 KV 缓存）
        forced_prefix = EMPTY_ACTION_PREFILL + ">" + str(int(best_x))
        cap3 = min(max(16, int(self.max_tokens)), 40)
        body3 = self._request_body(
            msgs, prefill=forced_prefix, max_tokens=cap3, temperature=0.0,
            with_stop=True, presence_penalty=0.0, frequency_penalty=0.0,
            repeat_penalty=1.0, logprobs=False,
        )
        payload3 = self._post(body3)
        choice3 = (payload3.get("choices") or [{}])[0]
        tail3 = (choice3.get("message") or {}).get("content") or ""
        # serverz.exe 会剥掉续写段开头的空白（" 0 0 ; ..." -> "0 0 ; ..."），
        # 直接拼接会把 -265 和 0 粘成 -2650；仅在 tail3 非空白开头时补一个空格，
        # 同时保持 forced_prefix 不带尾空格，避免拆散负 Y 的 ' -' BPE token。
        sep = "" if (not tail3 or tail3[0].isspace()) else " "
        meta["map5_flipped"] = True
        self.n_map5_flipped += 1
        return forced_prefix + sep + tail3, payload1, meta

    # ------------------------------------------------------------ 解析
    @staticmethod
    def _recover_action_span(text: str) -> str:
        """取出最后一个完整的动作串（`ACTION_START`…`ACTION_END`），失败返回原串。

        为什么需要这一层（2026-12-14 实测）：`finalize()` 按官方口径会在「返回文本里没有
        预填」时补回 `<think>`。但 serverz 走 `__raw_prompt` 预填时，`<think>` 是提示末尾
        的一部分、**不在返回的 content 里**；若模型这一步直接吐动作串（自适应 think 允许
        不思考），补上的 `<think>` 就会把动作串埋进一个**未闭合**的 think 里，
        `split_reasoning` 于是判定 `closed=False`、tail 为空，严格解析必然失败、整块退化成
        空动作 —— 表现是「模型明明给了动作，角色却不动」。

        这里不修改 `finalize()`（它必须与官方/legacy 逐字节一致），只在解析失败时把动作串
        单独捞出来再解析一次：既保住兼容性，又不会让一个提示细节吃掉整块动作。
        """
        if ACTION_START not in (text or ""):
            return text
        start = text.rfind(ACTION_START)
        end = text.find(ACTION_END, start)
        if end < 0:
            return text[start:] + ACTION_END
        return text[start:end + len(ACTION_END)]

    def _parse_action(self, raw: str) -> dict:
        """官方 `parse_action` 严格/宽松双解析 + 千分比 -> 5 档 + 物理量换算。"""
        text = finalize(raw, prefill=THINK_OPEN)
        try:
            strict = G5.parse_action_strict(text)
        except Exception:  # noqa: BLE001 - 官方解析器内部有正则/词表，兜住任何异常
            strict = None
        try:
            from g5_protocol import load_official
            action_mod, _ = load_official()
            lenient = action_mod.parse_action(text, lenient=True)
        except Exception:  # noqa: BLE001
            lenient = None
        # 解析顺序（逐级降级，前一级失败才走下一级）：
        #   1) 官方严格解析（对 finalize 之后的全文，动作必须落在最后一个 </think> 之后）
        #   2) 官方严格解析（对单独捞出来的动作串）—— 覆盖「预填未被消费导致 think 未闭合」
        #      与「服务端把标签当特殊 token 剥掉」这两种真实形态
        #   3) 官方宽松解析（全文，然后动作串）
        act = strict if (strict is not None and strict.parsed) else None
        if act is None:
            span = self._recover_action_span(text)
            if span != text:
                try:
                    recovered = G5.parse_action_strict(span)
                except Exception:  # noqa: BLE001
                    recovered = None
                if recovered is not None and recovered.parsed:
                    strict = recovered
                    act = recovered
        if act is None:
            act = lenient if (lenient is not None and lenient.parsed) else None
        if act is None:
            span = self._recover_action_span(text)
            if span != text:
                try:
                    from g5_protocol import load_official
                    action_mod, _ = load_official()
                    recovered = action_mod.parse_action(span, lenient=True)
                except Exception:  # noqa: BLE001
                    recovered = None
                if recovered is not None and recovered.parsed:
                    lenient = recovered
                    act = recovered
        parsed = bool(act is not None and getattr(act, "parsed", False))
        x_mille = float(act.mouse[0]) if parsed else 0.0
        y_mille = float(act.mouse[1]) if parsed else 0.0
        groups = [list(g) for g in act.steps] if parsed else [[] for _ in range(G5.CHUNK_STEPS)]
        keys = sorted({k for g in groups for k in g}) if parsed else []
        w_groups = int(sum(1 for g in groups if "W" in g))
        x_tab = G5.V7_X5_TO_MILLE if self.cadence_ms == 400 else G5.X5_TO_MILLE
        y_tab = G5.V7_Y5_TO_MILLE if self.cadence_ms == 400 else G5.Y5_TO_MILLE
        x5 = _nearest_step(x_mille, table=x_tab)
        y5 = _nearest_step(y_mille, table=y_tab)
        reasoning, _tail, _closed = split_reasoning(text)
        return dict(
            text=text,
            think=(reasoning or "").strip(),
            parsed=parsed,
            parsed_strict=bool(strict is not None and strict.parsed),
            parsed_lenient=bool(lenient is not None and lenient.parsed),
            x_mille=x_mille,
            y_mille=y_mille,
            x5=x5,
            y5=y5,
            w_groups=w_groups,
            key_groups=int(sum(1 for g in groups if g)),
            keys=keys,
            groups=groups,
            action_text=normalize_action_text(text),
        )

    def _physics(self, parsed: dict) -> dict:
        """5 档 -> 物理量与执行层字段。**符号约定在这一个函数里钉死。**

        * `yaw_deg`：**右正**（G5 的 `X>0 = 右转`）。
        * `correction_deg` = `-yaw_deg`：对齐 `service`/`scheduler` 的**左正**约定。
        * `pitch_deg`：**正 = 低头、负 = 抬头**（与官方 `Y>0 = move down` 同号，
          也与 `motion.euler_rotation(pitch_deg=+)` 在虚拟 HMD 上的实际效果同号）。
        * `forward_axis`：`w_groups / 6`，落在 `[0, 1]`。
        * `strafe_axis`：A/D 映射到 `[-1, 1]`（正 = 右）。
        * `backward`：S 是否按住。
        """
        yaw_deg = _lookup(self.yaw_table, parsed["x5"], 0.0)
        pitch_deg = _lookup(self.pitch_table, parsed["y5"], 0.0)
        pitch_deg = _apply_deadband(pitch_deg, self.pitch_deadband_deg)
        pitch_deg = _clamp(pitch_deg, self.pitch_soft_limit_deg)
        n_w = int(parsed["w_groups"])
        raw_forward = float(max(0.0, min(1.0, n_w / float(G5.CHUNK_STEPS))))
        # forward_scale 只缩放前进分量（乘完再钳回 [0,1]）；0.0 * s == 0.0 保持。
        # 默认 s=1.0 时与旧行为逐位一致（既有单测 zero-diff）。
        try:
            _fs = float(getattr(self, "forward_scale", 1.0))
        except (TypeError, ValueError):
            _fs = 1.0
        if not math.isfinite(_fs) or _fs < 0.0:
            _fs = 1.0
        forward_axis = float(max(0.0, min(1.0, raw_forward * _fs)))
        # 大转原地降速（2026-12-16）：|x5| == 2（±24°/±12° 大幅扫视转向）时衰减前进油门，
        # 防止边猛转边踩死 W 画大圈撞墙。类默认 1.0 保持零差异；UI 默认 0.0（原地先转正再走）。
        try:
            _htfs = float(getattr(self, "hard_turn_forward_scale", 1.0))
        except (TypeError, ValueError):
            _htfs = 1.0
        if not math.isfinite(_htfs) or _htfs < 0.0:
            _htfs = 1.0
        hard_turn_damped = False
        if abs(int(parsed["x5"])) >= 2 and _htfs < 1.0:
            forward_axis = float(max(0.0, min(1.0, forward_axis * _htfs)))
            hard_turn_damped = (raw_forward > 0.0)
        keys = set(parsed["keys"])
        strafe_axis = 0.0
        if "D" in keys:
            strafe_axis += 1.0
        if "A" in keys:
            strafe_axis -= 1.0
        # stop 判定用**原始**按键/原始 forward（不是缩放后的）：
        # 否则把 forward_scale 调小会让「本来在走」的步被误判成 stop。
        backward = bool("S" in keys) and raw_forward <= 0.0
        stop = (self.task.skill == "STOP") or (
            not keys and abs(raw_forward) < 1e-9
            and abs(yaw_deg) < 1e-9 and abs(pitch_deg) < 1e-9)
        return dict(
            yaw_deg=yaw_deg,
            correction_deg=-yaw_deg,
            pitch_deg=pitch_deg,
            forward_axis=forward_axis,
            raw_forward_axis=raw_forward,
            hard_turn_damped=bool(hard_turn_damped),
            strafe_axis=float(max(-1.0, min(1.0, strafe_axis))),
            backward=bool(backward),
            stop=bool(stop),
        )

    def _zero_action(self, *, error: str, latency_ms: float) -> dict:
        """安全兜底：全零动作。**不写历史**（脏历史会污染后续所有前缀）。"""
        return dict(
            x_mille=0.0, y_mille=0.0, x5=0, y5=0,
            w_groups=0, key_groups=0, keys=[], groups=[[] for _ in range(G5.CHUNK_STEPS)],
            action_text=G5.NATIVE_NOOP, think="",
            parsed_strict=False, parsed_lenient=False, parsed=False,
            yaw_deg=0.0, correction_deg=0.0, pitch_deg=0.0,
            forward_axis=0.0, strafe_axis=0.0, backward=False, stop=True,
            latency_ms=round(float(latency_ms), 1),
            cache_n=0, prompt_n=0,
            history_len=len(self.hist),
            history_mode=self.history_mode,
            evictions=int(self.n_evictions),
            text="",
            error=str(error)[:200],
        )

    # ------------------------------------------------------------ 对外主接口
    def act(self, cur_rgb, *, preprocessed=False, rem_dist=None,
            temperature=None) -> dict:
        """一次 200 ms 决策。返回原生协议 + 物理量 + 遥测的完整字典。

        `rem_dist` 给了就只更新 user 轮的剩余距离（system prompt 一字不动，历史不清）；
        这是「边走边更新剩余距离」的合法路径 —— 它不进 system prompt。
        """
        t0 = time.perf_counter()
        if not preprocessed:
            try:
                cur_pol = _to_policy_rgb(np.asarray(cur_rgb), POLICY_SIZE)
            except Exception as exc:  # noqa: BLE001
                return self._zero_action(error="resize:%s" % type(exc).__name__,
                                         latency_ms=(time.perf_counter() - t0) * 1000)
        else:
            cur_pol = np.asarray(cur_rgb)
        if rem_dist is not None:
            self.task = G5.Task(skill=self.task.skill, landmark=self.task.landmark,
                                side=self.task.side, rem_dist=float(rem_dist))
        self._maybe_evict()
        cur_b64 = encode_image_data_url(cur_pol, image_format=self.image_format,
                                        jpeg_quality=self.jpeg_quality)
        msgs = self.build_messages(cur_b64)
        eff_temp = self.temperature if temperature is None else float(temperature)
        use_map5 = (str(getattr(self, "x_decode_mode", "greedy")) == "map5" and eff_temp <= 0.0)
        map5_meta = dict(
            x_decode_mode=("map5" if use_map5 else "greedy"),
            map5_probed=False,
            map5_flipped=False,
            map5_greedy_x=None,
            map5_scores=None,
        )
        try:
            if use_map5:
                raw, payload, map5_meta = self._act_map5(msgs)
            else:
                # 动作通道：**严守六条硬约定**，显式传死那三个惩罚项（不用默认实参兜底），
                # 这样即使以后有人改了 `_request_body` 的默认值，动作通道也不会被静默污染。
                body = self._request_body(msgs, prefill=THINK_OPEN,
                                          max_tokens=self.max_tokens, temperature=temperature,
                                          presence_penalty=0.0, frequency_penalty=0.0,
                                          repeat_penalty=1.0)
                payload = self._post(body)
                choice = (payload.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                rc = msg.get("reasoning_content")
                # serverz 可能把 think 拆到 reasoning_content，也可能原样塞在 content 里
                if rc is not None and THINK_OPEN not in content and THINK_CLOSE not in content:
                    raw = (THINK_OPEN + str(rc) + THINK_CLOSE + "\n\n" + content) if rc else content
                else:
                    raw = content
        except Exception as exc:  # noqa: BLE001 - 超时/断连/协议错都必须停车，不进历史
            dt = (time.perf_counter() - t0) * 1000.0
            return self._zero_action(error="%s:%s" % (type(exc).__name__, exc),
                                     latency_ms=dt)
        self._record_timings(payload.get("timings"))
        parsed = self._parse_action(raw)
        physics = self._physics(parsed)
        dt = (time.perf_counter() - t0) * 1000.0
        self.latencies.append(dt)
        self.n_calls += 1
        self._last_x = int(parsed["x5"])
        self._last_y = int(parsed["y5"])
        # 历史只存纯正规化动作串（无 think），并在写之前冻结 has_img
        self._push_history(cur_b64, parsed["action_text"])
        out = dict(
            x_mille=round(parsed["x_mille"], 1),
            y_mille=round(parsed["y_mille"], 1),
            x5=int(parsed["x5"]),
            y5=int(parsed["y5"]),
            w_groups=int(parsed["w_groups"]),
            key_groups=int(parsed["key_groups"]),
            keys=list(parsed["keys"]),
            groups=[list(g) for g in parsed["groups"]],
            action_text=parsed["action_text"],
            think=parsed["think"],
            parsed=bool(parsed["parsed"]),
            parsed_strict=bool(parsed["parsed_strict"]),
            parsed_lenient=bool(parsed["parsed_lenient"]),
            text=parsed["text"],
            latency_ms=round(dt, 1),
            cache_n=int(self.last_timings.get("cache_n") or 0),
            prompt_n=int(self.last_timings.get("prompt_n") or 0),
            history_len=len(self.hist),
            history_mode=self.history_mode,
            evictions=int(self.n_evictions),
            error=None,
        )
        out.update(map5_meta)
        out.update(physics)
        return out

    def ask_vqa(self, cur_rgb, question, *, preprocessed=False, max_tokens=160,
                temperature=None, presence_penalty=None, repeat_penalty=None,
                top_p=None, top_k=None) -> dict:
        r"""单轮 VQA 通道：**无 system prompt、无历史、prefill=""、不传 stop**。

        复用同一个 serverz.exe；不写进动作历史，也不改任何动作状态。

        采样参数**与动作通道彻底解耦**（2026-12-14 实机加的）：

          * 默认取 `self.vqa_*` 那一组（`presence_penalty=1.0` / `repeat_penalty=1.1` /
            `top_p=0.8` / `top_k=20`），**不看** `self.temperature`；
          * 各参数都可以在这里逐次覆写，但仍不会回流到动作通道；
          * `temperature == 0.0` 时也照传 `presence_penalty` 与 `repeat_penalty`
            —— 实测中文开放问答在纯贪心下照样会复读，惩罚项是必需的；
          * `top_p` / `top_k` 只在 `temperature > 0` 时落进请求体（贪心下无语义）。

        硬约定 3 / 5 / 6 照旧守住：只传 `max_tokens`、`__raw_prompt` 用空 prefill、
        `messages` 末尾无 assistant 预填轮、**不传 `stop`**。
        """
        t0 = time.perf_counter()
        if not preprocessed:
            try:
                img = _to_policy_rgb(np.asarray(cur_rgb), POLICY_SIZE)
            except Exception as exc:  # noqa: BLE001
                return dict(answer="", pred_side="unknown", action_leak=False,
                            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                            error="resize:%s" % type(exc).__name__, raw="")
        else:
            img = np.asarray(cur_rgb)
        q = " ".join(str(question or "").replace("\x00", " ").split())[:512]
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": q},
            {"type": "image_url", "image_url": {
                "url": encode_image_data_url(img, image_format=self.image_format,
                                              jpeg_quality=self.jpeg_quality)}},
        ]}]
        temp = self.vqa_temperature if temperature is None else float(temperature)
        pp = (self.vqa_presence_penalty if presence_penalty is None
              else float(presence_penalty))
        rp = (self.vqa_repeat_penalty if repeat_penalty is None
              else float(repeat_penalty))
        tp = self.vqa_top_p if top_p is None else float(top_p)
        tk = self.vqa_top_k if top_k is None else int(top_k)
        body = self._request_body(msgs, prefill="", max_tokens=int(max_tokens),
                                  with_stop=False, temperature=temp,
                                  presence_penalty=pp, frequency_penalty=0.0,
                                  repeat_penalty=rp, top_p=tp, top_k=tk)
        try:
            payload = self._post(body)
        except Exception as exc:  # noqa: BLE001
            return dict(answer="", pred_side="unknown", action_leak=False,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                        error="%s:%s" % (type(exc).__name__, exc), raw="")
        choice = (payload.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        rc = (msg.get("reasoning_content") or "").strip()
        if rc and THINK_OPEN not in content and THINK_CLOSE not in content:
            raw = "%s\n%s\n%s\n\n%s" % (THINK_OPEN, rc, THINK_CLOSE, content)
        else:
            raw = content
        _, tail, closed = split_reasoning(raw)
        answer = tail if closed else raw
        answer = re.sub(r"<\|(?:im_end|endoftext|im_start)\|>", "", answer).strip()
        return dict(
            answer=answer,
            pred_side=extract_vqa_side(answer),
            action_leak=bool(ACTION_START in raw or ACTION_END in raw),
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            raw=raw,
            question=q,
            error=None,
        )

    def warmup(self, *, max_tokens=2) -> dict:
        """发 1 帧空图，触发首帧 ViT JIT 与 system prompt 缓存。不污染历史与统计。"""
        t0 = time.perf_counter()
        dummy = np.zeros((POLICY_SIZE[1], POLICY_SIZE[0], 3), dtype=np.uint8)
        saved_hist = list(self.hist)
        saved_timings = dict(self.last_timings)
        saved_hits = self._cache_hit_tokens
        saved_total = self._prompt_total_tokens
        saved_calls = self.n_calls
        saved_lat = list(self.latencies)
        error = None
        try:
            self.hist = []
            b64 = encode_image_data_url(dummy, image_format=self.image_format,
                                        jpeg_quality=self.jpeg_quality)
            body = self._request_body(self.build_messages(b64), prefill=THINK_OPEN,
                                      max_tokens=int(max_tokens))
            self._post(body)
        except Exception as exc:  # noqa: BLE001
            error = "%s:%s" % (type(exc).__name__, exc)
        finally:
            self.hist = saved_hist
            self.last_timings = saved_timings
            self._cache_hit_tokens = saved_hits
            self._prompt_total_tokens = saved_total
            self.n_calls = saved_calls
            self.latencies = saved_lat
        return dict(ok=error is None, error=error,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1))

    # ------------------------------------------------------------ 遥测
    def stats(self) -> dict:
        if not self.latencies:
            return dict(n=0, p50=None, p95=None, max=None, resets=self.n_resets,
                        evictions=self.n_evictions, cache_hit_rate=None,
                        history_len=len(self.hist), history_mode=self.history_mode,
                        hist_action_mode=self.hist_action_mode,
                        n_history=self.effective_n_history,
                        max_turns=self.effective_max_turns,
                        x_decode_mode=self.x_decode_mode,
                        neg_x_bias=round(float(self.neg_x_bias), 3),
                        hard_turn_forward_scale=round(float(self.hard_turn_forward_scale), 3),
                        map5_probed=int(self.n_map5_probed),
                        map5_flipped=int(self.n_map5_flipped))
        a = np.asarray(self.latencies, dtype=np.float64)
        hit = (float(self._cache_hit_tokens) / float(self._prompt_total_tokens)
               if self._prompt_total_tokens > 0 else None)
        return dict(
            n=int(a.size),
            p50=round(float(np.percentile(a, 50)), 1),
            p95=round(float(np.percentile(a, 95)), 1),
            max=round(float(a.max()), 1),
            resets=int(self.n_resets),
            evictions=int(self.n_evictions),
            cache_hit_rate=(None if hit is None else round(hit, 4)),
            history_len=len(self.hist),
            history_mode=self.history_mode,
            hist_action_mode=self.hist_action_mode,
            n_history=self.effective_n_history,
            max_turns=self.effective_max_turns,
            x_decode_mode=self.x_decode_mode,
            neg_x_bias=round(float(self.neg_x_bias), 3),
            hard_turn_forward_scale=round(float(self.hard_turn_forward_scale), 3),
            map5_probed=int(self.n_map5_probed),
            map5_flipped=int(self.n_map5_flipped),
        )


# ---------------------------------------------------------------- serverz 进程
class ServerzProcess:
    """可选的本地 `serverz.exe` 托管（测试 UI 的「一键拉起/停止」用）。

    ⚠️ 交付纪律：**不留下后台常驻进程**。`stop()` 在 Windows 上用 `taskkill /T /F`
    连子树一起收（`terminate` 只杀包装层，真正的 server 会变成占着 A770 的孤儿）。
    """

    def __init__(self, *, model=DEFAULT_MODEL_GGUF, mmproj=DEFAULT_MMPROJ_GGUF,
                 port=18100, ctx=8192, image_tokens=112, exe=INFERZERO_EXE,
                 log_path=None):
        self.model = str(model)
        self.mmproj = str(mmproj)
        self.port = int(port)
        self.ctx = int(ctx)
        self.image_tokens = int(image_tokens)
        self.exe = str(exe)
        self.log_path = log_path
        self._proc = None
        self.started_at = None
        self.last_error = None

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> dict:
        if self.running:
            return dict(ok=True, already=True, pid=int(self._proc.pid))
        if not Path(self.exe).is_file():
            self.last_error = "serverz.exe 不存在: %s" % self.exe
            return dict(ok=False, error=self.last_error)
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        stdout = subprocess.DEVNULL
        log_fh = None
        if self.log_path:
            try:
                Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
                log_fh = open(self.log_path, "ab")
                stdout = log_fh
            except OSError:
                stdout = subprocess.DEVNULL
        try:
            self._proc = subprocess.Popen(
                server_command(model=self.model, mmproj=self.mmproj, port=self.port,
                               ctx=self.ctx, image_tokens=self.image_tokens,
                               exe=self.exe),
                env=server_env(), cwd=str(_REPO),
                stdout=stdout, stderr=(log_fh if log_fh is not None else subprocess.DEVNULL),
                stdin=subprocess.DEVNULL, creationflags=creationflags)
        except Exception as exc:  # noqa: BLE001
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            return dict(ok=False, error=self.last_error)
        finally:
            if log_fh is not None:
                try:
                    log_fh.close()
                except OSError:
                    pass
        self.started_at = time.time()
        return dict(ok=True, already=False, pid=int(self._proc.pid),
                    cmd=server_command(model=self.model, mmproj=self.mmproj,
                                       port=self.port, ctx=self.ctx,
                                       image_tokens=self.image_tokens, exe=self.exe))

    def stop(self, timeout=8.0) -> dict:
        proc = self._proc
        if proc is None:
            return dict(ok=True, already=True)
        try:
            if proc.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                   capture_output=True, timeout=timeout)
                else:
                    proc.terminate()
                    try:
                        proc.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            else:
                proc.wait(timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            return dict(ok=False, error=self.last_error)
        finally:
            self._proc = None
            self.started_at = None
        return dict(ok=True, already=False)

    def status(self) -> dict:
        proc = self._proc
        return dict(
            running=bool(proc is not None and proc.poll() is None),
            pid=(int(proc.pid) if proc is not None else None),
            returncode=(None if proc is None else proc.poll()),
            port=int(self.port),
            model=self.model,
            mmproj=self.mmproj,
            started_at=self.started_at,
            last_error=self.last_error,
        )


__all__ = [
    "G5Runtime", "ServerzProcess", "HISTORY_MODES", "HIST_ACTION_MODES",
    "HIST_ACTION_REAL_SKILLS", "X_DECODE_MODES", "DEFAULT_NEG_X_BIAS",
    "EMPTY_ACTION_PREFILL", "POLICY_SIZE",
    "DEFAULT_YAW_TABLE", "DEFAULT_PITCH_TABLE",
    "DEFAULT_MODEL_GGUF", "DEFAULT_MMPROJ_GGUF", "INFERZERO_EXE",
    "render_raw_qwen_prompt", "finalize", "normalize_action_text",
    "split_reasoning", "extract_vqa_side", "build_system_prompt",
    "encode_image_data_url", "server_command", "server_env",
]
