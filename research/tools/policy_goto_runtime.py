# -*- coding: utf-8 -*-
"""G2/G4/G5（goal + think + 5 档 X）的运行时适配器。

与 policy_runtime.PolicyRuntime 的区别：
  * 那个是端到端 448x256 -> 12x3 动作块的旧模型
  * 这个是 llama-server（GGUF）-> 5 档 X + 6 组 W 的文本输出

对外接口刻意做成与 PolicyRuntime.act 同构，这样能直接塞进 policy_executor。

四条必须遵守的约定：
  1. X>0 = 右转（action_text），service.correction_deg 正值 = 左转 -> 必须取负
  2. 输出是 200ms 一块的 X（累计偏航档位），1 档 = 5 度
  3. last_x 用**模型自己上一步的输出**（部署真实情况）
  4. 历史的前缀必须逐字节稳定，否则 llama.cpp 的 prompt cache 全废
     （滑动窗口下 cached 恒为 496 token，append-only 实测 92% 命中）

---- 2026-12-10 修的三个 bug ----
  Bug1  last_x 写入时序错位：原实现先 self.last_x = x 再 _card(...) 写历史，
        导致历史卡片里记的是**本步新输出**而不是调用时的上一步。现在把
        调用时算出的 cur_card 原样写进历史。
  Bug2  抹掉历史 W/Y：原实现硬编码 "X +0 +0 ; ; ; ; ; ; ;"，把 W 全丢掉。
        现在保留模型实际输出的正规化动作串（解析失败才回退合法全零串）。
  Bug3  W_STEPS 与 block.vz：原 W_STEPS=8 与训练侧 CHUNK_STEPS=6 不符，
        block[1] 恒 0.0。现在对齐 6 组，并按 W 组数估算前向速度。

---- 2026-12-10 新增 append-only 历史 ----
  history_mode="append_only"（默认）：
    * 历史只追加不滑动 -> 每步 prompt 是上一步的严格超集 -> 前缀 100% 命中；
    * **不做左填充**（填充会让前缀随历史长度变化），前几步历史短就是短；
    * 已写入的消息结构**一字不改**（append_hist_img 决定追加时带不带图，
      但决定之后不再变），这是前缀稳定的前提；
    * 到 max_turns 整段清空做锯齿重置（SASH，见 Docs §8.6），
      只在重置那一帧付一次全量 prefill。
  history_mode="batch_evict"（2026-12-14 新增，推荐配合 backend="inferzero"）：
    * 平时与 append_only 一样严格只追加不改动前缀（每步前缀 100% 命中）；
    * 达到 max_turns 时不归零，而是**一次性淘汰最老的 (max_turns - n_history) 轮**，
      保留最近 n_history 轮（不断运动惯性、不归零 last_x）；
    * 仅在淘汰那一刻按 hist_img 裁掉较老保留轮的图片，之后直到下次淘汰前
      前缀再次保持逐字节稳定；配合 inferzero img_cache_ 复用 3 张历史图，
      15/16 帧稳态 ~194 ms，仅 1/16 帧付一次 ~320 ms 重建。
  history_mode="sliding"：保留旧行为（左填充 + 后 K 轮窗口），用于对照实验。

---- 2026-12-14 新增 inferzero（Level Zero）后端 ----
  backend="inferzero"（Intel Arc A770 推荐，1106 帧回归通过，速度 2.1×–2.8×）：
    * 通过 __raw_prompt 逐字节对齐 GGUF 内嵌 tokenizer.chat_template（历史轮保留
      <think>\n\n</think>\n\n，结尾按 prefill 控制：G4 用 "<think>"，G5 自适应可用 ""）；
    * 显式发送 max_tokens 与 presence_penalty=0.0（关闭 inferzero 默认注入的
      think presence_penalty=1.5），对齐纯贪心口径；
    * 默认 stop=[ACTION_END]（原生 serverz 不返回 stopping_word，避免误截断 W/分号）。
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
if str(ROOT / "research" / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "research" / "tools"))

import numpy as np
from PIL import Image

import action_text as AT
from build_policy_dataset import to_policy_rgb, POLICY_SIZE
from sft_corpus import build_messages

X_STEP_DEG = 5.0                     # 1 档 = 5 度累计偏航
W_STEPS = int(AT.CHUNK_STEPS)        # 6：与训练侧 action_text 的 6 组严格一致
BACKENDS = ("llama", "inferzero")
HISTORY_MODES = ("append_only", "batch_evict", "sliding")
NOOP_ACTION = AT.ACTION_START + " ; ; ; ; ; ; ;" + AT.ACTION_END
EARLY_STOP_WORDS = [";<", " W<", " S<", " A<", " D<", " Shift<", " LB<", AT.ACTION_END]
INFERZERO_EXE = REPO_ROOT / "tools" / "inferzero" / "2026.12.13.02-win64" / "bin" / "serverz.exe"
DEFAULT_PURE_Q4K_GGUF = REPO_ROOT / "tools" / "llama.cpp" / "gguf" / "g4ep2-pure-q4k.gguf"
DEFAULT_MMPROJ_GGUF = REPO_ROOT / "tools" / "llama.cpp" / "gguf" / "g4ep2-mmproj-q8.gguf"


def inferzero_server_cmd(
    *,
    model: str | Path = DEFAULT_PURE_Q4K_GGUF,
    mmproj: str | Path = DEFAULT_MMPROJ_GGUF,
    port: int = 18100,
    ctx: int = 8192,
    image_tokens: int = 112,
    exe: str | Path = INFERZERO_EXE,
) -> list[str]:
    """构造经 A770 实测验证的 inferzero serverz.exe 启动命令。"""
    return [
        str(exe),
        "-m", str(model),
        "--mmproj", str(mmproj),
        "--port", str(int(port)),
        "--ctx", str(int(ctx)),
        "--image-min-tokens", str(int(image_tokens)),
        "--image-max-tokens", str(int(image_tokens)),
    ]


def inferzero_server_env(base_env: dict[str, str] | None = None, *, arc_140t: str = "0") -> dict[str, str]:
    """构造 inferzero 运行环境变量（A770 上 ARC_140T=0 走 DP4a 快速路径）。"""
    env = dict(os.environ if base_env is None else base_env)
    env["ARC_140T"] = str(arc_140t)
    return env


def render_raw_qwen_prompt(messages: list[dict], *, prefill: str = "<think>") -> str:
    """逐字节还原 G4/G5 GGUF 内嵌 tokenizer.chat_template，供 inferzero __raw_prompt 使用。

    关键约定（与训练侧及 llama-server 严格对齐）：
      * image_url / image 渲染为 <|vision_start|><|image_pad|><|vision_end|>
      * 不含 <think> 的历史 assistant 轮补空思考块 <think>\\n\\n</think>\\n\\n
      * 末尾按 prefill 续写（G4 用 "<think>" 无换行；G5 自适应 think 可传 ""）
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


def _b64_jpeg(rgb: np.ndarray, q: int = 90) -> str:
    import io
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=q)
    return base64.b64encode(buf.getvalue()).decode()


def _norm_act_text(raw: str, x: int, w: int) -> str:
    """把模型输出正规化成官方动作串；不可用时回退到合法全零串。

    Bug2 的修法：**保留模型自己的 W/Y**，只在解析不出来时才回退。
    """
    m = re.search(re.escape(AT.ACTION_START) + r"(.*?)" + re.escape(AT.ACTION_END),
                  raw or "", re.S)
    if m:
        body = m.group(1).strip()
        parts = [p.strip() for p in body.split(";")]
        if parts and parts[0]:
            return AT.ACTION_START + body + AT.ACTION_END
    # 回退：X 已知就用 X，W 组数已知就铺 W，其余留空
    n_w = max(0, min(W_STEPS, int(w)))
    groups = " ; " + " ; ".join(["W"] * n_w + [""] * (W_STEPS - n_w))
    return AT.ACTION_START + "%s +0 +0 ;%s" % (AT.format_x(int(x)), groups) + AT.ACTION_END


class GotoRuntime:
    """goal + think + 5 档 X 的运行时。

    参数：
      port             服务端端口（llama-server 或 inferzero serverz）
      goal             高层下发的目标（"go to the sofa"）
      n_history        sliding / batch_evict 保留的基准历史轮数（训练是 20）
      hist_img         sliding 及 batch_evict 淘汰时刻"最后 K 轮留图"（-1 = 全留）
      history_mode     "append_only"（默认）、"batch_evict"（批量分块淘汰）或 "sliding"
      max_turns        append_only 锯齿清空上限 / batch_evict 触发批量淘汰的上限
      append_hist_img  append_only / batch_evict 追加历史时是否带图（写入后在淘汰前不改）
      early_stop       llama 后端启用 EARLY_STOP_WORDS 提前截断（inferzero 自动用 ACTION_END）
      backend          "llama"（默认，兼容既有契约）或 "inferzero"（Level Zero 推荐）
      prefill          assistant 续写前缀（G2/G4 默认 "<think>"；G5 自适应可传 ""）
    """

    def __init__(self, *, port: int = 18100, goal: str = "go to the sofa",
                 n_history: int = 20, hist_img: int = 3,
                 timeout: float = 30.0, history_mode: str = "append_only",
                 max_turns: int = 36, append_hist_img: bool = True,
                 early_stop: bool = True, backend: str = "llama",
                 prefill: str = "<think>"):
        if history_mode not in HISTORY_MODES:
            raise ValueError("history_mode 必须是 %s 之一，收到 %r"
                             % (HISTORY_MODES, history_mode))
        if backend not in BACKENDS:
            raise ValueError("backend 必须是 %s 之一，收到 %r"
                             % (BACKENDS, backend))
        if history_mode == "batch_evict" and int(max_turns) <= int(n_history):
            raise ValueError("batch_evict 要求 max_turns (%d) > n_history (%d)"
                             % (int(max_turns), int(n_history)))
        self.port = int(port)
        self.goal = goal
        self.n_history = int(n_history)
        self.hist_img = int(hist_img)
        self.timeout = float(timeout)
        self.history_mode = history_mode
        self.max_turns = int(max_turns)
        self.append_hist_img = bool(append_hist_img)
        self.early_stop = bool(early_stop)
        self.backend = backend
        self.prefill = str(prefill)
        # append_only / batch_evict 不用 maxlen（自己控制重置或批量淘汰时机）
        self.hist = deque() if history_mode in ("append_only", "batch_evict") else deque(maxlen=self.n_history)
        self.last_x = 0
        self.last_w = 0
        self.n_calls = 0
        self.n_resets = 0
        self.n_evictions = 0
        self.latencies = []
        self.last_timings: dict = {}
        self._cache_hit_tokens = 0
        self._prompt_total_tokens = 0
        self._sys_prompt_cache: str | None = None
        self._conn: http.client.HTTPConnection | None = None
        self._conn_port: int | None = None

    @classmethod
    def for_inferzero(cls, *, port: int = 18100, goal: str = "go to the sofa",
                      n_history: int = 20, max_turns: int = 30,
                      hist_img: int = 3, append_hist_img: bool = True,
                      history_mode: str = "batch_evict", prefill: str = "<think>",
                      timeout: float = 30.0) -> "GotoRuntime":
        """构造 A770 + inferzero 推荐生产配置（Level Zero + 批量分块淘汰 [20, 30]）。"""
        return cls(
            port=port, goal=goal, n_history=n_history, hist_img=hist_img,
            timeout=timeout, history_mode=history_mode, max_turns=max_turns,
            append_hist_img=append_hist_img, early_stop=False,
            backend="inferzero", prefill=prefill,
        )

    # ---- 历史维护 ----
    def push_hist(self, rgb_policy: np.ndarray, card: str, act_text: str,
                  b64: str | None = None, has_img: bool | None = None):
        use_img = self.append_hist_img if has_img is None else bool(has_img)
        entry = dict(card=card, act_text=act_text, has_img=use_img)
        if use_img or self.history_mode == "sliding":
            entry["img"] = rgb_policy
            if b64 is not None:
                entry["b64"] = b64
        else:
            entry["img"] = rgb_policy
        self.hist.append(entry)

    def reset_history(self):
        """清空历史（锯齿重置 / 换目标都走这里）。"""
        self.hist.clear()
        self.last_x = 0
        self.last_w = 0
        self.n_resets += 1

    def set_goal(self, goal: str, *, reset_history: bool = True):
        """高层切换目标：清旧任务惯性 + 开新缓存周期。"""
        self.goal = str(goal)
        if reset_history:
            self.reset_history()

    def _maybe_sawtooth_reset(self):
        """append_only 到顶整段清空；batch_evict 到顶一次性淘汰最老批次并保留惯性。"""
        if len(self.hist) < self.max_turns:
            return
        if self.history_mode == "append_only":
            self.reset_history()
        elif self.history_mode == "batch_evict":
            kept = list(self.hist)[-self.n_history:] if self.n_history > 0 else []
            n_kept = len(kept)
            if self.hist_img >= 0:
                img_from = n_kept - min(self.hist_img, n_kept)
                for k, h in enumerate(kept):
                    keep_img = bool(h.get("has_img", self.append_hist_img)) and (k >= img_from)
                    h["has_img"] = keep_img
                    if not keep_img:
                        h.pop("b64", None)
                        h["img"] = None
            self.hist = deque(kept)
            self.n_evictions += 1

    def _pad(self) -> list:
        """sliding 模式的左填充；append_only / batch_evict 恒为恒等映射（禁用填充）。

        为什么 append_only / batch_evict 不能填充：填充后第 t 步的 messages[1] 会从
        "第 0 轮" 变成 "第 t-? 轮的副本"，前缀立刻与上一步不同，prompt cache 全废。
        """
        cur = list(self.hist)
        if self.history_mode in ("append_only", "batch_evict"):
            return cur
        if not cur:
            return []
        if len(cur) >= self.n_history:
            return cur[-self.n_history:]
        return [cur[0]] * (self.n_history - len(cur)) + cur

    # ---- 卡片 ----
    def _card(self, vz: float, omega: float, pitch: str) -> str:
        def f2(v):
            v = float(v or 0.0)
            return 0.0 if abs(v) < 5e-3 else v
        last = AT.format_x(self.last_x) if self.last_x is not None else "?"
        parts = ["vz=%.2f" % f2(vz), "omega=%.2f" % f2(omega), "last_x=%s" % last]
        if self.goal:
            parts.append("goal=%s" % self.goal)
        parts.append("pitch=%s" % pitch)
        return "[self] " + " ".join(parts)

    # ---- 组 prompt ----
    def _messages(self, cur_rgb_policy: np.ndarray, vz: float, omega: float,
                  pitch: str = "level", card: str | None = None,
                  cur_b64: str | None = None) -> list:
        """与 sft_corpus.build_messages 的产物结构一致，图片直接走 base64（历史帧复用缓存）。"""
        if card is None:
            card = self._card(vz, omega, pitch)
        msgs = [{"role": "system", "content": self._system_prompt()}]
        hist = self._pad()
        if self.history_mode == "append_only":
            with_img = [True] * len(hist) if self.append_hist_img else [False] * len(hist)
        elif self.history_mode == "batch_evict":
            # 每条记录的 has_img 在入队或批量淘汰时冻结，批次内绝不改动以保前缀缓存
            with_img = [bool(h.get("has_img", self.append_hist_img)) for h in hist]
        else:
            n_img = len(hist) if self.hist_img < 0 else max(0, min(self.hist_img, len(hist)))
            img_from = len(hist) - n_img
            with_img = [k >= img_from for k in range(len(hist))]
        for k, h in enumerate(hist):
            if with_img[k]:
                b64 = h.get("b64")
                if b64 is None:
                    b64 = _b64_jpeg(h["img"])
                    h["b64"] = b64
                msgs.append({"role": "user", "content": [
                    {"type": "text", "text": h["card"]},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                ]})
            else:
                msgs.append({"role": "user", "content": h["card"]})
            msgs.append({"role": "assistant", "content": h["act_text"]})
        if cur_b64 is None:
            cur_b64 = _b64_jpeg(cur_rgb_policy)
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": card},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + cur_b64}},
        ]})
        if self.backend == "llama" and self.prefill:
            msgs.append({"role": "assistant", "content": self.prefill})
        return msgs

    def _system_prompt(self) -> str:
        """复用训练的 system prompt（同一份文字，避免分布偏移）。"""
        if self._sys_prompt_cache is None:
            from sft_corpus import build_system
            self._sys_prompt_cache = build_system(self.n_history)
        return self._sys_prompt_cache

    def _close_conn(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None
            self._conn_port = None

    # ---- 推理 ----
    def _post(self, msgs: list, n_predict: int = 90) -> str:
        # cache_prompt=True：append_only / batch_evict 下每步只追加一轮，前缀完全相同，
        # prefill 从全量重算变成增量；keep-alive 进一步削减延迟。
        if self.backend == "inferzero":
            # inferzero 忽略 n_predict、只认 max_tokens；未显式传 presence_penalty 时会默认
            # 对思考段注入 1.5；通过 __raw_prompt 逐字节对齐 GGUF 模板并保留 img_cache_。
            body = dict(
                messages=msgs,
                __raw_prompt=render_raw_qwen_prompt(msgs, prefill=self.prefill),
                max_tokens=int(n_predict),
                temperature=0.0,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                repeat_penalty=1.0,
                cache_prompt=True,
                # 原生 serverz 不返回 stopping_word，使用 ACTION_END 避免截断 W 或分号
                stop=[AT.ACTION_END],
            )
        else:
            body = dict(messages=msgs, n_predict=n_predict, temperature=0.0,
                        cache_prompt=True)
            body["stop"] = EARLY_STOP_WORDS if self.early_stop else [AT.ACTION_END]
        payload = json.dumps(body).encode()
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}

        data = None
        for attempt in range(2):
            if self._conn is None or self._conn_port != self.port:
                self._close_conn()
                self._conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
                self._conn_port = self.port
            try:
                self._conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
                resp = self._conn.getresponse()
                data = resp.read()
                if resp.status != 200:
                    raise urllib.error.HTTPError(
                        "http://127.0.0.1:%d/v1/chat/completions" % self.port,
                        resp.status, resp.reason, resp.headers, None)
                break
            except (http.client.HTTPException, ConnectionError, BrokenPipeError, OSError):
                self._close_conn()
                if attempt == 1:
                    raise

        d = json.loads(data)
        tim = d.get("timings") or {}
        if tim:
            self.last_timings = dict(tim)
            cn = int(tim.get("cache_n") or 0)
            pn = int(tim.get("prompt_n") or 0)
            if cn > 0 or pn > 0:
                self._cache_hit_tokens += cn
                self._prompt_total_tokens += (cn + pn)
        else:
            self.last_timings = {}

        msg = d["choices"][0]["message"]
        raw = msg.get("content") or ""
        rc = (msg.get("reasoning_content") or "").strip()
        if rc and "<think>" not in raw and "</think>" not in raw:
            raw = "<think>%s</think>\n\n%s" % (rc, raw)
        sw = d.get("stopping_word") or ""
        if self.backend == "llama" and self.early_stop and sw and sw.endswith("<") and AT.ACTION_START in raw:
            raw = raw + sw[:-1] + AT.ACTION_END
        elif AT.ACTION_START in raw and AT.ACTION_END not in raw:
            raw = raw + AT.ACTION_END
        return raw.strip()

    def warmup(self, *, n_predict: int = 2) -> float:
        """发送 1 帧空图触发首帧 ViT shader JIT 与 system prompt 缓存，不污染历史与统计。"""
        t0 = time.perf_counter()
        dummy = np.zeros((POLICY_SIZE[1], POLICY_SIZE[0], 3), dtype=np.uint8)
        saved_hist = self.hist
        saved_timings = self.last_timings
        saved_hits = self._cache_hit_tokens
        saved_total = self._prompt_total_tokens
        try:
            self.hist = deque()
            msgs = self._messages(dummy, 0.0, 0.0, "level", card=self._card(0.0, 0.0, "level"))
            self._post(msgs, n_predict=int(n_predict))
        finally:
            self.hist = saved_hist
            self.last_timings = saved_timings
            self._cache_hit_tokens = saved_hits
            self._prompt_total_tokens = saved_total
        return (time.perf_counter() - t0) * 1000.0

    # ---- 对外主接口：与 PolicyRuntime.act 同构 ----
    def act(self, cur_rgb: np.ndarray, prev_rgb: np.ndarray | None = None,
            wp=None, body=None, *, preprocessed: bool = False,
            pitch: str = "level", **kw) -> dict:
        """cur_rgb: 1080x606 原始左目（preprocessed=False）或 448x256（True）。"""
        t0 = time.perf_counter()
        if not preprocessed:
            cur_pol = to_policy_rgb(cur_rgb, POLICY_SIZE)
        else:
            cur_pol = cur_rgb
        # body: (vx, vz) 或 (vx, vz, omega)
        vz = float(body[1]) if body is not None and len(body) > 1 else 0.0
        omega = float(body[2]) if body is not None and len(body) > 2 else 0.0

        # Bug1 修法：卡片在**推理前**算好（此时 self.last_x 还是上一步的值），
        # 这份 cur_card 既进本轮 prompt，也原样进历史 —— 二者必须同一份。
        cur_card = self._card(vz, omega, pitch)
        self._maybe_sawtooth_reset()
        cur_b64 = _b64_jpeg(cur_pol)
        msgs = self._messages(cur_pol, vz, omega, pitch, card=cur_card, cur_b64=cur_b64)
        try:
            raw = self._post(msgs)
        except urllib.error.HTTPError as e:
            return dict(block=[0.0, 0.0, 0.0], x=0, w=0, stop=False,
                        error="HTTP%d" % e.code, latency_ms=(time.perf_counter()-t0)*1000)
        except Exception as e:  # noqa: BLE001
            return dict(block=[0.0, 0.0, 0.0], x=0, w=0, stop=False,
                        error=repr(e)[:80], latency_ms=(time.perf_counter()-t0)*1000)

        # 某些服务端会把预填的 prefill（如 <think>）一起回显；已在里面就不再重复拼
        if self.prefill and not raw.lstrip().startswith(self.prefill):
            full = self.prefill + raw
        else:
            full = raw
        mt = re.search(r"<think>(.*?)</think>", full, re.S)
        think = mt.group(1).strip() if mt else ""
        mx = re.search(r"<\|action_start\|>\s*([+-]?\d+)", full)
        x = AT.parse_x_token(mx.group(1)) if mx else 0
        if x is None:
            x = 0
        # 解析 W（6 组，与训练侧 CHUNK_STEPS 对齐）
        w = 0
        ma = re.search(re.escape(AT.ACTION_START) + r"(.*?)" + re.escape(AT.ACTION_END),
                       full, re.S)
        if ma:
            segs = [s.strip() for s in ma.group(1).strip().split(";")]
            w = sum(1 for s in segs[1:] if s == "W")
            w = min(w, W_STEPS)

        dt = (time.perf_counter() - t0) * 1000
        self.latencies.append(dt)
        self.n_calls += 1
        # Bug2 修法：历史保留模型实际输出（含 W/Y），只解析失败时回退
        act_text = _norm_act_text(full, x, w)
        self.push_hist(cur_pol, cur_card, act_text, b64=cur_b64)
        # last_x 在写完历史之后再更新（下一步的卡片才会看到它）
        self.last_x = x
        self.last_w = w

        # Bug3 修法：block[1] 给非零前向速度估算（W 组数 / 6 组 × VZ_FULL，
        # 与 action_text.to_action_text 里 vz 的 6 组摊法同源）
        vz_est = float(w) / float(W_STEPS) * float(AT.VZ_FULL)
        return dict(
            block=[0.0, vz_est, float(x) * X_STEP_DEG],
            x=int(x), w=int(w), think=think,
            correction_deg=-float(x) * X_STEP_DEG,     # service 正值 = 左转，X>0 = 右转 -> 取负
            stop=False, latency_ms=dt,
            last_x_before=int(x),                      # 便于测试核对（写历史时用的旧值）
            history_len=len(self.hist),
            history_mode=self.history_mode,
            backend=self.backend,
            cache_n=int(self.last_timings.get("cache_n") or 0),
            prompt_n=int(self.last_timings.get("prompt_n") or 0),
        )

    def stats(self) -> dict:
        if not self.latencies:
            return dict(n=0)
        a = np.asarray(self.latencies)
        hit_rate = (
            float(self._cache_hit_tokens) / float(self._prompt_total_tokens)
            if self._prompt_total_tokens > 0 else None
        )
        return dict(n=len(a), p50=float(np.percentile(a, 50)),
                    p95=float(np.percentile(a, 95)), max=float(a.max()),
                    resets=self.n_resets, evictions=self.n_evictions,
                    cache_hit_rate=hit_rate)
