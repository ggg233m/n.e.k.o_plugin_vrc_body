"""VLA ↔ LLM 黑板（快慢双环 + 结构化消息）2026-11-25。

设计要点（按用户方案）：
  * 下行 LLM→VLA：一条小 JSON {intent, target, ttl, seq}
    - intent 取值必须与训练卡片一字不差：LEFT / STRAIGHT / RIGHT
    - 扩展：STOP（立即停）、EXPLORE（自由逛，等价 STRAIGHT 的 GOTO 版）、GOTO
  * 异步「最新值」黑板：VLA 每 200ms 读最新一条，读不到就用 ttl 过期回退
  * 上行 VLA→LLM：事件触发（blocked / stuck / arrived / turned），不是每步都发
  * 防抖：intent 至少保持 MIN_HOLD_S 秒才允许切换，否则丢弃

传输：本机用 **ZeroMQ 不存在**（未安装），改用标准库
  * 下行：`threading` 共享内存 + 原子替换（同进程）；跨进程用 JSON 文件原子写
  * 上行：同一份 JSON 文件 + 事件追加
  —— 比 WebSocket 少依赖，延迟更低（读内存 ~1us）
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any

# ---- 常量：与训练卡片保持一致 ----
INTENTS = ("LEFT", "STRAIGHT", "RIGHT", "STOP", "EXPLORE", "GOTO")
# 训练里出现过的三档（卡片里 intent=LEFT/STRAIGHT/RIGHT）；
# STOP/EXPLORE/GOTO 是运行时新增，**不能直接喂给只学过三档的模型**。
# 映射规则：STOP -> 无动作；EXPLORE -> STRAIGHT；GOTO -> STRAIGHT（由高层拆角）。
TRAINED_INTENTS = ("LEFT", "STRAIGHT", "RIGHT")

DEFAULT_TTL_S = 10.0        # 默认有效秒数
MIN_HOLD_S = 0.4            # 防抖：至少保持多久才允许切换
EVENT_MIN_INTERVAL_S = 1.0  # 同类事件最小间隔（避免刷屏）


@dataclass
class Intent:
    """下行：LLM -> VLA 的一条小结构。"""
    intent: str = "STRAIGHT"
    target: str = ""          # 可选，一句目标描述（"喷泉"）
    ttl: float = DEFAULT_TTL_S
    seq: int = 0
    ts: float = 0.0           # 下发时刻（perf_counter 域）

    def valid(self, now: float | None = None) -> bool:
        now = time.perf_counter() if now is None else now
        return (now - self.ts) <= self.ttl

    def model_intent(self) -> str:
        """映射成模型学过的三档之一（STOP/EXPLORE/GOTO 走规则）。"""
        if self.intent in TRAINED_INTENTS:
            return self.intent
        if self.intent == "EXPLORE":
            return "STRAIGHT"
        if self.intent == "GOTO":
            return "STRAIGHT"   # 高层已把方向拆成 LEFT/RIGHT 下发时不会走到这里
        return "STRAIGHT"       # STOP 由执行器拦截，不该到这里


@dataclass
class Event:
    """上行：VLA -> LLM 的事件。"""
    event: str = ""           # blocked / stuck / arrived /turned / heartbeat
    summary: str = ""         # 最近几步的动作摘要
    frame_path: str = ""      # 关键帧（可选）
    ts: float = 0.0
    extra: dict = field(default_factory=dict)


class IntentBoard:
    """异步「最新值」黑板。线程安全；读永远是 O(1) 且拿到最新那条。"""

    def __init__(self, fallback: str = "STRAIGHT", path: str | None = None):
        self._lock = threading.Lock()
        self._cur = Intent(intent=fallback, ts=time.perf_counter(), ttl=1e9)
        self._last_switch = 0.0
        self._path = Path(path) if path else None
        self._last_seq = -1
        self._dropped = 0

    # ---------- 下行 ----------
    def put(self, intent: str, target: str = "", ttl: float = DEFAULT_TTL_S,
            seq: int | None = None) -> bool:
        """LLM 下发一条新 intent。返回是否被接受（防抖可能拒绝）。"""
        intent = str(intent).upper().strip()
        if intent not in INTENTS:
            return False
        now = time.perf_counter()
        with self._lock:
            # 防抖：同一条重复下发不算切换；换了方向但没保持够久则拒绝
            same = (intent == self._cur.intent)
            held = now - self._last_switch
            if (not same) and held < MIN_HOLD_S:
                self._dropped += 1
                return False
            new_seq = (self._last_seq + 1) if seq is None else int(seq)
            if new_seq <= self._last_seq:
                self._dropped += 1
                return False        # 过期/重复 seq
            self._cur = Intent(intent=intent, target=target, ttl=float(ttl),
                               seq=new_seq, ts=now)
            self._last_seq = new_seq
            if not same:
                self._last_switch = now
        if self._path:
            self._write_atomic(asdict(self._cur))
        return True

    def get(self) -> tuple[Intent, bool]:
        """VLA 每步读。返回 (intent, expired)。过期则回退 fallback。"""
        now = time.perf_counter()
        with self._lock:
            cur = self._cur
            if cur.valid(now):
                return cur, False
            fb = Intent(intent="STRAIGHT", ts=now, ttl=1e9, seq=cur.seq)
            return fb, True

    @property
    def stats(self) -> dict:
        return dict(seq=self._last_seq, dropped=self._dropped)

    def _write_atomic(self, obj: dict):
        try:
            p = self._path
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(p.suffix + ".tmp")
            tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, p)
        except Exception:
            pass


class EventSink:
    """上行事件：内存队列 + 可选 JSONL 落盘（供 LLM 轮询）。"""

    def __init__(self, path: str | None = None, min_interval_s: float = EVENT_MIN_INTERVAL_S):
        self._lock = threading.Lock()
        self._q: list[Event] = []
        self._last: dict[str, float] = {}
        self._path = Path(path) if path else None
        self._min_interval = min_interval_s

    def emit(self, event: str, summary: str = "", frame_path: str = "",
             **extra) -> bool:
        now = time.perf_counter()
        with self._lock:
            last = self._last.get(event, -1e9)
            if now - last < self._min_interval:
                return False    # 同类事件太快，丢弃
            self._last[event] = now
            ev = Event(event=event, summary=summary, frame_path=frame_path,
                       ts=now, extra=extra)
            self._q.append(ev)
        if self._path:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with open(self._path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(ev), ensure_ascii=False) + "\n")
            except Exception:
                pass
        return True

    def drain(self) -> list[Event]:
        with self._lock:
            out, self._q = self._q, []
        return out

    def peek(self) -> list[Event]:
        with self._lock:
            return list(self._q)