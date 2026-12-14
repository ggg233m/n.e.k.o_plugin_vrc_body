"""B 方案在线控制器（2026-11-25）。

把黑板 + VLA 推理 + 符号规则 + 指标采集串起来。**不实现传输层**：
LLM 侧只需要调 `board.put(intent, target, ttl)`，VLA 侧读 `board.get()`。
两个进程共享同一个 `IntentBoard(path=...)` 的 JSON 文件时，
LLM 侧写文件、VLA 侧轮询文件即可（本模块提供 `FileIntentBoard`）。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


class FileIntentBoard:
    """跨进程版黑板：LLM 写 JSON 文件，VLA 轮询。

    为什么不用 WebSocket/ZMQ：本机两个 venv 都没装这些库，
    而「最新值」语义只需要一个原子替换的文件（写 tmp 再 os.replace）。
    轮询 200ms 一次的开销可忽略（读 200 字节）。
    """

    def __init__(self, path: str, fallback: str = "STRAIGHT"):
        self.path = Path(path)
        self.fallback = fallback
        self._last_mtime = 0.0
        self._cur = dict(intent=fallback, target="", ttl=1e9, seq=0, ts=time.time())

    def read(self) -> tuple[dict, bool]:
        """返回 (intent_dict, expired)。文件没变化就复用上次结果。"""
        try:
            st = self.path.stat()
            if st.st_mtime > self._last_mtime:
                self._last_mtime = st.st_mtime
                self._cur = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            pass
        d = dict(self._cur)
        now = time.time()
        ttl = float(d.get("ttl", 1e9))
        ts = float(d.get("ts", now))
        if (now - ts) > ttl:
            d["intent"] = self.fallback
            return d, True
        return d, False

    @staticmethod
    def write(path: str, intent: str, target: str = "", ttl: float = 10.0,
              seq: int = 0):
        """LLM 侧调用：原子写一条新 intent。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        obj = dict(intent=str(intent).upper(), target=str(target),
                   ttl=float(ttl), seq=int(seq), ts=time.time())
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)
        return obj


class BPolicyController:
    """VLA 每步的控制逻辑（不含传输、不含 torch）。

    调用方提供：
      * `vla_act()` -> 原始动作文本（模型的输出）
      * `board_read()` -> (intent_dict, expired)
      * `send_axes(vx, vz, turn_deg)` -> 是否接受
      * 可选 `emit_event(name, summary)`
    """

    def __init__(self, board_read, vla_act, send_axes, emit_event=None,
                 metrics=None, stop_on_expired: bool = False):
        self.board_read = board_read
        self.vla_act = vla_act
        self.send_axes = send_axes
        self.emit_event = emit_event or (lambda *a, **k: None)
        self.metrics = metrics
        self.stop_on_expired = stop_on_expired
        self._last_intent = None
        self._steps = 0

    def step(self) -> dict:
        from policy_b_mode import parse_block, apply_intent_rule, to_axes

        d, expired = self.board_read()
        intent = str(d.get("intent", "STRAIGHT")).upper()
        if expired and self.stop_on_expired:
            intent = "STOP"

        # intent 切换 -> 事件
        if intent != self._last_intent:
            self.emit_event("intent_changed", "intent -> %s" % intent)
            self._last_intent = intent

        raw = self.vla_act()
        blk = parse_block(raw)
        if blk is None:
            self.emit_event("parse_fail", "VLA 输出无法解析")
            self.send_axes(0.0, 0.0, 0.0)
            return dict(ok=False, reason="parse_fail", intent=intent)

        ruled = apply_intent_rule(blk, intent)
        ax = to_axes(ruled)
        self.send_axes(ax["vx"], ax["vz"], ax["turn_deg"])
        if self.metrics is not None:
            self.metrics.step(pos=None, vz_cmd=ax["vz"], vz_actual=None)

        # 事件判定
        if ax["vz"] > 0.15 and intent in ("LEFT", "RIGHT", "STRAIGHT", "EXPLORE"):
            pass
        if ruled["x"] != 0 and abs(ruled["x"]) >= 5:
            self.emit_event("turned", "转向 %d 档" % ruled["x"])
        self._steps += 1
        return dict(ok=True, intent=intent, expired=expired,
                    vla_x=int(blk["x"]), applied_x=int(ruled["x"]),
                    turn_deg=ax["turn_deg"], vz=ax["vz"])


class NullVLA:
    """离线占位：固定输出一个块，供接线自检。"""
    def __init__(self, text: str = ">+3 +0 +0 ; W W W W ; W W W W ;  ;  ;  ; "):
        self.text = text

    def __call__(self):
        return self.text