"""Closed loop with llama-server: multi-turn prompt matching training (2026-11-26)."""
from __future__ import annotations

import base64
import json
import time
import urllib.request
from pathlib import Path

import sys
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "research" / "tools") not in sys.path:
    sys.path.insert(0, str(_ROOT / "research" / "tools"))

from policy_b_mode import parse_block, apply_intent_rule, to_axes

PREFILL = "<think>\n\n</think>\n\n<|action_start|>"


def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def build_messages(msgs):
    out = [{"role": "system", "content": msgs[0]["content"]}]
    for mm in msgs[1:-1]:
        c = mm["content"]
        if isinstance(c, str):
            out.append({"role": mm["role"], "content": c})
        else:
            parts = []
            for p in c:
                if p.get("type") == "text":
                    parts.append({"type": "text", "text": p["text"]})
                elif p.get("type") == "image":
                    parts.append({"type": "image_url",
                                  "image_url": {"url": "data:image/jpeg;base64," + b64(p["image"])}})
            out.append({"role": mm["role"], "content": parts})
    last = msgs[-2]
    parts = []
    for p in last["content"]:
        if p.get("type") == "text":
            parts.append({"type": "text", "text": p["text"]})
        elif p.get("type") == "image":
            parts.append({"type": "image_url",
                          "image_url": {"url": "data:image/jpeg;base64," + b64(p["image"])}})
    out.append({"role": "user", "content": parts})
    out.append({"role": "assistant", "content": PREFILL})
    return out


class LlamaPolicy:
    def __init__(self, port=18100, n_predict=45, timeout=120.0,
                 temperature=0.0, top_p=1.0):
        self.url = "http://127.0.0.1:%d/v1/chat/completions" % port
        self.n_predict = n_predict
        self.timeout = timeout
        self.temperature = temperature
        self.top_p = top_p
        self.calls = 0
        self.errors = 0
        self.last_timings = {}

    def act(self, msgs):
        body = dict(messages=build_messages(msgs),
                    n_predict=self.n_predict,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    cache_prompt=False)
        req = urllib.request.Request(self.url,
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                d = json.loads(r.read())
            self.calls += 1
            self.last_timings = d.get("timings", {}) or {}
            txt = d["choices"][0]["message"]["content"]
            if txt.startswith(PREFILL):
                txt = txt[len(PREFILL):]
            return txt, time.perf_counter() - t0
        except Exception as e:
            self.errors += 1
            return "ERR:" + str(e)[:60], time.perf_counter() - t0


class ClosedLoop:
    def __init__(self, board_read, policy, send_axes=None, emit_event=None,
                 metrics=None):
        self.board_read = board_read
        self.policy = policy
        self.send_axes = send_axes or (lambda *a: True)
        self.emit_event = emit_event or (lambda *a, **k: None)
        self.metrics = metrics
        self.history = []
        self._last_intent = None

    def step(self, msgs, pos=None, vz_actual=None):
        d, expired = self.board_read()
        intent = str(getattr(d, "intent", "STRAIGHT")).upper()
        if intent != self._last_intent:
            self.emit_event("intent_changed", "intent -> %s" % intent)
            self._last_intent = intent

        raw, dt = self.policy.act(msgs)
        blk = parse_block(raw)
        if blk is None:
            self.emit_event("parse_fail", raw[:40])
            self.send_axes(0.0, 0.0, 0.0)
            return dict(ok=False, intent=intent, raw=raw[:40], dt=dt)

        ruled = apply_intent_rule(blk, intent)
        ax = to_axes(ruled)
        self.send_axes(ax["vx"], ax["vz"], ax["turn_deg"])
        if self.metrics is not None:
            self.metrics.step(pos=pos, vz_cmd=ax["vz"], vz_actual=vz_actual)

        rec = dict(ok=True, intent=intent, expired=expired,
                   vla_x=int(blk["x"]), applied_x=int(ruled["x"]),
                   turn_deg=ax["turn_deg"], vz=ax["vz"], dt=dt,
                   n_forward=ax["n_forward"], raw=raw[:50])
        self.history.append(rec)
        return rec

    def summary(self):
        ok = [h for h in self.history if h.get("ok")]
        if not ok:
            return dict(steps=0)
        import statistics as st
        dts = [h["dt"] for h in ok]
        return dict(
            steps=len(ok),
            latency_ms_p50=round(1000*st.median(dts), 1),
            latency_ms_p95=round(1000*sorted(dts)[min(len(dts)-1, int(0.95*(len(dts)-1)))], 1),
            vz_mean=round(sum(h["vz"] for h in ok)/len(ok), 3),
            n_forward_mean=round(sum(h["n_forward"] for h in ok)/len(ok), 2),
            x_nonzero=round(sum(1 for h in ok if h["applied_x"] != 0)/len(ok), 3),
        )