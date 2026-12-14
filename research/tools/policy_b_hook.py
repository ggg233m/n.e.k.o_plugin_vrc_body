"""B 方案接线到现有 runner（2026-11-25）。

把 BPolicyController 挂到 PolicyRunner 的输出上：
  runner 拿 VLA 生成的块 -> 我们不直接喂给 PolicyExecutor，
  而是先过 apply_intent_rule（用黑板里的 intent 覆盖符号），再交给执行器。

本模块只提供「钩子函数」，不改 runner 本身（避免破坏已验证的延迟/相位逻辑）。
用法：
    hook = make_rule_hook(board=FileIntentBoard("/path/board.json"))
    runner = PolicyRunner(..., on_block=hook, ...)
    # hook 内部会调用你注入的 send_axes
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "research" / "tools") not in sys.path:
    sys.path.insert(0, str(_ROOT / "research" / "tools"))

from policy_b_mode import parse_block, apply_intent_rule, to_axes


def block_to_text(block) -> str:
    """PolicyRunner 给的 block 是数组/字典？统一转成动作串。

    实测 runner 的 on_block(block, obs_t, meta)：block 来自 runtime.act()，
    已经是解析后的数组（shape (6,3)），meta 里有 raw_text（若有）。
    优先用 meta["raw_text"]；没有就从 (6,3) 反推。
    """
    if isinstance(block, dict) and "raw_text" in block:
        return str(block["raw_text"])
    return ""


def make_rule_hook(board_read, send_axes, emit_event=None, metrics=None,
                   logger=None):
    """返回一个 on_block 钩子：用 intent 覆盖符号后再发动作。

    期望 runner 的 meta 里带 `raw_text`（VLA 原始生成）。若没有，
    就退化成「用 block 的 omega 反推 X 档位」，符号照样能被 intent 覆盖。
    """
    import numpy as np

    def hook(block, obs_t, meta):
        d, expired = board_read()
        intent = str(d.get("intent", "STRAIGHT")).upper()

        raw = (meta or {}).get("raw_text") or ""
        blk = parse_block(raw) if raw else None
        if blk is None:
            # 从 (6,3) 反推：用第一组的 omega 换成 X 档
            try:
                arr = np.asarray(block, float)
                om = float(arr[0, 2]) if arr.ndim == 2 else 0.0
                # omega(rad/s) * CHUNK_S / X_STEP_RAD -> 档
                from action_text import CHUNK_S, X_STEP_RAD
                code = int(round(om * CHUNK_S / X_STEP_RAD))
                code = max(-8, min(7, code))
                # 6 组键：n>0 记 W
                gs = []
                for k in range(min(6, arr.shape[0])):
                    v = float(arr[k, 1])
                    n = int(round(abs(v) / 4.295 * 6))
                    gs.append(" ".join(["W"] * n) if n > 0 else "")
                blk = dict(x=code, y=0, z=0, groups=gs, ok=True)
            except Exception as e:
                if logger:
                    logger("b_hook: cannot infer block: %s" % e)
                return
        ruled = apply_intent_rule(blk, intent)
        ax = to_axes(ruled)
        send_axes(ax["vx"], ax["vz"], ax["turn_deg"])
        if metrics is not None:
            metrics.step(pos=None, vz_cmd=ax["vz"], vz_actual=None)

    return hook