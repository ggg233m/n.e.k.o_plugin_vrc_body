"""B 方案：符号按 intent 走规则，VLA 只出幅度和 Y（2026-11-25）。

依据：离线评测里「基线A 照 intent 给符号」= 88.7%（统一分母 n=203），
而模型 87.7%、沿用 last_x 99.5%——模型不会起转，只会沿惯性。
既然 intent 本来就是高层 LLM 给的，符号直接按规则取定最稳。
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "research" / "tools") not in sys.path:
    sys.path.insert(0, str(_ROOT / "research" / "tools"))

import action_text as AT

X_STEP_RAD = AT.X_STEP_RAD          # 0.125 rad = 7.16 deg
Y_STEP_RAD = AT.Y_STEP_RAD          # 0.0830 rad = 4.75 deg


def parse_block(text: str) -> dict | None:
    """解析 VLA 生成的动作块 -> dict(x, y, z, groups)。"""
    if not text:
        return None
    s = text.replace(AT.ACTION_START, "").replace(AT.ACTION_END, "").strip()
    if s.startswith(">"):
        s = s[1:].strip()
    parts = [p.strip() for p in s.split(";")]
    if not parts:
        return None
    head = parts[0].split()
    if len(head) < 2:
        return None
    x = AT.parse_x_token(head[0])
    y = AT.parse_x_token(head[1])
    z = AT.parse_x_token(head[2]) if len(head) > 2 else 0
    if x is None or y is None:
        return None
    return dict(x=int(x), y=int(y), z=int(z) if z is not None else 0,
                groups=parts[1:7], ok=True)


def apply_intent_rule(block: dict, intent: str) -> dict:
    """B 方案核心：用 intent 覆盖 X 的符号，VLA 只保留幅度。

    LEFT  -> X = -|X|，若 VLA 给 0 则强制 -1 档（要能启动转向）
    RIGHT -> X = +|X|，同理
    STRAIGHT / EXPLORE -> X = 0
    STOP  -> 全零
    GOTO  -> 不覆盖（高层应已拆成 LEFT/RIGHT）
    """
    b = dict(block)
    mag = abs(int(b["x"]))
    it = str(intent).upper()
    if it == "LEFT":
        b["x"] = -(mag if mag > 0 else 1)
    elif it == "RIGHT":
        b["x"] = (mag if mag > 0 else 1)
    elif it in ("STRAIGHT", "EXPLORE"):
        b["x"] = 0
    elif it == "STOP":
        b["x"] = 0
        b["y"] = 0
        b["groups"] = [""] * 6
    b["intent_applied"] = it
    b["vla_x_raw"] = int(block["x"])
    return b


def to_axes(block: dict, *, v_max: float = 1.2) -> dict:
    """块 -> 可执行量 {vx, vz, turn_deg, pitch_deg, n_forward, n_back}。"""
    g = block.get("groups") or []
    nW = sum(min(len([t for t in (x or "").split() if t.upper() == "W"]), 4) for x in g[:2])
    nS = sum(min(len([t for t in (x or "").split() if t.upper() == "S"]), 4) for x in g[:2])
    frac_f = min(1.0, nW / 8.0)
    frac_b = min(1.0, nS / 8.0)
    vz = (frac_f - frac_b) * v_max
    turn_rad = float(block.get("x", 0)) * X_STEP_RAD
    pitch_rad = float(block.get("y", 0)) * Y_STEP_RAD
    return dict(vx=0.0, vz=float(vz),
                turn_deg=float(turn_rad * 57.29577951308232),
                pitch_deg=float(pitch_rad * 57.29577951308232),
                n_forward=int(nW), n_back=int(nS), x_code=int(block.get("x", 0)))