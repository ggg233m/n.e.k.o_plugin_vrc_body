# -*- coding: utf-8 -*-
"""策略侧「导航模式 / 停止」语义的**唯一真源**（2026-11-06 M0 门控修复）。

为什么必须单独成文件
--------------------
改动前同一个 `mode` 字段在两条链路上有三套互不相同的实现：

1. ``policy_text.MODE_*``：导航状态 → 停止决策的 ``nav_state``，``0=follow 1=replan
   2=explore 3=stop``；⚠️ **2026-11-06 起 mode 不再进记忆卡**（卡 v2 无 [mode]），
   只用于运行时 ``decide_stop`` 的归属；
2. ``nav_online.NavSession.mode``：字符串 ``idle / goto / explore / done``；
3. ``nav_online._policy_mode``：按**跟随器轴** ``3 if (forward<=0 and turn==0) else 0``。

第 3 套复用了第 1 套的数字，但语义完全不同（「跟随器这一拍没输出」≠「导航状态是 stop」）。
同一个数字 ``3`` 在 A 链路表示「停机」、在 B 链路表示「跟随器没动」，任何下游代码
只要两种来源都可能喂进来，就会得到自相矛盾的行为。这里把 1 + 2 收敛成唯一映射，
把第 3 套降级成**运动学提示**（``motion_hint``，字符串，不再叫 mode，也不再是 0/3）。

停止语义（本轮硬口径，见方案修订 A）
------------------------------------
``|wp| ≈ 0`` 只表示「没有路径先验」，**不是**停车条件；``wp_stop`` 参数保留但已
deprecated、不参与任何决策。停止只能来自五处（顺序即归因优先级）：

    estop       人工急停（../../runs/policy/STOP 文件 / 硬件急停）
    stale       过期保护（now - obs_t > stale_s，手里那张图已经太旧）
    safety_gate 安全门（近距障碍 veto / 双目断开，来自感知线程）
    nav_state   显式导航状态（NavSession.mode == done / stop）
    stop_head   模型停止头概率 >= 阈值（当前 checkpoint 没有这个头，接口先留）

五者都是「停」，顺序只决定 ``source`` 记成哪一个，便于事后归因。

⚠️ ``idle`` **不算**停止源（这是刻意的）：独立 VLA 接管时 NavSession 长期停在
``idle``（没有 goto 目标），把 idle 当停车会把策略永久锁死。显式停止只认
``done``（到点/任务结束）与 ``stop``（导航器自己要求停）。
"""
from __future__ import annotations

import sys
from pathlib import Path

# 直接从 research/tools 运行脚本时也能导入项目里的共用定义。
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from backend.nav_modes import (  # noqa: E402,F401
    DEFAULT_POSE_STALE_S, LOC_STOP_STATES, MODE_EXPLORE, MODE_FOLLOW, MODE_NAMES,
    MODE_REPLAN, MODE_STOP, NAV_STATE_TO_MODE, QUALITY_PLACEHOLDER_NOTE,
    decide_localization, from_session_mode,
)

# 显式导航状态里**真的会停车**的那些（见文件头对 idle 的说明）。
NAV_STATES_STOP = ("stop", "done")

# ---------------------------------------------------------------- 停止
STOP_SOURCES = ("estop", "stale", "safety_gate", "safety_gate_unlocalized",
                "nav_state", "stop_head")
DEFAULT_STOP_HEAD_THRESH = 0.5


def from_follower_axes(forward, turn_rate) -> str:
    """跟随器轴 → **运动学提示**（不再是 mode）。

    返回值只用于日志/诊断（``hold`` / ``turn`` / ``drive``），任何地方都不得
    把它当 ``mode`` 传给模型或当停止条件。它描述的是「跟随器这一拍有没有输出」，
    不描述导航状态。
    """
    try:
        f = float(forward or 0.0)
        t = float(turn_rate or 0.0)
    except (TypeError, ValueError):
        return "hold"
    if f <= 0.0 and t == 0.0:
        return "hold"
    if t != 0.0 and f <= 0.0:
        return "turn"
    return "drive"


def nav_state_is_stop(nav_state) -> bool:
    return bool(str(nav_state or "").strip().lower() in NAV_STATES_STOP)


def decide_stop(*, estop: bool = False, stale: bool = False, safety_veto: bool = False,
                localization_ok=None, localization_reason=None,
                nav_state=None, stop_head_p=None,
                stop_head_thresh: float = DEFAULT_STOP_HEAD_THRESH,
                prior_stop: bool = False, prior_source=None, prior_reason=None,
                wp_near_zero=None) -> dict:
    """唯一的停止判定。**wp 不参与**（只作为注记原样带出，便于日志对照）。

    ``localization_ok``：定位安全门的结果（``policy_modes.decide_localization``
    的 ``ok``）。``None`` = 没有定位信息（导航未启动），不触发停止；``False`` =
    未定位/位姿过期 → ``source="safety_gate_unlocalized"``，具体触发项写进
    ``stop_reason``（``unlocalized`` / ``unknown`` / ``pose_stale`` / ...）。

    ``prior_stop`` / ``prior_source``：上游（runtime）已经判过的停止（导航状态 /
    停止头）。执行器把自己能看到的 estop / stale / safety_gate 合并进来时用，
    这样优先级表只有一份，不会两头各排一次。

    返回 ``{"stop": bool, "source": str|None, "reason": str|None, "detail": {...}}``。
    ``source`` 为 None 表示不停；``detail["wp_near_zero"]`` 是**注记**，
    取 True 只说明「没有路径先验」，绝不改变 ``stop``。
    """
    detail = {
        "estopped": bool(estop),
        "stale": bool(stale),
        "safety_veto": bool(safety_veto),
        "localization_ok": localization_ok,
        "localization_reason": localization_reason,
        "nav_state": None if nav_state is None else str(nav_state),
        "stop_head_p": None if stop_head_p is None else float(stop_head_p),
        "stop_head_thresh": float(stop_head_thresh),
        "prior_stop": bool(prior_stop),
        "prior_source": prior_source,
        "prior_reason": prior_reason,
        # 路径先验注记：None=调用方没提供；False=有先验；True=无先验。
        "wp_near_zero": wp_near_zero,
        "path_prior": ("none" if wp_near_zero else "soft")
                     if wp_near_zero is not None else "unknown",
    }

    if estop:
        return {"stop": True, "source": "estop", "reason": "estop", "detail": detail}
    if stale:
        return {"stop": True, "source": "stale", "reason": "frame_stale", "detail": detail}
    if safety_veto:
        return {"stop": True, "source": "safety_gate", "reason": "obstacle_veto",
                "detail": detail}
    # 定位安全门：显式 False 才停（None = 没有定位子系统，不适用）。
    if localization_ok is False:
        return {"stop": True, "source": "safety_gate_unlocalized",
                "reason": localization_reason or "unknown", "detail": detail}
    if prior_stop:
        return {"stop": True, "source": prior_source or "nav_state",
                "reason": prior_reason or (prior_source or "nav_state"),
                "detail": detail}
    if nav_state_is_stop(nav_state):
        return {"stop": True, "source": "nav_state", "reason": str(nav_state).lower(),
                "detail": detail}
    if stop_head_p is not None:
        try:
            p = float(stop_head_p)
        except (TypeError, ValueError):
            p = 0.0
        if p >= float(stop_head_thresh):
            return {"stop": True, "source": "stop_head", "reason": "stop_head_prob",
                    "detail": detail}
    return {"stop": False, "source": None, "reason": None, "detail": detail}


def apply_stop_to_block(block, stop: bool):
    """停止时整块归零；**唯一**允许把块清零的地方。

    不 import numpy：本模块要能被 `.venv`（无 torch/numpy 依赖面最小的路径）导入。
    ``block`` 是嵌套 list（或任何可迭代行）；行长度按原样保留（2 维/3 维均可）。
    """
    if not stop:
        return block
    return [[0.0] * len(row) for row in block]
