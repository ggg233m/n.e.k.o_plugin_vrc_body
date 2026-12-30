"""导航会话模式映射和定位有效性判定。在线服务与离线研究共用。"""

from __future__ import annotations

# ---------------------------------------------------------------- 导航状态 → 停止归属
MODE_FOLLOW = 0
MODE_REPLAN = 1
MODE_EXPLORE = 2
MODE_STOP = 3
MODE_NAMES = {MODE_FOLLOW: "follow", MODE_REPLAN: "replan",
              MODE_EXPLORE: "explore", MODE_STOP: "stop"}

# NavSession.mode（backend/nav_mapping.py:1622）→ nav_state（decide_stop 的停止归属）。
# ⚠️ 2026-11-06 起**不再写记忆卡**（卡 v2 已删 [mode]）；仅在运行时决定「停不停」。
# 这是**单向**映射：只有这里一处定义，nav_online.policy_mode() 与
# nav_online.policy_guidance() 都调用它，禁止再各写一套三元表达式。
NAV_STATE_TO_MODE = {
    "goto": MODE_FOLLOW,      # 有固定目标、跟随器在走
    "explore": MODE_EXPLORE,  # 前沿探索
    "replan": MODE_REPLAN,    # 保留：当前 NavSession 还不会产出，占位
    "stop": MODE_STOP,        # 导航器显式要求停
    "done": MODE_STOP,        # 到点 / 任务结束
    "idle": MODE_STOP,        # 无目标（记忆卡如实写 3；但它**不是**硬停止源）
}

# ---------------------------------------------------------------- 定位安全门
# 2026-11-06：把「未定位 / 定位过期」从 wp 与 nav mode 里彻底拆出来，独立成
# 安全门。旧代码用 ``wp=(0,0)`` 隐式表达「不知道在哪」，于是「自由探索」与
# 「未定位」被判成同一件事；现在两者各自有明确来源：
#   * 未定位   → safety_gate_unlocalized
#   * 没有路径 → 只写日志注记（path_prior=none），**不**停车
#
# 定位状态字符串来自 navmesh 的 ``_est()``（当前只有 ``localized`` / ``unknown``，
# ``unknown`` 的 reason 可能是 ``pose_stale`` 或 ``not_relocalized``）。
# ``unlocalized`` 是保留给 nav_follow 真实重定位状态的名字（现在 nav_follow 用
# ``unknown + not_relocalized`` 表达）。三种一律按「不知道自己在哪」处理。
LOC_STOP_STATES = ("unlocalized", "unknown")

# 位姿过期阈值：与 NavConfig.pose_stale_s 同值（0.5 s）。调用方应显式传自己的
# 配置值；这里的默认只用于测试与没有配置的旧接线。
DEFAULT_POSE_STALE_S = 0.5

# 定位质量指标：**当前不存在**逐帧质量量。navmesh 的 ``sigma_m`` 是
# ``NavConfig.dr_sigma_m`` 的常量（DR 漂移标定值），不是逐帧测量，不能当质量用。
# 因此 ``quality_max`` 保持 None（占位、不参与判定），等将来接入真实指标再开：
#   候选来源 = ``nav_online.NavSession``/``nav_follow`` 的 relocalize 残差
#   （重定位后 ``sigma_m`` 的实测方差），或 mapper 的匹配内点率。
QUALITY_PLACEHOLDER_NOTE = ("当前无逐帧定位质量指标：navmesh.sigma_m 是 NavConfig."
                            "dr_sigma_m 常量（DR 标定），非实测质量；先用 state + "
                            "pose_age 覆盖，quality 阈值留字段占位")


def decide_localization(state, pose_age_s=None, *, state_reason=None,
                        pose_stale_s: float = DEFAULT_POSE_STALE_S,
                        quality=None, quality_max=None) -> dict:
    """定位安全门的**唯一**判定（与 wp、nav mode 完全无关）。

    ``state``：定位状态字符串。``None`` 表示**没有定位子系统**（导航未启动 /
    引导读取失败）—— 这种情况**不**触发停止：独立 VLA 不依赖 navmesh 也能跑，
    拿不到定位信息不等于「定位坏了」。

    ``state_reason``：定位侧给出的 reason（``pose_stale`` / ``not_relocalized``）。
    ``quality``：越高越差的质量量；``quality_max=None`` 时完全不参与判定。

    返回 ``{"ok": bool, "reason": str|None, "detail": {...}}``。
    reason 取值：``pose_stale`` / ``unlocalized`` / ``unknown`` /
    ``pose_age_missing`` / ``quality_over_threshold``；``None`` = 放行。
    """
    detail = {
        "state": None if state is None else str(state),
        "state_reason": None if state_reason is None else str(state_reason),
        "pose_age_s": None if pose_age_s is None else float(pose_age_s),
        "pose_stale_s": float(pose_stale_s),
        "quality": quality,
        "quality_max": quality_max,
        "quality_note": QUALITY_PLACEHOLDER_NOTE,
    }
    if state is None:
        detail["applicable"] = False
        return {"ok": True, "reason": None, "detail": detail}
    detail["applicable"] = True

    try:
        s = str(state).strip().lower()
    except Exception:  # noqa: BLE001
        s = "unknown"
    try:
        age = None if pose_age_s is None else float(pose_age_s)
    except (TypeError, ValueError):
        age = None
    try:
        stale_s = float(pose_stale_s)
    except (TypeError, ValueError):
        stale_s = DEFAULT_POSE_STALE_S

    issues = []
    # 1) 位姿过期：最具体、最可操作，优先报它（即使同时 state=unknown）。
    if age is not None and age > stale_s:
        issues.append("pose_stale")
    elif str(state_reason or "").strip().lower() == "pose_stale":
        issues.append("pose_stale")
    # 2) 未定位 / 未知：fail-closed。
    if s == "unlocalized":
        issues.append("unlocalized")
    elif s not in ("localized",) and "pose_stale" not in issues:
        issues.append("unknown")
    # 3) 声称已定位却没有位姿时间戳：口径矛盾，按过期处理（用更明确的 reason）。
    if s == "localized" and age is None:
        issues.append("pose_age_missing")
    # 4) 质量阈值：当前 quality_max 恒为 None，不参与；接真实指标后再开。
    if quality_max is not None and quality is not None:
        try:
            if float(quality) > float(quality_max):
                issues.append("quality_over_threshold")
        except (TypeError, ValueError):
            pass

    reason = issues[0] if issues else None
    detail["issues"] = issues
    return {"ok": not issues, "reason": reason, "detail": detail}



def from_session_mode(nav_state) -> int:
    """NavSession.mode（字符串）→ 停止归属用的 ``nav_state``，**不写记忆卡**。

    未知按 follow 而不是 stop：导航状态字符串漂移（新状态名）时，
    宁可让模型按「正常跟随」跑，也不要凭空造出一个停车条件。
    """
    try:
        s = str(nav_state or "").strip().lower()
    except Exception:  # noqa: BLE001
        return MODE_FOLLOW
    return NAV_STATE_TO_MODE.get(s, MODE_FOLLOW)
