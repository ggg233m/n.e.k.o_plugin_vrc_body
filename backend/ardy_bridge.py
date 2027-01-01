"""Loopback bridge from H:\\AI\\NVidia motion-service (/pcvr/step) to BodyScheduler.

Implements the ``IdleFrameSource`` protocol with:
  - Non-blocking background lookahead chunk prefetching (2.0 s @ 20 Hz chunks,
    resampled continuously at 60 Hz via SLERP in ``latest_frame()``).
  - Automatic locomotion/idle English prompt compilation & stratified HMD
    stabilization driven by live OnlineNavigator / VRChat OSC motion state.
  - Explicit LLM motion prompt overrides with urgent chunk cutover & 300 ms
    smoothstep crossfade.
  - ``CompositeIdleSource`` wrapping ARDY (primary) + VmcIdleRelay (fallback)
    with seamless crossfade on connect/disconnect.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import random
import re
import threading
import time
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

from .config import BodyProfile, SafetyConfig
from .model import FrameState, neutral_frame
from .motion import quat_slerp, smoothstep
from .ardy_footwork import (
    InPlaceStop, StanceAlignment, plan_in_place_stop, plan_inplace_stop_joint_targets,
    plan_recenter_targets, plan_stance_alignment, quat_yaw_rad as _quat_yaw_rad, sole_flat, sole_height,
)
from .ardy_retarget import (
    _NAVIGATION_SETTLE_MAX_RADIUS_M,
    CORE27_NEUTRAL_JOINTS,
    ArdyRetargeter,
    assess_chunk_health,
    repair_idle_wrists,
    compute_local_root_velocities,
    crossfade_frames,
    rotate_frame_yaw,
    sample_chunk_at,
    sample_velocity_at,
)


DEFAULT_ARDY_PROMPT = "A person stands calmly."
_RECENTER_PROMPT = "A person takes a small careful step backward and settles calmly."
_RECENTER_TRIGGER_M = 0.16
_RECENTER_MAX_STEP_M = 0.32
_RECENTER_MAX_ATTEMPTS = 4
_RECENTER_COOLDOWN_S = 0.8
# 活人待机微动作池（Living Idle）：静止站立后按情绪自然穿插 1 段（2 s），
# 全为 ARDY Core40 表现自然柔和、不跑位不深蹲的站立律动，播完无缝接回平静待机。
MOOD_LIVING_IDLE_PROMPTS: dict[str, tuple[str, ...]] = {
    "curious": (
        "A person looks around the room curiously with relaxed posture.",
        "A person gently tilts their head from side to side while inspecting the view ahead.",
        "A person stands upright with hands lightly behind their back, looks curiously ahead, then relaxes their arms to their sides.",
        "A person shifts weight onto one foot and turns their head smoothly to glance left and right.",
        "A person folds their hands lightly in front of their waist, looking curiously ahead.",
        "A person shifts their weight lightly from one foot to the other while looking around curiously.",
    ),
    "excited": (
        "A person sways playfully from side to side with upbeat relaxed posture.",
        "A person claps their hands lightly twice in front of their chest and relaxes happily.",
        "A person lifts both hands cheerfully near shoulder height and bounces softly in place.",
        "A person shifts their weight lightly between feet while gesturing expressively with one hand.",
        "A person looks around the room curiously with lively relaxed posture.",
    ),
    "relaxed": (
        "A person stretches both arms gently upward and relaxes back into a comfortable stance.",
        "A person puts hands lightly behind their back, sways gently in place, and lets their arms relax to their sides.",
        "A person rests hands loosely on their hips and looks forward comfortably.",
        "A person rolls their shoulders softly and lets their arms relax at their sides.",
        "A person shifts their weight gently from one foot to the other while standing relaxed.",
        "A person takes a slow relaxed breath, lifts their chest slightly, and drops their shoulders calmly.",
        "A person gently tilts their head and adjusts their posture calmly.",
    ),
    "sociable": (
        "A person raises their right hand in a warm gentle wave and lowers it smoothly.",
        "A person nods warmly twice with hands loosely folded in front of their waist.",
        "A person gestures gently with an open hand while standing upright attentively.",
        "A person shifts weight warmly to one side and tilts their head attentively.",
    ),
    "cautious": (
        "A person glances carefully left and right while keeping arms balanced at their sides.",
        "A person folds their arms lightly across their waist, looks ahead thoughtfully, and relaxes.",
        "A person shifts their footing slightly in place and looks around cautiously.",
    ),
}
LIVING_IDLE_PROMPTS: tuple[str, ...] = tuple(
    dict.fromkeys(p for group in MOOD_LIVING_IDLE_PROMPTS.values() for p in group)
)
WALK_STYLE_PROMPTS: dict[str, tuple[str, ...]] = {
    "curious": (
        "A person walks forward upright and naturally, swinging their arms gently.",
        "A person walks forward upright and steadily, swinging their arms naturally.",
    ),
    "excited": (
        "A person walks forward briskly with lively posture, swinging their arms naturally.",
        "A person walks forward eagerly with light springy steps, swinging their arms.",
    ),
    "relaxed": (
        "A person strolls forward leisurely, swinging their arms gently at their sides.",
        "A person walks forward at an easy relaxed pace, swinging their arms gently.",
    ),
    "sociable": (
        "A person walks forward warmly and naturally, swinging their arms gently.",
    ),
    "cautious": (
        "A person walks forward carefully at a steady balanced pace, swinging their arms lightly.",
    ),
}
WALK_STYLE_STAGE_PROMPTS: dict[str, dict[str, str]] = {
    "A person walks forward upright and naturally, swinging their arms gently.": {
        "curve_left": "A person walks around a left bend upright and naturally, swinging their arms gently.",
        "curve_right": "A person walks around a right bend upright and naturally, swinging their arms gently.",
        "goal_approach": "A person slows smoothly to a natural upright stop at the destination and settles calmly.",
    },
    "A person walks forward upright and steadily, swinging their arms naturally.": {
        "curve_left": "A person walks around a left bend upright and steadily, swinging their arms naturally.",
        "curve_right": "A person walks around a right bend upright and steadily, swinging their arms naturally.",
        "goal_approach": "A person slows steadily to a calm stop at the destination and settles upright.",
    },
    "A person walks forward briskly with lively posture, swinging their arms naturally.": {
        "curve_left": "A person walks around a left bend briskly with lively posture, swinging their arms naturally.",
        "curve_right": "A person walks around a right bend briskly with lively posture, swinging their arms naturally.",
        "goal_approach": "A person slows from lively steps to a buoyant balanced stop and settles upright.",
    },
    "A person walks forward eagerly with light springy steps, swinging their arms.": {
        "curve_left": "A person walks around a left bend eagerly with light springy steps, swinging their arms.",
        "curve_right": "A person walks around a right bend eagerly with light springy steps, swinging their arms.",
        "goal_approach": "A person slows lightly from springy steps to a bright tidy stop and settles upright.",
    },
    "A person strolls forward leisurely, swinging their arms gently at their sides.": {
        "curve_left": "A person strolls around a left bend at an easy leisurely pace, swinging their arms gently.",
        "curve_right": "A person strolls around a right bend at an easy leisurely pace, swinging their arms gently.",
        "goal_approach": "A person slows from a leisurely stroll to a relaxed stop and settles their weight.",
    },
    "A person walks forward at an easy relaxed pace, swinging their arms gently.": {
        "curve_left": "A person walks around a left bend at an easy relaxed pace, swinging their arms gently.",
        "curve_right": "A person walks around a right bend at an easy relaxed pace, swinging their arms gently.",
        "goal_approach": "A person slows at an easy relaxed pace to a gentle stop and settles their weight.",
    },
    "A person walks forward warmly and naturally, swinging their arms gently.": {
        "curve_left": "A person walks around a left bend warmly and naturally, swinging their arms gently.",
        "curve_right": "A person walks around a right bend warmly and naturally, swinging their arms gently.",
        "goal_approach": "A person slows warmly and naturally to a friendly calm stop and settles upright.",
    },
    "A person walks forward carefully at a steady balanced pace, swinging their arms lightly.": {
        "curve_left": "A person walks around a left bend carefully at a steady balanced pace, swinging their arms lightly.",
        "curve_right": "A person walks around a right bend carefully at a steady balanced pace, swinging their arms lightly.",
        "goal_approach": "A person slows carefully at a steady balanced pace to a measured stop and stands upright.",
    },
}


def compose_walk_stage_prompt(base_walk_prompt: str, stage: str) -> str:
    """按当前阶段（straight / curve_left / curve_right / goal_approach）合成兼容风格提示词。

    避免弯道与到达分支整句覆盖此前选中的行走风格；未识别或平和默认风格保留自然走路表达。
    """
    if stage == "straight":
        return base_walk_prompt
    stage_map = WALK_STYLE_STAGE_PROMPTS.get(base_walk_prompt)
    if stage_map is not None and stage in stage_map:
        return stage_map[stage]
    if stage == "goal_approach":
        return "A person walks forward smoothly to the destination, slows down naturally with a stopping step, and stands calmly upright."
    if stage == "curve_left":
        return "A person walks forward naturally, swinging their arms gently while curving smoothly to the left."
    if stage == "curve_right":
        return "A person walks forward naturally, swinging their arms gently while curving smoothly to the right."
    return base_walk_prompt
_CANONICAL_HIP_Y = float(neutral_frame().devices["hip"].position[1])
_LOW_HIP_RISE_MAX_CHAIN = 2
_OPEN_HAND_KEYWORDS = ("wave", "waving", "clap", "clapping", "high five", "high-five", "salute", "open hand", "palm", "jumping jack")
_FIST_HAND_KEYWORDS = ("box", "punch", "fist", "jab", "uppercut", "martial", "karate", "kung fu", "kick", "fight", "flex")

# ARDY Core40 仅驱动 27 个身体骨架关节，没有面部 blendshape。
# 剥离对全身骨架无意义还会稀释文本向量注意力的纯面部修饰（如 "and smile" / "blink and ..."），
# 若整条提示词仅包含面部表情则返回 (None, "facial_only_prompt")，避免浪费一次 GPU 推理。
_FACIAL_MODIFIER_RE = re.compile(
    r"\b(?:"
    r"with\s+(?:a\s+)?(?:(?:warm|gentle|soft|bright|shy|sweet|slight|happy|playful|big|small|little|cute|friendly|kind|softly|sly|wry|smug|curious|confused|blank|puzzled|amused)\s+)*"
    r"(?:smile|grin|smirk|wink|blush|pout|frown|expression|look|gaze|stare)"
    r"|(?:while\s+)?(?:smiling|blinking|winking|blushing|pouting|frowning|grinning|smirking|giggling|squinting)"
    r"(?:\s+(?:warmly|gently|softly|brightly|shyly|sweetly|slightly|happily|playfully|cutely|lightly|briefly|curiously|confusedly))*"
    r")\b",
    re.IGNORECASE,
)
_SCREEN_PHRASE_RE = re.compile(
    r"\b(?:at|to|toward|towards|on)\s+(?:the\s+)?(?:computer\s+|monitor\s+)?screen\b",
    re.IGNORECASE,
)
_FACIAL_ADVERBS = frozenset({
    "warmly", "gently", "softly", "brightly", "shyly", "sweetly", "slightly",
    "happily", "playfully", "cutely", "lightly", "quickly", "slowly", "briefly",
    "curiously", "confusedly", "blankly", "once", "twice", "again",
    "a", "the", "with", "while", "then", "also", "very", "so", "really",
    "in", "at", "to", "on", "of", "for", "confusion", "surprise", "amusement",
    "warm", "gentle", "soft", "bright", "shy", "sweet", "slight", "happy",
    "playful", "big", "small", "little", "cute", "friendly", "kind", "wry",
    "smug", "curious", "confused", "eyes", "face", "forward", "ahead",
})
_FACIAL_VERBS = frozenset({
    "smile", "smiles", "smiling",
    "blink", "blinks", "blinking",
    "wink", "winks", "winking",
    "blush", "blushes", "blushing",
    "pout", "pouts", "pouting",
    "frown", "frowns", "frowning",
    "grin", "grins", "grinning",
    "smirk", "smirks", "smirking",
    "giggle", "giggles", "giggling",
    "squint", "squints", "squinting",
    "glare", "glares", "glaring",
    "stare", "stares", "staring",
})
_BODY_ACTION_HINTS = frozenset({
    "head", "neck", "hand", "hands", "arm", "arms", "shoulder", "shoulders",
    "elbow", "wrist", "hip", "hips", "waist", "torso", "chest", "back",
    "body", "knee", "knees", "leg", "legs", "foot", "feet", "cheek", "chin",
    "wave", "waves", "waving", "nod", "nods", "nodding", "shake", "shakes",
    "tilt", "tilts", "tilting", "turn", "turns", "turning", "spin", "spins",
    "spinning", "jump", "jumps", "jumping", "hop", "hops", "hopping",
    "bow", "bows", "bowing", "shrug", "shrugs", "shrugging", "clap", "claps",
    "clapping", "point", "points", "pointing", "raise", "raises", "raising",
    "lift", "lifts", "lifting", "stretch", "stretches", "stretching",
    "lean", "leans", "leaning", "step", "steps", "stepping", "walk", "walks",
    "bend", "bends", "bending", "crouch", "squat", "sit", "stand", "straighten",
    "cross", "put", "place", "rest", "reach", "scratch", "tap", "hug", "dance",
    "sway", "wobble", "hold", "peer", "look", "looks", "looking",
})
_FACIAL_ONLY_PHRASES = frozenset({
    "close eyes", "closes eyes", "closing eyes",
    "open eyes", "opens eyes", "opening eyes",
    "widen eyes", "widens eyes",
    "raise eyebrows", "raises eyebrows",
    "furrow brow", "furrows brow",
})


def _is_facial_only_clause(clause: str) -> bool:
    cleaned = re.sub(r"[^a-zA-Z\s]", " ", clause).lower()
    words = [w for w in cleaned.split() if w]
    if not words:
        return True
    joined = " ".join(words)
    if joined in _FACIAL_ONLY_PHRASES:
        return True
    if words[0] in _FACIAL_VERBS and not any(w in _BODY_ACTION_HINTS for w in words[1:]):
        return True
    meaningful = [w for w in words if w not in _FACIAL_ADVERBS]
    if not meaningful:
        return True
    return all(w in _FACIAL_VERBS for w in meaningful)


def sanitize_inline_motion_prompt(prompt: str) -> tuple[str | None, str | None]:
    """轻量清洗内联 ``[m: ...]`` 英文动作提示词中的纯面部修饰词与出戏屏幕词。

    原则：绝不强行改写或自动造句。若原句不含纯面部/屏幕词，原样保留全部标点与语序；
    仅在存在纯面部修饰或纯面部子句时精准剥离，若整条仅剩面部动作则返回
    ``(None, "facial_only_prompt")``。
    """
    text = " ".join(str(prompt or "").replace("\x00", "").split()).strip()
    if not text:
        return None, "empty_prompt"
    stripped = _FACIAL_MODIFIER_RE.sub(" ", text)
    stripped = _SCREEN_PHRASE_RE.sub(" forward", stripped)
    stripped = re.sub(r"\s+([,.;:!?])", r"\1", stripped)
    stripped = " ".join(stripped.split()).strip()
    if not stripped:
        return None, "facial_only_prompt"

    # 若原句不含任何纯面部子句，直接原样返回（保留原始逗号、then、句号等完整英语语法）。
    raw_clauses = re.split(r"\s*(?:,|\band\b|\bthen\b)\s*", stripped, flags=re.IGNORECASE)
    non_empty_clauses = [c.strip(" ,.;:!?") for c in raw_clauses if c.strip(" ,.;:!?")]
    if not non_empty_clauses:
        return None, "facial_only_prompt"
    facial_flags = [_is_facial_only_clause(c) for c in non_empty_clauses]
    if not any(facial_flags):
        return stripped[:320], None
    if all(facial_flags):
        return None, "facial_only_prompt"

    kept = [" ".join(c.split()) for c, is_facial in zip(non_empty_clauses, facial_flags) if not is_facial]
    effective = " and ".join(kept)[:320].strip()
    if not effective:
        return None, "facial_only_prompt"
    return effective, None


def _prompt_hand_pose(prompt: str) -> str:
    low = (prompt or "").lower()
    if any(kw in low for kw in _FIST_HAND_KEYWORDS):
        return "fist"
    if any(kw in low for kw in _OPEN_HAND_KEYWORDS):
        return "open"
    return "relaxed"


def _prompt_wants_open_hands(prompt: str) -> bool:
    return _prompt_hand_pose(prompt) == "open"


@dataclass(frozen=True)
class ArdyRuntimeSettings:
    """Runtime settings for ArdyMotionBridge (mirrors config.ArdyMotionConfig)."""

    enabled: bool = False
    service_url: str = "http://127.0.0.1:2346"
    timeout_s: float = 3.0
    hmd_stabilize: bool = True
    crossfade_ms: int = 300
    seamless_seam_ms: int = 80
    # 行走起步/急停立即切入时的短融合时长（ms）：配合双段实时动态融合（旧段继续播放不冻成雕塑），
    # 用 100 ms 干脆切入真实神经步态，消灭起步滑步与急停收脚延迟。
    locomotion_crossfade_ms: int = 100
    reanchor_crossfade_ms: int = 800
    switch_history_frames: int = 4
    # 显式动作切换（如挥手->拍手->拳击）上限 12 帧（0.60 s），运行中按实测推理耗时 EMA 动态收敛到
    # 约 5-9 帧（0.25-0.45 s）的任意精确帧（取消 %4 凑整），既更快响应又稳定赶在分支帧前无缝接力。
    branch_lead_frames: int = 12
    locomotion_branch_lead_frames: int = 4
    # 默认关闭周期性定时冷重置（0=禁用）：对齐原生 4 帧短历史 + free_2.0 待机后已无长时漂移累积；
    # 实测 reset_history=True 首窗落入 core_warmup.py 的 force_eager 路径会阻塞 ~1058 ms（超过 0.9 s 预取窗），
    # 改为仅在健康看门狗（assess_chunk_health）或起身防卡死触发时按需重置，彻底消灭每 20 s 一次的 1 秒卡顿。
    max_idle_chain: int = 0
    max_moving_chain: int = 0
    # 预取提前窗保持 0.90 s：服务端已具备 4 段 _recent_chunks 环形分支缓存，提早预取不会造成
    # 分支失配，同时能在 LAS2 偶发 500 ms 抖动下彻底杜绝播完断粮冻结。
    prefetch_lead_s: float = 0.90
    stale_after_s: float = 1.50
    default_prompt: str = DEFAULT_ARDY_PROMPT
    living_idle: bool = True
    living_idle_interval_s: float = 5.5
    # P2 对照实验开关（默认关）：仅在开阔、已对正、非起步非收步的直路上整段关闭 waypoint_heading。
    relax_open_straight_heading: bool = False


@dataclass(frozen=True)
class MotionContext:
    """Live locomotion & navigation snapshot fed into ARDY conditioning."""

    v_fwd_mps: float = 0.0
    v_right_mps: float = 0.0
    yaw_rate_rps: float = 0.0
    nav_mode: str = "idle"  # walking | turning | following | holding | idle
    mood: str = ""  # curious | excited | relaxed | sociable | cautious | content | ""
    navigation: bool = False  # 仅导航发起的走位及其减速阶段
    path_target: Mapping[str, Any] | None = None  # NavMesh 未来 2 s 真实局部路径与目标点快照
    # 调度器把当前输出整体送回追踪原点所需的输入局部系位移（追踪米）及其枢轴分量，仅供主动回中步态。
    recenter_offset_local_xz: tuple[float, float] = (0.0, 0.0)
    recenter_pivot_local_xz: tuple[float, float] = (0.0, 0.0)
    # 原地转向剩余目标角误差（度），用于在临近对准时抑制冗余的续转预取，腾出 GPU 秒切 walking。
    turn_remaining_deg: float | None = None


@dataclass
class _MotionChunk:
    seq: int
    prompt: str
    stabilize_mode: str
    fps: float
    frames: list[FrameState]
    started_at: float | None = None
    regime: str = "idle"
    explicit: bool = False
    reanchored: bool = False
    seamless_seam: bool = False
    fast_cutover: bool = False
    cutover_at_elapsed_s: float | None = None
    frame_anchors: list[tuple[float, tuple[float, float]]] | None = None
    root_vels: list[tuple[float, float]] | None = None
    target_speed_mps: float = 0.0
    start_offset_s: float = 0.0
    is_braking: bool = False
    is_stop_settle: bool = False
    navigation: bool = False  # 行走来源，或尚在继承导航落脚位置的后续段
    path_chase: bool = False  # True = 由真实 NavMesh 稀疏路点追目标生成（帧同步偏航过户）
    recenter: bool = False  # 到达后由原生路点/关节约束生成的小幅回中步态
    goal_approach: bool = False  # True = 本段已自带目标点前自然减速与站稳落脚
    goal_arrive_s: float | None = None  # goal_approach 段真正落稳站立的起始时刻（秒）
    goal_xy_m: tuple[float, float] | None = None  # 导航世界终点坐标，用于区分同目标地图刷新与新目标改道
    chase_turn_deg: float = 0.0  # 生成该 path_chase 段时计划的净转向角（度），供几何改道门限对比
    turn_sign: float = 0.0  # 原地转身段期望方向（+1 左转 / -1 右转 / 0 非转身），拦截反向骨盆回弹
    goal_id: int = 0
    path_id: int = 0
    local_ego_active: bool = False
    drive_revoked: bool = False  # 已结束目标的片段仍可收脚，但不再提供新目标的根速度和转角。
    revoked_resumable_goal_id: int = 0  # 同目标瞬态避障/转身接管打断时记录原 goal_id，短窗解除可 0 ms 续播
    inherited_heading: float | None = None
    is_rising: bool = False
    is_living_idle: bool = False
    travel_generation: int | None = None
    stop_span_s: float = 0.065
    stop_prompt: str | None = None
    prompt_generation: int | None = None
    gesture_hit: bool = False
    tail_start: tuple[float, float] | None = None
    tail_delay: float = 0.0
    yaw_handoff_rad: float = 0.0
    foot_contacts: tuple[tuple[float, float, float, float], ...] | None = None
    contacts_reliable: bool = False
    contacts_degrade_reason: str | None = None
    waypoint_heading: bool = True
    landing: tuple[InPlaceStop, float] | None = None
    stance: StanceAlignment | None = None
    min_settle_offset_s: float = 0.0

    @property
    def duration_s(self) -> float:
        if len(self.frames) <= 1:
            return 0.0
        return (len(self.frames) - 1) / max(1.0, self.fps)

    def ease_idle_tail(self, now: float) -> None:
        """无可接续段时平滑放慢最后半秒，全身同相且不倒放，最多借用 550 ms。"""
        if self.started_at is None or self.explicit or self.regime != "idle" or self.travel_generation is not None:
            return
        if self.tail_start is None:
            remaining = self.duration_s - (now - self.started_at)
            if not 0 < remaining <= .55:
                return
            self.tail_start = (now, remaining)
        start, span = self.tail_start
        # 速度由 1 线性降至 0，实际播放时间为 2*span；所有消费者共用修正后的时钟。
        elapsed = min(2 * span, max(0., now - start))
        delay = elapsed * elapsed / (4 * span)
        self.started_at += delay - self.tail_delay
        self.tail_delay = delay

    def ease_turning_tail(self, now: float) -> None:
        """原地转身末段尚未接到下一段（如连环重试或退转等待 walking 推理）时，平滑延展最后 0.55 s 避免 buf=0 单腿冻帧。"""
        if self.started_at is None or self.explicit or self.regime != "turning" or self.travel_generation is not None:
            return
        if self.tail_start is None:
            remaining = self.duration_s - (now - self.started_at)
            if not 0 < remaining <= .55:
                return
            self.tail_start = (now, remaining)
        start, span = self.tail_start
        elapsed = min(2 * span, max(0., now - start))
        delay = elapsed * elapsed / (4 * span)
        self.started_at += delay - self.tail_delay
        self.tail_delay = delay


def compile_motion_directive(
    ctx: MotionContext,
    *,
    explicit_prompt: str | None = None,
    default_prompt: str = DEFAULT_ARDY_PROMPT,
) -> tuple[str, str, str]:
    """Compile live motion state + optional explicit prompt into (prompt, stabilize_mode, regime)."""
    speed = math.hypot(float(ctx.v_fwd_mps), float(ctx.v_right_mps))
    yaw_abs = abs(float(ctx.yaw_rate_rps))
    moving = speed >= 0.25
    turning = (not moving) and yaw_abs >= 0.30

    if moving:
        regime = "walking"
        stab = "walking"
    elif turning:
        regime = "turning"
        stab = "turning"
    else:
        regime = "idle"
        stab = "idle"

    if explicit_prompt and explicit_prompt.strip():
        prompt = explicit_prompt.strip()
        if regime == "idle":
            stab = "expressive"
        return prompt, stab, regime

    if abs(ctx.v_right_mps) >= 0.35 and abs(ctx.v_right_mps) > abs(ctx.v_fwd_mps) * 1.15:
        if abs(ctx.v_right_mps) >= 1.5:
            if ctx.v_right_mps > 0.0:
                return "A person shuffles quickly sideways to the right with athletic steps.", "walking", "walking"
            return "A person shuffles quickly sideways to the left with athletic steps.", "walking", "walking"
        if ctx.v_right_mps > 0.0:
            return "A person sidesteps to the right with balanced arms.", "walking", "walking"
        return "A person sidesteps to the left with balanced arms.", "walking", "walking"
    if ctx.v_fwd_mps <= -0.25 and abs(ctx.v_fwd_mps) >= abs(ctx.v_right_mps):
        if ctx.v_fwd_mps <= -1.8:
            return "A person jogs backward briskly.", "walking", "walking"
        return "A person walks backward carefully.", "walking", "walking"
    if moving:
        # 1.85 m/s 对应 1.50 m 角色经 1/0.8314 补偿后的 ARDY 源骨架 ~2.22 m/s（真实人体走→慢跑切换线），
        # 避免 >2.0 m/s 源速仍用 walks 提示词强撑劈叉步。
        if speed >= 1.85:
            return "A person jogs forward steadily.", "walking", "walking"
        return "A person walks forward naturally, swinging their arms gently.", "walking", "walking"
    if turning:
        # 原地转身走纯文本 free + cfg_text=2.0（对齐网页演示），避免 Root2D 钉死原地位置并强扭朝向
        # 导致骨盆相对支撑脚拧转 90-116°；使用简洁 AMASS 原生句式（实测 6/6 左右均稳步转身 60-73°+#2 130-149°）。
        if ctx.yaw_rate_rps > 0.0:
            return "A person turns around to the left.", "turning", "turning"
        return "A person turns around to the right.", "turning", "turning"
    return (default_prompt or DEFAULT_ARDY_PROMPT), "idle", "idle"


def _same_walking_prompt_tier(prompt_a: str, prompt_b: str) -> bool:
    """判断两条行走提示词是否同向（避免随机行走风味句式或弯道/收步阶段变体触发多余切段/起步双发）。"""
    def _is_forward_like(p: str) -> bool:
        low = p.lower()
        return (
            "forward" in low
            or "around a left bend" in low
            or "around a right bend" in low
            or "slows" in low
            or "strolls" in low
        )

    return (
        (_is_forward_like(prompt_a) and _is_forward_like(prompt_b))
        or ("backward" in prompt_a and "backward" in prompt_b)
        or ("sidesteps to the right" in prompt_a and "sidesteps to the right" in prompt_b)
        or ("sidesteps to the left" in prompt_a and "sidesteps to the left" in prompt_b)
        or ("sideways to the right" in prompt_a and "sideways to the right" in prompt_b)
        or ("sideways to the left" in prompt_a and "sideways to the left" in prompt_b)
    )


def _plan_speculative_turn_exit(
    cur: _MotionChunk | None,
    cur_elapsed_s: float,
    ctx: MotionContext,
) -> tuple[int, float, dict[str, Any]] | None:
    """原地转身即将跨过 22° 退出阈值（预计 0.15..0.65 s 内对正）时，利用空闲 GPU 投机预取下一段 walking。

    返回 ``(branch_frame, exit_elapsed_s, rotated_path_target)``；不满足安全或时机条件返回 ``None``。
    """
    if (
        cur is None
        or cur.regime != "turning"
        or cur.explicit
        or cur.drive_revoked
        or cur.started_at is None
        or cur.seq <= 0
        or not cur.frame_anchors
    ):
        return None
    if not ctx.navigation or ctx.turn_remaining_deg is None:
        return None
    rem_deg = float(ctx.turn_remaining_deg)
    if not (20.0 < rem_deg <= 55.0) or abs(float(ctx.yaw_rate_rps)) < 0.25:
        return None
    pt = ctx.path_target
    if not isinstance(pt, Mapping):
        return None
    raw_pts = pt.get("points_local")
    if not raw_pts or len(raw_pts) < 2:
        return None
    rem_m = float(pt.get("remaining_m") or 0.0)
    if rem_m < 0.35:
        return None
    clr = pt.get("clearance_m")
    if isinstance(clr, (list, tuple)) and len(clr) >= 1 and float(clr[0]) < 0.85:
        return None

    fps = max(1.0, float(cur.fps))
    want_sgn = 1.0 if float(ctx.yaw_rate_rps) > 0.0 else -1.0
    h0 = _sample_anchor_yaw(cur.frame_anchors, cur_elapsed_s, fps)
    need_deg = max(4.0, rem_deg - 20.0)
    start_idx = max(1, int(math.floor(cur_elapsed_s * fps)) + 1)
    exit_idx: int | None = None
    delta_at_exit = 0.0
    for i in range(start_idx, len(cur.frame_anchors)):
        h_i = float(cur.frame_anchors[i][0])
        dy = ((h_i - h0 + math.pi) % (2.0 * math.pi)) - math.pi
        if math.degrees(dy) * want_sgn >= need_deg:
            exit_idx = i
            delta_at_exit = dy
            break
    if exit_idx is None:
        return None
    exit_t = float(exit_idx) / fps
    lead_s = exit_t - cur_elapsed_s
    if not (0.15 <= lead_s <= 0.65):
        return None

    c_d, s_d = math.cos(delta_at_exit), math.sin(delta_at_exit)
    rot_pts: list[tuple[float, float]] = []
    for item in raw_pts:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            f_v, r_v = float(item[0]), float(item[1])
            if math.isfinite(f_v) and math.isfinite(r_v):
                rot_pts.append((f_v * c_d - r_v * s_d, f_v * s_d + r_v * c_d))
    if len(rot_pts) < 2:
        return None
    rot_goal: tuple[float, float] | None = None
    gl = pt.get("goal_local")
    if isinstance(gl, (list, tuple)) and len(gl) >= 2:
        gf, gr = float(gl[0]), float(gl[1])
        if math.isfinite(gf) and math.isfinite(gr):
            rot_goal = (gf * c_d - gr * s_d, gf * s_d + gr * c_d)
    rot_err = float(pt.get("lookahead_err_rad") or 0.0) - delta_at_exit
    rot_err = ((rot_err + math.pi) % (2.0 * math.pi)) - math.pi
    rotated_pt = dict(pt)
    rotated_pt["points_local"] = tuple(rot_pts)
    rotated_pt["goal_local"] = rot_goal
    rotated_pt["lookahead_err_rad"] = rot_err
    rotated_pt["turning_in_place"] = False
    branch_frame = min(len(cur.frames), max(1, exit_idx + 1))
    return branch_frame, exit_t, rotated_pt


def project_path_target_for_branch(
    path_target: Mapping[str, Any],
    chunk: _MotionChunk,
    cur_elapsed_s: float,
    cutover_elapsed_s: float,
    *,
    approved_vel_scale: float = 1.0,
    approved_yaw_scale: float = 1.0,
) -> tuple[dict[str, Any], float | None]:
    """将当前时刻机体系 ``path_target`` 精确前推到分支/续接时刻 ``cutover_elapsed_s`` 的预测机体坐标系。

    消除行走中生成下一段（尤其是 ``goal_approach``）时因 GPU 推理前瞻窗（0.35-0.95 s）继续前行
    而产生的 0.40-0.60 m 过冲偏差；同时返回分支时刻的预测线速度 ``v_at_cut_mps``。
    支持传入控制器实际批准的速度/偏航缩放因子，不按被限幅前的未批准步幅过度前推，也不积累欠走距离。
    """
    if chunk.drive_revoked:
        # 收脚姿势仍在播放，已撤销的位移和偏航不能扣到新目标的预算里。
        return dict(path_target), 0.0
    dt_lead = max(0.0, float(cutover_elapsed_s) - float(cur_elapsed_s))
    if dt_lead <= 0.04 or not chunk.root_vels:
        return dict(path_target), None

    v_scale = max(0.0, min(1.0, float(approved_vel_scale)))
    y_scale = max(0.0, min(1.0, float(approved_yaw_scale)))
    fps = max(1.0, float(chunk.fps))
    n_steps = max(1, int(math.ceil(dt_lead * fps)))
    dt_step = dt_lead / n_steps
    use_yaw = bool(chunk.path_chase and chunk.frame_anchors)
    h0 = _sample_anchor_yaw(chunk.frame_anchors, cur_elapsed_s, fps) if use_yaw else 0.0
    lead_f = 0.0
    lead_r = 0.0
    lead_arc = 0.0
    for i in range(n_steps):
        t_mid = min(chunk.duration_s, max(0.0, cur_elapsed_s + (i + 0.5) * dt_step))
        vf_m, vr_m = sample_velocity_at(chunk.root_vels, t_mid, fps=fps)
        vf_m *= v_scale
        vr_m *= v_scale
        if use_yaw:
            h_m = _sample_anchor_yaw(chunk.frame_anchors, t_mid, fps)
            dy_m = (((h_m - h0 + math.pi) % (2.0 * math.pi)) - math.pi) * y_scale
        else:
            dy_m = 0.0
        c_m, s_m = math.cos(dy_m), math.sin(dy_m)
        lead_f += (vf_m * c_m + vr_m * s_m) * dt_step
        lead_r += (-vf_m * s_m + vr_m * c_m) * dt_step
        lead_arc += math.hypot(vf_m, vr_m) * dt_step

    if use_yaw:
        h_cut = _sample_anchor_yaw(chunk.frame_anchors, min(chunk.duration_s, cutover_elapsed_s), fps)
        lead_dyaw = (((h_cut - h0 + math.pi) % (2.0 * math.pi)) - math.pi) * y_scale
    else:
        lead_dyaw = 0.0
    vf_cut, vr_cut = sample_velocity_at(chunk.root_vels, min(chunk.duration_s, cutover_elapsed_s), fps=fps)
    v_cut = math.hypot(vf_cut * v_scale, vr_cut * v_scale)

    raw_pts = path_target.get("points_local")
    if not raw_pts or len(raw_pts) < 2:
        return dict(path_target), v_cut
    pts: list[tuple[float, float]] = []
    for item in raw_pts:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            f_v, r_v = float(item[0]), float(item[1])
            if math.isfinite(f_v) and math.isfinite(r_v):
                pts.append((f_v, r_v))
    if len(pts) < 2:
        return dict(path_target), v_cut

    cum_s: list[float] = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum_s.append(cum_s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    poly_len = cum_s[-1]
    if poly_len <= 1e-6:
        return dict(path_target), v_cut

    # 在 [0, min(poly_len, lead_arc + 0.35)] 范围内沿折线单调投影预测落点，防止折返弯道跨段误跳
    s_search_max = min(poly_len, lead_arc + 0.35)
    best_s = min(poly_len, lead_arc)
    best_d2 = float("inf")
    for i in range(len(pts) - 1):
        seg_s0 = cum_s[i]
        if seg_s0 > s_search_max + 1e-9:
            break
        seg_len = cum_s[i + 1] - seg_s0
        if seg_len <= 1e-9:
            continue
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dx, dy = bx - ax, by - ay
        u_max = min(1.0, max(0.0, (s_search_max - seg_s0) / seg_len))
        u = ((lead_f - ax) * dx + (lead_r - ay) * dy) / (seg_len * seg_len)
        u = max(0.0, min(u_max, u))
        px, py = ax + dx * u, ay + dy * u
        d2 = (lead_f - px) ** 2 + (lead_r - py) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_s = seg_s0 + u * seg_len

    c_d, s_d = math.cos(lead_dyaw), math.sin(lead_dyaw)

    def _to_cut(f_v: float, r_v: float) -> tuple[float, float]:
        ef = f_v - lead_f
        er = r_v - lead_r
        return (ef * c_d - er * s_d, ef * s_d + er * c_d)

    def _pt_at_s(s_val: float) -> tuple[float, float]:
        sc = max(0.0, min(poly_len, s_val))
        for i in range(len(pts) - 1):
            if sc <= cum_s[i + 1] + 1e-9 or i == len(pts) - 2:
                span = cum_s[i + 1] - cum_s[i]
                u = 0.0 if span <= 1e-9 else max(0.0, min(1.0, (sc - cum_s[i]) / span))
                return (
                    pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u,
                    pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u,
                )
        return pts[-1]

    new_pts: list[tuple[float, float]] = [(0.0, 0.0)]
    p0_cut = _to_cut(*_pt_at_s(best_s))
    lat_cut = abs(p0_cut[1])
    rem_cut = max(0.0, poly_len - best_s)
    if lat_cut > 0.10 and rem_cut > 0.85:
        rejoin_b = max(0.20, min(1.35, rem_cut - 0.30, 2.4 * lat_cut))
    else:
        rejoin_b = 0.20
    s_first = min(poly_len, best_s + rejoin_b)
    if s_first < poly_len - 1e-6:
        p_first = _to_cut(*_pt_at_s(s_first))
        if s_first > best_s + 0.40 and p_first[0] > 0.30:
            p_after = _to_cut(*_pt_at_s(min(poly_len, s_first + 0.25)))
            tdx, tdy = p_after[0] - p_first[0], p_after[1] - p_first[1]
            tn = math.hypot(tdx, tdy)
            if tn > 1e-4:
                chord = math.hypot(p_first[0], p_first[1])
                m0_x, m0_y = chord, 0.0
                m1_x, m1_y = (tdx / tn) * chord, (tdy / tn) * chord
                n_seg = max(2, int(round(chord / 0.20)))
                for k in range(1, n_seg):
                    u = k / n_seg
                    u2 = u * u
                    u3 = u2 * u
                    h10 = u3 - 2.0 * u2 + u
                    h01 = -2.0 * u3 + 3.0 * u2
                    h11 = u3 - u2
                    hx = h10 * m0_x + h01 * p_first[0] + h11 * m1_x
                    hy = h10 * m0_y + h01 * p_first[1] + h11 * m1_y
                    if math.hypot(hx - new_pts[-1][0], hy - new_pts[-1][1]) >= 0.04:
                        new_pts.append((float(hx), float(hy)))
        if math.hypot(p_first[0] - new_pts[-1][0], p_first[1] - new_pts[-1][1]) >= 0.04:
            new_pts.append(p_first)
    for i in range(1, len(pts) - 1):
        if cum_s[i] > s_first + 0.04:
            pt_t = _to_cut(*pts[i])
            if math.hypot(pt_t[0] - new_pts[-1][0], pt_t[1] - new_pts[-1][1]) >= 0.04:
                new_pts.append(pt_t)
    end_t = _to_cut(*pts[-1])
    if len(new_pts) == 1 or math.hypot(end_t[0] - new_pts[-1][0], end_t[1] - new_pts[-1][1]) >= 0.02:
        new_pts.append(end_t)

    new_poly_len = sum(
        math.hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(new_pts, new_pts[1:])
    )
    reaches_goal = bool(path_target.get("reaches_goal"))
    orig_rem = float(path_target.get("remaining_m") or poly_len)
    extra_beyond = max(0.0, orig_rem - poly_len)
    new_rem = new_poly_len if reaches_goal else (new_poly_len + extra_beyond)

    out = dict(path_target)
    out["points_local"] = tuple(new_pts)
    out["remaining_m"] = float(new_rem)
    gl = path_target.get("goal_local")
    if isinstance(gl, (list, tuple)) and len(gl) >= 2:
        out["goal_local"] = _to_cut(float(gl[0]), float(gl[1]))
    return out, v_cut


def build_chase_waypoints_local(
    path_target: Mapping[str, Any] | None,
    *,
    stride_scale: float = 1.0,
    cur_speed_mps: float = 0.0,
    is_starting: bool = False,
    allow_short_stop: bool = False,
    fps: float = 20.0,
    frames: int = 40,
) -> tuple[list[dict[str, Any]], bool, float, float, float]:
    """把 NavMesh 未来局部折线编译为 ARDY 源骨架尺度的稀疏 2D 路点列表。

    返回 ``(waypoints_local, reaches_goal_in_chunk, peak_speed_mps, net_turn_deg, max_lat_m)``：
    - 巡航段每 8 帧（0.40 s）给 1 个沿真实弯道采样的稀疏 2D 点（不钉朝向，让 ARDY 自由协调转身倾身）；
    - 起步段用 0.36 s smoothstep 加速斜坡，消除起步滑步；
    - 终点进入 2.0 s 视野时按舒适制动能带 ``v <= sqrt(2 * a_brake * d_rem)`` 自动收速，
      在 ``arrive_frame`` 前留出自然收步自由窗，再把真实终点钉在 ``arrive_frame`` 与段末站稳锚点上。
    """
    if not isinstance(path_target, Mapping):
        return [], False, 0.0, 0.0, 0.0
    raw_pts = path_target.get("points_local")
    if not raw_pts or len(raw_pts) < 2:
        return [], False, 0.0, 0.0, 0.0
    pts: list[tuple[float, float]] = []
    for item in raw_pts:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        f_val, r_val = float(item[0]), float(item[1])
        if math.isfinite(f_val) and math.isfinite(r_val):
            pts.append((f_val, r_val))
    if len(pts) < 2:
        return [], False, 0.0, 0.0, 0.0

    cum_s: list[float] = [0.0]
    seg_dirs: list[float] = []
    for a, b in zip(pts, pts[1:]):
        df = b[0] - a[0]
        dr = b[1] - a[1]
        d = math.hypot(df, dr)
        cum_s.append(cum_s[-1] + d)
        seg_dirs.append(math.atan2(-dr, df) if d > 1e-6 else 0.0)
    poly_len = cum_s[-1]
    remaining_m = max(poly_len, float(path_target.get("remaining_m") or poly_len))
    reaches_goal_in_poly = bool(path_target.get("reaches_goal"))
    eff_stride_scale = max(0.35, min(1.80, float(stride_scale)))
    if poly_len < 0.25 or remaining_m < 0.25:
        if allow_short_stop and reaches_goal_in_poly and not is_starting:
            # 预测分支点已非常贴近终点（<0.25 m）：直接生成原位收步停稳锚点，绝不退回全速直行冲过终点。
            inv_scale_s = 1.0 / eff_stride_scale
            last_idx_s = max(8, int(frames)) - 1
            arrive_s = min(10, max(6, int(round(max(0.4, float(cur_speed_mps)) * 6.0))))
            stop_f = max(0.0, min(0.25, pts[-1][0])) * inv_scale_s
            stop_r = max(-0.20, min(0.20, pts[-1][1])) * inv_scale_s
            mid_s = (arrive_s + last_idx_s) // 2
            wps_s = [
                {"frame": int(idx_s), "forward": round(stop_f, 4), "right": round(stop_r, 4), "heading_delta": 0.0}
                for idx_s in sorted({arrive_s, mid_s, last_idx_s})
            ]
            return wps_s, True, max(0.3, float(cur_speed_mps)), 0.0, abs(pts[-1][1])
        return [], False, 0.0, 0.0, 0.0

    def _sample_poly(s: float) -> tuple[float, float, float]:
        s_clamped = max(0.0, min(poly_len, s))
        for i in range(len(seg_dirs)):
            if s_clamped <= cum_s[i + 1] + 1e-9 or i == len(seg_dirs) - 1:
                span = cum_s[i + 1] - cum_s[i]
                u = 0.0 if span <= 1e-9 else max(0.0, min(1.0, (s_clamped - cum_s[i]) / span))
                f_out = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u
                r_out = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u
                return f_out, r_out, seg_dirs[i]
        return pts[-1][0], pts[-1][1], seg_dirs[-1]

    def _smooth_dir(s: float) -> float:
        a_f, a_r, d_s = _sample_poly(max(0.0, s - 0.15))
        b_f, b_r, _ = _sample_poly(min(poly_len, s + 0.55))
        df_c, dr_c = b_f - a_f, b_r - a_r
        if math.hypot(df_c, dr_c) > 0.08:
            return math.atan2(-dr_c, df_c)
        return d_s

    safe_fps = max(1.0, float(fps))
    dt = 1.0 / safe_fps
    n_frames = max(8, int(frames))
    # 巡航目标速同时受 ARDY 源骨架自然步速上限（<=1.65 m/s * eff_stride_scale）约束，
    # 确保矮小头像（world_scale≈0.755 -> eff_stride_scale≈0.628 -> ~1.04 m/s 世界速）保持原生走路步态而非硬撑慢跑。
    v_cruise = max(0.75, min(2.20, float(path_target.get("cruise_speed_mps") or 1.35)))
    v_cruise = min(v_cruise, max(0.75, 1.65 * eff_stride_scale))
    # 巡航抵近用舒适减速加速度（0.66 m/s²）配合末段 0.42 m 线性柔化，在跨越 0.30 m 容差前把尾速压低到 ~0.52 m/s；
    # 静止短途起步抵近（is_starting=True）保持 0.72 m/s² 确保 1.15 m 短距仍能在 2 s 单段内落稳。
    a_brake = 0.72 if is_starting else 0.66
    # 起步 0.65 s 柔和斜坡：避免 0.36 s 内把静止角色拉到满速导致首步 -8..12 cm 深蹲冲刺跨步。
    ramp_s = 0.65 if is_starting else 0.12
    v_prev = 0.0 if is_starting else max(0.0, min(2.4, float(cur_speed_mps)))
    s_cur = 0.0
    s_traj: list[float] = []
    h_traj: list[float] = []
    h_uni_traj: list[float] = []
    pos_traj: list[tuple[float, float]] = []
    f_uni, r_uni = 0.0, 0.0
    h_prev = 0.0
    h_uni_prev = 0.0
    # 过弯角速上限对齐 PathFollower.max_turn_rate=65°/s（仍远低于 95°/s 防甩头红线），
    # 配合进弯前 1.45 m 提前降速将转弯半径减半，让 50°–85° 中大弯直接弧线走过不急停原地转。
    base_max_yaw_step = math.radians(65.0) * dt
    v_peak = 0.0
    arrive_frame: int | None = None

    for k in range(n_frames):
        t_k = (k + 1) * dt
        _, _, dir_now = _sample_poly(s_cur)
        _, _, dir_ahead = _sample_poly(min(poly_len, s_cur + 0.80))
        _, _, dir_far = _sample_poly(min(poly_len, s_cur + 1.45))
        turn_ahead = abs(((dir_ahead - dir_now + math.pi) % (2.0 * math.pi)) - math.pi)
        turn_far = abs(((dir_far - dir_now + math.pi) % (2.0 * math.pi)) - math.pi)
        # 利用已知未来 1.45 m 折线提前降速入弯，避免满速冲进弯心后被迫触发 >50° 急停原地转。
        eff_turn = max(turn_ahead, 0.85 * turn_far, abs(dir_now) if s_cur < 0.40 else 0.0)
        curve_factor = 1.0 - 0.50 * min(1.0, eff_turn / math.radians(75.0))
        v_cap = max(min(0.50, v_cruise), v_cruise * curve_factor)
        if reaches_goal_in_poly:
            d_rem = max(0.0, poly_len - s_cur)
            v_brake = math.sqrt(2.0 * a_brake * d_rem)
            if not is_starting and d_rem <= 0.42:
                v_brake = min(v_brake, 0.18 + 1.15 * d_rem)
            v_cap = min(v_cap, v_brake)
        if is_starting and t_k < ramp_s:
            u = t_k / ramp_s
            v_k = v_cap * (u * u * (3.0 - 2.0 * u))
        else:
            v_k = max(v_prev - 2.0 * dt, min(v_prev + 2.2 * dt, v_cap))
        v_k = max(0.0, v_k)
        s_cur = min(poly_len, s_cur + v_k * dt)
        s_traj.append(s_cur)
        u_turn = min(1.0, t_k / 0.45)
        turn_ramp = 0.40 + 0.60 * (u_turn * u_turn * (3.0 - 2.0 * u_turn))
        max_yaw_step = base_max_yaw_step * turn_ramp

        # 1) 折线切向航向（仅在终点落入本段 reaches_goal_in_chunk 时使用）
        if reaches_goal_in_poly and arrive_frame is not None:
            h_k = h_prev
        else:
            des_dir = _smooth_dir(s_cur)
            dh = ((des_dir - h_prev + math.pi) % (2.0 * math.pi)) - math.pi
            h_k = h_prev + max(-max_yaw_step, min(max_yaw_step, dh))
            h_k = max(-math.pi + 0.05, min(math.pi - 0.05, h_k))

        # 2) 纯追踪独轮车前推（覆盖所有非终点到达的巡航段，包含 1.5–3.5 m 视野内的 frontier/goto）：
        #    位置严格沿平滑限速后的 h_uni 前进，彻底消灭“路点在侧方、朝向在前方”的螃蟹步矛盾。
        la_dist = max(0.55, 0.75 * max(0.60, v_k))
        s_la = s_cur + la_dist
        if s_la <= poly_len:
            la_f, la_r, _ = _sample_poly(s_la)
        elif reaches_goal_in_poly and math.hypot(pts[-1][0] - f_uni, pts[-1][1] - r_uni) > 0.35:
            la_f, la_r = pts[-1]
        else:
            ext_s = max(0.35, s_la - poly_len)
            end_d = seg_dirs[-1]
            la_f = pts[-1][0] + ext_s * math.cos(end_d)
            la_r = pts[-1][1] - ext_s * math.sin(end_d)
        df_la, dr_la = la_f - f_uni, la_r - r_uni
        des_uni = math.atan2(-dr_la, df_la) if math.hypot(df_la, dr_la) > 0.10 else _smooth_dir(s_cur)
        dh_u = ((des_uni - h_uni_prev + math.pi) % (2.0 * math.pi)) - math.pi
        h_uni = h_uni_prev + max(-max_yaw_step, min(max_yaw_step, dh_u))
        h_uni = max(-math.pi + 0.05, min(math.pi - 0.05, h_uni))
        f_uni += v_k * math.cos(h_uni) * dt
        r_uni += -v_k * math.sin(h_uni) * dt
        pos_traj.append((f_uni, r_uni))
        h_uni_traj.append(h_uni)
        h_uni_prev = h_uni

        h_traj.append(h_k)
        h_prev = h_k
        v_prev = v_k
        if v_k > v_peak:
            v_peak = v_k
        if reaches_goal_in_poly and arrive_frame is None and (poly_len - s_cur) <= 0.03:
            arrive_frame = k

    last_idx = n_frames - 1
    reaches_goal_in_chunk = bool(
        reaches_goal_in_poly and arrive_frame is not None and arrive_frame <= last_idx - 3
    )
    if reaches_goal_in_chunk and arrive_frame is not None:
        # 到达终点前留出 >= 6 帧（0.30 s）自由收步窗，再把真实终点钉在 arrive_frame 与段末锚点。
        indices: list[int] = [i for i in range(7, max(0, arrive_frame - 5), 8)]
        if arrive_frame not in indices:
            indices.append(arrive_frame)
        # 若到达后仍有 > 0.65 s 静止站立余量，中段补一个轻锚点防止 ARDY 站稳后游走。
        if last_idx - arrive_frame >= 14:
            mid_hold = (arrive_frame + last_idx) // 2
            if mid_hold not in indices:
                indices.append(mid_hold)
        if last_idx not in indices:
            indices.append(last_idx)
        indices = sorted(set(indices))
    else:
        # 实机 A/B 证明：直线起步去掉前 0.75 s 硬时间点 [7,15]、仅给远点 [23,39]，头部最低比从 0.918 升至 0.963（零起步下蹲）
        # 且峰角速降 30%；弯道则保留 5 点独轮车弧线（蟹步 0.13 vs 0.21、无过转）。
        straight_start_2pt = bool(
            is_starting
            and last_idx >= 31
            and abs(math.degrees(h_uni_traj[last_idx])) <= 10.0
            and max(abs(r) for _, r in pos_traj) <= 0.08
        )
        if straight_start_2pt:
            indices = [min(23, last_idx), last_idx]
        else:
            indices = list(range(min(7, last_idx), n_frames, 8))
            if indices[-1] != last_idx:
                indices.append(last_idx)

    inv_scale = 1.0 / eff_stride_scale
    waypoints_local: list[dict[str, Any]] = []
    max_lat_m = 0.0
    end_dir = 0.0
    for idx in indices:
        if reaches_goal_in_chunk and arrive_frame is not None and idx >= arrive_frame:
            fwd_w, right_w = pts[-1]
            d_ang = seg_dirs[-1]
            h_delta = h_traj[arrive_frame]
        elif not reaches_goal_in_chunk:
            fwd_w, right_w = pos_traj[idx]
            h_delta = h_uni_traj[idx]
            d_ang = h_delta
        else:
            fwd_w, right_w, d_ang = _sample_poly(s_traj[idx])
            h_delta = h_traj[idx]
        max_lat_m = max(max_lat_m, abs(right_w))
        end_dir = d_ang
        fwd_src = max(-7.5, min(7.5, fwd_w * inv_scale))
        right_src = max(-7.5, min(7.5, right_w * inv_scale))
        waypoints_local.append({
            "frame": int(idx),
            "forward": round(fwd_src, 4),
            "right": round(right_src, 4),
            "heading_delta": round(float(h_delta), 4),
        })

    # 综合终点切向与起终点弦角估计净转向角（度，左正右负）
    last_w = pts[-1] if reaches_goal_in_chunk else pos_traj[-1]
    chord_ang = math.atan2(-last_w[1], last_w[0]) if math.hypot(last_w[0], last_w[1]) > 0.20 else 0.0
    net_turn_deg = math.degrees(end_dir if abs(end_dir) >= abs(chord_ang) else chord_ang)
    return waypoints_local, reaches_goal_in_chunk, float(v_peak), float(net_turn_deg), float(max_lat_m)


def _path_target_local_metrics(
    path_target: Mapping[str, Any] | None,
) -> tuple[float, float, float, float, float | None]:
    """提取新 path_target 在局部前向 0.8 m / 1.5 m 处的偏航角（度）、横偏（米）及前方急弯距离。"""
    if not isinstance(path_target, Mapping):
        return 0.0, 0.0, 0.0, 0.0, None
    raw_pts = path_target.get("points_local")
    if not raw_pts or len(raw_pts) < 2:
        return 0.0, 0.0, 0.0, 0.0, None
    pts: list[tuple[float, float]] = []
    for item in raw_pts:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            f_v, r_v = float(item[0]), float(item[1])
            if math.isfinite(f_v) and math.isfinite(r_v):
                pts.append((f_v, r_v))
    if len(pts) < 2:
        return 0.0, 0.0, 0.0, 0.0, None

    def _at_dist(dist_m: float) -> tuple[float, float]:
        acc = 0.0
        for a, b in zip(pts, pts[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            if acc + seg >= dist_m and seg > 1e-6:
                u = (dist_m - acc) / seg
                return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u
            acc += seg
        return pts[-1]

    f08, r08 = _at_dist(0.80)
    f15, r15 = _at_dist(1.50)
    hdg08 = math.degrees(math.atan2(-r08, f08)) if math.hypot(f08, r08) > 0.12 else 0.0
    hdg15 = math.degrees(math.atan2(-r15, f15)) if math.hypot(f15, r15) > 0.12 else hdg08
    st_raw = path_target.get("sharp_turn_dist_m")
    st_dist = float(st_raw) if isinstance(st_raw, (int, float)) and math.isfinite(float(st_raw)) else None
    return hdg08, hdg15, abs(r08), abs(r15), st_dist


def _chunk_remaining_chord_angles_deg(
    chunk: _MotionChunk,
    elapsed_s: float,
) -> tuple[float, float]:
    """在当前播放时刻的体局部坐标系下，计算当前段剩余轨迹在 0.8 m / 1.5 m 处的弦偏角（度，左正右负）。

    与 ``_path_target_local_metrics`` 采用完全一致的「弧长处弦角」度量，避免把切向偏航角（约为弦角 2 倍）
    或时间窗口直接与路径距离弦角混比导致过弯误判偏移。
    """
    anchors = chunk.frame_anchors
    vels = chunk.root_vels
    safe_fps = max(1.0, float(chunk.fps))
    dt = 1.0 / safe_fps
    if anchors and vels and len(anchors) >= 2:
        n = min(len(anchors), len(vels))
        idx0 = max(0, min(n - 1, int(round(max(0.0, float(elapsed_s)) * safe_fps))))
        h0 = float(anchors[idx0][0])
        pts: list[tuple[float, float]] = [(0.0, 0.0)]
        f_acc = 0.0
        r_acc = 0.0
        s_acc = 0.0
        dh_prev = 0.0
        h_prev = h0
        for k in range(idx0 + 1, n):
            hk = float(anchors[k][0])
            step_h = ((hk - h_prev + math.pi) % (2.0 * math.pi)) - math.pi
            dh_cur = dh_prev + step_h
            dh_mid = 0.5 * (dh_prev + dh_cur)
            vf, vr = float(vels[k][0]), float(vels[k][1])
            df = (vf * math.cos(dh_mid) + vr * math.sin(dh_mid)) * dt
            dr = (-vf * math.sin(dh_mid) + vr * math.cos(dh_mid)) * dt
            seg = math.hypot(df, dr)
            f_acc += df
            r_acc += dr
            s_acc += seg
            pts.append((f_acc, r_acc))
            h_prev = hk
            dh_prev = dh_cur
        if s_acc >= 0.20:
            # 剩余弧长不足 1.5 m 时按当前剩余段平均曲率短程外推，避免段尾 0.9 s 时弦角被截短
            if s_acc < 1.50:
                kappa = max(-1.2, min(1.2, dh_prev / max(0.25, s_acc)))
                dh_ext = dh_prev
                while s_acc < 1.55:
                    ds = min(0.10, 1.55 - s_acc)
                    dh_mid = dh_ext + 0.5 * kappa * ds
                    f_acc += ds * math.cos(dh_mid)
                    r_acc += -ds * math.sin(dh_mid)
                    s_acc += ds
                    dh_ext += kappa * ds
                    pts.append((f_acc, r_acc))

            def _chord_at(dist_m: float) -> float:
                acc = 0.0
                for a, b in zip(pts, pts[1:]):
                    seg = math.hypot(b[0] - a[0], b[1] - a[1])
                    if acc + seg >= dist_m and seg > 1e-6:
                        u = (dist_m - acc) / seg
                        fx = a[0] + (b[0] - a[0]) * u
                        rx = a[1] + (b[1] - a[1]) * u
                        return math.degrees(math.atan2(-rx, fx)) if math.hypot(fx, rx) > 0.12 else 0.0
                    acc += seg
                fx, rx = pts[-1]
                return math.degrees(math.atan2(-rx, fx)) if math.hypot(fx, rx) > 0.12 else 0.0

            return _chord_at(0.80), _chord_at(1.50)
    # 兜底：无有效位移锚点时按圆弧弦角≈0.5×切向偏航角估计
    if anchors and len(anchors) >= 2:
        y08 = math.degrees(_yaw_span_rad(anchors, elapsed_s, min(chunk.duration_s, elapsed_s + 0.80), safe_fps))
        y15 = math.degrees(_yaw_span_rad(anchors, elapsed_s, min(chunk.duration_s, elapsed_s + 1.50), safe_fps))
        return 0.5 * y08, 0.5 * y15
    c15 = 0.5 * float(chunk.chase_turn_deg)
    return c15 * 0.53, c15


def _turning_onset_offset_s(
    frame_anchors: list[tuple[float, tuple[float, float]]] | None,
    yaw_rate_rps: float,
    fps: float,
    *,
    frames: list[FrameState] | None = None,
) -> float:
    """定位空闲起转首段中真实起转前 3 帧（0.15 s）的起播偏移，跳过 1.0-1.4 s 静态准备前摇。

    若整段 40 帧都在静态准备（净偏航 <4° 的晚启段），直接裁至末 10 帧（留 0.50 s 触发 #2 段立刻预取），
    避免傻等 1.9 s 触发 0.85 s 兜底平脚空转；但若前摇区间内双手正在自然放下/过渡（手部相对第 0 帧位移 >8 cm），
    绝不跳过模型的神经放手过渡，截断在手部刚开始移动之前。
    """
    safe_fps = max(1.0, float(fps))
    fallback = 2.0 / safe_fps
    if not frame_anchors or len(frame_anchors) < 12 or abs(float(yaw_rate_rps)) < 1e-4:
        return fallback
    sign = 1.0 if float(yaw_rate_rps) > 0.0 else -1.0
    acc = 0.0
    onset_idx: int | None = None
    max_abs_yaw = 0.0
    for i in range(1, len(frame_anchors)):
        step = ((float(frame_anchors[i][0]) - float(frame_anchors[i - 1][0]) + math.pi) % (2.0 * math.pi)) - math.pi
        acc += step
        max_abs_yaw = max(max_abs_yaw, abs(acc))
        if acc * sign >= math.radians(4.0):
            onset_idx = i
            break
    if onset_idx is None:
        # 仅对真实“整段未起转”的晚启段裁至末 10 帧；若完全零噪声合成段（max_abs_yaw < 1e-4）保留 2/fps 兼容单测。
        if max_abs_yaw >= math.radians(0.2):
            trim_idx = max(2, len(frame_anchors) - 10)
        else:
            return fallback
    else:
        trim_idx = max(2, min(len(frame_anchors) - 10, onset_idx - 3))
    if frames and len(frames) > trim_idx > 0:
        f0 = frames[0]
        for i in range(1, trim_idx + 1):
            fi = frames[i]
            hand_disp = max(
                math.dist(fi.devices["left_controller"].position, f0.devices["left_controller"].position),
                math.dist(fi.devices["right_controller"].position, f0.devices["right_controller"].position),
            )
            if hand_disp > 0.08:
                trim_idx = max(0, i - 1)
                break
    return float(trim_idx) / safe_fps


def _sample_anchor_yaw(
    anchors: list[tuple[float, tuple[float, float]]],
    t_s: float,
    fps: float,
) -> float:
    """在离散 frame_anchors 上连续线性插值解卷绕后的 align_theta（rad）。"""
    n = len(anchors)
    if n == 0:
        return 0.0
    if n == 1:
        return float(anchors[0][0])
    pos = max(0.0, min(float(n - 1), float(t_s) * max(1.0, float(fps))))
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    a0 = float(anchors[lo][0])
    a1 = float(anchors[hi][0])
    diff = ((a1 - a0 + math.pi) % (2.0 * math.pi)) - math.pi
    return a0 + diff * frac


def _yaw_span_rad(
    anchors: list[tuple[float, tuple[float, float]]],
    t0: float,
    t1: float,
    fps: float,
) -> float:
    """精确积分 ``[t0, t1]`` 内 frame_anchors 的解卷绕偏航增量（rad，支持跨 pi 边界）。"""
    if not anchors or len(anchors) < 2 or t1 <= t0:
        return 0.0
    safe_fps = max(1.0, float(fps))
    max_t = float(len(anchors) - 1) / safe_fps
    a = max(0.0, min(max_t, float(t0)))
    b = max(0.0, min(max_t, float(t1)))
    if b <= a + 1e-6:
        return 0.0
    # 沿离散帧界分段累加，避免大步长直接做 wrap 把 >pi 的转向折反
    dt = 1.0 / safe_fps
    cur_t = a
    cur_y = _sample_anchor_yaw(anchors, cur_t, safe_fps)
    total = 0.0
    while cur_t < b - 1e-6:
        nxt_t = min(b, cur_t + dt)
        nxt_y = _sample_anchor_yaw(anchors, nxt_t, safe_fps)
        total += ((nxt_y - cur_y + math.pi) % (2.0 * math.pi)) - math.pi
        cur_t = nxt_t
        cur_y = nxt_y
    return total


def _stationary_prompt(prompt: str) -> str:
    """只保留明确的并行动作，避免把走路指令或否定句重新送进收步段。"""
    base = "A person gently gathers their feet and shifts their weight in place"
    text = prompt.lower()
    if re.search(r"\b(?:not|never|without|avoid|don't|doesn't|no)\b", text):
        return base + "."
    # 手别只在手势子句内查找，避免把“向左走”误作“用左手指”。
    action = re.search(r"\b(waves?|waving|points?|pointing|claps?|clapping|applauds?|applauding)\b", text)
    if action:
        verb = action[0]
        if verb.startswith(("clap", "applaud")):
            return f"{base} while clapping their hands."
        clause = re.split(r"[,.;]|\b(?:while|then|and)\b", text[action.end():], maxsplit=1)[0]
        side = re.search(r"\b(left|right|both) (?:hands?|arms?|index fingers?)\b", clause)
        hand = "one hand"
        if side:
            hand = "both hands" if side[1] == "both" else f"their {side[1]} hand"
        if verb.startswith("wav"):
            return f"A person keeps waving {hand} while coming to a gentle stop in place."
        direction = re.search(r"\b(?:to (?:the )?(?:left|right)|ahead|forward|upwards?|downwards?|up|down)\b", clause)
        where = " " + direction[0] if direction else ""
        return f"{base} while pointing{where} with {hand}."
    if _gesture_target(text) == "overhead":
        return f"{base} while raising both hands overhead."
    return base + "."


def _walk_gesture_velocity(prompt: str, target: str | None) -> tuple[float, float] | None:
    """只为明确的同步直线步行给出源骨架速度，转身、分段表演和带目的地的路线沿用原生成方式。"""
    if target not in ("wave_left", "wave_right", "clap", "point_forward_left", "point_forward_right"):
        return None
    text = " ".join(prompt.lower().strip(" .!").split())
    parts = re.split(r"\s+(?:while|and)\s+", text)
    if len(parts) != 2 or re.search(r"\b(?:then|before|after|stops?|turns?|turning|instead|avoids?)\b", text):
        return None
    for walk, hand in (parts, parts[::-1]):
        # 不能从“伸左手”推断向左走，也不能把连续动作中的其他描述丢掉。
        if not re.fullmatch(
            r"(?:a person )?(?:(?:waves?|waving) (?:with )?(?:(?:their|the) )?(?:left|right) hand"
            r"(?: beside their head)?|(?:claps?|clapping)(?: their hands)?|applauds?|applauding"
            r"|(?:points?|pointing) (?:ahead|forward) with (?:(?:their|the) )?(?:left|right) hand)", hand
        ):
            continue
        if not re.fullmatch(
            r"(?:a person )?(?:(?:slowly )?(?:walks?|walking)(?: slowly)?|takes? (?:two |two confident |a few )?steps?)"
            r"(?: (?:forwards?|backwards?|to the left|to the right))?"
            r"(?: slowly| at a steady pace| for two steps)?", walk
        ):
            continue
        speed = .62 if "slowly" in walk or "two " in walk else .90
        if "to the left" in walk or "to the right" in walk:
            return 0., -.55 if "left" in walk else .55
        return (-min(speed, .62) if "backward" in walk else speed), 0.
    return None


def _validate_foot_contacts(
    raw_contacts: Any, n_frames: int
) -> tuple[tuple[tuple[float, float, float, float], ...] | None, bool, str | None]:
    """校验 Core27 脚部接触标记 ``(T, 4)``（左跟、左趾、右跟、右趾）；缺失或异常时不假定双脚已着地。"""
    if raw_contacts is None:
        return None, False, "foot_contacts_missing"
    try:
        rows_raw = list(raw_contacts)
    except TypeError:
        return None, False, "foot_contacts_invalid"
    if len(rows_raw) != int(n_frames):
        return None, False, "foot_contacts_invalid"
    out: list[tuple[float, float, float, float]] = []
    for row in rows_raw:
        try:
            vals = tuple(float(v) for v in row)
        except (TypeError, ValueError):
            return None, False, "foot_contacts_invalid"
        if len(vals) != 4 or not all(math.isfinite(v) for v in vals):
            return None, False, "foot_contacts_invalid"
        out.append((vals[0], vals[1], vals[2], vals[3]))
    return tuple(out), True, None


def _stop_span(chunk: _MotionChunk, elapsed: float, model: ArdyRetargeter | None = None) -> float:
    """结合已有帧与可靠脚部接触信息，寻找摆动脚最早落稳时机（上限 0.22 s，绝不追到下一步）。"""
    fps = max(1.0, float(chunk.fps))
    n = len(chunk.frames)
    if n < 2:
        return 0.065
    idx0 = min(n - 1, max(0, int(round(elapsed * fps))))
    start = max(0, math.ceil((elapsed + 0.065) * fps))
    end = min(n, math.floor((elapsed + 0.22) * fps) + 1)

    if chunk.contacts_reliable and chunk.foot_contacts is not None and len(chunk.foot_contacts) == n:
        c = chunk.foot_contacts
        left_air0 = max(c[idx0][0], c[idx0][1]) < 0.5
        right_air0 = max(c[idx0][2], c[idx0][3]) < 0.5
        if left_air0 ^ right_air0:
            for i in range(max(idx0 + 1, start), end):
                l_on = max(c[i][0], c[i][1]) >= 0.5
                r_on = max(c[i][2], c[i][3]) >= 0.5
                if l_on and r_on:
                    return max(0.065, min(0.22, i / fps - elapsed))

    model = model or ArdyRetargeter()

    def height(i: int) -> float:
        return max(sole_height(chunk.frames[i], key, model) for key in ("left_foot", "right_foot"))

    if end > start + 1:
        best = min(range(start, end), key=height)
        if height(start) - height(best) > 0.015:
            return max(0.065, min(0.22, best / fps - elapsed))
    return 0.065


def _sample_chunk_speed_mps(chunk: _MotionChunk | None, elapsed: float) -> float:
    """返回动作段在 ``elapsed`` 时刻的水平根速度幅值（m/s）。"""
    if chunk is None or not chunk.root_vels:
        return 0.0
    vf, vr = sample_velocity_at(chunk.root_vels, max(0.0, float(elapsed)), fps=chunk.fps)
    return math.hypot(vf, vr)


def _sample_chunk_peak_speed_mps(
    chunk: _MotionChunk | None,
    start_elapsed: float,
    *,
    horizon_s: float = 0.60,
) -> float:
    """返回 ``[start_elapsed, start_elapsed + horizon_s]`` 内的峰值水平根速度（m/s），避免踩中步态瞬时低谷误判停稳。"""
    if chunk is None or not chunk.root_vels:
        return 0.0
    t0 = max(0.0, float(start_elapsed))
    t1 = min(float(chunk.duration_s), t0 + max(0.0, float(horizon_s)))
    peak = _sample_chunk_speed_mps(chunk, t0)
    t = t0 + 0.05
    while t <= t1 + 1e-6:
        spd = _sample_chunk_speed_mps(chunk, min(t1, t))
        if spd > peak:
            peak = spd
        t += 0.05
    return peak


def _settled_idle_start_offset_s(
    chunk: _MotionChunk,
    model: ArdyRetargeter | None = None,
    *,
    min_offset_s: float = 0.0,
) -> float:
    """对于软取消原地收脚后新生成的站定段，跳过前半段因旧行走历史残留的冗余刹车步（<= 55% 段长），
    直接从双脚已平放且根速度 <= 0.14 m/s 的平静站立帧起播，避免重复拖脚与头部摆动。"""
    n = len(chunk.frames)
    if n < 8:
        return 0.0
    fps = max(1.0, float(chunk.fps))
    max_k = min(n - 6, int(round(0.55 * n)))
    model = model or ArdyRetargeter()
    if max_k <= 0:
        return 0.0

    def _frame_calm(i: int) -> bool:
        if chunk.root_vels and i < len(chunk.root_vels):
            vf, vr = chunk.root_vels[i]
            if math.hypot(vf, vr) > 0.14:
                return False
        f0 = chunk.frames[i]
        f1 = chunk.frames[min(n - 1, i + 1)]
        lf0, rf0 = f0.devices["left_foot"].position, f0.devices["right_foot"].position
        lf1, rf1 = f1.devices["left_foot"].position, f1.devices["right_foot"].position
        hip0, hip1 = f0.devices["hip"].position, f1.devices["hip"].position
        # 允许站稳后自然的 4–5 cm 轻微脚跟高度差，重点要求双脚水平/竖直均已停稳且骨盆不再前冲回拉
        if abs(lf0[1] - rf0[1]) > 0.065 or not sole_flat(f0, model):
            return False
        if abs(lf1[1] - lf0[1]) > 0.012 or abs(rf1[1] - rf0[1]) > 0.012:
            return False
        if math.hypot(lf1[0] - lf0[0], lf1[2] - lf0[2]) > 0.012:
            return False
        if math.hypot(rf1[0] - rf0[0], rf1[2] - rf0[2]) > 0.012:
            return False
        if math.hypot(hip1[0] - hip0[0], hip1[2] - hip0[2]) > 0.015:
            return False
        return True

    min_k = min(max_k, max(0, int(round(max(0.0, float(min_offset_s)) * fps))))
    if min_k == 0:
        # 第 0 帧本身就已连续 3 帧站稳时无需裁剪
        if _frame_calm(0) and _frame_calm(1) and _frame_calm(2):
            return 0.0
        start_scan = 1
    else:
        start_scan = min_k
    for k in range(start_scan, max_k + 1):
        if _frame_calm(k) and _frame_calm(k + 1) and _frame_calm(k + 2):
            return k / fps
    return (min_k / fps) if min_k > 0 else 0.0


def _plan_hard_stop_footdown(
    chunk: _MotionChunk,
    brake_started_at: float,
    brake_elapsed: float,
    *,
    pin_support_feet: bool = False,
    model: ArdyRetargeter | None = None,
    displayed: FrameState | None = None,
) -> tuple[Any, ...] | None:
    """检查急停/原地收步制动段：
    - ``pin_support_feet=False``（瞬态硬急停）：保留原 65 ms 制动进度并为悬空摆动脚规划 <=0.18 s 原地落脚；
    - ``pin_support_feet=True``（软取消/停步摇杆已归零）：先围绕支撑脚接触点放平，
      摆动脚落地后才允许前一只支撑脚收回。
    """
    if not chunk.frames:
        return None
    model = model or ArdyRetargeter()
    degrade_reason = None if chunk.contacts_reliable else (chunk.contacts_degrade_reason or "foot_contacts_missing")

    if pin_support_feet:
        start_frame = displayed or sample_chunk_at(chunk.frames, max(0.0, brake_elapsed), fps=chunk.fps)
        contacts = None
        if chunk.contacts_reliable and chunk.foot_contacts:
            idx = round(brake_elapsed * max(1.0, chunk.fps))
            contacts = chunk.foot_contacts[min(len(chunk.foot_contacts) - 1, max(0, idx))]
        stop = plan_in_place_stop(start_frame, model, contacts)
        # 保留制动计划前六项供硬停与诊断共用。收脚后的站姿在真实接触点上衔接。
        support = stop.support
        pinned = ((support.name, support.start[0], support.start[2]),)
        return (stop.swing.name, stop.swing.start[1], stop.swing.end[1], brake_started_at,
                stop.duration_s, degrade_reason, pinned, stop)

    end_el = min(chunk.duration_s, brake_elapsed + chunk.stop_span_s)
    end_frame = sample_chunk_at(chunk.frames, end_el, fps=chunk.fps)
    ly = sole_height(end_frame, "left_foot", model)
    ry = sole_height(end_frame, "right_foot", model)
    diff_y = abs(ly - ry)
    lf_py = float(end_frame.devices["left_foot"].position[1])
    rf_py = float(end_frame.devices["right_foot"].position[1])
    tracker_diff_y = abs(lf_py - rf_py)
    swing_dev: str | None = None
    support_y = min(ly, ry)
    # 可靠接触信息优先（尊重双脚支撑台阶/踮脚）；若单脚接触明确指出另一脚离地，
    # 即使脚尖下垂使最低点 sole_height 略低，只要追踪器高度仍高出支撑脚 >3.5 cm 同样判定为摆动脚滚平落稳。
    if chunk.contacts_reliable and chunk.foot_contacts is not None:
        idx_e = min(len(chunk.foot_contacts) - 1, max(0, int(round(end_el * max(1.0, float(chunk.fps))))))
        c = chunk.foot_contacts[idx_e]
        l_on = max(c[0], c[1]) >= 0.5
        r_on = max(c[2], c[3]) >= 0.5
        if (not l_on) and r_on and ((ly - ry) > 0.020 or (lf_py - rf_py) > 0.035):
            swing_dev = "left_foot"
            support_y = ry
        elif (not r_on) and l_on and ((ry - ly) > 0.020 or (rf_py - lf_py) > 0.035):
            swing_dev = "right_foot"
            support_y = ly
        elif (not l_on) and (not r_on) and (diff_y > 0.025 or tracker_diff_y > 0.045):
            swing_dev = "left_foot" if (ly > ry if diff_y > 0.010 else lf_py > rf_py) else "right_foot"
            support_y = ry if swing_dev == "left_foot" else ly
    elif diff_y > 0.025:
        swing_dev = "left_foot" if ly > ry else "right_foot"
        support_y = min(ly, ry)
    elif tracker_diff_y > 0.045:
        swing_dev = "left_foot" if lf_py > rf_py else "right_foot"
        support_y = ry if swing_dev == "left_foot" else ly
    if swing_dev is None:
        return None
    swing_y = ly if swing_dev == "left_foot" else ry
    return (swing_dev, swing_y, support_y, brake_started_at, 0.18, degrade_reason, (), None)


def _apply_hard_stop_footdown(
    frame: FrameState,
    plan: tuple[Any, ...],
    now: float,
    model: ArdyRetargeter | None = None,
) -> FrameState:
    """在原地急停/软取消等待推理期间，锁定支撑脚接触点并平滑收回摆动脚至平放站姿。"""
    swing_dev = plan[0]
    support_y = float(plan[2])
    start_t = float(plan[3])
    dur_s = float(plan[4])
    pin_feet: tuple[tuple[str, float, float], ...] = plan[6] if len(plan) >= 7 else ()
    gather_spec = plan[7] if len(plan) >= 8 else None
    u = smoothstep(max(0.0, min(1.0, (now - start_t) / max(0.05, dur_s))))
    need_swing = bool(swing_dev is not None and u > 1e-4)
    if not need_swing and not pin_feet and gather_spec is None:
        return frame
    out = frame.clone()
    if isinstance(gather_spec, InPlaceStop):
        gather_spec.apply(out, now - start_t)
        return out

    for dev_name, ax, az in pin_feet:
        if dev_name == swing_dev:
            continue
        p_dev = out.devices.get(dev_name)
        if p_dev is not None:
            _px, py, _pz = p_dev.position
            p_dev.position = (ax, py, az)
    if need_swing and swing_dev is not None:
        dev = out.devices.get(swing_dev)
        if dev is not None:
            # 先把踮脚/勾脚的摆动脚朝水平偏航滚平，再按平放后的鞋底差精确对齐支撑平面（含滚平后抬高防穿地），
            # 防止脚尖碰地而脚踝/追踪器仍悬高 +6.5 cm 停在半空。
            half_yaw = 0.5 * _quat_yaw_rad(dev.rotation)
            flat_rot = (0.0, math.sin(half_yaw), 0.0, math.cos(half_yaw))
            dev.rotation = quat_slerp(dev.rotation, flat_rot, u)
            px, py, pz = dev.position
            gap = sole_height(out, swing_dev, model or ArdyRetargeter()) - support_y
            if abs(gap) > 1e-6:
                dev.position = (px, py - gap * u, pz)
    return out


def _gesture_target(prompt: str) -> str | None:
    """只验收肯定、单义的动作，复合方向和否定句不做自动纠偏。"""
    text = prompt.lower()
    if re.search(r"\b(?:not|never|without|avoid|don't|doesn't|no)\b", text):
        return None
    if (re.search(r"\bboth (?:arms|hands)\b", text)
            and re.search(r"\b(?:overhead|above (?:the|their|her|his) head|over (?:the|their|her|his) head)\b", text)
            and not re.search(r"\b(?:starts?|begins?|lowers?) (?:with |from )?both\b", text)):
        return "overhead"
    if (re.search(r"\b(?:side ?steps?|steps? sideways|steps?) (?:to (?:the )?)?(?:right|left)\b", text)
            and not re.search(r"\b(?:waves?|waving|claps?|clapping|applauds?|applauding|points?|pointing)\b", text)):
        dirs = set(re.findall(r"\b(?:right|left)\b", text))
        if len(dirs) == 1 and not re.search(r"\b(?:turns?|spins?|back|forward|then)\b", text):
            return dirs.pop()
    wave = re.search(r"\b(?:waves?|waving)\b[^,.;]*?\b(left|right) hand\b", text)
    if wave and not re.search(r"\b(?:then|both|lowers?)\b", text):
        return "wave_" + wave[1]
    if not re.search(r"\bthen\b|\b(?:stops?|stopping|finishes?|finishing)\s+(?:clapping|pointing)\b", text):
        if re.search(r"\b(?:claps?|clapping|applauds?|applauding)\b", text):
            return "clap"
        point = re.search(r"\b(?:points?|pointing) (?:ahead|forward) with (?:their |the )?(left|right) hand\b", text)
        if point:
            return "point_forward_" + point[1]
    return None


def _wave_hit(side: str, frames: list[FrameState], scale: float) -> bool:
    """以骨盆局部横轴计量，排除全身平移和转身。要求抬手后至少一个完整往返。"""
    threshold = .055 * scale / .83
    low = high = None
    direction = 0
    for frame in frames:
        hand = frame.devices[side + "_controller"].position
        if hand[1] < frame.devices["hmd"].position[1] - .34 * scale / .83:
            low = high = None
            direction = 0
            continue
        hip = frame.devices["hip"]
        x, y, z, w = hip.rotation
        dx, dz = hand[0] - hip.position[0], hand[2] - hip.position[2]
        lateral = (1 - 2 * (y*y + z*z)) * dx + 2 * (x*z - y*w) * dz
        if low is None:
            low = high = lateral
        low, high = min(low, lateral), max(high, lateral)
        if direction == 0:
            if lateral - low >= threshold:
                direction = 1
            elif high - lateral >= threshold:
                direction = -1
        elif (direction == 1 and high - lateral >= threshold) or (
                direction == -1 and lateral - low >= threshold):
            return True
    return False


def _hand_forward(frame: FrameState, key: str) -> float:
    """在骨盆局部坐标下测量手柄前伸，消除角色转身和整体平移。"""
    hip = frame.devices["hip"]
    x, y, z, w = hip.rotation
    hand = frame.devices[key].position
    dx, dz = hand[0] - hip.position[0], hand[2] - hip.position[2]
    return -2 * (x*z + y*w) * dx - (1 - 2 * (x*x + y*y)) * dz


def _gesture_hit(target: str, frames: list[FrameState], pose: Mapping[str, Any], scale: float) -> bool:
    if target.startswith("wave_"):
        return _wave_hit(target[5:], frames, scale)
    if target == "clap":
        # 双手从分开到胸前靠拢再明显张开，排除双臂下垂、一直合掌微颤、单帧交叉以及直接垂臂放手。
        separated = False
        together = 0
        min_closed: float | None = None
        unit = scale / .83
        for frame in frames:
            d = frame.devices
            left, right = (d[s + "_controller"].position for s in ("left", "right"))
            gap = math.dist(left, right)
            in_front = (
                min(left[1], right[1]) > d["hip"].position[1] - .10 * unit
                and min(_hand_forward(frame, side + "_controller") for side in ("left", "right")) > .14 * unit
            )
            if together >= 2 and min_closed is not None and in_front and gap >= .13 * unit and (gap - min_closed) >= .065 * unit:
                return True
            if gap >= .16 * unit:
                separated, together, min_closed = True, 0, None
            elif separated and gap <= .12 * unit and in_front:
                together += 1
                min_closed = gap if min_closed is None else min(min_closed, gap)
            elif together < 2:
                together, min_closed = 0, None
        return False
    if target.startswith("point_forward_"):
        # 只验收指定手相对骨盆的持续前伸，无法由手柄位置判断食指弯曲。
        key = target.removeprefix("point_forward_") + "_controller"
        count = 0
        for frame in frames:
            hip = frame.devices["hip"]
            hand = frame.devices[key].position
            forward = _hand_forward(frame, key)
            count = count + 1 if forward >= .40 * scale / .83 and hand[1] > hip.position[1] else 0
            if count >= 3:
                return True
        return False
    if target == "overhead":
        # 要求双手同时越过头显，连续两帧才算，避免单帧尖峰误报。
        prev = False
        for frame in frames:
            d = frame.devices
            above = min(d[side + "_controller"].position[1] for side in ("left", "right")) > d["hmd"].position[1]
            if prev and above:
                return True
            prev = above
        return False
    roots = pose["root_positions"]
    headings = pose.get("root_heading")
    if headings is None or not len(headings):
        return False
    h = float(headings[0])
    sign = 1 if target == "right" else -1
    return any(sign * scale * (-(x-roots[0][0])*math.cos(h) + (z-roots[0][2])*math.sin(h)) >= .20
               for x, _, z in roots)


def _pose_drift_metrics(
    pose_dict: Mapping[str, Any],
    *,
    stride_scale: float,
    fps: float,
    inherited_origin: tuple[float, float] | None,
) -> tuple[float, float, float | None, float]:
    """计算候选动作段的 ``(span_m, tail_speed_mps, max_origin_r_m, hdg_delta_deg)``，用于拦截逃逸/反向/哑火种子。"""
    roots = pose_dict.get("root_positions")
    if roots is None:
        return 0.0, 0.0, None, 0.0
    try:
        if len(roots) < 2:
            return 0.0, 0.0, None, 0.0
        x0, z0 = float(roots[0][0]), float(roots[0][2])
        span_m = 0.0
        max_origin_r: float | None = 0.0 if inherited_origin is not None else None
        ox = float(inherited_origin[0]) if inherited_origin is not None else 0.0
        oz = float(inherited_origin[1]) if inherited_origin is not None else 0.0
        step_ds: list[float] = []
        px, pz = x0, z0
        for pt in roots:
            rx, rz = float(pt[0]), float(pt[2])
            d0 = math.hypot(rx - x0, rz - z0)
            if d0 > span_m:
                span_m = d0
            if max_origin_r is not None:
                do = math.hypot(rx - ox, rz - oz)
                if do > max_origin_r:
                    max_origin_r = do
            step_ds.append(math.hypot(rx - px, rz - pz))
            px, pz = rx, rz
        tail = step_ds[max(1, len(step_ds) - 8):]
        tail_speed_mps = (sum(tail) / len(tail)) * float(stride_scale) * max(1.0, float(fps)) if tail else 0.0
        hdg_delta_deg = 0.0
        hdgs = pose_dict.get("root_heading")
        if hdgs is not None and len(hdgs) >= 2:
            unwrapped = 0.0
            prev_h = float(hdgs[0])
            for h_raw in hdgs[1:]:
                cur_h = float(h_raw)
                unwrapped += ((cur_h - prev_h + math.pi) % (2.0 * math.pi)) - math.pi
                prev_h = cur_h
            hdg_delta_deg = math.degrees(unwrapped)
        return span_m, tail_speed_mps, max_origin_r, hdg_delta_deg
    except (TypeError, ValueError, IndexError):
        return 0.0, 0.0, None, 0.0


def _hands_locked_pose(frame: FrameState | None, model: ArdyRetargeter) -> bool:
    """检测分支帧的双手是否处于背手/叉腰/身前合掌锁定态（防止自回归 4 帧历史把背手带进长距离行走）。"""
    if frame is None:
        return False
    lh = frame.devices.get("left_controller")
    rh = frame.devices.get("right_controller")
    hip = frame.devices.get("hip")
    if lh is None or rh is None or hip is None:
        return False
    scale = max(0.5, float(model.profile.height_m) / 1.50)
    lp, rp, hp = lh.position, rh.position, hip.position
    d_lr = math.sqrt((lp[0] - rp[0]) ** 2 + (lp[1] - rp[1]) ** 2 + (lp[2] - rp[2]) ** 2)
    if d_lr < 0.24 * scale:
        return True
    # OpenVR 站立系中性前向为 -Z；绕 +Y 旋转 hip 偏航角得到骨盆局部前向/右向
    yaw = _quat_yaw_rad(hip.rotation)
    sy, cy = math.sin(yaw), math.cos(yaw)
    fwd_x, fwd_z = -sy, -cy
    right_x, right_z = cy, -sy
    dlx, dlz = lp[0] - hp[0], lp[2] - hp[2]
    drx, drz = rp[0] - hp[0], rp[2] - hp[2]
    fwd_l = dlx * fwd_x + dlz * fwd_z
    fwd_r = drx * fwd_x + drz * fwd_z
    lat_span = abs((dlx * right_x + dlz * right_z) - (drx * right_x + drz * right_z))
    if fwd_l < -0.06 * scale and fwd_r < -0.06 * scale and lat_span < 0.34 * scale:
        return True
    return False


def _hands_locked_in_history(
    frames: Sequence[FrameState] | None,
    end_idx: int,
    model: ArdyRetargeter,
    *,
    history_frames: int = 4,
) -> bool:
    """检查分支点前连续 history_frames 帧（ARDY 实际条件化的 4 帧历史）是否存在背手/合掌锁定态。"""
    if not frames:
        return False
    hi = min(len(frames) - 1, max(0, int(end_idx)))
    lo = max(0, hi - max(1, int(history_frames)) + 1)
    return any(_hands_locked_pose(frames[i], model) for i in range(lo, hi + 1))


def _pose_chase_yaw_metrics(
    pose_dict: Mapping[str, Any],
    chase_waypoints: Sequence[Mapping[str, Any]],
    *,
    fps: float = 20.0,
    inherited_heading: float | None = None,
) -> tuple[float, float, float, float, float]:
    """评估 path_chase 候选段的朝向跟踪：返回 (act_net°, tgt_net°, max_wp_err°, peak_rate°/s, act_peak_abs°)。"""
    hdgs = pose_dict.get("root_heading")
    if hdgs is None or len(hdgs) < 2 or not chase_waypoints:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    n = len(hdgs)
    h0 = float(hdgs[0]) if math.isfinite(float(hdgs[0])) else float(inherited_heading or 0.0)
    unwrapped = [0.0] * n
    prev_h = h0
    acc = 0.0
    for i in range(1, n):
        hi = float(hdgs[i])
        if not math.isfinite(hi):
            hi = prev_h
        dh = ((hi - prev_h + math.pi) % (2.0 * math.pi)) - math.pi
        acc += dh
        unwrapped[i] = acc
        prev_h = hi
    wp_last = chase_waypoints[-1]
    tgt_net_deg = math.degrees(float(wp_last.get("heading_delta") or 0.0))
    act_net_deg = math.degrees(unwrapped[-1])
    act_peak_abs_deg = max(abs(math.degrees(u)) for u in unwrapped)
    max_wp_err_deg = abs(act_net_deg - tgt_net_deg)
    for wp in chase_waypoints:
        if "heading_delta" not in wp:
            continue
        f_idx = min(n - 1, max(0, int(wp.get("frame", n - 1))))
        err_i = abs(math.degrees(unwrapped[f_idx]) - math.degrees(float(wp["heading_delta"])))
        if err_i > max_wp_err_deg:
            max_wp_err_deg = err_i
    win = max(2, int(round(0.25 * max(1.0, float(fps)))))
    win_s = win / max(1.0, float(fps))
    peak_rate_dps = 0.0
    for i in range(win, n):
        rate_i = abs(math.degrees(unwrapped[i] - unwrapped[i - win])) / win_s
        if rate_i > peak_rate_dps:
            peak_rate_dps = rate_i
    return act_net_deg, tgt_net_deg, max_wp_err_deg, peak_rate_dps, act_peak_abs_deg


def _pose_peak_lateral_speed_mps(
    pose_dict: Mapping[str, Any],
    *,
    stride_scale: float,
    fps: float = 20.0,
    window_s: float = 0.20,
) -> float:
    """用 0.20 s 有符号滑窗均值度量持续体局部横移速，必抓真实螃蟹侧扑、不误杀正常步态左右单帧摆动。"""
    roots = pose_dict.get("root_positions")
    hdgs = pose_dict.get("root_heading")
    if roots is None or hdgs is None or len(roots) != len(hdgs) or len(roots) < 6:
        return 0.0
    rate = max(1.0, float(fps))
    signed_vr: list[float] = []
    for i in range(1, len(roots) - 1):
        vx = (float(roots[i + 1][0]) - float(roots[i - 1][0])) * (rate * 0.5)
        vz = (float(roots[i + 1][2]) - float(roots[i - 1][2])) * (rate * 0.5)
        h = float(hdgs[i])
        signed_vr.append((-vx * math.cos(h) + vz * math.sin(h)) * float(stride_scale))
    win = max(3, min(len(signed_vr), int(round(window_s * rate))))
    if win <= 0 or len(signed_vr) < win:
        return 0.0
    run = sum(signed_vr[:win])
    peak = abs(run) / win
    for i in range(win, len(signed_vr)):
        run += signed_vr[i] - signed_vr[i - win]
        val = abs(run) / win
        if val > peak:
            peak = val
    return peak


_SPINE_OFFSETS: tuple[tuple[float, float, float], ...] = tuple(
    (
        float(CORE27_NEUTRAL_JOINTS[j, 0] - CORE27_NEUTRAL_JOINTS[j - 1, 0]),
        float(CORE27_NEUTRAL_JOINTS[j, 1] - CORE27_NEUTRAL_JOINTS[j - 1, 1]),
        float(CORE27_NEUTRAL_JOINTS[j, 2] - CORE27_NEUTRAL_JOINTS[j - 1, 2]),
    )
    for j in range(1, 7)
)
_RIGHT_LEG_CHAIN: tuple[tuple[int, tuple[float, float, float]], ...] = (
    (19, (float(CORE27_NEUTRAL_JOINTS[19, 0]), float(CORE27_NEUTRAL_JOINTS[19, 1]), float(CORE27_NEUTRAL_JOINTS[19, 2]))),
    (20, (float(CORE27_NEUTRAL_JOINTS[20, 0] - CORE27_NEUTRAL_JOINTS[19, 0]), float(CORE27_NEUTRAL_JOINTS[20, 1] - CORE27_NEUTRAL_JOINTS[19, 1]), float(CORE27_NEUTRAL_JOINTS[20, 2] - CORE27_NEUTRAL_JOINTS[19, 2]))),
    (21, (float(CORE27_NEUTRAL_JOINTS[21, 0] - CORE27_NEUTRAL_JOINTS[20, 0]), float(CORE27_NEUTRAL_JOINTS[21, 1] - CORE27_NEUTRAL_JOINTS[20, 1]), float(CORE27_NEUTRAL_JOINTS[21, 2] - CORE27_NEUTRAL_JOINTS[20, 2]))),
)
_LEFT_LEG_CHAIN: tuple[tuple[int, tuple[float, float, float]], ...] = (
    (23, (float(CORE27_NEUTRAL_JOINTS[23, 0]), float(CORE27_NEUTRAL_JOINTS[23, 1]), float(CORE27_NEUTRAL_JOINTS[23, 2]))),
    (24, (float(CORE27_NEUTRAL_JOINTS[24, 0] - CORE27_NEUTRAL_JOINTS[23, 0]), float(CORE27_NEUTRAL_JOINTS[24, 1] - CORE27_NEUTRAL_JOINTS[23, 1]), float(CORE27_NEUTRAL_JOINTS[24, 2] - CORE27_NEUTRAL_JOINTS[23, 2]))),
    (25, (float(CORE27_NEUTRAL_JOINTS[25, 0] - CORE27_NEUTRAL_JOINTS[24, 0]), float(CORE27_NEUTRAL_JOINTS[25, 1] - CORE27_NEUTRAL_JOINTS[24, 1]), float(CORE27_NEUTRAL_JOINTS[25, 2] - CORE27_NEUTRAL_JOINTS[24, 2]))),
)


def _pose_turn_quality_metrics(
    pose_dict: Mapping[str, Any],
    *,
    stride_scale: float,
    fps: float,
    want_turn_sign: float,
) -> tuple[float, float, float | None]:
    """计算原地转身段的峰值角速度（°/s）、反向回撤角（°）以及双脚实际 FK 离地抬高（m）。

    对单测中的单位阵合成骨架自动返回 ``foot_lift_m=None``，避免误伤人工桩测试。
    """
    hdgs = pose_dict.get("root_heading")
    peak_dps = 0.0
    max_recoil_deg = 0.0
    safe_fps = max(1.0, float(fps))
    if isinstance(hdgs, (list, tuple)) and len(hdgs) >= 6:
        try:
            hs = [float(h) for h in hdgs]
            # 0.25 s 滑动窗峰值角速度
            win = max(2, int(round(0.25 * safe_fps)))
            unwrapped = [hs[0]]
            for i in range(1, len(hs)):
                step = ((hs[i] - hs[i - 1] + math.pi) % (2.0 * math.pi)) - math.pi
                unwrapped.append(unwrapped[-1] + step)
            win_s = win / safe_fps
            for i in range(0, max(1, len(unwrapped) - win)):
                dps = abs(math.degrees(unwrapped[i + win] - unwrapped[i])) / win_s
                if dps > peak_dps:
                    peak_dps = dps
            if abs(want_turn_sign) > 0.5:
                sign = 1.0 if want_turn_sign > 0.0 else -1.0
                best_signed = 0.0
                for u in unwrapped:
                    prog = (u - unwrapped[0]) * sign
                    if prog > best_signed:
                        best_signed = prog
                    recoil = math.degrees(best_signed - prog)
                    if recoil > max_recoil_deg:
                        max_recoil_deg = recoil
        except (TypeError, ValueError):
            pass

    foot_lift_m: float | None = None
    roots = pose_dict.get("root_positions")
    rots = pose_dict.get("local_rot_mats")
    if isinstance(roots, (list, tuple)) and isinstance(rots, (list, tuple)):
        n = min(len(roots), len(rots))
        if n >= 6:
            try:
                has_leg_rot = False
                ly_vals: list[float] = []
                ry_vals: list[float] = []
                for t in range(n):
                    rt = rots[t]
                    if len(rt) < 26:
                        has_leg_rot = False
                        break
                    r0 = [[float(rt[0][i][k]) for k in range(3)] for i in range(3)]
                    y0 = float(roots[t][1])
                    for chain, out_ys in ((_RIGHT_LEG_CHAIN, ry_vals), (_LEFT_LEG_CHAIN, ly_vals)):
                        r = r0
                        py = y0
                        for j, (ox, oy, oz) in chain:
                            py += r[1][0] * ox + r[1][1] * oy + r[1][2] * oz
                            rj = rt[j]
                            if not has_leg_rot and (
                                abs(float(rj[0][0]) - 1.0) > 1e-4
                                or abs(float(rj[1][1]) - 1.0) > 1e-4
                                or abs(float(rj[2][2]) - 1.0) > 1e-4
                                or abs(float(rj[0][1])) > 1e-4
                                or abs(float(rj[0][2])) > 1e-4
                                or abs(float(rj[1][2])) > 1e-4
                            ):
                                has_leg_rot = True
                            r = [
                                [
                                    r[i][0] * float(rj[0][k]) + r[i][1] * float(rj[1][k]) + r[i][2] * float(rj[2][k])
                                    for k in range(3)
                                ]
                                for i in range(3)
                            ]
                        out_ys.append(py)
                if has_leg_rot and ly_vals and ry_vals:
                    foot_lift_m = max(max(ly_vals) - min(ly_vals), max(ry_vals) - min(ry_vals)) * max(0.3, float(stride_scale))
            except (TypeError, ValueError, IndexError):
                foot_lift_m = None
    return peak_dps, max_recoil_deg, foot_lift_m


def _pose_min_head_y_ratio(pose_dict: Mapping[str, Any]) -> float | None:
    """沿 Core27 脊柱链（0->6）计算单段内头部相对站立高度的最低比值，拦截弯腰低头撞地/穿模黑屏坏种子。"""
    roots = pose_dict.get("root_positions")
    rots = pose_dict.get("local_rot_mats")
    if roots is None or rots is None:
        return None
    try:
        n = min(len(roots), len(rots))
        if n < 2:
            return None
        head_ys: list[float] = []
        for t in range(n):
            rt = rots[t]
            if len(rt) < 7:
                return None
            r = [[float(rt[0][i][k]) for k in range(3)] for i in range(3)]
            py = float(roots[t][1])
            for j, (ox, oy, oz) in enumerate(_SPINE_OFFSETS, start=1):
                py += r[1][0] * ox + r[1][1] * oy + r[1][2] * oz
                rj = rt[j]
                r = [
                    [
                        r[i][0] * float(rj[0][k]) + r[i][1] * float(rj[1][k]) + r[i][2] * float(rj[2][k])
                        for k in range(3)
                    ]
                    for i in range(3)
                ]
            head_ys.append(py)
        if head_ys[0] <= 1.05:
            return None
        return min(head_ys) / max(head_ys[0], 1.55)
    except (TypeError, ValueError, IndexError):
        return None


def _pose_min_root_y_ratio(pose_dict: Mapping[str, Any]) -> float | None:
    """计算单段内骨盆相对起帧高度的最低比值（用于拦截行走/转身/抵近中抽到前扑趴地坏种子）。"""
    roots = pose_dict.get("root_positions")
    if roots is None:
        return None
    try:
        if len(roots) < 2:
            return None
        y0 = float(roots[0][1])
        if y0 <= 0.55:
            return None
        min_y = min(float(pt[1]) for pt in roots)
        return min_y / max(y0, 0.90)
    except (TypeError, ValueError, IndexError):
        return None


class ArdyHttpClient:
    """Minimal loopback HTTP JSON client for motion-service /health and /pcvr/*."""

    def __init__(self, base_url: str, *, timeout_s: float = 3.0) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.timeout_s = max(0.3, float(timeout_s))

    def _request(self, method: str, path: str, payload: Mapping[str, Any] | None = None, *, timeout_s: float | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
                raw = resp.read()
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            if exc.code == 503:
                raise ConnectionError(f"HTTP {exc.code}: {detail}") from exc
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        except (URLError, OSError, TimeoutError) as exc:
            raise ConnectionError(f"motion-service unreachable: {exc}") from exc
        if _orjson is not None:
            parsed = _orjson.loads(raw)
        else:
            parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise RuntimeError("invalid motion-service response")
        return parsed

    def health(self, *, timeout_s: float = 1.0) -> dict[str, Any]:
        return self._request("GET", "/health", timeout_s=timeout_s)

    def step(self, payload: Mapping[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        return self._request("POST", "/pcvr/step", payload, timeout_s=timeout_s)

    def reset(self, session_id: str, *, timeout_s: float = 1.5) -> dict[str, Any]:
        return self._request("POST", "/pcvr/reset", {"session_id": session_id}, timeout_s=timeout_s)


class ArdyMotionBridge:
    """Background ARDY chunk producer & 60 Hz IdleFrameSource consumer."""

    def __init__(
        self,
        settings: ArdyRuntimeSettings,
        profile: BodyProfile,
        safety: SafetyConfig | None = None,
        *,
        context_provider: Callable[[], MotionContext] | None = None,
        path_limit: Callable[[list[tuple[float, float]]], tuple[float, str | None]] | None = None,
        world_scale_provider: Callable[[], float] | None = None,
        client: Any | None = None,
        logger: Any = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.retargeter = ArdyRetargeter(profile, safety, hmd_stabilize=settings.hmd_stabilize)
        self.client = client if client is not None else ArdyHttpClient(settings.service_url, timeout_s=settings.timeout_s)
        self._context_provider = context_provider
        self._path_limit = path_limit
        self._world_scale_provider = world_scale_provider
        self._travel_plan: dict[str, Any] | None = None
        self.logger = logger
        self._clock = clock

        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._enabled = bool(settings.enabled)
        self._session_id = uuid.uuid4().hex
        self._server_head_seq: int = 0
        self._state = "offline" if self._enabled else "disabled"
        self._service_ready = False
        self._path_waypoints_supported = False
        self._joint_targets_supported = False
        self._root_y_supported = False
        self._text_encoder_mode: str | None = None
        self._last_error: str | None = None
        self._consecutive_failures = 0
        self._step_retry_at = 0.0
        self._service_instance: str | None = None

        self._current_chunk: _MotionChunk | None = None
        self._next_chunk: _MotionChunk | None = None
        # 当切动作发生在旧段最后 < 0.48 s 且 _next_chunk 已就绪时，新动作直接从 _next_chunk 分支；
        # 若 GPU 在旧段播完前就算完，新段暂存在 _queued_after_next，等 _next_chunk 接棒瞬间自动上墙，0 ms 冻结。
        self._queued_after_next: _MotionChunk | None = None
        self._last_sampled_frame: FrameState | None = None
        # 双段动态融合源：优先保留仍在推进中的旧 _MotionChunk（而非冻结的静态帧快照），
        # 让跨段融合期间新旧两段动作同时流动，彻底消除切换时的“冻结-硬拽”卡顿感。
        self._blend_from: FrameState | None = None
        self._blend_from_chunk: _MotionChunk | None = None
        self._blend_from_yaw_offset_rad: float = 0.0
        self._blend_started_at: float | None = None
        self._blend_duration_s: float = max(0.0, settings.crossfade_ms / 1000.0)
        self._pending_yaw_handoff_rad: float = 0.0
        self._last_emitted_align_theta: float | None = None

        self._explicit_prompt: str | None = None
        self._explicit_expires_at: float | None = None
        self._explicit_generation = 0
        self._walk_generation = 0
        self._turn_generation = 0
        self._travel_generation: int | None = None
        self._urgent_cutover = False
        self._pending_reset = False

        self._chain_len = 0
        self._rising_chain_len = 0
        self._reanchor_count = 0
        self._rejected_chunks = 0
        self._last_reject_reason: str | None = None
        self._retry_count: int = 0
        self._last_retry_reason: str | None = None
        self._chunks_generated = 0
        self._last_generation_ms: float | None = None
        self._prefetch_s = settings.prefetch_lead_s
        self._step_ms: float | None = None
        self._reset_ms: float | None = None
        self._wrist_repairs = 0
        self._gesture_result: dict[str, Any] | None = None
        self._settle_gesture_result: dict[str, Any] | None = None
        self._gesture_playback: str | None = None
        self._gen_ms_ema: float | None = None
        self._last_chunk_at: float | None = None
        self._last_prompt: str = settings.default_prompt
        self._last_stabilize_mode: str = "idle"
        self._living_idle_enabled: bool = bool(settings.living_idle)
        self._living_idle_rng = random.Random()
        self._living_idle_bag: list[str] = []
        self._living_idle_bag_mood: str = ""
        self._living_idle_last_prompt: str | None = None
        self._living_idle_count: int = 0
        self._calm_idle_since: float | None = None
        self._next_living_idle_wait_s: float = self._pick_living_idle_wait_s()
        self._active_walk_style_prompt: str | None = None
        self._active_walk_style_goal_key: tuple[int, tuple[float, float] | None] | None = None
        self._active_walk_style_mood: str = ""
        self._heading_relax_cooldown_chunks: int = 0
        self._last_waypoint_heading: bool = True
        self._last_footdown_degrade_reason: str | None = None
        self._hard_stop_until: float = 0.0
        self._soft_inplace_stop_until: float = 0.0
        self._recenter_pending: dict[str, Any] | None = None
        self._recenter_attempts = 0
        self._recenter_cooldown_until = 0.0
        self._recenter_last_result: str | None = None
        self._recenter_last_distance_m = 0.0
        self._recenter_last_residual_m: float | None = None
        # 硬急停/原地软取消期间（GPU 还在算原位即停段的 250-350 ms 内）对当前 walking 段做短时时间制动、
        # 支撑脚水平接触点锁定与摆动脚原地落脚过渡，彻底消灭游戏已停稳后双脚原地拖滑或悬空静止现象。
        self._hard_stop_brake: tuple[float, float, int] | None = None
        self._hard_stop_footdown: tuple[Any, ...] | None = None

    def _current_world_scale(self) -> float:
        """当前 VRChat 世界米 / SteamVR 追踪米缩放比（由头像眼高动态标定，缺省 1.0）。"""
        prov = self._world_scale_provider
        if prov is None:
            return 1.0
        try:
            ws = float(prov())
        except Exception:
            return 1.0
        if not math.isfinite(ws) or ws <= 0.0:
            return 1.0
        return max(0.35, min(2.0, ws))

    def _world_stride_scale(self) -> float:
        """ARDY 源骨架米 -> VRChat 世界米的总步幅缩放（retargeter._scale × world_scale）。"""
        retarget_scale = max(0.68, min(1.0, float(getattr(self.retargeter, "_scale", 1.0))))
        return max(0.35, min(1.80, retarget_scale * self._current_world_scale()))

    def _pick_living_idle_wait_s(self, *, post_walk: bool = False) -> float:
        base = max(3.0, float(self.settings.living_idle_interval_s))
        if post_walk:
            # 刚停稳后较快（~1.8–2.8 s）自然衔接一个驻足微动作，告别停下后 10 秒雕像感。
            return min(base, max(1.6, base * 0.42)) * self._living_idle_rng.uniform(0.85, 1.20)
        return base * self._living_idle_rng.uniform(0.75, 1.25)

    def _next_living_idle_prompt_locked(self, mood: str = "") -> str:
        mood_key = str(mood or "").strip().lower()
        pool = MOOD_LIVING_IDLE_PROMPTS.get(mood_key)
        if not pool:
            pool = LIVING_IDLE_PROMPTS
            mood_key = ""
        if not self._living_idle_bag or self._living_idle_bag_mood != mood_key:
            # 按当前情绪为主池，并混入 2 条 relaxed/通用动作保持自然变化不单调。
            bag = list(pool)
            if mood_key and mood_key != "relaxed":
                extras = list(MOOD_LIVING_IDLE_PROMPTS.get("relaxed", ()))
                self._living_idle_rng.shuffle(extras)
                for ex in extras[:2]:
                    if ex not in bag:
                        bag.append(ex)
            self._living_idle_rng.shuffle(bag)
            if len(bag) > 1 and bag[-1] == self._living_idle_last_prompt:
                bag[0], bag[-1] = bag[-1], bag[0]
            self._living_idle_bag = bag
            self._living_idle_bag_mood = mood_key
        chosen = self._living_idle_bag.pop()
        self._living_idle_last_prompt = chosen
        return chosen

    def _pick_walk_style_prompt_locked(self, mood: str, default_walk_prompt: str) -> str:
        mood_key = str(mood or "").strip().lower()
        variants = WALK_STYLE_PROMPTS.get(mood_key)
        if not variants:
            return default_walk_prompt
        return self._living_idle_rng.choice(variants)

    def _same_style_goal_key(
        self,
        a: tuple[int, tuple[float, float] | None] | None,
        b: tuple[int, tuple[float, float] | None] | None,
    ) -> bool:
        if a is None or b is None:
            return False
        if a[0] > 0 and b[0] > 0:
            return a[0] == b[0]
        if a[1] is not None and b[1] is not None:
            return math.hypot(a[1][0] - b[1][0], a[1][1] - b[1][1]) < 0.35
        return False

    def _resolve_walk_style_prompt_locked(
        self,
        *,
        mood: str,
        default_walk_prompt: str,
        cur: _MotionChunk | None,
        goal_key: tuple[int, tuple[float, float] | None] | None,
    ) -> str:
        """在单次行程内锁住行走风格：不因每两秒片段、临时避让或同目标重规划重抽。

        仅在新目标、显式指令打断或持续情绪变化时于自然换步处更新；``content`` 和未知情绪保留默认自然表达。
        """
        mood_key = str(mood or "").strip().lower()
        same_goal = self._same_style_goal_key(goal_key, self._active_walk_style_goal_key)
        mood_changed = bool(mood_key != self._active_walk_style_mood)
        need_pick = False
        if not self._active_walk_style_prompt:
            need_pick = True
        elif mood_changed:
            need_pick = True
        elif goal_key is not None:
            if not same_goal:
                need_pick = True
        elif cur is None or cur.regime != "walking":
            need_pick = True

        if need_pick:
            self._active_walk_style_prompt = self._pick_walk_style_prompt_locked(mood_key, default_walk_prompt)
            self._active_walk_style_mood = mood_key
            self._active_walk_style_goal_key = goal_key
        elif goal_key is not None and self._active_walk_style_goal_key is None:
            self._active_walk_style_goal_key = goal_key
        return self._active_walk_style_prompt or default_walk_prompt

    def _should_relax_waypoint_heading_locked(
        self,
        *,
        path_target: Mapping[str, Any],
        chase_starting: bool,
        chase_is_curved: bool,
        chase_turn_deg: float,
        chase_max_lat: float,
        goal_approach_chunk: bool,
        has_wrist_target: bool,
    ) -> bool:
        """P2 朝向放松门控（对齐原生 ARDY Demo）：开阔走廊直行与缓弯（<=24°）整段关闭 waypoint_heading，
        让扩散模型自然协调骨盆偏航与倾身；窄道/大弯/起步/抵近/手腕约束时自动恢复朝向引导。"""
        if not self.settings.relax_open_straight_heading:
            return False
        rem_m = float(path_target.get("remaining_m") or 0.0)
        lookahead_err = abs(float(path_target.get("lookahead_err_rad") or 0.0))
        avoid_bias = abs(float(path_target.get("avoid_bias_ema") or 0.0))
        clr = path_target.get("clearance_m")
        corridor_open = False
        if isinstance(clr, (list, tuple)) and len(clr) >= 3:
            dc, dl, dr = float(clr[0]), float(clr[1]), float(clr[2])
            corridor_open = bool(dc >= 1.8 and min(dl, dr) >= 1.2)
        explicit_heading = path_target.get("target_heading_rad") is not None
        eligible = bool(
            not has_wrist_target
            and not chase_starting
            and not goal_approach_chunk
            and not path_target.get("short_step")
            and not explicit_heading
            and abs(chase_turn_deg) <= 24.0
            and chase_max_lat <= 0.28
            and lookahead_err <= math.radians(24.0)
            and rem_m > 1.8
            and avoid_bias < 0.20
            and corridor_open
        )
        if not eligible:
            # 弯道/窄道/走偏/收步时切回朝向引导，并设 1 段稳定恢复迟滞防止每段抖动开关。
            if not chase_starting:
                self._heading_relax_cooldown_chunks = 1
            return False
        if self._heading_relax_cooldown_chunks > 0:
            self._heading_relax_cooldown_chunks -= 1
            return False
        return True

    def _invalidate_walk_locked(self, *, clear_style: bool = False) -> None:
        """终止目标时撤销运动输出，保留当前姿态供收脚和过渡。同目标临时停车仍可恢复。"""
        self._walk_generation += 1
        if clear_style:
            self._turn_generation += 1
            # 未启用路点的步态没有 goal_id，不能仅靠目标编号拦截旧段。
            for chunk in (self._current_chunk, self._blend_from_chunk):
                if chunk is not None and not chunk.explicit and chunk.regime in ("walking", "turning"):
                    chunk.drive_revoked = True
                    chunk.revoked_resumable_goal_id = 0
        if clear_style or self._active_walk_style_goal_key is None:
            self._active_walk_style_prompt = None
            self._active_walk_style_goal_key = None
            self._active_walk_style_mood = ""
        nxt = self._next_chunk
        queued = self._queued_after_next
        discard = ("walking", "turning") if clear_style else ("walking",)
        if nxt is not None and nxt.regime in discard and not nxt.explicit:
            # 后继段以被丢弃的帧为起点，不能单独接到当前段。
            self._next_chunk = None
            self._queued_after_next = None
        elif queued is not None and queued.regime in discard and not queued.explicit:
            self._queued_after_next = None

    def notify_turn_takeover(self) -> None:
        """统一导航由行走切入原地转向时，0 ms 撤销旧 walking 段的 path_chase 偏航过户并原地刹脚，
        同时立即唤醒生成原地转身段（不清除本目标行走风格，不递增 _turn_generation）。"""
        now = self._clock()
        with self._lock:
            cur = self._current_chunk
            changed = False
            if cur is not None and not cur.explicit and cur.regime == "walking" and not cur.drive_revoked:
                cur.drive_revoked = True
                # 同目标瞬态遇障/刷新触发 1-2 拍转身接管时保留可恢复标记；真正取消或切目标会清空该标记。
                cur.revoked_resumable_goal_id = (
                    int(cur.goal_id) if (int(cur.goal_id) > 0 and not cur.goal_approach) else 0
                )
                changed = True
                if cur.started_at is not None and (
                    self._hard_stop_brake is None or self._hard_stop_brake[2] != cur.seq
                ):
                    # 切入原地转向瞬间前进摇杆已归零：立即把旧 walking 段的双腿原地收脚刹稳，
                    # 杜绝等待 turning 段生成的 0.35–0.85 s 里“原地干走路不前进”。
                    cur_el = max(0.0, now - cur.started_at)
                    cur.stop_span_s = min(0.08, _stop_span(cur, cur_el, self.retargeter))
                    self._hard_stop_brake = (now, cur_el, cur.seq)
                    plan = _plan_hard_stop_footdown(
                        cur, now, cur_el, pin_support_feet=True, model=self.retargeter,
                        displayed=self._last_sampled_frame,
                    )
                    self._hard_stop_footdown = plan
                    if plan is not None and plan[5]:
                        self._last_footdown_degrade_reason = plan[5]
            if self._next_chunk is not None and not self._next_chunk.explicit and self._next_chunk.regime == "walking":
                self._next_chunk = None
                self._queued_after_next = None
                changed = True
            elif self._queued_after_next is not None and not self._queued_after_next.explicit and self._queued_after_next.regime == "walking":
                self._queued_after_next = None
                changed = True
            if changed:
                # 仅作废在途 walking 推理，绝不递增 _turn_generation 误杀已在生成的新 turning 段！
                self._walk_generation += 1
                self._urgent_cutover = True
        if changed:
            self._wakeup.set()

    def notify_locomotion_stopped(self, *, clear_style: bool = False, axes_zeroed: bool = False) -> None:
        now = self._clock()
        with self._lock:
            cur_before = self._current_chunk
            was_drive_revoked = bool(cur_before is not None and cur_before.drive_revoked)
            self._invalidate_walk_locked(clear_style=clear_style)
            cur = self._current_chunk
            if (
                axes_zeroed
                and cur is not None
                and cur.regime == "walking"
                and cur.started_at is not None
            ):
                # 统一导航软取消/停步已立即清零 VRChat 摇杆且不再推减速尾段：
                # 若当前行走段仍处于迈步中（尚未进入 goal_approach 末段静止区），立刻锁住支撑脚接触点、
                # 让摆动脚平滑落稳并抢占分支出原位站定段，避免原 walking 段再空播 1.4 s 拖滑 20+ cm。
                cur_el = max(0.0, now - cur.started_at)
                cur_spd = _sample_chunk_peak_speed_mps(cur, cur_el, horizon_s=0.60)
                already_settled_tail = bool(
                    cur.goal_approach
                    and (
                        cur_spd <= 0.22
                        or (
                            cur.goal_arrive_s is not None
                            and cur_el >= (cur.goal_arrive_s - 0.15)
                            and cur_spd <= 0.25
                        )
                    )
                )
                if was_drive_revoked and now > self._soft_inplace_stop_until:
                    # 撞障急停/转弯接管期间目标被取消：立刻切回直立待机，避免挂在半蹲末帧冻结；
                    # 若已处于 arriving 触发的原位柔和收脚窗内，保留平滑融合不再降级为快切硬停。
                    self._hard_stop_until = now + 0.85
                    self._urgent_cutover = True
                elif not already_settled_tail and cur_spd > 0.18:
                    self._soft_inplace_stop_until = now + 0.85
                    self._urgent_cutover = True
                    if self._hard_stop_brake is None or self._hard_stop_brake[2] != cur.seq:
                        cur.stop_span_s = min(0.08, _stop_span(cur, cur_el, self.retargeter))
                        self._hard_stop_brake = (now, cur_el, cur.seq)
                        plan = _plan_hard_stop_footdown(
                            cur, now, cur_el, pin_support_feet=True, model=self.retargeter,
                            displayed=self._last_sampled_frame,
                        )
                        self._hard_stop_footdown = plan
                        if plan is not None and plan[5]:
                            self._last_footdown_degrade_reason = plan[5]
        self._wakeup.set()

    def notify_hard_stop(self, *, clear_style: bool = False, keep_turning: bool = False) -> None:
        """硬急停（撞墙/用户停步）：短窗内跳过 2 步前冲刹车段，并立即对在播行走段施加短时制动与原地落脚过渡。
        若当前及队列中均无行走/转身/刹车/移步表演（已平静原地站立），仅作废在途行走生成，
        不置位急停抢占窗，避免把已落稳的 navigation_settle 站姿无故切段回中拖滑双脚。
        当 ``keep_turning=True``（如 ``recovery_turn`` / ``turning_in_place`` 遇近障）时，保留在途
        ``turning`` 推理不被误杀，也不置位 0.85 s 原地硬停窗，确保转身段算完立刻无缝接管。"""
        now = self._clock()
        with self._lock:
            self._invalidate_walk_locked(clear_style=clear_style)
            if not keep_turning:
                self._turn_generation += 1
            cur = self._current_chunk
            nxt = self._next_chunk
            queued = self._queued_after_next
            has_motion_to_stop = any(
                c is not None
                and (
                    c.regime == "walking"
                    or (not keep_turning and c.regime == "turning")
                    or c.is_braking
                    or c.travel_generation is not None
                )
                for c in (cur, nxt, queued)
            )
            if not has_motion_to_stop:
                return
            if not keep_turning:
                self._hard_stop_until = now + 0.85
            self._urgent_cutover = True
            if cur is not None and cur.started_at is not None:
                if cur.regime == "turning" and not keep_turning:
                    # 取消/急停打断原地转身：撤销上段驱动，防止下一段 idle 激活时把残留 yaw_handoff 灌给 BodyScheduler 造成取消后猛甩。
                    cur.drive_revoked = True
                    cur.revoked_resumable_goal_id = 0
                elif cur.regime == "walking":
                    if keep_turning:
                        if not cur.drive_revoked and not clear_style and int(cur.goal_id) > 0 and not cur.goal_approach:
                            cur.revoked_resumable_goal_id = int(cur.goal_id)
                        elif clear_style:
                            cur.revoked_resumable_goal_id = 0
                        cur.drive_revoked = True
                    elif clear_style:
                        cur.revoked_resumable_goal_id = 0
                    cur_el = max(0.0, now - cur.started_at)
                    if self._hard_stop_brake is None or self._hard_stop_brake[2] != cur.seq:
                        # 硬急停上限 0.12 s，只收掉当前即将落地的半步，绝不推进 0.22 s 把下一只脚抬到半空悬停。
                        cur.stop_span_s = min(0.12, _stop_span(cur, cur_el, self.retargeter))
                        self._hard_stop_brake = (now, cur_el, cur.seq)
                        plan = _plan_hard_stop_footdown(cur, now, cur_el, model=self.retargeter)
                        self._hard_stop_footdown = plan
                        if plan is not None and plan[5]:
                            self._last_footdown_degrade_reason = plan[5]
        self._wakeup.set()

    def is_braking_or_walking(self) -> bool:
        """返回 ARDY 当前或即将接管的段是否仍在行走或刹车收脚中，供软停减速尾迹精准判定停稳时机。"""
        with self._lock:
            if not self._enabled or self._state != "active":
                return False
            cur = self._current_chunk
            nxt = self._next_chunk
            if cur is not None and (cur.regime == "walking" or cur.is_braking):
                return True
            if nxt is not None and (nxt.regime == "walking" or nxt.is_braking):
                return True
            return False

    def is_path_chase_active(self) -> bool:
        """当前在播段是否处于真实 NavMesh 稀疏路点追目标模式（此时由帧同步 yaw_handoff 1:1 驱动偏航）。"""
        with self._lock:
            if not self._enabled or self._state != "active":
                return False
            cur = self._current_chunk
            return bool(cur is not None and not cur.drive_revoked and cur.started_at is not None and cur.path_chase)

    def is_goal_approach_active(self) -> bool:
        """当前在播段是否自带目标点前平滑减速与站稳落脚。"""
        with self._lock:
            if not self._enabled or self._state != "active":
                return False
            cur = self._current_chunk
            return bool(cur is not None and not cur.drive_revoked and cur.started_at is not None and cur.goal_approach)

    def set_living_idle(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            self._living_idle_enabled = bool(enabled)
            self._calm_idle_since = None
            self._next_living_idle_wait_s = self._pick_living_idle_wait_s()
        self._wakeup.set()
        return self.snapshot()

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run, name="neko-ardy-bridge", daemon=True)
            self._thread.start()
            self._wakeup.set()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        self._wakeup.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None

    def set_enabled(self, enabled: bool) -> dict[str, Any]:
        flag = bool(enabled)
        with self._lock:
            changed = self._enabled != flag
            self._enabled = flag
            if not flag:
                if changed:
                    # 正在等待的旧响应即使在重新启用后才到，也不能写进新会话。
                    self._session_id = uuid.uuid4().hex
                    self._service_ready = False
                self._state = "disabled"
                self._invalidate_prompt_locked()
                self._hard_stop_brake = None
                self._current_chunk = None
                self._next_chunk = None
                self._queued_after_next = None
                self._blend_from = None
                self._blend_from_chunk = None
                self._blend_from_yaw_offset_rad = 0.0
                self._blend_started_at = None
                self._pending_yaw_handoff_rad = 0.0
                self._last_emitted_align_theta = None
                self._rising_chain_len = 0
                self._gen_ms_ema = None
                self._recenter_pending = None
                self._recenter_attempts = 0
            else:
                if changed:
                    self._step_retry_at = 0.
                    self._state = "loading" if self._service_ready else "offline"
                    self._pending_reset = True
                    self._server_head_seq = 0
            self._calm_idle_since = None
            self._next_living_idle_wait_s = self._pick_living_idle_wait_s()
        self._wakeup.set()
        return self.snapshot()

    def _drop_prompt_queue_locked(self) -> None:
        """旧表演不能用作断粮兜底。若丢弃了分支基段，其后继也必须一同丢弃。"""
        if self._next_chunk is not None and self._next_chunk.explicit:
            self._next_chunk = None
            self._queued_after_next = None
        elif self._queued_after_next is not None and self._queued_after_next.explicit:
            self._queued_after_next = None

    def _invalidate_prompt_locked(self) -> None:
        self._explicit_generation += 1
        self._explicit_prompt = None
        self._explicit_expires_at = None
        self._travel_generation = None
        self._travel_plan = None
        self._gesture_result = None
        self._settle_gesture_result = None
        self._gesture_playback = None
        self._drop_prompt_queue_locked()

    def set_prompt(
        self,
        prompt: str,
        *,
        duration_s: float = 4.0,
        immediate: bool = True,
        allow_travel: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 320:
            raise ValueError("prompt must be a non-empty string up to 320 characters")
        if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)) or not math.isfinite(float(duration_s)):
            raise ValueError("duration_s must be a finite number")
        dur = max(0.5, min(60.0, float(duration_s)))
        now = self._clock()
        clean = prompt.strip()
        with self._lock:
            self._invalidate_prompt_locked()
            self._recenter_pending = None
            self._recenter_attempts = 0
            self._explicit_prompt = clean
            self._explicit_expires_at = now + dur
            travel = self._explicit_generation if allow_travel else None
            self._travel_generation = travel
            self._calm_idle_since = None
            if immediate:
                # 待机、导航预取段仍可用于推理期间衔接。
                self._queued_after_next = None
                self._urgent_cutover = True
        self._wakeup.set()
        return {
            "accepted": True,
            "enabled": self._enabled,
            "prompt": clean,
            "duration_s": round(dur, 2),
            "travel_generation": travel,
            "ardy": self.snapshot(),
        }

    def notify_context_changed(self) -> None:
        """Wake the producer immediately when locomotion/turn/stop state changes."""
        self._wakeup.set()

    def _resume_walk_locked(self, now: float, *, goal_id: int = 0) -> bool:
        """允许生成新步态。同目标瞬态停车或短窗（<=0.85 s）避障转身接管解除后可直接无缝续播原步态。"""
        brake = self._hard_stop_brake
        if brake is None:
            return False
        self._hard_stop_until = 0.0
        self._soft_inplace_stop_until = 0.0
        cur = self._current_chunk
        if cur is not None and cur.seq == brake[2]:
            elapsed = max(0.0, now - brake[0])
            span = max(1e-4, float(cur.stop_span_s))
            resumed_el = min(cur.duration_s, brake[1] + span * (1.0 - math.exp(-elapsed / span)))
            if cur.drive_revoked:
                can_resume_revoked = bool(
                    goal_id > 0
                    and cur.revoked_resumable_goal_id == int(goal_id)
                    and cur.goal_id == int(goal_id)
                    and cur.regime == "walking"
                    and not cur.goal_approach
                    and cur.started_at is not None
                    and elapsed <= 0.85
                    and (cur.duration_s - resumed_el) >= 0.25
                )
                if not can_resume_revoked:
                    # 旧目标或已超时失效的片段保持收脚直到新段从当前画面淡入。
                    return False
                cur.drive_revoked = False
                cur.revoked_resumable_goal_id = 0
                cur.started_at = now - resumed_el
                if cur.path_chase and cur.frame_anchors:
                    self._last_emitted_align_theta = _sample_anchor_yaw(cur.frame_anchors, resumed_el, cur.fps)
            elif cur.started_at is not None:
                cur.started_at = now - resumed_el
        self._hard_stop_brake = None
        self._hard_stop_footdown = None
        return cur is not None and cur.seq == brake[2] and cur.regime == "walking"

    def notify_locomotion_resumed(self, *, goal_id: int = 0) -> None:
        """同目标瞬态近障或短时避障接管解除后立即恢复，不等待后台推理。"""
        now = self._clock()
        with self._lock:
            if self._resume_walk_locked(now, goal_id=goal_id) and self._explicit_prompt is None:
                self._urgent_cutover = False
        self._wakeup.set()

    def is_enabled(self) -> bool:
        """区分主动关闭模型和启用后暂时没有可用的动作片段。"""
        with self._lock:
            return self._enabled

    def is_active(self) -> bool:
        """Return True iff ARDY is enabled and actively streaming frames."""
        with self._lock:
            return bool(self._enabled and self._state == "active")

    def is_standing_idle(self) -> bool:
        """Return True iff ARDY is actively streaming calm standing idle (not walking/turning/expressing).

        Used by BackendService Option-B standstill locomotion anticipation so the pre-step
        window ONLY runs once when starting from full standstill, never mid-walk or when ARDY is off.
        """
        now = self._clock()
        with self._lock:
            if not self._enabled or self._state != "active":
                return False
            if self._active_explicit_prompt_locked(now) is not None:
                return False
            return self._last_stabilize_mode == "idle"

    def cancel_expression_travel(self, generation: int, *, obstacle: bool = False) -> None:
        """受阻时打断本次移步，不能清掉刚到的新表演或导航段。"""
        with self._lock:
            if generation != self._explicit_generation or generation != self._travel_generation:
                return
            # 全身共用一条播放时钟。保留当前重心与摆臂相位，从同一刹停帧续生成。
            cur = self._current_chunk
            if cur and cur.travel_generation == generation and cur.started_at is not None:
                now = self._clock()
                self._hard_stop_brake = (now, max(0.0, now - cur.started_at), cur.seq)
                if obstacle:
                    cur.stop_span_s = _stop_span(cur, self._hard_stop_brake[1], self.retargeter)
                    cur.stop_prompt = _stationary_prompt(cur.prompt)
                self._blend_from_chunk = None
            if self._gesture_result:
                self._gesture_playback = "interrupted" if self._gesture_playback == "started" else "cancelled"
            self._explicit_generation += 1
            self._explicit_prompt = None
            self._explicit_expires_at = None
            self._travel_generation = None
            self._urgent_cutover = True
            self._drop_prompt_queue_locked()
        self._wakeup.set()

    def _reject_replanned_travel(self, generation: int) -> None:
        """新路线无法播放时清除旧候选的命中结果，禁止下一拍恢复受阻的行走。"""
        with self._lock:
            if generation != self._explicit_generation or generation != self._travel_generation:
                return
            self._travel_plan = {**(self._travel_plan or {}), "action": "cancel"}
            self._gesture_result = None
            self._gesture_playback = "cancelled"
        self.cancel_expression_travel(generation)

    def sample_expression_velocity(self, generation: int) -> tuple[float, float] | None:
        """只取当前表演实际剥离的位移。等待新段时静止，过期或被抢占后永久失效。"""
        with self._lock:
            now = self._clock()
            if (not self._enabled or self._state != "active"
                    or generation != self._explicit_generation
                    or generation != self._travel_generation
                    or not self._active_explicit_prompt_locked(now)):
                return None
            chunk = self._current_chunk
            if (chunk is None or chunk.travel_generation != generation
                    or chunk.started_at is None or not chunk.root_vels):
                return (0.0, 0.0)
            elapsed = now - chunk.started_at
            if not 0 <= elapsed < chunk.duration_s:
                return (0.0, 0.0)
            return sample_velocity_at(chunk.root_vels, elapsed, fps=chunk.fps)

    def sample_root_velocity(self, *, lead_s: float = 0.06) -> tuple[float, float, str, bool]:
        """采样 ``now + lead_s`` 处按身高缩放后的 ARDY 瞬时根速度 ``(v_fwd, v_right, regime, active)``。

        用于 VRChat 线性摇杆闭环反驱：通过 ``lead_s=0.06`` 前馈抵消 VRChat OSC 约 60 ms（3 帧）
        的物理响应滞后，并在跨段融合或预取切段边界同步插值速度，使支撑脚对地速度恒约 0。
        """
        now = self._clock()
        lead = max(0.0, float(lead_s))
        with self._lock:
            if not self._enabled or self._state != "active":
                return (0.0, 0.0, "idle", False)
            chunk = self._current_chunk
            if chunk is None or chunk.started_at is None:
                return (0.0, 0.0, "idle", False)
            if chunk.drive_revoked:
                return (0.0, 0.0, "idle", True)
            if (
                self._hard_stop_brake is not None
                and self._hard_stop_brake[2] == chunk.seq
                and chunk.regime == "walking"
            ):
                return (0.0, 0.0, "idle", True)
            elapsed = now - chunk.started_at
            if elapsed - chunk.duration_s > self.settings.stale_after_s:
                return (0.0, 0.0, "stale", False)

            t_query = max(0.0, elapsed + lead)
            nxt = self._next_chunk
            cutover_at = (
                nxt.cutover_at_elapsed_s
                if (nxt is not None and nxt.cutover_at_elapsed_s is not None)
                else chunk.duration_s
            )
            if nxt is not None and t_query >= cutover_at and nxt.root_vels:
                nxt_t = max(0.0, t_query - cutover_at + max(0.0, float(nxt.start_offset_s)))
                vf, vr = sample_velocity_at(nxt.root_vels, nxt_t, fps=nxt.fps)
                regime = nxt.regime
            elif chunk.root_vels:
                vf, vr = sample_velocity_at(chunk.root_vels, t_query, fps=chunk.fps)
                regime = chunk.regime
            else:
                vf, vr = 0.0, 0.0
                regime = chunk.regime

            # 跨段动态融合期间同步按 smoothstep 融合新旧两段根速度，避免速度台阶导致起步/停步抽动。
            if self._blend_started_at is not None and self._blend_duration_s > 0.0:
                progress = (now + lead - self._blend_started_at) / self._blend_duration_s
                if 0.0 <= progress < 1.0:
                    prev_c = self._blend_from_chunk
                    if prev_c is not None and not prev_c.drive_revoked and prev_c.started_at is not None and prev_c.root_vels:
                        prev_t = min(prev_c.duration_s, max(0.0, now + lead - prev_c.started_at))
                        pvf, pvr = sample_velocity_at(prev_c.root_vels, prev_t, fps=prev_c.fps)
                    else:
                        pvf, pvr = 0.0, 0.0
                    w = smoothstep(progress)
                    vf = pvf + (vf - pvf) * w
                    vr = pvr + (vr - pvr) * w
            return (vf, vr, regime, True)

    def sample_root_yaw_delta(
        self,
        *,
        window_s: float = 0.10,
        lead_s: float = 0.0,
    ) -> tuple[float, str, bool]:
        """采样 ``[now + lead_s, now + lead_s + window_s]`` 内 ARDY 根偏航净增量 ``(delta_rad, regime, active)``。

        用于原地转身 1:1 偏航速度闭环反驱（与行走 ``sample_root_velocity`` 完全对称）：
        使 ``BodyScheduler`` 每一拍旋转量与 ARDY 真实 ``align_theta`` 变化精确抵消，
        支撑脚在世界坐标系下对地零滑动、双脚站稳停顿期零地板空转。
        """
        now = self._clock()
        lead = max(0.0, float(lead_s))
        win = max(0.01, min(0.50, float(window_s)))
        with self._lock:
            if not self._enabled or self._state != "active":
                return (0.0, "idle", False)
            chunk = self._current_chunk
            if chunk is None or chunk.started_at is None:
                return (0.0, "idle", False)
            if chunk.drive_revoked:
                return (0.0, "idle", True)
            elapsed = now - chunk.started_at
            if elapsed - chunk.duration_s > self.settings.stale_after_s:
                return (0.0, "stale", False)

            t0 = max(0.0, elapsed + lead)
            t1 = t0 + win
            nxt = self._next_chunk
            cutover_at = (
                nxt.cutover_at_elapsed_s
                if (nxt is not None and nxt.cutover_at_elapsed_s is not None)
                else chunk.duration_s
            )
            delta = 0.0
            regime = chunk.regime
            eff_turn_sign = chunk.turn_sign if chunk.regime == "turning" else 0.0
            if nxt is not None and t0 >= cutover_at and nxt.frame_anchors:
                nxt_t0 = max(0.0, t0 - cutover_at + max(0.0, float(nxt.start_offset_s)))
                delta = _yaw_span_rad(nxt.frame_anchors, nxt_t0, nxt_t0 + win, nxt.fps)
                regime = nxt.regime
                eff_turn_sign = nxt.turn_sign if nxt.regime == "turning" else 0.0
            elif nxt is not None and t1 > cutover_at and nxt.frame_anchors:
                if chunk.frame_anchors:
                    delta += _yaw_span_rad(chunk.frame_anchors, t0, cutover_at, chunk.fps)
                rem = t1 - cutover_at
                nxt_t0 = max(0.0, float(nxt.start_offset_s))
                delta += _yaw_span_rad(nxt.frame_anchors, nxt_t0, nxt_t0 + rem, nxt.fps)
                if (t0 + 0.5 * win) >= cutover_at:
                    regime = nxt.regime
                    eff_turn_sign = nxt.turn_sign if nxt.regime == "turning" else 0.0
                else:
                    regime = chunk.regime
            elif chunk.frame_anchors:
                max_t = float(len(chunk.frame_anchors) - 1) / max(1.0, float(chunk.fps))
                if t0 < max_t:
                    delta = _yaw_span_rad(chunk.frame_anchors, t0, min(t1, max_t), chunk.fps)
                else:
                    delta = 0.0

            # 从 idle 切入 turning 的 100 ms 动态融合期间同步加权，避免切入首帧角速度台阶。
            if self._blend_started_at is not None and self._blend_duration_s > 0.0:
                mid_progress = (now + lead + 0.5 * win - self._blend_started_at) / self._blend_duration_s
                if 0.0 <= mid_progress < 1.0:
                    prev_c = self._blend_from_chunk
                    prev_delta = 0.0
                    if (prev_c is not None and not prev_c.drive_revoked and prev_c.started_at is not None
                            and prev_c.frame_anchors and prev_c.regime == "turning"):
                        pt0 = max(0.0, now + lead - prev_c.started_at)
                        prev_delta = _yaw_span_rad(prev_c.frame_anchors, pt0, pt0 + win, prev_c.fps)
                    w = smoothstep(mid_progress)
                    delta = prev_delta + (delta - prev_delta) * w
            # 原地转身段只允许向外输出同向偏航：屏蔽骨盆蓄力/反向抖动被下游误放成反方向平脚硬拧。
            if regime == "turning" and eff_turn_sign != 0.0 and (delta * eff_turn_sign) < 0.0:
                delta = 0.0
            return (delta, regime, True)

    def sample_upcoming_turn_yaw(self, *, horizon_s: float = 0.60) -> tuple[float, bool]:
        """仅检查**已生成且有效**的转向片段在未来 ``horizon_s`` 内预计自然转过的净偏航角（rad）。

        未生成的片段绝不作为继续等待原地转向的依据。
        """
        now = self._clock()
        win = max(0.05, min(1.50, float(horizon_s)))
        with self._lock:
            if not self._enabled or self._state != "active":
                return (0.0, False)
            chunk = self._current_chunk
            if chunk is None or chunk.started_at is None:
                return (0.0, False)
            elapsed = now - chunk.started_at
            if elapsed - chunk.duration_s > self.settings.stale_after_s:
                return (0.0, False)
            t0 = max(0.0, elapsed)
            t1 = t0 + win
            nxt = self._next_chunk
            cutover_at = (
                nxt.cutover_at_elapsed_s
                if (nxt is not None and nxt.cutover_at_elapsed_s is not None)
                else chunk.duration_s
            )
            delta = 0.0
            has_turn = False
            if not chunk.drive_revoked and chunk.regime == "turning" and chunk.frame_anchors:
                max_t = float(len(chunk.frame_anchors) - 1) / max(1.0, float(chunk.fps))
                hi = min(t1, cutover_at if nxt is not None else max_t, max_t)
                if hi > t0 + 1e-4:
                    delta += _yaw_span_rad(chunk.frame_anchors, t0, hi, chunk.fps)
                    has_turn = True
            if nxt is not None and nxt.regime == "turning" and nxt.frame_anchors and t1 > cutover_at:
                rem = t1 - max(t0, cutover_at)
                nxt_t0 = max(0.0, float(nxt.start_offset_s)) + max(0.0, t0 - cutover_at)
                max_nt = float(len(nxt.frame_anchors) - 1) / max(1.0, float(nxt.fps))
                if rem > 1e-4 and nxt_t0 < max_nt:
                    delta += _yaw_span_rad(nxt.frame_anchors, nxt_t0, min(max_nt, nxt_t0 + rem), nxt.fps)
                    has_turn = True
            return (float(delta), has_turn)

    def active_chunk_meta(self) -> dict[str, Any]:
        """返回当前活跃动作段的目标代号、路径版本与接触可靠性元数据（O(1)）。"""
        now = self._clock()
        with self._lock:
            cur = self._current_chunk
            if cur is None or cur.started_at is None or not self._enabled or self._state != "active":
                return {
                    "goal_id": 0,
                    "path_id": 0,
                    "valid": False,
                    "regime": "idle",
                    "contacts_reliable": False,
                    "contacts_degrade_reason": None,
                }
            elapsed = now - cur.started_at
            valid = not cur.drive_revoked and (elapsed - cur.duration_s) <= self.settings.stale_after_s
            return {
                "goal_id": int(cur.goal_id),
                "path_id": int(cur.path_id),
                "valid": bool(valid),
                "regime": str(cur.regime),
                "contacts_reliable": bool(cur.contacts_reliable),
                "contacts_degrade_reason": cur.contacts_degrade_reason,
                "waypoint_heading": bool(cur.waypoint_heading),
            }

    def clear_prompt(self) -> dict[str, Any]:
        with self._lock:
            self._invalidate_prompt_locked()
            self._queued_after_next = None
            self._urgent_cutover = True
        self._wakeup.set()
        return {"accepted": True, "ardy": self.snapshot()}

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._step_retry_at = 0.0
            self._current_chunk = None
            self._next_chunk = None
            self._queued_after_next = None
            self._blend_from = None
            self._blend_from_chunk = None
            self._blend_from_yaw_offset_rad = 0.0
            self._blend_started_at = None
            self._pending_yaw_handoff_rad = 0.0
            self._invalidate_prompt_locked()
            self._hard_stop_brake = None
            self._hard_stop_footdown = None
            self._active_walk_style_prompt = None
            self._active_walk_style_goal_key = None
            self._active_walk_style_mood = ""
            self._heading_relax_cooldown_chunks = 0
            self._last_prompt = self.settings.default_prompt
            self._last_stabilize_mode = "idle"
            self._pending_reset = True
            self._urgent_cutover = False
            self._chain_len = 0
            self._rising_chain_len = 0
            self._calm_idle_since = None
            self._next_living_idle_wait_s = self._pick_living_idle_wait_s()
            self._session_id = uuid.uuid4().hex
            self._server_head_seq = 0
            self._recenter_pending = None
            self._recenter_attempts = 0
            self._recenter_last_result = None
        self._wakeup.set()
        return {"accepted": True, "ardy": self.snapshot()}

    def _current_context(self) -> MotionContext:
        provider = self._context_provider
        if provider is None:
            return MotionContext()
        try:
            ctx = provider()
            return ctx if isinstance(ctx, MotionContext) else MotionContext()
        except Exception:
            return MotionContext()

    def _active_explicit_prompt_locked(self, now: float) -> str | None:
        if self._explicit_prompt is None:
            return None
        if self._explicit_expires_at is not None and now >= self._explicit_expires_at:
            self._explicit_prompt = None
            self._explicit_expires_at = None
            self._travel_generation = None
            self._drop_prompt_queue_locked()
            if self._gesture_playback == "candidate":
                self._gesture_playback = "expired"
            return None
        return self._explicit_prompt

    def _explicit_prompt_at_locked(self, target_t: float) -> str | None:
        """无副作用查询未来时刻 ``target_t`` 时显式提示词是否仍有效（用于普通预取按下一段中点判过期）。"""
        if self._explicit_prompt is None:
            return None
        if self._explicit_expires_at is not None and target_t >= self._explicit_expires_at:
            return None
        return self._explicit_prompt

    def _activate_chunk_locked(self, chunk: _MotionChunk, now: float) -> None:
        prev_chunk = self._current_chunk
        handoff = float(chunk.yaw_handoff_rad)
        local_yaw = 0.0
        # 若上一段处于 path_chase 连续偏航追踪：
        # - 仅在真正无缝接棒（chunk.seamless_seam=True）时，把 _last_emitted_align_theta 到新段
        #   inherited_heading 的末帧微小余量补齐进 handoff，保持跨段严格伸缩守恒（0° 掉角）；
        # - 若是切目标/重规划后的迟到硬切（not chunk.seamless_seam），旧段已播过 branch_frame，
        #   _last_emitted_align_theta 已推进了 20°–50°，绝不能把过时的 (inherited_heading - _last_emitted)
        #   反灌给 BodyScheduler._yaw_rad 造成单帧 -45° 瞬移甩头！此时保持调度器当前朝向不动（handoff=0），
        #   新段首帧在 retarget 局部系本来就对齐 0° 前向，交给平滑融合自然过渡。
        late_chase_cutover = bool(
            prev_chunk is not None
            and prev_chunk.path_chase
            and chunk.regime in ("walking", "turning")
            and not chunk.seamless_seam
            and not chunk.reanchored
        )
        if late_chase_cutover:
            handoff = 0.0
        elif (
            prev_chunk is not None
            and prev_chunk.path_chase
            and self._last_emitted_align_theta is not None
            and chunk.inherited_heading is not None
            and not chunk.reanchored
        ):
            residual = ((float(chunk.inherited_heading) - self._last_emitted_align_theta + math.pi) % (2.0 * math.pi)) - math.pi
            if prev_chunk.drive_revoked:
                if abs(residual) > 1e-6 and chunk.frames:
                    local_yaw = residual
                    chunk.inherited_heading = self._last_emitted_align_theta
            else:
                handoff += residual
        if (
            chunk.path_chase
            and chunk.frame_anchors
            and float(chunk.start_offset_s) > 1e-6
            and not chunk.reanchored
            and not late_chase_cutover
        ):
            # 若 path_chase 跳过第 0 帧起播，同步把 [0 -> start_offset_s] 的微小 align_theta 差并入 handoff，
            # 确保与 _last_emitted_align_theta 严格伸缩守恒（0° 掉角）。
            start_align = _sample_anchor_yaw(chunk.frame_anchors, max(0.0, float(chunk.start_offset_s)), chunk.fps)
            skip_dy = ((start_align - float(chunk.frame_anchors[0][0]) + math.pi) % (2.0 * math.pi)) - math.pi
            handoff += skip_dy
        if (
            not chunk.seamless_seam
            and not chunk.reanchored
            and prev_chunk is not None
            and prev_chunk.regime == "walking"
            and chunk.regime == "walking"
            and abs(handoff) > math.radians(15.0)
        ):
            # 兜底：同为行走段的非无缝切换绝不允许单帧 >15° 偏航瞬移。
            handoff = 0.0
        plain_idle = chunk.regime == "idle" and not chunk.explicit and not chunk.is_rising
        if prev_chunk is not None and prev_chunk.drive_revoked and abs(handoff) > 1e-6:
            # 上一段驱动已被撤销（软取消或切入原地转向）：禁止把新段首帧 yaw_handoff 灌给 BodyScheduler
            # 造成反方向跳角。
            # - 若上一段是原地转身（root-lock，局部帧已朝向 0°）切入平静待机，新段 retarget 也已对齐 frame0_theta，
            #   绝不可再叠加 local_yaw += handoff 把人凭空拧转几十度；改为对齐上一帧 HMD 局部朝向（0° 跳变）。
            # - 若上一段是行走/弯道，则保留在局部系旋回 +handoff 保持 0° 视觉连续。
            if prev_chunk.regime == "turning" and plain_idle and self._last_sampled_frame is not None and chunk.frames:
                f0_turn_idle = sample_chunk_at(chunk.frames, max(0.0, chunk.start_offset_s), fps=chunk.fps)
                prev_hmd_ti = self._last_sampled_frame.devices.get("hmd")
                new_hmd_ti = f0_turn_idle.devices.get("hmd")
                if prev_hmd_ti is not None and new_hmd_ti is not None:
                    local_yaw += math.remainder(
                        _quat_yaw_rad(prev_hmd_ti.rotation) - _quat_yaw_rad(new_hmd_ti.rotation) - local_yaw,
                        math.tau,
                    )
            else:
                local_yaw += handoff
            handoff = 0.0
        if abs(handoff) > 1e-9:
            # 原子朝向过户：新段局部系已旋转 -handoff，待发给 scheduler._yaw_rad 累加 +handoff 抵消；
            # 同步把上一帧快照也转到新局部系，确保接缝差距检测与跨段融合完全在同坐标系下进行。
            self._pending_yaw_handoff_rad += handoff
            if self._last_sampled_frame is not None:
                self._last_sampled_frame = rotate_frame_yaw(self._last_sampled_frame, -handoff)

        # 若刚从软取消原地收脚切入站定段：
        # 1) 跳过前半段因旧行走历史残留的冗余刹车步，直接从平静双脚着地帧起播；
        # 2) 在局部系把该起播帧的 HMD 朝向对齐到当前 _last_sampled_frame（0° 1P 跳角、0° 取消后转动）；
        # 3) 用两脚落地位置和骨盆共同对齐，裁掉的刹车帧不参与判定。
        fd_plan = self._hard_stop_footdown
        alignment = None
        soft_inplace_handoff = bool(
            self._hard_stop_brake is not None
            and prev_chunk is not None
            and self._hard_stop_brake[2] == prev_chunk.seq
            and fd_plan is not None
            and len(fd_plan) >= 7
            and fd_plan[6]
            and plain_idle
            and self._last_sampled_frame is not None
            and chunk.frames
        )
        if soft_inplace_handoff and self._last_sampled_frame is not None:
            trim_s = _settled_idle_start_offset_s(
                chunk, self.retargeter, min_offset_s=chunk.min_settle_offset_s,
            )
            if trim_s > float(chunk.start_offset_s):
                chunk.start_offset_s = trim_s
            f0_new = sample_chunk_at(chunk.frames, max(0.0, chunk.start_offset_s), fps=chunk.fps)
            prev_hmd = self._last_sampled_frame.devices.get("hmd")
            new_hmd = f0_new.devices.get("hmd")
            if prev_hmd is not None and new_hmd is not None:
                dy_hmd = math.remainder(
                    _quat_yaw_rad(prev_hmd.rotation) - _quat_yaw_rad(new_hmd.rotation) - local_yaw, math.tau,
                )
                local_yaw += max(-math.radians(25.0), min(math.radians(25.0), dy_hmd))
            landed = self._last_sampled_frame.clone()
            stop = fd_plan[7] if len(fd_plan) > 7 else None
            if isinstance(stop, InPlaceStop):
                stop.place_feet(landed, stop.duration_s)
                chunk.landing = (stop, float(fd_plan[3]))
            alignment = plan_stance_alignment(
                landed, f0_new, self.retargeter, yaw=local_yaw,
                pinned_only=None if chunk.landing else str(fd_plan[6][0][0]),
            )
        elif (
            plain_idle and chunk.navigation and chunk.seamless_seam and not chunk.reanchored
            and prev_chunk is not None and prev_chunk.navigation and prev_chunk.stance is not None
            and abs(handoff) < 1e-6
        ):
            # 生成器仍沿原坐标系输出。只继承一次变换，不把上段的落点重新叠加到每段。
            alignment = prev_chunk.stance
        if alignment is not None:
            chunk.frames, chunk.stance = alignment.apply(
                chunk.frames, self.retargeter, start_index=max(0, math.floor(chunk.start_offset_s * chunk.fps)),
            )
        elif abs(local_yaw) > 1e-6:
            chunk.frames = [rotate_frame_yaw(fr, local_yaw) for fr in chunk.frames]
        # 衡量全 6 设备（含双手控制器）的位置接缝差 + HMD 四元数角差 + 稳像模式切换：
        # 同模式真神经接力（<4 cm 且 HMD <5°）走 0 ms 原生直拼不糊动作；跨模式/大角差用动态融合平滑吸收。
        seam_gap_m = 0.0
        hand_gap_m = 0.0
        seam_hmd_ang_deg = 0.0
        mode_changed = bool(prev_chunk is not None and prev_chunk.stabilize_mode != chunk.stabilize_mode)
        if self._last_sampled_frame is not None and chunk.frames:
            f_prev = self._last_sampled_frame
            f_next = sample_chunk_at(chunk.frames, max(0.0, chunk.start_offset_s), fps=chunk.fps)
            for dev in ("hmd", "hip", "left_controller", "right_controller", "left_foot", "right_foot"):
                pa = f_prev.devices[dev].position
                pb = f_next.devices[dev].position
                d = math.sqrt((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 + (pa[2] - pb[2]) ** 2)
                if d > seam_gap_m:
                    seam_gap_m = d
                if dev in ("left_controller", "right_controller") and d > hand_gap_m:
                    hand_gap_m = d
            qa = f_prev.devices["hmd"].rotation
            qb = f_next.devices["hmd"].rotation
            dot = abs(qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3])
            seam_hmd_ang_deg = math.degrees(2.0 * math.acos(min(1.0, max(0.0, dot))))

        if chunk.reanchored:
            blend_ms = max(self.settings.crossfade_ms, self.settings.reanchor_crossfade_ms)
        elif chunk.seamless_seam:
            if seam_gap_m <= 0.04 and seam_hmd_ang_deg <= 5.0 and not mode_changed:
                blend_ms = 0
            elif seam_gap_m <= 0.10 and seam_hmd_ang_deg <= 10.0 and not mode_changed:
                blend_ms = min(self.settings.crossfade_ms, self.settings.seamless_seam_ms)
            elif seam_gap_m <= 0.25 and seam_hmd_ang_deg <= 25.0:
                blend_ms = min(self.settings.crossfade_ms, 220)
            else:
                blend_ms = max(self.settings.crossfade_ms, 340)
        elif chunk.fast_cutover:
            # 移动起停快切路径：仅在手部同样贴合（<= 10 cm）时走 100 ms 快融合；
            # 若刚拍手/挥手切入导致双手存在明显高度/位置差，自动放宽至 260-420 ms 避免硬拽手臂。
            if hand_gap_m > 0.25:
                blend_ms = max(self.settings.crossfade_ms, min(420, int(round(260.0 + 300.0 * hand_gap_m))))
            elif hand_gap_m > 0.10:
                blend_ms = min(self.settings.crossfade_ms, 260)
            elif seam_gap_m <= 0.18 and seam_hmd_ang_deg <= 15.0:
                blend_ms = min(self.settings.crossfade_ms, self.settings.locomotion_crossfade_ms)
            else:
                blend_ms = min(self.settings.crossfade_ms, 240)
            if prev_chunk is not None and prev_chunk.regime == "turning" and chunk.regime == "walking":
                # turning（允许房间尺度偏移）切入 walking（根偏移归零）保底 220 ms 融合，
                # 防止 100 ms 快切把髋部/双脚拉齐瞬间引发下肢微蹲（0.3 s 沉膝）。
                blend_ms = max(blend_ms, min(self.settings.crossfade_ms, 220))
        else:
            blend_ms = (
                max(self.settings.crossfade_ms, 340)
                if (seam_gap_m > 0.25 or seam_hmd_ang_deg > 25.0)
                else self.settings.crossfade_ms
            )
        if soft_inplace_handoff:
            blend_ms = max(blend_ms, 420)

        if self._last_sampled_frame is not None and blend_ms > 0:
            # 仅当上一段融合已结束且未处于硬急停时间制动时，才挂载 prev_chunk 做双段实时动态融合；
            # 若 prev_chunk 被硬制动冻在原位，则直接从 _last_sampled_frame 静态快照平滑淡入新段，避免旧段跳回未来帧。
            was_blending = self._blend_started_at is not None
            was_hard_braked = bool(
                self._hard_stop_brake is not None
                and prev_chunk is not None
                and self._hard_stop_brake[2] == prev_chunk.seq
            )
            self._blend_from = self._last_sampled_frame.clone()
            if chunk.landing is not None:
                # 仅在 finish_landing 仍接管双脚时（未超过 duration_s + 0.15 s）才把融合起点足底对齐到落点，
                # 避免收步早已结束或时间跳过时把旧快照脚位单帧瞬移到终态。
                stop, land_started = chunk.landing
                if (now - land_started) < (stop.duration_s + 0.15):
                    stop.place_feet(self._blend_from, stop.duration_s)
            self._blend_from_chunk = (
                prev_chunk
                if (
                    not was_blending
                    and not was_hard_braked
                    and prev_chunk is not None
                    and prev_chunk.started_at is not None
                    and prev_chunk.frames
                )
                else None
            )
            self._blend_from_yaw_offset_rad = -handoff if self._blend_from_chunk is not None else 0.0
            self._blend_started_at = now
            self._blend_duration_s = blend_ms / 1000.0
        else:
            self._blend_from = None
            self._blend_from_chunk = None
            self._blend_from_yaw_offset_rad = 0.0
            self._blend_started_at = None
            self._blend_duration_s = 0.0
        chunk.started_at = now - max(0.0, float(chunk.start_offset_s))
        self._current_chunk = chunk
        if chunk.path_chase and chunk.frame_anchors:
            self._last_emitted_align_theta = _sample_anchor_yaw(
                chunk.frame_anchors,
                max(0.0, float(chunk.start_offset_s)),
                chunk.fps,
            )
        else:
            self._last_emitted_align_theta = None
        if chunk.gesture_hit and chunk.prompt_generation == self._explicit_generation and self._gesture_result:
            # 慢起手可能在第二段才完成，未播出的预取段不能提前报命中。
            self._gesture_result = {**self._gesture_result, "hit": True}
        if chunk.prompt_generation == self._explicit_generation and self._gesture_playback == "candidate":
            self._gesture_playback = "started"
        elif self._gesture_playback == "started" and chunk.prompt_generation != self._explicit_generation:
            self._gesture_playback = "finished"
        self._state = "active"
        self._last_prompt = chunk.prompt
        self._last_stabilize_mode = chunk.stabilize_mode
        # 新段刚刚激活，不可能是此前被制动的老段（即便 reset_history 把服务端 seq 重置回 1 也必须清掉旧制动）
        if self._hard_stop_brake is not None:
            self._hard_stop_brake = None
            self._hard_stop_footdown = None

    def latest_frame(self) -> FrameState | None:
        """Sample the latest 60 Hz retargeted ARDY frame (O(1), non-blocking)."""
        now = self._clock()
        with self._lock:
            if not self._enabled:
                return None

            # 播放线程必须独立检查到期，不能依赖状态页轮询或生产线程及时返回。
            self._active_explicit_prompt_locked(now)
            # 注意：不再用 _urgent_cutover 抢先推进旧预取段，_urgent_cutover 仅作为生产者触发标志，
            # 新动作算完后会精准切入或按 branch_frame 排程，彻底杜绝切换冻结与漏生成。
            if self._current_chunk is None and self._next_chunk is not None:
                self._activate_chunk_locked(self._next_chunk, now)
                self._next_chunk = self._queued_after_next
                self._queued_after_next = None
            elif self._current_chunk is not None and self._next_chunk is not None:
                assert self._current_chunk.started_at is not None
                elapsed = now - self._current_chunk.started_at
                cutover_at = (
                    self._next_chunk.cutover_at_elapsed_s
                    if self._next_chunk.cutover_at_elapsed_s is not None
                    else self._current_chunk.duration_s
                )
                if elapsed >= cutover_at:
                    self._activate_chunk_locked(self._next_chunk, now)
                    self._next_chunk = self._queued_after_next
                    self._queued_after_next = None

            chunk = self._current_chunk
            if chunk is None or chunk.started_at is None:
                return None

            if (self._urgent_cutover and self._explicit_prompt is not None
                    and self._next_chunk is None and self._hard_stop_brake is None):
                chunk.ease_idle_tail(now)
            elif (
                chunk.regime == "turning"
                and not chunk.explicit
                and self._next_chunk is None
                and self._hard_stop_brake is None
            ):
                chunk.ease_turning_tail(now)
            elapsed = now - chunk.started_at
            brake = self._hard_stop_brake
            braked_live = bool(
                brake is not None
                and brake[2] == chunk.seq
                and (chunk.regime == "walking" or chunk.travel_generation is not None)
            )
            overflow = (now - brake[0]) if (braked_live and brake is not None) else (elapsed - chunk.duration_s)
            if overflow > self.settings.stale_after_s:
                # Producer stalled/offline — drop frame so CompositeIdleSource falls back cleanly.
                self._state = "stale"
                return None

            sample_elapsed = max(0.0, elapsed)
            if braked_live and brake is not None:
                dt_b = max(0.0, now - brake[0])
                span = chunk.stop_span_s
                sample_elapsed = min(chunk.duration_s, brake[1] + span * (1.0 - math.exp(-dt_b / span)))
            frame = sample_chunk_at(chunk.frames, sample_elapsed, fps=chunk.fps)
            # 路径追目标模式（path_chase）：每帧将 ARDY 真实 align_theta 连续变化原子过户给 BodyScheduler._yaw_rad，
            # 与 retarget 内部的 R_y(-align_theta) 逐帧精确抵消，过弯/折线行走时支撑脚对地 0° 拧滑。
            if (
                chunk.path_chase
                and not chunk.drive_revoked
                and chunk.frame_anchors
                and not (brake is not None and brake[2] == chunk.seq)
            ):
                cur_align = _sample_anchor_yaw(chunk.frame_anchors, sample_elapsed, chunk.fps)
                if self._last_emitted_align_theta is not None:
                    dy = ((cur_align - self._last_emitted_align_theta + math.pi) % (2.0 * math.pi)) - math.pi
                    if abs(dy) > 1e-6:
                        dy = max(-math.radians(30.0), min(math.radians(30.0), dy))
                        self._pending_yaw_handoff_rad += dy
                        if self._blend_from_chunk is not None:
                            self._blend_from_yaw_offset_rad -= dy
                        elif self._blend_from is not None:
                            self._blend_from = rotate_frame_yaw(self._blend_from, -dy)
                self._last_emitted_align_theta = cur_align
            if self._blend_from is not None and self._blend_started_at is not None:
                blend_dur = self._blend_duration_s
                if blend_dur > 0.0:
                    progress = (now - self._blend_started_at) / blend_dur
                    if progress < 1.0:
                        # 双段实时动态融合：旧段继续沿原轨迹推进（播完后自然停在末帧，绝不跳回旧快照），
                        # 避免跨段融合期间把旧动作冻成静止雕塑。
                        prev_c = self._blend_from_chunk
                        if prev_c is not None and prev_c.started_at is not None:
                            prev_elapsed = min(prev_c.duration_s, max(0.0, now - prev_c.started_at))
                            from_frame = sample_chunk_at(prev_c.frames, prev_elapsed, fps=prev_c.fps)
                            if abs(self._blend_from_yaw_offset_rad) > 1e-9:
                                from_frame = rotate_frame_yaw(from_frame, self._blend_from_yaw_offset_rad)
                        else:
                            from_frame = self._blend_from
                        frame = crossfade_frames(from_frame, frame, progress)
                    else:
                        self._blend_from = None
                        self._blend_from_chunk = None
                        self._blend_from_yaw_offset_rad = 0.0
                        self._blend_started_at = None
                else:
                    self._blend_from = None
                    self._blend_from_chunk = None
                    self._blend_from_yaw_offset_rad = 0.0
                    self._blend_started_at = None

            # 上身先按原逻辑混合，最后再约束足底，避免旧行走段在融合中把脚拉回去。
            if braked_live and self._hard_stop_footdown is not None:
                frame = _apply_hard_stop_footdown(frame, self._hard_stop_footdown, now, self.retargeter)
            elif chunk.landing is not None:
                stop, started = chunk.landing
                stop.finish_landing(frame, now - started)
            # 调度器不能把转身末尾、待机换脚和原地收脚的脚速视为前进。
            frame.in_place = braked_live or (chunk.regime != "walking" and chunk.travel_generation is None)
            self._last_sampled_frame = frame
            handoff_out = self._pending_yaw_handoff_rad
            if abs(handoff_out) > 1e-9:
                self._pending_yaw_handoff_rad = 0.0
                out_frame = frame.clone()
                out_frame.yaw_handoff_rad = handoff_out
                return out_frame
            return frame

    def _prefetch_lead(self, chunk: _MotionChunk | None) -> float:
        """移动段覆盖实测约 1.1 秒的偶发慢帧，同时只预取一段。"""
        if chunk is None:
            return self._prefetch_s
        if chunk.goal_approach:
            # 自带目标停步的追目标段已包含完整减速到站稳过程；延迟到末段（剩余 <= 0.45 s）再预取，
            # 避免走了一半时导航仍在 following 就提前预取第二段多余的行走。
            return min(0.45, max(0.25, chunk.duration_s * 0.35))
        if chunk.regime == "turning":
            # 原地转身大多在 0.7-1.4 s 内完成；仅保留覆盖单次推理的紧凑预取窗（~0.48-0.62 s），
            # 避免剩余 ~1 s 时浪费 GPU 预取多余的第二段 turning，把随后的 turning->walking 堵死 300+ ms。
            step_s = (self._step_ms / 1000.0) if (self._step_ms and self._step_ms > 0.0) else 0.35
            turn_lead = max(0.45, min(0.62, step_s + 0.16))
            return min(turn_lead, chunk.duration_s * 0.45)
        lead = self._prefetch_s
        if chunk.regime == "walking" and chunk.path_chase and chunk.travel_generation is None and not chunk.is_braking:
            # path_chase 巡航按实测单步耗时自适应紧预取（~0.82–0.95 s，取代硬保底 1.25 s），
            # 把总缓冲压回 ~1.2–1.8 s，显著降低前推超前量与弯道提前抢弯，同时保留 >2.3× 单步容错。
            step_s = (self._step_ms / 1000.0) if (self._step_ms and self._step_ms > 0.0) else 0.36
            lead = max(0.82, min(0.95, step_s + 0.32))
            limit = self.settings.max_moving_chain
            if self._reset_ms and limit > 0 and self._chain_len >= limit:
                lead = max(lead, self._reset_ms / 1000 + .2)
            return min(lead, chunk.duration_s * .55)
        if chunk.regime == "walking" or chunk.travel_generation is not None or chunk.is_braking:
            lead = max(lead, 1.25)
        limit = self.settings.max_idle_chain if chunk.regime == "idle" else self.settings.max_moving_chain
        if self._reset_ms and limit > 0 and self._chain_len >= limit:
            lead = max(lead, self._reset_ms / 1000 + .2)
        return max(self.settings.prefetch_lead_s, min(lead, chunk.duration_s * .8))

    def snapshot(self) -> dict[str, Any]:
        now = self._clock()
        with self._lock:
            explicit = self._active_explicit_prompt_locked(now)
            remaining = 0.0
            cur = self._current_chunk
            if cur is not None and cur.started_at is not None:
                remaining = max(0.0, cur.duration_s - (now - cur.started_at))
            if self._next_chunk is not None:
                remaining += self._next_chunk.duration_s
            return {
                "enabled": self._enabled,
                "state": self._state if self._enabled else "disabled",
                "service_url": self.settings.service_url,
                "service_ready": self._service_ready,
                "retry_after_s": round(max(0., self._step_retry_at - now), 3),
                "path_waypoints_supported": self._path_waypoints_supported,
                "path_chase_active": bool(cur is not None and cur.started_at is not None and cur.path_chase),
                "goal_approach_active": bool(cur is not None and cur.started_at is not None and cur.goal_approach),
                "last_waypoint_heading": bool(self._last_waypoint_heading),
                "footdown_degrade_reason": self._last_footdown_degrade_reason,
                "text_encoder_mode": self._text_encoder_mode,
                "hmd_stabilize": self.settings.hmd_stabilize,
                "stabilize_mode": self._last_stabilize_mode,
                "navigation_settle": bool(cur and cur.navigation and cur.regime != "walking"),
                "active_prompt": self._last_prompt if self._enabled else None,
                "travel_plan": self._travel_plan,
                "explicit_prompt": explicit,
                "chunks_generated": self._chunks_generated,
                "chain_len": self._chain_len,
                "reanchor_count": self._reanchor_count,
                "rejected_chunks": self._rejected_chunks,
                "last_reject_reason": self._last_reject_reason,
                "retry_count": self._retry_count,
                "last_retry_reason": self._last_retry_reason,
                "last_generation_ms": self._last_generation_ms,
                "step_roundtrip_ms": self._step_ms,
                "history_free_ms": self._reset_ms,
                "prefetch_s": round(self._prefetch_lead(self._current_chunk), 3),
                "wrist_repairs": self._wrist_repairs,
                "gesture_result": self._gesture_result,
                "settle_gesture_result": self._settle_gesture_result,
                "wrist_constraints": None,  # 保留旧版状态字段，原生手势不指定腕部路点。
                "gesture_playback": self._gesture_playback,
                "buffer_remaining_s": round(remaining, 3),
                "last_error": self._last_error,
                "living_idle": self._living_idle_enabled,
                "living_idle_count": self._living_idle_count,
                "world_scale": round(self._current_world_scale(), 4),
                "world_stride_scale": round(self._world_stride_scale(), 4),
                "living_idle_active": bool(
                    self._current_chunk is not None and self._current_chunk.is_living_idle
                ),
                "recenter": {
                    "pending": self._recenter_pending is not None,
                    "active": bool(cur is not None and cur.recenter),
                    "attempts": int(self._recenter_attempts),
                    "last_result": self._recenter_last_result,
                    "last_distance_m": round(float(self._recenter_last_distance_m), 3),
                    "last_residual_m": (
                        None if self._recenter_last_residual_m is None
                        else round(float(self._recenter_last_residual_m), 3)
                    ),
                    "trigger_m": _RECENTER_TRIGGER_M,
                    "max_step_m": _RECENTER_MAX_STEP_M,
                    "max_attempts": _RECENTER_MAX_ATTEMPTS,
                },
            }

    def step_once_for_test(self) -> bool:
        """Execute one producer iteration synchronously (for deterministic unit tests)."""
        return self._produce_once()

    def _check_travel_path(
        self, anchors: list[tuple[float, tuple[float, float]]], fps: float,
        scale: float, heading: float,
    ) -> dict[str, Any] | None:
        """只规划从骨架剥离的位移；局部换重心不占用导航路径。"""
        if self._path_limit is None or len(anchors) < 2:
            return None
        x0, z0 = anchors[0][1]
        sn, cs = math.sin(heading), math.cos(heading)
        path = [(((x-x0)*sn + (z-z0)*cs)*scale, (-(x-x0)*cs + (z-z0)*sn)*scale)
                for _, (x, z) in anchors]
        length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        if length < 0.02:
            return None
        # 终点外保留与实时复核相同的停车余量。不能把弧线直接连成穿墙的弦。
        for f, r in reversed(path[:-1]):
            df, dr = path[-1][0]-f, path[-1][1]-r
            d = math.hypot(df, dr)
            if d >= 0.015:
                margin = 0.45 + 0.35 * min(1.6, length * fps / len(path))
                path.append((path[-1][0]+margin*df/d, path[-1][1]+margin*dr/d))
                break
        try:
            free, reason = self._path_limit(path)
        except Exception:
            free, reason = 0.0, "path_check_failed"
        if reason is None:
            return None
        # 约束重采样只沿首段切线，重采样的实际轨迹仍须再次过地图检查。
        f, r = next(((f, r) for f, r in path if math.hypot(f, r) >= 0.10), path[-1])
        duration = len(anchors) / fps
        travel = min(length, max(0.0, free - 0.55) / (1.0 + 0.35 / duration))
        speed = min(1.35, travel / duration) if travel >= 0.20 else 0.0
        k = speed / max(1e-6, math.hypot(f, r))
        return {"reason": reason, "free_m": round(free, 3), "requested_m": round(length, 3),
                "forward": f*k, "right": r*k}

    def _defer_service_locked(self) -> None:
        # 唤醒事件只能提示上下文已变，不能绕过重试间隔去轮询正在预热的服务。
        self._service_ready = False
        self._step_retry_at = self._clock() + min(5., 1. + .5 * self._consecutive_failures)

    def _step_failed_locked(self, error: Exception, *, offline: bool = False) -> None:
        """仅收到新的有效推理结果才能恢复，避免存活探针反复清空失败计数。"""
        self._consecutive_failures += 1
        self._last_error = str(error)[:240]
        if (offline or isinstance(error, ConnectionError) or self._consecutive_failures >= 3
                or "generator_failed:" in self._last_error or "generator_process_unavailable" in self._last_error):
            self._defer_service_locked()
            self._state = "offline"
        else:
            self._state = "error"

    def _request_step(self, payload: dict[str, Any], session_id: str) -> Mapping[str, Any] | None:
        """首次推理与质量重试共用故障处理。只有能重定向的结果才清除故障记录。"""
        try:
            resp = self.client.step(payload, timeout_s=self.settings.timeout_s)
            pose = resp.get("pose")
            if (not resp.get("ok") or not isinstance(pose, Mapping)
                    or "root_positions" not in pose or "local_rot_mats" not in pose):
                raise RuntimeError(f"invalid /pcvr/step response: {resp.get('error') or 'missing pose'}")
            seq = int(resp.get("seq") or 0)
        except Exception as exc:
            with self._lock:
                if session_id == self._session_id and self._enabled:
                    self._step_failed_locked(exc)
            return None
        with self._lock:
            if session_id != self._session_id or not self._enabled:
                return None
            if resp.get("committed", True) and seq > 0:
                self._server_head_seq = seq
        return resp

    def _produce_once(self, retry: tuple[int, dict[str, Any]] | None = None) -> bool:
        now = self._clock()
        with self._lock:
            if not self._enabled or now < self._step_retry_at:
                return False
            pending_reset = self._pending_reset
            session_id = self._session_id
            prev_server_head_seq = self._server_head_seq
            cur = self._current_chunk
            explicit_now = self._active_explicit_prompt_locked(now)
            nxt = self._next_chunk
            explicit_gen = self._explicit_generation
            walk_gen = self._walk_generation
            turn_gen = self._turn_generation
            travel_gen = self._travel_generation
            if retry is not None and (retry[0] != explicit_gen or explicit_now is None):
                return False
            urgent = self._urgent_cutover or retry is not None
            service_ready = self._service_ready
            gen_ms_ema = self._gen_ms_ema
            # 普通续段预取按“下一段播放中点（now + cur_rem + 0.5*dur）”判断显式提示词是否已到期：
            # 若下一段大半时间都在截止点之后，直接切回待机/起身段，杜绝 5s 鞠躬多甩出第 3 段重复动作。
            if not urgent and cur is not None and cur.started_at is not None and explicit_now is not None:
                cur_rem_for_exp = max(0.0, cur.duration_s - (now - cur.started_at))
                explicit = self._explicit_prompt_at_locked(now + cur_rem_for_exp + 0.5 * cur.duration_s)
            else:
                explicit = explicit_now

        ctx = self._current_context()
        prompt, stab_mode, regime = compile_motion_directive(
            ctx,
            explicit_prompt=explicit,
            default_prompt=self.settings.default_prompt,
        )
        # 离开待机进入新一轮行走/转向或显式动作时，重置到达后回中的尝试预算。
        if (ctx.nav_mode != "idle" or ctx.navigation or explicit is not None
                or abs(float(ctx.v_fwd_mps)) > 0.05 or abs(float(ctx.v_right_mps)) > 0.05):
            with self._lock:
                self._recenter_attempts = 0
                self._recenter_pending = None

        # 若硬急停后导航/用户迅速恢复行走，立即无缝解冻时间制动并把当前段 started_at 对齐到制动落点，绝不卡死在旧制动帧。
        ordinary_walk = regime == "walking" and explicit is None
        ordinary_turn = regime == "turning" and explicit is None
        if regime == "walking":
            with self._lock:
                if ordinary_walk and walk_gen != self._walk_generation:
                    return True
                if self._resume_walk_locked(now) and explicit is None:
                    self._urgent_cutover = False
                    urgent = False

        # Trigger immediate neural cutover whenever locomotion regime, gait direction, or speed tier
        # changes (e.g. idle <-> walking <-> turning, walk_back <-> walk_fwd <-> strafe, or walk -> run),
        # even if a stale prefetched `nxt` chunk from the previous regime/direction already exists!
        live_speed = math.hypot(float(ctx.v_fwd_mps), float(ctx.v_right_mps))
        path_target = ctx.path_target if isinstance(ctx.path_target, Mapping) else None
        req_goal_id = int(path_target.get("goal_id") or 0) if path_target is not None else 0
        req_path_id = int(path_target.get("path_id") or 0) if path_target is not None else 0
        raw_goal_xy = path_target.get("goal_xy_m") if path_target is not None else None
        req_goal_xy: tuple[float, float] | None = None
        if isinstance(raw_goal_xy, (list, tuple)) and len(raw_goal_xy) >= 2:
            try:
                gx_v, gy_v = float(raw_goal_xy[0]), float(raw_goal_xy[1])
                if math.isfinite(gx_v) and math.isfinite(gy_v):
                    req_goal_xy = (gx_v, gy_v)
            except (TypeError, ValueError):
                req_goal_xy = None
        same_goal_landing = bool(
            cur is not None
            and cur.goal_approach
            and cur.goal_xy_m is not None
            and req_goal_xy is not None
            and math.hypot(req_goal_xy[0] - cur.goal_xy_m[0], req_goal_xy[1] - cur.goal_xy_m[1]) < 0.30
        )
        path_id_changed = bool(req_path_id > 0 and cur is not None and cur.path_id > 0 and req_path_id != cur.path_id)
        goal_id_changed = bool(req_goal_id > 0 and cur is not None and cur.goal_id > 0 and req_goal_id != cur.goal_id)
        cur_elapsed_now = (
            max(0.0, now - cur.started_at)
            if (cur is not None and cur.started_at is not None)
            else 0.0
        )
        cur_rem_now = max(0.0, cur.duration_s - cur_elapsed_now) if cur is not None else 0.0
        cur_root_speed_now = _sample_chunk_peak_speed_mps(cur, cur_elapsed_now, horizon_s=0.60)
        cruise_path_diverged = True
        if path_id_changed and not goal_id_changed and cur is not None and not cur.goal_approach:
            # 探索过弯时建图与局部子图会频繁递增 path_id：必须把新路径偏航角与「当前段自身剩余计划弯度」对比，
            # 而非与直线 0° 对比；同向续弯且偏差 <24° 时绝不每 0.35 s 腰斩正在顺滑播放的 2 s 步态。
            hdg08, hdg15, _lat08, _lat15, st_dist = _path_target_local_metrics(path_target)
            entering_goal_horizon = bool(
                path_target is not None
                and bool(path_target.get("reaches_goal"))
                and float(path_target.get("remaining_m") or 99.0) <= 2.10
            )
            if cur.started_at is not None:
                cur_plan_08, cur_plan_15 = _chunk_remaining_chord_angles_deg(cur, cur_elapsed_now)
            else:
                cur_plan_15 = 0.5 * float(cur.chase_turn_deg)
                cur_plan_08 = cur_plan_15 * 0.53
            err08 = abs(hdg08 - cur_plan_08)
            err15 = abs(hdg15 - cur_plan_15)
            sign_flipped = bool(
                abs(hdg15) >= 20.0
                and abs(cur_plan_15) >= 10.0
                and (hdg15 * cur_plan_15) < 0.0
            )
            cruise_path_diverged = bool(
                entering_goal_horizon
                or err08 >= 20.0
                or err15 >= 18.0
                or sign_flipped
                or (st_dist is not None and st_dist <= 1.25 and abs(cur_plan_15) < 15.0)
            )
        # 同步校验已预取的 _next_chunk 是否已被新路径或局部子图甩偏：
        # 避免 cur 尚在阈值内但 _next_chunk 仍是 1–2 秒前旧弯道，播到接棒瞬间盲拐撞墙。
        if (
            nxt is not None
            and nxt.regime == "walking"
            and nxt.path_chase
            and regime == "walking"
            and explicit is None
            and path_target is not None
        ):
            nxt_goal_mismatch = bool(req_goal_id > 0 and nxt.goal_id > 0 and nxt.goal_id != req_goal_id)
            nxt_local_ego_toggled = bool(bool(path_target.get("local_ego_active")) != bool(nxt.local_ego_active))
            nxt_ga_mismatch = bool(
                (
                    nxt.goal_approach
                    and (not bool(path_target.get("reaches_goal")) or float(path_target.get("remaining_m") or 0.0) > 1.85)
                )
                or (
                    not nxt.goal_approach
                    and bool(path_target.get("reaches_goal"))
                    and float(path_target.get("remaining_m") or 99.0) <= 2.10
                )
            )
            nxt_path_diverged = nxt_goal_mismatch or nxt_local_ego_toggled or nxt_ga_mismatch
            if (
                not nxt_path_diverged
                and req_path_id > 0
                and nxt.path_id > 0
                and nxt.path_id != req_path_id
                and not nxt.goal_approach
            ):
                proj_pt = path_target
                if cur is not None and cur.regime == "walking" and cur.started_at is not None:
                    nxt_cut_el = (
                        float(nxt.cutover_at_elapsed_s)
                        if nxt.cutover_at_elapsed_s is not None
                        else cur.duration_s
                    )
                    if nxt_cut_el > cur_elapsed_now + 0.04:
                        proj_pt, _ = project_path_target_for_branch(
                            path_target,
                            cur,
                            cur_elapsed_now,
                            nxt_cut_el,
                            approved_vel_scale=float(path_target.get("approved_vel_scale", 1.0)),
                            approved_yaw_scale=float(path_target.get("approved_yaw_scale", 1.0)),
                        )
                nh08, nh15, _, _, _ = _path_target_local_metrics(proj_pt)
                np08, np15 = _chunk_remaining_chord_angles_deg(nxt, max(0.0, float(nxt.start_offset_s)))
                nxt_sign_flip = bool(abs(nh15) >= 18.0 and abs(np15) >= 10.0 and (nh15 * np15) < 0.0)
                if abs(nh08 - np08) >= 16.0 or abs(nh15 - np15) >= 15.0 or nxt_sign_flip:
                    nxt_path_diverged = True
            if nxt_path_diverged:
                with self._lock:
                    if self._next_chunk is nxt:
                        self._next_chunk = None
                        self._queued_after_next = None
                nxt = None

        path_replanned = bool(
            cur is not None
            and cur.path_chase
            and not same_goal_landing
            and regime == "walking"
            and explicit is None
            and (
                (path_id_changed and (cur.goal_approach or goal_id_changed or cruise_path_diverged))
                or (
                    cur.goal_approach
                    and path_target is not None
                    and (
                        not bool(path_target.get("reaches_goal"))
                        or float(path_target.get("remaining_m") or 0.0) > 1.85
                    )
                )
            )
        )
        with self._lock:
            _hard_stop_now = now <= self._hard_stop_until
            _soft_inplace_now = now <= self._soft_inplace_stop_until
            _wp_sup_now = self._path_waypoints_supported
        goal_approach_urgent = bool(
            cur is not None
            and cur.regime == "walking"
            and cur.navigation
            and _wp_sup_now
            and not cur.goal_approach
            and cur.started_at is not None
            and cur_rem_now > 0.65
            and regime == "walking"
            and explicit is None
            and path_target is not None
            and bool(path_target.get("reaches_goal"))
            and float(path_target.get("remaining_m") or 99.0) <= 1.95
        )
        # 若 goal_approach 段已在前半段提前落稳停步（如探索换远前沿、定位回跳或小幅欠走），
        # 但导航仍在 walking 且本段还剩 > 0.25 s 站立尾帧，立刻触发补迈步，绝不走廊中停并播空 buf=0.00。
        goal_undershoot_resume = bool(
            cur is not None
            and cur.goal_approach
            and cur.started_at is not None
            and cur_rem_now > 0.25
            and regime == "walking"
            and explicit is None
            and (
                (cur.goal_arrive_s is not None and cur_elapsed_now >= cur.goal_arrive_s + 0.10)
                or (cur_elapsed_now >= 0.40 and cur_root_speed_now <= 0.18)
            )
        )
        # 若当前段已自带目标点前自然减速落脚（goal_approach）且未触发硬急停/原地软停，
        # 并且已到达或临近段内站稳区（或驱动未被中途撤销），导航宣布 arrived 切回 idle 时直接自然站稳收尾；
        # 若中途软取消时本段仍有活跃迈步速度，必须立刻切出原位收步，绝不让旧 walking 段继续空播 1.4 s 滑脚。
        goal_already_settling = bool(
            cur is not None
            and cur.goal_approach
            and (
                not cur.drive_revoked
                or (cur.goal_arrive_s is not None and cur_elapsed_now >= (cur.goal_arrive_s - 0.15))
                or cur_root_speed_now <= 0.18
            )
        )
        goal_landing_in_progress = bool(
            goal_already_settling
            and regime == "idle"
            and explicit is None
            and not _hard_stop_now
            and not _soft_inplace_now
        )
        speed_diverged = (
            cur is not None
            and cur.regime == "walking"
            and regime == "walking"
            and not cur.path_chase
            and abs(live_speed - cur.target_speed_mps) >= 1.45
        )
        same_walking_prompt_tier = (
            cur is not None
            and cur.regime == "walking"
            and regime == "walking"
            and _same_walking_prompt_tier(cur.prompt, prompt)
        )
        nxt_same_walking_tier = (
            nxt is not None
            and nxt.regime == "walking"
            and regime == "walking"
            and _same_walking_prompt_tier(nxt.prompt, prompt)
        )
        # 若当前 turning 段已在前半段转完并在后半段进入静止尾帧（未来 0.60 s 同向净偏航 < 4° 且剩余 > 0.55 s），
        # 立即触发续转分支，避免站在原地干等 0.6–1.1 s。
        turn_tail_exhausted = False
        if (
            cur is not None
            and cur.regime == "turning"
            and regime == "turning"
            and explicit is None
            and cur.started_at is not None
            and cur_elapsed_now >= 0.65
            and cur_rem_now > 0.55
            and nxt is None
            and cur.frame_anchors
            and abs(float(ctx.yaw_rate_rps)) >= 0.25
        ):
            want_sgn = 1.0 if float(ctx.yaw_rate_rps) > 0.0 else -1.0
            up_hi = min(cur.duration_s, cur_elapsed_now + 0.60)
            up_deg = math.degrees(_yaw_span_rad(cur.frame_anchors, cur_elapsed_now, up_hi, cur.fps)) * want_sgn
            if up_deg < 4.0:
                turn_tail_exhausted = True
        active_mismatch = (
            cur is not None
            and explicit is None
            and not goal_landing_in_progress
            and (
                cur.regime != regime
                or (cur.drive_revoked and (ordinary_walk or ordinary_turn))
                or (ordinary_walk and cur.navigation != ctx.navigation)
                or path_replanned
                or goal_approach_urgent
                or goal_undershoot_resume
                or turn_tail_exhausted
                or (
                    not cur.explicit
                    and not (cur.is_braking and regime == "idle")
                    and not (cur.is_stop_settle and regime == "idle")
                    and not (cur.is_rising and regime == "idle")
                    and not (cur.is_living_idle and regime == "idle")
                    and not same_walking_prompt_tier
                    and cur.prompt != prompt
                )
                or speed_diverged
            )
        )
        nxt_already_matches = (
            nxt is not None
            and nxt.regime == regime
            and (not ordinary_walk or nxt.navigation == ctx.navigation)
            and (not path_replanned or nxt.path_id == req_path_id)
            and (not goal_approach_urgent or nxt.goal_approach)
            and (
                explicit is not None
                or (
                    not nxt.explicit
                    and (
                        nxt.prompt == prompt
                        or nxt_same_walking_tier
                        or (nxt.is_braking and regime == "idle")
                        or (nxt.is_stop_settle and regime == "idle")
                        or (nxt.is_rising and regime == "idle")
                        or (nxt.is_living_idle and regime == "idle")
                    )
                )
            )
            and (regime != "walking" or nxt.path_chase or abs(live_speed - nxt.target_speed_mps) < 1.10)
        )
        regime_changed = bool(active_mismatch and not nxt_already_matches)
        if cur is not None and getattr(cur, "recenter", False) and cur.started_at is not None:
            # 回中段按自己的 prompt 播放到预取窗再被正常待机替换；中途不能因 prompt 不匹配被截断。
            if cur.duration_s - (now - cur.started_at) > self._prefetch_lead(cur):
                active_mismatch = False
                regime_changed = False

        spec_turn_exit = (
            _plan_speculative_turn_exit(cur, cur_elapsed_now, ctx)
            if (
                not pending_reset
                and not urgent
                and not regime_changed
                and not _hard_stop_now
                and not _soft_inplace_now
                and _wp_sup_now
                and explicit is None
                and nxt is None
                and cur is not None
                and cur.regime == "turning"
                and regime == "turning"
            )
            else None
        )
        speculative_turn_exit = False
        spec_bf: int | None = None
        spec_exit_t: float = 0.0
        if spec_turn_exit is not None:
            spec_bf, spec_exit_t, path_target = spec_turn_exit
            speculative_turn_exit = True
            live_speed = max(0.75, float(path_target.get("cruise_speed_mps") or 1.2))
            walk_ctx_spec = MotionContext(
                v_fwd_mps=live_speed,
                v_right_mps=0.0,
                yaw_rate_rps=0.0,
                nav_mode="walking",
                mood=ctx.mood,
                navigation=True,
                path_target=path_target,
            )
            prompt, stab_mode, regime = compile_motion_directive(
                walk_ctx_spec,
                explicit_prompt=None,
                default_prompt=self.settings.default_prompt,
            )
            ordinary_walk = True
            ordinary_turn = False
            ctx = walk_ctx_spec

        if cur is not None and not (pending_reset or urgent or regime_changed or speculative_turn_exit):
            eff_lead = self._prefetch_lead(cur)
            if goal_landing_in_progress:
                # 已确认到达/进入落稳收尾（regime 已是 idle）：放宽预取提前量到 ~0.90 s，
                # 避免只剩 0.45 s 才开始生成下一段待机而在慢帧时播空 buf=0.00 僵冻。
                eff_lead = max(eff_lead, min(max(0.85, self._prefetch_s), cur.duration_s * 0.70))
            elif (
                cur.goal_approach
                and regime == "walking"
                and (
                    cur_root_speed_now <= 0.25
                    or (path_target is not None and float(path_target.get("remaining_m") or 0.0) > 1.10)
                )
            ):
                # 探索/欠走期间 goal_approach 段已减速但导航仍在续走：恢复正常预取提前量避免播空 buf=0.00。
                eff_lead = max(eff_lead, min(max(0.95, self._prefetch_s), cur.duration_s * 0.70))
            elif (
                cur.regime == "turning"
                and regime == "turning"
                and (ctx.turn_remaining_deg is None or ctx.turn_remaining_deg > 42.0)
            ):
                # 持续避障扫转/大角原地转身时，将续转预取窗放宽到 0.78 s，覆盖偶发 2 抽重试不断粮；
                # 临近对准（<=42°）仍保持紧凑预取窗让出 GPU 秒切 walking。
                eff_lead = max(eff_lead, min(0.78, cur.duration_s * 0.55))
            if (nxt is not None or cur.started_at is None
                    or cur.duration_s - (now - cur.started_at) > eff_lead):
                return False
            # 原地转身已接近对准且当前段剩余帧足以跨过 22° 退出阈值时，不再浪费 GPU 预取第二段 turning，
            # 保持 GPU 空闲以便退出转向瞬间 0 ms 排队立即启动 walking 段。
            if (
                cur.regime == "turning"
                and regime == "turning"
                and cur_rem_now > 0.25
                and cur.frame_anchors
                and ctx.turn_remaining_deg is not None
                and ctx.turn_remaining_deg <= 38.0
                and abs(float(ctx.yaw_rate_rps)) >= 0.25
            ):
                want_sgn_p = 1.0 if float(ctx.yaw_rate_rps) > 0.0 else -1.0
                rem_turn_deg = (
                    math.degrees(_yaw_span_rad(cur.frame_anchors, cur_elapsed_now, cur.duration_s, cur.fps))
                    * want_sgn_p
                )
                if rem_turn_deg >= max(6.0, float(ctx.turn_remaining_deg) - 22.0):
                    return False
            # 已知未来 0.95 m 内存在 >=85° 折返急弯且当前段仍有 >0.40 s 缓冲时，不再浪费 GPU 预取多余的 2 s 行走段，
            # 保持 GPU 空闲以便抵达弯口瞬间 0 ms 排队立即启动 turning 段。
            if (
                cur.regime == "walking"
                and regime == "walking"
                and cur_rem_now > 0.40
                and path_target is not None
            ):
                st_dist = path_target.get("sharp_turn_dist_m")
                st_rad = abs(float(path_target.get("sharp_turn_rad") or 0.0))
                if st_dist is not None and 0.0 <= float(st_dist) <= 0.95 and st_rad >= math.radians(85.0):
                    return False

        if not service_ready:
            try:
                health = self.client.health(timeout_s=min(1.5, self.settings.timeout_s))
            except Exception as exc:
                with self._lock:
                    if session_id == self._session_id and self._enabled:
                        self._step_failed_locked(exc, offline=True)
                return False
            ready = bool(health.get("ready"))
            pcvr_ok = bool(health.get("pcvr_supported", True))
            with self._lock:
                if session_id != self._session_id or not self._enabled:
                    return False
                self._text_encoder_mode = health.get("text_encoder_mode")
                self._path_waypoints_supported = bool(health.get("pcvr_path_waypoints", False))
                self._joint_targets_supported = bool(health.get("pcvr_joint_targets", False))
                self._root_y_supported = bool(health.get("pcvr_root_y", False))
                if not pcvr_ok:
                    self._state = "error"
                    self._last_error = "motion-service does not support /pcvr/step"
                    self._consecutive_failures += 1
                    self._defer_service_locked()
                    return False
                if not ready:
                    self._defer_service_locked()
                    self._state = "error" if health.get("state") == "failed" else "loading"
                    if health.get("error"):
                        self._last_error = str(health["error"])[:240]
                    return False
                instance = health.get("instance")
                if isinstance(instance, str) and instance:
                    if self._service_instance is not None and instance != self._service_instance:
                        # 独立服务整体重启才会丢失历史。单独恢复推理进程仍能接续主进程内的 CPU 历史。
                        self._server_head_seq = prev_server_head_seq = 0
                        self._pending_reset = pending_reset = True
                        self._next_chunk = nxt = None
                        self._queued_after_next = None
                    self._service_instance = instance

        # 周期性洁净重锚：限制自回归链条长度（待机默认 10 段 ≈ 20s，移动 15 段 ≈ 30s），
        # 彻底防止长时自回归累积漂移导致弯腰与高频抽搐；切回洁净先验时走平滑淡入淡出。
        with self._lock:
            chain_len = self._chain_len
            rising_chain_len = self._rising_chain_len
            hard_stop_active = now <= self._hard_stop_until
            soft_inplace_active = now <= self._soft_inplace_stop_until
            hard_stop_brake = self._hard_stop_brake
            hard_stop_footdown = self._hard_stop_footdown
            joint_targets_supported = self._joint_targets_supported
            root_y_supported = self._root_y_supported
            wp_supported = self._path_waypoints_supported
        # ---- ARDY 主动回中步态：到达/待机后残余超阈值时，用原生 waypoints + 脚关节约束让模型真的走一小步 ----
        recenter_plan = None
        with self._lock:
            pending_recenter = self._recenter_pending
            recenter_attempts = self._recenter_attempts
            recenter_cooldown_until = self._recenter_cooldown_until
            if pending_recenter is not None:
                if (cur is not None and pending_recenter.get("branch_seq") == cur.seq
                        and not cur.explicit and cur.regime == "idle"):
                    recenter_plan = pending_recenter
                else:
                    self._recenter_pending = None
            moving_for_recenter = bool(
                ctx.nav_mode != "idle" or ctx.navigation
                or abs(float(ctx.v_fwd_mps)) > 0.05 or abs(float(ctx.v_right_mps)) > 0.05
            )
            if moving_for_recenter or explicit is not None:
                self._recenter_attempts = 0
                recenter_attempts = 0
                self._recenter_pending = None
                recenter_plan = None
            elif (recenter_plan is None
                    and math.hypot(*ctx.recenter_offset_local_xz) < _RECENTER_TRIGGER_M):
                self._recenter_attempts = 0
                recenter_attempts = 0
        if (
            recenter_plan is None
            and cur is not None and cur.regime == "idle" and not cur.recenter and not cur.explicit
            and cur.started_at is not None
            and not pending_reset and not hard_stop_active and hard_stop_brake is None and not soft_inplace_active
            and ctx.nav_mode == "idle" and not ctx.navigation and explicit is None
            and wp_supported and joint_targets_supported
            and now >= recenter_cooldown_until
            and recenter_attempts < _RECENTER_MAX_ATTEMPTS
            and cur.duration_s - (now - cur.started_at) <= max(0.30, min(1.0, float(self.settings.prefetch_lead_s)))
        ):
            pivot_lx, pivot_lz = ctx.recenter_pivot_local_xz
            tail = cur.frames[-1] if cur.frames else None
            if tail is not None:
                res_x = float(tail.root_offset_xz[0]) + float(pivot_lx)
                res_z = float(tail.root_offset_xz[1]) + float(pivot_lz)
                res_norm = math.hypot(res_x, res_z)
                if res_norm >= _RECENTER_TRIGGER_M:
                    step = min(res_norm, _RECENTER_MAX_STEP_M)
                    scale = step / res_norm
                    delta = (-res_x * scale, -res_z * scale)
                    wps, jts = plan_recenter_targets(
                        tail, self.retargeter, delta, frames=40, fps=20.0,
                        include_root_y=root_y_supported,
                    )
                    if wps and jts:
                        recenter_plan = {
                            "branch_seq": int(cur.seq),
                            "branch_frame": max(1, len(cur.frames)),
                            "waypoints_local": wps,
                            "joint_targets": jts,
                            "distance_m": float(step),
                            "residual_m": float(res_norm),
                            "delta_local_xz": delta,
                            "created_at": float(now),
                        }
                        with self._lock:
                            self._recenter_pending = recenter_plan
        if recenter_plan is not None:
            urgent = True
            prompt = _RECENTER_PROMPT
            regime = "idle"
        chain_limit = self.settings.max_idle_chain if regime == "idle" else self.settings.max_moving_chain
        periodic_reanchor = (
            not pending_reset
            and not regime_changed
            and explicit is None
            and chain_limit > 0
            and chain_len >= chain_limit
        )
        do_reset = bool(pending_reset or periodic_reanchor)
        expressive_stationary = bool(explicit is not None and regime == "idle")
        settling = bool(hard_stop_brake and cur and cur.travel_generation is not None
                        and hard_stop_brake[2] == cur.seq and regime == "idle" and explicit is None)
        if settling and not pending_reset:
            # 收步优先沿真实历史续接，不能碰巧遇到周期重锚就丢掉当前姿态。
            periodic_reanchor = do_reset = False
        if retry is not None and not expressive_stationary:
            return False

        # 先确定本次神经分支的目标段与帧号，便于准确检查分支瞬间的骨盆高度（平躺/坐地/深蹲自然起身过渡）。
        branch_frame: int | None = None
        branch_seq: int | None = None
        branch_target: _MotionChunk | None = cur
        if not pending_reset and cur is not None:
            if speculative_turn_exit and isinstance(spec_bf, int) and cur.seq > 0:
                branch_target = cur
                branch_frame = spec_bf
                branch_seq = cur.seq
            elif (urgent or regime_changed) and cur.started_at is not None and cur.seq > 0:
                cur_elapsed = max(0.0, now - cur.started_at)
                cur_rem = cur.duration_s - cur_elapsed
                # 显式表演切段按实测 GPU 耗时 EMA 动态收敛提前量（+110 ms 吸收 LAS2 并发抖动），
                # 取消 %4 凑整对齐原生 ARDY 任意帧分支；移动起停同样用紧动态提前量精准命中神经接缝。
                expressive_urgent = bool(urgent and (explicit is not None or not regime_changed))
                fps_cur = max(1.0, cur.fps)
                frame_ms = 1000.0 / fps_cur
                if expressive_urgent:
                    max_lead = max(4, int(self.settings.branch_lead_frames))
                    lead = (
                        min(max_lead, max(4, int(math.ceil((gen_ms_ema + 110.0) / frame_ms))))
                        if gen_ms_ema is not None
                        else max_lead
                    )
                else:
                    base_lead = max(4, int(self.settings.locomotion_branch_lead_frames))
                    lead = (
                        min(max(6, base_lead + 2), max(base_lead, int(math.ceil((gen_ms_ema + 60.0) / frame_ms))))
                        if gen_ms_ema is not None
                        else base_lead
                    )
                lead_s = lead / fps_cur
                # 零冻结无缝接棒：若旧段 cur 只剩 < 0.48 s 且已预取好连续续段 nxt，
                # GPU 推理期间 cur 必然自然滚进 nxt，因此直接从 nxt 的对应前瞻帧分支，
                # 播放侧 0 ms 断粮，新动作在 nxt 播放时精准落地！
                if (
                    expressive_urgent
                    and not settling
                    and cur_rem < 0.48
                    and nxt is not None
                    and nxt.seq > 0
                    and nxt.cutover_at_elapsed_s is None
                ):
                    branch_target = nxt
                    overflow_frames = int(math.ceil(max(0.0, lead_s - max(0.0, cur_rem)) * max(1.0, nxt.fps)))
                    max_nxt = max(1, len(nxt.frames))
                    branch_frame = min(max_nxt, max(1, overflow_frames))
                    branch_seq = nxt.seq
                elif (
                    hard_stop_brake is not None
                    and hard_stop_brake[2] == cur.seq
                    and (cur.regime == "walking" or settling)
                    and regime in ("idle", "turning")
                    and explicit is None
                ):
                    # 从实际制动落帧分支生成站定或原地避障转身段，
                    # 确保 GPU 返回的新段与当前静止的双脚同相无缝衔接，绝不跨步跳脚。
                    branch_target = cur
                    brake_el = min(cur.duration_s, hard_stop_brake[1] + cur.stop_span_s)
                    raw_bf = int(round(brake_el * fps_cur))
                    min_bf = 4 if cur.seq <= 1 else 1
                    max_frames = max(min_bf, len(cur.frames))
                    branch_frame = min(max_frames, max(min_bf, raw_bf))
                    branch_seq = cur.seq
                else:
                    branch_target = cur
                    cur_frame = int(math.floor(cur_elapsed * fps_cur))
                    raw_bf = cur_frame + lead
                    min_bf = 4 if cur.seq <= 1 else 1
                    max_frames = max(min_bf, len(cur.frames))
                    branch_frame = min(max_frames, max(min_bf, raw_bf))
                    branch_seq = cur.seq
            elif (
                not do_reset
                and cur.seq > 0
                and prev_server_head_seq > 0
                and prev_server_head_seq != cur.seq
            ):
                # 前一次推理在客户端被丢弃（如过期行走/转向/待机预取），服务端 head 已前进至废弃 seq；
                # 普通末帧预取必须显式按 cur.seq 末帧分支，避免从废弃段的偏航/位置续接导致 30+ cm / 100° 跳变。
                branch_target = cur
                branch_frame = max(1, len(cur.frames))
                branch_seq = cur.seq

        if recenter_plan is not None and cur is not None and cur.seq > 0:
            # 回中段从当前待机末帧分支：以末帧的局部根偏移计算目标，且新段接在旧段末自然接力。
            branch_target = cur
            branch_frame = min(len(cur.frames), max(1, int(recenter_plan.get("branch_frame", len(cur.frames)))))
            branch_seq = cur.seq

        # 行走风格多样性（P2）：在同一目标/单次行程内锁选 1 条自然步态风格，
        # 不因每两秒片段、临时避让或同目标重规划重抽，并延续到过弯和到达收势阶段；
        # 显式指令手别与方向优先于自动风格。
        style_goal_key: tuple[int, tuple[float, float] | None] | None = (
            (req_goal_id, req_goal_xy)
            if (req_goal_id > 0 or req_goal_xy is not None)
            else None
        )
        base_walk_style_prompt = prompt
        with self._lock:
            if explicit is not None:
                self._active_walk_style_prompt = None
                self._active_walk_style_goal_key = None
                self._active_walk_style_mood = ""
            elif regime == "walking" and "forward" in prompt and live_speed < 1.85:
                base_walk_style_prompt = self._resolve_walk_style_prompt_locked(
                    mood=ctx.mood,
                    default_walk_prompt=prompt,
                    cur=cur,
                    goal_key=style_goal_key,
                )
                prompt = base_walk_style_prompt
            elif regime != "walking" and self._active_walk_style_goal_key is None:
                self._active_walk_style_prompt = None
                self._active_walk_style_mood = ""

        # 行走/慢跑切回静止时：
        # - 软停/正常到达（非硬急停）：注入自然刹车提示词（搭配 vel_drive 减速尾迹 1:1 跟随根速度落地），
        #   阈值与 compile_motion_directive 行走下限（>= 0.25 m/s）对齐，避免慢走末段跳过收步直接切 free 待机；
        # - 硬急停（撞墙/近障/用户停步）：跳过前冲刹车步，改为原位干脆站定（free 模式），消灭墙前滑步。
        braked_cur_walk = bool(
            hard_stop_brake is not None
            and cur is not None
            and hard_stop_brake[2] == cur.seq
            and cur.regime == "walking"
        )
        prompt_hard_stop = bool(
            (hard_stop_active or soft_inplace_active or braked_cur_walk)
            and not do_reset
            and explicit is None
            and cur is not None
            and cur.regime == "walking"
            and regime == "idle"
        )
        braking_from_walk = bool(
            not prompt_hard_stop
            and not do_reset
            and explicit is None
            and cur is not None
            and cur.regime == "walking"
            and not cur.goal_approach
            and regime == "idle"
            and cur.target_speed_mps >= 0.25
        )
        if prompt_hard_stop:
            if soft_inplace_active and not hard_stop_active:
                prompt = "A person stops smoothly in place and stands calmly upright."
            else:
                prompt = "A person stops promptly in place and stands upright."
        elif braking_from_walk:
            if cur is not None and cur.target_speed_mps >= 2.0:
                prompt = "A person slows down from jogging with a brief natural forward lean and two braking steps, then stands calmly upright."
            else:
                with self._lock:
                    locked_walk_style = self._active_walk_style_prompt
                if locked_walk_style and locked_walk_style in WALK_STYLE_STAGE_PROMPTS:
                    prompt = compose_walk_stage_prompt(locked_walk_style, "goal_approach")
                else:
                    prompt = "A person slows down smoothly from walking with one natural stopping step and stands calmly upright."

        branch_sample_f: FrameState | None = None
        branch_sample_idx = -1
        if not pending_reset and branch_target is not None and branch_target.frames:
            branch_sample_idx = (
                min(len(branch_target.frames) - 1, max(0, int(branch_frame) - 1))
                if isinstance(branch_frame, int)
                else len(branch_target.frames) - 1
            )
            branch_sample_f = branch_target.frames[branch_sample_idx]
        hands_locked_at_branch = bool(
            branch_sample_f is not None
            and branch_target is not None
            and not do_reset
            and _hands_locked_in_history(
                branch_target.frames,
                branch_sample_idx,
                self.retargeter,
                history_frames=max(4, int(self.settings.switch_history_frames)),
            )
        )

        # 低胯/躺卧/弯腰自然起身过渡：退出平躺/坐地/深蹲/深鞠躬回到 idle 时，不能直接切平静待机：
        # - 骨盆低（hip_ratio < 0.82）会被 idle_crouch_drift(0.80) 看门狗误拦硬重置；
        # - 鞠躬弯腰时骨盆不低但头显低（hmd_ratio < 0.86）或上身前倾（tilt > 35°），直接进 idle 会佝偻站满 2 s；
        # 均先走 free 约束 + 自然起身/挺腰提示词，最多连续 2 段（~4 s），仍未恢复则触发 800 ms 平滑防卡死重锚。
        rising_to_stand = False
        rising_reanchor = False
        if (
            not pending_reset
            and explicit is None
            and regime == "idle"
            and not braking_from_walk
            and branch_sample_f is not None
            and branch_target is not None
        ):
            sample_f = branch_sample_f
            hip_y = float(sample_f.devices["hip"].position[1])
            rest_hip_y = _CANONICAL_HIP_Y * (self.retargeter.profile.height_m / 1.50)
            hip_ratio = hip_y / max(0.2, rest_hip_y)
            from_special = bool(branch_target.explicit or branch_target.is_rising or branch_target.is_braking)
            low_hip_thresh = 0.82 if from_special else 0.76
            hmd_y = float(sample_f.devices["hmd"].position[1])
            hmd_ratio = hmd_y / max(0.3, float(self.retargeter.profile.height_m))
            hqx, _hqy, hqz, _hqw = sample_f.devices["hmd"].rotation
            head_cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (hqx * hqx + hqz * hqz)))
            stooped_torso = bool(from_special and (hmd_ratio < 0.86 or head_cos_tilt < 0.82))
            if hip_ratio < low_hip_thresh or stooped_torso:
                if rising_chain_len < _LOW_HIP_RISE_MAX_CHAIN:
                    rising_to_stand = True
                    periodic_reanchor = False
                    do_reset = False
                    if hip_ratio < 0.45:
                        prompt = "A person pushes up smoothly with their hands from lying on the floor and stands back up calmly upright."
                    elif hip_ratio < low_hip_thresh:
                        prompt = "A person rises smoothly from crouching to standing calmly upright."
                    else:
                        prompt = "A person straightens their back smoothly and stands calmly upright."
                else:
                    do_reset = True
                    rising_reanchor = True

        soft_inplace_waypoints: list[dict[str, Any]] = []
        soft_inplace_joint_targets: list[dict[str, Any]] = []
        soft_inplace_settle_frame = 0
        # 已在 goal_approach 段停稳（或剩余缓冲不足 1.55 s，无法容纳 ~1.94 s 的 joint_targets 慢推理）时
        # 跳过耗时的 joint_targets 原位收步，直接走 ~360-480 ms 快速平静待机 + StanceAlignment 衔接，杜绝播空冻帧。
        cur_already_stopped_ga = bool(
            cur is not None
            and cur.goal_approach
            and cur.started_at is not None
            and (
                _sample_chunk_peak_speed_mps(cur, max(0.0, now - cur.started_at), horizon_s=0.45) <= 0.22
                or cur_rem_now <= 1.55
            )
        )
        if (
            prompt_hard_stop
            and soft_inplace_active
            and not cur_already_stopped_ga
            and joint_targets_supported
            and hard_stop_brake is not None
            and cur is not None
            and cur.frames
            and hard_stop_brake[2] == cur.seq
            and hard_stop_footdown is not None
            and len(hard_stop_footdown) >= 8
            and isinstance(hard_stop_footdown[7], InPlaceStop)
            and branch_sample_f is not None
        ):
            brake_start_f = sample_chunk_at(cur.frames, max(0.0, hard_stop_brake[1]), fps=cur.fps)
            brake_cur_spd = max(
                float(cur.target_speed_mps),
                _sample_chunk_speed_mps(cur, hard_stop_brake[1]),
            )
            soft_inplace_waypoints, soft_inplace_joint_targets, soft_inplace_settle_frame = (
                plan_inplace_stop_joint_targets(
                    hard_stop_footdown[7],
                    brake_start_f,
                    branch_sample_f,
                    self.retargeter,
                    cur_speed_mps=brake_cur_spd,
                    include_root_y=root_y_supported,
                    frames=40,
                    fps=20.0,
                )
            )
        soft_inplace_guided = bool(soft_inplace_waypoints and soft_inplace_joint_targets)

        # 显式表演、待机与原地转身走 free + cfg_text=2.0（保留自然抬脚与重心换脚）；
        # 行走、移动手势、自然刹停与软取消双脚关节引导停步走稀疏 waypoints。
        calm_idle_free = bool(regime == "idle" and explicit is None and not braking_from_walk
                              and not rising_to_stand and not settling and not soft_inplace_guided
                              and recenter_plan is None)
        living_idle_chunk = False
        with self._lock:
            if not calm_idle_free or do_reset or prompt_hard_stop:
                self._calm_idle_since = None
                if braking_from_walk:
                    # 刚刹停落地后缩短首次活人微动作等待，停稳 ~2 s 后自然衔接情绪微动作。
                    self._next_living_idle_wait_s = self._pick_living_idle_wait_s(post_walk=True)
            elif cur is not None:
                if cur.is_living_idle or (nxt is not None and nxt.is_living_idle):
                    # 活人微动作只穿插 1 段（2 s），紧接着无缝回平静站立并重新计时。
                    self._calm_idle_since = now
                    self._next_living_idle_wait_s = self._pick_living_idle_wait_s()
                elif cur.regime == "idle" and not cur.explicit and not cur.is_braking and not cur.is_rising:
                    if self._calm_idle_since is None:
                        self._calm_idle_since = now
                    elif (
                        self._living_idle_enabled
                        and (now - self._calm_idle_since) >= self._next_living_idle_wait_s
                    ):
                        prompt = self._next_living_idle_prompt_locked(ctx.mood)
                        living_idle_chunk = True
                        self._calm_idle_since = now
                        self._next_living_idle_wait_s = self._pick_living_idle_wait_s()
                else:
                    self._calm_idle_since = None
                    if cur.is_braking:
                        self._next_living_idle_wait_s = self._pick_living_idle_wait_s(post_walk=True)
        if calm_idle_free and not living_idle_chunk and not prompt_hard_stop and hands_locked_at_branch:
            # 活人待机背手/身前合掌结束后回到平静站立时主动放下双手，防止双手一直锁死在背后。
            prompt = "A person lowers their hands comfortably to their sides and stands calmly."
        if expressive_stationary or rising_to_stand or calm_idle_free or regime == "turning":
            constraint_mode = "free"
        else:
            constraint_mode = "waypoints"

        # 始终对齐原生 ARDY 官方 DEFAULT_HISTORY_CROP_LENGTH=4：
        # 无论切换动作还是稳态续播统一用 4 帧短历史，消灭 20 帧旧姿态漂移累积，同时恒命中预热的 history=4 XPU 图。
        history_frames: int | None = None
        if do_reset:
            branch_frame = None
            branch_seq = None
        elif cur is not None:
            history_frames = max(4, (int(self.settings.switch_history_frames) // 4) * 4)

        # 身高与 VRChat 头像缩放双步幅比例补偿：
        # 1) retargeter._scale（1.50 m 档 0.8314）把 ARDY 1.806 m 源骨架缩到 SteamVR 追踪米；
        # 2) world_scale（随 VRChat 头像眼高标定，如 0.755）把 SteamVR 追踪米缩到 VRChat 世界米；
        # 必须用 world_stride_scale = retarget_scale × world_scale 与 VRChat 世界速度和 NavMesh 路点对齐，
        # 否则 VRChat 会以 1 / world_scale（+32.5%）超速前拽角色，导致每一步都像“被拽着走”。
        retarget_scale = max(0.68, min(1.0, float(getattr(self.retargeter, "_scale", 1.0))))
        stride_scale = self._world_stride_scale()
        comp = (1.0 / stride_scale) if regime == "walking" else 1.0
        safe_v_fwd = max(-3.8, min(5.2, float(ctx.v_fwd_mps) * comp))
        if regime == "walking" and ctx.navigation and 0.0 < float(ctx.v_fwd_mps) < 1.85:
            safe_v_fwd = min(safe_v_fwd, 1.72)
        safe_v_right = max(-3.8, min(3.8, float(ctx.v_right_mps) * comp))
        safe_yaw_rate = max(-6.0, min(6.0, float(ctx.yaw_rate_rps)))
        if regime == "turning":
            # 稀疏 2 点转身路点在 1.0 s / 2.0 s 约束朝向；限幅 ±1.30 rad/s（~74°/s）保证 2.0 s 末帧 <=149°，
            # 远离 ±180° 歧义区，同时留足中间帧自然换脚空间。
            safe_yaw_rate = max(-1.30, min(1.30, safe_yaw_rate))
        elif braking_from_walk:
            # 刹停段目标速度严格归零，确保 motion-service 命中 is_braking 稀疏收步模式。
            safe_v_fwd = 0.0
            safe_v_right = 0.0
            safe_yaw_rate = 0.0
        payload: dict[str, Any] = {
            "session_id": session_id,
            "prompt": prompt,
            "v_fwd_mps": round(safe_v_fwd, 4),
            "v_right_mps": round(safe_v_right, 4),
            "yaw_rate_rps": round(safe_yaw_rate, 4),
            "reset_history": do_reset,
            "constraint_mode": constraint_mode,
        }
        if recenter_plan is not None:
            prompt = _RECENTER_PROMPT
            payload.update(
                prompt=prompt,
                constraint_mode="waypoints",
                v_fwd_mps=0.0,
                v_right_mps=0.0,
                yaw_rate_rps=0.0,
                waypoints_local=recenter_plan["waypoints_local"],
                joint_targets=recenter_plan["joint_targets"],
                waypoint_heading=True,
                cfg_text=2.0,
            )
        requested = _gesture_target(explicit) if expressive_stationary else None
        target = requested if urgent else None
        wave = bool(requested and requested.startswith("wave_"))
        travel_enabled = expressive_stationary and travel_gen == explicit_gen
        walk = (_walk_gesture_velocity(explicit, requested)
                if travel_enabled and self._path_limit is not None else None)
        attempt = retry[1] if retry else {}
        gesture_retry = bool(attempt.get("gesture"))
        path_retry = "reason" in attempt
        stationary_retry = False
        # 同一条原始指令驱动全身；手势未命中时只重新采样，不指定抬手幅度或节拍。
        if settling:
            prompt = cur.stop_prompt or "A person gently gathers their feet, balances their weight and settles naturally in place."
            payload.update(prompt=prompt, constraint_mode="waypoints", v_fwd_mps=0.0,
                           v_right_mps=0.0, yaw_rate_rps=0.0)
        elif soft_inplace_guided:
            # 软取消停步直接以 InPlaceStop 最终双脚/脚尖落点约束 ARDY 中途与段末关键帧，
            # 让扩散模型从 4 帧迈步历史原生踩进目标站姿，彻底消除站定交接时的推脚残差。
            payload.update(
                constraint_mode="waypoints",
                v_fwd_mps=0.0,
                v_right_mps=0.0,
                yaw_rate_rps=0.0,
                waypoints_local=soft_inplace_waypoints,
                waypoint_heading=True,
                joint_targets=soft_inplace_joint_targets,
                cfg_text=2.0,
            )
        elif path_retry or attempt.get("gesture") in ("left", "right"):
            # 地图复检和侧移纠偏使用世界米；停止位移时保留手势，去掉被阻断的走路指令。
            fwd, right = attempt["forward"] / stride_scale, attempt["right"] / stride_scale
            if not fwd and not right:
                stationary_retry = True
                prompt = _stationary_prompt(explicit)
            payload.update(prompt=prompt, constraint_mode="waypoints",
                           v_fwd_mps=fwd, v_right_mps=right, yaw_rate_rps=0.0)
        elif walk is not None:
            payload.update(constraint_mode="waypoints", v_fwd_mps=walk[0],
                           v_right_mps=walk[1], yaw_rate_rps=0.0)
        if history_frames is not None:
            payload["history_frames"] = history_frames
        path_chase_used = False
        goal_approach_chunk = False
        chase_is_curved = False
        chase_turn_deg = 0.0
        chase_waypoints: list[dict[str, Any]] = []
        with self._lock:
            wp_supported = self._path_waypoints_supported
        if (
            ordinary_walk
            and ctx.navigation
            and wp_supported
            and payload.get("constraint_mode") == "waypoints"
            and path_target is not None
            and not settling
            and not path_retry
            and walk is None
        ):
            chase_starting = bool(
                cur is None
                or cur.drive_revoked
                or cur.regime in ("idle", "turning")
                or do_reset
                or goal_undershoot_resume
                or (cur.goal_approach and cur_root_speed_now <= 0.20)
            )
            eff_path_target: Mapping[str, Any] = path_target
            cur_spd_est = 0.0 if chase_starting else float(cur.target_speed_mps if cur is not None else live_speed)
            branch_projected = False
            if (
                not chase_starting
                and cur is not None
                and cur.regime == "walking"
                and cur.started_at is not None
            ):
                if branch_target is cur and branch_frame is not None:
                    t_cut_el = min(cur.duration_s, float(branch_frame) / max(1.0, cur.fps))
                elif branch_frame is None:
                    t_cut_el = cur.duration_s
                else:
                    t_cut_el = cur_elapsed_now
                if t_cut_el > cur_elapsed_now + 0.04:
                    eff_path_target, v_cut = project_path_target_for_branch(
                        path_target,
                        cur,
                        cur_elapsed_now,
                        t_cut_el,
                        # 明确批准为零时不做前推，只有旧接口缺少缩放值时才按原步幅预测。
                        approved_vel_scale=float(path_target.get("approved_vel_scale", 1.0)),
                        approved_yaw_scale=float(path_target.get("approved_yaw_scale", 1.0)),
                    )
                    branch_projected = True
                    if v_cut is not None:
                        cur_spd_est = v_cut
            chase_waypoints, goal_approach_chunk, chase_peak_spd, chase_turn_deg, chase_max_lat = build_chase_waypoints_local(
                eff_path_target,
                stride_scale=stride_scale,
                cur_speed_mps=cur_spd_est,
                is_starting=chase_starting,
                allow_short_stop=bool(branch_projected or eff_path_target.get("short_step")),
                fps=20.0,
                frames=40,
            )
            if chase_waypoints:
                path_chase_used = True
                chase_is_curved = bool(abs(chase_turn_deg) > 12.0 or chase_max_lat > 0.08)
                payload["waypoints_local"] = chase_waypoints
                with self._lock:
                    relax_hdg = self._should_relax_waypoint_heading_locked(
                        path_target=eff_path_target,
                        chase_starting=chase_starting,
                        chase_is_curved=chase_is_curved,
                        chase_turn_deg=chase_turn_deg,
                        chase_max_lat=chase_max_lat,
                        goal_approach_chunk=goal_approach_chunk,
                        has_wrist_target=bool(target is not None),
                    )
                    self._last_waypoint_heading = not relax_hdg
                payload["waypoint_heading"] = not relax_hdg
                if goal_approach_chunk:
                    prompt = compose_walk_stage_prompt(base_walk_style_prompt, "goal_approach")
                    payload["prompt"] = prompt
                    payload["cfg_text"] = 2.0
                elif chase_turn_deg > 28.0:
                    prompt = compose_walk_stage_prompt(base_walk_style_prompt, "curve_left")
                    payload["prompt"] = prompt
                elif chase_turn_deg < -28.0:
                    prompt = compose_walk_stage_prompt(base_walk_style_prompt, "curve_right")
                    payload["prompt"] = prompt
                if chase_peak_spd > 0.0:
                    live_speed = max(live_speed, chase_peak_spd)
        if (
            ordinary_walk
            and hands_locked_at_branch
            and not goal_approach_chunk
            and not braking_from_walk
            and "lowers their" not in prompt.lower()
            and "hand" not in prompt.lower()
        ):
            # 若 4 帧分支历史中双手仍锁在背后或身前，用简洁前置动作句式（对齐 HumanML3D/MiniLM 分布）
            # 主动放下双手并恢复摆臂，避免尾部修饰词被长句稀释。
            low_p = prompt.lower()
            if "around a left bend" in low_p:
                prompt = "A person lowers their hands to their sides and walks around a left bend swinging their arms."
            elif "around a right bend" in low_p:
                prompt = "A person lowers their hands to their sides and walks around a right bend swinging their arms."
            else:
                prompt = "A person lowers their hands to their sides and walks forward swinging their arms."
            payload["prompt"] = prompt
            payload["cfg_text"] = 2.0
        elif (
            ordinary_turn
            and hands_locked_at_branch
            and "arm" not in prompt.lower()
            and "hand" not in prompt.lower()
        ):
            # 若起转时 4 帧分支历史中双手仍锁在背后或身前，用单动作主句+体侧垂臂修饰（实测真实 ARDY
            # "lowers ... and turns" 双动作句会让前 2 s 全用来放手导致 0/4 转身，而 "turns ... with arms
            # at their sides" 保持 72–116° 强劲转身并同步松开双臂）。
            if "left" in prompt.lower():
                prompt = "A person turns around to the left with arms at their sides."
            else:
                prompt = "A person turns around to the right with arms at their sides."
            payload["prompt"] = prompt
            payload["cfg_text"] = 2.0
        if (
            not path_chase_used
            and regime == "walking"
            and payload.get("constraint_mode") == "waypoints"
            and (
                cur is None
                or cur.regime in ("idle", "turning")
                or goal_undershoot_resume
                or (cur.goal_approach and cur_root_speed_now <= 0.20)
            )
        ):
            # 静止/原地转/停稳 goal_approach 首次起走用柔和加速斜坡，杜绝从 0 突冲 1.27 m/s。
            payload["ramp_s"] = 0.55 if (cur is not None and cur.goal_approach and cur_root_speed_now <= 0.20) else 0.36
            if ctx.navigation and cur is not None and cur.regime == "turning" and float(payload.get("v_fwd_mps", 0.0)) > 1.38:
                # 刚退出原地转向且暂未启用 path_chase（如 avoid_clear 窗内）时，温和限制首段前向源速，
                # 避免 0.36 s 斜坡直接拉出 1.28 m/s / 68 cm 劈叉猛扑起步。
                payload["v_fwd_mps"] = 1.38
        elif braking_from_walk and payload.get("constraint_mode") == "waypoints":
            # 步速自适应减速斜坡（1.3 m/s 走 -> 0.95 s；0.35 m/s 慢走 -> 0.62 s；2.0+ m/s 慢跑 -> 1.15 s）：
            # 前 ~0.9 s 完全不钉路点保证自然抬脚收步（15-20 cm），后半段稀疏锚点 100% 停稳无逃逸。
            brake_spd = float(cur.target_speed_mps) if cur is not None else 1.2
            payload["ramp_s"] = round(max(0.60, min(1.15, 0.50 + 0.35 * brake_spd)), 2)
        if explicit is not None or calm_idle_free or braking_from_walk or settling or soft_inplace_guided or regime == "turning":
            # 行走中紧急切入原地转向时用 cfg_text=2.3 强化首抽摆脱 4 帧前进惯性，减少二次重抽浪费 320 ms。
            payload["cfg_text"] = (
                2.3
                if (regime == "turning" and cur is not None and cur.regime == "walking")
                else 2.0
            )
        if branch_frame is not None:
            payload["branch_frame"] = branch_frame
            if branch_seq is not None:
                payload["branch_seq"] = branch_seq
        started = time.perf_counter()
        resp = self._request_step(payload, session_id)
        if resp is None:
            if path_retry:
                self._reject_replanned_travel(explicit_gen)
            return False

        # 以往返耗时覆盖服务端排队与传输。首段和重置不代表稳定推理耗时。
        elapsed_s = time.perf_counter() - started
        with self._lock:
            self._step_ms = round(elapsed_s * 1000, 2)
            if cur is None or do_reset:
                self._reset_ms = self._step_ms
            else:
                self._prefetch_s = max(self.settings.prefetch_lead_s,
                                       min(1.55, max(elapsed_s + .18, self._prefetch_s * .98)))
            # 取消前尚在推理的表演不能再触发健康重置、冲掉正在等待的收步分支。
            if session_id != self._session_id or not self._enabled:
                return False
            if ordinary_walk and walk_gen != self._walk_generation:
                self._wakeup.set()
                return True
            if explicit and (explicit_gen != self._explicit_generation
                             or self._active_explicit_prompt_locked(self._clock()) is None):
                self._wakeup.set()
                return True
        fps = float(resp.get("fps") or 20.0)
        pose_dict = resp["pose"]
        has_bf_key = "branch_frame" in resp
        used_bf = resp.get("branch_frame")
        if not has_bf_key and branch_frame is not None and not do_reset:
            # 仅兼容不回显 branch_frame 键的轻量测试桩；真实 motion-service 显式返回
            # branch_frame=None 代表请求的 branch_seq 已过期（服务端已推进到预取段 nxt），绝不能误套回 cur！
            used_bf = branch_frame
        branch_missed = bool(has_bf_key and branch_frame is not None and used_bf is None)

        inherited_heading: float | None = None
        inherited_origin: tuple[float, float] | None = None
        anchor_source: _MotionChunk | None = None
        # 跨模式统一继承分支帧的 playspace 锚点（位置原点 + 相对朝向）：
        # - 若服务端确实在 cur 的 used_bf 分支，则从 cur.frame_anchors[used_bf - 1] 继承；
        # - 若服务端显式返回 branch_frame=None（长距离行走预取段 nxt 已提交导致旧 seq 过期），
        #   仅当 nxt.seq 确实等于服务端上一 head 时才从 nxt.frame_anchors[-1] 继承，避免错配废弃段产生伪偏移。
        if not do_reset:
            if isinstance(used_bf, int) and branch_target is not None and branch_target.frame_anchors:
                anchor_idx = min(len(branch_target.frame_anchors) - 1, max(0, int(used_bf) - 1))
                anc_h, anc_o = branch_target.frame_anchors[anchor_idx]
                anchor_source = branch_target
                inherited_origin = anc_o
                inherited_heading = anc_h
            elif (
                branch_frame is None
                and cur is not None
                and cur.frame_anchors
                and (prev_server_head_seq == 0 or cur.seq == prev_server_head_seq)
            ):
                anc_h, anc_o = cur.frame_anchors[-1]
                anchor_source = cur
                inherited_origin = anc_o
                inherited_heading = anc_h
            elif (
                has_bf_key
                and used_bf is None
                and nxt is not None
                and nxt.frame_anchors
                and (prev_server_head_seq == 0 or nxt.seq == prev_server_head_seq)
            ):
                anc_h, anc_o = nxt.frame_anchors[-1]
                anchor_source = nxt
                inherited_origin = anc_o
                inherited_heading = anc_h

        # 逃逸/哑火/塌陷种子护栏：拦截极少数扩散坏种子（free 原地转身画大圈 >0.45 m、反向转或原地哑火 <12°、
        # free 待机狂飘 >0.32 m、刹停末速未收稳 >0.60 m/s、追目标段跑反/偏离过远、或行走/转身前扑趴地塌陷），
        # 精确回退到同一分支源重采样 1 次。
        if (
            not do_reset
            and explicit is None
            and retry is None
            and not settling
            and not rising_to_stand
            and (regime in ("walking", "turning") or calm_idle_free or prompt_hard_stop or braking_from_walk or path_chase_used)
        ):
            span_m, tail_speed_mps, max_origin_r, hdg_delta_deg = _pose_drift_metrics(
                pose_dict,
                stride_scale=stride_scale,
                fps=fps,
                inherited_origin=inherited_origin,
            )
            min_y_ratio = _pose_min_root_y_ratio(pose_dict)
            min_head_ratio = _pose_min_head_y_ratio(pose_dict)
            idle_upright_guard = bool(calm_idle_free or prompt_hard_stop)
            pelvis_collapse_thresh = 0.83 if regime == "walking" else (0.82 if idle_upright_guard else 0.72)
            head_collapse_thresh = 0.86 if (regime == "walking" or idle_upright_guard) else (0.84 if regime == "turning" else 0.0)
            posture_collapse = bool(
                (min_y_ratio is not None and min_y_ratio < pelvis_collapse_thresh)
                or (head_collapse_thresh > 0.0 and min_head_ratio is not None and min_head_ratio < head_collapse_thresh)
            )
            want_turn_sign = 1.0 if safe_yaw_rate > 0.0 else (-1.0 if safe_yaw_rate < 0.0 else 0.0)
            signed_turn_deg = hdg_delta_deg * want_turn_sign
            has_turn_signal = span_m > 1e-4 or abs(hdg_delta_deg) > 0.05
            walk_to_turn_entry = bool(regime == "turning" and cur is not None and cur.regime == "walking")
            turn_span_limit = 0.78 if walk_to_turn_entry else 0.66
            turn_origin_limit = 0.88 if walk_to_turn_entry else 0.78
            turn_drift_bad = bool(
                regime == "turning"
                and (span_m > turn_span_limit or (max_origin_r is not None and max_origin_r > turn_origin_limit and span_m > 0.38))
            )
            turn_peak_dps = 0.0
            turn_recoil_deg = 0.0
            turn_foot_lift_m: float | None = None
            turn_flat_shuffle = False
            turn_whip = False
            turn_recoil_bad = False
            if regime == "turning" and want_turn_sign != 0.0 and has_turn_signal:
                turn_peak_dps, turn_recoil_deg, turn_foot_lift_m = _pose_turn_quality_metrics(
                    pose_dict,
                    stride_scale=stride_scale,
                    fps=fps,
                    want_turn_sign=want_turn_sign,
                )
                turn_whip = bool(turn_peak_dps > 165.0 or abs(hdg_delta_deg) > 155.0)
                turn_recoil_bad = bool(turn_recoil_deg > 22.0)
                if turn_foot_lift_m is not None and turn_foot_lift_m < 0.018:
                    turn_flat_shuffle = True
                elif signed_turn_deg < 24.0:
                    fc_raw = pose_dict.get("foot_contacts")
                    if isinstance(fc_raw, (list, tuple)) and len(fc_raw) >= 12:
                        any_step_lift = any(
                            isinstance(row, (list, tuple)) and len(row) >= 4
                            and (max(float(row[0]), float(row[1])) < 0.5 or max(float(row[2]), float(row[3])) < 0.5)
                            for row in fc_raw
                        )
                        if not any_step_lift:
                            turn_flat_shuffle = True
            turn_dir_bad = bool(
                regime == "turning"
                and want_turn_sign != 0.0
                and has_turn_signal
                and (signed_turn_deg < 12.0 or turn_flat_shuffle or turn_whip or turn_recoil_bad)
            )
            turn_runaway = turn_drift_bad or turn_dir_bad
            idle_span_limit = 0.52 if prompt_hard_stop else 0.32
            idle_runaway = bool(
                calm_idle_free
                and (span_m > idle_span_limit or tail_speed_mps > 0.25 or abs(hdg_delta_deg) > 25.0)
            )
            brake_runaway = bool(braking_from_walk and tail_speed_mps > 0.60)
            chase_err_m = 0.0
            chase_yaw_err_deg = 0.0
            chase_peak_yaw_dps = 0.0
            yaw_overshoot = False
            chase_runaway = False
            crab_step = False
            max_lat_v1 = 0.0
            straight_drift = False
            straight_r1 = 0.0
            if path_chase_used and chase_waypoints:
                roots_c = pose_dict.get("root_positions")
                hdgs_c = pose_dict.get("root_heading")
                if roots_c is not None and len(roots_c) >= 2:
                    h0_c = float(hdgs_c[0]) if (hdgs_c is not None and len(hdgs_c) > 0) else float(inherited_heading or 0.0)
                    dx_c = float(roots_c[-1][0]) - float(roots_c[0][0])
                    dz_c = float(roots_c[-1][2]) - float(roots_c[0][2])
                    act_f = dx_c * math.sin(h0_c) + dz_c * math.cos(h0_c)
                    act_r = -dx_c * math.cos(h0_c) + dz_c * math.sin(h0_c)
                    wp_last = chase_waypoints[-1]
                    tgt_f = float(wp_last["forward"])
                    tgt_r = float(wp_last["right"])
                    wp_dist_w = math.hypot(tgt_f, tgt_r) * stride_scale
                    chase_err_m = math.hypot(act_f - tgt_f, act_r - tgt_r) * stride_scale
                    wrong_way = bool(wp_dist_w >= 0.45 and (act_f * tgt_f + act_r * tgt_r) < -0.15)
                    off_target = bool(wp_dist_w >= 0.45 and chase_err_m > max(0.85, 0.55 * wp_dist_w))
                    goal_overshoot = bool(goal_approach_chunk and tail_speed_mps > 0.40)
                    act_net_deg, tgt_net_deg, max_wp_hdg_err, peak_yaw_dps, act_peak_deg = _pose_chase_yaw_metrics(
                        pose_dict,
                        chase_waypoints,
                        fps=fps,
                        inherited_heading=inherited_heading,
                    )
                    chase_yaw_err_deg = max(abs(act_net_deg - tgt_net_deg), max_wp_hdg_err)
                    chase_peak_yaw_dps = peak_yaw_dps
                    # 仅拦截真实过转/反甩/突刺/侧扑（绝不误拦静态 0° 桩或轻微保守欠转）：
                    # 1) 短窗峰值角速度 > 95°/s（转身接起步放宽至 125°/s，吸收 4 帧转身历史惯性）；
                    # 2) 实际转角越过目标转角 > 24°（转身接起步放宽至 38°，避免惯性收尾误触 400 ms 重试）；
                    # 3) 反向大转（目标 >10° 却向反方向转 >20°）；
                    # 4) 巡航（>0.45 m/s）与抵近停步（>0.35 m/s）突发体局部横向侧扑（典型螃蟹步/撞墙坏种子）。
                    turn_to_walk_chase = bool(chase_starting and cur is not None and cur.regime == "turning")
                    is_curved_chase = bool(abs(tgt_net_deg) >= 10.0 or path_replanned)
                    over_turn_margin = 38.0 if turn_to_walk_chase else (30.0 if is_curved_chase else 24.0)
                    over_turned = act_peak_deg > (abs(tgt_net_deg) + over_turn_margin)
                    wrong_turn = (abs(tgt_net_deg) > 10.0 and act_net_deg * tgt_net_deg < 0.0 and abs(act_net_deg) > 20.0)
                    max_lat_v1 = _pose_peak_lateral_speed_mps(pose_dict, stride_scale=stride_scale, fps=fps)
                    crab_step = max_lat_v1 > (0.35 if goal_approach_chunk else 0.45)
                    # 巡航切入弯道时拦截前 0.5 s 突然卡死（av≈0）原地大拧躯干的坏种子
                    early_stall = False
                    if (
                        not goal_approach_chunk
                        and not chase_starting
                        and wp_dist_w >= 0.80
                        and len(roots_c) >= 12
                    ):
                        early_steps = [
                            math.hypot(
                                float(roots_c[i][0]) - float(roots_c[i - 1][0]),
                                float(roots_c[i][2]) - float(roots_c[i - 1][2]),
                            )
                            for i in range(1, 11)
                        ]
                        early_spd = (sum(early_steps) / len(early_steps)) * stride_scale * max(1.0, float(fps))
                        if early_spd < 0.16:
                            early_stall = True
                    # 实机遥测表明 82°/s 会误杀 54% 的正常过弯步态（导致 767 ms 双抽延迟与切目标迟到瞬移）：
                    # 弯道/重规划放宽到 105°/s，直行巡航用 92°/s，只拦截真正甩头坏种子。
                    peak_yaw_limit = (
                        125.0
                        if turn_to_walk_chase
                        else (105.0 if is_curved_chase else 92.0)
                    )
                    yaw_overshoot = bool(
                        peak_yaw_dps > peak_yaw_limit or over_turned or wrong_turn or early_stall or crab_step
                    )
                    chase_runaway = wrong_way or off_target or goal_overshoot or yaw_overshoot
            elif (
                regime == "walking"
                and ctx.navigation
                and not path_chase_used
                and not braking_from_walk
                and walk is None
                and abs(float(ctx.v_right_mps)) < 0.15
                and abs(float(ctx.yaw_rate_rps)) < 0.15
            ):
                # 非 path_chase 的纯直行段也必须防扩散侧漂/急甩（避免 ch=269/272/275 这类坏种子把人甩向侧墙）
                roots_s = pose_dict.get("root_positions")
                hdgs_s = pose_dict.get("root_heading")
                if roots_s is not None and len(roots_s) >= 6:
                    h0_s = float(hdgs_s[0]) if (hdgs_s is not None and len(hdgs_s) > 0) else float(inherited_heading or 0.0)
                    dx_s = float(roots_s[-1][0]) - float(roots_s[0][0])
                    dz_s = float(roots_s[-1][2]) - float(roots_s[0][2])
                    straight_r1 = abs((-dx_s * math.cos(h0_s) + dz_s * math.sin(h0_s)) * stride_scale)
                    max_lat_v1 = _pose_peak_lateral_speed_mps(pose_dict, stride_scale=stride_scale, fps=fps)
                    straight_hdg_limit = 38.0 if (cur is not None and cur.regime == "turning") else 25.0
                    if abs(hdg_delta_deg) > straight_hdg_limit or straight_r1 > 0.35 or max_lat_v1 > 0.45:
                        straight_drift = True
                        yaw_overshoot = True
                        chase_runaway = True
            if turn_runaway or idle_runaway or brake_runaway or chase_runaway or posture_collapse:
                # 触发同步二次重抽前先复核上下文与代次是否已切换：
                # 若导航已离开当前状态（如瞬态近障已清或已切入转向），立刻放弃必丢的二次 /pcvr/step，
                # 避免再浪费 350+ ms 把单次推理滚雪球放大成 730 ms 卡顿。
                with self._lock:
                    retry_gen_stale = bool(
                        session_id != self._session_id
                        or not self._enabled
                        or (ordinary_walk and walk_gen != self._walk_generation)
                        or (ordinary_turn and turn_gen != self._turn_generation)
                        or (explicit is not None and explicit_gen != self._explicit_generation)
                    )
                if retry_gen_stale:
                    self._wakeup.set()
                    return True
                stale_idle_for_retry = bool(
                    regime == "idle"
                    and explicit is None
                    and not rising_to_stand
                    and not settling
                    and recenter_plan is None
                )
                if ordinary_walk or ordinary_turn or stale_idle_for_retry:
                    live_ctx_r = self._current_context()
                    live_reg_r = compile_motion_directive(live_ctx_r)[2]
                    retry_ctx_stale = False
                    if ordinary_walk and not (
                        live_reg_r == "walking" or (speculative_turn_exit and live_reg_r == "turning")
                    ):
                        retry_ctx_stale = True
                    elif ordinary_turn and not (
                        live_reg_r == "turning"
                        and (float(ctx.yaw_rate_rps) * float(live_ctx_r.yaw_rate_rps)) > 0.0
                    ):
                        retry_ctx_stale = True
                    elif stale_idle_for_retry and live_reg_r in ("walking", "turning"):
                        retry_ctx_stale = True
                    if retry_ctx_stale:
                        self._wakeup.set()
                        return True
                retry_tags = [
                    name
                    for name, cond in (
                        ("turn_drift", turn_drift_bad),
                        ("turn_dir", turn_dir_bad),
                        ("turn_whip", turn_whip),
                        ("turn_recoil", turn_recoil_bad),
                        ("turn_flat", turn_flat_shuffle),
                        ("idle_runaway", idle_runaway),
                        ("brake_runaway", brake_runaway),
                        ("posture_collapse", posture_collapse),
                        ("straight_drift", straight_drift),
                        ("crab_step", crab_step),
                        ("yaw_overshoot", yaw_overshoot and not straight_drift and not crab_step),
                        ("chase_runaway", chase_runaway and not yaw_overshoot),
                    )
                    if cond
                ]
                with self._lock:
                    self._retry_count += 1
                    self._last_retry_reason = ",".join(retry_tags) or "guardrail"
                retry_payload = dict(payload)
                retry_bf: int | None = None
                if branch_target is not None and branch_target.seq > 0 and branch_target.frames:
                    if branch_frame is not None:
                        base_bf = int(used_bf) if isinstance(used_bf, int) else int(branch_frame)
                        # 若 branch_target 已被 _hard_stop_brake 冻结在制动落帧，重抽必须严格钉死原 brake_frame，
                        # 绝不能按墙钟 live_f 跳到旧弯道 walking 段末帧引发 +111° / 0.85 m 瞬移甩头！
                        if hard_stop_brake is not None and hard_stop_brake[2] == branch_target.seq:
                            retry_bf = min(len(branch_target.frames), max(1, base_bf))
                        elif branch_target.started_at is not None:
                            fps_bt = max(1.0, branch_target.fps)
                            live_f = int(math.floor(max(0.0, self._clock() - branch_target.started_at) * fps_bt))
                            lead_r = max(4, int(self.settings.locomotion_branch_lead_frames))
                            retry_bf = min(len(branch_target.frames), max(base_bf, live_f + lead_r))
                        else:
                            retry_bf = min(len(branch_target.frames), max(1, base_bf))
                    else:
                        retry_bf = max(1, len(branch_target.frames))
                    retry_payload["branch_seq"] = branch_target.seq
                    retry_payload["branch_frame"] = retry_bf
                if idle_runaway:
                    retry_payload.update(
                        constraint_mode="waypoints",
                        v_fwd_mps=0.0,
                        v_right_mps=0.0,
                        yaw_rate_rps=0.0,
                        cfg_text=2.0,
                    )
                    retry_payload.pop("ramp_s", None)
                elif brake_runaway:
                    retry_payload.update(
                        constraint_mode="waypoints",
                        v_fwd_mps=0.0,
                        v_right_mps=0.0,
                        yaw_rate_rps=0.0,
                        ramp_s=0.65,
                        cfg_text=2.0,
                    )
                elif posture_collapse and retry_payload.get("waypoints_local"):
                    # 抽到弯腰/低头跌撞坏种子时，同分支重采样并注入直立骨盆高度约束（root_y=0.94）
                    with self._lock:
                        can_root_y = self._root_y_supported
                    if can_root_y:
                        retry_payload["waypoints_local"] = [
                            {**wp, "root_y": 0.94} if isinstance(wp, Mapping) else wp
                            for wp in retry_payload["waypoints_local"]
                        ]
                elif posture_collapse and idle_upright_guard:
                    # 平静待机或急停站定抽到弯腰低头坏种子（如 explore_04 ch=177 1.2375 m / goto_05 ch=140 1.3975 m）时，
                    # 用直立站姿 + root_y=0.94 重采样。
                    with self._lock:
                        can_root_y = self._root_y_supported
                    retry_payload.update(
                        prompt="A person stands tall and upright calmly.",
                        constraint_mode="waypoints",
                        v_fwd_mps=0.0,
                        v_right_mps=0.0,
                        yaw_rate_rps=0.0,
                        cfg_text=2.0,
                    )
                    retry_payload.pop("ramp_s", None)
                    if can_root_y:
                        retry_payload["waypoints_local"] = [
                            {"frame": 19, "forward": 0.0, "right": 0.0, "heading_delta": 0.0, "root_y": 0.94},
                            {"frame": 39, "forward": 0.0, "right": 0.0, "heading_delta": 0.0, "root_y": 0.94},
                        ]
                        retry_payload["waypoint_heading"] = True
                elif yaw_overshoot:
                    # 弯道提示词抽到甩头过转坏种子时，退回直行风格提示词并强制开启 waypoint_heading 精确约束朝向
                    retry_payload["prompt"] = base_walk_style_prompt
                    retry_payload["waypoint_heading"] = True
                    retry_payload["cfg_text"] = 1.5
                elif turn_dir_bad:
                    # 实机 A/B 证明 "briskly" + cfg=2.4 会飙出 217°/s 猛甩和平脚；
                    # 猛甩（>140°/s）保持 cfg_text=2.0 降躁，哑火/平脚/回撤改用明确迈步指令 + cfg_text=2.1。
                    retry_payload["cfg_text"] = 2.0 if (turn_whip and signed_turn_deg >= 20.0) else 2.1
                    if "with arms at their sides" not in str(retry_payload.get("prompt", "")).lower():
                        retry_payload["prompt"] = (
                            "A person takes steps and turns around in place to the left."
                            if want_turn_sign > 0.0
                            else "A person takes steps and turns around in place to the right."
                        )
                resp2 = self._request_step(retry_payload, session_id)
                with self._lock:
                    self._step_ms = round((time.perf_counter() - started) * 1000, 2)
                if resp2 is None:
                    # 首次结果已经触发质量护栏。服务故障时不能把该候选当作成功的替代品送出。
                    return False
                else:
                    fps2 = float(resp2.get("fps") or fps)
                    pose2 = resp2["pose"]
                    has_bf2 = "branch_frame" in resp2
                    used_bf2 = resp2.get("branch_frame")
                    if not has_bf2 and retry_bf is not None:
                        used_bf2 = retry_bf
                    anc_o2 = inherited_origin
                    anc_h2 = inherited_heading
                    if isinstance(used_bf2, int) and branch_target is not None and branch_target.frame_anchors:
                        aidx2 = min(len(branch_target.frame_anchors) - 1, max(0, int(used_bf2) - 1))
                        anc_h2, anc_o2 = branch_target.frame_anchors[aidx2]
                    span2, tail2, _, hdg2_deg = _pose_drift_metrics(
                        pose2,
                        stride_scale=stride_scale,
                        fps=fps2,
                        inherited_origin=anc_o2,
                    )
                    min_y_ratio2 = _pose_min_root_y_ratio(pose2)
                    min_head_ratio2 = _pose_min_head_y_ratio(pose2)
                    collapse2 = bool(
                        (min_y_ratio2 is not None and min_y_ratio2 < pelvis_collapse_thresh)
                        or (head_collapse_thresh > 0.0 and min_head_ratio2 is not None and min_head_ratio2 < head_collapse_thresh)
                    )
                    signed2 = hdg2_deg * want_turn_sign
                    if posture_collapse:
                        score1 = min(
                            min_y_ratio if min_y_ratio is not None else 1.0,
                            min_head_ratio if (head_collapse_thresh > 0.0 and min_head_ratio is not None) else 1.0,
                        )
                        score2 = min(
                            min_y_ratio2 if min_y_ratio2 is not None else 1.0,
                            min_head_ratio2 if (head_collapse_thresh > 0.0 and min_head_ratio2 is not None) else 1.0,
                        )
                        better = score2 > score1
                    elif collapse2:
                        better = False
                    elif turn_runaway:
                        peak2, recoil2, lift2 = _pose_turn_quality_metrics(
                            pose2,
                            stride_scale=stride_scale,
                            fps=fps2,
                            want_turn_sign=want_turn_sign,
                        )
                        if (turn_whip or turn_recoil_bad or turn_flat_shuffle) and not turn_drift_bad:
                            def _turn_badness(s_deg: float, sp: float, pk: float, rc: float, lf: float | None) -> float:
                                score = 0.0
                                score += max(0.0, 22.0 - s_deg) * 2.5
                                score += max(0.0, sp - turn_span_limit) * 100.0
                                score += max(0.0, pk - 135.0) * 1.2
                                score += max(0.0, rc - 10.0) * 3.0
                                if lf is not None and lf < 0.028:
                                    score += (0.028 - lf) * 2000.0
                                return score
                            b1 = _turn_badness(signed_turn_deg, span_m, turn_peak_dps, turn_recoil_deg, turn_foot_lift_m)
                            b2 = _turn_badness(signed2, span2, peak2, recoil2, lift2)
                            better = (b2 < b1) and (span2 <= max(span_m + 0.15, 0.58))
                        elif turn_dir_bad and not turn_drift_bad:
                            better = (signed2 > signed_turn_deg) and (span2 <= 0.55)
                        elif turn_drift_bad and not turn_dir_bad:
                            better = (span2 < span_m) and (signed2 >= 12.0 or signed_turn_deg < 12.0)
                        else:
                            better = (signed2 > signed_turn_deg) or (span2 < span_m)
                    elif chase_runaway:
                        roots2 = pose2.get("root_positions")
                        hdgs2 = pose2.get("root_heading")
                        max_lat_v2 = _pose_peak_lateral_speed_mps(pose2, stride_scale=stride_scale, fps=fps2)
                        act_r2 = straight_r1
                        if roots2 is not None and len(roots2) >= 6:
                            h0_2s = float(hdgs2[0]) if (hdgs2 is not None and len(hdgs2) > 0) else float(anc_h2 or 0.0)
                            dx2s = float(roots2[-1][0]) - float(roots2[0][0])
                            dz2s = float(roots2[-1][2]) - float(roots2[0][2])
                            act_r2 = abs((-dx2s * math.cos(h0_2s) + dz2s * math.sin(h0_2s)) * stride_scale)
                        if straight_drift:
                            better = (
                                (abs(hdg2_deg) < abs(hdg_delta_deg) - 3.0)
                                or (max_lat_v2 < max_lat_v1 - 0.12)
                                or (act_r2 < straight_r1 - 0.10)
                            )
                        else:
                            err2_m = chase_err_m
                            if roots2 is not None and len(roots2) >= 2 and chase_waypoints:
                                h0_2 = float(hdgs2[0]) if (hdgs2 is not None and len(hdgs2) > 0) else float(anc_h2 or 0.0)
                                dx2 = float(roots2[-1][0]) - float(roots2[0][0])
                                dz2 = float(roots2[-1][2]) - float(roots2[0][2])
                                af2 = dx2 * math.sin(h0_2) + dz2 * math.cos(h0_2)
                                ar2 = -dx2 * math.cos(h0_2) + dz2 * math.sin(h0_2)
                                wp_last = chase_waypoints[-1]
                                err2_m = math.hypot(af2 - float(wp_last["forward"]), ar2 - float(wp_last["right"])) * stride_scale
                            act2_deg, tgt2_deg, max2_deg, rate2_dps, _ = _pose_chase_yaw_metrics(
                                pose2,
                                chase_waypoints,
                                fps=fps2,
                                inherited_heading=anc_h2,
                            )
                            yaw2_err = max(abs(act2_deg - tgt2_deg), max2_deg)
                            if yaw_overshoot:
                                better = (
                                    (yaw2_err < chase_yaw_err_deg - 3.0)
                                    or (rate2_dps < chase_peak_yaw_dps - 15.0 and yaw2_err <= chase_yaw_err_deg + 5.0)
                                    or (crab_step and max_lat_v2 < max_lat_v1 - 0.12)
                                ) and (err2_m <= max(chase_err_m + 0.35, 0.90))
                            else:
                                better = (err2_m < chase_err_m) or (goal_approach_chunk and tail2 < tail_speed_mps)
                    else:
                        better = (
                            tail2 < tail_speed_mps
                            or span2 < span_m
                            or (idle_runaway and abs(hdg2_deg) < abs(hdg_delta_deg))
                        )
                    if better:
                        resp = dict(resp2)
                        pose_dict = pose2
                        fps = fps2
                        has_bf_key = has_bf2
                        used_bf = used_bf2
                        branch_missed = bool(has_bf2 and retry_bf is not None and used_bf2 is None)
                        inherited_origin = anc_o2
                        inherited_heading = anc_h2
                        if isinstance(used_bf2, int) and branch_target is not None and branch_target.frame_anchors:
                            anchor_source = branch_target

        frame_anchors: list[tuple[float, tuple[float, float]]] = []
        yaw_handoff_out: list[float] = []
        expressive_stop = settling and cur.stop_prompt is not None and " while " in prompt
        effective_stab_mode = "expressive" if rising_to_stand or expressive_stop else stab_mode
        # 减速尾迹通常早于收脚动画结束。让自然续接的待机段继承落脚点；
        # 显式手势/表演结束回平静待机或直接切原地转身时（无论是否带 navmesh allow_travel 授权），只要结束落点仍在
        # 导航落脚合法封顶半径（0.75 m + 1 cm 浮点余量）以内，同样保持原落脚点不强行回中拖滑双脚。
        post_expressive_settle = False
        if (
            cur is not None
            and cur.explicit
            and explicit is None
            and regime in ("idle", "turning")
            and not (do_reset or rising_to_stand or settling)
            and inherited_origin is not None
        ):
            roots_p = pose_dict.get("root_positions")
            if roots_p is not None and len(roots_p) > 0:
                err_m = math.hypot(
                    float(roots_p[0][0]) - float(inherited_origin[0]),
                    float(roots_p[0][2]) - float(inherited_origin[1]),
                )
                post_expressive_settle = err_m <= (_NAVIGATION_SETTLE_MAX_RADIUS_M + 0.01)
        # 关键（P0 回归 goto_05/explore_05）：hard_stop_active 只控制急停短窗与切段节奏，绝不能关闭
        # navigation_settle！否则终点近障或取消急停后的下一段 idle 会丢弃 prev_chunk.stance 并把
        # recenter_thresh_m 骤降回 0.14 m，造成 10 cm 刚体前跳 + 26 cm 平脚倒滑。
        navigation_settle = bool(
            cur is not None
            and explicit is None
            and not branch_missed
            and not (do_reset or rising_to_stand or settling)
            and (
                post_expressive_settle
                or (
                    not cur.explicit
                    and regime in ("idle", "turning") and (cur.navigation or ctx.navigation)
                )
            )
        )
        plain_idle = effective_stab_mode == "idle" and explicit is None and not (braking_from_walk or settling)
        if (
            (ordinary_turn or ordinary_walk) and anchor_source is not None and anchor_source.stance is not None
            and inherited_origin is not None and inherited_heading is not None
        ):
            # 站定时的整体对齐已在输出帧生效，离开待机时仅折入分支锚点一次。
            stance = anchor_source.stance
            inherited_heading, inherited_origin = self.retargeter.aligned_anchor(
                inherited_heading, inherited_origin, stance.yaw, stance.shift,
            )
        frames = self.retargeter.retarget_pose_dict(
            pose_dict,
            fps=fps,
            stabilize_mode=effective_stab_mode,
            hand_pose=_prompt_hand_pose(prompt),
            preserve_relative_yaw=(expressive_stationary or rising_to_stand),
            expressive_travel=travel_enabled,
            is_braking=braking_from_walk,
            goal_plant=goal_approach_chunk,
            navigation_settle=(navigation_settle or goal_approach_chunk or recenter_plan is not None),
            preserve_gait=(
                ordinary_walk
                and (not path_chase_used or (not chase_is_curved and not goal_approach_chunk))
                and ctx.v_fwd_mps > abs(ctx.v_right_mps)
            ),
            anchor_heading_rad=inherited_heading,
            anchor_origin_xz=inherited_origin,
            out_anchors=frame_anchors,
            out_yaw_handoff=yaw_handoff_out,
        )
        with self._lock:
            if session_id != self._session_id or not self._enabled:
                return False
            self._service_ready = True
            self._step_retry_at = 0.
            self._consecutive_failures = 0
            self._last_error = None
        # 刹停段属于动态屈膝卸力动作，起身段起步处于低胯/平躺姿态，均不可套用平静待机的 0.80 弯腰看门狗。
        if rising_to_stand or expressive_stop:
            health_mode = "expressive"
        elif braking_from_walk:
            health_mode = "walking"
        else:
            health_mode = stab_mode
        healthy, reject_reason, _health_metrics = assess_chunk_health(
            frames,
            fps=fps,
            mode=health_mode,
            profile=self.retargeter.profile,
        )
        if (not healthy and health_mode == "idle"
                and (reject_reason or "").startswith("hand_rot_jitter")):
            repaired = repair_idle_wrists(frames, fps)
            if repaired:
                healthy, reject_reason, _health_metrics = assess_chunk_health(
                    frames, fps=fps, mode=health_mode, profile=self.retargeter.profile,
                )
                if healthy:
                    with self._lock:
                        self._wrist_repairs += repaired
        stale_idle_candidate = bool(
            regime == "idle"
            and explicit is None
            and not rising_to_stand
            and not settling
            and recenter_plan is None
        )
        if not healthy:
            # 若一段非显式过渡/刹停 idle 算完时，导航已经恢复行走或转向，直接静默丢弃该过期段：
            # 绝不能让本就要作废的 idle 段把 _pending_reset 置位，拖累紧接着的 walking 走 780 ms 全量重置！
            if stale_idle_candidate:
                live_ctx_unhealthy = self._current_context()
                if compile_motion_directive(live_ctx_unhealthy)[2] in ("walking", "turning"):
                    self._wakeup.set()
                    return True
            with self._lock:
                if explicit_gen != self._explicit_generation:
                    return True
                self._rejected_chunks += 1
                self._last_reject_reason = reject_reason
                self._pending_reset = True
                self._chain_len = 0
                self._rising_chain_len = 0
                self._next_chunk = None
            if path_retry:
                self._reject_replanned_travel(explicit_gen)
            return True

        settle_target = _gesture_target(prompt) if settling and cur.stop_prompt else None
        settle_hit = _gesture_hit(settle_target, frames, pose_dict, retarget_scale) if settle_target else False
        track_continuation = bool(
            requested and (wave or requested == "clap" or requested.startswith("point_forward_"))
        )
        hit = _gesture_hit(requested, frames, pose_dict, retarget_scale) if (target or track_continuation) else False
        if target:
            with self._lock:
                if self._explicit_generation != explicit_gen:
                    return True
                remaining_s = (self._explicit_expires_at or 0) - self._clock()
                self._gesture_result = {"target": target, "hit": hit, "retried": gesture_retry}
                if self._gesture_playback != "started":
                    self._gesture_playback = "candidate"
            # 只重试首段一次，不能在收势时强行再抬手或再次迈步。侧移仍须地图复检。
            # 复合步行先验路线，避免在一条会被地图否决的路线上浪费手势重试。
            solo_wave = wave and re.fullmatch(
                r"(?:a person )?waves? (?:with )?(?:their |the )?(?:left|right) hand[.!]?",
                explicit, re.IGNORECASE,
            )
            if (not hit and retry is None and not do_reset and cur is not None
                    and remaining_s > max(1.0, elapsed_s * 2 + .3)
                    and (target == "overhead" or solo_wave
                         or (target in ("left", "right") and travel_enabled and self._path_limit is not None))):
                return self._produce_once((explicit_gen, {
                    "gesture": target, "forward": 0.0,
                    "right": {"left": -.38, "right": .38}.get(target, 0.0),
                }))
        # 自由表演的骨骼保留了相对转身；移动轴随身体朝向转，不能用固定的片段起始角投影弧线。
        velocity_anchors = frame_anchors
        headings = pose_dict.get("root_heading")
        if travel_enabled and headings is not None:
            velocity_anchors = [(float(h), anchor[1]) for h, anchor in zip(headings, frame_anchors)]
        if travel_enabled and velocity_anchors:
            plan = self._check_travel_path(
                frame_anchors, fps, stride_scale, velocity_anchors[0][0]
            )
            if plan is not None:
                # 前探偏移触发正前方近障时，改试纯侧移。生成后的整条轨迹仍须复检。
                if retry is None and target in ("left", "right") and plan["reason"] == "front_obstacle":
                    plan.update(forward=0.0, right=-.38 if target == "left" else .38)
                with self._lock:
                    if explicit_gen != self._explicit_generation:
                        return True
                    rem_plan_s = (self._explicit_expires_at or 0.0) - self._clock()
                    # 复合步行首轮缩短步距后若仍遇障（例如模型自由步幅偏大触碰走廊边缘），
                    # 再兜底一次原地手势，避免整次挥手/拍手/指向直接消失；原地段仍不安全则坚决取消。
                    stationary_fallback = bool(
                        walk is not None
                        and path_retry
                        and not stationary_retry
                        and (attempt.get("forward") or attempt.get("right"))
                        and not do_reset
                        and cur is not None
                        and rem_plan_s > max(0.8, elapsed_s + 0.3)
                    )
                    if stationary_fallback:
                        plan.update(forward=0.0, right=0.0)
                    # 同一路线只重算一次，单纯换过手势不消耗地图重算机会；
                    # 但纯侧移在手势重试后若已完全无空间（0 速），无需再做空转重算。
                    no_room_after_gesture = bool(
                        retry is not None and walk is None and not plan["forward"] and not plan["right"]
                    )
                    cancel = (path_retry and not stationary_fallback) or no_room_after_gesture
                    self._travel_plan = {
                        **plan, "action": "cancel" if cancel else "replan",
                        "path_retried": path_retry or not cancel,
                    }
                if cancel:
                    self.cancel_expression_travel(explicit_gen)
                    return True
                # 只重算一次，按此刻真正播放的帧重新选择历史分支。
                if walk is not None and gesture_retry:
                    plan["gesture"] = requested
                return self._produce_once((explicit_gen, plan))
        if (walk is not None and target and not hit and not gesture_retry
                and not do_reset and cur is not None
                and remaining_s > max(1., elapsed_s * 2 + .3)):
            # 沿用已缩短或清零的速度；新候选仍要整段通过地图检查。
            return self._produce_once((explicit_gen, {**attempt, "gesture": target}))
        if regime == "turning" or plain_idle:
            # 原地旋转参考系造成的原点变化不代表行走，不能进入下一步的速度混合。
            root_vels = [(0., 0.)] * len(frames)
        else:
            root_vels = compute_local_root_velocities(velocity_anchors, fps=fps, scale=stride_scale)
        goal_arrive_s: float | None = None
        if goal_approach_chunk and root_vels:
            last_moving_idx = -1
            for idx_v, (vf_v, vr_v) in enumerate(root_vels):
                if math.hypot(vf_v, vr_v) > 0.18:
                    last_moving_idx = idx_v
            if 0 <= last_moving_idx < len(root_vels) - 4:
                goal_arrive_s = (last_moving_idx + 1) / max(1.0, float(fps))
        valid_contacts, contacts_ok, contacts_degrade = _validate_foot_contacts(
            pose_dict.get("foot_contacts"), len(frames)
        )
        chunk = _MotionChunk(
            seq=int(resp.get("seq") or 0),
            prompt=prompt,
            stabilize_mode=effective_stab_mode,
            fps=fps,
            frames=frames,
            regime=regime,
            explicit=bool(explicit),
            # 只有周期性重锚或防卡死起身重锚才走 800ms 慢淡入；真神经分支走 80ms 微抛光；迟到走 300ms。
            reanchored=(periodic_reanchor or rising_reanchor),
            frame_anchors=frame_anchors,
            root_vels=root_vels,
            target_speed_mps=live_speed,
            is_braking=braking_from_walk or settling,
            is_stop_settle=bool(prompt_hard_stop),
            navigation=(ordinary_walk and ctx.navigation) or navigation_settle or goal_approach_chunk or recenter_plan is not None,
            recenter=(recenter_plan is not None),
            path_chase=path_chase_used,
            goal_approach=goal_approach_chunk,
            goal_arrive_s=goal_arrive_s,
            goal_xy_m=req_goal_xy if path_chase_used else None,
            chase_turn_deg=float(chase_turn_deg) if path_chase_used else 0.0,
            turn_sign=(
                (1.0 if safe_yaw_rate > 0.0 else (-1.0 if safe_yaw_rate < 0.0 else 0.0))
                if regime == "turning"
                else 0.0
            ),
            goal_id=req_goal_id if path_chase_used else 0,
            path_id=req_path_id if path_chase_used else 0,
            local_ego_active=bool(path_target.get("local_ego_active")) if (path_chase_used and path_target is not None) else False,
            inherited_heading=inherited_heading,
            prompt_generation=explicit_gen if explicit else None,
            gesture_hit=track_continuation and hit,
            is_rising=rising_to_stand,
            is_living_idle=living_idle_chunk,
            travel_generation=travel_gen if travel_enabled and not stationary_retry else None,
            yaw_handoff_rad=float(yaw_handoff_out[0]) if yaw_handoff_out else 0.0,
            foot_contacts=valid_contacts,
            contacts_reliable=contacts_ok,
            contacts_degrade_reason=contacts_degrade,
            waypoint_heading=bool(payload.get("waypoint_heading", True)),
            min_settle_offset_s=(
                soft_inplace_settle_frame / max(1.0, float(fps))
                if soft_inplace_guided and soft_inplace_settle_frame > 0
                else 0.0
            ),
        )
        gen_ms = resp.get("generation_ms")
        # 推理和重定向期间可能已进入预停窗、停止直发、转向反转、从转身切入起步，
        # 或任意非显式 idle（含普通预取、刹停收步、短时擦障触发的 prompt_hard_stop）在算完前导航已恢复行走/转身。
        # 锁外读取，避免和驱动线程反向拿锁。
        live_ctx_done = self._current_context() if (ordinary_walk or ordinary_turn or stale_idle_candidate) else None
        live_regime_done = compile_motion_directive(live_ctx_done)[2] if live_ctx_done is not None else None
        still_walking = (
            not ordinary_walk
            or live_regime_done == "walking"
            or (speculative_turn_exit and live_regime_done == "turning")
        )
        # 激活前复核目标代号：若推理期间目标已取消或已切换为新目标，作废旧目标的迟到步行片段。
        if path_chase_used and req_goal_id > 0 and live_ctx_done is not None:
            live_pt = live_ctx_done.path_target if isinstance(live_ctx_done.path_target, Mapping) else None
            live_gid = int(live_pt.get("goal_id") or 0) if live_pt is not None else 0
            if not live_ctx_done.navigation or (live_gid > 0 and live_gid != req_goal_id):
                still_walking = False
        still_turning = (
            not ordinary_turn
            or (
                live_regime_done == "turning"
                and live_ctx_done is not None
                and (float(ctx.yaw_rate_rps) * float(live_ctx_done.yaw_rate_rps)) > 0.0
            )
        )
        stale_idle_prefetch = bool(stale_idle_candidate and live_regime_done in ("walking", "turning"))
        now_done = self._clock()
        with self._lock:
            if not self._enabled or session_id != self._session_id:
                return False
            if speculative_turn_exit and (
                walk_gen != self._walk_generation
                or turn_gen != self._turn_generation
                or not still_walking
                or self._current_chunk is not cur
                or (cur is not None and cur.drive_revoked)
            ):
                self._wakeup.set()
                return True
            if ordinary_walk and (walk_gen != self._walk_generation or not still_walking):
                self._wakeup.set()
                return True
            if ordinary_turn and (turn_gen != self._turn_generation or not still_turning):
                self._wakeup.set()
                return True
            if stale_idle_prefetch:
                self._wakeup.set()
                return True
            if explicit and not self._active_explicit_prompt_locked(now_done):
                return True
            if self._explicit_generation != explicit_gen:
                if explicit:
                    return True
                # 仅保留普通非表演续段兜底，不能复活已取消的动作。
                if (
                    not urgent
                    and not regime_changed
                    and self._next_chunk is None
                    and self._current_chunk is cur
                    and cur is not None
                    and cur.started_at is not None
                    and (cur.duration_s - (now_done - cur.started_at)) < 1.0
                ):
                    chunk.seamless_seam = (not do_reset)
                    self._next_chunk = chunk
                return True
            if settle_target:
                self._settle_gesture_result = {"target": settle_target, "hit": settle_hit}
            if stationary_retry:
                # 原地替代段及其续段不再发送移动轴，也不重复尝试被阻断的路线。
                self._explicit_prompt = prompt
                self._travel_generation = None
                self._travel_plan = {**(self._travel_plan or {}), "action": "stationary"}
                if target in ("left", "right"):
                    self._gesture_playback = "replaced"
            self._pending_reset = False
            self._chunks_generated += 1
            if recenter_plan is not None:
                self._recenter_pending = None
                self._recenter_attempts += 1
                self._recenter_cooldown_until = now_done + _RECENTER_COOLDOWN_S
                self._recenter_last_result = "generated"
                self._recenter_last_distance_m = float(recenter_plan.get("distance_m", 0.0))
                self._recenter_last_residual_m = float(recenter_plan.get("residual_m", 0.0))
            if living_idle_chunk:
                self._living_idle_count += 1
            if rising_to_stand:
                self._rising_chain_len += 1
            else:
                self._rising_chain_len = 0
            if do_reset:
                self._chain_len = 1
                if periodic_reanchor or rising_reanchor:
                    self._reanchor_count += 1
            else:
                self._chain_len += 1
            self._last_chunk_at = now_done
            if isinstance(gen_ms, (int, float)):
                g_val = float(gen_ms)
                self._last_generation_ms = round(g_val, 2)
                if math.isfinite(g_val) and g_val > 0.0:
                    # 不用无历史慢帧拉长后续动作切换；首次尚无历史时只给保守的启动估计。
                    if cur is not None and not do_reset:
                        cost = max(g_val, elapsed_s * 1000)
                        self._gen_ms_ema = cost if self._gen_ms_ema is None else .7 * self._gen_ms_ema + .3 * cost
                    elif self._gen_ms_ema is None:
                        self._gen_ms_ema = min(g_val, 320.0)
            if resp.get("text_encoder_mode"):
                self._text_encoder_mode = str(resp["text_encoder_mode"])

            if self._current_chunk is None:
                self._urgent_cutover = False
                self._next_chunk = None
                self._queued_after_next = None
                self._activate_chunk_locked(chunk, now_done)
            elif (
                speculative_turn_exit
                and not do_reset
                and branch_target is not None
                and self._current_chunk is branch_target
                and self._current_chunk.started_at is not None
            ):
                # 转完起走投机预取命中：未错过预计对正帧才标 seamless_seam；若 GPU 偏慢已错过对正帧，
                # 退回柔和快切（seamless_seam=False）避免过时 yaw_handoff 瞬移。
                cur_el_spec = max(0.0, now_done - self._current_chunk.started_at)
                on_time = cur_el_spec <= (spec_exit_t + 0.06)
                chunk.start_offset_s = 1.0 / max(1.0, chunk.fps)
                if on_time:
                    chunk.cutover_at_elapsed_s = min(self._current_chunk.duration_s, spec_exit_t)
                    chunk.seamless_seam = True
                    self._next_chunk = chunk
                    self._queued_after_next = None
                else:
                    chunk.seamless_seam = False
                    chunk.fast_cutover = True
                    self._next_chunk = None
                    self._queued_after_next = None
                    self._activate_chunk_locked(chunk, now_done)
            elif (
                (urgent or regime_changed)
                and not do_reset
                and isinstance(used_bf, int)
                and branch_target is not None
                and self._current_chunk is branch_target
                and self._current_chunk.started_at is not None
            ):
                cutover_elapsed = min(self._current_chunk.duration_s, used_bf / max(1.0, self._current_chunk.fps))
                cur_elapsed_now = now_done - self._current_chunk.started_at
                # 显式表演/回待机始终等到精确分支帧 0 mm 原生神经接力；
                # 移动起停优先等待精确神经分支帧（<= 150 ms），减少线性硬切拉扯四肢；
                # 空闲或行走切入原地转身存在静态前摇（turn_trim_s >= 0.20 s），或旧行走段已撤销驱动、
                # 或从 turning 退出等待 walking 接管时，立即切入不额外干等死分支。
                loco_immediate = bool(regime_changed and explicit is None)
                turn_entry = bool(regime == "turning" and cur is not None and cur.regime in ("idle", "walking"))
                # 仅从非停步态 idle 起转时保留 hand_disp>8cm 放手保护（避免裁掉拍手/挥手放手过程）；
                # 从 walking 或刚急停收稳态（is_stop_settle）切转时双手本在体侧，不因摆臂/外张回落打断静态起转前摇裁剪。
                turn_trim_s = (
                    _turning_onset_offset_s(
                        chunk.frame_anchors,
                        float(payload.get("yaw_rate_rps") or 0.0),
                        chunk.fps,
                        frames=(
                            chunk.frames
                            if (cur is not None and cur.regime == "idle" and not cur.is_stop_settle)
                            else None
                        ),
                    )
                    if turn_entry
                    else 0.0
                )
                if turn_trim_s > 0.0:
                    # 裁前摇后至少保留 0.95 s 播放缓冲，叠加 0.55 s 尾段平滑延展可吸收完整双次重试不出现 buf_s=0.00 断粮。
                    turn_trim_s = min(turn_trim_s, max(0.0, chunk.duration_s - 0.95))
                needs_turn_trim = bool(turn_entry and turn_trim_s >= 0.20)
                loco_branch_wait_cap = (
                    0.40
                    if (
                        cur is not None
                        and cur.regime == "walking"
                        and regime == "walking"
                        and not goal_approach_urgent
                    )
                    else 0.15
                )
                braked_on_branch = bool(
                    self._hard_stop_brake is not None
                    and self._hard_stop_brake[2] == branch_target.seq
                )
                wait_for_exact_branch = (
                    (
                        not prompt_hard_stop
                        and not settling
                        and not needs_turn_trim
                        and not braked_on_branch
                        and not branch_target.drive_revoked
                        and branch_target.tail_start is None
                    )
                    and (cur_elapsed_now < cutover_elapsed)
                    and ((not loco_immediate) or ((cutover_elapsed - cur_elapsed_now) <= loco_branch_wait_cap))
                )
                if wait_for_exact_branch:
                    # Arrived BEFORE the planned branch frame: schedule exact neural handoff!
                    chunk.cutover_at_elapsed_s = cutover_elapsed
                    chunk.seamless_seam = True
                    self._urgent_cutover = False
                    self._next_chunk = chunk
                    self._queued_after_next = None
                else:
                    # Locomotion start/stop immediate cutover, or slightly late past branch frame.
                    chunk.seamless_seam = False
                    # 软取消原地收脚已平滑把双脚归位，切入站定段走常规 ~320 ms 柔和融合（不走 100 ms 快切硬拽）
                    chunk.fast_cutover = (loco_immediate and not (soft_inplace_active and not hard_stop_active)) or settling
                    if regime == "walking" and cur is not None and cur.regime in ("idle", "turning"):
                        # 起步/转完起走首段跳过第 0 帧静止衔接帧，激活瞬间即进入抬脚迈步相位。
                        chunk.start_offset_s = 1.0 / max(1.0, chunk.fps)
                    elif turn_entry:
                        # 原地转身起手时裁掉 AMASS 0.5-1.4 s 静态准备前摇（空闲或行走切转均适用）；
                        # 若双手正在自然放手/过渡（hand_disp > 8 cm），turn_trim_s 自动收短不跳过放手过程。
                        chunk.start_offset_s = turn_trim_s
                    self._urgent_cutover = False
                    self._next_chunk = None
                    self._queued_after_next = None
                    self._activate_chunk_locked(chunk, now_done)
                    if needs_turn_trim and chunk.start_offset_s >= 0.35:
                        self._wakeup.set()
            elif (
                urgent
                and not do_reset
                and isinstance(used_bf, int)
                and branch_target is not None
                and self._next_chunk is branch_target
            ):
                # 从 _next_chunk 分支的新动作在旧段播完前就算完了：挂入 _queued_after_next，
                # 等旧段自然滚进 _next_chunk 后在精确 branch_frame 无缝接棒，全程 0 ms 冻结！
                chunk.cutover_at_elapsed_s = min(branch_target.duration_s, used_bf / max(1.0, branch_target.fps))
                chunk.seamless_seam = True
                self._urgent_cutover = False
                self._queued_after_next = chunk
            elif urgent or regime_changed:
                chunk.fast_cutover = bool(regime_changed and not urgent)
                self._urgent_cutover = False
                self._next_chunk = None
                self._queued_after_next = None
                self._activate_chunk_locked(chunk, now_done)
            else:
                # Normal end-of-chunk continuation (or natural return to idle at frame 40):
                # neural history is already continuous across frame 39 -> 0!
                # 若上一段是晚启 turning（整段净偏航 <8°），续段 #2 可能仍有半秒静态前摇，顺带裁掉让接棒即迈步。
                if (
                    regime == "turning"
                    and cur is not None
                    and cur.regime == "turning"
                    and cur.frame_anchors
                    and abs(_yaw_span_rad(cur.frame_anchors, 0.0, cur.duration_s, cur.fps)) < math.radians(8.0)
                ):
                    trim_s = _turning_onset_offset_s(
                        chunk.frame_anchors,
                        float(payload.get("yaw_rate_rps") or 0.0),
                        chunk.fps,
                    )
                    trim_s = min(trim_s, max(0.0, chunk.duration_s - 0.95))
                    if trim_s > (2.0 / max(1.0, chunk.fps) + 1e-6):
                        chunk.start_offset_s = trim_s
                chunk.seamless_seam = (not do_reset and not branch_missed)
                self._next_chunk = chunk
        return True

    def _run(self) -> None:
        while not self._stop_event.is_set():
            did_work = False
            try:
                did_work = self._produce_once()
            except Exception as exc:
                with self._lock:
                    self._step_failed_locked(RuntimeError(f"ardy bridge error: {type(exc).__name__}: {exc}"))
            if self._stop_event.is_set():
                break
            with self._lock:
                enabled = self._enabled
                ready = self._service_ready
                retry_at = self._step_retry_at
            if not enabled:
                wait_s = 0.5
            elif not ready:
                wait_s = max(.10, retry_at - self._clock())
            elif did_work:
                # 收到新动作或制动时直接唤醒；普通预取保留线程休眠。
                wait_s = 0.05
            else:
                wait_s = 0.10
            self._wakeup.wait(timeout=wait_s)
            self._wakeup.clear()


class CompositeIdleSource:
    """Routes BodyScheduler idle frames to ARDY (when active) with auto-fallback to VMC."""

    def __init__(
        self,
        primary: ArdyMotionBridge | None,
        fallback: Any | None,
        *,
        crossfade_ms: int = 300,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self._crossfade_s = max(0.0, float(crossfade_ms) / 1000.0)
        self._clock = clock
        self._lock = threading.Lock()
        self._active_source = "none"
        self._last_frame: FrameState | None = None
        self._handoff_from: FrameState | None = None
        self._handoff_started_at: float | None = None

    def latest_frame(self) -> FrameState | None:
        now = self._clock()
        frame: FrameState | None = None
        source = "none"

        if self.primary is not None:
            frame = self.primary.latest_frame()
            if frame is not None:
                source = "ardy"
        if frame is None and self.fallback is not None:
            frame = self.fallback.latest_frame()
            if frame is not None:
                source = "vmc"

        with self._lock:
            if source != self._active_source:
                if (
                    frame is not None
                    and self._last_frame is not None
                    and self._active_source != "none"
                    and self._crossfade_s > 0.0
                ):
                    self._handoff_from = self._last_frame.clone()
                    self._handoff_started_at = now
                else:
                    self._handoff_from = None
                    self._handoff_started_at = None
                self._active_source = source

            if frame is None:
                return None

            out = frame
            handoff_yaw = float(getattr(frame, "yaw_handoff_rad", 0.0) or 0.0)
            if self._handoff_from is not None and self._handoff_started_at is not None:
                if abs(handoff_yaw) > 1e-9:
                    self._handoff_from = rotate_frame_yaw(self._handoff_from, -handoff_yaw)
                progress = (now - self._handoff_started_at) / self._crossfade_s
                if progress < 1.0:
                    out = crossfade_frames(self._handoff_from, frame, progress)
                    out.yaw_handoff_rad = handoff_yaw
                else:
                    self._handoff_from = None
                    self._handoff_started_at = None
            last_copy = out.clone()
            last_copy.yaw_handoff_rad = 0.0
            self._last_frame = last_copy
            return out

    def snapshot(self) -> dict[str, Any]:
        base: dict[str, Any] = {}
        if self.fallback is not None:
            try:
                base = dict(self.fallback.snapshot())
            except Exception as exc:
                base = {"enabled": False, "connection": "error", "last_error": str(exc)}
        with self._lock:
            active_source = self._active_source
        base["active_source"] = active_source
        if self.primary is not None:
            base["ardy"] = self.primary.snapshot()
        return base
