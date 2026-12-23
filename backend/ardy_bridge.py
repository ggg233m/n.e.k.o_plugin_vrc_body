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

from ..config import BodyProfile, SafetyConfig
from ..model import FrameState, neutral_frame
from ..motion import smoothstep
from .ardy_retarget import (
    ArdyRetargeter,
    assess_chunk_health,
    repair_idle_wrists,
    compute_local_root_velocities,
    crossfade_frames,
    rotate_frame_yaw,
    sample_chunk_at,
    sample_velocity_at,
)


DEFAULT_ARDY_PROMPT = "A person stands calmly with relaxed arms."
# 活人待机微动作池（Living Idle）：静止站立后按情绪自然穿插 1 段（2 s），
# 全为 ARDY Core40 表现自然柔和、不跑位不深蹲的站立律动，播完无缝接回平静待机。
MOOD_LIVING_IDLE_PROMPTS: dict[str, tuple[str, ...]] = {
    "curious": (
        "A person looks around the room curiously with relaxed posture.",
        "A person gently tilts their head from side to side while inspecting the view ahead.",
        "A person leans slightly forward with hands loosely clasped behind their back, looking curiously ahead.",
        "A person shifts weight onto one foot and turns their head smoothly to glance left and right.",
        "A person lifts one hand thoughtfully toward their chin, then relaxes their arm calmly.",
        "A person raises one arm gently to point ahead toward something interesting, then lowers it relaxed.",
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
        "A person puts hands lightly behind their back and sways gently in place.",
        "A person rests hands loosely on their hips and looks forward comfortably.",
        "A person rolls their shoulders softly and lets their arms relax at their sides.",
        "A person shifts their weight gently from one foot to the other while standing relaxed.",
        "A person takes a slow relaxed breath, lifts their chest slightly, and drops their shoulders calmly.",
        "A person gently tilts their head and adjusts their posture calmly.",
    ),
    "sociable": (
        "A person raises their right hand in a warm gentle wave and lowers it smoothly.",
        "A person nods warmly twice with hands loosely folded in front of their waist.",
        "A person gestures gently with an open hand while leaning slightly forward attentively.",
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
        "A person walks forward naturally with relaxed swinging arms, glancing gently around.",
        "A person walks forward steadily and curiously with lively relaxed swinging arms.",
    ),
    "excited": (
        "A person walks forward briskly with upbeat swinging arms and lively posture.",
        "A person walks forward eagerly with light springy steps and natural arm swing.",
    ),
    "relaxed": (
        "A person strolls forward leisurely with calm, relaxed swinging arms.",
        "A person walks forward at an easy relaxed pace with gentle arm swing.",
    ),
    "sociable": (
        "A person walks forward warmly and naturally with relaxed open posture.",
    ),
    "cautious": (
        "A person walks forward carefully at a steady balanced pace.",
    ),
}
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


@dataclass(frozen=True)
class MotionContext:
    """Live locomotion & navigation snapshot fed into ARDY conditioning."""

    v_fwd_mps: float = 0.0
    v_right_mps: float = 0.0
    yaw_rate_rps: float = 0.0
    nav_mode: str = "idle"  # walking | turning | following | holding | idle
    mood: str = ""  # curious | excited | relaxed | sociable | cautious | content | ""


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
    is_rising: bool = False
    is_living_idle: bool = False
    travel_generation: int | None = None
    yaw_handoff_rad: float = 0.0

    @property
    def duration_s(self) -> float:
        if len(self.frames) <= 1:
            return 0.0
        return (len(self.frames) - 1) / max(1.0, self.fps)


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
            return "A person jogs backward briskly with balanced arms.", "walking", "walking"
        return "A person walks backward carefully with balanced relaxed arms.", "walking", "walking"
    if moving:
        if speed >= 2.35:
            return "A person jogs forward steadily with natural swinging arms.", "walking", "walking"
        return "A person walks forward naturally with relaxed swinging arms.", "walking", "walking"
    if turning:
        # 搭配 heading_only 约束（只锁朝向角、放开 root_xz 自由落脚），避免侧移交叉步和侧倾。
        if ctx.yaw_rate_rps > 0.0:
            return "A person turns smoothly to the left, stepping naturally.", "turning", "turning"
        return "A person turns smoothly to the right, stepping naturally.", "turning", "turning"
    return (default_prompt or DEFAULT_ARDY_PROMPT), "idle", "idle"


def _gesture_target(prompt: str) -> str | None:
    """只验收肯定、单义的动作，复合方向和否定句不做自动纠偏。"""
    text = prompt.lower()
    if re.search(r"\b(?:not|never|without|avoid|don't|doesn't|no)\b", text):
        return None
    if (re.search(r"\bboth (?:arms|hands)\b", text)
            and re.search(r"\b(?:overhead|above (?:the|their|her|his) head|over (?:the|their|her|his) head)\b", text)
            and not re.search(r"\b(?:starts?|begins?|lowers?) (?:with |from )?both\b", text)):
        return "overhead"
    if re.search(r"\b(?:side ?steps?|steps? sideways|steps?) (?:to (?:the )?)?(?:right|left)\b", text):
        dirs = set(re.findall(r"\b(?:right|left)\b", text))
        if len(dirs) == 1 and not re.search(r"\b(?:turns?|spins?|back|forward|then)\b", text):
            return dirs.pop()
    return None


def _gesture_hit(target: str, frames: list[FrameState], pose: Mapping[str, Any], scale: float) -> bool:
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
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        except (URLError, OSError, TimeoutError) as exc:
            raise ConnectionError(f"motion-service unreachable: {exc}") from exc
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
        client: Any | None = None,
        logger: Any = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.retargeter = ArdyRetargeter(profile, safety, hmd_stabilize=settings.hmd_stabilize)
        self.client = client if client is not None else ArdyHttpClient(settings.service_url, timeout_s=settings.timeout_s)
        self._context_provider = context_provider
        self._path_limit = path_limit
        self._travel_plan: dict[str, Any] | None = None
        self.logger = logger
        self._clock = clock

        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._enabled = bool(settings.enabled)
        self._session_id = uuid.uuid4().hex
        self._state = "offline" if self._enabled else "disabled"
        self._service_ready = False
        self._text_encoder_mode: str | None = None
        self._last_error: str | None = None
        self._consecutive_failures = 0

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

        self._explicit_prompt: str | None = None
        self._explicit_expires_at: float | None = None
        self._explicit_generation = 0
        self._travel_generation: int | None = None
        self._urgent_cutover = False
        self._pending_reset = False

        self._chain_len = 0
        self._rising_chain_len = 0
        self._reanchor_count = 0
        self._rejected_chunks = 0
        self._last_reject_reason: str | None = None
        self._chunks_generated = 0
        self._last_generation_ms: float | None = None
        self._prefetch_s = settings.prefetch_lead_s
        self._step_ms: float | None = None
        self._reset_ms: float | None = None
        self._wrist_repairs = 0
        self._gesture_result: dict[str, Any] | None = None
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
        self._hard_stop_until: float = 0.0
        # 硬急停期间（GPU 还在算原位即停段的 250-350 ms 内）对当前 walking 段做 65 ms 指数时间制动，
        # 彻底消灭 VRChat 已停稳、双脚仍在原地空跑 0.4 秒的现象。
        self._hard_stop_brake: tuple[float, float, int] | None = None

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

    def notify_hard_stop(self) -> None:
        """硬急停（撞墙/用户停步）：短窗内跳过 2 步前冲刹车段，并立即对在播行走段施加 65 ms 时间制动防原地空跑。"""
        now = self._clock()
        with self._lock:
            self._hard_stop_until = now + 0.85
            self._active_walk_style_prompt = None
            self._urgent_cutover = True
            cur = self._current_chunk
            if cur is not None and cur.regime == "walking" and cur.started_at is not None:
                cur_el = max(0.0, now - cur.started_at)
                if self._hard_stop_brake is None or self._hard_stop_brake[2] != cur.seq:
                    self._hard_stop_brake = (now, cur_el, cur.seq)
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
                self._state = "disabled"
                self._current_chunk = None
                self._next_chunk = None
                self._queued_after_next = None
                self._blend_from = None
                self._blend_from_chunk = None
                self._blend_from_yaw_offset_rad = 0.0
                self._blend_started_at = None
                self._pending_yaw_handoff_rad = 0.0
                self._rising_chain_len = 0
                self._gen_ms_ema = None
            else:
                if changed:
                    self._state = "loading" if self._service_ready else "offline"
                    self._pending_reset = True
            self._calm_idle_since = None
            self._next_living_idle_wait_s = self._pick_living_idle_wait_s()
        self._wakeup.set()
        return self.snapshot()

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
            self._explicit_prompt = clean
            self._explicit_expires_at = now + dur
            self._explicit_generation += 1
            travel = self._explicit_generation if allow_travel else None
            self._travel_generation = travel
            self._travel_plan = None
            self._gesture_result = None
            self._calm_idle_since = None
            if immediate:
                # 绝不清空已预取好的 _next_chunk！保留它作为断粮兜底缓冲，防止旧段剩 100-300 ms
                # 时新段还在 GPU 推理，导致角色在切换瞬间僵死冻结数百毫秒。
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

    def cancel_expression_travel(self, generation: int) -> None:
        """受阻时打断本次移步，不能清掉刚到的新表演或导航段。"""
        with self._lock:
            if generation != self._explicit_generation or generation != self._travel_generation:
                return
            # 全身共用一条播放时钟。保留当前重心与摆臂相位，从同一刹停帧续生成。
            cur = self._current_chunk
            if cur and cur.travel_generation == generation and cur.started_at is not None:
                now = self._clock()
                self._hard_stop_brake = (now, max(0.0, now - cur.started_at), cur.seq)
                self._blend_from_chunk = None
            self._explicit_generation += 1
            self._explicit_prompt = None
            self._explicit_expires_at = None
            self._travel_generation = None
            self._urgent_cutover = True
            if self._next_chunk and self._next_chunk.travel_generation == generation:
                self._next_chunk = None
            if self._queued_after_next and self._queued_after_next.travel_generation == generation:
                self._queued_after_next = None
        self._wakeup.set()

    def sample_expression_velocity(self, generation: int) -> tuple[float, float] | None:
        """只取当前表演实际剥离的位移。等待新段时静止，过期或被抢占后永久失效。"""
        with self._lock:
            now = self._clock()
            if (not self._enabled or self._state != "active"
                    or generation != self._explicit_generation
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
            if (
                self._hard_stop_brake is not None
                and self._hard_stop_brake[2] == chunk.seq
                and chunk.regime == "walking"
                and (now - self._hard_stop_brake[0]) <= 1.2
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
                    if prev_c is not None and prev_c.started_at is not None and prev_c.root_vels:
                        prev_t = min(prev_c.duration_s, max(0.0, now + lead - prev_c.started_at))
                        pvf, pvr = sample_velocity_at(prev_c.root_vels, prev_t, fps=prev_c.fps)
                    else:
                        pvf, pvr = 0.0, 0.0
                    w = smoothstep(progress)
                    vf = pvf + (vf - pvf) * w
                    vr = pvr + (vr - pvr) * w
            return (vf, vr, regime, True)

    def clear_prompt(self) -> dict[str, Any]:
        with self._lock:
            self._explicit_prompt = None
            self._explicit_expires_at = None
            self._explicit_generation += 1
            self._travel_generation = None
            self._queued_after_next = None
            self._urgent_cutover = True
        self._wakeup.set()
        return {"accepted": True, "ardy": self.snapshot()}

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._current_chunk = None
            self._next_chunk = None
            self._queued_after_next = None
            self._blend_from = None
            self._blend_from_chunk = None
            self._blend_from_yaw_offset_rad = 0.0
            self._blend_started_at = None
            self._pending_yaw_handoff_rad = 0.0
            self._explicit_prompt = None
            self._explicit_expires_at = None
            self._travel_generation = None
            self._pending_reset = True
            self._urgent_cutover = False
            self._chain_len = 0
            self._rising_chain_len = 0
            self._calm_idle_since = None
            self._next_living_idle_wait_s = self._pick_living_idle_wait_s()
            self._session_id = uuid.uuid4().hex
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
        if abs(handoff) > 1e-9:
            # 原子朝向过户：新段局部系已旋转 -handoff，待发给 scheduler._yaw_rad 累加 +handoff 抵消；
            # 同步把上一帧快照也转到新局部系，确保接缝差距检测与跨段融合完全在同坐标系下进行。
            self._pending_yaw_handoff_rad += handoff
            if self._last_sampled_frame is not None:
                self._last_sampled_frame = rotate_frame_yaw(self._last_sampled_frame, -handoff)
        # 衡量全 6 设备（含双手控制器）的位置接缝差 + HMD 四元数角差 + 稳像模式切换：
        # 同模式真神经接力（<4 cm 且 HMD <5°）走 0 ms 原生直拼不糊动作；跨模式/大角差用动态融合平滑吸收。
        seam_gap_m = 0.0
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
            # 移动起停快切路径：重心/四肢差距 <= 18 cm 时用 100 ms 双段动态快融合，大跳变自动放宽至 240 ms。
            blend_ms = (
                min(self.settings.crossfade_ms, self.settings.locomotion_crossfade_ms)
                if (seam_gap_m <= 0.18 and seam_hmd_ang_deg <= 15.0)
                else min(self.settings.crossfade_ms, 240)
            )
        else:
            blend_ms = (
                max(self.settings.crossfade_ms, 340)
                if (seam_gap_m > 0.25 or seam_hmd_ang_deg > 25.0)
                else self.settings.crossfade_ms
            )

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
        self._state = "active"
        self._last_prompt = chunk.prompt
        self._last_stabilize_mode = chunk.stabilize_mode
        if self._hard_stop_brake is not None and self._hard_stop_brake[2] != chunk.seq:
            self._hard_stop_brake = None

    def latest_frame(self) -> FrameState | None:
        """Sample the latest 60 Hz retargeted ARDY frame (O(1), non-blocking)."""
        now = self._clock()
        with self._lock:
            if not self._enabled:
                return None

            # Promote prefetched chunk cleanly at its scheduled cutover (or end of current).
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

            elapsed = now - chunk.started_at
            overflow = elapsed - chunk.duration_s
            if overflow > self.settings.stale_after_s:
                # Producer stalled/offline — drop frame so CompositeIdleSource falls back cleanly.
                self._state = "stale"
                return None

            sample_elapsed = max(0.0, elapsed)
            brake = self._hard_stop_brake
            if brake is not None and brake[2] == chunk.seq and (
                chunk.regime == "walking" or chunk.travel_generation is not None
            ):
                dt_b = max(0.0, now - brake[0])
                if dt_b <= 1.2 or chunk.travel_generation is not None:
                    # 65 ms 指数时间制动：约 70 ms 内把原地空跑的双腿平滑刹停，静候 GPU 新段 100 ms 淡入站稳。
                    sample_elapsed = min(chunk.duration_s, brake[1] + 0.065 * (1.0 - math.exp(-dt_b / 0.065)))
            frame = sample_chunk_at(chunk.frames, sample_elapsed, fps=chunk.fps)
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

            self._last_sampled_frame = frame
            handoff_out = self._pending_yaw_handoff_rad
            if abs(handoff_out) > 1e-9:
                self._pending_yaw_handoff_rad = 0.0
                out_frame = frame.clone()
                out_frame.yaw_handoff_rad = handoff_out
                return out_frame
            return frame

    def snapshot(self) -> dict[str, Any]:
        now = self._clock()
        with self._lock:
            explicit = self._active_explicit_prompt_locked(now)
            remaining = 0.0
            if self._current_chunk is not None and self._current_chunk.started_at is not None:
                remaining = max(0.0, self._current_chunk.duration_s - (now - self._current_chunk.started_at))
            if self._next_chunk is not None:
                remaining += self._next_chunk.duration_s
            return {
                "enabled": self._enabled,
                "state": self._state if self._enabled else "disabled",
                "service_url": self.settings.service_url,
                "service_ready": self._service_ready,
                "text_encoder_mode": self._text_encoder_mode,
                "hmd_stabilize": self.settings.hmd_stabilize,
                "stabilize_mode": self._last_stabilize_mode,
                "active_prompt": self._last_prompt if self._enabled else None,
                "travel_plan": self._travel_plan,
                "explicit_prompt": explicit,
                "chunks_generated": self._chunks_generated,
                "chain_len": self._chain_len,
                "reanchor_count": self._reanchor_count,
                "rejected_chunks": self._rejected_chunks,
                "last_reject_reason": self._last_reject_reason,
                "last_generation_ms": self._last_generation_ms,
                "step_roundtrip_ms": self._step_ms,
                "history_free_ms": self._reset_ms,
                "prefetch_s": round(self._prefetch_s, 3),
                "wrist_repairs": self._wrist_repairs,
                "gesture_result": self._gesture_result,
                "buffer_remaining_s": round(remaining, 3),
                "last_error": self._last_error,
                "living_idle": self._living_idle_enabled,
                "living_idle_count": self._living_idle_count,
                "living_idle_active": bool(
                    self._current_chunk is not None and self._current_chunk.is_living_idle
                ),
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

    def _produce_once(self, retry: tuple[int, dict[str, Any]] | None = None) -> bool:
        now = self._clock()
        with self._lock:
            if not self._enabled:
                return False
            pending_reset = self._pending_reset
            session_id = self._session_id
            cur = self._current_chunk
            nxt = self._next_chunk
            explicit_now = self._active_explicit_prompt_locked(now)
            explicit_gen = self._explicit_generation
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

        # 若硬急停后导航/用户迅速恢复行走，立即无缝解冻时间制动并把当前段 started_at 对齐到制动落点，绝不卡死在旧制动帧。
        if regime == "walking":
            with self._lock:
                brake_cur = self._hard_stop_brake
                if brake_cur is not None:
                    c_live = self._current_chunk
                    if c_live is not None and c_live.seq == brake_cur[2] and c_live.started_at is not None:
                        dt_b = max(0.0, now - brake_cur[0])
                        braked_el = min(c_live.duration_s, brake_cur[1] + 0.065 * (1.0 - math.exp(-dt_b / 0.065)))
                        c_live.started_at = now - braked_el
                    self._hard_stop_brake = None
                    self._hard_stop_until = 0.0
                    if explicit is None and c_live is not None and c_live.regime == "walking":
                        self._urgent_cutover = False
                        urgent = False

        # Trigger immediate neural cutover whenever locomotion regime, gait direction, or speed tier
        # changes (e.g. idle <-> walking <-> turning, walk_back <-> walk_fwd <-> strafe, or walk -> run),
        # even if a stale prefetched `nxt` chunk from the previous regime/direction already exists!
        live_speed = math.hypot(float(ctx.v_fwd_mps), float(ctx.v_right_mps))
        speed_diverged = (
            cur is not None
            and cur.regime == "walking"
            and regime == "walking"
            and abs(live_speed - cur.target_speed_mps) >= 1.45
        )
        same_walking_prompt_tier = (
            cur is not None
            and cur.regime == "walking"
            and regime == "walking"
            and (("forward" in cur.prompt and "forward" in prompt)
                 or ("backward" in cur.prompt and "backward" in prompt)
                 or ("right" in cur.prompt and "right" in prompt)
                 or ("left" in cur.prompt and "left" in prompt))
        )
        active_mismatch = (
            cur is not None
            and explicit is None
            and (
                cur.regime != regime
                or (
                    not cur.explicit
                    and not (cur.is_braking and regime == "idle")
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
            and (
                explicit is not None
                or (
                    not nxt.explicit
                    and (
                        nxt.prompt == prompt
                        or (nxt.is_braking and regime == "idle")
                        or (nxt.is_rising and regime == "idle")
                        or (nxt.is_living_idle and regime == "idle")
                    )
                )
            )
            and (regime != "walking" or abs(live_speed - nxt.target_speed_mps) < 1.10)
        )
        regime_changed = bool(active_mismatch and not nxt_already_matches)

        # Decide whether we need to call /health or /pcvr/step right now.
        if not service_ready:
            try:
                health = self.client.health(timeout_s=min(1.5, self.settings.timeout_s))
            except Exception as exc:
                with self._lock:
                    self._service_ready = False
                    self._state = "offline"
                    self._last_error = str(exc)[:240]
                    self._consecutive_failures += 1
                return False
            ready = bool(health.get("ready"))
            pcvr_ok = bool(health.get("pcvr_supported", True))
            with self._lock:
                self._text_encoder_mode = health.get("text_encoder_mode")
                if not pcvr_ok:
                    self._service_ready = False
                    self._state = "error"
                    self._last_error = "motion-service does not support /pcvr/step"
                    self._consecutive_failures += 1
                    return False
                self._service_ready = ready
                if not ready:
                    self._state = "loading"
                    self._last_error = None
                    return False
                self._consecutive_failures = 0
                self._last_error = None

        need_chunk = False
        if cur is None or pending_reset or urgent or regime_changed:
            need_chunk = True
        elif nxt is None and cur.started_at is not None:
            remaining = cur.duration_s - (now - cur.started_at)
            prefetch = self._prefetch_s
            # 周期重锚不带历史，单独预留首段的生成时间。
            limit = self.settings.max_idle_chain if regime == "idle" else self.settings.max_moving_chain
            if self._reset_ms and limit > 0 and self._chain_len >= limit:
                prefetch = max(prefetch, self._reset_ms / 1000 + .2)
            if remaining <= max(self.settings.prefetch_lead_s, min(prefetch, cur.duration_s * .8)):
                need_chunk = True

        if not need_chunk:
            return False

        # 周期性洁净重锚：限制自回归链条长度（待机默认 10 段 ≈ 20s，移动 15 段 ≈ 30s），
        # 彻底防止长时自回归累积漂移导致弯腰与高频抽搐；切回洁净先验时走平滑淡入淡出。
        with self._lock:
            chain_len = self._chain_len
            rising_chain_len = self._rising_chain_len
            hard_stop_active = now <= self._hard_stop_until
            hard_stop_brake = self._hard_stop_brake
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
            if (urgent or regime_changed) and cur.started_at is not None and cur.seq > 0:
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
                    and regime == "idle"
                    and explicit is None
                ):
                    # 硬急停已把播放时间制动在 el0 + 0.065 s：直接从该刹停落帧分支生成站定段，
                    # 确保 GPU 返回的站定段与当前静止的双脚同相无缝衔接，绝不跨步跳脚。
                    branch_target = cur
                    brake_el = min(cur.duration_s, hard_stop_brake[1] + 0.065)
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

        # 行走风格多样性：每次新起步进入前向慢走/正常走时，按当前 mood 锁选 1 条自然步态风格
        # 并在整段连续行走期间保持一致（绝不中途频繁切词造成瘸腿）。
        with self._lock:
            if regime == "walking" and explicit is None and "forward" in prompt and live_speed < 2.35:
                if cur is None or cur.regime != "walking" or not self._active_walk_style_prompt:
                    self._active_walk_style_prompt = self._pick_walk_style_prompt_locked(ctx.mood, prompt)
                prompt = self._active_walk_style_prompt
            elif regime != "walking":
                self._active_walk_style_prompt = None

        # 行走/慢跑切回静止时：
        # - 软停/正常到达（非硬急停）：注入自然刹车提示词（搭配 vel_drive 减速尾迹 1:1 跟随根速度落地），
        #   阈值放宽至 >= 0.35 m/s 覆盖全部漫步与正常走；
        # - 硬急停（撞墙/近障/用户停步）：跳过前冲刹车步，改为原位干脆站定（free 模式），消灭墙前滑步。
        prompt_hard_stop = bool(
            hard_stop_active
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
            and regime == "idle"
            and cur.target_speed_mps >= 0.35
        )
        if prompt_hard_stop:
            prompt = "A person stops promptly in place and stands upright with relaxed arms."
        elif braking_from_walk:
            if cur is not None and cur.target_speed_mps >= 2.0:
                prompt = "A person slows down from jogging with a brief natural forward lean and two braking steps, then stands calmly upright."
            else:
                prompt = "A person slows down smoothly from walking with one natural stopping step and stands calmly upright."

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
            and branch_target is not None
            and branch_target.frames
        ):
            sample_idx = (
                min(len(branch_target.frames) - 1, max(0, int(branch_frame) - 1))
                if isinstance(branch_frame, int)
                else len(branch_target.frames) - 1
            )
            sample_f = branch_target.frames[sample_idx]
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
                        prompt = "A person straightens their back smoothly and stands calmly upright with relaxed arms."
                else:
                    do_reset = True
                    rising_reanchor = True

        # 约束模式对齐原生 ARDY：
        # - 表演、低胯起身、以及平静待机（非刹停）全走无约束 free 2-pass（~50 ms 更快，且切回待机无路点打架）：
        #   * 平静待机使用预热好的 cfg_text=2.0（对齐原生 demo 默认权重，柔和放松不僵硬）；
        #   * 显式表演/起身使用服务端默认 cfg_text=3.5（预热好的强文本 2-pass 图，干脆响应动作指令）；
        # - 原地转身走 heading_only；行走与刹停减速段走稀疏路点 waypoints。
        calm_idle_free = bool(regime == "idle" and explicit is None and not braking_from_walk and not rising_to_stand)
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
        cfg_text_override: float | None = None
        if expressive_stationary or rising_to_stand:
            constraint_mode = "free"
        elif calm_idle_free:
            constraint_mode = "free"
            cfg_text_override = 2.0
        elif regime == "turning":
            constraint_mode = "heading_only"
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

        # 身高步幅比例补偿：ARDY 源骨架高 1.806 m，retargeter 会将所有步幅乘以 _scale（1.50 m 档为 0.8314）。
        # 若直接把 VRChat 世界速度原样喂给 ARDY，缩放后的脚底后蹬速度只有实际移速的 ~75-80%（持续脚滑）；
        # 按 1 / stride_scale（~1.20×）补偿后再限幅到 motion-service 合法区间，使脚底与地面 1:1 咬合。
        stride_scale = max(0.68, min(1.0, float(getattr(self.retargeter, "_scale", 1.0))))
        comp = (1.0 / stride_scale) if regime == "walking" else 1.0
        safe_v_fwd = max(-3.8, min(5.2, float(ctx.v_fwd_mps) * comp))
        safe_v_right = max(-3.8, min(3.8, float(ctx.v_right_mps) * comp))
        safe_yaw_rate = max(-6.0, min(6.0, float(ctx.yaw_rate_rps)))
        payload: dict[str, Any] = {
            "session_id": session_id,
            "prompt": prompt,
            "v_fwd_mps": round(safe_v_fwd, 4),
            "v_right_mps": round(safe_v_right, 4),
            "yaw_rate_rps": round(safe_yaw_rate, 4),
            "reset_history": do_reset,
            "constraint_mode": constraint_mode,
        }
        target = _gesture_target(explicit) if explicit and expressive_stationary and urgent else None
        if settling:
            # 稀疏零速路点保留全身自然卸力；不再让旧段向前播放等待推理。
            prompt = "A person gently gathers their feet, balances their weight and settles naturally in place."
            payload.update(prompt=prompt, constraint_mode="waypoints", v_fwd_mps=0.0,
                           v_right_mps=0.0, yaw_rate_rps=0.0)
        elif retry is not None:
            plan = retry[1]
            if plan.get("gesture") == "overhead":
                payload["prompt"] = "A person reaches both hands straight up high above their head, then relaxes."
            elif not plan["forward"] and not plan["right"]:
                prompt = "A person pauses naturally, shifting their weight gently and looking around in place."
            if plan.get("gesture") != "overhead":
                payload.update(prompt=prompt, constraint_mode="waypoints",
                               v_fwd_mps=plan["forward"]/stride_scale, v_right_mps=plan["right"]/stride_scale,
                               yaw_rate_rps=0.0)
        if history_frames is not None:
            payload["history_frames"] = history_frames
        if cfg_text_override is not None:
            payload["cfg_text"] = cfg_text_override
        if branch_frame is not None:
            payload["branch_frame"] = branch_frame
            if branch_seq is not None:
                payload["branch_seq"] = branch_seq
        started = time.perf_counter()
        try:
            resp = self.client.step(payload, timeout_s=self.settings.timeout_s)
        except Exception as exc:
            with self._lock:
                self._consecutive_failures += 1
                self._last_error = str(exc)[:240]
                if isinstance(exc, ConnectionError) or self._consecutive_failures >= 3:
                    self._service_ready = False
                    self._state = "offline"
                else:
                    self._state = "error"
            return False

        # 以往返耗时覆盖服务端排队与传输。首段和重置不代表稳定推理耗时。
        elapsed_s = time.perf_counter() - started
        with self._lock:
            self._step_ms = round(elapsed_s * 1000, 2)
            if cur is None or do_reset:
                self._reset_ms = self._step_ms
            else:
                self._prefetch_s = max(self.settings.prefetch_lead_s,
                                       min(1.55, max(elapsed_s + .18, self._prefetch_s * .92)))
        if not resp.get("ok") or not isinstance(resp.get("pose"), Mapping):
            with self._lock:
                self._last_error = f"invalid /pcvr/step response: {resp.get('error') or 'missing pose'}"
                self._state = "error"
            return False

        with self._lock:
            # 取消前尚在推理的表演不能再触发健康重置、冲掉正在等待的收步分支。
            if session_id != self._session_id or not self._enabled:
                return False
            if travel_gen == explicit_gen and explicit_gen != self._explicit_generation:
                return True
        fps = float(resp.get("fps") or 20.0)
        pose_dict = resp["pose"]
        has_bf_key = "branch_frame" in resp
        used_bf = resp.get("branch_frame")
        if not has_bf_key and branch_frame is not None and not do_reset:
            # 仅兼容不回显 branch_frame 键的轻量测试桩；真实 motion-service 显式返回
            # branch_frame=None 代表请求的 branch_seq 已过期（服务端已推进到预取段 nxt），绝不能误套回 cur！
            used_bf = branch_frame

        inherited_heading: float | None = None
        inherited_origin: tuple[float, float] | None = None
        # 跨模式统一继承分支帧的 playspace 锚点（位置原点 + 相对朝向）：
        # - 若服务端确实在 cur 的 used_bf 分支，则从 cur.frame_anchors[used_bf - 1] 继承；
        # - 若服务端显式返回 branch_frame=None（长距离行走预取段 nxt 已提交导致旧 seq 过期），
        #   则改从 nxt.frame_anchors[-1] 继承（若无 nxt 则跳过，避免跨数米旧坐标产生伪偏移）。
        if not do_reset:
            if isinstance(used_bf, int) and branch_target is not None and branch_target.frame_anchors:
                anchor_idx = min(len(branch_target.frame_anchors) - 1, max(0, int(used_bf) - 1))
                anc_h, anc_o = branch_target.frame_anchors[anchor_idx]
                inherited_origin = anc_o
                inherited_heading = anc_h
            elif branch_frame is None and cur is not None and cur.frame_anchors:
                anc_h, anc_o = cur.frame_anchors[-1]
                inherited_origin = anc_o
                inherited_heading = anc_h
            elif has_bf_key and used_bf is None and nxt is not None and nxt.frame_anchors:
                anc_h, anc_o = nxt.frame_anchors[-1]
                inherited_origin = anc_o
                inherited_heading = anc_h

        frame_anchors: list[tuple[float, tuple[float, float]]] = []
        yaw_handoff_out: list[float] = []
        effective_stab_mode = "expressive" if rising_to_stand else stab_mode
        travel_enabled = expressive_stationary and travel_gen == explicit_gen
        frames = self.retargeter.retarget_pose_dict(
            pose_dict,
            fps=fps,
            stabilize_mode=effective_stab_mode,
            hand_pose=_prompt_hand_pose(prompt),
            preserve_relative_yaw=(expressive_stationary or rising_to_stand),
            expressive_travel=travel_enabled,
            is_braking=braking_from_walk,
            anchor_heading_rad=inherited_heading,
            anchor_origin_xz=inherited_origin,
            out_anchors=frame_anchors,
            out_yaw_handoff=yaw_handoff_out,
        )
        # 刹停段属于动态屈膝卸力动作，起身段起步处于低胯/平躺姿态，均不可套用平静待机的 0.80 弯腰看门狗。
        if rising_to_stand:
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
        if not healthy:
            with self._lock:
                if explicit_gen != self._explicit_generation:
                    return True
                self._rejected_chunks += 1
                self._last_reject_reason = reject_reason
                self._pending_reset = True
                self._chain_len = 0
                self._rising_chain_len = 0
                self._next_chunk = None
            return True

        if target and (retry is None or retry[1].get("gesture")):
            hit = _gesture_hit(target, frames, pose_dict, stride_scale)
            with self._lock:
                if self._explicit_generation != explicit_gen:
                    return True
                remaining_s = (self._explicit_expires_at or 0) - self._clock()
                self._gesture_result = {"target": target, "hit": hit, "retried": retry is not None}
            # 只重试首段一次，不能在收势时强行再抬手或再次迈步。侧移仍须地图复检。
            if (not hit and retry is None and not do_reset and cur is not None
                    and remaining_s > max(1.0, elapsed_s * 2 + .3)
                    and (target == "overhead" or (travel_enabled and self._path_limit is not None))):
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
                frame_anchors, fps, float(getattr(self.retargeter, "_scale", 1.0)), velocity_anchors[0][0]
            )
            if plan is not None:
                with self._lock:
                    if explicit_gen != self._explicit_generation:
                        return True
                    self._travel_plan = {**plan, "action": "cancel" if retry else "replan"}
                if retry is not None:
                    self.cancel_expression_travel(explicit_gen)
                    return True
                # 只重算一次，按此刻真正播放的帧重新选择历史分支。
                return self._produce_once((explicit_gen, plan))
        root_vels = compute_local_root_velocities(
            velocity_anchors,
            fps=fps,
            scale=float(getattr(self.retargeter, "_scale", 1.0)),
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
            is_braking=braking_from_walk,
            is_rising=rising_to_stand,
            is_living_idle=living_idle_chunk,
            travel_generation=travel_gen if travel_enabled else None,
            yaw_handoff_rad=float(yaw_handoff_out[0]) if yaw_handoff_out else 0.0,
        )
        gen_ms = resp.get("generation_ms")
        now_done = self._clock()
        with self._lock:
            if not self._enabled or session_id != self._session_id:
                return False
            if chunk.travel_generation is not None and not self._active_explicit_prompt_locked(now_done):
                return True
            if self._explicit_generation != explicit_gen:
                if chunk.travel_generation is not None:
                    return True
                # 推理途中来了更新的提示词：若是旧动作的普通续段预取且当前段快播完（< 1.0 s）且 _next_chunk 为空，
                # 仍先泊入 _next_chunk 防止播放断粮冻结，同时保留 _urgent_cutover 立即进入下一轮生成新提示词！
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
            self._pending_reset = False
            self._consecutive_failures = 0
            self._last_error = None
            self._chunks_generated += 1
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
                # 移动起停若离精确分支帧 <= 150 ms 也顺滑等到分支帧（消除“把未来帧硬糊到过去帧”的突兀拉扯），
                # 仅在提前量过大或已超过分支帧时才立刻走 100 ms 动态快融合切入。
                loco_immediate = bool(regime_changed and explicit is None)
                wait_for_exact_branch = (
                    (not prompt_hard_stop and not settling)
                    and (cur_elapsed_now < cutover_elapsed)
                    and ((not loco_immediate) or ((cutover_elapsed - cur_elapsed_now) <= 0.15))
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
                    chunk.fast_cutover = loco_immediate or settling
                    if regime == "walking" and cur is not None and cur.regime == "idle":
                        # 起步首段跳过第 0 帧静止衔接帧，激活瞬间即进入抬脚迈步相位。
                        chunk.start_offset_s = 1.0 / max(1.0, chunk.fps)
                    self._urgent_cutover = False
                    self._next_chunk = None
                    self._queued_after_next = None
                    self._activate_chunk_locked(chunk, now_done)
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
                chunk.seamless_seam = (not do_reset)
                self._next_chunk = chunk
        return True

    def _run(self) -> None:
        while not self._stop_event.is_set():
            did_work = False
            try:
                did_work = self._produce_once()
            except Exception as exc:
                with self._lock:
                    self._last_error = f"ardy bridge error: {type(exc).__name__}: {exc}"[:240]
                    self._state = "error"
                    self._consecutive_failures += 1
            if self._stop_event.is_set():
                break
            with self._lock:
                enabled = self._enabled
                ready = self._service_ready
                fails = self._consecutive_failures
            if not enabled:
                wait_s = 0.5
            elif not ready:
                wait_s = min(5.0, 1.0 + 0.5 * min(fails, 8))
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
