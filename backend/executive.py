"""独立中层具身行动大脑（Embodied Executive Agent）。

运行在 ``vrc_body`` 同进程独立 daemon 线程内：
- 0 ms 内存直读 NavMesh / 3D 语义地标 / 视觉帧与共享黑板；
- 世界坐标优先（``goto_world`` / ``goto_landmark`` / ``goto_frontier``），相对方位指令按
  拍照瞬间 ``pose_at_capture`` 折算为世界坐标，彻底抵抗 1~2.5 s 云端推理延迟；
- 70% 航段进度 / 剩余 <= 1.2 m 提前触发下一拍边走边算（Lookahead Pipeline）；
- 单调 ``goal_epoch`` 贯穿全链路，任何新目标或急停立即作废飞行中的旧规划；
- 连续卡墙自动升级思考强度/强思考模型脱困；空闲时默认按节拍自主巡游观察；
- 复用 ``nav_semantic_vlm.load_dotenv_file`` 的 ``.env`` 配置，严禁把 ``api_key`` 写入日志、异常或状态接口。
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Callable, Mapping
import urllib.error
from urllib.parse import urlsplit
import urllib.request

from .blackboard import BodyBlackboard, normalize_pose_snapshot
from .nav_semantic_vlm import load_dotenv_file


_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_LINE_COMMENT_RE = re.compile(r"(?m)(?<!:)//[^\n]*$")
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")

# 字节恒定系统提示词：最大化云端 KV Prefix Cache 命中率；绝不包含 // 注释避免模型模仿导致 JSON 解析失败。
EXECUTIVE_SYSTEM_PROMPT = (
    "You are the embodied spatial executive planner for a VRChat avatar named Ranran.\n"
    "You control locomotion and spatial exploration in the nav_map_xy_world_m 2D plane (x, y).\n"
    "Smooth human-like movement rules (CRITICAL):\n"
    "1. For free strolling, wandering, exploring the room, or idle_patrol, ALWAYS prefer explore(duration_s=14..24): "
    "it drives the native 10 Hz NavMesh explorer continuously without stop-and-go LLM pauses!\n"
    "2. To search for and walk to an object/landmark not yet mapped, use find_and_goto(query, timeout_s=24).\n"
    "3. For a specific already-mapped destination, use goto_landmark (listed entity_id/query), goto_zone (listed zone_id), "
    "or goto_frontier (listed frontier_id with WIDE clearance >=0.50m and distance 2.5m-9.0m).\n"
    "4. Avoid micro-hops (<2.0m), narrow wall crevices ([NARROW], clearance<0.48m), recently visited spots ([VISITED] / RECENTLY_VISITED_XY), "
    "[NEAR_CURRENT_GOAL], and recently blocked spots ([BLOCKED] / BLOCKED_XY) — NEVER ping-pong between two corners!\n"
    "5. Only use goto_world(x, y) with coordinates explicitly listed in LOCAL_MAP / FRONTIERS / RECOVERY_OPTIONS — "
    "NEVER invent arbitrary unmapped (x, y) coordinates from the camera photo.\n"
    "6. During CONTINUOUS_WALK_LOOKAHEAD, prefer a smooth forward continuation (bearing within +-75 deg) instead of reversing 180 deg.\n"
    "7. To walk toward something visible in the camera with no listed landmark/frontier yet, use "
    "goto_relative_anchored(bearing_deg, dist_m) (bearing_deg > 0 is LEFT, < 0 is RIGHT, dist_m 2.0-4.0).\n"
    "8. HUMAN VIEWPOINT RULE (CRITICAL): NEVER call finish while staring at a blank wall, dark surface, or tight corner "
    "(if WARNING_FACING_WALL is shown or front_clearance < 1.3m or the camera shows mostly a blank wall, first turn_and_look toward open space or walk to an open scenic area!).\n"
    "9. For idle_patrol, genuinely look at the camera photo: walk to an interesting open spot/landmark or explore(duration_s=12..18) if unmapped, then turn to face the open room/scenery before calling finish(speak=false).\n\n"
    "Allowed action names and params:\n"
    "- explore: {duration_s: 12-28} (continuous smooth 10 Hz autonomous exploration — BEST for strolling/wandering)\n"
    "- find_and_goto: {query, timeout_s: 15-35} (continuously explore until landmark found and walk to it)\n"
    "- goto_world: {x, y, label}\n"
    "- goto_landmark: {entity_id, query}\n"
    "- goto_frontier: {frontier_id}\n"
    "- goto_zone: {zone_id}\n"
    "- goto_relative_anchored: {bearing_deg, dist_m}\n"
    "- follow_player: {target, approach_once}\n"
    "- turn_and_look: {direction: left|right|around, deg}\n"
    "- express: {motion_prompt: 10-18 word English 'A person ...' full-body motion}\n"
    "- finish: {summary_zh, speak}\n"
    "- ask_help: {reason_zh}\n"
    "- wait: {seconds}\n\n"
    "Output ONLY one valid JSON object with keys: thought, action, params, brief_zh (<=45 Chinese chars), speak_zh (empty string unless arriving/stuck/notable discovery)."
)


def _safe_url_host(url: str) -> str:
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlsplit(raw)
        if parsed.scheme and parsed.hostname:
            port = f":{parsed.port}" if parsed.port else ""
            return f"{parsed.scheme}://{parsed.hostname}{port}"
    except ValueError:
        return ""
    return ""


def _resolve_chat_endpoint(base_url: str) -> str:
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        return ""
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def resolve_executive_config(dotenv_path: str | Path | None = None) -> dict[str, str]:
    """解析中层行动大脑的 OpenAI 兼容配置（环境变量优先于 ``.env``，自动回退 ``nav_semantic_vlm`` 配置）。"""
    dv = load_dotenv_file(dotenv_path)

    def _pick(*names: str, default: str = "") -> str:
        for name in names:
            val = os.environ.get(name)
            if val and val.strip():
                return val.strip()
        for name in names:
            val = dv.get(name)
            if val and val.strip():
                return val.strip()
        return default

    base_url = _pick(
        "VRC_EXEC_BASE_URL",
        "VRC_SEMANTIC_VLM_BASE_URL",
        "G6_VLM_BASE_URL",
        "OPENAI_BASE_URL",
    )
    api_key = _pick(
        "VRC_EXEC_API_KEY",
        "VRC_SEMANTIC_VLM_API_KEY",
        "G6_VLM_API_KEY",
        "OPENAI_API_KEY",
    )
    model = _pick(
        "VRC_EXEC_MODEL",
        "VRC_SEMANTIC_VLM_MODEL",
        "G6_VLM_MODEL",
        default="gpt-6.1-sol",
    )
    effort = _pick("VRC_EXEC_REASONING_EFFORT", default="low")
    think_model = _pick("VRC_EXEC_THINK_MODEL", default=model)
    think_effort = _pick("VRC_EXEC_THINK_EFFORT", default="medium")
    vision_raw = _pick("VRC_EXEC_VISION", default="1").lower()
    vision_enabled = vision_raw not in ("0", "false", "no", "off")
    raw_turns = _pick("VRC_EXEC_HISTORY_TURNS", default="48")
    try:
        history_turns = max(8, min(200, int(raw_turns)))
    except ValueError:
        history_turns = 48
    return {
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
        "reasoning_effort": effort,
        "think_model": think_model or model,
        "think_effort": think_effort,
        "vision_enabled": "1" if vision_enabled else "0",
        "max_history_turns": str(history_turns),
    }


def anchor_relative_to_world(
    pose_at_capture: Mapping[str, Any] | None,
    bearing_deg: float,
    dist_m: float,
) -> tuple[float, float] | None:
    """将基于拍照帧的相对方位+距离按 ``pose_at_capture`` 折算为 ``nav_map_xy_world_m`` 世界坐标。

    与 ``nav_online.py::goto_relative`` 保持完全一致的右手平面角约定：
    ``world_ang = theta + radians(bearing_deg)``，正角向左，负角向右。
    """
    norm = normalize_pose_snapshot(pose_at_capture)
    if norm is None or norm.get("yaw_deg") is None:
        return None
    if not (math.isfinite(bearing_deg) and math.isfinite(dist_m)):
        return None
    clamped_d = max(0.35, min(18.0, float(dist_m)))
    world_ang = math.radians(float(norm["yaw_deg"]) + float(bearing_deg))
    tx = float(norm["x"]) + math.cos(world_ang) * clamped_d
    ty = float(norm["y"]) + math.sin(world_ang) * clamped_d
    return (round(tx, 3), round(ty, 3))


def normalize_executive_action(action: str, params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """将模型常见同义动作名（``goto`` / ``explore`` / ``move`` / ``turn`` / ``done``）无损归一化为标准原语。"""
    act = str(action or "wait").strip().lower()
    p = dict(params) if isinstance(params, Mapping) else {}
    if act in ("explore", "wander", "roam", "patrol"):
        return "explore", p
    if act in ("find", "search", "find_and_goto", "find_landmark"):
        return "find_and_goto", p
    if act in ("goto", "move", "walk", "navigate", "go", "approach"):
        if p.get("frontier_id") or p.get("frontier"):
            if "frontier_id" not in p:
                p["frontier_id"] = p.get("frontier")
            return "goto_frontier", p
        if p.get("zone_id") or p.get("zone"):
            if "zone_id" not in p:
                p["zone_id"] = p.get("zone")
            return "goto_zone", p
        if p.get("x") is not None and p.get("y") is not None:
            return "goto_world", p
        if p.get("entity_id") or p.get("query") or p.get("landmark"):
            if "query" not in p and p.get("landmark"):
                p["query"] = p.get("landmark")
            return "goto_landmark", p
        if p.get("bearing_deg") is not None or p.get("direction") is not None or p.get("dist_m") is not None:
            return "goto_relative_anchored", p
        if p.get("player") or p.get("target"):
            return "follow_player", p
        return "goto_frontier", p
    if act in ("turn", "look", "look_around", "rotate", "scan"):
        return "turn_and_look", p
    if act in ("stop", "done", "complete", "arrived"):
        return "finish", p
    return act, p


def parse_executive_decision(raw_text: str) -> dict[str, Any]:
    """从模型文本回复中提取结构化 JSON 决策（容错代码围栏、行注释、尾逗号与同义动作名）。"""
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("empty_executive_response")
    match = _FENCE_RE.search(text)
    candidate = match.group(1).strip() if match else text
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start >= 0 and end > start:
            candidate = candidate[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        cleaned = _TRAILING_COMMA_RE.sub(r"\1", _LINE_COMMENT_RE.sub("", candidate))
        parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("executive_response_not_object")
    raw_params = parsed.get("params")
    if not isinstance(raw_params, dict):
        raw_params = {
            k: v for k, v in parsed.items()
            if k not in ("thought", "action", "params", "brief_zh", "speak_zh")
        }
    action, params = normalize_executive_action(str(parsed.get("action") or "wait"), raw_params)
    return {
        "thought": str(parsed.get("thought") or "").strip()[:180],
        "action": action,
        "params": params,
        "brief_zh": str(parsed.get("brief_zh") or "").strip()[:120],
        "speak_zh": str(parsed.get("speak_zh") or "").strip()[:180],
    }


def _downscale_jpeg_b64(b64_data: str, *, max_width: int = 512, quality: int = 65) -> str:
    """将截帧压缩到紧凑尺寸（~15–30 KB），降低云端上传与视觉编码延迟。"""
    if not b64_data:
        return ""
    try:
        raw = base64.b64decode(b64_data)
        if len(raw) <= 20_000:
            return b64_data
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return b64_data
        h, w = img.shape[:2]
        if w > max_width and max_width > 0:
            nh = max(64, int(round(h * (max_width / float(w)))))
            img = cv2.resize(img, (int(max_width), nh), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if ok:
            return base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:  # noqa: BLE001
        return b64_data
    return b64_data


def rank_frontiers(
    frontiers: list[Mapping[str, Any]],
    *,
    visited_spots: list[tuple[float, float, float]] = (),
    blocked_spots: list[tuple[float, float, float]] = (),
    current_goal_xy: Any = None,
    now_mono: float | None = None,
    visited_ttl_s: float = 150.0,
    visited_radius_m: float = 2.4,
    blocked_ttl_s: float = 100.0,
    blocked_radius_m: float = 1.8,
    min_clearance_m: float = 0.48,
    min_stride_m: float = 2.1,
    prefer_forward: bool = True,
) -> list[dict[str, Any]]:
    """对 NavMesh 候选边界做安全与防折返排序（避开贴墙窄缝、短距急刹、当前终点旁微步与刚去过的死角）。"""
    now = time.monotonic() if now_mono is None else float(now_mono)
    active_visited = [(x, y) for (x, y, ts) in visited_spots if (now - ts) <= visited_ttl_s]
    active_blocked = [(x, y) for (x, y, ts) in blocked_spots if (now - ts) <= blocked_ttl_s]
    cur_goal: tuple[float, float] | None = None
    if isinstance(current_goal_xy, (list, tuple)) and len(current_goal_xy) >= 2:
        try:
            cur_goal = (float(current_goal_xy[0]), float(current_goal_xy[1]))
        except (TypeError, ValueError):
            cur_goal = None

    scored: list[tuple[float, dict[str, Any]]] = []
    for raw in frontiers:
        if not isinstance(raw, Mapping):
            continue
        fid = str(raw.get("id") or raw.get("frontier_id") or "").strip()
        xy_raw = raw.get("goal_xy_m") or raw.get("xy_m") or raw.get("xy") or raw.get("center_xy")
        xy: list[float] | None = None
        if isinstance(xy_raw, (list, tuple)) and len(xy_raw) >= 2:
            try:
                xy = [round(float(xy_raw[0]), 2), round(float(xy_raw[1]), 2)]
            except (TypeError, ValueError):
                xy = None
        try:
            dist_m = float(raw.get("dist_m")) if raw.get("dist_m") is not None else 0.0
        except (TypeError, ValueError):
            dist_m = 0.0
        try:
            clear_m = float(raw.get("clearance_m")) if raw.get("clearance_m") is not None else 0.6
        except (TypeError, ValueError):
            clear_m = 0.6
        try:
            bearing = float(raw.get("bearing_deg")) if raw.get("bearing_deg") is not None else 0.0
        except (TypeError, ValueError):
            bearing = 0.0
        direction = str(raw.get("dir") or "").strip()

        tags: list[str] = []
        score = 0.0
        is_blocked = bool(xy and any(math.hypot(xy[0] - bx, xy[1] - by) <= blocked_radius_m for bx, by in active_blocked))
        is_visited = bool(xy and any(math.hypot(xy[0] - vx, xy[1] - vy) <= visited_radius_m for vx, vy in active_visited))
        is_near_cur_goal = bool(xy and cur_goal is not None and math.hypot(xy[0] - cur_goal[0], xy[1] - cur_goal[1]) < 2.4)
        is_narrow = clear_m < min_clearance_m
        is_too_close = dist_m > 0.0 and dist_m < min_stride_m

        if is_blocked:
            tags.append("BLOCKED")
            score -= 100.0
        if is_near_cur_goal:
            tags.append("NEAR_CURRENT_GOAL")
            score -= 60.0
        if is_visited:
            tags.append("VISITED")
            score -= 45.0
        if is_narrow:
            tags.append("NARROW")
            score -= 30.0
        else:
            score += min(18.0, (clear_m - min_clearance_m) * 40.0 + 10.0)
        if is_too_close:
            tags.append("TOO_CLOSE")
            score -= 22.0
        elif 2.5 <= dist_m <= 9.0:
            score += 18.0
        elif dist_m > 9.0:
            score += 8.0
        if prefer_forward:
            abs_b = abs(bearing)
            if abs_b <= 65.0:
                score += 14.0
            elif abs_b <= 110.0:
                score += 4.0
            else:
                score -= 10.0

        scored.append((
            score,
            {
                "id": fid or "?",
                "goal_xy_m": xy,
                "dist_m": round(dist_m, 2),
                "dir": direction,
                "bearing_deg": round(bearing, 1),
                "clearance_m": round(clear_m, 2),
                "tags": tags,
                "score": round(score, 1),
            },
        ))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored]


@dataclass
class ExecutiveSettings:
    enabled: bool = True
    idle_patrol_enabled: bool = True
    idle_patrol_interval_s: float = 28.0
    lookahead_enabled: bool = True
    lookahead_progress: float = 0.55
    lookahead_remaining_m: float = 1.8
    max_steps_per_goal: int = 15
    step_timeout_s: float = 30.0
    think_timeout_s: float = 45.0
    segment_wait_timeout_s: float = 18.0
    stuck_steps_threshold: int = 2
    stuck_min_displacement_m: float = 0.35
    vision_enabled: bool = True
    frame_max_width: int = 512
    jpeg_quality: int = 65
    # 适配 1M 长上下文模型的持久化追加会话窗口：历史仅保留纯文字以吃满云端 KV Prefix Cache，
    # 满窗时按 compaction_batch_turns 批量滚动压缩，避免每轮改写前缀失效缓存。
    max_history_turns: int = 48
    compaction_batch_turns: int = 16


@dataclass
class _GoalRequest:
    epoch: int
    intent: str
    priority: str
    source: str
    context_hint: str
    max_steps: int
    submitted_mono: float


LlmCaller = Callable[[list[dict[str, Any]], str, str, float], tuple[str, dict[str, Any]]]


class EmbodiedExecutive:
    """进程内异步中层行动大脑：接管长链路多步导航与闲时自主巡游。"""

    def __init__(
        self,
        service: Any,
        blackboard: BodyBlackboard,
        *,
        settings: ExecutiveSettings | None = None,
        dotenv_path: str | Path | None = None,
        llm_caller: LlmCaller | None = None,
        logger: Any = None,
    ) -> None:
        self.service = service
        self.blackboard = blackboard
        self.settings = settings or ExecutiveSettings()
        self._dotenv_path = dotenv_path
        self._llm_caller = llm_caller
        self.logger = logger

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._wakeup = threading.Event()
        self._thread: threading.Thread | None = None

        self._pending_goal: _GoalRequest | None = None
        self._active_goal: _GoalRequest | None = None
        self._trace: deque[dict[str, Any]] = deque(maxlen=24)
        self._last_error: str | None = None
        self._total_goals: int = 0
        self._total_steps: int = 0
        self._total_lookaheads: int = 0
        self._total_escalations: int = 0
        self._total_stale_drops: int = 0
        self._consecutive_llm_errors: int = 0
        self._llm_backoff_until: float = 0.0
        # 跨 epoch 空间短期记忆：防两点来回折返与重复撞窄墙；按实测 LLM 延迟自适应 Lookahead 提前量。
        self._visited_spots: deque[tuple[float, float, float]] = deque(maxlen=48)
        self._blocked_spots: deque[tuple[float, float, float]] = deque(maxlen=24)
        self._llm_latency_ema_s: float = 3.5
        # 持久化多轮会话历史（严格 system -> user -> assistant 交替，仅追加不改写旧前缀以吃满 Prefix Cache）。
        self._history_messages: list[dict[str, str]] = []
        self._history_world_key: str | None = None
        self._history_compactions: int = 0
        self._last_static_rev: str = ""
        self._last_entity_seq: int = 0
        self._last_event_seq: int = 0
        self._pending_outcome_note: str = ""
        self._next_idle_mono: float = time.monotonic() + self.settings.idle_patrol_interval_s

        cfg = resolve_executive_config(dotenv_path)
        self._base_url: str = cfg["base_url"]
        self._api_key: str = cfg["api_key"]
        self._model: str = cfg["model"]
        self._reasoning_effort: str = cfg["reasoning_effort"]
        self._think_model: str = cfg["think_model"]
        self._think_effort: str = cfg["think_effort"]
        if settings is None:
            if cfg.get("vision_enabled") == "0":
                self.settings.vision_enabled = False
            try:
                self.settings.max_history_turns = max(8, min(200, int(cfg.get("max_history_turns") or 48)))
            except ValueError:
                pass

    @property
    def configured(self) -> bool:
        if self._llm_caller is not None:
            return True
        return bool(self._base_url and self._model)

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._next_idle_mono = time.monotonic() + self._jittered_idle_interval()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="vrc-embodied-executive",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.blackboard.bump_epoch("executive_shutdown")
        self._wakeup.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None

    def _jittered_idle_interval(self) -> float:
        base = max(6.0, float(self.settings.idle_patrol_interval_s))
        return base * random.uniform(0.85, 1.35)

    def update_config(self, updates: Mapping[str, Any] | None) -> dict[str, Any]:
        """运行时更新中层开关与参数（绝不回显或写入密钥）。"""
        data = dict(updates) if isinstance(updates, Mapping) else {}
        with self._lock:
            if "enabled" in data:
                self.settings.enabled = bool(data["enabled"])
                if not self.settings.enabled:
                    self._pending_goal = None
                    self.blackboard.bump_epoch("executive_disabled")
                    self.blackboard.set_active_goal(None)
            if "idle_patrol_enabled" in data:
                self.settings.idle_patrol_enabled = bool(data["idle_patrol_enabled"])
                if self.settings.idle_patrol_enabled:
                    self._next_idle_mono = time.monotonic() + self._jittered_idle_interval()
            if "idle_patrol_interval_s" in data:
                try:
                    self.settings.idle_patrol_interval_s = max(6.0, min(120.0, float(data["idle_patrol_interval_s"])))
                except (TypeError, ValueError):
                    pass
            if "lookahead_enabled" in data:
                self.settings.lookahead_enabled = bool(data["lookahead_enabled"])
            if "vision_enabled" in data:
                self.settings.vision_enabled = bool(data["vision_enabled"])
            if "max_history_turns" in data:
                try:
                    self.settings.max_history_turns = max(8, min(200, int(data["max_history_turns"])))
                except (TypeError, ValueError):
                    pass
            if data.get("reset_history"):
                self._reset_session_history("manual_reset")
            if "lookahead_progress" in data:
                try:
                    self.settings.lookahead_progress = max(0.4, min(0.95, float(data["lookahead_progress"])))
                except (TypeError, ValueError):
                    pass
            if "max_steps_per_goal" in data:
                try:
                    self.settings.max_steps_per_goal = max(1, min(30, int(data["max_steps_per_goal"])))
                except (TypeError, ValueError):
                    pass
            if "model" in data and isinstance(data["model"], str) and data["model"].strip():
                self._model = data["model"].strip()[:96]
            if "think_model" in data and isinstance(data["think_model"], str) and data["think_model"].strip():
                self._think_model = data["think_model"].strip()[:96]
            if "reasoning_effort" in data and isinstance(data["reasoning_effort"], str):
                self._reasoning_effort = data["reasoning_effort"].strip()[:24]
            if "think_effort" in data and isinstance(data["think_effort"], str):
                self._think_effort = data["think_effort"].strip()[:24]
            self._wakeup.set()
        return self.status()

    def submit_goal(
        self,
        intent: str,
        *,
        priority: str = "normal",
        source: str = "neko",
        context_hint: str = "",
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        """20 ms 异步 Fire-and-Ack 接收高层意图，递增 ``goal_epoch`` 并立即唤醒后台循环。"""
        clean_intent = " ".join(str(intent or "").split()).strip()[:240]
        if not clean_intent:
            return {"ok": False, "accepted": False, "reason": "intent_required"}
        with self._lock:
            if not self.settings.enabled:
                return {"ok": False, "accepted": False, "reason": "executive_disabled"}
            if not self.configured:
                return {"ok": False, "accepted": False, "reason": "executive_not_configured"}
            epoch = self.blackboard.bump_epoch(f"goal:{source}")
            steps_cap = (
                max(1, min(30, int(max_steps)))
                if max_steps is not None
                else int(self.settings.max_steps_per_goal)
            )
            req = _GoalRequest(
                epoch=epoch,
                intent=clean_intent,
                priority=str(priority or "normal").strip()[:24] or "normal",
                source=str(source or "neko").strip()[:32] or "neko",
                context_hint=" ".join(str(context_hint or "").split()).strip()[:220],
                max_steps=steps_cap,
                submitted_mono=time.monotonic(),
            )
            self._pending_goal = req
            self._total_goals += 1
            self._last_error = None
            if req.source != "idle_patrol":
                # 用户显式新目标立即解除空闲熔断退避。
                self._consecutive_llm_errors = 0
                self._llm_backoff_until = 0.0
            self._next_idle_mono = time.monotonic() + self._jittered_idle_interval()
            self.blackboard.set_active_goal({
                "epoch": epoch,
                "intent": clean_intent,
                "priority": req.priority,
                "source": req.source,
                "phase": "planning",
                "step": 0,
            })
            short_brief = f"已接下目标：{clean_intent[:38]}，正在规划路线。"
            self.blackboard.update_brief(short_brief, locomotion_state="planning", segment_progress=0.0)
            if self._thread is None or not self._thread.is_alive():
                self.start()
            self._wakeup.set()
        return {
            "ok": True,
            "accepted": True,
            "epoch": epoch,
            "intent": clean_intent,
            "body_brief": short_brief,
            "configured": True,
        }

    def stop_goal(self, reason: str = "user_stop") -> dict[str, Any]:
        """最高优先级硬抢占：递增 ``goal_epoch``、取消 NavMesh 与全部移动轴。"""
        with self._lock:
            epoch = self.blackboard.bump_epoch(f"stop:{reason}")
            self._pending_goal = None
            self._active_goal = None
            self._pending_outcome_note = f"PREVIOUS_GOAL_STOPPED: reason={reason}"
            self._next_idle_mono = time.monotonic() + self._jittered_idle_interval()
            self.blackboard.set_active_goal(None)
            self._wakeup.set()
        try:
            self.service.navmesh_cancel()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.service.stop_movement()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.service.autonomy_stop(reason)
        except Exception:  # noqa: BLE001
            pass
        self.blackboard.update_brief("已停下，原地待机。", locomotion_state="idle", segment_progress=0.0)
        return {"ok": True, "stopped": True, "epoch": epoch, "reason": str(reason or "user_stop")}

    def status(self) -> dict[str, Any]:
        with self._lock:
            active = (
                {
                    "epoch": self._active_goal.epoch,
                    "intent": self._active_goal.intent,
                    "source": self._active_goal.source,
                    "priority": self._active_goal.priority,
                }
                if self._active_goal is not None
                else None
            )
            return {
                "enabled": self.settings.enabled,
                "configured": self.configured,
                "running": bool(self._thread is not None and self._thread.is_alive()),
                "idle_patrol_enabled": self.settings.idle_patrol_enabled,
                "idle_patrol_interval_s": self.settings.idle_patrol_interval_s,
                "lookahead_enabled": self.settings.lookahead_enabled,
                "lookahead_progress": self.settings.lookahead_progress,
                "max_steps_per_goal": self.settings.max_steps_per_goal,
                "model": self._model,
                "reasoning_effort": self._reasoning_effort,
                "think_model": self._think_model,
                "think_effort": self._think_effort,
                "base_url_host": _safe_url_host(self._base_url),
                "active_goal": active,
                "last_error": self._last_error,
                "stats": {
                    "total_goals": self._total_goals,
                    "total_steps": self._total_steps,
                    "total_lookaheads": self._total_lookaheads,
                    "total_escalations": self._total_escalations,
                    "total_stale_drops": self._total_stale_drops,
                    "history_turns": len(self._history_messages) // 2,
                    "max_history_turns": self.settings.max_history_turns,
                    "history_chars": sum(len(m.get("content") or "") for m in self._history_messages),
                    "history_compactions": self._history_compactions,
                    "world_key": self._history_world_key,
                },
                "blackboard": self.blackboard.snapshot(),
                "recent_trace": list(self._trace),
            }

    # ── 后台决策循环 ──────────────────────────────────────────────────────

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            goal: _GoalRequest | None = None
            with self._lock:
                if self._pending_goal is not None:
                    goal = self._pending_goal
                    self._pending_goal = None
                    self._active_goal = goal
            if goal is not None:
                try:
                    self._execute_goal(goal)
                except Exception as exc:  # noqa: BLE001
                    self._record_error(f"{type(exc).__name__}: {exc}")
                finally:
                    with self._lock:
                        if self._active_goal is goal:
                            self._active_goal = None
                        if self.blackboard.current_epoch() == goal.epoch:
                            self.blackboard.set_active_goal(None)
                        self._next_idle_mono = time.monotonic() + self._jittered_idle_interval()
                continue

            # 空闲期检查：看画面找开阔有趣的地方散步（或未建图时连续探索），驻足前确保面向开阔空间而非白墙。
            if self._should_start_idle_patrol():
                self.submit_goal(
                    "自主散步观察：认真看当前画面，挑有趣或开阔的区域逛过去（未建图时可用 explore(duration_s=14) 平滑逛一段）；停下前如果正对着墙面或死角，先转身面向开阔房间再 finish(speak=false) 自然驻足，发现特别有趣的景物再简短说一句。",
                    priority="low",
                    source="idle_patrol",
                    max_steps=3,
                )
                continue

            self._wakeup.wait(timeout=0.5)
            self._wakeup.clear()

    def _should_start_idle_patrol(self) -> bool:
        now = time.monotonic()
        with self._lock:
            if not (self.settings.enabled and self.settings.idle_patrol_enabled and self.configured):
                return False
            if self._pending_goal is not None or self._active_goal is not None:
                return False
            if now < self._next_idle_mono or now < self._llm_backoff_until:
                return False
        if self.blackboard.is_conversation_busy():
            return False
        # 必须 NavMesh 实际在运行且已定位才启动闲时自主巡游，避免未开建图时反复空跑报 navmesh_not_running。
        try:
            nav_st = self.service.navmesh_status(include_grid=False)
            return bool(nav_st.get("running") and nav_st.get("pose"))
        except Exception:  # noqa: BLE001
            return False

    def _is_epoch_current(self, epoch: int) -> bool:
        return (not self._stop_event.is_set()) and self.blackboard.current_epoch() == epoch

    def _execute_goal(self, goal: _GoalRequest) -> None:
        step_history: list[str] = []
        consecutive_stuck = 0
        escalated_this_streak = False
        prev_xy: tuple[float, float] | None = None
        last_outcome_was_lookahead = False

        for step in range(1, goal.max_steps + 1):
            if not self._is_epoch_current(goal.epoch):
                return

            packet = self._capture_fuser_packet(
                goal,
                step,
                step_history,
                is_lookahead=last_outcome_was_lookahead,
            )
            pose_capture = packet["pose_at_capture"]
            cur_xy = (
                (float(pose_capture["x"]), float(pose_capture["y"]))
                if pose_capture is not None
                else None
            )
            if cur_xy is not None:
                self._record_visited_spot(cur_xy[0], cur_xy[1])

            use_think = (
                consecutive_stuck >= self.settings.stuck_steps_threshold
                and not escalated_this_streak
            )
            model = self._think_model if use_think else self._model
            effort = self._think_effort if use_think else self._reasoning_effort
            if use_think:
                escalated_this_streak = True
                with self._lock:
                    self._total_escalations += 1

            messages, user_text_only = self._build_messages(packet, escalate_note=use_think)
            t0 = time.perf_counter()
            req_timeout = self.settings.think_timeout_s if use_think else self.settings.step_timeout_s
            try:
                raw_text, _usage = self._invoke_llm(messages, model, effort, req_timeout)
            except Exception as exc:  # noqa: BLE001
                err_msg = f"llm_failed:{type(exc).__name__}"
                self._record_error(f"{err_msg}: {exc}")
                self._append_trace(goal.epoch, step, model, effort, (time.perf_counter() - t0) * 1000.0,
                                   "error", None, False, err_msg, "")
                with self._lock:
                    self._consecutive_llm_errors += 1
                    backoff_s = min(180.0, 20.0 * (2 ** (self._consecutive_llm_errors - 1)))
                    self._llm_backoff_until = time.monotonic() + backoff_s
                if self._is_epoch_current(goal.epoch):
                    self._abort_nav_safely()
                    if goal.source == "idle_patrol":
                        # 闲时巡游超时静默退避，不要把“连不上云端”写进聊天简报污染正常陪聊。
                        self.blackboard.update_brief("当前在 VRChat 中待机。", locomotion_state="idle")
                    else:
                        self.blackboard.update_brief("行动大脑刚刚请求超时，先原地待机。", locomotion_state="idle")
                return
            with self._lock:
                self._consecutive_llm_errors = 0
                self._llm_backoff_until = 0.0
            elapsed_s = max(0.2, time.perf_counter() - t0)
            latency_ms = round(elapsed_s * 1000.0, 1)
            with self._lock:
                self._llm_latency_ema_s = max(1.0, min(8.0, 0.7 * self._llm_latency_ema_s + 0.3 * elapsed_s))

            # 关键抢占屏障：云端思考期间若 goal_epoch 已变化，立刻丢弃过时决策。
            if not self._is_epoch_current(goal.epoch):
                with self._lock:
                    self._total_stale_drops += 1
                self._append_trace(goal.epoch, step, model, effort, latency_ms,
                                   "stale_drop", None, False, "epoch_superseded", "")
                return

            try:
                decision = parse_executive_decision(raw_text)
            except Exception as exc:  # noqa: BLE001
                preview = " ".join(str(raw_text or "").split())[:60]
                step_history.append(f"step{step}: parse_error({type(exc).__name__})")
                self._append_trace(goal.epoch, step, model, effort, latency_ms,
                                   "parse_error", None, False, f"{str(exc)[:48]} | raw={preview}", "")
                continue

            # 解析成功后将本拍纯文字 user + assistant 决策追加到长上下文前缀，并推进增量游标。
            self._commit_history_turn(user_text_only, raw_text, packet)

            action = decision["action"]
            params = decision["params"]
            brief_zh = decision["brief_zh"]
            speak_zh = decision["speak_zh"]

            with self._lock:
                self._total_steps += 1
                self.blackboard.set_active_goal({
                    "epoch": goal.epoch,
                    "intent": goal.intent,
                    "priority": goal.priority,
                    "source": goal.source,
                    "phase": action,
                    "step": step,
                })

            # 若正在边走边算续接且新目标会让角色在走廊中段 180° 急刹掉头，先等当前段接近终点再切换。
            if last_outcome_was_lookahead and action in (
                "goto_world", "goto_landmark", "goto_frontier", "goto_zone", "goto_relative_anchored"
            ):
                self._wait_before_sharp_reversal(goal.epoch, packet.get("nav_goal_xy"), params, packet.get("frontiers") or [])

            nav_ev_before = self._read_nav_event_seq()
            exec_res = self._dispatch_action(
                action,
                params,
                pose_capture,
                ranked_frontiers=packet.get("frontiers") or [],
                is_idle_patrol=(goal.source == "idle_patrol"),
            )
            target_xy = exec_res.get("target_xy")
            ok = bool(exec_res.get("ok"))
            reason = str(exec_res.get("reason") or "")
            self._append_trace(goal.epoch, step, model, effort, latency_ms,
                               action, target_xy, ok, reason, brief_zh)

            if brief_zh and self._is_epoch_current(goal.epoch):
                loco_state = "walking" if exec_res.get("is_move") and ok else ("idle" if action in ("finish", "ask_help", "wait") else "turning")
                self.blackboard.update_brief(brief_zh, locomotion_state=loco_state, pose=pose_capture)

            if action == "finish":
                # 终态必须立刻取消底层仍在跑的 goto/escape，并在正对近墙时自动转向开阔处，绝不面壁发呆。
                pre_st = {}
                try:
                    pre_st = self.service.navmesh_status(include_grid=False) or {}
                except Exception:  # noqa: BLE001
                    pre_st = {}
                self._abort_nav_safely()
                if self._is_epoch_current(goal.epoch):
                    self._face_open_space_if_wall(
                        goal.epoch,
                        pre_status=pre_st,
                        fallback_clearance=packet.get("clearance_m"),
                        fallback_facing_wall=bool(packet.get("facing_wall")),
                    )
                summary = str(params.get("summary_zh") or speak_zh or brief_zh or f"完成了：{goal.intent}").strip()
                should_speak = bool(params.get("speak", goal.source != "idle_patrol"))
                with self._lock:
                    self._pending_outcome_note = f"PREV_STEP_RESULT: finished({summary[:80]})"
                if self._is_epoch_current(goal.epoch):
                    self.blackboard.update_brief(summary, locomotion_state="idle", segment_progress=1.0, pose=pose_capture)
                    if should_speak and summary:
                        self.blackboard.publish_event(
                            "speak_worthy",
                            "executive_finished",
                            {"text": summary, "intent": goal.intent, "source": goal.source},
                            epoch=goal.epoch,
                        )
                return

            if action == "ask_help":
                self._abort_nav_safely()
                help_text = str(params.get("reason_zh") or speak_zh or brief_zh or "前面过不去，需要你帮我看看路线。").strip()
                with self._lock:
                    self._pending_outcome_note = f"PREV_STEP_RESULT: asked_help({help_text[:80]})"
                if self._is_epoch_current(goal.epoch):
                    self.blackboard.update_brief(help_text, locomotion_state="stuck", pose=pose_capture)
                    self.blackboard.publish_event(
                        "speak_worthy",
                        "executive_help",
                        {"text": help_text, "intent": goal.intent, "source": goal.source},
                        epoch=goal.epoch,
                    )
                return

            # 偶发里程碑新鲜事播报（非终态）
            if speak_zh and self._is_epoch_current(goal.epoch):
                self.blackboard.publish_event(
                    "speak_worthy",
                    "executive_note",
                    {"text": speak_zh, "intent": goal.intent, "source": goal.source},
                    epoch=goal.epoch,
                )

            if action == "wait":
                self._abort_nav_safely()
                wait_s = max(0.2, min(5.0, float(params.get("seconds") or 1.0)))
                self._sleep_abortable(wait_s, goal.epoch)
                step_history.append(f"step{step}: wait({wait_s:.1f}s)")
                continue

            if exec_res.get("is_move") and ok:
                if exec_res.get("is_explore"):
                    seg_outcome = self._wait_explore_window(
                        goal.epoch,
                        cur_xy,
                        duration_s=float(exec_res.get("explore_duration_s") or 18.0),
                        start_event_seq=nav_ev_before,
                        is_find=(action == "find_and_goto"),
                    )
                    end_xy = seg_outcome.get("end_xy")
                    if end_xy is not None:
                        self._record_visited_spot(end_xy[0], end_xy[1])
                    moved_m = float(seg_outcome.get("moved_m") or self._xy_dist(cur_xy, end_xy))
                    seg_reason = str(seg_outcome.get("reason") or "explore_window_done")
                    last_outcome_was_lookahead = (seg_reason == "explore_window_done" and step < goal.max_steps)
                else:
                    seg_outcome = self._wait_segment_with_lookahead(
                        goal.epoch,
                        cur_xy,
                        target_xy,
                        start_event_seq=nav_ev_before,
                        allow_lookahead=(step < goal.max_steps),
                    )
                    end_xy = seg_outcome.get("end_xy")
                    if end_xy is not None:
                        self._record_visited_spot(end_xy[0], end_xy[1])
                    moved_m = self._xy_dist(cur_xy, end_xy)
                    seg_reason = str(seg_outcome.get("reason") or "")
                    last_outcome_was_lookahead = seg_reason == "lookahead"
                if seg_reason in ("blocked", "failed", "stuck", "goal_too_narrow"):
                    if isinstance(target_xy, (list, tuple)) and len(target_xy) >= 2:
                        self._record_blocked_spot(float(target_xy[0]), float(target_xy[1]))
                    elif end_xy is not None:
                        self._record_blocked_spot(end_xy[0], end_xy[1])
                step_note = (
                    f"E{goal.epoch}#step{step}: {action}({target_xy or params}) -> "
                    f"{seg_reason} moved={moved_m:.2f}m end_xy={end_xy}"
                )
                step_history.append(step_note)
                with self._lock:
                    self._pending_outcome_note = f"PREV_STEP_RESULT: {step_note}"
                if seg_reason == "superseded":
                    return
                if seg_reason == "tracking_lost":
                    self._abort_nav_safely()
                    msg = "定位暂时丢失，正在等待重新定位。"
                    if self._is_epoch_current(goal.epoch):
                        self.blackboard.update_brief(msg, locomotion_state="idle")
                    return
                if last_outcome_was_lookahead:
                    with self._lock:
                        self._total_lookaheads += 1
                if moved_m < self.settings.stuck_min_displacement_m and not last_outcome_was_lookahead:
                    consecutive_stuck += 1
                else:
                    consecutive_stuck = 0
                    escalated_this_streak = False
                prev_xy = end_xy or cur_xy
                if consecutive_stuck >= self.settings.stuck_steps_threshold + 1:
                    self._abort_nav_safely()
                    msg = "前面连续几步都没挪动，好像卡住或贴墙了，要我换条路还是原地停下？"
                    if self._is_epoch_current(goal.epoch):
                        self.blackboard.update_brief(msg, locomotion_state="stuck")
                        self.blackboard.publish_event(
                            "speak_worthy",
                            "executive_stuck",
                            {"text": msg, "intent": goal.intent, "source": goal.source},
                            epoch=goal.epoch,
                        )
                    return
            else:
                last_outcome_was_lookahead = False
                step_note = f"E{goal.epoch}#step{step}: {action} -> ok={ok} {reason[:80]}"
                step_history.append(step_note)
                with self._lock:
                    self._pending_outcome_note = f"PREV_STEP_RESULT: {step_note}"
                if exec_res.get("is_move") and not ok:
                    consecutive_stuck += 1
                    if isinstance(target_xy, (list, tuple)) and len(target_xy) >= 2:
                        self._record_blocked_spot(float(target_xy[0]), float(target_xy[1]))
                self._sleep_abortable(0.35, goal.epoch)

        # 达到步数上限后平稳收尾，确保不再残留未完成的 navmesh goto 继续挤墙，也不面壁发呆。
        if self._is_epoch_current(goal.epoch):
            pre_st = {}
            try:
                pre_st = self.service.navmesh_status(include_grid=False) or {}
            except Exception:  # noqa: BLE001
                pre_st = {}
            self._abort_nav_safely()
            self._face_open_space_if_wall(goal.epoch, pre_status=pre_st)
            done_msg = f"先走到这附近啦（{goal.intent[:24]}）。"
            self.blackboard.update_brief(done_msg, locomotion_state="idle")
            if goal.source != "idle_patrol":
                self.blackboard.publish_event(
                    "speak_worthy",
                    "executive_step_cap",
                    {"text": done_msg, "intent": goal.intent, "source": goal.source},
                    epoch=goal.epoch,
                )

    def _record_visited_spot(self, x: float, y: float) -> None:
        now = time.monotonic()
        with self._lock:
            if self._visited_spots:
                lx, ly, lts = self._visited_spots[-1]
                if math.hypot(x - lx, y - ly) < 1.0 and (now - lts) < 15.0:
                    return
            self._visited_spots.append((round(float(x), 2), round(float(y), 2), now))

    def _record_blocked_spot(self, x: float, y: float) -> None:
        now = time.monotonic()
        with self._lock:
            self._blocked_spots.append((round(float(x), 2), round(float(y), 2), now))

    def _reset_session_history(self, reason: str, *, world_key: str | None = None) -> None:
        with self._lock:
            self._history_messages.clear()
            self._history_world_key = world_key
            self._last_static_rev = ""
            self._last_entity_seq = 0
            self._last_event_seq = 0
            self._pending_outcome_note = f"SESSION_RESET: {reason}"
            self._visited_spots.clear()
            self._blocked_spots.clear()

    def _commit_history_turn(self, user_text: str, assistant_raw: str, packet: Mapping[str, Any]) -> None:
        """将当前轮（纯文字 user + 原始 JSON assistant）追加至持久化多轮前缀，满窗时批量滚动压缩以保护 KV Prefix Cache。"""
        clean_asst = str(assistant_raw or "").strip()[:1200]
        cursors = packet.get("brief_cursors") if isinstance(packet.get("brief_cursors"), Mapping) else {}
        with self._lock:
            self._history_messages.append({"role": "user", "content": user_text})
            self._history_messages.append({"role": "assistant", "content": clean_asst})
            self._pending_outcome_note = ""
            if cursors.get("static_rev"):
                self._last_static_rev = str(cursors["static_rev"])
            if cursors.get("entity_seq") is not None:
                try:
                    self._last_entity_seq = max(self._last_entity_seq, int(cursors["entity_seq"]))
                except (TypeError, ValueError):
                    pass
            if cursors.get("event_seq") is not None:
                try:
                    self._last_event_seq = max(self._last_event_seq, int(cursors["event_seq"]))
                except (TypeError, ValueError):
                    pass

            max_msgs = max(16, int(self.settings.max_history_turns) * 2)
            if len(self._history_messages) > max_msgs:
                batch_turns = max(4, min(self.settings.compaction_batch_turns, self.settings.max_history_turns // 2))
                drop_msgs = min(batch_turns * 2, len(self._history_messages) - 8)
                if drop_msgs >= 2:
                    dropped = self._history_messages[:drop_msgs]
                    kept = self._history_messages[drop_msgs:]
                    # 提炼被裁掉轮次的简洁世界探索锚点，维持严格 user->assistant 交替且允许重新拉取最新 static_text。
                    briefs: list[str] = []
                    for msg in dropped:
                        if msg.get("role") == "assistant":
                            try:
                                parsed = parse_executive_decision(msg.get("content") or "")
                                b = parsed.get("brief_zh") or parsed.get("action")
                                if b:
                                    briefs.append(str(b)[:48])
                            except Exception:  # noqa: BLE001
                                pass
                    visited_tail = [[x, y] for (x, y, _ts) in list(self._visited_spots)[-12:]]
                    summary_user = (
                        f"[EARLIER_EXPLORATION_SUMMARY ({drop_msgs // 2} turns compacted)]\n"
                        f"Visited XY trail: {json.dumps(visited_tail)}\n"
                        f"Key earlier actions: {' -> '.join(briefs[-12:]) or 'none'}"
                    )
                    summary_asst = json.dumps(
                        {"thought": "Earlier exploration summary noted.", "action": "wait", "params": {"seconds": 0.2}, "brief_zh": "已记住之前的探索路径", "speak_zh": ""},
                        ensure_ascii=False,
                    )
                    self._history_messages = [
                        {"role": "user", "content": summary_user},
                        {"role": "assistant", "content": summary_asst},
                        *kept,
                    ]
                    self._history_compactions += 1
                    # 刷新静态地图游标，让压缩后下一拍补入最新完整世界地标表。
                    self._last_static_rev = ""

    def _capture_fuser_packet(
        self,
        goal: _GoalRequest,
        step: int,
        step_history: list[str],
        *,
        is_lookahead: bool = False,
    ) -> dict[str, Any]:
        """OM1 风格 Fuser：原子采样当前位姿、增量静态世界地图、房间区域、安全排序边界与单张最新帧。"""
        frame_ts = time.monotonic()
        nav_st: dict[str, Any] = {}
        try:
            nav_st = self.service.navmesh_status(include_grid=False) or {}
        except Exception:  # noqa: BLE001
            nav_st = {}

        pose_raw = nav_st.get("pose") if isinstance(nav_st.get("pose"), Mapping) else None
        pose_at_capture = normalize_pose_snapshot({**pose_raw, "ts": frame_ts}) if pose_raw else None

        with self._lock:
            since_rev = self._last_static_rev or None
            since_ent = self._last_entity_seq
            since_ev = self._last_event_seq
            prev_world = self._history_world_key
            pending_outcome = self._pending_outcome_note

        nav_brief: dict[str, Any] = {}
        try:
            nav_brief = self.service.navmesh_brief(
                since_static_rev=since_rev,
                since_entity_seq=since_ent,
                since_event_seq=since_ev,
                with_image="none",
                include_history=True,
            ) or {}
        except Exception:  # noqa: BLE001
            nav_brief = {}

        world_key = str(nav_brief.get("world") or "").strip() or None
        if world_key and prev_world and world_key != prev_world:
            # 切换了 VRChat 世界：清空旧世界上下文并重新拉取新世界完整 static_text。
            self._reset_session_history(f"world_changed:{prev_world}->{world_key}", world_key=world_key)
            pending_outcome = f"WORLD_CHANGED: entered {world_key}"
            try:
                nav_brief = self.service.navmesh_brief(with_image="none", include_history=True) or {}
            except Exception:  # noqa: BLE001
                pass
        elif world_key and prev_world is None:
            with self._lock:
                self._history_world_key = world_key

        frontiers: list[dict[str, Any]] = []
        zones: list[dict[str, Any]] = []
        if nav_st.get("running"):
            try:
                fr = self.service.navmesh_frontiers(limit=12) or {}
                raw_fr = fr.get("frontiers") if isinstance(fr, Mapping) else None
                if isinstance(raw_fr, list):
                    with self._lock:
                        visited_copy = list(self._visited_spots)
                        blocked_copy = list(self._blocked_spots)
                    frontiers = rank_frontiers(
                        raw_fr,
                        visited_spots=visited_copy,
                        blocked_spots=blocked_copy,
                        current_goal_xy=nav_st.get("goal_xy_m") if is_lookahead else None,
                        now_mono=frame_ts,
                        prefer_forward=True,
                    )
            except Exception:  # noqa: BLE001
                frontiers = []
            try:
                zn_fn = getattr(self.service, "navmesh_zones", None)
                if callable(zn_fn):
                    zn = zn_fn(limit=10) or {}
                    raw_zn = zn.get("zones") if isinstance(zn, Mapping) else None
                    if isinstance(raw_zn, list):
                        zones = [dict(z) for z in raw_zn[:10] if isinstance(z, Mapping)]
            except Exception:  # noqa: BLE001
                zones = []

        frame_b64 = ""
        if self.settings.vision_enabled:
            try:
                vf = self.service.vision_frame(max_age_ms=2500, overlay=False) or {}
                raw_b64 = str(vf.get("image_base64") or vf.get("jpeg_base64") or vf.get("data_base64") or "").strip()
                if raw_b64:
                    frame_b64 = _downscale_jpeg_b64(
                        raw_b64,
                        max_width=self.settings.frame_max_width,
                        quality=self.settings.jpeg_quality,
                    )
            except Exception:  # noqa: BLE001
                frame_b64 = ""

        now = frame_ts
        with self._lock:
            recent_visited = [[x, y] for (x, y, ts) in self._visited_spots if (now - ts) <= 240.0][-16:]
            recent_blocked = [[x, y] for (x, y, ts) in self._blocked_spots if (now - ts) <= 150.0][-8:]

        delta = nav_brief.get("delta") if isinstance(nav_brief.get("delta"), Mapping) else {}
        cursors = nav_brief.get("cursors") if isinstance(nav_brief.get("cursors"), Mapping) else {}

        last_step_st = nav_st.get("last_step") if isinstance(nav_st.get("last_step"), Mapping) else {}
        near_obs_st = nav_st.get("near_obstacle") if isinstance(nav_st.get("near_obstacle"), Mapping) else {}
        clr_raw = last_step_st.get("clearance_m")
        clearance_m = (
            [round(float(clr_raw[0]), 2), round(float(clr_raw[1]), 2), round(float(clr_raw[2]), 2)]
            if isinstance(clr_raw, (list, tuple)) and len(clr_raw) >= 3
            else None
        )
        facing_wall = bool(
            near_obs_st.get("stop")
            or (clearance_m is not None and clearance_m[0] < 1.25)
        )

        return {
            "goal": goal,
            "step": step,
            "frame_ts": frame_ts,
            "is_lookahead": bool(is_lookahead),
            "pending_outcome": pending_outcome,
            "world_key": world_key,
            "pose_at_capture": pose_at_capture,
            "nav_running": bool(nav_st.get("running")),
            "nav_mode": str(nav_st.get("mode") or "idle"),
            "nav_goal_xy": nav_st.get("goal_xy_m"),
            "clearance_m": clearance_m,
            "facing_wall": facing_wall,
            "static_text": str(nav_brief.get("static_text") or "").strip()[:12000],
            "dynamic_text": str(nav_brief.get("dynamic_text") or "").strip()[:4000],
            "delta_new_landmarks": list(delta.get("new_landmarks") or [])[:12],
            "delta_events": list(delta.get("events") or [])[-8:],
            "players": nav_brief.get("players"),
            "interactive_landmarks": nav_brief.get("interactive_landmarks"),
            "recovery_options": nav_brief.get("recovery_options") or [],
            "brief_cursors": dict(cursors),
            "frontiers": frontiers,
            "zones": zones,
            "recent_visited": recent_visited,
            "recent_blocked": recent_blocked,
            "step_history": list(step_history[-15:]),
            "frame_b64": frame_b64,
        }

    def _build_messages(
        self,
        packet: dict[str, Any],
        *,
        escalate_note: bool = False,
    ) -> tuple[list[dict[str, Any]], str]:
        """组装持久化长上下文消息列表（仅当前最新 user 轮带图，历史前缀字节恒定以吃满云端 Prefix Cache）。"""
        goal: _GoalRequest = packet["goal"]
        lines: list[str] = []
        if packet.get("pending_outcome"):
            lines.append(str(packet["pending_outcome"]))
        lines.append(f"GOAL (epoch={goal.epoch}, step={packet['step']}/{goal.max_steps}, source={goal.source}): {goal.intent}")
        if goal.context_hint:
            lines.append(f"CONTEXT_HINT: {goal.context_hint}")
        pose = packet["pose_at_capture"]
        if pose is not None:
            lines.append(
                f"POSE_AT_CAPTURE: x={pose['x']}, y={pose['y']}, yaw_deg={pose.get('yaw_deg', '?')}, "
                f"nav_running={packet['nav_running']}, mode={packet['nav_mode']}, goal_xy={packet['nav_goal_xy']}"
            )
        else:
            lines.append(f"POSE_AT_CAPTURE: unavailable (nav_running={packet['nav_running']})")
        if packet.get("facing_wall"):
            clr = packet.get("clearance_m")
            clr_s = f"front={clr[0]}m, left={clr[1]}m, right={clr[2]}m" if clr else "very close"
            lines.append(
                f"WARNING_FACING_WALL ({clr_s}): You are staring closely at a wall/obstacle! "
                "Do NOT call finish while facing a wall — turn toward the open side or move to an open viewpoint."
            )
        elif packet.get("clearance_m"):
            clr = packet["clearance_m"]
            lines.append(f"VIEW_CLEARANCE_M: front={clr[0]}m, left={clr[1]}m, right={clr[2]}m")
        if packet.get("is_lookahead"):
            lines.append(
                f"CONTINUOUS_WALK_LOOKAHEAD: currently walking toward {packet['nav_goal_xy']}; "
                "pick the next smooth forward destination so movement stays fluid without abrupt braking."
            )
        if packet.get("static_text"):
            lines.append("WORLD_STATIC_MAP (cached in session prefix):\n" + packet["static_text"])
        if packet["dynamic_text"]:
            lines.append("LOCAL_MAP:\n" + packet["dynamic_text"])
        if packet.get("delta_new_landmarks"):
            nl = ", ".join(
                f"{item.get('label','?')}({item.get('id','?')}, xy={item.get('xy_m') or item.get('center_xy')})"
                for item in packet["delta_new_landmarks"]
                if isinstance(item, Mapping)
            )
            if nl:
                lines.append("NEW_LANDMARKS_DELTA: " + nl)
        if packet.get("delta_events"):
            ev_s = ", ".join(
                f"{e.get('kind','?')}:{e.get('reason','')}"
                for e in packet["delta_events"]
                if isinstance(e, Mapping)
            )
            if ev_s:
                lines.append("NAV_EVENTS_DELTA: " + ev_s)
        if packet.get("zones"):
            zn_s = ", ".join(
                f"{z.get('id') or z.get('zone_id','?')}:{z.get('name') or z.get('label','')}(xy={z.get('xy_m') or z.get('center_xy')})"
                for z in packet["zones"][:10]
            )
            lines.append("MAPPED_ZONES: " + zn_s)
        if packet["frontiers"]:
            fr_parts = []
            for item in packet["frontiers"][:10]:
                fid = item.get("id") or "?"
                xy = item.get("goal_xy_m")
                dist = item.get("dist_m")
                clear_m = item.get("clearance_m")
                bearing = item.get("bearing_deg")
                direction = item.get("dir") or ""
                tags = "".join(f"[{t}]" for t in (item.get("tags") or []))
                fr_parts.append(
                    f"{fid}(xy={xy}, dist={dist}m, dir={direction} {bearing:+.0f}deg, clear={clear_m}m){tags}"
                )
            lines.append("FRONTIERS (best first):\n" + "\n".join(fr_parts))
        if packet.get("recent_visited"):
            lines.append("RECENTLY_VISITED_XY (do NOT revisit): " + json.dumps(packet["recent_visited"]))
        if packet.get("recent_blocked"):
            lines.append("BLOCKED_XY (avoid): " + json.dumps(packet["recent_blocked"]))
        if packet["recovery_options"]:
            lines.append("RECOVERY_OPTIONS: " + json.dumps(packet["recovery_options"][:6], ensure_ascii=False))
        if escalate_note:
            lines.append("ALERT: Previous move steps had very low displacement (likely stuck/blocked). Plan an alternative detour coordinate or ask_help.")

        user_text = "\n".join(lines)
        user_content: Any
        if packet["frame_b64"]:
            user_content = [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{packet['frame_b64']}"},
                },
            ]
        else:
            user_content = user_text

        with self._lock:
            history_copy = list(self._history_messages)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": EXECUTIVE_SYSTEM_PROMPT},
            *history_copy,
            {"role": "user", "content": user_content},
        ]
        return messages, user_text

    def _wait_before_sharp_reversal(
        self,
        epoch: int,
        current_goal_xy: Any,
        params: Mapping[str, Any],
        ranked_frontiers: list[dict[str, Any]],
    ) -> None:
        """边走边算提前规划时，若新目标相对当前行进方向急转 >85°，先让角色走到接近当前终点再切换，避免半路急刹甩头。"""
        if not (isinstance(current_goal_xy, (list, tuple)) and len(current_goal_xy) >= 2):
            return
        next_xy: tuple[float, float] | None = None
        if params.get("x") is not None and params.get("y") is not None:
            try:
                next_xy = (float(params["x"]), float(params["y"]))
            except (TypeError, ValueError):
                next_xy = None
        elif params.get("frontier_id") or params.get("id"):
            fid = str(params.get("frontier_id") or params.get("id"))
            for item in ranked_frontiers:
                if item.get("id") == fid and isinstance(item.get("goal_xy_m"), list) and len(item["goal_xy_m"]) >= 2:
                    next_xy = (float(item["goal_xy_m"][0]), float(item["goal_xy_m"][1]))
                    break
        if next_xy is None:
            return
        try:
            st = self.service.navmesh_status(include_grid=False) or {}
            pose = normalize_pose_snapshot(st.get("pose"))
        except Exception:  # noqa: BLE001
            return
        if pose is None or str(st.get("mode") or "idle") == "idle":
            return
        px, py = float(pose["x"]), float(pose["y"])
        gx, gy = float(current_goal_xy[0]), float(current_goal_xy[1])
        rem = math.hypot(gx - px, gy - py)
        if rem <= 1.3:
            return
        v1x, v1y = gx - px, gy - py
        v2x, v2y = next_xy[0] - px, next_xy[1] - py
        n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if n1 < 0.2 or n2 < 0.2:
            return
        cos_ang = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
        if cos_ang >= 0.08:
            # 顺向切换（<85°），直接无缝衔接！
            return
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and self._is_epoch_current(epoch):
            try:
                st2 = self.service.navmesh_status(include_grid=False) or {}
                if str(st2.get("mode") or "idle") == "idle":
                    return
                p2 = normalize_pose_snapshot(st2.get("pose"))
                if p2 is not None and math.hypot(gx - float(p2["x"]), gy - float(p2["y"])) <= 1.3:
                    return
            except Exception:  # noqa: BLE001
                return
            self._sleep_abortable(0.15, epoch)

    def _dispatch_action(
        self,
        action: str,
        params: dict[str, Any],
        pose_at_capture: dict[str, Any] | None,
        *,
        ranked_frontiers: list[dict[str, Any]] = (),
        is_idle_patrol: bool = False,
    ) -> dict[str, Any]:
        if action == "explore":
            try:
                duration_s = max(8.0, min(35.0, float(params.get("duration_s", 18.0))))
            except (TypeError, ValueError):
                duration_s = 18.0
            res = self.service.navmesh_explore()
            return {
                "ok": bool(res.get("ok")),
                "reason": str(res.get("reason") or "explore"),
                "target_xy": None,
                "is_move": True,
                "is_explore": True,
                "explore_duration_s": duration_s,
                "raw": res,
            }

        if action == "find_and_goto":
            query = str(params.get("query") or params.get("label") or "").strip()
            try:
                timeout_s = max(10.0, min(40.0, float(params.get("timeout_s", 24.0))))
            except (TypeError, ValueError):
                timeout_s = 24.0
            find_fn = getattr(self.service, "navmesh_find_and_goto", None)
            if callable(find_fn) and query:
                res = find_fn(query=query, auto_explore=True)
            elif query:
                res = self.service.navmesh_semantic_goto(query=query)
            else:
                res = self.service.navmesh_explore()
            return {
                "ok": bool(res.get("ok")),
                "reason": str(res.get("reason") or "find_and_goto"),
                "target_xy": res.get("goal_xy_m") or res.get("xy_m"),
                "is_move": True,
                "is_explore": True,
                "explore_duration_s": timeout_s,
                "raw": res,
            }

        if action == "goto_world":
            res = self.service.navmesh_goto(params.get("x"), params.get("y"), clamp=True)
            tx = res.get("goal_xy_m") or (
                [float(params["x"]), float(params["y"])]
                if params.get("x") is not None and params.get("y") is not None
                else None
            )
            if not res.get("ok") and pose_at_capture is not None and tx is not None:
                reason_s = str(res.get("reason") or "")
                if "no_reachable" in reason_s or "blocked" in reason_s or "outside" in reason_s:
                    # 猜测坐标落在未建图或障碍后时，按 pose_at_capture 朝向做安全射线截断兜底。
                    dx = float(tx[0]) - float(pose_at_capture["x"])
                    dy = float(tx[1]) - float(pose_at_capture["y"])
                    dist = math.hypot(dx, dy)
                    yaw = pose_at_capture.get("yaw_deg")
                    if dist >= 0.4 and yaw is not None:
                        rel_deg = (math.degrees(math.atan2(dy, dx)) - float(yaw) + 180.0) % 360.0 - 180.0
                        fb = self.service.navmesh_goto_relative(bearing_deg=rel_deg, dist_m=min(dist, 4.0))
                        if fb.get("ok"):
                            return {
                                "ok": True,
                                "reason": "world_ray_clamp_fallback",
                                "target_xy": fb.get("goal_xy_m") or tx,
                                "is_move": True,
                                "raw": fb,
                            }
            return {"ok": bool(res.get("ok")), "reason": res.get("reason", ""), "target_xy": tx, "is_move": True, "raw": res}

        if action == "goto_landmark":
            res = self.service.navmesh_semantic_goto(
                entity_id=params.get("entity_id"),
                query=params.get("query") or params.get("label"),
            )
            return {
                "ok": bool(res.get("ok")),
                "reason": res.get("reason", ""),
                "target_xy": res.get("goal_xy_m") or res.get("xy_m"),
                "is_move": True,
                "raw": res,
            }

        if action == "goto_frontier":
            fid = str(params.get("frontier_id") or params.get("id") or "").strip()
            # 闲时巡游若选中了窄缝/刚去过/短距点，而列表里有更宽敞未访问的目标，自动换到最优候选防折返撞墙。
            if ranked_frontiers:
                chosen = next((item for item in ranked_frontiers if item.get("id") == fid), None) if fid else None
                best = ranked_frontiers[0]
                if not fid:
                    fid = str(best.get("id") or "")
                elif is_idle_patrol and chosen is not None and chosen.get("tags") and not best.get("tags"):
                    fid = str(best.get("id") or fid)
            res = self.service.navmesh_goto_frontier(fid) if fid else self.service.navmesh_explore()
            return {
                "ok": bool(res.get("ok")),
                "reason": res.get("reason", ""),
                "target_xy": res.get("goal_xy_m"),
                "is_move": True,
                "raw": res,
            }

        if action == "goto_zone":
            zid = params.get("zone_id") or params.get("id")
            res = self.service.navmesh_goto_zone(zid)
            return {
                "ok": bool(res.get("ok")),
                "reason": res.get("reason", ""),
                "target_xy": res.get("goal_xy_m"),
                "is_move": True,
                "raw": res,
            }

        if action == "goto_relative_anchored":
            try:
                bearing_deg = float(params.get("bearing_deg", 0.0))
                # 防止 0.5~1.2m 极短碎步导致一起步就急刹
                dist_m = max(1.8, min(5.0, float(params.get("dist_m", 2.8))))
            except (TypeError, ValueError):
                return {"ok": False, "reason": "invalid_relative_params", "is_move": True}
            anchored = anchor_relative_to_world(pose_at_capture, bearing_deg, dist_m)
            if anchored is not None:
                res = self.service.navmesh_goto(anchored[0], anchored[1], clamp=True)
                if res.get("ok"):
                    return {
                        "ok": True,
                        "reason": res.get("reason", "anchored_world_goto"),
                        "target_xy": res.get("goal_xy_m") or [anchored[0], anchored[1]],
                        "is_move": True,
                        "raw": res,
                    }
                # 折算点落在未建图/障碍处时，自动回落到 navmesh_goto_relative 沿安全通道射线截断。
                fb = self.service.navmesh_goto_relative(bearing_deg=bearing_deg, dist_m=dist_m)
                if fb.get("ok"):
                    return {
                        "ok": True,
                        "reason": "anchored_ray_clamp_fallback",
                        "target_xy": fb.get("goal_xy_m") or [anchored[0], anchored[1]],
                        "is_move": True,
                        "raw": fb,
                    }
                return {
                    "ok": False,
                    "reason": str(fb.get("reason") or res.get("reason") or "anchored_blocked"),
                    "target_xy": [anchored[0], anchored[1]],
                    "is_move": True,
                    "raw": res,
                }
            res = self.service.navmesh_goto_relative(bearing_deg=bearing_deg, dist_m=dist_m)
            return {
                "ok": bool(res.get("ok")),
                "reason": res.get("reason", "relative_fallback"),
                "target_xy": res.get("goal_xy_m"),
                "is_move": True,
                "raw": res,
            }

        if action == "follow_player":
            res = self.service.navmesh_follow_player(
                target=params.get("target"),
                approach_once=bool(params.get("approach_once", True)),
            )
            return {"ok": bool(res.get("ok")), "reason": res.get("reason", ""), "target_xy": None, "is_move": True, "raw": res}

        if action == "turn_and_look":
            self._abort_nav_safely()
            direction = str(params.get("direction") or "left").strip().lower()
            try:
                deg = abs(float(params.get("deg", 180.0 if direction == "around" else 60.0)))
            except (TypeError, ValueError):
                deg = 60.0
            sign = -1.0 if direction == "left" else 1.0
            dur_ms = int(max(250, min(2600, round((deg / 95.0) * 1000.0))))
            ok, reason = self.service.set_turn(sign * 0.7, dur_ms, source="executive:turn_and_look")
            return {"ok": bool(ok), "reason": str(reason or ""), "target_xy": None, "is_move": False}

        if action == "express":
            prompt = str(params.get("motion_prompt") or params.get("prompt") or "").strip()
            if not prompt:
                return {"ok": False, "reason": "empty_motion_prompt", "is_move": False}
            res = self.service.ardy_set_prompt(prompt, duration_s=4.0, immediate=True)
            return {"ok": bool(res.get("ok")), "reason": str(res.get("reason") or ""), "target_xy": None, "is_move": False}

        if action in ("finish", "ask_help", "wait"):
            return {"ok": True, "reason": action, "target_xy": None, "is_move": False}

        return {"ok": False, "reason": f"unknown_action:{action}", "target_xy": None, "is_move": False}

    def _read_nav_event_seq(self) -> int:
        try:
            nav = getattr(self.service, "navmesh", None)
            if nav is not None and callable(getattr(nav, "event_seq", None)):
                return int(nav.event_seq())
        except Exception:  # noqa: BLE001
            pass
        return -1

    def _wait_segment_with_lookahead(
        self,
        epoch: int,
        start_xy: tuple[float, float] | None,
        target_xy: Any,
        *,
        start_event_seq: int = -1,
        allow_lookahead: bool = True,
    ) -> dict[str, Any]:
        """以 5 Hz 跟踪航段进度；按实测 LLM 延迟自适应提前量触发边走边算，避免走到终点后干站数秒。

        关键防误判：新下发 ``goto_*`` 后的前 0.6 s 内，10 Hz 控制环可能还没来得及刷新上一航段遗留的
        ``last_step.state == "arrived"``；必须等控制环进入新航段（或 ``event_seq`` 递增）再判终态。
        """
        tgt: tuple[float, float] | None = None
        if isinstance(target_xy, (list, tuple)) and len(target_xy) >= 2:
            try:
                tgt = (float(target_xy[0]), float(target_xy[1]))
            except (TypeError, ValueError):
                tgt = None
        total_dist = self._xy_dist(start_xy, tgt) if (start_xy and tgt) else 0.0
        started = time.monotonic()
        deadline = started + float(self.settings.segment_wait_timeout_s)
        latest_xy = start_xy
        saw_active_motion = False
        # 根据实测云端延迟动态拉大提前量（例如平均 4.5s 响应 × ~1.2m/s ≈ 4.5m，避免到点急停干等）
        with self._lock:
            ema_s = float(self._llm_latency_ema_s)
        dynamic_rem_m = max(float(self.settings.lookahead_remaining_m), min(5.2, ema_s * 1.05))

        while time.monotonic() < deadline:
            if not self._is_epoch_current(epoch):
                return {"reason": "superseded", "end_xy": latest_xy}
            try:
                st = self.service.navmesh_status(include_grid=False) or {}
            except Exception:  # noqa: BLE001
                st = {}
            pose = normalize_pose_snapshot(st.get("pose"))
            if pose is not None:
                latest_xy = (float(pose["x"]), float(pose["y"]))
            if tgt is None and isinstance(st.get("goal_xy_m"), (list, tuple)) and len(st["goal_xy_m"]) >= 2:
                try:
                    tgt = (float(st["goal_xy_m"][0]), float(st["goal_xy_m"][1]))
                    if start_xy is not None:
                        total_dist = self._xy_dist(start_xy, tgt)
                except (TypeError, ValueError):
                    pass

            mode = str(st.get("mode") or "idle").strip().lower()
            pose_state = str(st.get("pose_state") or "").strip().lower()
            drive_block = str(st.get("drive_block") or "").strip().lower()
            last_step = st.get("last_step") if isinstance(st.get("last_step"), Mapping) else {}
            step_state = str(last_step.get("state") or "").strip().lower()
            step_reason = str(last_step.get("reason") or "").strip().lower()
            if (
                (pose is None and pose_state == "unknown")
                or step_state == "relocalizing"
                or drive_block in ("falling", "respawn_reloc_failed", "respawn_relocalizing")
            ):
                return {"reason": "tracking_lost", "end_xy": latest_xy}
            elapsed = time.monotonic() - started
            if mode != "idle" or step_state in ("following", "moving", "turn", "rotate", "align_landmark", "follow"):
                saw_active_motion = True

            cur_ev_seq = self._read_nav_event_seq()
            new_nav_event = start_event_seq >= 0 and cur_ev_seq > start_event_seq

            if mode == "idle" and (saw_active_motion or new_nav_event or elapsed >= 0.6):
                return {"reason": step_reason if step_state == "blocked" else (step_state or "idle"), "end_xy": latest_xy}
            if (
                step_state in ("arrived", "arrived_view", "failed", "blocked", "cancelled", "stuck")
                and (new_nav_event or (elapsed >= 0.6 and (mode == "idle" or step_state != "arrived")))
            ):
                # 受阻/失败时立刻停掉底层 goto，避免云端 LLM 思考下步的 5~10 秒内底层继续死顶墙体。
                if mode != "idle" and step_state in ("failed", "blocked", "stuck"):
                    self._abort_nav_safely()
                return {"reason": step_reason if step_state == "blocked" else step_state, "end_xy": latest_xy}

            if latest_xy is not None and tgt is not None:
                rem = self._xy_dist(latest_xy, tgt)
                progress = max(0.0, min(1.0, 1.0 - (rem / total_dist))) if total_dist > 0.25 else 0.0
                self.blackboard.update_brief(
                    "",
                    locomotion_state="walking",
                    segment_progress=progress,
                    pose=pose,
                    emit_mirror=False,
                )
                if (
                    allow_lookahead
                    and self.settings.lookahead_enabled
                    and total_dist >= 2.6
                    and elapsed >= 0.9
                    and (progress >= self.settings.lookahead_progress or rem <= dynamic_rem_m)
                ):
                    return {"reason": "lookahead", "end_xy": latest_xy, "remaining_m": round(rem, 2)}

            self._sleep_abortable(0.2, epoch)

        self._abort_nav_safely()
        return {"reason": "segment_timeout", "end_xy": latest_xy}

    def _wait_explore_window(
        self,
        epoch: int,
        start_xy: tuple[float, float] | None,
        *,
        duration_s: float = 18.0,
        start_event_seq: int = -1,
        is_find: bool = False,
    ) -> dict[str, Any]:
        """托管 10 Hz 连续探索/寻找（explore / find_and_goto）：期间不打断底层流畅行进，仅实时监护抢占、到点与丢追。"""
        win_s = max(5.0, min(45.0, float(duration_s)))
        started = time.monotonic()
        deadline = started + win_s
        latest_xy = start_xy
        prev_xy = start_xy
        total_path_m = 0.0
        last_record_xy = start_xy

        while time.monotonic() < deadline:
            if not self._is_epoch_current(epoch):
                return {"reason": "superseded", "end_xy": latest_xy, "moved_m": round(total_path_m, 2)}
            try:
                st = self.service.navmesh_status(include_grid=False) or {}
            except Exception:  # noqa: BLE001
                st = {}
            pose = normalize_pose_snapshot(st.get("pose"))
            if pose is not None:
                cur_xy = (float(pose["x"]), float(pose["y"]))
                if prev_xy is not None:
                    step_d = self._xy_dist(prev_xy, cur_xy)
                    if 0.01 <= step_d <= 3.0:
                        total_path_m += step_d
                prev_xy = cur_xy
                latest_xy = cur_xy
                if last_record_xy is None or self._xy_dist(last_record_xy, cur_xy) >= 2.2:
                    self._record_visited_spot(cur_xy[0], cur_xy[1])
                    last_record_xy = cur_xy

            mode = str(st.get("mode") or "idle").strip().lower()
            pose_state = str(st.get("pose_state") or "").strip().lower()
            drive_block = str(st.get("drive_block") or "").strip().lower()
            last_step = st.get("last_step") if isinstance(st.get("last_step"), Mapping) else {}
            step_state = str(last_step.get("state") or "").strip().lower()
            elapsed = time.monotonic() - started

            if (
                (pose is None and pose_state == "unknown")
                or step_state == "relocalizing"
                or drive_block in ("falling", "respawn_reloc_failed", "respawn_relocalizing")
            ):
                return {"reason": "tracking_lost", "end_xy": latest_xy, "moved_m": round(total_path_m, 2)}

            cur_ev_seq = self._read_nav_event_seq()
            new_nav_event = start_event_seq >= 0 and cur_ev_seq > start_event_seq
            if mode == "done" or step_state == "explore_done":
                return {"reason": "explore_done", "end_xy": latest_xy, "moved_m": round(total_path_m, 2)}
            if is_find and mode == "idle" and (new_nav_event or elapsed >= 1.2):
                return {"reason": step_state or "arrived", "end_xy": latest_xy, "moved_m": round(total_path_m, 2)}
            if not is_find and mode == "idle" and elapsed >= 1.2:
                return {"reason": step_state or "idle", "end_xy": latest_xy, "moved_m": round(total_path_m, 2)}

            progress = max(0.0, min(0.99, elapsed / win_s))
            self.blackboard.update_brief(
                "",
                locomotion_state="walking",
                segment_progress=progress,
                pose=pose,
                emit_mirror=False,
            )
            self._sleep_abortable(0.25, epoch)

        # 若窗口结束瞬间刚好贴墙/受阻，多给底层最多 3.0 s 转开面朝开阔处，避免直接把镜头停在白墙上。
        grace_end = time.monotonic() + 3.0
        while not is_find and time.monotonic() < grace_end and self._is_epoch_current(epoch):
            try:
                st_g = self.service.navmesh_status(include_grid=False) or {}
            except Exception:  # noqa: BLE001
                break
            near_g = st_g.get("near_obstacle") if isinstance(st_g.get("near_obstacle"), Mapping) else {}
            ls_g = st_g.get("last_step") if isinstance(st_g.get("last_step"), Mapping) else {}
            clr_g = ls_g.get("clearance_m")
            dc_g = float(clr_g[0]) if isinstance(clr_g, (list, tuple)) and len(clr_g) >= 1 else 2.8
            if not near_g.get("stop") and dc_g >= 1.25:
                break
            self._sleep_abortable(0.25, epoch)

        return {"reason": "explore_window_done", "end_xy": latest_xy, "moved_m": round(total_path_m, 2)}

    def _face_open_space_if_wall(
        self,
        epoch: int,
        *,
        pre_status: Mapping[str, Any] | None = None,
        fallback_clearance: list[float] | None = None,
        fallback_facing_wall: bool = False,
    ) -> bool:
        """驻足防面壁兜底：若当前正对近墙/障碍（front < 1.25 m 或 near_obstacle.stop），自动温和转身面向开阔房间。"""
        st: Mapping[str, Any]
        if isinstance(pre_status, Mapping) and pre_status:
            st = pre_status
        else:
            try:
                st = self.service.navmesh_status(include_grid=False) or {}
            except Exception:  # noqa: BLE001
                return False
        if not st.get("running"):
            return False
        near_obs = st.get("near_obstacle") if isinstance(st.get("near_obstacle"), Mapping) else {}
        last_step = st.get("last_step") if isinstance(st.get("last_step"), Mapping) else {}
        clr = last_step.get("clearance_m")
        if not (isinstance(clr, (list, tuple)) and len(clr) >= 3):
            clr = fallback_clearance
        near_stop = bool(near_obs.get("stop") or (clr is None and fallback_facing_wall))
        if not (isinstance(clr, (list, tuple)) and len(clr) >= 3):
            if not near_stop:
                return False
            dc, dl, dr = 0.5, 0.5, 0.5
        else:
            try:
                dc, dl, dr = float(clr[0]), float(clr[1]), float(clr[2])
            except (TypeError, ValueError):
                return False
        if (not near_stop) and dc >= 1.25:
            return False
        # 优先转向更开阔一侧；若正前/左/右全被墙角包住，则转约 155° 背离墙面面向房间中央。
        if dl >= 1.3 and dl >= dr + 0.15:
            sign, deg = -1.0, 85.0
        elif dr >= 1.3 and dr >= dl + 0.15:
            sign, deg = 1.0, 85.0
        elif dl >= dr:
            sign, deg = -1.0, 155.0
        else:
            sign, deg = 1.0, 155.0
        dur_ms = int(max(450, min(2200, round((deg / 95.0) * 1000.0))))
        try:
            self.service.set_turn(sign * 0.7, dur_ms, source="executive:face_open_space")
        except Exception:  # noqa: BLE001
            return False
        self._sleep_abortable(min(1.8, dur_ms / 1000.0), epoch)
        return True

    def _sleep_abortable(self, duration_s: float, epoch: int) -> None:
        end = time.monotonic() + max(0.0, float(duration_s))
        while time.monotonic() < end:
            if not self._is_epoch_current(epoch):
                return
            self._wakeup.wait(timeout=min(0.1, max(0.0, end - time.monotonic())))
            self._wakeup.clear()

    def _abort_nav_safely(self) -> None:
        try:
            self.service.navmesh_cancel()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.service.stop_movement()
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _xy_dist(a: tuple[float, float] | None, b: tuple[float, float] | None) -> float:
        if a is None or b is None:
            return 0.0
        return math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))

    def _invoke_llm(
        self,
        messages: list[dict[str, Any]],
        model: str,
        reasoning_effort: str,
        timeout_s: float,
    ) -> tuple[str, dict[str, Any]]:
        if self._llm_caller is not None:
            return self._llm_caller(messages, model, reasoning_effort, timeout_s)
        endpoint = _resolve_chat_endpoint(self._base_url)
        if not endpoint:
            raise RuntimeError("executive_base_url_missing")

        def _post(*, include_effort: bool, include_json_mode: bool) -> tuple[str, dict[str, Any]]:
            eff = str(reasoning_effort or "").strip().lower()
            has_thinking = include_effort and bool(eff) and eff not in ("none", "off", "disabled")
            # 思考模式下很多兼容端点把 reasoning_content 计入 max_tokens：360 会把正文截成空串。
            token_budget = 2048 if has_thinking else 1024
            body: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": token_budget,
            }
            if include_json_mode:
                body["response_format"] = {"type": "json_object"}
            if has_thinking:
                body["reasoning_effort"] = eff
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            req = urllib.request.Request(endpoint, data=raw, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            choices = payload.get("choices") or []
            if not choices:
                raise RuntimeError("empty_choices")
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                text = "".join(
                    str(part.get("text") or "")
                    for part in content
                    if isinstance(part, dict)
                )
            else:
                text = str(content or "")
            if not text.strip() and msg.get("reasoning_content"):
                raise RuntimeError("empty_content_reasoning_exhausted")
            return text, dict(payload.get("usage") or {})

        try:
            return _post(include_effort=True, include_json_mode=True)
        except urllib.error.HTTPError as exc:
            # 部分 OpenAI 兼容端点不支持 response_format 或 reasoning_effort（返回 400），逐级降级重试。
            if exc.code == 400:
                try:
                    return _post(include_effort=False, include_json_mode=True)
                except urllib.error.HTTPError as exc2:
                    if exc2.code == 400:
                        return _post(include_effort=False, include_json_mode=False)
                    raise RuntimeError(f"http_{exc2.code}") from None
            raise RuntimeError(f"http_{exc.code}") from None

    def _append_trace(
        self,
        epoch: int,
        step: int,
        model: str,
        effort: str,
        latency_ms: float,
        action: str,
        target_xy: Any,
        ok: bool,
        reason: str,
        brief_zh: str,
    ) -> None:
        with self._lock:
            self._trace.append({
                "ts": round(time.time(), 2),
                "epoch": int(epoch),
                "step": int(step),
                "model": model,
                "effort": effort,
                "latency_ms": round(float(latency_ms), 1),
                "action": action,
                "target_xy": target_xy,
                "ok": bool(ok),
                "reason": str(reason or "")[:80],
                "brief_zh": str(brief_zh or "")[:96],
            })

    def _record_error(self, message: str) -> None:
        safe = str(message or "")[:200]
        if self._api_key:
            safe = safe.replace(self._api_key, "***")
        with self._lock:
            self._last_error = safe
        if self.logger is not None:
            try:
                self.logger.warning("EmbodiedExecutive error: %s", safe)
            except Exception:  # noqa: BLE001
                pass
