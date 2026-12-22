"""空间情景记忆（Spatial Episodic Memory）、持续内驱力状态机与主动发言门控。

纯 Python stdlib 实现（不引入第三方重依赖，契约全部扁平 JSON 化，便于未来热点迁移 Rust）：
1. ``SpatialEpisodeStore``：把「何时、在哪个世界/坐标、绑定哪张关键帧、和谁、发生了什么、当时心情」持久化到
   ``spatial_episodes.json``，支持按空间邻近、中文/英文关键词、玩家与时间衰减检索，打通中层大脑与 N.E.K.O. 主脑记忆。
2. ``IntrinsicDriveEngine``：用连续演化的 ``curiosity`` / ``social_drive`` / ``energy`` / ``novelty`` / ``mood``
   替代写死的闲逛字符串，驱动自然的人类节律（探索新区域 → 欣赏地标/重访风景 → 低精力时在开阔处静默小憩 → 见玩家优先靠近互动）。
3. ``ProactiveSpeechGate``：基于对话占用、冷却、新奇度与语义去重的主动发言门控，防止漫步碎碎念打扰用户。
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Mapping, Sequence

try:
    from .nav_memory import _write_json as _atomic_write_json
except Exception:  # noqa: BLE001
    _atomic_write_json = None


_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}", re.IGNORECASE)
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")
_NOTABLE_SPEECH_RE = re.compile(
    r"(发现|找到|看到|原来|好看|漂亮|有趣|传送门|圣诞树|镜子|沙发|玩家|有人|你好|卡住|过不去|帮忙|到了|到达|"
    r"found|discover|player|portal|mirror|stuck|arrived|beautiful|interesting)",
    re.IGNORECASE,
)
_ROUTINE_SPEECH_RE = re.compile(
    r"^(?:正在|继续|先|我先|往[左右前后]|转[个一下]|迈步|走了|逛了一[圈下段]|原地待机|继续逛)",
)


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _text_tokens(text: str) -> set[str]:
    """同时支持英文词与中文 2-gram / 单字切分，保证中英文地标与记忆召回都能命中。"""
    raw = str(text or "").strip().lower()
    if not raw:
        return set()
    tokens: set[str] = set(_ASCII_TOKEN_RE.findall(raw))
    for span in _CJK_SPAN_RE.findall(raw):
        if len(span) == 1:
            tokens.add(span)
        else:
            for i in range(len(span) - 1):
                tokens.add(span[i : i + 2])
            if len(span) <= 4:
                tokens.add(span)
    return tokens


def _token_similarity(a: str, b: str) -> float:
    """Sørensen-Dice 相似度，对中文增删虚词导致的相邻 2-gram 错位更鲁棒。"""
    ta = _text_tokens(a)
    tb = _text_tokens(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    return (2.0 * inter) / max(1, len(ta) + len(tb))


def _format_age_zh(age_s: float) -> str:
    sec = max(0, int(age_s))
    if sec < 45:
        return "刚刚"
    if sec < 3600:
        return f"{max(1, sec // 60)}分钟前"
    if sec < 86400:
        return f"{max(1, sec // 3600)}小时前"
    return f"{max(1, sec // 86400)}天前"


def _normalize_xy(xy: Any) -> list[float] | None:
    if isinstance(xy, (list, tuple)) and len(xy) >= 2:
        try:
            fx, fy = float(xy[0]), float(xy[1])
            if math.isfinite(fx) and math.isfinite(fy):
                return [round(fx, 2), round(fy, 2)]
        except (TypeError, ValueError):
            return None
    if isinstance(xy, Mapping) and xy.get("x") is not None and xy.get("y") is not None:
        try:
            fx, fy = float(xy["x"]), float(xy["y"])
            if math.isfinite(fx) and math.isfinite(fy):
                return [round(fx, 2), round(fy, 2)]
        except (TypeError, ValueError):
            return None
    return None


class SpatialEpisodeStore:
    """按世界隔离的持久化空间情景记忆库（线程安全）。"""

    def __init__(
        self,
        *,
        persist_path: str | Path | None = None,
        max_total: int = 240,
        max_per_world: int = 80,
    ) -> None:
        self._lock = threading.RLock()
        self._persist_path = Path(persist_path) if persist_path else None
        self._max_total = max(20, int(max_total))
        self._max_per_world = max(10, int(max_per_world))
        self._next_seq: int = 1
        self._episodes: list[dict[str, Any]] = []
        if self._persist_path is not None:
            self._load()

    def _load(self) -> None:
        assert self._persist_path is not None
        try:
            if not self._persist_path.exists():
                return
            data = json.loads(self._persist_path.read_text(encoding="utf-8"))
            if not isinstance(data, Mapping):
                return
            raw_eps = data.get("episodes")
            if isinstance(raw_eps, list):
                cleaned = [dict(item) for item in raw_eps if isinstance(item, Mapping) and item.get("summary_zh")]
                self._episodes = cleaned[-self._max_total :]
            self._next_seq = max(1, int(data.get("next_seq") or (len(self._episodes) + 1)))
        except Exception:  # noqa: BLE001
            self._episodes = []
            self._next_seq = 1

    def _save_locked(self) -> None:
        if self._persist_path is None:
            return
        payload = {
            "version": 1,
            "next_seq": self._next_seq,
            "updated_at": round(time.time(), 2),
            "episodes": self._episodes,
        }
        try:
            if _atomic_write_json is not None:
                _atomic_write_json(self._persist_path, payload)
            else:
                self._persist_path.parent.mkdir(parents=True, exist_ok=True)
                self._persist_path.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=1),
                    encoding="utf-8",
                )
        except Exception:  # noqa: BLE001
            pass

    def record(
        self,
        *,
        world_id: str | None,
        kind: str,
        summary_zh: str,
        xy_m: Any = None,
        yaw_deg: float | None = None,
        place_label: str = "",
        kf_id: int | None = None,
        session_id: str | None = None,
        entity_ids: Sequence[str] = (),
        actors: Sequence[str] = (),
        mood: str = "",
        salience: float = 0.5,
        ts: float | None = None,
    ) -> dict[str, Any] | None:
        clean_summary = " ".join(str(summary_zh or "").split()).strip()[:140]
        if not clean_summary:
            return None
        wid = str(world_id or "default").strip()[:96] or "default"
        clean_kind = str(kind or "visit").strip().lower()[:24] or "visit"
        clean_place = " ".join(str(place_label or "").split()).strip()[:48]
        norm_xy = _normalize_xy(xy_m)
        norm_yaw: float | None = None
        if yaw_deg is not None:
            try:
                fy = float(yaw_deg)
                if math.isfinite(fy):
                    norm_yaw = round(fy, 1)
            except (TypeError, ValueError):
                norm_yaw = None
        norm_kf: int | None = None
        if kf_id is not None:
            try:
                norm_kf = int(kf_id)
            except (TypeError, ValueError):
                norm_kf = None
        norm_eids = [str(e).strip()[:48] for e in entity_ids if str(e).strip()][:6]
        norm_actors = [str(a).strip()[:48] for a in actors if str(a).strip()][:6]
        now_ts = round(float(ts if ts is not None else time.time()), 2)
        sal = round(_clamp01(salience), 3)

        with self._lock:
            # 邻近去重合并：同一世界 45 秒内、相距 < 1.8m 或文本高重合的同类型事件就地更新，防刷屏。
            for prev in reversed(self._episodes[-6:]):
                if prev.get("world_id") != wid or prev.get("kind") != clean_kind:
                    continue
                age = abs(now_ts - float(prev.get("ts") or 0.0))
                if age > 45.0:
                    continue
                same_spot = False
                if norm_xy and isinstance(prev.get("xy_m"), list) and len(prev["xy_m"]) >= 2:
                    same_spot = math.hypot(norm_xy[0] - prev["xy_m"][0], norm_xy[1] - prev["xy_m"][1]) <= 1.8
                sim = _token_similarity(clean_summary, str(prev.get("summary_zh") or ""))
                if sim >= 0.65 or (same_spot and clean_place and clean_place == prev.get("place_label")):
                    prev["ts"] = now_ts
                    prev["summary_zh"] = clean_summary
                    if norm_xy is not None:
                        prev["xy_m"] = norm_xy
                    if norm_yaw is not None:
                        prev["yaw_deg"] = norm_yaw
                    if clean_place:
                        prev["place_label"] = clean_place
                    if norm_kf is not None:
                        prev["kf_id"] = norm_kf
                    if session_id:
                        prev["session_id"] = str(session_id).strip()[:64]
                    if norm_eids:
                        prev["entity_ids"] = list(dict.fromkeys([*(prev.get("entity_ids") or []), *norm_eids]))[:6]
                    if norm_actors:
                        prev["actors"] = list(dict.fromkeys([*(prev.get("actors") or []), *norm_actors]))[:6]
                    if mood:
                        prev["mood"] = str(mood).strip()[:24]
                    prev["salience"] = round(max(float(prev.get("salience") or 0.0), sal), 3)
                    self._save_locked()
                    return dict(prev)

            ep = {
                "ep_id": f"EP{self._next_seq}",
                "world_id": wid,
                "ts": now_ts,
                "kind": clean_kind,
                "summary_zh": clean_summary,
                "place_label": clean_place,
                "xy_m": norm_xy,
                "yaw_deg": norm_yaw,
                "kf_id": norm_kf,
                "session_id": str(session_id).strip()[:64] if session_id else None,
                "entity_ids": norm_eids,
                "actors": norm_actors,
                "mood": str(mood or "").strip()[:24],
                "salience": sal,
            }
            self._next_seq += 1
            self._episodes.append(ep)
            self._prune_locked(wid)
            self._save_locked()
            return dict(ep)

    def _prune_locked(self, world_id: str) -> None:
        world_indices = [i for i, e in enumerate(self._episodes) if e.get("world_id") == world_id]
        if len(world_indices) > self._max_per_world:
            excess = len(world_indices) - self._max_per_world
            # 优先淘汰最旧且显著度低的记录，保留高价值地标/社交记忆。
            candidates = sorted(
                world_indices[:-8],  # 永远保留最近 8 条
                key=lambda idx: (float(self._episodes[idx].get("salience") or 0.0) >= 0.72, float(self._episodes[idx].get("ts") or 0.0)),
            )
            drop_set = set(candidates[:excess])
            self._episodes = [e for i, e in enumerate(self._episodes) if i not in drop_set]
        if len(self._episodes) > self._max_total:
            self._episodes = self._episodes[-self._max_total :]

    def recent(self, *, world_id: str | None = None, limit: int = 12) -> list[dict[str, Any]]:
        lim = max(1, min(64, int(limit)))
        with self._lock:
            items = (
                [dict(e) for e in self._episodes if not world_id or e.get("world_id") == world_id]
            )
        items.reverse()
        return items[:lim]

    def query(
        self,
        *,
        world_id: str | None = None,
        query: str = "",
        near_xy: Any = None,
        radius_m: float = 10.0,
        actor: str = "",
        kind: str = "",
        limit: int = 6,
        now_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        lim = max(1, min(32, int(limit)))
        q_tokens = _text_tokens(query)
        actor_low = str(actor or "").strip().lower()
        kind_low = str(kind or "").strip().lower()
        ref_xy = _normalize_xy(near_xy)
        rad = max(0.5, float(radius_m))
        now = float(now_ts if now_ts is not None else time.time())

        with self._lock:
            pool = [dict(e) for e in self._episodes if not world_id or e.get("world_id") == world_id]

        scored: list[tuple[float, dict[str, Any]]] = []
        for ep in pool:
            if kind_low and str(ep.get("kind") or "").lower() != kind_low:
                continue
            if actor_low:
                ep_actors = [str(a).lower() for a in (ep.get("actors") or [])]
                if not any(actor_low in a for a in ep_actors):
                    continue
            dist_m: float | None = None
            if ref_xy is not None and isinstance(ep.get("xy_m"), list) and len(ep["xy_m"]) >= 2:
                dist_m = math.hypot(ref_xy[0] - ep["xy_m"][0], ref_xy[1] - ep["xy_m"][1])
                if not q_tokens and dist_m > rad:
                    continue

            age_s = max(0.0, now - float(ep.get("ts") or now))
            recency = math.exp(-age_s / 1800.0)
            salience = float(ep.get("salience") or 0.5)
            score = 0.55 * salience + 0.45 * recency

            if q_tokens:
                haystack = " ".join([
                    str(ep.get("summary_zh") or ""),
                    str(ep.get("place_label") or ""),
                    " ".join(str(x) for x in (ep.get("entity_ids") or [])),
                    " ".join(str(x) for x in (ep.get("actors") or [])),
                ])
                ep_tokens = _text_tokens(haystack)
                overlap = len(q_tokens & ep_tokens)
                if overlap > 0:
                    score += 1.6 * (overlap / max(1, len(q_tokens)))
                elif str(query).strip().lower() in haystack.lower():
                    score += 1.4
                else:
                    # 有明确查询词但完全不沾边时大幅降权
                    score -= 0.9

            if dist_m is not None:
                score += 0.55 * max(0.0, 1.0 - dist_m / rad)
                ep["dist_m"] = round(dist_m, 2)
            if ep.get("kf_id") is not None:
                score += 0.12
            ep["match_score"] = round(score, 3)
            scored.append((score, ep))

        scored.sort(key=lambda item: (item[0], float(item[1].get("ts") or 0.0)), reverse=True)
        if q_tokens:
            matched = [ep for sc, ep in scored if sc > 0.25]
            return matched[:lim] if matched else [ep for _sc, ep in scored[: min(2, lim)]]
        return [ep for _sc, ep in scored[:lim]]

    def best_scenic_episode(
        self,
        world_id: str | None,
        *,
        exclude_near_xy: Any = None,
        min_dist_m: float = 1.8,
    ) -> dict[str, Any] | None:
        """挑一条高显著度、带坐标/关键帧的过往风景或探索记忆，供低精力放松重访。"""
        ref = _normalize_xy(exclude_near_xy)
        with self._lock:
            pool = [
                dict(e)
                for e in self._episodes
                if (not world_id or e.get("world_id") == world_id)
                and e.get("kind") in ("discovery", "goal_done", "visit")
                and (e.get("xy_m") is not None or e.get("kf_id") is not None)
            ]
        best: tuple[float, dict[str, Any]] | None = None
        for ep in pool:
            xy = ep.get("xy_m")
            if ref is not None and isinstance(xy, list) and len(xy) >= 2:
                if math.hypot(ref[0] - xy[0], ref[1] - xy[1]) < min_dist_m:
                    continue
            sc = float(ep.get("salience") or 0.5) + (0.2 if ep.get("kf_id") is not None else 0.0)
            if best is None or sc > best[0]:
                best = (sc, ep)
        return best[1] if best is not None else None

    def format_for_executive(
        self,
        world_id: str | None,
        *,
        cur_xy: Any = None,
        query: str = "",
        limit: int = 6,
        now_ts: float | None = None,
    ) -> str:
        now = float(now_ts if now_ts is not None else time.time())
        picked = self.query(
            world_id=world_id,
            query=query,
            near_xy=cur_xy,
            radius_m=18.0,
            limit=limit,
            now_ts=now,
        )
        if not picked:
            picked = self.recent(world_id=world_id, limit=min(4, limit))
        if not picked:
            return ""
        lines: list[str] = []
        for ep in picked[:limit]:
            age = _format_age_zh(now - float(ep.get("ts") or now))
            meta = [age]
            if ep.get("xy_m"):
                meta.append(f"xy={ep['xy_m']}")
            if ep.get("kf_id") is not None:
                meta.append(f"kf={ep['kf_id']}")
            if ep.get("place_label"):
                meta.append(f"place={ep['place_label']}")
            if ep.get("actors"):
                meta.append(f"actors={','.join(ep['actors'])}")
            lines.append(f"- {ep.get('ep_id', 'EP')} ({', '.join(meta)}): {ep.get('summary_zh', '')}")
        return "\n".join(lines)

    def format_for_host_digest(
        self,
        world_id: str | None,
        *,
        limit: int = 3,
        now_ts: float | None = None,
    ) -> str:
        """压缩为供 N.E.K.O. 主脑 live_state 消费的一行中文空间经历摘要。"""
        now = float(now_ts if now_ts is not None else time.time())
        items = self.recent(world_id=world_id, limit=limit)
        if not items:
            return ""
        parts: list[str] = []
        for ep in items:
            age = _format_age_zh(now - float(ep.get("ts") or now))
            place = f"在{ep['place_label']}" if ep.get("place_label") else ""
            parts.append(f"{age}{place}{ep.get('summary_zh', '')}")
        return "；".join(parts)[:220]

    def summary(self, world_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            total = len(self._episodes)
            in_world = sum(1 for e in self._episodes if not world_id or e.get("world_id") == world_id)
        return {
            "total_episodes": total,
            "world_episodes": in_world,
            "world_id": world_id,
            "persisted": self._persist_path is not None,
        }


class IntrinsicDriveEngine:
    """持续内驱力状态机：让自主行为呈现人类节律而非定时机械巡游。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        now = time.monotonic()
        self._world_id: str | None = None
        self._curiosity: float = 0.72
        self._social_drive: float = 0.36
        self._energy: float = 0.85
        self._novelty: float = 0.52
        self._stuck_frustration: float = 0.0
        self._last_tick_mono: float = now
        self._last_social_greet_mono: float = 0.0
        self._last_idle_mode: str = ""
        self._total_walked_m: float = 0.0

    def on_world_changed(self, world_id: str | None) -> None:
        with self._lock:
            self._world_id = world_id
            self._curiosity = 0.82
            self._novelty = 0.78
            self._energy = max(self._energy, 0.75)
            self._stuck_frustration = 0.0
            self._last_social_greet_mono = 0.0
            self._last_tick_mono = time.monotonic()

    def tick(
        self,
        now_mono: float | None = None,
        *,
        moving: bool = False,
        has_players: bool = False,
        unvisited_frontiers: int = 0,
        new_landmarks_count: int = 0,
        dist_from_recent_m: float | None = None,
        facing_wall: bool = False,
    ) -> dict[str, Any]:
        now = float(now_mono if now_mono is not None else time.monotonic())
        with self._lock:
            dt = max(0.0, min(120.0, now - self._last_tick_mono))
            self._last_tick_mono = now

            if moving:
                self._energy = _clamp01(self._energy - 0.0045 * dt)
            else:
                self._energy = _clamp01(self._energy + 0.0042 * dt)
                self._curiosity = _clamp01(self._curiosity + 0.0018 * dt)

            if unvisited_frontiers > 0:
                self._curiosity = _clamp01(self._curiosity + min(0.06, 0.0008 * dt * min(4, unvisited_frontiers)))
            else:
                self._curiosity = _clamp01(self._curiosity - 0.0012 * dt)

            if has_players:
                self._social_drive = _clamp01(max(self._social_drive + 0.22, 0.76))
            else:
                # 无人时缓慢向温和基准回落，长时间独处略微上升社交渴望
                target_social = 0.42
                self._social_drive = _clamp01(self._social_drive + (target_social - self._social_drive) * min(1.0, 0.015 * dt))

            inst_novelty = 0.20
            if new_landmarks_count > 0:
                inst_novelty += min(0.55, 0.28 * new_landmarks_count)
                self._curiosity = _clamp01(self._curiosity + 0.08)
            if has_players:
                inst_novelty += 0.35
            if dist_from_recent_m is not None and dist_from_recent_m >= 3.2:
                inst_novelty += min(0.35, (dist_from_recent_m - 2.5) * 0.08)
            if unvisited_frontiers >= 2 and not facing_wall:
                inst_novelty += 0.14
            if facing_wall:
                inst_novelty *= 0.4

            alpha = min(0.65, max(0.12, dt / 18.0))
            self._novelty = _clamp01((1.0 - alpha) * self._novelty + alpha * _clamp01(inst_novelty))
            self._stuck_frustration = _clamp01(self._stuck_frustration - 0.015 * dt)
            return self._snapshot_locked()

    def on_move_completed(
        self,
        moved_m: float,
        *,
        blocked: bool = False,
        is_explore: bool = False,
        new_area: bool = False,
    ) -> None:
        dist = max(0.0, float(moved_m))
        with self._lock:
            self._total_walked_m += dist
            self._energy = _clamp01(self._energy - 0.015 * dist - (0.04 if is_explore else 0.0))
            if blocked:
                self._stuck_frustration = _clamp01(self._stuck_frustration + 0.35)
                self._curiosity = _clamp01(self._curiosity - 0.05)
            else:
                self._stuck_frustration = _clamp01(self._stuck_frustration * 0.45)
                if new_area or dist >= 3.5:
                    self._novelty = _clamp01(max(self._novelty, 0.62))
                    self._curiosity = _clamp01(self._curiosity - 0.06)
                else:
                    self._curiosity = _clamp01(self._curiosity - 0.03)

    def on_discovery(self, *, salience: float = 0.72) -> None:
        with self._lock:
            self._novelty = _clamp01(max(self._novelty, salience))
            self._curiosity = _clamp01(self._curiosity - 0.08)
            self._stuck_frustration = _clamp01(self._stuck_frustration * 0.4)

    def on_player_interaction(self, *, greeted: bool = False, now_mono: float | None = None) -> None:
        now = float(now_mono if now_mono is not None else time.monotonic())
        with self._lock:
            if greeted:
                self._last_social_greet_mono = now
                self._social_drive = _clamp01(self._social_drive - 0.20)
            else:
                self._social_drive = _clamp01(max(self._social_drive, 0.72))
            self._energy = _clamp01(self._energy + 0.05)

    def on_user_goal(self) -> None:
        with self._lock:
            self._energy = _clamp01(max(self._energy, 0.58))
            self._social_drive = _clamp01(max(self._social_drive, 0.62))
            self._stuck_frustration = _clamp01(self._stuck_frustration * 0.5)

    def on_rest_pause(self, seconds: float) -> None:
        sec = max(0.0, float(seconds))
        with self._lock:
            self._energy = _clamp01(self._energy + min(0.40, 0.018 * sec))
            self._curiosity = _clamp01(self._curiosity + min(0.12, 0.004 * sec))

    def _derive_mood_locked(self) -> tuple[str, str]:
        if self._stuck_frustration >= 0.55:
            return "cautious", "刚才有点卡墙，想先绕开障碍换个开阔方向"
        if self._social_drive >= 0.68:
            return "sociable", "察觉附近有人，想凑近看看或互动一下"
        if self._energy < 0.36:
            return "relaxed", "刚逛了一段有点累，想找开阔舒服的地方歇会儿看风景"
        if self._novelty >= 0.68 and self._curiosity >= 0.52:
            return "excited", "发现了挺新鲜的区域，兴致很高想多看两眼"
        if self._curiosity >= 0.54:
            return "curious", "好奇心比较高，想去没走过的区域逛逛"
        return "content", "状态平和放松，顺着感觉慢慢散步观察"

    def _snapshot_locked(self) -> dict[str, Any]:
        mood, mood_zh = self._derive_mood_locked()
        return {
            "mood": mood,
            "mood_zh": mood_zh,
            "curiosity": round(self._curiosity, 3),
            "social_drive": round(self._social_drive, 3),
            "energy": round(self._energy, 3),
            "novelty": round(self._novelty, 3),
            "stuck_frustration": round(self._stuck_frustration, 3),
            "last_idle_mode": self._last_idle_mode,
            "total_walked_m": round(self._total_walked_m, 1),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def recommended_idle_interval_s(self, base_interval_s: float) -> float:
        base = max(6.0, float(base_interval_s))
        with self._lock:
            if self._energy < 0.36:
                scale = random.uniform(1.6, 2.3)
            elif self._curiosity >= 0.68 and self._energy >= 0.55:
                scale = random.uniform(0.8, 1.1)
            else:
                scale = random.uniform(1.0, 1.45)
        return round(base * scale, 2)

    def choose_idle_intent(
        self,
        *,
        players: Any = None,
        frontiers: Sequence[Mapping[str, Any]] = (),
        zones: Sequence[Mapping[str, Any]] = (),
        landmarks: Sequence[Mapping[str, Any]] = (),
        scenic_episode: Mapping[str, Any] | None = None,
        facing_wall: bool = False,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        """根据当前内驱力与空间状态动态选择人类节律的自主意图（替代写死文案）。"""
        now = float(now_mono if now_mono is not None else time.monotonic())
        player_list = [p for p in (players or []) if isinstance(p, Mapping)] if isinstance(players, (list, tuple)) else []
        wide_frontiers = [
            f for f in frontiers
            if isinstance(f, Mapping)
            and "NARROW" not in (f.get("tags") or [])
            and "VISITED" not in (f.get("tags") or [])
            and "BLOCKED" not in (f.get("tags") or [])
        ]
        landmark_list = [lm for lm in (landmarks or []) if isinstance(lm, Mapping)]

        with self._lock:
            snap = self._snapshot_locked()
            can_greet = bool(player_list) and self._social_drive >= 0.62 and (now - self._last_social_greet_mono) >= 75.0
            low_energy = self._energy < 0.36 and self._last_idle_mode != "scenic_pause"
            medium_energy = self._energy < 0.48
            high_curiosity = self._curiosity >= 0.45

            if can_greet:
                p0 = player_list[0]
                pname = str(p0.get("name") or p0.get("label") or p0.get("id") or "附近的玩家").strip()
                self._last_idle_mode = "social_greet"
                return {
                    "mode": "social_greet",
                    "intent": (
                        f"自主社交靠近：附近有玩家（{pname}），先平稳走到舒适社交距离（约 1.5~2.2 米，不要贴脸），"
                        "面向对方自然打量或简短打个招呼后 finish。"
                    ),
                    "max_steps": 3,
                    "context_hint": f"drive={snap['mood']} social={snap['social_drive']} target_player={pname}",
                    "recall_target": None,
                    "target_label": pname,
                }

            if low_energy and not facing_wall:
                self._last_idle_mode = "scenic_pause"
                self._energy = _clamp01(self._energy + 0.16)
                return {
                    "mode": "scenic_pause",
                    "intent": (
                        "自主驻足歇息：刚逛了一会儿想安静休息一下，如果当前视野开阔就直接微微转向最舒服的风景方向，"
                        "可做一个放松的小动作或直接 finish(speak=false) 静静欣赏一会儿，不要为了走而乱跑。"
                    ),
                    "max_steps": 2,
                    "context_hint": f"drive=relaxed energy={snap['energy']} pause_and_admire",
                    "recall_target": None,
                    "target_label": "open_scenery",
                }

            if (medium_energy or not wide_frontiers) and scenic_episode:
                place = str(scenic_episode.get("place_label") or scenic_episode.get("summary_zh") or "之前觉得好看的地方")[:32]
                xy = scenic_episode.get("xy_m")
                kf = scenic_episode.get("kf_id")
                recall_target: dict[str, Any] = {}
                if kf is not None:
                    recall_target["kf_id"] = int(kf)
                elif xy:
                    recall_target["x"] = xy[0]
                    recall_target["y"] = xy[1]
                elif place:
                    recall_target["query"] = place
                self._last_idle_mode = "revisit_favorite_view"
                return {
                    "mode": "revisit_favorite_view",
                    "intent": (
                        f"自主重访风景：有点想回「{place}」（{f'xy={xy}' if xy else '已召回记忆画面'}）再看看并稍微歇会儿；"
                        "走到视野开阔的位置停下欣赏，普通移动静默 finish(speak=false)。"
                    ),
                    "max_steps": 3,
                    "context_hint": f"drive={snap['mood']} revisit_episode={scenic_episode.get('ep_id', '')}",
                    "recall_target": recall_target or None,
                    "target_label": place,
                }

            if high_curiosity and landmark_list and (not wide_frontiers or self._last_idle_mode == "explore_unmapped"):
                lm = landmark_list[0]
                lm_label = str(lm.get("label") or lm.get("name") or "地标").strip()
                lm_id = lm.get("entity_id") or lm.get("id")
                self._last_idle_mode = "inspect_landmark"
                return {
                    "mode": "inspect_landmark",
                    "intent": (
                        f"自主查看地标：对「{lm_label}」挺好奇的，结合回忆画面走过去近距离看看（不要贴墙），"
                        "停下前确保面向开阔或正对景物，特别有趣再简短说一句。"
                    ),
                    "max_steps": 3,
                    "context_hint": f"drive={snap['mood']} inspect_landmark={lm_label}",
                    "recall_target": {"entity_id": lm_id, "query": lm_label} if lm_id else {"query": lm_label},
                    "target_label": lm_label,
                }

            if wide_frontiers:
                top_f = wide_frontiers[0]
                fid = str(top_f.get("id") or "F1")
                dur = 18 if self._energy >= 0.60 else 13
                self._last_idle_mode = "explore_unmapped"
                return {
                    "mode": "explore_unmapped",
                    "intent": (
                        f"自主探索新区域：好奇心高，优先用 explore(duration_s={dur}) 平滑连续探索未知空间，"
                        f"或参考已召回画面的开阔前沿 {fid} 走过去看看；停下前绝不面壁，面向开阔房间再 finish(speak=false)。"
                    ),
                    "max_steps": 3,
                    "context_hint": f"drive={snap['mood']} curiosity={snap['curiosity']} frontier={fid}",
                    "recall_target": {"frontier_id": fid},
                    "target_label": fid,
                }

            self._last_idle_mode = "gentle_stroll"
            zone_hint = ""
            recall_z = None
            if zones:
                z0 = zones[0]
                zid = z0.get("id") or z0.get("zone_id")
                if zid:
                    zone_hint = f"（可参考开阔区 {zid}）"
                    recall_z = {"zone_id": str(zid)}
            return {
                "mode": "gentle_stroll",
                "intent": (
                    f"自主散步观察{zone_hint}：认真看当前画面，挑开阔有趣的方向慢慢走一段（未探明时可用 explore(duration_s=14)）；"
                    "驻足前先面向开阔视野再 finish(speak=false)，只有发现特别有趣的景物才简短说一句。"
                ),
                "max_steps": 3,
                "context_hint": f"drive={snap['mood']} energy={snap['energy']}",
                "recall_target": recall_z,
                "target_label": "open_room",
            }

    def format_for_executive(self) -> str:
        s = self.snapshot()
        return (
            f"INTRINSIC_DRIVE: mood={s['mood']} ({s['mood_zh']}), "
            f"curiosity={s['curiosity']:.2f}, energy={s['energy']:.2f}, "
            f"social={s['social_drive']:.2f}, novelty={s['novelty']:.2f}"
        )


class ProactiveSpeechGate:
    """主动发言门控：基于对话占用、冷却、新奇度与去重控制何时主动向 N.E.K.O. 开口。"""

    def __init__(
        self,
        *,
        cooldown_s: float = 55.0,
        min_novelty: float = 0.48,
        dedup_window_s: float = 180.0,
    ) -> None:
        self._lock = threading.RLock()
        self.cooldown_s = max(5.0, float(cooldown_s))
        self.min_novelty = _clamp01(min_novelty)
        self.dedup_window_s = max(30.0, float(dedup_window_s))
        self._last_proactive_mono: float = 0.0
        self._recent_spoken: deque[tuple[float, str]] = deque(maxlen=12)
        self._emitted_count: int = 0
        self._suppressed_count: int = 0
        self._last_decision: str = "init"

    def evaluate(
        self,
        text: str,
        *,
        kind: str,
        goal_source: str,
        novelty: float = 0.5,
        salience: float = 0.5,
        is_conversation_busy: bool = False,
        now_mono: float | None = None,
    ) -> tuple[bool, str]:
        clean = " ".join(str(text or "").split()).strip()
        if not clean:
            return False, "empty"
        now = float(now_mono if now_mono is not None else time.monotonic())
        is_urgent = kind in ("executive_help", "executive_stuck")
        is_explicit_finish = goal_source != "idle_patrol" and kind in ("executive_finished", "executive_step_cap")

        with self._lock:
            # 10 秒内完全相同的求助/播报去重
            for ts_prev, txt_prev in self._recent_spoken:
                if (now - ts_prev) <= 10.0 and txt_prev == clean:
                    self._suppressed_count += 1
                    self._last_decision = "suppressed:instant_dup"
                    return False, "instant_dup"

            if is_urgent or is_explicit_finish:
                self._recent_spoken.append((now, clean))
                self._emitted_count += 1
                self._last_decision = f"emit:{'urgent' if is_urgent else 'explicit_finish'}"
                return True, "urgent" if is_urgent else "explicit_finish"

            # 以下为非显式请求的主动开口（idle_patrol 发言、途中随口 executive_note）
            if is_conversation_busy:
                self._suppressed_count += 1
                self._last_decision = "suppressed:conversation_busy"
                return False, "conversation_busy"

            if self._last_proactive_mono > 0.0 and (now - self._last_proactive_mono) < self.cooldown_s:
                self._suppressed_count += 1
                self._last_decision = "suppressed:cooldown"
                return False, "cooldown"

            for ts_prev, txt_prev in self._recent_spoken:
                if (now - ts_prev) <= self.dedup_window_s and _token_similarity(clean, txt_prev) >= 0.65:
                    self._suppressed_count += 1
                    self._last_decision = "suppressed:duplicate_recent"
                    return False, "duplicate_recent"

            notable_cue = bool(_NOTABLE_SPEECH_RE.search(clean))
            routine_filler = bool(_ROUTINE_SPEECH_RE.search(clean)) and not notable_cue
            eff_score = max(float(novelty), float(salience)) + (0.18 if notable_cue else 0.0) - (0.25 if routine_filler else 0.0)
            if eff_score < self.min_novelty:
                self._suppressed_count += 1
                self._last_decision = f"suppressed:low_novelty({eff_score:.2f})"
                return False, "low_novelty"

            self._last_proactive_mono = now
            self._recent_spoken.append((now, clean))
            self._emitted_count += 1
            self._last_decision = f"emit:proactive({eff_score:.2f})"
            return True, "proactive"

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "emitted": self._emitted_count,
                "suppressed": self._suppressed_count,
                "cooldown_s": self.cooldown_s,
                "min_novelty": self.min_novelty,
                "last_decision": self._last_decision,
            }


__all__ = [
    "IntrinsicDriveEngine",
    "ProactiveSpeechGate",
    "SpatialEpisodeStore",
]
