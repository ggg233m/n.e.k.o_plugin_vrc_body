# -*- coding: utf-8 -*-
r"""G6 离线强 VLM 多帧故事板打标（主力：gpt-6.1-sol / OpenAI 兼容按量 API）。

设计要点
--------
1. 零新增三方依赖：只用标准库 + numpy/PIL，复用 build_g5_dataset.load_dataset_index()
   与 build_g5_dataset_v4.build_pitch_map()。
2. Prompt 缓存最大化：完整指令 + 距离/遮挡/俯仰定义 + JSON Schema 全部放进
   role="system"（字节级恒定），role="user" 只放 6 张 JPEG 与极简帧号/运动摘要，
   吃满缓存读取单价（默认 Y0.04/1M）。
3. 零世界泄露：严格沿用 TRAIN_SIDS / EVAL_SIDS，硬断言两集合世界不交。
4. 断点续传：每条成功立即落盘，重启跳过已完成 clip_id。

用法
----
  # 干跑（不发请求，只切片 + 估费）
  .venv\Scripts\python.exe research/tools/label_g6_vlm.py --dry-run --split both

  # 试标 5 条
  .venv\Scripts\python.exe research/tools/label_g6_vlm.py --split train --limit 5

  # 正式全量
  .venv\Scripts\python.exe research/tools/label_g6_vlm.py --split both --concurrency 8
"""
from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_g5_dataset as B1        # noqa: E402
import build_g5_dataset_v4 as V4     # noqa: E402

OUT_DIR_DEFAULT = ROOT / ".tmp" / "g6_vlm_labels"
TRAIN_SIDS = V4.TRAIN_SIDS
EVAL_SIDS = V4.EVAL_SIDS
EVAL_WORLDS = V4.EVAL_WORLDS

# ---- 故事板几何 ----
CLIP_FRAMES = 6
CLIP_STRIDE = 4          # 原始 0.2s/帧 -> 帧间隔 0.8s，总跨度 4.0s
DT_MAX_S = 0.5           # 相邻帧时间戳最大允许间隔（防断层）
MIN_CLIP_GAP_FRAMES = 15 # 同 session 任意两条故事板起始帧最小间隔（15*0.2s = 3.0s，防重叠刷屏）

# ---- 行为桶配额 ----
BUCKETS = ("approach_walk", "approach_to_stop", "turn_or_avoid", "pitch_or_look")
BUCKET_QUOTA = {
    "approach_walk": 0.55,
    "approach_to_stop": 0.20,
    "turn_or_avoid": 0.15,
    "pitch_or_look": 0.10,
}

# ---- 单价（元 / 1M tokens）----
PRICE_IN = 0.4
PRICE_CACHED = 0.04
PRICE_OUT = 2.0


# ================================================================ .env
def load_dotenv(path=None):
    """极简 KEY=VALUE 解析：忽略注释/空行/引号；系统环境变量优先（由 resolve_config 处理）。"""
    p = Path(path) if path else (ROOT / ".env")
    vals = {}
    if p.exists():
        for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            elif " #" in v:
                v = v.split(" #", 1)[0].rstrip()
            if k:
                vals[k] = v
    return vals


def resolve_config(dotenv_vals=None):
    """环境变量优先于 .env。返回 (base_url, api_key, model)。"""
    dv = load_dotenv() if dotenv_vals is None else dotenv_vals

    def pick(*names, default=""):
        for n in names:
            v = os.environ.get(n)
            if v:
                return v.strip()
        for n in names:
            v = dv.get(n)
            if v:
                return str(v).strip()
        return default

    base = pick("G6_VLM_BASE_URL", "OPENAI_BASE_URL")
    key = pick("G6_VLM_API_KEY", "OPENAI_API_KEY")
    model = pick("G6_VLM_MODEL", default="gpt-6.1-sol")
    return base, key, model


def resolve_reasoning_effort(dotenv=None, default=""):
    """可选思考等级（low/medium/high/xhigh）；环境变量优先于 .env。"""
    dv = dotenv if dotenv is not None else load_dotenv()
    v = os.environ.get("G6_VLM_REASONING_EFFORT")
    if v is not None and v.strip():
        return v.strip()
    v = dv.get("G6_VLM_REASONING_EFFORT")
    if v and str(v).strip():
        return str(v).strip()
    return default


# ================================================================ system prompt（恒定）
SYSTEM_PROMPT = """You are an expert visual annotator for a VRChat first-person embodied agent dataset.

You will receive SIX consecutive frames from ONE continuous gameplay clip, in chronological
order (F1 = earliest, F6 = latest), plus each frame's integer frame index (fi) and a coarse
motion summary. The frames are raw 448x256 RGB screenshots from a first-person head-mounted
view. Your job is to describe, per frame, what is actually visible and where the agent's goal
lies.

## Allowed goal types
Outdoor, terrain, and region-scale targets are FULLY ALLOWED. Never refuse or down-rank a
goal merely because it is a landscape feature. Valid targets include, but are not limited to:
beach, water, sea, lake, ocean, path, trail, road, stairs, steps, doorway, door, gate, tree,
trees, forest, bush, grass, flower, tent, bridge, hallway, corridor, room, house, cabin,
building, wall, sofa, table, chair, bed, shelf, lantern, sign, poster, statue, fountain,
platform, pillar, railing, window, mirror, television, painting, easel, barrel, stall, shrine,
torii, canopy, roof, pier, dock, boat, campfire, kiosk, vending machine.

## Per-frame fields and their exact meaning

- fi: the integer frame index you were given for that frame. Copy it verbatim.
- target_visible: true if the clip's goal target can actually be seen in THIS frame.
- target_h: horizontal position of the target in THIS frame.
  left / center / right = target occupies that third of the image width.
  none = target is not visible in this frame.
- target_v: vertical position of the target in THIS frame.
  high = upper third of the image; level = around the vertical middle;
  low = lower third; none = target is not visible in this frame.
- target_dist: distance from the camera to the target in THIS frame.
  very_close = within about 1.2 m, filling the foreground, immediately reachable so the
  agent could stop right now.
  close = about 1.2 to 3 m away.
  mid = about 3 to 8 m away.
  far = more than 8 m away.
  none = target is not visible in this frame.
- front_blocked: true if the space directly ahead of the camera is physically impassable in
  this frame (a wall, pillar, closed door, cabinet, or a large object filling the center at
  very close range). False if the agent could walk forward.
  Note this is about WALKABILITY of the ground ahead, not about whether the target is hidden.
- open_side: which side of the image offers the most walkable opening in this frame.
  One of left, center, right, none.
- gaze_pitch: the camera's pitch in this frame.
  looking_up = camera tilted upward, seeing ceiling/sky/upper walls.
  level = camera roughly horizontal.
  looking_down = camera tilted downward, seeing floor/ground.
- left_obj: a short concrete noun phrase (1-4 words) for a clearly visible object or terrain
  region in the LEFT third of the image. Empty string if nothing concrete is there.
- center_obj: same, for the CENTER third (straight ahead).
- right_obj: same, for the RIGHT third.
- high_obj: a concrete visible object in the UPPER third of the image. Empty if none.
- low_obj: a concrete visible object in the LOWER third of the image. Empty if none.

Rules for the object fields: use short, concrete, visually verifiable noun phrases. Prefer
specific objects (beige sofa, wooden table, red lantern, stone stairs, calm water, pine trees)
over vague ones. Do not repeat the same phrase across left_obj / center_obj / right_obj when
the image clearly shows different things. Do not invent objects that are not visible.

## Occlusion and visibility (how to decide target_visible)
The target may be fully visible, partially occluded, fully occluded, or simply out of frame.
Use these rules:
- target_visible is TRUE only when you can actually see the target, even if it is only
  partially visible behind something (a railing, a tree trunk, a doorway edge, a piece of
  furniture, foliage, a crowd). A partially occluded target still counts as visible; judge
  target_h / target_v / target_dist from the visible part.
- target_visible is FALSE when the target is fully hidden behind an occluder (a wall, a
  building, a hill, dense foliage, a closed door) or lies outside the camera frame
  (behind the agent, above, below, or beyond the image border).
- Distinguish occlusion from mere absence: if you can see the occluder that plausibly hides
  the target, say so in clip_summary. If nothing in the image could be the target at all,
  treat it as out of frame.
- A partially occluded target does NOT change front_blocked. front_blocked only describes
  whether the GROUND straight ahead is walkable.

## Clip-level fields

- clip_summary: one concise English sentence describing what happens across the six frames.
- valid_goal: true if these frames contain a coherent navigational goal worth training on.
- goal_type: exactly one of approach_object, approach_region, follow_path, avoid_obstacle,
  look_around, arrive_stop, aimless.
- target_name: a short English noun phrase naming the goal target, or an empty string when
  goal_type is aimless.
- natural_objectives: 2 to 3 DIVERSE short high-level commands a human would type as a goal,
  e.g. "go to the campfire", "head to the beach", "follow the path". Do NOT append
  "and stop" unless goal_type is arrive_stop. Do NOT mention pixels, axes, or keys.
  Use an empty list [] when goal_type is aimless or valid_goal is false.

## Consistency requirements
- per_frame MUST contain exactly six objects, one per input frame, in the same order.
- Each per_frame[i].fi MUST equal the frame index given for frame i.
- If target_visible is false, then target_h, target_v, and target_dist MUST all be none.
- If target_visible is true, then target_h, target_v and target_dist MUST NOT be none.
- All enum values must be exactly the lowercase strings listed above.
- Output ONE JSON object and nothing else. No markdown fences, no prose before or after.

## Output JSON Schema
{
  "clip_summary": "string",
  "valid_goal": true,
  "goal_type": "approach_object|approach_region|follow_path|avoid_obstacle|look_around|arrive_stop|aimless",
  "target_name": "string",
  "natural_objectives": ["string", "string"],
  "per_frame": [
    {
      "fi": 0,
      "target_visible": true,
      "target_h": "left|center|right|none",
      "target_v": "high|level|low|none",
      "target_dist": "very_close|close|mid|far|none",
      "front_blocked": false,
      "open_side": "left|center|right|none",
      "gaze_pitch": "looking_up|level|looking_down",
      "left_obj": "string",
      "center_obj": "string",
      "right_obj": "string",
      "high_obj": "string",
      "low_obj": "string"
    }
  ]
}
"""

# ---- 枚举 ----
ENUM_GOAL = ("approach_object", "approach_region", "follow_path", "avoid_obstacle",
             "look_around", "arrive_stop", "aimless")
ENUM_H = ("left", "center", "right", "none")
ENUM_V = ("high", "level", "low", "none")
ENUM_DIST = ("very_close", "close", "mid", "far", "none")
ENUM_SIDE = ("left", "center", "right", "none")
ENUM_PITCH = ("looking_up", "level", "looking_down")
FRAME_KEYS = ("fi", "target_visible", "target_h", "target_v", "target_dist",
              "front_blocked", "open_side", "gaze_pitch",
              "left_obj", "center_obj", "right_obj", "high_obj", "low_obj")
OBJ_KEYS = ("left_obj", "center_obj", "right_obj", "high_obj", "low_obj")


# ================================================================ 响应校验
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def strip_code_fence(text):
    """剥掉 markdown 代码块；没有则原样返回（去首尾空白）。"""
    if not text:
        return ""
    m = _FENCE.search(text)
    if m:
        return m.group(1).strip()
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _norm_obj(v):
    """对象短语规范化：非字符串 -> ""；压空白；截断到 6 词。"""
    if not isinstance(v, str):
        return ""
    s = " ".join(v.split())
    if len(s.split()) > 6:
        s = " ".join(s.split()[:6])
    return s


def validate_storyboard_response(obj, expected_fis):
    """校验并规范化模型输出。

    -> (ok, normalized_obj_or_None, reason)
    合法时返回规范化后的对象（target_visible=False 的帧会把 h/v/dist 统一成 none）。
    """
    if not isinstance(obj, dict):
        return False, None, "not_a_dict"
    for k in ("clip_summary", "valid_goal", "goal_type", "target_name",
              "natural_objectives", "per_frame"):
        if k not in obj:
            return False, None, "missing_key:%s" % k
    gt = obj.get("goal_type")
    if gt not in ENUM_GOAL:
        return False, None, "bad_goal_type:%r" % (gt,)
    raw_objs = obj.get("natural_objectives")
    if not isinstance(raw_objs, list):
        return False, None, "bad_natural_objectives"
    is_aimless = (gt == "aimless") or (not bool(obj.get("valid_goal")))
    if not is_aimless and not raw_objs:
        return False, None, "bad_natural_objectives"
    pf = obj.get("per_frame")
    if not isinstance(pf, list):
        return False, None, "per_frame_not_list"
    if len(pf) != len(expected_fis):
        return False, None, "per_frame_len:%d!=%d" % (len(pf), len(expected_fis))

    out_frames = []
    for i, (fr, want_fi) in enumerate(zip(pf, expected_fis)):
        if not isinstance(fr, dict):
            return False, None, "frame_%d_not_dict" % i
        for k in FRAME_KEYS:
            if k not in fr:
                return False, None, "frame_%d_missing:%s" % (i, k)
        try:
            fi = int(fr["fi"])
        except (TypeError, ValueError):
            return False, None, "frame_%d_bad_fi" % i
        if fi != int(want_fi):
            return False, None, "frame_%d_fi_mismatch:%s!=%s" % (i, fi, want_fi)
        tv = fr.get("target_visible")
        if not isinstance(tv, bool):
            return False, None, "frame_%d_target_visible_not_bool" % i
        h, v, d = fr.get("target_h"), fr.get("target_v"), fr.get("target_dist")
        if h not in ENUM_H:
            return False, None, "frame_%d_bad_h:%r" % (i, h)
        if v not in ENUM_V:
            return False, None, "frame_%d_bad_v:%r" % (i, v)
        if d not in ENUM_DIST:
            return False, None, "frame_%d_bad_dist:%r" % (i, d)
        if fr.get("open_side") not in ENUM_SIDE:
            return False, None, "frame_%d_bad_open_side:%r" % (i, fr.get("open_side"))
        if fr.get("gaze_pitch") not in ENUM_PITCH:
            return False, None, "frame_%d_bad_gaze_pitch:%r" % (i, fr.get("gaze_pitch"))
        fb = fr.get("front_blocked")
        if not isinstance(fb, bool):
            return False, None, "frame_%d_front_blocked_not_bool" % i
        # 可见性一致性：不可见 -> 全部 none
        if not tv:
            h, v, d = "none", "none", "none"
        else:
            if h == "none" or v == "none" or d == "none":
                return False, None, "frame_%d_visible_but_none" % i
        out_frames.append({
            "fi": fi,
            "target_visible": tv,
            "target_h": h,
            "target_v": v,
            "target_dist": d,
            "front_blocked": fb,
            "open_side": fr["open_side"],
            "gaze_pitch": fr["gaze_pitch"],
            "left_obj": _norm_obj(fr.get("left_obj")),
            "center_obj": _norm_obj(fr.get("center_obj")),
            "right_obj": _norm_obj(fr.get("right_obj")),
            "high_obj": _norm_obj(fr.get("high_obj")),
            "low_obj": _norm_obj(fr.get("low_obj")),
        })
    norm = {
        "clip_summary": " ".join(str(obj.get("clip_summary") or "").split()),
        "valid_goal": bool(obj.get("valid_goal")),
        "goal_type": gt,
        "target_name": _norm_obj(obj.get("target_name")),
        "natural_objectives": [" ".join(str(x).split()) for x in obj["natural_objectives"]
                               if str(x).strip()][:3],
        "per_frame": out_frames,
    }
    if (not is_aimless) and (not norm["natural_objectives"]):
        return False, None, "empty_natural_objectives"
    return True, norm, None


# ================================================================ 零泄漏世界划分
def assert_no_world_leak(train_worlds, eval_worlds):
    inter = set(train_worlds) & set(eval_worlds)
    if inter:
        raise AssertionError("世界泄露: %s" % sorted(inter))
    return True


def split_worlds(idx):
    """-> (train_worlds, eval_worlds)，并硬断言不交。"""
    tw = {idx[s]["world"] for s in TRAIN_SIDS if s in idx}
    ew = {idx[s]["world"] for s in EVAL_SIDS if s in idx}
    assert_no_world_leak(tw, ew)
    if ew - set(EVAL_WORLDS):
        raise AssertionError("eval 出现非留出世界: %s" % sorted(ew - set(EVAL_WORLDS)))
    return tw, ew


# ================================================================ 运动特征与行为分桶
def _clip_motion(idx, sid, fis):
    """-> dict(forward=[...], omega=[...], pitch=[...], dpitch=[...], dt=[...])"""
    lab = idx[sid]["lab"]
    obs = idx[sid].get("obs") or {}
    fwd, omg, ts = [], [], []
    for fi in fis:
        rec = lab.get(int(fi))
        if rec is None:
            fwd.append(0.0); omg.append(0.0)
        else:
            a = np.asarray(rec["act"], float)
            fwd.append(float(np.mean(a[:, 1])))
            omg.append(float(np.mean(np.abs(a[:, 2]))))
        ts.append(float(obs.get(int(fi), 0.0)))
    return dict(forward=fwd, omega=omg, ts=ts)


# 阈值按 8 训练世界实测分位数标定（2026-12-15）：
#   fwd_mean   p25=0.20 p50=0.68 p75=1.50
#   omega_mean p25=0.23 p50=0.51 p75=0.80
#   dpitch_max p50=8.40 p75=17.84 p90=34.13
# 早期版本用 dpitch>8 / omega>0.35 会把 70% 片段误判成 pitch_or_look。
FWD_MOVE = 0.25          # 认为"在前进"的均值阈值
TURN_BIG = 0.80          # omega 均值 p75：明显转向
DPITCH_BIG = 18.0        # p75：真实明显抬头/低头


def classify_bucket(fwd, omg, pitches):
    """按运动特征把故事板分到 4 类之一（发呆片段会被判 None 丢弃）。

    优先级：pitch_or_look（纯看/大俯仰）> approach_to_stop > turn_or_avoid >
    approach_walk。判定按"主导特征"，避免大俯仰吞掉所有走路片段。
    """
    n = len(fwd)
    f = np.asarray(fwd, float)
    o = np.asarray(omg, float)
    p = np.asarray([x if x is not None else 0.0 for x in pitches], float)
    moving = f > FWD_MOVE
    n_move = int(moving.sum())
    o_mean = float(o.mean())
    dpitch = float(np.max(np.abs(np.diff(p)))) if n > 1 else 0.0

    # 1) 俯仰主导：明显抬头/低头，且不是在持续快走
    if dpitch > DPITCH_BIG and n_move <= 3:
        return "pitch_or_look"
    # 2) 原地大角转头（几乎不走但一直在转）
    if n_move <= 1 and o_mean > TURN_BIG:
        return "pitch_or_look"
    # 3) 前段前进、末 1~2 帧减速停下（真实到达）
    if n_move >= 3 and bool(moving[:n - 2].sum() >= 3) \
            and (not bool(moving[-1])) and (not bool(moving[-2])):
        return "approach_to_stop"
    # 4) 明显转向（边走边拐或绕障）
    if o_mean > TURN_BIG and n_move >= 2:
        return "turn_or_avoid"
    # 5) 持续前进
    if n_move >= 4:
        return "approach_walk"
    # 6) 兜底：有明显俯仰变化仍归看
    if dpitch > DPITCH_BIG:
        return "pitch_or_look"
    return None


def _spread_order(items):
    """按二等分扩散序重排已按时间排序的列表：任意前 k 项都均匀覆盖整段时间轴，避免扎堆开头。"""
    n = len(items)
    if n <= 2:
        return list(items)
    out = []
    # BFS 区间中点展开，确定性且对任意前缀 k 都是准均匀网格
    queue = [(0, n - 1)]
    seen = set()
    while queue:
        lo, hi = queue.pop(0)
        if lo > hi:
            continue
        mid = (lo + hi) // 2
        if mid not in seen:
            seen.add(mid)
            out.append(items[mid])
        if lo <= mid - 1:
            queue.append((lo, mid - 1))
        if mid + 1 <= hi:
            queue.append((mid + 1, hi))
    return out


def extract_storyboard_clips(idx, pitch_map, sids, n_target, seed=0,
                             clip_frames=CLIP_FRAMES, stride=CLIP_STRIDE,
                             dt_max=DT_MAX_S, min_gap_frames=MIN_CLIP_GAP_FRAMES):
    """零泄漏多帧故事板切片器：全时间轴均匀覆盖 + 最小间隔去重叠 + 4 类行为配额 + 世界 round-robin。"""
    _ = random.Random(seed)
    pools = defaultdict(list)          # bucket -> [clip]
    dropped = Counter()

    for sid in sids:
        if sid not in idx:
            continue
        frames = sorted(idx[sid]["frames"])
        pos_of = {fi: i for i, fi in enumerate(frames)}
        step = (clip_frames - 1) * stride
        for i, fi0 in enumerate(frames):
            if i + step >= len(frames):
                break
            fis = [frames[i + k * stride] for k in range(clip_frames)]
            if any(f not in pos_of for f in fis):
                continue
            m = _clip_motion(idx, sid, fis)
            # ⚠️ dt_max 校验的是**原始相邻帧**（0.2s/帧）有无断层，
            # 不是 stride 后的 0.8s 间隔（那必然 > 0.5）。
            raw_ts = [float((idx[sid].get("obs") or {}).get(int(f), 0.0))
                      for f in frames[i:i + step + 1]]
            if any(raw_ts[k + 1] - raw_ts[k] > dt_max
                   for k in range(len(raw_ts) - 1)):
                dropped["dt_gap"] += 1
                continue
            pitches = [pitch_map.get((sid, int(f))) for f in fis]
            if all(x is None for x in pitches):
                pitches = [None] * clip_frames
            b = classify_bucket(m["forward"], m["omega"], pitches)
            if b is None:
                dropped["idle"] += 1
                continue
            pools[b].append(dict(
                sid=sid, world=idx[sid]["world"], fis=[int(x) for x in fis],
                bucket=b, forward=[round(x, 4) for x in m["forward"]],
                omega=[round(x, 4) for x in m["omega"]],
                pitch=[None if x is None else round(float(x), 2) for x in pitches],
            ))

    # 按配额分配每桶条数
    want = {b: int(round(n_target * BUCKET_QUOTA[b])) for b in BUCKETS}
    diff = n_target - sum(want.values())
    if diff:
        want["approach_walk"] += diff

    # 稀缺桶优先占位，避免高频 approach_walk 占掉跨桶间隔槽位
    pick_order = ("pitch_or_look", "turn_or_avoid", "approach_to_stop", "approach_walk")
    used_starts = defaultdict(list)    # sid -> [fi0]（跨桶共享最小间隔防重叠）
    picked_by_bucket = defaultdict(list)

    def _far_enough(sid, fi0, gap):
        return all(abs(fi0 - u) >= gap for u in used_starts[sid])

    for b in pick_order:
        cand = pools.get(b) or []
        if not cand or want[b] <= 0:
            continue
        # 按世界分组 -> 按时间排序 -> 二等分扩散序（覆盖整段 0..8 分钟，不扎堆开头）
        by_world = defaultdict(list)
        for c in cand:
            by_world[c["world"]].append(c)
        for w in by_world:
            by_world[w].sort(key=lambda c: (c["sid"], c["fis"][0]))
            by_world[w] = _spread_order(by_world[w])
        worlds = sorted(by_world)
        out = []
        # 优先严格满足 min_gap_frames；若小池凑不满，再逐步放宽到 half / 1
        gaps = [int(min_gap_frames)]
        if int(min_gap_frames) > 4:
            gaps.append(max(4, int(min_gap_frames) // 2))
        if gaps[-1] > 1:
            gaps.append(1)
        for gap in gaps:
            if len(out) >= want[b]:
                break
            cursors = {w: 0 for w in worlds}
            stalled = 0
            k = 0
            while len(out) < want[b] and worlds and stalled < len(worlds):
                w = worlds[k % len(worlds)]
                k += 1
                lst = by_world[w]
                pos = cursors[w]
                found = None
                while pos < len(lst):
                    c = lst[pos]
                    pos += 1
                    if _far_enough(c["sid"], c["fis"][0], gap):
                        found = c
                        break
                cursors[w] = pos
                if found is not None:
                    used_starts[found["sid"]].append(found["fis"][0])
                    out.append(found)
                    stalled = 0
                else:
                    stalled += 1
        picked_by_bucket[b] = out

    # 跨世界 + 跨桶交错排布输出，使 --limit 5 试标也能天然覆盖多世界与多行为桶
    uniq = []
    seen = set()
    # 按 (world, bucket) 轮询交错
    buckets_nonempty = [b for b in BUCKETS if picked_by_bucket[b]]
    b_idx = {b: 0 for b in buckets_nonempty}
    while len(uniq) < sum(len(picked_by_bucket[b]) for b in buckets_nonempty):
        progressed = False
        for b in buckets_nonempty:
            i = b_idx[b]
            if i < len(picked_by_bucket[b]):
                c = picked_by_bucket[b][i]
                b_idx[b] = i + 1
                key = (c["sid"], c["fis"][0])
                if key not in seen:
                    seen.add(key)
                    uniq.append(c)
                progressed = True
        if not progressed:
            break

    # 计算实际最小间隔统计，便于 manifest 审计
    min_gaps = {}
    by_sid_fi = defaultdict(list)
    for c in uniq:
        by_sid_fi[c["sid"]].append(c["fis"][0])
    for sid, fis0 in by_sid_fi.items():
        s = sorted(fis0)
        if len(s) >= 2:
            min_gaps[sid] = int(min(s[j + 1] - s[j] for j in range(len(s) - 1)))

    for i, c in enumerate(uniq):
        c["clip_id"] = "%s_%d" % (c["sid"], c["fis"][0])
    return uniq, dict(pools={b: len(pools.get(b) or []) for b in BUCKETS},
                      dropped=dict(dropped), want=want,
                      min_gap_frames=int(min_gap_frames),
                      actual_min_gap_by_sid=min_gaps)


# ================================================================ 图像与请求体
def encode_image_b64(path, quality=88):
    """448x256 JPEG -> base64（保持原分辨率，不缩放）。"""
    from PIL import Image
    with Image.open(path) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_user_content(clip, idx, quality=88, image_detail="auto"):
    """user 轮：仅 6 张图 + 极简帧号/粗运动摘要（绝不给旧伪地标；直拼图路径免 O(N) 扫描）。"""
    parts = []
    motion = []
    clip_imgs = clip.get("imgs")
    for i, fi in enumerate(clip["fis"]):
        img_p = (Path(clip_imgs[i]) if clip_imgs and i < len(clip_imgs)
                 else B1.DS / clip["sid"] / "images" / ("%06d_L.jpg" % int(fi)))
        if not img_p.exists():
            raise FileNotFoundError("帧图片不存在: %s fi=%d (%s)" % (clip["sid"], fi, img_p))
        b64 = encode_image_b64(img_p, quality=quality)
        parts.append({"type": "image_url",
                      "image_url": {"url": "data:image/jpeg;base64," + b64,
                                    "detail": image_detail}})
        motion.append("F%d fi=%d fwd=%.2f turn=%.2f" % (
            i + 1, fi, clip["forward"][i], clip["omega"][i]))
    text = ("Frames (chronological): " + "; ".join(motion) +
            ". Annotate these six frames per the system instructions.")
    parts.append({"type": "text", "text": text})
    return parts


def build_request_body(model, user_content, use_response_format=True,
                       max_tokens=1600, temperature=0.0, reasoning_effort=None):
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": int(max_tokens),
    }
    if temperature is not None:
        body["temperature"] = float(temperature)
    if use_response_format:
        body["response_format"] = {"type": "json_object"}
    eff = (reasoning_effort or "").strip()
    if eff and eff.lower() != "none":
        body["reasoning_effort"] = eff
    return body


class RetryableError(Exception):
    def __init__(self, kind, status=None, detail=""):
        super().__init__("%s:%s:%s" % (kind, status, detail))
        self.kind = kind
        self.status = status
        self.detail = detail


def _post_json(url, body, api_key, timeout=90):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as r:
            return json.loads(r.read().decode("utf-8", "replace")), None
    except urllib.error.HTTPError as e:
        raw = ""
        try:
            raw = e.read().decode("utf-8", "replace")[:400]
        except Exception:  # noqa: BLE001
            pass
        if e.code == 429:
            raise RetryableError("429", e.code, raw)
        if 500 <= e.code < 600:
            raise RetryableError("5xx", e.code, raw)
        # 400：可能是 response_format 不支持，由调用方判断
        err = RetryableError("http%d" % e.code, e.code, raw)
        err.body_text = raw
        raise err
    except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
        raise RetryableError("net", None, ("%s:%s" % (type(e).__name__, e))[:200])
    except TimeoutError as e:
        raise RetryableError("timeout", None, str(e)[:200])


def _looks_like_unsupported_response_format(err):
    """400 且提示 response_format/json_object/unsupported -> 判定为不支持。"""
    txt = (getattr(err, "body_text", "") or "") + " " + (err.detail or "")
    low = txt.lower()
    return err.status == 400 and any(
        k in low for k in ("response_format", "json_object", "unsupported",
                           "not supported", "invalid_request"))


def call_vlm(base_url, api_key, model, user_content, *, timeout=90,
             max_retries=4, use_response_format=True, max_tokens=1600,
             temperature=0.0, reasoning_effort=None, sleep=time.sleep):
    """带指数退避的请求；400 response_format 不支持时自动回退重试。

    -> (content_text, usage_dict, used_response_format)
    """
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"
    rf = bool(use_response_format)
    last = None
    for attempt in range(int(max_retries) + 1):
        body = build_request_body(model, user_content, use_response_format=rf,
                                  max_tokens=max_tokens, temperature=temperature,
                                  reasoning_effort=reasoning_effort)
        try:
            resp, _ = _post_json(url, body, api_key, timeout=timeout)
        except RetryableError as e:
            if e.kind.startswith("http") and e.status == 400 and rf \
                    and _looks_like_unsupported_response_format(e):
                rf = False          # 回退：不带 response_format 再来
                last = e
                continue
            last = e
            if attempt >= int(max_retries):
                break
            sleep(min(30.0, 2.0 ** attempt))
            continue
        try:
            choice = (resp.get("choices") or [])[0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            last = RetryableError("malformed", None, str(resp)[:200])
            if attempt >= int(max_retries):
                break
            sleep(min(30.0, 2.0 ** attempt))
            continue
        usage = resp.get("usage") or {}
        return content, usage, rf
    raise last if last is not None else RetryableError("unknown")


def parse_and_validate(content, expected_fis):
    """剥 fence -> JSON -> 校验。-> (ok, obj, reason)"""
    txt = strip_code_fence(content)
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError as e:
        return False, None, "json_decode:%s" % str(e)[:120]
    return validate_storyboard_response(obj, expected_fis)


# ================================================================ 统计与费用
class Stats:
    """线程安全的 token/费用累计器。"""

    def __init__(self, price_in=PRICE_IN, price_cached=PRICE_CACHED, price_out=PRICE_OUT):
        self._lock = threading.Lock()
        self.price_in = float(price_in)
        self.price_cached = float(price_cached)
        self.price_out = float(price_out)
        self.done = 0
        self.failed = 0
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.completion_tokens = 0
        self.retries = 0

    def add(self, usage):
        u = usage or {}
        pt = int(u.get("prompt_tokens") or 0)
        ct = int(u.get("completion_tokens") or 0)
        cached = 0
        det = u.get("prompt_tokens_details") or {}
        if isinstance(det, dict):
            cached = int(det.get("cached_tokens") or 0)
        if not cached:
            cached = int(u.get("cached_tokens") or 0)
        cached = max(0, min(cached, pt))
        with self._lock:
            self.done += 1
            self.prompt_tokens += pt
            self.cached_tokens += cached
            self.completion_tokens += ct
        return self.snapshot()

    def add_failure(self):
        with self._lock:
            self.failed += 1

    def add_retry(self):
        with self._lock:
            self.retries += 1

    def cost(self):
        """-> (total_yuan, input_yuan, cached_yuan, output_yuan)"""
        with self._lock:
            uncached = max(0, self.prompt_tokens - self.cached_tokens)
            cin = uncached / 1e6 * self.price_in
            ccached = self.cached_tokens / 1e6 * self.price_cached
            cout = self.completion_tokens / 1e6 * self.price_out
        return cin + ccached + cout, cin, ccached, cout

    def snapshot(self):
        total, cin, cc, co = self.cost()
        with self._lock:
            return dict(done=self.done, failed=self.failed,
                        prompt_tokens=self.prompt_tokens,
                        cached_tokens=self.cached_tokens,
                        completion_tokens=self.completion_tokens,
                        retries=self.retries,
                        cost_yuan=round(total, 6),
                        cost_input_yuan=round(cin, 6),
                        cost_cached_yuan=round(cc, 6),
                        cost_output_yuan=round(co, 6))


def _fmt_stats(st, total):
    return ("%d/%d  in=%d cached=%d out=%d  Y%.4f  fail=%d retry=%d"
            % (st["done"], total, st["prompt_tokens"], st["cached_tokens"],
               st["completion_tokens"], st["cost_yuan"], st["failed"], st["retries"]))


# ================================================================ 断点续传
def load_done_ids(path):
    """读已有 storyboards jsonl 里成功的 clip_id。"""
    p = Path(path)
    done = set()
    if not p.exists():
        return done
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("clip_id") and r.get("ok", True):
            done.add(r["clip_id"])
    return done


class JsonlWriter:
    """线程安全追加写；每条写完立刻 flush。"""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = self.path.open("a", encoding="utf-8")

    def write(self, obj):
        line = json.dumps(obj, ensure_ascii=False)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self):
        with self._lock:
            try:
                self._fh.close()
            except Exception:  # noqa: BLE001
                pass


# ================================================================ token / 费用预估
def estimate_tokens(clip, idx, quality=88):
    """干跑用的粗略预估：system ~ N tokens，图片按 detail 计，输出按经验值。"""
    sys_tok = max(1, len(SYSTEM_PROMPT) // 4)
    # 448x256 detail=auto 约 200~260 tokens/图（按 ~230 估）
    img_tok = 230 * len(clip["fis"])
    user_tok = 60
    prompt = sys_tok + img_tok + user_tok
    # 6 帧 x 13 字段 + clip 级 -> 约 700~900 tokens
    completion = 820
    return dict(prompt_tokens=prompt, completion_tokens=completion,
                cached_tokens=sys_tok)   # system 前缀可被缓存


def estimate_cost(est_list, price_in=PRICE_IN, price_cached=PRICE_CACHED, price_out=PRICE_OUT):
    tp = sum(e["prompt_tokens"] for e in est_list)
    tc = sum(e["cached_tokens"] for e in est_list)
    to = sum(e["completion_tokens"] for e in est_list)
    cin = (tp - tc) / 1e6 * price_in
    cc = tc / 1e6 * price_cached
    co = to / 1e6 * price_out
    return dict(prompt_tokens=tp, cached_tokens=tc, completion_tokens=to,
                cost_yuan=round(cin + cc + co, 6))


# ================================================================ 单条任务
def label_one(clip, idx, base_url, api_key, model, *, timeout=90, max_retries=4,
              image_quality=88, image_detail="auto", max_tokens=1600,
              temperature=0.0, reasoning_effort=None, stats=None, sleep=time.sleep,
              content_builder=None):
    """标注一条故事板 -> result dict。

    content_builder 可注入（单测用假图，避免依赖真实录屏）。
    """
    fis = clip["fis"]
    if content_builder is not None:
        content = content_builder(clip)
    else:
        content = build_user_content(clip, idx, quality=image_quality,
                                     image_detail=image_detail)
    last_reason = None
    rf_used = True
    # ⚠️ response_format 回退必须在本函数内跨 attempt 记忆：一旦服务端证明不支持，
    # 后续重试一律不再带它。否则每次重试都从 True 开始，回退逻辑永远走不到
    # （2026-12-15 审计实测：max_retries=0 时 5 次请求全带 response_format 全 400）。
    rf_supported = True
    for attempt in range(int(max_retries) + 1):
        try:
            raw, usage, rf_used = call_vlm(
                base_url, api_key, model, content, timeout=timeout,
                max_retries=0, use_response_format=rf_supported,
                max_tokens=max_tokens,
                temperature=temperature, reasoning_effort=reasoning_effort,
                sleep=sleep)
            if rf_used is False:
                rf_supported = False       # 本次发生了回退，记住
        except RetryableError as e:
            last_reason = "%s:%s" % (e.kind, (e.detail or "")[:120])
            # 服务端明确说 response_format 不支持 -> 关掉它再重试
            if rf_supported and _looks_like_unsupported_response_format(e):
                rf_supported = False
            if attempt >= int(max_retries):
                return dict(clip_id=clip["clip_id"], ok=False, reason=last_reason,
                            attempts=attempt + 1)
            if stats is not None:
                stats.add_retry()
            sleep(min(30.0, 2.0 ** attempt))
            continue
        ok, obj, why = parse_and_validate(raw, fis)
        if ok:
            if stats is not None:
                stats.add(usage)
            return dict(clip_id=clip["clip_id"], ok=True, sid=clip["sid"],
                        world=clip["world"], bucket=clip["bucket"], fis=fis,
                        label=obj, usage=usage or {},
                        response_format=rf_used, attempts=attempt + 1)
        last_reason = "validate:%s" % why
        if attempt >= int(max_retries):
            break
        if stats is not None:
            stats.add_retry()
        sleep(min(30.0, 2.0 ** attempt))
    return dict(clip_id=clip["clip_id"], ok=False, reason=last_reason,
                attempts=int(max_retries) + 1)


# ================================================================ 主流程
def _dist(counter_like, key="world"):
    return dict(sorted(Counter(counter_like).items()))


def run_split(split, clips, idx, args, stats, manifest_extra):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sb_path = out_dir / ("storyboards_%s.jsonl" % split)
    err_path = out_dir / ("errors_%s.jsonl" % split)

    done_ids = set() if args.no_resume else load_done_ids(sb_path)
    todo = [c for c in clips if c["clip_id"] not in done_ids]
    if args.limit and args.limit > 0:
        todo = todo[:int(args.limit)]

    print("[%s] clips=%d  already_done=%d  todo=%d"
          % (split, len(clips), len(done_ids), len(todo)), flush=True)

    if args.dry_run:
        est = [estimate_tokens(c, idx) for c in todo]
        agg = estimate_cost(est, args.price_in, args.price_cached, args.price_out)
        print("[%s] DRY-RUN 预估: prompt=%d cached=%d completion=%d  Y%.4f"
              % (split, agg["prompt_tokens"], agg["cached_tokens"],
                 agg["completion_tokens"], agg["cost_yuan"]), flush=True)
        return dict(split=split, n_clips=len(clips), n_done=len(done_ids),
                    n_todo=len(todo), estimate=agg, dry_run=True)

    if not todo:
        return dict(split=split, n_clips=len(clips), n_done=len(done_ids),
                    n_todo=0, dry_run=False)

    writer = JsonlWriter(sb_path)
    ewriter = JsonlWriter(err_path)
    total = len(todo)
    # stats 是跨 split 全局累计的，不能直接当本 split 的分母（否则 eval 会显示 15/6）。
    # 记本 split 起点快照，进度用差值。
    _base = stats.snapshot()
    _base_done = int(_base["done"])
    _base_failed = int(_base["failed"])
    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as ex:
            futs = {ex.submit(
                label_one, c, idx, args.base_url, args.api_key, args.model,
                timeout=args.timeout, max_retries=args.max_retries,
                image_quality=args.image_quality, image_detail=args.image_detail,
                max_tokens=args.max_tokens, temperature=args.temperature,
                reasoning_effort=getattr(args, "reasoning_effort", None),
                stats=stats): c for c in todo}
            for fut in as_completed(futs):
                c = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:  # noqa: BLE001
                    res = dict(clip_id=c["clip_id"], ok=False,
                               reason="exc:%s:%s" % (type(exc).__name__, str(exc)[:120]))
                if res.get("ok"):
                    writer.write(res)
                else:
                    stats.add_failure()
                    ewriter.write(res)
                _snap = stats.snapshot()
                _local = ((int(_snap["done"]) - _base_done)
                          + (int(_snap["failed"]) - _base_failed))
                if _local % 5 == 0 or _local == total:
                    print("  [%s] %d/%d  in=%d cached=%d out=%d  Y%.4f  fail=%d retry=%d  %.0fs"
                          % (split, _local, total, _snap["prompt_tokens"],
                             _snap["cached_tokens"], _snap["completion_tokens"],
                             _snap["cost_yuan"], _snap["failed"],
                             _snap["retries"], time.time() - t0), flush=True)
    finally:
        writer.close()
        ewriter.close()

    return dict(split=split, n_clips=len(clips), n_done=len(done_ids),
                n_todo=total, dry_run=False,
                elapsed_s=round(time.time() - t0, 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description="G6 离线 VLM 故事板打标")
    ap.add_argument("--split", default="both", choices=["train", "eval", "both"])
    ap.add_argument("--n-train", type=int, default=450)
    ap.add_argument("--n-eval", type=int, default=80)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--image-quality", type=int, default=88)
    ap.add_argument("--image-detail", default="auto",
                    choices=["auto", "low", "high"])
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default=None,
                    help="思考等级（low/medium/high/xhigh/none；默认读 G6_VLM_REASONING_EFFORT 或 high）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--price-in", type=float, default=PRICE_IN)
    ap.add_argument("--price-cached", type=float, default=PRICE_CACHED)
    ap.add_argument("--price-out", type=float, default=PRICE_OUT)
    args = ap.parse_args(argv)

    base, key, model = resolve_config()
    args.base_url = (args.base_url or base or "").rstrip("/")
    args.api_key = key
    args.model = args.model or model
    if args.reasoning_effort is None:
        args.reasoning_effort = resolve_reasoning_effort(default="high")
    if not args.dry_run and not args.base_url:
        raise SystemExit("缺少 base_url：请在 .env 设 G6_VLM_BASE_URL（或 --base-url）")
    if not args.dry_run and not args.api_key:
        raise SystemExit("缺少 api_key：请在 .env 设 G6_VLM_API_KEY（或环境变量）")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[load] dataset index ...", flush=True)
    idx = B1.load_dataset_index()
    tw, ew = split_worlds(idx)
    print("[worlds] train=%d %s" % (len(tw), sorted(tw)), flush=True)
    print("[worlds] eval=%d %s" % (len(ew), sorted(ew)), flush=True)

    print("[load] pitch map ...", flush=True)
    cache = {}
    pitch_map = V4.build_pitch_map(list(TRAIN_SIDS) + list(EVAL_SIDS), idx,
                                   streams_cache=cache)

    manifests = {}
    all_clips = {}
    for split, sids, n in (("train", TRAIN_SIDS, args.n_train),
                           ("eval", EVAL_SIDS, args.n_eval)):
        if args.split not in (split, "both"):
            continue
        clips, meta = extract_storyboard_clips(idx, pitch_map, list(sids), n,
                                               seed=args.seed)
        # 零泄漏：本 split 的世界必须只在对应侧
        cw = {c["world"] for c in clips}
        if split == "train":
            assert_no_world_leak(cw, ew)
        else:
            if cw - set(EVAL_WORLDS):
                raise AssertionError("eval 故事板出现非留出世界: %s" % sorted(cw - set(EVAL_WORLDS)))
        manifests[split] = dict(
            split=split, n_target=n, n_clips=len(clips),
            worlds=dict(sorted(Counter(c["world"] for c in clips).items())),
            buckets=dict(sorted(Counter(c["bucket"] for c in clips).items())),
            pool_sizes=meta["pools"], want=meta["want"], dropped=meta["dropped"],
            min_gap_frames=meta.get("min_gap_frames"),
            actual_min_gap_by_sid=meta.get("actual_min_gap_by_sid"),
            clip_frames=CLIP_FRAMES, stride=CLIP_STRIDE,
            frame_gap_s=round(CLIP_STRIDE * 0.2, 2),
            span_s=round((CLIP_FRAMES - 1) * CLIP_STRIDE * 0.2, 2),
            dt_max_s=DT_MAX_S)
        all_clips[split] = clips
        print("[%s] clips=%d worlds=%s buckets=%s"
              % (split, len(clips), manifests[split]["worlds"],
                 manifests[split]["buckets"]), flush=True)

    mpath = out_dir / "clips_manifest.json"
    mpath.write_text(json.dumps(dict(
        splits=manifests,
        train_sids=list(TRAIN_SIDS), eval_sids=list(EVAL_SIDS),
        eval_worlds=sorted(EVAL_WORLDS),
        leak_assert="train_worlds n eval_worlds == empty (passed)",
    ), ensure_ascii=False, indent=1), encoding="utf-8")
    print("[manifest] -> %s" % mpath, flush=True)

    stats = Stats(args.price_in, args.price_cached, args.price_out)
    results = []
    for split, clips in all_clips.items():
        results.append(run_split(split, clips, idx, args, stats, manifests[split]))

    snap = stats.snapshot()
    summary = dict(
        splits=manifests, runs=results, stats=snap,
        model=args.model, base_url=args.base_url,
        prices=dict(input=args.price_in, cached=args.price_cached, output=args.price_out),
        dry_run=bool(args.dry_run),
        finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    spath = out_dir / "summary.json"
    spath.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[summary] -> %s" % spath, flush=True)
    print("[final] %s" % _fmt_stats(snap, snap["done"] + snap["failed"]), flush=True)
    return summary


if __name__ == "__main__":
    main()