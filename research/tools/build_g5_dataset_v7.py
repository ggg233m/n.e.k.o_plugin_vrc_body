# -*- coding: utf-8 -*-
r"""G5-v7 数据构建（2026-12-15 审计修复版）：400ms 真实节拍 + 同图双目标对比接地 + 决策短思考 + 通用空间 VQA。

根治 v6 的 6 个核心问题（并在 2026-12-15 独立审计后彻底修掉 6 个初版 P0 缺陷）：
  1. VQA 退化复读可通行百分比 -> 70% 通用空间 VQA（物体/方位/负样本/通堵/远近）+ 30% 可通行性
     - 磁盘严格存**原文不预 swap**（与 g5_train.py 在线单次 swap_left_right 严格对齐，杜绝双翻）
     - where_neg 严格抽自**其他世界**且与当前画面零词重叠的真实不存在物体
     - 总量控制在 ~1060 行（~13.5%），杜绝 7900 行刷屏淹没动作
  2. GOTO 到达后不停 -> 「到达自停」子池（NOOP）使用 PACK / vision 真实地标名
  3. GOTO 不听提示词/思考行动脱钩 -> 同图双目标对比（左物体->左转 vs 右物体->右转），去重 LOOK_AT
  4. 真正 400ms 口径（不是把 200ms 重映射）：
     - hist_imgs 按 stride=2（间隔 400ms，5 帧 = 2.0s 记忆）
     - hist_acts 全部用 encode_action_v7 重编（100% ∈ {-265,-90,0,90,265} + 真实 0..6 步 W）
     - dyaw 从 act[:4] 积分并用 encode_x5_v7；dpitch 用 0.4s 差并用 encode_y5_v7
  5. 全行走技能贴墙/急转松 W（GOTO/FOLLOW_PATH/EXPLORE 合并 ~520 行 ≈ 8%），杜绝 open_side=center 的 X=0 错配
  6. 8~16 词因果决策短思考，取消 think_on_zerohist_only；6~8 种自然英文目标改写

产出：.tmp/g5_dataset_v7/
  g5_train_v7_clean.jsonl / g5_eval_v7_clean.jsonl /
  vqa_train_v7.jsonl / vqa_eval_v7.jsonl / manifest.json
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_g5_dataset as B1        # noqa: E402
import build_g5_dataset_v2 as B2     # noqa: E402
import build_g5_dataset_v3 as B3     # noqa: E402
import build_g5_dataset_v4 as V4     # noqa: E402
import g5_protocol as G5             # noqa: E402

V1 = ROOT / ".tmp" / "g5_dataset_v1"
V5 = ROOT / ".tmp" / "g5_dataset_v5"
OUT = ROOT / ".tmp" / "g5_dataset_v7"
EVAL_WORLDS = V4.EVAL_WORLDS
TRAIN_SIDS = V4.TRAIN_SIDS
EVAL_SIDS = V4.EVAL_SIDS
REC = V4.REC

CADENCE_MS = 400
HIST_STRIDE = G5.V7_HIST_STRIDE
N_HISTORY = 5

# ---- 规模目标（总量 ~6800 动作 + ~1060 VQA ≈ 7860 行/ep，A770 约 2h/ep）----
DUAL_GOTO_LR_FRAMES = 340       # 同图双目标 GOTO 左+右对比帧 -> 340*2*2 = 1360 行
DUAL_GOTO_CENTER_FRAMES = 120   # 同图双目标 GOTO 正前直行 -> 240 行
DUAL_LOOK_LR_FRAMES = 120       # 同图双目标 LOOK_AT 左+右对比 -> 120*2*2 = 480 行（0% W）
DUAL_LOOK_CENTER_FRAMES = 80    # 同图双目标 LOOK_AT 正前静止 -> 160 行（NOOP）
GOTO_ARRIVE_UNIQUE = 170        # 到达自停 -> 340 行（NOOP）
GOTO_SCAN_UNIQUE = 140          # 视野外扫视 -> 280 行（W=0, ±265, keep_history）
BLOCKED_TRAJ_PER_SKILL = 50     # 真实 400ms W->0 急转松 W，3 技能各 50 唯一 -> 各 100 行
FP_WALK_UNIQUE = 550            # FOLLOW_PATH 400ms 正常走 -> 1100 行
FP_TURNEXIT_UNIQUE = 120        # FOLLOW_PATH 转弯回正 -> 240 行
PR_UP_UNIQUE, PR_DN_UNIQUE = 180, 150   # 400ms PITCH_RECOVERY -> 660 行
PB_UNIQUE = 340                 # 400ms PASS_BY -> 680 行
STOP_UNIQUE = 220               # STOP -> 440 行
EX_UNIQUE = 140                 # EXPLORE 正常走 -> 280 行

has_w = V4.has_w
pitch_ok = V4.pitch_ok
is_generic_landmark = V4.is_generic_landmark


def x5_of(action):
    """解析动作串 Mouse X 的 5 档整数（兼容 v7 ±90/±265 与旧 200ms ±55/±160）。"""
    m = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)", action or "")
    if not m:
        return None
    v = int(m.group(1))
    if v in G5.V7_MILLE_TO_X5:
        return G5.V7_MILLE_TO_X5[v]
    if v in G5.MILLE_TO_X5:
        return G5.MILLE_TO_X5[v]
    return 0 if v == 0 else (1 if v > 0 else -1)


def y5_of(action):
    """解析动作串 Mouse Y 的 5 档整数（兼容 v7 ±65/±165 与旧 200ms ±55/±160）。"""
    m = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)\s+(-?\d+)", action or "")
    if not m:
        return None
    v = int(m.group(2))
    if v in G5.V7_MILLE_TO_Y5:
        return G5.V7_MILLE_TO_Y5[v]
    if v in G5.MILLE_TO_Y5:
        return G5.MILLE_TO_Y5[v]
    return 0 if v == 0 else (1 if v > 0 else -1)


def w_steps(action):
    return G5.w_steps_of_action(action)


def make_action(xmille, ymille, wsteps):
    wsteps = int(np.clip(int(wsteps), 0, 6))
    groups = (["W"] * wsteps) + ([""] * (6 - wsteps))
    return "%s%d %d 0 ; %s%s" % (G5.ACTION_START, int(xmille), int(ymille),
                                 " ; ".join(groups), G5.ACTION_END)


def eff_action(r):
    """该行在训练时实际生效的动作（按 force_mirror）。"""
    a = r["action"]
    if r.get("force_mirror"):
        return G5.mirror_action_text(a)
    return a


def rr(rows, n, key=lambda r: r["world"]):
    if not rows or n <= 0:
        return []
    return B3.round_robin_pick(rows, min(int(n), len(rows)), np.random.default_rng(0), key_fn=key)


# ---------------------------------------------------------------- 真实 400ms 运动与历史
def build_pos_map(idx):
    """-> {sid: {fi: pos}}，加速 stride=2 历史查找。"""
    return {sid: {fi: k for k, fi in enumerate(info["frames"])}
            for sid, info in idx.items()}


def dyaw_400_rad(lab):
    """从 act[:4]（4x100ms = 400ms）积分真实偏航角（rad）。"""
    if lab is None:
        return 0.0
    a = np.asarray(lab["act"], np.float64)
    m = np.asarray(lab["mask"], np.float64)
    om = a[:4, 2]
    valid = m[:4] > 0 if m.shape[0] >= 4 else np.ones(min(a.shape[0], 4), bool)
    return float(np.sum(om[valid])) * 0.1 if valid.any() else 0.0


def dpitch_400_deg(series, sid, t0):
    """未来 400ms 的真实俯仰变化（度；下正上负）。"""
    return V4.dpitch_deg_at(series, sid, t0, dt_s=0.4)


def hist_of_v7(idx, pos_map, series, sid, fi, n=N_HISTORY, stride=HIST_STRIDE):
    """按 stride=2（间隔 400ms，5 帧 = 2.0s）构造真实 400ms 历史图与 400ms 动作串。"""
    if sid not in idx or sid not in pos_map:
        return [], []
    pos = pos_map[sid].get(int(fi))
    if pos is None:
        return [], []
    frames = idx[sid]["frames"]
    obs = idx[sid]["obs"]
    labs = idx[sid]["lab"]
    prev_pos = [pos - stride * k for k in range(n, 0, -1) if pos - stride * k >= 0]
    imgs, acts = [], []
    for p in prev_pos:
        h_fi = frames[p]
        imgs.append(str(B1.DS / sid / "images" / ("%06d_L.jpg" % h_fi)))
        h_lab = labs.get(h_fi)
        if h_lab is None:
            acts.append(G5.NATIVE_NOOP)
        else:
            h_dp = dpitch_400_deg(series, sid, obs.get(h_fi))
            h_dp_rad = np.radians(h_dp) if h_dp is not None else 0.0
            acts.append(G5.encode_action_v7(h_lab["act"], h_lab["mask"], dpitch_rad=h_dp_rad))
    return imgs, acts


def make_base_v7(idx, pos_map, series, sid, fi, extra=None):
    """构造单帧通用 400ms 底座字段（含真实 stride=2 历史与真实 400ms 历史动作）。"""
    if sid not in idx or int(fi) not in idx[sid]["obs"]:
        return None
    fi = int(fi)
    img_p = B1.DS / sid / "images" / ("%06d_L.jpg" % fi)
    if not img_p.exists():
        return None
    himgs, hacts = hist_of_v7(idx, pos_map, series, sid, fi)
    base = dict(
        sid=sid, fi=fi, img=str(img_p),
        world=idx[sid]["world"],
        split=("eval" if sid in EVAL_SIDS else "train"),
        hist_imgs=himgs, hist_acts=hacts,
        side="", rem_dist=None, cadence_ms=CADENCE_MS,
    )
    if extra:
        base.update(extra)
    return base


# ---------------------------------------------------------------- 视觉标注 & PACK 地标加载
def load_vision(path):
    """-> {(sid, fi): label}"""
    p = Path(path)
    if not p.exists():
        print("[vision] %s 不存在" % p, flush=True)
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        out[(r["sid"], int(r["fi"]))] = r
    print("[vision] 载入 %d 帧 <- %s" % (len(out), p.name), flush=True)
    return out


def load_pack_landmarks():
    """-> {(sid, seg_file): landmark}，剔除泛背景词。"""
    if not B1.PACK.exists():
        return {}
    out = {}
    for seg in json.loads(B1.PACK.read_text(encoding="utf-8")):
        lm = _clean_obj(seg.get("target_landmark"))
        if lm and not is_generic_landmark(lm):
            out[(seg["sid"], seg["file"])] = lm
    return out


def _clean_obj(s):
    t = (s or "").strip()
    if not t:
        return ""
    low = re.sub(r"^(?:the|a|an)\s+", "", t.lower()).strip()
    if low in {"room", "area", "sky", "ground", "floor", "wall", "landmark",
               "scene", "space", "target", "none", "nothing", "unknown",
               "ocean", "water", "beach", "horizon"}:
        return ""
    # 过滤掉自带 left/right 方位词的地标（避免与目标方位混淆）
    if re.search(r"\b(?:left|right)\b", low):
        return ""
    return t


_STOP_WORDS = frozenset({
    "a", "an", "the", "of", "on", "in", "at", "to", "with", "and", "or",
    "by", "for", "from", "near", "small", "large", "big", "dark", "bright",
    "tall", "long", "low", "high", "wooden", "blue", "red", "green", "white",
    "black", "brown", "purple", "glowing", "lit", "illuminated", "open",
})


def _content_words(s):
    return {w for w in re.findall(r"[a-z]+", (s or "").lower())
            if len(w) >= 3 and w not in _STOP_WORDS}


def build_cross_world_neg_pool(vision_list):
    """-> {world: [obj, ...]}，严格收集每个世界出现过的干净物体名。"""
    by_w = defaultdict(list)
    seen_w = defaultdict(set)
    for v in vision_list:
        w = v.get("world")
        for fld in ("left_obj", "right_obj", "center_obj"):
            o = _clean_obj(v.get(fld))
            if o and o.lower() not in seen_w[w]:
                seen_w[w].add(o.lower())
                by_w[w].append(o)
    return by_w


def pick_absent_object(world, frame_text, objs_by_world, seed_idx=0):
    """从**其他世界**挑一个与当前画面零实词重叠的真实物体名（用于 where_neg / goto_scan）。"""
    cur_words = _content_words(frame_text)
    other_worlds = sorted(w for w in objs_by_world if w != world)
    cands = []
    for ow in other_worlds:
        for o in objs_by_world[ow]:
            ow_words = _content_words(o)
            if ow_words and not (ow_words & cur_words):
                cands.append(o)
    if not cands:
        # 兜底：从固定异质地标里挑一个零重叠的
        for fb in ("red torii gate", "wooden kayak", "striped fan wheel",
                   "glowing aquarium", "paper lantern stall", "marble statue",
                   "vintage bicycle", "stone fountain"):
            if not (_content_words(fb) & cur_words):
                return fb
        return "stone fountain"
    return cands[int(seed_idx) % len(cands)]


# ---------------------------------------------------------------- 短思考生成
# 8~16 词因果决策式，每类 7 种自然变体
_TH = {
    "goto_left": [
        "The {o} is on the left and the way is clear; turn left and move forward.",
        "I see the {o} to the left; steer left and keep walking toward it.",
        "The {o} sits left of center; angle left and press on.",
        "Target {o} lies on the left side; swing left and advance.",
        "The {o} is off to my left; turn left and close the distance.",
        "Left side holds the {o}; pivot left and walk in.",
        "The {o} appears on the left; correct left and go forward.",
    ],
    "goto_right": [
        "The {o} is on the right and the way is clear; turn right and move forward.",
        "I see the {o} to the right; steer right and keep walking toward it.",
        "The {o} sits right of center; angle right and press on.",
        "Target {o} lies on the right side; swing right and advance.",
        "The {o} is off to my right; turn right and close the distance.",
        "Right side holds the {o}; pivot right and walk in.",
        "The {o} appears on the right; correct right and go forward.",
    ],
    "goto_center": [
        "The {o} is straight ahead and the path is open; keep moving forward.",
        "Target {o} sits dead center; hold course and walk forward.",
        "The {o} is directly in front; press W and continue straight.",
        "The {o} lies ahead in the middle; advance without turning.",
        "Center holds the {o}; keep the line and step forward.",
        "The {o} is right in front of me; move forward on the center line.",
        "The {o} stays centered ahead; hold straight and approach.",
    ],
    "goto_blocked": [
        "The {o} is on the left but something blocks ahead; release W and turn left.",
        "The {o} lies left, yet the way is blocked; stop pressing W and angle left.",
        "Blocked straight ahead with the {o} to the left; ease off W and turn left.",
        "The {o} is left of the obstruction; let go of W and swing left.",
        "Something bars the front while the {o} sits left; release W and pivot left.",
        "The {o} is to the left past a blockage; stop walking and turn left.",
        "The {o} is left; front is blocked, so loosen W and steer left.",
    ],
    "goto_blocked_right": [
        "The {o} is on the right but something blocks ahead; release W and turn right.",
        "The {o} lies right, yet the way is blocked; stop pressing W and angle right.",
        "Blocked straight ahead with the {o} to the right; ease off W and turn right.",
        "The {o} is right of the obstruction; let go of W and swing right.",
        "Something bars the front while the {o} sits right; release W and pivot right.",
        "The {o} is to the right past a blockage; stop walking and turn right.",
        "The {o} is right; front is blocked, so loosen W and steer right.",
    ],
    "arrive": [
        "The {o} is right in front of me; arrived, stop.",
        "I have reached the {o}; release every key and stand still.",
        "The {o} fills the view up close; stop here.",
        "The {o} is right here; halt and hold position.",
        "Arrived at the {o}; press nothing and stay put.",
        "The {o} is within reach; stop moving now.",
        "The {o} is up close in front; come to a stop.",
    ],
    "scan": [
        "The {o} is not visible; scan left in place.",
        "I cannot see the {o}; turn left on the spot to look.",
        "The {o} is out of view; pivot left without walking.",
        "No sign of the {o}; rotate left in place to search.",
        "The {o} is off screen; sweep left while standing still.",
        "The {o} is not in frame; scan left, do not move forward.",
        "The {o} is out of sight; turn left on the spot.",
    ],
    "scan_right": [
        "The {o} is not visible; scan right in place.",
        "I cannot see the {o}; turn right on the spot to look.",
        "The {o} is out of view; pivot right without walking.",
        "No sign of the {o}; rotate right in place to search.",
        "The {o} is off screen; sweep right while standing still.",
        "The {o} is not in frame; scan right, do not move forward.",
        "The {o} is out of sight; turn right on the spot.",
    ],
    "blocked": [
        "The {o} blocks ahead, open on the {s}; release W and turn {s}.",
        "The {o} bars the way, clear to the {s}; let go of W and angle {s}.",
        "Front is blocked by the {o}, open {s}; stop pressing W and turn {s}.",
        "The {o} is in the way, path opens {s}; ease off W and swing {s}.",
        "Blocked by the {o} ahead, {s} looks open; loosen W and pivot {s}.",
        "The {o} blocks the front, {s} is clear; release W and steer {s}.",
        "The {o} stops me ahead, opening on the {s}; let W go and turn {s}.",
    ],
    "sharp_turn": [
        "The route turns sharply {s}; release W and pivot {s} first.",
        "Space opens sharply to the {s}; ease off W and swing {s}.",
        "I need a sharp {s} turn here; let go of W and turn {s}.",
        "Tight corner to the {s}; stop pressing W and rotate {s}.",
        "Clear direction shifts {s}; release W and turn {s} before walking.",
        "Sharp bend toward the {s}; pause W and angle {s} first.",
        "Opening lies sharply {s}; loosen W and pivot {s} in place.",
    ],
    "follow": [
        "The path ahead is clear; hold W and keep moving forward.",
        "Open ground ahead; keep walking with W held.",
        "The way forward is unobstructed; continue pressing W.",
        "Clear path in front; maintain forward motion.",
        "Nothing blocks the route; keep advancing.",
        "The ground ahead is open; press on with W.",
        "Path stays clear; hold course and walk.",
    ],
    "follow_turn": [
        "The path bends to the {s}; turn {s} and keep W held.",
        "The route angles {s} ahead; steer {s} while walking.",
        "The way curves {s}; ease into the turn and continue.",
        "Path shifts to the {s}; turn {s} and hold W.",
        "The corridor bends {s}; adjust {s} and keep moving.",
        "The route veers {s}; follow it with W held.",
        "The path leads {s}; swing {s} and advance.",
    ],
    "pitch_up": [
        "I am looking at the ground; raise my view back to level.",
        "Gaze is low on the floor; lift my head to level.",
        "The floor fills my view; raise the camera to the horizon.",
        "Looking down at the ground; bring my view back up to level.",
        "My view sits on the ground; raise it to eye level.",
        "The ground dominates the frame; lift my gaze to level.",
        "Staring at the floor; raise the view back to level.",
    ],
    "pitch_down": [
        "I am looking up at the ceiling; lower my view back to level.",
        "Gaze is high on the ceiling; drop my head to level.",
        "The ceiling fills my view; lower the camera to the horizon.",
        "Looking up at the sky; bring my view back down to level.",
        "My view sits overhead; lower it to eye level.",
        "The ceiling dominates the frame; lower my gaze to level.",
        "Staring upward; lower the view back to level.",
    ],
    "passby": [
        "The {o} blocks the way; slip past on its {s} side and keep W held.",
        "An {o} stands ahead; steer around it to the {s} with W held.",
        "The {o} is in my path; pass on the {s} side, keep walking.",
        "Obstacle {o} ahead; ease around it on the {s} and continue.",
        "The {o} blocks; go around on its {s} side with W down.",
        "An {o} obstructs; skirt it on the {s} and press on.",
        "The {o} is ahead; route around the {s} side while walking.",
    ],
    "look": [
        "The {o} sits on the {s}; turn {s} in place to face it.",
        "I need to face the {o} on the {s}; rotate {s} without walking.",
        "The {o} is off to the {s}; turn in place to center it.",
        "The {o} lies to my {s}; pivot {s} and hold still.",
        "Target {o} on the {s}; turn {s} on the spot.",
        "The {o} appears {s}; swing my view {s} and stop.",
        "The {o} is to the {s}; turn in place to align.",
    ],
    "look_still": [
        "The {o} is centered; stand still and keep facing it.",
        "The {o} sits dead center; hold position without moving.",
        "The {o} is already centered; stay put.",
        "The {o} is in the middle of the view; remain still.",
        "Facing the {o} head on; hold my ground.",
        "The {o} is centered in frame; do not move.",
        "The {o} fills the center; stay motionless.",
    ],
    "stop": [
        "The {o} is right in front of me; arrived, stop.",
        "I have reached the {o}; stand still.",
        "Arrived at the {o}; stop moving.",
        "The {o} is here; halt and hold.",
        "Reached the {o}; press nothing.",
        "The {o} is within reach; stop now.",
        "Arrived; the {o} is right here, so stand still.",
    ],
    "explore": [
        "Open ground spreads ahead; walk toward it to explore.",
        "The way ahead is open; move forward and look around.",
        "Clear space in front; wander forward with W held.",
        "Nothing blocks the route; stroll ahead and keep watching.",
        "The area opens up ahead; walk into it.",
        "Open ground ahead; head that way and observe.",
        "The path ahead looks clear; move forward and take it in.",
    ],
    "explore_turn": [
        "Open space curves to the {s}; steer {s} and walk to explore.",
        "Interesting area opens {s}; turn {s} and stroll ahead.",
        "The space widens to the {s}; angle {s} while walking.",
        "Clear opening on the {s}; pivot {s} and keep exploring.",
        "Open route leads {s}; turn {s} and move forward.",
        "The scene opens up {s}; steer {s} with W held.",
        "Clear ground invites me {s}; swing {s} and advance.",
    ],
}

_TH_BAN = re.compile(
    r"\b(?:walkable|percent|health\s+bar|minimap|inventory|quest|boss|enemy|enemies|"
    r"monster|npc|weapon|ammo|dialogue|dialog|attack|shoot|loot|level\s+up|hp|mana|"
    r"stamina|hud|score|spell|potion|sword|gun|reload)\b", re.I)
_TH_HEDGE = re.compile(r"\b(probabl\w*|maybe|perhaps|i\s+guess|might\s+be)\b", re.I)
_WORD = re.compile(r"[A-Za-z0-9_'-]+")


def think_for(kind, obj="", side="", variant=0):
    """-> 一句 8~20 词因果决策思考（自动挑选最贴合长度上限的变体）。"""
    lst = _TH.get(kind) or _TH["follow"]
    o = obj or "landmark"
    s = side or "left"
    n0 = int(variant) % len(lst)
    best = None
    for k in range(len(lst)):
        t = lst[(n0 + k) % len(lst)].replace("{o}", o).replace("{s}", s).strip()
        n = len(_WORD.findall(t))
        if 8 <= n <= 20:
            return t
        if best is None or n < len(_WORD.findall(best)):
            best = t
    return best


# ---------------------------------------------------------------- 1. 同图双目标对比 GOTO / LOOK_AT
def build_dual_target_v7(idx, pos_map, vision, series, pmap, sids, tag="train"):
    """同一张图同时生成 GOTO <left_obj> vs <right_obj>（及去重后的 LOOK_AT）。

    - GOTO left  -> X=-265/-90 + W（front_blocked 则 W=0）
    - GOTO right -> X=+265/+90 + W（front_blocked 则 W=0）
    - GOTO center（不 blocked 且非 very_close）-> X=0 + W
    - LOOK_AT 单独抽子集（120 对比帧 + 80 静止帧），不再与 build_lookat 重复叠双倍！
    """
    dual = []
    st = Counter()
    for (sid, fi), lab in sorted(vision.items()):
        if sid not in sids:
            continue
        base = make_base_v7(idx, pos_map, series, sid, fi, extra=dict(
            vision=True, scene=lab.get("scene") or ""))
        if not base or not pitch_ok(base, pmap):
            st["pitch"] += 1
            continue
        lo = _clean_obj(lab.get("left_obj"))
        ro = _clean_obj(lab.get("right_obj"))
        co = _clean_obj(lab.get("center_obj"))
        if not lo or not ro or lo.lower() == ro.lower():
            st["no_lr"] += 1
            continue
        blocked = bool(lab.get("front_blocked"))
        cdist = (lab.get("center_dist") or "").strip()
        dual.append((base, lo, ro, co, blocked, cdist))

    print("[dual7/%s] candidate frames=%d  drop=%s" % (tag, len(dual), dict(st)), flush=True)
    n_goto_lr = DUAL_GOTO_LR_FRAMES if tag == "train" else 40
    n_goto_c = DUAL_GOTO_CENTER_FRAMES if tag == "train" else 20
    n_look_lr = DUAL_LOOK_LR_FRAMES if tag == "train" else 20
    n_look_c = DUAL_LOOK_CENTER_FRAMES if tag == "train" else 12

    picked_goto = rr(dual, n_goto_lr, key=lambda x: x[0]["world"])
    c_pool = [x for x in dual if x[3] and x[5] != "very_close" and not x[4]]
    picked_goto_c = rr(c_pool, n_goto_c, key=lambda x: x[0]["world"])
    picked_look_lr = rr(dual, n_look_lr, key=lambda x: x[0]["world"])
    picked_look_c = rr([x for x in dual if x[3]], n_look_c, key=lambda x: x[0]["world"])

    rows = []
    # ---- GOTO 左 vs 右 同图严格对比 ----
    for k, (base, lo, ro, _co, blocked, _cdist) in enumerate(picked_goto):
        var = k % 7
        mag = 2 if (k % 2 == 0) else 1
        ws = 0 if blocked else 6
        r = copy.deepcopy(base)
        r.update(skill="GOTO", landmark=lo,
                 action=make_action(G5.V7_X5_TO_MILLE[-mag], 0, ws),
                 think=think_for("goto_blocked" if blocked else "goto_left", lo, "left", var),
                 objective_variant=var, trigger="dual_goto")
        rows.extend(B3.make_mirror_pair(r, copy_id=0))

        r2 = copy.deepcopy(base)
        r2.update(skill="GOTO", landmark=ro,
                  action=make_action(G5.V7_X5_TO_MILLE[mag], 0, ws),
                  think=think_for("goto_blocked_right" if blocked else "goto_right", ro, "right", var),
                  objective_variant=(var + 1) % 7, trigger="dual_goto")
        rows.extend(B3.make_mirror_pair(r2, copy_id=0))

    # ---- GOTO 正前直行 ----
    for k, (base, _lo, _ro, co, _blocked, _cdist) in enumerate(picked_goto_c):
        var = k % 7
        r3 = copy.deepcopy(base)
        r3.update(skill="GOTO", landmark=co, action=make_action(0, 0, 6),
                  think=think_for("goto_center", co, "", var),
                  objective_variant=(var + 2) % 7, trigger="dual_goto")
        rows.extend(B3.make_mirror_pair(r3, copy_id=0))

    # ---- LOOK_AT 左 vs 右 同图对比（0% W）----
    for k, (base, lo, ro, _co, _blocked, _cdist) in enumerate(picked_look_lr):
        var = k % 7
        mag = 2 if (k % 2 == 0) else 1
        for obj, side, xmille in ((lo, "left", G5.V7_X5_TO_MILLE[-mag]),
                                  (ro, "right", G5.V7_X5_TO_MILLE[mag])):
            r4 = copy.deepcopy(base)
            r4.update(skill="LOOK_AT", landmark=obj,
                      action=make_action(xmille, 0, 0),
                      think=think_for("look", obj, side, var),
                      objective_variant=var % 7, trigger="dual_look")
            rows.extend(B3.make_mirror_pair(r4, copy_id=0))

    # ---- LOOK_AT 正前静止（NOOP）----
    for k, (base, _lo, _ro, co, _blocked, _cdist) in enumerate(picked_look_c):
        var = k % 7
        r5 = copy.deepcopy(base)
        r5.update(skill="LOOK_AT", landmark=co, action=G5.NATIVE_NOOP,
                  think=think_for("look_still", co, "", var),
                  objective_variant=(var + 3) % 7, trigger="dual_look")
        rows.extend(B3.make_mirror_pair(r5, copy_id=0))

    info = dict(tag=tag, candidate_frames=len(dual),
                goto_lr_frames=len(picked_goto), goto_c_frames=len(picked_goto_c),
                look_lr_frames=len(picked_look_lr), look_c_frames=len(picked_look_c),
                rows=len(rows), dropped=dict(st))
    print("[dual7/%s] goto(%d LR + %d C) look(%d LR + %d C) -> %d 行"
          % (tag, len(picked_goto), len(picked_goto_c),
             len(picked_look_lr), len(picked_look_c), len(rows)), flush=True)
    return rows, info


# ---------------------------------------------------------------- 2. GOTO 到达自停
def build_goto_arrive_v7(idx, pos_map, goto_frames, pack_lm, vision, series, pmap, sids, tag="train"):
    """rem<=0.8m & |az|<=35 或 vision center_dist==very_close -> GOTO 动作 NOOP（用真实地标名）。"""
    cand = []
    seen = set()
    # 先收 vision very_close
    for (sid, fi), lab in sorted(vision.items()):
        if sid not in sids:
            continue
        if (lab.get("center_dist") or "").strip() != "very_close":
            continue
        base = make_base_v7(idx, pos_map, series, sid, fi, extra=dict(vision=True))
        if not base or not pitch_ok(base, pmap):
            continue
        obj = _clean_obj(lab.get("center_obj")) or _clean_obj(lab.get("left_obj"))
        if not obj:
            continue
        seen.add((sid, int(fi)))
        cand.append(dict(base, landmark=obj, _obj=obj))

    # 再收 goto_frames rem<=0.8m & |az|<=35（优先带真实 PACK 地标）
    for f in goto_frames:
        if f["sid"] not in sids:
            continue
        rem = f.get("rem_dist"); az = f.get("az")
        if rem is None or az is None:
            continue
        if float(rem) > 0.8 or abs(float(az)) > 35:
            continue
        sid = f["sid"]; fi = int(f["fi"])
        if (sid, fi) in seen:
            continue
        base = make_base_v7(idx, pos_map, series, sid, fi)
        if not base or not pitch_ok(base, pmap):
            continue
        lab = vision.get((sid, fi)) or {}
        obj = (_clean_obj(lab.get("center_obj"))
               or pack_lm.get((sid, f.get("seg")))
               or _clean_obj(lab.get("left_obj")))
        if not obj:
            continue
        seen.add((sid, fi))
        cand.append(dict(base, landmark=obj, _obj=obj))

    print("[arrive7/%s] pool=%d (with real landmarks)" % (tag, len(cand)), flush=True)
    picked = rr(cand, GOTO_ARRIVE_UNIQUE if tag == "train" else 32)
    rows = []
    for k, b in enumerate(picked):
        r = copy.deepcopy(b)
        obj = r.pop("_obj")
        r.update(skill="GOTO", action=G5.NATIVE_NOOP,
                 think=think_for("arrive", obj, "", k),
                 objective_variant=k % 7, trigger="goto_arrive")
        rows.extend(B3.make_mirror_pair(r, copy_id=0))
    info = dict(tag=tag, pool=len(cand), picked=len(picked), rows=len(rows))
    print("[arrive7/%s] picked=%d -> %d 行 (100%% NOOP)" % (tag, len(picked), len(rows)), flush=True)
    return rows, info


# ---------------------------------------------------------------- 3. GOTO 视野外扫视
def build_goto_scan_v7(idx, pos_map, goto_frames, pack_lm, objs_by_world, series, pmap, sids, tag="train"):
    """|az|>45 -> W=0 + ±265，keep_history=True，L:R=1:1，用真实地标名（不全部写 target）。"""
    cand = []
    seen = set()
    for f in goto_frames:
        if f["sid"] not in sids:
            continue
        az = f.get("az")
        if az is None or abs(float(az)) <= 45:
            continue
        sid = f["sid"]; fi = int(f["fi"])
        if (sid, fi) in seen:
            continue
        base = make_base_v7(idx, pos_map, series, sid, fi, extra=dict(keep_history=True))
        if not base or not pitch_ok(base, pmap):
            continue
        obj = pack_lm.get((sid, f.get("seg"))) or pick_absent_object(
            base["world"], "", objs_by_world, fi)
        seen.add((sid, fi))
        cand.append(dict(base, _side=("left" if float(az) < 0 else "right"), _obj=obj))
    print("[scan7/%s] pool=%d" % (tag, len(cand)), flush=True)
    n = GOTO_SCAN_UNIQUE if tag == "train" else 30
    L = [c for c in cand if c["_side"] == "left"]
    R = [c for c in cand if c["_side"] == "right"]
    half = min(len(L), len(R), max(1, n // 2))
    picked = rr(L, half) + rr(R, half)
    rows = []
    for k, b in enumerate(picked):
        r = copy.deepcopy(b)
        side = r.pop("_side"); obj = r.pop("_obj")
        xm = G5.V7_X5_TO_MILLE[-2] if side == "left" else G5.V7_X5_TO_MILLE[2]
        r.update(skill="GOTO", landmark=obj, side="", action=make_action(xm, 0, 0),
                 think=think_for("scan" if side == "left" else "scan_right", obj, side, k),
                 objective_variant=k % 7, trigger="goto_scan")
        rows.extend(B3.make_mirror_pair(r, copy_id=0))
    info = dict(tag=tag, pool=len(cand), picked=len(picked), rows=len(rows), L=half, R=half)
    print("[scan7/%s] picked=%d (L=%d R=%d) -> %d 行" % (tag, len(picked), half, half, len(rows)),
          flush=True)
    return rows, info


# ---------------------------------------------------------------- 4. 全行走技能贴墙/急转松 W
def build_blocked_v7(idx, pos_map, vision, series, pmap, sids, tag="train"):
    """三路真实贴墙/急转松 W 池 -> 覆盖 GOTO / FOLLOW_PATH / EXPLORE，严禁 open_side=center（绝不产出 X=0）：

      1. v7_vision_labels front_blocked=True & open_side ∈ {left, right} -> 覆盖 3 技能
      2. 人工可通行性标注 center 阻塞 & open_side ∈ {left, right}（还原到 idx 原图，绝不用 img_mirror）-> 覆盖 3 技能
      3. 真实 400ms 轨迹 W(prev>=3) -> W(cur=0) & |x5_400|==2 平视帧 -> 覆盖 3 技能（诚实急转松 W 思考）
    """
    skills = ("GOTO", "FOLLOW_PATH", "EXPLORE")
    w2sid = {info["world"]: sid for sid, info in idx.items()}
    rows = []
    used_frames = set()
    c_vis = c_hum = c_traj = 0

    # ---- Source 1: vision front_blocked=True & open_side in (left, right) ----
    for k, ((sid, fi), lab) in enumerate(sorted(vision.items())):
        if sid not in sids or not lab.get("front_blocked"):
            continue
        op = (lab.get("open_side") or "").strip()
        if op not in ("left", "right"):
            continue
        base = make_base_v7(idx, pos_map, series, sid, fi, extra=dict(vision=True))
        if not base or not pitch_ok(base, pmap):
            continue
        blk_obj = _clean_obj(lab.get("center_obj")) or "barrier"
        goto_lm = _clean_obj(lab.get(op + "_obj")) or "open doorway"
        xm = G5.V7_X5_TO_MILLE[-2] if op == "left" else G5.V7_X5_TO_MILLE[2]
        used_frames.add((sid, int(fi)))
        c_vis += 1
        use_skills = skills if tag == "train" else ("FOLLOW_PATH",)
        for j, sk in enumerate(use_skills):
            r = copy.deepcopy(base)
            th = (think_for("goto_blocked" if op == "left" else "goto_blocked_right", goto_lm, op, k + j)
                  if sk == "GOTO" else think_for("blocked", blk_obj, op, k + j))
            r.update(skill=sk, landmark=(goto_lm if sk == "GOTO" else ""),
                     side="", action=make_action(xm, 0, 0),
                     think=th, objective_variant=(k + j) % 7,
                     trigger="blocked_wall", blocked_turn=True)
            rows.extend(B3.make_mirror_pair(r, copy_id=0))

    # ---- Source 2: 人工可通行性标注 center<=35% walkable 或 >=60% blocked & open_side in (left, right) ----
    v1_vqa_p = V1 / ("vqa_train.jsonl" if tag == "train" else "vqa_eval.jsonl")
    if v1_vqa_p.exists():
        seen_h = set()
        for k, vr in enumerate(B2.rd(v1_vqa_p)):
            op = (vr.get("open_side") or "").strip()
            if op not in ("left", "right"):
                continue
            w = vr.get("world")
            sid = w2sid.get(w)
            if not sid or sid not in sids:
                continue
            fi = int(vr.get("frame_i", -1))
            if (sid, fi) in seen_h or (sid, fi) in used_frames:
                continue
            a_low = (vr.get("a") or "").lower()
            m_c = re.search(r"center[^.;]{0,40}?(\d+)\s*percent\s*walkable", a_low)
            m_cb = re.search(r"center[^.;]{0,40}?(\d+)\s*percent\s*blocked", a_low)
            low_c = ((m_c and int(m_c.group(1)) <= 35)
                     or (m_cb and int(m_cb.group(1)) >= 60)
                     or ("no walkable" in a_low)
                     or ("no ground ahead is walkable" in a_low))
            if not low_c:
                continue
            base = make_base_v7(idx, pos_map, series, sid, fi)
            if not base or not pitch_ok(base, pmap):
                continue
            seen_h.add((sid, fi))
            used_frames.add((sid, fi))
            c_hum += 1
            xm = G5.V7_X5_TO_MILLE[-2] if op == "left" else G5.V7_X5_TO_MILLE[2]
            use_skills = skills if tag == "train" else ("FOLLOW_PATH",)
            for j, sk in enumerate(use_skills):
                r = copy.deepcopy(base)
                th = (think_for("goto_blocked" if op == "left" else "goto_blocked_right", "open passage", op, k + j)
                      if sk == "GOTO" else think_for("blocked", "barrier", op, k + j))
                r.update(skill=sk, landmark=("open passage" if sk == "GOTO" else ""),
                         side="", action=make_action(xm, 0, 0),
                         think=th, objective_variant=(k + j) % 7,
                         trigger="blocked_wall", blocked_turn=True)
                rows.extend(B3.make_mirror_pair(r, copy_id=0))

    # ---- Source 3: 真实 400ms 轨迹 W(prev>=3)->W(cur=0) & |x5_400|==2 平视帧 ----
    traj_l, traj_r = [], []
    for sid in sorted(sids):
        if sid not in idx:
            continue
        frames = idx[sid]["frames"]
        labs = idx[sid]["lab"]
        for pos in range(HIST_STRIDE, len(frames)):
            fi = frames[pos]
            if (sid, fi) in used_frames:
                continue
            pfi = frames[pos - HIST_STRIDE]
            lab = labs.get(fi); plab = labs.get(pfi)
            if lab is None or plab is None:
                continue
            p_deg = pmap.get((sid, fi))
            if p_deg is None or abs(float(p_deg)) > 23.8:
                continue
            ws_cur = G5.w_steps_from_act400(lab["act"], lab["mask"])
            ws_prev = G5.w_steps_from_act400(plab["act"], plab["mask"])
            if ws_prev < 3 or ws_cur != 0:
                continue
            x5 = G5.encode_x5_v7(dyaw_400_rad(lab))
            if abs(x5) != 2:
                continue
            base = make_base_v7(idx, pos_map, series, sid, fi)
            if not base:
                continue
            (traj_l if x5 < 0 else traj_r).append(dict(base, _side=("left" if x5 < 0 else "right")))

    n_traj = (BLOCKED_TRAJ_PER_SKILL * 3) if tag == "train" else 12
    half = min(len(traj_l), len(traj_r), max(1, n_traj // 2))
    picked_traj = rr(traj_l, half) + rr(traj_r, half)
    for k, b in enumerate(picked_traj):
        c_traj += 1
        sk = skills[k % 3] if tag == "train" else "FOLLOW_PATH"
        op = b.pop("_side")
        xm = G5.V7_X5_TO_MILLE[-2] if op == "left" else G5.V7_X5_TO_MILLE[2]
        r = copy.deepcopy(b)
        r.update(skill=sk, landmark=("open passage" if sk == "GOTO" else ""),
                 side="", action=make_action(xm, 0, 0),
                 think=think_for("sharp_turn", "", op, k),
                 objective_variant=k % 7, trigger="blocked_wall", blocked_turn=True)
        rows.extend(B3.make_mirror_pair(r, copy_id=0))

    info = dict(tag=tag, vis_frames=c_vis, human_frames=c_hum, traj_frames=c_traj,
                rows=len(rows), skills=dict(Counter(r["skill"] for r in rows)))
    print("[blocked7/%s] vis=%d hum=%d traj=%d -> %d 行 (100%% W=0, X=±265) %s"
          % (tag, c_vis, c_hum, c_traj, len(rows), info["skills"]), flush=True)
    return rows, info


# ---------------------------------------------------------------- 5. FOLLOW_PATH / PR / PASS_BY / STOP / EXPLORE
def build_follow_v7(idx, pos_map, series, pmap, sids, tag="train"):
    """真正 400ms FOLLOW_PATH：act[:4] 积分 dyaw + encode_x5_v7 + 真实 0..6 步 W。"""
    walk, texit = [], []
    seen = set()
    for sid in sids:
        if sid not in idx:
            continue
        frames = idx[sid]["frames"]
        labs = idx[sid]["lab"]
        for pos in range(HIST_STRIDE, len(frames)):
            fi = frames[pos]
            if (sid, fi) in seen:
                continue
            lab = labs.get(fi)
            if lab is None:
                continue
            ws_real = G5.w_steps_from_act400(lab["act"], lab["mask"])
            if ws_real <= 0:
                continue
            base = make_base_v7(idx, pos_map, series, sid, fi)
            if not base or not pitch_ok(base, pmap):
                continue
            x = G5.encode_x5_v7(dyaw_400_rad(lab))
            plab = labs.get(frames[pos - HIST_STRIDE])
            px = G5.encode_x5_v7(dyaw_400_rad(plab)) if plab is not None else None
            seen.add((sid, fi))
            if x == 0 and px not in (None, 0):
                texit.append(dict(base, action=make_action(0, 0, ws_real), seg="FP_TURN_EXIT"))
            else:
                xm = G5.V7_X5_TO_MILLE[x]
                walk.append(dict(base, action=make_action(xm, 0, ws_real), seg="FP_WALK", _x=x))

    nw = FP_WALK_UNIQUE if tag == "train" else 100
    nt = FP_TURNEXIT_UNIQUE if tag == "train" else 30
    zero = [b for b in walk if b["_x"] == 0]
    bl = [b for b in walk if b["_x"] == -2]; br = [b for b in walk if b["_x"] == 2]
    sl = [b for b in walk if b["_x"] == -1]; sr = [b for b in walk if b["_x"] == 1]
    nz = max(4, nw - int(nw * 0.24))
    n0 = nw - nz
    pick_walk = (rr(sl, nz // 4) + rr(sr, nz // 4)
                 + rr(bl, nz // 4) + rr(br, nz // 4)
                 + rr(zero, n0))
    pick_te = rr(texit, nt)
    rows = []
    for k, b in enumerate(pick_walk):
        x = b.pop("_x")
        r = copy.deepcopy(b)
        side = "left" if x < 0 else ("right" if x > 0 else "")
        r.update(skill="FOLLOW_PATH", landmark="",
                 think=think_for("follow_turn" if side else "follow", "", side, k),
                 objective_variant=k % 7, trigger="follow_walk")
        rows.extend(B3.make_mirror_pair(r, copy_id=0))
    for k, b in enumerate(pick_te):
        r = copy.deepcopy(b)
        r.update(skill="FOLLOW_PATH", landmark="",
                 think=think_for("follow", "", "", k), objective_variant=k % 7,
                 trigger="follow_walk")
        rows.extend(B3.make_mirror_pair(r, copy_id=0))
    info = dict(tag=tag, pool_walk=len(walk), pool_texit=len(texit),
                picked_walk=len(pick_walk), picked_texit=len(pick_te), rows=len(rows))
    print("[follow7/%s] pool(walk=%d exit=%d) -> picked(%d+%d) -> %d 行"
          % (tag, len(walk), len(texit), len(pick_walk), len(pick_te), len(rows)), flush=True)
    return rows, info


def build_pr_v7(idx, pos_map, series, pmap, sids, tag="train"):
    """真正 400ms PITCH_RECOVERY：dpitch = pitch(t+0.4s) - pitch(t)，|dpitch|>=3.5°。"""
    up, dn = [], []
    for sid in sids:
        if sid not in idx:
            continue
        obs = idx[sid]["obs"]
        pair = series.get(sid)
        if not pair:
            continue
        for fi in idx[sid]["frames"]:
            t0 = obs.get(fi)
            if t0 is None:
                continue
            p = V4._pitch_at(pair, t0)
            d = dpitch_400_deg(series, sid, t0)
            if p is None or d is None:
                continue
            if p >= V4.PITCH_RECOVERY_MIN_DEG and d <= -G5.V7_Y5_DEAD_DEG:
                y5 = G5.encode_y5_v7(np.radians(d))
                if y5 >= 0:
                    continue
                base = make_base_v7(idx, pos_map, series, sid, fi, extra=dict(
                    pitch_deg=round(p, 2), dpitch_deg=round(d, 2), target_y5=int(y5)))
                if base:
                    up.append(base)
            elif p <= -V4.PITCH_RECOVERY_MIN_DEG and d >= G5.V7_Y5_DEAD_DEG:
                y5 = G5.encode_y5_v7(np.radians(d))
                if y5 <= 0:
                    continue
                base = make_base_v7(idx, pos_map, series, sid, fi, extra=dict(
                    pitch_deg=round(p, 2), dpitch_deg=round(d, 2), target_y5=int(y5)))
                if base:
                    dn.append(base)
    nu = PR_UP_UNIQUE if tag == "train" else 30
    nd = PR_DN_UNIQUE if tag == "train" else 30
    pu = rr(up, nu); pd = rr(dn, nd)
    rows = []
    for k, b in enumerate(pu):
        r = copy.deepcopy(b)
        r.update(skill="FOLLOW_PATH", landmark="", pitch_recovery=True,
                 recovery_kind="from_lookdown",
                 action=make_action(0, G5.V7_Y5_TO_MILLE[r["target_y5"]], 0),
                 think=think_for("pitch_up", "", "", k), objective_variant=k % 7,
                 trigger="pitch_up")
        rows.extend(B3.make_mirror_pair(r, copy_id=0))
    for k, b in enumerate(pd):
        r = copy.deepcopy(b)
        r.update(skill="FOLLOW_PATH", landmark="", pitch_recovery=True,
                 recovery_kind="from_lookup",
                 action=make_action(0, G5.V7_Y5_TO_MILLE[r["target_y5"]], 0),
                 think=think_for("pitch_down", "", "", k), objective_variant=k % 7,
                 trigger="pitch_down")
        rows.extend(B3.make_mirror_pair(r, copy_id=0))
    info = dict(tag=tag, pool_up=len(up), pool_down=len(dn),
                picked_up=len(pu), picked_down=len(pd), rows=len(rows),
                up_rows=len(pu) * 2, down_rows=len(pd) * 2)
    print("[pr7/%s] pool(up=%d dn=%d) -> picked(%d+%d) -> %d 行 (UP:DN=%d:%d)"
          % (tag, len(up), len(dn), len(pu), len(pd), len(rows), len(pu) * 2, len(pd) * 2),
          flush=True)
    return rows, info


def build_passby_v7(idx, pos_map, ag, series, pmap, rng, sids, tag="train"):
    """真正 400ms PASS_BY：act[:4] 积分 dyaw + encode_x5_v7 + 真实 0..6 步 W。"""
    cand, seen, st = [], set(), Counter()
    for sid in sids:
        if sid not in idx:
            continue
        frames = idx[sid]["frames"]
        labs = idx[sid]["lab"]
        wins = []
        try:
            pose = B1.session_pose(sid, ag)
            for s_ in B1.find_segments(idx[sid], pose, "PASS_BY", rng, sid):
                wins.append((s_["i0"], s_["i1"], "PB_%d_%d" % (s_["i0"], s_["i1"])))
        except Exception as e:  # noqa: BLE001
            print("  [warn] %s pose: %s" % (sid, str(e)[:60]), flush=True)
        for i0 in range(HIST_STRIDE, max(HIST_STRIDE, len(frames) - 8), 8):
            wins.append((i0, min(i0 + 8, len(frames) - 1), "PBW_%d" % i0))
        for i0, i1, seg in wins:
            cy = B2.cum_yaw_deg(idx, sid, frames, i0, 8)
            if abs(cy) < B2.PB_CUM_YAW_DEG or abs(cy) > 120.0:
                st["cy"] += 1
                continue
            side = "left" if cy <= -B2.PB_CUM_YAW_DEG else "right"
            for k in range(i0, min(i0 + 8, i1 + 1)):
                fi = frames[k]
                if (sid, fi) in seen:
                    continue
                lab = labs.get(fi)
                if lab is None:
                    continue
                ws = G5.w_steps_from_act400(lab["act"], lab["mask"])
                if ws <= 0:
                    continue
                x = G5.encode_x5_v7(dyaw_400_rad(lab))
                if x == 0:
                    continue
                if (side == "left" and x > 0) or (side == "right" and x < 0):
                    continue
                base = make_base_v7(idx, pos_map, series, sid, fi, extra=dict(
                    seg=seg, side=side, cum_yaw=round(cy, 1)))
                if not base or not pitch_ok(base, pmap):
                    continue
                seen.add((sid, fi))
                xm = G5.V7_X5_TO_MILLE[x]
                cand.append(dict(base, action=make_action(xm, 0, ws)))
    n = PB_UNIQUE if tag == "train" else 60
    picked = rr(cand, n)
    rows = []
    for k, b in enumerate(picked):
        r = copy.deepcopy(b)
        r.update(skill="PASS_BY", landmark="the obstacle ahead",
                 think=think_for("passby", "obstacle", b["side"], k),
                 objective_variant=k % 7, trigger="passby")
        rows.extend(B3.make_mirror_pair(r, copy_id=0))
    info = dict(tag=tag, pool=len(cand), picked=len(picked), rows=len(rows), dropped=dict(st))
    print("[pb7/%s] pool=%d picked=%d -> %d 行" % (tag, len(cand), len(picked), len(rows)),
          flush=True)
    return rows, info


def build_stop_v7(v1_rows, idx, pos_map, series, pmap, tag="train"):
    """STOP：用真正 400ms stride=2 历史重建，100% NOOP。"""
    pool, seen = [], set()
    for r in v1_rows:
        if r["skill"] != "STOP":
            continue
        sid = r["sid"]; fi = int(r["fi"])
        if (sid, fi) in seen:
            continue
        base = make_base_v7(idx, pos_map, series, sid, fi)
        if not base or not pitch_ok(base, pmap):
            continue
        seen.add((sid, fi))
        pool.append(base)
    n = STOP_UNIQUE if tag == "train" else 48
    picked = rr(pool, n)
    rows = []
    for k, b in enumerate(picked):
        r = copy.deepcopy(b)
        r.update(skill="STOP", landmark="", action=G5.NATIVE_NOOP,
                 think=think_for("stop", "spot", "", k),
                 objective_variant=k % 7, trigger="stop_arrive")
        rows.extend(B3.make_mirror_pair(r, copy_id=0))
    info = dict(tag=tag, pool=len(pool), picked=len(picked), rows=len(rows))
    print("[stop7/%s] pool=%d picked=%d -> %d 行" % (tag, len(pool), len(picked), len(rows)),
          flush=True)
    return rows, info


def build_explore_v7(idx, pos_map, series, pmap, sids, skip=None, tag="train"):
    """真正 400ms EXPLORE：act[:4] 积分 dyaw + encode_x5_v7 + 真实 0..6 步 W。"""
    skip = set(skip or ())
    cand, seen = [], set()
    for sid in sids:
        if sid not in idx:
            continue
        labs = idx[sid]["lab"]
        for fi in idx[sid]["frames"]:
            if (sid, fi) in seen or (sid, fi) in skip:
                continue
            lab = labs.get(fi)
            if lab is None:
                continue
            ws_real = G5.w_steps_from_act400(lab["act"], lab["mask"])
            if ws_real <= 0:
                continue
            base = make_base_v7(idx, pos_map, series, sid, fi)
            if not base or not pitch_ok(base, pmap):
                continue
            x = G5.encode_x5_v7(dyaw_400_rad(lab))
            seen.add((sid, fi))
            cand.append(dict(base, _x=x, _ws=ws_real))
    n = EX_UNIQUE if tag == "train" else 40
    nz_target = int(round(n * 0.80)); n0 = n - nz_target
    nzp = [b for b in cand if b["_x"] != 0]
    zp = [b for b in cand if b["_x"] == 0]
    pnz = rr(nzp, nz_target); pz = rr(zp, n0)
    rows = []
    for k, b in enumerate(pnz + pz):
        x = b.pop("_x"); ws = b.pop("_ws")
        side = "left" if x < 0 else ("right" if x > 0 else "")
        r = copy.deepcopy(b)
        r.update(skill="EXPLORE", landmark="",
                 action=make_action(G5.V7_X5_TO_MILLE[x], 0, ws),
                 think=think_for("explore_turn" if side else "explore", "", side, k),
                 objective_variant=k % 7, trigger="explore")
        rows.extend(B3.make_mirror_pair(r, copy_id=0))
    info = dict(tag=tag, pool=len(cand), picked_nz=len(pnz), picked_zero=len(pz),
                rows=len(rows), nonzero_ratio=round(len(pnz) / max(1, len(pnz) + len(pz)), 4))
    print("[ex7/%s] pool=%d -> picked(nz=%d z=%d) -> %d 行 nz=%.1f%%"
          % (tag, len(cand), len(pnz), len(pz), len(rows),
             100.0 * len(pnz) / max(1, len(pnz) + len(pz))), flush=True)
    return rows, info


# ---------------------------------------------------------------- 7. VQA（70% 通用空间 + 30% 可通行性）
def build_vqa_v7(vision_train, vision_eval, v5_vqa_path, tag="train"):
    """通用空间 VQA + 可通行性 VQA：

    硬铁律（修 2026-12-15 P0-1/P0-2 缺陷）：
      1. 磁盘**绝不预 swap**！force_mirror=False 与 force_mirror=True 存完全相同的原文 q/a，
         因为 g5_train.py:769-772 会在训练在线同时翻转像素并调用一次 swap_left_right(q/a)。
      2. where_neg 严格从**其他世界**抽与当前画面零实词重叠的真实物体（绝不问本图可见物体）。
      3. train 总量压到 ~1060 行（70% 通用空间 ~740 + 30% 可通行性 ~320）；
         eval 产出 ~150 条不镜像的纯通用空间 VQA（用于 Gate 3 复读率与方位/通堵验收）。
    """
    _v = vision_train if tag == "train" else vision_eval
    vision = list(_v.values()) if isinstance(_v, dict) else list(_v)
    objs_by_world = build_cross_world_neg_pool(vision)
    # 留出 eval 只有 2 个世界；合并 train 物体名池仅做负样本候选（只用字符串名，绝不碰图像）
    if tag == "eval":
        _all_v = list(vision_train.values()) if isinstance(vision_train, dict) else list(vision_train)
        objs_by_world = build_cross_world_neg_pool(_all_v + vision)

    Q_SCENE = ["What is here?", "Describe what you see.", "What can you see in this view?"]
    Q_WHERE = ["Where is the {o}?", "Where can I find the {o}?"]
    Q_BLOCK = ["Is the path straight ahead clear or blocked?",
               "Can I walk straight ahead from here?"]
    Q_DIST = ["How close is the {o}?", "How far away is the {o}?"]

    pair_seq = [0]

    def _emit(v, q, a, kind, open_side=None):
        _sp = v.get("split") or ("eval" if v.get("world") in EVAL_WORLDS else "train")
        pid = pair_seq[0]; pair_seq[0] += 1
        base = dict(img=v["img"], world=v["world"], frame_i=int(v["fi"]),
                    split=_sp, q=q, a=a, kind=kind, open_side=open_side,
                    pair_id=pid, force_mirror=False)
        if tag == "eval":
            return [base]
        # ⚠️ 磁盘保留完全相同的原文 q/a！g5_train.py 在线单次 swap。
        r1 = copy.deepcopy(base)
        r1["force_mirror"] = True
        return [base, r1]

    # 按题型先收候选，再按世界轮转均衡配额
    c_scene, c_wh_l, c_wh_r, c_wh_c, c_wneg = [], [], [], [], []
    c_blk_yes, c_blk_no, c_dist_vc, c_dist_n, c_dist_f = [], [], [], [], []

    for v in sorted(vision, key=lambda x: (x["world"], int(x["fi"]))):
        k = int(v["fi"])
        scene = (v.get("scene") or "").strip()
        lo = _clean_obj(v.get("left_obj"))
        ro = _clean_obj(v.get("right_obj"))
        co = _clean_obj(v.get("center_obj"))
        cdist = (v.get("center_dist") or "").strip()
        blocked = bool(v.get("front_blocked"))
        frame_txt = " ".join([scene, lo, ro, co])

        if scene:
            c_scene.append((v, Q_SCENE[k % len(Q_SCENE)], scene))
        if lo:
            c_wh_l.append((v, Q_WHERE[k % len(Q_WHERE)].replace("{o}", lo), "On the left."))
        if ro:
            c_wh_r.append((v, Q_WHERE[(k + 1) % len(Q_WHERE)].replace("{o}", ro), "On the right."))
        if co:
            c_wh_c.append((v, Q_WHERE[k % len(Q_WHERE)].replace("{o}", co), "In the center."))
        neg_obj = pick_absent_object(v["world"], frame_txt, objs_by_world, k)
        c_wneg.append((v, Q_WHERE[(k + 1) % len(Q_WHERE)].replace("{o}", neg_obj),
                       "Not visible in this view."))
        qb = Q_BLOCK[k % len(Q_BLOCK)]
        if blocked:
            c_blk_yes.append((v, qb, "Blocked."))
        else:
            c_blk_no.append((v, qb, "Clear."))
        if co and cdist in ("very_close", "near", "far"):
            qd = Q_DIST[k % len(Q_DIST)].replace("{o}", co)
            ans_d = {"very_close": "Very close, filling the view.",
                     "near": "Near, a few steps away.",
                     "far": "Far in the distance."}[cdist]
            if cdist == "very_close":
                c_dist_vc.append((v, qd, ans_d))
            elif cdist == "near":
                c_dist_n.append((v, qd, ans_d))
            else:
                c_dist_f.append((v, qd, ans_d))

    key_v = lambda x: x[0]["world"]
    rows = []
    if tag == "train":
        # 目标通用空间唯一题：scene 110 + where 100 (34L/34R/32C) + where_neg 50 + blocked 60 + dist 50 = 370 -> 740 行
        for v, q, a in rr(c_scene, 110, key_v):
            rows.extend(_emit(v, q, a, "scene"))
        for v, q, a in rr(c_wh_l, 34, key_v) + rr(c_wh_r, 34, key_v) + rr(c_wh_c, 32, key_v):
            rows.extend(_emit(v, q, a, "where"))
        for v, q, a in rr(c_wneg, 50, key_v):
            rows.extend(_emit(v, q, a, "where_neg"))
        # blocked 均衡：全收所有 front_blocked 帧（最多 25），其余补 Clear
        blk_y = list(c_blk_yes)[:25]
        blk_n = rr(c_blk_no, max(20, 60 - len(blk_y)), key_v)
        for v, q, a in blk_y + blk_n:
            rows.extend(_emit(v, q, a, "blocked"))
        d_pick = list(c_dist_vc) + rr(c_dist_n, 25, key_v) + rr(c_dist_f, 25 - len(c_dist_vc), key_v)
        for v, q, a in d_pick:
            rows.extend(_emit(v, q, a, "dist"))
    else:
        # eval 纯通用空间 VQA（不镜像，用于 Gate 3 复读检测 & 空间问答评估）
        for v, q, a in rr(c_scene, 40, key_v):
            rows.extend(_emit(v, q, a, "scene"))
        for v, q, a in rr(c_wh_l, 15, key_v) + rr(c_wh_r, 15, key_v) + rr(c_wh_c, 15, key_v):
            rows.extend(_emit(v, q, a, "where"))
        for v, q, a in rr(c_wneg, 20, key_v):
            rows.extend(_emit(v, q, a, "where_neg"))
        for v, q, a in list(c_blk_yes) + rr(c_blk_no, max(10, 25 - len(c_blk_yes)), key_v):
            rows.extend(_emit(v, q, a, "blocked"))
        for v, q, a in list(c_dist_vc) + rr(c_dist_n, 10, key_v) + rr(c_dist_f, 10, key_v):
            rows.extend(_emit(v, q, a, "dist"))

    n_general = len(rows)

    # ---- train 保留 30% 可通行性 VQA（从 v5 force_mirror=False 原文抽，绝不预 swap）----
    if tag == "train":
        n_keep = 160      # 160 * 2 = 320 行（320 / 1060 = 30.2%）
        v5 = B2.rd(v5_vqa_path) if (v5_vqa_path and Path(v5_vqa_path).is_file()) else []
        v5 = [r for r in v5 if r.get("world") not in EVAL_WORLDS
              and not r.get("force_mirror")
              and "img_mirror" not in (r.get("img") or "")]
        seen = set(); uniq = []
        for r in v5:
            key = (r.get("world"), int(r.get("frame_i", 0)), r.get("kind"))
            if key in seen:
                continue
            seen.add(key); uniq.append(r)
        rng = np.random.default_rng(0)
        order = rng.permutation(len(uniq))[:min(n_keep, len(uniq))] if uniq else []
        for i in order:
            r = uniq[int(i)]
            v_stub = dict(img=r["img"], world=r.get("world"),
                          fi=int(r.get("frame_i", 0)), split="train")
            rows.extend(_emit(v_stub, r.get("q") or r.get("question") or "",
                              r.get("a") or r.get("answer") or "",
                              "walkability", open_side=r.get("open_side")))

    kind_cnt = dict(Counter(r.get("kind") for r in rows))
    info = dict(tag=tag, general=n_general, walkability=len(rows) - n_general,
                rows=len(rows), vision_frames=len(vision), kinds=kind_cnt)
    print("[vqa7/%s] general=%d walkability=%d -> %d 行 %s"
          % (tag, n_general, len(rows) - n_general, len(rows), kind_cnt), flush=True)
    return rows, info


def _vqa_no_preswap(rows):
    """校验 VQA 磁盘未预 swap -> 违例对数（必须为 0）。

    正确形态（与 g5_train.py:769-772 对齐）：
      force_mirror=False 与 force_mirror=True 在磁盘上存**完全相同的原文** q/a；
      训练器读入 force_mirror=True 时同时翻转像素并调用一次 swap_left_right(q/a)。
    """
    by = defaultdict(dict)
    for r in rows:
        key = r.get("pair_id") if r.get("pair_id") is not None else (r["img"], r.get("kind"), r.get("q"))
        by[key][bool(r.get("force_mirror"))] = r
    bad = 0
    for _k, pair in by.items():
        if True not in pair or False not in pair:
            continue
        o, m = pair[False], pair[True]
        if m["q"] != o["q"] or m["a"] != o["a"]:
            bad += 1
    return bad


# ---------------------------------------------------------------- 硬断言
def check_think_v7(t, action):
    """v7 思考硬校验 -> (ok, reason)。"""
    if not t:
        return False, "empty"
    if not all(32 <= ord(c) <= 126 for c in t):
        return False, "non_ascii"
    if "<" in t or ">" in t:
        return False, "tag"
    if _TH_BAN.search(t):
        return False, "ban"
    if _TH_HEDGE.search(t):
        return False, "hedge"
    if re.search(r"\d+\s*%", t):
        return False, "percent"
    n = len(_WORD.findall(t))
    if n < 8:
        return False, "too_short"
    if n > 20:
        return False, "too_long"
    x = x5_of(action)
    if x is not None and x != 0:
        lc = len(re.findall(r"\bleft\b", t, re.I))
        rc = len(re.findall(r"\bright\b", t, re.I))
        if x > 0 and lc > 0:
            return False, "dir_left_in_right"
        if x < 0 and rc > 0:
            return False, "dir_right_in_left"
    y = y5_of(action)
    if y is not None and y != 0:
        low = t.lower()
        up_words = re.search(r"\b(raise|lift|upward|higher|up to level|back up)\b", low)
        dn_words = re.search(r"\b(lower|drop|down|downward|back down)\b", low)
        if y < 0 and dn_words and not up_words:
            return False, "pitch_sign"
        if y > 0 and up_words and not dn_words:
            return False, "pitch_sign"
    return True, None


def assert_v7(tr, ev, pmap, vqa_rows=None):
    tw = {r["world"] for r in tr if r.get("world")}
    assert not (tw & set(EVAL_WORLDS)), "零世界泄露: %s" % sorted(tw & set(EVAL_WORLDS))
    print("  [assert] 零世界泄露 OK: train=%d worlds" % len(tw))

    # 1. X/Y 值域（v7 400ms 表），含全部 hist_acts！
    XOK = set(G5.V7_X5_TO_MILLE.values()); YOK = set(G5.V7_Y5_TO_MILLE.values())
    bx = by = bhx = bhy = 0
    for r in tr + ev:
        a = eff_action(r)
        m = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)\s+(-?\d+)", a)
        assert m, "动作格式异常: %s" % a
        if int(m.group(1)) not in XOK: bx += 1
        if int(m.group(2)) not in YOK: by += 1
        for ha in (r.get("hist_acts") or []):
            hm = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)\s+(-?\d+)", ha or "")
            if not hm:
                bhx += 1
                continue
            if int(hm.group(1)) not in XOK: bhx += 1
            if int(hm.group(2)) not in YOK: bhy += 1
    assert bx == 0 and by == 0, "动作 X 越界 %d / Y 越界 %d" % (bx, by)
    assert bhx == 0 and bhy == 0, "历史动作 X 越界 %d / Y 越界 %d（疑似混入旧 200ms ±55/±160）" % (bhx, bhy)
    print("  [assert] 当前 + 历史动作 X/Y 100%% ∈ v7 400ms 5 档 %s / %s" % (sorted(XOK), sorted(YOK)))

    # 2. L == R
    for s in G5.SKILLS:
        sub = [r for r in tr if r["skill"] == s]
        assert sub, "技能 %s 为空" % s
        xs = [x5_of(eff_action(r)) for r in sub]
        nl = sum(1 for v in xs if v is not None and v < 0)
        nr = sum(1 for v in xs if v is not None and v > 0)
        assert nl == nr, "%s L:R 非 1:1 (=%d:%d)" % (s, nl, nr)
    print("  [assert] 六技能 L==R 严格 1:1")

    # 3. W 步数分布 0..6（打破非 0 即 6）
    wd = Counter(w_steps(eff_action(r)) for r in tr)
    print("  [assert] W 步数分布 %s" % dict(sorted(wd.items())))
    mid = sum(v for k, v in wd.items() if 1 <= k <= 5)
    assert mid > 0, "W 步数没有 1..5 中间档"

    # 4. 到达自停
    arr = [r for r in tr if r.get("trigger") == "goto_arrive"]
    assert arr, "缺少 GOTO 到达自停子池"
    assert all(eff_action(r) == G5.NATIVE_NOOP for r in arr), "到达自停非 NOOP"
    assert all((r.get("landmark") or "").lower() != "target" for r in arr), "到达自停仍有泛词 target"
    print("  [assert] GOTO 到达自停 n=%d 100%% NOOP（真实地标）" % len(arr))

    # 5. 视野外扫视 keep_history + W=0
    sc = [r for r in tr if r.get("trigger") == "goto_scan"]
    assert sc, "缺少 GOTO 扫视子池"
    assert all(r.get("keep_history") for r in sc), "扫视未全 keep_history"
    assert all(w_steps(eff_action(r)) == 0 for r in sc), "扫视未全 W=0"
    print("  [assert] GOTO 扫视 n=%d keep_history + W=0" % len(sc))

    # 6. 贴墙/急转松 W：必须 W=0、X!=0、占比 >= 5%、覆盖 3 技能
    bl = [r for r in tr if r.get("trigger") == "blocked_wall"]
    assert bl, "缺少贴墙松 W 子池"
    assert all(w_steps(eff_action(r)) == 0 for r in bl), "贴墙帧未松 W"
    assert all(x5_of(eff_action(r)) not in (None, 0) for r in bl), "贴墙帧存在 X==0"
    bls = Counter(r["skill"] for r in bl)
    assert len(bls) >= 3, "贴墙子池未覆盖 3 技能: %s" % dict(bls)
    assert len(bl) / len(tr) >= 0.05, "贴墙松 W 占比 %.2f%% < 5%%" % (100.0 * len(bl) / len(tr))
    print("  [assert] 贴墙/急转松 W n=%d (%.1f%%) 100%% W=0 & X!=0 覆盖 %s"
          % (len(bl), 100.0 * len(bl) / len(tr), dict(bls)))

    # 7. 同图双目标
    du = [r for r in tr if r.get("trigger") == "dual_goto"]
    assert du, "缺少同图双目标子池"
    print("  [assert] 同图双目标 GOTO n=%d" % len(du))

    # 8. LOOK_AT 0% W
    la = [r for r in tr if r["skill"] == "LOOK_AT"]
    assert all(w_steps(eff_action(r)) == 0 for r in la), "LOOK_AT 含 W"
    print("  [assert] LOOK_AT n=%d 0%% W" % len(la))

    # 9. STOP NOOP
    st = [r for r in tr if r["skill"] == "STOP"]
    assert all(r["action"] == G5.NATIVE_NOOP for r in st), "STOP 非 NOOP"
    print("  [assert] STOP n=%d 100%% NOOP" % len(st))

    # 10. cadence + objective_variant + 无 zerohist_only
    assert all(int(r.get("cadence_ms") or 0) == CADENCE_MS for r in tr), "cadence_ms 缺失"
    assert all(r.get("objective_variant") is not None for r in tr), "objective_variant 缺失"
    assert all(r.get("think_on_zerohist_only") is False for r in tr), "仍有 think_on_zerohist_only=True"
    print("  [assert] cadence_ms=400 / objective_variant / 无 zerohist_only")

    # 11. 思考覆盖 + 合法
    nth = sum(1 for r in tr if (r.get("think") or "").strip())
    ratio = 100.0 * nth / len(tr)

    def eff_think(r):
        t = r.get("think") or ""
        return G5.swap_left_right(t) if r.get("force_mirror") else t

    bad = []
    for r in tr + ev:
        t = eff_think(r)
        if not t:
            continue
        ok, why = check_think_v7(t, eff_action(r))
        if not ok:
            bad.append((r["sid"], r["fi"], r["skill"], why, t))
    assert not bad, "%d 条思考非法: %s" % (len(bad), bad[:3])
    assert ratio >= 85.0, "思考覆盖率 %.1f%% < 85%%" % ratio
    print("  [assert] 思考 n=%d (%.1f%%) 100%% 合法" % (nth, ratio))

    # 12. VQA 未预 swap + where_neg 零自相矛盾
    if vqa_rows:
        bad_swap = _vqa_no_preswap(vqa_rows)
        assert bad_swap == 0, "%d 对 VQA 磁盘被预 swap（会与 g5_train.py 双翻）" % bad_swap
        by_img_where = defaultdict(set)
        for r in vqa_rows:
            if r.get("kind") == "where":
                by_img_where[r["img"]].add(r["q"].lower())
        neg_clash = sum(1 for r in vqa_rows
                        if r.get("kind") == "where_neg"
                        and r["q"].lower() in by_img_where[r["img"]])
        assert neg_clash == 0, "%d 条 where_neg 与同图 where 问题自相矛盾" % neg_clash
        print("  [assert] VQA n=%d 磁盘 0 预 swap / where_neg 0 自相矛盾" % len(vqa_rows))

    # 13. 动作合法
    bad_a = [r for r in tr + ev if not G5.action_is_valid(eff_action(r))]
    assert not bad_a, "%d 条动作非法" % len(bad_a)
    print("  [assert] 动作 100%% 合法")

    return dict(n_think=nth, think_ratio=round(ratio, 2),
                w_dist={str(k): v for k, v in sorted(wd.items())},
                n_arrive=len(arr), n_scan=len(sc), n_blocked=len(bl),
                n_dual=len(du), skills=dict(Counter(r["skill"] for r in tr)))


# ---------------------------------------------------------------- scene 跨世界复制检测
def filter_copied_scenes(vision):
    """同一 scene 文本出现在 >=2 个不同 world -> 判为复制错误，丢弃。"""
    by_scene = defaultdict(set)
    for (_sid, _fi), v in vision.items():
        s = (v.get("scene") or "").strip().lower()
        if s:
            by_scene[s].add(v.get("world"))
    bad = {s for s, ws in by_scene.items() if len(ws) >= 2}
    if not bad:
        return vision, 0
    out = {}
    dropped = 0
    for k, v in vision.items():
        s = (v.get("scene") or "").strip().lower()
        if s in bad:
            dropped += 1
            continue
        out[k] = v
    print("[vision] 跨世界复制 scene 丢弃 %d 帧（%d 种重复文本）" % (dropped, len(bad)),
          flush=True)
    return out, dropped


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-assert", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    idx = B1.load_dataset_index()
    pos_map = build_pos_map(idx)
    print("[load] %d sessions" % len(idx), flush=True)

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ag", Path(__file__).resolve().parent / "audit_g5_geom.py")
    ag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ag)

    all_sids = list(dict.fromkeys(list(TRAIN_SIDS) + list(EVAL_SIDS)))
    cache = {}
    pmap = V4.build_pitch_map(all_sids, idx, streams_cache=cache)
    series = V4.build_pitch_series(all_sids, idx, streams_cache=cache)

    goto_frames = B2.rd(ROOT / ".tmp" / "g5_geom_audit" / "goto_frames.jsonl")
    pack_lm = load_pack_landmarks()
    v1_tr = B2.rd(V1 / "g5_train_v1_clean.jsonl")
    v1_ev = B2.rd(V1 / "g5_eval_v1_clean.jsonl")

    vis_tr, drop_tr = filter_copied_scenes(load_vision(out / "v7_vision_labels.jsonl"))
    vis_ev, drop_ev = filter_copied_scenes(load_vision(out / "v7_eval_vision_labels.jsonl"))
    assert not ({v["world"] for v in vis_tr.values()} & set(EVAL_WORLDS)), "训练标注混入留出世界"
    assert all(v["world"] in EVAL_WORLDS for v in vis_ev.values()), "eval 标注含非留出世界"
    objs_tr = build_cross_world_neg_pool(list(vis_tr.values()))
    objs_all = build_cross_world_neg_pool(list(vis_tr.values()) + list(vis_ev.values()))

    # ---- Train ----
    dual_tr, dual_stat = build_dual_target_v7(idx, pos_map, vis_tr, series, pmap, set(TRAIN_SIDS), "train")
    arr_tr, arr_stat = build_goto_arrive_v7(idx, pos_map, goto_frames, pack_lm, vis_tr, series, pmap, set(TRAIN_SIDS), "train")
    sc_tr, sc_stat = build_goto_scan_v7(idx, pos_map, goto_frames, pack_lm, objs_tr, series, pmap, set(TRAIN_SIDS), "train")
    blk_tr, blk_stat = build_blocked_v7(idx, pos_map, vis_tr, series, pmap, set(TRAIN_SIDS), "train")
    fp_tr, fp_stat = build_follow_v7(idx, pos_map, series, pmap, TRAIN_SIDS, "train")
    pr_tr, pr_stat = build_pr_v7(idx, pos_map, series, pmap, TRAIN_SIDS, "train")
    pb_tr, pb_stat = build_passby_v7(idx, pos_map, ag, series, pmap, rng, TRAIN_SIDS, "train")
    st_tr, st_stat = build_stop_v7(v1_tr, idx, pos_map, series, pmap, "train")
    _skip = {(r["sid"], int(r["fi"])) for r in fp_tr + blk_tr}
    ex_tr, ex_stat = build_explore_v7(idx, pos_map, series, pmap, TRAIN_SIDS, _skip, "train")

    tr = dual_tr + arr_tr + sc_tr + blk_tr + fp_tr + pr_tr + pb_tr + st_tr + ex_tr
    for r in tr:
        r["cadence_ms"] = CADENCE_MS
        r.setdefault("objective_variant", 0)
        r["think_on_zerohist_only"] = False

    # ---- Eval ----
    dual_ev, dual_stat_ev = build_dual_target_v7(idx, pos_map, vis_ev, series, pmap, set(EVAL_SIDS), "eval")
    arr_ev, arr_stat_ev = build_goto_arrive_v7(idx, pos_map, goto_frames, pack_lm, vis_ev, series, pmap, set(EVAL_SIDS), "eval")
    sc_ev, sc_stat_ev = build_goto_scan_v7(idx, pos_map, goto_frames, pack_lm, objs_all, series, pmap, set(EVAL_SIDS), "eval")
    blk_ev, blk_stat_ev = build_blocked_v7(idx, pos_map, vis_ev, series, pmap, set(EVAL_SIDS), "eval")
    fp_ev, fp_stat_ev = build_follow_v7(idx, pos_map, series, pmap, EVAL_SIDS, "eval")
    pr_ev, pr_stat_ev = build_pr_v7(idx, pos_map, series, pmap, EVAL_SIDS, "eval")
    pb_ev, pb_stat_ev = build_passby_v7(idx, pos_map, ag, series, pmap, rng, EVAL_SIDS, "eval")
    st_ev, st_stat_ev = build_stop_v7(v1_ev, idx, pos_map, series, pmap, "eval")
    _skip_ev = {(r["sid"], int(r["fi"])) for r in fp_ev + blk_ev}
    ex_ev, ex_stat_ev = build_explore_v7(idx, pos_map, series, pmap, EVAL_SIDS, _skip_ev, "eval")

    ev = dual_ev + arr_ev + sc_ev + blk_ev + fp_ev + pr_ev + pb_ev + st_ev + ex_ev
    for r in ev:
        r["cadence_ms"] = CADENCE_MS
        r.setdefault("objective_variant", 0)
        r["think_on_zerohist_only"] = False

    # ---- VQA ----
    vqa_tr, vqa_stat = build_vqa_v7(vis_tr, vis_ev, str(V5 / "vqa_train_v5.jsonl"), "train")
    vqa_ev, vqa_stat_ev = build_vqa_v7(vis_tr, vis_ev, str(V5 / "vqa_train_v5.jsonl"), "eval")
    B2.wr(out / "vqa_train_v7.jsonl", vqa_tr)
    B2.wr(out / "vqa_eval_v7.jsonl", vqa_ev)

    # ---- 断言 + 落盘 ----
    asserts = {}
    if not a.skip_assert:
        print("[assert] v7 硬断言 ...", flush=True)
        asserts = assert_v7(tr, ev, pmap, vqa_tr) or {}
        print("[assert] v7 全部硬断言 100%% 通过！", flush=True)

    tr_sorted = sorted(tr, key=lambda r: (r["skill"], r["sid"], int(r["fi"]),
                                          bool(r.get("force_mirror")),
                                          int(r.get("copy_id", 0))))
    B2.wr(out / "g5_train_v7_clean.jsonl", tr_sorted)
    B2.wr(out / "g5_eval_v7_clean.jsonl", ev)

    man = dict(
        version="g5_v7_fixed", cadence_ms=CADENCE_MS, hist_stride=HIST_STRIDE,
        train=len(tr), eval=len(ev),
        n_vqa_train=len(vqa_tr), n_vqa_eval=len(vqa_ev),
        skills_train=dict(Counter(r["skill"] for r in tr)),
        skills_eval=dict(Counter(r["skill"] for r in ev)),
        trigger_train=dict(Counter(r.get("trigger") for r in tr)),
        unique_frames_train={s: len({(r["sid"], int(r["fi"])) for r in tr
                                     if r["skill"] == s}) for s in G5.SKILLS},
        train_worlds=sorted({r["world"] for r in tr if r.get("world")}),
        eval_worlds=list(EVAL_WORLDS),
        leak_assert="train_worlds ∩ eval_worlds == ∅ (passed)",
        vision=dict(train=len(vis_tr), eval=len(vis_ev),
                    dropped_copied_train=drop_tr, dropped_copied_eval=drop_ev),
        dual_target=dual_stat, dual_target_eval=dual_stat_ev,
        goto_arrive=arr_stat, goto_arrive_eval=arr_stat_ev,
        goto_scan=sc_stat, goto_scan_eval=sc_stat_ev,
        blocked_wall=blk_stat, blocked_wall_eval=blk_stat_ev,
        follow_path=fp_stat, follow_path_eval=fp_stat_ev,
        pitch_recovery=pr_stat, pitch_recovery_eval=pr_stat_ev,
        pass_by=pb_stat, pass_by_eval=pb_stat_ev,
        stop=st_stat, stop_eval=st_stat_ev,
        explore=ex_stat, explore_eval=ex_stat_ev,
        vqa=vqa_stat, vqa_eval=vqa_stat_ev,
        asserts=asserts,
    )
    (out / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] train=%d eval=%d vqa=%d/%d -> %s"
          % (len(tr), len(ev), len(vqa_tr), len(vqa_ev), out), flush=True)
    return man


if __name__ == "__main__":
    main()
