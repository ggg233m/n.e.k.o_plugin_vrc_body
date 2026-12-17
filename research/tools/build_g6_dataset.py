# -*- coding: utf-8 -*-
r"""G6 数据集构建：故事板驱动 + 自然语言目标 + 空 think + 真实 400ms 动作。

八条硬设计规则（全部有硬断言 + 写进 manifest.json）：
  1. 动作通道 100% 空 <think>（think = ""）
  2. 严格零世界泄漏（8 train / 2 eval，世界不交）
  3. 废除 rem<=0.8m 伪到达；只认 VLM 的 center+very_close；
     硬断言 goto_center_forward >= 2.0 * goto_arrive
  4. 自然语言短目标 + 解禁地形/区域目标词
  5. LOOK_AT 居中即停硬平衡（look_still 占 35%~45%）；全技能真实 Y 监督；
     pitch_recovery 仅 |pitch|>=32 且 VLM 说在抬头/低头，<= 240 行
  6. 真实 front_blocked 避障（单帧克隆 <= 2）；goto_scan 占 GOTO 5%~10%
  7. 目标 ~9000~11500 行训练（1:1 镜像），eval ~1400~2000 行；前 3 大世界 <= 52%
  8. VQA ~2000~2400 训练行，磁盘存未镜像原文；walkability <= 12%

用法：
  .venv_xpu\Scripts\python.exe research/tools/build_g6_dataset.py
  .venv_xpu\Scripts\python.exe research/tools/build_g6_dataset.py \
      --storyboards-dir .tmp/g6_vlm_labels --out-dir .tmp/g6_dataset
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_g5_dataset as B1        # noqa: E402
import build_g5_dataset_v4 as V4     # noqa: E402
import g5_protocol as G5             # noqa: E402

TRAIN_SIDS = V4.TRAIN_SIDS
EVAL_SIDS = V4.EVAL_SIDS
EVAL_WORLDS = V4.EVAL_WORLDS
CADENCE_MS = 400
HIST_STRIDE = 2

# 目标词过滤：只挡"空/无意义/自带方位"的短语，绝不拉黑地形词
_BAD_TARGETS = {"", "none", "nothing", "unknown", "n/a", "na", "null"}
_LR_WORD = re.compile(r"\b(left|right)\b", re.I)

# 轨迹一致性过滤阈值
DIRTY_TURN_DEG = 45.0     # 人类实际转了 >45° 且与目标方位相反 -> 脏帧


def rd(p):
    p = Path(p)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def wr(p, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def clean_target_name(name):
    """G6 目标词清洗：只挡空/无意义/自带方位词；**不拉黑地形词**。"""
    s = " ".join(str(name or "").split())
    if not s:
        return ""
    low = s.lower().strip(" .")
    if low in _BAD_TARGETS:
        return ""
    if _LR_WORD.search(s):
        return ""
    return s


def norm_obj(text):
    return G5.normalize_g6_objective(text)


# ================================================================ 动作编码（真实 400ms）
def _lab(idx, sid, fi):
    return (idx[sid].get("lab") or {}).get(int(fi))


def real_400ms(idx, sid, fi):
    """-> (x5, y5, w_steps) 来自真实 act[:4] 与 HMD dpitch。"""
    rec = _lab(idx, sid, fi)
    if rec is None:
        return 0, 0, 0
    a = np.asarray(rec["act"], float)
    m = np.asarray(rec["mask"], float)
    om = a[:4, 2]
    valid = m[:4] > 0 if m.shape[0] >= 4 else np.ones(min(a.shape[0], 4), bool)
    dyaw = float(np.sum(om[valid])) * 0.1 if valid.any() else 0.0
    x5 = G5.encode_x5_v7(dyaw)
    w = G5.w_steps_from_act400(a, m)
    return int(x5), 0, int(w)




def _dpitch_y5(idx, pmap, sid, fi, stride=HIST_STRIDE):
    """未来 400ms 真实俯仰变化 -> v7 的 5 档 Y（与 act[:4] 未来 400ms 严格对齐）。

    ⚠️ 动作是 t -> t+0.4s 的**未来**变化（p_next - p_now），不是过去（p_now - p_prev）。
    pmap 键不连续时在 idx[sid]["frames"] 里找真实的后 stride 帧。
    """
    if pmap is None or sid not in idx:
        return 0
    frames = idx[sid]["frames"]
    pos = {f: i for i, f in enumerate(frames)}
    i = pos.get(int(fi))
    if i is None or i + stride >= len(frames):
        return 0
    p_now = pmap.get((sid, int(fi)))
    p_next = pmap.get((sid, int(frames[i + stride])))
    if p_now is None or p_next is None:
        return 0
    return G5.encode_y5_v7(np.radians(float(p_next) - float(p_now)))

def make_action(x5, y5, w_steps):
    groups = (["W"] * int(np.clip(w_steps, 0, 6))) + ([""] * (6 - int(np.clip(w_steps, 0, 6))))
    return "%s%d %d 0 ; %s%s" % (G5.ACTION_START,
                                 G5.V7_X5_TO_MILLE[int(np.clip(x5, -2, 2))],
                                 G5.V7_Y5_TO_MILLE[int(np.clip(y5, -2, 2))],
                                 " ; ".join(groups), G5.ACTION_END)


def make_action_mille(xmille, ymille, w_steps):
    groups = (["W"] * int(np.clip(w_steps, 0, 6))) + ([""] * (6 - int(np.clip(w_steps, 0, 6))))
    return "%s%d %d 0 ; %s%s" % (G5.ACTION_START, int(xmille), int(ymille),
                                 " ; ".join(groups), G5.ACTION_END)


def hist_of(idx, sid, fi, n=5, stride=HIST_STRIDE):
    """stride=2 的 5 帧历史（= 2.0s）。"""
    frames = idx[sid]["frames"]
    pos = {f: i for i, f in enumerate(frames)}
    if int(fi) not in pos:
        return [], []
    i = pos[int(fi)]
    imgs, acts = [], []
    for k in range(n, 0, -1):
        j = i - k * stride
        if j < 0:
            continue
        f = frames[j]
        rec = B1.make_record(idx, sid, f, "FOLLOW_PATH", rem_dist=None)
        if not rec:
            continue
        x5, y5, w = real_400ms(idx, sid, f)
        imgs.append(rec["img"])
        acts.append(make_action(x5, y5, w))
    return imgs, acts


def base_row(idx, sid, fi, **kw):
    """统一的行骨架：think 恒为空、cadence 400、hist stride 2。"""
    rec = B1.make_record(idx, sid, int(fi), "FOLLOW_PATH", rem_dist=None)
    if not rec:
        return None
    hi, ha = hist_of(idx, sid, fi)
    row = dict(sid=sid, fi=int(fi), img=rec["img"], world=rec["world"],
               split=rec["split"], hist_imgs=hi, hist_acts=ha,
               side="", rem_dist=None, cadence_ms=CADENCE_MS,
               hist_stride=HIST_STRIDE, think="", force_mirror=False)
    row.update(kw)
    return row


def mirror_pair(rows):
    """1:1 镜像：原文 force_mirror=False，副本 True。

    ⚠️ 磁盘上**绝不预镜像**（与 v6/v7 一致）：
      - action 存**原始未取反**文本，训练器在 force_mirror=True 时自己调
        mirror_action_text 取反一次；
      - objective_text 存原始文本，训练器自己 swap_left_right 一次。
    旧实现在这里就 mirror_action_text 了，导致训练时被**二次取反**，
    镜像行标签方向全反（2026-12-15 审计实测 2251 对 X!=0 全部有毒）。
    """
    out = []
    for r in rows:
        a = copy.deepcopy(r)
        a["force_mirror"] = False
        a["copy_id"] = 0
        b = copy.deepcopy(r)
        b["force_mirror"] = True
        b["copy_id"] = 0
        # 保持 action / objective_text 原样（在线单次镜像）
        out.append(a)
        out.append(b)
    return out




def _balance_worlds(rows, max_top3=0.52, max_iter=3000):
    """削峰：反复砍掉最大的世界里"整对"样本，直到前 3 大世界占比 <= max_top3。

    只按 pair_key 成对删除，保证 force_mirror 1:1 不被破坏。
    """
    if not rows:
        return rows
    by = defaultdict(list)
    for r in rows:
        k = (r["sid"], int(r["fi"]), r["skill"], r.get("trigger"),
             r.get("landmark"), r.get("side"))
        by[k].append(r)
    groups = list(by.values())

    def _top3(gs):
        c = Counter()
        for g in gs:
            for r in g:
                c[r.get("world") or ""] += 1
        n = sum(c.values()) or 1
        return sum(v for _k, v in c.most_common(3)) / float(n)

    for _ in range(int(max_iter)):
        if _top3(groups) <= max_top3:
            break
        c = Counter()
        for g in groups:
            for r in g:
                c[r.get("world") or ""] += 1
        if not c:
            break
        big_world = c.most_common(1)[0][0]
        # 优先砍 dual_* （体量最大、最可替代），保护 scan/arrive/blocked/pitch 稀缺池
        PREF = ("dual_goto", "dual_goto_center", "dual_look", "lookat_still",
                "vertical_pitch", "traj")
        cand = []
        for i, g in enumerate(groups):
            if not g or (g[0].get("world") or "") != big_world:
                continue
            tg = g[0].get("trigger") or ""
            prio = PREF.index(tg) if tg in PREF else len(PREF) + 1
            cand.append((-prio, len(g), i))
        cand.sort(reverse=True)
        if not cand:
            break
        if not cand:
            break
        groups.pop(cand[0][2])
    out = []
    for g in groups:
        out.extend(g)
    return out

def _trim_pairs(rows, quota):
    """按 (sid, fi, skill, trigger, landmark) 成对裁剪，保证 force_mirror 1:1。"""
    if quota <= 0 or len(rows) <= quota:
        return rows
    by = defaultdict(list)
    for r in rows:
        k = (r["sid"], int(r["fi"]), r["skill"], r.get("trigger"),
             r.get("landmark"), r.get("side"))
        by[k].append(r)
    keys = sorted(by)
    out = []
    i = 0
    while len(out) < quota and keys:
        k = keys[i % len(keys)]
        i += 1
        grp = by[k]
        if not grp:
            continue
        if len(out) + len(grp) > quota and len(out) > 0:
            # 放不下整组就跳过它（保持成对）
            if i > len(keys) * 4:
                break
            continue
        out.extend(grp)
        by[k] = []
        if i > len(keys) * 4:
            break
    return out


def rr(rows, n, key=lambda r: r["world"], seed=0):
    """世界 round-robin 均衡取 n 条。"""
    if n <= 0 or not rows:
        return []
    by = defaultdict(list)
    for r in rows:
        by[key(r)].append(r)
    for w in by:
        by[w].sort(key=lambda r: (r["sid"], int(r["fi"])))
    worlds = sorted(by)
    out, i = [], 0
    while len(out) < n and any(by[w] for w in worlds):
        w = worlds[i % len(worlds)]
        i += 1
        if by[w]:
            out.append(by[w].pop(0))
    return out


# ================================================================ 自然语言目标模板
NL_OBJ = ("Go to the {o}.", "Walk toward the {o}.", "Head to the {o}.",
          "Move toward the {o}.", "Approach the {o}.")
GOTO_OBJ = ("Navigate to the {o} and keep moving toward it.",
            "Keep the {o} centered and walk forward.",
            "Turn until the {o} is centered, then advance.",
            "Aim at the {o} and keep walking toward it.")
LOOK_OBJ = ("Look at the {o}.",
            "Turn in place to face the {o}.",
            "Face the {o} without walking.",
            "Center the {o} in view and stand still.")
LOOK_UP_OBJ = ("Look up at the {o}.",
               "Tilt your view up to face the {o} without walking.",
               "Raise your gaze to the {o} and stand still.")
LOOK_DOWN_OBJ = ("Look down at the {o}.",
                 "Tilt your view down to face the {o} without walking.",
                 "Lower your gaze to the {o} and stand still.")
STOP_OBJ = ("Stop moving immediately.",
            "Stand still and do not move.",
            "Halt right here and release all keys.",
            "Stay in place without walking or turning.")
PASSBY_OBJ = ("Steer around the {o} on its {side} side and keep walking.",
              "Pass the {o} on the {side} side while moving forward.",
              "Go around the {o} to the {side} and continue ahead.")


def nl_objective(obj, k=0):
    return norm_obj(NL_OBJ[int(k) % len(NL_OBJ)].format(o=obj))


def goto_objective(obj, k=0):
    return norm_obj(GOTO_OBJ[int(k) % len(GOTO_OBJ)].format(o=obj))


def look_objective(obj, k=0):
    return norm_obj(LOOK_OBJ[int(k) % len(LOOK_OBJ)].format(o=obj))


def look_vertical_objective(obj, y5, k=0):
    tpl = LOOK_UP_OBJ if int(y5) < 0 else LOOK_DOWN_OBJ
    return norm_obj(tpl[int(k) % len(tpl)].format(o=obj))


def stop_objective(k=0):
    return norm_obj(STOP_OBJ[int(k) % len(STOP_OBJ)])


def passby_objective(obj, side, k=0):
    return norm_obj(PASSBY_OBJ[int(k) % len(PASSBY_OBJ)].format(o=obj, side=side))


# ================================================================ 故事板索引
def load_storyboards(storyboards_dir, split):
    """-> list of dict(clip_id, sid, world, fis, label)。只读，绝不写回。"""
    p = Path(storyboards_dir) / ("storyboards_%s.jsonl" % split)
    out = []
    for r in rd(p):
        if not r.get("ok", True):
            continue
        lb = r.get("label")
        if not isinstance(lb, dict):
            continue
        pf = lb.get("per_frame") or []
        fis = [int(x.get("fi", -1)) for x in pf]
        if len(fis) != len(r.get("fis") or fis):
            fis = [int(x) for x in (r.get("fis") or fis)]
        out.append(dict(clip_id=r.get("clip_id"), sid=r.get("sid"),
                        world=r.get("world"), fis=fis, label=lb,
                        bucket=r.get("bucket")))
    return out


def iter_frames(sbs):
    """-> [(sb, frame_dict)]"""
    for sb in sbs:
        for fr in (sb["label"].get("per_frame") or []):
            yield sb, fr


# ================================================================ 子池 1：双目标对比
def build_dual_target(idx, sbs, v7_vision, sids, rng, want_rows):
    """同图双目标：~50% 自然语言目标 + ~50% 标准 GOTO 句式。"""
    cand = []
    seen = set()

    def _add(sid, fi, lo, ro, co, blocked, cdist, scene=""):
        if sid not in sids:
            return
        if not lo or not ro or lo == ro:
            return
        k = (sid, int(fi))
        if k in seen:
            return
        seen.add(k)
        cand.append(dict(sid=sid, fi=int(fi), lo=lo, ro=ro, co=co,
                         blocked=bool(blocked), cdist=(cdist or ""), scene=scene,
                         world=(idx[sid]["world"] if sid in idx else "")))

    for sb, fr in iter_frames(sbs):
        if fr.get("target_visible") is False and sb["label"].get("goal_type") == "aimless":
            continue
        _add(sb["sid"], fr.get("fi"),
             clean_target_name(fr.get("left_obj")),
             clean_target_name(fr.get("right_obj")),
             clean_target_name(fr.get("center_obj")),
             fr.get("front_blocked"), fr.get("target_dist"),
             sb["label"].get("clip_summary") or "")
    for v in v7_vision:
        _add(v["sid"], v["fi"],
             clean_target_name(v.get("left_obj")),
             clean_target_name(v.get("right_obj")),
             clean_target_name(v.get("center_obj")),
             v.get("front_blocked"), v.get("center_dist"), v.get("scene") or "")

    # want_rows 是"本子池最终行数"；每帧约产 4 行（goto_l/goto_r）+ 2~4（center）
    # + 4（look_lr），故帧数按 /10 估。
    picked = rr(cand, min(len(cand), max(1, want_rows // 10)), seed=0)
    rows, st = [], Counter()
    for k, c in enumerate(picked):
        use_nl = (k % 2 == 0)
        for tag, obj, xm_base in (("left", c["lo"], -90), ("right", c["ro"], 90)):
            r = base_row(idx, c["sid"], c["fi"], skill="GOTO", landmark=obj,
                         side=tag, trigger="dual_goto",
                         objective_text=(nl_objective(obj, k) if use_nl
                                         else goto_objective(obj, k)))
            if r is None:
                continue
            xm = xm_base if (k % 5 != 0) else (xm_base * 265 // 90)
            ws = 0 if c["blocked"] else 6
            r["action"] = make_action_mille(xm, 0, ws)
            r["objective_kind"] = "nl" if use_nl else "goto"
            rows.extend(mirror_pair([r]))
            st["goto_" + tag] += 2
        if c["co"] and c["cdist"] != "very_close" and not c["blocked"]:
            r = base_row(idx, c["sid"], c["fi"], skill="GOTO", landmark=c["co"],
                         trigger="dual_goto_center",
                         objective_text=(nl_objective(c["co"], k + 1) if use_nl
                                         else goto_objective(c["co"], k + 1)))
            if r is not None:
                r["action"] = make_action_mille(0, 0, 6)
                r["objective_kind"] = "nl" if use_nl else "goto"
                rows.extend(mirror_pair([r]))
                st["goto_center_forward"] += 2
        # LOOK_AT 左右：只取一侧（左右交替），严格用 LOOK_OBJ（绝不混用 "Go to" 导致 W=0/W=6 冲突）
        tag, obj, xm = (("left", c["lo"], -90) if k % 2 == 0
                        else ("right", c["ro"], 90))
        if obj:
            r = base_row(idx, c["sid"], c["fi"], skill="LOOK_AT", landmark=obj,
                         side=tag, trigger="dual_look",
                         objective_text=(look_objective(obj, k) if use_nl else ""))
            if r is not None:
                r["action"] = make_action_mille(xm, 0, 0)
                rows.extend(mirror_pair([r]))
                st["look_lr"] += 2
    return rows, dict(st), len(cand)


# ================================================================ 子池 2：真到达停 / 视野外扫视
def build_arrive(idx, sbs, v7_vision, sids):
    """只认 VLM 明确 center + very_close（或 v7 very_close + 具体 center_obj）。"""
    cand, seen = [], set()
    for sb, fr in iter_frames(sbs):
        if sb["sid"] not in sids:
            continue
        if not fr.get("target_visible"):
            continue
        if fr.get("target_h") != "center" or fr.get("target_dist") != "very_close":
            continue
        obj = clean_target_name(fr.get("center_obj"))
        if not obj:
            continue
        k = (sb["sid"], int(fr["fi"]))
        if k in seen:
            continue
        seen.add(k)
        cand.append((sb["sid"], int(fr["fi"]), obj))
    for v in v7_vision:
        if v["sid"] not in sids:
            continue
        if v.get("center_dist") != "very_close":
            continue
        obj = clean_target_name(v.get("center_obj"))
        if not obj:
            continue
        k = (v["sid"], int(v["fi"]))
        if k in seen:
            continue
        seen.add(k)
        cand.append((v["sid"], int(v["fi"]), obj))
    rows = []
    for k, (sid, fi, obj) in enumerate(cand):
        r = base_row(idx, sid, fi, skill="GOTO", landmark=obj,
                     trigger="goto_arrive",
                     objective_text=nl_objective(obj, k))
        if r is None:
            continue
        r["action"] = G5.NATIVE_NOOP
        rows.extend(mirror_pair([r]))
    return rows, len(cand)


def build_scan(idx, sbs, sids, cap_ratio=0.08):
    """视野外扫视：VLM 说 target_visible=False 的真实帧，W=0 + ±265。"""
    L, R = [], []
    seen = set()
    for sb, fr in iter_frames(sbs):
        if sb["sid"] not in sids:
            continue
        if fr.get("target_visible") is not False:
            continue
        obj = clean_target_name(sb["label"].get("target_name"))
        if not obj:
            continue
        k = (sb["sid"], int(fr["fi"]))
        if k in seen:
            continue
        seen.add(k)
        # ⚠️ target_visible=False 时 target_h 规范上必为 "none"，不能用来定侧。
        # 用确定性哈希 50/50 分左右，保证 L:R 严格 1:1。
        u = G5._hash_u("%s|%d|scanside" % (sb["sid"], int(fr["fi"])))
        side = "left" if u < 0.5 else "right"
        (L if side == "left" else R).append((sb["sid"], int(fr["fi"]), obj, side))
    half = min(len(L), len(R))
    rows = []
    for k in range(half):
        for sid, fi, obj, side in (L[k], R[k]):
            r = base_row(idx, sid, fi, skill="GOTO", landmark=obj, side=side,
                         trigger="goto_scan", keep_history=True,
                         objective_text=nl_objective(obj, k))
            if r is None:
                continue
            xm = -265 if side == "left" else 265
            r["action"] = make_action_mille(xm, 0, 0)
            rows.extend(mirror_pair([r]))
    return rows, dict(L=len(L), R=len(R), pairs=half)


# ================================================================ 子池 3：真实避障
def build_blocked(idx, sbs, v7_vision, sids, max_clone=2):
    """front_blocked=True 且 open_side in (left,right) 的真实唯一帧，单帧克隆 <= 2。"""
    uniq, seen = [], set()
    for sb, fr in iter_frames(sbs):
        if sb["sid"] not in sids:
            continue
        if not fr.get("front_blocked"):
            continue
        op = fr.get("open_side")
        if op not in ("left", "right"):
            continue
        k = (sb["sid"], int(fr["fi"]))
        if k in seen:
            continue
        seen.add(k)
        obj = (clean_target_name(fr.get("center_obj"))
               or clean_target_name(fr.get("left_obj"))
               or "obstacle")
        uniq.append(dict(sid=sb["sid"], fi=int(fr["fi"]), open_side=op, obj=obj))
    for v in v7_vision:
        if v["sid"] not in sids or not v.get("front_blocked"):
            continue
        op = v.get("open_side")
        if op not in ("left", "right"):
            continue
        k = (v["sid"], int(v["fi"]))
        if k in seen:
            continue
        seen.add(k)
        obj = (clean_target_name(v.get("center_obj"))
               or clean_target_name(v.get("left_obj")) or "obstacle")
        uniq.append(dict(sid=v["sid"], fi=int(v["fi"]), open_side=op, obj=obj))

    skills = ("GOTO", "FOLLOW_PATH", "EXPLORE")
    rows = []
    for k, c in enumerate(uniq):
        for rep in range(max_clone):
            skill = skills[(k + rep) % 3]
            r = base_row(idx, c["sid"], c["fi"], skill=skill,
                         landmark=(c["obj"] if skill == "GOTO" else ""),
                         side=c["open_side"], trigger="blocked_wall",
                         objective_text=(nl_objective(c["obj"], k) if skill == "GOTO" else ""))
            if r is None:
                continue
            xm = -265 if c["open_side"] == "left" else 265
            r["action"] = make_action_mille(xm, 0, 0)
            rows.extend(mirror_pair([r]))
    return rows, dict(unique=len(uniq), clone=max_clone, rows=len(rows))


# ================================================================ 子池 4：LOOK_AT 居中即停
def build_look_still(idx, sbs, v7_vision, sids, n_target):
    """center_obj 存在且非 very_close -> NATIVE_NOOP（居中即停）。"""
    cand, seen = [], set()
    for sb, fr in iter_frames(sbs):
        if sb["sid"] not in sids:
            continue
        obj = clean_target_name(fr.get("center_obj"))
        if not obj:
            continue
        if fr.get("target_dist") == "very_close":
            continue
        k = (sb["sid"], int(fr["fi"]))
        if k in seen:
            continue
        seen.add(k)
        cand.append((sb["sid"], int(fr["fi"]), obj))
    for v in v7_vision:
        if v["sid"] not in sids:
            continue
        obj = clean_target_name(v.get("center_obj"))
        if not obj or v.get("center_dist") == "very_close":
            continue
        k = (v["sid"], int(v["fi"]))
        if k in seen:
            continue
        seen.add(k)
        cand.append((v["sid"], int(v["fi"]), obj))
    picked = rr([dict(sid=s, fi=f, obj=o,
                  world=(idx[s]["world"] if s in idx else ""))
                 for s, f, o in cand],
                min(len(cand), n_target))
    rows = []
    for k, c in enumerate(picked):
        use_nl = (k % 2 == 0)
        r = base_row(idx, c["sid"], c["fi"], skill="LOOK_AT", landmark=c["obj"],
                     trigger="lookat_still",
                     objective_text=(look_objective(c["obj"], k) if use_nl else ""))
        if r is None:
            continue
        r["action"] = G5.NATIVE_NOOP
        rows.extend(mirror_pair([r]))
    return rows, len(cand)


# ================================================================ 子池 5：垂直俯仰（UP:DOWN 1:1）
_VAGUE_HIGH = {"night sky", "sky", "ceiling", "clouds", "dark sky", "stars"}
_VAGUE_LOW = {"floor", "ground"}
# 垂直低头目标专用过滤：不让模型因"木地板/地面/自己双手"养成走路低头看脚的习惯
_VERTICAL_LOW_BAN = re.compile(
    r"\b(floor|floors|floorboards?|ground|planks?|paving|pavement|walkway|"
    r"grass\s*patch|grassy\s*floor|lawn|dirt|deck|platform|path|surface|"
    r"border|road|hands?|avatar\s+\w+|clothing|sleeves?|legs?|feet|shoes?)\b",
    re.I,
)


def build_vertical(idx, sbs, v7_vision, sids, n_target):
    """LOOK_AT / GOTO 的抬头（Y=-65）与低头（Y=+65）样本，严格 1:1 均衡上下方向。"""
    hi_cand, lo_cand = [], []
    seen_hi, seen_lo = set(), set()
    for sb, fr in iter_frames(sbs):
        if sb["sid"] not in sids:
            continue
        co = (clean_target_name(fr.get("center_obj")) or "").lower()
        fi = int(fr["fi"])
        w = idx[sb["sid"]]["world"] if sb["sid"] in idx else ""
        ho = clean_target_name(fr.get("high_obj"))
        if ho and ho.lower() not in _VAGUE_HIGH and ho.lower() != co:
            k = (sb["sid"], fi)
            if k not in seen_hi:
                seen_hi.add(k)
                hi_cand.append(dict(sid=sb["sid"], fi=fi, obj=ho, world=w, y5=-1))
        lo = clean_target_name(fr.get("low_obj"))
        if lo and lo.lower() not in _VAGUE_LOW and lo.lower() != co and not _VERTICAL_LOW_BAN.search(lo):
            k = (sb["sid"], fi)
            if k not in seen_lo:
                seen_lo.add(k)
                lo_cand.append(dict(sid=sb["sid"], fi=fi, obj=lo, world=w, y5=1))

    half = max(1, n_target // 2)
    picked_hi = rr(hi_cand, min(len(hi_cand), half))
    picked_lo = rr(lo_cand, min(len(lo_cand), half))
    # 交错合入，避免裁剪时砍偏某一侧
    picked = []
    for i in range(max(len(picked_hi), len(picked_lo))):
        if i < len(picked_hi):
            picked.append(picked_hi[i])
        if i < len(picked_lo):
            picked.append(picked_lo[i])

    rows, st = [], Counter()
    for k, c in enumerate(picked):
        for skill in ("LOOK_AT", "GOTO"):
            ov = (look_vertical_objective(c["obj"], c["y5"], k)
                  if skill == "LOOK_AT" else nl_objective(c["obj"], k))
            r = base_row(idx, c["sid"], c["fi"], skill=skill, landmark=c["obj"],
                         trigger="vertical_pitch", objective_text=ov)
            if r is None:
                continue
            ym = G5.V7_Y5_TO_MILLE[c["y5"]]
            ws = 0 if skill == "LOOK_AT" else 6
            r["action"] = make_action_mille(0, ym, ws)
            rows.extend(mirror_pair([r]))
            st["y_up" if c["y5"] < 0 else "y_down"] += 2
    return rows, dict(st), len(hi_cand) + len(lo_cand)


# ================================================================ 子池 6：轨迹回溯（按真实 goal_type 分流）
_STOP_CLAUSE = re.compile(r"\s*,?\s*(?:and\s+)?(?:stop|halt)\b.*$", re.I)


def _pick_sb_objective(lb, k, strip_stop=True):
    """优先用 gpt-6.1-sol 的真实 natural_objectives，按需去掉非到达帧的 stop 尾句。"""
    objs = [o for o in (lb.get("natural_objectives") or []) if str(o).strip()]
    if objs:
        txt = str(objs[int(k) % len(objs)]).strip()
        if strip_stop:
            txt = _STOP_CLAUSE.sub("", txt).strip(" ,.;")
        if txt:
            return norm_obj(txt)
    tn = clean_target_name(lb.get("target_name"))
    return nl_objective(tn, k) if tn else ""


def build_traj(idx, sbs, sids, rng, want, pmap=None):
    """故事板 valid_goal 帧：按 goal_type 精确分流到 GOTO / FOLLOW_PATH / LOOK_AT，保留真实未来 Y。"""
    cand, seen = [], set()
    for sb, fr in iter_frames(sbs):
        if sb["sid"] not in sids:
            continue
        lb = sb["label"]
        gt = lb.get("goal_type")
        if not lb.get("valid_goal") or gt == "aimless":
            continue
        fi = int(fr["fi"])
        k = (sb["sid"], fi)
        if k in seen:
            continue
        rec = _lab(idx, sb["sid"], fi)
        if rec is None:
            continue
        x5, _, w = real_400ms(idx, sb["sid"], fi)
        # 按 goal_type 精确分流，并过滤与任务矛盾的发呆/反向脏帧
        if gt in ("approach_object", "approach_region"):
            if fr.get("target_dist") == "very_close":
                continue   # 贴脸到达交由 arrive 池专管
            if w <= 0:
                continue   # 行走接近任务剔除无故静止帧
            if fr.get("target_visible") and fr.get("target_dist") in ("far", "mid", "close"):
                th = fr.get("target_h")
                if (th == "left" and x5 >= 2) or (th == "right" and x5 <= -2):
                    continue
            skill = "GOTO"
        elif gt == "follow_path":
            if w <= 0:
                continue   # 循迹只收真正在走的帧，避免 FOLLOW_PATH W=0 爆炸
            skill = "FOLLOW_PATH"
        elif gt == "look_around":
            if w > 0:
                continue   # LOOK_AT 严格 W=0
            skill = "LOOK_AT"
        else:
            continue
        seen.add(k)
        cand.append((sb["sid"], fi, sb, fr, skill))

    picked = rr([dict(sid=s, fi=f, sb=sb, fr=fr, skill=sk,
                      world=(idx[s]["world"] if s in idx else ""))
                 for s, f, sb, fr, sk in cand],
                min(len(cand), want))
    rows, st = [], Counter()
    for k, c in enumerate(picked):
        sb, fr, skill = c["sb"], c["fr"], c["skill"]
        x5, _, w = real_400ms(idx, c["sid"], c["fi"])
        y5 = _dpitch_y5(idx, pmap, c["sid"], c["fi"])
        tn = clean_target_name(sb["label"].get("target_name"))
        if skill == "LOOK_AT":
            ov = look_objective(tn or clean_target_name(fr.get("center_obj")) or "target", k)
            w = 0
        else:
            ov = _pick_sb_objective(sb["label"], k, strip_stop=True)
        r = base_row(idx, c["sid"], c["fi"], skill=skill,
                     landmark=(tn if skill in ("GOTO", "LOOK_AT") else ""),
                     trigger=("traj_" + skill.lower()),
                     objective_text=ov)
        if r is None:
            continue
        r["action"] = make_action(x5, y5, w)
        rows.extend(mirror_pair([r]))
        st["traj_" + skill.lower()] += 2
    return rows, dict(st), len(cand)


def build_follow_walk(idx, sbs, sids, pmap, n_target):
    """FOLLOW_PATH 真实前进样本（front_blocked=False 且 w>0，保留真实未来 Y）。"""
    cand, seen = [], set()
    for sb, fr in iter_frames(sbs):
        if sb["sid"] not in sids or fr.get("front_blocked"):
            continue
        fi = int(fr["fi"])
        k = (sb["sid"], fi)
        if k in seen:
            continue
        x5, _, w = real_400ms(idx, sb["sid"], fi)
        if w <= 0:
            continue
        seen.add(k)
        cand.append(dict(sid=sb["sid"], fi=fi,
                         world=(idx[sb["sid"]]["world"] if sb["sid"] in idx else "")))
    picked = rr(cand, min(len(cand), n_target))
    rows = []
    for k, c in enumerate(picked):
        x5, _, w = real_400ms(idx, c["sid"], c["fi"])
        y5 = _dpitch_y5(idx, pmap, c["sid"], c["fi"])
        r = base_row(idx, c["sid"], c["fi"], skill="FOLLOW_PATH", landmark="",
                     trigger="follow_walk", objective_variant=k % 7)
        if r is None:
            continue
        r["action"] = make_action(x5, y5, w)
        rows.extend(mirror_pair([r]))
    return rows, len(cand)


def build_passby(idx, sbs, sids, pmap, n_target):
    """PASS_BY 真实边走边绕样本：w>0 且 x5!=0，用画面 center_obj 作障碍名，保留真实未来 Y。"""
    cand, seen = [], set()
    for sb, fr in iter_frames(sbs):
        if sb["sid"] not in sids:
            continue
        fi = int(fr["fi"])
        k = (sb["sid"], fi)
        if k in seen:
            continue
        x5, _, w = real_400ms(idx, sb["sid"], fi)
        if w <= 0 or x5 == 0:
            continue
        obj = (clean_target_name(fr.get("center_obj"))
               or clean_target_name(fr.get("left_obj"))
               or "obstacle")
        side = "left" if x5 < 0 else "right"
        seen.add(k)
        cand.append(dict(sid=sb["sid"], fi=fi, obj=obj, side=side, x5=x5, w=w,
                         world=(idx[sb["sid"]]["world"] if sb["sid"] in idx else "")))
    picked = rr(cand, min(len(cand), n_target))
    rows = []
    for k, c in enumerate(picked):
        y5 = _dpitch_y5(idx, pmap, c["sid"], c["fi"])
        use_nl = (k % 2 == 0)
        r = base_row(idx, c["sid"], c["fi"], skill="PASS_BY",
                     landmark=c["obj"], side=c["side"], trigger="passby",
                     objective_text=(passby_objective(c["obj"], c["side"], k) if use_nl else ""),
                     objective_variant=k % 7)
        if r is None:
            continue
        r["action"] = make_action(c["x5"], y5, c["w"])
        rows.extend(mirror_pair([r]))
    return rows, len(cand)


def build_stop(idx, sbs, sids, n_target):
    """STOP 立即停样本（100% NATIVE_NOOP，混合自然语言与标准 STOP）。"""
    cand, seen = [], set()
    for sb, fr in iter_frames(sbs):
        if sb["sid"] not in sids:
            continue
        fi = int(fr["fi"])
        k = (sb["sid"], fi)
        if k in seen:
            continue
        seen.add(k)
        cand.append(dict(sid=sb["sid"], fi=fi,
                         world=(idx[sb["sid"]]["world"] if sb["sid"] in idx else "")))
    picked = rr(cand, min(len(cand), n_target))
    rows = []
    for k, c in enumerate(picked):
        use_nl = (k % 2 == 0)
        r = base_row(idx, c["sid"], c["fi"], skill="STOP", landmark="",
                     trigger="stop_halt",
                     objective_text=(stop_objective(k) if use_nl else ""),
                     objective_variant=k % 7)
        if r is None:
            continue
        r["action"] = G5.NATIVE_NOOP
        rows.extend(mirror_pair([r]))
    return rows, len(cand)


# ================================================================ 子池 7：pitch_recovery（严控）
def build_explore_walk(idx, sbs, sids, pmap, n_target):
    """EXPLORE 真实前进 + 真实 Y（旧实现 EXPLORE 只来自 blocked_wall，Y 恒 0）。"""
    cand, seen = [], set()
    for sb, fr in iter_frames(sbs):
        if sb["sid"] not in sids:
            continue
        if fr.get("front_blocked"):
            continue
        k = (sb["sid"], int(fr["fi"]))
        if k in seen:
            continue
        seen.add(k)
        cand.append((sb["sid"], int(fr["fi"])))
    picked = rr([dict(sid=s, fi=f,
                  world=(idx[s]["world"] if s in idx else ""))
                 for s, f in cand], min(len(cand), n_target))
    rows = []
    for k, c in enumerate(picked):
        x5, _, w = real_400ms(idx, c["sid"], c["fi"])
        y5 = _dpitch_y5(idx, pmap, c["sid"], c["fi"])
        r = base_row(idx, c["sid"], c["fi"], skill="EXPLORE", landmark="",
                     trigger="explore_walk")
        if r is None:
            continue
        r["action"] = make_action(x5, y5, w if w else 6)
        rows.extend(mirror_pair([r]))
    return rows, len(cand)


def build_pitch_recovery(idx, sbs, sids, pmap, max_rows=240):
    """仅 |pitch_deg|>=32 且 VLM 说在抬头/低头。W=0。"""
    cand, seen = [], set()
    for sb, fr in iter_frames(sbs):
        if sb["sid"] not in sids:
            continue
        gp = fr.get("gaze_pitch")
        if gp not in ("looking_up", "looking_down"):
            continue
        p = pmap.get((sb["sid"], int(fr["fi"])))
        if p is None or abs(float(p)) < 32.0:
            continue
        k = (sb["sid"], int(fr["fi"]))
        if k in seen:
            continue
        seen.add(k)
        y5 = -1 if float(p) > 0 else 1     # p>0 低头看地 -> 抬头回正 Y<0
        cand.append(dict(sid=sb["sid"], fi=int(fr["fi"]), y5=y5,
                         world=(idx[sb["sid"]]["world"] if sb["sid"] in idx else "")))
    picked = rr(cand, min(len(cand), max(1, max_rows // 2)))
    rows = []
    for k, c in enumerate(picked):
        r = base_row(idx, c["sid"], c["fi"], skill="FOLLOW_PATH", landmark="",
                     trigger="pitch_recovery", pitch_recovery=True,
                     recovery_kind=("from_lookdown" if c["y5"] < 0 else "from_lookup"))
        if r is None:
            continue
        r["action"] = make_action_mille(0, G5.V7_Y5_TO_MILLE[c["y5"]], 0)
        rows.extend(mirror_pair([r]))
    return rows[:max_rows], len(cand)


# ================================================================ 子池 8：VQA
_Q_SCENE = ("What is here?", "Describe what you see.", "What can you see in this view?")
_Q_WHERE = ("Where is the {o}?", "Where can I find the {o}?")
_Q_DIST = ("How close is the {o}?", "How far away is the {o}?")
_Q_BLOCK = ("Is the path straight ahead clear or blocked?",
            "Can I walk straight ahead from here?")
_Q_VIS = ("Is the {o} visible here?", "Can you see the {o}?")

_DIST_ANS = {"very_close": "Very close (within 1.2m).", "close": "Close.",
             "mid": "Medium distance.", "far": "Far.", "none": "Not visible."}


def _vqa_pair(img, world, fi, split, q, a, kind):
    base = dict(img=img, world=world, frame_i=int(fi), split=split,
                q=q, a=a, kind=kind, open_side=None, force_mirror=False)
    m = copy.deepcopy(base)
    m["force_mirror"] = True
    return [base, m]


def _floor_ratio(row):
    """floor 多边形占整图面积的比例（0~1）。"""
    sz = row.get("image_size") or [448, 256]
    W, H = float(sz[0]), float(sz[1])
    tot = 0.0
    for p in (row.get("polygons") or []):
        if p.get("category") != "floor":
            continue
        pts = p.get("points") or []
        if len(pts) < 3:
            continue
        s = 0.0
        for i in range(len(pts)):
            x1, y1 = pts[i][0], pts[i][1]
            x2, y2 = pts[(i + 1) % len(pts)][0], pts[(i + 1) % len(pts)][1]
            s += x1 * y2 - x2 * y1
        tot += abs(s) / 2.0
    return max(0.0, min(1.0, tot / max(1.0, W * H)))


def walkability_qa(row):
    """人工 polygon -> 可通行性问答（不拉黑地形词，按 floor 覆盖率分档）。"""
    fr = _floor_ratio(row)
    if fr <= 0.0:
        return None
    pct = int(round(fr * 100))
    pct = max(10, min(90, int(round(pct / 10.0)) * 10))
    qs = ("How much of the ground ahead is walkable?",
          "What percentage of the floor ahead can you walk on?",
          "How much open floor is in front of you?")
    k = (int(row.get("frame_i") or 0)) % len(qs)
    return qs[k], "About %d percent." % pct

def _single_frame_scene(lo, co, ro, hi, low, k=0):
    """基于单帧多方位物体合成自然单帧描述（绝不复制多帧视频摘要 'The camera turns...'）。"""
    parts = []
    if co:
        parts.append("Straight ahead is %s" % co)
    if lo and ro:
        parts.append("with %s on the left and %s on the right" % (lo, ro))
    elif lo:
        parts.append("with %s on the left" % lo)
    elif ro:
        parts.append("with %s on the right" % ro)
    if not parts:
        return ""
    sent = ", ".join(parts) + "."
    extras = []
    if hi and hi.lower() not in _VAGUE_HIGH:
        extras.append("%s above" % hi)
    if low and low.lower() not in _VAGUE_LOW:
        extras.append("%s below" % low)
    if extras and (k % 2 == 0):
        sent = sent[:-1] + ", and " + " and ".join(extras) + "."
    return sent


def build_vqa(idx, sbs, v7_vision, human_rows, sids, split, rng, want, max_walk_ratio=0.12):
    """高质量空间 VQA：磁盘存未镜像原文；100% 真实距离、单帧场景、去重多负例。"""
    rows = []
    seen_qa = set()

    def _add_qa(img, world, fi, sp, q, a, kind):
        key = (img, q)
        if key in seen_qa:
            return
        seen_qa.add(key)
        rows.extend(_vqa_pair(img, world, fi, sp, q, a, kind))

    # 1) 收集本 split 的可用帧（单帧 scene + 5 方位物体 + 真实距离）
    frames = []
    seen = set()
    for v in v7_vision:
        if v["sid"] not in sids:
            continue
        k = (v["sid"], int(v["fi"]))
        if k in seen:
            continue
        seen.add(k)
        co = clean_target_name(v.get("center_obj"))
        cdist = (v.get("center_dist") or "").strip()
        frames.append(dict(sid=v["sid"], fi=int(v["fi"]), img=v["img"],
                           world=v["world"], split=v.get("split", split),
                           scene=(v.get("scene") or "").strip(),
                           lo=clean_target_name(v.get("left_obj")),
                           co=co,
                           ro=clean_target_name(v.get("right_obj")),
                           hi="", low="",
                           dist_obj=(co if cdist in ("very_close", "close", "mid", "far") else ""),
                           dist=(cdist if cdist in ("very_close", "close", "mid", "far") else ""),
                           blocked=bool(v.get("front_blocked")),
                           open_side=v.get("open_side") or "center",
                           tname=co))
    for sb, fr in iter_frames(sbs):
        if sb["sid"] not in sids:
            continue
        k = (sb["sid"], int(fr["fi"]))
        if k in seen:
            continue
        seen.add(k)
        rec = B1.make_record(idx, sb["sid"], int(fr["fi"]), "FOLLOW_PATH", rem_dist=None)
        if not rec:
            continue
        lo = clean_target_name(fr.get("left_obj"))
        co = clean_target_name(fr.get("center_obj"))
        ro = clean_target_name(fr.get("right_obj"))
        hi = clean_target_name(fr.get("high_obj"))
        low = clean_target_name(fr.get("low_obj"))
        tname = clean_target_name(sb["label"].get("target_name"))
        tdist = (fr.get("target_dist") or "").strip()
        tvis = bool(fr.get("target_visible"))
        frames.append(dict(sid=sb["sid"], fi=int(fr["fi"]), img=rec["img"],
                           world=rec["world"], split=rec["split"],
                           scene=_single_frame_scene(lo, co, ro, hi, low, int(fr["fi"])),
                           lo=lo, co=co, ro=ro, hi=hi, low=low,
                           dist_obj=(tname if (tvis and tname and tdist in ("very_close", "close", "mid", "far")) else ""),
                           dist=(tdist if (tvis and tname and tdist in ("very_close", "close", "mid", "far")) else ""),
                           blocked=bool(fr.get("front_blocked")),
                           open_side=fr.get("open_side") or "center",
                           tname=tname))

    # 2) 负样本池：来自**其他世界**，且与本图 5 方位物体零词重叠
    by_world = defaultdict(list)
    for f in frames:
        by_world[f["world"]].append(f)
    all_worlds = sorted(by_world)

    def _words(s):
        return set(re.findall(r"[a-z]+", (s or "").lower()))

    def _negs_for(f, k, count=3):
        """从其他世界挑出 count 个互不重复、且与本图 5 方位物体零词重叠的目标名。"""
        others = [w for w in all_worlds if w != f["world"]]
        if not others:
            return []
        mine = _words(f["lo"]) | _words(f["co"]) | _words(f["ro"]) | _words(f["hi"]) | _words(f["low"]) | _words(f["tname"])
        picked_names, used_low = [], set()
        for attempt in range(40):
            if len(picked_names) >= count:
                break
            w = others[(k + attempt) % len(others)]
            pool = by_world[w]
            if not pool:
                continue
            cand = pool[(k * 7 + attempt * 13) % len(pool)]
            name = cand["co"] or cand["lo"] or cand["ro"] or cand["tname"]
            if not name or name.lower() in used_low:
                continue
            if _words(name) & mine:
                continue
            used_low.add(name.lower())
            picked_names.append(name)
        return picked_names

    # 3) 真实四档距离独立均衡抽样（100% 真实 VLM 距离标签，绝不伪造！）
    dist_tiers = ("very_close", "close", "mid", "far")
    dist_per_tier = max(4, int(want * 0.14 / 8))   # 每档约 ~38 帧 = ~76 行，4 档合计 ~300 行
    for ti, tier in enumerate(dist_tiers):
        pool_t = [f for f in frames if f["dist"] == tier and f["dist_obj"]]
        chosen_t = rr(pool_t, min(len(pool_t), dist_per_tier))
        for k, f in enumerate(chosen_t):
            _add_qa(f["img"], f["world"], f["fi"], f["split"],
                    _Q_DIST[(k + ti) % len(_Q_DIST)].format(o=f["dist_obj"]),
                    _DIST_ANS[tier], "distance")
    # 距离负例（不存在 -> Not visible.）
    dist_neg_pool = rr(frames, min(len(frames), max(4, dist_per_tier // 2)))
    for k, f in enumerate(dist_neg_pool):
        negs = _negs_for(f, k + 99, count=1)
        if negs:
            _add_qa(f["img"], f["world"], f["fi"], f["split"],
                    _Q_DIST[k % len(_Q_DIST)].format(o=negs[0]),
                    "Not visible.", "distance")

    # 4) 主空间问答帧抽样（每帧约产 18 行：scene + 3 where + 2~3 where_neg + 2 is_visible + blocked/open）
    rem_want = max(20, want - len(rows) - int(want * max_walk_ratio))
    _n = min(len(frames), max(4, rem_want // 18))
    _vert = [f for f in frames if (f["hi"] and f["hi"].lower() not in _VAGUE_HIGH)
             or (f["low"] and f["low"].lower() not in _VAGUE_LOW)]
    _n_vert = min(len(_vert), max(6, _n // 3))
    _picked_v = rr(_vert, _n_vert)
    _vkeys = {(p["sid"], p["fi"]) for p in _picked_v}
    _rest = [f for f in frames if (f["sid"], f["fi"]) not in _vkeys]
    _picked_r = rr(_rest, max(0, _n - len(_picked_v)))
    chosen = _picked_v + _picked_r

    for k, f in enumerate(chosen):
        if f["scene"]:
            _add_qa(f["img"], f["world"], f["fi"], f["split"],
                    _Q_SCENE[k % len(_Q_SCENE)], f["scene"], "scene")
        # where 正例（Left / Center / Right + 轮流 Above / Below）
        pos_added = 0
        for obj, side in ((f["lo"], "left"), (f["co"], "center"), (f["ro"], "right")):
            if not obj:
                continue
            _add_qa(f["img"], f["world"], f["fi"], f["split"],
                    _Q_WHERE[k % len(_Q_WHERE)].format(o=obj),
                    side.capitalize() + ".", "where")
            pos_added += 1
        if f["hi"] and f["hi"].lower() not in _VAGUE_HIGH and (k % 3 == 0):
            _add_qa(f["img"], f["world"], f["fi"], f["split"],
                    "Where is the %s?" % f["hi"], "Above.", "where")
            pos_added += 1
        if f["low"] and f["low"].lower() not in _VAGUE_LOW and (k % 3 == 1):
            _add_qa(f["img"], f["world"], f["fi"], f["split"],
                    "Where is the %s?" % f["low"], "Below.", "where")
            pos_added += 1
        # where 负例：每帧 2~3 个**互不重复**的跨世界零词重叠物体，使 where_neg / (where+where_neg) ≈ 42%
        n_neg_want = 3 if (k % 2 == 0) else 2
        negs = _negs_for(f, k, count=n_neg_want)
        for _j, neg in enumerate(negs):
            _add_qa(f["img"], f["world"], f["fi"], f["split"],
                    _Q_WHERE[(k + _j) % len(_Q_WHERE)].format(o=neg),
                    "Not visible.", "where_neg")
        # is_visible 正负 1:1
        if f["co"]:
            _add_qa(f["img"], f["world"], f["fi"], f["split"],
                    _Q_VIS[k % len(_Q_VIS)].format(o=f["co"]), "Yes.", "is_visible")
        if negs:
            _add_qa(f["img"], f["world"], f["fi"], f["split"],
                    _Q_VIS[(k + 1) % len(_Q_VIS)].format(o=negs[0]), "No.", "is_visible_neg")
        if k % 2 == 0:
            _add_qa(f["img"], f["world"], f["fi"], f["split"],
                    _Q_BLOCK[k % len(_Q_BLOCK)],
                    "Blocked." if f["blocked"] else "Clear.", "blocked")
            if f["open_side"] in ("left", "center", "right"):
                _add_qa(f["img"], f["world"], f["fi"], f["split"],
                        "Which side is most open?",
                        f["open_side"].capitalize() + ".", "open_side")

    n_general = len(rows)
    # walkability（人工 polygon 标注 -> 可通行性问答），占比 <= max_walk_ratio
    n_walk_max = int(n_general * max_walk_ratio / max(1e-6, (1 - max_walk_ratio)))
    walk = [r for r in human_rows if str(r.get("session_id") or "") in sids]
    if not walk:
        _wset = {idx[s]["world"] for s in sids if s in idx}
        walk = [r for r in human_rows if r.get("world") in _wset]
    wrng = random.Random(0)
    if len(walk) > n_walk_max // 2:
        walk = wrng.sample(walk, max(0, n_walk_max // 2))
    for r in walk:
        qa = walkability_qa(r)
        if not qa:
            continue
        q, a = qa
        img = r.get("image_path") or ""
        if not Path(img).exists():
            continue
        _add_qa(img, r.get("world") or "", r.get("frame_i") or 0,
                split, q, a, "walkability")
    return rows, dict(general=n_general, walkability=len(rows) - n_general,
                      rows=len(rows))


# ================================================================ 硬断言
def assert_g6(train, ev, stats, vqa_train, vqa_eval):
    R = {}

    # 1) 空 think
    bad_think = [r for r in train + ev if (r.get("think") or "") != ""]
    assert not bad_think, "%d 条动作样本 think 非空" % len(bad_think)
    R["rule1_think_empty"] = "passed (%d rows)" % len(train + ev)

    # 2) 零世界泄漏
    tw = {r["world"] for r in train if r.get("world")}
    ew = {r["world"] for r in ev if r.get("world")}
    assert not (tw & ew), "世界泄露: %s" % sorted(tw & ew)
    assert not (tw & set(EVAL_WORLDS)), "训练集含留出世界"
    R["rule2_no_leak"] = "passed (train=%d worlds, eval=%d worlds)" % (len(tw), len(ew))

    # 3) 正负例防倒挂（直接在最终 train 上统计，防止裁剪后倒挂）
    n_center = sum(1 for r in train if r.get("trigger") == "dual_goto_center")
    n_arrive = sum(1 for r in train if r.get("trigger") == "goto_arrive")
    assert n_center >= 2.0 * max(1, n_arrive), \
        "goto_center_forward(%d) < 2 * goto_arrive(%d)" % (n_center, n_arrive)
    R["rule3_center_vs_arrive"] = "%d >= 2*%d (passed)" % (n_center, n_arrive)

    # 3b) LOOK_AT 严禁出现行走类动词（防止与 GOTO 同图同 prompt W=0/W=6 冲突）
    _walk_verb = re.compile(r"\b(go to|walk|head to|move toward|approach)\b", re.I)
    bad_look_obj = [r for r in train + ev
                    if r["skill"] == "LOOK_AT" and _walk_verb.search(r.get("objective_text") or "")]
    assert not bad_look_obj, "%d 条 LOOK_AT 混入行走目标文案: %r" % (
        len(bad_look_obj), bad_look_obj[0].get("objective_text"))
    R["rule3b_look_obj_clean"] = "passed (0 walk-verb leaks)"

    # 4) 地形词未被拉黑
    allobj = " ".join(str(r.get("landmark") or "") for r in train).lower()
    allobj += " " + " ".join(str(r.get("objective_text") or "") for r in train).lower()
    found = [w for w in ("beach", "water", "path", "tree", "tent", "stairs", "doorway")
             if w in allobj]
    R["rule4_terrain_allowed"] = "found %s" % (found or "none-in-this-sample")
    assert not _LR_WORD.search(" ".join(
        str(r.get("landmark") or "") for r in train)), "目标名含方位词"

    # 5) LOOK_AT 居中即停 35%~45%
    la = [r for r in train if r["skill"] == "LOOK_AT"]
    still = [r for r in la if r.get("trigger") == "lookat_still"]
    ratio = 100.0 * len(still) / max(1, len(la))
    # 小样本（<200 行 LOOK_AT）时整数取整会抖动几个点，放宽到 25~55；
    # 真实规模（>=200 行）严格按 35~45% 卡。
    lo, hi = (25.0, 55.0) if len(la) < 200 else (35.0, 45.0)
    assert lo <= ratio <= hi, "look_still 占比 %.1f%% 不在 %.0f~%.0f%%" % (ratio, lo, hi)
    R["rule5a_look_still_ratio"] = "%.1f%% (%d/%d)" % (ratio, len(still), len(la))

    # 5b) Y 非零分布 & 上下均衡
    def y5(a):
        m = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)\s+(-?\d+)", a or "")
        return int(m.group(2)) if m else 0
    ny = sum(1 for r in train if y5(r["action"]) != 0)
    assert ny > 0, "没有任何 Y != 0 的样本"
    vp = [r for r in train if r.get("trigger") == "vertical_pitch"]
    if len(vp) >= 40:
        vp_up = sum(1 for r in vp if y5(r["action"]) < 0)
        vp_dn = sum(1 for r in vp if y5(r["action"]) > 0)
        assert vp_up > 0 and vp_dn > 0 and min(vp_up, vp_dn) / max(1, vp_up + vp_dn) >= 0.30, \
            "vertical_pitch 上下严重失衡: up=%d down=%d" % (vp_up, vp_dn)
    R["rule5b_nonzero_y"] = "%d rows (%.1f%%)" % (ny, 100.0 * ny / len(train))

    # 5c) pitch_recovery <= 240
    pr = [r for r in train if r.get("pitch_recovery")]
    assert len(pr) <= 240, "pitch_recovery %d > 240" % len(pr)
    R["rule5c_pitch_recovery_cap"] = "%d <= 240" % len(pr)

    # 6a) blocked 单帧克隆 <= 2
    bl = [r for r in train if r.get("trigger") == "blocked_wall"]
    uniq = {(r["sid"], r["fi"], bool(r.get("force_mirror"))) for r in bl}
    per_frame = Counter((r["sid"], r["fi"]) for r in bl)
    mx = max(per_frame.values()) if per_frame else 0
    assert mx <= 4, "blocked 单帧克隆 %d 过多（含镜像应 <=4）" % mx
    R["rule6a_blocked_clone"] = "max %d per frame (uniq=%d)" % (mx, len(uniq))

    # 6b) goto_scan 占 GOTO 5%~10%
    goto = [r for r in train if r["skill"] == "GOTO"]
    scan = [r for r in goto if r.get("trigger") == "goto_scan"]
    sr = 100.0 * len(scan) / max(1, len(goto))
    # 小样本（<300 行 GOTO）放宽；真实规模严格 5~10%
    if len(goto) >= 300:
        assert 5.0 <= sr <= 10.0, "goto_scan 占 GOTO %.1f%% 不在 5~10%%" % sr
    else:
        assert sr <= 20.0, "goto_scan 占 GOTO %.1f%% 异常偏高" % sr
    R["rule6b_goto_scan_ratio"] = "%.1f%% (%d/%d)" % (sr, len(scan), len(goto))

    # 7) 规模 + 1:1 镜像 + 世界均衡
    n = len(train)
    R["rule7_rows"] = "train=%d eval=%d" % (n, len(ev))
    # 规模区间：真实数据严格卡；小样本（单测合成）只做下界检查
    if len(train) >= 2000:
        assert 9000 <= len(train) <= 11500, \
            "train=%d 不在 9000~11500" % len(train)
        assert 1400 <= len(ev) <= 2100, \
            "eval=%d 不在 1400~2100" % len(ev)
        assert 1800 <= len(vqa_train) <= 2600, \
            "vqa_train=%d 不在 1800~2600" % len(vqa_train)
        # 全部 6 技能均须覆盖，且 FOLLOW_PATH W=0 <= 25%
        sks = Counter(r["skill"] for r in train)
        for req_sk in ("GOTO", "LOOK_AT", "FOLLOW_PATH", "PASS_BY", "STOP", "EXPLORE"):
            assert sks[req_sk] > 0, "缺失技能: %s" % req_sk
        fp_rows = [r for r in train if r["skill"] == "FOLLOW_PATH"]
        fp_w0 = sum(1 for r in fp_rows if G5.w_steps_of_action(r["action"]) == 0)
        assert 100.0 * fp_w0 / max(1, len(fp_rows)) <= 25.0, \
            "FOLLOW_PATH W=0 过高: %d/%d" % (fp_w0, len(fp_rows))
    nf = sum(1 for r in train if not r.get("force_mirror"))
    nt = sum(1 for r in train if r.get("force_mirror"))
    assert nf == nt, "非 1:1 镜像: F=%d T=%d" % (nf, nt)
    R["rule7_mirror_1to1"] = "F=%d T=%d" % (nf, nt)
    wc = Counter(r["world"] for r in train)
    top3 = sum(v for _k, v in wc.most_common(3))
    p3 = 100.0 * top3 / n
    # 世界数 < 6 时（单测合成数据）前 3 大必然接近 100%，此时不做均衡约束；
    # 真实数据 8 个训练世界严格 <= 52%。
    if len(wc) >= 6:
        assert p3 <= 52.0, "前 3 大世界占 %.1f%% > 52%%" % p3
    R["rule7_world_balance"] = "top3=%.1f%% %s" % (p3, dict(wc.most_common(3)))

    # 8) VQA 未预镜像 + walkability <= 12%
    by = defaultdict(dict)
    for r in vqa_train:
        by[(r["img"], r.get("kind"))][bool(r.get("force_mirror"))] = r
    bad = 0
    for k, p in by.items():
        if True in p and False in p:
            if p[True]["q"] != p[False]["q"] or p[True]["a"] != p[False]["a"]:
                bad += 1
    assert bad == 0, "%d 对 VQA 被预镜像了" % bad
    walk = [r for r in vqa_train if r.get("kind") == "walkability"]
    wratio = 100.0 * len(walk) / max(1, len(vqa_train))
    assert wratio <= 12.0, "walkability 占 %.1f%% > 12%%" % wratio
    n_pos_w = sum(1 for r in vqa_train if r.get("kind") == "where")
    n_neg = sum(1 for r in vqa_train if r.get("kind") == "where_neg")
    neg_of_where = 100.0 * n_neg / max(1, n_pos_w + n_neg)
    # 真实规模要求 where_neg 占 where 总量 35~55%（既能拒答又不压倒正例）
    if len(vqa_train) >= 500:
        assert 35.0 <= neg_of_where <= 55.0, \
            "where_neg 占 where %.1f%% 不在 35~55%%" % neg_of_where
    R["rule8_vqa"] = ("unmirrored ok; walkability %.1f%%; where_neg/where %.1f%%"
                      % (wratio, neg_of_where))
    return R


# ================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--storyboards-dir", default=str(ROOT / ".tmp" / "g6_vlm_labels"))
    ap.add_argument("--out-dir", default=str(ROOT / ".tmp" / "g6_dataset"))
    ap.add_argument("--v7-dir", default=str(ROOT / ".tmp" / "g5_dataset_v7"))
    ap.add_argument("--human-labels",
                    default=r"G:/vrc_annotation/labels_v2/labels.jsonl")
    ap.add_argument("--n-train-target", type=int, default=10500)
    ap.add_argument("--n-eval-target", type=int, default=1700)
    ap.add_argument("--n-vqa-train", type=int, default=2200)
    ap.add_argument("--n-vqa-eval", type=int, default=350)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-assert", action="store_true")
    a = ap.parse_args(argv)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    print("[load] dataset index ...", flush=True)
    idx = B1.load_dataset_index()
    print("[load] pitch map ...", flush=True)
    cache = {}
    pmap = V4.build_pitch_map(list(TRAIN_SIDS) + list(EVAL_SIDS), idx,
                              streams_cache=cache)

    sbs_tr = load_storyboards(a.storyboards_dir, "train")
    sbs_ev = load_storyboards(a.storyboards_dir, "eval")
    print("[storyboards] train=%d eval=%d" % (len(sbs_tr), len(sbs_ev)), flush=True)

    v7_tr = rd(Path(a.v7_dir) / "v7_vision_labels.jsonl")
    v7_ev = rd(Path(a.v7_dir) / "v7_eval_vision_labels.jsonl")
    human = rd(a.human_labels)
    print("[extra] v7_vision=%d/%d human=%d" % (len(v7_tr), len(v7_ev), len(human)),
          flush=True)

    tsids, esids = set(TRAIN_SIDS), set(EVAL_SIDS)
    stats = Counter()
    train, ev = [], []

    for tag, sbs, v7, sids, target in (
            ("train", sbs_tr, v7_tr, tsids, a.n_train_target),
            ("eval", sbs_ev, v7_ev, esids, a.n_eval_target)):
        # 配额：先建各子池，再按比例裁到目标规模
        rows = []
        part = {}
        pools = {}
        r1, s1, c1 = build_dual_target(idx, sbs, v7, sids, rng,
                                       max(1, int(target * 0.55)))
        pools["dual"] = r1; stats.update(s1)
        r2, c2 = build_arrive(idx, sbs, v7, sids)
        pools["arrive"] = r2; stats["goto_arrive"] += len(r2)
        r3, s3 = build_scan(idx, sbs, sids)
        pools["scan"] = r3; stats["goto_scan"] += len(r3)
        r4, s4 = build_blocked(idx, sbs, v7, sids)
        pools["blocked"] = r4; stats["blocked_wall"] += len(r4)
        r5, c5 = build_look_still(idx, sbs, v7, sids, max(40, int(target * 0.20)))
        pools["look_still"] = r5
        r6, s6, c6 = build_vertical(idx, sbs, v7, sids, max(30, int(target * 0.05)))
        pools["vertical"] = r6
        r7, s7, c7 = build_traj(idx, sbs, sids, rng, max(60, int(target * 0.14)), pmap)
        pools["traj"] = r7
        r8, c8 = build_pitch_recovery(idx, sbs, sids, pmap, max_rows=200)
        pools["pitch_recovery"] = r8
        r9, c9 = build_follow_walk(idx, sbs, sids, pmap, max(30, int(target * 0.06)))
        pools["follow_walk"] = r9
        r10, c10 = build_explore_walk(idx, sbs, sids, pmap, max(20, int(target * 0.04)))
        pools["explore_walk"] = r10
        r11, c11 = build_passby(idx, sbs, sids, pmap, max(20, int(target * 0.05)))
        pools["passby"] = r11
        r12, c12 = build_stop(idx, sbs, sids, max(16, int(target * 0.03)))
        pools["stop"] = r12

        # 目标占比（覆盖全部 6 技能，合计 ~1.0）
        # look_still 排在 dual/traj/vertical 裁剪之后再算配额，确保最终占比精确落在 ~40%（35~45%）。
        W = dict(dual=0.46, look_still=0.0, traj=0.14, follow_walk=0.08,
                 vertical=0.05, blocked=0.04, arrive=0.03, scan=0.03,
                 pitch_recovery=0.015, explore_walk=0.045, passby=0.055, stop=0.035)
        for name in ("dual", "traj", "follow_walk", "vertical", "blocked",
                     "arrive", "scan", "pitch_recovery", "explore_walk",
                     "passby", "stop", "look_still"):
            if name == "look_still":
                _look_other = sum(1 for r in rows if r["skill"] == "LOOK_AT")
                quota = int(_look_other * 0.40 / 0.60)
            else:
                quota = int(target * W[name])
            got = pools.get(name) or []
            if len(got) > quota:
                if name == "look_still":
                    # look_still 每帧固定 1 对（2 行），直接按对数截断即可
                    got = got[:max(2, (quota // 2) * 2)]
                else:
                    # ⚠️ 必须**成对**裁剪：镜像行与原文行共用一个 pair_key，
                    # 否则按 world 拆分会把配对拆散，破坏 1:1。
                    got = _trim_pairs(got, quota)
            rows += got
            part[name] = len(got)

        # 全局世界均衡：只对 **train** 做（eval 只有 2 个留出世界，削峰无意义且会删空）。
        _nw = len({r.get("world") for r in rows})
        if tag == "train" and _nw >= 6:
            rows = _balance_worlds(rows, max_top3=0.495)
            # 均衡会削掉一部分；若低于目标下界，用 dual 池（体量最大、成对）补回，
            # 补的时候按世界轮转，避免又把前 3 大顶上去。
            _lo = int(target * 0.86)
            if len(rows) < _lo:
                _have = {(r["sid"], int(r["fi"]), r["skill"], r.get("trigger"),
                          r.get("landmark"), r.get("side"), bool(r.get("force_mirror")))
                         for r in rows}
                _pool = [r for r in (pools.get("dual") or [])
                         if (r["sid"], int(r["fi"]), r["skill"], r.get("trigger"),
                             r.get("landmark"), r.get("side"),
                             bool(r.get("force_mirror"))) not in _have]
                _need = _lo - len(rows)
                if _pool and _need > 0:
                    _add = _trim_pairs(_pool, _need)
                    rows += _add
                    part["dual_topup"] = len(_add)

        if tag == "train":
            train = rows
        else:
            ev = rows
        print("[%s] rows=%d parts=%s" % (tag, len(rows), part), flush=True)

    # VQA
    vqa_tr, vs_tr = build_vqa(idx, sbs_tr, v7_tr, human, tsids, "train", rng,
                              a.n_vqa_train, max_walk_ratio=0.08)
    vqa_ev, vs_ev = build_vqa(idx, sbs_ev, v7_ev, human, esids, "eval", rng,
                              a.n_vqa_eval)
    print("[vqa] train=%d eval=%d" % (len(vqa_tr), len(vqa_ev)), flush=True)

    R = {}
    if not a.skip_assert:
        print("[assert] G6 八条硬规则 ...", flush=True)
        R = assert_g6(train, ev, stats, vqa_tr, vqa_ev)
        for k in sorted(R):
            print("  %-28s %s" % (k, R[k]), flush=True)

    wr(out / "g6_train.jsonl", train)
    wr(out / "g6_eval.jsonl", ev)
    wr(out / "vqa_train_g6.jsonl", vqa_tr)
    wr(out / "vqa_eval_g6.jsonl", vqa_ev)

    man = dict(
        version="g6", cadence_ms=CADENCE_MS, hist_stride=HIST_STRIDE,
        train=len(train), eval=len(ev),
        vqa_train=len(vqa_tr), vqa_eval=len(vqa_ev),
        skills_train=dict(Counter(r["skill"] for r in train)),
        trigger_train=dict(Counter(r.get("trigger") for r in train)),
        worlds_train=dict(Counter(r["world"] for r in train)),
        worlds_eval=dict(Counter(r["world"] for r in ev)),
        vqa_kinds=dict(Counter(r.get("kind") for r in vqa_tr)),
        vqa_stats=vs_tr, vqa_stats_eval=vs_ev,
        stats=dict(stats), asserts=R,
        eval_worlds=sorted(EVAL_WORLDS),
        rules=[
            "动作通道 100% 空 think",
            "严格零世界泄漏",
            "废除 rem<=0.8 伪到达；center_forward >= 2*arrive",
            "自然语言短目标 + 解禁地形词",
            "LOOK_AT look_still 35~45%；全技能真实 Y；pitch_recovery<=240",
            "blocked 单帧克隆<=2；goto_scan 占 GOTO 5~10%",
            "train ~9000-11500 / eval ~1400-2000；前 3 世界<=52%",
            "VQA 未镜像原文；walkability<=12%；where_neg>=35%",
        ],
    )
    (out / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] -> %s" % out, flush=True)
    return man


if __name__ == "__main__":
    main()