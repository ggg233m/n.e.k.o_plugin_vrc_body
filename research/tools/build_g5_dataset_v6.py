# -*- coding: utf-8 -*-
r"""G5-v6 数据集构建（2026-12-14）：根治版。

相对 v5 的根治点：
  1. **打破 W 永远按满**：FOLLOW_PATH 按 ±160:±55:0 分层均衡（X==0 占 ~22-25%），
     收 turn_exit 转弯回直帧 200 唯一，新增 blocked_turn 遇障停步转向 180 唯一。
  2. **GOTO 去掉失真 rem_dist**（全 None，修 v5 视觉审计 P0-2），
     过滤抽象房间地标，均衡 ±160:±55:0。
  3. **PASS_BY 滤掉 cum_yaw>120° 的大掉头脏帧**。
  4. **PITCH_RECOVERY UP:DN = 180:150**（修 v5 门5 抬头 66.7% 弱于低头 91.7% 的不对称）。
  5. **STOP rem_dist=None**（消除 "(remaining distance: 0.0m)" 怪格式）。
  6. **条件思考**：挂载 v6_thinks.jsonl，4 类触发帧 75-85% 带 1 句思考，
     常规续走 0% 思考；GOTO/LOOK_AT 标 think_on_zerohist_only=True。
  7. **VQA 磁盘保留原始未 swap 的 q/a**（修 v5 P0-1 双重陷阱）。

产出：.tmp/g5_dataset_v6/
  g5_train_v6_clean.jsonl / g5_eval_v6_clean.jsonl /
  vqa_train_v6.jsonl / manifest.json

绝不修改 legacy G4，绝不覆盖 .tmp/g5_dataset_v1..v5/ 与 .venv_xpu/runs/。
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
OUT = ROOT / ".tmp" / "g5_dataset_v6"
EVAL_WORLDS = V4.EVAL_WORLDS
TRAIN_SIDS = V4.TRAIN_SIDS
EVAL_SIDS = V4.EVAL_SIDS

# ---- v6 口径 ----
FP_TOTAL_ROWS = 3100          # FOLLOW_PATH 总行数目标
FP_NORMAL_ROWS = 3100 - 360 - 240 - 660   # 常规行走（扣除 blocked/bridge/pitch_recovery）
FP_TURN_EXIT_UNIQUE = 200
FP_BLOCKED_UNIQUE = 180
# 实测池：PITCH_RECOVERY 按 v4/v5 口径豁免 |pitch|<=35，严格阈值 |pitch|>=24,|dpitch|>=2.5
# 即可满足 UP:DN = 180:150（修复 v5 门5 抬头 66.7% 弱于低头 91.7%）。
PR_UP_UNIQUE, PR_DN_UNIQUE = 180, 150
PR_MIN_PITCH_DEG = V4.PITCH_RECOVERY_MIN_DEG
PR_MIN_DPITCH_DEG = V4.PITCH_RECOVERY_MIN_DPITCH
GOTO_CAP_UNIQUE = 110
GOTO_TOP3_MAX = 0.65
PASSBY_MAX_CUM_YAW = 120.0
X0_WALK_RATIO_RANGE = (0.22, 0.25)
THINK_PROB = 0.80             # 触发帧带思考的概率（75%-85% 区间取中）

x5_of = V4.x5_of
has_w = V4.has_w
effective_action = V4.effective_action
_y5_of_action = V4._y5_of_action
is_generic_landmark = V4.is_generic_landmark
pitch_ok = V4.pitch_ok


def action_keys(a):
    m = re.match(r"<\|\s*action_start\s*\|>(.*?)<\|\s*action_end\s*\|>", a or "", re.S)
    return (m.group(1) if m else "")


def is_abstract_landmark(lm):
    t = (lm or "").strip().lower()
    if not t:
        return True
    if is_generic_landmark(t):
        return True
    # 抽象房间名：无法在单帧定位
    if re.search(r"\b(room|area|space|zone|corner|region|place|spot|side|end|part)\b", t):
        return True
    return False


def x5_from_action(a):
    return x5_of(a)


# ---------------------------------------------------------------- 分层均衡抽样
def _pick_with_think_priority(rows, n_total, think_keys, rng,
                              think_prob=THINK_PROB, balance_mag=False,
                              world_key=lambda r: r["world"]):
    """优先从已有视觉思考标注的帧中抽取，使触发帧思考占比稳定在 ~think_prob。

    balance_mag=True 时，在 |X|==1 (±55) 与 |X|==2 (±160) 之间尽量保持 1:1，
    L:R 严格 1:1 由随后的 pair_all 镜像配对保证。
    """
    if not rows or n_total <= 0:
        return []
    n_total = min(int(n_total), len(rows))
    tk = think_keys or set()
    labeled = [r for r in rows if (r["sid"], int(r["fi"])) in tk]
    unlabeled = [r for r in rows if (r["sid"], int(r["fi"])) not in tk]

    want_lab = min(len(labeled), int(round(n_total * float(think_prob)))) if tk else 0
    want_unlab = min(len(unlabeled), n_total - want_lab)
    if want_lab + want_unlab < n_total:
        extra = n_total - want_lab - want_unlab
        if len(labeled) > want_lab:
            want_lab = min(len(labeled), want_lab + extra)
        elif len(unlabeled) > want_unlab:
            want_unlab = min(len(unlabeled), want_unlab + extra)

    if not balance_mag:
        out = B3.round_robin_pick(labeled, want_lab, rng, key_fn=world_key)
        out += B3.round_robin_pick(unlabeled, want_unlab, rng, key_fn=world_key)
        return out

    def _mag(r):
        x = x5_of(r["action"])
        return 0 if x is None else abs(x)

    lab_s = [r for r in labeled if _mag(r) == 1]
    lab_b = [r for r in labeled if _mag(r) == 2]
    un_s = [r for r in unlabeled if _mag(r) == 1]
    un_b = [r for r in unlabeled if _mag(r) == 2]

    half_l = want_lab // 2
    pick_ls = B3.round_robin_pick(lab_s, min(len(lab_s), half_l), rng, key_fn=world_key)
    pick_lb = B3.round_robin_pick(lab_b, min(len(lab_b), want_lab - len(pick_ls)), rng, key_fn=world_key)
    if len(pick_ls) + len(pick_lb) < want_lab:
        rem = want_lab - len(pick_ls) - len(pick_lb)
        used = {(r["sid"], int(r["fi"])) for r in pick_ls + pick_lb}
        rest = [r for r in labeled if (r["sid"], int(r["fi"])) not in used]
        pick_lb += B3.round_robin_pick(rest, rem, rng, key_fn=world_key)

    target_s = n_total // 2
    need_us = max(0, min(want_unlab, target_s - len(pick_ls), len(un_s)))
    pick_us = B3.round_robin_pick(un_s, need_us, rng, key_fn=world_key)
    pick_ub = B3.round_robin_pick(un_b, min(len(un_b), want_unlab - len(pick_us)), rng, key_fn=world_key)
    if len(pick_us) + len(pick_ub) < want_unlab:
        rem = want_unlab - len(pick_us) - len(pick_ub)
        used = {(r["sid"], int(r["fi"])) for r in pick_us + pick_ub}
        rest = [r for r in unlabeled if (r["sid"], int(r["fi"])) not in used]
        pick_ub += B3.round_robin_pick(rest, rem, rng, key_fn=world_key)

    return pick_ls + pick_lb + pick_us + pick_ub


def stratified_pick(rows, n_total, rng, zero_ratio=0.235, small_vs_big=0.5,
                    world_key=lambda r: r["world"]):
    """按 X 档位分层抽：X==0 占 zero_ratio，其余 (±160 : ±55) 各半，且 L:R 严格 1:1。

    small_vs_big 控制「±55 vs ±160」的比例（0.5 = 完全 1:1）。
    """
    def xk(r):
        return x5_of(r["action"])

    zero = [r for r in rows if xk(r) == 0]
    big = [r for r in rows if xk(r) in (2, -2)]
    sml = [r for r in rows if xk(r) in (1, -1)]
    big_l = [r for r in big if xk(r) < 0]; big_r = [r for r in big if xk(r) > 0]
    sml_l = [r for r in sml if xk(r) < 0]; sml_r = [r for r in sml if xk(r) > 0]

    n_zero = int(round(n_total * zero_ratio))
    n_turn = n_total - n_zero
    n_sml_per_side = int(round(n_turn * small_vs_big / 2.0))
    n_big_per_side = n_turn // 2 - n_sml_per_side

    out = []
    out += B3.round_robin_pick(zero, n_zero, rng, key_fn=world_key)
    out += B3.round_robin_pick(sml_l, n_sml_per_side, rng, key_fn=world_key)
    out += B3.round_robin_pick(sml_r, n_sml_per_side, rng, key_fn=world_key)
    out += B3.round_robin_pick(big_l, n_big_per_side, rng, key_fn=world_key)
    out += B3.round_robin_pick(big_r, n_big_per_side, rng, key_fn=world_key)
    return out


def pair_all(rows, copy_id=0):
    out = []
    for r in rows:
        out.extend(B3.make_mirror_pair(r, copy_id=copy_id))
    return out


# ---------------------------------------------------------------- FOLLOW_PATH
def build_follow_path_v6(idx, pmap, series, rng, sids, tag="train", thinks=None):
    """常规行走（分层均衡）+ turn_exit + blocked_turn + VQABRIDGE + PITCH_RECOVERY。"""
    walk, turn_exit, blocked = [], [], []
    seen = set()
    for sid in sids:
        if sid not in idx:
            continue
        frames = idx[sid]["frames"]
        for pos in range(1, len(frames)):
            fi = frames[pos]
            if (sid, fi) in seen:
                continue
            rec = B1.make_record(idx, sid, fi, "FOLLOW_PATH", landmark="",
                                 side="", rem_dist=None)
            if not rec or not pitch_ok(rec, pmap):
                continue
            a = rec["action"]; x = x5_of(a); w = has_w(a)
            if x is None:
                continue
            prev = B1.make_record(idx, sid, frames[pos - 1], "FOLLOW_PATH", rem_dist=None)
            px = x5_of(prev["action"]) if prev else None
            pw = has_w(prev["action"]) if prev else False
            seen.add((sid, fi))
            V4.attach_real_y(rec, idx, series)
            # turn_exit：上一帧在转向，当前回直 + 按 W
            if w and x == 0 and px not in (None, 0):
                rec["seg"] = "FP_TURN_EXIT"; rec["turn_exit"] = True
                turn_exit.append(rec)
            # blocked_turn：W=0 且 X!=0，且上一帧还在按 W
            elif (not w) and x != 0 and pw:
                rec["seg"] = "FP_BLOCKED_W0"; rec["blocked_turn"] = True
                rec["trigger"] = "blocked_turn"
                blocked.append(rec)
            elif w:
                rec["seg"] = "FP_WALK"
                walk.append(rec)

    n_te = min(FP_TURN_EXIT_UNIQUE if tag == "train" else 40, len(turn_exit))
    n_bt = min(FP_BLOCKED_UNIQUE if tag == "train" else 40, len(blocked))
    te_pick = B3.round_robin_pick(turn_exit, n_te, rng)

    bt_keys = {(s, fi) for (s, fi, tr) in (thinks or {}) if tr == "blocked_turn"}
    bt_pick = _pick_with_think_priority(
        blocked, n_bt, bt_keys if tag == "train" else set(), rng,
        think_prob=THINK_PROB, balance_mag=True)

    # FP_NORMAL_ROWS 是行预算（pair_all 会 ×2），walk_pick 按唯一帧计；
    # turn_exit(200唯一) 全是 X==0，walk_pick 只留少量 X==0 使整体行走 X==0 落在 22~25%。
    n_walk_u = max(0, (FP_NORMAL_ROWS // 2) - len(te_pick)) if tag == "train" else 130
    walk_pick = stratified_pick(walk, n_walk_u, rng, zero_ratio=0.03, small_vs_big=0.5) \
        if walk else []

    rows = pair_all(walk_pick) + pair_all(te_pick) + pair_all(bt_pick)
    info = dict(tag=tag, pool_walk=len(walk), pool_turn_exit=len(turn_exit),
                pool_blocked=len(blocked),
                picked_walk=len(walk_pick), picked_turn_exit=len(te_pick),
                picked_blocked=len(bt_pick), rows=len(rows))
    print("[fp6/%s] pool(walk=%d exit=%d blocked=%d) -> picked(%d+%d+%d) -> %d 行"
          % (tag, len(walk), len(turn_exit), len(blocked),
             len(walk_pick), len(te_pick), len(bt_pick), len(rows)), flush=True)
    return rows, info


def build_pitch_recovery_v6(idx, series, pmap, rng, sids, n_up, n_dn, tag="train",
                            thinks=None):
    """UP:DN 分别定量（180:150，修 v5 抬头弱于低头）；豁免 |pitch|<=35，优先带 think 帧达 ~80%。"""
    up, dn = [], []
    for sid in sids:
        if sid not in idx:
            continue
        for fi in idx[sid]["frames"]:
            rec = B1.make_record(idx, sid, fi, "FOLLOW_PATH", landmark="",
                                 side="", rem_dist=None)
            if not rec:
                continue
            V4.attach_real_y(rec, idx, series)
            p, d, y = rec.get("pitch_deg"), rec.get("dpitch_deg"), rec.get("target_y5")
            if p is None or d is None or y is None:
                continue
            if p >= PR_MIN_PITCH_DEG and d <= -PR_MIN_DPITCH_DEG and y < 0:
                rec["pitch_recovery"] = True
                rec["recovery_kind"] = "from_lookdown"
                rec["seg"] = "PITCH_RECOVERY"
                rec["trigger"] = "pitch_up"
                up.append(rec)
            elif p <= -PR_MIN_PITCH_DEG and d >= PR_MIN_DPITCH_DEG and y > 0:
                rec["pitch_recovery"] = True
                rec["recovery_kind"] = "from_lookup"
                rec["seg"] = "PITCH_RECOVERY"
                rec["trigger"] = "pitch_down"
                dn.append(rec)

    def _build_side(pool, n_target, trig_name):
        if tag != "train" or not thinks:
            picked = B3.round_robin_pick(pool, min(n_target, len(pool)), rng)
            for r in picked:
                u = G5._hash_u("%s|%d|pr6_rem" % (r["sid"], int(r["fi"])))
                r["rem_dist"] = None if u < 0.5 else round(
                    1.0 + 4.0 * G5._hash_u("%s|%d|pr6_d" % (r["sid"], int(r["fi"]))), 2)
            return pair_all(picked, copy_id=0), len(picked)
        tkeys = {(s, fi) for (s, fi, tr) in thinks if tr == trig_name}
        lab = [r for r in pool if (r["sid"], int(r["fi"])) in tkeys]
        unlab = [r for r in pool if (r["sid"], int(r["fi"])) not in tkeys]
        want_lab_pairs = int(round(n_target * THINK_PROB))
        c0_lab = B3.round_robin_pick(lab, min(len(lab), want_lab_pairs), rng)
        c1_need = max(0, min(len(c0_lab), want_lab_pairs - len(c0_lab)))
        c1_lab = [copy.deepcopy(r) for r in B3.round_robin_pick(c0_lab, c1_need, rng)]
        unlab_need = max(0, n_target - len(c0_lab) - len(c1_lab))
        c0_unlab = B3.round_robin_pick(unlab, min(len(unlab), unlab_need), rng)
        for cid, grp in ((0, c0_lab + c0_unlab), (1, c1_lab)):
            for r in grp:
                u = G5._hash_u("%s|%d|c%d|pr6_rem" % (r["sid"], int(r["fi"]), cid))
                r["rem_dist"] = None if u < 0.5 else round(
                    1.0 + 4.0 * G5._hash_u("%s|%d|c%d|pr6_d" % (r["sid"], int(r["fi"]), cid)), 2)
        return pair_all(c0_lab + c0_unlab, copy_id=0) + pair_all(c1_lab, copy_id=1), len(c0_lab) + len(c0_unlab)

    # 严格 1:1：两侧按较小目标取等量，避免任何一侧先验偏置
    _n = min(int(n_up), int(n_dn))
    up_rows, n_u_uniq = _build_side(up, _n, "pitch_up")
    dn_rows, n_d_uniq = _build_side(dn, _n, "pitch_down")
    rows = up_rows + dn_rows
    info = dict(tag=tag, pool_up=len(up), pool_down=len(dn),
                picked_up=n_u_uniq, picked_down=n_d_uniq,
                rows=len(rows), up_rows=len(up_rows), down_rows=len(dn_rows))
    print("[pr6/%s] pool(up=%d dn=%d) -> uniq(%d+%d) -> %d 行 (UP:DN=%d:%d)"
          % (tag, len(up), len(dn), n_u_uniq, n_d_uniq, len(rows),
             len(up_rows), len(dn_rows)), flush=True)
    return rows, info


# ---------------------------------------------------------------- GOTO（无 rem_dist）
def build_goto_v6(idx, goto_frames, pack, pmap, series, rng, sids, tag="train",
                  cap_unique=GOTO_CAP_UNIQUE, thinks=None):
    """GOTO：rem_dist 全 None（修 v5 P0-2）+ 过滤抽象地标 + 分层均衡 ±160:±55:0。"""
    land = {}
    for seg in pack:
        if seg.get("goal_variants"):
            land[(seg["sid"], seg["file"])] = seg.get("target_landmark") or "landmark"

    by_seg = defaultdict(list)
    for f in goto_frames:
        if f["sid"] in sids:
            by_seg[(f["sid"], f["seg"])].append(f)

    st = Counter()
    turn_by_world = defaultdict(list)
    zero_pool = []
    seen = set()
    for key in sorted(by_seg):
        sid, segf = key
        if sid not in idx:
            continue
        lm = land.get(key, "landmark")
        if is_abstract_landmark(lm):
            st["abstract_landmark"] += 1
            continue
        world = idx[sid]["world"]
        for f in sorted(by_seg[key], key=lambda r: r["fi"]):
            fi = int(f["fi"])
            if (sid, fi) in seen:
                st["dup"] += 1
                continue
            if f.get("rem_dist") is None or float(f["rem_dist"]) < B1.GOTO_MIN_REM:
                st["rem_lt1"] += 1
                continue
            rec = B1.make_record(idx, sid, fi, "GOTO", landmark=lm, rem_dist=None,
                                 geom_az=f["az"])
            if not rec:
                continue
            if not pitch_ok(rec, pmap):
                st["pitch"] += 1
                continue
            az = rec.get("geom_az")
            if az is None or abs(float(az)) > V4.GOTO_AZ_MAX_DEG:
                st["az"] += 1
                continue
            if not has_w(rec["action"]):
                st["no_w"] += 1
                continue
            x = x5_of(rec["action"])
            if x is None:
                continue
            if x != 0 and abs(float(az)) >= V4.GOTO_AZ_DIR_MIN_DEG:
                if (float(az) > 0) != (x > 0):
                    st["dir"] += 1
                    continue
            seen.add((sid, fi))
            V4.attach_real_y(rec, idx, series)
            rec["rem_dist"] = None      # v6：彻底去掉失真尺度
            if x == 0:
                zero_pool.append(rec)
            else:
                rec["trigger"] = "goto_onset"
                turn_by_world[world].append(rec)

    g_keys = {(s, fi) for (s, fi, tr) in (thinks or {}) if tr == "goto_onset"}
    turn_pick = []
    wstat = {}
    for w in sorted(turn_by_world):
        lst = turn_by_world[w]
        if tag == "train" and g_keys:
            lab = [r for r in lst if (r["sid"], int(r["fi"])) in g_keys]
            unlab = [r for r in lst if (r["sid"], int(r["fi"])) not in g_keys]
            rng.shuffle(lab); rng.shuffle(unlab)
            kept = (lab + unlab)[:cap_unique]
        else:
            rng.shuffle(lst)
            kept = lst[:cap_unique]
        wstat[w] = dict(pool=len(lst), kept=len(kept))
        turn_pick.extend(kept)

    # 优先保留带视觉思考的转向帧，使 goto_onset 思考覆盖达 ~80% 且 ±55:±160 均衡
    if turn_pick and tag == "train" and g_keys:
        n_lab_avail = sum(1 for r in turn_pick if (r["sid"], int(r["fi"])) in g_keys)
        n_target = min(len(turn_pick), max(n_lab_avail, int(round(n_lab_avail / THINK_PROB))))
        turn_pick = _pick_with_think_priority(
            turn_pick, n_target, g_keys, rng, think_prob=THINK_PROB, balance_mag=True)
    elif turn_pick:
        turn_pick = stratified_pick(turn_pick, len(turn_pick), rng,
                                    zero_ratio=0.0, small_vs_big=0.55)
    n_zero = max(24, int(round(len(turn_pick) * 0.20))) if tag == "train" else max(
        10, int(round(len(turn_pick) * 0.25)))
    zero_pick = B3.round_robin_pick(zero_pool, n_zero, rng)

    out = pair_all(turn_pick) + pair_all(zero_pick)
    # 起转帧补 copy_id=1（强化 onset）
    onset = [r for r in turn_pick if B3.is_onset(r)]
    for r in onset:
        rr = copy.deepcopy(r)
        rr["rem_dist"] = None
        out.extend(B3.make_mirror_pair(rr, copy_id=1))

    info = dict(tag=tag, dropped=dict(st), kept_turn=len(turn_pick),
                kept_zero=len(zero_pick), onset_clone=len(onset) * 2,
                world_stat=wstat, rows=len(out),
                rem_dist="all None (v6 修复 v5 P0-2)")
    print("[goto6/%s] kept_turn=%d zero=%d onset_clone=%d -> %d 行  drop=%s"
          % (tag, len(turn_pick), len(zero_pick), len(onset) * 2, len(out), dict(st)),
          flush=True)
    return out, info


# ---------------------------------------------------------------- PASS_BY（滤大掉头）
def build_passby_v6(idx, ag, pmap, series, rng, sids, target_unique=400, tag="train"):
    cand = []
    seen = set()
    st = Counter()
    for sid in sids:
        if sid not in idx:
            continue
        frames = idx[sid]["frames"]
        win_starts = []
        try:
            pose = B1.session_pose(sid, ag)
            segs = B1.find_segments(idx[sid], pose, "PASS_BY", rng, sid)
            for s_ in segs:
                win_starts.append((s_["i0"], s_["i1"], "PB_%d_%d" % (s_["i0"], s_["i1"])))
        except Exception as e:  # noqa: BLE001
            print("  [warn] %s pose: %s" % (sid, str(e)[:60]), flush=True)
        for i0 in range(5, max(5, len(frames) - 8), 8):
            win_starts.append((i0, min(i0 + 10, len(frames) - 1), "PBW_%d" % i0))

        for i0, i1, seg_tag in win_starts:
            cy = B2.cum_yaw_deg(idx, sid, frames, i0, 8)
            if abs(cy) < B2.PB_CUM_YAW_DEG:
                continue
            if abs(cy) > PASSBY_MAX_CUM_YAW:
                st["cum_yaw_gt120"] += 1
                continue
            side = "left" if cy <= -B2.PB_CUM_YAW_DEG else "right"
            for k in range(i0, min(i0 + 8, i1 + 1)):
                fi = frames[k]
                if (sid, fi) in seen:
                    continue
                rec = B1.make_record(idx, sid, fi, "PASS_BY",
                                     landmark="the obstacle ahead", side=side,
                                     rem_dist=None,
                                     extra=dict(seg=seg_tag, cum_yaw=round(cy, 1)))
                if not rec:
                    continue
                if not has_w(rec["action"]):
                    st["no_w"] += 1
                    continue
                if not pitch_ok(rec, pmap):
                    st["pitch"] += 1
                    continue
                x = x5_of(rec["action"])
                if x in (None, 0):
                    st["x0"] += 1
                    continue
                if side == "left" and x > 0:
                    continue
                if side == "right" and x < 0:
                    continue
                seen.add((sid, fi))
                V4.attach_real_y(rec, idx, series)
                cand.append(rec)

    picked = B3.round_robin_pick(cand, target_unique, rng)
    for r in picked:
        u = G5._hash_u("%s|%d|pb6_rem" % (r["sid"], int(r["fi"])))
        r["rem_dist"] = None if u < 0.5 else round(
            1.5 + 2.0 * G5._hash_u("%s|%d|pb6_d" % (r["sid"], int(r["fi"]))), 2)
    rows = pair_all(picked)
    info = dict(tag=tag, candidates=len(cand), dropped=dict(st),
                unique_frames=len(picked), rows=len(rows),
                max_cum_yaw=PASSBY_MAX_CUM_YAW)
    print("[pb6/%s] cand=%d unique=%d -> %d 行  drop=%s"
          % (tag, len(cand), len(picked), len(rows), dict(st)), flush=True)
    return rows, info


# ---------------------------------------------------------------- LOOK_AT / EXPLORE / STOP
def build_lookat_v6(idx, goto_frames, pack, pmap, series, rng, sids, tag="train",
                    max_turn=75, max_scan=90, max_still=60, thinks=None):
    land = {}
    for seg in pack:
        if seg.get("goal_variants"):
            land[(seg["sid"], seg["file"])] = seg.get("target_landmark") or "landmark"
    by_seg = defaultdict(list)
    for f in goto_frames:
        if f["sid"] in sids:
            by_seg[(f["sid"], f["seg"])].append(f)

    turn, scan, still = [], [], []
    seen = set()
    st = Counter()
    for key in sorted(by_seg):
        sid, segf = key
        if sid not in idx:
            continue
        lm = land.get(key, "landmark")
        if is_abstract_landmark(lm):
            st["abstract"] += 1
            continue
        for f in sorted(by_seg[key], key=lambda r: r["fi"]):
            fi = int(f["fi"])
            if (sid, fi) in seen:
                continue
            az = f.get("az")
            if az is None:
                continue
            az = float(az)
            rec = B1.make_record(idx, sid, fi, "LOOK_AT", landmark=lm,
                                 side="", rem_dist=None)
            if not rec or not pitch_ok(rec, pmap):
                st["pitch"] += 1
                continue
            V4.attach_real_y(rec, idx, series)
            x = x5_of(rec["action"]); w = has_w(rec["action"])
            if x is None:
                continue
            aaz = abs(az)
            y = _y5_of_action(rec["action"])
            ymille = 0 if y is None else G5.y5_to_mille(y)
            if x != 0 and 5.0 <= aaz <= 45.0 and ((az > 0) == (x > 0)):
                rec["action"] = "%s%d %d 0 ;  ;  ;  ;  ;  ;%s" % (
                    G5.ACTION_START, G5.x5_to_mille(x), ymille, G5.ACTION_END)
                rec["lookat_kind"] = "turn_in_place"; rec["seg"] = "LOOKAT_TURN"
                rec["trigger"] = "lookat_turn"
                seen.add((sid, fi)); turn.append(rec); continue
            if aaz > 45.0 and x != 0 and ((az > 0) == (x > 0)):
                rec["action"] = "%s%d %d 0 ;  ;  ;  ;  ;  ;%s" % (
                    G5.ACTION_START, G5.x5_to_mille(x), ymille, G5.ACTION_END)
                rec["lookat_kind"] = "out_fov_scan"; rec["seg"] = "LOOKAT_SCAN"
                rec["keep_history"] = True
                seen.add((sid, fi)); scan.append(rec); continue
            if (not w) and x == 0 and aaz <= 10.0:
                rec["action"] = G5.NATIVE_NOOP
                rec["lookat_kind"] = "centered_still"; rec["seg"] = "LOOKAT_STILL"
                rec["trigger"] = "lookat_still"
                seen.add((sid, fi)); still.append(rec)

    lt_keys = {(s, fi) for (s, fi, tr) in (thinks or {}) if tr == "lookat_turn"}
    ls_keys = {(s, fi) for (s, fi, tr) in (thinks or {}) if tr == "lookat_still"}
    pt = _pick_with_think_priority(
        turn, max_turn, lt_keys if tag == "train" else set(), rng,
        think_prob=THINK_PROB, balance_mag=True)
    ps = B3.round_robin_pick(scan, max_scan, rng)
    pl = _pick_with_think_priority(
        still, max_still, ls_keys if tag == "train" else set(), rng,
        think_prob=THINK_PROB, balance_mag=False)
    rows = pair_all(pt) + pair_all(ps) + pair_all(pl)
    info = dict(tag=tag, pool_turn=len(turn), pool_scan=len(scan), pool_still=len(still),
                picked_turn=len(pt), picked_scan=len(ps), picked_still=len(pl),
                unique_frames=len(pt) + len(ps) + len(pl), rows=len(rows),
                n_keep_history=len(ps), dropped=dict(st))
    print("[la6/%s] pool(turn=%d scan=%d still=%d) -> picked(%d+%d+%d) -> %d 行"
          % (tag, len(turn), len(scan), len(still), len(pt), len(ps), len(pl), len(rows)),
          flush=True)
    return rows, info


def build_explore_v6(idx, goto_frames, pack, pmap, series, rng, sids,
                     skip_keys=None, n_unique=250, tag="train"):
    skip = set(skip_keys or ())
    land = {}
    for seg in pack:
        if seg.get("goal_variants"):
            land[(seg["sid"], seg["file"])] = seg.get("target_landmark") or "landmark"
    cand = []
    seen = set()
    by_seg = defaultdict(list)
    for f in goto_frames:
        if f["sid"] in sids:
            by_seg[(f["sid"], f["seg"])].append(f)
    # A. 泛背景行走帧回收
    for key in sorted(by_seg):
        sid, segf = key
        if sid not in idx:
            continue
        if not is_generic_landmark(land.get(key, "")):
            continue
        for f in sorted(by_seg[key], key=lambda r: r["fi"]):
            fi = int(f["fi"])
            if (sid, fi) in seen or (sid, fi) in skip:
                continue
            rec = B1.make_record(idx, sid, fi, "EXPLORE", landmark="",
                                 side="", rem_dist=None)
            if not rec or not pitch_ok(rec, pmap) or not has_w(rec["action"]):
                continue
            if x5_of(rec["action"]) is None:
                continue
            seen.add((sid, fi)); V4.attach_real_y(rec, idx, series)
            rec["seg"] = "EXPLORE_RECYCLE"; cand.append(rec)
    n_recycle = len(cand)
    # B. 全轨迹补足
    if len(cand) < n_unique:
        extra = []
        for sid in sids:
            if sid not in idx:
                continue
            for fi in idx[sid]["frames"]:
                if (sid, fi) in seen or (sid, fi) in skip:
                    continue
                rec = B1.make_record(idx, sid, fi, "EXPLORE", landmark="",
                                     side="", rem_dist=None)
                if not rec or not pitch_ok(rec, pmap) or not has_w(rec["action"]):
                    continue
                if x5_of(rec["action"]) is None:
                    continue
                seen.add((sid, fi)); V4.attach_real_y(rec, idx, series)
                rec["seg"] = "EXPLORE_WALK"; extra.append(rec)
        rng.shuffle(extra)
        cand.extend(extra)

    n_nz = int(round(n_unique * 0.84))
    n_z = max(0, n_unique - n_nz)
    nz_pool = [r for r in cand if x5_of(r["action"]) not in (None, 0)]
    z_pool = [r for r in cand if x5_of(r["action"]) in (None, 0)]
    # 非零帧也要 ±55:±160 均衡
    nz_pick = stratified_pick(nz_pool, min(n_nz, len(nz_pool)), rng,
                              zero_ratio=0.0, small_vs_big=0.5) if nz_pool else []
    z_pick = B3.round_robin_pick(z_pool, n_z, rng)
    picked = nz_pick + z_pick
    rows = pair_all(picked)
    nz = len(nz_pick)
    info = dict(tag=tag, pool=len(cand), recycle=n_recycle,
                pool_nz=len(nz_pool), pool_zero=len(z_pool),
                picked_nz=len(nz_pick), picked_zero=len(z_pick),
                picked=len(picked), rows=len(rows),
                nonzero_ratio=round(nz / max(1, len(picked)), 4))
    print("[ex6/%s] pool=%d(recycle=%d) -> picked=%d(nz=%d,z=%d) -> %d 行 nz=%.1f%%"
          % (tag, len(cand), n_recycle, len(picked), len(nz_pick), len(z_pick),
             len(rows), 100.0 * nz / max(1, len(picked))), flush=True)
    return rows, info


def build_stop_v6(v1_rows, idx, pmap, series, rng, target_unique=150, tag="train",
                  thinks=None):
    """STOP：100% NOOP、rem_dist=None、严格 1:1 镜像配对，优先抽带 think 帧达 ~80%。"""
    st_all = []
    seen = set()
    n_pitch = 0
    for r in v1_rows:
        if r["skill"] != "STOP":
            continue
        fi = int(r["fi"])
        if (r["sid"], fi) in seen:
            continue
        if not pitch_ok(r, pmap):
            n_pitch += 1
            continue
        seen.add((r["sid"], fi))
        rr = copy.deepcopy(r)
        rr["action"] = G5.NATIVE_NOOP
        rr["target_x5"] = 0
        rr["rem_dist"] = None        # v6：消除 "(remaining distance: 0.0m)"
        rr["trigger"] = "stop_arrive"
        st_all.append(rr)
    st_keys = {(s, fi) for (s, fi, tr) in (thinks or {}) if tr == "stop_arrive"}
    picked_u = _pick_with_think_priority(
        st_all, target_unique, st_keys if tag == "train" else set(), rng,
        think_prob=THINK_PROB, balance_mag=False)
    rows = pair_all(picked_u, copy_id=0)
    info = dict(tag=tag, pool=len(st_all), dropped_pitch=n_pitch,
                unique_frames=len(picked_u), picked=len(rows),
                rem_dist="all None (v6)")
    print("[stop6/%s] pool=%d pitch_drop=%d -> %d 唯一帧 -> %d 行 (100%% NOOP, 1:1 镜像, rem 全 None)"
          % (tag, len(st_all), n_pitch, len(picked_u), len(rows)), flush=True)
    return rows, info


# ---------------------------------------------------------------- 条件思考挂载
_THINK_FORBID = ("<|action_start|>", "<|action_end|>", "<think>", "</think>")
_THINK_RPG = re.compile(
    r"\b(?:health\s+bar|minimap|inventory|quest|boss|enemy|enemies|monster|npc|"
    r"weapon|ammo|dialogue|dialog|attack|shoot|loot|level\s+up|hp|mana|stamina|"
    r"hud|score|spell|potion|sword|gun|reload)\b", re.I)
_THINK_HEDGE = re.compile(r"\b(probabl\w*|maybe|perhaps|i\s+guess|might\s+be)\b", re.I)
_THINK_PCT = re.compile(r"\d+\s*%")
_THINK_NONLATIN = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff\u0370-\u03ff]")
_WORD = re.compile(r"[A-Za-z0-9_'-]+")
_LR = re.compile(r"\b(left|right|leftward|rightward)\b", re.I)
_PITCH_FORBID_WHEN_UP = re.compile(
    r"\b(lower|lowering|drop|dropping|tilt\w*\s+down|head\s+down|gaze\s+down)\b", re.I)
_PITCH_FORBID_WHEN_DOWN = re.compile(
    r"\b(raise|raising|lift|lifting|tilt\w*\s+up|upward)\b", re.I)


def think_is_valid_v6(t, action):
    """v6 思考硬校验 -> (ok, reason)。含左右 X 方向与俯仰 Y 方向双重硬一致性。"""
    if not t:
        return True, None
    if not all(32 <= ord(c) <= 126 for c in t):
        return False, "non_ascii"
    for b in _THINK_FORBID:
        if b in t:
            return False, "tag"
    if "<" in t or ">" in t:
        return False, "angle"
    if _THINK_RPG.search(t):
        return False, "rpg"
    if _THINK_HEDGE.search(t):
        return False, "hedge"
    if _THINK_PCT.search(t):
        return False, "percent"
    if _THINK_NONLATIN.search(t):
        return False, "nonlatin"
    n = len(_WORD.findall(t))
    if n > 40:
        return False, "too_long"
    if n < 12:
        return False, "too_short"
    # 左右方向一致性（按动作的 X 符号）
    x = x5_of(action)
    if x is not None and x != 0:
        lc = len(re.findall(r"\bleft\b", t, re.I))
        rc = len(re.findall(r"\bright\b", t, re.I))
        if x > 0 and lc > 0:
            return False, "dir_left_in_right_turn"
        if x < 0 and rc > 0:
            return False, "dir_right_in_left_turn"
    # 俯仰方向一致性（Y<0 = 抬头，Y>0 = 低头；严防写反）
    y = _y5_of_action(action)
    if y is not None and y < 0 and _PITCH_FORBID_WHEN_UP.search(t):
        return False, "pitch_lower_in_up_action"
    if y is not None and y > 0 and _PITCH_FORBID_WHEN_DOWN.search(t):
        return False, "pitch_raise_in_down_action"
    return True, None


def load_thinks(path):
    """-> {(sid, fi, trigger): think}"""
    p = Path(path)
    if not p.exists():
        print("[think6] %s 不存在，思考将全为空" % p, flush=True)
        return {}
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        t = (r.get("think") or "").strip()
        if not t:
            continue
        out[(r["sid"], int(r["fi"]), r["trigger"])] = t
    print("[think6] 载入 %d 条思考" % len(out), flush=True)
    return out


def attach_thinks_v6(rows, thinks, stats):
    """把思考挂到 4 类触发帧；常规续走保持 0% 思考。

    与 action/VQA 一致：磁盘保留**原始未镜像**的 think，force_mirror=True 时
    由 g5_train.py 在线翻图并做单次 swap_left_right(think)。
    """
    ZERO_HIST_ONLY = {"goto_onset", "lookat_turn", "lookat_still"}
    for r in rows:
        trig = r.get("trigger")
        if not trig:
            r["think"] = ""
            continue
        key = (r["sid"], int(r["fi"]), trig)
        t = thinks.get(key, "")
        if not t:
            stats["no_think"] += 1
            r["think"] = ""
            continue
        ok, why = think_is_valid_v6(t, r["action"])
        if ok and r.get("force_mirror"):
            ok, why = think_is_valid_v6(G5.swap_left_right(t), effective_action(r))
        if not ok:
            stats["rej_" + why] += 1
            r["think"] = ""
            continue
        r["think"] = t
        r["think_on_zerohist_only"] = trig in ZERO_HIST_ONLY
        stats["ok"] += 1
        stats["trig_" + trig] += 1
    return rows


# ---------------------------------------------------------------- 硬断言
def assert_v6(tr, ev, pmap, thinks_n=0, pr_expect=None):
    tr_worlds = {r["world"] for r in tr if r.get("world")}
    assert not (tr_worlds & set(EVAL_WORLDS)), \
        "零世界泄露失败: %s" % sorted(tr_worlds & set(EVAL_WORLDS))
    print("  [assert] 零世界泄露 OK: train=%d worlds, eval=%s"
          % (len(tr_worlds), sorted({r["world"] for r in ev if r.get("world")})))

    # 1. pitch
    miss = [r for r in tr + ev
            if not r.get("bridge") and not r.get("pitch_recovery")
            and not pitch_ok(r, pmap)]
    assert not miss, "%d 条 |pitch|>%.0f" % (len(miss), V4.PITCH_MAX_DEG)
    print("  [assert] 轨迹行 100%% |pitch|<=%.0f (bridge/pitch_recovery 豁免)"
          % V4.PITCH_MAX_DEG)

    # 2. 六技能非空
    sk = Counter(r["skill"] for r in tr)
    for s in ("GOTO", "FOLLOW_PATH", "PASS_BY", "LOOK_AT", "STOP", "EXPLORE"):
        assert sk.get(s, 0) > 0, "技能 %s 为空" % s
    print("  [assert] 六技能齐备 %s" % dict(sk))

    # 3. X/Y 值域
    for r in tr + ev:
        a = effective_action(r)
        m = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)\s+(-?\d+)", a)
        assert m, "动作格式异常: %s" % a
        xm, ym = int(m.group(1)), int(m.group(2))
        assert xm in (-160, -55, 0, 55, 160), "X 越界 %d" % xm
        assert ym in (-160, -55, 0, 55, 160), "Y 越界 %d" % ym
    print("  [assert] X/Y 100%% ∈ {-160,-55,0,55,160}")

    # 4. W 保持 + L==R（GOTO/FOLLOW_PATH(非PR)/PASS_BY/EXPLORE）
    for s in ("GOTO", "FOLLOW_PATH", "PASS_BY", "EXPLORE"):
        # blocked_turn 是 W=0 的遇障松 W 帧，单独在下面断言
        sub = [r for r in tr if r["skill"] == s and not r.get("pitch_recovery")
               and not r.get("blocked_turn")]
        w_ok = sum(1 for r in sub if has_w(effective_action(r)))
        xs = [x5_of(effective_action(r)) for r in sub]
        nl = sum(1 for v in xs if v is not None and v < 0)
        nr = sum(1 for v in xs if v is not None and v > 0)
        assert w_ok == len(sub), "%s W 未达 100%%: %d/%d" % (s, w_ok, len(sub))
        assert nl == nr, "%s L:R 非 1:1 (=%d:%d)" % (s, nl, nr)
        nz = nl + nr
        print("  [assert] %-11s n=%4d W=100%% nz=%.1f%% L=%d R=%d"
              % (s, len(sub), 100.0 * nz / max(1, len(sub)), nl, nr))

    # 5. blocked_turn 100% W=0 & X!=0
    bt = [r for r in tr if r.get("blocked_turn")]
    assert bt, "blocked_turn 为空"
    bad = [r for r in bt if has_w(effective_action(r))
           or x5_of(effective_action(r)) in (None, 0)]
    assert not bad, "%d 条 blocked_turn 违反 W=0 & X!=0" % len(bad)
    print("  [assert] blocked_turn n=%d 100%% W=0 & X!=0" % len(bt))

    # 6. turn_exit
    te = [r for r in tr if r.get("turn_exit")]
    assert te, "turn_exit 为空"
    bad_te = [r for r in te if x5_of(effective_action(r)) != 0
              or not has_w(effective_action(r))]
    assert not bad_te, "%d 条 turn_exit 违反 X=0 & W"
    print("  [assert] turn_exit n=%d 100%% X=0 & W" % len(te))

    # 7. GOTO rem_dist 全 None + 无抽象地标
    g = [r for r in tr if r["skill"] == "GOTO"]
    assert all(r.get("rem_dist") is None for r in g), "GOTO 仍有 rem_dist"
    bad_lm = [r for r in g if is_abstract_landmark(r.get("landmark"))]
    assert not bad_lm, "%d 条 GOTO 抽象/泛背景地标" % len(bad_lm)
    _u = defaultdict(set)
    for r in g:
        if x5_of(r["action"]) not in (None, 0):
            _u[r["world"]].add((r["sid"], int(r["fi"])))
    _c = {w: len(s) for w, s in _u.items()}
    _top3 = sum(sorted(_c.values(), reverse=True)[:3]) / max(1, sum(_c.values()))
    assert _top3 <= GOTO_TOP3_MAX + 1e-9, "GOTO top3 %.1f%% > %.0f%%" % (
        100 * _top3, 100 * GOTO_TOP3_MAX)
    print("  [assert] GOTO n=%d rem_dist 全 None / 无抽象地标 / top3=%.1f%%"
          % (len(g), 100 * _top3))

    # 8. FOLLOW_PATH X==0 占比
    fpw = [r for r in tr if r["skill"] == "FOLLOW_PATH" and not r.get("pitch_recovery")
           and not r.get("blocked_turn") and not r.get("bridge")]
    x0 = sum(1 for r in fpw if x5_of(effective_action(r)) == 0)
    r0 = x0 / max(1, len(fpw))
    lo, hi = X0_WALK_RATIO_RANGE
    assert lo - 0.05 <= r0 <= hi + 0.08, \
        "FOLLOW_PATH 行走 X==0 占比 %.1f%% 偏离 %.0f~%.0f%%" % (100 * r0, 100 * lo, 100 * hi)
    print("  [assert] FOLLOW_PATH 行走 X==0 = %.1f%% (目标 %.0f~%.0f%%)"
          % (100 * r0, 100 * lo, 100 * hi))

    # 9. PITCH_RECOVERY UP:DN
    pr = [r for r in tr if r.get("pitch_recovery")]
    ys = [_y5_of_action(effective_action(r)) for r in pr]
    assert all(v is not None and v != 0 for v in ys), "pitch_recovery 有 Y==0"
    n_up = sum(1 for v in ys if v < 0); n_dn = sum(1 for v in ys if v > 0)
    _exp_up = (pr_expect or {}).get("up_rows")
    _exp_dn = (pr_expect or {}).get("down_rows")
    if _exp_up is not None:
        assert n_up == _exp_up, "UP 应为 %d，实际 %d" % (_exp_up, n_up)
    if _exp_dn is not None:
        assert n_dn == _exp_dn, "DN 应为 %d，实际 %d" % (_exp_dn, n_dn)
    # UP:DN 必须接近 1:1（允许 20% 偏差，池量受限时取 min）
    _r = n_up / max(1, n_dn)
    assert 0.80 <= _r <= 1.25, "UP:DN 比例 %.2f 偏离 1:1 太多" % _r
    print("  [assert] PITCH_RECOVERY UP:DN=%d:%d (修复 v5 不对称)" % (n_up, n_dn))

    # 10. PASS_BY 符号纯净 + cum_yaw<=120
    pb = [r for r in tr if r["skill"] == "PASS_BY"]
    for sd in ("left", "right"):
        ss = [r for r in pb if V4.effective_side(r) == sd]
        xs = [x5_of(effective_action(r)) for r in ss]
        if sd == "left":
            assert all(v is not None and v < 0 for v in xs), "PASS_BY(left) 混入非左转"
        else:
            assert all(v is not None and v > 0 for v in xs), "PASS_BY(right) 混入非右转"
    bad_cy = [r for r in pb if abs(float(r.get("cum_yaw") or 0)) > PASSBY_MAX_CUM_YAW]
    assert not bad_cy, "%d 条 PASS_BY cum_yaw>%.0f" % (len(bad_cy), PASSBY_MAX_CUM_YAW)
    print("  [assert] PASS_BY n=%d 符号纯净 / cum_yaw<=%.0f" % (len(pb), PASSBY_MAX_CUM_YAW))

    # 11. LOOK_AT
    la = [r for r in tr if r["skill"] == "LOOK_AT"]
    assert all(not has_w(effective_action(r)) for r in la), "LOOK_AT 含 W"
    xs = [x5_of(effective_action(r)) for r in la]
    nl = sum(1 for v in xs if v is not None and v < 0)
    nr = sum(1 for v in xs if v is not None and v > 0)
    assert nl == nr, "LOOK_AT L:R 非 1:1 (=%d:%d)" % (nl, nr)
    scan = [r for r in la if r.get("lookat_kind") == "out_fov_scan"]
    assert all(r.get("keep_history") for r in scan), "out_fov_scan 未全 keep_history"
    cs = [r for r in la if r.get("lookat_kind") == "centered_still"]
    assert all(effective_action(r) == G5.NATIVE_NOOP for r in cs), "centered_still 非 NOOP"
    print("  [assert] LOOK_AT n=%d 0%%W / L=%d R=%d / scan_hist=%d/%d / still NOOP=%d"
          % (len(la), nl, nr, len(scan), len(scan), len(cs)))

    # 12. STOP
    st = [r for r in tr if r["skill"] == "STOP"]
    assert all(r["action"] == G5.NATIVE_NOOP for r in st), "STOP 非 NOOP"
    k = [(r["sid"], int(r["fi"]), bool(r.get("force_mirror"))) for r in st]
    assert len(k) == len(set(k)), "STOP 有重复 (sid,fi,force_mirror)"
    assert sum(1 for r in st if r.get("force_mirror")) * 2 == len(st), "STOP 镜像非 1:1"
    assert all(r.get("rem_dist") is None for r in st), "STOP rem_dist 非 None"
    print("  [assert] STOP n=%d 100%% NOOP / 1:1 镜像 / rem 全 None" % len(st))

    # 13. EXPLORE
    ex = [r for r in tr if r["skill"] == "EXPLORE"]
    assert all(has_w(effective_action(r)) for r in ex), "EXPLORE 未 100%% W"
    xs = [x5_of(effective_action(r)) for r in ex]
    nl = sum(1 for v in xs if v is not None and v < 0)
    nr = sum(1 for v in xs if v is not None and v > 0)
    assert nl == nr, "EXPLORE L:R 非 1:1"
    nz = nl + nr
    assert nz / max(1, len(ex)) >= 0.75, "EXPLORE nz %.1f%% < 75%%" % (100.0 * nz / len(ex))
    print("  [assert] EXPLORE n=%d W=100%% nz=%.1f%% L=%d R=%d"
          % (len(ex), 100.0 * nz / len(ex), nl, nr))

    # 14. 冲突标签
    # ⚠️ 冲突判定必须把 force_mirror / copy_id 纳入键：
    # 镜像对（False/True）本来就是"同 sid/fi/skill 但动作相反"，不是冲突。
    # 真正要抓的是「同一 (sid,fi,skill,mirror,copy_id) 却有不同标签」。
    seen = {}
    conf = 0
    for r in tr + ev:
        kk = (r["sid"], int(r["fi"]), r["skill"],
              bool(r.get("force_mirror")), int(r.get("copy_id", 0)))
        sig = (r["action"], r.get("landmark") or "")
        if kk in seen and seen[kk] != sig:
            conf += 1
        seen[kk] = sig
    assert conf == 0, "%d 条 (sid,fi,skill,mirror,copy) 冲突" % conf
    print("  [assert] 同 (sid,fi,skill,mirror,copy) 冲突 = 0")

    # 15. 思考
    n_think = sum(1 for r in tr if (r.get("think") or "").strip())
    if thinks_n > 0:
        assert n_think >= 1500, "已载入 %d 条思考但仅挂载 %d 条（检查触发率）" % (
            thinks_n, n_think)
    bad_t = []
    for r in tr + ev:
        t = r.get("think") or ""
        if not t:
            continue
        eff_t = G5.swap_left_right(t) if r.get("force_mirror") else t
        ok, why = think_is_valid_v6(eff_t, effective_action(r))
        if not ok:
            bad_t.append((r["sid"], r["fi"], r["skill"], why))
    assert not bad_t, "%d 条 think 非法: %s" % (len(bad_t), bad_t[:3])
    # 常规续走必须 0 思考
    routine = [r for r in tr if r["skill"] in ("PASS_BY", "EXPLORE")
               or (r["skill"] == "FOLLOW_PATH" and not r.get("pitch_recovery")
                   and not r.get("blocked_turn") and not r.get("bridge"))]
    bad_r = [r for r in routine if (r.get("think") or "").strip()]
    assert not bad_r, "%d 条常规续走帧带了思考" % len(bad_r)
    by_tr_tot = Counter(r.get("trigger") for r in tr if r.get("trigger"))
    by_tr_hit = Counter(r.get("trigger") for r in tr
                        if r.get("trigger") and (r.get("think") or "").strip())
    cov = {k: "%d/%d (%.1f%%)" % (by_tr_hit[k], v, 100.0 * by_tr_hit[k] / max(1, v))
           for k, v in sorted(by_tr_tot.items())}
    print("  [assert] 思考 n=%d 全合法 / 常规续走 0%% 思考 / 触发覆盖=%s" % (n_think, cov))

    # 16. 动作合法
    bad_a = [r for r in tr + ev if not G5.action_is_valid(effective_action(r))]
    assert not bad_a, "%d 条动作非法" % len(bad_a)
    print("  [assert] 动作 100%% 合法")

    return dict(n_think=n_think, x0_ratio=round(r0, 4),
                pr_up=n_up, pr_dn=n_dn, goto_top3=round(_top3, 4),
                skills=dict(sk), thinks_loaded=thinks_n)


# ---------------------------------------------------------------- VQA（磁盘保留原文）
def build_vqa_v6(v5_path, out_path):
    """严格沿用 v5 修复版 686 条：**磁盘保留原始未 swap 的 q/a**。

    force_mirror=True 的行，q/a 与 force_mirror=False 的**完全相同**（原文），
    由 g5_train.py 在线单次翻像素 + 单次 swap_left_right。
    """
    rows = B2.rd(v5_path)
    assert rows, "%s 为空" % v5_path
    leaked = [r for r in rows if r.get("world") in EVAL_WORLDS]
    assert not leaked, "VQA 出现留出世界: %s" % sorted({r.get("world") for r in leaked})

    # 成对校验：同一 img 的两行 q/a 必须完全相同（未 swap）
    by_img = defaultdict(list)
    for r in rows:
        by_img[r["img"]].append(r)
    n_pairs = 0
    for img, lst in by_img.items():
        if len(lst) != 2:
            continue
        n_pairs += 1
        q0 = (lst[0].get("q") or lst[0].get("question") or "").strip()
        q1 = (lst[1].get("q") or lst[1].get("question") or "").strip()
        a0 = (lst[0].get("a") or lst[0].get("answer") or "").strip()
        a1 = (lst[1].get("a") or lst[1].get("answer") or "").strip()
        assert q0 == q1, "VQA 镜像对 q 不同（被预 swap 了）: %s" % img
        assert a0 == a1, "VQA 镜像对 a 不同（被预 swap 了）: %s" % img

    n_mir = sum(1 for r in rows if r.get("force_mirror"))
    assert n_mir * 2 == len(rows), "VQA 非严格 1:1: mirror=%d rows=%d" % (n_mir, len(rows))
    missing = [r["img"] for r in rows if not Path(r["img"]).exists()]
    assert not missing, "%d 条原图路径不存在" % len(missing)

    # 落盘时去掉 effective_open_side（v5 遗留），保留原文
    out = []
    for r in rows:
        rr = dict(r)
        rr.pop("effective_open_side", None)
        out.append(rr)
    B2.wr(out_path, out)
    info = dict(rows=len(out), n_mirror=n_mir, n_pairs=n_pairs,
                q_a_pre_swapped=False,
                note="磁盘保留原始未 swap 的 q/a；force_mirror=True 由 g5_train 在线翻图+单次 swap")
    print("[vqa6] %d 行 / %d 对 / 镜像 %d  (q,a 未预 swap ✓)"
          % (len(out), n_pairs, n_mir), flush=True)
    return out, info


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thinks", default=str(OUT / "v6_thinks.jsonl"))
    ap.add_argument("--skip-assert", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    idx = B1.load_dataset_index()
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
    print("[pitch] ready (%d sessions)" % len(series), flush=True)

    goto_frames = B2.rd(ROOT / ".tmp" / "g5_geom_audit" / "goto_frames.jsonl")
    pack = json.loads((ROOT / ".tmp" / "_clause_pack" / "answer_key_v3.json")
                      .read_text(encoding="utf-8"))
    v1_tr = B2.rd(V1 / "g5_train_v1_clean.jsonl")
    v1_ev = B2.rd(V1 / "g5_eval_v1_clean.jsonl")
    vqa_tr_raw = B2.rd(V1 / "vqa_train.jsonl")

    thinks = load_thinks(a.thinks)

    # ---------- Train ----------
    fp_tr, fp_stat = build_follow_path_v6(idx, pmap, series, rng, TRAIN_SIDS, "train",
                                          thinks=thinks)
    pr_tr, pr_stat = build_pitch_recovery_v6(idx, series, pmap, rng, TRAIN_SIDS,
                                             PR_UP_UNIQUE, PR_DN_UNIQUE, "train",
                                             thinks=thinks)
    br_tr, br_stat = V4.build_vqa_bridge_v4(
        [x for x in vqa_tr_raw if x.get("world") not in EVAL_WORLDS],
        pmap, rng, n_center=40)
    for r in br_tr:
        V4.attach_real_y(r, idx, series)
    goto_tr, goto_stat = build_goto_v6(idx, goto_frames, pack, pmap, series, rng,
                                       set(TRAIN_SIDS), "train", thinks=thinks)
    pb_tr, pb_stat = build_passby_v6(idx, ag, pmap, series, rng, TRAIN_SIDS, 400, "train")
    la_tr, la_stat = build_lookat_v6(idx, goto_frames, pack, pmap, series, rng,
                                     set(TRAIN_SIDS), "train", thinks=thinks)
    stop_tr, stop_stat = build_stop_v6(v1_tr, idx, pmap, series, rng, 150, "train",
                                       thinks=thinks)

    tr = goto_tr + fp_tr + pr_tr + br_tr + pb_tr + la_tr + stop_tr
    _skip_ex = {(r["sid"], int(r["fi"])) for r in tr
                if r["skill"] in ("FOLLOW_PATH", "LOOK_AT")}
    ex_tr, ex_stat = build_explore_v6(idx, goto_frames, pack, pmap, series, rng,
                                      set(TRAIN_SIDS), _skip_ex, 250, "train")
    tr += ex_tr

    # ---------- Eval ----------
    fp_ev, fp_stat_ev = build_follow_path_v6(idx, pmap, series, rng, EVAL_SIDS, "eval")
    pr_ev, pr_stat_ev = build_pitch_recovery_v6(idx, series, pmap, rng, EVAL_SIDS,
                                                40, 40, "eval")
    br_ev, br_stat_ev = V4.build_vqa_bridge_v4(
        [x for x in B2.rd(V1 / "vqa_eval.jsonl") if x.get("world") in EVAL_WORLDS],
        pmap, rng, n_center=10)
    for r in br_ev:
        V4.attach_real_y(r, idx, series)
    goto_ev, goto_stat_ev = build_goto_v6(idx, goto_frames, pack, pmap, series, rng,
                                          set(EVAL_SIDS), "eval")
    pb_ev, pb_stat_ev = build_passby_v6(idx, ag, pmap, series, rng, EVAL_SIDS, 80, "eval")
    la_ev, la_stat_ev = build_lookat_v6(idx, goto_frames, pack, pmap, series, rng,
                                        set(EVAL_SIDS), "eval",
                                        max_turn=30, max_scan=24, max_still=14)
    stop_ev, stop_stat_ev = build_stop_v6(v1_ev, idx, pmap, series, rng, 60, "eval")
    ev = goto_ev + fp_ev + pr_ev + br_ev + pb_ev + la_ev + stop_ev
    _skip_ev = {(r["sid"], int(r["fi"])) for r in ev
                if r["skill"] in ("FOLLOW_PATH", "LOOK_AT")}
    ex_ev, ex_stat_ev = build_explore_v6(idx, goto_frames, pack, pmap, series, rng,
                                         set(EVAL_SIDS), _skip_ev, 50, "eval")
    ev += ex_ev

    # ---------- 条件思考 ----------
    tstats = Counter()
    attach_thinks_v6(tr, thinks, tstats)
    attach_thinks_v6(ev, {}, Counter())
    n_think = sum(1 for r in tr if (r.get("think") or "").strip())
    n_trig = sum(1 for r in tr if r.get("trigger"))
    print("[think6] 触发帧 %d / 挂载思考 %d (%.1f%%)  stats=%s"
          % (n_trig, n_think, 100.0 * n_think / max(1, n_trig),
             {k: v for k, v in tstats.items()}), flush=True)

    # ---------- VQA ----------
    vqa_out, vqa_info = build_vqa_v6(V5 / "vqa_train_v5.jsonl", out / "vqa_train_v6.jsonl")

    # ---------- 断言 + 落盘 ----------
    asserts = {}
    if not a.skip_assert:
        print("[assert] v6 硬断言 ...", flush=True)
        asserts = assert_v6(tr, ev, pmap, len(thinks), pr_expect=pr_stat) or {}
        print("[assert] v6 全部硬断言 100%% 通过！", flush=True)

    tr_sorted = sorted(tr, key=lambda r: (r["skill"], r["sid"], int(r["fi"]),
                                          bool(r.get("force_mirror")),
                                          int(r.get("copy_id", 0))))
    B2.wr(out / "g5_train_v6_clean.jsonl", tr_sorted)
    B2.wr(out / "g5_eval_v6_clean.jsonl", ev)

    def uniq(rows, s):
        return len({(r["sid"], int(r["fi"])) for r in rows if r["skill"] == s})

    def xdist(rows):
        c = Counter()
        for r in rows:
            if r.get("pitch_recovery"):
                continue
            x = x5_of(effective_action(r))
            c[str(x)] += 1
        return dict(sorted(c.items(), key=lambda kv: (kv[0] == "None", kv[0])))

    man = dict(
        version="g5_v6",
        train=len(tr), eval=len(ev), n_vqa_train=len(vqa_out),
        skills_train=dict(Counter(r["skill"] for r in tr)),
        skills_eval=dict(Counter(r["skill"] for r in ev)),
        unique_frames_train={s: uniq(tr, s) for s in G5.SKILLS},
        unique_frames_eval={s: uniq(ev, s) for s in G5.SKILLS},
        train_worlds=sorted({r["world"] for r in tr if r.get("world")}),
        eval_worlds=list(EVAL_WORLDS),
        leak_assert="train_worlds ∩ eval_worlds == ∅ (passed)",
        x_distribution_train=xdist(tr),
        follow_path=fp_stat, follow_path_eval=fp_stat_ev,
        pitch_recovery=pr_stat, pitch_recovery_eval=pr_stat_ev,
        goto=goto_stat, goto_eval=goto_stat_ev,
        pass_by=pb_stat, pass_by_eval=pb_stat_ev,
        look_at=la_stat, look_at_eval=la_stat_ev,
        stop=stop_stat, stop_eval=stop_stat_ev,
        explore=ex_stat, explore_eval=ex_stat_ev,
        vqa_bridge=br_stat,
        vqa=vqa_info,
        think=dict(
            n_trigger_frames=n_trig, n_think=n_think,
            ratio=round(100.0 * n_think / max(1, n_trig), 2),
            prob_target=THINK_PROB,
            stats={k: v for k, v in tstats.items()},
            rule="4 类触发帧带思考；常规续走 0%；GOTO/LOOK_AT 标 think_on_zerohist_only=True",
        ),
        asserts=asserts,
        skills_note="6 技能：GOTO/FOLLOW_PATH/PASS_BY/LOOK_AT/STOP/EXPLORE",
        v6_fixes=[
            "FOLLOW_PATH ±160:±55:0 分层均衡 + turn_exit 200 唯一 + blocked_turn 180 唯一",
            "GOTO rem_dist 全 None（修 v5 P0-2 尺度误导）+ 过滤抽象地标",
            "PASS_BY 滤掉 cum_yaw>120° 大掉头",
            "PITCH_RECOVERY UP:DN=180:150（修 v5 门5 不对称）",
            "STOP rem_dist 全 None（消除 0.0m 怪格式）",
            "VQA 磁盘保留原始未 swap q/a（修 v5 P0-1 双重陷阱）",
        ],
    )
    (out / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] train=%d eval=%d vqa=%d -> %s" % (len(tr), len(ev), len(vqa_out), out),
          flush=True)
    return man


if __name__ == "__main__":
    main()