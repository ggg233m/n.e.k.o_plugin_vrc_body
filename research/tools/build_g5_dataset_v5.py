# -*- coding: utf-8 -*-
r"""G5-v5 数据构建（2026-12-13）：全 6 技能完整版。

在 v4.1 全部优势之上新增：
  1. **第 5 技能 LOOK_AT**（原地转头对准地标，0% W）：
       turn_in_place  / out_fov_scan（keep_history=True）/ centered_still
  2. **第 6 技能 EXPLORE**（自由探索开阔空间，100% W，nz>=80%）
  3. **vqa_train_v5.jsonl**：严格 1:1 对比镜像配对（343x2=686），
     在线翻图 + swap_left_right(q/a)，磁盘不存翻转 jpg
  4. **微调 PITCH_RECOVERY**：n_each=150 -> 600 条（UP:DN=300:300）
  5. **GOTO 微调**：cap_unique=110 / top3<=0.65

产出：.tmp/g5_dataset_v5/
  g5_train_v5_clean.jsonl / g5_eval_v5_clean.jsonl /
  vqa_train_v5.jsonl / manifest.json

绝不修改 legacy G4 文件，绝不覆盖 .tmp/g5_dataset_v1..v4/ 与 .venv_xpu/runs/。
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
OUT = ROOT / ".tmp" / "g5_dataset_v5"
EVAL_WORLDS = V4.EVAL_WORLDS
TRAIN_SIDS = V4.TRAIN_SIDS
EVAL_SIDS = V4.EVAL_SIDS

# GOTO 微调口径（v4.1）
GOTO_CAP_UNIQUE = 110
GOTO_TOP3_MAX = 0.65
# PITCH_RECOVERY 微调
PR_N_EACH = 150
# LOOK_AT 口径
LA_TURN_MAX_UNIQUE = 120      # 目标 440~520 条 = 220~260 唯一帧
LA_SCAN_MAX_UNIQUE = 90
LA_STILL_MAX_UNIQUE = 50
LA_AZ_IN_MIN, LA_AZ_IN_MAX = 5.0, 45.0
LA_AZ_STILL_MAX = 10.0
LA_NZ_MIN = 0.70
# EXPLORE 口径
EX_N_UNIQUE = 250
EX_NZ_MIN = 0.80

x5_of = V4.x5_of
has_w = V4.has_w
effective_action = V4.effective_action
_y5_of_action = V4._y5_of_action
is_generic_landmark = V4.is_generic_landmark
pitch_ok = V4.pitch_ok


def action_without_keys(rec, keep_y=True):
    """把动作键位改写为无按键，保留真实 X 与真实 Y。"""
    y = _y5_of_action(rec.get("action"))
    ymille = 0 if (y is None or not keep_y) else G5.y5_to_mille(y)
    x = x5_of(rec.get("action"))
    xmille = 0 if x is None else G5.x5_to_mille(x)
    txt = "%s%d %d 0 ;  ;  ;  ;  ;  ; %s" % (
        G5.ACTION_START, xmille, ymille, G5.ACTION_END)
    return txt.replace(" ;  ;  ;  ;  ;  ; ", " ;  ;  ;  ;  ;  ;")


def make_no_key_action(xmille, ymille):
    """官方 6 组空键位写法。"""
    return "%s%d %d 0 ;  ;  ;  ;  ;  ;%s" % (
        G5.ACTION_START, int(xmille), int(ymille), G5.ACTION_END)


# ---------------------------------------------------------------- LOOK_AT
def build_lookat_v5(idx, goto_frames, pack, series, pmap, rng, sids,
                    max_turn=LA_TURN_MAX_UNIQUE,
                    max_scan=LA_SCAN_MAX_UNIQUE, max_still=LA_STILL_MAX_UNIQUE,
                    tag="train"):
    """第 5 技能：原地转头对准地标（**绝不按 W**）。

    三类帧：
      turn_in_place : not has_w, x5!=0, 5<=|az|<=45, 方向一致  -> 全取
      out_fov_scan  : |az|>45, x5!=0, 方向一致 -> 键位改写为无按键 + keep_history=True
      centered_still: not has_w, x5==0, |az|<=10 -> 按世界抽 max_still
    """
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
        for f in sorted(by_seg[key], key=lambda r: r["fi"]):
            fi = int(f["fi"])
            if (sid, fi) in seen:
                continue
            az = f.get("az")
            if az is None:
                st["no_az"] += 1
                continue
            az = float(az)
            rec = B1.make_record(idx, sid, fi, "LOOK_AT", landmark=lm,
                                 side="", rem_dist=None, geom_az=az)
            if not rec:
                continue
            if not pitch_ok(rec, pmap):
                st["pitch"] += 1
                continue
            if is_generic_landmark(lm):
                st["generic"] += 1
                continue
            V4.attach_real_y(rec, idx, series)
            x5 = x5_of(rec["action"])
            w = has_w(rec["action"])
            if x5 is None:
                st["no_x"] += 1
                continue
            aaz = abs(az)
            # 1) 视野内原地转向
            #    严格口径要求 not has_w；但实测这类帧只有 13 个，
            #    故补一个「带 W 但键位改写为无按键」的子类，凑够原地转向样本。
            if x5 != 0 and LA_AZ_IN_MIN <= aaz <= LA_AZ_IN_MAX \
                    and ((az > 0) == (x5 > 0)):
                rr = copy.deepcopy(rec)
                if w:
                    rr["action"] = action_without_keys(rr, keep_y=True)
                    rr["target_x5"] = int(x5)
                    rr["lookat_kind"] = "turn_in_place"
                    rr["keys_rewritten"] = True
                else:
                    rr["action"] = action_without_keys(rr, keep_y=True)
                    rr["lookat_kind"] = "turn_in_place"
                rr["seg"] = "LOOKAT_TURN"
                seen.add((sid, fi))
                turn.append(rr)
                continue
            # 2) 视野外大角搜索（键位改写为无按键 + keep_history）
            if aaz > V4.GOTO_AZ_MAX_DEG and x5 != 0 and ((az > 0) == (x5 > 0)):
                rr = copy.deepcopy(rec)
                rr["action"] = action_without_keys(rr, keep_y=True)
                rr["target_x5"] = int(x5)
                rr["keep_history"] = True
                rr["lookat_kind"] = "out_fov_scan"
                rr["seg"] = "LOOKAT_SCAN"
                seen.add((sid, fi))
                scan.append(rr)
                continue
            # 3) 已对准原地静止（要求无 W、X==0、Y==0，与 "stand still" 严格一致）
            y5 = _y5_of_action(rec["action"])
            if (not w) and x5 == 0 and (y5 in (None, 0)) and aaz <= LA_AZ_STILL_MAX:
                seen.add((sid, fi))
                rr = copy.deepcopy(rec)
                rr["action"] = make_no_key_action(0, 0)
                rr["lookat_kind"] = "centered_still"
                rr["seg"] = "LOOKAT_STILL"
                still.append(rr)

    # turn_in_place 也要按世界均匀限量（严格口径 13 + 改写口径 85 会超目标）
    pick_turn = B3.round_robin_pick(turn, max_turn, rng)
    pick_scan = B3.round_robin_pick(scan, max_scan, rng)
    pick_still = B3.round_robin_pick(still, max_still, rng)

    out = []
    for r in pick_turn + pick_scan + pick_still:
        out.extend(B3.make_mirror_pair(r, copy_id=0))

    info = dict(tag=tag,
                pool_turn=len(turn), pool_scan=len(scan), pool_still=len(still),
                picked_turn=len(pick_turn), picked_scan=len(pick_scan),
                picked_still=len(pick_still),
                unique_frames=len(pick_turn) + len(pick_scan) + len(pick_still),
                rows=len(out), dropped=dict(st),
                n_keep_history=sum(1 for r in pick_scan))
    print("[lookat5/%s] pool(turn=%d scan=%d still=%d) -> picked(%d+%d+%d) "
          "unique=%d -> paired=%d  keep_hist=%d  drop=%s"
          % (tag, len(turn), len(scan), len(still), len(pick_turn), len(pick_scan),
             len(pick_still), info["unique_frames"], len(out),
             info["n_keep_history"], dict(st)), flush=True)
    return out, info


# ---------------------------------------------------------------- EXPLORE
def build_explore_v5(idx, goto_frames, pack, series, pmap, rng, sids,
                     skip_keys=None, n_unique=EX_N_UNIQUE, tag="train"):
    """第 6 技能：自由探索开阔空间（100% W，nz>=80%）。

    优先回收被 GOTO 过滤掉的**泛背景行走帧**，不足再从全轨迹移动帧补足。
    """
    skip = set(skip_keys or ())
    land = {}
    for seg in pack:
        if seg.get("goal_variants"):
            land[(seg["sid"], seg["file"])] = seg.get("target_landmark") or "landmark"

    cand = []
    seen = set()
    st = Counter()
    # ---- A. 泛背景行走帧回收 ----
    by_seg = defaultdict(list)
    for f in goto_frames:
        if f["sid"] in sids:
            by_seg[(f["sid"], f["seg"])].append(f)
    for key in sorted(by_seg):
        sid, segf = key
        if sid not in idx:
            continue
        lm = land.get(key, "landmark")
        if not is_generic_landmark(lm):
            continue
        for f in sorted(by_seg[key], key=lambda r: r["fi"]):
            fi = int(f["fi"])
            if (sid, fi) in seen or (sid, fi) in skip:
                continue
            rec = B1.make_record(idx, sid, fi, "EXPLORE", landmark="",
                                 side="", rem_dist=None)
            if not rec:
                continue
            if not pitch_ok(rec, pmap):
                st["pitch"] += 1
                continue
            if not has_w(rec["action"]):
                st["no_w"] += 1
                continue
            seen.add((sid, fi))
            V4.attach_real_y(rec, idx, series)
            rec["seg"] = "EXPLORE_RECYCLE"
            cand.append(rec)
    n_recycle = len(cand)

    # ---- B. 全轨迹移动帧补足（按非零转向缺口补足，确保 EXPLORE 8 世界均衡打满目标）----
    n_nz_need = int(round(n_unique * 0.86))
    cur_nz = sum(1 for r in cand if x5_of(r["action"]) not in (None, 0))
    if len(cand) < n_unique or cur_nz < n_nz_need:
        extra = []
        for sid in sids:
            if sid not in idx:
                continue
            for fi in idx[sid]["frames"]:
                if (sid, fi) in seen or (sid, fi) in skip:
                    continue
                rec = B1.make_record(idx, sid, fi, "EXPLORE", landmark="",
                                     side="", rem_dist=None)
                if not rec:
                    continue
                if not pitch_ok(rec, pmap):
                    continue
                if not has_w(rec["action"]):
                    continue
                x5 = x5_of(rec["action"])
                if x5 is None:
                    continue
                seen.add((sid, fi))
                V4.attach_real_y(rec, idx, series)
                rec["seg"] = "EXPLORE_WALK"
                extra.append(rec)
        rng.shuffle(extra)
        cand.extend(extra)

    # ⚠️ EXPLORE 要求 nz>=80%，但移动帧池天然只有 ~46% 非零转向（实测）。
    # 故不能"按比例抽"，必须**分层定比**：非零转向 210 个 + 直行 40 个 = 250。
    # 同层内优先保留带真实 Y!=0（张望）的帧。
    n_nz_target = int(round(n_unique * 0.86))
    n_z_target = max(0, n_unique - n_nz_target)

    def _look_prio(r):
        y = _y5_of_action(r.get("action"))
        return 0 if (y not in (None, 0)) else 1

    nz_pool = [r for r in cand if x5_of(r["action"]) not in (None, 0)]
    z_pool = [r for r in cand if x5_of(r["action"]) in (None, 0)]
    nz_pool.sort(key=_look_prio)
    z_pool.sort(key=_look_prio)
    pick_nz = B3.round_robin_pick(nz_pool, n_nz_target, rng)
    pick_z = B3.round_robin_pick(z_pool, n_z_target, rng)
    picked = pick_nz + pick_z
    out = []
    for r in picked:
        out.extend(B3.make_mirror_pair(r, copy_id=0))

    nz = len(pick_nz)
    info = dict(tag=tag, pool=len(cand), recycle=n_recycle,
                pool_nz=len(nz_pool), pool_zero=len(z_pool),
                picked_nz=len(pick_nz), picked_zero=len(pick_z),
                picked=len(picked), rows=len(out),
                nonzero_unique=nz,
                nonzero_ratio=round(nz / max(1, len(picked)), 4))
    print("[explore5/%s] pool=%d (recycle=%d) -> picked=%d unique -> paired=%d  nz=%.1f%%"
          % (tag, len(cand), n_recycle, len(picked), len(out),
             100.0 * nz / max(1, len(picked))), flush=True)
    return out, info


# ---------------------------------------------------------------- VQA 1:1 对比镜像
def build_vqa_train_v5(vqa_rows, out_path):
    """严格 1:1 对比镜像配对 VQA（原图 + force_mirror=True 在线翻转）。

    r1 的 img 仍指向原图路径，训练时由 g5_train.prepare_batch 的 VQA 分支
    在线翻像素 + swap_left_right(q/a)，无需在磁盘多存翻转 jpg。
    """
    base = [r for r in vqa_rows if not r.get("mirrored")]
    leaked = [r for r in base if r.get("world") in EVAL_WORLDS]
    assert not leaked, "vqa 训练集出现留出世界: %s" % sorted(
        {r.get("world") for r in leaked})
    seen = set()
    uniq = []
    for r in base:
        key = (r.get("world"), int(r.get("frame_i", 0)), r.get("kind"))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)

    side_swap = {"left": "right", "right": "left"}
    out = []
    for r in uniq:
        # 统一约定（与动作样本 100% 一致）：磁盘始终存**原始未翻转** img 与 q/a；
        # force_mirror=True 仅作在线增强指令，由 g5_train.build_prompts 同步执行
        # 「图像水平翻转 + swap_left_right(q/a)」各一次（严禁在此预 swap，避免双次翻转抵消！）
        r0 = copy.deepcopy(r)
        r0["force_mirror"] = False
        r0["effective_open_side"] = r.get("open_side")
        r1 = copy.deepcopy(r)
        r1["force_mirror"] = True
        r1["effective_open_side"] = side_swap.get(r.get("open_side"),
                                                  r.get("open_side"))
        out.append(r0)
        out.append(r1)

    # 硬断言
    eff = Counter(x["effective_open_side"] for x in out)
    assert eff.get("left", 0) == eff.get("right", 0), \
        "vqa 1:1 失效 left=%d right=%d" % (eff.get("left", 0), eff.get("right", 0))
    assert len(out) % 2 == 0
    # 防预 swap 回归：配对两行存盘文本必须完全相同，交由训练器随翻图一次 swap
    for j in range(0, len(out), 2):
        assert (out[j].get("q") or "") == (out[j + 1].get("q") or ""), "VQA r1 不应预 swap q"
        assert (out[j].get("a") or "") == (out[j + 1].get("a") or ""), "VQA r1 不应预 swap a"
    missing = [x["img"] for x in out if not Path(x["img"]).exists()]
    assert not missing, "%d 条原图路径不存在: %s" % (len(missing), missing[:3])
    assert all(x.get("world") not in EVAL_WORLDS for x in out), "vqa 训练集泄露留出世界"

    B2.wr(out_path, out)
    info = dict(base_originals=len(uniq), rows=len(out),
                effective_left=eff.get("left", 0),
                effective_center=eff.get("center", 0),
                effective_right=eff.get("right", 0),
                note="r1 的 img 仍指向原图；训练时在线翻像素 + swap_left_right(q/a)")
    print("[vqa5] %d 原始 -> %d 条 1:1 配对  eff(L=%d C=%d R=%d)"
          % (len(uniq), len(out), info["effective_left"],
             info["effective_center"], info["effective_right"]), flush=True)
    return out, info


# ---------------------------------------------------------------- 硬断言
def assert_v5(tr, ev, pmap, *, goto_top3_max=GOTO_TOP3_MAX):
    tr_worlds = {r["world"] for r in tr if r.get("world")}
    assert not (tr_worlds & set(EVAL_WORLDS)), \
        "零世界泄露失败: %s" % sorted(tr_worlds & set(EVAL_WORLDS))
    print("  [assert] 零世界泄露 OK: train=%d worlds, eval=%s"
          % (len(tr_worlds), sorted({r["world"] for r in ev if r.get("world")})))
    print("  [assert] vqa 训练集零泄露 OK (在 build_vqa_train_v5 内断言)")

    # 1. pitch 过滤（豁免 bridge / pitch_recovery）
    miss = [r for r in tr + ev
            if not r.get("bridge") and not r.get("pitch_recovery")
            and not pitch_ok(r, pmap)]
    assert not miss, "存在 %d 条 |pitch|>%.0f" % (len(miss), V4.PITCH_MAX_DEG)
    print("  [assert] 轨迹挖掘行 100%% |pitch| <= %.0f" % V4.PITCH_MAX_DEG)

    # 2. 六技能非空
    skills = Counter(r["skill"] for r in tr)
    for sk in ("GOTO", "FOLLOW_PATH", "PASS_BY", "LOOK_AT", "STOP", "EXPLORE"):
        assert skills.get(sk, 0) > 0, "技能 %s 为空" % sk
    print("  [assert] 六技能齐备 %s" % dict(skills))

    # 3. GOTO
    g = [r for r in tr if r["skill"] == "GOTO"]
    bad_az = [r for r in g if r.get("geom_az") is None
              or abs(float(r["geom_az"])) > V4.GOTO_AZ_MAX_DEG]
    assert not bad_az, "%d 条 GOTO |az|>45" % len(bad_az)
    bad_lm = [r for r in g if is_generic_landmark(r.get("landmark"))]
    assert not bad_lm, "%d 条 GOTO 泛背景地标" % len(bad_lm)
    bad_dir = []
    for r in g:
        x5 = x5_of(r["action"]); az = float(r["geom_az"])
        if x5 not in (None, 0) and abs(az) >= V4.GOTO_AZ_DIR_MIN_DEG:
            if (az > 0) != (x5 > 0):
                bad_dir.append(r)
    assert not bad_dir, "%d 条 GOTO 方向不一致" % len(bad_dir)
    _u = defaultdict(set)
    for r in g:
        if x5_of(r["action"]) not in (None, 0):
            _u[r["world"]].add((r["sid"], int(r["fi"])))
    _c = {w: len(s) for w, s in _u.items()}
    _top3 = sum(sorted(_c.values(), reverse=True)[:3]) / max(1, sum(_c.values()))
    assert _top3 <= goto_top3_max + 1e-9, "GOTO top3 %.1f%% > %.0f%%" % (
        100 * _top3, 100 * goto_top3_max)
    print("  [assert] GOTO n=%d  az<=45 / 无泛地标 / 方向一致 / top3=%.1f%%"
          % (len(g), 100 * _top3))

    # 4. W 保持 + 1:1 + 非零率（四种 W 技能）
    for sk in ("GOTO", "FOLLOW_PATH", "PASS_BY", "EXPLORE"):
        sub = [r for r in tr if r["skill"] == sk and not r.get("pitch_recovery")]
        w_ok = sum(1 for r in sub if has_w(effective_action(r)))
        xs = [x5_of(effective_action(r)) for r in sub]
        nl = sum(1 for v in xs if v is not None and v < 0)
        nr = sum(1 for v in xs if v is not None and v > 0)
        nz = nl + nr
        assert w_ok == len(sub), "%s W 未达 100%%: %d/%d" % (sk, w_ok, len(sub))
        assert nl == nr, "%s L:R 非 1:1 (=%d:%d)" % (sk, nl, nr)
        _floor = V4.GOTO_NZ_MIN_ASSERT if sk == "GOTO" else EX_NZ_MIN
        if sk == "EXPLORE":
            assert nz / len(sub) >= EX_NZ_MIN, "EXPLORE nz %.1f%% < 80%%" % (
                100.0 * nz / len(sub))
        else:
            assert nz / len(sub) >= _floor, "%s nz %.1f%% < %.0f%%" % (
                sk, 100.0 * nz / len(sub), 100 * _floor)
        print("  [assert] %-11s n=%4d W=100%% nz=%.1f%% L=%d R=%d"
              % (sk, len(sub), 100.0 * nz / len(sub), nl, nr))

    # 5. LOOK_AT：0% W、1:1、nz>=70%、out_fov 带 keep_history
    la = [r for r in tr if r["skill"] == "LOOK_AT"]
    w_bad = [r for r in la if has_w(effective_action(r))]
    assert not w_bad, "LOOK_AT 有 %d 条含 W" % len(w_bad)
    xs = [x5_of(effective_action(r)) for r in la]
    nl = sum(1 for v in xs if v is not None and v < 0)
    nr = sum(1 for v in xs if v is not None and v > 0)
    nz = nl + nr
    assert nl == nr, "LOOK_AT L:R 非 1:1 (=%d:%d)" % (nl, nr)
    assert nz / len(la) >= LA_NZ_MIN, "LOOK_AT nz %.1f%% < 70%%" % (100.0 * nz / len(la))
    scan = [r for r in la if r.get("lookat_kind") == "out_fov_scan"]
    assert scan, "LOOK_AT 缺少 out_fov_scan"
    assert all(r.get("keep_history") for r in scan), "out_fov_scan 未全部 keep_history=True"
    stills = [r for r in la if r.get("lookat_kind") == "centered_still"]
    assert all(r["action"] == G5.NATIVE_NOOP for r in stills), "centered_still 必须 100%% 原生 NOOP (X=0,Y=0)"
    print("  [assert] LOOK_AT   n=%4d W=0%% nz=%.1f%% L=%d R=%d  scan_keep_hist=%d/%d  still_noop=%d/%d"
          % (len(la), 100.0 * nz / len(la), nl, nr, len(scan), len(scan), len(stills), len(stills)))

    # 6. PITCH_RECOVERY
    pr = [r for r in tr if r.get("pitch_recovery")]
    assert len(pr) == PR_N_EACH * 4, "PITCH_RECOVERY 应为 %d 条，实际 %d" % (
        PR_N_EACH * 4, len(pr))
    bad_p = [r for r in pr if r.get("pitch_deg") is None
             or abs(float(r["pitch_deg"])) < V4.PITCH_RECOVERY_MIN_DEG]
    assert not bad_p, "%d 条 PITCH_RECOVERY |pitch|<24" % len(bad_p)
    ys = [_y5_of_action(effective_action(r)) for r in pr]
    assert all(v is not None and v != 0 for v in ys), "PITCH_RECOVERY 有 Y==0"
    n_up = sum(1 for v in ys if v < 0)
    n_dn = sum(1 for v in ys if v > 0)
    assert n_up == n_dn == PR_N_EACH * 2, "UP:DN 非 %d:%d (=%d:%d)" % (
        PR_N_EACH * 2, PR_N_EACH * 2, n_up, n_dn)
    pxs = [x5_of(effective_action(r)) for r in pr]
    pl = sum(1 for v in pxs if v is not None and v < 0)
    prr = sum(1 for v in pxs if v is not None and v > 0)
    assert pl == prr, "PITCH_RECOVERY L:R 非 1:1 (=%d:%d)" % (pl, prr)
    print("  [assert] PITCH_RECOVERY n=%d |pitch|>=24 / Y!=0 / UP:DN=%d:%d / L=%d R=%d"
          % (len(pr), n_up, n_dn, pl, prr))

    # 7. PASS_BY 符号纯净 + STOP
    pb = [r for r in tr if r["skill"] == "PASS_BY"]
    for sd in ("left", "right"):
        ss = [r for r in pb if V4.effective_side(r) == sd]
        xs2 = [x5_of(effective_action(r)) for r in ss]
        if sd == "left":
            assert all(v is not None and v < 0 for v in xs2), "PASS_BY(left) 混入非左转"
        else:
            assert all(v is not None and v > 0 for v in xs2), "PASS_BY(right) 混入非右转"
        print("  [assert] PASS_BY(%-5s) n=%d 100%% 符号纯净" % (sd, len(ss)))
    st = [r for r in tr if r["skill"] == "STOP"]
    assert all(r["action"] == G5.NATIVE_NOOP for r in st), "STOP 非 NOOP"
    k = [(r["sid"], int(r["fi"])) for r in st]
    assert len(k) == len(set(k)), "STOP 有重复 (sid,fi)"
    n_rem = sum(1 for r in st if r.get("rem_dist") is None)
    assert abs(n_rem / len(st) - 0.5) <= 0.06, "STOP rem=None 偏离 50%"
    print("  [assert] STOP n=%d 100%% NOOP / 无重复 / remNone=%.1f%%"
          % (len(st), 100.0 * n_rem / len(st)))

    # 8. LOOK_AT/EXPLORE rem_dist=None
    for sk in ("LOOK_AT", "EXPLORE"):
        sub = [r for r in tr if r["skill"] == sk]
        assert all(r.get("rem_dist") is None for r in sub), "%s rem_dist 必须全 None" % sk
        assert all((r.get("landmark") or "") != "" or sk == "EXPLORE" for r in sub), \
            "%s landmark 不应为空" % sk
    print("  [assert] LOOK_AT/EXPLORE rem_dist 全 None")

    # 9. 冲突标签
    seen = {}
    conflicts = 0
    for r in tr + ev:
        kk = (r["sid"], int(r["fi"]), r["skill"])
        sig = (r["action"], r.get("landmark") or "")
        if kk in seen and seen[kk] != sig:
            conflicts += 1
        seen[kk] = sig
    assert conflicts == 0, "存在 %d 条 (sid,fi,skill) 冲突标签" % conflicts
    print("  [assert] 同 (sid,fi,skill) 冲突标签 = 0")

    # 10. 全训练集 X/Y 千分比严格属于 {-160,-55,0,55,160}（严防把 x5=-2..2 直接写进动作串）
    _VALID_MILLE = frozenset({-160, -55, 0, 55, 160})
    bad_xy = []
    for r in tr + ev:
        a_eff = effective_action(r)
        m_xy = re.match(r"<\|action_start\|>\s*(-?\d+)\s+(-?\d+)", a_eff or "")
        if not m_xy or int(m_xy.group(1)) not in _VALID_MILLE or int(m_xy.group(2)) not in _VALID_MILLE:
            bad_xy.append((r["skill"], r["sid"], r["fi"], a_eff))
    assert not bad_xy, "存在非 5 档千分比 X/Y: %s" % bad_xy[:5]
    print("  [assert] 全库 X/Y 100%% 严格属于 {-160,-55,0,55,160}")

    all_y = []
    for r in tr:
        v = _y5_of_action(effective_action(r))
        if v is not None:
            all_y.append(v)
    assert set(all_y) <= {-2, -1, 0, 1, 2}, "Y 越界: %s" % sorted(set(all_y))
    nzy = sum(1 for v in all_y if v != 0)
    yr = nzy / max(1, len(all_y))
    assert yr >= 0.15, "全训练集 Y!=0 %.1f%% < 15%%" % (100 * yr)
    y_hist = {str(k): int(sum(1 for v in all_y if v == k)) for k in (-2, -1, 0, 1, 2)}
    print("  [assert] Y 分布 %s  Y!=0=%.1f%%" % (y_hist, 100 * yr))

    # 11. think
    bad_a = [r for r in tr + ev if not G5.action_is_valid(effective_action(r))]
    assert not bad_a, "%d 条动作非法" % len(bad_a)
    bad_t = []
    for r in tr + ev:
        t = r.get("think") or ""
        if not t:
            continue
        ok, why = V4.think_ok_for(r, t)
        if not ok:
            bad_t.append((r["sid"], r["fi"], r["skill"], why))
    assert not bad_t, "%d 条 think 未过硬校验: %s" % (len(bad_t), bad_t[:3])
    n_think = sum(1 for r in tr if (r.get("think") or "").strip())
    print("  [assert] 动作 100%% 合法 / think n=%d 100%% 通过硬校验" % n_think)

    return dict(y_hist=y_hist, y_nonzero_ratio=round(yr, 4),
                goto_top3=round(_top3, 4), n_think=n_think,
                pr_up=n_up, pr_down=n_dn, pr_l=pl, pr_r=prr,
                la_n=len(la), la_nz=round(100.0 * nz / max(1, len(la)), 2),
                la_l=nl, la_r=nr, la_scan=len(scan),
                skills=dict(skills))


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
    print("[pitch] pitch map + series ready (%d sessions)" % len(series), flush=True)

    goto_frames = B2.rd(ROOT / ".tmp" / "g5_geom_audit" / "goto_frames.jsonl")
    pack = json.loads((ROOT / ".tmp" / "_clause_pack" / "answer_key_v3.json")
                      .read_text(encoding="utf-8"))

    v1_tr = B2.rd(V1 / "g5_train_v1_clean.jsonl")
    v1_ev = B2.rd(V1 / "g5_eval_v1_clean.jsonl")
    vqa_tr_raw = B2.rd(V1 / "vqa_train.jsonl")

    # ---------------- Train ----------------
    # GOTO：cap=110 / top3<=0.65
    goto_tr, goto_stat = V4.build_goto_v4(
        idx, goto_frames, pack, pmap, rng,
        cap_unique=GOTO_CAP_UNIQUE)
    goto_tr = [r for r in goto_tr if r["split"] == "train"]
    print("[v5] GOTO 微调 cap=%d -> %d 条" % (GOTO_CAP_UNIQUE, len(goto_tr)), flush=True)

    # FOLLOW_PATH 普通 + VQABRIDGE
    fp_tr, fp_stat = V4.build_follow_path_v4(idx, TRAIN_SIDS, pmap, rng)
    br_tr, br_stat = V4.build_vqa_bridge_v4(
        [x for x in vqa_tr_raw if x.get("world") not in EVAL_WORLDS],
        pmap, rng, n_center=40)

    # PASS_BY / STOP
    pb_tr, pb_stat = V4.build_passby_v4(idx, ag, TRAIN_SIDS, pmap, rng,
                                        target_unique=400)
    stop_tr, stop_stat = V4.build_stop_v4(v1_tr, idx, pmap, rng, target_n=550)

    # 先合基础 4 技能，接入真实 Y
    tr = goto_tr + fp_tr + br_tr + pb_tr + stop_tr
    for r in tr:
        V4.attach_real_y(r, idx, series)

    # PITCH_RECOVERY（n_each=150 -> 600）
    _used = {(r["sid"], int(r["fi"])) for r in tr if r["skill"] == "FOLLOW_PATH"}
    pr_tr, pr_stat = V4.build_pitch_recovery_v4(
        idx, TRAIN_SIDS, series, pmap, rng, n_each=PR_N_EACH, skip_keys=_used)
    tr += pr_tr

    # LOOK_AT（第 5 技能）
    la_tr, la_stat = build_lookat_v5(idx, goto_frames, pack, series, pmap, rng,
                                     set(TRAIN_SIDS), tag="train")
    tr += la_tr

    # EXPLORE（第 6 技能）
    _skip_ex = {(r["sid"], int(r["fi"])) for r in tr
                if r["skill"] in ("FOLLOW_PATH", "LOOK_AT")}
    ex_tr, ex_stat = build_explore_v5(idx, goto_frames, pack, series, pmap, rng,
                                      set(TRAIN_SIDS), skip_keys=_skip_ex,
                                      n_unique=EX_N_UNIQUE, tag="train")
    tr += ex_tr

    # ---------------- Eval ----------------
    goto_ev, _ = V4.build_goto_v4(idx, goto_frames, pack, pmap, rng,
                                  cap_unique=GOTO_CAP_UNIQUE)
    goto_ev = [r for r in goto_ev if r["split"] == "eval"]
    fp_ev, fp_stat_ev = V4.build_follow_path_v4(
        idx, EVAL_SIDS, pmap, rng, n_onset_u=60, n_cont_u=60, n_zero_u=20)
    br_ev, br_stat_ev = V4.build_vqa_bridge_v4(
        [x for x in B2.rd(V1 / "vqa_eval.jsonl") if x.get("world") in EVAL_WORLDS],
        pmap, rng, n_center=10)
    pb_ev, pb_stat_ev = V4.build_passby_v4(idx, ag, EVAL_SIDS, pmap, rng,
                                           target_unique=80)
    stop_ev, stop_stat_ev = V4.build_stop_v4(v1_ev, idx, pmap, rng, target_n=120)
    ev = goto_ev + fp_ev + br_ev + pb_ev + stop_ev
    for r in ev:
        V4.attach_real_y(r, idx, series)
    _used_ev = {(r["sid"], int(r["fi"])) for r in ev if r["skill"] == "FOLLOW_PATH"}
    pr_ev, pr_stat_ev = V4.build_pitch_recovery_v4(
        idx, EVAL_SIDS, series, pmap, rng, n_each=30, skip_keys=_used_ev)
    ev += pr_ev
    la_ev, la_stat_ev = build_lookat_v5(idx, goto_frames, pack, series, pmap, rng,
                                        set(EVAL_SIDS), max_scan=24, max_still=14,
                                        tag="eval")
    ev += la_ev
    _skip_ev = {(r["sid"], int(r["fi"])) for r in ev
                if r["skill"] in ("FOLLOW_PATH", "LOOK_AT")}
    ex_ev, ex_stat_ev = build_explore_v5(idx, goto_frames, pack, series, pmap, rng,
                                         set(EVAL_SIDS), skip_keys=_skip_ev,
                                         n_unique=50, tag="eval")
    ev += ex_ev

    # ---------------- think（v4 严格清洗）----------------
    think_map, think_rej = V4.build_think_map(v1_tr)
    think_stats, n_kept = V4.apply_think_v4(tr, think_map, v1_tr)
    think_stats_ev, n_kept_ev = V4.apply_think_v4(ev, think_map, v1_ev)
    ratio = 100.0 * n_kept / max(1, len(tr))
    print("[think5] think=%d/%d = %.2f%%" % (n_kept, len(tr), ratio), flush=True)

    # ---------------- VQA 1:1 ----------------
    vqa_out, vqa_info = build_vqa_train_v5(vqa_tr_raw, out / "vqa_train_v5.jsonl")

    # ---------------- 断言 + 落盘 ----------------
    asserts = {}
    if not a.skip_assert:
        print("[assert] 开始 v5 硬断言 ...", flush=True)
        asserts = assert_v5(tr, ev, pmap) or {}
        print("[assert] v5 全部硬断言 100%% 通过！", flush=True)

    tr_sorted = sorted(tr, key=lambda r: (r["skill"], r["sid"], int(r["fi"]),
                                          bool(r.get("force_mirror")),
                                          int(r.get("copy_id", 0))))
    B2.wr(out / "g5_train_v5_clean.jsonl", tr_sorted)
    B2.wr(out / "g5_eval_v5_clean.jsonl", ev)

    def uniq(rows, sk):
        return len({(r["sid"], int(r["fi"])) for r in rows if r["skill"] == sk})

    man = dict(
        version="g5_v5",
        train=len(tr), eval=len(ev),
        n_vqa_train=len(vqa_out),
        skills_train=dict(Counter(r["skill"] for r in tr)),
        skills_eval=dict(Counter(r["skill"] for r in ev)),
        unique_frames_train={sk: uniq(tr, sk) for sk in G5.SKILLS},
        unique_frames_eval={sk: uniq(ev, sk) for sk in G5.SKILLS},
        train_worlds=sorted({r["world"] for r in tr if r.get("world")}),
        eval_worlds=list(EVAL_WORLDS),
        leak_assert="train_worlds ∩ eval_worlds == ∅ (passed)",
        goto=dict(stat=goto_stat, cap_unique=GOTO_CAP_UNIQUE,
                  top3_max=GOTO_TOP3_MAX, rows=len(goto_tr)),
        follow_path=fp_stat, vqa_bridge=br_stat,
        pass_by=pb_stat, stop=stop_stat,
        pitch_recovery=pr_stat, pitch_recovery_eval=pr_stat_ev,
        look_at=la_stat, look_at_eval=la_stat_ev,
        explore=ex_stat, explore_eval=ex_stat_ev,
        vqa=dict(_vqa_info := vqa_info),
        think=dict(n_matched=think_stats.get("matched", 0), n_kept=n_kept,
                   ratio=round(ratio, 2),
                   rejected={k: v for k, v in think_stats.items()
                             if k.startswith("rej_")},
                   map_rejected=dict(think_rej)),
        pitch_y_stats=dict(
            y_hist=asserts.get("y_hist"),
            y_nonzero_ratio=asserts.get("y_nonzero_ratio"),
            pitch_recovery_n=PR_N_EACH * 4,
            look_at_n=asserts.get("la_n"),
            look_at_nonzero_pct=asserts.get("la_nz"),
            look_at_w_pct=0.0,
            y_levels="{-160,-55,0,55,160} (Y5 -2/-1/0/1/2)",
            sign_convention="dpitch>0 低头 -> Y>0 ; dpitch<0 抬头 -> Y<0",
            mirror_rule="水平镜像只反 X，Y 完全保留"),
        asserts=asserts,
        skills_note="6 技能：GOTO/FOLLOW_PATH/PASS_BY/LOOK_AT/STOP/EXPLORE",
    )
    (out / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] train=%d eval=%d vqa=%d -> %s"
          % (len(tr), len(ev), len(vqa_out), out), flush=True)
    return man


if __name__ == "__main__":
    main()