# -*- coding: utf-8 -*-
r"""G5-v3 数据构建（2026-12-11）：彻底修掉 G5-v2 的最后 3 个小缺口。

相对 v2 的精准修复：
  1. **PASS_BY 100% W 保持**：逐帧硬滤 has_w(action)，杜绝「原地转头不按 W」
     （v2 有 32% PASS_BY 帧没按 W，导致门 2A W 率只有 40%/60%）。
  2. **FOLLOW_PATH 实挖全量 8 训练世界唯一移动转向/起转帧 + 严禁克隆**：
     不再把 ~260 条含 50% 非 W 的旧帧 `base_l * 3` 原地复制；直接从 8 个训练世界
     实挖 900 条唯一 W 保持转向帧（其中 450 条为起转帧）+ 人工 VQA 桥接帧。
  3. **严格 1:1 对比镜像配对（`force_mirror=False/True`）**：
     每条转向帧都在同一 epoch 中严格成对出现（原图 + 水平镜像），从数学上保证
     GOTO / FOLLOW_PATH / PASS_BY 的左右先验严格 50.000% : 50.000%，彻底消除
     v2 在 FOLLOW_PATH 上出现的 (+160, +160) 右转先验偏置。
  4. **STOP 50% 无距离提示 + 起转帧强化**：
     让 STOP 在有无 rem_dist、T=0 与 T=1 下都干净停住；保留全量 GOTO/FOLLOW_PATH
     起转帧配合训练器的差异化历史丢弃（续转 70% 丢历史、起转 85% 留历史）冲高 onset。

产出：.tmp/g5_dataset_v3/g5_train_v3_clean.jsonl / g5_eval_v3_clean.jsonl / manifest.json
不覆盖 .tmp/g5_dataset_v1/ 或 .tmp/g5_dataset_v2/。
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

import build_g5_dataset as B1      # noqa: E402
import build_g5_dataset_v2 as B2   # noqa: E402
import g5_protocol as G5           # noqa: E402

V1 = ROOT / ".tmp" / "g5_dataset_v1"
OUT = ROOT / ".tmp" / "g5_dataset_v3"
EVAL_WORLDS = ("wrld_Soft_Sea", "wrld_paint_night")
TRAIN_SIDS = B1.TRAIN_SIDS
EVAL_SIDS = B1.EVAL_SIDS


def x5_of(action):
    return B2.x5_of(action)


def has_w(action):
    return B2.has_w(action)


def is_onset(r):
    """上一历史帧 X==0 且当前帧 X!=0。"""
    tx = x5_of(r.get("action"))
    if tx in (None, 0):
        return False
    ha = r.get("hist_acts") or []
    if not ha:
        return False
    hx = x5_of(ha[-1])
    return hx == 0


def make_mirror_pair(rec, copy_id=0):
    """把一条基础样本展开成严格 1:1 对比配对（orig + force_mirror=True）。

    注意：这里不提前翻图像像素，而是写入 force_mirror=False/True；
    g5_train.py 读取时按 force_mirror 确定性翻转图像、动作、Task.side、think，
    同时用 force_mirror 区分 dropout 哈希，保证同一 epoch 左右严格 50.000% : 50.000%。
    """
    r0 = copy.deepcopy(rec)
    r0["force_mirror"] = False
    r0["copy_id"] = int(copy_id)
    r1 = copy.deepcopy(rec)
    r1["force_mirror"] = True
    r1["copy_id"] = int(copy_id)
    return [r0, r1]


def effective_action(r):
    """返回该行在训练时实际生效的动作串（考虑 force_mirror）。"""
    act = r["action"]
    return G5.mirror_action_text(act) if r.get("force_mirror") else act


def effective_side(r):
    sd = r.get("side") or ""
    if r.get("force_mirror"):
        return {"left": "right", "right": "left"}.get(sd, sd)
    return sd


def round_robin_pick(rows, n, rng, key_fn=lambda r: r["sid"]):
    """按场次轮转均匀抽 n 条，避免单个世界主导。"""
    by_k = defaultdict(list)
    for r in rows:
        by_k[key_fn(r)].append(r)
    for k in by_k:
        rng.shuffle(by_k[k])
    out = []
    keys = sorted(by_k)
    while len(out) < n and any(by_k[k] for k in keys):
        for k in keys:
            if by_k[k] and len(out) < n:
                out.append(by_k[k].pop())
    return out


# ---------------------------------------------------------------- 1. PASS_BY (100% W held)
def build_passby_v3(idx, ag, sids, target_unique, rng):
    """按前 1.0~1.6s 累计偏航定 side，逐帧硬筛：W 保持 + X 与 side 同向非零。"""
    cand = []
    seen_fi = set()
    for sid in sids:
        if sid not in idx:
            continue
        frames = idx[sid]["frames"]
        # 优先扫 PASS_BY 绕行段，再补扫全轨迹 5Hz 移动转向窗口，确保有足够 W 保持帧
        win_starts = []
        try:
            pose = B1.session_pose(sid, ag)
            segs = B1.find_segments(idx[sid], pose, "PASS_BY", rng, sid)
            for s_ in segs:
                win_starts.append((s_["i0"], s_["i1"], "PB_%d_%d" % (s_["i0"], s_["i1"])))
        except Exception as e:  # noqa: BLE001
            print("  [warn] %s pose: %s" % (sid, str(e)[:60]), flush=True)
        # 补扫全轨迹：每 8 帧步进找移动持续转向（1.4s 累计偏航 >= 15°）
        for i0 in range(5, max(5, len(frames) - 8), 8):
            win_starts.append((i0, min(i0 + 10, len(frames) - 1), "PBW_%d" % i0))

        for i0, i1, seg_tag in win_starts:
            cy = B2.cum_yaw_deg(idx, sid, frames, i0, 8)
            if abs(cy) < B2.PB_CUM_YAW_DEG:
                continue
            side = "left" if cy <= -B2.PB_CUM_YAW_DEG else "right"
            for k in range(i0, min(i0 + 8, i1 + 1)):
                fi = frames[k]
                if (sid, fi) in seen_fi:
                    continue
                rec = B1.make_record(
                    idx, sid, fi, "PASS_BY",
                    landmark="the obstacle ahead", side=side, rem_dist=None,
                    extra=dict(seg=seg_tag, cum_yaw=round(cy, 1)),
                )
                if not rec:
                    continue
                # 硬过滤 1：必须按住 W（彻底修掉 v2 32% 原地转头帧）
                if not has_w(rec["action"]):
                    continue
                # 硬过滤 2：必须正在朝 side 同向转向
                x5 = x5_of(rec["action"])
                if x5 is None or x5 == 0:
                    continue
                if side == "left" and x5 > 0:
                    continue
                if side == "right" and x5 < 0:
                    continue
                seen_fi.add((sid, fi))
                cand.append(rec)

    picked = round_robin_pick(cand, target_unique, rng)
    pairs = []
    for r in picked:
        # 50% 保留 rem_dist=None，50% 给一个合理绕行距离（1.5~3.5m）覆盖两种分布
        u = G5._hash_u("%s|%d|pb_rem" % (r["sid"], int(r["fi"])))
        if u >= 0.5:
            r["rem_dist"] = round(1.5 + 2.0 * G5._hash_u("%s|%d|pb_d" % (r["sid"], int(r["fi"]))), 2)
        pairs.extend(make_mirror_pair(r, copy_id=0))
    print("[pb3] cand=%d unique_pick=%d -> paired=%d (100%% W, exact 50:50 L:R)"
          % (len(cand), len(picked), len(pairs)), flush=True)
    return pairs


# ---------------------------------------------------------------- 2. FOLLOW_PATH (实挖 8 世界)
def build_follow_path_v3(idx, sids, n_onset_u, n_cont_u, n_zero_u, rng):
    """直接从全轨迹实挖唯一 W 保持的 FOLLOW_PATH 帧，严禁原地克隆。"""
    onsets, conts, zeros = [], [], []
    for sid in sids:
        if sid not in idx:
            continue
        frames = idx[sid]["frames"]
        for k in range(5, len(frames)):
            fi = frames[k]
            rec = B1.make_record(idx, sid, fi, "FOLLOW_PATH", landmark="", side="", rem_dist=None)
            if not rec:
                continue
            # 100% 要求按住 W（沿路行走必须前进！）
            if not has_w(rec["action"]):
                continue
            # 挂一个合理的前瞻距离（70% 有 rem_dist 1.0~6.0m，30% 为 None）
            u = G5._hash_u("%s|%d|fp_rem" % (sid, int(fi)))
            if u >= 0.35:
                rec["rem_dist"] = round(1.0 + 5.0 * G5._hash_u("%s|%d|fp_d" % (sid, int(fi))), 2)
            x5 = x5_of(rec["action"])
            if x5 is None:
                continue
            if x5 == 0:
                zeros.append(rec)
            elif is_onset(rec):
                onsets.append(rec)
            else:
                conts.append(rec)

    pick_on = round_robin_pick(onsets, n_onset_u, rng)
    pick_ct = round_robin_pick(conts, n_cont_u, rng)
    pick_z = round_robin_pick(zeros, n_zero_u, rng)

    out = []
    for r in pick_on + pick_ct + pick_z:
        out.extend(make_mirror_pair(r, copy_id=0))
    print("[fp3] pool(on=%d, cont=%d, z=%d) -> unique(%d+%d+%d) -> paired=%d (100%% W)"
          % (len(onsets), len(conts), len(zeros),
             len(pick_on), len(pick_ct), len(pick_z), len(out)), flush=True)
    return out


# ---------------------------------------------------------------- 3. GOTO (v1 干净真值 + 1:1 配对)
def build_goto_v3(v1_rows, n_zero_u, rng):
    """复用 v1 几何对齐的 GOTO (rem>=1m)，全量 W 保持转向帧做 1:1 对比配对 + 起转强化。"""
    g_all = [r for r in v1_rows if r["skill"] == "GOTO" and has_w(r["action"])]
    g_turn = [r for r in g_all if x5_of(r["action"]) not in (None, 0)]
    g_on = [r for r in g_turn if is_onset(r)]
    g_zero = [r for r in g_all if x5_of(r["action"]) == 0]
    pick_z = round_robin_pick(g_zero, n_zero_u, rng)

    out = []
    for r in g_turn:
        rr = copy.deepcopy(r)
        u = G5._hash_u("%s|%d|goto_rem" % (rr["sid"], int(rr["fi"])))
        if u < 0.30:
            rr["rem_dist"] = None
        out.extend(make_mirror_pair(rr, copy_id=0))
    # 起转帧额外加一对无距离提示（copy_id=1，哈希独立），强化带历史覆盖 hist[-1]=0
    for r in g_on:
        rr = copy.deepcopy(r)
        rr["rem_dist"] = None
        out.extend(make_mirror_pair(rr, copy_id=1))
    for r in pick_z:
        rr = copy.deepcopy(r)
        u = G5._hash_u("%s|%d|goto_rem" % (rr["sid"], int(rr["fi"])))
        if u < 0.30:
            rr["rem_dist"] = None
        out.extend(make_mirror_pair(rr, copy_id=0))

    print("[goto3] unique turn=%d (onset=%d) zero=%d -> total=%d (100%% W, exact 50:50 L:R)"
          % (len(g_turn), len(g_on), len(pick_z), len(out)), flush=True)
    return out


# ---------------------------------------------------------------- 4. VQA -> FOLLOW_PATH 桥接 (1:1 配对)
def build_vqa_bridge_v3(vqa_rows, n_center, rng):
    """把人工标注的原始未镜像训练帧做严格 1:1 对比配对（left/right 必成对，100% W）。"""
    side_map = {"left": -55, "right": 55, "center": 0}
    seen_base = set()
    lr_base, c_base = [], []
    for r in vqa_rows:
        if r.get("mirrored"):
            continue  # 只取原始帧，由 make_mirror_pair 保证严格 1:1 镜像配对
        img = r.get("img")
        sd = r.get("open_side")
        if not img or sd not in side_map:
            continue
        key = (r.get("world"), int(r.get("frame_i", 0)))
        if key in seen_base:
            continue
        seen_base.add(key)
        if sd in ("left", "right"):
            lr_base.append(r)
        else:
            c_base.append(r)

    rng.shuffle(c_base)
    picked_c = c_base[:n_center]

    def _to_row(r):
        x = side_map[r["open_side"]]
        act = "%s%d 0 0 ; W ; W ; W ; W ; W ; W%s" % (G5.ACTION_START, x, G5.ACTION_END)
        return dict(
            sid=r.get("world") or "_bridge", fi=int(r.get("frame_i", 0)),
            img=r["img"], world=r.get("world"), split=r.get("split", "train"),
            skill="FOLLOW_PATH", landmark="", side="", rem_dist=None,
            think="", geom_az=None, hist_imgs=[], hist_acts=[],
            action=act, target_x5=(int(np.sign(x)) if x else 0),
            cls="move", seg="VQABRIDGE", bridge=True, open_side=r["open_side"],
        )

    out = []
    for r in lr_base:
        out.extend(make_mirror_pair(_to_row(r), copy_id=0))
    for r in picked_c:
        out.extend(make_mirror_pair(_to_row(r), copy_id=0))
    print("[bridge3] base LR=%d C=%d -> paired=%d (100%% W, exact 50:50 L:R)"
          % (len(lr_base), len(picked_c), len(out)), flush=True)
    return out


# ---------------------------------------------------------------- 5. STOP (50% rem_dist=None)
def build_stop_v3(v1_rows, target_n, rng):
    st_all = [copy.deepcopy(r) for r in v1_rows if r["skill"] == "STOP"]
    rng.shuffle(st_all)
    picked = st_all[:target_n]
    for i, r in enumerate(picked):
        r["action"] = G5.NATIVE_NOOP
        r["target_x5"] = 0
        r["force_mirror"] = bool(i % 2 == 1)
        r["copy_id"] = 0
        # 50% 去掉 rem_dist，确保无距离提示时在 T=0 与 T=1 都稳稳停住
        if i % 2 == 0:
            r["rem_dist"] = None
    print("[stop3] %d -> %d (100%% NOOP, 50%% rem_dist=None)" % (len(st_all), len(picked)), flush=True)
    return picked


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=0)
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

    v1_tr = B2.rd(V1 / "g5_train_v1_clean.jsonl")
    v1_ev = B2.rd(V1 / "g5_eval_v1_clean.jsonl")
    vqa_tr = B2.rd(V1 / "vqa_train.jsonl")
    vqa_ev = B2.rd(V1 / "vqa_eval.jsonl")

    # ---- 构建 Train（8 训练世界，严格零泄露）----
    goto_tr = build_goto_v3(v1_tr, n_zero_u=125, rng=rng)
    fp_tr = build_follow_path_v3(idx, TRAIN_SIDS, n_onset_u=450, n_cont_u=450, n_zero_u=80, rng=rng)
    br_tr = build_vqa_bridge_v3([x for x in vqa_tr if x.get("world") not in EVAL_WORLDS], n_center=40, rng=rng)
    pb_tr = build_passby_v3(idx, ag, TRAIN_SIDS, target_unique=400, rng=rng)
    stop_tr = build_stop_v3(v1_tr, target_n=550, rng=rng)
    tr = goto_tr + fp_tr + br_tr + pb_tr + stop_tr

    # ---- 构建 Eval（2 留出世界，仅用于离线校验）----
    goto_ev = build_goto_v3(v1_ev, n_zero_u=30, rng=rng)
    fp_ev = build_follow_path_v3(idx, EVAL_SIDS, n_onset_u=60, n_cont_u=60, n_zero_u=20, rng=rng)
    br_ev = build_vqa_bridge_v3([x for x in vqa_ev if x.get("world") in EVAL_WORLDS], n_center=10, rng=rng)
    pb_ev = build_passby_v3(idx, ag, EVAL_SIDS, target_unique=80, rng=rng)
    stop_ev = build_stop_v3(v1_ev, target_n=120, rng=rng)
    ev = goto_ev + fp_ev + br_ev + pb_ev + stop_ev

    # ---- 复用 v1 干净英文 think（跳过旧 PASS_BY，硬过滤非 ASCII / 动作标签）----
    think_map = {}
    for r in v1_tr:
        t = (r.get("think") or "").strip()
        if not t or r["skill"] == "PASS_BY":
            continue
        if not B2.is_ascii_english(t):
            continue
        think_map[(r["sid"], int(r["fi"]), r["skill"])] = t
    n_tk = 0
    for r in tr:
        key = (r["sid"], int(r["fi"]), r["skill"])
        if key in think_map:
            r["think"] = think_map[key]
            n_tk += 1
    print("[think] 复用 %d 条干净 ASCII think (映射表 %d 条)" % (n_tk, len(think_map)), flush=True)

    # ---- 硬断言 ----
    tr_worlds = {r["world"] for r in tr if r.get("world")}
    ev_worlds = {r["world"] for r in ev if r.get("world")}
    assert not (tr_worlds & set(EVAL_WORLDS)), "零泄露失败: %s" % sorted(tr_worlds & set(EVAL_WORLDS))

    # 1. 每类技能按实际生效（含 force_mirror）校验：左右严格 50:50，非 STOP 100% W 保持
    for sk in ("GOTO", "FOLLOW_PATH", "PASS_BY"):
        sub = [r for r in tr if r["skill"] == sk]
        w_ok = sum(1 for r in sub if has_w(effective_action(r)))
        xs = [x5_of(effective_action(r)) for r in sub]
        nl = sum(1 for v in xs if v is not None and v < 0)
        nr = sum(1 for v in xs if v is not None and v > 0)
        nz = nl + nr
        assert w_ok == len(sub), "%s W 保持未达 100%%: %d/%d" % (sk, w_ok, len(sub))
        assert nl == nr, "%s 左右未严格 1:1 对称: L=%d R=%d" % (sk, nl, nr)
        assert nz / len(sub) >= 0.80, "%s 非零转向过低: %.1f%%" % (sk, 100.0 * nz / len(sub))
        print("  [assert] %-11s n=%4d W=100.0%% nz=%.1f%% L=%d R=%d (exact 1:1)"
              % (sk, len(sub), 100.0 * nz / len(sub), nl, nr), flush=True)

    # 2. PASS_BY 符号纯净硬断言（考虑 force_mirror 后）
    pb_sub = [r for r in tr if r["skill"] == "PASS_BY"]
    for sd in ("left", "right"):
        ss = [r for r in pb_sub if effective_side(r) == sd]
        xs = [x5_of(effective_action(r)) for r in ss]
        if sd == "left":
            assert all(v is not None and v < 0 for v in xs), "PASS_BY(left) 含非左转帧"
        else:
            assert all(v is not None and v > 0 for v in xs), "PASS_BY(right) 含非右转帧"
        print("  [assert] PASS_BY(%-5s) n=%d 100%% 符号纯净 & 100%% W" % (sd, len(ss)), flush=True)

    # 3. 严格解析 / ASCII think / STOP NOOP
    assert all(G5.action_is_valid(effective_action(r)) for r in tr + ev), "存在非法动作串"
    assert all(B2.is_ascii_english(r.get("think") or "") for r in tr + ev), "存在非 ASCII think"
    assert all(r["action"] == G5.NATIVE_NOOP for r in tr + ev if r["skill"] == "STOP"), "STOP 非 NOOP"
    print("[assert] 全部硬断言 100% 通过！", flush=True)

    # ---- 落盘 ----
    rng.shuffle(tr)
    B2.wr(out / "g5_train_v3_clean.jsonl", tr)
    B2.wr(out / "g5_eval_v3_clean.jsonl", ev)
    man = dict(
        version="g5_v3",
        train=len(tr), eval=len(ev),
        skills_train=dict(Counter(r["skill"] for r in tr)),
        skills_eval=dict(Counter(r["skill"] for r in ev)),
        n_think_train=sum(1 for r in tr if (r.get("think") or "").strip()),
        n_onset_train=sum(1 for r in tr if is_onset(r)),
        n_no_hist_train=sum(1 for r in tr if not r.get("hist_imgs")),
        eval_worlds=list(EVAL_WORLDS),
        train_worlds=sorted(tr_worlds),
        leak_assert="train_worlds ∩ eval_worlds == ∅ (passed)",
        paired_mirror="exact 1:1 (force_mirror=False/True)",
        w_held_assert="100.0% on GOTO, FOLLOW_PATH, PASS_BY",
    )
    (out / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] train=%d (onset=%d, think=%d)  eval=%d -> %s"
          % (len(tr), man["n_onset_train"], man["n_think_train"], len(ev), out), flush=True)


if __name__ == "__main__":
    main()
