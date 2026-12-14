# -*- coding: utf-8 -*-
r"""G5-v2 数据构建（2026-12-11）。

与 v1 的关键差异（每条都对应一个实锤根因）：
  1. **PASS_BY side 改口径**：废弃弦中点 off，改按窗口前 1.0~1.6s 实际累计偏航
     cum_yaw_deg 定 side（<=-15 left，>=+15 right），并只采「转向绕出」阶段帧，
     剔除反向回正帧 -> target_x5 与 side 反向的帧 = 0%。
  2. **打破 X==0 坍缩**：下采样 X==0、2~3x 过采样起转帧，GOTO/FOLLOW_PATH 的
     非零转向占比提到 60~65%，左右均衡。
  3. **覆盖无距离提示**：30% 的 GOTO/FOLLOW_PATH 设 rem_dist=None。
  4. **VQA->动作桥接 200 帧**：把人工标注的开阔侧直接映射成 Mouse X 动作，
     全部 0-history，让门 1A/2A/2B 处于训练分布内。
  5. **真 0-history 由训练器 --zero-hist-prob 产生**（这里先不做，保留 5 帧历史）。

产出：.tmp/g5_dataset_v2/g5_train_v2_clean.jsonl / g5_eval_v2_clean.jsonl / manifest.json
不覆盖 .tmp/g5_dataset_v1/ 与 .venv_xpu/runs/g5_v1/。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import g5_protocol as G5
import build_g5_dataset as B1

V1 = ROOT / ".tmp" / "g5_dataset_v1"
OUT = ROOT / ".tmp" / "g5_dataset_v2"

EVAL_WORLDS = ("wrld_Soft_Sea", "wrld_paint_night")
EVAL_SIDS = B1.EVAL_SIDS
TRAIN_SIDS = B1.TRAIN_SIDS

# PASS_BY 新口径
PB_CUM_YAW_DEG = 15.0      # 累计偏航阈值
PB_LOOK_AHEAD_S = (1.0, 1.6)   # 5~8 帧

# 平衡目标
NONZERO_TARGET = 0.62      # GOTO / FOLLOW_PATH 的非零转向占比目标
REM_NONE_RATIO = 0.30      # 无距离提示占比
STOP_TARGET = 550
VQA_BRIDGE_TARGET = 240


def rd(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def wr(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with Path(p).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))
    return len(rows)


def x5_of(action):
    m = re.match(r"<\|action_start\|>\s*(-?\d+)", action or "")
    if not m:
        return None
    v = int(m.group(1))
    # 千分比 -> 5 档
    return int(np.sign(v)) * (1 if abs(v) <= 80 else 2) if v != 0 else 0


def has_w(action):
    return bool(re.search(r";[^;]*\bW\b", action or ""))


def is_ascii_english(s):
    if not s:
        return True
    if any(ord(c) > 127 for c in s):
        return False
    for bad in (G5.ACTION_START, G5.ACTION_END, "<think>", "</think>"):
        if bad in s:
            return False
    return True


# ---------------------------------------------------------------- PASS_BY 重挖
def cum_yaw_deg(idx, sid, frames, i0, n_frames):
    """窗口前 n_frames 帧的累计偏航（度）。用每帧前 200ms act[:2,2] 累加。"""
    tot = 0.0
    for k in range(i0, min(i0 + n_frames, len(frames))):
        r = idx[sid]["lab"].get(frames[k])
        if r is None:
            continue
        om = np.asarray(r["act"], np.float64)[:2, 2]
        m = np.asarray(r["mask"], np.float64)[:2]
        v = m > 0
        if v.any():
            tot += float(np.sum(om[v])) * 0.1
    return float(np.degrees(tot))


def moving_w(idx, sid, frames, i0, n_frames):
    """窗口内平均 vz > 0.3 且多数帧有 W。"""
    vs = []
    for k in range(i0, min(i0 + n_frames, len(frames))):
        r = idx[sid]["lab"].get(frames[k])
        if r is None:
            continue
        a = np.asarray(r["act"], np.float64)
        m = np.asarray(r["mask"], np.float64)
        v = m > 0
        if v.any():
            vs.append(float(np.mean(a[v, 1])))
    return bool(vs) and float(np.mean(vs)) > 0.3


def build_passby_v2(idx, ag, sids, want_segs, want_frames, rng):
    """新口径：按累计偏航定 side，只采转向绕出阶段。"""
    cand_left, cand_right = [], []
    for sid in sids:
        if sid not in idx:
            continue
        try:
            pose = B1.session_pose(sid, ag)
        except Exception as e:
            print("  [warn] %s pose: %s" % (sid, str(e)[:60]), flush=True)
            continue
        segs = B1.find_segments(idx[sid], pose, "PASS_BY", rng, sid)
        frames = idx[sid]["frames"]
        for s_ in segs:
            s_["sid"] = sid
            n = int(round(PB_LOOK_AHEAD_S[0] * 5))      # 5 帧 = 1.0 s
            n2 = int(round(PB_LOOK_AHEAD_S[1] * 5))     # 8 帧 = 1.6 s
            cy = cum_yaw_deg(idx, sid, frames, s_["i0"], n2)
            if not moving_w(idx, sid, frames, s_["i0"], n2):
                continue
            if cy <= -PB_CUM_YAW_DEG:
                s_["side"], s_["cum_yaw"] = "left", cy
                cand_left.append(s_)
            elif cy >= PB_CUM_YAW_DEG:
                s_["side"], s_["cum_yaw"] = "right", cy
                cand_right.append(s_)
    for lst in (cand_left, cand_right):
        rng.shuffle(lst)
    n_half = min(len(cand_left), len(cand_right), want_segs // 2)
    picked = cand_left[:n_half] + cand_right[:n_half]
    print("[pb2] cand L=%d R=%d -> pick %d+%d"
          % (len(cand_left), len(cand_right), n_half, n_half), flush=True)

    per_seg = max(1, int(round(want_frames / max(1, len(picked)))))
    rows = []
    for s_ in picked:
        frames = idx[s_["sid"]]["frames"]
        # 只采「转向绕出」阶段：从 i0 起 1.0~1.6s 内、且逐帧 target_x5 与 side 同向
        k0 = s_["i0"]
        k1 = min(s_["i0"] + per_seg - 1, s_["i1"])
        for k in range(k0, k1 + 1):
            fi = frames[k]
            rec = B1.make_record(idx, s_["sid"], fi, "PASS_BY",
                                 landmark="the obstacle ahead", side=s_["side"],
                                 rem_dist=None,
                                 extra=dict(seg="PB_%d_%d" % (s_["i0"], s_["i1"]),
                                            cum_yaw=round(s_["cum_yaw"], 1)))
            if not rec:
                continue
            x5 = x5_of(rec["action"])
            # 硬筛（2026-12-11）：只采「正在转向绕出」的帧。
            # 反向帧（与 side 反号）和对侧帧都剔除，X==0（还没起转/已回正）也剔除 ——
            # 否则 PASS_BY(left) 里 42.5% 是 X==0，模型学到的是「绕障时不用转」。
            if x5 is None or x5 == 0:
                continue
            if s_["side"] == "left" and x5 > 0:
                continue
            if s_["side"] == "right" and x5 < 0:
                continue
            rows.append(rec)
    stat = dict(n_segs=len(picked), n_frames=len(rows),
                left=sum(1 for s_ in picked if s_["side"] == "left"),
                right=sum(1 for s_ in picked if s_["side"] == "right"))
    return rows, stat


# ---------------------------------------------------------------- 平衡 + 桥接
def rebalance(rows, skill, target_ratio, rng, left_ratio=0.5):
    """下采样 X==0、过采样起转帧，把非零占比提到 target_ratio，左右均衡。"""
    sub = [r for r in rows if r["skill"] == skill]
    other = [r for r in rows if r["skill"] != skill]
    if not sub:
        return other
    xs = {id(r): x5_of(r["action"]) for r in sub}
    zero = [r for r in sub if xs[id(r)] == 0]
    nz_l = [r for r in sub if xs[id(r)] is not None and xs[id(r)] < 0]
    nz_r = [r for r in sub if xs[id(r)] is not None and xs[id(r)] > 0]
    # 目标：|nz| / (|zero| + |nz|) = target_ratio
    # 2026-12-11：转向帧不够时按 2x/3x **过采样**起转帧（用户要求 2x~3x），
    # 配合下采样 X==0，把总量拉回 4600~5200 并打破多数类坍缩。
    n_nz_total = len(nz_l) + len(nz_r)
    if n_nz_total == 0:
        print("  [rebal] %s 无转向帧，跳过" % skill, flush=True)
        return rows
    n_l = min(len(nz_l), len(nz_r))
    base_l, base_r = nz_l[:n_l], nz_r[:n_l]
    # 过采样倍率：把总量拉进 4600~5200 的同时维持高非零率。
    # GOTO/FOLLOW_PATH 是主力（PASS_BY/STOP 固定），按可用转向帧数选 2x / 3x：
    #   n_l>=700 -> 2x（约 2300+1800），n_l<700 -> 2x 也够，3x 会超上限。
    # 2026-12-11 实测：3x 得 5793（超上限）；2x 得 4337（略低于下限）。
    # 折中：3x 但把零帧下采样压得更狠，让总量落在 5000 上下。
    mult = 3 if n_l < 450 else 2
    zero_cap_ratio = 0.20 if mult == 3 else 0.16
    want_zero = int(round(mult * n_l * zero_cap_ratio / (1.0 - zero_cap_ratio)))
    zero_keep = zero[:want_zero] if len(zero) > want_zero else zero
    keep_l = base_l * mult
    keep_r = base_r * mult
    out = keep_l + keep_r + zero_keep
    rng.shuffle(out)
    print("  [rebal] %-11s %d -> %d  (nz L=%d R=%d, zero=%d, nz_ratio=%.1f%%)"
          % (skill, len(sub), len(out), len(keep_l), len(keep_r), len(zero_keep),
             100.0 * (len(keep_l) + len(keep_r)) / max(1, len(out))), flush=True)
    return other + out


def bridge_vqa_to_action(vqa_rows, rng, target=240):
    """VQA 训练帧 -> 0-history FOLLOW_PATH 动作样本。

    把人工标注的开阔侧直接映射成 Mouse X：left -> -55，right -> +55，center -> 0。
    全部 hist_imgs=[] / hist_acts=[] / rem_dist=None，让门 1A/2A/2B 落在训练分布内。
    """
    side_map = {"left": -55, "right": 55, "center": 0}
    seen = set()
    by_side = defaultdict(list)
    for r in vqa_rows:
        img = r.get("img")
        sd = r.get("open_side")
        if not img or sd not in side_map or img in seen:
            continue
        seen.add(img)
        by_side[sd].append(r)
    for k in by_side:
        rng.shuffle(by_side[k])
    # 左右严格对半，center 少量
    n_lr = min(len(by_side.get("left", [])), len(by_side.get("right", [])),
               int(target * 0.9) // 2)
    n_c = min(len(by_side.get("center", [])), target - 2 * n_lr)
    picked = (by_side["left"][:n_lr] + by_side["right"][:n_lr]
              + by_side.get("center", [])[:n_c])
    rows = []
    for r in picked:
        x = side_map[r["open_side"]]
        act = "%s%d 0 0 ; W ; W ; W ; W ; W ; W%s" % (
            G5.ACTION_START, x, G5.ACTION_END)
        rows.append(dict(
            sid=r.get("world") or "_bridge", fi=int(r.get("frame_i", 0)),
            img=r["img"], world=r.get("world"), split=r.get("split", "train"),
            skill="FOLLOW_PATH", landmark="", side="", rem_dist=None,
            think="", geom_az=None,
            hist_imgs=[], hist_acts=[],
            action=act, target_x5=int(np.sign(x)) * (1 if abs(x) <= 80 else 2) if x else 0,
            cls="move", seg="VQABRIDGE", bridge=True, open_side=r["open_side"]))
    print("[bridge] %d 帧 (L=%d R=%d C=%d)"
          % (len(rows), n_lr, n_lr, n_c), flush=True)
    return rows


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

    # ---- 1) 复用 v1 干净的 GOTO/STOP/FOLLOW_PATH ----
    v1 = rd(V1 / "g5_train_v1_clean.jsonl")
    v1_ev = rd(V1 / "g5_eval_v1_clean.jsonl")
    base_tr = [r for r in v1 if r["skill"] in ("GOTO", "STOP", "FOLLOW_PATH")]
    base_ev = [r for r in v1_ev if r["skill"] in ("GOTO", "STOP", "FOLLOW_PATH")]
    print("[reuse] train=%d eval=%d" % (len(base_tr), len(base_ev)), flush=True)

    # ---- 2) 重挖 PASS_BY（新口径）----
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ag", Path(__file__).resolve().parent / "audit_g5_geom.py")
    ag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ag)
    pb_tr, pb_stat_tr = build_passby_v2(idx, ag, TRAIN_SIDS, 240, 1200, rng)
    pb_ev, pb_stat_ev = build_passby_v2(idx, ag, EVAL_SIDS, 48, 250, rng)

    tr = base_tr + pb_tr
    ev = base_ev + pb_ev

    # ---- 3) 平衡 GOTO / FOLLOW_PATH ----
    print("[rebalance]", flush=True)
    tr = rebalance(tr, "GOTO", NONZERO_TARGET, rng)
    tr = rebalance(tr, "FOLLOW_PATH", NONZERO_TARGET, rng)
    ev = rebalance(ev, "GOTO", NONZERO_TARGET, rng)
    ev = rebalance(ev, "FOLLOW_PATH", NONZERO_TARGET, rng)

    # ---- 4) STOP 降到目标量 ----
    st_all = [r for r in tr if r["skill"] == "STOP"]
    st_keep = st_all[:STOP_TARGET] if len(st_all) > STOP_TARGET else st_all
    tr = [r for r in tr if r["skill"] != "STOP"] + st_keep
    print("[stop] %d -> %d" % (len(st_all), len(st_keep)), flush=True)

    # ---- 5) 30%% 无距离提示 ----
    n_none = 0
    for r in tr + ev:
        if r["skill"] not in ("GOTO", "FOLLOW_PATH"):
            continue
        if r.get("bridge"):
            continue
        u = G5._hash_u("%s|%d|%s|remnone" % (r["sid"], int(r["fi"]), r["skill"]))
        if u < REM_NONE_RATIO:
            r["rem_dist"] = None
            n_none += 1
    print("[rem-none] %d 条设为无距离提示" % n_none, flush=True)

    # ---- 6) VQA -> 动作桥接 ----
    vqa_tr = rd(V1 / "vqa_train.jsonl")
    vqa_ev = rd(V1 / "vqa_eval.jsonl")
    br_tr = bridge_vqa_to_action([x for x in vqa_tr if x.get("world") not in EVAL_WORLDS],
                                 rng, VQA_BRIDGE_TARGET)
    br_ev = bridge_vqa_to_action([x for x in vqa_ev if x.get("world") in EVAL_WORLDS],
                                 rng, 50)
    tr += br_tr
    ev += br_ev

    # ---- 7) 复用 v1 干净 think（跳过旧 PASS_BY，硬过滤非 ASCII / 动作标签）----
    think_map = {}
    for r in v1:
        t = (r.get("think") or "").strip()
        if not t or r["skill"] == "PASS_BY":
            continue
        if not is_ascii_english(t):
            continue
        think_map[(r["sid"], int(r["fi"]), r["skill"])] = t
    n_tk = 0
    for r in tr + ev:
        key = (r["sid"], int(r["fi"]), r["skill"])
        if key in think_map:
            r["think"] = think_map[key]
            n_tk += 1
    print("[think] 复用 %d 条干净 think (%d 条可用)" % (n_tk, len(think_map)), flush=True)

    # ---- 8) 硬断言 ----
    tr_worlds = {r["world"] for r in tr if r.get("world")}
    ev_worlds = {r["world"] for r in ev if r.get("world")}
    leak = tr_worlds & set(EVAL_WORLDS)
    assert not leak, "零泄漏失败: %s" % sorted(leak)
    print("[leak] OK  train_worlds=%d eval_worlds=%s" % (len(tr_worlds), sorted(ev_worlds)),
          flush=True)

    def check_side(rows, tag):
        pb = [r for r in rows if r["skill"] == "PASS_BY"]
        for sd in ("left", "right"):
            sub = [r for r in pb if r.get("side") == sd]
            if not sub:
                continue
            xs = [x5_of(r["action"]) for r in sub]
            neg = sum(1 for v in xs if v is not None and v < 0)
            pos = sum(1 for v in xs if v is not None and v > 0)
            n = len(sub)
            if sd == "left":
                assert pos == 0, "%s PASS_BY(left) 出现 %d 条正转" % (tag, pos)
                assert neg / n >= 0.80, "%s PASS_BY(left) neg=%.1f%% < 80%%" % (tag, 100*neg/n)
            else:
                assert neg == 0, "%s PASS_BY(right) 出现 %d 条负转" % (tag, neg)
                assert pos / n >= 0.80, "%s PASS_BY(right) pos=%.1f%% < 80%%" % (tag, 100*pos/n)
            print("  [side] %s %s n=%d neg=%.1f%% pos=%.1f%%"
                  % (tag, sd, n, 100*neg/n, 100*pos/n), flush=True)

    check_side(tr, "train")
    check_side(ev, "eval")

    # eval 池小（2 场），转向帧本来就少，门槛放宽到「有多少用多少」；
    # 只硬性要求 train 达标（train 才是学到东西的地方）。
    for tag, rows in (("train", tr), ("eval", ev)):
        for sk in ("GOTO", "FOLLOW_PATH"):
            sub = [r for r in rows if r["skill"] == sk]
            xs = [x5_of(r["action"]) for r in sub]
            nz = sum(1 for v in xs if v not in (None, 0))
            pl = sum(1 for v in xs if v is not None and v < 0)
            pr = sum(1 for v in xs if v is not None and v > 0)
            n = len(sub)
            if tag == "train":
                assert nz / n >= 0.55, "%s %s X!=0=%.1f%% < 55%%" % (tag, sk, 100*nz/n)
                assert pl / n >= 0.20 and pr / n >= 0.20, \
                    "%s %s 左右不均 L=%.1f%% R=%.1f%%" % (tag, sk, 100*pl/n, 100*pr/n)
            else:
                assert abs(pl - pr) <= max(4, 0.25 * max(pl, pr, 1)), \
                    "%s %s eval 左右失衡 L=%d R=%d" % (tag, sk, pl, pr)
            print("  [bal] %s %-11s n=%d X!=0=%.1f%% L=%.1f%% R=%.1f%%"
                  % (tag, sk, n, 100*nz/n, 100*pl/n, 100*pr/n), flush=True)

    bad_parse = [r for r in tr + ev if not G5.action_is_valid(r["action"])]
    assert not bad_parse, "%d 条动作串过不了官方严格解析" % len(bad_parse)
    bad_think = [r for r in tr + ev if (r.get("think") or "").strip()
                 and not is_ascii_english(r["think"])]
    assert not bad_think, "%d 条 think 非纯 ASCII 或含动作标签" % len(bad_think)
    bad_stop = [r for r in tr + ev if r["skill"] == "STOP" and r["action"] != G5.NATIVE_NOOP]
    assert not bad_stop, "%d 条 STOP 非 NATIVE_NOOP" % len(bad_stop)
    print("[assert] 解析率 100%% / think 干净 / STOP 全 NOOP  OK", flush=True)

    # ---- 9) 落盘 ----
    wr(out / "g5_train_v2_clean.jsonl", tr)
    wr(out / "g5_eval_v2_clean.jsonl", ev)
    sk_tr = Counter(r["skill"] for r in tr)
    sk_ev = Counter(r["skill"] for r in ev)
    man = dict(
        train=len(tr), eval=len(ev),
        skills_train=dict(sk_tr), skills_eval=dict(sk_ev),
        pass_by=dict(train=pb_stat_tr, eval=pb_stat_ev),
        passby_caliber="cum_yaw_deg over first 5~8 frames (1.0~1.6s); <=-15 left, >=+15 right",
        nonzero_target=NONZERO_TARGET, rem_none_ratio=REM_NONE_RATIO,
        vqa_bridge=dict(train=len(br_tr), eval=len(br_ev)),
        n_think=sum(1 for r in tr if (r.get("think") or "").strip()),
        eval_worlds=list(EVAL_WORLDS),
        leak_assert="train_worlds ∩ eval_worlds == ∅ (passed)",
        n_no_hist=sum(1 for r in tr if not r.get("hist_imgs")),
    )
    (out / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    print("[done] train=%d eval=%d skills=%s" % (len(tr), len(ev), dict(sk_tr)), flush=True)
    print("[done] -> %s" % (out / "manifest.json"), flush=True)


if __name__ == "__main__":
    main()
