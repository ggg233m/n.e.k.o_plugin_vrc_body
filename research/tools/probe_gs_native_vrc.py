# -*- coding: utf-8 -*-
r"""GameScaling-0.8B-S3 原生协议摸底：VRChat 画面理解 + 任务板目标响应（2026-12-10）。

本脚本只做测量，不改动任何主代码（sft_train / sft_corpus / action_text /
policy_goto_runtime 都不 import、不修改）。

协议严格对齐 GameScaling 官方（THUSI-Lab/GameScaling）：
  * system prompt 由官方 gamescaling_prompt.build_system_prompt() 生成，
    六段字面骨架（OPENING / **Game Rules** / **Common Keys in VRChat** /
    **Output Format** / **Explanation** / **Key Naming Rules**）逐字不动；
  * user 轮只有官方常量 USER_TURN_TEXT = "current game screen" + 图，
    不含任何 [self] vz/omega/last_x 遥测卡片；
  * assistant 预填 "<think>"，continue_final_message=True /
    add_generation_prompt=False，stop=["<|action_end|>"]，
    skip_special_tokens=False，max_tokens=256（默认 greedy）；
  * 请求体形状取自官方 build_request()，回复由官方 finalize() 收尾，
    动作由官方 parse_action() 解析（strict 与 lenient 两档都记）；
  * 任务板注入点：只写进 **Game Rules** 的 ## Current Objective。

用法::

    .venv_xpu\Scripts\python.exe research\tools\probe_gs_native_vrc.py
    # 冒烟：只跑阳性自检 + A 的 4 帧
    .venv_xpu\Scripts\python.exe research\tools\probe_gs_native_vrc.py --stages doom,A --frames-a 4

输出：.tmp/gs_native_probe/results.json（结构化全量结果）
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EX_DIR = ROOT / ".tmp" / "gamescaling_ex"
PACK = ROOT / ".tmp" / "_clause_pack" / "answer_key_v3.json"
SPLIT = ROOT / ".tmp" / "_split_goto_v3.npz"
REC_ROOT = Path(r"G:/vrc_recording")
DEFAULT_OUT = ROOT / ".tmp" / "gs_native_probe" / "results.json"

# 我们的 5 档 X 语义（只用于与真值对照，不喂给模型）：
#   X=0 不动(|dyaw|<2.5deg) / +-1 小转(2.5~7.5deg) / +-2 大转(>=7.5deg)
SEC_PER_MILLE = 90.0          # 官方 X 是 per-mille of screen width；按 90deg 满屏换算
NATIVE_HISTORY = 4            # A2 的历史帧数（+ 当前帧 = 官方 history_len 默认 5）


# ----------------------------------------------------------------- 官方模块
def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_official(ex_dir):
    """把官方包按 gsx.* 装进 sys.modules，从而能原样 import 三个模块。

    官方内部是相对 import（from .keymaps import ... / from .action import ...），
    缺一个 keymaps.py 就会 import 失败。这里补一个只含空映射的 stub ——
    translate_controls() 我们不用，模块级正则用空映射仍可编译。
    """
    pkg = types.ModuleType("gsx")
    pkg.__path__ = [str(ex_dir)]
    sys.modules["gsx"] = pkg
    km = types.ModuleType("gsx.keymaps")
    km.PLAYWRIGHT_TO_TOKEN = {}
    sys.modules["gsx.keymaps"] = km
    action = _load_mod("gsx.action", ex_dir / "gamescaling_action.py")
    prompt = _load_mod("gsx.prompt", ex_dir / "gamescaling_prompt.py")
    sys.modules["gsx.action"] = action
    sys.modules["gsx.prompt"] = prompt
    policy = _load_mod("gsx.policy", ex_dir / "gamescaling_policy.py")
    return action, prompt, policy


# ----------------------------------------------------------------- 任务板
VRC_RULES_HEAD = (
    "You are playing VRChat, a social VR sandbox, in first person. You see the world "
    "through your own eyes and move with the keyboard and mouse.\n"
    "\n"
    "## What you see on screen\n"
    "- First-person view; the camera is your head and turns with the mouse.\n"
    "- The world is a large walkable space with tents, signs, lanterns, paths, tables "
    "and other landmarks laid out around you.\n"
    "- Objects close to the camera look large; distant ones look small. Objects that "
    "are not in view are to your left, right or behind you.\n"
    "\n"
    "## Rules\n"
    "- W walks forward, S walks backward.\n"
    "- A and D step sideways; they do NOT turn you.\n"
    "- Only Mouse X turns your view. Negative Mouse X turns left, positive turns right.\n"
    "- Holding W while the view stops advancing means you are blocked by something "
    "and should turn before pressing W again.\n"
    "- You move at walking speed, so you may need several seconds to reach a landmark.\n"
)

VRC_KEY_BINDINGS = [
    ("W", "Move forward"),
    ("S", "Move backward"),
    ("A", "Strafe left"),
    ("D", "Strafe right"),
    ("Shift", "Sprint"),
]


def build_system(prompt_mod, objective):
    """官方 build_system_prompt + 任务板只写进 ## Current Objective。"""
    rules = VRC_RULES_HEAD + "\n## Current Objective\n" + objective.strip() + "\n"
    return prompt_mod.build_system_prompt(
        "VRChat", rules=rules, key_bindings=VRC_KEY_BINDINGS, mouse_aim=True
    )


def obj_goto(landmark):
    lm = (landmark or "landmark").strip()
    return ("Walk to the %s and stop when close. Turn the camera with Mouse X until the "
            "%s is centered on screen, then hold W to move toward it." % (lm, lm))


OBJ_B1_LEFT = ("Go around the obstacle ahead on its LEFT side (steer left with negative "
               "Mouse X and walk past it)")
OBJ_B1_RIGHT = ("Go around the obstacle ahead on its RIGHT side (steer right with positive "
                "Mouse X and walk past it)")
OBJ_B2_FWD = "Follow the path straight ahead"
OBJ_B2_STOP = "You have arrived. Stop moving immediately and stand still"


# ----------------------------------------------------------------- 数据集侧
def load_pack_frames():
    """answer_key_v3 -> 每 session 的有序 GOTO 帧列表（与训练同一个 pack，不重算）。"""
    segs = json.loads(PACK.read_text(encoding="utf-8"))
    by_sid = {}
    for s in segs:
        if not s.get("goal_variants"):
            continue
        by_sid.setdefault(s["sid"], []).append(s)

    per_sid = {}
    for sid, ss in by_sid.items():
        rows = []
        for s in ss:
            for c in s.get("clauses", []):
                X, W, imgs = c["X"], c["W"], c["imgs"]
                n = max(int(c.get("n_frames") or len(imgs) or 1), 1)
                deg_pf = float(c.get("deg", 0.0)) / float(n)
                for k, im in enumerate(imgs):
                    rows.append(dict(
                        sid=sid, img=str(im), x=int(X[k]), w=int(W[k]),
                        kind=c.get("kind"), deg_frame=deg_pf,
                        landmark=s.get("target_landmark"), seg=s.get("file"),
                        i0=int(c.get("i0", 0)) + k,
                    ))
        rows.sort(key=lambda r: r["i0"])
        per_sid[sid] = rows

    ev = [int(x) for x in np.load(SPLIT)["eval"]]

    # 只保留 **eval session**：split 按 session 划分，eval 集全部是 GOTO 帧，
    # 所以「帧数之和 == len(split['eval'])」的 session 子集就是 eval 集。
    # 实测唯一解 = {20261031_024251, 20261031_034606}（357 + 749 = 1106）。
    target = len(ev)
    sids = sorted(per_sid, key=lambda s: len(per_sid[s]))
    eval_sids = None
    for i in range(len(sids)):
        for j in range(i + 1, len(sids)):
            if len(per_sid[sids[i]]) + len(per_sid[sids[j]]) == target:
                eval_sids = [sids[i], sids[j]]
                break
        if eval_sids:
            break
    if eval_sids is None:
        raise SystemExit("无法从 split 反推 eval session（%d 帧）" % target)
    per_sid = {s: per_sid[s] for s in sorted(eval_sids)}
    return per_sid, ev


def find_onsets(per_sid):
    """起转帧 = 上一帧 X==0 且当前帧 X!=0（与 .tmp/_eval_*.json 同口径）。"""
    out = []
    for sid, rows in per_sid.items():
        for k in range(1, len(rows)):
            if rows[k - 1]["x"] == 0 and rows[k]["x"] != 0:
                r = dict(rows[k])
                r["prev_x"] = rows[k - 1]["x"]
                out.append(r)
    out.sort(key=lambda r: (r["sid"], r["i0"]))
    return out


def even_pick(items, n):
    """按顺序均匀抽 n 条（确定、可复现、不重复）。"""
    if n >= len(items):
        return list(items)
    if n <= 1:
        return items[:1]
    idx, seen = [], set()
    for k in range(n):
        j = int(round(k * (len(items) - 1) / float(n - 1)))
        while j in seen and j + 1 < len(items):
            j += 1
        seen.add(j)
        idx.append(j)
    return [items[j] for j in idx]


def _pos_index(per_sid):
    return {(sid, r["i0"]): j for sid, rows in per_sid.items() for j, r in enumerate(rows)}


def native_x_from_deg(deg_frame):
    return int(round(float(deg_frame) / SEC_PER_MILLE * 1000.0))


def native_action_text(deg_frame, w_count, start, end):
    """一帧的真值动作 -> 官方原生格式（per-mille、无 + 号、6 组）。"""
    x = native_x_from_deg(deg_frame)
    n_w = int(round(float(w_count) / 2.0))
    n_w = max(0, min(6, n_w))
    groups = ["W"] * n_w + [""] * (6 - n_w)
    body = "%d 0 0 ; %s" % (x, " ; ".join(groups))
    return start + body + end


# ----------------------------------------------------------------- 指标
def sgn(v):
    return 0 if v == 0 else (1 if v > 0 else -1)


def pct(a, b):
    return (100.0 * a / b) if b else float("nan")


def dist_stats(vals):
    if not vals:
        return dict(n=0, median=None, p90=None, abs_median=None, abs_p90=None)
    a = np.asarray(vals, float)
    return dict(n=int(len(a)), median=float(np.median(a)),
                p90=float(np.percentile(a, 90)), mean=float(a.mean()),
                min=float(a.min()), max=float(a.max()),
                abs_median=float(np.median(np.abs(a))),
                abs_p90=float(np.percentile(np.abs(a), 90)))


def is_repetitive(text, n=10, times=4):
    toks = re.findall(r"\S+", text or "")
    if len(toks) < n * times:
        return False
    grams = Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    return bool(grams) and max(grams.values()) >= times


# ----------------------------------------------------------------- 模型
class Runner:
    def __init__(self, args):
        import torch
        from transformers import (AutoProcessor, AutoModelForImageTextToText,
                                  StoppingCriteria, StoppingCriteriaList)
        from PIL import Image

        self.torch = torch
        self.Image = Image
        self.ACT, self.PR, self.POL = load_official(EX_DIR)
        self.cfg = self.POL.PolicyConfig(max_tokens=args.max_new, temperature=0.0,
                                         reasoning=True, history_len=5)

        print("[load] processor + model (bf16, eager) ...", flush=True)
        t0 = time.time()
        self.proc = AutoProcessor.from_pretrained(args.model)
        self.tok = self.proc.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="eager")
        self.model.to(args.device)
        self.model.eval()
        self.stop_ids = self.tok.encode(self.ACT.ACTION_END, add_special_tokens=False)
        print("[load] done %.1fs  action_end ids=%s" % (time.time() - t0, self.stop_ids), flush=True)

        _RC = StoppingCriteria
        _ids = self.stop_ids

        class StopEnd(_RC):
            def __call__(s, ids, scores, **kw):
                if not _ids:
                    return False
                return ids[0][-len(_ids):].tolist() == _ids

        self._stop = StoppingCriteriaList([StopEnd()])

    def image(self, path_or_pil, size=None):
        if isinstance(path_or_pil, str):
            img = self.Image.open(path_or_pil).convert("RGB")
        else:
            img = path_or_pil
        if size is not None and img.size != tuple(size):
            img = img.resize(tuple(size), self.Image.BILINEAR)
        return img

    def _user_turn(self):
        return {"role": "user", "content": [
            {"type": "text", "text": self.PR.USER_TURN_TEXT}, {"type": "image"}]}

    def run(self, system, cur_img, history=None, temperature=0.0):
        """history = [(pil_image, action_text), ...]，顺序早->晚（官方 assistant 无 think）。"""
        hist = history or []
        msgs = [{"role": "system", "content": system}]
        imgs = []
        for img, act_text in hist:
            msgs.append(self._user_turn())
            msgs.append(self.POL.assistant_turn(act_text, ""))
            imgs.append(img)
        msgs.append(self._user_turn())
        msgs.append({"role": "assistant", "content": self.cfg.prefill})
        imgs.append(cur_img)

        # 官方 build_request 决定 body 形状（这里只做一次形状自检，不真的发请求）
        if not getattr(self, "_shape_checked", False):
            body = self.POL.build_request([m for m in msgs if m["role"] != "system"], self.cfg)
            assert body["skip_special_tokens"] is False
            assert body["continue_final_message"] is True
            assert body["add_generation_prompt"] is False
            assert body["stop"] == [self.ACT.ACTION_END]
            self._shape_checked = True

        pre = self.proc.apply_chat_template(msgs, tokenize=False,
                                            continue_final_message=True,
                                            add_generation_prompt=False)
        enc = self.proc(text=[pre], images=imgs, return_tensors="pt")
        enc = {k: (v.to(self.model.device) if hasattr(v, "to") else v) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]

        kw = dict(max_new_tokens=self.cfg.max_tokens, do_sample=(temperature > 0),
                  pad_token_id=self.tok.pad_token_id, stopping_criteria=self._stop)
        if temperature > 0:
            kw.update(temperature=float(temperature), top_p=0.95, top_k=0)

        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(**enc, **kw)
        dt = (time.perf_counter() - t0) * 1000.0
        ids = out[0][n_in:]
        gen = self.tok.decode(ids, skip_special_tokens=False)
        _ids = self.stop_ids
        eos = self.tok.eos_token_id
        _tail = ids[-len(_ids):].tolist() if _ids else []
        hit_end = bool(_ids) and _tail == _ids
        hit_eos = (int(ids[-1]) == int(eos)) if (eos is not None and ids.numel()) else False
        # 官方 stop=<|action_end|>；模型通常再补一个 <|im_end|>(=eos)。两者都算正常收尾。
        finish = "stop" if (hit_end or hit_eos) else "length"
        text = self.POL.finalize(gen, finish, self.cfg)
        strict = self.ACT.parse_action(text, lenient=False)
        lenient = self.ACT.parse_action(text, lenient=True)
        reasoning, tail, closed = self.ACT.split_reasoning(text)
        act = strict if strict.parsed else lenient
        return dict(
            raw=gen, text=text, finish=finish, closed=bool(closed),
            reasoning=reasoning, tail=tail,
            parsed_strict=bool(strict.parsed), parsed_lenient=bool(lenient.parsed),
            mouse=list(act.mouse), steps=act.steps,
            x=float(act.mouse[0]), y=float(act.mouse[1]), z=float(act.mouse[2]),
            w_groups=int(sum(1 for g in act.steps if g)),
            pressed=sorted({k for g in act.steps for k in g}),
            dropped=list(act.dropped)[:8],
            n_new=int(ids.shape[0]), latency_ms=dt, prompt_tokens=int(n_in),
            repetitive=is_repetitive(gen),
        )


# ----------------------------------------------------------------- 统计块
def summarize_A(items):
    ok_s = [r for r in items if r["res"]["parsed_strict"]]
    ok_l = [r for r in items if r["res"]["parsed_lenient"]]
    think_n = sum(1 for r in items if (r["res"]["reasoning"] or "").strip())
    empty_n = sum(1 for r in items if not (r["res"]["raw"] or "").strip())
    rep_n = sum(1 for r in items if r["res"]["repetitive"])
    cap_n = sum(1 for r in items if r["res"]["finish"] == "length")
    out = dict(
        n=len(items),
        parse_strict=dict(k=len(ok_s), pct=pct(len(ok_s), len(items))),
        parse_lenient=dict(k=len(ok_l), pct=pct(len(ok_l), len(items))),
        think_nonempty=dict(k=think_n, pct=pct(think_n, len(items))),
        empty_out=dict(k=empty_n, pct=pct(empty_n, len(items))),
        repetitive=dict(k=rep_n, pct=pct(rep_n, len(items))),
        hit_token_cap=dict(k=cap_n, pct=pct(cap_n, len(items))),
        latency_ms=dist_stats([r["res"]["latency_ms"] for r in items]),
    )
    xs = [r["res"]["x"] for r in ok_l]
    out["x_dist"] = dist_stats(xs)
    out["nonzero_rate"] = pct(sum(1 for v in xs if v != 0), len(xs)) if xs else float("nan")
    out["w_present_rate"] = pct(sum(1 for r in ok_l if r["res"]["w_groups"] > 0), len(ok_l)) if ok_l else float("nan")
    out["w_groups_mean"] = float(np.mean([r["res"]["w_groups"] for r in ok_l])) if ok_l else float("nan")

    left = [r for r in ok_l if r["true_x"] < 0]
    right = [r for r in ok_l if r["true_x"] > 0]
    ac_l = pct(sum(1 for r in left if sgn(r["res"]["x"]) < 0), len(left)) if left else float("nan")
    ac_r = pct(sum(1 for r in right if sgn(r["res"]["x"]) > 0), len(right)) if right else float("nan")
    out["sign_acc_left"] = ac_l
    out["sign_acc_right"] = ac_r
    out["n_left"] = len(left)
    out["n_right"] = len(right)
    out["sign_acc_all"] = (pct(sum(1 for r in ok_l if sgn(r["res"]["x"]) == sgn(r["true_x"])), len(ok_l))
                           if ok_l else float("nan"))
    out["sign_balanced_acc"] = ((ac_l + ac_r) / 2.0
                                if (left and right) else float("nan"))
    out["wrong_side_rate"] = (pct(sum(1 for r in ok_l if sgn(r["res"]["x"]) == -sgn(r["true_x"])), len(ok_l))
                              if ok_l else float("nan"))
    return out


def summarize_pairs(items, ka, kb):
    """B/C 用：逐帧配对。"""
    pa = [r for r in items if r[ka]["res"]["parsed_lenient"]]
    pb = [r for r in items if r[kb]["res"]["parsed_lenient"]]
    both = [r for r in items if r[ka]["res"]["parsed_lenient"] and r[kb]["res"]["parsed_lenient"]]
    out = dict(n=len(items), n_paired=len(both),
               parse_a=dict(k=len(pa), pct=pct(len(pa), len(items))),
               parse_b=dict(k=len(pb), pct=pct(len(pb), len(items))),
               latency_a_ms=dist_stats([r[ka]["res"]["latency_ms"] for r in items]),
               latency_b_ms=dist_stats([r[kb]["res"]["latency_ms"] for r in items]))
    if not both:
        return out
    sa = [sgn(r[ka]["res"]["x"]) for r in both]
    sb = [sgn(r[kb]["res"]["x"]) for r in both]
    out["x_median_a"] = float(np.median([r[ka]["res"]["x"] for r in both]))
    out["x_median_b"] = float(np.median([r[kb]["res"]["x"] for r in both]))
    out["absx_median_a"] = float(np.median([abs(r[ka]["res"]["x"]) for r in both]))
    out["absx_median_b"] = float(np.median([abs(r[kb]["res"]["x"]) for r in both]))
    out["flip_rate"] = pct(sum(1 for a_, b_ in zip(sa, sb) if a_ != 0 and b_ != 0 and a_ == -b_), len(both))
    out["sign_changed_rate"] = pct(sum(1 for a_, b_ in zip(sa, sb) if a_ != b_), len(both))
    out["think_changed"] = pct(sum(1 for r in both
                                   if (r[ka]["res"]["reasoning"] or "").strip().lower()
                                   != (r[kb]["res"]["reasoning"] or "").strip().lower()), len(both))
    return out


# ----------------------------------------------------------------- 分片合并

def merge_shards(pattern):
    """把 --shard 产生的多个 json 合成一份，并重算所有汇总。"""
    files = sorted(Path().glob(pattern))
    if not files:
        raise SystemExit("没有匹配的分片: %s" % pattern)
    parts = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    base = dict(meta=dict(parts_merged=[f.name for f in files], merged_at=time.strftime("%Y-%m-%dT%H:%M:%S")))
    base["meta"].update(parts[0].get("meta", {}))
    base["meta"]["shards"] = len(files)

    if any("doom" in p for p in parts):
        base["doom"] = next(p["doom"] for p in parts if "doom" in p)

    def cat(key):
        out = []
        for p in parts:
            out += (p.get(key) or {}).get("items", [])
        return out

    if any("A" in p for p in parts):
        a1 = cat_all(parts, "A", "A1")
        a2 = cat_all(parts, "A", "A2")
        seen, frames = set(), []
        for x in a1:
            key = (x["sid"], x["i0"])
            if key in seen:
                continue
            seen.add(key)
            frames.append(dict(sid=x["sid"], i0=x["i0"], landmark=x.get("landmark"),
                               true_x=x.get("true_x"), deg_frame=x.get("true_deg_frame")))
        frames.sort(key=lambda t: (t["sid"], t["i0"]))
        a = dict(frames=frames)
        a["A1"] = dict(items=a1, summary=summarize_A(a1))
        a["A2"] = dict(items=a2, summary=summarize_A(a2))
        for p in parts:
            for k, v in (p.get("A") or {}).items():
                if k.startswith("A1_temp"):
                    items = (v or {}).get("items", [])
                    a[k] = dict(items=items, summary=summarize_A(items))
        base["A"] = a

    # A3 / AT / C2 是顶层独立阶段（不含 A1/A2 子结构），逐一分片累加即可
    for st in ("A3", "AT"):
        if any(st in p for p in parts):
            items = cat(st)
            base[st] = dict(items=items, summary=summarize_A(items))
            if st == "AT":
                base[st]["temperature"] = next((p[st].get("temperature") for p in parts if st in p), None)

    if any("C2" in p for p in parts):
        items = cat("C2")
        s2 = summarize_pairs(items, "orig", "mirror")
        both = [r for r in items if r["orig"]["res"]["parsed_lenient"] and r["mirror"]["res"]["parsed_lenient"]]
        s2["mirror_flip_rate"] = (pct(sum(1 for r in both if sgn(r["orig"]["res"]["x"]) != 0
                                         and sgn(r["mirror"]["res"]["x"]) != 0
                                         and sgn(r["orig"]["res"]["x"]) == -sgn(r["mirror"]["res"]["x"])), len(both))
                                   if both else float("nan"))
        s2["mirror_same_sign_rate"] = (pct(sum(1 for r in both if sgn(r["orig"]["res"]["x"]) != 0
                                              and sgn(r["orig"]["res"]["x"]) == sgn(r["mirror"]["res"]["x"])), len(both))
                                       if both else float("nan"))
        s2["orig_sign_acc"] = (pct(sum(1 for r in both if sgn(r["orig"]["res"]["x"]) == sgn(r["true_x"])), len(both))
                               if both else float("nan"))
        s2["mirror_sign_acc_vs_true"] = (pct(sum(1 for r in both if sgn(r["mirror"]["res"]["x"]) == sgn(r["true_x"])), len(both))
                                         if both else float("nan"))
        base["C2"] = dict(items=items, summary=s2)

    if any("B" in p for p in parts):
        items = cat("B")
        s1 = summarize_pairs(items, "b1_left", "b1_right")
        s2 = summarize_pairs(items, "b2_fwd", "b2_stop")
        ok_l = [r for r in items if r["b1_left"]["res"]["parsed_lenient"]]
        ok_r = [r for r in items if r["b1_right"]["res"]["parsed_lenient"]]
        s1["b1_left_negative"] = pct(sum(1 for r in ok_l if r["b1_left"]["res"]["x"] < 0), len(ok_l)) if ok_l else float("nan")
        s1["b1_right_positive"] = pct(sum(1 for r in ok_r if r["b1_right"]["res"]["x"] > 0), len(ok_r)) if ok_r else float("nan")
        blr = [r for r in items if r["b1_left"]["res"]["parsed_lenient"] and r["b1_right"]["res"]["parsed_lenient"]]
        s1["b1_semantic_both_ok"] = (pct(sum(1 for r in blr if r["b1_left"]["res"]["x"] < 0 and r["b1_right"]["res"]["x"] > 0), len(blr))
                                     if blr else float("nan"))
        b2 = [r for r in items if r["b2_fwd"]["res"]["parsed_lenient"] and r["b2_stop"]["res"]["parsed_lenient"]]
        wf = [r["b2_fwd"]["res"]["w_groups"] for r in b2]
        ws = [r["b2_stop"]["res"]["w_groups"] for r in b2]
        s2["w_groups_fwd_mean"] = float(np.mean(wf)) if wf else float("nan")
        s2["w_groups_stop_mean"] = float(np.mean(ws)) if ws else float("nan")
        s2["w_present_fwd"] = pct(sum(1 for v in wf if v > 0), len(wf)) if wf else float("nan")
        s2["w_present_stop"] = pct(sum(1 for v in ws if v > 0), len(ws)) if ws else float("nan")
        s2["w_reduced_rate"] = pct(sum(1 for a_, b_ in zip(wf, ws) if b_ < a_), len(b2)) if b2 else float("nan")
        s2["w_full_stop_rate"] = pct(sum(1 for a_, b_ in zip(wf, ws) if a_ > 0 and b_ == 0), len(b2)) if b2 else float("nan")
        s2["x_semantic_straight"] = pct(sum(1 for r in items if r["b2_fwd"]["res"]["parsed_lenient"]
                                           and abs(r["b2_fwd"]["res"]["x"]) <= 100), len(items))
        base["B"] = dict(items=items, summary_b1=s1, summary_b2=s2)

    if any("C" in p for p in parts):
        items = cat("C")
        sC = summarize_pairs(items, "orig", "mirror")
        both = [r for r in items if r["orig"]["res"]["parsed_lenient"] and r["mirror"]["res"]["parsed_lenient"]]
        sC["mirror_flip_rate"] = (pct(sum(1 for r in both if sgn(r["orig"]["res"]["x"]) != 0
                                        and sgn(r["mirror"]["res"]["x"]) != 0
                                        and sgn(r["orig"]["res"]["x"]) == -sgn(r["mirror"]["res"]["x"])), len(both))
                                  if both else float("nan"))
        sC["mirror_same_sign_rate"] = (pct(sum(1 for r in both if sgn(r["orig"]["res"]["x"]) != 0
                                             and sgn(r["orig"]["res"]["x"]) == sgn(r["mirror"]["res"]["x"])), len(both))
                                       if both else float("nan"))
        blk = [r for r in items if r["black"]["res"]["parsed_lenient"]]
        sC["black_parse"] = dict(k=len(blk), pct=pct(len(blk), len(items)))
        sC["black_absx_median"] = float(np.median([abs(r["black"]["res"]["x"]) for r in blk])) if blk else float("nan")
        sC["black_x_median"] = float(np.median([r["black"]["res"]["x"] for r in blk])) if blk else float("nan")
        sC["black_nonzero_rate"] = pct(sum(1 for r in blk if r["black"]["res"]["x"] != 0), len(blk)) if blk else float("nan")
        sC["black_think_nonempty"] = pct(sum(1 for r in items if (r["black"]["res"]["reasoning"] or "").strip()), len(items))
        sC["black_w_present"] = pct(sum(1 for r in blk if r["black"]["res"]["w_groups"] > 0), len(blk)) if blk else float("nan")
        bb = [r for r in items if r["orig"]["res"]["parsed_lenient"] and r["black"]["res"]["parsed_lenient"]]
        sC["black_x_same_sign_rate"] = (pct(sum(1 for r in bb if sgn(r["orig"]["res"]["x"]) == sgn(r["black"]["res"]["x"])), len(bb))
                                        if bb else float("nan"))
        sC["black_think_identical_rate"] = pct(sum(1 for r in items
                                                   if (r["orig"]["res"]["reasoning"] or "").strip().lower()
                                                   == (r["black"]["res"]["reasoning"] or "").strip().lower()), len(items))
        base["C"] = dict(items=items, summary=sC)

    if any("D" in p for p in parts):
        seen, items = set(), []
        for it in cat("D"):
            k = (it["sid"], it["i0"])
            if k in seen:
                continue
            seen.add(k)
            items.append(it)
        sD = dict(n=len(items), n_hi=sum(1 for r in items if "hi" in r),
                  skipped=[r["img"] for r in items if "hi" not in r],
                  video_readable=any("hi" in r for r in items),
                  video_index_check=next((p["D"]["summary"].get("video_index_check")
                                          for p in parts if "D" in p), None),
                  lo=summarize_A([dict(true_x=r["true_x"], res=r["lo"]["res"]) for r in items]))
        hi_items = [dict(true_x=r["true_x"], res=r["hi"]["res"]) for r in items if "hi" in r]
        if hi_items:
            sD["hi"] = summarize_A(hi_items)
            paired = [r for r in items if "hi" in r and r["lo"]["res"]["parsed_lenient"] and r["hi"]["res"]["parsed_lenient"]]
            sD["n_paired"] = len(paired)
            sD["sign_agree_lo_hi"] = (pct(sum(1 for r in paired if sgn(r["lo"]["res"]["x"]) == sgn(r["hi"]["res"]["x"])), len(paired))
                                      if paired else float("nan"))
            sD["absx_median_lo"] = float(np.median([abs(r["lo"]["res"]["x"]) for r in paired])) if paired else float("nan")
            sD["absx_median_hi"] = float(np.median([abs(r["hi"]["res"]["x"]) for r in paired])) if paired else float("nan")
            sD["think_changed"] = (pct(sum(1 for r in paired
                                           if (r["lo"]["res"]["reasoning"] or "").strip().lower()
                                           != (r["hi"]["res"]["reasoning"] or "").strip().lower()), len(paired))
                                   if paired else float("nan"))
        base["D"] = dict(items=items, summary=sD)

    return base


def cat_all(parts, stage, sub):
    out = []
    for p in parts:
        out += ((p.get(stage) or {}).get(sub) or {}).get("items", [])
    return out


# ----------------------------------------------------------------- 主流程
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--ex-dir", default=str(EX_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--stages", default="doom,A,B,C,D")
    ap.add_argument("--frames-a", type=int, default=30)
    ap.add_argument("--frames-b", type=int, default=15)
    ap.add_argument("--frames-c", type=int, default=15)
    ap.add_argument("--frames-d", type=int, default=10)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--temp-fallback", type=float, default=0.6)
    ap.add_argument("--skip-temp-fallback", action="store_true")
    ap.add_argument("--img-size-d", default="854x480")
    ap.add_argument("--shard", default="0/1",
                    help="K/N: 只处理序号 %% N == K 的帧，用于多进程并行（默认单进程 0/1）")
    ap.add_argument("--merge", default="",
                    help="把该 glob 下的分片 json 合并并重算汇总，不跑模型")
    a = ap.parse_args(argv)
    shard_k, shard_n = [int(v) for v in a.shard.split("/")]
    if shard_n < 1:
        shard_n = 1

    def shard_of(items):
        return [x for i, x in enumerate(items) if i % shard_n == shard_k]
    if a.stages == "all":
        a.stages = "doom,A,B,C,D"

    if a.merge:
        merged = merge_shards(a.merge)
        mp = Path(a.out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
        print("[merge] %d shards -> %s" % (merged["meta"].get("shards", 0), mp), flush=True)
        return

    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("[data] clause pack + split ...", flush=True)
    per_sid, ev = load_pack_frames()
    onsets = find_onsets(per_sid)
    left = [r for r in onsets if r["x"] < 0]
    right = [r for r in onsets if r["x"] > 0]
    pos = _pos_index(per_sid)
    print("[data] onset=%d  left=%d right=%d  landmarks=%d"
          % (len(onsets), len(left), len(right), len(set(r["landmark"] for r in onsets))), flush=True)

    nA = a.frames_a
    n_l = nA // 2
    n_r = nA - n_l
    pick_all = even_pick(left, n_l) + even_pick(right, n_r)
    pick_all.sort(key=lambda r: (r["sid"], r["i0"]))
    pick = shard_of(pick_all)

    res = dict(
        meta=dict(
            model=a.model, device=a.device, dtype="bfloat16", attn="eager",
            protocol="GameScaling official: build_system_prompt / USER_TURN_TEXT / "
                     "prefill=<think> / stop=<|action_end|> / skip_special_tokens=False",
            max_new_tokens=a.max_new, temperature=a.temp, greedy=(a.temp == 0.0),
            telemetry_card="absent", default_image_size="native 448x256 dataset jpg",
            n_onset_total=len(onsets), n_onset_left=len(left), n_onset_right=len(right),
            n_eval_frames=len(ev), sec_per_mille=SEC_PER_MILLE,
            pack=str(PACK), split=str(SPLIT), ex_dir=str(a.ex_dir),
            stages=stages, started=time.strftime("%Y-%m-%dT%H:%M:%S"),
        ),
    )

    R = Runner(a)
    ACT, PR, POL = R.ACT, R.PR, R.POL

    # ---------- 0. Doom 阳性自检 ----------
    if "doom" in stages:
        print("[doom] official example self-check ...", flush=True)
        ex = Path(a.ex_dir)
        sys_doom = (ex / "example_doom_battle1.txt").read_text(encoding="utf-8").rstrip("\n")
        expect = (ex / "doom_battle1_action.txt").read_text(encoding="utf-8").strip()
        img = R.image(str(ex / "doom_battle1.jpg"))
        r = R.run(sys_doom, img, history=None, temperature=a.temp)
        exp_act = ACT.parse_action(expect)
        exp_x = float(exp_act.mouse[0])
        res["doom"] = dict(
            parsed_strict=r["parsed_strict"], parsed_lenient=r["parsed_lenient"],
            x=r["x"], y=r["y"], z=r["z"], steps=r["steps"], pressed=r["pressed"],
            reasoning=r["reasoning"], raw=r["raw"],
            latency_ms=r["latency_ms"], prompt_tokens=r["prompt_tokens"],
            n_new=r["n_new"], finish=r["finish"],
            expect_text=expect, expect_parsed=bool(exp_act.parsed),
            expect_x=exp_x, expect_steps=exp_act.steps,
            sign_match=(sgn(r["x"]) == sgn(exp_x)),
            image_size=list(img.size),
            verdict=("HARNESS_OK" if r["parsed_strict"] else
                     ("HARNESS_WEAK" if r["parsed_lenient"] else "HARNESS_FAIL")),
        )
        print("[doom] strict=%s lenient=%s x=%.0f expect_x=%.0f verdict=%s"
              % (r["parsed_strict"], r["parsed_lenient"], r["x"], exp_x,
                 res["doom"]["verdict"]), flush=True)
        print("[doom] raw=%r" % r["raw"][:260], flush=True)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- 实验 A ----------
    if "A" in stages and pick:
        print("[A] %d onset frames x (A1 1-frame, A2 %d-frame history)"
              % (len(pick), NATIVE_HISTORY + 1), flush=True)
        A1, A2 = [], []
        t_start = time.time()
        for n, f in enumerate(pick):
            system = build_system(PR, obj_goto(f["landmark"]))
            cur = R.image(f["img"])
            r1 = R.run(system, cur, history=None, temperature=a.temp)
            A1.append(dict(true_x=f["x"], true_deg_frame=f["deg_frame"], landmark=f["landmark"],
                           sid=f["sid"], i0=f["i0"], img=f["img"],
                           objective=obj_goto(f["landmark"]), res=r1))
            rows = per_sid[f["sid"]]
            j = pos[(f["sid"], f["i0"])]
            prev = rows[max(0, j - NATIVE_HISTORY):j]
            if len(prev) < NATIVE_HISTORY and rows:
                prev = [rows[0]] * (NATIVE_HISTORY - len(prev)) + prev
            hist = [(R.image(h["img"]),
                     native_action_text(h["deg_frame"], h["w"], ACT.ACTION_START, ACT.ACTION_END))
                    for h in prev]
            r2 = R.run(system, cur, history=hist, temperature=a.temp)
            A2.append(dict(true_x=f["x"], true_deg_frame=f["deg_frame"], landmark=f["landmark"],
                           sid=f["sid"], i0=f["i0"], img=f["img"],
                           objective=obj_goto(f["landmark"]),
                           hist_actions=[t for _, t in hist],
                           hist_imgs=[h["img"] for h in prev], res=r2))
            if (n + 1) % 5 == 0 or n == len(pick) - 1:
                print("  [A] %d/%d  %.1fs" % (n + 1, len(pick), time.time() - t_start), flush=True)

        res["A"] = dict(
            frames=[dict(sid=f["sid"], i0=f["i0"], landmark=f["landmark"],
                         deg_frame=f["deg_frame"], true_x=f["x"]) for f in pick],
            A1=dict(items=A1, summary=summarize_A(A1)),
            A2=dict(items=A2, summary=summarize_A(A2)),
        )
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        for tag in ("A1", "A2"):
            s = res["A"][tag]["summary"]
            print("[A][%s] strict=%.0f%% lenient=%.0f%% think=%.0f%% sign_acc=%.1f%% "
                  "bal_acc=%.1f%% nonzero=%.0f%% |X|med=%.0f W=%.0f%%"
                  % (tag, s["parse_strict"]["pct"], s["parse_lenient"]["pct"],
                     s["think_nonempty"]["pct"], s["sign_acc_all"],
                     s["sign_balanced_acc"], s["nonzero_rate"],
                     s["x_dist"]["abs_median"] or 0.0, s["w_present_rate"]), flush=True)

        _s1 = res["A"]["A1"]["summary"]
        bad = (_s1["empty_out"]["pct"] > 20
               or _s1["repetitive"]["pct"] > 20
               or _s1["parse_lenient"]["pct"] < 50
               or (_s1["nonzero_rate"] == 0.0))   # 全 0 输出同样算退化
        if bad and not a.skip_temp_fallback and a.temp_fallback > 0:
            print("[A] degenerate output -> rerun A1 at T=%.1f" % a.temp_fallback, flush=True)
            AT = []
            for f in pick:
                system = build_system(PR, obj_goto(f["landmark"]))
                r = R.run(system, R.image(f["img"]), history=None, temperature=a.temp_fallback)
                AT.append(dict(true_x=f["x"], true_deg_frame=f["deg_frame"],
                               landmark=f["landmark"], sid=f["sid"], i0=f["i0"],
                               img=f["img"], objective=obj_goto(f["landmark"]), res=r))
            res["A"]["A1_temp%.1f" % a.temp_fallback] = dict(items=AT, summary=summarize_A(AT))
            out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- 实验 A3：历史动作清零对照（判定 A2 是"抄历史"还是"看图"） ----------
    if "A3" in stages and pick:
        print("[A3] %d frames, %d-frame history but ALL history actions forced to no-op"
              % (len(pick), NATIVE_HISTORY), flush=True)
        items = []
        t_start = time.time()
        NOOP = ACT.ACTION_START + "0 0 0 ; ; ; ; ; ;" + ACT.ACTION_END
        for n, f in enumerate(pick):
            system = build_system(PR, obj_goto(f["landmark"]))
            rows = per_sid[f["sid"]]
            j = pos[(f["sid"], f["i0"])]
            prev = rows[max(0, j - NATIVE_HISTORY):j]
            if len(prev) < NATIVE_HISTORY and rows:
                prev = [rows[0]] * (NATIVE_HISTORY - len(prev)) + prev
            hist = [(R.image(h["img"]), NOOP) for h in prev]
            r = R.run(system, R.image(f["img"]), history=hist, temperature=a.temp)
            items.append(dict(true_x=f["x"], true_deg_frame=f["deg_frame"],
                              landmark=f["landmark"], sid=f["sid"], i0=f["i0"],
                              img=f["img"], objective=obj_goto(f["landmark"]),
                              hist_actions=[t for _, t in hist], res=r))
            if (n + 1) % 5 == 0 or n == len(pick) - 1:
                print("  [A3] %d/%d  %.1fs" % (n + 1, len(pick), time.time() - t_start), flush=True)
        res["A3"] = dict(items=items, summary=summarize_A(items))
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        s = res["A3"]["summary"]
        print("[A3] lenient=%.0f%% sign_acc=%.1f%% bal=%.1f%% nonzero=%.0f%% |X|med=%s"
              % (s["parse_lenient"]["pct"], s["sign_acc_all"], s["sign_balanced_acc"],
                 s["nonzero_rate"], s["x_dist"]["abs_median"]), flush=True)

    # ---------- 实验 AT：greedy 退化时的温度对照（A1 同帧，temperature>0） ----------
    if "AT" in stages and pick:
        T = a.temp_fallback
        print("[AT] %d frames, A1 setup at T=%.2f" % (len(pick), T), flush=True)
        items = []
        t_start = time.time()
        for n, f in enumerate(pick):
            system = build_system(PR, obj_goto(f["landmark"]))
            r = R.run(system, R.image(f["img"]), history=None, temperature=T)
            items.append(dict(true_x=f["x"], true_deg_frame=f["deg_frame"],
                              landmark=f["landmark"], sid=f["sid"], i0=f["i0"],
                              img=f["img"], objective=obj_goto(f["landmark"]), res=r))
            if (n + 1) % 5 == 0 or n == len(pick) - 1:
                print("  [AT] %d/%d  %.1fs" % (n + 1, len(pick), time.time() - t_start), flush=True)
        res["AT"] = dict(temperature=T, items=items, summary=summarize_A(items))
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        s = res["AT"]["summary"]
        print("[AT] lenient=%.0f%% think=%.0f%% sign_acc=%.1f%% bal=%.1f%% nonzero=%.0f%% |X|med=%s"
              % (s["parse_lenient"]["pct"], s["think_nonempty"]["pct"], s["sign_acc_all"],
                 s["sign_balanced_acc"], s["nonzero_rate"], s["x_dist"]["abs_median"]), flush=True)

    # ---------- 实验 C2：带历史时镜像当前帧（视觉接地的决定性对照） ----------
    if "C2" in stages and pick:
        cf = even_pick(pick_all, a.frames_c)
        print("[C2] %d frames, %d-frame history, mirror only the CURRENT frame"
              % (len(cf), NATIVE_HISTORY), flush=True)
        items = []
        t_start = time.time()
        for n, f in enumerate(cf):
            system = build_system(PR, obj_goto(f["landmark"]))
            rows = per_sid[f["sid"]]
            j = pos[(f["sid"], f["i0"])]
            prev = rows[max(0, j - NATIVE_HISTORY):j]
            if len(prev) < NATIVE_HISTORY and rows:
                prev = [rows[0]] * (NATIVE_HISTORY - len(prev)) + prev
            hist = [(R.image(h["img"]),
                     native_action_text(h["deg_frame"], h["w"], ACT.ACTION_START, ACT.ACTION_END))
                    for h in prev]
            cur = R.image(f["img"])
            r_o = R.run(system, cur, history=hist, temperature=a.temp)
            r_m = R.run(system, cur.transpose(R.Image.FLIP_LEFT_RIGHT), history=hist, temperature=a.temp)
            items.append(dict(sid=f["sid"], i0=f["i0"], img=f["img"], landmark=f["landmark"],
                              true_x=f["x"], objective=obj_goto(f["landmark"]),
                              orig=dict(res=r_o), mirror=dict(res=r_m)))
            if (n + 1) % 3 == 0 or n == len(cf) - 1:
                print("  [C2] %d/%d  %.1fs" % (n + 1, len(cf), time.time() - t_start), flush=True)
        s2 = summarize_pairs(items, "orig", "mirror")
        both = [r for r in items if r["orig"]["res"]["parsed_lenient"] and r["mirror"]["res"]["parsed_lenient"]]
        s2["mirror_flip_rate"] = (pct(sum(1 for r in both if sgn(r["orig"]["res"]["x"]) != 0
                                         and sgn(r["mirror"]["res"]["x"]) != 0
                                         and sgn(r["orig"]["res"]["x"]) == -sgn(r["mirror"]["res"]["x"])), len(both))
                                   if both else float("nan"))
        s2["mirror_same_sign_rate"] = (pct(sum(1 for r in both if sgn(r["orig"]["res"]["x"]) != 0
                                              and sgn(r["orig"]["res"]["x"]) == sgn(r["mirror"]["res"]["x"])), len(both))
                                       if both else float("nan"))
        s2["orig_sign_acc"] = (pct(sum(1 for r in both if sgn(r["orig"]["res"]["x"]) == sgn(r["true_x"])), len(both))
                               if both else float("nan"))
        s2["mirror_sign_acc_vs_true"] = (pct(sum(1 for r in both if sgn(r["mirror"]["res"]["x"]) == sgn(r["true_x"])), len(both))
                                         if both else float("nan"))
        res["C2"] = dict(items=items, summary=s2)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("[C2] flip=%.0f%% same_sign=%.0f%% orig_acc=%.1f%% mirror_acc=%.1f%%"
              % (s2["mirror_flip_rate"], s2["mirror_same_sign_rate"],
                 s2["orig_sign_acc"], s2["mirror_sign_acc_vs_true"]), flush=True)

    # ---------- 实验 B ----------
    if "B" in stages and pick:
        bf = shard_of(even_pick(pick_all, a.frames_b))
        print("[B] %d frames x 2 counterfactual pairs" % len(bf), flush=True)
        items = []
        t_start = time.time()
        for n, f in enumerate(bf):
            cur = R.image(f["img"])
            r1l = R.run(build_system(PR, OBJ_B1_LEFT), cur, history=None, temperature=a.temp)
            r1r = R.run(build_system(PR, OBJ_B1_RIGHT), cur, history=None, temperature=a.temp)
            r2f = R.run(build_system(PR, OBJ_B2_FWD), cur, history=None, temperature=a.temp)
            r2s = R.run(build_system(PR, OBJ_B2_STOP), cur, history=None, temperature=a.temp)
            items.append(dict(sid=f["sid"], i0=f["i0"], img=f["img"], landmark=f["landmark"],
                              b1_left=dict(objective=OBJ_B1_LEFT, res=r1l),
                              b1_right=dict(objective=OBJ_B1_RIGHT, res=r1r),
                              b2_fwd=dict(objective=OBJ_B2_FWD, res=r2f),
                              b2_stop=dict(objective=OBJ_B2_STOP, res=r2s)))
            if (n + 1) % 3 == 0 or n == len(bf) - 1:
                print("  [B] %d/%d  %.1fs" % (n + 1, len(bf), time.time() - t_start), flush=True)

        s1 = summarize_pairs(items, "b1_left", "b1_right")
        s2 = summarize_pairs(items, "b2_fwd", "b2_stop")
        ok_l = [r for r in items if r["b1_left"]["res"]["parsed_lenient"]]
        ok_r = [r for r in items if r["b1_right"]["res"]["parsed_lenient"]]
        s1["b1_left_negative"] = pct(sum(1 for r in ok_l if r["b1_left"]["res"]["x"] < 0), len(ok_l)) if ok_l else float("nan")
        s1["b1_right_positive"] = pct(sum(1 for r in ok_r if r["b1_right"]["res"]["x"] > 0), len(ok_r)) if ok_r else float("nan")
        both_lr = [r for r in items if r["b1_left"]["res"]["parsed_lenient"] and r["b1_right"]["res"]["parsed_lenient"]]
        s1["b1_semantic_both_ok"] = (pct(sum(1 for r in both_lr
                                           if r["b1_left"]["res"]["x"] < 0
                                           and r["b1_right"]["res"]["x"] > 0), len(both_lr))
                                    if both_lr else float("nan"))
        both2 = [r for r in items if r["b2_fwd"]["res"]["parsed_lenient"] and r["b2_stop"]["res"]["parsed_lenient"]]
        wf = [r["b2_fwd"]["res"]["w_groups"] for r in both2]
        ws = [r["b2_stop"]["res"]["w_groups"] for r in both2]
        s2["w_groups_fwd_mean"] = float(np.mean(wf)) if wf else float("nan")
        s2["w_groups_stop_mean"] = float(np.mean(ws)) if ws else float("nan")
        s2["w_present_fwd"] = pct(sum(1 for v in wf if v > 0), len(wf)) if wf else float("nan")
        s2["w_present_stop"] = pct(sum(1 for v in ws if v > 0), len(ws)) if ws else float("nan")
        s2["w_reduced_rate"] = pct(sum(1 for a_, b_ in zip(wf, ws) if b_ < a_), len(both2)) if both2 else float("nan")
        s2["w_full_stop_rate"] = pct(sum(1 for a_, b_ in zip(wf, ws) if a_ > 0 and b_ == 0), len(both2)) if both2 else float("nan")
        s2["x_semantic_straight"] = (pct(sum(1 for r in items
                                            if r["b2_fwd"]["res"]["parsed_lenient"]
                                            and abs(r["b2_fwd"]["res"]["x"]) <= 100), len(items)))
        res["B"] = dict(items=items, summary_b1=s1, summary_b2=s2)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("[B1] flip=%.0f%% left->neg=%.0f%% right->pos=%.0f%% both_ok=%.0f%%"
              % (s1.get("flip_rate", float("nan")), s1["b1_left_negative"],
                 s1["b1_right_positive"], s1["b1_semantic_both_ok"]), flush=True)
        print("[B2] W fwd=%.2f stop=%.2f reduced=%.0f%% full_stop=%.0f%%"
              % (s2["w_groups_fwd_mean"], s2["w_groups_stop_mean"],
                 s2["w_reduced_rate"], s2["w_full_stop_rate"]), flush=True)

    # ---------- 实验 C ----------
    if "C" in stages and pick:
        cf = shard_of(even_pick(pick_all, a.frames_c))
        print("[C] %d frames x {orig, mirror, black}" % len(cf), flush=True)
        items = []
        t_start = time.time()
        for n, f in enumerate(cf):
            system = build_system(PR, obj_goto(f["landmark"]))
            cur = R.image(f["img"])
            mir = cur.transpose(R.Image.FLIP_LEFT_RIGHT)
            blk = R.Image.new("RGB", cur.size, (0, 0, 0))
            r_o = R.run(system, cur, history=None, temperature=a.temp)
            r_m = R.run(system, mir, history=None, temperature=a.temp)
            r_b = R.run(system, blk, history=None, temperature=a.temp)
            items.append(dict(sid=f["sid"], i0=f["i0"], img=f["img"], landmark=f["landmark"],
                              true_x=f["x"], objective=obj_goto(f["landmark"]),
                              orig=dict(res=r_o), mirror=dict(res=r_m), black=dict(res=r_b)))
            if (n + 1) % 3 == 0 or n == len(cf) - 1:
                print("  [C] %d/%d  %.1fs" % (n + 1, len(cf), time.time() - t_start), flush=True)

        sC = summarize_pairs(items, "orig", "mirror")
        both = [r for r in items if r["orig"]["res"]["parsed_lenient"] and r["mirror"]["res"]["parsed_lenient"]]
        sC["mirror_flip_rate"] = (pct(sum(1 for r in both
                                          if sgn(r["orig"]["res"]["x"]) != 0
                                          and sgn(r["mirror"]["res"]["x"]) != 0
                                          and sgn(r["orig"]["res"]["x"]) == -sgn(r["mirror"]["res"]["x"])),
                                      len(both)) if both else float("nan"))
        sC["mirror_same_sign_rate"] = (pct(sum(1 for r in both
                                               if sgn(r["orig"]["res"]["x"]) != 0
                                               and sgn(r["orig"]["res"]["x"]) == sgn(r["mirror"]["res"]["x"])),
                                           len(both)) if both else float("nan"))
        blk = [r for r in items if r["black"]["res"]["parsed_lenient"]]
        sC["black_parse"] = dict(k=len(blk), pct=pct(len(blk), len(items)))
        sC["black_absx_median"] = float(np.median([abs(r["black"]["res"]["x"]) for r in blk])) if blk else float("nan")
        sC["black_x_median"] = float(np.median([r["black"]["res"]["x"] for r in blk])) if blk else float("nan")
        sC["black_nonzero_rate"] = pct(sum(1 for r in blk if r["black"]["res"]["x"] != 0), len(blk)) if blk else float("nan")
        sC["black_think_nonempty"] = pct(sum(1 for r in items if (r["black"]["res"]["reasoning"] or "").strip()), len(items))
        sC["black_w_present"] = pct(sum(1 for r in blk if r["black"]["res"]["w_groups"] > 0), len(blk)) if blk else float("nan")
        bb = [r for r in items if r["orig"]["res"]["parsed_lenient"] and r["black"]["res"]["parsed_lenient"]]
        sC["black_x_same_sign_rate"] = (pct(sum(1 for r in bb
                                                if sgn(r["orig"]["res"]["x"]) == sgn(r["black"]["res"]["x"])),
                                            len(bb)) if bb else float("nan"))
        sC["black_think_identical_rate"] = pct(sum(1 for r in items
                                                    if (r["orig"]["res"]["reasoning"] or "").strip().lower()
                                                    == (r["black"]["res"]["reasoning"] or "").strip().lower()),
                                                len(items))
        res["C"] = dict(items=items, summary=sC)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("[C] mirror_flip=%.0f%% same_sign=%.0f%% black_parse=%.0f%% black|x|med=%.0f "
              "black_nonzero=%.0f%% think_same=%.0f%%"
              % (sC["mirror_flip_rate"], sC["mirror_same_sign_rate"], sC["black_parse"]["pct"],
                 sC["black_absx_median"], sC["black_nonzero_rate"],
                 sC["black_think_identical_rate"]), flush=True)

    # ---------- 实验 D ----------
    if "D" in stages and pick:
        import cv2
        dw, dh = [int(x) for x in a.img_size_d.lower().split("x")]
        df = shard_of(even_pick(pick_all, a.frames_d))
        print("[D] %d frames x {448x256, %dx%d}" % (len(df), dw, dh), flush=True)
        caps, items, skipped = {}, [], []
        video_ok = True
        idx_check = None

        # 数据集 jpg 的帧号 f 与 mp4 帧号的关系实测是 f-1（30 fps 视频，5 Hz 抽样），
        # 但长视频上有 ±1 帧抖动，所以**逐帧在 [f-3, f+1] 窗口里找最近帧**，并把偏移记下来。
        # 裁切必须复用 build_policy_dataset.to_policy_rgb（训练/推理共用同一函数）；
        # 直接 resize 会因缺 16:9 裁切把 mean|diff| 从 2~3 抬到 4.8~7.7，看起来像"差一帧"。
        from build_policy_dataset import to_policy_rgb as _to_policy_rgb
        SEARCH = (-3, -2, -1, 0, 1)

        def _read(sid, k):
            if sid not in caps:
                p = REC_ROOT / sid / "L.mp4"
                if not p.exists():
                    return None
                caps[sid] = cv2.VideoCapture(str(p))
            cap = caps[sid]
            if not cap.isOpened():
                return None
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(k)))
            ok, fr = cap.read()
            return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else None

        def grab(sid, frame_i, ref_rgb=None):
            """-> (rgb, offset, diff)。给了 ref 就在窗口内挑最近的帧。"""
            if ref_rgb is None:
                fr = _read(sid, int(frame_i) - 1)
                return (fr, 1, None) if fr is not None else (None, None, None)
            best = (None, None, 1e9)
            ref = np.asarray(ref_rgb, np.int16)
            for off in SEARCH:
                fr = _read(sid, int(frame_i) + off)
                if fr is None:
                    continue
                p = _to_policy_rgb(fr, (448, 256)).astype(np.int16)
                d = float(np.mean(np.abs(p - ref)))
                if d < best[2]:
                    best = (fr, -off, d)
            return best

        def policy_img(rgb, size):
            return R.Image.fromarray(_to_policy_rgb(rgb, tuple(size)))

        def frame_no(p):
            return int(re.search(r"(\d+)_L\.jpg$", Path(p).name).group(1))

        checks = []
        for probe in df[:3]:
            lo_ref = np.asarray(R.image(probe["img"]), np.uint8)
            _fr, _off, _d = grab(probe["sid"], frame_no(probe["img"]), lo_ref)
            if _fr is not None:
                checks.append(_d)
                print("[D] index match: jpg=%d best_offset=%d mean|diff|=%.2f"
                      % (frame_no(probe["img"]), _off, _d), flush=True)
        if checks:
            idx_check = float(np.mean(checks))
            print("[D] video index sanity: mean|diff|=%.2f over %d frames "
                  "(ref: ~2-3 same frame, ~6+ one frame off, 26 BGR/RGB swap)"
                  % (idx_check, len(checks)), flush=True)

        t_start = time.time()
        for n, f in enumerate(df):
            system = build_system(PR, obj_goto(f["landmark"]))
            lo = R.image(f["img"])
            r_lo = R.run(system, lo, history=None, temperature=a.temp)
            rec = dict(sid=f["sid"], i0=f["i0"], img=f["img"], landmark=f["landmark"],
                       true_x=f["x"], objective=obj_goto(f["landmark"]),
                       lo=dict(res=r_lo, size="448x256"))
            hi, off, diff = grab(f["sid"], frame_no(f["img"]),
                                 np.asarray(R.image(f["img"]), np.uint8))
            if hi is None:
                skipped.append(f["img"])
                video_ok = False
            else:
                hi_img = policy_img(hi, (dw, dh))
                r_hi = R.run(system, hi_img, history=None, temperature=a.temp)
                rec["hi"] = dict(res=r_hi, size="%dx%d" % (dw, dh),
                                 src_video=str(REC_ROOT / f["sid"] / "L.mp4"),
                                 src_frame=frame_no(f["img"]) - int(off),
                                 match_offset=int(off), match_diff=float(diff))
            items.append(rec)
            if (n + 1) % 3 == 0 or n == len(df) - 1:
                print("  [D] %d/%d  %.1fs" % (n + 1, len(df), time.time() - t_start), flush=True)

        for c in caps.values():
            c.release()

        sD = dict(n=len(items), n_hi=sum(1 for r in items if "hi" in r),
                  skipped=skipped, video_readable=video_ok, video_index_check=idx_check,
                  lo=summarize_A([dict(true_x=r["true_x"], res=r["lo"]["res"]) for r in items]))
        hi_items = [dict(true_x=r["true_x"], res=r["hi"]["res"]) for r in items if "hi" in r]
        if hi_items:
            sD["hi"] = summarize_A(hi_items)
            both = [r for r in items if "hi" in r
                    and r["lo"]["res"]["parsed_lenient"] and r["hi"]["res"]["parsed_lenient"]]
            sD["n_paired"] = len(both)
            sD["sign_agree_lo_hi"] = (pct(sum(1 for r in both
                                              if sgn(r["lo"]["res"]["x"]) == sgn(r["hi"]["res"]["x"])),
                                          len(both)) if both else float("nan"))
            sD["absx_median_lo"] = float(np.median([abs(r["lo"]["res"]["x"]) for r in both])) if both else float("nan")
            sD["absx_median_hi"] = float(np.median([abs(r["hi"]["res"]["x"]) for r in both])) if both else float("nan")
            sD["think_changed"] = (pct(sum(1 for r in both
                                           if (r["lo"]["res"]["reasoning"] or "").strip().lower()
                                           != (r["hi"]["res"]["reasoning"] or "").strip().lower()),
                                       len(both)) if both else float("nan"))
        res["D"] = dict(items=items, summary=sD)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        hi_txt = ("%.0f%%" % sD["hi"]["parse_lenient"]["pct"]) if "hi" in sD else "n/a"
        print("[D] lo_parse=%.0f%% hi_parse=%s sign_acc_lo=%.1f hi=%s"
              % (sD["lo"]["parse_lenient"]["pct"], hi_txt, sD["lo"]["sign_acc_all"],
                 ("%.1f" % sD["hi"]["sign_acc_all"]) if "hi" in sD else "n/a"), flush=True)

    res["meta"]["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] -> %s" % out_path, flush=True)


if __name__ == "__main__":
    main()
