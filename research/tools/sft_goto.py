# -*- coding: utf-8 -*-
"""把 GOTO 子句标注接进训练样本（2026-11-27）。

数据来源：.tmp/_clause_pack/answer_key_final.json
  每段含 clauses[{kind, t0, t1, i0, i1, imgs, X, W, intent}]
  target_landmark（纯地标名）+ goal_variants（多种说法）

作用：
  1. 给每个样本挂 sample["goal"]   —— 卡片字段，从 goal_variants 随机选
  2. 给每个样本挂 sample["think"]  —— thinking 目标文本（子句 intent）
  3. explore 样本挂 goal="explore"，think=None

设计要点（2026-11-27）：
  - goal 每次取变体随机一条（同一段内固定，用 (sid,t) 哈希保证可复现）
  - 变体含「只给目标名」档，模拟高层 LLM 说话简略
  - explore 也是合法 goal（运行时最少也有 explore），不留「无 goal」样本
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

DEFAULT_PACK = r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_clause_pack\answer_key_final.json"

FALLBACK = {
    "forward": ["walking forward", "moving straight ahead", "continuing forward"],
    "left": ["turning left", "steering left"],
    "right": ["turning right", "steering right"],
    "turn_in_place": ["looking around", "turning in place", "sweeping the view"],
    "pause": ["standing still", "holding position", "paused"],
}


def _norm(p) -> str:
    return str(p).replace("\\", "/").lower()


def load_pack(path: str | None = None) -> dict:
    """-> {img_path_lower: dict(goal_variants=, think=, kind=, seg=)}"""
    p = Path(path or DEFAULT_PACK)
    if not p.exists():
        raise FileNotFoundError("GOTO pack 不存在: %s" % p)
    key = json.loads(p.read_text(encoding="utf-8"))

    out = {}
    for seg in key:
        gv = seg.get("goal_variants")
        if not gv:
            continue
        for c in seg.get("clauses", []):
            it = (c.get("intent") or "").strip()
            if it:
                think = it
            else:
                kd = c.get("kind", "pause")
                h = int(hashlib.md5(("%s|%s" % (seg.get("file"), c.get("i0"))).encode()).hexdigest()[:8], 16)
                think = FALLBACK.get(kd, FALLBACK["pause"])[h % len(FALLBACK.get(kd, FALLBACK["pause"]))]
            for img in c.get("imgs", []):
                out[_norm(img)] = dict(goal_variants=gv, think=think,
                                       kind=c.get("kind"), seg=seg.get("file"))
    return out


def _pick_goal(variants, seg, epoch: int = 0) -> str:
    """**同一段内固定**选一个变体，每个 epoch 重抽一次。

    2026-11-27 改：原按 (sid, t) 哈希 -> 同一段内每帧可能不同，不符合运行时
    （LLM 一次只给一句 goal）。改按 (goto_seg, epoch)：
      - 段内所有帧用同一句 -> 与运行时一致
      - epoch 之间重抽 -> 整体能见到更多说法
    """
    h = int(hashlib.md5(("%s|e%d|goal" % (seg, int(epoch))).encode()).hexdigest()[:8], 16)
    return variants[h % len(variants)]


def attach_goto(samples, pack_path: str | None = None, verbose: bool = True,
                epoch: int = 0) -> dict:
    """就地给 samples 挂 goal / think。

    - GOTO 帧：goal = 该段变体（段内一致，epoch 间重抽），think = 子句 intent
    - 其余帧：goal = "explore"，think = None（动作先验）

    `epoch` 只影响变体选择；训练时每个 epoch 重跑一次即可见到更多说法。
    """
    pack = load_pack(pack_path)
    n_goto = 0
    n_explore = 0

    for s in samples:
        v = pack.get(_norm(s.get("img")))
        if v is not None:
            s["goal"] = _pick_goal(v["goal_variants"], v["seg"], epoch)
            s["think"] = v["think"]
            s["clause_kind"] = v["kind"]
            s["goto_seg"] = v["seg"]
            s["is_goto"] = True
            n_goto += 1
        else:
            s["goal"] = "explore"
            s["think"] = None
            s["clause_kind"] = "explore"
            s["is_goto"] = False
            n_explore += 1

    st = dict(pack_size=len(pack), goto=n_goto, explore=n_explore, total=len(samples))
    if verbose:
        print("[goto] pack=%d  goto=%d  explore=%d  (%.1f%% 有具体目标)"
              % (len(pack), n_goto, n_explore, 100.0 * n_goto / max(len(samples), 1)), flush=True)
    return st
