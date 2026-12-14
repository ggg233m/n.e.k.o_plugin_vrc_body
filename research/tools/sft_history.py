# -*- coding: utf-8 -*-
"""为样本挂上 5 帧历史（图 + 动作文本）（2026-11-22）。

数据集 dt 严格 0.2 s 且单调（实测 10 个会话全部如此），
所以「同一 sid 内前 k 个样本」就是 t-0.2k 的历史帧。

注意：会话开头的样本没有足够历史，用**最近的可用帧**填补（不足 5 帧时重复最早的）。
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

import action_text as AT


def attach_history(samples, n_history: int = 5):
    """就地给每个 sample 加 sample["hist"] = [{img, act_text, body, body_omega}, ...]。

    返回统计 dict。
    """
    by = defaultdict(list)
    for i, s in enumerate(samples):
        by[s["sid"]].append(i)

    n_pad = 0
    for sid, idxs in by.items():
        idxs.sort(key=lambda i: float(samples[i]["t"]))
        pos = {i: k for k, i in enumerate(idxs)}
        for i in idxs:
            k = pos[i]
            lo = max(0, k - n_history)
            prev = idxs[lo:k]
            if len(prev) < n_history:
                n_pad += 1
                # 不足则用最早的可用帧填充到 n_history
                pad = (idxs[0],) * (n_history - len(prev))
                prev = list(pad) + prev
            hist = []
            for j in prev:
                h = samples[j]
                act_text, _ = AT.to_action_text(h["act"], h["mask"]);
                hist.append(dict(
                    img=h["img"],
                    act_text=act_text,
                    body=h.get("body"),
                    body_omega=h.get("body_omega"),
                    t=float(h["t"]),
                ))
            samples[i]["hist"] = hist
    return dict(sessions=len(by), padded_cases=n_pad)