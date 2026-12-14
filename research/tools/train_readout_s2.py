# -*- coding: utf-8 -*-
r"""S2 读出实验（2026-11-06）：冻结主干，在**缓存特征**上训练读出 + 动作头 + stop_head。

为什么可以只训缓存特征
----------------------
视觉塔与主干全部冻结 ⇒ 每个窗口的 (112,1024) 视觉 token / 末位 hidden 都是常量。
4-query 读出与 ``--no-last-token`` 动作头只读这两类特征（+7 维数值），
在缓存上训练与逐拍跑全模型前向**数值等价**。唯一差别是本轮不做图像增广
（``vision_dropout=0``；A/A′/B 三臂一致）。抽取成本只付一次（约 970 s / 5,000 窗 20 min）。

三臂（paired readout ablation，用户 2026-11-06 追加）
-------------------------------------------------------
* ``last_token``  —— A：末位 hidden(1024) + 数值 7 → 动作头
* ``last_mlp``    —— A′：末位 hidden → 263k 投影 → 动作头（容量与 B 对齐）
* ``vision_query``—— B：4-query 视觉池化(1024) + 数值 7 → 动作头
三臂共用**同一个** 5,000 窗 manifest、同一折、同一动作头规格外的超参、同一优化器、
同一正则（weight decay / dropout / epochs / seed），只改「怎么读出运动信息」。

全量口径（S2 第一轮）另跑 ``--arms vision_query --n-windows 0``：23,068 窗 5 折。

用法::

    # 全量 S2（B 臂，additive：视觉读出 + 数值 7 直接拼进 head）
    .venv_xpu\Scripts\python.exe research\tools\train_readout_s2.py \
        --arms vision_query --n-windows 0 --out .venv_xpu\runs\s2_readout\full_b

    # 5,000 窗配对（A / A′ / B，共用 manifest）
    .venv_xpu\Scripts\python.exe research\tools\train_readout_s2.py \
        --arms last_token,last_mlp,vision_query --n-windows 5000 \
        --manifest .venv_xpu\runs\s2_paired\manifest_5000.json \
        --out .venv_xpu\runs\s2_paired

    # 抽 5,000 窗末位 hidden（约 20-25 min）
    .venv_xpu\Scripts\python.exe research\tools\train_readout_s2.py \
        --extract-hidden --n-windows 5000 \
        --manifest .venv_xpu\runs\s2_paired\manifest_5000.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_readout  # noqa: E402
import train_policy_lora as T  # noqa: E402
from probe_s1_baselines import (load_world_map, make_folds, masked_mse,  # noqa: E402
                                numeric7, sample_key)
from policy_readout import SpatialGridReadout, StopHead, VisionQueryReadout  # noqa: E402

K_STEPS = T.K_STEPS
V_STILL = T.V_STILL
STOP_STEPS = 8
# trav8x4：8 扇区 × 4 距离环三态标签（1 可走 / 0 阻挡 / -1 未知），来自
# build_traversability_labels.py 的 SGBM 离线重算。作为**离散输入特征**使用，
# 不叫 rays16、也不当连续距离：编码 1→+1、0→-1、-1→0(未知)，另加 2 维诊断量。
TRAV_CELLS = 32
TRAV_EXTRA = 2
TRAV_DIM = TRAV_CELLS + TRAV_EXTRA
TRAV_ARMS = {"trav_only", "B_trav"}
TRAV_VERSION = "traversability_v1_8x4"


# ---------------------------------------------------------------- 数据
def load_splits(a) -> tuple[list[dict], np.ndarray, np.ndarray]:
    samples = T.build_index(Path(a.dataset), None if a.sessions == "all" else a.sessions.split(","))
    world_map = load_world_map(Path(a.dataset))
    worlds = np.array([world_map.get(s["sid"], s["sid"]) for s in samples])
    cls = np.array([s["cls"] for s in samples])
    return samples, worlds, cls


def load_tokens(cache_dir: Path, index: dict, samples: list[dict]) -> dict:
    """读视觉 token 缓存（(n,112,1024) fp16）→ ``{"big": 大数组, "row_of": 样本→行}``。"""
    keys = index["keys"]
    want = [sample_key(s) for s in samples]
    key2row = {k: i for i, k in enumerate(keys)}
    missing = [k for k in want if k not in key2row]
    if missing:
        raise RuntimeError("缓存缺 %d 个样本（hash 变了却复用了旧缓存），首例 %s"
                           % (len(missing), missing[0]))
    row_of = np.array([key2row[k] for k in want], dtype=np.int64)
    parts = []
    for sid, info in index["sessions"].items():
        parts.append(np.load(cache_dir / info["file"]))          # 全量读入 RAM（fp16）
    big = np.concatenate(parts, axis=0) if parts else np.zeros((0, 112, 1024), np.float16)
    del parts
    if big.shape[0] != len(keys):
        raise RuntimeError("缓存行数 %d != keys %d" % (big.shape[0], len(keys)))
    return {"big": big, "row_of": row_of}


def load_hidden(cache_dir: Path, index: dict, samples: list[dict]) -> np.ndarray:
    """末位 hidden 缓存（(n,1024) fp16）→ 按样本顺序的 float32。"""
    keys = index["keys"]
    key2row = {k: i for i, k in enumerate(keys)}
    want = [sample_key(s) for s in samples]
    if any(k not in key2row for k in want):
        raise RuntimeError("hidden 缓存与样本顺序不对应")
    row_of = np.array([key2row[k] for k in want], dtype=np.int64)
    parts = [np.load(cache_dir / info["file"]) for _, info in index["sessions"].items()]
    big = np.concatenate(parts, axis=0).astype(np.float32)
    return big[row_of]


def trav_features(samples: list[dict]) -> tuple[np.ndarray, int]:
    """trav8x4 → (n, 34)：32 单元（1→+1 / 0→−1 / −1→0）+ valid_ratio + 近障碍距离/4。"""
    out = np.zeros((len(samples), TRAV_DIM), dtype=np.float32)
    miss = 0
    for i, s in enumerate(samples):
        row = s.get("traversability")
        if not row or not row.get("traversability"):
            miss += 1
            continue
        lab = np.asarray(row["traversability"], dtype=np.float32)
        if lab.shape[0] != TRAV_CELLS:
            raise SystemExit("trav8x4 维度 %d != 32（样本 %s）" % (lab.shape[0], s.get("sid")))
        out[i, :TRAV_CELLS] = np.where(lab > 0.5, 1.0, np.where(lab > -0.5, -1.0, 0.0))
        out[i, TRAV_CELLS] = float(row.get("valid_ratio") or 0.0)
        # nearest_obstacle_m=None 表示该窗口没检出障碍 → 编码为 4 m（满量程），
        # 不能当 0（0 的含义是「障碍就在脚下」）。
        _near = row.get("nearest_obstacle_m")
        out[i, TRAV_CELLS + 1] = 1.0 if _near is None else min(float(_near), 4.0) / 4.0
    return out, miss


def stratified_manifest(worlds: np.ndarray, cls: np.ndarray, folds: list,
                        n_target: int, seed: int) -> list[dict]:
    """按 世界 × 类别 × 折 分层抽样（最大余数法分配），返回 manifest 行。"""
    fold_of = np.zeros(len(worlds), dtype=np.int64)
    for fi, ws in enumerate(folds):
        fold_of[np.isin(worlds, ws)] = fi
    strata = {}
    for i in range(len(worlds)):
        strata.setdefault((str(worlds[i]), str(cls[i]), int(fold_of[i])), []).append(i)
    total = len(worlds)
    alloc = {k: (n_target * len(v)) / total for k, v in strata.items()}
    base = {k: int(np.floor(x)) for k, x in alloc.items()}
    rest = n_target - sum(base.values())
    order = sorted(alloc, key=lambda k: (alloc[k] - base[k]), reverse=True)
    for k in order[:rest]:
        base[k] += 1
    rng = np.random.default_rng(seed)
    rows = []
    for k in sorted(strata):
        idx = np.array(strata[k])
        take = min(base[k], len(idx))
        if take <= 0:
            continue
        sel = np.sort(rng.choice(idx, size=take, replace=False))
        for i in sel:
            rows.append(dict(index=int(i), world=str(worlds[i]), cls=str(cls[i]),
                             fold=int(fold_of[i]), sample_id="%d" % i))
    return rows


# ---------------------------------------------------------------- 模型
# ---------------------------------------------------------------- 臂定义
# 四臂配对（用户 2026-11-06 追加）：只改「读出位置与容量」。
# 归因：A′−A = stop head 贡献；A″−A′ = 纯容量贡献；B−A″ = 读出位置贡献。
# ⚠️ 不得把 B−A′ 解释成「4-query 有效」——二者参数量不对等。
ARM_SPECS = {
    "A": ("last_token", False),        # 末位 token + 动作头，**不含** stop head
    "A_prime": ("last_token", True),   # 末位 token + 动作头 + stop head
    "A_dprime": ("last_mlp", True),    # 末位 token + 263k MLP（容量对齐 B）+ 动作头 + stop head
    "B": ("vision_query", True),       # 4-query 池化 + 动作头 + stop head
    # 传感器阶段（trav8x4 四组对照）：无图像臂 / 图像臂各加 34 维离散近场输入
    "trav_only": ("numeric", True),    # body(7) + trav8x4(34)，不读视觉
    "B_trav": ("vision_query", True),  # 4-query 池化 + body(7) + trav8x4(34)
    # 兼容旧写法（等价于带 stop head 的对应臂）
    "last_token": ("last_token", True),
    "last_mlp": ("last_mlp", True),
    "vision_query": ("vision_query", True),
    # 2026-11-18：空间网格读出（保留 8x14 槽位后局部池化）。等参数对照 vision_query。
    "spatial_grid": ("spatial_grid", True),
    # 2026-11-20：纯数值臂（不读视觉，也不含 trav）。
    # 用途：区分「视觉有害」与「架构太弱」——
    # 实测纯数值 ridge(8维) 的 vz=0.49 远高于完整模型 0.28，
    # 若本臂(trainable MLP, 无视觉)能追上 ridge，说明是视觉在拖后腿；
    # 若本臂也追不上，说明是「12步联合 head + 早停口径」的优化问题。
    "numeric": ("numeric", True),
}
ARM_LABELS = {"A": "A", "A_prime": "A′", "A_dprime": "A″", "B": "B",
              "trav_only": "body+trav8x4", "B_trav": "body+image+trav8x4",
              "last_token": "last_token", "last_mlp": "last_mlp",
              "vision_query": "vision_query", "spatial_grid": "spatial_grid",
              "numeric": "numeric_only"}
STOP_THRESH_SOURCE = "selected_on_train_fold_inner_world_by_idle_f1"


class ArmModel(nn.Module):
    """只改「读出」，动作头与 stop_head 的规格保持跨臂一致（除输入宽度）。"""

    def __init__(self, kind: str, num_dim: int = 7, q_dim: int = 256, n_query: int = 4,
                 stop_hidden: int = 64, act_dim: int = 3, use_stop: bool = True,
                 pos_emb: bool = False, **kwargs):
        super().__init__()
        self.kind = str(kind)
        self.use_stop = bool(use_stop)
        if self.kind == "vision_query":
            # pos_emb 默认关（2026-11-19 二修）：开启后 spatial_perm 从精确 0 变成 ~1e-5 非零，
            # 即位置编码**确实生效**，但效应量级只有输入的 ~3.5%，且 net 效果为 -0.7%。
            # ⚠️ 不得写成「数学上必然无效」——那只对「整个 kv 一起置换」成立，见文档 §2.2。
            self.readout = VisionQueryReadout(1024, q_dim, n_query, pos_emb=pos_emb)
            out_dim = self.readout.out_dim
        elif self.kind == "spatial_grid":
            # 两档：proj_dim=32 与 vision_query 等参数（262,432 vs 263,936）；
            # proj_dim=128 不压维，是「保留位置但不损失表达」的正确做法。
            self.readout = SpatialGridReadout(
                vis_dim=1024, out_dim=q_dim,
                proj_dim=int(kwargs.get("grid_proj_dim", 32)),
                out_grid=(int(kwargs.get("grid_oh", 8)), int(kwargs.get("grid_ow", 14))),
                slot_dropout=float(kwargs.get("grid_slot_dropout", 0.0) or 0.0))
            out_dim = self.readout.out_dim
        elif self.kind == "last_mlp":
            # A″：1024 -> 256 + LayerNorm = 262,912（与 B 的 263,936 差 0.4%）
            self.proj = nn.Sequential(nn.Linear(1024, 256), nn.LayerNorm(256))
            out_dim = 256
        elif self.kind == "last_token":
            self.proj = nn.Identity()
            out_dim = 1024
        elif self.kind == "numeric":
            out_dim = 0          # 不读视觉：body/trav 数值直接进头
        else:
            raise SystemExit("未知臂 %r" % kind)
        self.act_dim = int(act_dim)
        self.out_dim = int(out_dim)
        self.head = T.ActionHead(hidden=1024, out=K_STEPS * act_dim,
                                 extra=self.out_dim + num_dim, use_hidden=False)

        # ---- 2026-11-20：omega 残差结构 + 缩短 omega 预测步数 ----
        # 背景：纯数值 ridge 对 omega 第0步 R2=0.270，而完整模型只有 0.104，
        # 且最优缩放 persistence 已达 0.211 ⇒ 12 步 loss 把近处几步稀释了。
        # 做法：
        #   * omega 只预测前 omega_steps 步（默认 3）；第4步以后 corr^2<0.01，不可预测
        #   * omega 输出 = a * omega_t + head_omega(...)，a 按 persistence 系数初始化
        #     ⇒ 起点就是惯性基线，视觉只学「超出惯性」的增量，溢出量即视觉贡献
        self.omega_steps = int(kwargs.get("omega_steps", 0) or 0)
        self.omega_residual = bool(kwargs.get("omega_residual", False))
        # omega_t 在数值旁路的最后一维（numeric7 的第 8 维 = body_omega）
        self.omega_idx = int(num_dim) - 1 if num_dim >= 8 else None
        # ⚠️ 2026-11-20 修：模型收到的 num 是**按训练折标准化**过的 z-score，
        # 残差必须作用在**原始 rad/s** 上，否则 a*num 差 1/sd 倍（实测 R2=-0.44 就是这个 bug）。
        # 这里存下 omega 维的 mu/sd，forward 里先反标准化再加残差，最后再标准化回去
        # —— 因为 label 侧也是标准化空间，pred 必须留在同一空间。
        self.omega_mu = float(kwargs.get("omega_mu", 0.0) or 0.0)
        self.omega_sd = float(kwargs.get("omega_sd", 1.0) or 1.0)
        if self.omega_steps > 0:
            self.head_omega = nn.Linear(self.head.in_dim, self.omega_steps)
            nn.init.zeros_(self.head_omega.weight)   # 初始输出 0 ⇒ 纯惯性起点
            nn.init.zeros_(self.head_omega.bias)
            # a 初始化为 1.0：在**原始空间**照抄当前 omega_t 作为起点
            self.omega_a = nn.Parameter(torch.ones(1)) if self.omega_residual else None
        # A 臂（无 stop head）只影响停止能力，不影响动作回归；参数里不含 stop 头
        self.stop = StopHead(self.head.in_dim, hidden=stop_hidden) if self.use_stop else None

    def forward(self, vis, num):
        if self.kind == "numeric":
            x = num.float()
        else:
            if self.kind in ("vision_query", "spatial_grid"):
                r = self.readout(vis.float())
            else:
                r = self.proj(vis.float())
            x = torch.cat([r, num.float()], dim=-1)
        pred = self.head(None, x).view(-1, K_STEPS, self.act_dim)
        logit = self.stop(x) if self.stop is not None else None

        if self.omega_steps > 0:
            # 只覆盖前 omega_steps 步的 omega 通道；其余步保持 head 的输出（会被 loss mask 掉）
            w = self.head_omega(x)                       # (B, omega_steps)
            if self.omega_residual and self.omega_idx is not None:
                # 反标准化到原始 rad/s，加残差，再标准化回 label 空间
                z = num.float()[:, self.omega_idx:self.omega_idx + 1]      # (B,1) z-score
                w_raw = z * self.omega_sd + self.omega_mu                  # 原始 rad/s
                w_raw = self.omega_a * w_raw + self.head_omega(x)
                w = (w_raw - self.omega_mu) / self.omega_sd                # 回标准空间
            pred = pred.clone()
            pred[:, :self.omega_steps, 2] = w
        return pred, logit

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------- 训练
def mse_masked(pred, act, mask, ch: int = 2) -> float:
    """逐窗口误差和 → mask 均值。``ch=2`` 是 vx/vz（与 ridge 分母同一口径），
    ``ch=3`` 是含 ω 的完整 12 步口径。"""
    err = ((pred[:, :, :ch] - act[:, :, :ch]) ** 2).sum(-1)
    return float((err * mask[:, :].astype(np.float32)).sum() / max(mask.sum(), 1.0))


def masked_mse_torch(pred, act, mask, ch: int = 2):
    """``mask`` 支持 (B,12) 或 (B,12,ch) 两种形状。

    后者用于「按通道/按步屏蔽」（2026-11-20：omega 只监督前 N 步）。
    """
    sq = (pred[..., :ch] - act[..., :ch]) ** 2                     # (B,12,ch)
    if mask.dim() == 3:
        return (sq * mask).sum() / (mask.sum() + 1e-8)
    err = sq.sum(-1)
    return (err * mask).sum() / (mask.sum() * ch + 1e-8)


def pick_threshold(p: np.ndarray, y: np.ndarray) -> float:
    """**只在训练折内留出世界**上选阈值：idle 类 F1 最大。

    纪律（用户 2026-11-06）：禁止用测试折调阈值；也禁止用最终整份训练集重选，
    否则早停/阈值两个自由度会同时过拟合留出集。
    """
    if len(p) == 0 or (y > 0.5).sum() == 0:
        return 0.5
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.05):
        pred = p >= t
        tp = int((pred & (y > 0.5)).sum())
        fp = int((pred & (y <= 0.5)).sum())
        fn = int((~pred & (y > 0.5)).sum())
        if tp == 0:
            continue
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        f1 = 2 * prec * rec / (prec + rec)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


@torch.no_grad()
def predict_all(model, vis, num, idx, batch=512, device="cpu"):
    """→ (动作块 (n,12,3), stop **logits** (n,) 或 None)。"""
    model.eval()
    _gpu = str(device).startswith(("xpu", "cuda"))
    # ⚠️ 2026-11-21 修：早先把**整个** vis 搬到显存（23068x112x1024 fp16 = 5.0 GiB），
    # 评估时再索引 —— 在 15.6 GiB 的 A770 上直接 OOM（实测申请 4.93 GiB 失败）。
    # 现在改为**按批搬运**：显存里只放当前 batch（512x112x1024 ≈ 112 MB）。
    preds, logits = [], []
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        if _gpu:
            _v = torch.from_numpy(np.ascontiguousarray(vis[b])).to(device)
            _n = torch.from_numpy(np.ascontiguousarray(num[b])).to(device)
            p, logit = model(_v, _n)
            del _v, _n
        else:
            p, logit = model(torch.from_numpy(vis[b]), torch.from_numpy(num[b]))
        preds.append(p.float().cpu().numpy())
        if logit is not None:
            logits.append(logit.float().cpu().numpy())
    pred = np.concatenate(preds) if preds else np.zeros((0, K_STEPS, 3), np.float32)
    lg = np.concatenate(logits) if logits else None
    return pred, lg


def _by_class(pred, act, mask, cls) -> dict:
    return {c: mse_masked(pred[cls == c], act[cls == c], mask[cls == c], ch=2)
            for c in sorted(set(cls.tolist()))}


def evaluate(model, vis, num, act, mask, cls, idx, thresh=None, device="cpu") -> dict:
    """两套口径分开报：

    * ``mse12_raw``  —— stop head **介入前**的动作回归；
    * ``mse12_exec`` —— 按 stop head 阈值把命中窗口的动作块**整块置零**后再与标签比。
      它被 false-stop 主导 ⇒ 只按类别拆开看，**不与 raw 当同口径横向比较**。
    """
    pred, logit = predict_all(model, vis, num, idx, device=device)
    p_stop = None if logit is None else 1.0 / (1.0 + np.exp(-logit))
    a, m, c = act[idx], mask[idx], cls[idx]
    raw_cls = _by_class(pred, a, m, c)
    out = dict(mse12_raw=mse_masked(pred, a, m, ch=2),
               mse12_raw_3ch=mse_masked(pred, a, m, ch=3),
               # B3（2026-11-19）：标准化后三通道平均 MSE = 1−R² 口径。
               # 当 act 已被按训练折标准化传入时，这个数可直接跨数据集比较。
               mse12_norm_ch=mse_masked(pred, a, m, ch=3) / 3.0,
               by_class_raw=raw_cls, idle_mse12_raw=raw_cls.get("idle"))
    idle_sel = c == "idle"
    out["stop_recall_raw"] = (float((np.abs(pred[idle_sel][:, :STOP_STEPS])
                                     .max(-1).max(-1) < V_STILL).mean())
                              if idle_sel.any() else None)
    out["stop_recall_raw_source"] = "action_head_first8_all_channels<V_STILL_idle_windows"
    # 以下字段只有启用 stop head 才有意义；缺头时全部 None（这一轮只能叫「读出 smoke」）
    out.update(mse12_exec=None, by_class_exec=None, idle_mse12_exec=None,
               stop_recall_exec=None, stop_recall_head=None,
               stop_precision=None, false_stop_rate=None, stop_thresh=None,
               stop_head=None)
    if p_stop is not None and thresh is not None:
        gate = p_stop >= float(thresh)
        exec_pred = pred.copy()
        exec_pred[gate] = 0.0
        out["mse12_exec"] = mse_masked(exec_pred, a, m, ch=2)
        out["by_class_exec"] = _by_class(exec_pred, a, m, c)
        out["idle_mse12_exec"] = out["by_class_exec"].get("idle")
        out["stop_recall_exec"] = (float((np.abs(exec_pred[idle_sel][:, :STOP_STEPS])
                                          .max(-1).max(-1) < V_STILL).mean())
                                   if idle_sel.any() else None)
        n_gate = int(gate.sum())
        out["stop_precision"] = float((c[gate] == "idle").mean()) if n_gate else None
        move_sel = c == "move"
        out["false_stop_rate"] = float(gate[move_sel].mean()) if move_sel.any() else None
        out["stop_thresh"] = float(thresh)
        y = (c == "idle").astype(np.float32)
        out["stop_head"] = dict(
            n=int(len(y)), thresh=float(thresh),
            acc=float(((p_stop >= thresh) == (y > 0.5)).mean()),
            recall=float((p_stop[y > 0.5] >= thresh).mean()) if (y > 0.5).any() else None,
            precision=out["stop_precision"],
            mean_p_idle=float(p_stop[y > 0.5].mean()) if (y > 0.5).any() else None,
            mean_p_nonidle=float(p_stop[y <= 0.5].mean()) if (y <= 0.5).any() else None,
            source="stop_head_sigmoid>=thresh_cls==idle", thresh_source=STOP_THRESH_SOURCE)
        out["stop_recall_head"] = out["stop_head"]["recall"]
    if logit is not None:
        out["_logit"] = logit      # 逐窗 logits，run_fold 落盘后从 summary 里 pop 掉
    out["_pred"] = pred        # 逐窗动作块 (n,12,3)，同上（2026-11-19：分通道 R² 需要它）
    return out


def train_one(kind, vis_tr, num_tr, act, mask, cls, tr, te, inner_te, cfg) -> dict:
    torch.manual_seed(cfg["seed"])

    _dev = str(cfg.get("device", "cpu"))
    _use_gpu = _dev.startswith("xpu") or _dev.startswith("cuda")
    v_tr, v_ie = vis_tr[tr], vis_tr[inner_te]
    n_tr, n_ie = num_tr[tr], num_tr[inner_te]
    m_tr, c_tr = mask[tr], cls[tr]
    m_ie, c_ie = mask[inner_te], cls[inner_te]

    # ---- B3（2026-11-19）：可选的通道标准化 ----
    # 纪律：均值/标准差**只用本折训练集**（tr），绝不碰 inner/test，否则泄漏。
    # 为什么必须标准化：v5(mean) 与 v6(peak) 的 ω 尺度差 1.56 倍（std 1.371 vs 2.135），
    # 不标准化时两者的 ω 在 loss 里权重天然不同，比较不公平。
    n_ch = int(cfg.get("loss_channels", 2))
    # 2026-11-19：2 通道也可以选标准化。原始单位求和里 vx 方差只有 vz 的 0.8%，
    # 梯度几乎为零 —— 标准化后才能判断「vx 学不会」是能力问题还是梯度问题。
    _std_on = bool(cfg.get("standardize", False)) or n_ch >= 3
    if _std_on:
        _mu = act[tr].mean(axis=(0, 1))            # (3,)
        _sd = act[tr].std(axis=(0, 1)) + 1e-8      # (3,)
        act_std = (act - _mu) / _sd
        cfg["_act_norm"] = dict(mu=_mu.tolist(), sd=_sd.tolist())
    else:
        act_std = act
        cfg["_act_norm"] = None
    y_tr, y_ie = act_std[tr], act_std[inner_te]

    # ⚠️ 模型构造必须放在标准化**之后**：残差路径需要 omega 的 mu/sd
    # 才能在原始 rad/s 空间做 a*omega_t（早先放在前面，拿到的是默认 0/1 → R2=-0.44 的 bug）。
    model = ArmModel(kind, num_dim=cfg["num_dim"], q_dim=cfg["q_dim"],
                     n_query=cfg["n_query"],
                     stop_hidden=cfg["stop_hidden"], use_stop=cfg["use_stop"],
                     pos_emb=bool(cfg.get("pos_emb", False)),
                     grid_proj_dim=int(cfg.get("grid_proj_dim", 32)),
                     grid_oh=int(cfg.get("grid_oh", 8)),
                     grid_ow=int(cfg.get("grid_ow", 14)),
                     grid_slot_dropout=float(cfg.get("grid_slot_dropout", 0.0) or 0.0),
                     omega_steps=int(cfg.get("omega_steps", 0) or 0),
                     omega_residual=bool(cfg.get("omega_residual", False)),
                     omega_mu=float((cfg.get("_act_norm") or {}).get("mu", [0, 0, 0])[2]),
                     omega_sd=float((cfg.get("_act_norm") or {}).get("sd", [0, 0, 1])[2]))
    if _use_gpu:
        model = model.to(_dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])

    # 2026-11-20：omega 只监督前 omega_steps 步。第4步以后 corr^2<0.01（本质不可预测），
    # 硬拟合 12 步会把近处几步的梯度稀释掉 —— 实测最优 persistence 0.211 vs 模型 0.104。
    _om_steps = int(cfg.get("omega_steps", 0) or 0)
    if _om_steps > 0 and _om_steps < K_STEPS:
        _chan_mask = np.ones((K_STEPS, 3), dtype=np.float32)
        _chan_mask[_om_steps:, 2] = 0.0          # 第 omega_steps 步之后的 omega 不计损失
    else:
        _chan_mask = None

    def _apply_chan_mask(m):
        """把 (B,12) 的 mask 扩成 (B,12,3) 并按通道屏蔽；返回 (B,12,3)。"""
        mm = np.repeat(np.asarray(m, np.float32)[:, :, None], 3, axis=2)
        if _chan_mask is not None:
            mm = mm * _chan_mask[None, :, :]
        return mm

    m_tr_c = _apply_chan_mask(m_tr)
    m_ie_c = _apply_chan_mask(m_ie)
    # ---- 设备常驻（2026-11-19 GPU 路径）----
    # 关键：不只是模型，**缓存和随机索引也要在设备上**，
    # 否则每 epoch 走 PCIe 约 5.3 GB，24x 算力优势被搬运吃掉。
    if _use_gpu:
        v_tr_dev = torch.from_numpy(np.ascontiguousarray(v_tr)).to(_dev)
        n_tr_dev = torch.from_numpy(np.ascontiguousarray(n_tr)).to(_dev)
        y_tr_dev = torch.from_numpy(np.ascontiguousarray(y_tr)).to(_dev)
        m_tr_dev = torch.from_numpy(np.ascontiguousarray(m_tr)).to(_dev)
        m_tr_c_dev = torch.from_numpy(np.ascontiguousarray(m_tr_c)).to(_dev)
        c_tr_idle_dev = torch.from_numpy(
            np.ascontiguousarray((c_tr == "idle").astype(np.float32))).to(_dev)
    else:
        v_tr_dev = n_tr_dev = y_tr_dev = m_tr_dev = c_tr_idle_dev = m_tr_c_dev = None
    best, best_state, best_ep, bad = None, None, 0, 0
    for ep in range(cfg["epochs"]):
        model.train()
        perm = np.random.default_rng(cfg["seed"] + ep).permutation(len(tr))
        for s in range(0, len(perm), cfg["batch"]):
            b = perm[s:s + cfg["batch"]]
            if _use_gpu:
                bi = torch.as_tensor(b, dtype=torch.long, device=_dev)   # 索引也在设备上
                pred, logit = model(v_tr_dev[bi], n_tr_dev[bi])
                loss = masked_mse_torch(pred, y_tr_dev[bi], m_tr_c_dev[bi], ch=n_ch)
                if logit is not None:
                    loss = loss + cfg["stop_weight"] * \
                        nn.functional.binary_cross_entropy_with_logits(logit, c_tr_idle_dev[bi])
            else:
                pred, logit = model(torch.from_numpy(v_tr[b]), torch.from_numpy(n_tr[b]))
                loss = masked_mse_torch(pred, torch.from_numpy(y_tr[b]),
                                        torch.from_numpy(m_tr_c[b]), ch=n_ch)
                if logit is not None:
                    loss = loss + cfg["stop_weight"] * nn.functional.binary_cross_entropy_with_logits(
                        logit, torch.from_numpy((c_tr[b] == "idle").astype(np.float32)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        _dev4eval = _dev if _use_gpu else "cpu"
        ev = evaluate(model, v_ie, n_ie, y_ie, m_ie, c_ie, np.arange(len(inner_te)),
                      device=_dev4eval)
        # 早停：n_ch>=3 时看标准化后三通道平均 MSE（=1-R² 口径），否则沿用 2ch
        cur = ev["mse12_raw"] if n_ch < 3 else ev["mse12_norm_ch"]
        if best is None or cur < best:
            best, best_ep, bad = cur, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    # 阈值只在训练折内留出世界选（测试折从不参与）
    thresh = None
    if model.stop is not None:
        _, lg_ie = predict_all(model, v_ie, n_ie, np.arange(len(inner_te)),
                               device=_dev if _use_gpu else "cpu")
        # ⚠️ predict_all 返回 **logits**；阈值网格是概率尺度，必须先过 sigmoid
        p_ie = 1.0 / (1.0 + np.exp(-lg_ie))
        thresh = pick_threshold(p_ie, (c_ie == "idle").astype(np.float32))
    return {"model": model, "inner_best_mse12": best, "best_epoch": best_ep,
            "params": model.trainable_params(), "stop_thresh": thresh}


def run_fold(arm_key, kind, feats, act, mask, cls, tr, te, inner_te, cfg,
             ids=None, worlds=None, dump_dir=None, extra=None) -> dict:
    t0 = time.perf_counter()
    r = train_one(kind, feats["vis"], feats["num"], act, mask, cls, tr, te, inner_te, cfg)
    # B3：若做了通道标准化，评估要在**同一标准化空间**里（否则和训练口径不一致）
    _norm = cfg.get("_act_norm")
    if _norm is not None:
        _mu = np.asarray(_norm["mu"], dtype=np.float32)
        _sd = np.asarray(_norm["sd"], dtype=np.float32)
        act_eval = (act - _mu) / _sd
    else:
        act_eval = act
    m = evaluate(r["model"], feats["vis"], feats["num"], act_eval, mask, cls, te,
                 thresh=r["stop_thresh"], device=str(cfg.get("device", "cpu")))
    _pred_std = m.pop("_pred", None)      # 标准化空间里的逐窗预测
    # ⚠️ 2026-11-19 修：模型只在**标准化空间**训练，若要原始空间的指标/预测，
    # 必须把 pred 反标准化 —— 不能拿标准化 pred 去和原始 act 比（那是跨空间相减，垃圾值）。
    # 旧实现跑了一次 evaluate(..., act, ...)，产出的 pred_raw / mse12_raw_orig_2ch 全部无效。
    if _norm is not None and _pred_std is not None:
        _pred_raw = (_pred_std * _sd[None, None, :] + _mu[None, None, :]).astype(np.float32)
    else:
        _pred_raw = _pred_std
    m["act_norm"] = _norm
    _orig = (mse_masked(_pred_raw, np.asarray(act)[te], np.asarray(mask)[te], ch=2)
             if _pred_raw is not None else None)
    m["mse12_raw_orig_2ch"] = _orig
    logit = m.pop("_logit", None)
    if dump_dir is not None:
        # 逐窗落盘（诊断唯一数据源）：后续 AUC/PR/代价曲线/分通道 R² 都不再重算前向。
        # 2026-11-19：补 pred / act / mask / 标准化参数 + 权重，避免「换个口径就得重跑」。
        Path(dump_dir).mkdir(parents=True, exist_ok=True)
        _blob = dict(
            sample_id=np.asarray(np.asarray(ids)[te], dtype="U48"),
            world=np.asarray(np.asarray(worlds)[te], dtype="U40"),
            cls=np.asarray(np.asarray(cls)[te], dtype="U8"),
            act_raw=np.asarray(act, dtype=np.float32)[te],
            act_std=np.asarray(act_eval, dtype=np.float32)[te],
            mask=np.asarray(mask, dtype=np.float32)[te],
            thresh=np.float32(r["stop_thresh"] if r["stop_thresh"] is not None else -1.0),
            fold=np.int32(cfg["fold"]),
        )
        if logit is not None:
            _blob["stop_logit"] = logit.astype(np.float32)
        if _pred_std is not None:
            _blob["pred_std"] = np.asarray(_pred_std, dtype=np.float32)
        if _pred_raw is not None:
            _blob["pred_raw"] = np.asarray(_pred_raw, dtype=np.float32)
        if _norm is not None:
            _blob["act_mu"] = np.asarray(_norm["mu"], dtype=np.float32)
            _blob["act_sd"] = np.asarray(_norm["sd"], dtype=np.float32)
        if extra:
            _blob.update({k: np.asarray(v)[te] for k, v in extra.items()})
        np.savez_compressed(Path(dump_dir) / ("%s_fold%d.npz" % (arm_key, cfg["fold"])), **_blob)
        # 权重单独落（torch.save 便于复核与再评估）
        torch.save(dict(state_dict={k: v.detach().cpu() for k, v in r["model"].state_dict().items()},
                        kind=kind, cfg={k: v for k, v in cfg.items() if not k.startswith("_")},
                        act_norm=_norm, fold=int(cfg["fold"])),
                   str(Path(dump_dir) / ("%s_fold%d.pt" % (arm_key, cfg["fold"]))))
    return dict(arm=arm_key, arm_label=ARM_LABELS.get(arm_key, arm_key), readout=kind,
                stop_capable=bool(cfg["use_stop"]), fold=cfg["fold"],
                worlds_test=cfg["worlds_test"],
                n_train=int(len(tr)), n_eval=int(len(te)),
                params=r["params"], best_epoch=r["best_epoch"],
                inner_best_mse12=r["inner_best_mse12"],
                elapsed_s=round(time.perf_counter() - t0, 1), **m)


# ---------------------------------------------------------------- 末位 hidden 抽取
def extract_hidden(a, samples: list[dict], cache_dir: Path) -> dict:
    """只跑 LM 前向，把**末位有效 token** hidden（1024）存 fp16。

    2026-11-06 两个修正：
      * ``--hidden-batch`` 独立于训练 batch（训练 batch=512 会直接把 XPU 打爆，
        实测 24 GiB 申请 / 15.5 GiB 卡）；
      * **按会话增量落盘 + 复用**：每场一个 ``<sess>.npy``，已存在且行数对得上就跳过，
        中途 OOM 不会作废已抽好的场次。
    """
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from torch.utils.data import DataLoader

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    index = {"spec": "last_hidden_fp16_v1:1024", "model": a.model, "sessions": {}}
    sess_list, idx_of = [], {}
    for i, s in enumerate(samples):
        if s["sid"] not in idx_of:
            idx_of[s["sid"]] = []
            sess_list.append(s["sid"])
        idx_of[s["sid"]].append(i)

    want = {x.strip() for x in getattr(a, "hidden_sessions", "").split(",") if x.strip()}
    todo = []
    for sess in sess_list:
        f = cache_dir / ("%s.npy" % sess)
        n = len(idx_of[sess])
        if f.exists() and np.load(f, mmap_mode="r").shape[0] == n:
            index["sessions"][sess] = dict(n=n, file=f.name,
                                           bytes=int(f.stat().st_size), reused=True)
        elif not want or sess in want:
            todo.append(sess)
    print("[hidden] 已完成 %d 场 / 待抽 %d 场：%s"
          % (len(index["sessions"]), len(todo), ",".join(todo) or "-"), flush=True)

    if todo:
        torch.set_grad_enabled(False)
        proc = AutoProcessor.from_pretrained(a.model)
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
        model.to(a.device)
        model.eval()
        inner = getattr(model, "model", model)
        for sess in todo:
            sub = [samples[i] for i in idx_of[sess]]
            ds = T.PolicyDataset(sub, proc, a.min_pixels, a.max_pixels, training=False)
            dl = DataLoader(ds, batch_size=a.hidden_batch, collate_fn=T.make_collate(
                proc, a.min_pixels, a.max_pixels), num_workers=0)
            hs, ts = [], time.time()
            for bi, batch in enumerate(dl):
                out = inner(**{k: v.to(a.device) for k, v in batch["inputs"].items()},
                            use_cache=False, output_hidden_states=True)
                am = batch["inputs"]["attention_mask"].to(a.device)
                pos = am.sum(1) - 1
                h = out.hidden_states[-1]
                h = h[torch.arange(h.shape[0], device=h.device), pos]
                hs.append(h.float().cpu().numpy().astype(np.float16))
                del out, h
                if str(a.device).startswith("xpu") and hasattr(torch, "xpu"):
                    torch.xpu.empty_cache()
            arr = np.concatenate(hs, axis=0)
            assert arr.shape[0] == len(sub), (arr.shape, len(sub))
            np.save(cache_dir / ("%s.npy" % sess), arr)
            index["sessions"][sess] = dict(n=int(arr.shape[0]), file="%s.npy" % sess,
                                           bytes=int(arr.nbytes), reuse=False)
            print("  [hidden] %s n=%d %.1fs" % (sess, len(arr), time.time() - ts), flush=True)
        del model

    keys = []
    for sess in sess_list:
        if sess not in index["sessions"]:
            continue
        for i in idx_of[sess]:
            keys.append("%s|%.4f" % (samples[i]["sid"], float(samples[i]["t"])))
    index["keys"] = keys
    index["complete"] = len(index["sessions"]) == len(sess_list)
    index["n_expected"] = len(samples)
    index["total_bytes"] = int(sum(v["bytes"] for v in index["sessions"].values()))
    index["extract_s"] = round(time.time() - t0, 1)
    import hashlib
    payload = json.dumps({"model": a.model, "spec": index["spec"],
                          "keys_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest()},
                         sort_keys=True)
    index["hash"] = hashlib.sha256(payload.encode()).hexdigest()[:12]
    (cache_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    return index


# ---------------------------------------------------------------- main
def parse_arms(spec: str) -> list[tuple[str, str, bool]]:
    """``A,A_prime,A_dprime,B`` → [(键, 读出种类, 是否带 stop head)]。"""
    out = []
    for tok in [x.strip() for x in spec.split(",") if x.strip()]:
        if tok not in ARM_SPECS:
            raise SystemExit("未知臂 %r（可用：%s）" % (tok, ",".join(ARM_SPECS)))
        kind, use_stop = ARM_SPECS[tok]
        out.append((tok, kind, use_stop))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v5omega30")
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--cache", default=r".venv_xpu\cache\vision_m0_policy_448_v5omega30_725f3fd482b3")
    ap.add_argument("--hidden-cache", default=r".venv_xpu\cache\hidden_m0_policy_448_v5omega30_5000")
    ap.add_argument("--hidden-batch", type=int, default=8,
                    help="末位 hidden 抽取的 batch（与训练 batch 解耦；512 会打爆 XPU）")
    ap.add_argument("--hidden-sessions", default="",
                    help="只抽这些会话（逗号分隔）；留空 = 全部。已落盘的场次自动跳过")
    ap.add_argument("--out", default=r".venv_xpu\runs\s2_readout")
    ap.add_argument("--sessions", default="all")
    ap.add_argument("--arms", default="B",
                    help="逗号分隔：A(末位token,无stop) A_prime(+stop) "
                         "A_dprime(末位+263kMLP+stop) B(4-query+stop)；"
                         "兼容旧写法 last_token/last_mlp/vision_query")
    ap.add_argument("--n-windows", type=int, default=0, help="0 = 全量 23,068")
    ap.add_argument("--fold-seed", type=int, default=0,
                    help="折划分的种子。**与 --seed 解耦**：默认 0，使所有 seed 共用同一套"
                         "世界划分，配对比较才成立。改成非 0 可做折划分的稳健性检查")
    ap.add_argument("--manifest", default="", help="配对实验共用 manifest（json）")
    ap.add_argument("--manifest-out", default="")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--stop-hidden", type=int, default=64)
    ap.add_argument("--stop-weight", type=float, default=1.0)
    ap.add_argument("--q-dim", type=int, default=256)
    ap.add_argument("--n-query", type=int, default=4)
    ap.add_argument("--omega-steps", type=int, default=0,
                    help="omega 只监督前 N 步（0=旧行为，全 12 步）。"
                         "第4步以后 corr^2<0.01 本质不可预测，硬拟合会稀释近处梯度")
    ap.add_argument("--omega-residual", action="store_true",
                    help="omega 走残差结构：pred = a*omega_t + head，a 初始化为 1。"
                         "起点即惯性基线，视觉只学超出惯性的增量")
    ap.add_argument("--standardize", action="store_true",
                    help="标签按本折训练集均值/标准差标准化（loss-channels=3 时强制开启）。"
                         "2 通道下开启它，是为了判断 vx 学不会是不是梯度太小导致")
    ap.add_argument("--loss-channels", type=int, default=2, choices=[2, 3],
                    help="B3：训练损失覆盖几个动作通道。2=只 vx/vz（历史口径）；"
                         "3=含 omega，且**标签按本折训练集均值/标准差标准化**（v5/v6 尺度不同，"
                         "必须标准化后才能跨数据集比较）")
    ap.add_argument("--vision-pos-emb-on", dest="vision_pos_emb", action="store_true",
                    default=False,
                    help="开启视觉 token 位置编码。默认关闭：pos_emb 已证无益"
                         "（训练后范数只涨 1.8%%，spatial_perm 仅 1e-5 量级）")
    ap.add_argument("--no-vision-pos-emb", dest="vision_pos_emb", action="store_false",
                    default=False, help="显式关闭（默认已关）")
    ap.add_argument("--min-pixels", type=int, default=448 * 28 * 28 // 4 * 4)
    ap.add_argument("--max-pixels", type=int, default=448 * 28 * 28)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dump-stop", default="",
                    help="目录：把每折测试窗的 stop logits / sample_id / world / cls 落成 npz"
                         "（停止诊断唯一数据源，后续不再重跑前向）")
    ap.add_argument("--numeric-mode", default="full7", choices=["full7", "no_topo"],
                    help="full7 = wp2+topo3+body2（四臂默认，输入一致）；"
                         "no_topo = wp2+body2（判据诊断，检验 topo 是否该从默认输入移除）")
    ap.add_argument("--add-trav", action="store_true",
                    help="数值输入追加 trav8x4（32 三态 + valid_ratio + 近障碍距离），"
                         "需数据集含 traversability.jsonl（build_traversability_labels.py 产出）")
    ap.add_argument("--extract-hidden", action="store_true")
    a = ap.parse_args(argv)
    # 与 train_policy_lora 的默认像素口径一致（448×256 内容，min=max 锁死尺寸）
    a.min_pixels = a.max_pixels = 448 * 256
    arms = parse_arms(a.arms)

    samples, worlds, cls = load_splits(a)
    # 泄漏断言（S2 = 纯感知读出实验）：卡无 [mode]/A*/任务卡；数值旁路固定 7 维；
    # 数据集若混入 A* 路径或任务卡，直接拒绝运行（不许「读进来却不小心用上」）。
    from policy_text import assert_card_clean, build_policy_text
    _s0 = samples[0]
    assert_card_clean(build_policy_text(_s0.get("wp"), _s0.get("topo"), _s0.get("body")))
    # 2026-11-20：从 7 放宽到 {7,8}。第 8 维 = 历史转向率 body_omega。
    # 仍然禁止 mode / A* / 任务卡进入数值旁路（下面的 assert_card_clean 与 guide 检查负责）。
    _ndim = len(numeric7(_s0))
    assert _ndim in (7, 8), "数值旁路维数必须是 7 或 8（v2 卡 + 可选 body_omega），实测 %d" % _ndim
    _n_guide = sum(1 for s in samples if s.get("path") or s.get("guide"))
    if _n_guide:
        raise SystemExit("数据集含 A*/任务卡字段（path/guide）%d 条；S2 纯感知读出实验拒绝读取"
                         % _n_guide)
    # ⚠️ 2026-11-21 修：折划分必须与**初始化种子**解耦。
    # 早先折也用 a.seed 打乱 => 每个 seed 的测试世界完全不同，
    # 于是「同 seed 配对比较」实际上在比不同的世界划分，配对 t 检验不成立。
    # 现在 --fold-seed 单独控制折划分（默认 0 = 所有 seed 共用同一套折），
    # --seed 只控制参数初始化 / 采样顺序，配对才有意义。
    folds = make_folds(worlds, a.folds, int(getattr(a, "fold_seed", 0)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.extract_hidden:
        if a.manifest:
            rows = json.loads(Path(a.manifest).read_text(encoding="utf-8"))["rows"]
            samples = [samples[int(r["index"])] for r in rows]
        elif a.n_windows:
            rows = stratified_manifest(worlds, cls, folds, a.n_windows, a.seed)
            samples = [samples[int(r["index"])] for r in rows]
        idx = extract_hidden(a, samples, Path(a.hidden_cache))
        print("[hidden] %s  bytes=%d  extract_s=%.1f  hash=%s"
              % (a.hidden_cache, idx["total_bytes"], idx["extract_s"], idx["hash"]))
        return

    cache_index = json.loads((Path(a.cache) / "index.json").read_text(encoding="utf-8"))

    # 2026-11-19：**启动即断言**缓存的历史帧间隔与当前环境一致。
    # 旧缓存 index 里没有这个字段 ⇒ 按 0.2 处理（当时唯一可能的值），但仍要核对：
    # 若当前 env 不是 0.2，则直接报错，绝不让它静默当成匹配。
    from policy_histframe import HISTORY_FRAME_S as _HFS
    _pl = cache_index.get("payload") or {}
    _cache_hfs = _pl.get("history_frame_s", None)
    if _cache_hfs is None:
        _cache_hfs = 0.2      # 旧缓存的唯一可能值
        _legacy = True
    else:
        _legacy = False
    if abs(float(_cache_hfs) - float(_HFS)) > 1e-6:
        raise SystemExit(
            "历史帧间隔不匹配：缓存=%.2fs（%s） vs 环境 VRC_HISTORY_FRAME_S=%.2fs\n"
            "  缓存目录：%s\n"
            "  请用当前间隔重抽缓存，或把环境变量改回缓存对应的值。\n"
            "  ⚠️ 静默复用会导致「训练口径与缓存不一致」而不报错。"
            % (float(_cache_hfs), "旧缓存，按 0.2 处理" if _legacy else "index 记录",
               float(_HFS), a.cache))
    print("[cache] history_frame_s = %.2fs (%s) == env OK"
          % (float(_cache_hfs), "legacy->0.2" if _legacy else "index"), flush=True)
    tokens = load_tokens(Path(a.cache), cache_index, samples)
    num_raw = np.array([numeric7(s) for s in samples], dtype=np.float32)

    # 回退比例（2026-11-19）：prev_ok=False 表示「没取到历史帧，回退成当前帧」，
    # 等价于悄悄喂 [cur, cur]。不同 history_frame_s 之间必须带这个数才能比较。
    _prev_ok = np.array([bool(s.get("prev_ok", True)) for s in samples], dtype=bool)
    hist_fallback = dict(n=int(len(_prev_ok)),
                         n_fallback=int((~_prev_ok).sum()),
                         rate=float((~_prev_ok).mean()),
                         history_frame_s=float(__import__("policy_histframe").HISTORY_FRAME_S))
    print("[hist] fallback %d/%d = %.2f%%  (history_frame_s=%.2fs)"
          % (hist_fallback["n_fallback"], hist_fallback["n"],
             100.0 * hist_fallback["rate"], hist_fallback["history_frame_s"]), flush=True)
    if a.numeric_mode == "no_topo":
        # numeric7 = [wp0, wp1, topo0, topo1, topo2, body0, body1] → 去掉 topo 3 维
        num_raw = num_raw[:, [0, 1, 5, 6]]
    use_trav = bool(a.add_trav) or any(k in TRAV_ARMS for k, _, _ in arms)
    trav_miss = 0
    if use_trav:
        trav, trav_miss = trav_features(samples)
        if trav_miss:
            raise SystemExit("trav8x4 缺标签 %d/%d 窗：数据集 %s 需先跑 "
                             "build_traversability_labels.py"
                             % (trav_miss, len(samples), a.dataset))
        num_raw = np.hstack([num_raw, trav])
    act = np.stack([s["act"] for s in samples]).astype(np.float32)
    mask = np.stack([s["mask"] for s in samples]).astype(np.float32)

    # 抽样：显式 manifest（两臂共用）优先，否则按 世界×类别×折 分层
    if a.manifest:
        rows = json.loads(Path(a.manifest).read_text(encoding="utf-8"))["rows"]
        sel = np.array([int(r["index"]) for r in rows], dtype=np.int64)
    elif a.n_windows and a.n_windows < len(samples):
        rows = stratified_manifest(worlds, cls, folds, a.n_windows, a.seed)
        sel = np.array([int(r["index"]) for r in rows], dtype=np.int64)
        if a.manifest_out:
            def _fold_of(i):
                for _fi, _ws in enumerate(folds):
                    if worlds[i] in set(list(_ws)):
                        return _fi
                return -1

            Path(a.manifest_out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.manifest_out).write_text(json.dumps(dict(
                n=int(len(sel)), seed=a.seed, folds=a.folds,
                definition="world × cls × fold 分层（最大余数法）",
                rows=[dict(index=int(i), world=str(worlds[i]), cls=str(cls[i]),
                           fold=_fold_of(i),
                           sample_id="%s|%.4f" % (samples[i]["sid"],
                                                  float(samples[i]["t"]))) for i in sel]),
                ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        sel = np.arange(len(samples))

    sub = samples
    w_sub, c_sub = worlds[sel], cls[sel]
    act_s, mask_s = act[sel], mask[sel]
    num_s = num_raw[sel]
    row = tokens["row_of"][sel]
    tok_big = tokens["big"]
    ids_sub = np.array(["%s|%.4f" % (s["sid"], float(s["t"])) for s in samples], dtype="U48")
    ids_sel = ids_sub[sel]     # ⚠️ te 是**子集位置**索引，元数据必须先切片再交给 run_fold
    # 停止条件探针需要的列（dump 时一并落盘）：本体速度模长 + 上一拍速度（0.2 s 前）
    _bs = np.array([float(np.linalg.norm(s.get("body") or (0.0, 0.0))) for s in samples],
                   dtype=np.float32)
    _bvx = np.array([float((s.get("body") or (0.0, 0.0))[0]) for s in samples],
                    dtype=np.float32)
    _bvz = np.array([float((s.get("body") or (0.0, 0.0))[1]) for s in samples],
                    dtype=np.float32)
    _pbs = np.zeros_like(_bs)
    _last, _prev = None, 0.0
    for _i, _s in enumerate(samples):
        if _s["sid"] != _last:
            _prev = _bs[_i]
            _last = _s["sid"]
        _pbs[_i] = _prev
        _prev = _bs[_i]
    extra_cols = dict(body_speed=_bs, prev_body_speed=_pbs, body_vx=_bvx, body_vz=_bvz)
    extra_cols = {k: v[sel] for k, v in extra_cols.items()}   # 同上：按子集顺序切片
    # 视觉臂共用同一份 (n,112,1024)：row 是恒等排列时直接引用，避免再复制 5.29 GB
    vis_b = tok_big if np.array_equal(row, np.arange(len(row))) else tok_big[row]

    summary = {"config": dict(dataset=a.dataset, model=a.model, cache=a.cache,
                              hist_fallback=hist_fallback,
                              cache_hash=cache_index.get("hash"),
                              n_windows=int(len(sel)), arms=a.arms,
                              arm_specs=[dict(arm=ARM_LABELS.get(k, k), key=k,
                                              readout=kind, stop_head=bool(us))
                                         for k, kind, us in arms],
                              folds=a.folds,
                              seed=a.seed, epochs=a.epochs, batch=a.batch, lr=a.lr,
                              weight_decay=a.weight_decay, stop_weight=a.stop_weight,
                              q_dim=a.q_dim, n_query=a.n_query,
                              manifest=a.manifest or None,
                              card_version=2, numeric_dim=int(num_s.shape[1]),
                              numeric_mode=a.numeric_mode,
                              num_extra=("trav8x4(32三态+valid_ratio+nearest)/34" if use_trav
                                         else None),
                              trav_version=(TRAV_VERSION if use_trav else None),
                              trav_missing=int(trav_miss),
                              mode_in_input=False, astar_in_input=False,
                              folds_definition="world sorted -> seed shuffle -> array_split",
                              cache_spec=cache_index.get("spec"),
                              cache_bytes=cache_index.get("total_bytes")),
               "arms": {}, "folds": [], "stop_thresholds": {},
               "caveats": [
                   "特征缓存训练与全模型前向等价（视觉塔/主干冻结），但本轮无图像增广",
                   "inner holdout（训练折内留一个世界）同时用于早停与 stop 阈值选择；测试折从不参与",
                   "mse12_raw 与 mse12_exec 不是同口径：exec 把命中窗口整块置零，被 false-stop 主导，只按类别拆开看",
                   "stop 阈值逐折不同（来自训练折内留出世界的 idle-F1 最大点），部署必须用同一折对应值",
                   "5,000 窗配对臂的评估子集小于全量，逐折噪声更大；归因只看配对组",
                   "A 臂（无 stop head）的 stop_recall_exec / stop_precision / false_stop_rate 恒为 None，只能叫读出结果，不得算停止能力",
               ]}

    hidden = None
    if any(kind in ("last_token", "last_mlp") for _, kind, _ in arms):
        hdir = Path(a.hidden_cache)
        hid_index = json.loads((hdir / "index.json").read_text(encoding="utf-8"))
        # 末位 hidden 缓存只覆盖 manifest 子集，必须按 sel 顺序取
        hidden = load_hidden(hdir, hid_index, [samples[int(i)] for i in sel])

    for fi, test_worlds in enumerate(folds):
        te = np.where(np.isin(w_sub, test_worlds))[0]
        tr_all = np.where(~np.isin(w_sub, test_worlds))[0]
        # 训练折内留一个世界做早停（与 ridge 的 alpha 选法同一纪律）
        hold = sorted(set(w_sub[tr_all].tolist()))[0]
        inner = tr_all[np.where(w_sub[tr_all] == hold)[0]]
        tr = np.setdiff1d(tr_all, inner)
        if len(te) == 0 or len(tr) == 0 or len(inner) == 0:
            print("[fold %d] 空折（train %d / inner %d / eval %d），跳过"
                  % (fi, len(tr), len(inner), len(te)))
            continue
        mu, sd = num_s[tr].mean(0), num_s[tr].std(0) + 1e-8
        num_std = (num_s - mu) / sd
        for arm_key, kind, use_stop in arms:
            if kind in ("last_token", "last_mlp"):
                if hidden is None:
                    raise SystemExit("需要 --hidden-cache（先跑 --extract-hidden）")
                vis = hidden
            elif kind == "numeric":
                vis = np.zeros((len(sel), 1), dtype=np.float32)   # 不读视觉
            else:
                vis = vis_b
            cfg = dict(fold=fi, worlds_test=list(test_worlds), seed=a.seed + fi,
                       epochs=a.epochs, patience=a.patience, batch=a.batch,
                       lr=a.lr, weight_decay=a.weight_decay,
                       stop_hidden=a.stop_hidden, stop_weight=a.stop_weight,
                       q_dim=a.q_dim, n_query=a.n_query, use_stop=use_stop,
                       pos_emb=bool(getattr(a, "vision_pos_emb", False)),
                       loss_channels=int(getattr(a, "loss_channels", 2)),
                       omega_steps=int(getattr(a, "omega_steps", 0) or 0),
                       omega_residual=bool(getattr(a, "omega_residual", False)),
                       standardize=bool(getattr(a, "standardize", False)),
                       device=str(getattr(a, "device", "cpu")),
                       num_dim=int(num_s.shape[1]))
            r = run_fold(arm_key, kind, {"vis": vis, "num": num_std}, act_s, mask_s,
                         c_sub, tr, te, inner, cfg,
                         ids=ids_sel, worlds=w_sub,
                         dump_dir=(a.dump_stop or None), extra=extra_cols)
            summary["folds"].append(r)
            summary["stop_thresholds"].setdefault(arm_key, {})[str(fi)] = r["stop_thresh"]
            print("[fold %d] %-8s raw=%.4f idle_raw=%.4f exec=%.4f stopR=%.3f "
                  "prec=%s fsr=%s thr=%s ep=%d params=%d %.1fs"
                  % (fi, r["arm_label"], r["mse12_raw"],
                     r["idle_mse12_raw"] or float("nan"),
                     r["mse12_exec"] if r["mse12_exec"] is not None else float("nan"),
                     r["stop_recall_exec"] or 0,
                     "%.3f" % r["stop_precision"] if r["stop_precision"] is not None else "-",
                     "%.3f" % r["false_stop_rate"] if r["false_stop_rate"] is not None else "-",
                     "%.2f" % r["stop_thresh"] if r["stop_thresh"] is not None else "-",
                     r["best_epoch"], r["params"], r["elapsed_s"]), flush=True)

    for arm_key, kind, use_stop in arms:
        rr = [f for f in summary["folds"] if f["arm"] == arm_key]
        if not rr:
            continue

        def _col(name):
            return [x[name] for x in rr]

        def _ms(vals):
            vals = [v for v in vals if v is not None]
            return (dict(mean=float(np.mean(vals)), std=float(np.std(vals)), folds=vals)
                    if vals else None)

        v = np.array([x["mse12_raw"] for x in rr])
        summary["arms"][arm_key] = dict(
            arm_label=ARM_LABELS.get(arm_key, arm_key), readout=kind,
            stop_capable=bool(use_stop),
            mse12_raw=dict(mean=float(v.mean()), std=float(v.std()),
                           folds=[float(x) for x in v]),
            mse12_exec=_ms(_col("mse12_exec")),
            idle_mse12_raw=_ms(_col("idle_mse12_raw")),
            idle_mse12_exec=_ms(_col("idle_mse12_exec")),
            stop_thresh=_col("stop_thresh"),
            stop_thresh_source=STOP_THRESH_SOURCE,
            stop_recall_raw=_ms(_col("stop_recall_raw")),
            stop_recall_exec=_ms(_col("stop_recall_exec")),
            stop_recall_head=_ms(_col("stop_recall_head")),
            stop_precision=_ms(_col("stop_precision")),
            false_stop_rate=_ms(_col("false_stop_rate")),
            stop_recall_source="action_head_first8_all_channels<V_STILL_idle_windows",
            params=int(rr[0]["params"]), n_folds=len(rr),
            by_class_raw={c: float(np.mean([x["by_class_raw"].get(c, float("nan"))
                                            for x in rr]))
                          for c in sorted(set().union(*[set(x["by_class_raw"]) for x in rr]))},
            by_class_exec=({c: float(np.mean([x["by_class_exec"][c] for x in rr]))
                            for c in sorted(set().union(*[set(x["by_class_exec"]) for x in rr]))}
                           if all(x["by_class_exec"] for x in rr) else None),
            elapsed_s=[x["elapsed_s"] for x in rr])
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    # 阈值是逐折的训练折产物，写回配对 manifest 供部署/复算取用
    if a.manifest and Path(a.manifest).exists():
        mf = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
        mf["stop_thresholds"] = summary["stop_thresholds"]
        mf["stop_thresh_source"] = STOP_THRESH_SOURCE
        Path(a.manifest).write_text(json.dumps(mf, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print("[done] %s" % (out / "summary.json"))


if __name__ == "__main__":
    main()
