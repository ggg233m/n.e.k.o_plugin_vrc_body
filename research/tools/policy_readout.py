# -*- coding: utf-8 -*-
"""S2 读出模块：4-query 视觉读出 与 additive / gated fusion（2026-11-06）。

为什么单独成文件
----------------
训练侧（``train_policy_lora``）与推理侧（``policy_runtime``）必须用**同一份**
实现与**同一套**输入契约，否则又是一个「训练喂 A、推理喂 B、形状全对」的静默
错误。本模块只依赖 torch，不 import 任何训练/运行时模块，避免循环 import。

两版读出（用户拍板的 A/B，开关 ``--vision-query`` / ``--fusion``）
-------------------------------------------------------------------
1. ``VisionQueryReadout``：4 个可学习 query 对 112 个视觉 token 做**单头**注意力
   池化，**绕过 LM**，不改 token 序列长度，参数量约 263k：
       vis_proj 1024→256 (262,144) + query 4×256 (1,024) + LayerNorm 512 = 263,680。
   信息瓶颈在 256 维（4×256 输出），而不是 LM 末位 token 那 1024 维里被 24 层
   递归稀释过的一份摘要；代价是完全没有文本/任务卡语义。

2. ``AdditiveFusion``：视觉与数值（body + 因果历史 7 维，**无 mode**）各一个小编码器，
   256 维空间里**相加**（``gated`` 时改成学到的 softmax 门控加权）。
   任务卡与 A* 两个槽位**当前留空**：``task.jsonl`` / ``astar_guidance.jsonl``
   在仓库里不存在（见 registry），不造 0 向量参与训练 —— 否则等于把「缺失」
   这一个状态教会模型。

两者的 ``out_dim`` 都进动作头的 extra 拼接位；``--no-last-token`` 时动作头
不再吃 LM 的末位 hidden。
"""
from __future__ import annotations

import torch
import torch.nn as nn

NUMERIC_DIM = 7          # wp dx/dz + topo 3 + body vx/vz（2026-11-06 去 mode：8→7）
VIS_DIM = 1024           # 视觉塔输出维度（Qwen3.5-0.8B-S3）
VIS_TOKENS = 112         # 448×256，两帧 temporal merge 后的一条序列

READOUT_KINDS = ("none", "vision_query", "spatial_grid", "additive", "gated")


class VisionQueryReadout(nn.Module):
    """4-query 单头注意力池化：112 视觉 token → 4×q_dim。

    刻意**不用多头**：263k 参数的小模块在小数据上多头的收益抵不过方差；
    单头 + 4 个 query 已经给了 4 条独立的「看哪里」通路。
    """

    def __init__(self, vis_dim: int = VIS_DIM, q_dim: int = 256, n_query: int = 4,
                 n_tokens: int = VIS_TOKENS, pos_emb: bool = False):
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.q_dim = int(q_dim)
        self.n_query = int(n_query)
        self.n_tokens = int(n_tokens)
        self.has_pos_emb = bool(pos_emb)
        self.vis_proj = nn.Linear(self.vis_dim, self.q_dim)
        # 小方差初始化：query 初始近似「均匀看全图」，再由梯度分化
        self.query = nn.Parameter(torch.randn(self.n_query, self.q_dim) * 0.02)
        # 位置编码（2026-11-18）：**必须自己加**。
        # 为什么不能指望 ViT 自带：RoPE 只在注意力内部旋转 q/k，**不会把位置写进输出
        # token 向量**；ViT 输出里残留的位置线索只是浅层卷积局部性与序列聚合的间接残影，
        # 弱到喂不动下游。而 vis_proj 是逐 token 共享的 Linear、注意力池化本身置换等变，
        # 整条链对 token 顺序不敏感 ⇒ 实测 spatial_perm 的 Δ 精确为 0.0000（5/5 折）。
        self.pos_emb = nn.Parameter(torch.randn(self.n_tokens, self.q_dim) * 0.02) \
            if self.has_pos_emb else None
        self.norm = nn.LayerNorm(self.q_dim)
        self.out_dim = self.n_query * self.q_dim

    def forward(self, vis: torch.Tensor) -> torch.Tensor:
        """``vis``: (B, N, vis_dim) 或 (B*N, vis_dim)。返回 (B, out_dim)。"""
        if vis.dim() == 2:
            raise ValueError("VisionQueryReadout 需要 (B,N,D) 的视觉 token，收到 2 维；"
                             "请从 forward hook 捕获后先 reshape")
        kv = self.vis_proj(vis.float())                       # (B, N, q)
        if self.pos_emb is not None:
            if kv.shape[1] != self.pos_emb.shape[0]:
                raise ValueError("位置编码长度 %d != 视觉 token 数 %d；"
                                 "换分辨率/帧数时必须同步 n_tokens"
                                 % (self.pos_emb.shape[0], kv.shape[1]))
            kv = kv + self.pos_emb.unsqueeze(0)               # 逐位置独立参数
        q = self.query.unsqueeze(0).expand(kv.shape[0], -1, -1)   # (B, 4, q)
        att = torch.matmul(q, kv.transpose(1, 2)) / self.q_dim ** 0.5
        w = att.softmax(dim=-1)                               # (B, 4, N)
        out = torch.matmul(w, kv)                             # (B, 4, q)
        return self.norm(out).reshape(kv.shape[0], -1)


class SpatialGridReadout(nn.Module):
    """空间网格读出：保留 8x14 的空间槽位，**不做全局池化**。

    为什么必须这样（2026-11-18 实测）：
      旧 VisionQueryReadout 的输出是 ``softmax(q·kvᵀ) @ kv``，即对所有位置加权求和。
      而 ``(a_j + p_j)`` 一起置换后加权和仍相同（手算置换差 8.9e-08），
      所以**给 kv 加 pos_emb 在数学上不可能带来位置敏感**——实测 spatial_perm 的 Δ
      仍然精确为 0（逐折 -1.6e-5 … +1.9e-6）。位置信息被池化本身抹掉了，不是编码问题。

    做法：把 token 还原成 (H, W) 网格 → 逐槽位降维 → 局部池化到 (oh, ow) → 展平 → 线性。
    这样第 (i,j) 个输出槽位**恒对应画面第 (i,j) 块**，token 顺序被打乱时输出必然改变。
    """

    def __init__(self, vis_dim: int = VIS_DIM, out_dim: int = 256,
                 grid: tuple = (8, 14), out_grid: tuple = (8, 14), proj_dim: int = 64,
                 slot_dropout: float = 0.0):
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.out_dim = int(out_dim)
        self.grid_h, self.grid_w = int(grid[0]), int(grid[1])
        self.og_h, self.og_w = int(out_grid[0]), int(out_grid[1])
        if self.grid_h * self.grid_w != VIS_TOKENS:
            raise ValueError("网格 %dx%d=%d 与 VIS_TOKENS=%d 不符"
                             % (self.grid_h, self.grid_w,
                                self.grid_h * self.grid_w, VIS_TOKENS))
        self.proj = nn.Linear(self.vis_dim, int(proj_dim))
        self.norm = nn.LayerNorm(int(proj_dim))
        # 槽位 dropout：整槽位丢弃（Dropout2d 语义），直接针对「按位置记忆动作统计」假设。
        self.slot_dropout = float(slot_dropout or 0.0)
        self.drop = nn.Dropout2d(self.slot_dropout) if self.slot_dropout > 0 else None
        flat = int(proj_dim) * self.og_h * self.og_w
        self.fc = nn.Linear(flat, self.out_dim)
        self.out_features = int(out_dim)

    def forward(self, vis: torch.Tensor) -> torch.Tensor:
        if vis.dim() == 2:
            raise ValueError("SpatialGridReadout 需要 (B,N,D) 的视觉 token")
        B, N, _ = vis.shape
        if N != VIS_TOKENS:
            raise ValueError("token 数 %d != %d" % (N, VIS_TOKENS))
        x = self.norm(self.proj(vis.float()))                     # (B,N,p)
        x = x.transpose(1, 2).reshape(B, -1, self.grid_h, self.grid_w)  # (B,p,H,W)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (self.og_h, self.og_w))
        if self.drop is not None:
            x = self.drop(x)          # (B,p,oh,ow) -> 整槽位置零
        return self.fc(x.reshape(B, -1))


class AdditiveFusion(nn.Module):
    """视觉 / 数值 各自小编码器 → 相加（gated 时学门控）。

    任务卡与 A* 槽位留空（当前无数据），字段见 ``slots``；留空不等于喂 0，
    而是**不参与**，这样将来接上时只需新增编码器，不改变已有两路的语义。
    """

    def __init__(self, vis_dim: int = VIS_DIM, num_dim: int = NUMERIC_DIM,
                 out_dim: int = 256, gated: bool = False):
        super().__init__()
        self.gated = bool(gated)
        self.vis_enc = nn.Linear(int(vis_dim), int(out_dim))
        self.num_enc = nn.Sequential(
            nn.Linear(int(num_dim), 64), nn.SiLU(), nn.Linear(64, int(out_dim)))
        self.norm = nn.LayerNorm(int(out_dim))
        self.gate = nn.Linear(int(out_dim) * 2, 2) if self.gated else None
        self.out_dim = int(out_dim)
        # 尚不存在的两路（任务卡 / A*）。注册成占位名字，方便后续版本对齐。
        self.slots = {"task_card": None, "astar_path": None}

    def forward(self, vis: torch.Tensor, numeric: torch.Tensor | None = None) -> torch.Tensor:
        if vis.dim() == 3:
            vis = vis.float().mean(dim=1)      # 池化到 (B, vis_dim)；均值只是基线，
        else:                                  # 4-query 版本才学「看哪里」
            vis = vis.float()
        if numeric is None:
            raise ValueError("AdditiveFusion 需要 numeric（7 维）输入；"
                             "缺它就等于把数值通道静默置零")
        fv = self.vis_enc(vis)
        fn = self.num_enc(numeric.float())
        if self.gated:
            g = self.gate(torch.cat([fv, fn], dim=-1)).softmax(dim=-1)   # (B, 2)
            out = g[:, 0:1] * fv + g[:, 1:2] * fn
        else:
            out = fv + fn
        return self.norm(out)


def build_readout(kind: str, *, vis_dim: int = VIS_DIM, num_dim: int = NUMERIC_DIM,
                  q_dim: int = 256, n_query: int = 4, out_dim: int = 256,
                  n_tokens: int = VIS_TOKENS, pos_emb: bool = False) -> nn.Module | None:
    """按 ``kind`` 造读出模块。``none`` 返回 None（= 旧路径，不进 extra）。

    ``pos_emb`` 只对 ``vision_query`` 生效；关掉即为 2026-11-18 之前的行为。
    """
    k = str(kind or "none").strip().lower()
    if k in ("none", ""):
        return None
    if k == "vision_query":
        return VisionQueryReadout(vis_dim=vis_dim, q_dim=q_dim, n_query=n_query,
                                  n_tokens=n_tokens, pos_emb=pos_emb)
    if k == "spatial_grid":
        return SpatialGridReadout(vis_dim=vis_dim, out_dim=out_dim)
    if k in ("additive", "gated"):
        return AdditiveFusion(vis_dim=vis_dim, num_dim=num_dim, out_dim=out_dim,
                              gated=(k == "gated"))
    raise ValueError("未知读出类型 %r（可选 %s）" % (kind, READOUT_KINDS))


def needs_numeric(m: nn.Module | None) -> bool:
    return isinstance(m, AdditiveFusion)


def has_pos_emb(m: nn.Module | None) -> bool:
    return bool(isinstance(m, VisionQueryReadout) and m.pos_emb is not None)


def readout_kind(m: nn.Module | None) -> str:
    if isinstance(m, SpatialGridReadout):
        return "spatial_grid"
    if isinstance(m, VisionQueryReadout):
        return "vision_query"
    if isinstance(m, AdditiveFusion):
        return "gated" if m.gated else "additive"
    return "none"


def param_count(m: nn.Module | None) -> int:
    return 0 if m is None else int(sum(p.numel() for p in m.parameters()))


class StopHead(nn.Module):
    """二值停止头：``cls == idle`` 监督，与 ``safety_gate`` **并联**（不替代安全门）。

    2026-11-06 拍板：停止不再是「动作头恰好输出接近 0」，而是一个显式的二分类
    输出；但仍只作为 ``policy_modes.decide_stop`` 的**最后一个**来源，
    estop / stale / safety_gate / 定位门 / nav_state 的优先级都在它之前。
    输入是**与动作头完全相同的**特征向量（读出输出 + 数值拼接），
    所以不引入第二套输入口径。
    """

    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.in_dim = int(in_dim)
        self.fc1 = nn.Linear(self.in_dim, int(hidden))
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(int(hidden), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回 ``(B,)`` logits（未过 sigmoid）。"""
        return self.fc2(self.act(self.fc1(x))).squeeze(-1)


def build_stop_head(in_dim: int, hidden: int = 64, enabled: bool = True):
    return StopHead(in_dim, hidden) if enabled else None


def stop_prob(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits.float())


def stop_label(cls: str) -> float:
    """stop_head 监督：``cls == idle`` → 1。其余（move/trans）→ 0。

    为什么用窗口类别而不是逐步 mask：停止是**块级**语义（这一拍该不该动），
    逐步 mask 只是「标签在录制末尾被截断」，两者不能混。
    """
    return 1.0 if str(cls) == "idle" else 0.0


def schema_fields(m: nn.Module | None, no_last_token: bool = False) -> dict:
    """写进 ``input_schema.json`` 的读出字段（旧 checkpoint 全部取默认 off）。"""
    return {
        "readout": readout_kind(m),
        "readout_dim": int(getattr(m, "out_dim", 0) or 0),
        "vision_query": int(getattr(m, "n_query", 0) or 0),
        "vision_query_dim": int(getattr(m, "q_dim", 0) or 0),
        "no_last_token": bool(no_last_token),
        "use_hidden": not bool(no_last_token),
    }
