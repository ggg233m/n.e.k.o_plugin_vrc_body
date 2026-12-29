# -*- coding: utf-8 -*-
"""导航航向历史与基于 OSC 速度的航位推算。"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from .nav_follow import wrap as _wrap


class HeadingTrack:
    """近 ~1 s 的 (时刻, 展开 yaw)，给 ``DeadReckoner`` 按**积分区间中点**取朝向。

    为什么另起一份而不是复用感知循环里的 ``yaw_hist``（0.25 s，给转速用）：积分区间要
    覆盖到上一个位姿周期，跨静默时还可能更长；两处口径不同，各留各的，互不改对方的窗口。

    只记 (t, yaw)，不记整帧旋转：积分只要基向量 [:,0]，一个标量够。yaw 在这里**展开**
    （跨 ±π 累加），插值才不会在 ±π 附近跳变。
    """

    def __init__(self, span_s: float = 1.0) -> None:
        self.span = float(span_s)
        self._t: list[float] = []
        self._y: list[float] = []

    def push(self, t: float, yaw: float) -> None:
        t = float(t)
        if self._t and t <= self._t[-1]:
            # 时钟回退 / 重复 tick：只改最后一点，不制造非单调序列（np.interp 要求升序）。
            self._t[-1], self._y[-1] = t, float(yaw)
            return
        y = float(yaw)
        if self._y:
            y = self._y[-1] + _wrap(y - self._y[-1])
        self._t.append(t)
        self._y.append(y)
        while len(self._t) > 2 and self._t[-1] - self._t[0] > self.span:
            self._t.pop(0)
            self._y.pop(0)

    def at(self, t: float) -> float | None:
        """t 处的朝向（弧度）；落在已知区间之外返回 None（调用方退回当前朝向）。"""
        if len(self._t) < 2 or not (self._t[0] <= t <= self._t[-1]):
            return None
        return float(np.interp(t, self._t, self._y))

    def span_s(self) -> float:
        """当前覆盖时长（秒）。自检用：远小于一个位姿周期说明历史没在喂。"""
        return 0.0 if len(self._t) < 2 else self._t[-1] - self._t[0]


class DeadReckoner:
    """OSC 本地速度（ZOH 前值保持）× HMD 朝向 → 地图系位姿（追踪米）。

    积分到 now，超出最后一个样本的部分按前值外推（VRChat 速度是变化驱动的，静默 = 没变）。
    迟到样本（时间戳早于已积分时刻）只从现在起生效，不回改历史。

    ``osc_lag_s``：t 时刻身体的运动在 t+lag 才由 OSC 报出，积分结果是 lag 之前的位置，
    所以输出 = 积分位置 + 当前速度 × lag（只加在输出上，不写回积分）。旧实现把积分终点
    推到 now+lag，但迟到样本同样从 now+lag 起生效，两者相互抵消，等于没补。
    代价：起步/停下时输出沿运动方向跳 v×lag（跑步约 0.5 m）。

    ## 非零速度的 ZOH 外推必须封顶（2026-10 静止漂移修复）

    VelocityX/Z 是**变化驱动、没有心跳**的通道：静止不发包，匀速也不发包，所以
    "静默"在信息上等于"速度没变"——**但只在短时间内成立**。实测（Docs/SLAM米制复测报告
    2026-09-24 §3.1，以及 navmesh_recordings/20260929_045615 回放）需要拿非零速度跨空档
    外推的空档全部 ≤ 2.03 s；超过 1 s 的空档里前速度几乎全是 0（真的停住了）。

    旧实现对静默**无上限**外推。丢掉"停下"那个 0 包（UDP 丢包、Avatar 切换、追踪丢失、
    断网）时，最后一个非零速度会被永远积分下去：0.4 m/s 静默 1 小时 = 虚增 1.4 km 路程，
    位姿沿最后运动方向一路"飘"，关键帧与回环被这条假路程带着连发。这就是现场看到的
    "人没动、OSC 路程一直在涨"。

    所以给外推封顶：``zoh_max_s`` 内按满速外推（协议语义），之后在 ``zoh_fade_s`` 内线性
    淡出到 0，再往后完全停止积分。**被丢掉的那段路程照实计数**（``holdout_m`` /
    ``holdout_s``）并进 status()，既不静默改数，也不假装"本来就该是 0"。真正的匀速长走
    每 ~0.09 s 就有新报文（20260929 录制实测 ~11.7 Hz），碰不到这个上限。
    """

    def __init__(self, world_scale: float, osc_lag_s: float = 0.12, *,
                 zoh_max_s: float = 2.5, zoh_fade_s: float = 1.0, speed_scale: float = 1.0,
                 enable_vertical: bool = False,
                 heading_at: Callable[[float], float | None] | None = None) -> None:
        self.enable_vertical = bool(enable_vertical)
        self._grounded = True
        self.s = float(world_scale)
        self.k = float(speed_scale)     # OSC 速度 → 实际速度 的系数（见 OnlineNavConfig.osc_speed_scale）
        self.lag = float(osc_lag_s)
        # 朝向取样器：传入则每个积分子段按**该段中点**的朝向旋转（见 _basis_at）。None = 旧行为。
        self._heading_at = heading_at
        self.heading_segments = 0       # 用历史朝向积分的段数（自检：接线掉了会一直是 0）
        self.heading_fallbacks = 0      # 退回当前朝向的段数（启动头几帧、位姿长空档）
        self.zoh_max = max(0.0, float(zoh_max_s))
        self.zoh_fade = max(0.0, float(zoh_fade_s))
        self.xy = np.zeros(2)
        self.dist_m = 0.0            # OSC 路程，世界米
        # 竖向：VelocityY 的 ZOH 积分（世界米，正 = 上）。**默认恒 0**：
        #   ``enable_vertical`` 打开才积分。为什么默认关：
        #   ① ``VelocityY`` 是变化驱动，静止不发包 ⇒ 需要单独的 ZOH 逻辑（与水平不同）；
        #   ② ``Grounded=True`` 时脚下就是地面，z 必须回 0，否则台阶误差会永久累积；
        #   ③ 开启后 ``T_dr[2,3]`` 不再恒 0，会改变位姿图与导出的行为（见 nav_loop enable_z）。
        #   2026-10-28 实测（`20261026_184318`）：11 次台阶事件、每次落差 5–7 cm、
        #   净位移 −0.682 m —— 这些在 ``T[2,3]`` 里**全部是 0**。
        self.z_m = 0.0               # 竖向位移（世界米）
        self.vy = 0.0                # 最后一个 VelocityY 样本（世界米/秒）
        self.vy_at: float | None = None
        self._grounded = True        # 来自 OSC Grounded；True 时 z 回 0
        self.holdout_s = 0.0         # 因静默超上限而**没有**积分的时长（秒）
        self.holdout_m = 0.0         # 同上，按最后速度折算的**没算进去**的路程（世界米）
        self._v = (0.0, 0.0)         # (vx 右, vz 前)，世界米/秒
        self._v_at: float | None = None   # 最后一个速度样本的 OSC 时刻
        # 本会话里"被新报文证明当时确实在动"的静默段最长多长（两端速度都非零的空档）。
        # 它是 zoh_max_s 该取多少的**现场读数**：实测恒速走的中位间隔 16 ms、最长 0.16 s，
        # 若这个数逼近 osc_zoh_max_s，说明该 Avatar 的回传比录制时更慢，该调大上限。
        self.max_legit_gap_s = 0.0
        self._t: float | None = None
        self._last_ts = -math.inf
        self.samples = 0

    @property
    def last_sample_at(self) -> float | None:
        """最后一个被接受的 OSC 速度样本时刻（None = 一个都没有）。"""
        return self._v_at

    def update(self, t_now: float, r_ob: np.ndarray, osc: Sequence[dict[str, Any]],
               heading_at: Callable[[float], float | None] | None = None) -> np.ndarray:
        self._heading_at = heading_at if heading_at is not None else self._heading_at
        fwd = np.array([r_ob[0, 0], r_ob[1, 0]], float)
        n = float(np.hypot(*fwd))
        fwd = fwd / n if n > 1e-6 else np.array([1.0, 0.0])
        right = np.array([fwd[1], -fwd[0]])
        target = float(t_now)
        if self._t is None:
            self._t = target
        for item in osc:
            ts = float(item.get("timestamp", -math.inf))
            if ts <= self._last_ts:
                continue
            # 竖向：VelocityY 的 ZOH 积分。**与水平共用同一条循环**，因为它们来自
            # 同一批 OSC 报文 —— 分开扫会多一遍遍历，还会让两者的时刻基准不一致。
            if self.enable_vertical:
                vy = item.get("velocity_y")
                if vy is not None and math.isfinite(float(vy)):
                    # ZOH：先用**旧速度**积分到新样本时刻，再切到新速度。
                    # 与水平 `_advance` 的顺序一致 —— 写反了就把整个下落积分成 0。
                    self._advance_z(max(min(ts, target), self._t))
                    self.vy = float(vy) * self.k
                    self.vy_at = ts
            vx, vz = item.get("velocity_x"), item.get("velocity_z")
            if vx is None or vz is None or not (math.isfinite(vx) and math.isfinite(vz)):
                continue
            # 这段静默是被"新报文速度仍非零"证明当时确实在动的 → 一次合法的 ZOH 外推，
            # 记下来做封顶阈值的现场对照（不能说它一定全对：中途滞空也会这样）。
            if self._v_at is not None and math.hypot(vx, vz) > 0.05:
                self.max_legit_gap_s = max(self.max_legit_gap_s, ts - self._v_at)
            self._advance(min(max(ts, self._t), target), fwd, right)
            self._v = (float(vx) * self.k, float(vz) * self.k)
            self._v_at = ts
            self._last_ts = ts
            self.samples += 1
        self._advance(target, fwd, right)
        if self.enable_vertical:
            self._advance_z(target)
        T = np.eye(4)
        T[:3, :3] = r_ob
        vx, vz = self._v
        # OR-13：ZOH 冻结/淡出期间按当前权重衰减前馈项（保留 self._v 供 _pose_trust 冻结判定），
        # 避免静默超上限后原地转头把残余 v * lag 旋成假圆弧。
        w = self._hold_weight(target)
        T[:2, 3] = self.xy + (vz * fwd + vx * right) * (self.lag * w) / self.s
        if self.enable_vertical:
            # 🔴 2026-10-28：把竖向位移写进 T[2,3]。之前**恒 0** —— 位姿完全不含
            # 竖直信息（759 帧 std=0.000），导致位姿图的 z 维没有里程边、
            # 导出的点云没有竖向基准。见 ``Docs/Z维进图…`` 与 ``enable_z``。
            #
            # Grounded=True 时脚下就是地面：z 回 0（台阶误差不能永久累积）。
            # Grounded=False 时继续积分（跳跃/下落期间 z 仍要动）。
            if self._grounded:
                self.z_m = 0.0
            T[2, 3] = self.z_m / self.s    # 世界米 → 追踪米
        return T

    def _advance_z(self, t_to: float) -> None:
        """把 [vy_at, t_to] 的竖向位移按当前 ``self.vy`` ZOH 积分进去（世界米）。

        与水平不同的地方：**没有 holdout/fade** —— 竖直运动只发生在跳/落/台阶，
        持续时间短（实测最长 0.2 s），不会出现「静默 1 小时」这种水平才有的灾难。
        Grounded=True 时由调用方走 z=0 路径，这里跳过积分。
        """
        if self.vy_at is None:
            self.vy_at = t_to
            return
        dt = float(t_to) - float(self.vy_at)
        if dt <= 0:
            return
        self.z_m += self.vy * dt
        self.vy_at = t_to

    def _hold_dt(self, a: float, b: float) -> float:
        """[a,b] 里"有报文支撑"的等效时长：静默 ≤ ``zoh_max_s`` 全给，之后线性淡出到 0。

        权重 w(τ)（τ = 距最后一个样本的时长）：≤M 取 1，M→M+F 之间 1→0 线性，之后取 0。
        返回 ∫w dτ 的闭式解，不是采样近似。
        """
        m, f = self.zoh_max, self.zoh_fade
        if self._v_at is None or m <= 0.0 or f <= 0.0:
            return b - a

        def _area(u: float) -> float:
            if u <= m:
                return u
            if u >= m + f:
                return m + 0.5 * f
            return m + ((m + f) * (u - m) - 0.5 * (u * u - m * m)) / f

        return min(max(_area(b - self._v_at) - _area(a - self._v_at), 0.0), b - a)

    def _hold_weight(self, t: float) -> float:
        """时刻 ``t`` 处相对最后速度样本的 ZOH 衰减权重 w(τ) ∈ [0, 1]，与 ``_hold_dt`` 同口径。"""
        m, f = self.zoh_max, self.zoh_fade
        if self._v_at is None or m <= 0.0 or f <= 0.0:
            return 1.0
        u = float(t) - self._v_at
        if u <= m:
            return 1.0
        if u >= m + f:
            return 0.0
        return (m + f - u) / f

    def _basis_at(self, a: float, b: float, fwd: np.ndarray, right: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
        """积分区间 [a,b] 该用哪组基向量。

        VelocityX/Z 是**角色局部系**（实测：atan2(vx,vz) 的直方图尖峰钉在 0°/±90°/180°，
        与 HMD 航向的圆相关 ≤0.19 ⇒ 不是世界系）。局部系向量要落到地图里，必须乘
        **它被测量那一刻**的朝向，而不是处理它那一刻的朝向。旧实现整批样本共用 update()
        入口那一帧的朝向 —— 系统性地"偏超前"：转身时把早先那段位移多转了一点，
        解析量级 ½·v·ω·ΔT·δ（跑步 + 转身约 8 cm / 0.5 s）。取区间中点是一阶精度，
        与离线原型（.tmp/dr_lag_sweep3.py 的 exact 列）同口径。

        没有取样器（旧行为）或它返回 None（启动头几帧、位姿长空档）时退回传入的当前基，
        两种计数分开记，接线掉了表现为 heading_segments 一直是 0。
        """
        if self._heading_at is None:
            return fwd, right
        psi = self._heading_at(0.5 * (a + b))
        if psi is None:
            self.heading_fallbacks += 1
            return fwd, right
        c, s = math.cos(psi), math.sin(psi)
        # 与 update() 同约定：fwd = 基向量 [:,0] = (cos, sin)，right = [:,1] = (sin, -cos)。
        self.heading_segments += 1
        return np.array([c, s]), np.array([s, -c])

    def _advance(self, t: float, fwd: np.ndarray, right: np.ndarray) -> None:
        dt = t - float(self._t)
        if dt <= 0.0:
            return
        vx, vz = self._v
        speed = math.hypot(vx, vz)
        kept = dt if (speed <= 0.0 or self._v_at is None) else self._hold_dt(float(self._t), t)
        # 只在**真正积分的那一段**上取朝向：被封顶丢掉的尾部不该进中点。
        seg_fwd, seg_right = self._basis_at(float(self._t), float(self._t) + kept, fwd, right)
        self.xy = self.xy + (vz * seg_fwd + vx * seg_right) * kept / self.s
        self.dist_m += speed * kept
        dropped = dt - kept
        if dropped > 0.0:
            # 静默太久，后面这段"位移"没有任何证据支撑：只记账，不积分。
            self.holdout_s += dropped
            self.holdout_m += speed * dropped
        self._t = t
