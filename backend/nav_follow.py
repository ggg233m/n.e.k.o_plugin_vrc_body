# -*- coding: utf-8 -*-
"""定位融合（OSC 航位推算 + 视觉重定位）与路径跟随（pure pursuit）。

依据 run7 对 run6 地图的离线重定位（2026-09-27，单次运行）：
* 单条重定位给出的对齐，水平偏离中位 0.45 m、p90 1.7 m，偏航 p90 13°，离群约 37%；
* 最长 24 m 没有任何重定位；OSC 航位推算漂移约 2.8% 路程。
所以重定位**不能直接当位置用**：这里把每条重定位变成一个"odom→map 对齐样本"，
在最近一段路程的窗口里取稳健中位、按门限剔除离群，没有新样本时沿用上次对齐，
不确定度按路程线性增长。跟随器按不确定度决定走、减速还是停下等定位。

坐标：odom 系与导航系都是右手、朝向从 +x 逆时针（弧度）。调用方负责把 OSC/HMD
的 yaw 约定换成这个（在线 yaw 符号见 ``pose_math`` 的未决项）。
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

_PATH_ID_COUNTER = itertools.count(1)


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _compose(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """SE(2)：a ∘ b，均为 (x, y, theta)。"""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def _inverse(a: Sequence[float]) -> tuple[float, float, float]:
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], wrap(-a[2]))


@dataclass
class FuserConfig:
    window_m: float = 10.0          # 只用最近这么多路程内的重定位样本
    max_samples: int = 15
    gate_m: float = 1.0             # 离群门限（与 3σ 取大）
    gate_yaw_rad: float = math.radians(15.0)
    init_agree_m: float = 0.8       # 初始化：至少 2 个样本互相落在这个范围内
    init_agree_yaw_rad: float = math.radians(10.0)
    sigma_floor_m: float = 0.25
    drift_per_m: float = 0.028


class RelocFuser:
    def __init__(self, cfg: FuserConfig | None = None) -> None:
        self.cfg = cfg or FuserConfig()
        self._samples: list[tuple[float, tuple[float, float, float]]] = []   # (odom 路程, 对齐)
        self._align: tuple[float, float, float] | None = None
        self._align_sigma = 0.0
        self._align_dist = 0.0      # 对齐最近一次被有效样本支撑时的路程
        self._odom: tuple[float, float, float] | None = None
        self._dist = 0.0
        self.rejected = 0
        self.accepted = 0

    def predict(self, odom_pose: Sequence[float], dist_m: float) -> None:
        """odom 位姿（绝对）与累计路程（OSC，世界米，单调）。"""
        self._odom = (float(odom_pose[0]), float(odom_pose[1]), float(odom_pose[2]))
        self._dist = max(self._dist, float(dist_m))

    def add_reloc(self, map_pose: Sequence[float], odom_pose_at: Sequence[float],
                  dist_at_m: float) -> bool:
        """一条重定位：该帧在地图里的位姿，以及**同一时刻**的 odom 位姿与路程。

        返回是否被采纳（初始化前的样本先缓存，返回 False）。
        """
        align = _compose(map_pose, _inverse(odom_pose_at))
        cfg = self.cfg
        if self._align is not None and self._odom is not None:
            pred = _compose(self._align, self._odom)
            obs = _compose(align, self._odom)
            gate = max(cfg.gate_m, 3.0 * self.sigma_m())
            if (math.hypot(obs[0] - pred[0], obs[1] - pred[1]) > gate
                    or abs(wrap(obs[2] - pred[2])) > max(cfg.gate_yaw_rad, 3.0 * self._yaw_sigma())):
                self.rejected += 1
                return False
        self._samples.append((float(dist_at_m), align))
        self._samples = self._samples[-cfg.max_samples:]
        return self._refit()

    def _window(self) -> list[tuple[float, float, float]]:
        lo = self._dist - self.cfg.window_m
        return [a for d, a in self._samples if d >= lo]

    def _refit(self) -> bool:
        if self._odom is None:
            return False
        cfg = self.cfg
        win = self._window()
        if not win:
            return False
        # 在"当前 odom 位姿映射到地图"这一层比较，和 odom 原点无关（杠杆臂自动计入）。
        pts = np.array([_compose(a, self._odom) for a in win])
        cx, cy = np.median(pts[:, 0]), np.median(pts[:, 1])
        cth = math.atan2(np.median(np.sin(pts[:, 2])), np.median(np.cos(pts[:, 2])))
        d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        dy = np.abs([wrap(t - cth) for t in pts[:, 2]])
        if self._align is None:
            inl = (d <= cfg.init_agree_m / 2) & (dy <= cfg.init_agree_yaw_rad)
            if inl.sum() < 2:
                return False
        else:
            inl = (d <= cfg.gate_m) & (dy <= cfg.gate_yaw_rad)
            if not inl.any():
                return False
        p = pts[inl]
        cur = (float(np.median(p[:, 0])), float(np.median(p[:, 1])),
               math.atan2(float(np.mean(np.sin(p[:, 2]))), float(np.mean(np.cos(p[:, 2])))))
        spread = float(np.median(np.hypot(p[:, 0] - cur[0], p[:, 1] - cur[1])))
        self._align = _compose(cur, _inverse(self._odom))
        self._align_sigma = max(cfg.sigma_floor_m, 1.4826 * spread / math.sqrt(len(p)) + cfg.sigma_floor_m)
        self._align_dist = self._dist
        self.accepted += 1
        return True

    def _yaw_sigma(self) -> float:
        return math.radians(3.0) + self.cfg.drift_per_m * max(0.0, self._dist - self._align_dist) / 5.0

    def sigma_m(self) -> float:
        return self._align_sigma + self.cfg.drift_per_m * max(0.0, self._dist - self._align_dist)

    def estimate(self) -> dict[str, Any]:
        if self._align is None or self._odom is None:
            return {"state": "unknown", "reason": "not_relocalized"}
        x, y, th = _compose(self._align, self._odom)
        return {"state": "localized", "xy": (x, y), "theta": th, "sigma_m": self.sigma_m(),
                "since_reloc_m": self._dist - self._align_dist}

@dataclass
class FollowConfig:
    lookahead_m: float = 0.8
    max_speed: float = 1.0          # OSC 前进量上限（0..1）
    slow_speed: float = 0.4
    speed_scale: float = 1.0        # 全局速度倍率（explore 慢逛可设 < 1.0，goto 默认 1.0）
    min_forward: float = 0.28       # 巡航段最低前进轴下限（~0.80 m/s → ARDY ~0.96 m/s，避开 0.10 死区与 <0.25 m/s 提前刹车）
    approach_floor_remain_m: float = 0.0  # >0 时仅在 remain > 该距离的巡航段施加 min_forward，抵近终点段放开以便制动
    max_turn_rate: float = math.radians(65.0)   # rad/s（自然迈步转身速率，避免 90°/s 甩脚外八）
    turn_in_place_rad: float = math.radians(50.0)
    turn_exit_rad: float = math.radians(22.0)   # 原地转向滞回退出角：转正到 <=22° 再起走，杜绝 50° 边界抖动切段
    goal_tol_m: float = 0.3
    off_path_m: float = 0.6         # 估计位置离路径超过这个就要求重规划
    slow_sigma_m: float = 0.5
    stop_sigma_m: float = 0.9
    scan_turn_rate: float = math.radians(30.0)  # 等定位时原地慢转，换视角找回环


class PathFollower:
    """输出 {state, forward, turn_rate, reason}；``forward`` 是 OSC 前进轴（0..1），
    ``turn_rate`` 是期望偏航角速度（rad/s，逆时针为正）。不发命令、不读栅格，
    只吃 ``NavGrid.plan`` 的路径合约——执行层自己决定怎么变成 OSC/HMD。"""

    def __init__(
        self,
        waypoints: Sequence[Sequence[float]],
        cfg: FollowConfig | None = None,
        *,
        turning_in_place: bool = False,
    ) -> None:
        self.cfg = cfg or FollowConfig()
        self.path = np.asarray(waypoints, float).reshape(-1, 2)
        if len(self.path) < 1:
            raise ValueError("空路径")
        seg = np.diff(self.path, axis=0)
        self._seg_len = np.hypot(seg[:, 0], seg[:, 1]) if len(seg) else np.zeros(0)
        self._cum = np.concatenate([[0.0], np.cumsum(self._seg_len)])
        self._progress = 0.0        # 沿路径弧长，只增不减，防止回头
        self._turning_in_place = bool(turning_in_place)
        self.path_id: int = next(_PATH_ID_COUNTER)

    @property
    def length_m(self) -> float:
        return float(self._cum[-1])

    def _project(self, p: np.ndarray, *, window_fwd: float = 3.0) -> tuple[float, float]:
        """返回 (弧长, 横向距离)，只在当前进度前后一段里找，避免折返路段串线。"""
        best = (self._progress, math.inf)
        for i, L in enumerate(self._seg_len):
            if self._cum[i + 1] < self._progress - 1.0 or self._cum[i] > self._progress + window_fwd:
                continue
            a = self.path[i]
            t = 0.0 if L <= 0 else float(np.clip(np.dot(p - a, self.path[i + 1] - a) / (L * L), 0, 1))
            d = float(np.hypot(*(a + t * (self.path[i + 1] - a) - p)))
            if d < best[1]:
                best = (float(self._cum[i] + t * L), d)
        if len(self._seg_len) == 0:
            best = (0.0, float(np.hypot(*(self.path[0] - p))))
        return best

    def _point_at(self, s: float) -> np.ndarray:
        s = min(max(s, 0.0), self.length_m)
        i = int(np.searchsorted(self._cum, s, side="right") - 1)
        i = min(i, len(self._seg_len) - 1)
        if i < 0:
            return self.path[0].copy()
        L = self._seg_len[i]
        t = 0.0 if L <= 0 else (s - self._cum[i]) / L
        return self.path[i] + t * (self.path[i + 1] - self.path[i])

    def _query_progress(self, p: np.ndarray) -> float:
        """只读前向投影弧长：避免新 PathFollower 刚换入（_progress 仍为 0）或 step() 间隙里
        local_goal / path_ahead 回跳到过期路径起点，且不修改 self._progress。"""
        if not len(self._seg_len):
            return self._progress
        win = 6.0 if self._progress == 0.0 else 3.0
        s, lateral = self._project(p, window_fwd=win)
        if lateral <= max(self.cfg.off_path_m, 1.5):
            return max(self._progress, s)
        return self._progress

    def local_goal(self, xy: Sequence[float], theta: float,
                   lookahead_m: float | None = None) -> tuple[float, float]:
        """当前进度前视点，转到机体系 ``(dx 右, dz 前)`` 米。

        与训练侧 ``build_policy_dataset.waypoint_body`` 同口径：目标取在弧长
        ``progress + lookahead`` 处，再减去当前位置投影到「右/前」两轴；当 ``xy``
        位于路径上且领先 ``_progress`` 时先做只读前向投影，避免换路首拍回跳。
        """
        la = self.cfg.lookahead_m if lookahead_m is None else float(lookahead_m)
        p = np.asarray(xy, float)
        d = self._point_at(self._query_progress(p) + la) - p
        fx, fy = math.cos(theta), math.sin(theta)
        return float(d[0] * fy - d[1] * fx), float(d[0] * fx + d[1] * fy)

    def path_ahead(self, xy: Sequence[str] | Sequence[float], theta: float,
                   steps: int = 3, step_m: float = 0.8) -> list[tuple[float, float]]:
        """沿路径前进 ``k*step_m``（k=1..steps）的机体系点列，给 VLA 看**路径形状**。

        为什么需要（2026-11-02）：VLA 目前只拿到 ``local_goal`` 一个前视点，与 pure-pursuit
        用的是**同一行代码**（见 local_goal 的 docstring）。于是「前面要左拐」「左边有墙」
        这类信息在交接时全部丢失 —— 策略轨迹必然是 A* 的时间重参数化，「不会绕障」是
        输出空间缺转向的直接推论（剖析 §15.17）。给 k 个点，至少要让它看见弯。

        方向与 yaw 约定同 ``local_goal``：返回 (dx 右, dz 前)，米。
        路径比 k*step_m 短时，后面的点钳到终点（不重复填充错误方向）。
        """
        p = np.asarray(xy, float)
        prog = self._query_progress(p)
        fx, fy = math.cos(theta), math.sin(theta)
        out: list[tuple[float, float]] = []
        for k in range(1, int(steps) + 1):
            d = self._point_at(prog + k * float(step_m)) - p
            out.append((float(d[0] * fy - d[1] * fx), float(d[0] * fx + d[1] * fy)))
        return out

    def ardy_chase_snapshot(
        self,
        xy: Sequence[float],
        theta: float,
        *,
        horizon_m: float = 3.6,
        sample_step_m: float = 0.20,
    ) -> dict[str, Any]:
        """提取未来 ``horizon_m`` 内沿 A* 验证路径的机体系局部折线 ``(forward_m, right_m)`` 给 ARDY 追目标。

        以角色当前真实位置 ``(0, 0)`` 为起点平滑并回路径，末端在路径进入视野时精确落在真实终点
        ``self.path[-1]``，以便 ARDY 自行规划过弯倾身、步幅收放与目标点前自然减速停步。
        """
        p = np.asarray(xy, float)
        prog = self._query_progress(p)
        fx, fy = math.cos(float(theta)), math.sin(float(theta))

        def _to_local(q: np.ndarray) -> tuple[float, float]:
            d = q - p
            return (float(d[0] * fx + d[1] * fy), float(d[0] * fy - d[1] * fx))

        s_end = min(self.length_m, prog + max(0.5, float(horizon_m)))
        step = max(0.08, float(sample_step_m))
        pts_local: list[tuple[float, float]] = [(0.0, 0.0)]
        # 当角色因避障或重规划横向偏离 A* 中心线时，按横向偏距拉长并线距离并用三次 Hermite 曲线
        # 沿当前前向切线平滑并回路径，避免在 0.25 m 内形成 55°–70° 急折横拉诱发 ARDY 螃蟹步侧扑；
        # 临近终点（<= 0.85 m）保持紧凑采点以确保到点精度。
        p0_local = _to_local(self._point_at(prog))
        lat_err = abs(p0_local[1])
        rem_from_prog = max(0.0, self.length_m - prog)
        if lat_err > 0.10 and rem_from_prog > 0.85:
            rejoin_m = max(max(0.25, step), min(1.35, rem_from_prog - 0.30, 2.4 * lat_err))
        else:
            rejoin_m = max(0.25, step)
        s_first = min(s_end, prog + rejoin_m)
        if s_first > prog + 0.45:
            p_join = _to_local(self._point_at(s_first))
            p_next = _to_local(self._point_at(min(s_end, s_first + 0.25)))
            tdx, tdy = p_next[0] - p_join[0], p_next[1] - p_join[1]
            tn = math.hypot(tdx, tdy)
            if p_join[0] > 0.30 and tn > 1e-4:
                chord = math.hypot(p_join[0], p_join[1])
                m0_x, m0_y = chord, 0.0
                m1_x, m1_y = (tdx / tn) * chord, (tdy / tn) * chord
                n_seg = max(2, int(round(chord / max(0.18, step))))
                for k in range(1, n_seg):
                    u = k / n_seg
                    u2 = u * u
                    u3 = u2 * u
                    h10 = u3 - 2.0 * u2 + u
                    h01 = -2.0 * u3 + 3.0 * u2
                    h11 = u3 - u2
                    hx = h10 * m0_x + h01 * p_join[0] + h11 * m1_x
                    hy = h10 * m0_y + h01 * p_join[1] + h11 * m1_y
                    if math.hypot(hx - pts_local[-1][0], hy - pts_local[-1][1]) >= 0.04:
                        pts_local.append((float(hx), float(hy)))
        s_cur = s_first
        while s_cur < s_end - 1e-6:
            pt = _to_local(self._point_at(s_cur))
            if math.hypot(pt[0] - pts_local[-1][0], pt[1] - pts_local[-1][1]) >= 0.04:
                pts_local.append(pt)
            s_cur += step
        end_pt = _to_local(self._point_at(s_end))
        if math.hypot(end_pt[0] - pts_local[-1][0], end_pt[1] - pts_local[-1][1]) >= 0.02 or len(pts_local) == 1:
            pts_local.append(end_pt)

        reaches_goal = bool(s_end >= self.length_m - 1e-6)
        goal_local = _to_local(self.path[-1])
        # 以从当前真实位置出发的折线弧长加上视野外余长作为精确剩余行程
        poly_len = sum(
            math.hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(pts_local, pts_local[1:])
        )
        remaining_m = poly_len + max(0.0, self.length_m - s_end)
        # 扫描未来已知路径 1.40 m 内的急弯折点（>=85°），供 ARDY 提前避免在折点前浪费 GPU 预取多余行走段。
        sharp_turn_dist_m: float | None = None
        sharp_turn_rad = 0.0
        if len(pts_local) >= 3:
            cum_l = [0.0]
            dirs_l: list[float] = []
            for a_l, b_l in zip(pts_local, pts_local[1:]):
                df_l, dr_l = b_l[0] - a_l[0], b_l[1] - a_l[1]
                dl = math.hypot(df_l, dr_l)
                cum_l.append(cum_l[-1] + dl)
                dirs_l.append(math.atan2(-dr_l, df_l) if dl > 1e-6 else 0.0)
            def _dir_at(s_q: float) -> float:
                sc = max(0.0, min(cum_l[-1], s_q))
                for idx_l in range(len(dirs_l)):
                    if sc <= cum_l[idx_l + 1] + 1e-9 or idx_l == len(dirs_l) - 1:
                        return dirs_l[idx_l]
                return dirs_l[-1]
            s_probe = 0.15
            max_probe = min(cum_l[-1], 1.40)
            while s_probe <= max_probe + 1e-6:
                d_before = _dir_at(max(0.0, s_probe - 0.30))
                d_after = _dir_at(min(cum_l[-1], s_probe + 0.30))
                d_ang = wrap(d_after - d_before)
                if abs(d_ang) >= math.radians(85.0):
                    sharp_turn_dist_m = float(s_probe)
                    sharp_turn_rad = float(d_ang)
                    break
                s_probe += 0.10
        la_target = self._point_at(prog + self.cfg.lookahead_m)
        lookahead_err_rad = wrap(math.atan2(la_target[1] - p[1], la_target[0] - p[0]) - float(theta))
        return {
            "path_id": int(self.path_id),
            "points_local": tuple(pts_local),
            "goal_local": goal_local,
            "goal_xy_m": (float(self.path[-1][0]), float(self.path[-1][1])),
            "remaining_m": float(remaining_m),
            "reaches_goal": reaches_goal,
            "lookahead_err_rad": float(lookahead_err_rad),
            "turning_in_place": bool(self._turning_in_place),
            "sharp_turn_dist_m": sharp_turn_dist_m,
            "sharp_turn_rad": sharp_turn_rad,
        }

    def step(
        self,
        est: dict[str, Any],
        *,
        local_stop: bool = False,
        turn_in_place_rad: float | None = None,
    ) -> dict[str, Any]:
        cfg = self.cfg
        if local_stop:
            self._turning_in_place = False
            return {"state": "stopped", "forward": 0.0, "turn_rate": 0.0, "reason": "local_obstacle"}
        if est.get("state") != "localized":
            self._turning_in_place = False
            return {"state": "wait_localization", "forward": 0.0, "turn_rate": cfg.scan_turn_rate,
                    "reason": est.get("reason", "localization_unknown")}
        p = np.asarray(est["xy"], float)
        sigma = float(est.get("sigma_m", 0.0))
        dist_to_goal = float(np.hypot(*(self.path[-1] - p)))
        if dist_to_goal <= cfg.goal_tol_m:
            self._turning_in_place = False
            return {"state": "arrived", "forward": 0.0, "turn_rate": 0.0, "reason": "goal_reached",
                    "dist_to_goal_m": dist_to_goal, "remaining_m": 0.0}
        if sigma > cfg.stop_sigma_m:
            self._turning_in_place = False
            return {"state": "wait_localization", "forward": 0.0, "turn_rate": cfg.scan_turn_rate,
                    "reason": "localization_uncertain", "sigma_m": sigma, "dist_to_goal_m": dist_to_goal}
        s, lateral = self._project(p, window_fwd=6.0 if self._progress == 0.0 else 3.0)
        self._progress = max(self._progress, s)
        if lateral > cfg.off_path_m:
            self._turning_in_place = False
            return {"state": "replan", "forward": 0.0, "turn_rate": 0.0, "reason": "off_path",
                    "lateral_m": lateral, "dist_to_goal_m": dist_to_goal}
        target = self._point_at(self._progress + cfg.lookahead_m)
        err = wrap(math.atan2(target[1] - p[1], target[0] - p[0]) - float(est["theta"]))
        remain = max(0.0, self.length_m - self._progress)
        # 角速度按 pure pursuit 曲率 2·sin(α)/L 换算，再限幅。
        turn = float(np.clip(2.0 * math.sin(err) / cfg.lookahead_m * cfg.max_speed,
                             -cfg.max_turn_rate, cfg.max_turn_rate))
        # 开阔空间巡航中（remain > 0.85 m 且未处于原地转身）允许调用方把原地转入门槛临时放宽至 ~75°，
        # 让 ARDY path_chase 沿平滑弧线边走边拐，避免 51°–75° 中大弯被硬拆成“刹停→原地转→再起步”。
        eff_turn_enter = cfg.turn_in_place_rad
        if (
            turn_in_place_rad is not None
            and not self._turning_in_place
            and remain > 0.85
            and math.isfinite(float(turn_in_place_rad))
        ):
            eff_turn_enter = max(cfg.turn_in_place_rad, float(turn_in_place_rad))
        if abs(err) > eff_turn_enter:
            self._turning_in_place = True
        elif self._turning_in_place and abs(err) <= min(cfg.turn_exit_rad, eff_turn_enter):
            self._turning_in_place = False
        if self._turning_in_place:
            return {"state": "turning", "forward": 0.0, "turn_rate": math.copysign(cfg.max_turn_rate, err),
                    "reason": "heading_error", "sigma_m": sigma, "dist_to_goal_m": dist_to_goal,
                    "remaining_m": remain, "lookahead_err_rad": float(err)}
        scale = float(np.clip(cfg.speed_scale, 0.1, 1.5)) if math.isfinite(cfg.speed_scale) else 1.0
        cruise = min(1.0, cfg.max_speed * scale)
        floor_min_remain = max(0.0, float(getattr(cfg, "approach_floor_remain_m", 0.0) or 0.0))
        in_cruise_floor = (floor_min_remain <= 0.0) or (remain > floor_min_remain)
        approach_floor = min(cruise, max(0.0, float(cfg.min_forward))) if in_cruise_floor else 0.0
        if sigma > cfg.slow_sigma_m:
            speed = min(cruise, max(approach_floor, cfg.slow_speed * scale))
        else:
            speed = cruise
        speed *= max(0.3, math.cos(err))
        speed = min(speed, max(approach_floor, remain / 1.0))
        speed = max(approach_floor, speed)
        return {"state": "following", "forward": float(speed), "turn_rate": turn,
                "reason": "ok", "sigma_m": sigma, "lateral_m": lateral,
                "progress_m": self._progress, "dist_to_goal_m": dist_to_goal,
                "remaining_m": remain, "lookahead_err_rad": float(err)}
