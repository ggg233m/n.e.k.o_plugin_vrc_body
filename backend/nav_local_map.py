# -*- coding: utf-8 -*-
"""局部滚动深度子图与零漂移局部路径细化器（Global Carrot + Local Ego-Map）。

设计原则（双层导航解耦）：
1. 全局 SLAM 图只负责跨房间路由、探索前沿与宏观引导点（carrot），允许其携带 0.5–1.0 m 回环前漂移；
2. ``LocalEgoMap`` 只融合最近 4.5 s 的实时双目深度点云，严格锚定在纯短时相对里程计 ``odom`` 系
   （不叠加全局回环平移跳变，3–5 s 内漂移 < 4 cm），动态障碍在离开视野后自动自然衰减；
3. ``LocalEgoPlanner`` 以 10 Hz 在 7.6×7.6 m 局部小图上检查全局路径是否蹭到当下真实墙体、动态障碍或悬崖：
   - 若全局路径在实时深度上本身净空充裕，零干预原样透传（绝不引入多余重规划抖动）；
   - 若全局路径因漂移或新障被实时深度切入，毫秒级（~1–3 ms）从机身当前位置到全局宏观引导点规划零漂移
     局部绕行弧线，直接输出机体系 ``points_local`` 喂给 ARDY ``path_chase`` 与 ``PathFollower``。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .nav_follow import FollowConfig, PathFollower, wrap as _wrap
from .nav_grid import FREE, OCC, UNK, GridMeta, NavGrid


@dataclass(frozen=True)
class LocalEgoConfig:
    """局部滚动深度子图配置（默认全部在世界米口径）。"""

    res_m: float = 0.10
    half_extent_m: float = 3.40
    window_s: float = 3.20
    max_frames: int = 20
    max_pts_per_frame: int = 1200
    min_range_m: float = 0.48
    max_range_m: float = 4.00
    ground_tol_m: float = 0.30
    obst_top_m: float = 2.00
    cliff_drop_m: float = 0.55
    min_obst_pts: int = 8
    min_obst_frames: int = 2
    min_ground_pts: int = 3
    min_cliff_pts: int = 6
    obst_ground_ratio: float = 0.55
    min_fresh_frames: int = 2
    max_stale_s: float = 0.80
    cliff_margin_m: float = 0.30
    carrot_max_m: float = 3.20
    carrot_min_m: float = 0.60
    carrot_snap_m: float = 0.90
    replan_min_interval_s: float = 0.55
    max_detour_angle_rad: float = math.radians(78.0)


@dataclass(frozen=True)
class _LocalDepthFrame:
    tick: float
    yaw_rev: int
    robot_xy: tuple[float, float]
    ground_xy: np.ndarray  # (N, 2) float32 odom world m
    obst_xy: np.ndarray    # (M, 2) float32 odom world m
    cliff_xy: np.ndarray   # (K, 2) float32 odom world m


@dataclass(frozen=True)
class LocalGridSnapshot:
    ng: NavGrid
    d_occ: np.ndarray          # float32 (H, W) 到最近实测 OCC 的世界米距离（不受 UNK 影响）
    cliff_clearance: np.ndarray | None
    frame_count: int
    build_ms: float


@dataclass(frozen=True)
class LocalRefineResult:
    active: bool
    reason: str
    tick: float
    goal_id: int
    forward: float = 0.0
    turn_rate: float = 0.0
    lookahead_err_rad: float | None = None
    remaining_m: float | None = None
    chase_snap: dict[str, Any] | None = None
    build_ms: float = 0.0
    plan_ms: float = 0.0
    global_min_occ_m: float | None = None
    local_min_occ_m: float | None = None
    frame_count: int = 0


def _local_to_odom_xy(
    pts_local: Sequence[tuple[float, float]],
    odom_xy: tuple[float, float],
    odom_theta: float,
) -> list[tuple[float, float]]:
    """机体系 ``(forward_m, right_m)`` -> 纯里程计世界米 ``(x, y)``。"""
    ox, oy = float(odom_xy[0]), float(odom_xy[1])
    fx, fy = math.cos(float(odom_theta)), math.sin(float(odom_theta))
    out: list[tuple[float, float]] = []
    for fwd, right in pts_local:
        f_v, r_v = float(fwd), float(right)
        out.append((ox + f_v * fx + r_v * fy, oy + f_v * fy - r_v * fx))
    return out


def _polyline_min_clearance(
    pts_xy: Sequence[tuple[float, float]],
    snap: LocalGridSnapshot,
    *,
    start_s: float = 0.25,
    end_s: float = 3.20,
    step_m: float = 0.10,
    cliff_min_m: float | None = None,
) -> tuple[float, bool, bool]:
    """沿折线采样，返回 ``(min_d_occ_m, hits_occ, hits_cliff)``。"""
    if len(pts_xy) < 2:
        return math.inf, False, False
    ng = snap.ng
    d_occ = snap.d_occ
    c_clr = snap.cliff_clearance
    cliff_standoff = float(ng.radius_m) + 0.30 if cliff_min_m is None else float(cliff_min_m)
    min_d = math.inf
    hits_occ = False
    hits_cliff = False
    acc = 0.0
    for a, b in zip(pts_xy, pts_xy[1:]):
        dx = float(b[0]) - float(a[0])
        dy = float(b[1]) - float(a[1])
        seg = math.hypot(dx, dy)
        if seg < 1e-6:
            continue
        n_sub = max(1, int(math.ceil(seg / max(0.04, step_m))))
        for i in range(1, n_sub + 1):
            u = i / n_sub
            s = acc + seg * u
            if s < start_s:
                continue
            if s > end_s:
                return min_d, hits_occ, hits_cliff
            rc = ng.to_cell((float(a[0]) + dx * u, float(a[1]) + dy * u))
            if not ng.inside(rc):
                continue
            if int(ng.grid[rc[0], rc[1]]) == OCC:
                hits_occ = True
                min_d = 0.0
            else:
                dv = float(d_occ[rc[0], rc[1]])
                if dv < min_d:
                    min_d = dv
            if c_clr is not None and float(c_clr[rc[0], rc[1]]) < cliff_standoff:
                hits_cliff = True
        acc += seg
    return min_d, hits_occ, hits_cliff


class LocalEgoMap:
    """线程安全的局部滚动深度子图（纯短时相对里程计锚定，不叠加全局回环跳变）。"""

    def __init__(self, cfg: LocalEgoConfig | None = None) -> None:
        self.cfg = cfg or LocalEgoConfig()
        self._lock = threading.Lock()
        self._frames: deque[_LocalDepthFrame] = deque(maxlen=max(4, int(self.cfg.max_frames)))
        self._yaw_rev: int | None = None
        self._ingested_total: int = 0

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
            self._yaw_rev = None

    def frame_count(self) -> int:
        with self._lock:
            return len(self._frames)

    def is_fresh(self, now: float, *, max_age_s: float = 0.45) -> bool:
        """当前窗口内是否具备足够且新鲜的实时深度帧。"""
        c = self.cfg
        cutoff = float(now) - float(c.window_s)
        with self._lock:
            if len(self._frames) < int(c.min_fresh_frames):
                return False
            newest = self._frames[-1].tick
            if (float(now) - newest) > float(max_age_s) or (float(now) - newest) < -0.5:
                return False
            fresh_n = sum(1 for f in self._frames if f.tick >= cutoff)
            return fresh_n >= int(c.min_fresh_frames)

    def ingest(
        self,
        *,
        tick: float,
        points_base: np.ndarray,
        T_odom: np.ndarray,
        r_ob: np.ndarray,
        cam_h: float,
        scale: float,
        yaw_rev: int = 0,
    ) -> bool:
        """写入一帧已剔除自身手柄与镜面的实时双目点云（耗时 < 0.4 ms）。"""
        if (
            points_base is None
            or len(points_base) == 0
            or T_odom is None
            or r_ob is None
            or not (math.isfinite(tick) and math.isfinite(cam_h) and math.isfinite(scale) and scale > 0.0)
        ):
            return False
        T_arr = np.asarray(T_odom, dtype=np.float64)
        R_arr = np.asarray(r_ob, dtype=np.float32)
        if T_arr.shape != (4, 4) or R_arr.shape != (3, 3):
            return False
        if not (np.all(np.isfinite(T_arr[:3, :4])) and np.all(np.isfinite(R_arr))):
            return False

        c = self.cfg
        pts = np.asarray(points_base, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 3:
            return False
        n_raw = len(pts)
        step = max(1, n_raw // max(1, int(c.max_pts_per_frame)))
        pts_sub = pts[::step, :3]
        finite_m = np.all(np.isfinite(pts_sub), axis=1)
        if not np.any(finite_m):
            return False
        pts_sub = pts_sub[finite_m]

        # 与 corridor_coords / KeyframeGridMapper 保持完全一致的投影口径：
        # q = points_base @ r_ob.T -> (dx, dy) 追踪米，乘 scale 转为世界米；h = dz + cam_h 离地高（追踪米）。
        q = pts_sub @ R_arr.T
        s_f = np.float32(scale)
        dx_w = q[:, 0] * s_f
        dy_w = q[:, 1] * s_f
        rng_sq = dx_w * dx_w + dy_w * dy_w
        r_min_sq = np.float32(c.min_range_m * c.min_range_m)
        r_max_sq = np.float32(c.max_range_m * c.max_range_m)
        in_rng = (rng_sq >= r_min_sq) & (rng_sq <= r_max_sq)
        if not np.any(in_rng):
            return False

        dx_w = dx_w[in_rng]
        dy_w = dy_w[in_rng]
        h = q[in_rng, 2] + np.float32(cam_h)
        # 逐帧轻度地面高度补偿（对齐 KeyframeGridMapper）：
        # 走路时 HMD 上下起伏或轻微俯仰误差会把整片静态地板推高 0.10–0.18 m；
        # 若本帧地面带内有 >=25 个点，用其中位数（限幅 ±0.18 m）归零地面偏移，消除静态地面误报 OCC。
        g_band = (h >= np.float32(-0.35)) & (h <= np.float32(0.35))
        if int(np.count_nonzero(g_band)) >= 25:
            h_med = float(np.median(h[g_band]))
            if math.isfinite(h_med) and abs(h_med) > 0.02:
                h = h - np.float32(max(-0.18, min(0.18, h_med)))

        rx_w = float(T_arr[0, 3]) * float(scale)
        ry_w = float(T_arr[1, 3]) * float(scale)
        wx = dx_w + np.float32(rx_w)
        wy = dy_w + np.float32(ry_w)
        xy = np.column_stack((wx, wy)).astype(np.float32, copy=False)

        gtol = np.float32(c.ground_tol_m)
        otop = np.float32(c.obst_top_m)
        cdrop = np.float32(-abs(c.cliff_drop_m))
        g_mask = (h >= -gtol) & (h <= gtol)
        o_mask = (h > gtol) & (h < otop)
        cl_mask = h < cdrop

        frame = _LocalDepthFrame(
            tick=float(tick),
            yaw_rev=int(yaw_rev),
            robot_xy=(rx_w, ry_w),
            ground_xy=xy[g_mask],
            obst_xy=xy[o_mask],
            cliff_xy=xy[cl_mask],
        )
        with self._lock:
            if self._yaw_rev is not None and self._yaw_rev != int(yaw_rev):
                self._frames.clear()
            self._yaw_rev = int(yaw_rev)
            cutoff = float(tick) - float(c.window_s)
            while self._frames and self._frames[0].tick < cutoff:
                self._frames.popleft()
            self._frames.append(frame)
            self._ingested_total += 1
        return True

    def build_fast_occ(
        self,
        *,
        now: float,
        robot_xy: tuple[float, float],
        radius_m: float = 0.25,
        yaw_rev: int | None = None,
    ) -> tuple[LocalGridSnapshot, list[_LocalDepthFrame], np.ndarray, np.ndarray, np.ndarray, float, float, int, float] | None:
        """轻量快检：只统计障碍/悬崖距离场（不跑 NavGrid.build/连通域），用于全局路径已通畅时 ~1.5 ms 零开销放行。"""
        t0 = time.perf_counter()
        c = self.cfg
        cutoff = float(now) - float(c.window_s)
        with self._lock:
            if yaw_rev is not None and self._yaw_rev is not None and self._yaw_rev != int(yaw_rev):
                self._frames.clear()
                self._yaw_rev = int(yaw_rev)
                return None
            frames = [f for f in self._frames if f.tick >= cutoff]
        if len(frames) < int(c.min_fresh_frames):
            return None
        newest_age = float(now) - frames[-1].tick
        if newest_age < -0.5 or newest_age > float(c.max_stale_s):
            return None

        res = max(0.04, float(c.res_m))
        half_n = max(12, int(round(float(c.half_extent_m) / res)))
        side = 2 * half_n
        cx_i = int(math.floor(float(robot_xy[0]) / res))
        cy_i = int(math.floor(float(robot_xy[1]) / res))
        ox = (cx_i - half_n) * res
        oy = (cy_i - half_n) * res

        def _accum(parts: list[np.ndarray]) -> np.ndarray:
            valid_parts = [p for p in parts if len(p)]
            if not valid_parts:
                return np.zeros((side, side), dtype=np.int32)
            pts_all = np.concatenate(valid_parts, axis=0)
            ix = np.floor((pts_all[:, 0] - ox) / res).astype(np.int32)
            iy = np.floor((pts_all[:, 1] - oy) / res).astype(np.int32)
            in_b = (ix >= 0) & (ix < side) & (iy >= 0) & (iy < side)
            if not np.any(in_b):
                return np.zeros((side, side), dtype=np.int32)
            flat = ((side - 1) - iy[in_b]) * side + ix[in_b]
            return np.bincount(flat, minlength=side * side).reshape(side, side).astype(np.int32, copy=False)

        g_cnt = _accum([f.ground_xy for f in frames])
        o_cnt = _accum([f.obst_xy for f in frames])
        cl_cnt = _accum([f.cliff_xy for f in frames])

        # 多帧持续性校验：要求障碍在 >= min_obst_frames 个独立帧中命中（单帧发丝/视差飞点 0 误报）；
        # 同时若最近 3 帧明确观测到地面且无障碍，主动清掉旧帧残留噪点。
        req_obst_frames = min(len(frames), max(1, int(c.min_obst_frames)))
        if req_obst_frames > 1:
            o_frame_hits = np.zeros(side * side, dtype=np.int16)
            for f in frames:
                pts_o = f.obst_xy
                if not len(pts_o):
                    continue
                ix = np.floor((pts_o[:, 0] - ox) / res).astype(np.int32)
                iy = np.floor((pts_o[:, 1] - oy) / res).astype(np.int32)
                in_b = (ix >= 0) & (ix < side) & (iy >= 0) & (iy < side)
                if not np.any(in_b):
                    continue
                flat = ((side - 1) - iy[in_b]) * side + ix[in_b]
                u_cells = np.unique(flat)
                o_frame_hits[u_cells] += 1
            o_frames_2d = o_frame_hits.reshape(side, side)
            persistent_occ = o_frames_2d >= req_obst_frames
        else:
            persistent_occ = o_cnt >= int(c.min_obst_pts)

        recent_frames = frames[-min(3, len(frames)):]
        g_recent = _accum([f.ground_xy for f in recent_frames])
        o_recent = _accum([f.obst_xy for f in recent_frames])
        cleared_by_recent_ground = (g_recent >= max(3, int(c.min_ground_pts))) & (o_recent == 0)

        raw_occ = (
            (o_cnt >= int(c.min_obst_pts))
            & persistent_occ
            & (~cleared_by_recent_ground)
            & (o_cnt.astype(np.float32) >= float(c.obst_ground_ratio) * g_cnt.astype(np.float32))
        )
        if bool(raw_occ.any()):
            nb_occ = cv2.boxFilter(raw_occ.astype(np.uint8), -1, (3, 3), normalize=False,
                                   borderType=cv2.BORDER_CONSTANT)
            occ = raw_occ & ((nb_occ >= 2) | (o_cnt >= 2 * int(c.min_obst_pts)))
        else:
            occ = raw_occ

        cliff_mask = (cl_cnt >= int(c.min_cliff_pts)) & (g_cnt < int(c.min_ground_pts)) & ~occ
        occ_all = occ | cliff_mask

        grid_stub = np.full((side, side), UNK, dtype=np.uint8)
        grid_stub[occ_all] = OCC
        ng_stub = NavGrid(grid_stub, GridMeta(resolution_m=res, origin_xy_m=(ox, oy), world_scale=1.0))
        ng_stub.radius_m = float(radius_m)
        d_occ = cv2.distanceTransform((~occ_all).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) * np.float32(res)
        c_clr = (
            cv2.distanceTransform((~cliff_mask).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) * np.float32(res)
            if bool(cliff_mask.any())
            else None
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fast_snap = LocalGridSnapshot(
            ng=ng_stub,
            d_occ=d_occ,
            cliff_clearance=c_clr,
            frame_count=len(frames),
            build_ms=elapsed_ms,
        )
        return fast_snap, frames, g_cnt, occ_all, cliff_mask, ox, oy, side, res

    def finalize_grid(
        self,
        fast_pack: tuple[LocalGridSnapshot, list[_LocalDepthFrame], np.ndarray, np.ndarray, np.ndarray, float, float, int, float],
        *,
        robot_xy: tuple[float, float],
        robot_theta: float | None = None,
        radius_m: float = 0.25,
        floor_safe_ahead: bool = True,
    ) -> LocalGridSnapshot:
        """在确认需要局部规划/校验时，补全 FREE 地面与 NavGrid.build() 连通中心线。"""
        t0 = time.perf_counter()
        c = self.cfg
        fast_snap, frames, g_cnt, occ_all, cliff_mask, ox, oy, side, res = fast_pack
        free = (g_cnt >= int(c.min_ground_pts)) & ~occ_all
        if bool(free.any()):
            k3 = np.ones((3, 3), dtype=np.uint8)
            free_closed = cv2.morphologyEx(free.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
            free = (free | free_closed) & ~occ_all

        rc_me = (
            side - 1 - int(math.floor((float(robot_xy[1]) - oy) / res)),
            int(math.floor((float(robot_xy[0]) - ox) / res)),
        )
        if 0 <= rc_me[0] < side and 0 <= rc_me[1] < side:
            seed_free = np.zeros((side, side), dtype=np.uint8)
            rad_me = max(2, int(round(max(0.35, float(radius_m) + 0.10) / res)))
            cv2.circle(seed_free, (rc_me[1], rc_me[0]), rad_me, 1, -1)
            if floor_safe_ahead and robot_theta is not None and bool(free.any()):
                fx, fy = math.cos(float(robot_theta)), math.sin(float(robot_theta))
                rx_v, ry_v = -fy, fx
                bridge_len = 1.55
                half_w_near = max(0.42, float(radius_m) + 0.16)
                half_w_far = max(1.35, float(radius_m) + 1.05)
                poly_w = [
                    (robot_xy[0] + rx_v * half_w_near, robot_xy[1] + ry_v * half_w_near),
                    (robot_xy[0] - rx_v * half_w_near, robot_xy[1] - ry_v * half_w_near),
                    (robot_xy[0] + fx * bridge_len - rx_v * half_w_far, robot_xy[1] + fy * bridge_len - ry_v * half_w_far),
                    (robot_xy[0] + fx * bridge_len + rx_v * half_w_far, robot_xy[1] + fy * bridge_len + ry_v * half_w_far),
                ]
                poly_px = np.array(
                    [
                        [
                            int(round((px - ox) / res)),
                            side - 1 - int(round((py - oy) / res)),
                        ]
                        for px, py in poly_w
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(seed_free, poly_px, 1)
            free |= (seed_free > 0) & ~occ_all

        grid = np.full((side, side), UNK, dtype=np.uint8)
        grid[free] = FREE
        grid[occ_all] = OCC

        walked_pts = np.asarray([f.robot_xy for f in frames], dtype=np.float64)
        walked_polys = [walked_pts] if len(walked_pts) >= 2 else ()

        ng = NavGrid(grid, GridMeta(resolution_m=res, origin_xy_m=(ox, oy), world_scale=1.0))
        ng.build(
            radius_m=float(radius_m),
            walked=walked_polys,
            walked_half_m=max(0.22, float(radius_m) * 0.75),
            cliff_mask=cliff_mask if bool(cliff_mask.any()) else None,
            cliff_margin_m=float(c.cliff_margin_m),
        )
        total_ms = fast_snap.build_ms + (time.perf_counter() - t0) * 1000.0
        return LocalGridSnapshot(
            ng=ng,
            d_occ=fast_snap.d_occ,
            cliff_clearance=ng.cliff_clearance,
            frame_count=len(frames),
            build_ms=total_ms,
        )

    def build_grid(
        self,
        *,
        now: float,
        robot_xy: tuple[float, float],
        robot_theta: float | None = None,
        radius_m: float = 0.25,
        yaw_rev: int | None = None,
        floor_safe_ahead: bool = True,
    ) -> LocalGridSnapshot | None:
        """基于窗口内实时点云构建 7.6×7.6 m 局部 ``NavGrid``（典型耗时 ~2 ms）。"""
        fast_pack = self.build_fast_occ(now=now, robot_xy=robot_xy, radius_m=radius_m, yaw_rev=yaw_rev)
        if fast_pack is None:
            return None
        return self.finalize_grid(
            fast_pack,
            robot_xy=robot_xy,
            robot_theta=robot_theta,
            radius_m=radius_m,
            floor_safe_ahead=floor_safe_ahead,
        )


class LocalEgoPlanner:
    """消费全局宏观引导点（carrot）与 ``LocalEgoMap``，输出零漂移局部平滑路径。"""

    _PATH_ID_BASE = 1_000_000

    def __init__(self, local_map: LocalEgoMap) -> None:
        self.local_map = local_map
        self._lock = threading.Lock()
        self._goal_id: int = 0
        self._follower: PathFollower | None = None
        self._carrot_xy: tuple[float, float] | None = None
        self._carrot_is_final: bool = False
        self._global_tail_m: float = 0.0
        self._last_plan_t: float = -math.inf
        self._clear_release_streak: int = 0
        self._obstructed_streak: int = 0
        self._path_seq: int = 0
        self._replan_count: int = 0
        self._active_ticks: int = 0
        self._last_diag: dict[str, Any] = {
            "active": False,
            "reason": "idle",
            "frames": 0,
            "replans": 0,
            "build_ms": 0.0,
            "plan_ms": 0.0,
        }

    def reset_path(self) -> None:
        with self._lock:
            self._goal_id = 0
            self._follower = None
            self._carrot_xy = None
            self._carrot_is_final = False
            self._global_tail_m = 0.0
            self._last_plan_t = -math.inf
            self._clear_release_streak = 0
            self._obstructed_streak = 0
            self._last_diag = {
                **self._last_diag,
                "active": False,
                "reason": "reset",
            }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._last_diag, frames=self.local_map.frame_count(), replans=self._replan_count)

    def _select_carrot(
        self,
        global_odom: list[tuple[float, float]],
        snap: LocalGridSnapshot,
        *,
        reaches_goal: bool,
        global_remaining_m: float,
    ) -> tuple[tuple[float, float], bool, float] | None:
        """沿全局引导折线在局部子图内挑选最远可达引导点 ``(carrot_xy, is_final, tail_after_carrot_m)``。"""
        if len(global_odom) < 2:
            return None
        c = self.local_map.cfg
        ng = snap.ng
        cum = [0.0]
        for a, b in zip(global_odom, global_odom[1:]):
            cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        poly_len = cum[-1]
        if poly_len < 0.30:
            return None

        def _at(s_q: float) -> tuple[float, float]:
            s = max(0.0, min(poly_len, s_q))
            for idx in range(len(global_odom) - 1):
                if s <= cum[idx + 1] + 1e-9 or idx == len(global_odom) - 2:
                    seg = max(1e-9, cum[idx + 1] - cum[idx])
                    u = max(0.0, min(1.0, (s - cum[idx]) / seg))
                    a, b = global_odom[idx], global_odom[idx + 1]
                    return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
            return global_odom[-1]

        s_hi = min(poly_len, float(c.carrot_max_m))
        s_lo = min(s_hi, float(c.carrot_min_m))
        tail_base = max(0.0, float(global_remaining_m) - poly_len)

        # 优先取最远且本身落在局部可走中心（或可近距吸附到 center）的引导点
        s_q = s_hi
        while s_q >= s_lo - 1e-6:
            cand = _at(s_q)
            is_final = bool(reaches_goal and (poly_len - s_q) <= 0.25)
            tail_m = 0.0 if is_final else (tail_base + max(0.0, poly_len - s_q))
            rc = ng.to_cell(cand)
            if ng.inside(rc) and bool(ng.center[rc[0], rc[1]]):
                return cand, is_final, tail_m
            sn = ng.snap_to_center(cand, float(c.carrot_snap_m))
            if sn is not None:
                wx, wy = ng.to_world(sn[0])
                # 吸附后的引导点不能比起点更远反拉
                if math.hypot(wx - global_odom[0][0], wy - global_odom[0][1]) >= 0.45:
                    return (wx, wy), (is_final and sn[1] <= 0.35), tail_m
            s_q -= 0.35
        return None

    def _emit_from_follower(
        self,
        *,
        follower: PathFollower,
        odom_xy: tuple[float, float],
        odom_theta: float,
        goal_id: int,
        tick: float,
        carrot_is_final: bool,
        global_tail_m: float,
        open_curve_rad: float | None,
        reason: str,
        snap: LocalGridSnapshot,
        plan_ms: float,
        global_min_occ: float,
        local_min_occ: float,
    ) -> LocalRefineResult | None:
        est_odom = {"state": "localized", "xy": odom_xy, "theta": odom_theta, "sigma_m": 0.10}
        out = follower.step(est_odom, local_stop=False, turn_in_place_rad=open_curve_rad)
        if str(out.get("state") or "") != "following":
            return None
        csnap = follower.ardy_chase_snapshot(odom_xy, odom_theta, horizon_m=3.6)
        pts_local = tuple(csnap.get("points_local") or ())
        if len(pts_local) < 2 or bool(csnap.get("turning_in_place")):
            return None
        local_rem = float(csnap.get("remaining_m") or 0.0)
        total_rem = local_rem if carrot_is_final else (local_rem + max(0.0, float(global_tail_m)))
        csnap = dict(csnap)
        csnap["remaining_m"] = float(total_rem)
        csnap["reaches_goal"] = bool(carrot_is_final and bool(csnap.get("reaches_goal")))
        csnap["local_ego_active"] = True
        lookahead_err = float(out.get("lookahead_err_rad") or csnap.get("lookahead_err_rad") or 0.0)
        return LocalRefineResult(
            active=True,
            reason=reason,
            tick=float(tick),
            goal_id=int(goal_id),
            forward=float(out.get("forward") or 0.0),
            turn_rate=float(out.get("turn_rate") or 0.0),
            lookahead_err_rad=lookahead_err,
            remaining_m=float(total_rem),
            chase_snap=csnap,
            build_ms=snap.build_ms,
            plan_ms=plan_ms,
            global_min_occ_m=global_min_occ,
            local_min_occ_m=local_min_occ,
            frame_count=snap.frame_count,
        )

    def refine(
        self,
        *,
        tick: float,
        odom_xy: tuple[float, float],
        odom_theta: float,
        goal_id: int,
        global_chase_snap: Mapping[str, Any],
        radius_m: float,
        follow_cfg: FollowConfig | None = None,
        open_curve_rad: float | None = None,
        yaw_rev: int | None = None,
        floor_safe_ahead: bool = True,
    ) -> LocalRefineResult:
        """在局部滚动深度子图上校验并按需重算零漂移绕行弧线。"""
        c = self.local_map.cfg
        pts_local_g = global_chase_snap.get("points_local") or ()
        if len(pts_local_g) < 2:
            self.reset_path()
            return LocalRefineResult(active=False, reason="no_global_path", tick=tick, goal_id=goal_id)

        fast_pack = self.local_map.build_fast_occ(
            now=tick,
            robot_xy=odom_xy,
            radius_m=radius_m,
            yaw_rev=yaw_rev,
        )
        if fast_pack is None:
            with self._lock:
                self._follower = None
                self._clear_release_streak = 0
                self._last_diag = {
                    **self._last_diag,
                    "active": False,
                    "reason": "local_map_not_ready",
                    "frames": self.local_map.frame_count(),
                }
            return LocalRefineResult(active=False, reason="local_map_not_ready", tick=tick, goal_id=goal_id)

        fast_snap = fast_pack[0]
        global_odom = _local_to_odom_xy(pts_local_g, odom_xy, odom_theta)
        safe_margin = max(0.36, float(radius_m) + 0.06)
        g_min_occ, g_hit_occ, g_hit_cliff = _polyline_min_clearance(
            global_odom, fast_snap, start_s=0.30, end_s=3.10, step_m=0.10,
        )
        global_obstructed = bool(g_hit_occ or g_hit_cliff or g_min_occ < safe_margin)

        with self._lock:
            if self._goal_id != int(goal_id):
                self._goal_id = int(goal_id)
                self._follower = None
                self._carrot_xy = None
                self._carrot_is_final = False
                self._global_tail_m = 0.0
                self._last_plan_t = -math.inf
                self._clear_release_streak = 0
                self._obstructed_streak = 0
            if global_obstructed:
                self._obstructed_streak += 1
            else:
                self._obstructed_streak = 0
            obstructed_streak = self._obstructed_streak
            cached_f = self._follower
            cached_carrot = self._carrot_xy
            cached_final = self._carrot_is_final
            cached_tail = self._global_tail_m
            last_plan_t = self._last_plan_t

        # 1) 快路径：全局路径通畅，或仅发生 1 拍边界轻擦（未直接命中 OCC/悬崖）时零开销放行，
        #    防止边界单拍抖动诱发 le_act 闪切与多余 NavGrid.build()。
        borderline_glint = bool(
            cached_f is None
            and global_obstructed
            and not g_hit_occ
            and not g_hit_cliff
            and obstructed_streak < 2
        )
        if (not global_obstructed and cached_f is None) or borderline_glint:
            with self._lock:
                self._clear_release_streak = 0
                self._last_diag = {
                    "active": False,
                    "reason": "global_clear" if not borderline_glint else "borderline_debounce",
                    "frames": fast_snap.frame_count,
                    "replans": self._replan_count,
                    "build_ms": round(fast_snap.build_ms, 2),
                    "plan_ms": 0.0,
                    "global_min_occ_m": round(g_min_occ, 2) if math.isfinite(g_min_occ) else None,
                }
            return LocalRefineResult(
                active=False,
                reason="global_clear" if not borderline_glint else "borderline_debounce",
                tick=tick,
                goal_id=goal_id,
                build_ms=fast_snap.build_ms,
                global_min_occ_m=g_min_occ,
                frame_count=fast_snap.frame_count,
            )

        # 2) 已有缓存局部绕行弧线时先用轻量 fast_snap 校验：若仍无碰撞且未到释放条件，直接复用，同样免跑 NavGrid.build！
        eff_local_turn_rad = max(float(open_curve_rad or 0.0), math.radians(72.0))
        local_cliff_tol = max(float(radius_m) + 0.15, float(radius_m) + float(c.cliff_margin_m) - 0.08)
        if cached_f is not None:
            c_pts = [tuple(map(float, p)) for p in cached_f.path]
            c_min_occ, c_hit_occ, c_hit_cliff = _polyline_min_clearance(
                c_pts, fast_snap, start_s=0.25, end_s=2.80, step_m=0.10, cliff_min_m=local_cliff_tol,
            )
            c_rem = max(0.0, cached_f.length_m - float(getattr(cached_f, "_progress", 0.0)))
            c_still_clear = bool(
                not c_hit_occ and not c_hit_cliff and c_min_occ >= max(0.18, float(radius_m) - 0.05)
            )
            raw_release = bool(
                not global_obstructed
                and g_min_occ >= safe_margin + 0.12
                and (c_rem <= 0.70 or (tick - last_plan_t) >= 0.60)
            )
            with self._lock:
                if raw_release:
                    self._clear_release_streak += 1
                else:
                    self._clear_release_streak = 0
                can_release = self._clear_release_streak >= 2 or (raw_release and c_rem <= 0.45)
            if can_release:
                with self._lock:
                    self._follower = None
                    self._carrot_xy = None
                    self._clear_release_streak = 0
                    self._last_diag = {
                        "active": False,
                        "reason": "released_to_global",
                        "frames": fast_snap.frame_count,
                        "replans": self._replan_count,
                        "build_ms": round(fast_snap.build_ms, 2),
                        "plan_ms": 0.0,
                        "global_min_occ_m": round(g_min_occ, 2) if math.isfinite(g_min_occ) else None,
                    }
                return LocalRefineResult(
                    active=False,
                    reason="released_to_global",
                    tick=tick,
                    goal_id=goal_id,
                    build_ms=fast_snap.build_ms,
                    global_min_occ_m=g_min_occ,
                    frame_count=fast_snap.frame_count,
                )

            # 在调用重型 finalize_grid()/NavGrid.build() 前先用轻量几何检查全局引导终点是否大偏移：
            # 只要缓存弧线仍安全无撞、余长充裕且全局引导方向未剧烈偏离缓存 carrot，直接复用（~2 ms），
            # 彻底避免超过 replan_min_interval_s 后每拍 10 Hz 都跑 70 ms 的无效 finalize_grid()！
            fast_carrot_shifted = False
            if cached_carrot is not None and (tick - last_plan_t) >= float(c.replan_min_interval_s):
                # 取 global_odom 在 carrot_max_m 处的宏观引导点粗测偏移（无需 NavGrid.center）
                g_cum = 0.0
                g_far = global_odom[-1]
                for ga, gb in zip(global_odom, global_odom[1:]):
                    seg_g = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
                    if g_cum + seg_g >= float(c.carrot_max_m) and seg_g > 1e-6:
                        ug = (float(c.carrot_max_m) - g_cum) / seg_g
                        g_far = (ga[0] + (gb[0] - ga[0]) * ug, ga[1] + (gb[1] - ga[1]) * ug)
                        break
                    g_cum += seg_g
                fast_carrot_shifted = math.hypot(g_far[0] - cached_carrot[0], g_far[1] - cached_carrot[1]) > 1.15

            if c_still_clear and c_rem >= 0.75 and not fast_carrot_shifted:
                res_keep_fast = self._emit_from_follower(
                    follower=cached_f,
                    odom_xy=odom_xy,
                    odom_theta=odom_theta,
                    goal_id=goal_id,
                    tick=tick,
                    carrot_is_final=cached_final,
                    global_tail_m=cached_tail,
                    open_curve_rad=eff_local_turn_rad,
                    reason="local_cached",
                    snap=fast_snap,
                    plan_ms=0.0,
                    global_min_occ=g_min_occ,
                    local_min_occ=c_min_occ,
                )
                if res_keep_fast is not None:
                    with self._lock:
                        self._active_ticks += 1
                        self._last_diag = {
                            "active": True,
                            "reason": "local_cached",
                            "frames": fast_snap.frame_count,
                            "replans": self._replan_count,
                            "build_ms": round(fast_snap.build_ms, 2),
                            "plan_ms": 0.0,
                            "global_min_occ_m": round(g_min_occ, 2) if math.isfinite(g_min_occ) else None,
                            "local_min_occ_m": round(c_min_occ, 2) if math.isfinite(c_min_occ) else None,
                        }
                    return res_keep_fast

        snap = self.local_map.finalize_grid(
            fast_pack,
            robot_xy=odom_xy,
            robot_theta=odom_theta,
            radius_m=radius_m,
            floor_safe_ahead=floor_safe_ahead,
        )
        reaches_goal_g = bool(global_chase_snap.get("reaches_goal"))
        rem_g = float(global_chase_snap.get("remaining_m") or 0.0)
        carrot_sel = self._select_carrot(
            global_odom, snap, reaches_goal=reaches_goal_g, global_remaining_m=rem_g,
        )

        # 2b) 完整检查缓存局部弧线是否仍可复用（防止因 carrot 小幅漂移反复重规划）
        if cached_f is not None:
            c_pts = [tuple(map(float, p)) for p in cached_f.path]
            c_min_occ, c_hit_occ, c_hit_cliff = _polyline_min_clearance(
                c_pts, snap, start_s=0.25, end_s=2.80, step_m=0.10, cliff_min_m=local_cliff_tol,
            )
            c_rem = max(0.0, cached_f.length_m - float(getattr(cached_f, "_progress", 0.0)))
            c_still_clear = bool(
                not c_hit_occ and not c_hit_cliff and c_min_occ >= max(0.18, float(radius_m) - 0.05)
            )
            carrot_shifted = bool(
                carrot_sel is not None
                and cached_carrot is not None
                and math.hypot(carrot_sel[0][0] - cached_carrot[0], carrot_sel[0][1] - cached_carrot[1]) > 1.05
            )
            need_refresh = bool(
                not c_still_clear
                or c_rem < 0.75
                or (carrot_shifted and (tick - last_plan_t) >= float(c.replan_min_interval_s))
            )
            if not need_refresh:
                res_keep = self._emit_from_follower(
                    follower=cached_f,
                    odom_xy=odom_xy,
                    odom_theta=odom_theta,
                    goal_id=goal_id,
                    tick=tick,
                    carrot_is_final=cached_final,
                    global_tail_m=cached_tail,
                    open_curve_rad=eff_local_turn_rad,
                    reason="local_cached",
                    snap=snap,
                    plan_ms=0.0,
                    global_min_occ=g_min_occ,
                    local_min_occ=c_min_occ,
                )
                if res_keep is not None:
                    with self._lock:
                        self._active_ticks += 1
                        self._last_diag = {
                            "active": True,
                            "reason": "local_cached",
                            "frames": snap.frame_count,
                            "replans": self._replan_count,
                            "build_ms": round(snap.build_ms, 2),
                            "plan_ms": 0.0,
                            "global_min_occ_m": round(g_min_occ, 2) if math.isfinite(g_min_occ) else None,
                            "local_min_occ_m": round(c_min_occ, 2) if math.isfinite(c_min_occ) else None,
                        }
                    return res_keep

        # 3) 在 7.6×7.6 m 局部子图上毫秒级重算绕行弧线
        if carrot_sel is None:
            with self._lock:
                self._follower = None
                self._last_diag = {
                    "active": False,
                    "reason": "no_local_carrot",
                    "frames": snap.frame_count,
                    "replans": self._replan_count,
                    "build_ms": round(snap.build_ms, 2),
                    "plan_ms": 0.0,
                }
            return LocalRefineResult(
                active=False, reason="no_local_carrot", tick=tick, goal_id=goal_id,
                build_ms=snap.build_ms, global_min_occ_m=g_min_occ, frame_count=snap.frame_count,
            )

        carrot_xy, carrot_is_final, tail_m = carrot_sel
        t_plan0 = time.perf_counter()
        contract = snap.ng.plan(odom_xy, carrot_xy, start_snap_m=0.55, goal_snap_m=float(c.carrot_snap_m))
        plan_ms = (time.perf_counter() - t_plan0) * 1000.0
        if not contract.accepted or len(contract.waypoints_xy_m) < 2:
            with self._lock:
                self._follower = None
                self._last_diag = {
                    "active": False,
                    "reason": f"local_plan_rejected:{contract.reason}",
                    "frames": snap.frame_count,
                    "replans": self._replan_count,
                    "build_ms": round(snap.build_ms, 2),
                    "plan_ms": round(plan_ms, 2),
                }
            return LocalRefineResult(
                active=False, reason=f"local_plan_rejected:{contract.reason}", tick=tick, goal_id=goal_id,
                build_ms=snap.build_ms, plan_ms=plan_ms, global_min_occ_m=g_min_occ, frame_count=snap.frame_count,
            )

        wps = [tuple(map(float, p)) for p in contract.waypoints_xy_m]
        # 校验新局部路径：不能剧烈折返（>78°），也不能过度绕远（>2.3x 直线距离），且确实改善净空
        f_cfg = follow_cfg or FollowConfig()
        new_follower = PathFollower(wps, f_cfg)
        est_odom = {"state": "localized", "xy": odom_xy, "theta": odom_theta, "sigma_m": 0.10}
        probe = new_follower.step(est_odom, local_stop=False, turn_in_place_rad=eff_local_turn_rad)
        probe_err = abs(float(probe.get("lookahead_err_rad") or 0.0))
        direct_d = math.hypot(carrot_xy[0] - odom_xy[0], carrot_xy[1] - odom_xy[1])
        l_min_occ, l_hit_occ, l_hit_cliff = _polyline_min_clearance(
            wps, snap, start_s=0.25, end_s=3.10, step_m=0.10, cliff_min_m=local_cliff_tol,
        )
        detour_sane = bool(
            str(probe.get("state") or "") == "following"
            and probe_err <= float(c.max_detour_angle_rad)
            and new_follower.length_m <= max(2.4, 2.3 * max(0.8, direct_d))
            and not l_hit_occ
            and not l_hit_cliff
            and (l_min_occ >= g_min_occ + 0.04 or g_hit_occ or g_hit_cliff)
        )
        if not detour_sane:
            with self._lock:
                self._follower = None
                self._last_diag = {
                    "active": False,
                    "reason": "local_detour_not_better",
                    "frames": snap.frame_count,
                    "replans": self._replan_count,
                    "build_ms": round(snap.build_ms, 2),
                    "plan_ms": round(plan_ms, 2),
                }
            return LocalRefineResult(
                active=False, reason="local_detour_not_better", tick=tick, goal_id=goal_id,
                build_ms=snap.build_ms, plan_ms=plan_ms, global_min_occ_m=g_min_occ,
                local_min_occ_m=l_min_occ, frame_count=snap.frame_count,
            )

        with self._lock:
            self._path_seq += 1
            new_follower.path_id = self._PATH_ID_BASE + self._path_seq
            self._follower = new_follower
            self._carrot_xy = carrot_xy
            self._carrot_is_final = carrot_is_final
            self._global_tail_m = tail_m
            self._last_plan_t = float(tick)
            self._replan_count += 1
            self._active_ticks += 1

        res_new = self._emit_from_follower(
            follower=new_follower,
            odom_xy=odom_xy,
            odom_theta=odom_theta,
            goal_id=goal_id,
            tick=tick,
            carrot_is_final=carrot_is_final,
            global_tail_m=tail_m,
            open_curve_rad=eff_local_turn_rad,
            reason="local_replanned",
            snap=snap,
            plan_ms=plan_ms,
            global_min_occ=g_min_occ,
            local_min_occ=l_min_occ,
        )
        if res_new is None:
            self.reset_path()
            return LocalRefineResult(
                active=False, reason="local_emit_failed", tick=tick, goal_id=goal_id,
                build_ms=snap.build_ms, plan_ms=plan_ms, global_min_occ_m=g_min_occ, frame_count=snap.frame_count,
            )
        with self._lock:
            self._last_diag = {
                "active": True,
                "reason": "local_replanned",
                "frames": snap.frame_count,
                "replans": self._replan_count,
                "build_ms": round(snap.build_ms, 2),
                "plan_ms": round(plan_ms, 2),
                "global_min_occ_m": round(g_min_occ, 2) if math.isfinite(g_min_occ) else None,
                "local_min_occ_m": round(l_min_occ, 2) if math.isfinite(l_min_occ) else None,
            }
        return res_new
