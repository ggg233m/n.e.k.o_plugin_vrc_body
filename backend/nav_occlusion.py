"""只判断贴镜遮挡和记录诊断。运动指令与跨帧停车状态由导航控制器管理。"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .nav_stereo_safety import CorridorCoords, front_hits, side_corridor_mask

if TYPE_CHECKING:
    from .nav_online import OnlineNavConfig


SIDE_OCCLUSION_M = 0.50


@dataclass(slots=True)
class TurnOcclusionWindow:
    """快转中允许短暂剔除甩发，最多四帧且不超过 0.45 秒。中路与两侧分别计时。"""

    frames: int = 0
    since: float | None = None

    def allows(self, tick: float, was_clear: bool) -> bool:
        if self.frames == 0:
            return was_clear
        return self.frames < 4 and self.since is not None and tick - self.since < 0.45

    def update(self, tick: float, *, used: bool, clear: bool) -> None:
        if used:
            if self.frames == 0:
                self.since = tick
            self.frames += 1
        elif clear:
            self.frames = 0
            self.since = None


@dataclass(slots=True)
class OcclusionFrame:
    """同一帧的标定和姿态。仅在需要近场复核时创建，不持有导航器或图像。"""

    cfg: OnlineNavConfig
    cam_h: float
    stop_hw: float
    tick: float
    pitch_deg: float
    yaw_rate_dps: float
    self_culled: int
    img_h: int
    img_size: int
    info: dict[str, Any]

    def _bottom_fraction(self, points: np.ndarray, indices: np.ndarray) -> float:
        """点簇投影到底部 22% 画面的比例，供前方和侧向衣物判定共用。"""
        fx, cy = self.info.get("fx"), self.info.get("cy")
        if (self.img_h < 200 or not isinstance(fx, (int, float)) or not isinstance(cy, (int, float))
                or not math.isfinite(float(fx)) or not math.isfinite(float(cy))):
            return 0.0
        xyz = points[indices]
        valid = xyz[:, 0] > 1e-4
        if not np.any(valid):
            return 0.0
        v = float(cy) - xyz[valid, 2] * (float(fx) / xyz[valid, 0])
        return float(np.mean(v >= 0.78 * self.img_h))

    def front_hits(self, coords: CorridorCoords) -> np.ndarray:
        c = self.cfg
        return front_hits(coords, float(c.stop_ahead_m), float(self.stop_hw),
                          float(c.mapper.ground_tol_m), float(c.mapper.obst_top_m))

    def front_reason(
        self, points: np.ndarray, coords: CorridorCoords, hits: np.ndarray, *,
        raw_pts: int, dc_raw: float, whip: TurnOcclusionWindow, was_clear: bool,
    ) -> str | None:
        """仅用 0.40 米内的点簇识别贴镜遮挡，后方的墙和家具仍参与急停复核。"""
        c = self.cfg
        along_f, across_f, h_f = coords
        hit_idx = np.flatnonzero(hits)
        near_idx = hit_idx[along_f[hit_idx] < 0.40]
        n_near = len(near_idx)
        if not n_near:
            return None
        za_n = along_f[near_idx]
        ha_n = h_f[near_idx]
        ca_n = across_f[near_idx]
        z_n50 = float(np.percentile(za_n, 50))
        h_n05, _, h_n95 = (float(v) for v in np.percentile(ha_n, (5, 50, 95)))
        c_n05, c_n50, c_n95 = (float(v) for v in np.percentile(ca_n, (5, 50, 95)))
        h_n_span = h_n95 - h_n05
        c_n_span = c_n95 - c_n05
        above_eye = ha_n >= (float(self.cam_h) + 0.02)
        n_above = int(np.count_nonzero(above_eye))
        wall_span_above = 0.0
        if n_above >= int(c.stop_min_pts):
            wall_span_above = float(np.percentile(ca_n[above_eye], 95) - np.percentile(ca_n[above_eye], 5))
        wall_above_broad = bool(n_above >= int(c.stop_min_pts) and wall_span_above >= 0.18)
        bottom_frac = self._bottom_fraction(points, near_idx)
        # 1) 自身头部附件：贴镜、围绕眼平、垂直/横向跨度有限的宽条也归为自遮挡。
        #    旧规则要求 |across_p50|>=0.13 且 c_span<0.18，居中的刘海/帽檐/长鬓发全部漏掉；
        #    对极贴镜（<0.22 m、>=80% 在 25 cm 内）且极薄极窄（高 <12 cm、宽 <22 cm）的眼平/眉上发丝也放行，
        #    通高真实墙体/柱体竖向跨度远超 12 cm 仍保持 0 ms 急停。
        thin_brow_hair = bool(
            z_n50 < 0.22
            and float(np.mean(za_n < 0.25)) >= 0.80
            and h_n05 >= float(self.cam_h) - 0.02
            and h_n_span < 0.12
            and c_n_span < 0.22
        )
        if (
            n_near >= int(c.stop_min_pts)
            and z_n50 < 0.30
            and h_n_span < 0.32
            and c_n_span < 0.42
            and h_n05 > float(self.cam_h) - 0.35
            # 正中间 |across|<0.13m 只有在整簇高于眼平（或极贴镜薄缕眉发）时才按帽檐/发丝剔除；
            # 眼平正中的真实遮挡仍保留 0ms 急停。
            and (abs(c_n50) >= 0.13 or h_n05 > float(self.cam_h) + 0.04 or thin_brow_hair)
        ):
            return "self_hair_cluster"
        # 2) 自己躯干/衣服/手臂残点：贴镜、低于眼平、竖向是人体局部高度而非通高墙，
        #    且本帧确实被自身手/臂/躯干胶囊剔过大量点；若近场眼平以上已有横向连续的
        #    真墙（wall_above_broad），绝不套用本规则。
        if (
            n_near >= max(120, int(c.stop_min_pts))
            and z_n50 < 0.34
            and h_n95 < float(self.cam_h) - 0.04
            and h_n_span < 0.78
            and bottom_frac >= 0.35
            # 自身被剔点数必须至少与残余近点同量级：手/臂/躯干胶囊已经证明画面主体是自身；
            # 只有少量手部剔除、其余全是真实矮桌/墙面时不能启用该分支。
            and self.self_culled >= max(int(c.stop_min_pts), n_near)
            and not wall_above_broad
        ):
            return "self_body_occlusion"
        # 2b) 抬手/挥臂/贴脸发丝瞬间扫过眼平带（z<0.24 m、>=65% 落在 25 cm 内）：
        #     仅在上一帧明确开阔（was_clear）、本帧手/臂胶囊已剔除大量自身点且无通高真墙时判定为自遮挡，
        #     消除实机转身/挥臂时 16–19 cm 自身残点诱发的无故急停。
        if (
            was_clear
            and n_near >= int(c.stop_min_pts)
            and z_n50 < 0.24
            and float(np.mean(za_n < 0.25)) >= 0.65
            and h_n_span < 0.55
            and self.self_culled >= max(int(c.stop_min_pts), n_near // 3)
            and not wall_above_broad
        ):
            return "self_arm_eye_occlusion"
        # 3) 平视时画面最底衣领/领结/胸口条带（保留原更保守分支）。
        if (
            z_n50 < 0.34
            and self.pitch_deg > -18.0
            and bottom_frac >= 0.85
            and h_n95 < float(self.cam_h) - 0.08
            and c_n_span < 0.22
            and not wall_above_broad
        ):
            return "self_bottom_collar"
        # 4) 转身中 PhysBones 甩发糊镜（< 0.22 m 贴眼，|yaw_rate|>=40°/s，上一帧开阔，封顶 <=4 帧/0.45 s）
        if z_n50 < 0.22 and abs(self.yaw_rate_dps) >= 40.0 and whip.allows(self.tick, was_clear):
            return "self_turn_hair_whip"
        # 只有极稀疏点簇才需要全走廊的深度分位数。
        if self.img_size >= 100_000 and raw_pts < 140:
            if (
                dc_raw >= 0.70
                or float(np.percentile(along_f[hit_idx], 95)) < 0.32
                or (raw_pts < 80 and z_n50 < 0.34 and h_n_span < 0.20 and c_n_span < 0.20)
            ):
                return "sparse_near_speck"
        return None

    def front_keep(
        self,
        coords: CorridorCoords,
        hit_mask: np.ndarray,
        reason: str,
        *,
        points: np.ndarray | None = None,
    ) -> np.ndarray:
        c = self.cfg
        along_f, across_f, h_f = coords
        # 命中中前自遮挡时，同步剥离同一高度带、肩宽内（|across|<0.55 m）的贴镜侧向延伸残点，
        # 防止只删了 ±0.26 m 却把发丝/肩袖残端留在 dl/dr（0.14–0.34 m）引发 local_avoid 猛向另一侧闪躲。
        if reason == "sparse_near_speck":
            strip_mask = hit_mask
        elif reason == "self_hair_cluster":
            strip_mask = (hit_mask & (along_f < 0.40)) | (
                (along_f > 0.0) & (along_f < 0.36) & (np.abs(across_f) < 0.55)
                & (h_f > float(self.cam_h) - 0.38) & (h_f < float(c.mapper.obst_top_m))
            )
        elif reason in ("self_body_occlusion", "self_bottom_collar"):
            strip_mask = (hit_mask & (along_f < 0.40)) | (
                (along_f > 0.0) & (along_f < 0.40) & (np.abs(across_f) < 0.55)
                & (h_f > float(c.mapper.ground_tol_m)) & (h_f < float(self.cam_h) - 0.04)
            )
            # 低头 -15° 时自身胸口/裙摆下缘会落到画面最底 14% 且距离在 0.40–0.52 m（超出 0.40 m 截断），
            # 实机遥测残留 44–103 点造成贴墙行走误急停；仅在已判定为自身遮挡时同步剥离该底缘窄带。
            if points is not None and len(points) == len(along_f) and self.img_h >= 200:
                fx, cy = self.info.get("fx"), self.info.get("cy")
                if isinstance(fx, (int, float)) and isinstance(cy, (int, float)) and math.isfinite(float(fx)) and math.isfinite(float(cy)):
                    x_pos = points[:, 0]
                    valid_v = x_pos > 1e-4
                    v_px = np.zeros(len(points), dtype=np.float32)
                    v_px[valid_v] = float(cy) - points[valid_v, 2] * (float(fx) / x_pos[valid_v])
                    bottom_collar_ext = (
                        valid_v
                        & (v_px >= 0.86 * self.img_h)
                        & (along_f > 0.0)
                        & (along_f < 0.52)
                        & (np.abs(across_f) < 0.55)
                        & (h_f > float(c.mapper.ground_tol_m))
                        & (h_f < float(self.cam_h) - 0.12)
                    )
                    strip_mask |= bottom_collar_ext
        elif reason in ("self_turn_hair_whip", "self_arm_eye_occlusion"):
            strip_mask = (hit_mask & (along_f < 0.40)) | (
                (along_f > 0.0) & (along_f < 0.34) & (np.abs(across_f) < 0.55)
                & (h_f > float(c.mapper.ground_tol_m)) & (h_f < float(c.mapper.obst_top_m))
            )
        else:
            strip_mask = hit_mask & (along_f < 0.40)
        return ~strip_mask

    def side_mask(
        self, pts_cur: np.ndarray, coords_cur: CorridorCoords, *,
        left: float, right: float, prev_left: float, prev_right: float, whip: TurnOcclusionWindow,
    ) -> tuple[np.ndarray, list[str], bool]:
        """两侧共用本帧开始时的甩发窗口，只修正侧向净空，不改变正前方急停。"""
        c = self.cfg
        side_occ_reasons: list[str] = []
        side_whip_used = False
        along_s, across_s, h_s = coords_cur
        side_strip_mask = np.zeros(len(pts_cur), dtype=bool)
        for side_name, side_clr, prev_side_clr in (("left", left, prev_left), ("right", right, prev_right)):
            if side_clr >= SIDE_OCCLUSION_M:
                continue
            lat_m = side_corridor_mask(across_s, self.stop_hw, left=side_name == "left")
            side_near_m = (
                (along_s > 0.02)
                & (along_s < 0.42)
                & lat_m
                & (h_s > float(c.mapper.ground_tol_m))
                & (h_s < float(c.mapper.obst_top_m))
            )
            s_idx = np.flatnonzero(side_near_m)
            n_s = int(len(s_idx))
            if n_s == 0:
                continue
            za_s = along_s[s_idx]
            ha_s = h_s[s_idx]
            ca_s = across_s[s_idx]
            z_s50 = float(np.percentile(za_s, 50))
            h_s05, h_s95 = (float(v) for v in np.percentile(ha_s, (5, 95)))
            c_s05, c_s50, c_s95 = (float(v) for v in np.percentile(ca_s, (5, 50, 95)))
            h_s_span = h_s95 - h_s05
            c_s_span = c_s95 - c_s05
            n_s_above = int(np.count_nonzero(ha_s >= (float(self.cam_h) + 0.02)))
            n_s_below_chest = int(np.count_nonzero(ha_s <= (float(self.cam_h) - 0.50)))
            side_full_wall = bool(n_s_above >= int(c.stop_min_pts) and n_s_below_chest >= 60)
            side_bottom_frac = self._bottom_fraction(pts_cur, s_idx)
            s_reason: str | None = None
            if self.img_size >= 100_000 and n_s < 180:
                s_reason = "side_sparse_speck"
            elif not side_full_wall and abs(c_s50) < 0.55:
                if (
                    z_s50 < 0.32
                    and h_s_span < 0.36
                    and c_s_span < 0.32
                    and h_s05 > float(self.cam_h) - 0.35
                    and n_s_below_chest < 60
                ):
                    s_reason = "side_self_hair"
                elif (
                    z_s50 < 0.36
                    and h_s95 < float(self.cam_h) - 0.04
                    and n_s_above < int(c.stop_min_pts)
                    and (
                        (self.pitch_deg > -18.0 and side_bottom_frac >= 0.72 and h_s_span < 0.45 and c_s_span < 0.32)
                        or (self.self_culled >= max(int(c.stop_min_pts), n_s // 2) and h_s_span < 0.78)
                    )
                ):
                    s_reason = "side_self_body"
                elif (z_s50 < 0.26 and abs(self.yaw_rate_dps) >= 40.0
                      and whip.allows(self.tick, prev_side_clr >= 0.85)):
                    s_reason = "side_turn_hair_whip"
                    side_whip_used = True
            if s_reason is not None:
                side_occ_reasons.append(f"{side_name}:{s_reason}")
                if s_reason == "side_sparse_speck":
                    side_strip_mask |= side_near_m
                else:
                    side_strip_mask |= (side_near_m & (np.abs(across_s) < 0.55))
        return side_strip_mask, side_occ_reasons, side_whip_used

    def add_diagnostics(
        self, diag: dict[str, Any], pts_eff: np.ndarray, coords: CorridorCoords,
        hit: np.ndarray | None, raw_near: bool,
    ) -> bool:
        """从未剥离贴镜簇的点云提取诊断，返回是否需要暂缓附加转向。"""
        if hit is None:
            hit = self.front_hits(coords)
        n_hit = int(np.count_nonzero(hit))
        if not n_hit:
            return False
        along, across, h = coords
        za = along[hit]
        ha = h[hit]
        ca = across[hit]
        diag["z_p05_p50_p95"] = [round(float(v), 3) for v in np.percentile(za, (5, 50, 95))]
        diag["h_p05_p50_p95"] = [round(float(v), 3) for v in np.percentile(ha, (5, 50, 95))]
        diag["across_p50_m"] = round(float(np.median(ca)), 3)
        diag["sub_25cm_frac"] = round(float(np.mean(za < 0.25)), 3)
        eye_level = bool(
            raw_near and n_hit >= self.cfg.stop_min_pts
            and np.mean((za < .35) & (np.abs(ha - self.cam_h) < .42)) >= .85
        )
        diag["eye_level_cluster"] = eye_level
        # 记录两眼命中范围，便于把近障与画面里的遮挡对齐，不新增截屏或推理。
        info = self.info
        fx, cx, cy, baseline = (info.get(k) for k in ("fx", "cx", "cy", "baseline_m"))
        if all(isinstance(a, (int, float)) and math.isfinite(a) for a in (fx, cx, cy, baseline)):
            xyz = pts_eff[hit]
            xyz = xyz[xyz[:, 0] > 1e-4]
            if len(xyz):
                k = fx / xyz[:, 0]
                v = cy - xyz[:, 2] * k
                for eye, off in (("left", 0.), ("right", baseline)):
                    u = cx - (xyz[:, 1] + off) * k
                    diag[eye + "_hit_xyxy_px"] = [
                        round(float(a)) for a in (u.min(), v.min(), u.max(), v.max())
                    ]
        return eye_level
