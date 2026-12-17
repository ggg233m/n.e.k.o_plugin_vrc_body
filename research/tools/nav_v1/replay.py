# -*- coding: utf-8 -*-
"""``navmesh_recordings`` 双目录制离线回放与 HUD 可视化诊断工具。

支持用同一套 V1 代码（``grounder`` + ``stereo_geometry`` + ``controller``）在历史双目录制上离线验收：
1. Qwen3.5-2B ``bbox_2d``（截停 + 首 token ``margin`` 拒答）在真实连续走动序列上的稳定性；
2. 双目 3D 距离估计是否随靠近单调递减，并在合理距离触发 ``arrived``；
3. 去俯仰极坐标 VFH+ 障碍净空是否准确识别墙面/桌椅/泳池边缘，把绿色避障箭头拨开；
4. 录制自带 ``npz`` 点云 vs 实机同款 CPU ``SGBM`` 重算点云的一致性；
5. VLM 关键帧之间用 HMD 转角做几何重投影的精度。

用法示例：
    .venv\\Scripts\\python.exe -m research.tools.nav_v1.replay `
        --rec navmesh_recordings\\20261031_001200 --obj "wooden worktable" `
        --start 0 --end 120 --stride 8 --out .tmp\\nav_v1_replay\\paint_table
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.tools.nav_v1.controller import (
    ActionCommand,
    ControllerConfig,
    NavController,
    NavOutcome,
)
from research.tools.nav_v1.grounder import (
    CameraIntrinsics,
    GrounderConfig,
    GroundingResult,
    QwenBBoxGrounder,
)
from research.tools.nav_v1.stereo_geometry import (
    ClearanceProfile,
    StereoGeometryConfig,
    Target3D,
    compute_clearance_profile,
    compute_stereo_points_sgbm,
    depitch_points,
    project_bbox_to_3d,
)


def _pose_yaw_pitch_deg(T: np.ndarray) -> tuple[float, float]:
    """从 base 系位姿矩阵 ``T (4x4)`` 提取 ``(yaw_ccw_deg, pitch_up_deg)``。"""
    R = np.asarray(T[:3, :3], dtype=np.float64)
    yaw_rad = math.atan2(float(R[1, 0]), float(R[0, 0]))
    pitch_rad = math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
    return math.degrees(yaw_rad), math.degrees(pitch_rad)


def _wrap_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


@dataclass
class RecordingFrame:
    kf_idx: int
    timestamp_s: float
    left_rgb: np.ndarray
    right_rgb: np.ndarray | None
    pts_cam_track: np.ndarray
    intrinsics: CameraIntrinsics
    world_scale: float
    eye_height_m: float
    yaw_ccw_deg: float
    pitch_up_deg: float
    pos_xy_track: tuple[float, float]
    osc_speed_mps: float | None


class NavmeshRecording:
    """读取 ``navmesh_recordings/<session>`` 的双目图像、点云、位姿与 OSC 速度。"""

    def __init__(self, rec_dir: str | Path) -> None:
        self.rec_dir = Path(rec_dir)
        if not self.rec_dir.exists():
            raise FileNotFoundError(f"recording dir not found: {self.rec_dir}")

        meta_path = self.rec_dir / "meta.json"
        self.meta: dict[str, Any] = (
            json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
        )
        cfg = self.meta.get("config") or {}
        self.world_scale: float = float(cfg.get("world_scale") or 0.755)
        self.baseline_m: float = float(cfg.get("expected_baseline_m") or 0.126)
        self.eye_height_m: float = float(cfg.get("avatar_ref_eye_height_m") or 1.26)

        self.kf_dir = self.rec_dir / "kf"
        self.img_dir = self.rec_dir / "kf_img"
        self.kf_indices: list[int] = sorted(
            int(p.stem) for p in self.kf_dir.glob("*.npz") if p.stem.isdigit()
        )

        # 读取 events.jsonl 中每帧的精确时间戳
        self._kf_time: dict[int, float] = {}
        ev_path = self.rec_dir / "events.jsonl"
        if ev_path.exists():
            for ln in ev_path.read_text("utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if row.get("kind") == "kf" and "k" in row and "t" in row:
                    self._kf_time[int(row["k"])] = float(row["t"])

        # 读取 osc.jsonl 速度序列用于查询最近时刻本体速度
        self._osc_t: np.ndarray = np.zeros(0, dtype=np.float64)
        self._osc_spd: np.ndarray = np.zeros(0, dtype=np.float64)
        osc_path = self.rec_dir / "osc.jsonl"
        if osc_path.exists():
            ts: list[float] = []
            spds: list[float] = []
            for ln in osc_path.read_text("utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if "t" in row and ("vx" in row or "vz" in row):
                    vx = float(row.get("vx") or 0.0)
                    vz = float(row.get("vz") or 0.0)
                    ts.append(float(row["t"]))
                    spds.append(math.hypot(vx, vz))
            if ts:
                self._osc_t = np.asarray(ts, dtype=np.float64)
                self._osc_spd = np.asarray(spds, dtype=np.float64)

        self._sgbm_matchers: dict[int, Any] = {}

    def __len__(self) -> int:
        return len(self.kf_indices)

    def _lookup_osc_speed(self, t_s: float) -> float | None:
        if len(self._osc_t) == 0:
            return None
        idx = int(np.searchsorted(self._osc_t, t_s))
        best_i = min(max(idx, 0), len(self._osc_t) - 1)
        if best_i > 0 and abs(self._osc_t[best_i - 1] - t_s) < abs(self._osc_t[best_i] - t_s):
            best_i -= 1
        if abs(self._osc_t[best_i] - t_s) > 0.5:
            return 0.0  # OSC 变化驱动，静默 >0.5s 视为静止
        return float(self._osc_spd[best_i])

    def load_frame(
        self,
        kf_idx: int,
        *,
        stereo_source: str = "npz",
        sgbm_step: int = 2,
    ) -> RecordingFrame:
        """加载单个关键帧（``stereo_source`` 支持 ``npz`` 或 ``sgbm``）。"""
        npz_path = self.kf_dir / f"{kf_idx:06d}.npz"
        l_path = self.img_dir / f"{kf_idx:06d}_L.png"
        r_path = self.img_dir / f"{kf_idx:06d}_R.png"

        z = np.load(npz_path, allow_pickle=True)
        K = np.asarray(z["K"], dtype=np.float64)
        size_wh = tuple(int(v) for v in z["size"])
        intr = CameraIntrinsics.from_matrix(K, size_wh)

        l_bgr = cv2.imread(str(l_path), cv2.IMREAD_COLOR)
        if l_bgr is None:
            raise FileNotFoundError(f"missing left image: {l_path}")
        left_rgb = cv2.cvtColor(l_bgr, cv2.COLOR_BGR2RGB)
        # 若图像分辨率与 K 中 size 不一致，同步缩放内参
        if left_rgb.shape[1] != intr.width or left_rgb.shape[0] != intr.height:
            intr = intr.scaled(left_rgb.shape[1], left_rgb.shape[0])

        right_rgb: np.ndarray | None = None
        if r_path.exists():
            r_bgr = cv2.imread(str(r_path), cv2.IMREAD_COLOR)
            if r_bgr is not None:
                right_rgb = cv2.cvtColor(r_bgr, cv2.COLOR_BGR2RGB)

        if stereo_source == "sgbm":
            if right_rgb is None:
                raise FileNotFoundError(f"sgbm replay requires right image: {r_path}")
            from backend.nav_mapping import disparity_range_px, make_sgbm

            nd = disparity_range_px(intr.fx)
            if nd not in self._sgbm_matchers:
                self._sgbm_matchers[nd] = make_sgbm(nd)
            geo_cfg = StereoGeometryConfig(
                world_scale=self.world_scale,
                baseline_m=self.baseline_m,
                default_eye_height_m=self.eye_height_m,
            )
            pts_cam = compute_stereo_points_sgbm(
                left_rgb,
                right_rgb,
                intr,
                geo_cfg,
                matcher=self._sgbm_matchers[nd],
                step=sgbm_step,
            )
        else:
            pts_cam = np.asarray(z["pts"], dtype=np.float32)

        T = np.asarray(z["T_map"] if "T_map" in z.files else z["T_dr"], dtype=np.float64)
        yaw_deg, pitch_deg = _pose_yaw_pitch_deg(T)
        t_s = self._kf_time.get(kf_idx, float(kf_idx) * 0.25)
        osc_spd = self._lookup_osc_speed(t_s)

        return RecordingFrame(
            kf_idx=kf_idx,
            timestamp_s=t_s,
            left_rgb=left_rgb,
            right_rgb=right_rgb,
            pts_cam_track=pts_cam,
            intrinsics=intr,
            world_scale=self.world_scale,
            eye_height_m=self.eye_height_m,
            yaw_ccw_deg=yaw_deg,
            pitch_up_deg=pitch_deg,
            pos_xy_track=(float(T[0, 3]), float(T[1, 3])),
            osc_speed_mps=osc_spd,
        )


def render_replay_frame_hud(
    frame: RecordingFrame,
    grounding: GroundingResult | None,
    target_3d: Target3D | None,
    clearance: ClearanceProfile,
    cmd: ActionCommand,
    outcome: NavOutcome | None,
    tracked_bearing_deg: float | None = None,
    *,
    is_vlm_keyframe: bool = True,
    geo_cfg: StereoGeometryConfig | None = None,
) -> np.ndarray:
    """绘制单帧双面板 HUD（左：RGB 画面 + bbox + 转向箭头；右：4m 俯视极坐标雷达）。返回 BGR。"""
    c = geo_cfg or StereoGeometryConfig(world_scale=frame.world_scale)
    rgb_w, rgb_h = 560, 314
    rad_s = rgb_h

    # ---- 左面板：RGB 叠加 ----
    img = cv2.resize(frame.left_rgb, (rgb_w, rgb_h), interpolation=cv2.INTER_AREA)
    canvas_l = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # 中心准星
    cv2.line(canvas_l, (rgb_w // 2, 26), (rgb_w // 2, rgb_h - 4), (70, 70, 70), 1)
    cv2.line(canvas_l, (0, rgb_h // 2), (rgb_w, rgb_h // 2), (55, 55, 55), 1)

    if grounding is not None and grounding.bbox_norm is not None:
        x1, y1, x2, y2 = grounding.bbox_norm
        px1, py1 = int(x1 / 1000.0 * rgb_w), int(y1 / 1000.0 * rgb_h)
        px2, py2 = int(x2 / 1000.0 * rgb_w), int(y2 / 1000.0 * rgb_h)
        box_col = (0, 185, 255) if grounding.visible else (120, 120, 180)
        cv2.rectangle(canvas_l, (px1, py1), (px2, py2), box_col, 2)
        if grounding.center_norm is not None:
            cx, cy = int(grounding.center_norm[0] / 1000.0 * rgb_w), int(grounding.center_norm[1] / 1000.0 * rgb_h)
            cv2.drawMarker(canvas_l, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)

    # 若是非 VLM 帧，画出由 HMD 旋转重投影预测的水平目标位置（青色竖线）
    if not is_vlm_keyframe and tracked_bearing_deg is not None:
        intr_s = frame.intrinsics.scaled(rgb_w, rgb_h)
        u_pred = int(intr_s.cx - math.tan(math.radians(tracked_bearing_deg)) * intr_s.fx)
        u_pred = max(2, min(rgb_w - 3, u_pred))
        cv2.line(canvas_l, (u_pred, 32), (u_pred, rgb_h - 32), (255, 255, 0), 2)

    # 底部转向指示条（绿箭头 = steer_heading + 油门长度）
    base_pt = (rgb_w // 2, rgb_h - 14)
    steer_rad = math.radians(cmd.steer_heading_deg)
    arrow_len = int(28 + 65 * max(0.0, cmd.forward_axis))
    # 左正右负 → 图像 x 往左减小
    tip_pt = (
        int(base_pt[0] - math.sin(steer_rad) * arrow_len),
        int(base_pt[1] - math.cos(steer_rad) * arrow_len),
    )
    arr_col = (0, 230, 80) if not cmd.stop else (0, 100, 255)
    cv2.arrowedLine(canvas_l, base_pt, tip_pt, arr_col, 3, tipLength=0.25)

    # 顶部半透明信息栏
    overlay = canvas_l.copy()
    cv2.rectangle(overlay, (0, 0), (rgb_w, 42), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.72, canvas_l, 0.28, 0, canvas_l)

    tag = "VLM" if is_vlm_keyframe else "REPROJ"
    vis_str = (
        f"vis={int(grounding.visible)} m={grounding.margin:+.2f}"
        if (grounding is not None and grounding.margin is not None)
        else (f"vis={int(grounding.visible)}" if grounding is not None else "reproj")
    )
    obj_tag = f" ({grounding.obj[:18]})" if grounding is not None and grounding.obj else ""
    d_str = f"{target_3d.dist_m:.2f}m" if (target_3d and target_3d.valid and target_3d.dist_m is not None) else "n/a"
    line1 = f"kf={frame.kf_idx:04d} [{tag}]{obj_tag} {vis_str} d3D={d_str} F={clearance.front_clear_m:.2f}m"
    out_tag = f"  ==> {outcome.status.upper()}" if outcome is not None else ""
    line2 = f"mode={cmd.mode}  steer={cmd.steer_heading_deg:+.1f}deg  dyaw={cmd.delta_yaw_ccw_deg:+.1f}  fwd={cmd.forward_axis:.2f}{out_tag}"
    cv2.putText(canvas_l, line1, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 245), 1, cv2.LINE_AA)
    txt2_col = (0, 255, 160) if outcome is None else (80, 220, 255)
    cv2.putText(canvas_l, line2, (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.44, txt2_col, 1, cv2.LINE_AA)

    # ---- 右面板：4m 俯视极坐标避障雷达 ----
    radar = np.full((rad_s, rad_s, 3), (20, 22, 26), dtype=np.uint8)
    ox, oy = rad_s // 2, rad_s - 28
    max_r_m = 4.2
    px_per_m = (rad_s - 48) / max_r_m

    def world_to_radar(x_fwd: float, y_left: float) -> tuple[int, int]:
        rx = int(ox - y_left * px_per_m)
        ry = int(oy - x_fwd * px_per_m)
        return rx, ry

    # 同心圆距离圈（1m, 2m, 3m, 4m）
    for rm in (1.0, 2.0, 3.0, 4.0):
        cv2.circle(radar, (ox, oy), int(rm * px_per_m), (45, 48, 56), 1)
        cv2.putText(radar, f"{int(rm)}m", (ox + 4, int(oy - rm * px_per_m) + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (105, 110, 120), 1)

    # 绘制障碍高度带 3D 点云（降采样加速）
    if len(frame.pts_cam_track) > 0:
        pts_w = depitch_points(frame.pts_cam_track[::4], frame.pitch_up_deg) * float(frame.world_scale)
        h = pts_w[:, 2] - clearance.floor_z_world_m
        m = (pts_w[:, 0] > 0.05) & (pts_w[:, 0] <= max_r_m) & (np.abs(pts_w[:, 1]) <= 2.6) & (h >= c.obstacle_min_height_m) & (h <= c.obstacle_max_height_m)
        obs_pts = pts_w[m]
        for px_f, py_l in zip(obs_pts[:, 0], obs_pts[:, 1]):
            rx, ry = world_to_radar(float(px_f), float(py_l))
            if 0 <= rx < rad_s and 0 <= ry < rad_s:
                radar[ry, rx] = (90, 90, 210)

    # 绘制极坐标膨胀净空扇区射线
    for ang, dist in zip(clearance.angles_deg, clearance.inflated_dist_m):
        rad = math.radians(ang)
        d_cl = min(dist, max_r_m)
        tx, ty = world_to_radar(d_cl * math.cos(rad), d_cl * math.sin(rad))
        if dist < 0.65:
            col = (50, 60, 235)
        elif dist < 1.5:
            col = (40, 185, 240)
        else:
            col = (60, 175, 90)
        cv2.line(radar, (ox, oy), (tx, ty), col, 1, cv2.LINE_AA)

    # 自身身体圆（r=0.30m）
    cv2.circle(radar, (ox, oy), max(4, int(c.body_radius_m * px_per_m)), (220, 220, 220), 1)

    # 目标方向线（青）与 3D 目标点（亮蓝）
    if tracked_bearing_deg is not None:
        gr = math.radians(tracked_bearing_deg)
        gx, gy = world_to_radar(3.6 * math.cos(gr), 3.6 * math.sin(gr))
        cv2.line(radar, (ox, oy), (gx, gy), (240, 210, 40), 1, cv2.LINE_AA)
    if target_3d is not None and target_3d.valid and target_3d.x_fwd_m is not None:
        tx, ty = world_to_radar(target_3d.x_fwd_m, target_3d.y_left_m or 0.0)
        if 0 <= tx < rad_s and 0 <= ty < rad_s:
            cv2.circle(radar, (tx, ty), 6, (255, 190, 0), -1)
            cv2.circle(radar, (tx, ty), 8, (255, 255, 255), 1)

    # 选出的避障转向箭头（粗绿）
    sr = math.radians(cmd.steer_heading_deg)
    s_len_m = 0.6 + 1.6 * max(0.0, cmd.forward_axis)
    sx, sy = world_to_radar(s_len_m * math.cos(sr), s_len_m * math.sin(sr))
    cv2.arrowedLine(radar, (ox, oy), (sx, sy), arr_col, 3, tipLength=0.25)

    cv2.putText(radar, "Top-Down Radar (4m, L+)", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 205, 215), 1, cv2.LINE_AA)
    cv2.putText(radar, f"L={clearance.left_clear_m:.1f} F={clearance.front_clear_m:.1f} R={clearance.right_clear_m:.1f}m",
                (8, rad_s - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 185, 195), 1, cv2.LINE_AA)

    return np.hstack([canvas_l, radar])


def make_contact_sheet(panels: list[np.ndarray], cols: int = 2) -> np.ndarray:
    """将多张 HUD 帧拼为整洁联系表（用于一次性目视验收）。"""
    if not panels:
        return np.zeros((64, 64, 3), dtype=np.uint8)
    h, w = panels[0].shape[:2]
    rows = int(math.ceil(len(panels) / float(cols)))
    sheet = np.full((rows * h, cols * w, 3), 16, dtype=np.uint8)
    for idx, p in enumerate(panels):
        r, c = divmod(idx, cols)
        if p.shape[:2] != (h, w):
            p = cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA)
        sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = p
    return sheet


def run_replay(
    rec_dir: str | Path,
    obj: str,
    *,
    start_kf: int = 0,
    end_kf: int | None = None,
    stride: int = 5,
    vlm_every: int = 1,
    stereo_source: str = "npz",
    mode: str = "approach",
    grounder: QwenBBoxGrounder | None = None,
    locate_fn: Callable[[np.ndarray, str, CameraIntrinsics], GroundingResult] | None = None,
    controller_cfg: ControllerConfig | None = None,
    out_dir: str | Path | None = None,
    save_frames: bool = False,
) -> dict[str, Any]:
    """在 ``navmesh_recordings`` 上离线回放 V1 全链路，并输出 JSON + HUD 拼图。"""
    rec = NavmeshRecording(rec_dir)
    if not rec.kf_indices:
        raise RuntimeError(f"no keyframes found in {rec_dir}")

    max_kf = rec.kf_indices[-1]
    end_i = max_kf if end_kf is None else min(int(end_kf), max_kf)
    selected = [k for k in rec.kf_indices if int(start_kf) <= k <= end_i][:: max(1, int(stride))]
    if not selected:
        raise ValueError(f"empty keyframe selection [{start_kf}, {end_i}] stride={stride}")

    loc = locate_fn if locate_fn is not None else (grounder.locate if grounder is not None else None)
    if loc is None:
        raise ValueError("either grounder or locate_fn must be provided")

    geo_cfg = StereoGeometryConfig(
        world_scale=rec.world_scale,
        baseline_m=rec.baseline_m,
        default_eye_height_m=rec.eye_height_m,
    )
    ctrl = NavController(obj=obj, config=controller_cfg)

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    panels: list[np.ndarray] = []
    prev_yaw: float | None = None
    prev_pitch: float | None = None
    first_outcome: NavOutcome | None = None
    reproj_errors_deg: list[float] = []

    for step_idx, kf_idx in enumerate(selected):
        frame = rec.load_frame(kf_idx, stereo_source=stereo_source)

        # 用录制中真实 HMD 位姿变化做帧间目标角重投影（顺便检验重投影误差！）
        if prev_yaw is not None and prev_pitch is not None:
            dyaw_ego = _wrap_deg(frame.yaw_ccw_deg - prev_yaw)
            dpitch_ego = frame.pitch_up_deg - prev_pitch
            ctrl.apply_ego_rotation(dyaw_ego, dpitch_ego)
        prev_yaw, prev_pitch = frame.yaw_ccw_deg, frame.pitch_up_deg

        pred_bearing_before_vlm = (
            ctrl.target.bearing_ccw_deg if ctrl.target.seen_count > 0 and ctrl.target.lost_streak == 0 else None
        )

        is_vlm = (step_idx % max(1, int(vlm_every))) == 0
        g_res: GroundingResult | None = None
        t3d: Target3D | None = None

        if is_vlm:
            g_res = loc(frame.left_rgb, obj, frame.intrinsics)
            if g_res.visible and pred_bearing_before_vlm is not None and g_res.bearing_ccw_deg is not None:
                reproj_errors_deg.append(abs(_wrap_deg(g_res.bearing_ccw_deg - pred_bearing_before_vlm)))

        t_geo0 = time.perf_counter()
        if is_vlm and g_res is not None:
            t3d = (
                project_bbox_to_3d(
                    g_res.bbox_norm,
                    frame.pts_cam_track,
                    frame.intrinsics,
                    geo_cfg,
                    pitch_up_deg=frame.pitch_up_deg,
                )
                if g_res.visible
                else None
            )
            ctrl.update_observation(g_res, t3d, now_s=frame.timestamp_s)

        clearance = compute_clearance_profile(
            frame.pts_cam_track,
            geo_cfg,
            pitch_up_deg=frame.pitch_up_deg,
            eye_height_m=frame.eye_height_m,
            exclude_target=t3d,
        )
        geo_ms = (time.perf_counter() - t_geo0) * 1000.0

        if mode == "look_at":
            cmd, outcome = ctrl.step_look_at(now_s=frame.timestamp_s)
        else:
            cmd, outcome = ctrl.step_approach(
                clearance,
                now_s=frame.timestamp_s,
                osc_speed_mps=frame.osc_speed_mps,
            )

        if outcome is not None and first_outcome is None:
            first_outcome = outcome

        row = {
            "step": step_idx,
            "kf_idx": kf_idx,
            "timestamp_s": round(frame.timestamp_s, 3),
            "is_vlm": is_vlm,
            "yaw_ccw_deg": round(frame.yaw_ccw_deg, 2),
            "pitch_up_deg": round(frame.pitch_up_deg, 2),
            "osc_speed_mps": None if frame.osc_speed_mps is None else round(frame.osc_speed_mps, 3),
            "vlm_visible": None if g_res is None else g_res.visible,
            "vlm_raw_visible": None if g_res is None else g_res.raw_visible,
            "vlm_margin": None if (g_res is None or g_res.margin is None) else round(g_res.margin, 3),
            "vlm_wall_ms": None if g_res is None else round(g_res.wall_ms, 1),
            "vlm_bbox_norm": None if g_res is None else g_res.bbox_norm,
            "vlm_bearing_deg": None if (g_res is None or g_res.bearing_ccw_deg is None) else round(g_res.bearing_ccw_deg, 2),
            "tracked_bearing_deg": round(ctrl.target.bearing_ccw_deg, 2) if ctrl.target.seen_count > 0 else None,
            "target_3d_valid": bool(t3d and t3d.valid),
            "target_dist_m": None if (t3d is None or t3d.dist_m is None) else round(t3d.dist_m, 3),
            "tracked_dist_m": None if ctrl.target.dist_m is None else round(ctrl.target.dist_m, 3),
            "front_clear_m": clearance.front_clear_m,
            "left_clear_m": clearance.left_clear_m,
            "right_clear_m": clearance.right_clear_m,
            "floor_z_world_m": clearance.floor_z_world_m,
            "geo_ms": round(geo_ms, 2),
            "cmd_mode": cmd.mode,
            "cmd_steer_deg": round(cmd.steer_heading_deg, 2),
            "cmd_dyaw_deg": round(cmd.delta_yaw_ccw_deg, 2),
            "cmd_dpitch_deg": round(cmd.delta_pitch_up_deg, 2),
            "cmd_forward": round(cmd.forward_axis, 3),
            "cmd_stop": cmd.stop,
            "outcome": None if outcome is None else outcome.status,
            "outcome_reason": None if outcome is None else outcome.reason,
        }
        rows.append(row)

        if out_path is not None:
            panel = render_replay_frame_hud(
                frame,
                g_res,
                t3d,
                clearance,
                cmd,
                outcome,
                tracked_bearing_deg=ctrl.target.bearing_ccw_deg if ctrl.target.seen_count > 0 else None,
                is_vlm_keyframe=is_vlm,
                geo_cfg=geo_cfg,
            )
            panels.append(panel)
            if save_frames:
                cv2.imwrite(str(out_path / f"kf_{kf_idx:06d}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 90])

    vlm_rows = [r for r in rows if r["is_vlm"]]
    vis_rows = [r for r in vlm_rows if r["vlm_visible"]]
    dist_rows = [r["target_dist_m"] for r in vis_rows if r["target_dist_m"] is not None]
    wall_ms_list = [r["vlm_wall_ms"] for r in vlm_rows if r["vlm_wall_ms"] is not None]
    geo_ms_list = [r["geo_ms"] for r in rows]

    summary = {
        "recording": str(rec.rec_dir),
        "obj": obj,
        "mode": mode,
        "stereo_source": stereo_source,
        "frames_total": len(rows),
        "vlm_calls": len(vlm_rows),
        "vlm_visible_count": len(vis_rows),
        "stereo_3d_valid_count": len(dist_rows),
        "dist_min_m": min(dist_rows) if dist_rows else None,
        "dist_max_m": max(dist_rows) if dist_rows else None,
        "vlm_wall_ms_median": round(float(np.median(wall_ms_list)), 1) if wall_ms_list else None,
        "geo_ms_median": round(float(np.median(geo_ms_list)), 2) if geo_ms_list else None,
        "reproj_err_deg_median": round(float(np.median(reproj_errors_deg)), 2) if reproj_errors_deg else None,
        "first_outcome": None if first_outcome is None else asdict(first_outcome),
        "avoid_modes": {
            m: sum(1 for r in rows if r["cmd_mode"] == m)
            for m in sorted({r["cmd_mode"] for r in rows})
        },
    }

    result = {"summary": summary, "rows": rows}
    if out_path is not None:
        (out_path / "replay_results.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if panels:
            sheet = make_contact_sheet(panels[:24], cols=2)
            cv2.imwrite(str(out_path / "sheet_replay.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="V1 navmesh_recordings 双目离线回放与 HUD 可视化")
    ap.add_argument("--rec", required=True, help="录制目录，如 navmesh_recordings/20261031_001200")
    ap.add_argument("--obj", required=True, help="目标物体英文描述，如 'wooden worktable'")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--vlm-every", type=int, default=1, help="每 N 帧调一次 VLM，中间帧测 HMD 重投影")
    ap.add_argument("--stereo-source", choices=("npz", "sgbm"), default="npz")
    ap.add_argument("--mode", choices=("approach", "look_at"), default="approach")
    ap.add_argument("--url", default="http://127.0.0.1:18110")
    ap.add_argument("--model", default="qwen35-2b-Q4_K_M")
    ap.add_argument("--margin-thresh", type=float, default=1.0)
    ap.add_argument("--x-bias-px", type=float, default=-12.0)
    ap.add_argument("--stop-dist", type=float, default=0.90)
    ap.add_argument("--warmup", action="store_true", help="开跑前先发一帧图像 warmup")
    ap.add_argument("--out", default=".tmp/nav_v1_replay/run")
    ap.add_argument("--save-frames", action="store_true")
    args = ap.parse_args(argv)

    g_cfg = GrounderConfig(
        base_url=args.url,
        model=args.model,
        margin_threshold=args.margin_thresh,
        x_bias_px_448=args.x_bias_px,
    )
    grounder = QwenBBoxGrounder(g_cfg)
    if not grounder.health():
        print(f"[ERROR] serverz not reachable at {args.url}", file=sys.stderr)
        return 2
    if args.warmup:
        ms = grounder.warmup()
        print(f"[warmup] done in {ms:.0f} ms")

    c_cfg = ControllerConfig(stop_dist_m=args.stop_dist)
    res = run_replay(
        args.rec,
        args.obj,
        start_kf=args.start,
        end_kf=args.end,
        stride=args.stride,
        vlm_every=args.vlm_every,
        stereo_source=args.stereo_source,
        mode=args.mode,
        grounder=grounder,
        controller_cfg=c_cfg,
        out_dir=args.out,
        save_frames=args.save_frames,
    )
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
