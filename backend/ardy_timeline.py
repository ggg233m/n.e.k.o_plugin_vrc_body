"""ARDY 播放时间轴。仅在桥接锁内引用动作段，前瞻不会消费队列或发出偏航。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from .ardy_retarget import sample_chunk_at, sample_velocity_at
from .motion import smoothstep

if TYPE_CHECKING:
    from .ardy_bridge import ArdyRuntimeSettings, _MotionChunk
    from .model import FrameState


def cutover_time(current: _MotionChunk, queued: _MotionChunk | None) -> float:
    if queued is not None and queued.cutover_at_elapsed_s is not None:
        return queued.cutover_at_elapsed_s
    return current.duration_s


def blend_duration(
    settings: ArdyRuntimeSettings, prev_chunk: _MotionChunk | None,
    previous_frame: FrameState | None, chunk: _MotionChunk,
) -> float:
    if previous_frame is None:
        return 0.
    # 衡量全 6 设备（含双手控制器）的位置接缝差 + HMD 四元数角差 + 稳像模式切换：
    # 同模式真神经接力（<4 cm 且 HMD <5°）走 0 ms 原生直拼不糊动作；跨模式/大角差用动态融合平滑吸收。
    seam_gap_m = 0.0
    hand_gap_m = 0.0
    seam_hmd_ang_deg = 0.0
    mode_changed = bool(prev_chunk is not None and prev_chunk.stabilize_mode != chunk.stabilize_mode)
    if chunk.frames:
        f_prev = previous_frame
        f_next = sample_chunk_at(chunk.frames, max(0.0, chunk.start_offset_s), fps=chunk.fps)
        for dev in ("hmd", "hip", "left_controller", "right_controller", "left_foot", "right_foot"):
            pa = f_prev.devices[dev].position
            pb = f_next.devices[dev].position
            d = math.sqrt((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 + (pa[2] - pb[2]) ** 2)
            if d > seam_gap_m:
                seam_gap_m = d
            if dev in ("left_controller", "right_controller") and d > hand_gap_m:
                hand_gap_m = d
        qa = f_prev.devices["hmd"].rotation
        qb = f_next.devices["hmd"].rotation
        dot = abs(qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3])
        seam_hmd_ang_deg = math.degrees(2.0 * math.acos(min(1.0, max(0.0, dot))))

    if chunk.reanchored:
        blend_ms = max(settings.crossfade_ms, settings.reanchor_crossfade_ms)
    elif chunk.seamless_seam:
        if seam_gap_m <= 0.04 and seam_hmd_ang_deg <= 5.0 and not mode_changed:
            blend_ms = 0
        elif seam_gap_m <= 0.10 and seam_hmd_ang_deg <= 10.0 and not mode_changed:
            blend_ms = min(settings.crossfade_ms, settings.seamless_seam_ms)
        elif seam_gap_m <= 0.25 and seam_hmd_ang_deg <= 25.0:
            blend_ms = min(settings.crossfade_ms, 220)
        else:
            blend_ms = max(settings.crossfade_ms, 340)
    elif chunk.fast_cutover:
        # 移动起停快切路径：仅在手部同样贴合（<= 10 cm）时走 100 ms 快融合；
        # 若刚拍手/挥手切入导致双手存在明显高度/位置差，自动放宽至 260-420 ms 避免硬拽手臂。
        if hand_gap_m > 0.25:
            blend_ms = max(settings.crossfade_ms, min(420, int(round(260.0 + 300.0 * hand_gap_m))))
        elif hand_gap_m > 0.10:
            blend_ms = min(settings.crossfade_ms, 260)
        elif seam_gap_m <= 0.18 and seam_hmd_ang_deg <= 15.0:
            blend_ms = min(settings.crossfade_ms, settings.locomotion_crossfade_ms)
        else:
            blend_ms = min(settings.crossfade_ms, 240)
        if prev_chunk is not None and prev_chunk.regime == "turning" and chunk.regime == "walking":
            # turning（允许房间尺度偏移）切入 walking（根偏移归零）保底 220 ms 融合，
            # 防止 100 ms 快切把髋部/双脚拉齐瞬间引发下肢微蹲（0.3 s 沉膝）。
            blend_ms = max(blend_ms, min(settings.crossfade_ms, 220))
    else:
        blend_ms = (
            max(settings.crossfade_ms, 340)
            if (seam_gap_m > 0.25 or seam_hmd_ang_deg > 25.0)
            else settings.crossfade_ms
        )
    return blend_ms / 1000.


def _sample_anchor_yaw(
    anchors: list[tuple[float, tuple[float, float]]],
    t_s: float,
    fps: float,
) -> float:
    """在离散 frame_anchors 上连续线性插值解卷绕后的 align_theta（rad）。"""
    n = len(anchors)
    if n == 0:
        return 0.0
    if n == 1:
        return float(anchors[0][0])
    pos = max(0.0, min(float(n - 1), float(t_s) * max(1.0, float(fps))))
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    a0 = float(anchors[lo][0])
    a1 = float(anchors[hi][0])
    diff = ((a1 - a0 + math.pi) % (2.0 * math.pi)) - math.pi
    return a0 + diff * frac


def _yaw_span_rad(
    anchors: list[tuple[float, tuple[float, float]]],
    t0: float,
    t1: float,
    fps: float,
) -> float:
    """精确积分 ``[t0, t1]`` 内 frame_anchors 的解卷绕偏航增量（rad，支持跨 pi 边界）。"""
    if not anchors or len(anchors) < 2 or t1 <= t0:
        return 0.0
    safe_fps = max(1.0, float(fps))
    max_t = float(len(anchors) - 1) / safe_fps
    a = max(0.0, min(max_t, float(t0)))
    b = max(0.0, min(max_t, float(t1)))
    if b <= a + 1e-6:
        return 0.0
    # 沿离散帧界分段累加，避免大步长直接做 wrap 把 >pi 的转向折反
    dt = 1.0 / safe_fps
    cur_t = a
    cur_y = _sample_anchor_yaw(anchors, cur_t, safe_fps)
    total = 0.0
    while cur_t < b - 1e-6:
        nxt_t = min(b, cur_t + dt)
        nxt_y = _sample_anchor_yaw(anchors, nxt_t, safe_fps)
        total += ((nxt_y - cur_y + math.pi) % (2.0 * math.pi)) - math.pi
        cur_t = nxt_t
        cur_y = nxt_y
    return total


@dataclass(frozen=True, slots=True)
class MotionTimeline:
    """同一采样时刻的播放位置。融合源可为空，表示从静态快照淡入。"""

    chunk: _MotionChunk
    elapsed: float
    previous: _MotionChunk | None = None
    previous_elapsed: float = 0.
    blend_elapsed: float = 0.
    blend_duration: float = 0.
    successor: _MotionChunk | None = None

    @property
    def progress(self) -> float:
        if self.blend_duration <= 0.:
            return 1.
        return min(1., max(0., self.blend_elapsed / self.blend_duration))

    @property
    def valid(self) -> bool:
        return not self.chunk.drive_revoked and self.elapsed < self.chunk.duration_s - 1e-9

    def velocity(self, *, travel_generation: int | None = None) -> tuple[float, float]:
        if not self.valid or not self.chunk.root_vels:
            return 0., 0.
        vf, vr = sample_velocity_at(self.chunk.root_vels, self.elapsed, fps=self.chunk.fps)
        if self.progress < 1.:
            prev = self.previous
            pf, pr = 0., 0.
            # 表演位移授权只覆盖同一代次，不能混入前一段导航的根速度。
            if (prev and not prev.drive_revoked and prev.root_vels
                    and (travel_generation is None or prev.travel_generation == travel_generation)):
                pf, pr = sample_velocity_at(prev.root_vels, self.previous_elapsed, fps=prev.fps)
            w = smoothstep(self.progress)
            vf, vr = pf + w * (vf - pf), pr + w * (vr - pr)
        # 没有续段时用最后两个模型帧收速。末帧可供姿态保持，不能再续发速度。
        if self.successor is None or self.successor.drive_revoked:
            fade = min(.10, 2. / max(1., self.chunk.fps), self.chunk.duration_s)
            factor = smoothstep(min(1., (self.chunk.duration_s - self.elapsed) / fade))
            vf, vr = vf * factor, vr * factor
        return vf, vr

    def yaw(self, window: float, *, turns_only: bool = False) -> tuple[float, bool]:
        """按实际分支帧切开积分区间，不能把旧段越过切点的偏航再次计入。"""
        cur, nxt = self.chunk, self.successor
        cut = cutover_time(cur, nxt)
        end = self.elapsed + window
        delta, has_turn = 0., False
        if not cur.drive_revoked and cur.frame_anchors and (not turns_only or cur.regime == "turning"):
            hi = min(end, cut, cur.duration_s)
            if hi > self.elapsed + 1e-6:
                delta = _yaw_span_rad(cur.frame_anchors, self.elapsed, hi, cur.fps)
                has_turn = cur.regime == "turning"
        if (nxt and not nxt.drive_revoked and nxt.frame_anchors and end > cut
                and (not turns_only or nxt.regime == "turning")):
            lo = max(0., nxt.start_offset_s) + max(0., self.elapsed - cut)
            hi = min(nxt.duration_s, lo + end - max(cut, self.elapsed))
            if hi > lo + 1e-6:
                delta += _yaw_span_rad(nxt.frame_anchors, lo, hi, nxt.fps)
                has_turn |= nxt.regime == "turning"
        if turns_only:
            return delta, has_turn
        mid = self.blend_elapsed + .5 * window
        if mid < self.blend_duration:
            prev = self.previous
            prev_delta = 0.
            if prev and not prev.drive_revoked and prev.regime == "turning" and prev.frame_anchors:
                prev_delta = _yaw_span_rad(
                    prev.frame_anchors, self.previous_elapsed, self.previous_elapsed + window, prev.fps,
                )
            delta = prev_delta + (delta - prev_delta) * smoothstep(mid / self.blend_duration)
        if cur.regime == "turning" and delta * cur.turn_sign < 0.:
            delta = 0.
        return delta, has_turn
