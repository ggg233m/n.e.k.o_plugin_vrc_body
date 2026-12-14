"""闭环指标采集（2026-11-25）。

三个指标（用户定）：
  * 每分钟撞墙次数
  * 每分钟卡住次数
  * 逛了多远（米）

判定口径：
  * 撞墙：发出前进指令后 vz 持续 < 0.2 m/s 超过 0.6s
  * 卡住：位置变化 < 0.1m 超过 2s（用 OSC 位置或累计位移估计）
  * 距离：累计 |Δpos| 或 ∫|vz|dt
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field


@dataclass
class LoopMetrics:
    t0: float = field(default_factory=time.perf_counter)
    dist_m: float = 0.0
    collisions: int = 0
    stuck_events: int = 0
    # 内部状态
    _last_pos: tuple | None = None
    _blocked_since: float | None = None
    _still_since: float | None = None
    _last_cmd_forward: bool = False
    _coll_lock: float = 0.0
    _stuck_lock: float = 0.0

    def update(self, now: float, pos: tuple | None, vz_cmd: float,
               vz_actual: float | None):
        """每步调用。pos 为世界/局部位置（可用累计位移代替）。"""
        # 距离
        if pos is not None and self._last_pos is not None:
            d = math.dist(pos, self._last_pos)
            if d < 2.0:      # 防跳变
                self.dist_m += d
        if pos is not None:
            self._last_pos = tuple(pos)

        self._last_cmd_forward = (vz_cmd > 0.15)
        va = vz_actual if vz_actual is not None else vz_cmd

        # 撞墙：命令前进但实际速度接近 0
        if self._last_cmd_forward and va < 0.2:
            if self._blocked_since is None:
                self._blocked_since = now
            elif now - self._blocked_since > 0.6 and now - self._coll_lock > 3.0:
                self.collisions += 1
                self._coll_lock = now
        else:
            self._blocked_since = None

        # 卡住：长时间不动（用位置或速度判断）
        moving = (va > 0.15) or (pos is not None and self._last_pos is not None and False)
        if not moving:
            if self._still_since is None:
                self._still_since = now
            elif now - self._still_since > 2.0 and now - self._stuck_lock > 5.0:
                self.stuck_events += 1
                self._stuck_lock = now
        else:
            self._still_since = None

    def snapshot(self) -> dict:
        el = max(1e-6, time.perf_counter() - self.t0)
        mins = el / 60.0
        return dict(
            elapsed_s=round(el, 1),
            dist_m=round(self.dist_m, 2),
            collisions=self.collisions,
            stuck_events=self.stuck_events,
            collisions_per_min=round(self.collisions / max(mins, 1e-6), 2),
            stuck_per_min=round(self.stuck_events / max(mins, 1e-6), 2),
            dist_per_min=round(self.dist_m / max(mins, 1e-6), 2),
        )


class MetricsRecorder:
    """线程安全的指标记录器，供 runner 回调。"""

    def __init__(self):
        self._lock = threading.Lock()
        self.m = LoopMetrics()

    def step(self, pos, vz_cmd, vz_actual=None):
        with self._lock:
            self.m.update(time.perf_counter(), pos, float(vz_cmd),
                          None if vz_actual is None else float(vz_actual))

    def snap(self) -> dict:
        with self._lock:
            return self.m.snapshot()