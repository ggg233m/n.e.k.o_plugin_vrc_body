# -*- coding: utf-8 -*-
"""把**运行时信号**接成闭环数据包：ShadowTap / TakeoverDetector / 事件时间线。

为什么需要这一层（2026-11-08）
------------------------------
``closed_loop_contract`` 只定义「一条记录长什么样」，不负责「从哪拿到它」。
本模块是**接线层**，三个职责：

1. ``ShadowTap`` —— 挂在 ``PolicyRunner.on_block`` 上，把同一拍落成 shadow 行；
2. ``TakeoverDetector`` —— 从**可观测信号**判接管，产出 ready-to-log 的事件；
3. ``EventTimeline`` —— 把 shadow 行 + 接管事件按时间对齐成**因果有序**的时间线。

三条纪律
--------
* 本模块**只记录**，不发轴、不改策略、不碰执行器 —— 它读 ``PolicyExecutor`` 的
  状态（只读属性），不写回去，所以挂上去不会改变任何在线行为；
* 接管事件的 ``reason`` 永远是 ``None``（用户 2026-11-08 拍板）；本模块只产 signal；
* ``inferred`` 级信号（velocity_mismatch）**必须**带 `evidence_level` 写出去，
  下游若把它当训练标签，是被自己的代码骗，不是被数据骗。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import closed_loop_contract as C

# 失配推断的默认阈值（保守，宁漏不误报）。
MISMATCH_MIN_SPEED = 0.15      # 策略想走但物理速度低于它 => 可疑
MISMATCH_MIN_L2 = 0.30         # 策略 vs 实际的速度矢量 L2 差距
MISMATCH_HOLD_S = 0.5          # 持续多久才认为「这是一次接管」而不是单拍抖动


class ShadowTap:
    '''PolicyRunner.on_block 的旁路：只读 meta，写出 shadow 行。

    **不改变控制行为**：它拿到的是已经算好的 block 与 meta，不返回值、不抛错
    （任何异常都吞掉并计数，绝不让观测把控制环打挂）。
    '''

    def __init__(self, recorder, *, session: str = '', world: str = '',
                 sample_prefix: str = '') -> None:
        self.rec = recorder
        self.session = session
        self.world = world
        self.prefix = sample_prefix
        self.n_ok = 0
        self.n_failed = 0
        self.last_error: str | None = None

    def __call__(self, block, obs_t: float, meta: Any) -> None:
        m = dict(meta or {})
        try:
            row = C.make_shadow_row(
                sample_id='%s%s/%08d' % (self.prefix,
                                         self.session or 'unknown', self.n_ok),
                t=float(obs_t), obs_t=float(obs_t),
                policy_block=block,
                # 执行轴与物理速度由调用方经 meta 提供；缺省 = 没有观测到（不是 0）
                executed_axes=m.get('executed_axes'),
                executed_source=str(m.get('executed_source') or 'none'),
                velocity=m.get('velocity'),
                latency_ms=float(m.get('latency_ms') or 0.0),
                stop=bool(m.get('stop')),
                stop_source=m.get('stop_source'),
                stale=bool(m.get('stale')),
                world=self.world, session=self.session)
            self.rec.write(row)
            self.n_ok += 1
        except Exception as exc:  # noqa: BLE001 - 观测绝不能打断控制环
            self.n_failed += 1
            self.last_error = '%s: %s' % (type(exc).__name__, exc)


class TakeoverDetector:
    '''从可观测信号判接管。**不产 reason**。

    输入是每拍的观测（t / 策略意图 / 物理速度 / 显式信号）；输出是
    ``make_takeover_event`` 产出的标准事件。

    显式信号（observed）由调用方给：``estop_file`` / ``autonomy_disarm`` /
    ``input_release`` / ``external_policy_owner``。
    失配信号（inferred）由本类自己算，且**必须持续 MISMATCH_HOLD_S 才成段**。
    '''

    def __init__(self, *, min_speed: float = MISMATCH_MIN_SPEED,
                 min_l2: float = MISMATCH_MIN_L2,
                 hold_s: float = MISMATCH_HOLD_S) -> None:
        self.min_speed = float(min_speed)
        self.min_l2 = float(min_l2)
        self.hold_s = float(hold_s)
        self._mismatch_since: float | None = None
        self._explicit_since: dict[str, float] = {}
        # 2026-11-08 二修（第二阶段）：原来每个满足条件的拍都会再产一个事件，
        # 一段 3 s 的接管会产出 30 条重复事件。现在按「连续段」去重：
        #   * 段活跃期间**不再产出**；
        #   * 段结束（信号消失 / 速度恢复）时产一条**闭合**事件；
        #   * 每段只产一次，n_emitted 计的是**段数**不是拍数。
        # 同时保留每段的峰值时刻，便于事后核对。
        self._open_sigs: set[str] = set()
        self._open_since: float | None = None
        self.n_emitted = 0
        self.n_suppressed = 0
        self._last_event: dict | None = None

    def observe(self, *, t: float, policy_speed: float, actual_speed: Any,
                explicit: Iterable[str] = (), session: str = '',
                world: str = '') -> list:
        '''喂一拍观测，返回**本拍新产生**的事件（一段最多一条）。

        语义（与第一阶段不同，见 `__init__` 注释）：

          * 段**开始**时不产出（还不到 hold_s，或信号刚出现）；
          * 段**结束**时产出**一条闭合事件**（带真实 t_start/t_end）；
          * 段持续期间 `n_suppressed` 递增，`observe` 返回空列表。
        '''
        events = []
        sig_now: list[str] = []

        for name in explicit:
            if name not in C.TAKEOVER_SIGNALS:
                raise C.SchemaError('未知接管信号 %r' % (name,))
            if C.TAKEOVER_SIGNALS[name]['level'] != C.OBSERVED:
                raise C.SchemaError('%r 不是显式信号，不能走 explicit 通道' % (name,))
            sig_now.append(name)
            self._explicit_since.setdefault(name, float(t))

        # 失配推断：策略想走、物理却几乎不动，且持续够久才**进入信号集**。
        if (actual_speed is not None
                and float(policy_speed) >= self.min_speed
                and float(actual_speed) < self.min_speed):
            if self._mismatch_since is None:
                self._mismatch_since = float(t)
            if float(t) - self._mismatch_since >= self.hold_s:
                sig_now.append('velocity_mismatch')
        else:
            self._mismatch_since = None

        active = bool(sig_now)
        if active:
            if self._open_since is None:
                self._open_since = float(t)
                self._open_sigs = set(sig_now)
            else:
                self._open_sigs |= set(sig_now)
                # 段仍在持续：不产出任何事件（这就是去重）。
                self.n_suppressed += 1
            return events

        # 信号消失 => 若之前有活跃段，产一条**闭合**事件（每段仅此一次）。
        if self._open_since is not None:
            t0 = self._open_since
            sigs = sorted(self._open_sigs)
            self._open_since = None
            self._open_sigs = set()
            if sigs and float(t) > t0:
                ev = C.make_takeover_event(
                    t_start=t0, t_end=float(t), signals=sigs,
                    session=session, world=world)
                events.append(ev)
                self._last_event = ev
                self.n_emitted += 1
            # t == t0（零时长段）不产事件：那是单拍抖动，不是接管段。
        for name in list(self._explicit_since):
            if name not in explicit:
                self._explicit_since.pop(name, None)
        return events

    def flush(self, *, t: float, session: str = '', world: str = '') -> list:
        '''收尾：把仍在活跃的段以 `t` 为终点闭合。**不产 reason**。

        会话结束时必须调用，否则最后一段永远不落盘。
        '''
        if self._open_since is None:
            return []
        t0 = self._open_since
        sigs = sorted(self._open_sigs)
        self._open_since = None
        self._open_sigs = set()
        if not sigs or float(t) <= t0:
            return []
        ev = C.make_takeover_event(t_start=t0, t_end=float(t), signals=sigs,
                                   session=session, world=world)
        self._last_event = ev
        self.n_emitted += 1
        return [ev]

    @property
    def segment_active(self) -> bool:
        return self._open_since is not None

    def clear(self, name: str) -> None:
        '''显式信号消失（STOP 文件被删 / 重新 arm）。'''
        self._explicit_since.pop(name, None)


class EventTimeline:
    '''把 shadow 行与接管事件对齐成**因果有序**的时间线。

    「因果」在这里的具体含义：

      * 排序只用 ``t``（不掺墙钟、不掺到达顺序）；
      * 每一行只引用 ``t' <= t`` 的信息；本类**不向前看**；
      * 时间线里的每个事件都带上「它在第几行之后发生」的索引，
        下游据此切段，不需要自己再排序。
    '''

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.events: list[dict] = []

    def add_shadow(self, row: dict) -> None:
        self.rows.append(row)

    def add_takeover(self, ev: dict) -> None:
        self.events.append(ev)

    def build(self) -> dict:
        rows = sorted(self.rows, key=lambda r: C._finite(r.get('t')))
        events = sorted(self.events, key=lambda e: C._finite(e.get('t_start')))
        # 每个事件挂在「第一个 t >= t_start 的行」之前 —— 严格不向前看。
        marks = []
        for ev in events:
            t0 = C._finite(ev.get('t_start'))
            idx = 0
            for i, r in enumerate(rows):
                if C._finite(r.get('t')) >= t0:
                    idx = i
                    break
            else:
                idx = len(rows)
            marks.append(dict(event=ev, first_row_at_or_after=idx))
        return dict(
            schema_version=1,
            n_rows=len(rows),
            n_events=len(events),
            t_min=(C._finite(rows[0].get('t')) if rows else None),
            t_max=(C._finite(rows[-1].get('t')) if rows else None),
            monotonic=(all(C._finite(rows[i].get('t'))
                           <= C._finite(rows[i + 1].get('t'))
                           for i in range(len(rows) - 1)) if len(rows) > 1 else True),
            events_with_index=marks,
            rows=rows,
        )

def make_shadow_tap(log_dir, *, session: str = '', world: str = '',
                    sample_prefix: str = '', append: bool = False):
    '''便捷构造：在 log_dir/shadow.jsonl 上开一个 ShadowTap。'''
    path = Path(log_dir) / 'shadow.jsonl'
    rec = C.ShadowRecorder(path, append=append)
    return ShadowTap(rec, session=session, world=world,
                     sample_prefix=sample_prefix)