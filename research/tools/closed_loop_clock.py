# -*- coding: utf-8 -*-
"""时钟域契约：把「三路日志能不能相减」从口头约定变成可校验的声明。

为什么要单独一个模块（2026-11-08 M2）
------------------------------------
第二阶段的 ``closed_loop_ingest`` 里写了一句注释说明「ActionTimeline 用 monotonic、
policy_live 用 perf_counter、两者不同域」，但那只是**注释** —— 代码里没有任何一行
去校验它，也没有任何地方记录「这一路到底是哪个域」。结果：

  * ``replay_fixture`` 的三路文件**根本不声明 clock_domain**（本轮审查确认）；
  * 如果调用方把 monotonic 域的时间线和 perf_counter 域的 obs_t 直接相减，
    得到的是一个**跨域垃圾差**，而代码不会拦；
  * 对齐报告只有 matched/unmatched 两个计数，**没有最大时间差、没有未来记录数**，
    无法判断「匹配上了」到底意味着「差 2 ms」还是「差 400 s」。

本项目的三个真实时钟域（都有代码出处）
--------------------------------------

| 路 | 域 | 出处 |
|---|---|---|
| ``policy_live.obs_t`` | ``perf_counter`` | ``policy_runner.py:37`` 注释 + ``:91/:98/:132`` ``time.perf_counter()`` |
| ``action_timeline.monotonic_time`` | ``monotonic`` | ``driver_log.py:33`` ``CLOCK_DOMAIN = \'monotonic\'`` |
| ``osc velocity`` | ``perf_counter`` | ``osc.py:321-324`` 显式把 clock 换成 ``time.perf_counter``（注释说明与 nav 同域） |
| ``marker sidecar`` | **由写入方声明** | 本模块要求必须给，不给即拒 |

⚠️ **Windows 上这两个域不可互换**：``time.monotonic()`` 是 ``GetTickCount64()``
（读数台阶 15.6 ms），``time.perf_counter()`` 是 QPC。二者的零点与分辨率都不同，
**相减没有物理意义**。所以本模块的原则是：

  1. **同域才可以按 t 直接对齐**；
  2. **跨域必须来自调用方的显式 offset**（带出处），否则拒绝；
  3. **绝不猜 offset**（不假设两域同源、不假设零点相同）。
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------- 域注册表

CLOCK_DOMAIN_PERF = 'perf_counter'
CLOCK_DOMAIN_MONO = 'monotonic'
CLOCK_DOMAIN_WALL = 'wall_time'
CLOCK_DOMAIN_SESSION_REL = 'session_relative'

CLOCK_DOMAINS = {
    CLOCK_DOMAIN_PERF: dict(
        unit='s',
        note='time.perf_counter()：QPC，高分辨率；零点进程相关，**跨进程不可比**',
        sources=('policy_runner.py:37/91/98/132', 'osc.py:321-324')),
    CLOCK_DOMAIN_MONO: dict(
        unit='s',
        note='time.monotonic()：Windows 上为 GetTickCount64，台阶 15.6 ms；**与 perf_counter 不可相减**',
        sources=('driver_log.py:33',)),
    CLOCK_DOMAIN_WALL: dict(
        unit='s',
        note='墙钟（time.time()）：可跨进程/跨机器，但会被系统对时跳变，**不保证单调**',
        sources=()),
    CLOCK_DOMAIN_SESSION_REL: dict(
        unit='s',
        note='相对本次录制起点的秒数（录像侧 run.json 的锚点口径）；单调，但**每个 session 各有自己的零点**',
        sources=('build_policy_dataset.py（frames.jsonl 的 t 相对 run.json）',)),
}

# 单位注册表：时间以外的量也要声明单位，否则跨单位相减同样是垃圾。
UNITS = {
    'mps': '米/秒',
    'normalized': '归一化 OSC 轴（约 -1..1）',
    's': '秒',
    'rad_s': '弧度/秒',
}


class ClockError(ValueError):
    '''时钟契约破损。**不静默修复**，该拒就拒。'''


def describe(domain: str) -> dict:
    '''返回某个时钟域的元数据。未知域抛错（不猜）。'''
    if domain not in CLOCK_DOMAINS:
        raise ClockError('未知时钟域 %r（已注册：%s）'
                         % (domain, sorted(CLOCK_DOMAINS)))
    return dict(domain=domain, **CLOCK_DOMAINS[domain])

# ---------------------------------------------------------------- 流声明

def make_stream(*, name: str, path: Any, clock_domain: str, time_field: str,
                unit: str = 's', session: Any = None, world: Any = None,
                offset_s: Any = None, offset_source: Any = None) -> dict:
    '''声明一路日志：它是谁、在哪个时钟域、时间字段叫什么、单位是什么。

    ``offset_s`` 是**跨域映射的唯一合法入口**：

        t_in_reference_domain = t_in_this_domain + offset_s

    ``offset_s`` 只在**跨域**时才需要；同域给了 offset 会被拒（防止有人用
    offset 掩盖「其实拿错文件了」）。给了 offset 必须同时给 ``offset_source``。
    '''
    if clock_domain not in CLOCK_DOMAINS:
        raise ClockError('%s：未知时钟域 %r' % (name, clock_domain))
    if unit not in UNITS:
        raise ClockError('%s：未知单位 %r' % (name, unit))
    if offset_s is not None and not offset_source:
        raise ClockError('%s：给了 offset_s 就必须给 offset_source（offset 必须有出处）'
                         % name)
    return dict(
        name=str(name),
        path=(None if path is None else str(path)),
        clock_domain=str(clock_domain),
        time_field=str(time_field),
        unit=str(unit),
        session=(None if session is None else str(session)),
        world=(None if world is None else str(world)),
        offset_s=(None if offset_s is None else float(offset_s)),
        offset_source=(None if offset_source is None else str(offset_source)),
    )


def plan_alignment(streams: Sequence) -> dict:
    '''决定「哪些路能直接对齐、哪些必须靠 offset、哪些根本不能比」。

    返回::

        {
          'reference': 'perf_counter',
          'groups': {'perf_counter': ['policy'], 'monotonic': ['timeline']},
          'direct': ['policy', 'velocity'],      # 与 reference 同域
          'cross_domain': [...],                 # 需要 offset 的
          'blocked': [...],                      # 无 offset 且跨域 → 拒绝
        }

    规则：

      * reference 取**第一条流的域**（调用方应按「策略观测」排第一）；
      * 同域的路进 ``direct``；
      * 跨域但有 ``offset_s`` 的进 ``cross_domain``（可用，但要明文标注）；
      * 跨域且无 offset 的进 ``blocked`` —— 调用方必须**停**，不能猜。
    '''
    if not streams:
        raise ClockError('至少要声明一路流')
    ref = streams[0]['clock_domain']
    groups: dict = {}
    direct, cross, blocked = [], [], []
    for s in streams:
        groups.setdefault(s['clock_domain'], []).append(s['name'])
        if s['clock_domain'] == ref:
            if s.get('offset_s') is not None:
                raise ClockError(
                    '%s 与参考域 %s 同域，不应给 offset_s（给了通常意味着拿错文件）'
                    % (s['name'], ref))
            direct.append(s['name'])
        elif s.get('offset_s') is not None:
            cross.append(dict(name=s['name'],
                              from_domain=s['clock_domain'], to_domain=ref,
                              offset_s=float(s['offset_s']),
                              offset_source=s['offset_source']))
        else:
            blocked.append(dict(name=s['name'], domain=s['clock_domain'],
                                reference=ref))
    return dict(reference=ref, groups=groups, direct=direct,
                cross_domain=cross, blocked=blocked,
                ok=bool(not blocked),
                note=('跨域必须给 offset_s 且带出处；无 offset 的路不会被读，'
                      '也不会被静默当成同域。'))


def map_time(value: float, stream: dict, reference_domain: str) -> float:
    '''把某一路的时间读数映射到参考域。**跨域无 offset 直接抛错**。'''
    v = float(value)
    if not math.isfinite(v):
        raise ClockError('%s：时间不是有限数（%r）' % (stream.get('name'), value))
    d = stream['clock_domain']
    if d == reference_domain:
        return v
    off = stream.get('offset_s')
    if off is None:
        raise ClockError(
            '%s 的时钟域是 %s，参考域是 %s，且没有 offset_s：'
            '**拒绝猜**。请提供带出处的 offset（见 make_stream）。'
            % (stream.get('name'), d, reference_domain))
    return v + float(off)

# ---------------------------------------------------------------- 因果匹配

def match_causal(reference_t: float, candidates: Sequence, *,
                 max_lag_s: float = 0.5) -> dict:
    '''取**不晚于** reference_t 的最近一条候选，并给出完整对齐报告。

    与第二阶段 ``_match_at_or_before`` 的区别：这里**必须**给报告，
    因为「匹配上了」本身不说明质量 —— 差 2 ms 和差 400 s 都是「匹配上」。

    返回::

        {
          'match': {...} 或 None,
          'lag_s': float 或 None,        # reference_t − 匹配记录的时间（>= 0）
          'lag_ok': bool,                # lag <= max_lag_s
          'n_future_skipped': int,       # 有多少候选因「晚于 reference_t」被跳过
          'reason': str,                 # 人类可读的判定理由
        }

    ⚠️ ``candidates`` 必须**已经按时间升序**且**已经映射到参考域**。
    本函数不排序、不映射 —— 那两件事由调用方做，因为映射需要 offset 出处。
    '''
    ref = float(reference_t)
    n_future = 0
    best = None
    best_lag = None
    for c in candidates:
        ct = float(c.get('t'))
        if ct > ref + 1e-9:
            n_future += 1
            continue
        lag = ref - ct
        if best is None or lag < best_lag:
            best, best_lag = c, lag
    if best is None:
        return dict(match=None, lag_s=None, lag_ok=False,
                    n_future_skipped=n_future,
                    reason=('没有任何候选不晚于参考时刻'
                            + ('（%d 条都更晚，未来记录不采用）' % n_future
                               if n_future else '')))
    ok = bool(best_lag <= float(max_lag_s) + 1e-9)
    return dict(match=best, lag_s=float(best_lag), lag_ok=ok,
                n_future_skipped=n_future,
                reason=('取到最近的历史记录（滞后 %.6f s）' % best_lag
                        + ('' if ok else '，但超过 max_lag_s=%.3f，视为不可用'
                           % float(max_lag_s))))


def summarise_alignment(reports: Sequence) -> dict:
    '''把逐拍的对齐报告汇成一份总账。**未来记录数与最大时间差都要给**。'''
    lags = [r['lag_s'] for r in reports if r.get('lag_s') is not None]
    matched = sum(1 for r in reports if r.get('match') is not None)
    lag_ok = sum(1 for r in reports if r.get('lag_ok'))
    future = sum(int(r.get('n_future_skipped') or 0) for r in reports)
    return dict(
        n_rows=len(reports),
        matched=int(matched),
        unmatched=int(len(reports) - matched),
        lag_ok=int(lag_ok),
        lag_exceeded=int(matched - lag_ok),
        max_lag_s=(float(max(lags)) if lags else None),
        median_lag_s=(float(sorted(lags)[len(lags) // 2]) if lags else None),
        n_future_records_skipped=int(future),
        note=('matched 只说明「有记录」，lag_ok 才说明「够近」。'
              'n_future_records_skipped > 0 是**正常**的（未来记录本就不该用），'
              '但它的数量要报出来，否则看不出「是不是整段都错位了」。'),
    )