# -*- coding: utf-8 -*-
"""通用 marker sidecar 写入器：**不绑定 Unity / VRChat / 任何具体宿主**。

为什么是 sidecar（2026-11-08 M2）
--------------------------------
操作者发「我接管了」的时机，可能来自：一个热键、一个 StreamDeck 按钮、
一个手机网页、一段终端命令、甚至录制结束后手写的 CSV。**通道千差万别**，
所以这里只定义一个**文件格式**和一组最小 API，让任何通道都能写进来。

三条纪律
--------
1. **只记事件，不记动作**：marker 只写「这里发生了接管」，**不写**策略块、
   不写执行轴、不写 reason。动作从 policy_live / action_timeline 里按时间取，
   不允许在 marker 里重复一遍（否则会出现两个真值源）。
2. **必须声明时钟域**：写的时候就要给 ``clock_domain``，因为事后无法可靠反推。
3. **start / end 必须成对**：``open_marker`` 开的段，``close_marker`` 必须闭合；
   进程退出时若仍有未闭合段，``finalize()`` 会**明确报告**而不是静默丢弃。

文件格式（JSONL，每行一个事件，append-only）
--------------------------------------------

    {"kind": "open",  "marker_id": "m001", "t": 12.34,
     "wall_time": 1699999999.0, "session": "20261109_100000",
     "world": "wrld_x", "clock_domain": "perf_counter",
     "marker_source": "hotkey_f9", "signal": "estop_file"}
    {"kind": "close", "marker_id": "m001", "t": 15.67, ...}

``signal`` 必须是 ``closed_loop_contract.TAKEOVER_SIGNALS`` 里的键，
且**只能**用 ``observed`` 级的（inferred 级是推断，不是人工观测）。

用法::

    .venv_xpu\\Scripts\\python.exe research\\tools\\closed_loop_marker_writer.py \\
        --sidecar navmesh_recordings/20261109/markers.jsonl \\
        --session 20261109_100000 --world wrld_x \\
        --clock-domain perf_counter --marker-source hotkey_f9 \\
        --open
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import closed_loop_contract as C  # noqa: E402
import closed_loop_clock as K  # noqa: E402

MARKER_SCHEMA_VERSION = 1

# 允许人工发出的信号：**只能**是 observed 级。
OBSERVED_SIGNALS = tuple(sorted(
    name for name, meta in C.TAKEOVER_SIGNALS.items()
    if meta['level'] == C.OBSERVED))

class MarkerError(ValueError):
    '''marker 契约破损。不静默修复。'''


def _now(domain: str):
    '''按声明的域取当前时刻。**域不同，取的函数不同** —— 这正是要显式声明的理由。'''
    if domain == K.CLOCK_DOMAIN_PERF:
        return time.perf_counter()
    if domain == K.CLOCK_DOMAIN_MONO:
        return time.monotonic()
    if domain == K.CLOCK_DOMAIN_WALL:
        return time.time()
    raise MarkerError('未知时钟域 %r' % (domain,))


class MarkerSidecar:
    '''append-only 的 marker 文件。一个进程一个实例，退出前调 ``finalize()``。'''

    def __init__(self, path, *, session: str, world: str, clock_domain: str,
                 marker_source: str, append: bool = True) -> None:
        if clock_domain not in K.CLOCK_DOMAINS:
            raise MarkerError('clock_domain 必须是 %s，收到 %r'
                              % (sorted(K.CLOCK_DOMAINS), clock_domain))
        if not session:
            raise MarkerError('必须给 session（否则事后无法归属到某次录制）')
        if not marker_source:
            raise MarkerError('必须给 marker_source（谁发的：热键/按钮/命令行…）')
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.session = str(session)
        self.world = str(world)
        self.clock_domain = str(clock_domain)
        self.marker_source = str(marker_source)
        self._open: dict = {}       # marker_id -> open 行的 t / wall_time
        self._seq = 0
        # ⚠️ 2026-11-08 M2 修：CLI 每次调用都是一个**新进程**，上一次 `--open` 的
        # 内存状态在 `--close` 那一次里根本不存在。所以 append 模式启动时必须
        # **从文件回读**已有的 open 段，否则「先 open 再 close」永远闭合不上。
        if append and self.path.exists() and self.path.stat().st_size > 0:
            try:
                prev = read_sidecar(self.path)
            except (MarkerError, OSError):
                prev = None
            if prev:
                for ev in prev['events']:
                    if not ev['closed'] and ev.get('marker_id'):
                        self._open[ev['marker_id']] = dict(
                            t=float(ev['t_start']), signal=ev.get('signal'))
                nums = [int(str(e['marker_id'])[1:])
                        for e in prev['events']
                        if str(e.get('marker_id', '')).startswith('m')
                        and str(e['marker_id'])[1:].isdigit()]
                self._seq = max(nums) if nums else 0
        self.n_opened = 0
        self.n_closed = 0
        self._fh = self.path.open('a' if append else 'w', encoding='utf-8')
        # 首行写一条 header：声明本次 sidecar 的时钟域，事后不必猜。
        if self.path.stat().st_size == 0:
            self._write(dict(
                kind='header',
                schema_version=MARKER_SCHEMA_VERSION,
                session=self.session, world=self.world,
                clock_domain=self.clock_domain,
                marker_source=self.marker_source,
                unit='s',
                note=('marker 只记事件，不记动作、不记 reason。'
                      '动作按时间从 policy_live / action_timeline 取。'),
                created_at=time.strftime('%Y-%m-%dT%H:%M:%S')))

    # ---- 写入 ----
    def _write(self, obj: dict) -> None:
        self._fh.write(json.dumps(obj, ensure_ascii=False,
                                  allow_nan=False) + chr(10))
        self._fh.flush()
        try:
            os.fsync(self._fh.fileno())
        except (OSError, ValueError):
            pass    # 某些文件系统不支持 fsync；不因此丢事件已经 flush 过

    def open_marker(self, *, signal: str, t=None, marker_id=None,
                    wall_time=None) -> dict:
        '''开一个接管段。返回写下去的那一行。

        ``signal`` 只能是 observed 级（``estop_file`` / ``autonomy_disarm`` /
        ``input_release`` / ``external_policy_owner``）。
        '''
        if signal not in C.TAKEOVER_SIGNALS:
            raise MarkerError('未知信号 %r（可用：%s）'
                              % (signal, sorted(C.TAKEOVER_SIGNALS)))
        if C.TAKEOVER_SIGNALS[signal]['level'] != C.OBSERVED:
            raise MarkerError(
                '%r 是 %s 级（inferred）信号，不能由人工 marker 发出：' 
                '人工 marker 只能是 observed 级；推断级必须由运行时自己算'
                % (signal, C.TAKEOVER_SIGNALS[signal]['level']))
        self._seq += 1
        mid = str(marker_id or ('m%04d' % self._seq))
        if mid in self._open:
            raise MarkerError('marker_id %r 已经开着，不能重复开' % mid)
        tt = float(_now(self.clock_domain) if t is None else t)
        row = dict(
            kind='open', marker_id=mid, t=tt,
            wall_time=float(time.time() if wall_time is None else wall_time),
            session=self.session, world=self.world,
            clock_domain=self.clock_domain,
            marker_source=self.marker_source,
            signal=signal)
        self._write(row)
        self._open[mid] = dict(t=tt, signal=signal)
        self.n_opened += 1
        return row
    def close_marker(self, *, marker_id: str, t=None,
                     wall_time=None) -> dict:
        '''闭合一个已开的段。未开过就闭合 => 拒（不静默建一条假 start）。'''
        mid = str(marker_id)
        if mid not in self._open:
            raise MarkerError(
                'marker_id %r 没有对应的 open；不能凭空闭合'
                '（缺 start 的 end 说明 marker 通道本身有问题，应当排查而不是补一条）'
                % mid)
        op = self._open.pop(mid)
        tt = float(_now(self.clock_domain) if t is None else t)
        if tt < op['t']:
            raise MarkerError(
                'close(%s) 的 t=%.6f 早于 open 的 t=%.6f' % (mid, tt, op['t']))
        row = dict(
            kind='close', marker_id=mid, t=tt,
            wall_time=float(time.time() if wall_time is None else wall_time),
            session=self.session, world=self.world,
            clock_domain=self.clock_domain,
            marker_source=self.marker_source,
            signal=op['signal'],
            duration_s=float(tt - op['t']))
        self._write(row)
        self.n_closed += 1
        return row

    def pending(self) -> list:
        '''仍未闭合的 marker_id 列表。'''
        return sorted(self._open)

    def finalize(self) -> dict:
        '''收尾：报告仍未闭合的段（**不替调用方补 close**）。'''
        try:
            self._fh.flush()
            self._fh.close()
        except Exception:  # noqa: BLE001
            pass
        pend = self.pending()
        return dict(path=str(self.path), session=self.session,
                    clock_domain=self.clock_domain,
                    n_opened=self.n_opened, n_closed=self.n_closed,
                    pending=pend, all_closed=not pend,
                    note=('pending 非空说明有段没闭合：这些段在导入时会变成'
                          ' open=True 的事件（t_end=None），不会被当成已结束。'))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.finalize()

    def __del__(self):
        '''兜底关闭文件句柄。

        2026-11-08 M2 加：调用方在 ``open_marker`` 抛错后若忘记 ``finalize()``，
        句柄会一直开着，Windows 上连 ``TemporaryDirectory`` 清理都会
        ``PermissionError``。这里只**关文件**，不改任何语义 —— 没闭合的段
        仍然是没闭合（``finalize()`` 才产出报告）。
        '''
        try:
            self._fh.close()
        except Exception:  # noqa: BLE001
            pass


def read_sidecar(path) -> dict:
    '''把 sidecar 折成标准接管事件（供 ``closed_loop_markers`` 使用）。

    **本函数不做任何推断**：open 没有对应 close 就输出 ``t_end=None``；
    close 没有对应 open 就整条计入 ``orphans``。
    '''
    p = Path(path)
    if not p.exists():
        raise MarkerError('sidecar 不存在：%s' % p)
    rows, bad = [], []
    with p.open(encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append((i, json.loads(line)))
            except json.JSONDecodeError as exc:
                bad.append(dict(line=i, why=str(exc)))

    header = next((r for _, r in rows if r.get('kind') == 'header'), None)
    events: dict = {}
    orphans = []
    for line_no, r in rows:
        kind = r.get('kind')
        if kind == 'header':
            continue
        mid = r.get('marker_id')
        if kind == 'open':
            events[mid] = dict(
                marker_id=mid, t_start=float(r.get('t')), t_end=None,
                signal=r.get('signal'), session=r.get('session'),
                world=r.get('world'),
                clock_domain=r.get('clock_domain'),
                marker_source=r.get('marker_source'),
                wall_time=r.get('wall_time'),
                marker_line=line_no, closed=False)
        elif kind == 'close':
            ev = events.get(mid)
            if ev is None:
                orphans.append(dict(line=line_no, marker_id=mid,
                                    why='close 没有对应 open'))
                continue
            ev['t_end'] = float(r.get('t'))
            ev['closed'] = True
        else:
            orphans.append(dict(line=line_no, marker_id=mid,
                                why='未知 kind %r' % (kind,)))

    return dict(
        path=str(p),
        header=header,
        clock_domain=(header or {}).get('clock_domain'),
        session=(header or {}).get('session'),
        world=(header or {}).get('world'),
        n_events=len(events),
        n_closed=sum(1 for e in events.values() if e['closed']),
        n_open=sum(1 for e in events.values() if not e['closed']),
        events=[events[k] for k in sorted(events)],
        orphans=orphans,
        bad_lines=bad,
    )

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description='人工 marker sidecar 写入器（只记事件，不记动作/不记 reason）')
    ap.add_argument('--sidecar', required=True)
    ap.add_argument('--session', required=True)
    ap.add_argument('--world', default='')
    ap.add_argument('--clock-domain', required=True,
                    choices=sorted(K.CLOCK_DOMAINS))
    ap.add_argument('--marker-source', required=True,
                    help='谁发的（hotkey_f9 / streamdeck_1 / cli / http_button…）')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--open', action='store_true', help='开一段')
    g.add_argument('--close', default='', metavar='MARKER_ID', help='闭合某段')
    g.add_argument('--read', action='store_true', help='只读回显（不写）')
    ap.add_argument('--signal', default='estop_file',
                    choices=list(OBSERVED_SIGNALS),
                    help='open 用：必须是 observed 级信号')
    ap.add_argument('--marker-id', default='', help='可选；缺省自动 mNNNN')
    a = ap.parse_args(argv)

    if a.read:
        rep = read_sidecar(a.sidecar)
        print('clock_domain = %s' % rep['clock_domain'])
        print('events = %d（闭合 %d / 未闭合 %d）'
              % (rep['n_events'], rep['n_closed'], rep['n_open']))
        for e in rep['events']:
            print('  %s  %.3f -> %s  %s'
                  % (e['marker_id'], e['t_start'], e['t_end'], e['signal']))
        for o in rep['orphans']:
            print('  孤儿 L%s: %s' % (o['line'], o['why']))
        return 0

    sc = MarkerSidecar(a.sidecar, session=a.session, world=a.world,
                       clock_domain=a.clock_domain,
                       marker_source=a.marker_source)
    try:
        if a.open:
            row = sc.open_marker(signal=a.signal,
                                 marker_id=(a.marker_id or None))
            print('opened %s at t=%.6f（%s）'
                  % (row['marker_id'], row['t'], row['clock_domain']))
        else:
            row = sc.close_marker(marker_id=a.close)
            print('closed %s at t=%.6f（时长 %.3f s）'
                  % (row['marker_id'], row['t'], row['duration_s']))
    except MarkerError as exc:
        raise SystemExit('marker 被拒：%s' % exc) from exc
    finally:
        st = sc.finalize()
    print('sidecar = %s' % st['path'])
    if st['pending']:
        print('  仍未闭合: %s' % st['pending'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())