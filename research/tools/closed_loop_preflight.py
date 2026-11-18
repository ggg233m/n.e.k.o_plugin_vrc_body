# -*- coding: utf-8 -*-
"""``closed_loop_preflight``：录制**之前**的只读体检。

它回答一个问题：**现在能不能开始一次人工纠正/DAgger 录制？**

四态结论（**互斥**，按「能做什么」从强到弱排）
--------------------------------------------------

| status | 含义 |
|---|---|
| ``ready`` | 四路都齐、同域或已给 offset、schema 合格、输出目录为空 ⇒ **可以开始录制** |
| ``dry_run_only`` | 策略侧可用，但缺真实速度或时间线 ⇒ 只能 dry-run / 只能离线还原 |
| ``missing_velocity`` | 有 policy + timeline，但**没有真实速度** ⇒ 无法判断「动了没有」，接管检测失效 |
| ``missing_marker`` | 数据侧够用，但**没有 marker 写入通道/示例** ⇒ 录了也没法标接管 |
| ``blocked`` | 时钟域跨域且无 offset / schema 不合格 / 输出目录非空 ⇒ **不能开始** |

设计原则
--------
* **不启动任何进程/服务/VRChat**：本模块只 ``Path.exists()`` / 读文件 / 算哈希；
  连 ``subprocess`` 都不 import。有测试专门断言这一点。
* **不写原始录制目录**：所有写操作只发生在 ``--out`` 指定的体检报告路径；
  对输入目录只读。
* **不猜**：任何缺项都进 ``missing`` 或 ``blockers``，不填默认值。

用法::

    .venv_xpu\\Scripts\\python.exe research\\tools\\closed_loop_preflight.py \\
        --recording-dir navmesh_recordings/20261109_planned \\
        --out .venv_xpu\\runs\\preflight_20261109.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import closed_loop_clock as K  # noqa: E402

# ---- 四态 ----
STATUS_READY = 'ready'
STATUS_DRY_RUN = 'dry_run_only'
STATUS_MISSING_VELOCITY = 'missing_velocity'
STATUS_MISSING_MARKER = 'missing_marker'
STATUS_BLOCKED = 'blocked'

# 未来的录制目录里，各路日志的默认文件名（与现有链路一致）。
DEFAULT_FILES = dict(
    policy='policy_live.jsonl',
    timeline='action_timeline.jsonl',
    velocity='osc_velocity.jsonl',
    markers='markers.jsonl',
    session='run.json',
)

# 每路的最小必需字段（用于 schema 检查）。
REQUIRED_FIELDS = dict(
    policy=('obs_t', 'block'),
    timeline=('monotonic_time', 'input_command'),
    velocity=('t',),
    markers=('t_start', 'signals'),
)

def _read_jsonl_head(path: Path, limit: int = 200) -> tuple:
    '''只读前 N 行做 schema 抽样。坏行计数但不当场抛（preflight 要汇总问题）。'''
    rows, bad = [], 0
    with path.open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if len(rows) >= limit:
                break
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def _check_stream(name: str, path: Path, required: tuple, warnings: list) -> dict:
    '''检查一路文件：是否存在、schema 是否合格、时间是否单调。**只读**。'''
    info = dict(name=name, path=str(path), exists=False, n_rows=0, n_bad=0,
                missing_fields=[], monotonic=None, t_min=None, t_max=None)
    if not path.exists():
        return info
    info['exists'] = True
    rows, bad = _read_jsonl_head(path)
    info['n_rows'] = len(rows)
    info['n_bad'] = int(bad)
    if bad:
        warnings.append('%s 有 %d 条坏行（只抽样了前 200 行）' % (name, bad))
    if not rows:
        warnings.append('%s 存在但没有任何有效行' % name)
        return info

    miss = [f for f in required if not any(f in r for r in rows)]
    info['missing_fields'] = miss
    if miss:
        warnings.append('%s 缺必需字段 %s' % (name, miss))

    tf = {'policy': 'obs_t', 'timeline': 'monotonic_time',
          'velocity': 't', 'markers': 't_start'}[name]
    ts = [r.get(tf) for r in rows if isinstance(r.get(tf), (int, float))]
    if ts:
        info['t_min'] = float(min(ts))
        info['t_max'] = float(max(ts))
        info['monotonic'] = all(ts[i] <= ts[i + 1] for i in range(len(ts) - 1))
        if not info['monotonic']:
            warnings.append('%s 的时间**不单调**（文件内乱序；按 t 排序后仍可用，'
                            '但这说明写入侧没保证顺序，需要确认）' % name)
    return info


def _looks_like_vrcchat_process() -> bool:
    '''**故意返回 False 的桩**：preflight 不许探测/启动外部进程。

    留这个函数是为了让测试能断言「没有调用它」，并给读代码的人一个明确信号：
    这里**本可以**检查 VRChat 在不在跑，但我们选择不查 —— 因为查进程已经
    越过「纯离线只读」的边界，而且 preflight 的结论不该依赖机器上恰好开着什么。
    '''
    return False

def preflight(recording_dir, *, out_dir=None, clock_decls=None,
              require_velocity=True, require_markers=True) -> dict:
    '''体检主入口。**只读输入目录；只写 out_dir**。

    ``clock_decls`` 由调用方给：{路名: {'clock_domain': ..., 'offset_s': ...}}。
    不给就按真实链路的默认域推断，并在报告里**明确写「这是推断，不是声明」**。
    '''
    rep = dict(
        schema_version=1,
        created_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
        recording_dir=(None if recording_dir is None else str(recording_dir)),
        status=None,
        streams={}, missing=[], blockers=[], warnings=[],
        clock=dict(declared=False, plan=None, streams={}),
        out_dir_writable=None,
        can_start_recording=False,
        can_run_dry_run=False,
        note=('本工具不启动任何进程/服务/VRChat，不写原始录制目录。'
              '结论只基于磁盘上的文件，不代表链路已经在跑。'),
    )
    root = None if recording_dir is None else Path(recording_dir)

    # ---- 1) 文件存在性 + schema ----
    infos = {}
    for name in ('policy', 'timeline', 'velocity', 'markers'):
        path = (root / DEFAULT_FILES[name]) if root is not None else Path('__none__')
        infos[name] = _check_stream(name, path, REQUIRED_FIELDS[name], rep['warnings'])
        rep['streams'][name] = infos[name]
    rep['streams']['session'] = dict(
        name='session',
        path=str((root / DEFAULT_FILES['session']) if root is not None else ''),
        exists=bool(root is not None and (root / DEFAULT_FILES['session']).exists()))

    for name in ('policy', 'timeline', 'velocity', 'markers'):
        if not infos[name]['exists']:
            rep['missing'].append('%s（%s 不存在）' % (name, DEFAULT_FILES[name]))
        elif infos[name]['missing_fields']:
            rep['blockers'].append('%s 缺必需字段 %s'
                                   % (name, infos[name]['missing_fields']))

    # ---- 2) 时钟域 ----
    default_domains = dict(policy=K.CLOCK_DOMAIN_PERF,
                           timeline=K.CLOCK_DOMAIN_MONO,
                           velocity=K.CLOCK_DOMAIN_PERF,
                           markers=K.CLOCK_DOMAIN_SESSION_REL)
    decl = dict(clock_decls or {})
    rep['clock']['declared'] = bool(decl)
    streams = []
    for name in ('policy', 'timeline', 'velocity', 'markers'):
        if not infos[name]['exists']:
            continue
        d = decl.get(name) or {}
        domain = d.get('clock_domain') or default_domains[name]
        st = K.make_stream(
            name=name, path=infos[name]['path'], clock_domain=domain,
            time_field={'policy': 'obs_t', 'timeline': 'monotonic_time',
                        'velocity': 't', 'markers': 't_start'}[name],
            unit='s', offset_s=d.get('offset_s'),
            offset_source=d.get('offset_source'))
        streams.append(st)
        rep['clock']['streams'][name] = dict(
            clock_domain=domain,
            declared=bool(d.get('clock_domain')),
            offset_s=st['offset_s'], offset_source=st['offset_source'],
            unit=st['unit'])
    # 2026-11-09 M2 二修（审计发现）：时钟阻塞与四态判定是**两个正交维度**，
    # 早期把它们塞进同一个 blockers 列表，后果是：默认按真实链路推断时
    # timeline=monotonic 而 policy=perf_counter **必然跨域**，于是只要核心两路在场
    # 就 blocked —— ``missing_velocity`` / ``missing_marker`` 两态**永远不可达**，
    # 成了死代码。这与需求「明确区分四态」直接冲突。
    #
    # 现在拆成两个维度：
    #   * ``status``         —— 「数据齐不齐」（四态，按可做的事排）；
    #   * ``clock.blockers`` —— 「能不能对齐」（独立判定，单独报）。
    # 二者在 ``can_start_recording`` 处汇合：四态 ready **且** 时钟 ok 才算能开录。
    # 这样「缺速度」不会被「跨域」遮住，人能看到真正该补的是什么。
    clock_blockers = []
    if streams:
        plan = K.plan_alignment(streams)
        rep['clock']['plan'] = plan
        if not plan['ok']:
            for b in plan['blocked']:
                clock_blockers.append(
                    '%s 的时钟域是 %s，参考域是 %s，且未声明 offset_s：'
                    '不能按 t 直接对齐，也**不允许猜**'
                    % (b['name'], b['domain'], b['reference']))
        if not rep['clock']['declared']:
            rep['warnings'].append(
                'clock_domain 是**按真实链路推断的默认值**，不是录制侧的显式声明。'
                '正式录制应在 run.json 或各路首行声明 clock_domain。')
    rep['clock']['blockers'] = clock_blockers
    rep['clock']['ok'] = not clock_blockers

    # ---- 3) 输出目录 ----
    if out_dir is not None:
        od = Path(out_dir)
        nonempty = od.exists() and any(od.iterdir())
        rep['out_dir_writable'] = dict(path=str(od), exists=od.exists(),
                                       nonempty=bool(nonempty))
        if nonempty:
            rep['blockers'].append(
                'out_dir 已存在且非空（%s）：录制会覆盖历史产物' % od)
    else:
        rep['warnings'].append('没给 --out-dir：无法检查输出目录是否会覆盖')
    # ---- 4) 四态判定（**只看数据齐不齐**，不看时钟）----
    # 顺序按「能做什么」从强到弱。早期版本先判 marker，导致「四个文件全不存在」
    # 被报成 missing_marker —— 那会让人以为「只差 marker」，而实际连 dry-run 都做不了。
    have = {n: infos[n]['exists'] and not infos[n]['missing_fields']
            for n in ('policy', 'timeline', 'velocity', 'markers')}
    if rep['blockers']:
        # schema 破损 / 输出目录非空 —— 这些是真·阻塞，优先。
        rep['status'] = STATUS_BLOCKED
    elif not have['policy']:
        # 连策略日志都没有：什么都做不了。这不是「缺 marker」，是根本没开始。
        rep['status'] = STATUS_BLOCKED
        rep['blockers'].append(
            '连 policy_live.jsonl 都没有：既不能开始录制，也不能 dry-run，'
            '也不能离线还原。请先确认录制链路已按协议打开日志。')
    elif not (have['policy'] and have['timeline']):
        rep['status'] = STATUS_DRY_RUN
    elif require_velocity and not have['velocity']:
        rep['status'] = STATUS_MISSING_VELOCITY
    elif require_markers and not have['markers']:
        rep['status'] = STATUS_MISSING_MARKER
    else:
        rep['status'] = STATUS_READY

    rep['status_meaning'] = {
        STATUS_READY: '四路齐全，可以开始一次人工纠正录制',
        STATUS_DRY_RUN: '只有策略侧可用，只能 dry-run 或离线从 policy_live 还原',
        STATUS_MISSING_VELOCITY: '缺真实速度：无法判断「动了没有」，接管检测失效',
        STATUS_MISSING_MARKER: '缺 marker 写入通道：录了也没法标接管事件',
        STATUS_BLOCKED: 'schema 破损 / 连 policy 都没有 / 输出目录非空',
    }[rep['status']]

    # 「能开始录制」= 两个维度都通过：数据齐（四态 ready）**且** 时钟能对齐。
    rep['can_start_recording'] = bool(rep['status'] == STATUS_READY
                                      and rep['clock']['ok'])
    rep['can_run_dry_run'] = bool(have['policy'])
    # 明确分开报，避免「因为跨域而 blocked」被误读成「数据不全」。
    _why = []
    if rep['status'] != STATUS_READY:
        _why.append('数据侧：' + rep['status_meaning'])
    if not rep['clock']['ok']:
        _why.extend('时钟：' + b for b in rep['clock']['blockers'])
    rep['why_not_ready'] = _why

    # ⚠️ 2026-11-09 三修（审计观察）：`status == 'ready'` 但 `clock.ok == False` 是
    # **合法的组合**（数据齐，但时钟对不上）。只读 status 的下游会误以为「可以开录」。
    # 这里加一条显式契约字段 + 一行警告，把「status 不等于放行」写在数据里，
    # 不指望调用方一定记得去读 can_start_recording。
    rep['schema_contract'] = dict(
        sole_start_gate='can_start_recording',
        note=('**不要**只看 status。status 只表示数据齐不齐；'
              'status==ready 且 clock.ok==False 是合法组合（数据齐但时钟对不上）。'
              '唯一正确的放行判据是 can_start_recording。'))
    if rep['status'] == STATUS_READY and not rep['clock']['ok']:
        rep['warnings'].append(
            'status 是 ready 但时钟对不上：**不能开始录制**。'
            '请用 can_start_recording 判断，或用 why_not_ready 看具体卡在哪。')

    # ---- 5) 落盘（只写 out_dir，不碰输入）----
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        p = od / 'preflight.json'
        p.write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                     encoding='utf-8')
        rep['report_path'] = str(p)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description='录制前的只读体检（不启动进程/服务/VRChat，不写录制目录）')
    ap.add_argument('--recording-dir', default='',
                    help='未来一次录制的目录（只读）或 replay fixture 目录')
    ap.add_argument('--out-dir', default='', help='体检报告输出目录（可写）')
    ap.add_argument('--clock-json', default='',
                    help='各路的 clock_domain/offset 声明（json 文件或内联 json）')
    ap.add_argument('--no-require-velocity', action='store_true')
    ap.add_argument('--no-require-markers', action='store_true')
    a = ap.parse_args(argv)

    decl = None
    if a.clock_json:
        raw = a.clock_json
        if Path(raw).exists():
            decl = json.loads(Path(raw).read_text(encoding='utf-8'))
        else:
            decl = json.loads(raw)

    try:
        rep = preflight(
            Path(a.recording_dir) if a.recording_dir else None,
            out_dir=(Path(a.out_dir) if a.out_dir else None),
            clock_decls=decl,
            require_velocity=not a.no_require_velocity,
            require_markers=not a.no_require_markers)
    except K.ClockError as exc:
        raise SystemExit('时钟契约被拒：%s' % exc) from exc

    print('status = %s' % rep['status'])
    print('  数据侧: %s' % rep['status_meaning'])
    print('  时钟侧: %s' % ('ok' if rep['clock']['ok'] else '有阻塞'))
    print('can_start_recording = %s' % rep['can_start_recording'])
    print('can_run_dry_run     = %s' % rep['can_run_dry_run'])
    for w in rep.get('why_not_ready') or []:
        print('  未就绪: %s' % w)
    for n in ('policy', 'timeline', 'velocity', 'markers'):
        s = rep['streams'][n]
        print('  %-8s exists=%-5s rows=%-5d monotonic=%s'
              % (n, s['exists'], s['n_rows'], s['monotonic']))
    for b in rep['blockers']:
        print('  阻塞: %s' % b)
    for m in rep['missing']:
        print('  缺: %s' % m)
    for w in rep['warnings']:
        print('  警告: %s' % w)
    if rep.get('report_path'):
        print('[done] %s' % rep['report_path'])
    return 0 if rep['status'] != STATUS_BLOCKED else 1


if __name__ == '__main__':
    raise SystemExit(main())