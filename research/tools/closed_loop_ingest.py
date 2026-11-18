# -*- coding: utf-8 -*-
"""把一次运行的原始日志聚合成闭环数据包（只读，**不产训练数据**）。

输出（全部是**新文件**，源日志一个字节都不改）：

    <out>/shadow.jsonl        每拍一条（双轨：策略块 / 执行轴 / 物理速度）
    <out>/takeover.jsonl      接管事件（reason 恒 None + reason_source=unlabeled）
    <out>/summary.json        计数、缺什么、为什么缺

**本工具不产出训练集。** 它只把「现在能观测到的东西」按契约整理出来，
让缺口可审计：shadow 有多少拍、接管事件有多少条、其中多少条有真值标签（预期 0）。

输入从哪来：

* ``--policy-log``   PolicyRunner 的 ``policy_live.jsonl``（dry_run 时写，字段含
  ``obs_t``/``block``/``latency_ms``/``stop``/``body``）；
* ``--timeline``     ActionTimeline 的 ``action_timeline.jsonl``（含
  ``monotonic_time``/``input_command``/``actual_send_result``）；
* ``--estop``        写成 `true` 表示本次运行**出现**过 STOP 文件（由调用方观测）。

三路都可缺省；缺哪一路就在 summary 里如实写 ``missing``，不猜、不补。

用法::

    .venv_xpu\\Scripts\\python.exe research\\tools\\closed_loop_ingest.py \\
        --policy-log policy\\policy_live.jsonl \\
        --out .venv_xpu\\runs\\closed_loop_dry_20261108
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import closed_loop_contract as C  # noqa: E402


def _read_jsonl(path: Path) -> list:
    out = []
    bad = 0
    with path.open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return out, bad


def _block_from(row: dict):
    b = row.get('block')
    if not isinstance(b, list) or len(b) != 12:
        return None
    return b


# ---------------------------------------------------------------- 时间线因果并入

def _timeline_index(rows: list):
    '''把 ActionTimeline 的行整理成**按时间排序**的索引。

    ActionTimeline 的时钟域是 ``monotonic``（见 driver_log.CLOCK_DOMAIN），
    而 policy_live 的 ``obs_t`` 是 ``perf_counter`` —— **两者不同域，不能直接比**。
    所以本函数只保证「按 t 排序」，**不假设跨域可比**；调用方必须先做域换算，
    或在同一域下产出两路日志。这一点在 summary 里如实写。

    ActionTimeline 每行的有用字段（driver_log.py:876-892）：

      ``input_command.forward`` / ``input_command.strafe`` / ``input_command.source``
      ``actual_send_result``（sent / failed / unknown）
      ``turn_intent.yaw_delta``
    '''
    out = []
    for i, r in enumerate(rows):
        t = r.get('monotonic_time')
        if not isinstance(t, (int, float)):
            continue
        cmd = r.get('input_command') or {}
        out.append(dict(
            idx=i,
            t=float(t),
            forward=C._finite(cmd.get('forward')),
            strafe=C._finite(cmd.get('strafe')),
            source=C._text(cmd.get('source'), 32),
            send_result=C._text(r.get('actual_send_result'), 16) or 'unknown',
            yaw_delta=C._finite((r.get('turn_intent') or {}).get('yaw_delta')),
        ))
    out.sort(key=lambda x: x['t'])
    return out


def _match_at_or_before(index: list, t: float):
    '''取**不晚于** t 的最近一条。没有就返回 None（**不向前看**）。

    用二分：index 已按 t 升序。同 t 时取最后一条（后写的覆盖先写的），
    这与 ActionTimeline 的 append-only 语义一致。
    '''
    if not index:
        return None
    lo, hi = 0, len(index) - 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if index[mid]['t'] <= t + 1e-9:
            best = index[mid]
            lo = mid + 1
        else:
            hi = mid - 1
    return best

def _velocity_index(rows: list):
    '''把 OSC 回传速度行整理成按 t 升序的索引。

    OSC 侧字段是 ``vx`` / ``vz`` / ``vy``（见 osc.py:898-911 的 velocity_x/z）。
    单位是**世界米/秒**，与 policy_block 同单位。
    '''
    out = []
    for i, r in enumerate(rows):
        t = r.get('t')
        if not isinstance(t, (int, float)):
            continue
        out.append(dict(idx=i, t=float(t),
                        vec=[C._finite(r.get('vx')), C._finite(r.get('vz')),
                             C._finite(r.get('vy'))],
                        # 记录谁是上游：OSC / 其它。不猜成 mps。
                        source=C._text(r.get('source'), 24) or 'osc'))
    out.sort(key=lambda x: x['t'])
    return out


def _timeline_to_execution(match) -> dict:
    '''把一条时间线记录翻成 shadow 的「执行侧」三件套。

    **单位口径**：ActionTimeline 的 forward/strafe 是**归一化 OSC 轴**（-1..1），
    不是 m/s。所以这里显式标 ``unit='normalized'``，契约层据此不算跨单位 l2。

    ``executed_source`` 的判定：

      * ``send_result == 'sent'``   → ``policy``（我们发了，且驱动侧报成功）；
      * ``send_result == 'failed'`` → ``none``（发了但失败，等于没发出去）；
      * ``unknown`` / 其它          → ``other``（不知道该算谁的，不猜成 policy）。
    '''
    if match is None:
        return dict(executed_axes=None, executed_source='none',
                    executed_axes_unit=None, timeline_t=None,
                    timeline_source=None, send_result=None, yaw_delta=None)
    sr = match['send_result']
    if sr == 'sent':
        src = 'policy'
    elif sr == 'failed':
        src = 'none'
    else:
        src = 'other'
    return dict(
        executed_axes=[match['strafe'], match['forward'], 0.0],
        executed_source=src,
        executed_axes_unit='normalized',
        timeline_t=match['t'],
        timeline_source=(match['source'] or None),
        send_result=sr,
        yaw_delta=match['yaw_delta'],
    )


def ingest(policy_log, timeline=None, estop_seen=False,
           out_dir=None, session='', world='', velocity=None):
    rep = dict(
        schema_version=1,
        created_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
        inputs=dict(policy_log=(None if policy_log is None else str(policy_log)),
                    timeline=(None if timeline is None else str(timeline)),
                    velocity=(None if velocity is None else str(velocity)),
                    estop_seen=bool(estop_seen)),
        missing=[], warnings=[],
        n_shadow_rows=0, n_shadow_skipped=0,
        n_takeover_events=0, n_takeover_labeled=0,
        note=('本工具只整理可观测事实，不产训练集；takeover.reason 恒 None，'
              'reason_source=unlabeled。'),
    )
    rows = []

    # ---- ActionTimeline 索引（第二阶段新增：原来 --timeline 只是被接收，从未被读）----
    tl_index = []
    tl_stats = dict(n_rows=0, n_bad=0, n_usable=0, matched=0, unmatched=0,
                    clock_domain=(None if timeline is None else 'monotonic'),
                    note=('ActionTimeline 用 monotonic 域；policy_live 的 obs_t 是 '
                          'perf_counter 域。两者不同域，本工具只按 t 排序取不晚于 obs_t 的＝最近记录，'
                          '不做跨域换算。若两路日志来自不同时钟域，匹配率会明显偏低。'))
    if timeline is None or not Path(timeline).exists():
        rep['missing'].append('timeline（没有 ActionTimeline 日志，shadow 的 '
                              'executed_axes / executed_source 恒为 None / none）')
    else:
        tl_raw, tl_bad = _read_jsonl(Path(timeline))
        tl_index = _timeline_index(tl_raw)
        tl_stats.update(n_rows=len(tl_raw), n_bad=int(tl_bad),
                        n_usable=len(tl_index))
        if not tl_index:
            rep['missing'].append('timeline 里没有任何可用的 monotonic_time 行')
        if tl_bad:
            rep['warnings'].append('timeline 有 %d 条坏行（已跳过）' % tl_bad)

    # ---- 物理速度索引（第二阶段新增：第三路）----
    # OSC 回传的 VelocityX/VZ 是**世界米/秒**，是判断「动了没有」的唯一真值。
    # 缺这一路 => velocity 恒 None，mismatch 里的两个量都算不出来（**不填 0**）。
    vel_index = []
    vel_stats = dict(n_rows=0, n_bad=0, n_usable=0, matched=0, unmatched=0,
                     note=('OSC 回传速度，单位 m/s。只取不晚于 obs_t 的最近一条。'))
    if velocity is None or not Path(velocity).exists():
        rep['missing'].append('velocity（没有 OSC 回传速度日志，shadow 的 velocity 恒为'
                              ' None；mismatch.policy_vs_velocity / command_vs_velocity'
                              ' 都不会产出）')
    else:
        v_raw, v_bad = _read_jsonl(Path(velocity))
        vel_index = _velocity_index(v_raw)
        vel_stats.update(n_rows=len(v_raw), n_bad=int(v_bad),
                         n_usable=len(vel_index))
        if not vel_index:
            rep['missing'].append('velocity 里没有任何可用的 t 行')
        if v_bad:
            rep['warnings'].append('velocity 有 %d 条坏行（已跳过）' % v_bad)

    # ---- shadow：从 policy_live.jsonl 还原 ----
    if policy_log is None or not Path(policy_log).exists():
        rep['missing'].append('policy_log（没有策略日志，shadow 为空）')
    else:
        raw, bad = _read_jsonl(Path(policy_log))
        if bad:
            rep['warnings'].append('policy_log 有 %d 条坏行（已跳过）' % bad)
        for i, r in enumerate(raw):
            block = _block_from(r)
            if block is None:
                # 这些是 _emit_zero / error 行，不是真正的策略块。
                rep['n_shadow_skipped'] += 1
                continue
            obs_t = r.get('obs_t')
            if not isinstance(obs_t, (int, float)):
                rep['n_shadow_skipped'] += 1
                continue
            body = r.get('body') or [0.0, 0.0]
            # 因果匹配：只取**不晚于**本拍 obs_t 的最近一条时间线记录。
            # 没有就保持 None / none —— 绝不填 0，也绝不拿未来的记录充数。
            tl_match = _match_at_or_before(tl_index, float(obs_t))
            exec_side = _timeline_to_execution(tl_match)
            if tl_match is not None:
                tl_stats['matched'] += 1
            elif tl_index:
                tl_stats['unmatched'] += 1
            # 物理速度：优先用 policy_live 自带的（若调用方已合并），否则按因果匹配
            # 从 OSC 速度日志里取**不晚于** obs_t 的最近一条。两者都没有 => None（不填 0）。
            if isinstance(r.get('velocity'), list):
                _vel = r.get('velocity')
            else:
                _vm = _match_at_or_before(vel_index, float(obs_t))
                _vel = (None if _vm is None else list(_vm['vec']))
                if _vm is not None:
                    vel_stats['matched'] += 1
                elif vel_index:
                    vel_stats['unmatched'] += 1
            try:
                row = C.make_shadow_row(
                    sample_id='%s/%06d' % (session or 'unknown', i),
                    t=float(obs_t), obs_t=float(obs_t),
                    policy_block=block,
                    executed_axes=exec_side['executed_axes'],
                    executed_source=exec_side['executed_source'],
                    executed_axes_unit=exec_side['executed_axes_unit'],
                    velocity=_vel,
                    latency_ms=float(r.get('latency_ms') or 0.0),
                    stop=bool(r.get('stop') or r.get('gated')),
                    stop_source=r.get('stop_source'),
                    stale=bool(r.get('stale')),
                    world=world, session=session,
                    # 时间线元数据作为**附加诊断字段**，不进契约主体
                    extra=dict(timeline_t=exec_side['timeline_t'],
                               timeline_source=exec_side['timeline_source'],
                               send_result=exec_side['send_result'],
                               timeline_yaw_delta=exec_side['yaw_delta']))
            except C.SchemaError as exc:
                rep['warnings'].append('第 %d 行不合格：%s' % (i, exc))
                rep['n_shadow_skipped'] += 1
                continue
            rows.append(row)
    rep['n_shadow_rows'] = len(rows)
    rep['timeline'] = tl_stats
    rep['velocity'] = vel_stats
    if tl_stats['n_usable'] and tl_stats['matched'] == 0:
        rep['warnings'].append(
            'timeline 有 %d 条可用记录，但一条都没匹配上：两路日志可能来自不同时钟域'
            '（monotonic vs perf_counter），或时间线全部晚于策略观测。'
            '这不是 bug，但意味着执行侧全为 None。' % tl_stats['n_usable'])

    # ---- takeover：只造**可观测**事件，reason 恒 None ----
    events = []
    if estop_seen:
        ts = [r['t'] for r in rows]
        events.append(C.make_takeover_event(
            t_start=(min(ts) if ts else 0.0),
            t_end=(max(ts) if ts else None),
            signals=['estop_file'],
            session=session, world=world))
    rep['n_takeover_events'] = len(events)
    rep['n_takeover_labeled'] = sum(1 for e in events if e['reason'] is not None)
    if not events:
        rep['missing'].append(
            '任何人工接管事件（当前链路没有任何人类输入通道；'
            'estop_file / autonomy_disarm / input_release / external_policy_owner '
            '四类显式信号本次均未观测到）')

    # ---- 落盘 ----
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sh = out / 'shadow.jsonl'
        if rows:
            with C.ShadowRecorder(sh) as rec:
                for r in rows:
                    rec.write(r)
        else:
            sh.write_text('', encoding='utf-8')
        (out / 'takeover.jsonl').write_text(
            ''.join(json.dumps(e, ensure_ascii=False, allow_nan=False) + chr(10)
                    for e in events), encoding='utf-8')
        rep['out_dir'] = str(out)
        rep['out_files'] = dict(
            shadow=str(sh),
            takeover=str(out / 'takeover.jsonl'),
            summary=str(out / 'summary.json'))
        (out / 'summary.json').write_text(
            json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    return rep

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description='闭环数据聚合（两个子命令：ingest=从日志还原；'
                    'dagger-merge=BC 与人工纠正段合并）')
    # ---- 子命令：dagger-merge（2026-11-08 补：契约里的 merge_dagger 原来没有 CLI）----
    ap.add_argument('--dagger-merge', action='store_true',
                    help='进入 DAgger 合并模式（需要 --bc / --corr / --out）')
    ap.add_argument('--bc', default='', help='原始 BC jsonl（**只读**）')
    ap.add_argument('--corr', default='', help='人工纠正段 jsonl（**只读**）')
    ap.add_argument('--allow-existing', action='store_true',
                    help='允许写入非空目录（默认拒绝，防止静默覆盖）')
    # ---- 子命令：ingest（默认）----
    ap.add_argument('--policy-log', default='')
    ap.add_argument('--timeline', default='')
    ap.add_argument('--velocity', default='',
                    help='OSC 回传速度 jsonl（t/vx/vz/vy，单位 m/s）')
    ap.add_argument('--estop-seen', action='store_true')
    ap.add_argument('--out', default='')
    ap.add_argument('--session', default='')
    ap.add_argument('--world', default='')
    a = ap.parse_args(argv)

    if a.dagger_merge:
        if not (a.bc and a.corr and a.out):
            raise SystemExit('--dagger-merge 需要同时给 --bc / --corr / --out')
        # 2026-11-08 修：契约层用 SchemaError 表达「非空目录 / 缺文件 / 坏行」，
        # 早期这里不接，导致用户看到的是 Python traceback 而不是可读提示（退出码本来
        # 就对，但风格与本文件其它分支不一致）。统一翻译成 SystemExit。
        try:
            s = C.merge_dagger(a.bc, a.corr, a.out,
                               allow_existing=a.allow_existing)
        except C.SchemaError as exc:
            raise SystemExit('DAgger 合并被拒：%s' % exc) from exc
        print('merged rows = %d（bc %d + human_correction %d，重复覆盖 %d）'
              % (s['n_rows'], s['by_source']['bc'],
                 s['by_source']['human_correction'],
                 s['n_duplicate_overwritten']))
        print('world|session = %s' % json.dumps(s['world_session_dist'],
                                              ensure_ascii=False))
        print('[done] %s' % s['out_path'])
        return 0

    rep = ingest(Path(a.policy_log) if a.policy_log else None,
                 Path(a.timeline) if a.timeline else None,
                 a.estop_seen,
                 Path(a.out) if a.out else None,
                 session=a.session, world=a.world,
                 velocity=Path(a.velocity) if a.velocity else None)
    print('shadow rows      = %d（跳过 %d）'
          % (rep['n_shadow_rows'], rep['n_shadow_skipped']))
    print('takeover events  = %d（其中有真值标签 %d）'
          % (rep['n_takeover_events'], rep['n_takeover_labeled']))
    for m in rep['missing']:
        print('  缺: %s' % m)
    for w in rep['warnings']:
        print('  警告: %s' % w)
    if rep.get('out_dir'):
        print('[done] %s' % rep['out_dir'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())