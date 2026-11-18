# -*- coding: utf-8 -*-
"""人工事件 marker 的**离线导入**入口：把外部 JSONL 转成标准接管事件。

为什么需要它（2026-11-08 第二阶段）
----------------------------------
现在链路里**没有任何人类输入通道**，接管事件只能靠人**事后**从外部标出来。
本模块把这个外部标注过程变成可审计的导入：人给一份 JSONL，我们转成
``closed_loop_contract.make_takeover_event`` 的标准形状。

三条纪律
--------
1. **不假造**：没有任何 marker 文件时，输出保持空 + 明确 missing；
   **不会**因为「跑过一次」就凭空生成事件。
2. **reason 默认 null + reason_source=unlabeled**；只有输入**显式**带
   ``reason`` 与 ``reason_source`` 两项时才写标签（缺一项即拒收，不猜）。
3. **signal 必须是我们认识的可观测信号**；未知 signal 整行拒收（不静默降级）。

输入 JSONL 的每行允许的字段（全部可选，除 ``t_start`` 与 ``signals``）：

    t_start       必填，float（与 shadow 同一个时间域）
    t_end         可选；缺省 / null = 仍未结束（open）
    signals       必填，list[str]；必须是 TAKEOVER_SIGNALS 里的键
    reason        可选；给了就必须同时给 reason_source
    reason_source 可选；与 reason 成对
    session / world 可选
    before_block / during_block / after_block 可选，12x3
    before_velocity / during_velocity 可选，3 维

输出：``<out>/takeover_imported.jsonl``（标准事件）+ ``<out>/import_summary.json``。
**绝不写 takeover.jsonl** —— 那是 ingest 的产物；两者混在一起会让人分不清
「观测到的」与「人标的」。

用法::

    .venv_xpu\\Scripts\\python.exe research\\tools\\closed_loop_markers.py \\
        --markers inbox/markers_20261108.jsonl \\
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

OUT_NAME = 'takeover_imported.jsonl'
SUMMARY_NAME = 'import_summary.json'


def _read_jsonl(path: Path):
    rows, bad = [], []
    with path.open(encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append((i, json.loads(line)))
            except json.JSONDecodeError as exc:
                bad.append((i, str(exc)))
    return rows, bad

def _parse_one(line_no: int, raw: dict, rep: dict):
    '''解析一行 marker。任何不合格都**拒收整行**并记原因，不静默降级。'''
    if not isinstance(raw, dict):
        rep['rejected'].append(dict(line=line_no, why='不是 JSON 对象'))
        return None
    t_start = raw.get('t_start')
    if not isinstance(t_start, (int, float)) or isinstance(t_start, bool):
        rep['rejected'].append(dict(line=line_no, why='缺 t_start 或不是数字'))
        return None
    signals = raw.get('signals')
    if not isinstance(signals, list) or not signals:
        rep['rejected'].append(dict(line=line_no, why='缺 signals 或为空'))
        return None
    unknown = [s for s in signals if s not in C.TAKEOVER_SIGNALS]
    if unknown:
        rep['rejected'].append(dict(line=line_no, why='未知信号 %s' % unknown))
        return None

    reason = raw.get('reason')
    reason_source = raw.get('reason_source')
    # 有标签必须成对；只给一半就拒收（不猜另一半）。
    if (reason is None) != (reason_source is None):
        rep['rejected'].append(dict(
            line=line_no,
            why='reason 与 reason_source 必须同时给或同时不给'))
        return None
    if reason is not None and reason not in C.REASON_VALUES:
        rep['rejected'].append(dict(
            line=line_no, why='reason 必须是 %s，收到 %r'
            % (list(C.REASON_VALUES), reason)))
        return None

    try:
        ev = C.make_takeover_event(
            t_start=float(t_start),
            t_end=(None if raw.get('t_end') is None else float(raw['t_end'])),
            signals=signals,
            before_block=raw.get('before_block'),
            during_block=raw.get('during_block'),
            after_block=raw.get('after_block'),
            before_velocity=raw.get('before_velocity'),
            during_velocity=raw.get('during_velocity'),
            reason=reason,
            reason_source=reason_source,
            session=str(raw.get('session') or ''),
            world=str(raw.get('world') or ''))
    except C.SchemaError as exc:
        rep['rejected'].append(dict(line=line_no, why=str(exc)))
        return None
    ev['origin'] = 'external_marker'
    ev['marker_line'] = int(line_no)
    # 标注者自带的事件 id（可选，便于回查原始标注表）
    if raw.get('marker_id') is not None:
        ev['marker_id'] = C._text(raw['marker_id'], 64)
    return ev


def import_markers(markers_path, out_dir=None):
    '''把 marker JSONL 转成标准接管事件。**默认不产 reason**。'''
    rep = dict(
        schema_version=1,
        created_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
        markers_path=(None if markers_path is None else str(markers_path)),
        n_lines=0, n_accepted=0, n_rejected=0, n_labeled=0, n_unlabeled=0,
        rejected=[], missing=[], warnings=[],
        note=('本工具只导入**外部人工标注**；没有 marker 输入时输出为空，'
              '不凭空造事件。reason 默认 null + reason_source=unlabeled。'),
    )
    events = []

    if markers_path is None or not Path(markers_path).exists():
        rep['missing'].append(
            '人工事件 marker 文件（没有任何人类输入通道，也没有外部标注；'
            '接管事件保持为空）')
    else:
        rows, bad = _read_jsonl(Path(markers_path))
        rep['n_lines'] = len(rows) + len(bad)
        for line_no, why in bad:
            rep['rejected'].append(dict(line=line_no, why='坏 JSON：%s' % why))
        for line_no, raw in rows:
            ev = _parse_one(line_no, raw, rep)
            if ev is not None:
                events.append(ev)
        rep['n_accepted'] = len(events)
        rep['n_rejected'] = len(rep['rejected'])
        rep['n_labeled'] = sum(1 for e in events if e['reason'] is not None)
        rep['n_unlabeled'] = sum(1 for e in events if e['reason'] is None)
        if rep['n_unlabeled']:
            rep['warnings'].append(
                '%d 条事件没有 reason（reason_source=unlabeled）：它们**不能**'
                '当训练标签用，只能当「这里发生过接管」的时间点。'
                % rep['n_unlabeled'])
        if not events and not rep['missing']:
            rep['missing'].append('marker 文件里没有任何合格事件')

    events.sort(key=lambda e: (C._finite(e.get('t_start')),
                               e.get('marker_line') or 0))
    rep['n_events'] = len(events)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / OUT_NAME
        p.write_text(''.join(json.dumps(e, ensure_ascii=False,
                                        allow_nan=False) + chr(10)
                            for e in events), encoding='utf-8')
        rep['out_files'] = dict(events=str(p),
                                summary=str(out / SUMMARY_NAME))
        (out / SUMMARY_NAME).write_text(
            json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    return rep

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description='人工事件 marker 离线导入（不造假事件、默认不产 reason）')
    ap.add_argument('--markers', default='', help='外部 marker JSONL（只读）')
    ap.add_argument('--out', default='', help='输出目录（写 takeover_imported.jsonl）')
    a = ap.parse_args(argv)

    rep = import_markers(Path(a.markers) if a.markers else None,
                         Path(a.out) if a.out else None)
    print('markers lines    = %d' % rep['n_lines'])
    print('accepted events  = %d（有标签 %d / 无标签 %d）'
          % (rep['n_accepted'], rep['n_labeled'], rep['n_unlabeled']))
    print('rejected         = %d' % rep['n_rejected'])
    for r in rep['rejected'][:10]:
        print('  拒收 L%s: %s' % (r['line'], r['why']))
    for m in rep['missing']:
        print('  缺: %s' % m)
    for w in rep['warnings']:
        print('  警告: %s' % w)
    if rep.get('out_files'):
        print('[done] %s' % rep['out_files']['events'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())