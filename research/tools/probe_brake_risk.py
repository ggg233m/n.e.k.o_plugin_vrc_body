# -*- coding: utf-8 -*-
"""brake_risk 独立诊断入口：只在**有真实人工事件标签**时才算指标。

为什么必须独立成一个入口（2026-11-08）
------------------------------------
* probe_stop_conditional.py 用的是 **cls==idle** 当停止真值 —— 那是
  「录制者当时停着」，不是「人类因为危险踩了刹车」。两者不是一回事：
  前者人人都有，后者是我们要预测的目标；混用会把「惯性」当成「风险感知」。
* 现有数据里**一条真实人工接管事件都没有**（只读勘察：takeover 相关符号全仓 0 命中）。
  所以本入口在无标签时**只输出「缺标签」并退出码 1**，绝不产出任何伪造标签、
  也不产出任何看起来像结果的 AUC。

三条纪律
--------
1. **fail-closed**：无标签 => status=unlabeled、metrics=None、退出码 1。
   不会因为「跑完了」就写出一个 0.5 的 AUC 让人误读。
2. **speed-only 基线是必报项**，不是可选项。只报 ROC-AUC 无法区分「真的在看风险」
   与「只是知道现在多快」—— 后者用一个 |v| 就能做到。所以每个口径都必须同时给：
   roc_auc / pr_auc / recall_at_fsr10 / lift_vs_speed_only。
3. **样本量不足也算缺标签**：正例 < min_pos 或负例 < min_neg 时同样 fail-closed，
   并在 diagnosis 里写明差多少。
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

MIN_POS_DEFAULT = 10
MIN_NEG_DEFAULT = 30

STATUS_UNLABELED = 'unlabeled'
STATUS_INSUFFICIENT = 'insufficient_samples'
STATUS_OK = 'ok'


def _read_jsonl(path: Path) -> list:
    if not path.exists():
        raise SystemExit('找不到 %s' % path)
    out = []
    with path.open(encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit('%s:%d 坏行：%s' % (path, i, exc)) from exc
    return out


def _assign_ranks(s, order, ranks) -> None:
    '''并列取平均秩（否则并列样本会把 AUC 算偏）。'''
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1


def roc_auc(score, y):
    '''秩和公式；缺一类返回 None（**不返回 0.5**）。'''
    s = np.asarray(score, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    pos = t > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s), dtype=np.float64)
    _assign_ranks(s, order, ranks)
    r_pos = ranks[pos].sum()
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc(score, y):
    '''阶梯积分下的 PR-AUC；缺正例返回 None。'''
    s = np.asarray(score, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    if (t > 0.5).sum() == 0:
        return None
    order = np.argsort(-s, kind='mergesort')
    s = s[order]
    t = t[order]
    tp = np.cumsum(t)
    fp = np.cumsum(1.0 - t)
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / max(t.sum(), 1e-12)
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(prec, rec):
        ap += float(p) * float(r - prev_r)
        prev_r = r
    return float(ap)


def recall_at_fsr(score, y, fsr: float = 0.10):
    '''固定假停率下的召回。返回 dict 或 None（**不伪造**）。'''
    s = np.asarray(score, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    pos = t > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(-s, kind='mergesort')
    s = s[order]
    t = t[order]
    tp = np.cumsum(t)
    fp = np.cumsum(1.0 - t)
    fsr_curve = fp / n_neg
    ok = np.where(fsr_curve <= fsr)[0]
    if len(ok) == 0:
        return None
    k = int(ok[-1])
    return dict(thresh=float(s[k]), recall=float(tp[k] / n_pos),
                false_stop_rate=float(fsr_curve[k]))

def _metrics(score, y, speed) -> dict:
    '''一套口径的完整读数：主指标 + **speed-only 基线** + 增益。'''
    s = np.asarray(score, dtype=np.float64)
    sp = -np.asarray(speed, dtype=np.float64)
    head = dict(roc_auc=roc_auc(s, y), pr_auc=pr_auc(s, y),
                recall_at_fsr10=recall_at_fsr(s, y, 0.10))
    base = dict(roc_auc=roc_auc(sp, y), pr_auc=pr_auc(sp, y),
                recall_at_fsr10=recall_at_fsr(sp, y, 0.10))
    lift = None
    if head['roc_auc'] is not None and base['roc_auc'] is not None:
        lift = dict(
            auc_diff=float(head['roc_auc'] - base['roc_auc']),
            recall10_diff=(
                None
                if (head['recall_at_fsr10'] is None
                    or base['recall_at_fsr10'] is None)
                else float(head['recall_at_fsr10']['recall']
                           - base['recall_at_fsr10']['recall'])),
        )
    return dict(
        head=head, speed_only=base, lift_vs_speed_only=lift,
        score_direction='高 = 更可能发生人工接管（制动风险）',
        speed_only_direction='高 = 更慢（-|v|）；惯性基线，不是风险感知',
        speed_only_required=True,
        why_speed_only=('只报 ROC-AUC 无法区分「真的在看风险」与「只知道现在多快」；'
                        '任何只靠 |v| 的模型都能拿到不低的 AUC，'
                        '所以每个口径都必须同时给出 speed-only 与其差值。'))


def _labels_from_events(events: list):
    '''从接管事件里抽 (y, speed, n_unlabeled)。

    **只有 reason 有真值标签的事件才算正例**；reason=None 的事件被计入
    n_unlabeled_events 并**排除在指标之外** —— 这是 fail-closed 的一半。
    '''
    y, spd, unlabeled = [], [], 0
    for e in events:
        v = e.get('during_velocity') or e.get('before_velocity')
        speed = (float(np.hypot(float(v[0]), float(v[1]))) if v else None)
        if e.get('reason') is None:
            unlabeled += 1
            continue
        y.append(1.0 if e.get('reason') in ('brake', 'obstacle') else 0.0)
        spd.append(0.0 if speed is None else speed)
    return (np.asarray(y, dtype=np.float64),
            np.asarray(spd, dtype=np.float64), unlabeled)


def diagnose(takeover_path, score_path=None, min_pos: int = MIN_POS_DEFAULT,
             min_neg: int = MIN_NEG_DEFAULT) -> dict:
    '''诊断主入口。**无标签时 status=unlabeled、metrics=None**。'''
    rep = dict(
        schema_version=1,
        takeover_path=(None if takeover_path is None else str(takeover_path)),
        min_pos=int(min_pos), min_neg=int(min_neg),
        status=None, metrics=None, diagnosis=[], n_events=None,
        n_labeled=None, n_unlabeled_events=None,
        speed_only_present=False,
        note=('本入口只做诊断，不产出训练标签、不产出 checkpoint、'
              '不涉及真机部署。'),
    )
    if takeover_path is None or not Path(takeover_path).exists():
        rep['status'] = STATUS_UNLABELED
        rep['diagnosis'].append(
            '没有任何接管事件文件（%r）。要算 brake_risk 必须先有人工接管事件标签。'
            % (None if takeover_path is None else str(takeover_path)))
        rep['n_events'] = 0
        rep['n_labeled'] = 0
        rep['n_unlabeled_events'] = 0
        return rep

    events = _read_jsonl(Path(takeover_path))
    rep['n_events'] = len(events)
    if not events:
        rep['status'] = STATUS_UNLABELED
        rep['diagnosis'].append('接管事件文件存在但为空（0 条）。')
        rep['n_labeled'] = 0
        rep['n_unlabeled_events'] = 0
        return rep

    y, spd, unlabeled = _labels_from_events(events)
    rep['n_unlabeled_events'] = int(unlabeled)
    rep['n_labeled'] = int(len(y))

    if len(y) == 0:
        rep['status'] = STATUS_UNLABELED
        rep['diagnosis'].append(
            '全部 %d 条接管事件的 reason 都是 None（reason_source=unlabeled）。'
            '按 2026-11-08 拍板，无真值标签一律 fail-closed，不产出任何指标。'
            % len(events))
        return rep

    n_pos = int((y > 0.5).sum())
    n_neg = int((y <= 0.5).sum())
    if n_pos < min_pos or n_neg < min_neg:
        rep['status'] = STATUS_INSUFFICIENT
        rep['diagnosis'].append(
            '有标签事件 %d 条但样本不足：正例 %d（需 >= %d）、负例 %d（需 >= %d）。'
            '差 %d 个正例 / %d 个负例。'
            % (len(y), n_pos, min_pos, n_neg, min_neg,
               max(0, min_pos - n_pos), max(0, min_neg - n_neg)))
        return rep

    if score_path is None or not Path(score_path).exists():
        rep['status'] = STATUS_UNLABELED
        rep['diagnosis'].append(
            '有 %d 条带标签事件，但没有风险打分文件（--score）。'
            '没有打分就无法算 AUC/PR，同样不产出指标。' % len(y))
        return rep

    z = np.load(Path(score_path))
    if 'score' not in z.files or 'y' not in z.files:
        rep['status'] = STATUS_UNLABELED
        rep['diagnosis'].append(
            '打分文件缺 score / y 列（实有 %s）。' % (list(z.files),))
        return rep
    score = z['score'].astype(np.float64)
    yy = z['y'].astype(np.float64)
    if 'speed' not in z.files:
        rep['status'] = STATUS_UNLABELED
        rep['diagnosis'].append(
            '打分文件缺 speed 列 —— speed-only 基线是必报项，缺它就不出指标。')
        return rep
    sp = z['speed'].astype(np.float64)
    if len(score) != len(yy):
        rep['status'] = STATUS_UNLABELED
        rep['diagnosis'].append('score 与 y 长度不一致（%d vs %d）。'
                                % (len(score), len(yy)))
        return rep

    rep['status'] = STATUS_OK
    rep['metrics'] = _metrics(score, yy, sp)
    rep['speed_only_present'] = rep['metrics']['speed_only']['roc_auc'] is not None
    return rep

def selftest() -> int:
    '''契约自检：不依赖任何真实数据，验证 fail-closed 与 speed-only 必报。'''
    ok = True
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        r = diagnose(root / 'nope.jsonl')
        ok &= r['status'] == STATUS_UNLABELED and r['metrics'] is None
        print('[1] 缺文件 -> %s metrics=%r' % (r['status'], r['metrics']))

        p = root / 'empty.jsonl'
        p.write_text('', encoding='utf-8')
        r = diagnose(p)
        ok &= r['status'] == STATUS_UNLABELED and r['metrics'] is None
        print('[2] 空文件 -> %s' % r['status'])

        p2 = root / 'unlabeled.jsonl'
        rows = [dict(t_start=float(i), t_end=float(i) + 0.5, reason=None,
                     reason_source='unlabeled',
                     during_velocity=[0.5, 0.0, 0.0]) for i in range(50)]
        p2.write_text(''.join(json.dumps(x) + chr(10) for x in rows),
                      encoding='utf-8')
        r = diagnose(p2)
        ok &= r['status'] == STATUS_UNLABELED and r['metrics'] is None
        ok &= r['n_unlabeled_events'] == 50
        print('[3] 全无标签 -> %s（n_unlabeled=%d）'
              % (r['status'], r['n_unlabeled_events']))

        p3 = root / 'few.jsonl'
        rows3 = [dict(t_start=float(i), t_end=float(i) + 0.5,
                      reason=('brake' if i < 3 else None),
                      reason_source=('provided' if i < 3 else 'unlabeled'),
                      during_velocity=[0.5, 0.0, 0.0]) for i in range(10)]
        p3.write_text(''.join(json.dumps(x) + chr(10) for x in rows3),
                      encoding='utf-8')
        r = diagnose(p3)
        ok &= r['status'] == STATUS_INSUFFICIENT and r['metrics'] is None
        print('[4] 样本不足 -> %s' % r['status'])

        p4 = root / 'ok.jsonl'
        rows4 = [dict(t_start=float(i), t_end=float(i) + 0.5,
                      reason=('brake' if i % 2 == 0 else 'recovery'),
                      reason_source='provided',
                      during_velocity=[0.5, 0.0, 0.0]) for i in range(60)]
        p4.write_text(''.join(json.dumps(x) + chr(10) for x in rows4),
                      encoding='utf-8')

        nps = root / 'score_nospeed.npz'
        np.savez(nps, score=np.arange(60, dtype=np.float32),
                 y=(np.arange(60) % 2 == 0).astype(np.float32))
        r = diagnose(p4, nps)
        ok &= r['status'] == STATUS_UNLABELED and r['metrics'] is None
        print('[5] 打分缺 speed -> %s' % r['status'])

        nps2 = root / 'score_ok.npz'
        sp = np.linspace(0.0, 1.0, 60).astype(np.float32)
        sc = np.where(np.arange(60) % 2 == 0, 0.8, 0.2).astype(np.float32)
        np.savez(nps2, score=sc,
                 y=(np.arange(60) % 2 == 0).astype(np.float32), speed=sp)
        r = diagnose(p4, nps2)
        ok &= r['status'] == STATUS_OK and r['metrics'] is not None
        ok &= r['metrics']['speed_only']['roc_auc'] is not None
        print('[6] 齐全 -> %s speed_only.roc_auc=%r'
              % (r['status'],
                 None if not r['metrics'] else r['metrics']['speed_only']['roc_auc']))

        none_auc = roc_auc([0.1, 0.2], [1.0, 1.0])
        ok &= none_auc is None
        print('[7] 缺负例 -> roc_auc=%r（必须是 None，不是 0.5）' % (none_auc,))

    print()
    print('SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--takeover', default='')
    ap.add_argument('--score', default=None,
                    help='npz：score / y / speed 三列（speed 必须有，speed-only 是必报项）')
    ap.add_argument('--min-pos', type=int, default=MIN_POS_DEFAULT)
    ap.add_argument('--min-neg', type=int, default=MIN_NEG_DEFAULT)
    ap.add_argument('--out', default='')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)

    if a.selftest:
        return selftest()

    rep = diagnose(Path(a.takeover) if a.takeover else None, a.score,
                   a.min_pos, a.min_neg)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                               encoding='utf-8')

    print('status = %s' % rep['status'])
    print('n_events = %r  n_labeled = %r  n_unlabeled = %r'
          % (rep['n_events'], rep['n_labeled'], rep['n_unlabeled_events']))
    for d in rep['diagnosis']:
        print('  - %s' % d)
    if rep['metrics']:
        m = rep['metrics']
        print('  head.roc_auc       = %r' % (m['head']['roc_auc'],))
        print('  speed_only.roc_auc = %r' % (m['speed_only']['roc_auc'],))
        print('  lift_vs_speed_only = %r' % (m['lift_vs_speed_only'],))
    else:
        print('  metrics = None（未产出任何指标，见上方 diagnosis）')
    if a.out:
        print('[done] %s' % a.out)

    return 0 if rep['status'] == STATUS_OK else 1


if __name__ == '__main__':
    raise SystemExit(main())