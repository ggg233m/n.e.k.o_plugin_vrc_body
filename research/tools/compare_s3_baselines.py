# -*- coding: utf-8 -*-
"""S3 第一阶段：把 A″ 动作基线与 ridge 基线放在**同一折、同一子集、同一指标**上比。

为什么单独写一个脚本（而不是在训练脚本里顺手算）
------------------------------------------------
* ridge 与神经网络训练的分母口径不同：ridge 只在 **mask 全 1** 的窗口上拟合
  （22,993 窗），A″ 用 masked loss 覆盖全部 23,068 窗。直接横比会混口径。
* 所以这里同时报两种：
  - ``all_windows``：全 23,068 窗的 12 步 masked mse（A″ 主口径）；
  - ``full_mask``：只取 mask 全 1 的窗口（ridge 拟合口径）。
* 折**必须**复用 ``probe_s1_baselines.make_folds``（world 排序 → seed 打乱 → array_split），
  与训练脚本、ridge 基线三处共用同一个函数。

不用旧结果
----------
本轮所有数字都来自 ``m0_policy_448_v6peak`` 现场重算。**不得**引用：
  * S2 的 5,000 窗四臂数字（不同子集、不同抽样）；
  * 旧 split / 旧 wp 泄漏口径的数字；
  * v5omega30 的 ridge 数字（ω 聚合不同）。

用法::

    .venv_xpu\\Scripts\\python.exe research\\tools\\compare_s3_baselines.py \\
        --run .venv_xpu\\runs\\s3_free_explore_adprime \\
        --ridge .venv_xpu\\runs\\s3_free_explore_adprime\\ridge\\full\\summary.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return dict(mean=float(np.mean(vals)), std=float(np.std(vals)),
                folds=[float(v) for v in vals], n_folds=len(vals))


def paired_diff(a_folds, b_folds):
    '''逐折配对差 a-b（同一折内训练/评估，噪声相关性保留）。'''
    a = np.asarray([x for x in a_folds if x is not None], dtype=float)
    b = np.asarray([x for x in b_folds if x is not None], dtype=float)
    if len(a) != len(b) or len(a) == 0:
        return None
    d = a - b
    return dict(mean=float(d.mean()), std=float(d.std()),
                folds=[float(x) for x in d], n_folds=len(d),
                n_better=int((d < 0).sum()), note='负值 = a 更好')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=r'.venv_xpu\runs\s3_free_explore_adprime')
    ap.add_argument('--ridge',
                    default=r'.venv_xpu\runs\s3_free_explore_adprime\ridge\full\summary.json')
    ap.add_argument('--out', default='')
    a = ap.parse_args(argv)

    run = Path(a.run)
    out = Path(a.out) if a.out else run / 'comparison.json'
    rp = Path(a.ridge)
    if not rp.exists():
        raise SystemExit('缺 ridge 结果 %s；先跑 probe_s1_baselines.py --dataset v6peak' % rp)
    ridge = json.loads(rp.read_text(encoding='utf-8'))
    summ = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    folds_rec = json.loads((run / 'per_fold.json').read_text(encoding='utf-8'))

    # ---- 口径一致性硬断言（折必须逐折一致，否则数字不可比） ----
    rf = [f['worlds_test'] for f in ridge['data_listing']['per_fold']]
    sf = [f['worlds_test'] for f in folds_rec]
    if [sorted(x) for x in rf] != [sorted(x) for x in sf]:
        raise SystemExit('折不一致：ridge=%s / A″=%s ⇒ 禁止横比' % (rf, sf))
    if int(ridge['config']['n_windows']) != int(summ['n_windows']):
        raise SystemExit('窗口数不一致：ridge=%s / A″=%s'
                         % (ridge['config']['n_windows'], summ['n_windows']))

    arms = ridge['arms']
    res = {'design': {
        'dataset': summ['dataset'],
        'dataset_manifest_sha256': summ['dataset_manifest_sha256'],
        'n_windows': int(summ['n_windows']),
        'folds': int(summ['folds']), 'seed': int(summ['seed']),
        'folds_definition': summ['folds_definition'],
        'metric': '12 步 x (vx,vz) masked mse（分子=逐窗平方和，分母=mask 和）',
        'ridge_reference': {
            'path': str(rp), 'sha256': sha256_file(rp),
            'ridge_spec': ridge['config']['ridge'],
            'alpha': ridge['config']['alpha'],
            'pca': ridge['config']['pca'],
            'fit_subset': 'mask 全 1 的窗口（%d 窗）' % ridge['config']['full_mask_windows'],
        },
        'a_dprime_reference': {
            'params': summ['params'],
            'params_breakdown': summ.get('params_breakdown'),
            'weights_sha256': summ['weights_sha256'],
            'fit_subset': '全部 %d 窗（masked loss）' % summ['n_windows'],
        },
        'why_two_numbers': 'ridge 只拟合 mask 全 1 的窗口，A″ 用 masked loss 覆盖全部窗口；'
                           '横比以 full_mask 子集为准，all_windows 是 A″ 自己的主口径',
    }, 'arms': {}}

    for name in ('body', 'body+img', 'body+topo', 'body+img+causal'):
        if name not in arms:
            continue
        # 特征维数 ridge summary 的 arms 段没带（只在 data_listing.per_fold 里），
        # 这里从第 0 折读出来补上，避免 README 打成「特征维数 None」。
        _dim = None
        for _f in (ridge.get('data_listing') or {}).get('per_fold') or []:
            _a = (_f.get('arms') or {}).get(name) or {}
            if _a.get('dim') is not None:
                _dim = int(_a['dim'])
                break
        res['arms'][name] = dict(
            mean=arms[name]['mean'], std=arms[name]['std'],
            folds=arms[name]['folds'], n_folds=arms[name]['n_folds'],
            dim=_dim, alpha=(ridge.get('config') or {}).get('alpha'),
            by_class=arms[name].get('by_class'),
            fit_subset='full_mask',
        )
    if 'copy' in arms:
        res['arms']['copy'] = dict(mean=arms['copy']['mean'], std=arms['copy']['std'],
                                   folds=arms['copy']['folds'], n_folds=arms['copy']['n_folds'],
                                   note='12 步全填当前 body，不看任何输入')

    # ---- A″ 两个口径 ----
    res['arms']['A_dprime_all_windows'] = dict(
        mean=summ['mse12_raw']['mean'], std=summ['mse12_raw']['std'],
        folds=summ['mse12_raw']['folds'], n_folds=summ['mse12_raw']['n_folds'],
        by_class=summ['by_class'], fit_subset='all_windows')
    fm = summ.get('mse12_raw_full_mask_subset')
    if fm:
        res['arms']['A_dprime_full_mask'] = dict(
            mean=fm['mean'], std=fm['std'], folds=fm['folds'],
            n_folds=int(fm.get('n_folds') or len(fm['folds'])),
            fit_subset='full_mask')

    # ---- 逐折配对差（A″ - ridge），只在 full_mask 同子集上做 ----
    pair = {}
    if fm:
        for name in ('body', 'body+img'):
            if name in arms:
                pair['A_dprime_full_mask - %s' % name] = paired_diff(
                    fm['folds'], arms[name]['folds'])
        pair['A_dprime_all_windows - body+img'] = paired_diff(
            summ['mse12_raw']['folds'], arms['body+img']['folds'])
    res['paired_diff'] = pair

    res['conclusion'] = dict(
        allowed=[
            'A″ 在同一 5 折、同一 12 步口径下的 mse12；可与 ridge 的 body / body+img 直接比',
            'A″ 的 by_class 分项与 ridge 的 by_class 分项在同一折定义下可比',
        ],
        forbidden=[
            '不得与 S2 的 5,000 窗四臂数字混比（不同子集、不同抽样）',
            '不得引用旧 split / 旧 wp 泄漏口径的数字',
            '不得把 mse12 下降写成「模型理解场景」或「具备避障能力」',
            'stop_head 是诊断项，不得写成可部署停止能力',
        ],
    )
    res['artifacts'] = dict(
        a_dprime_summary=dict(path=str(run / 'summary.json'),
                              sha256=sha256_file(run / 'summary.json')),
        a_dprime_per_fold=dict(path=str(run / 'per_fold.json'),
                               sha256=sha256_file(run / 'per_fold.json')),
        ridge_summary=dict(path=str(rp), sha256=sha256_file(rp)),
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')

    print('%-24s %-12s %8s %8s' % ('arm', 'subset', 'mse12', 'std'))
    for k, v in res['arms'].items():
        print('%-24s %-12s %8.4f %8.4f' % (k, v.get('fit_subset', '-'), v['mean'], v['std']))
    for k, v in pair.items():
        if v:
            print('  %-34s delta = %+.4f ± %.4f  (a 更好 %d/%d 折)'
                  % (k, v['mean'], v['std'], v['n_better'], v['n_folds']))
    print('[done] %s' % out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())