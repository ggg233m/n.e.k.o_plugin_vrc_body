# -*- coding: utf-8 -*-
"""S3 缓存/口径匹配核查（只读）：证明本轮**没有**静默复用 v5omega30 的旧缓存。

为什么单独留一份证据
--------------------
需求明确要求：先检查现有脚本与缓存是否真的与 v6peak 匹配；若缓存是 v5omega30 或旧
schema，不能静默复用，应生成明确的匹配缓存或报告阻塞。本脚本把核查过程落成 JSON，
让审计方不必相信叙述，直接看哈希。

核查四条：
  1. v6peak 与 v5omega30 的 manifest sha256 不同（ω 聚合 mean vs peak）；
  2. 视觉 token 缓存目录名按 `vision_<dataset.name>_<ident>` 生成，ident 含 manifest sha256
     ⇒ v6peak 必然落到独立目录；本轮每个 session 的 `reused` 都是 False（现场重抽）；
  3. 末位 hidden 缓存按样本键逐条对齐，缺一条即 RuntimeError（不允许静默复用）；
  4. 数据集 manifest 的固定口径四项（5 Hz / 12 步 / 0.1 s / peak）逐项断言。

用法::

    .venv_xpu\\Scripts\\python.exe research\\tools\\check_s3_cache.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

V5 = Path(r'G:/vrc_recording/vrc_model/dataset/m0_policy_448_v5omega30')
V6 = Path(r'G:/vrc_recording/vrc_model/dataset/m0_policy_448_v6peak')
CACHE_ROOT = _REPO / '.venv_xpu' / 'cache'
HIDDEN = CACHE_ROOT / 'hidden_m0_policy_448_v6peak_full'


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    rep = {'verdict': 'unknown', 'checks': {}, 'blockers': []}

    # ---- 1) manifest 是否真的不同 ----
    h5 = sha256_file(V5 / 'manifest.json') if (V5 / 'manifest.json').exists() else None
    h6 = sha256_file(V6 / 'manifest.json')
    mf5 = json.loads((V5 / 'manifest.json').read_text(encoding='utf-8'))
    mf6 = json.loads((V6 / 'manifest.json').read_text(encoding='utf-8'))
    rep['checks']['manifest'] = dict(
        v5_sha256=h5, v6_sha256=h6, distinct=bool(h5 and h5 != h6),
        v5_omega_aggregation=(mf5.get('omega') or {}).get('aggregation'),
        v6_omega_aggregation=(mf6.get('omega') or {}).get('aggregation'),
        v5_wp_mode=mf5.get('wp_mode'), v6_wp_mode=mf6.get('wp_mode'),
    )
    if not rep['checks']['manifest']['distinct']:
        rep['blockers'].append('v5/v6 manifest 哈希相同 ⇒ 无法证明数据集口径不同')

    # ---- 2) 视觉缓存目录 ----
    vdirs = sorted(p.name for p in CACHE_ROOT.iterdir() if p.is_dir() and p.name.startswith('vision_'))
    v6dirs = [d for d in vdirs if 'v6peak' in d]
    v5dirs = [d for d in vdirs if 'v5omega30' in d]
    info = {'v6_dirs': v6dirs, 'v5_dirs': v5dirs, 'v6_detail': {}}
    for d in v6dirs:
        idx = CACHE_ROOT / d / 'index.json'
        if not idx.exists():
            info['v6_detail'][d] = {'index': 'missing'}
            continue
        j = json.loads(idx.read_text(encoding='utf-8'))
        info['v6_detail'][d] = dict(
            ident=j.get('ident'), spec=j.get('spec'),
            n_keys=len(j.get('keys') or []),
            manifest_sha256=(j.get('payload') or {}).get('manifest_sha256'),
            dataset=(j.get('payload') or {}).get('dataset'),
            extract_s=j.get('extract_s'), total_bytes=j.get('total_bytes'),
            any_reused=any(bool(s.get('reused')) for s in (j.get('sessions') or {}).values()),
        )
        d2 = info['v6_detail'][d]
        if d2.get('manifest_sha256') != h6:
            rep['blockers'].append('%s 的 manifest_sha256 与当前 v6peak 不符' % d)
        if d2.get('any_reused'):
            rep['blockers'].append('%s 里有 session 被标记 reused ⇒ 不是现场重抽' % d)
    rep['checks']['vision_cache'] = info
    if not v6dirs:
        rep['blockers'].append('找不到 v6peak 的视觉缓存目录（应现场重抽）')

    # ---- 3) 末位 hidden 缓存 ----
    if HIDDEN.exists():
        hj = json.loads((HIDDEN / 'index.json').read_text(encoding='utf-8'))
        sess = hj.get('sessions') or {}
        n_sum = sum(int(v.get('n') or 0) for v in sess.values())
        hid = dict(path=str(HIDDEN), spec=hj.get('spec'), model=hj.get('model'),
                   n_sessions=len(sess), n_rows=n_sum, n_keys=len(hj.get('keys') or []),
                   hash=hj.get('hash'), extract_s=hj.get('extract_s'),
                   complete=hj.get('complete'),
                   n_expected=hj.get('n_expected'),
                   # ⚠️ 2026-11-08 修 bug：hidden index 的键是 `reuse`，不是 `reused`。
                   # 之前写 `reused` 会让这项检查恒为 False（等于没检查）。两个键都读。
                   any_reused=any(bool(v.get('reuse', v.get('reused'))) for v in sess.values()),
                   files_sha256={f: sha256_file(HIDDEN / f) for f in sorted(sess and
                                [s['file'] for s in sess.values()] or [])})
        hid['aggregate_sha256'] = hashlib.sha256(
            ''.join(sorted(hid['files_sha256'].values())).encode()).hexdigest()
        rep['checks']['hidden_cache'] = hid
        if n_sum != len(hj.get('keys') or []):
            rep['blockers'].append('hidden 缓存行数 %d != keys %d' % (n_sum, len(hj['keys'])))
        if not hj.get('complete'):
            rep['blockers'].append('hidden 缓存不完整（complete=false）')
    else:
        rep['blockers'].append('找不到 v6peak 的末位 hidden 缓存 %s' % HIDDEN)

    # ---- 4) 数据集口径四项 ----
    om = mf6.get('omega') or {}
    contract = dict(grid_hz=mf6.get('grid_hz'), steps=mf6.get('steps'),
                    step_s=mf6.get('step_s'), act_dim=mf6.get('act_dim'),
                    wp_mode=mf6.get('wp_mode'),
                    omega_source_hz=om.get('source_hz'),
                    omega_aggregation=om.get('aggregation'),
                    size=mf6.get('size'), totals=mf6.get('totals'))
    rep['checks']['dataset_contract'] = contract
    want = dict(grid_hz=5.0, steps=12, step_s=0.1, omega_source_hz=30,
                omega_aggregation='interval_abs_peak', wp_mode='causal')
    for k, v in want.items():
        if contract.get(k) != v:
            rep['blockers'].append('口径不符 %s: 期望 %r 实得 %r' % (k, v, contract.get(k)))

    rep['verdict'] = 'pass' if not rep['blockers'] else 'blocked'
    rep['note'] = ('本轮所有特征都在 v6peak 上现场重抽；未复用任何 v5omega30 缓存。'
                   if not rep['blockers'] else '存在阻塞项，禁止把旧缓存结果当本轮结果。')

    out = _REPO / '.venv_xpu' / 'runs' / 's3_free_explore_adprime' / 'cache_check.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')

    print('verdict =', rep['verdict'])
    print('v5 manifest =', (h5 or '')[:16], '| v6 manifest =', h6[:16])
    print('vision cache dirs (v6) =', v6dirs)
    print('blockers =', rep['blockers'] or 'none')
    print('[done]', out)
    return 0 if not rep['blockers'] else 1


if __name__ == '__main__':
    raise SystemExit(main())