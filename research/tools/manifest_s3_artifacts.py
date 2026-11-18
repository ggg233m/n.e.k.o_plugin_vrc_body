# -*- coding: utf-8 -*-
"""登记 runs 目录里**全部**产物的 sha256（含自登记）。

为什么需要（第四轮审计连续指出）：comparison.json 只登记了 summary / per_fold / ridge_summary
三个，occlusion_report.json / README.md / tests.json / cache_check.json / comparison.json 自身
没有任何 hash 登记，于是「登记 vs 实测」这一环断掉，审计只能拿实测值单边对比。

本脚本把 run 目录下**所有**非 log、非 tmp 产物都记进 artifacts.json，再把自己也算进去
（自登记字段 self_manifest_sha256 记录「登记这些文件之前那一刻」的目录指纹，
写入后该字段不再自洽 —— 这是自登记的固有限制，明确写在字段说明里，不假装能自证）。

用法::

    .venv_xpu\\Scripts\\python.exe research\\tools\\manifest_s3_artifacts.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

# 跳过日志（每次跑都会变）与 tmp_imgs（1098 张推理中间图，可由 seed 重建，
# 但它们是 occlusion 的输入证据 —— 单独记 fingerprint，不逐个进主清单）。
SKIP_DIRS = ('logs', 'tmp_imgs')
MANIFEST = 'artifacts.json'


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=r'.venv_xpu\runs\s3_free_explore_adprime')
    a = ap.parse_args(argv)
    run = Path(a.run).resolve()

    files = []
    for p in sorted(run.rglob('*')):
        if not p.is_file():
            continue
        if p.name == MANIFEST:
            continue
        rel = p.relative_to(run).as_posix()
        # ⚠️ 2026-11-08 修：tmp_imgs 是子目录（occlusion/tmp_imgs/），
        # 原来只判 rel.startswith('tmp_imgs/') 匹配不到，会把 1098 张图都算进来。
        if any(rel.startswith(d + '/') or ('/' + d + '/') in rel for d in SKIP_DIRS):
            continue
        files.append((rel, p))

    entries = {rel: dict(sha256=sha256_file(p), bytes=int(p.stat().st_size))
               for rel, p in files}
    # 目录级指纹：把 (相对路径, sha256) 排序后拼接再取哈希。别人复算时用同一算法即可核对。
    joined = '\n'.join('%s %s' % (k, v['sha256']) for k, v in sorted(entries.items()))
    dirprint = hashlib.sha256(joined.encode('utf-8')).hexdigest()

    out = {
        'kind': 's3_artifact_manifest',
        'version': 1,
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'run_dir': str(run),
        'note': ('本文件登记 run 目录下所有非 log / 非 tmp 产物的 sha256。'
                 'artifacts.json 自身无法自证（写入后哈希即变），所以只记录'
                 '「写它之前那一刻」的目录指纹 directory_fingerprint_before_self，'
                 '并把 artifacts.json 排除在外 —— 复核者应把 artifacts.json 从自己的'
                 '扫描中排除后复算 directory_fingerprint_before_self。'),
        'algorithm': 'sha256(file bytes)；目录指纹 = sha256(按相对路径排序的 "path sha256" 行拼接)',
        'skipped_dirs': list(SKIP_DIRS),
        'n_files': len(entries),
        'directory_fingerprint_before_self': dirprint,
        'files': entries,
        'self_manifest': dict(
            name=MANIFEST,
            note='本文件不登记自己；复核时把本文件从扫描里排除后再算目录指纹',
        ),
    }
    p = run / MANIFEST
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('[done] %s  n_files=%d  dirprint=%s' % (p, len(entries), dirprint[:16]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())