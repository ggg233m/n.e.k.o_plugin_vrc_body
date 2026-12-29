# -*- coding: utf-8 -*-
"""Multi-connection HTTP Range downloader (stdlib only) for large GGUF files.

下载 huggingface / hf-mirror 上的大文件：源站单连接经常只有 5~50 KB/s，
改成 16 条并行 Range 连接（每条拿一个 8MB 的块，失败自动重试），
完成后按块号顺序合并成最终文件并校验字节数。

用法：
  python research/tools/download_gguf_ranges.py --url <url> --out <path> --size <bytes> [--workers 16] [--chunk-mb 8]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time
import urllib.request


def log(msg: str, log_path: str | None) -> None:
    line = '[%s] %s' % (time.strftime('%H:%M:%S'), msg)
    print(line, flush=True)
    if log_path:
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def fetch_chunk(url: str, start: int, end: int, out_path: str, retries: int = 6) -> int:
    expected = end - start + 1
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={
                'Range': 'bytes=%d-%d' % (start, end), 'User-Agent': 'curl/8.21.0'})
            with urllib.request.urlopen(req, timeout=60) as r:
                buf = bytearray()
                while len(buf) < expected:
                    part = r.read(min(65536, expected - len(buf)))
                    if not part:
                        break
                    buf.extend(part)
            if len(buf) == expected:
                with open(out_path, 'wb') as f:
                    f.write(buf)
                return len(buf)
            last_err = 'short read %d/%d' % (len(buf), expected)
        except Exception as e:  # noqa: BLE001
            last_err = '%s: %s' % (type(e).__name__, str(e)[:120])
        time.sleep(1.5 + attempt)
    raise RuntimeError('chunk %d-%d failed: %s' % (start, end, last_err))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--size', type=int, required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--chunk-mb', type=int, default=8)
    ap.add_argument('--log', default=None)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    parts_dir = out + '.parts'
    os.makedirs(parts_dir, exist_ok=True)
    chunk = a.chunk_mb * 1024 * 1024
    chunks = []
    start = 0
    idx = 0
    while start < a.size:
        end = min(start + chunk - 1, a.size - 1)
        chunks.append((idx, start, end))
        start = end + 1
        idx += 1
    log('total %d bytes, %d chunks, %d workers' % (a.size, len(chunks), a.workers), a.log)
    done = [0]
    t0 = time.time()

    def work(c):
        i, s, e = c
        p = os.path.join(parts_dir, '%05d.part' % i)
        exp = e - s + 1
        if os.path.isfile(p) and os.path.getsize(p) == exp:
            return i, exp, True
        n = fetch_chunk(a.url, s, e, p)
        return i, n, False

    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(work, c): c for c in chunks}
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut][0]
            try:
                i, n, cached = fut.result()
                done[0] += n
                if i % 8 == 0 or done[0] == a.size:
                    el = max(0.001, time.time() - t0)
                    log('chunk %d/%d done, %.1f/%.1f MB, %.0f KB/s' % (
                        i + 1, len(chunks), done[0] / 1048576.0, a.size / 1048576.0,
                        done[0] / 1024.0 / el), a.log)
            except Exception as e:  # noqa: BLE001
                failed.append((i, repr(e)))
                log('chunk %d FAILED %r' % (i, e), a.log)
    if failed:
        log('FAILED %d chunks: %s' % (len(failed), failed[:3]), a.log)
        return 1
    tmp = out + '.assembling'
    with open(tmp, 'wb') as w:
        for i, s, e in chunks:
            p = os.path.join(parts_dir, '%05d.part' % i)
            with open(p, 'rb') as f:
                while True:
                    b = f.read(4 * 1024 * 1024)
                    if not b:
                        break
                    w.write(b)
    os.replace(tmp, out)
    log('COMPLETE %s %d bytes in %.1fs' % (out, os.path.getsize(out), time.time() - t0), a.log)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())