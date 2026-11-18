# -*- coding: utf-8 -*-
"""ShadowTap 接线探针的**真机对象**验证（离线、不启动服务）。

为什么还要这一条（2026-11-08 第二阶段需求 3）
--------------------------------------------
单测用的是最小替身（``_FakeRunner``）。但真实 ``PolicyHead`` 的 ``runner`` 是
``PolicyRunner`` 实例，属性集合与生命周期都不同 —— 必须在**真实对象**上证明：

  1. ``PolicyHead`` 构造后 ``runner.on_block`` 的引用能被探针拿到；
  2. 挂载后 ``runner.on_block`` 变成 chain，卸载后**逐位还原**；
  3. 整个过程中**没有**创建线程（``runner._th`` 仍为 None）、**没有**启动执行器；
  4. ``dry_run=True`` 时明确拒绝（因为 on_block 永不调用）。

关键约束：**不加载模型、不启动服务、不碰 VRChat**。
``PolicyHead.__init__`` 会调 ``make_runtime``（可能起子进程），所以本验证
**不构造真实 PolicyHead**，而是用 ``object.__new__`` 跳过 ``__init__``，
只塞进去一个真实的 ``PolicyRunner``（它是纯 Python 类，构造零副作用）。
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'tests', ROOT / 'research' / 'tools'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import closed_loop_contract as C  # noqa: E402
import closed_loop_tap_probe as P  # noqa: E402
from policy_runner import PolicyRunner  # noqa: E402


class _NullRuntime:
    ''''*最小 runtime 替身：act() 返回固定块。本验证不调用它。'''
    act_dim = 2

    def act(self, cur, prev, wp, body, **kw):
        return dict(block=[[0.0, 0.0]] * 12, latency_ms=0.0)


def make_real_runner(*, dry_run=False, on_block=None):
    '''造一个**真实** PolicyRunner（纯 Python，不起线程）。'''
    return PolicyRunner(_NullRuntime(), lambda: None, on_block=on_block,
                        dry_run=dry_run)


def make_head_like(runner):
    '''造一个 head 外观对象：跳过 PolicyHead.__init__（那会起子进程）。'''
    head = object.__new__(type('HeadLike', (), {}))
    head.runner = runner
    return head


def main() -> int:
    ok = True
    with tempfile.TemporaryDirectory() as td:
        calls = []
        def orig(block, obs_t, meta):
            calls.append(obs_t)

        runner = make_real_runner(on_block=orig)
        before = runner.on_block
        head = make_head_like(runner)

        print('[1] 真实 PolicyRunner：初态 on_block is orig =', before is orig)
        ok &= (before is orig)
        print('[2] runner._th 初态 =', runner._th)
        ok &= (runner._th is None)

        probe = P.install_shadow_tap(head, log_dir=td, session='s1')
        print('[3] 挂载后 on_block 类型 =', type(runner.on_block).__name__)
        ok &= (runner.on_block is not before)
        print('[4] 挂载后 _th 仍为 None =', runner._th is None)
        ok &= (runner._th is None)

        runner.on_block([[0.4, 0.4]] * 12, 1.0, {})
        print('[5] 原回调被调用 =', calls == [1.0])
        ok &= (calls == [1.0])
        print('[6] shadow 写入行数 =', probe.recorder.n_written)
        ok &= (probe.recorder.n_written == 1)

        probe.uninstall()
        print('[7] 卸载后 on_block is orig =', runner.on_block is orig)
        ok &= (runner.on_block is orig)

        # dry_run 必须拒绝
        r2 = make_real_runner(dry_run=True)
        try:
            P.install_shadow_tap(make_head_like(r2), log_dir=td)
            print('[8] dry_run 未被拒绝  <-- FAIL')
            ok = False
        except C.SchemaError:
            print('[8] dry_run 被正确拒绝 = True')

        # 确认没有任何线程被创建
        import threading
        alive = [t.name for t in threading.enumerate()
                 if t.name in ('policy-runner', 'policy-exec')]
        print('[9] policy 线程数 =', len(alive), alive)
        ok &= (len(alive) == 0)

    print()
    print('PROBE %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())