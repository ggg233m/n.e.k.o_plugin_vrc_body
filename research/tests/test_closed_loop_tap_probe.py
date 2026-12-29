# -*- coding: utf-8 -*-
"""ShadowTap 接线探针的行为测试（2026-11-08 第二阶段需求 3）。

核心断言：**挂载不改变默认行为**。
  * 不挂载时 PolicyRunner 逐位不变；
  * 挂载后原 on_block **仍然先被调用**，且语义（含抛错）逐位保留；
  * tap 抛错被吞掉，不影响控制环；
  * uninstall() 后引用**逐位还原**；
  * 不发轴、不碰安全门。
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / 'research' / 'tests', ROOT / 'research' / 'tools'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import closed_loop_contract as C  # noqa: E402
import closed_loop_tap_probe as P  # noqa: E402


BLOCK = [[0.4, 0.4, 0.0]] * 12


class _FakeRunner:
    '''最小替身：只暴露探针需要的两个属性。'''

    def __init__(self, on_block=None, dry_run=False):
        self.on_block = on_block
        self.dry_run = dry_run


class _FakeHead:
    def __init__(self, runner):
        self.runner = runner


class InstallSemanticsTest(unittest.TestCase):
    '''挂载后默认行为必须逐位保留。'''

    def test_original_callback_still_called_first(self):
        calls = []
        def orig(block, obs_t, meta):
            calls.append(('orig', obs_t))
        runner = _FakeRunner(on_block=orig)
        with tempfile.TemporaryDirectory() as td:
            probe = P.install_shadow_tap(_FakeHead(runner), log_dir=td,
                                         session='s1')
            runner.on_block(BLOCK, 1.0, {})
            self.assertEqual(calls, [('orig', 1.0)])
            self.assertEqual(probe.recorder.n_written, 1)
            probe.uninstall()

    def test_original_exception_propagates_unchanged(self):
        '''原回调抛错必须照原样抛（不能因为我们串了一层就吞掉）。'''
        def orig(block, obs_t, meta):
            raise RuntimeError('boom')
        runner = _FakeRunner(on_block=orig)
        with tempfile.TemporaryDirectory() as td:
            probe = P.install_shadow_tap(_FakeHead(runner), log_dir=td)
            with self.assertRaises(RuntimeError):
                runner.on_block(BLOCK, 1.0, {})
            self.assertEqual(probe.chain.n_original_errors, 1)
            # 原回调抛错时 tap 不应被调用（先原后 tap，原抛了就走不到）
            self.assertEqual(probe.recorder.n_written, 0)
            probe.uninstall()

    def test_no_original_callback(self):
        '''on_block 为 None 时我们的 tap 成为唯一回调。'''
        runner = _FakeRunner(on_block=None)
        with tempfile.TemporaryDirectory() as td:
            probe = P.install_shadow_tap(_FakeHead(runner), log_dir=td)
            runner.on_block(BLOCK, 1.0, {})
            self.assertEqual(probe.recorder.n_written, 1)
            probe.uninstall()

    def test_uninstall_restores_identical_reference(self):
        '''uninstall 后 runner.on_block 必须**逐位等于**挂载前的引用。'''
        def orig(block, obs_t, meta):
            return None
        runner = _FakeRunner(on_block=orig)
        before = runner.on_block
        with tempfile.TemporaryDirectory() as td:
            probe = P.install_shadow_tap(_FakeHead(runner), log_dir=td)
            self.assertIsNot(runner.on_block, before)
            probe.uninstall()
            self.assertIs(runner.on_block, before)

    def test_uninstall_idempotent(self):
        runner = _FakeRunner()
        with tempfile.TemporaryDirectory() as td:
            probe = P.install_shadow_tap(_FakeHead(runner), log_dir=td)
            self.assertTrue(probe.uninstall())
            self.assertFalse(probe.uninstall())
            self.assertTrue(probe.uninstall() is False)

    def test_dry_run_runner_rejected(self):
        '''dry_run 时 on_block 永不调用；硬挂会静默失败，所以直接拒。'''
        runner = _FakeRunner(dry_run=True)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(C.SchemaError):
                P.install_shadow_tap(_FakeHead(runner), log_dir=td)

    def test_missing_runner_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(C.SchemaError):
                P.install_shadow_tap(object(), log_dir=td)


class NoSideEffectsTest(unittest.TestCase):
    '''探针不得发轴、不得碰安全门。'''

    def test_tap_error_does_not_reach_control_loop(self):
        '''tap 内部抛错被吞，控制环继续。'''
        calls = []
        def orig(block, obs_t, meta):
            calls.append(obs_t)
        runner = _FakeRunner(on_block=orig)
        with tempfile.TemporaryDirectory() as td:
            probe = P.install_shadow_tap(_FakeHead(runner), log_dir=td)
            # 让 tap 拿到坏块（3 步）=> ShadowTap 内部会抛 SchemaError 并被自己吞掉
            runner.on_block([[0.1, 0.1, 0.0]] * 3, 2.0, {})
            self.assertEqual(calls, [2.0], 'tap 出错影响了原回调')
            probe.uninstall()

    def test_status_reports_counts(self):
        runner = _FakeRunner()
        with tempfile.TemporaryDirectory() as td:
            probe = P.install_shadow_tap(_FakeHead(runner), log_dir=td)
            runner.on_block(BLOCK, 1.0, {})
            st = probe.status()
            self.assertEqual(st['n_calls'], 1)
            self.assertEqual(st['n_written'], 1)
            self.assertTrue(st['installed'])
            probe.uninstall()
            self.assertFalse(probe.status()['installed'])

    def test_no_send_or_gate_attributes_touched(self):
        '''探针对 runner 只动 on_block 一个属性。'''
        class StrictRunner:
            def __init__(self):
                self.on_block = None
                self.dry_run = False
                self.sent = []
            def __setattr__(self, k, v):
                object.__setattr__(self, k, v)
        r = StrictRunner()
        before = dict(r.__dict__)
        with tempfile.TemporaryDirectory() as td:
            probe = P.install_shadow_tap(_FakeHead(r), log_dir=td)
            after = dict(r.__dict__)
            changed = {k for k in after
                       if k not in before or after[k] is not before[k]}
            self.assertEqual(changed, {'on_block'},
                             '探针改了不该改的属性：%s' % changed)
            probe.uninstall()


class ShadowFileTest(unittest.TestCase):
    '''挂载后确实往 shadow.jsonl 写行。'''

    def test_writes_valid_rows(self):
        runner = _FakeRunner()
        with tempfile.TemporaryDirectory() as td:
            probe = P.install_shadow_tap(_FakeHead(runner), log_dir=td,
                                         session='s1', world='wrld_a')
            runner.on_block(BLOCK, 1.0, dict(latency_ms=5.0))
            runner.on_block(BLOCK, 1.1, dict(latency_ms=6.0))
            tap_path = probe.path
            probe.uninstall()
            import json
            rows = [json.loads(x) for x in
                    tap_path.read_text(encoding='utf-8').strip().split(chr(10))]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['session'], 's1')
            self.assertEqual(rows[0]['world'], 'wrld_a')
            self.assertEqual(rows[0]['executed_source'], 'none')
            self.assertIsNone(rows[0]['velocity'])

    def test_refuses_overwrite(self):
        runner = _FakeRunner()
        with tempfile.TemporaryDirectory() as td:
            p = P.install_shadow_tap(_FakeHead(runner), log_dir=td)
            p.uninstall()
            with self.assertRaises(C.SchemaError):
                P.install_shadow_tap(_FakeHead(_FakeRunner()), log_dir=td)


if __name__ == '__main__':
    unittest.main()