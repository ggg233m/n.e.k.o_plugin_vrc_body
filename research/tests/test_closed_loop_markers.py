# -*- coding: utf-8 -*-
"""人工事件 marker 导入的契约测试（2026-11-08 第二阶段需求 4）。

核心断言：**不造假**。没有 marker 就空；有 marker 但没写 reason 就 null；
reason 与 reason_source 必须成对；未知信号整行拒收。
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / 'research' / 'tests', ROOT / 'research' / 'tools'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import closed_loop_markers as MK  # noqa: E402
import closed_loop_contract as C  # noqa: E402


def _write(path: Path, rows) -> Path:
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + chr(10)
                            for r in rows), encoding='utf-8')
    return path


class NoFabricationTest(unittest.TestCase):
    '''没有人工输入就绝不能凭空造事件。'''

    def test_no_markers_path(self):
        rep = MK.import_markers(None)
        self.assertEqual(rep['n_events'], 0)
        self.assertEqual(rep['n_accepted'], 0)
        self.assertTrue(rep['missing'])

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as td:
            rep = MK.import_markers(Path(td) / 'nope.jsonl')
            self.assertEqual(rep['n_events'], 0)
            self.assertTrue(rep['missing'])

    def test_empty_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'm.jsonl'
            p.write_text('', encoding='utf-8')
            rep = MK.import_markers(p)
            self.assertEqual(rep['n_events'], 0)
            self.assertTrue(rep['missing'])

    def test_all_lines_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write(Path(td) / 'm.jsonl', [
                {'signals': ['estop_file']},          # 缺 t_start
                {'t_start': 1.0},                     # 缺 signals
                {'t_start': 1.0, 'signals': []},      # 空 signals
                {'t_start': 1.0, 'signals': ['xx']},  # 未知信号
            ])
            rep = MK.import_markers(p)
            self.assertEqual(rep['n_events'], 0)
            self.assertEqual(rep['n_rejected'], 4)


class ReasonContractTest(unittest.TestCase):
    '''reason 默认 null + unlabeled；有标签必须成对。'''

    def test_default_reason_is_null_unlabeled(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write(Path(td) / 'm.jsonl', [
                {'t_start': 1.0, 't_end': 2.0, 'signals': ['estop_file']}])
            rep = MK.import_markers(p)
            self.assertEqual(rep['n_events'], 1)
            self.assertEqual(rep['n_unlabeled'], 1)
            self.assertEqual(rep['n_labeled'], 0)
            self.assertTrue(any('不能' in w for w in rep['warnings']))

    def test_reason_without_source_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write(Path(td) / 'm.jsonl', [
                {'t_start': 1.0, 'signals': ['estop_file'], 'reason': 'brake'}])
            rep = MK.import_markers(p)
            self.assertEqual(rep['n_events'], 0)
            self.assertEqual(rep['n_rejected'], 1)
            self.assertIn('reason_source', rep['rejected'][0]['why'])

    def test_source_without_reason_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write(Path(td) / 'm.jsonl', [
                {'t_start': 1.0, 'signals': ['estop_file'],
                 'reason_source': 'labeler' }])
            rep = MK.import_markers(p)
            self.assertEqual(rep['n_events'], 0)

    def test_bad_reason_value_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write(Path(td) / 'm.jsonl', [
                {'t_start': 1.0, 'signals': ['estop_file'],
                 'reason': 'panic', 'reason_source': 'x'}])
            rep = MK.import_markers(p)
            self.assertEqual(rep['n_events'], 0)

    def test_valid_labeled_event(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write(Path(td) / 'm.jsonl', [
                {'t_start': 1.0, 't_end': 2.0, 'signals': ['estop_file'],
                 'reason': 'brake', 'reason_source': 'labeler_A'}])
            rep = MK.import_markers(p)
            self.assertEqual(rep['n_events'], 1)
            self.assertEqual(rep['n_labeled'], 1)
            out = Path(td) / 'out'
            MK.import_markers(p, out)
            ev = json.loads((out / MK.OUT_NAME).read_text(encoding='utf-8').strip())
            self.assertEqual(ev['reason'], 'brake')
            self.assertEqual(ev['reason_source'], 'labeler_A')
            self.assertEqual(ev['origin'], 'external_marker')


class SignalValidationTest(unittest.TestCase):
    '''信号必须是已知的可观测信号。'''

    def test_inferred_signal_accepted_as_event_signature(self):
        '''velocity_mismatch 是已知信号（虽然是 inferred 级）。'''
        with tempfile.TemporaryDirectory() as td:
            p = _write(Path(td) / 'm.jsonl', [
                {'t_start': 1.0, 't_end': 2.0,
                 'signals': ['velocity_mismatch']}])
            rep = MK.import_markers(p)
            self.assertEqual(rep['n_events'], 1)

    def test_unknown_signal_rejects_whole_line(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write(Path(td) / 'm.jsonl', [
                {'t_start': 1.0, 'signals': ['estop_file', 'made_up']}])
            rep = MK.import_markers(p)
            self.assertEqual(rep['n_events'], 0)
            self.assertIn('未知信号', rep['rejected'][0]['why'])


class OutputSeparationTest(unittest.TestCase):
    '''导入产物必须与 ingest 产物分开命名，否则分不清谁是谁。'''

    def test_output_filename_differs_from_ingest(self):
        self.assertEqual(MK.OUT_NAME, 'takeover_imported.jsonl')
        self.assertNotEqual(MK.OUT_NAME, 'takeover.jsonl')

    def test_does_not_touch_takeover_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = _write(root / 'm.jsonl', [
                {'t_start': 1.0, 't_end': 2.0, 'signals': ['estop_file']}])
            out = root / 'out'
            out.mkdir()
            (out / 'takeover.jsonl').write_text('KEEP-ME', encoding='utf-8')
            MK.import_markers(p, out)
            self.assertEqual((out / 'takeover.jsonl').read_text(encoding='utf-8'),
                             'KEEP-ME', '导入器改写了 ingest 的 takeover.jsonl')


if __name__ == '__main__':
    unittest.main()