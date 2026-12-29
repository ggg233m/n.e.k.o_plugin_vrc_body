# -*- coding: utf-8 -*-
"""离线 replay 测试：三路 JSONL 的因果对齐、乱序、未来泄漏、缺路 fail-closed。

对应 2026-11-08 第二阶段需求 2。全部测试只在 tempfile 里造数据，
**不读仓库里的真实日志、不碰 XPU、不启动服务**。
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

import replay_fixture as F  # noqa: E402
import closed_loop_contract as C  # noqa: E402


class TimelineMergeTest(unittest.TestCase):
    '''shadow 行必须真的带上执行侧三件套。'''

    def test_shadow_has_executed_axes_and_source(self):
        with tempfile.TemporaryDirectory() as td:
            _, rep, shadow, _ = F.run_replay(Path(td))
            self.assertEqual(rep['n_shadow_rows'], 4)
            self.assertEqual(rep['timeline']['matched'], 4)
            for r in shadow:
                self.assertIsNotNone(r['executed_axes'], '缺 executed_axes')
                self.assertEqual(r['executed_source'], 'policy')
                self.assertEqual(r['executed_axes_unit'], 'normalized')

    def test_axes_mapping_order(self):
        '''timeline 的 forward/strafe 必须映射成 [strafe, forward, 0]。'''
        with tempfile.TemporaryDirectory() as td:
            _, _, shadow, _ = F.run_replay(Path(td))
            self.assertEqual(shadow[0]['executed_axes'], [0.25, 0.5, 0.0])

    def test_send_result_maps_to_source(self):
        '''sent->policy / failed->none / unknown->other（不猜成 policy）。'''
        cases = [('sent', 'policy'), ('failed', 'none'), ('unknown', 'other')]
        for sr, expect in cases:
            with tempfile.TemporaryDirectory() as td:
                _, _, shadow, _ = F.run_replay(Path(td), send_result=sr)
                self.assertEqual(shadow[0]['executed_source'], expect,
                                 'send_result=%s 应映射为 %s' % (sr, expect))

    def test_timeline_metadata_attached(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, shadow, _ = F.run_replay(Path(td))
            self.assertIsNotNone(shadow[0]['timeline_t'])
            self.assertEqual(shadow[0]['timeline_source'], 'policy_head')
            self.assertEqual(shadow[0]['send_result'], 'sent')


class CausalAlignmentTest(unittest.TestCase):
    '''只匹配不晚于当前 obs_t 的最近记录；未来记录不能泄漏。'''

    def test_out_of_order_input_still_aligned_by_t(self):
        '''时间线乱序写入，仍按 t 对齐（不是按到达顺序）。'''
        with tempfile.TemporaryDirectory() as td:
            # 乱序：3, 1, 0, 2
            paths = F.build(Path(td), timeline_ts=(3.0, 1.0, 0.0, 2.0))
            rep = F.ING.ingest(paths['policy_log'], paths['timeline'], False,
                               Path(td) / 'out', session='s')
            shadow = F._read_jsonl(Path(td) / 'out' / 'shadow.jsonl')
            self.assertEqual(rep['timeline']['matched'], 4)
            ts = [r['timeline_t'] for r in shadow]
            self.assertEqual(ts, [0.0, 1.0, 2.0, 3.0], '乱序未按 t 对齐')

    def test_future_record_not_used(self):
        '''**核心因果性**：t=0 的行不能匹配到 t=5 的时间线记录。'''
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = F.build(root, policy_ts=(0.0, 1.0),
                            timeline_ts=(5.0, 6.0))
            rep = F.ING.ingest(paths['policy_log'], paths['timeline'], False,
                               root / 'out', session='s',
                               velocity=paths['velocity'])
            shadow = F._read_jsonl(root / 'out' / 'shadow.jsonl')
            self.assertEqual(rep['timeline']['matched'], 0)
            self.assertEqual(rep['timeline']['unmatched'], 2)
            for r in shadow:
                self.assertIsNone(r['executed_axes'], '未来记录泄漏到当前行')
                self.assertEqual(r['executed_source'], 'none')
                self.assertIsNone(r['timeline_t'])

    def test_partial_overlap(self):
        '''时间线只覆盖后半段：前半段 unmatched，后半段匹配。'''
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = F.build(root, policy_ts=(0.0, 1.0, 2.0, 3.0),
                            timeline_ts=(2.0, 3.0))
            rep = F.ING.ingest(paths['policy_log'], paths['timeline'], False,
                               root / 'out', session='s',
                               velocity=paths['velocity'])
            shadow = F._read_jsonl(root / 'out' / 'shadow.jsonl')
            self.assertEqual(rep['timeline']['matched'], 2)
            self.assertEqual(rep['timeline']['unmatched'], 2)
            self.assertIsNone(shadow[0]['executed_axes'])
            self.assertIsNone(shadow[1]['executed_axes'])
            self.assertIsNotNone(shadow[2]['executed_axes'])
            self.assertIsNotNone(shadow[3]['executed_axes'])

    def test_nearest_at_or_before_not_nearest_absolute(self):
        '''必须取「不晚于」的最近一条，不是「绝对值最近」。'''
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = F.build(root, policy_ts=(1.0,),
                            timeline_ts=(0.0, 1.2, 1.9))
            rep = F.ING.ingest(paths['policy_log'], paths['timeline'], False,
                               root / 'out', session='s',
                               velocity=paths['velocity'])
            shadow = F._read_jsonl(root / 'out' / 'shadow.jsonl')
            self.assertEqual(rep['timeline']['matched'], 1)
            self.assertAlmostEqual(shadow[0]['timeline_t'], 0.0,
                                   msg='取了未来的记录')

class MissingPathFailClosedTest(unittest.TestCase):
    '''缺某一路时必须 fail-closed，并在 summary 里有明确 missing。'''

    def test_no_timeline(self):
        with tempfile.TemporaryDirectory() as td:
            _, rep, shadow, _ = F.run_replay(Path(td), timeline=False)
            self.assertEqual(rep['n_shadow_rows'], 4)
            self.assertTrue(any('timeline' in m for m in rep['missing']))
            for r in shadow:
                self.assertIsNone(r['executed_axes'])
                self.assertEqual(r['executed_source'], 'none')
                self.assertIsNone(r['executed_axes_unit'])

    def test_no_policy_log(self):
        with tempfile.TemporaryDirectory() as td:
            _, rep, shadow, _ = F.run_replay(Path(td), policy=False)
            self.assertEqual(rep['n_shadow_rows'], 0)
            self.assertEqual(shadow, [])
            self.assertTrue(any('policy_log' in m for m in rep['missing']))

    def test_empty_timeline_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = F.build(root, timeline=False)
            empty = root / 'action_timeline.jsonl'
            empty.write_text('', encoding='utf-8')
            rep = F.ING.ingest(paths['policy_log'], empty, False,
                               root / 'out', session='s',
                               velocity=paths['velocity'])
            self.assertTrue(any('timeline' in m for m in rep['missing']))

    def test_timeline_without_monotonic_time(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = F.build(root, timeline=False)
            bad = root / 'action_timeline.jsonl'
            bad.write_text(json.dumps({'input_command': {'forward': 1.0}}) + chr(10),
                           encoding='utf-8')
            rep = F.ING.ingest(paths['policy_log'], bad, False,
                               root / 'out', session='s',
                               velocity=paths['velocity'])
            self.assertEqual(rep['timeline']['n_usable'], 0)
            self.assertTrue(any('timeline' in m for m in rep['missing']))

    def test_zero_match_adds_warning(self):
        '''有时间线但一条都没匹配上 => 必须给 warning（时钟域差异预警）。'''
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = F.build(root, policy_ts=(0.0, 1.0),
                            timeline_ts=(100.0, 200.0))
            rep = F.ING.ingest(paths['policy_log'], paths['timeline'], False,
                               root / 'out', session='s',
                               velocity=paths['velocity'])
            self.assertEqual(rep['timeline']['matched'], 0)
            self.assertTrue(any('时钟域' in w for w in rep['warnings']),
                            '缺「零匹配」警告')


class UnitAwarenessTest(unittest.TestCase):
    '''归一化轴与 m/s 不同单位，不能直接相减。'''

    def test_normalized_axes_not_subtracted_from_mps(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, shadow, _ = F.run_replay(Path(td))
            pa = shadow[0]['mismatch']['policy_vs_axes']
            self.assertIsNone(pa['l2'], '跨单位竟然算出了 l2')
            self.assertFalse(pa['comparable'])
            self.assertEqual(pa['units'], 'mps_vs_normalized')
            self.assertIn('policy_speed', pa)
            self.assertIn('axes_norm', pa)

    def test_mps_axes_do_get_l2(self):
        with tempfile.TemporaryDirectory() as td:
            row = C.make_shadow_row(
                sample_id='s/1', t=1.0, obs_t=1.0,
                policy_block=[[0.4, 0.4, 0.0]] * 12,
                executed_axes=[0.4, 0.4, 0.0],
                executed_source='policy',
                executed_axes_unit='mps', velocity=None)
            pa = row['mismatch']['policy_vs_axes']
            self.assertTrue(pa['comparable'])
            self.assertAlmostEqual(pa['l2'], 0.0)

    def test_invalid_unit_rejected(self):
        with self.assertRaises(C.SchemaError):
            C.make_shadow_row(
                sample_id='s/1', t=1.0, obs_t=1.0,
                policy_block=[[0.4, 0.4, 0.0]] * 12,
                executed_axes=[0.4, 0.4, 0.0],
                executed_source='policy',
                executed_axes_unit='furlongs', velocity=None)

    def test_commanded_but_still_works_across_units(self):
        '''commanded_but_still 与单位无关，照算。'''
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = F.build(root, velocity_value=(0.0, 0.0, 0.0))
            rep = F.ING.ingest(paths['policy_log'], paths['timeline'], False,
                               root / 'out', session='s',
                               velocity=paths['velocity'])
            shadow = F._read_jsonl(root / 'out' / 'shadow.jsonl')
            self.assertEqual(shadow[0]['executed_source'], 'policy')
            cv = shadow[0]['mismatch']['command_vs_velocity']
            self.assertIsNotNone(cv)
            self.assertTrue(cv['commanded_but_still'])
            self.assertIsNone(cv['l2'], '跨单位不该给 l2')


class DeterminismTest(unittest.TestCase):
    '''同一 fixture 两次跑必须逐字节一致。'''

    def test_byte_identical_rerun(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = F.build(root)
            out1 = root / 'o1'
            out2 = root / 'o2'
            F.ING.ingest(paths['policy_log'], paths['timeline'], False, out1,
                         session='s')
            F.ING.ingest(paths['policy_log'], paths['timeline'], False, out2,
                         session='s')
            a = (out1 / 'shadow.jsonl').read_bytes()
            b = (out2 / 'shadow.jsonl').read_bytes()
            self.assertEqual(a, b, '两次跑结果不一致（存在未固定顺序）')


if __name__ == '__main__':
    unittest.main()