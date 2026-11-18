# -*- coding: utf-8 -*-
"""闭环数据契约与 brake_risk 诊断的契约测试（2026-11-08）。

只测**可验证的性质**，不加载模型、不碰 XPU、不读真实数据：
  1. 时间戳/因果性：obs_t 晚于 t 必须抛错；wp 非零必须抛错
  2. 接管段切分：跨 session 不合段、超时切开、短段丢弃
  3. 来源字段：executed_source 三值、DAgger 合并保留 source/world/session
  4. 跨会话切分不泄漏：world/session 分组后可完整还原 held-out 划分
  5. 无标签时 fail-closed：brake_risk 不出指标、不给 0.5
  6. speed-only 基线是必报项（缺 speed 列即 fail-closed）
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'research' / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import closed_loop_contract as C  # noqa: E402
import probe_brake_risk as BR  # noqa: E402
import closed_loop_tap as T  # noqa: E402


def _block(v=0.4, omega=0.0):
    return [[v, v, omega]] * 12


def _shadow(**over):
    kw = dict(sample_id='s1/0001', t=100.0, obs_t=99.8,
              policy_block=_block(), executed_axes=[0.4, 0.4, 0.0],
              executed_source='policy', velocity=[0.35, 0.35, 0.0])
    kw.update(over)
    return C.make_shadow_row(**kw)

class ShadowCausalityTest(unittest.TestCase):
    '''观测不能晚于记录时刻；wp 必须恒 0。'''

    def test_valid_row(self):
        row = _shadow()
        self.assertEqual(row['schema_version'], C.SHADOW_SCHEMA_VERSION)
        self.assertEqual(len(row['policy_block']), 12)
        self.assertEqual(row['executed_source'], 'policy')
        self.assertAlmostEqual(row['policy_speed'], np.hypot(0.4, 0.4))

    def test_obs_t_after_t_raises(self):
        '''观测晚于记录时刻 = 用了未来，必须抛错。'''
        with self.assertRaises(C.SchemaError):
            _shadow(t=100.0, obs_t=100.5)

    def test_obs_t_equal_t_allowed(self):
        row = _shadow(t=100.0, obs_t=100.0)
        self.assertEqual(row['obs_t'], 100.0)

    def test_block_must_be_12_steps(self):
        with self.assertRaises(C.SchemaError):
            _shadow(policy_block=[[0.1, 0.1, 0.0]] * 8)

    def test_executed_source_enum(self):
        for bad in ('human', '', 'POLICY'):
            with self.assertRaises(C.SchemaError):
                _shadow(executed_source=bad)
        for ok in ('policy', 'other', 'none'):
            self.assertEqual(_shadow(executed_source=ok)['executed_source'], ok)

    def test_extra_cannot_clobber_contract(self):
        with self.assertRaises(C.SchemaError):
            _shadow(extra={'t': 1.0})

    def test_extra_allows_diagnostics(self):
        row = _shadow(extra={'near_obstacle': 7})
        self.assertEqual(row['near_obstacle'], 7)


class ShadowMismatchTest(unittest.TestCase):
    '''两种失配必须分开算，且速度缺测时是 None 不是 0。'''

    def test_policy_vs_velocity_present(self):
        row = _shadow(velocity=[0.0, 0.0, 0.0])
        m = row['mismatch']['policy_vs_velocity']
        self.assertIsNotNone(m)
        self.assertAlmostEqual(m['l2'], np.hypot(0.4, 0.4))
        self.assertAlmostEqual(m['dot'], 0.0)

    def test_velocity_missing_is_none_not_zero(self):
        '''物理速度没测到 => None。填 0 会伪造出「策略 vs 实际差很多」。'''
        row = _shadow(velocity=None)
        self.assertIsNone(row['velocity'])
        self.assertIsNone(row['velocity_speed'])
        self.assertIsNone(row['mismatch']['policy_vs_velocity'])

    def test_commanded_but_still(self):
        '''发了轴但物理速度≈0 => commanded_but_still=True（撞墙/被拦/未定位）。'''
        row = _shadow(executed_axes=[0.6, 0.6, 0.0], velocity=[0.0, 0.0, 0.0])
        cv = row['mismatch']['command_vs_velocity']
        self.assertTrue(cv['commanded_but_still'])

    def test_axes_missing_means_no_command_mismatch(self):
        row = _shadow(executed_axes=None)
        self.assertIsNone(row['executed_axes'])
        self.assertIsNone(row['mismatch']['command_vs_velocity'])
        self.assertIsNone(row['mismatch']['policy_vs_axes'])


class ShadowRecorderTest(unittest.TestCase):
    '''影子记录不得覆盖历史文件。'''

    def test_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'shadow.jsonl'
            with C.ShadowRecorder(p) as rec:
                rec.write(_shadow())
            self.assertEqual(len(p.read_text(encoding='utf-8').strip().split(chr(10))), 1)
            with self.assertRaises(C.SchemaError):
                C.ShadowRecorder(p)

    def test_append_allowed_explicitly(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'shadow.jsonl'
            with C.ShadowRecorder(p) as rec:
                rec.write(_shadow())
            with C.ShadowRecorder(p, append=True) as rec:
                rec.write(_shadow(sample_id='s1/0002'))
            n = len(p.read_text(encoding='utf-8').strip().split(chr(10)))
            self.assertEqual(n, 2)

    def test_row_without_schema_version_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'x.jsonl'
            with C.ShadowRecorder(p) as rec:
                with self.assertRaises(C.SchemaError):
                    rec.write({'t': 1.0})

class TakeoverEventTest(unittest.TestCase):
    '''接管事件：必须带信号、reason 默认 None + unlabeled、前后动作可空。'''

    def test_default_reason_is_unlabeled(self):
        ev = C.make_takeover_event(t_start=10.0, t_end=10.5,
                                   signals=['estop_file'])
        self.assertIsNone(ev['reason'])
        self.assertEqual(ev['reason_source'], C.REASON_UNLABELED)
        self.assertEqual(ev['evidence_level'], C.OBSERVED)
        self.assertAlmostEqual(ev['duration_s'], 0.5)
        self.assertFalse(ev['open'])

    def test_open_event(self):
        ev = C.make_takeover_event(t_start=10.0, t_end=None,
                                   signals=['input_release'])
        self.assertTrue(ev['open'])
        self.assertIsNone(ev['duration_s'])

    def test_empty_signals_rejected(self):
        '''没有信号的接管事件 = 凭空造事件。'''
        with self.assertRaises(C.SchemaError):
            C.make_takeover_event(t_start=1.0, t_end=2.0, signals=[])

    def test_unknown_signal_rejected(self):
        with self.assertRaises(C.SchemaError):
            C.make_takeover_event(t_start=1.0, t_end=2.0,
                                  signals=['vibes'])

    def test_reason_requires_source(self):
        with self.assertRaises(C.SchemaError):
            C.make_takeover_event(t_start=1.0, t_end=2.0,
                                  signals=['estop_file'], reason='brake')
        ev = C.make_takeover_event(t_start=1.0, t_end=2.0,
                                   signals=['estop_file'], reason='brake',
                                   reason_source='user_said_so')
        self.assertEqual(ev['reason'], 'brake')
        self.assertEqual(ev['reason_source'], 'user_said_so')

    def test_bad_reason_rejected(self):
        with self.assertRaises(C.SchemaError):
            C.make_takeover_event(t_start=1.0, t_end=2.0,
                                  signals=['estop_file'], reason='panic',
                                  reason_source='x')

    def test_t_end_before_start_rejected(self):
        with self.assertRaises(C.SchemaError):
            C.make_takeover_event(t_start=10.0, t_end=9.0,
                                  signals=['estop_file'])

    def test_inferred_level_tagged(self):
        ev = C.make_takeover_event(t_start=1.0, t_end=2.0,
                                   signals=['velocity_mismatch'])
        self.assertEqual(ev['evidence_level'], C.INFERRED)

    def test_mixed_level(self):
        ev = C.make_takeover_event(t_start=1.0, t_end=2.0,
                                   signals=['estop_file', 'velocity_mismatch'])
        self.assertEqual(ev['evidence_level'], 'mixed')

    def test_signal_sources_recorded(self):
        ev = C.make_takeover_event(t_start=1.0, t_end=2.0,
                                   signals=['estop_file'])
        self.assertIn('policy_executor.py', ev['signal_sources']['estop_file'])

class TakeoverSegmentTest(unittest.TestCase):
    '''接管段切分：跨 session 不合段、超时切开、短段丢弃。'''

    @staticmethod
    def _rows(session, ts, takeover=True, signals=('estop_file',)):
        return [dict(t=t, takeover=takeover, session=session, world='w',
                     signals=list(signals)) for t in ts]

    def test_single_contiguous_run(self):
        rows = self._rows('a', [1.0, 1.1, 1.2, 1.3])
        segs = C.split_takeover_segments(rows, gap_s=0.2)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]['n_frames'], 4)
        self.assertAlmostEqual(segs[0]['duration_s'], 0.3)

    def test_gap_splits_segments(self):
        rows = self._rows('a', [1.0, 1.1]) + self._rows('a', [5.0, 5.1])
        segs = C.split_takeover_segments(rows, gap_s=0.2)
        self.assertEqual(len(segs), 2)

    def test_cross_session_never_merges(self):
        '''同一时刻但不同 session 绝不能合成一段。'''
        rows = self._rows('a', [1.0, 1.1]) + self._rows('b', [1.2, 1.3])
        segs = C.split_takeover_segments(rows, gap_s=0.5)
        self.assertEqual(len(segs), 2)
        self.assertEqual({s['session'] for s in segs}, {'a', 'b'})

    def test_non_takeover_frame_breaks_segment(self):
        rows = (self._rows('a', [1.0, 1.1])
                + self._rows('a', [1.2], takeover=False)
                + self._rows('a', [1.3, 1.4]))
        segs = C.split_takeover_segments(rows, gap_s=0.2)
        self.assertEqual(len(segs), 2)

    def test_short_segment_dropped(self):
        '''min_duration_s 是**丢段**阈值，与 gap_s（断段阈值）不同义。

        单帧段时长 = 0：默认 min_duration_s=0 时**保留**；显式要求 >=0.2 时才丢。
        2026-11-08 修：早期把两个阈值当成一个，导致 2 帧连续段被 gap_s 误丢。
        '''
        rows = self._rows('a', [1.0])
        keep = C.split_takeover_segments(rows, gap_s=0.2)
        self.assertEqual(len(keep), 1)
        self.assertEqual(keep[0]['duration_s'], 0.0)
        dropped = C.split_takeover_segments(rows, gap_s=0.2, min_duration_s=0.2)
        self.assertEqual(dropped, [])

    def test_two_frame_segment_not_dropped_by_gap(self):
        '''回归：2 帧连续段（时长 0.1 < gap 0.2）**不能**被断段阈值丢掉。'''
        rows = self._rows('a', [1.0, 1.1])
        segs = C.split_takeover_segments(rows, gap_s=0.2)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]['n_frames'], 2)

    def test_segment_signals_union(self):
        rows = (self._rows('a', [1.0, 1.1], signals=('estop_file',))
                + self._rows('a', [1.2, 1.3], signals=('input_release',)))
        segs = C.split_takeover_segments(rows, gap_s=0.2)
        self.assertEqual(len(segs), 1)
        self.assertEqual(sorted(segs[0]['signals']),
                         ['estop_file', 'input_release'])

    def test_segments_have_no_reason(self):
        '''段切分不产出 reason —— 那是标签，不能猜。'''
        rows = self._rows('a', [1.0, 1.1])
        segs = C.split_takeover_segments(rows, gap_s=0.2)
        self.assertIsNone(segs[0]['reason'])
        self.assertEqual(segs[0]['reason_source'], C.REASON_UNLABELED)

    def test_empty_input(self):
        self.assertEqual(C.split_takeover_segments([]), [])

class TrainRowProjectionTest(unittest.TestCase):
    '''project_train_row 是「不得写未来」的唯一执行点。'''

    def test_clean_row(self):
        row = C.project_train_row(_shadow(), body=[0.1, 0.2], topo=[1.0, 0.5, 0.0])
        self.assertEqual(row['source'], 'bc')
        self.assertEqual(row['wp'], [0.0, 0.0])
        self.assertEqual(len(row['act']), 12)
        self.assertEqual(len(row['act'][0]), 2)

    def test_forbidden_keys_raise(self):
        '''[mode] / A* / 任务卡 / 未来 wp 出现即抛错，不静默丢。'''
        for k in ('mode', 'nav_state', 'path', 'guide', 'task_prompt',
                  'astar_path', 'task_card', 'future_wp'):
            bad = _shadow()
            bad[k] = 1
            with self.assertRaises(C.SchemaError, msg=k):
                C.project_train_row(bad, body=[0.0, 0.0], topo=[0.0, 0.0, 0.0])

    def test_nonzero_wp_raises(self):
        with self.assertRaises(C.SchemaError):
            C.project_train_row(_shadow(), body=[0.0, 0.0],
                                topo=[0.0, 0.0, 0.0], wp=[0.6, 0.0])

    def test_action_comes_from_policy_not_execution(self):
        '''标签只能取策略侧；取执行侧会把「被人类改过的动作」当 BC 真值。'''
        sh = _shadow(policy_block=_block(0.4), executed_axes=[0.0, 0.0, 0.0])
        row = C.project_train_row(sh, body=[0.0, 0.0], topo=[0.0, 0.0, 0.0])
        self.assertAlmostEqual(row['act'][0][0], 0.4)

    def test_source_field_preserved(self):
        row = C.project_train_row(_shadow(), body=[0.0, 0.0],
                                  topo=[0.0, 0.0, 0.0], source='human_correction')
        self.assertEqual(row['source'], 'human_correction')

    def test_world_session_preserved(self):
        row = C.project_train_row(_shadow(), body=[0.0, 0.0],
                                  topo=[0.0, 0.0, 0.0],
                                  world='wrld_x', session='20261031_020757')
        self.assertEqual(row['world'], 'wrld_x')
        self.assertEqual(row['session'], '20261031_020757')


def _write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(r) + chr(10) for r in rows),
                    encoding='utf-8')


class DaggerMergeTest(unittest.TestCase):
    '''DAgger 合并：新目录、保留 source、源文件只读。'''

    @staticmethod
    def _bc_rows(n=3, world='wrld_a', session='s1'):
        return [dict(sample_id='%s/%03d' % (session, i), t=float(i),
                     world=world, session=session,
                     act=[[0.1, 0.2]] * 12) for i in range(n)]

    def test_merge_writes_new_dir_and_keeps_source(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bc = root / 'bc.jsonl'
            corr = root / 'corr.jsonl'
            _write_jsonl(bc, self._bc_rows(3))
            _write_jsonl(corr, self._bc_rows(2, session='s2'))
            before_bc = bc.read_bytes()
            before_corr = corr.read_bytes()

            out = root / 'merged'
            s = C.merge_dagger(bc, corr, out)
            self.assertEqual(s['n_rows'], 5)
            self.assertEqual(s['by_source']['bc'], 3)
            self.assertEqual(s['by_source']['human_correction'], 2)
            # 源文件一个字节都没变
            self.assertEqual(bc.read_bytes(), before_bc)
            self.assertEqual(corr.read_bytes(), before_corr)
            # 每行都带 source
            rows = [json.loads(x) for x in
                    (out / 'dagger.jsonl').read_text(encoding='utf-8').strip().split(chr(10))]
            self.assertEqual({r['source'] for r in rows},
                             {'bc', 'human_correction'})

    def test_refuses_nonempty_out_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bc = root / 'bc.jsonl'
            corr = root / 'corr.jsonl'
            _write_jsonl(bc, self._bc_rows(1))
            _write_jsonl(corr, self._bc_rows(1, session='s2'))
            out = root / 'merged'
            out.mkdir()
            (out / 'preexisting.txt').write_text('x', encoding='utf-8')
            with self.assertRaises(C.SchemaError):
                C.merge_dagger(bc, corr, out)

    def test_allow_existing_true(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bc = root / 'bc.jsonl'
            corr = root / 'corr.jsonl'
            _write_jsonl(bc, self._bc_rows(1))
            _write_jsonl(corr, self._bc_rows(1, session='s2'))
            out = root / 'merged'
            out.mkdir()
            (out / 'preexisting.txt').write_text('x', encoding='utf-8')
            s = C.merge_dagger(bc, corr, out, allow_existing=True)
            self.assertEqual(s['n_rows'], 2)

    def test_empty_inputs_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bc = root / 'bc.jsonl'
            corr = root / 'corr.jsonl'
            _write_jsonl(bc, [])
            _write_jsonl(corr, [])
            with self.assertRaises(C.SchemaError):
                C.merge_dagger(bc, corr, root / 'merged')

    def test_world_session_dist_for_heldout(self):
        '''合并后的 world|session 分布可直接用于 held-out 切分。'''
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bc = root / 'bc.jsonl'
            corr = root / 'corr.jsonl'
            _write_jsonl(bc, self._bc_rows(2, world='wrld_a', session='s1'))
            _write_jsonl(corr, self._bc_rows(2, world='wrld_b', session='s2'))
            s = C.merge_dagger(bc, corr, root / 'merged')
            self.assertEqual(sorted(s['world_session_dist']),
                             ['wrld_a|s1', 'wrld_b|s2'])
            self.assertEqual(s['world_session_dist']['wrld_a|s1'], 2)

class CrossSessionSplitTest(unittest.TestCase):
    '''跨会话切分不泄漏：world/session 分组后，held-out 组内不能出现训练组。'''

    def test_world_held_out_has_no_overlap(self):
        worlds = ['wrld_a'] * 4 + ['wrld_b'] * 4 + ['wrld_c'] * 4
        sessions = ['s1'] * 4 + ['s2'] * 4 + ['s3'] * 4
        rows = [dict(world=w, session=s, sample_id='%s/%d' % (s, i))
                for i, (w, s) in enumerate(zip(worlds, sessions))]
        hold = 'wrld_b'
        train = [r for r in rows if r['world'] != hold]
        test = [r for r in rows if r['world'] == hold]
        self.assertEqual(len(train), 8)
        self.assertEqual(len(test), 4)
        self.assertFalse({r['world'] for r in train} & {r['world'] for r in test})
        self.assertEqual({r['world'] for r in test}, {hold})

    def test_merged_rows_support_grouped_split(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bc = root / 'bc.jsonl'
            corr = root / 'corr.jsonl'
            _write_jsonl(bc, [dict(sample_id='a/%d' % i, t=float(i),
                               world='wrld_a', session='a',
                               act=[[0.1, 0.1]] * 12) for i in range(3)])
            _write_jsonl(corr, [dict(sample_id='b/%d' % i, t=float(i),
                                     world='wrld_b', session='b',
                                     act=[[0.2, 0.2]] * 12) for i in range(3)])
            out = root / 'm'
            C.merge_dagger(bc, corr, out)
            rows = [json.loads(x) for x in
                    (out / 'dagger.jsonl').read_text(encoding='utf-8').strip().split(chr(10))]
            hold = {r['world'] for r in rows if r['source'] == 'human_correction'}
            self.assertEqual(hold, {'wrld_b'})
            train = [r for r in rows if r['world'] not in hold]
            test = [r for r in rows if r['world'] in hold]
            self.assertTrue(train and test)
            self.assertFalse({r['world'] for r in train} &
                             {r['world'] for r in test})


class BrakeRiskFailClosedTest(unittest.TestCase):
    '''无标签时必须 fail-closed：不出指标、不给 0.5。'''

    def test_missing_file_is_unlabeled(self):
        rep = BR.diagnose(Path('does_not_exist.jsonl'))
        self.assertEqual(rep['status'], BR.STATUS_UNLABELED)
        self.assertIsNone(rep['metrics'])

    def test_empty_file_is_unlabeled(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'e.jsonl'
            p.write_text('', encoding='utf-8')
            rep = BR.diagnose(p)
            self.assertEqual(rep['status'], BR.STATUS_UNLABELED)
            self.assertIsNone(rep['metrics'])

    def test_all_unlabeled_events_is_unlabeled(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'u.jsonl'
            _write_jsonl(p, [dict(t_start=float(i), t_end=float(i) + 0.5,
                                 reason=None, reason_source='unlabeled',
                                 during_velocity=[0.5, 0.0, 0.0])
                             for i in range(40)])
            rep = BR.diagnose(p)
            self.assertEqual(rep['status'], BR.STATUS_UNLABELED)
            self.assertIsNone(rep['metrics'])
            self.assertEqual(rep['n_unlabeled_events'], 40)
            self.assertEqual(rep['n_labeled'], 0)

    def test_insufficient_samples(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'few.jsonl'
            rows = [dict(t_start=float(i), t_end=float(i) + 0.5,
                         reason=('brake' if i < 2 else None),
                         reason_source=('provided' if i < 2 else 'unlabeled'),
                         during_velocity=[0.5, 0.0, 0.0]) for i in range(8)]
            _write_jsonl(p, rows)
            rep = BR.diagnose(p, min_pos=10, min_neg=30)
            self.assertEqual(rep['status'], BR.STATUS_INSUFFICIENT)
            self.assertIsNone(rep['metrics'])

    def test_real_repo_has_zero_takeover_labels(self):
        '''当前仓库没有任何接管事件文件 => 一律 unlabeled。'''
        rep = BR.diagnose(None)
        self.assertEqual(rep['status'], BR.STATUS_UNLABELED)
        self.assertIsNone(rep['metrics'])
        self.assertTrue(rep['diagnosis'])


class BrakeRiskSpeedOnlyTest(unittest.TestCase):
    '''speed-only 基线是必报项，不是可选项。'''

    def test_roc_auc_missing_class_returns_none(self):
        self.assertIsNone(BR.roc_auc([0.1, 0.2], [1.0, 1.0]))
        self.assertIsNone(BR.roc_auc([], []))

    def test_roc_auc_perfect(self):
        self.assertAlmostEqual(BR.roc_auc([0.9, 0.8, 0.2, 0.1],
                                          [1.0, 1.0, 0.0, 0.0]), 1.0)

    def test_roc_auc_ties_get_average_rank(self):
        '''并列时取平均秩，AUC 必须是 0.5 而不是 0 或 1。'''
        self.assertAlmostEqual(BR.roc_auc([0.5, 0.5], [1.0, 0.0]), 0.5)

    def test_metrics_always_include_speed_only(self):
        rng = np.random.default_rng(0)
        y = (rng.random(80) > 0.5).astype(np.float64)
        score = y * 0.6 + rng.random(80) * 0.4
        speed = rng.random(80)
        m = BR._metrics(score, y, speed)
        self.assertIn('speed_only', m)
        self.assertIsNotNone(m['speed_only']['roc_auc'])
        self.assertIn('lift_vs_speed_only', m)
        self.assertTrue(m['speed_only_required'])
        self.assertTrue(m['why_speed_only'])

    def test_score_npz_without_speed_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ev = root / 'e.jsonl'
            _write_jsonl(ev, [dict(t_start=float(i), t_end=float(i) + 0.5,
                                 reason=('brake' if i % 2 == 0 else 'recovery'),
                                 reason_source='provided',
                                 during_velocity=[0.5, 0.0, 0.0])
                             for i in range(60)])
            z = root / 'z.npz'
            np.savez(z, score=np.arange(60.0),
                     y=(np.arange(60) % 2 == 0).astype(np.float32))
            rep = BR.diagnose(ev, z)
            self.assertEqual(rep['status'], BR.STATUS_UNLABELED)
            self.assertIsNone(rep['metrics'])
            self.assertTrue(any('speed-only' in d or 'speed' in d
                                for d in rep['diagnosis']))

    def test_full_ok_path(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ev = root / 'e.jsonl'
            _write_jsonl(ev, [dict(t_start=float(i), t_end=float(i) + 0.5,
                                 reason=('brake' if i % 2 == 0 else 'recovery'),
                                 reason_source='provided',
                                 during_velocity=[0.5, 0.0, 0.0])
                             for i in range(60)])
            z = root / 'z.npz'
            np.savez(z, score=np.where(np.arange(60) % 2 == 0, 0.8, 0.2),
                     y=(np.arange(60) % 2 == 0).astype(np.float32),
                     speed=np.linspace(0, 1, 60))
            rep = BR.diagnose(ev, z)
            self.assertEqual(rep['status'], BR.STATUS_OK)
            self.assertIsNotNone(rep['metrics'])
            self.assertAlmostEqual(rep['metrics']['head']['roc_auc'], 1.0)

class ShadowTapTest(unittest.TestCase):
    '''ShadowTap 只观测，绝不打断控制环。'''

    def test_writes_row(self):
        with tempfile.TemporaryDirectory() as td:
            tap = T.make_shadow_tap(td, session='s1', world='wrld_a')
            tap(_block(), 100.0, dict(latency_ms=12.5, stop=False))
            self.assertEqual(tap.n_ok, 1)
            self.assertEqual(tap.n_failed, 0)
            tap.rec.close()
            rows = [json.loads(x) for x in
                    (Path(td) / 'shadow.jsonl').read_text(encoding='utf-8').strip().split(chr(10))]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['session'], 's1')
            self.assertEqual(rows[0]['world'], 'wrld_a')
            self.assertEqual(rows[0]['executed_source'], 'none')
            self.assertIsNone(rows[0]['velocity'])

    def test_bad_block_counted_not_raised(self):
        '''坏块必须被计数吞掉，不能让观测把控制环打挂。'''
        with tempfile.TemporaryDirectory() as td:
            tap = T.make_shadow_tap(td)
            tap([[0.1, 0.1, 0.0]] * 3, 100.0, {})
            self.assertEqual(tap.n_failed, 1)
            self.assertEqual(tap.n_ok, 0)
            self.assertIsNotNone(tap.last_error)
            tap.rec.close()

    def test_meta_can_supply_axes_and_velocity(self):
        with tempfile.TemporaryDirectory() as td:
            tap = T.make_shadow_tap(td)
            tap(_block(), 100.0, dict(executed_axes=[0.3, 0.3, 0.0],
                                      executed_source='policy',
                                      velocity=[0.2, 0.2, 0.0]))
            tap.rec.close()
            row = json.loads((Path(td) / 'shadow.jsonl')
                             .read_text(encoding='utf-8').strip())
            self.assertEqual(row['executed_source'], 'policy')
            self.assertIsNotNone(row['mismatch']['policy_vs_velocity'])


class TakeoverDetectorTest(unittest.TestCase):
    '''接管检测：**一段只产一个事件**（2026-11-08 二修后的语义）。

    与第一阶段的行为差异（这是本轮要修的缺口）：
      旧：每拍只要满足条件就产一个事件 → 3 s 的接管产出 30 条重复事件；
      新：连续段只在**段结束时**产一条闭合事件（带真实 t_start/t_end），
          段内 `n_suppressed` 递增但不产出。
    '''

    def test_explicit_signal_opens_segment_not_event(self):
        '''显式信号出现时**开段**，但不立即产事件（要等段结束）。'''
        d = T.TakeoverDetector()
        evs = d.observe(t=10.0, policy_speed=0.4, actual_speed=0.4,
                        explicit=['estop_file'])
        self.assertEqual(evs, [])
        self.assertTrue(d.segment_active)
        self.assertEqual(d.n_emitted, 0)

    def test_explicit_signal_closes_one_event(self):
        '''段结束时产一条闭合事件，带真实 t_start/t_end。'''
        d = T.TakeoverDetector()
        d.observe(t=10.0, policy_speed=0.4, actual_speed=0.4,
                  explicit=['estop_file'])
        evs = d.observe(t=12.0, policy_speed=0.4, actual_speed=0.4)
        self.assertEqual(len(evs), 1)
        self.assertIn('estop_file', evs[0]['signals'])
        self.assertAlmostEqual(evs[0]['t_start'], 10.0)
        self.assertAlmostEqual(evs[0]['t_end'], 12.0)
        self.assertIsNone(evs[0]['reason'])
        self.assertFalse(d.segment_active)

    def test_sustained_signal_emits_exactly_once(self):
        '''**核心回归**：持续 3 s 的接管只产 1 条事件，不是 30 条。'''
        d = T.TakeoverDetector()
        total = []
        for k in range(31):
            total += d.observe(t=10.0 + k * 0.1, policy_speed=0.4,
                               actual_speed=0.4, explicit=['estop_file'])
        total += d.observe(t=13.1, policy_speed=0.4, actual_speed=0.4)
        self.assertEqual(len(total), 1, '持续段被重复产出')
        self.assertEqual(d.n_emitted, 1)
        self.assertGreater(d.n_suppressed, 0)

    def test_two_separate_segments_two_events(self):
        '''段结束后才允许下一段：两段 = 两条事件。'''
        d = T.TakeoverDetector()
        d.observe(t=10.0, policy_speed=0.4, actual_speed=0.4,
                  explicit=['estop_file'])
        e1 = d.observe(t=11.0, policy_speed=0.4, actual_speed=0.4)
        d.observe(t=20.0, policy_speed=0.4, actual_speed=0.4,
                  explicit=['estop_file'])
        e2 = d.observe(t=21.0, policy_speed=0.4, actual_speed=0.4)
        self.assertEqual(len(e1), 1)
        self.assertEqual(len(e2), 1)
        self.assertAlmostEqual(e1[0]['t_start'], 10.0)
        self.assertAlmostEqual(e2[0]['t_start'], 20.0)

    def test_mismatch_needs_hold(self):
        '''单拍失配不算接管（防抖）；够 hold 后开段，段结束才产事件。'''
        d = T.TakeoverDetector(hold_s=0.5)
        e1 = d.observe(t=10.0, policy_speed=0.6, actual_speed=0.0)
        self.assertEqual(e1, [])
        e2 = d.observe(t=10.3, policy_speed=0.6, actual_speed=0.0)
        self.assertEqual(e2, [])
        e3 = d.observe(t=10.6, policy_speed=0.6, actual_speed=0.0)
        self.assertEqual(e3, [])        # 够 hold => 开段，但不产事件
        self.assertTrue(d.segment_active)
        e4 = d.observe(t=11.2, policy_speed=0.6, actual_speed=0.6)
        self.assertEqual(len(e4), 1)    # 速度恢复 => 段结束 => 一条事件
        self.assertIn('velocity_mismatch', e4[0]['signals'])
        self.assertEqual(e4[0]['evidence_level'], C.INFERRED)

    def test_mismatch_resets_when_moving_again(self):
        d = T.TakeoverDetector(hold_s=0.5)
        d.observe(t=10.0, policy_speed=0.6, actual_speed=0.0)
        d.observe(t=10.3, policy_speed=0.6, actual_speed=0.6)   # 又动了
        e = d.observe(t=10.9, policy_speed=0.6, actual_speed=0.0)
        self.assertEqual(e, [])   # 计时已重置，重新开始算
        self.assertFalse(d.segment_active)

    def test_flush_closes_open_segment(self):
        '''会话结束必须 flush，否则最后一段永远不落盘。'''
        d = T.TakeoverDetector()
        d.observe(t=10.0, policy_speed=0.4, actual_speed=0.4,
                  explicit=['estop_file'])
        evs = d.flush(t=15.0)
        self.assertEqual(len(evs), 1)
        self.assertAlmostEqual(evs[0]['t_start'], 10.0)
        self.assertAlmostEqual(evs[0]['t_end'], 15.0)
        self.assertFalse(d.segment_active)
        self.assertEqual(d.flush(t=16.0), [])

    def test_zero_duration_segment_not_emitted(self):
        '''零时长段（单拍抖动）不产事件。'''
        d = T.TakeoverDetector(hold_s=0.0)
        d.observe(t=10.0, policy_speed=0.6, actual_speed=0.0)
        evs = d.flush(t=10.0)
        self.assertEqual(evs, [])

    def test_speed_missing_never_infers(self):
        '''物理速度没测到 => 绝不推断接管（不能把缺测当成「没动」）。'''
        d = T.TakeoverDetector(hold_s=0.0)
        e = d.observe(t=10.0, policy_speed=0.6, actual_speed=None)
        self.assertEqual(e, [])

    def test_unknown_signal_rejected(self):
        d = T.TakeoverDetector()
        with self.assertRaises(C.SchemaError):
            d.observe(t=1.0, policy_speed=0.0, actual_speed=0.0,
                      explicit=['made_up'])

    def test_inferred_signal_cannot_come_through_explicit(self):
        '''inferred 级信号不能走显式通道，否则会冒充运行时事实。'''
        d = T.TakeoverDetector()
        with self.assertRaises(C.SchemaError):
            d.observe(t=1.0, policy_speed=0.0, actual_speed=0.0,
                      explicit=['velocity_mismatch'])


class EventTimelineTest(unittest.TestCase):
    '''时间线必须因果有序、不向前看。'''

    def test_rows_sorted_by_t(self):
        tl = T.EventTimeline()
        tl.add_shadow(_shadow(t=103.0))
        tl.add_shadow(_shadow(t=101.0))
        tl.add_shadow(_shadow(t=102.0))
        out = tl.build()
        ts = [r['t'] for r in out['rows']]
        self.assertEqual(ts, sorted(ts))
        self.assertTrue(out['monotonic'])

    def test_event_index_is_first_row_at_or_after(self):
        tl = T.EventTimeline()
        for t in (100.0, 101.0, 102.0):
            tl.add_shadow(_shadow(t=t, obs_t=t))
        tl.add_takeover(C.make_takeover_event(t_start=101.5, t_end=102.0,
                                              signals=['estop_file']))
        out = tl.build()
        self.assertEqual(out['events_with_index'][0]['first_row_at_or_after'], 2)

    def test_event_after_all_rows(self):
        tl = T.EventTimeline()
        tl.add_shadow(_shadow(t=100.0, obs_t=100.0))
        tl.add_takeover(C.make_takeover_event(t_start=999.0, t_end=999.5,
                                              signals=['estop_file']))
        out = tl.build()
        self.assertEqual(out['events_with_index'][0]['first_row_at_or_after'], 1)

    def test_empty_timeline(self):
        out = T.EventTimeline().build()
        self.assertEqual(out['n_rows'], 0)
        self.assertIsNone(out['t_min'])


if __name__ == '__main__':
    unittest.main()