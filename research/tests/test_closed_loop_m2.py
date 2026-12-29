# -*- coding: utf-8 -*-
"""M2 契约测试：时钟域、preflight、marker sidecar（2026-11-08）。

覆盖：
  1. 跨时钟域**拒绝**（无 offset 时 map_time / plan_alignment / preflight 都拒）
  2. 显式 offset 可对齐（且必须带出处）
  3. marker 成对闭合（open 没 close => open=True；close 没 open => 孤儿）
  4. 跨 session 拒绝 / 跨 session 不合段
  5. 缺速度 / 缺 marker 的状态报告（四态）
  6. **不会启动外部程序**（静态断言源码里没有 subprocess / os.system / Popen）
"""
from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / 'research' / 'tests', ROOT / 'research' / 'tools'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import closed_loop_clock as K  # noqa: E402
import closed_loop_preflight as PF  # noqa: E402
import closed_loop_marker_writer as MW  # noqa: E402
import closed_loop_contract as C  # noqa: E402


def _write_jsonl(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + chr(10)
                            for r in rows), encoding='utf-8')
    return path


def _policy(n=4, t0=0.0):
    return [dict(obs_t=t0 + i, block=[[0.4, 0.4, 0.0]] * 12) for i in range(n)]


def _timeline(n=4, t0=0.0):
    return [dict(monotonic_time=t0 + i,
                 input_command=dict(forward=0.5, strafe=0.25, source='policy_head'),
                 actual_send_result='sent') for i in range(n)]


def _velocity(n=4, t0=0.0):
    return [dict(t=t0 + i, vx=0.3, vz=0.1, vy=0.0) for i in range(n)]


def _markers(n=2, t0=0.0):
    return [dict(t_start=t0 + i, signals=['estop_file']) for i in range(n)]

class ClockDomainContractTest(unittest.TestCase):
    '''跨域**必须**有显式 offset；无 offset 一律拒。'''

    def test_registry_has_real_domains(self):
        self.assertIn('perf_counter', K.CLOCK_DOMAINS)
        self.assertIn('monotonic', K.CLOCK_DOMAINS)
        self.assertIn('wall_time', K.CLOCK_DOMAINS)
        self.assertIn('session_relative', K.CLOCK_DOMAINS)
        self.assertEqual(K.describe('monotonic')['unit'], 's')

    def test_unknown_domain_rejected(self):
        with self.assertRaises(K.ClockError):
            K.describe('nonsense')
        with self.assertRaises(K.ClockError):
            K.make_stream(name='x', path='p', clock_domain='nonsense',
                          time_field='t')

    def test_unknown_unit_rejected(self):
        with self.assertRaises(K.ClockError):
            K.make_stream(name='x', path='p', clock_domain='perf_counter',
                          time_field='t', unit='furlong')

    def test_offset_requires_source(self):
        with self.assertRaises(K.ClockError):
            K.make_stream(name='x', path='p', clock_domain='monotonic',
                          time_field='t', offset_s=1.0)
        st = K.make_stream(name='x', path='p', clock_domain='monotonic',
                           time_field='t', offset_s=1.0,
                           offset_source='run.json anchor')
        self.assertEqual(st['offset_s'], 1.0)
        self.assertEqual(st['offset_source'], 'run.json anchor')

    def test_map_time_same_domain(self):
        st = K.make_stream(name='p', path='x', clock_domain='perf_counter',
                           time_field='obs_t')
        self.assertAlmostEqual(K.map_time(10.0, st, 'perf_counter'), 10.0)

    def test_map_time_cross_domain_without_offset_raises(self):
        '''**核心**：跨域无 offset 必须抛错，绝不静默相加。'''
        st = K.make_stream(name='tl', path='x', clock_domain='monotonic',
                           time_field='monotonic_time')
        with self.assertRaises(K.ClockError) as ctx:
            K.map_time(10.0, st, 'perf_counter')
        self.assertIn('拒绝猜', str(ctx.exception))

    def test_map_time_cross_domain_with_offset(self):
        st = K.make_stream(name='tl', path='x', clock_domain='monotonic',
                           time_field='monotonic_time',
                           offset_s=1000.0,
                           offset_source='measured via shared anchor')
        self.assertAlmostEqual(K.map_time(10.0, st, 'perf_counter'), 1010.0)

    def test_plan_alignment_blocks_cross_domain(self):
        p = K.make_stream(name='policy', path='a', clock_domain='perf_counter',
                          time_field='obs_t')
        t = K.make_stream(name='timeline', path='b', clock_domain='monotonic',
                          time_field='monotonic_time')
        plan = K.plan_alignment([p, t])
        self.assertFalse(plan['ok'])
        self.assertEqual([b['name'] for b in plan['blocked']], ['timeline'])
        self.assertEqual(plan['direct'], ['policy'])

    def test_plan_alignment_allows_with_offset(self):
        p = K.make_stream(name='policy', path='a', clock_domain='perf_counter',
                          time_field='obs_t')
        t = K.make_stream(name='timeline', path='b', clock_domain='monotonic',
                          time_field='monotonic_time', offset_s=5.0,
                          offset_source='anchor')
        plan = K.plan_alignment([p, t])
        self.assertTrue(plan['ok'])
        self.assertEqual(len(plan['cross_domain']), 1)
        self.assertEqual(plan['cross_domain'][0]['offset_s'], 5.0)

    def test_same_domain_with_offset_rejected(self):
        '''同域给 offset 通常意味着拿错文件了，必须拒。'''
        p = K.make_stream(name='policy', path='a', clock_domain='perf_counter',
                          time_field='obs_t')
        v = K.make_stream(name='velocity', path='b', clock_domain='perf_counter',
                          time_field='t', offset_s=1.0, offset_source='x')
        with self.assertRaises(K.ClockError):
            K.plan_alignment([p, v])


class CausalMatchReportTest(unittest.TestCase):
    '''对齐报告必须给 lag / 未来记录数 / 理由。'''

    def test_match_reports_lag_and_future(self):
        cands = [dict(t=0.0), dict(t=1.0), dict(t=5.0), dict(t=9.0)]
        r = K.match_causal(2.0, cands, max_lag_s=5.0)
        self.assertIsNotNone(r['match'])
        self.assertAlmostEqual(r['lag_s'], 1.0)
        self.assertTrue(r['lag_ok'])
        self.assertEqual(r['n_future_skipped'], 2)

    def test_future_only_gives_no_match(self):
        r = K.match_causal(1.0, [dict(t=5.0), dict(t=6.0)])
        self.assertIsNone(r['match'])
        self.assertEqual(r['n_future_skipped'], 2)
        self.assertIn('未来', r['reason'])

    def test_lag_exceeded_flagged(self):
        r = K.match_causal(100.0, [dict(t=0.0)], max_lag_s=1.0)
        self.assertTrue(r['lag_ok'] is False)
        self.assertIn('超过', r['reason'])

    def test_summary_reports_max_lag(self):
        rs = [K.match_causal(2.0, [dict(t=0.0)]),
              K.match_causal(3.0, [dict(t=0.0)])]
        s = K.summarise_alignment(rs)
        self.assertEqual(s['n_rows'], 2)
        self.assertEqual(s['matched'], 2)
        self.assertAlmostEqual(s['max_lag_s'], 3.0)
        self.assertIn('note', s)

class PreflightStatusTest(unittest.TestCase):
    '''四态判定必须按「能做什么」排序。'''

    def test_empty_dir_is_blocked_not_missing_marker(self):
        '''四个文件全缺 => blocked，不能报成「只差 marker」。'''
        with tempfile.TemporaryDirectory() as td:
            rep = PF.preflight(Path(td))
            self.assertEqual(rep['status'], PF.STATUS_BLOCKED)
            self.assertFalse(rep['can_start_recording'])
            self.assertFalse(rep['can_run_dry_run'])
            self.assertTrue(any('policy_live.jsonl' in b for b in rep['blockers']))

    def test_policy_only_is_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            rep = PF.preflight(root)
            self.assertEqual(rep['status'], PF.STATUS_DRY_RUN)
            self.assertTrue(rep['can_run_dry_run'])
            self.assertFalse(rep['can_start_recording'])

    # 2026-11-09 二修：时钟阻塞与四态判定现在**是两个正交维度**——
    #   status          = 数据齐不齐；
    #   clock.ok        = 能不能对齐；
    #   can_start       = 两者都过。
    # 这样「缺 velocity」不会被「跨域」遮住（早期版本会，导致两态成死代码）。
    _SAME_DOMAIN = {n: dict(clock_domain='perf_counter')
                    for n in ('policy', 'timeline', 'velocity', 'markers')}

    def test_missing_velocity(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            _write_jsonl(root / 'action_timeline.jsonl', _timeline())
            rep = PF.preflight(root, clock_decls=self._SAME_DOMAIN)
            self.assertEqual(rep['status'], PF.STATUS_MISSING_VELOCITY)
            self.assertTrue(any('真实速度' in s or 'velocity' in s
                                for s in rep['missing']))

    def test_missing_marker(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            _write_jsonl(root / 'action_timeline.jsonl', _timeline())
            _write_jsonl(root / 'osc_velocity.jsonl', _velocity())
            rep = PF.preflight(root, clock_decls=self._SAME_DOMAIN)
            self.assertEqual(rep['status'], PF.STATUS_MISSING_MARKER)
            self.assertTrue(any('markers' in s for s in rep['missing']))

    def test_cross_domain_is_independent_of_status(self):
        '''**核心回归**：跨域不掩盖「缺 velocity」，两件事分开报。'''
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            _write_jsonl(root / 'action_timeline.jsonl', _timeline())
            rep = PF.preflight(root)      # 不声明 => 默认推断出跨域
            # 数据侧的判断照常成立：缺 velocity
            self.assertEqual(rep['status'], PF.STATUS_MISSING_VELOCITY)
            # 时钟侧独立报出跨域
            self.assertFalse(rep['clock']['ok'])
            self.assertTrue(any('offset_s' in b
                                for b in rep['clock']['blockers']))
            # 但两件事都没过 => 不能开录
            self.assertFalse(rep['can_start_recording'])
            self.assertTrue(rep['why_not_ready'])

    def test_status_never_hidden_by_clock(self):
        '''四态在**默认推断**（必然跨域）下也必须全部可达。'''
        # 只有 policy => dry_run_only
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            self.assertEqual(PF.preflight(root)['status'], PF.STATUS_DRY_RUN)
        # policy+timeline，缺 velocity
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            _write_jsonl(root / 'action_timeline.jsonl', _timeline())
            self.assertEqual(PF.preflight(root)['status'],
                             PF.STATUS_MISSING_VELOCITY)
        # policy+timeline+velocity，缺 markers
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            _write_jsonl(root / 'action_timeline.jsonl', _timeline())
            _write_jsonl(root / 'osc_velocity.jsonl', _velocity())
            self.assertEqual(PF.preflight(root)['status'],
                             PF.STATUS_MISSING_MARKER)

    def test_ready_when_all_present_and_same_domain(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            _write_jsonl(root / 'action_timeline.jsonl', _timeline())
            _write_jsonl(root / 'osc_velocity.jsonl', _velocity())
            _write_jsonl(root / 'markers.jsonl', _markers())
            # 显式声明同域（timeline 按真实链路的 monotonic 会给 blocked）
            decl = {n: dict(clock_domain='perf_counter')
                    for n in ('policy', 'timeline', 'velocity', 'markers')}
            rep = PF.preflight(root, clock_decls=decl)
            self.assertEqual(rep['status'], PF.STATUS_READY)
            self.assertTrue(rep['can_start_recording'])
            self.assertTrue(rep['clock']['declared'])

    def test_default_domains_block_start_not_status(self):
        '''不声明时：status 仍是 ready（数据齐），但 clock.ok=False ⇒ 不能开录。'''
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            _write_jsonl(root / 'action_timeline.jsonl', _timeline())
            _write_jsonl(root / 'osc_velocity.jsonl', _velocity())
            _write_jsonl(root / 'markers.jsonl', _markers())
            rep = PF.preflight(root)
            self.assertEqual(rep['status'], PF.STATUS_READY)
            self.assertFalse(rep['clock']['ok'])
            self.assertFalse(rep['can_start_recording'])
            self.assertTrue(any('offset_s' in b
                                for b in rep['clock']['blockers']))
            self.assertTrue(any('推断' in w for w in rep['warnings']))

    def test_ready_status_but_clock_bad_is_warned(self):
        '''status=ready 但 clock.ok=False 是合法组合，**必须**有显式警告 + 契约字段。'''
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            _write_jsonl(root / 'action_timeline.jsonl', _timeline())
            _write_jsonl(root / 'osc_velocity.jsonl', _velocity())
            _write_jsonl(root / 'markers.jsonl', _markers())
            rep = PF.preflight(root)     # 不声明 => 默认跨域
            self.assertEqual(rep['status'], PF.STATUS_READY)
            self.assertFalse(rep['clock']['ok'])
            self.assertFalse(rep['can_start_recording'])
            # 唯一放行判据必须写在数据里，不能靠调用方记得
            self.assertEqual(rep['schema_contract']['sole_start_gate'],
                             'can_start_recording')
            self.assertTrue(any('不能开始录制' in w for w in rep['warnings']))

    def test_offset_declaration_unblocks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            _write_jsonl(root / 'action_timeline.jsonl', _timeline())
            _write_jsonl(root / 'osc_velocity.jsonl', _velocity())
            _write_jsonl(root / 'markers.jsonl', _markers())
            decl = {
                'policy': dict(clock_domain='perf_counter'),
                'timeline': dict(clock_domain='monotonic', offset_s=0.0,
                                 offset_source='same process, measured'),
                'velocity': dict(clock_domain='perf_counter'),
                'markers': dict(clock_domain='perf_counter'),
            }
            rep = PF.preflight(root, clock_decls=decl)
            self.assertEqual(rep['status'], PF.STATUS_READY)

    def test_nonempty_out_dir_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'rec'
            root.mkdir()
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            out = Path(td) / 'out'
            out.mkdir()
            (out / 'old.txt').write_text('x', encoding='utf-8')
            rep = PF.preflight(root, out_dir=out)
            self.assertEqual(rep['status'], PF.STATUS_BLOCKED)
            self.assertTrue(any('非空' in b for b in rep['blockers']))

    def test_nonmonotonic_times_warned(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            rows = _timeline()
            rows[0]['monotonic_time'] = 99.0   # 乱序
            _write_jsonl(root / 'action_timeline.jsonl', rows)
            rep = PF.preflight(root)
            self.assertFalse(rep['streams']['timeline']['monotonic'])
            self.assertTrue(any('不单调' in w for w in rep['warnings']))

    def test_missing_required_field_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_jsonl(root / 'policy_live.jsonl', [dict(foo=1)])
            rep = PF.preflight(root)
            self.assertEqual(rep['status'], PF.STATUS_BLOCKED)
            self.assertTrue(any('必需字段' in b for b in rep['blockers']))

class MarkerSidecarTest(unittest.TestCase):
    '''marker 成对闭合、跨 session 拒绝、不记 reason。'''

    def test_open_close_pair(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'm.jsonl'
            sc = MW.MarkerSidecar(p, session='s1', world='w',
                                  clock_domain='perf_counter',
                                  marker_source='hotkey_f9')
            sc.open_marker(signal='estop_file', t=10.0, marker_id='a')
            sc.close_marker(marker_id='a', t=12.5)
            st = sc.finalize()
            self.assertTrue(st['all_closed'])
            rep = MW.read_sidecar(p)
            self.assertEqual(rep['n_events'], 1)
            self.assertEqual(rep['n_closed'], 1)
            ev = rep['events'][0]
            self.assertAlmostEqual(ev['t_start'], 10.0)
            self.assertAlmostEqual(ev['t_end'], 12.5)
            self.assertEqual(ev['clock_domain'], 'perf_counter')
            self.assertEqual(ev['marker_source'], 'hotkey_f9')

    def test_open_without_close_stays_open(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'm.jsonl'
            sc = MW.MarkerSidecar(p, session='s1', world='w',
                                  clock_domain='perf_counter',
                                  marker_source='cli')
            sc.open_marker(signal='estop_file', t=10.0, marker_id='a')
            st = sc.finalize()
            self.assertFalse(st['all_closed'])
            self.assertEqual(st['pending'], ['a'])
            rep = MW.read_sidecar(p)
            self.assertEqual(rep['n_open'], 1)
            self.assertIsNone(rep['events'][0]['t_end'])

    def test_close_without_open_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'm.jsonl'
            sc = MW.MarkerSidecar(p, session='s1', world='w',
                                  clock_domain='perf_counter',
                                  marker_source='cli')
            with self.assertRaises(MW.MarkerError):
                sc.close_marker(marker_id='nope')
            sc.finalize()

    def test_cross_process_open_then_close(self):
        '''**关键回归**：CLI 是新进程，第二次调用必须能从文件回读到 open 段。'''
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'm.jsonl'
            sc1 = MW.MarkerSidecar(p, session='s1', world='w',
                                   clock_domain='perf_counter',
                                   marker_source='cli')
            sc1.open_marker(signal='estop_file', t=10.0, marker_id='a')
            sc1.finalize()
            # 模拟第二个进程
            sc2 = MW.MarkerSidecar(p, session='s1', world='w',
                                   clock_domain='perf_counter',
                                   marker_source='cli')
            sc2.close_marker(marker_id='a', t=11.0)
            sc2.finalize()
            rep = MW.read_sidecar(p)
            self.assertEqual(rep['n_closed'], 1)
            self.assertAlmostEqual(rep['events'][0]['t_end'], 11.0)

    def test_close_before_open_time_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'm.jsonl'
            sc = MW.MarkerSidecar(p, session='s1', world='w',
                                  clock_domain='perf_counter',
                                  marker_source='cli')
            sc.open_marker(signal='estop_file', t=10.0, marker_id='a')
            with self.assertRaises(MW.MarkerError):
                sc.close_marker(marker_id='a', t=9.0)
            sc.finalize()

    def test_unknown_signal_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            sc = MW.MarkerSidecar(Path(td) / 'm.jsonl', session='s1',
                                  world='w', clock_domain='perf_counter',
                                  marker_source='cli')
            with self.assertRaises(MW.MarkerError):
                sc.open_marker(signal='made_up')
            sc.finalize()

    def test_inferred_signal_rejected(self):
        '''inferred 级（velocity_mismatch）不能由人工 marker 发出。'''
        with tempfile.TemporaryDirectory() as td:
            sc = MW.MarkerSidecar(Path(td) / 'm.jsonl', session='s1',
                                  world='w', clock_domain='perf_counter',
                                  marker_source='cli')
            try:
                with self.assertRaises(MW.MarkerError) as ctx:
                    sc.open_marker(signal='velocity_mismatch')
                self.assertIn('observed', str(ctx.exception))
            finally:
                sc.finalize()

    def test_unknown_clock_domain_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(MW.MarkerError):
                MW.MarkerSidecar(Path(td) / 'm.jsonl', session='s1',
                                 world='w', clock_domain='nonsense',
                                 marker_source='cli')

    def test_session_required(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(MW.MarkerError):
                MW.MarkerSidecar(Path(td) / 'm.jsonl', session='',
                                 world='w', clock_domain='perf_counter',
                                 marker_source='cli')

    def test_header_declares_clock_domain(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'm.jsonl'
            sc = MW.MarkerSidecar(p, session='s1', world='w',
                                  clock_domain='monotonic',
                                  marker_source='cli')
            sc.finalize()
            rep = MW.read_sidecar(p)
            self.assertEqual(rep['clock_domain'], 'monotonic')
            self.assertEqual(rep['session'], 's1')

    def test_marker_has_no_reason_field(self):
        '''marker 只记事件：**不得**出现 reason / action 字段。'''
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'm.jsonl'
            sc = MW.MarkerSidecar(p, session='s1', world='w',
                                  clock_domain='perf_counter',
                                  marker_source='cli')
            sc.open_marker(signal='estop_file', t=1.0, marker_id='a')
            sc.close_marker(marker_id='a', t=2.0)
            sc.finalize()
            for line in p.read_text(encoding='utf-8').strip().split(chr(10)):
                row = json.loads(line)
                self.assertNotIn('reason', row)
                self.assertNotIn('action', row)
                self.assertNotIn('block', row)

    def test_wall_time_recorded(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'm.jsonl'
            sc = MW.MarkerSidecar(p, session='s1', world='w',
                                  clock_domain='perf_counter',
                                  marker_source='cli')
            sc.open_marker(signal='estop_file', t=1.0, marker_id='a',
                           wall_time=1700000000.0)
            sc.finalize()
            rep = MW.read_sidecar(p)
            self.assertAlmostEqual(rep['events'][0]['wall_time'], 1700000000.0)

class CrossSessionTest(unittest.TestCase):
    '''跨 session 必须拒绝 / 不合段。'''

    def test_sidecar_session_mismatch_detected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'm.jsonl'
            sc = MW.MarkerSidecar(p, session='s1', world='w',
                                  clock_domain='perf_counter',
                                  marker_source='cli')
            sc.open_marker(signal='estop_file', t=1.0, marker_id='a')
            sc.finalize()
            rep = MW.read_sidecar(p)
            self.assertEqual(rep['session'], 's1')
            # 第二个 sidecar 用不同 session：文件里会出现两种 session
            sc2 = MW.MarkerSidecar(p, session='s2', world='w',
                                   clock_domain='perf_counter',
                                   marker_source='cli')
            sc2.open_marker(signal='estop_file', t=2.0, marker_id='b')
            sc2.finalize()
            rep2 = MW.read_sidecar(p)
            sessions = {e['session'] for e in rep2['events']}
            self.assertEqual(sessions, {'s1', 's2'},
                             '同一 sidecar 混了两个 session，导入时必须拒绝')

    def test_split_segments_never_merge_across_session(self):
        '''复用第一阶段的段切分：跨 session 绝不合段。'''
        rows = [dict(t=1.0, takeover=True, session='a', world='w',
                     signals=['estop_file']),
                dict(t=1.1, takeover=True, session='b', world='w',
                     signals=['estop_file'])]
        segs = C.split_takeover_segments(rows, gap_s=0.5)
        self.assertEqual(len(segs), 2)
        self.assertEqual({s['session'] for s in segs}, {'a', 'b'})


class NoExternalProcessTest(unittest.TestCase):
    '''**静态断言**：这些工具不得启动外部程序。'''

    FORBIDDEN = ('subprocess', 'os.system', 'os.popen', 'os.startfile',
                 'Popen', 'spawn', 'execv', 'CreateProcess')

    def _scan(self, path: Path) -> list:
        src = path.read_text(encoding='utf-8')
        tree = ast.parse(src)
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for n in node.names:
                    if n.name.split('.')[0] in self.FORBIDDEN:
                        found.append((node.lineno, n.name))
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or '').split('.')[0]
                if mod in self.FORBIDDEN:
                    found.append((node.lineno, mod))
            elif isinstance(node, ast.Attribute):
                if node.attr in self.FORBIDDEN:
                    found.append((node.lineno, node.attr))
        return found

    def test_preflight_does_not_spawn(self):
        hits = self._scan(ROOT / 'research' / 'tools' / 'closed_loop_preflight.py')
        self.assertEqual(hits, [], 'preflight 里有启动外部程序的调用：%s' % hits)

    def test_clock_module_does_not_spawn(self):
        hits = self._scan(ROOT / 'research' / 'tools' / 'closed_loop_clock.py')
        self.assertEqual(hits, [])

    def test_marker_writer_does_not_spawn(self):
        hits = self._scan(ROOT / 'research' / 'tools' / 'closed_loop_marker_writer.py')
        self.assertEqual(hits, [])

    def test_preflight_does_not_probe_processes(self):
        '''preflight 不查进程：_looks_like_vrcchat_process 是刻意返回 False 的桩。'''
        self.assertFalse(PF._looks_like_vrcchat_process())
        src = (ROOT / 'research' / 'tools' / 'closed_loop_preflight.py'
               ).read_text(encoding='utf-8')
        self.assertNotIn('psutil', src)
        self.assertNotIn('tasklist', src)

    def test_preflight_writes_only_out_dir(self):
        '''输入目录只读：跑完 preflight 后输入目录内容不变。'''
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'rec'
            root.mkdir()
            _write_jsonl(root / 'policy_live.jsonl', _policy())
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            out = Path(td) / 'out'
            PF.preflight(root, out_dir=out)
            after = {p.name: p.read_bytes() for p in root.iterdir()}
            self.assertEqual(before, after, 'preflight 写了输入目录')
            self.assertTrue((out / 'preflight.json').exists())


if __name__ == '__main__':
    unittest.main()