# -*- coding: utf-8 -*-
"""离线 replay fixture：三路最小 JSONL，用来验证 ingest 的时间线因果并入。

为什么需要它（2026-11-08 第二阶段）
----------------------------------
第一阶段 ``--timeline`` 只是被接收、从未被读取。修好之后必须证明：

  1. shadow 输出**确实带** ``executed_axes`` / ``executed_source`` / ``velocity``；
  2. 时间戳**乱序**输入时仍按 ``t`` 正确对齐；
  3. **未来记录不能泄漏**到当前行（这是因果性的核心）；
  4. 缺某一路时 **fail-closed**，并在 summary 里有明确 ``missing``；
  5. 单位不同（归一化轴 vs m/s）时**不算跨单位 l2**。

设计原则
--------
* 三路 JSONL 全部在 ``tempfile.TemporaryDirectory()`` 里现造，**不落盘到仓库**；
* 时间用**同一个小数域**（不混 monotonic / perf_counter），这样测试只校验
  「按 t 对齐」这条逻辑本身，不掺时钟域问题；时钟域差异单列一条测试；
* fixture 里的数值都取**容易肉眼验算**的：t = 0.0 / 1.0 / 2.0 / 3.0。
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import closed_loop_ingest as ING  # noqa: E402


def _write(path: Path, rows) -> Path:
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + chr(10)
                            for r in rows), encoding='utf-8')
    return path


def _policy_rows(ts=(0.0, 1.0, 2.0, 3.0), speed=0.4):
    '''policy_live 的最小行：只需 obs_t + 12 步 block。'''
    out = []
    for t in ts:
        out.append(dict(
            obs_t=float(t),
            block=[[speed, speed, 0.0]] * 12,
            latency_ms=10.0,
            stop=False,
            gated=False,
            stale=False,
        ))
    return out


def _timeline_rows(ts=(0.0, 1.0, 2.0, 3.0), fwd=0.5, strafe=0.25,
                   source='policy_head', send_result='sent'):
    '''action_timeline 的最小行（driver_log.ActionTimeline._emit 的落盘形状）。'''
    out = []
    for t in ts:
        out.append(dict(
            monotonic_time=float(t),
            input_command=dict(forward=float(fwd), strafe=float(strafe),
                               source=source),
            actual_send_result=send_result,
            turn_intent=dict(yaw_delta=0.0, source=source),
        ))
    return out


def build(tmp: Path, *, policy=True, timeline=True, velocity=True,
          policy_ts=(0.0, 1.0, 2.0, 3.0),
          timeline_ts=(0.0, 1.0, 2.0, 3.0),
          send_result='sent',
          velocity_value=(0.35, 0.05, 0.0)) -> dict:
    '''造三路文件，返回路径字典（缺的那路给 None）。'''
    out = dict(policy_log=None, timeline=None, velocity=None)
    if policy:
        out['policy_log'] = _write(tmp / 'policy_live.jsonl',
                                   _policy_rows(policy_ts))
    if timeline:
        out['timeline'] = _write(tmp / 'action_timeline.jsonl',
                                 _timeline_rows(timeline_ts,
                                                send_result=send_result))
    if velocity:
        rows = [dict(t=float(t), vx=velocity_value[0], vz=velocity_value[1],
                     vy=velocity_value[2]) for t in policy_ts]
        out['velocity'] = _write(tmp / 'osc_velocity.jsonl', rows)
    return out

def velocity_rows(path) -> list:
    '''读 velocity JSONL（t / vx / vz / vy）—— 供 ingest 调用方合并。'''
    if path is None:
        return []
    out = []
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = r.get('t')
            if not isinstance(t, (int, float)):
                continue
            out.append(dict(t=float(t),
                            vec=[float(r.get('vx') or 0.0),
                                 float(r.get('vz') or 0.0),
                                 float(r.get('vy') or 0.0)]))
    out.sort(key=lambda x: x['t'])
    return out


def _read_jsonl(path) -> list:
    out = []
    if path is None or not Path(path).exists():
        return out
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def run_replay(tmp: Path, **kw):
    '''造 fixture + 跑 ingest + 读回 shadow/takeover/summary。

    返回 (paths, summary, shadow_rows, takeover_rows)。
    '''
    paths = build(tmp, **kw)
    out_dir = tmp / 'out'
    rep = ING.ingest(paths['policy_log'], paths['timeline'], False,
                     out_dir, session='fixture', world='wrld_fixture',
                     velocity=paths['velocity'])
    shadow = _read_jsonl(out_dir / 'shadow.jsonl')
    takeover = _read_jsonl(out_dir / 'takeover.jsonl')
    return paths, rep, shadow, takeover