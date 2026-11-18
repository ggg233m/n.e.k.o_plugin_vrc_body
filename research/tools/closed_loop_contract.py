# -*- coding: utf-8 -*-
"""闭环数据契约：shadow policy、人工接管事件、事件时间线、DAgger 合并。

为什么需要这个模块（2026-11-08）
------------------------------
自由探索阶段要闭环，但闭环的数据**现在一个字段都没有**。只读勘察结论：

* shadow policy 记录：全仓 grep -i shadow **0 命中**；
* 人工接管检测：grep -i takeover|human_override **0 命中**；
* DAgger / 纠正数据入口：grep -i dagger 只出现在「还没有 DAgger」的叙述里；
* 人类真实输入通道：**不存在**。OSC 只订阅 VRChat 回传的
  VelocityX/Y/Z / AngularY / Grounded（osc.py:57-58），
  AnyaDance 驱动只上报**我们发出去**的 command_processed（driver_log.py:178）。
  即：**我们看不到人类按了什么**，只能看到「没有人拦时物理速度变成了什么」。

因此本模块把「接管」定义在**可观测信号**上，并显式区分观测等级：

  * observed —— 直接来自一个明确的运行时事实（STOP 文件出现 / autonomy_disarm /
    /input/release / nav_online 报 external_policy_owner）；
  * inferred —— 从物理速度与策略意图的失配**推断**出来，必须单独打标，
    **不得**当作训练真值。

三条硬规则（写进实现，不靠调用方自觉）
--------------------------------------
1. **不伪造标签**：没有真值就写 None + reason_source="unlabeled"。
   本模块**不会**产出任何 brake / obstacle / recovery 的猜测标签。
2. **因果对齐**：时间线行只允许引用 t <= 该行 t 的信息。project_train_row
   会把未来 wp / [mode] / A* 路径 / 特权 nav_state 一律**拒绝写出**（抛 SchemaError），
   而不是静默丢弃。
3. **不覆盖原数据**：DAgger 合并只写**新目录**，且逐行带 source 字段；
   源目录只读打开，任何情况下不重写。

与既有模块的分工
----------------
* driver_log.ActionTimeline —— 「**我们**发了什么」（输入意图 + 发送结果），
  本模块复用它的字段语义，但补上「策略 vs 实际」与「谁在驱动」；
* policy_runner.PolicyRunner —— 产出动作块；本模块不改它的日志，
  只是在 ShadowRecorder 里把同一拍的信息按契约落盘；
* policy_modes.decide_stop —— 停止源唯一真源；本模块只**读**它的 source。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------- 版本与常量

SHADOW_SCHEMA_VERSION = 1
TAKEOVER_SCHEMA_VERSION = 1
DAGGER_SCHEMA_VERSION = 1

# 接管事件的观测等级。observed = 运行时事实；inferred = 从失配推断。
OBSERVED = 'observed'
INFERRED = 'inferred'
EVIDENCE_LEVELS = (OBSERVED, INFERRED)

# 可观测的接管信号（2026-11-08 只读勘察确定，全部有代码出处）。
# 顺序即优先级：显式意图 > 安全动作 > 失配推断。
TAKEOVER_SIGNALS = {
    'estop_file': dict(
        level=OBSERVED,
        note='policy_executor._estop_requested 读到 STOP 文件存在',
        source='research/tools/policy_executor.py:179'),
    'autonomy_disarm': dict(
        level=OBSERVED,
        note='/autonomy/disarm 显式交还控制权',
        source='backend/service.py:1301 def autonomy_disarm（路由在 backend/process.py:560）'),
    'input_release': dict(
        level=OBSERVED,
        note='/input/release 释放控制器输入（交还给人）',
        source='backend/service.py:3813 release_controller_inputs'),
    'external_policy_owner': dict(
        level=OBSERVED,
        note='nav_online 报 drive_enabled=False 且 reason=external_policy_owner',
        source='backend/nav_online.py:2449'),
    'velocity_mismatch': dict(
        level=INFERRED,
        note='策略意图与物理回传速度持续不符 => 推断有人在推/在拦，不是真值',
        source='research/tools/closed_loop_contract.py（本模块的推断，无外部真值）'),
}

# 接管理由：没有真值标签时**一律 None**（用户 2026-11-08 拍板）。
REASON_VALUES = ('brake', 'obstacle', 'recovery')
REASON_UNLABELED = 'unlabeled'

# 训练输入白名单（与 S3 / policy_text 卡 v2 一致）。
# 这些键出现在训练行里即视为泄漏 —— 不是丢弃，是抛错。
FORBIDDEN_TRAIN_KEYS = (
    'mode', '[mode]', 'nav_state', 'privileged_nav_state',
    'path', 'astar_path', 'guide', 'task_card', 'task_prompt',
    'future_wp', 'wp_future',
)


class SchemaError(ValueError):
    '''契约破损。**不静默修复** —— 该抛就抛，由调用方决定降级。'''


# ---------------------------------------------------------------- 数值工具

def _finite(value: Any, default: float = 0.0) -> float:
    '''有限浮点；bool/None/NaN/inf 一律回落到 default。'''
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    v = float(value)
    return v if math.isfinite(v) else default


def _text(value: Any, limit: int = 64) -> str:
    return str(value)[:limit] if isinstance(value, (str, int, float)) else ''


def _vec(values: Any, dim: int) -> list:
    '''定长浮点向量；长度不足补 0、超出截断。'''
    out = [_finite(x) for x in (values or [])][:dim]
    return out + [0.0] * (dim - len(out))

# ---------------------------------------------------------------- shadow 记录

def make_shadow_row(
    *,
    sample_id: str,
    t: float,
    obs_t: float,
    policy_block: Sequence,
    executed_axes: Any,
    executed_source: str,
    velocity: Any,
    executed_axes_unit: Any = None,
    latency_ms: float = 0.0,
    stop: bool = False,
    stop_source: Any = None,
    stale: bool = False,
    world: str = '',
    session: str = '',
    extra: Any = None,
) -> dict:
    '''构造一条 shadow 记录并**当场校验因果性**。

    双轨口径（用户 2026-11-08 拍板）：

      * policy_block  —— 策略想发的 12 步动作块；
      * executed_axes —— 我们**实际发出去**的轴（policy / other / none）；
      * velocity      —— VRChat **物理回传**速度（OSC VelocityX/Z）。

    失配分两种，不许混：

      * policy_vs_velocity  —— 策略想的 vs 实际动的（含人类干预的痕迹）；
      * command_vs_velocity —— 发了但没动（撞墙 / 被拦 / 未定位）。

    executed_source 取值：policy（我们自己发的）/ other（别处发的或被外部接管）
    / none（这一拍没有发任何轴）。**不猜**，由调用方按实际事实给。

    ⚠️ ``executed_axes_unit``（2026-11-08 二修，第二阶段）：
    ``ActionTimeline`` 落盘的是**归一化** OSC 轴（``input_command.forward/strafe``，
    范围约 -1..1），而 ``policy_block`` 是**米/秒**。两者相减得到的「差」是跨单位垃圾，
    既不能当失配也不能当一致性证据。所以：

      * ``'mps'``        —— 与 policy_block 同单位，可算 ``l2``；
      * ``'normalized'`` —— 归一化轴，**不算** l2（记 ``comparable=False``）；
      * ``None``         —— 单位未知，同样不算。

    例外：``commanded_but_still`` 只判「轴非零 + 速度近零」，对两种单位都成立，
    所以无论单位都照算 —— 它不是跨单位相减。
    '''
    if executed_source not in ('policy', 'other', 'none'):
        raise SchemaError('executed_source 必须是 policy/other/none，收到 %r'
                          % (executed_source,))
    block = [_vec(row, 3) for row in (policy_block or [])]
    if len(block) != 12:
        raise SchemaError('policy_block 必须是 12 步，收到 %d 步' % len(block))
    t = _finite(t)
    obs_t = _finite(obs_t)
    if obs_t > t + 1e-6:
        raise SchemaError('obs_t(%.6f) 晚于 t(%.6f)：观测必须不晚于记录时刻'
                          % (obs_t, t))

    first = block[0]
    axes = _vec(executed_axes, 3) if executed_axes is not None else None
    vel = _vec(velocity, 3) if velocity is not None else None
    axes_unit = None if executed_axes_unit is None else _text(executed_axes_unit, 16)
    if axes_unit not in (None, 'mps', 'normalized'):
        raise SchemaError('executed_axes_unit 必须是 mps / normalized / None，收到 %r'
                          % (executed_axes_unit,))

    row = {
        'schema_version': SHADOW_SCHEMA_VERSION,
        'sample_id': _text(sample_id, 96),
        't': t,
        'obs_t': obs_t,
        'world': _text(world, 40),
        'session': _text(session, 40),
        'policy_block': block,
        'policy_first_step': list(first),
        'policy_speed': float(math.hypot(first[0], first[1])),
        'policy_omega': float(first[2]),
        'executed_axes': axes,
        'executed_axes_unit': axes_unit,
        'executed_source': executed_source,
        'velocity': vel,
        'velocity_speed': (float(math.hypot(vel[0], vel[1])) if vel else None),
        'latency_ms': _finite(latency_ms),
        'stop': bool(stop),
        'stop_source': (None if stop_source is None else _text(stop_source, 32)),
        'stale': bool(stale),
    }
    row['mismatch'] = _mismatch(row)
    if extra:
        clash = set(extra) & set(row)
        if clash:
            raise SchemaError('extra 与契约字段重名：%s' % sorted(clash))
        row.update(extra)
    return row


def _mismatch(row: dict) -> dict:
    '''两种失配分开算。**速度缺测时返回 None，不填 0**；**单位不同不算 l2**。

    2026-11-08 二修（第二阶段）：executed_axes 可能来自 ActionTimeline 的归一化 OSC 轴，
    与 policy_block（m/s）不同单位。早期无条件算 l2，会产出「差 0.37」这种跨单位垃圾，
    既不像失配也不像一致。现在按 unit 分流：

      * policy_vs_axes     —— 只在 unit == 'mps' 时给 l2；否则 l2=None + comparable=False；
      * command_vs_velocity —— l2 同样只在同单位时给；
        commanded_but_still（轴非零 + 速度近零）与单位无关，照算。
    '''
    pol = row.get('policy_first_step') or [0.0, 0.0, 0.0]
    axes = row.get('executed_axes')
    vel = row.get('velocity')
    unit = row.get('executed_axes_unit')
    same_unit = (unit == 'mps')
    out = dict(policy_vs_velocity=None, command_vs_velocity=None, policy_vs_axes=None)
    if vel is not None:
        pv = math.hypot(float(pol[0]) - float(vel[0]), float(pol[1]) - float(vel[1]))
        out['policy_vs_velocity'] = dict(
            l2=float(pv),
            policy_speed=float(math.hypot(pol[0], pol[1])),
            actual_speed=float(math.hypot(vel[0], vel[1])),
            dot=float(pol[0] * vel[0] + pol[1] * vel[1]),
            units='mps_vs_mps',
        )
    if axes is not None:
        if same_unit:
            pa = math.hypot(float(pol[0]) - float(axes[0]),
                            float(pol[1]) - float(axes[1]))
            out['policy_vs_axes'] = dict(l2=float(pa), comparable=True,
                                         units='mps_vs_mps')
        else:
            # 跨单位不相减：如实说「不可比」，而不是给一个看起来像数的差。
            out['policy_vs_axes'] = dict(l2=None, comparable=False,
                                         units=('mps_vs_%s' % (unit or 'unknown')),
                                         policy_speed=float(math.hypot(pol[0], pol[1])),
                                         axes_norm=float(math.hypot(axes[0], axes[1])))
        if vel is not None:
            cvs = dict(
                commanded_but_still=bool(
                    math.hypot(axes[0], axes[1]) > 0.1
                    and math.hypot(vel[0], vel[1]) < 0.05),
            )
            if same_unit:
                cvs['l2'] = float(math.hypot(float(axes[0]) - float(vel[0]),
                                             float(axes[1]) - float(vel[1])))
                cvs['comparable'] = True
            else:
                cvs['l2'] = None
                cvs['comparable'] = False
            out['command_vs_velocity'] = cvs
    return out


# ---------------------------------------------------------------- shadow 落盘

class ShadowRecorder:
    '''append-only 落盘。**只写新文件，永不覆盖已有同名文件**。'''

    def __init__(self, path, append: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not append:
            raise SchemaError(
                '%s 已存在。影子记录不得覆盖历史。确需续写请显式传 append=True。'
                % self.path)
        self._fh = self.path.open('a', encoding='utf-8')
        self.n_written = 0

    def write(self, row: dict) -> None:
        if 'schema_version' not in row:
            raise SchemaError('shadow 行缺 schema_version')
        self._fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + chr(10))
        self._fh.flush()
        self.n_written += 1

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

# ---------------------------------------------------------------- 接管事件

def make_takeover_event(
    *,
    t_start: float,
    t_end: Any,
    signals: Iterable,
    before_block: Any = None,
    during_block: Any = None,
    after_block: Any = None,
    before_velocity: Any = None,
    during_velocity: Any = None,
    reason: Any = None,
    reason_source: Any = None,
    session: str = '',
    world: str = '',
) -> dict:
    '''构造一条接管事件。

    **reason 默认 None + reason_source="unlabeled"**（用户 2026-11-08 拍板：
    没有真值标签就写 null，不猜 brake / obstacle / recovery）。
    只有调用方能提供**有出处**的标签时才传 reason，且必须同时传 reason_source。
    '''
    sig = sorted(set(str(s) for s in (signals or [])))
    if not sig:
        raise SchemaError('接管事件必须至少有一个信号；空信号等于凭空造事件')
    unknown = [s for s in sig if s not in TAKEOVER_SIGNALS]
    if unknown:
        raise SchemaError('未知接管信号 %s（可用：%s）'
                          % (unknown, sorted(TAKEOVER_SIGNALS)))
    if reason is not None and reason not in REASON_VALUES:
        raise SchemaError('reason 必须是 %s 或 None，收到 %r' % (REASON_VALUES, reason))
    if reason is not None and not reason_source:
        raise SchemaError('给了 reason 就必须同时给 reason_source（有出处才叫标签）')

    t_start = _finite(t_start)
    t_end = None if t_end is None else _finite(t_end)
    if t_end is not None and t_end < t_start:
        raise SchemaError('t_end(%.6f) 早于 t_start(%.6f)' % (t_end, t_start))

    levels = sorted(set(TAKEOVER_SIGNALS[s]['level'] for s in sig))
    return {
        'schema_version': TAKEOVER_SCHEMA_VERSION,
        't_start': t_start,
        't_end': t_end,
        'duration_s': (None if t_end is None else float(t_end - t_start)),
        'open': t_end is None,
        'signals': sig,
        'evidence_level': (levels[0] if len(levels) == 1 else 'mixed'),
        'signal_sources': {s: TAKEOVER_SIGNALS[s]['source'] for s in sig},
        'reason': reason,
        'reason_source': (REASON_UNLABELED if reason is None
                          else _text(reason_source, 64)),
        'before_block': (None if before_block is None
                         else [_vec(r, 3) for r in before_block]),
        'during_block': (None if during_block is None
                         else [_vec(r, 3) for r in during_block]),
        'after_block': (None if after_block is None
                        else [_vec(r, 3) for r in after_block]),
        'before_velocity': (None if before_velocity is None
                            else _vec(before_velocity, 3)),
        'during_velocity': (None if during_velocity is None
                            else _vec(during_velocity, 3)),
        'session': _text(session, 40),
        'world': _text(world, 40),
    }


def split_takeover_segments(rows: Sequence, gap_s: float = 0.2,
                            min_duration_s: float = 0.0) -> list:
    '''把「接管帧」切成**连续段**。

    两个阈值**不同义，必须分开**（2026-11-08 修：早期误把二者当成一个，
    导致 2 帧连续段（时长 0.1 s）被 gap_s=0.2 判成「太短」而全丢）。

      * gap_s          —— **断段阈值**：相邻两帧间隔 > gap_s 视为新段；
      * min_duration_s —— **丢段阈值**：段时长 < 它才丢弃（默认 0 = 不丢）。

    其余规则：

      * 输入按 t 升序；
      * 段内所有帧共享同一 session（跨场次绝不合段）；
      * 段必须携带段内全部信号的并集。

    返回的是**未标注原因**的段 —— 本函数不产出 reason。
    '''
    if not rows:
        return []
    gap_s = _finite(gap_s, 0.2)
    min_duration_s = max(0.0, _finite(min_duration_s, 0.0))
    ordered = sorted(rows, key=lambda r: (_finite(r.get('t')),
                                          _text(r.get('session'))))
    segments = []
    cur = []
    for r in ordered:
        if not r.get('takeover'):
            if cur:
                segments.append(_close_segment(cur))
                cur = []
            continue
        if cur:
            prev = cur[-1]
            same_session = _text(prev.get('session')) == _text(r.get('session'))
            close_in_time = (_finite(r.get('t')) - _finite(prev.get('t'))) <= gap_s
            if not (same_session and close_in_time):
                segments.append(_close_segment(cur))
                cur = []
        cur.append(r)
    if cur:
        segments.append(_close_segment(cur))
    kept = [s for s in segments if s['duration_s'] >= min_duration_s]
    dropped = len(segments) - len(kept)
    for s in kept:
        s['n_dropped_short'] = dropped
    return kept


def _close_segment(frames: Sequence) -> dict:
    t0 = _finite(frames[0].get('t'))
    t1 = _finite(frames[-1].get('t'))
    sig = set()
    for f in frames:
        sig |= set(str(x) for x in (f.get('signals') or []))
    return {
        't_start': t0,
        't_end': t1,
        'duration_s': float(max(0.0, t1 - t0)),
        'n_frames': len(frames),
        'signals': sorted(sig),
        'session': _text(frames[0].get('session'), 40),
        'world': _text(frames[0].get('world'), 40),
        'reason': None,
        'reason_source': REASON_UNLABELED,
    }

# ---------------------------------------------------------------- 训练行投影

def project_train_row(
    shadow_row: dict,
    *,
    body: Sequence,
    topo: Sequence,
    wp: Sequence = (0.0, 0.0),
    source: str = 'bc',
    world: str = '',
    session: str = '',
) -> dict:
    '''把一条 shadow 记录投影成**可进训练**的行。

    这是「因果对齐不得写未来」的唯一执行点：

      * 出现 FORBIDDEN_TRAIN_KEYS 里的任何键 => **抛错**（不是丢字段）；
      * wp 必须恒 0（因果口径）=> 非零抛错；
      * 动作标签只取 policy_block（策略侧），不取执行侧 —— 否则会用
        「被人类改过的动作」当 BC 真值；
      * source 记录这行从哪来（bc / takeover / human_correction）。
    '''
    leaked = [k for k in FORBIDDEN_TRAIN_KEYS if k in shadow_row]
    if leaked:
        raise SchemaError(
            '训练行含禁止字段 %s：模型输入不得包含 [mode] / A* / 任务卡 / '
            '未来 wp / 特权 nav_state' % leaked)
    if any(abs(_finite(x)) > 1e-9 for x in (wp or ())):
        raise SchemaError('wp 非零（%r）：因果口径要求 wp 恒 0，否则属于未来信息泄漏'
                          % (list(wp),))
    block = shadow_row.get('policy_block')
    if not block or len(block) != 12:
        raise SchemaError('训练行需要 12 步 policy_block')
    return {
        'schema_version': DAGGER_SCHEMA_VERSION,
        'source': _text(source, 32),
        'sample_id': _text(shadow_row.get('sample_id'), 96),
        't': _finite(shadow_row.get('t')),
        'world': _text(world or shadow_row.get('world'), 40),
        'session': _text(session or shadow_row.get('session'), 40),
        'act': [[float(r[0]), float(r[1])] for r in block],
        'wp': [0.0, 0.0],
        'topo': _vec(topo, 3),
        'body': _vec(body, 2),
    }


# ---------------------------------------------------------------- DAgger 合并

def merge_dagger(
    bc_path,
    corrected_path,
    out_dir,
    *,
    allow_existing: bool = False,
) -> dict:
    '''把原始 BC 行与人工纠正段合并成一份新数据。**源文件只读，绝不重写**。

    三条纪律：

      1. 输出必须是**新目录**；out_dir 已存在且非空时抛错（除非 allow_existing）；
      2. 每行保留 source（bc / human_correction）与 world/session，
         下游按 world/session 做 held-out 切分即可，不需要重新对齐；
      3. 同 (source, sample_id) 重复时**保留后者并计数**，不静默去重。
    '''
    bc = _read_jsonl(Path(bc_path))
    corr = _read_jsonl(Path(corrected_path))
    if not bc and not corr:
        raise SchemaError('BC 与纠正段都为空，拒绝产出空数据集')

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not allow_existing:
        raise SchemaError('%s 已存在且非空。DAgger 合并只写新目录，'
                          '不覆盖已有数据（除非 allow_existing=True）' % out)
    out.mkdir(parents=True, exist_ok=True)

    merged = {}
    n_dup = 0
    pairs = ([(r, 'bc') for r in bc] + [(r, 'human_correction') for r in corr])
    for row, src in pairs:
        key = (src, _text(row.get('sample_id'), 96))
        if key in merged:
            n_dup += 1
        rec = dict(row)
        rec['source'] = src
        merged[key] = rec

    lines = [json.dumps(v, ensure_ascii=False, allow_nan=False)
             for _, v in sorted(merged.items())]
    (out / 'dagger.jsonl').write_text(chr(10).join(lines) + chr(10), encoding='utf-8')

    ws = {}
    for v in merged.values():
        k = (_text(v.get('world'), 40), _text(v.get('session'), 40))
        ws[k] = ws.get(k, 0) + 1
    summary = {
        'schema_version': DAGGER_SCHEMA_VERSION,
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'sources': {
            'bc': dict(path=str(bc_path), n_rows=len(bc)),
            'human_correction': dict(path=str(corrected_path), n_rows=len(corr)),
        },
        'out_path': str(out / 'dagger.jsonl'),
        'n_rows': len(merged),
        'n_duplicate_overwritten': n_dup,
        'by_source': {
            'bc': sum(1 for v in merged.values() if v['source'] == 'bc'),
            'human_correction': sum(1 for v in merged.values()
                                    if v['source'] == 'human_correction'),
        },
        'world_session_dist': {'%s|%s' % k: n for k, n in sorted(ws.items())},
        'note': '源文件只读；本文件是新目录下的新产物，未改动任何原始 BC 数据',
    }
    (out / 'dagger_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    return summary


def _read_jsonl(path: Path) -> list:
    '''读 jsonl；坏行**直接抛错**（数据契约破损不能被静默跳过）。'''
    if not path.exists():
        raise SchemaError('文件不存在：%s' % path)
    out = []
    with path.open(encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SchemaError('%s:%d 不是合法 JSON：%s' % (path, i, exc)) from exc
    return out