# -*- coding: utf-8 -*-
"""ShadowTap 的可选接线探针：**不修改受保护文件**的旁路挂载器。

为什么这么做（2026-11-08 第二阶段需求 3）
----------------------------------------
``PolicyHead`` / ``PolicyRunner`` 属于受保护文件（``backend/`` 与 ``research/tools``
里的生产链路），本轮**不改它们**。做法是：

  * 用 ``PolicyHead`` 已公开的 ``runner`` 属性拿到 ``PolicyRunner``；
  * 只**读**它的 ``on_block`` 引用，包一层 ``_ChainedOnBlock`` 再写回；
  * 包装器的语义是「先调原来的，再调我们的」，且**任何异常都吞掉** —— 因此即使
    我们这层有 bug，控制环也照旧；
  * ``uninstall()`` 把原引用还原，可逐位回到未挂载状态。

为什么这是安全的
----------------
1. **不改默认行为**：不挂载时 ``PolicyRunner`` 逐位不变；挂载后原 ``on_block``
   **仍然先被调用**，返回值/副作用与不挂载时一致（我们只在它之后做记录）。
2. **不发轴**：``ShadowTap`` 只往 jsonl 写行，不碰 ``send_axes`` / ``send_turn``。
3. **不改安全门**：不碰 ``SafetyGate``、``PolicyExecutor.submit``、``decide_stop``。
4. **可撤销**：``uninstall()`` 还原原引用；测试里断言挂载前/后/卸载后三者相等。

用法::

    from closed_loop_tap_probe import install_shadow_tap
    probe = install_shadow_tap(policy_head, log_dir='.venv_xpu/runs/x',
                               session='s1', world='wrld_a')
    ...
    probe.uninstall()
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import closed_loop_contract as C  # noqa: E402
import closed_loop_tap as T  # noqa: E402


class _ChainedOnBlock:
    '''把「原有的 on_block」与「我们的 tap」串起来。

    **调用顺序固定**：先原回调，再 tap。原回调抛错则**照原样抛**（保持原行为），
    tap 抛错则吞掉（观测不能打断控制环）。
    '''

    def __init__(self, original, tap) -> None:
        self.original = original
        self.tap = tap
        self.n_calls = 0
        self.n_original_errors = 0
        self.n_tap_errors = 0

    def __call__(self, block, obs_t, meta) -> None:
        self.n_calls += 1
        if self.original is not None:
            try:
                self.original(block, obs_t, meta)
            except Exception:
                # 原回调的行为必须逐位保留：它抛，我们就抛。
                self.n_original_errors += 1
                raise
        try:
            self.tap(block, obs_t, meta)
        except Exception:  # noqa: BLE001 - 观测绝不打断控制环
            self.n_tap_errors += 1


class ShadowTapProbe:
    '''一次挂载的句柄。``uninstall()`` 可逐位还原。'''

    def __init__(self, runner, recorder, tap, chain, path) -> None:
        self.runner = runner
        self.recorder = recorder
        self.tap = tap
        self.chain = chain
        self.path = path
        self._original = chain.original
        self._installed = True

    @property
    def installed(self) -> bool:
        return self._installed

    def uninstall(self) -> bool:
        '''把 runner.on_block 还原成挂载前的引用。**幂等**。'''
        if not self._installed:
            return False
        self.runner.on_block = self._original
        self.recorder.close()
        self._installed = False
        return True

    def status(self) -> dict:
        return dict(installed=self._installed,
                    path=str(self.path),
                    n_calls=self.chain.n_calls,
                    n_written=self.recorder.n_written,
                    n_tap_errors=self.chain.n_tap_errors,
                    n_original_errors=self.chain.n_original_errors,
                    original_present=(self._original is not None))


def install_shadow_tap(policy_head, *, log_dir, session='', world='',
                       sample_prefix='', append=False) -> ShadowTapProbe:
    '''把 ShadowTap 挂到 ``policy_head.runner`` 上。**不启动任何线程**。

    要求 ``policy_head`` 有 ``.runner``（``PolicyHead.__init__`` 里恒有）；
    ``runner.on_block`` 可以是 None（dry_run 情形），此时我们的 tap 成为唯一回调。
    '''
    runner = getattr(policy_head, 'runner', None)
    if runner is None:
        raise C.SchemaError('policy_head 没有 .runner 属性；无法挂载 ShadowTap')
    if getattr(runner, 'dry_run', False):
        # dry_run 时 PolicyRunner 只写自己的 policy_live.jsonl，不调 on_block。
        # 硬挂上去也永远不会被调用 —— 与其静默失败，不如直接说清楚。
        raise C.SchemaError(
            'runner 处于 dry_run=True：PolicyRunner 只写 policy_live.jsonl，'
            '不会调用 on_block。要挂 ShadowTap 需 dry_run=False（真实驱动）或在'
            '离线侧用 closed_loop_ingest 从 policy_live.jsonl 还原。')

    path = Path(log_dir) / 'shadow.jsonl'
    rec = C.ShadowRecorder(path, append=append)
    tap = T.ShadowTap(rec, session=session, world=world,
                      sample_prefix=sample_prefix)
    original = runner.on_block
    chain = _ChainedOnBlock(original, tap)
    runner.on_block = chain
    return ShadowTapProbe(runner, rec, tap, chain, path)