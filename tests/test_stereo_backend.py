"""视差后端选择：SGBM 适配器行为不变；LAS2 载不起来时会话退回 SGBM、不丢双目。

这些用例在 `.venv`（无 torch）里跑，所以 LAS2 只测「缺依赖 ⇒ 退回」这一侧；
LAS2 本体的数值与编译在 `.venv_las` 里另测（见 LAS2 doc）。
"""
from __future__ import annotations

import ast
import os
import sys
import tempfile
import threading
import time
from dataclasses import replace
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body import config
from neko_anyadance_body.backend import nav_online, stereo_backend
from neko_anyadance_body.backend.nav_mapping import make_sgbm, stereo_disparity
from neko_anyadance_body.backend.nav_online import OnlineNavConfig
from tests.test_nav_online import Harness, ground_and_wall

ROOT = Path(__file__).resolve().parents[1]


def _pair(h: int = 64, w: int = 128, shift: int = 6) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    right = (rng.random((h, w + shift)) * 255).astype(np.uint8)
    left = np.ascontiguousarray(right[:, shift:])
    return left, np.ascontiguousarray(right[:, :w])


class SGBMAdapterTest(unittest.TestCase):
    def test_matches_direct_sgbm(self) -> None:
        left, right = _pair()
        m = stereo_backend.make_stereo_backend("sgbm")
        np.testing.assert_array_equal(m.compute(left, right), stereo_disparity(left, right, make_sgbm(64)))

    def test_num_disparities_scale_with_fx(self) -> None:
        for fx, nd in ((202.5, 64), (303.75, 96), (405.0, 128)):
            d = stereo_backend.make_stereo_backend("sgbm", fx=fx).describe()
            self.assertEqual(d, {"kind": "sgbm", "num_disparities": nd})

    def test_unknown_kind(self) -> None:
        with self.assertRaises(ValueError):
            stereo_backend.make_stereo_backend("crestereo")


class ImportIsolationTest(unittest.TestCase):
    def test_torch_only_reached_through_las2_branch(self) -> None:
        """发行包没有 torch：backend 里只有 las2_model 可以在模块顶层 import torch/timm，
        且 las2_model 只能在函数体里被引用。"""
        heavy = {"torch", "timm"}
        for p in (ROOT / "backend").rglob("*.py"):
            tree = ast.parse(p.read_text(encoding="utf-8"))
            for node in tree.body:
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for n in names:
                    if p.stem != "las2_model":
                        self.assertNotIn(n.split(".")[0], heavy, f"{p.name}: top-level import {n}")
                        self.assertNotEqual(n.rsplit(".", 1)[-1], "las2_model", f"{p.name}: top-level import {n}")


class ConfigTest(unittest.TestCase):
    def test_default_and_override(self) -> None:
        self.assertEqual(OnlineNavConfig().stereo_backend, "las2")
        nav = config.PluginConfig.from_mapping({"navmesh": {"stereo_backend": " LAS2 "}}).navmesh
        self.assertEqual(OnlineNavConfig.from_plugin(nav).stereo_backend, "las2")

    def test_rejects_unknown(self) -> None:
        for bad in ("crestereo", "", 3):
            with self.assertRaises(ValueError, msg=repr(bad)):
                config.PluginConfig.from_mapping({"navmesh": {"stereo_backend": bad}})


class FallbackTest(unittest.TestCase):
    def _run(self, kind: str, decoupled: bool = True) -> dict:
        h = Harness(armed=False, vz=0.5)
        h.nav.cfg.stereo_backend = kind
        h.nav.cfg.decoupled = decoupled
        real = stereo_backend.make_stereo_backend

        def make(k: str, **kw):
            if k == "las2":
                raise ModuleNotFoundError("No module named 'torch'")
            return real(k, **kw)

        sgbm_out = np.zeros((4, 4), np.float32)
        with mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
                mock.patch.object(nav_online, "make_stereo_backend", side_effect=make), \
                mock.patch.object(stereo_backend._SGBMAdapter, "compute", return_value=sgbm_out):
            h.nav.start()
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    st = h.nav.status()
                    if st["stereo_backend"]["active"] is not None and st["stereo_ms"] is not None:
                        break
                    time.sleep(0.05)
            finally:
                h.nav.stop()
        return st

    def test_las2_unavailable_falls_back_to_sgbm(self) -> None:
        st = self._run("las2")
        self.assertEqual(st["stereo_backend"]["configured"], "las2")
        self.assertEqual(st["stereo_backend"]["active"], "sgbm")
        self.assertIsNotNone(st["stereo_ms"])          # 双目仍在出帧
        self.assertTrue(any(e.startswith("stereo_backend: ModuleNotFoundError") for e in st["errors"]),
                        st["errors"])

    def test_las2_refused_on_inline_path(self) -> None:
        st = self._run("las2", decoupled=False)
        self.assertEqual(st["stereo_backend"]["active"], "sgbm")
        self.assertTrue(any("requires decoupled=True" in e for e in st["errors"]), st["errors"])

    def test_sgbm_default_reports_no_error(self) -> None:
        st = self._run("sgbm")
        self.assertEqual(st["stereo_backend"], {"configured": "sgbm", "active": "sgbm", "num_disparities": 64})
        self.assertFalse(any(e.startswith("stereo_backend") for e in st["errors"]), st["errors"])

    def test_stage_timing_reported(self) -> None:
        st = self._run("sgbm")
        sg = st["stereo_stages"]
        self.assertGreaterEqual(sg["frames"], 1)
        for k in ("disp", "points", "near", "total", "disp_cpu", "points_cpu", "near_cpu", "n_pts"):
            med, p90 = sg[k]
            self.assertLessEqual(med, p90, k)
        self.assertNotIn("las2_sync", sg)                 # SGBM 没有 last_timing
        self.assertGreater(sg["switchinterval_ms"], 0.0)



class _FakeLAS2:
    """预热用的假适配器：记下首帧尺寸，可选地卡住直到放行（模拟编译耗时）。"""
    def __init__(self, compiled: bool = True, gate: "threading.Event | None" = None) -> None:
        self.shapes: list[tuple] = []
        self.compiled, self.gate = compiled, gate

    def compute(self, l, r):
        if self.gate is not None:
            self.gate.wait(5.0)
        self.shapes.append(l.shape)
        return np.zeros(l.shape[:2], np.float32)

    def describe(self) -> dict:
        return {"kind": "las2", "compiled": self.compiled, "compile_error": None if self.compiled else "no cl"}


class PrewarmTest(unittest.TestCase):
    def setUp(self) -> None:
        stereo_backend._warm.clear()
        stereo_backend._warm["state"] = "idle"
        self.addCleanup(stereo_backend._warm.clear)
        self.addCleanup(stereo_backend._warm.update, state="idle")

    def _wait(self, *states: str) -> dict:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = stereo_backend.las2_prewarm_status()
            if st["state"] in states:
                return st
            time.sleep(0.01)
        self.fail(f"prewarm stuck at {stereo_backend.las2_prewarm_status()}")

    def test_compiles_once_in_background_and_reports_progress(self) -> None:
        gate = threading.Event()
        fake = _FakeLAS2(gate=gate)
        with mock.patch.object(stereo_backend, "make_stereo_backend", return_value=fake) as mk:
            first = stereo_backend.las2_prewarm((606, 1080))
            self.assertIn(first["state"], ("loading", "compiling"))       # 立即返回，不等编译
            self._wait("compiling")
            again = stereo_backend.las2_prewarm((606, 1080))              # 重复调用不另起线程
            self.assertEqual(again["state"], "compiling")
            gate.set()
            st = self._wait("ready")
        self.assertEqual(mk.call_count, 1)
        self.assertEqual(fake.shapes, [(606, 1080, 3)])                   # 三通道：LAS2 吃 RGB
        self.assertEqual(st["shape"], [606, 1080])
        self.assertIsNone(st["error"])
        self.assertGreaterEqual(st["elapsed_s"], 0.0)

    def test_eager_fallback_is_reported(self) -> None:
        with mock.patch.object(stereo_backend, "make_stereo_backend", return_value=_FakeLAS2(compiled=False)):
            stereo_backend.las2_prewarm((405, 720))
            st = self._wait("eager")
        self.assertEqual(st["error"], "no cl")

    def test_load_failure_is_reported_and_retried(self) -> None:
        with mock.patch.object(stereo_backend, "make_stereo_backend",
                               side_effect=ModuleNotFoundError("No module named 'torch'")):
            stereo_backend.las2_prewarm((606, 1080))
            st = self._wait("failed")
        self.assertIn("ModuleNotFoundError", st["error"])
        with mock.patch.object(stereo_backend, "make_stereo_backend", return_value=_FakeLAS2()):
            stereo_backend.las2_prewarm((606, 1080))                      # failed 允许重试
            self._wait("ready")

    def test_navigator_gate_and_status(self) -> None:
        h = Harness(armed=False)
        with mock.patch.object(nav_online, "las2_prewarm", return_value={"state": "loading"}) as pw:
            h.nav.cfg = h.nav._cfg_user = replace(h.nav.cfg, stereo_backend="sgbm")
            self.assertIsNone(h.nav.prewarm())
            h.nav.cfg = h.nav._cfg_user = replace(h.nav.cfg, stereo_backend="las2", stereo_prewarm=False)
            self.assertIsNone(h.nav.prewarm())
            h.nav.cfg = h.nav._cfg_user = replace(h.nav.cfg, stereo_prewarm=True, decoupled=False)
            self.assertIsNone(h.nav.prewarm())
            h.nav.cfg = h.nav._cfg_user = replace(h.nav.cfg, decoupled=True)
            self.assertEqual(h.nav.prewarm(), {"state": "loading"})
        pw.assert_called_once()                                           # 现行驱动 1080 档的采集尺寸
        self.assertEqual(pw.call_args.args[0], (606, 1080), pw.call_args)  # 形状是第一个位置参数
        self.assertEqual(h.nav.stereo_backend_status()["prewarm"]["state"], "idle")

    def test_prewarm_shape_matches_las2_padding_bucket(self) -> None:
        # 编译缓存按补到 32 倍数后的尺寸命中：猜的尺寸必须和真实采集尺寸落同一档。
        real = {720: (405, 720), 1080: (606, 1080), 1440: (810, 1440)}
        h = Harness(armed=False)
        for w, (rh, rw) in real.items():
            h.nav._cfg_user = replace(h.nav.cfg, capture_width=w)
            gh, gw = h.nav.prewarm_shape()
            self.assertEqual((gh + (-gh) % 32, gw + (-gw) % 32), (rh + (-rh) % 32, rw + (-rw) % 32), w)

    def test_config_key(self) -> None:
        self.assertTrue(OnlineNavConfig().stereo_prewarm)
        nav = config.PluginConfig.from_mapping({"navmesh": {"stereo_prewarm": False}}).navmesh
        self.assertFalse(OnlineNavConfig.from_plugin(nav).stereo_prewarm)

class SubprocessBackendTest(unittest.TestCase):
    """子进程模式的两条**父进程侧**契约：起不来立刻报错、prewarm 状态走 loading→compiling→ready。

    这里 mock 掉真进程：测的是「状态机与失败面」，不是 IPC 本体
    （IPC 见 tests/test_stereo_worker_ipc.py，那边真起子进程、假引擎逐像素验）。
    """

    def setUp(self) -> None:
        # ⚠️ 子进程适配器是**进程级单例**（stereo_backend._sub）：同形状同引擎会直接复用。
        # 不先关掉，上一个用例留下的活 worker 会让「起不来」用例根本走不到 spawn。
        stereo_backend.close_las2()
        self.addCleanup(stereo_backend.close_las2)
        self.addCleanup(stereo_backend._warm.clear)
        self.addCleanup(stereo_backend._warm.update, state="idle")
        stereo_backend._warm.clear()
        stereo_backend._warm["state"] = "idle"

    def test_unusable_interpreter_raises_stereo_worker_error(self) -> None:
        """找不到带 torch 的解释器 ⇒ StereoWorkerError（不是 ModuleNotFoundError 漏出去）。

        release 包装的是没有 torch 的 py3.11；子进程模式必须把「起不来 / 没 torch」
        统一收敛成 StereoWorkerError，会话才能按一条路径退回 SGBM。
        这里用 NEKO_LAS_PYTHON 指向当前解释器 + 假的 torch 包来构造该失败面，
        不依赖本机 .venv_las 装没装 torch。
        """
        with tempfile.TemporaryDirectory() as tmp:
            # 子进程真的执行 python -m backend.stereo_worker（cwd = 仓库根，模块找得到），
            # 但 PYTHONPATH 里塞一个抛 ImportError 的假 torch，保证「没有 torch」与宿主机无关。
            fake = Path(tmp) / "torch"
            fake.mkdir()
            (fake / "__init__.py").write_text("raise ImportError('no torch here')\n", encoding="utf-8")
            env = {"NEKO_LAS_PYTHON": sys.executable, "PYTHONPATH": tmp}
            with mock.patch.dict(os.environ, env):
                with self.assertRaises(RuntimeError) as ctx:
                    stereo_backend.make_stereo_backend("las2", subprocess=True, shape=(64, 128))
        self.assertIsInstance(ctx.exception, stereo_backend.StereoWorkerError)

    def test_prewarm_state_runs_loading_compiling_ready(self) -> None:
        """子进程模式：state 必须被观察到 loading → compiling → ready（父进程轮询的真实序列）。"""
        seen: list[str] = []
        released = threading.Event()
        calls: list[tuple] = []

        class _FakeAdapter:
            """假 worker 适配器：compute 卡住到用例放行，模拟子进程正在编译。"""

            def compute(self, left, right):
                calls.append(tuple(left.shape))
                released.wait(5.0)
                return np.zeros(left.shape[:2], np.float32)

            def describe(self) -> dict:
                return {"kind": "las2", "subprocess": True, "alive": True, "compiled": True,
                        "compile_error": None, "pid": 4242, "frames": 1, "timeouts": 0, "last_ms": 1.0}

            def prewarm_state(self) -> dict:
                return {"state": "ready", "error": None}

            def close(self) -> None:
                pass

        def fake_make(kind: str, **kw):
            self.assertEqual(kind, "las2")
            self.assertTrue(kw.get("subprocess"), f"子进程模式没传下去：{kw}")
            return _FakeAdapter()

        def pump() -> dict:
            st = stereo_backend.las2_prewarm_status()
            seen.append(st["state"])
            return st

        with mock.patch.object(stereo_backend, "make_stereo_backend", side_effect=fake_make):
            first = stereo_backend.las2_prewarm((606, 1080), subprocess=True)
            seen.append(first["state"])                    # 立即返回：loading（或已跳到 compiling）
            deadline = time.monotonic() + 5.0
            st = first
            while time.monotonic() < deadline and "compiling" not in seen:
                time.sleep(0.01)
                st = pump()
            self.assertIn("compiling", seen, f"没观察到 compiling：{seen}")
            released.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st = pump()
                if st["state"] == "ready":
                    break
                time.sleep(0.01)

        self.assertEqual(st["state"], "ready", st)
        self.assertEqual(tuple(st["shape"]), (606, 1080), st)
        self.assertTrue(calls and calls[0] == (606, 1080, 3), "子进程模式同样喂三通道 RGB")
        # 序列必须是「先 loading、再 compiling、最后 ready」，不许跳步或回退
        order = [s for s in seen if s in ("loading", "compiling", "ready")]
        deduped = [s for i, s in enumerate(order) if i == 0 or s != order[i - 1]]
        self.assertEqual(deduped[0], "loading", seen)
        self.assertIn("compiling", deduped, seen)
        self.assertEqual(deduped[-1], "ready", seen)
        self.assertLess(deduped.index("compiling"), deduped.index("ready"), seen)

class ChildEnvIsolationTest(unittest.TestCase):
    """LAS2 子进程不许继承「策略进程专属」的 XPU 运行时变量。

    背景（2026-11-02）：`_las2_env()` 原本是 `dict(os.environ)` 整份复制，而
    `PolicyRuntime(graph=True)` 会把 `SYCL_UR_USE_LEVEL_ZERO_V2=1` 写进父进程的
    os.environ（research/tools/policy_runtime.py）。子进程于是也切到 Level-Zero V2
    适配器 —— 它根本没有 capture 需求，却是同一块 A770 上的第二个 XPU 客户端。

    这条不是洁癖：V2 适配器 + LAS2 同卡并发是 DEVICE_LOST 高频模式的触发条件
    （Docs/CPU派发开销剖析-2026-11-01.md §15.16/§15.19）。**父进程怎么设都行，
    子进程这一侧必须干净** —— 这就是本用例要钉住的不变量。
    """

    def test_policy_only_vars_are_stripped(self) -> None:
        poisoned = {k: "1" for k in stereo_backend._XPU_POLICY_ONLY_ENV}
        with mock.patch.dict(os.environ, poisoned, clear=False):
            env = stereo_backend._las2_env()
        leaked = [k for k in stereo_backend._XPU_POLICY_ONLY_ENV if k in env]
        self.assertEqual(leaked, [], f"这些策略进程变量漏进了 LAS2 子进程：{leaked}")

    def test_strip_does_not_mutate_parent_environ(self) -> None:
        # 剔除只能作用于**副本**。若改成原地 pop(os.environ)，policy 侧的 V2 会被
        # 顺手关掉 —— 那会把"修崩溃"变成"悄悄禁掉图优化"。
        key = "SYCL_UR_USE_LEVEL_ZERO_V2"
        with mock.patch.dict(os.environ, {key: "1"}, clear=False):
            stereo_backend._las2_env()
            self.assertEqual(os.environ.get(key), "1", "父进程的 V2 开关被误删了")

    def test_unrelated_vars_still_pass_through(self) -> None:
        # 白名单不能写成黑名单之外的一刀切：子进程仍要拿到 PATH/PYTHONUTF8 这些。
        with mock.patch.dict(os.environ, {"NEKO_TEST_PASSTHROUGH": "keep"}, clear=False):
            env = stereo_backend._las2_env()
        self.assertEqual(env.get("NEKO_TEST_PASSTHROUGH"), "keep")
        self.assertEqual(env.get("PYTHONUTF8"), "1")


class _FakeShm:
    """带 BufferError 模拟的共享内存替身：未先清 numpy 视图就 close() 会抛 BufferError。"""

    def __init__(self, size: int) -> None:
        self._raw = bytearray(size)
        self.buf = memoryview(self._raw)
        self.closed = False
        self.unlinked = False
        self.close_errors = 0

    def close(self) -> None:
        try:
            self.buf.release()
        except BufferError:
            self.close_errors += 1
            raise
        self.closed = True

    def unlink(self) -> None:
        self.unlinked = True


class _FakeSem:
    """基于 threading.Semaphore 的内存信号量，支持真阻塞与 release 唤醒。"""

    def __init__(self, maximum: int = 1) -> None:
        self._sem = threading.BoundedSemaphore(maximum)
        self._sem.acquire(blocking=False)
        self.closed = False
        self.releases = 0

    def release(self, count: int = 1) -> bool:
        if self.closed:
            return False
        self.releases += int(count)
        for _ in range(int(count)):
            try:
                self._sem.release()
            except ValueError:
                return False
        return True

    def acquire(self, timeout_s: float | None = None) -> bool:
        if self.closed:
            return False
        return self._sem.acquire(timeout=timeout_s)

    def close(self) -> None:
        self.closed = True


class _FakeStderr:
    def __init__(self) -> None:
        self.closed = False

    def readline(self) -> bytes:
        return b""

    def close(self) -> None:
        self.closed = True


class _FakeProc:
    def __init__(self, *, pid: int = 0, rc: int | None = None) -> None:
        self.pid = pid
        self.returncode = rc
        self.stderr = _FakeStderr()
        self.killed = False
        self.waits: list[float | None] = []

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.waits.append(timeout)
        if self.returncode is None:
            import subprocess
            raise subprocess.TimeoutExpired("fake", timeout or 0.0)
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


def _make_fake_adapter(
    *,
    h: int = 8,
    w: int = 12,
    phase: float = stereo_backend.PHASE_READY,
    timeout_s: float = 0.05,
    rc: int | None = None,
    job: int | None = None,
    main_hb: float = 1.0,
) -> stereo_backend._LAS2SubprocessAdapter:
    shm_l = _FakeShm(h * w * 3)
    shm_r = _FakeShm(h * w * 3)
    shm_d = _FakeShm(stereo_backend.CTRL_BYTES + h * w * 4)
    ctrl = stereo_backend.control(shm_d.buf)
    ctrl[stereo_backend.PHASE] = phase
    ctrl[stereo_backend.HEARTBEAT] = 1.0
    ctrl[stereo_backend.MAIN_HEARTBEAT] = main_hb
    del ctrl
    return stereo_backend._LAS2SubprocessAdapter(
        shape_hw=(h, w), fx=202.5, proc=_FakeProc(pid=0, rc=rc),
        shm_left=shm_l, shm_right=shm_r, shm_disp=shm_d,
        sem_ready=_FakeSem(), sem_done=_FakeSem(),
        timeout_s=timeout_s, engine="echo", job=job,
    )


class LAS2LifecycleGuardsTest(unittest.TestCase):
    """ST-1..ST-4 回归测试（进程内替身，快速且确定）。"""

    def setUp(self) -> None:
        stereo_backend.close_las2()
        stereo_backend._closing.clear()
        stereo_backend._closing_depth = 0
        self.addCleanup(stereo_backend.close_las2)

    def test_st1_prewarm_state_checks_alive_before_non_terminal_phases(self) -> None:
        for phase in (stereo_backend.PHASE_COMPILING, stereo_backend.PHASE_READY, stereo_backend.PHASE_EAGER):
            m = _make_fake_adapter(phase=phase, rc=137)
            self.addCleanup(m.close)
            st = m.prewarm_state()
            self.assertEqual(st["state"], "failed", f"phase={phase} got {st}")
            self.assertIn("137", st["error"] or "")

        # _closed 与 PHASE_EXITED 仍返回 exited；PHASE_FAILED 保留共享内存错误信息。
        m_ex = _make_fake_adapter(phase=stereo_backend.PHASE_EXITED, rc=0)
        self.addCleanup(m_ex.close)
        self.assertEqual(m_ex.prewarm_state()["state"], "exited")
        m_cl = _make_fake_adapter(phase=stereo_backend.PHASE_READY, rc=None)
        m_cl.close()
        self.assertEqual(m_cl.prewarm_state()["state"], "exited")

    def test_st1_poll_prewarm_bounds_stall_hard_timeout_closing_and_dead(self) -> None:
        # 1) 心跳停跳
        m = _make_fake_adapter(phase=stereo_backend.PHASE_COMPILING)
        self.addCleanup(m.close)
        with mock.patch.object(stereo_backend, "HANDSHAKE_STALL_S", 0.06), \
                mock.patch.object(stereo_backend, "HANDSHAKE_HARD_TIMEOUT_S", 5.0):
            t0 = time.monotonic()
            with self.assertRaises(stereo_backend.StereoWorkerError):
                stereo_backend._poll_prewarm(m, 8, 12)
            self.assertLess(time.monotonic() - t0, 1.0)
        self.assertTrue(m._closed)

        # 2) 心跳持续推进但超过硬上限
        m2 = _make_fake_adapter(phase=stereo_backend.PHASE_COMPILING)
        self.addCleanup(m2.close)
        orig_hb = m2._heartbeat
        ticks = [1.0]

        def bump() -> float | None:
            if m2._closed:
                return None
            ticks[0] += 1.0
            return ticks[0]

        m2._ctrl[stereo_backend.HEARTBEAT] = 1.0
        with mock.patch.object(stereo_backend, "HANDSHAKE_STALL_S", 5.0), \
                mock.patch.object(stereo_backend, "HANDSHAKE_HARD_TIMEOUT_S", 0.08), \
                mock.patch.object(stereo_backend, "_read_heartbeat", side_effect=lambda _m: bump()):
            t0 = time.monotonic()
            with self.assertRaises(stereo_backend.StereoWorkerError):
                stereo_backend._poll_prewarm(m2, 8, 12)
            self.assertLess(time.monotonic() - t0, 1.0)
        self.assertTrue(m2._closed)
        self.assertIsNotNone(orig_hb)

        # 3) _closing 置位立即退出
        m3 = _make_fake_adapter(phase=stereo_backend.PHASE_COMPILING)
        self.addCleanup(m3.close)
        timer = threading.Timer(0.03, stereo_backend._closing.set)
        timer.start()
        try:
            t0 = time.monotonic()
            with self.assertRaises(stereo_backend.StereoWorkerError):
                stereo_backend._poll_prewarm(m3, 8, 12)
            self.assertLess(time.monotonic() - t0, 1.0)
        finally:
            timer.cancel()
            stereo_backend._closing.clear()

        # 4) 子进程死亡立即退出
        m4 = _make_fake_adapter(phase=stereo_backend.PHASE_COMPILING, rc=9)
        self.addCleanup(m4.close)
        with self.assertRaises(stereo_backend.StereoWorkerError):
            stereo_backend._poll_prewarm(m4, 8, 12)

    def test_st2_inflight_guard_preserves_single_buffer(self) -> None:
        m = _make_fake_adapter(phase=stereo_backend.PHASE_READY, timeout_s=0.05)
        self.addCleanup(m.close)
        img1 = np.full((8, 12, 3), 17, np.uint8)
        img2 = np.full((8, 12, 3), 240, np.uint8)
        m._left[:] = img1
        m._right[:] = img1
        m._ctrl[stereo_backend.SEQ_REQ] = 1.0
        m._ctrl[stereo_backend.SEQ_DONE] = 0.0
        rel_before = m.sem_ready.releases
        with self.assertRaises(stereo_backend.StereoBusy):
            m.compute(img2, img2)
        np.testing.assert_array_equal(m._left, img1)
        np.testing.assert_array_equal(m._right, img1)
        self.assertEqual(int(m._ctrl[stereo_backend.SEQ_REQ]), 1)
        self.assertEqual(m.sem_ready.releases, rel_before)

    def test_st2_consecutive_timeouts_close_worker_and_raise(self) -> None:
        m = _make_fake_adapter(phase=stereo_backend.PHASE_READY, timeout_s=0.03)
        self.addCleanup(m.close)
        m._registered = True
        stereo_backend._sub = m
        img = np.zeros((8, 12, 3), np.uint8)
        with mock.patch.object(stereo_backend, "MAX_CONSEC_TIMEOUTS", 3):
            for _ in range(2):
                with self.assertRaises(stereo_backend.StereoBusy):
                    m.compute(img, img)
                self.assertFalse(m._closed)
            with self.assertRaises(stereo_backend.StereoWorkerError):
                m.compute(img, img)
        self.assertTrue(m._closed)
        self.assertIsNone(stereo_backend._sub)

    def test_st2_compile_dwell_limit_closes_worker(self) -> None:
        m = _make_fake_adapter(phase=stereo_backend.PHASE_COMPILING, timeout_s=0.05)
        self.addCleanup(m.close)
        img = np.zeros((8, 12, 3), np.uint8)
        with mock.patch.object(stereo_backend, "COMPILE_DWELL_TIMEOUT_S", 0.06), \
                mock.patch.object(stereo_backend, "HANDSHAKE_STALL_S", 5.0):
            with self.assertRaises(stereo_backend.StereoBusy):
                m.compute(img, img)
            time.sleep(0.08)
            m._ctrl[stereo_backend.HEARTBEAT] += 1.0  # 心跳仍在推进，仍应因编译驻留超限关闭
            with self.assertRaises(stereo_backend.StereoWorkerError):
                m.compute(img, img)
        self.assertTrue(m._closed)

    def test_st2_main_thread_stall_detected_despite_heartbeat_thread(self) -> None:
        m = _make_fake_adapter(phase=stereo_backend.PHASE_READY, timeout_s=0.03, main_hb=2.0)
        self.addCleanup(m.close)
        img = np.zeros((8, 12, 3), np.uint8)
        with mock.patch.object(stereo_backend, "MAIN_STALL_S", 0.06):
            time.sleep(0.08)
            m._ctrl[stereo_backend.HEARTBEAT] += 5.0  # 后台心跳线程仍在推进
            with self.assertRaises(stereo_backend.StereoWorkerError):
                m.compute(img, img)
        self.assertTrue(m._closed)

    def test_st2_inflight_seq_done_stall_when_main_hb_absent(self) -> None:
        m = _make_fake_adapter(phase=stereo_backend.PHASE_READY, timeout_s=0.03, main_hb=0.0)
        self.addCleanup(m.close)
        m._ctrl[stereo_backend.SEQ_REQ] = 1.0
        m._ctrl[stereo_backend.SEQ_DONE] = 0.0
        img = np.zeros((8, 12, 3), np.uint8)
        with mock.patch.object(stereo_backend, "MAIN_STALL_S", 0.06), \
                mock.patch.object(stereo_backend, "MAX_CONSEC_TIMEOUTS", 100):
            with self.assertRaises(stereo_backend.StereoBusy):
                m.compute(img, img)
            time.sleep(0.08)
            with self.assertRaises(stereo_backend.StereoWorkerError):
                m.compute(img, img)
        self.assertTrue(m._closed)

    def test_st3_spawn_failure_calls_adapter_close_and_releases_resources(self) -> None:
        created_shms: list[_FakeShm] = []
        created_proc = _FakeProc(pid=0, rc=None)
        closed_jobs: list[object] = []

        def fake_create_shm(_name: str, size: int) -> _FakeShm:
            s = _FakeShm(size)
            created_shms.append(s)
            return s

        fake_k32 = mock.MagicMock()
        fake_k32.CloseHandle.side_effect = closed_jobs.append
        real_adapter_cls = stereo_backend._LAS2SubprocessAdapter
        captured: list[stereo_backend._LAS2SubprocessAdapter] = []

        def make_adapter(*a, **kw):
            inst = real_adapter_cls(*a, **kw)
            # 模拟协议版本不符导致握手失败（子进程仍存活）
            inst._ctrl[stereo_backend.H_IX] = 8.0
            inst._ctrl[stereo_backend.VERSION_IX] = 99.0
            inst._ctrl[stereo_backend.PHASE] = stereo_backend.PHASE_READY
            captured.append(inst)
            return inst

        with mock.patch.object(stereo_backend, "_create_shm", side_effect=fake_create_shm), \
                mock.patch.object(stereo_backend.NamedSemaphore, "create", side_effect=lambda _n: _FakeSem()), \
                mock.patch.object(stereo_backend, "_las2_env", return_value={}), \
                mock.patch.object(stereo_backend._subprocess, "Popen", return_value=created_proc), \
                mock.patch.object(stereo_backend, "_job_for_pid", return_value=0xBEEF), \
                mock.patch.object(stereo_backend, "_kernel32", return_value=fake_k32), \
                mock.patch.object(stereo_backend, "_LAS2SubprocessAdapter", side_effect=make_adapter):
            with self.assertRaises(stereo_backend.StereoWorkerError):
                stereo_backend._spawn_las2(
                    shape_hw=(8, 12), fx=202.5, engine="echo", timeout_s=0.1, spec_extra=None)

        self.assertEqual(len(captured), 1)
        ad = captured[0]
        self.assertTrue(ad._closed)
        self.assertIsNone(ad._ctrl)
        self.assertIsNone(ad._disp)
        self.assertTrue(created_proc.stderr.closed)
        self.assertTrue(created_proc.killed)
        self.assertIn(0xBEEF, closed_jobs)
        self.assertEqual(len(created_shms), 3)
        for s in created_shms:
            self.assertEqual(s.close_errors, 0, "numpy 视图必须在 shm.close() 之前释放")
            self.assertTrue(s.closed and s.unlinked)

    def test_st3_spawn_failure_before_adapter_still_closes_job_and_shms(self) -> None:
        created_shms: list[_FakeShm] = []
        created_proc = _FakeProc(pid=0, rc=None)
        closed_jobs: list[object] = []
        fake_k32 = mock.MagicMock()
        fake_k32.CloseHandle.side_effect = closed_jobs.append

        def fake_create_shm(_name: str, size: int) -> _FakeShm:
            s = _FakeShm(size)
            created_shms.append(s)
            return s

        with mock.patch.object(stereo_backend, "_create_shm", side_effect=fake_create_shm), \
                mock.patch.object(stereo_backend.NamedSemaphore, "create", side_effect=lambda _n: _FakeSem()), \
                mock.patch.object(stereo_backend, "_las2_env", return_value={}), \
                mock.patch.object(stereo_backend._subprocess, "Popen", return_value=created_proc), \
                mock.patch.object(stereo_backend, "_job_for_pid", return_value=0xCAFE), \
                mock.patch.object(stereo_backend, "_kernel32", return_value=fake_k32), \
                mock.patch.object(stereo_backend, "_LAS2SubprocessAdapter", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                stereo_backend._spawn_las2(
                    shape_hw=(8, 12), fx=202.5, engine="echo", timeout_s=0.1, spec_extra=None)

        self.assertIn(0xCAFE, closed_jobs)
        self.assertTrue(created_proc.killed)
        self.assertTrue(created_proc.stderr.closed)
        self.assertTrue(all(s.closed and s.unlinked for s in created_shms))

    def test_st4_closing_rechecked_inside_sub_lock(self) -> None:
        errors: list[BaseException] = []
        spawned = [0]

        def worker() -> None:
            try:
                stereo_backend._las2_subprocess(
                    (8, 12), fx=202.5, engine="echo", timeout_s=0.1, spec_extra=None)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        with mock.patch.object(stereo_backend, "_spawn_las2", side_effect=lambda **kw: spawned.__setitem__(0, 1)):
            stereo_backend._sub_lock.acquire()
            try:
                th = threading.Thread(target=worker)
                th.start()
                time.sleep(0.03)
                stereo_backend._closing.set()
            finally:
                stereo_backend._sub_lock.release()
            th.join(timeout=2.0)
            stereo_backend._closing.clear()

        self.assertFalse(th.is_alive())
        self.assertEqual(spawned[0], 0)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], stereo_backend.StereoWorkerError)

    def test_st4_close_wakes_inflight_compute_without_type_error(self) -> None:
        m = _make_fake_adapter(phase=stereo_backend.PHASE_READY, timeout_s=10.0)
        img = np.zeros((8, 12, 3), np.uint8)
        caught: list[BaseException] = []

        def run_compute() -> None:
            try:
                m.compute(img, img)
            except BaseException as exc:  # noqa: BLE001
                caught.append(exc)

        th = threading.Thread(target=run_compute)
        th.start()
        deadline = time.monotonic() + 2.0
        while m.sem_ready.releases == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertGreaterEqual(m.sem_ready.releases, 1)

        t0 = time.monotonic()
        m.close()
        close_s = time.monotonic() - t0
        th.join(timeout=2.0)
        self.assertFalse(th.is_alive())
        self.assertLess(close_s, 2.5)
        self.assertEqual(len(caught), 1)
        self.assertIsInstance(caught[0], stereo_backend.StereoWorkerError)
        self.assertIsNone(m._ctrl)
        self.assertIsNone(m._disp)

    def test_st4_close_las2_aborts_spawning_handshake_and_closes_adapter(self) -> None:
        entered = threading.Event()
        created_proc = _FakeProc(pid=0, rc=None)
        captured: list[stereo_backend._LAS2SubprocessAdapter] = []
        real_adapter_cls = stereo_backend._LAS2SubprocessAdapter

        def make_adapter(*a, **kw):
            inst = real_adapter_cls(*a, **kw)
            inst._ctrl[stereo_backend.PHASE] = stereo_backend.PHASE_LOADING
            captured.append(inst)
            entered.set()
            return inst

        spawn_err: list[BaseException] = []

        def run_spawn() -> None:
            try:
                stereo_backend._las2_subprocess(
                    (8, 12), fx=202.5, engine="echo", timeout_s=0.1, spec_extra=None)
            except BaseException as exc:  # noqa: BLE001
                spawn_err.append(exc)

        with mock.patch.object(stereo_backend, "_create_shm", side_effect=lambda _n, sz: _FakeShm(sz)), \
                mock.patch.object(stereo_backend.NamedSemaphore, "create", side_effect=lambda _n: _FakeSem()), \
                mock.patch.object(stereo_backend, "_las2_env", return_value={}), \
                mock.patch.object(stereo_backend._subprocess, "Popen", return_value=created_proc), \
                mock.patch.object(stereo_backend, "_job_for_pid", return_value=None), \
                mock.patch.object(stereo_backend, "_LAS2SubprocessAdapter", side_effect=make_adapter):
            th = threading.Thread(target=run_spawn)
            th.start()
            self.assertTrue(entered.wait(timeout=2.0))
            t0 = time.monotonic()
            stereo_backend.close_las2()
            spent = time.monotonic() - t0
            th.join(timeout=2.0)

        self.assertFalse(th.is_alive())
        self.assertLess(spent, 2.0)
        self.assertEqual(len(spawn_err), 1)
        self.assertIsInstance(spawn_err[0], stereo_backend.StereoWorkerError)
        self.assertEqual(len(captured), 1)
        self.assertTrue(captured[0]._closed)
        self.assertIsNone(stereo_backend._sub)
        self.assertFalse(stereo_backend._closing.is_set())


if __name__ == "__main__":
    unittest.main()

