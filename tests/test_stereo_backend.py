"""视差后端选择：SGBM 适配器行为不变；LAS2 载不起来时会话退回 SGBM、不丢双目。

这些用例在 `.venv`（无 torch）里跑，所以 LAS2 只测「缺依赖 ⇒ 退回」这一侧；
LAS2 本体的数值与编译在 `.venv_las` 里另测（见 LAS2 doc）。
"""
from __future__ import annotations

import ast
import mmap
import os
import signal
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
from neko_anyadance_body.backend import config
from neko_anyadance_body.backend import nav_online, stereo_backend, stereo_worker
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
        nav = config.BodyConfig.from_mapping({"navmesh": {"stereo_backend": " LAS2 "}}).navmesh
        self.assertEqual(OnlineNavConfig.from_plugin(nav).stereo_backend, "las2")

    def test_rejects_unknown(self) -> None:
        for bad in ("crestereo", "", 3):
            with self.assertRaises(ValueError, msg=repr(bad)):
                config.BodyConfig.from_mapping({"navmesh": {"stereo_backend": bad}})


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
        nav = config.BodyConfig.from_mapping({"navmesh": {"stereo_prewarm": False}}).navmesh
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

    def test_default_inductor_compile_threads_is_sixteen_and_overridable(self) -> None:
        # 保留默认 16 线程以保证 LAS2 首次编译速度，仍允许环境变量覆盖。
        # 这是 XPU 的默认值；CUDA 见 tests/test_torch_accel.py。
        saved = os.environ.pop("TORCHINDUCTOR_COMPILE_THREADS", None)
        try:
            with mock.patch.dict(os.environ, {"NEKO_LAS_DEVICE": "xpu"}, clear=False):
                env_default = stereo_backend._las2_env()
            self.assertEqual(env_default.get("TORCHINDUCTOR_COMPILE_THREADS"), "16")
            with mock.patch.dict(os.environ, {"TORCHINDUCTOR_COMPILE_THREADS": "8"}, clear=False):
                env_override = stereo_backend._las2_env()
            self.assertEqual(env_override.get("TORCHINDUCTOR_COMPILE_THREADS"), "8")
        finally:
            if saved is not None:
                os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = saved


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

    def unlink(self) -> None:
        pass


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

    def test_poll_prewarm_accepts_slow_aoti_first_frame(self) -> None:
        # 首帧原生调用阻塞心跳 89 秒后正常返回，后台轮询应等到就绪。
        m = _make_fake_adapter(phase=stereo_backend.PHASE_COMPILING)
        self.addCleanup(m.close)
        with mock.patch.object(stereo_backend, "time") as clock, \
                mock.patch.object(stereo_backend, "_prewarm_set"), \
                mock.patch.object(stereo_backend._closing, "wait", return_value=False), \
                mock.patch.object(type(m), "prewarm_state", side_effect=[
                    {"state": "compiling"}, {"state": "ready"}]):
            clock.monotonic.side_effect = [0.0, 89.0]
            stereo_backend._poll_prewarm(m, 8, 12)
        self.assertFalse(m._closed)

    def test_compute_prewarm_stall_depends_on_phase(self) -> None:
        # 采集线程也必须按当前阶段判定停跳。
        img = np.zeros((8, 12, 3), np.uint8)
        for phase, limit in ((stereo_backend.PHASE_LOADING, 60), (stereo_backend.PHASE_COMPILING, 180)):
            with self.subTest(phase=phase):
                m = _make_fake_adapter(phase=phase)
                self.addCleanup(m.close)
                if phase == stereo_backend.PHASE_COMPILING:
                    m._last_hb_at = time.monotonic() - 89
                    with self.assertRaises(stereo_backend.StereoBusy):
                        m.compute(img, img)
                    self.assertFalse(m._closed)
                m._last_hb_at = time.monotonic() - limit - 1
                with self.assertRaisesRegex(stereo_backend.StereoWorkerError, f"心跳停了 {limit}s"):
                    m.compute(img, img)
                self.assertTrue(m._closed)

    def test_st1_poll_prewarm_bounds_stall_hard_timeout_closing_and_dead(self) -> None:
        # 1) 心跳停跳
        m = _make_fake_adapter(phase=stereo_backend.PHASE_COMPILING)
        self.addCleanup(m.close)
        with mock.patch.object(stereo_backend, "COMPILE_STALL_S", 0.06), \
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
        with mock.patch.object(stereo_backend, "COMPILE_STALL_S", 5.0), \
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
        m = _make_fake_adapter(phase=stereo_backend.PHASE_READY, timeout_s=0.02)
        self.addCleanup(m.close)
        m._registered = True
        m._log.append("xpu slow warn")
        stereo_backend._sub = m
        img = np.zeros((8, 12, 3), np.uint8)
        with mock.patch.object(stereo_backend, "MAX_CONSEC_TIMEOUTS", 3):
            for seq_i in (1, 2):
                with self.assertRaises(stereo_backend.StereoBusy):
                    m.compute(img, img)
                self.assertFalse(m._closed)
                # 模拟上一帧在超时之后迟到完成，下一帧继续派发并再次真实超时
                m._ctrl[stereo_backend.SEQ_DONE] = float(seq_i)
                m.sem_done.release()
            with self.assertRaises(stereo_backend.StereoWorkerError) as ctx:
                m.compute(img, img)
        self.assertIn("xpu slow warn", str(ctx.exception))
        self.assertTrue(m._closed)
        self.assertIsNone(stereo_backend._sub)

    def test_single_frame_inflight_jitter_does_not_trip_consec_timeouts(self) -> None:
        """单帧偶发抖动期间的高频 in-flight 轮询不得刷爆 MAX_CONSEC_TIMEOUTS 误杀 worker。"""
        m = _make_fake_adapter(phase=stereo_backend.PHASE_READY, timeout_s=0.02)
        self.addCleanup(m.close)
        m._registered = True
        stereo_backend._sub = m
        img = np.zeros((8, 12, 3), np.uint8)
        with mock.patch.object(stereo_backend, "MAX_CONSEC_TIMEOUTS", 3), \
                mock.patch.object(stereo_backend, "MAIN_STALL_S", 5.0):
            # 第 1 帧真实超时一次
            with self.assertRaises(stereo_backend.StereoBusy):
                m.compute(img, img)
            self.assertEqual(m.timeouts, 1)
            self.assertEqual(m._consec_timeouts, 1)
            # 后续 15 次在途轮询全部只报 StereoBusy，不得累加 _consec_timeouts 或误杀 worker
            for _ in range(15):
                with self.assertRaises(stereo_backend.StereoBusy):
                    m.compute(img, img)
                self.assertFalse(m._closed)
            self.assertEqual(m.timeouts, 1)
            self.assertEqual(m._consec_timeouts, 1)

            # 第 1 帧迟到完成，紧接着第 2 帧正常秒出 → 自动恢复、计数器清零
            m._ctrl[stereo_backend.SEQ_DONE] = 1.0
            m.sem_done.release()

            def _complete_next(count: int = 1) -> bool:
                m._disp[:] = 4.25
                m._ctrl[stereo_backend.SEQ_DONE] = m._ctrl[stereo_backend.SEQ_REQ]
                m.sem_done.release()
                return True

            m.sem_ready.release = _complete_next  # type: ignore[method-assign]
            out = m.compute(img, img)
        self.assertFalse(m._closed)
        self.assertEqual(m._consec_timeouts, 0)
        self.assertEqual(m.frames, 1)
        self.assertAlmostEqual(float(out[0, 0]), 4.25)

    def test_las2_restart_closes_old_worker_and_restarts_prewarm(self) -> None:
        """las2_restart 应关闭旧子进程、重置 ready 态预热并防并发重复重启。"""
        old = _make_fake_adapter(phase=stereo_backend.PHASE_READY, timeout_s=0.05)
        old._registered = True
        stereo_backend._sub = old
        with stereo_backend._warm_lock:
            stereo_backend._warm.clear()
            stereo_backend._warm.update(state="ready", shape=[606, 1080], error=None)
        self.addCleanup(stereo_backend.close_las2)
        self.addCleanup(stereo_backend._warm.clear)
        self.addCleanup(stereo_backend._warm.update, state="idle")

        gate = threading.Event()
        fake = _FakeLAS2(gate=gate)
        with mock.patch.object(stereo_backend, "make_stereo_backend", return_value=fake) as mk:
            r1 = stereo_backend.las2_restart((606, 1080), subprocess=True)
            self.assertTrue(old._closed)
            self.assertFalse(r1.get("already_starting"))
            self.assertIn(r1["state"], ("loading", "compiling"))
            # 等待进入 compiling 后，非强制重复点击应返回 already_starting=True 且不再重启
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and stereo_backend.las2_prewarm_status()["state"] != "compiling":
                time.sleep(0.01)
            r2 = stereo_backend.las2_restart((606, 1080), subprocess=True, force=False)
            self.assertTrue(r2.get("already_starting"))
            self.assertEqual(mk.call_count, 1)
            gate.set()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and stereo_backend.las2_prewarm_status()["state"] != "ready":
                time.sleep(0.01)
        st = stereo_backend.las2_prewarm_status()
        self.assertEqual(st["state"], "ready")
        self.assertIsNotNone(st.get("gen"))

    def test_fatal_level_zero_frame_error_closes_worker_to_reclaim_vram(self) -> None:
        """子进程报 Level-Zero / XPU 致命错误时必须立刻关闭并摘除全局单例，避免残留进程霸占 2.3 GB 显存。"""
        m = _make_fake_adapter(phase=stereo_backend.PHASE_EAGER, timeout_s=0.2)
        self.addCleanup(m.close)
        m._registered = True
        stereo_backend._sub = m

        def _fake_release(count: int = 1) -> bool:
            m._ctrl[stereo_backend.SEQ_DONE] = m._ctrl[stereo_backend.SEQ_REQ]
            stereo_worker._set_error(
                m.shm_disp.buf,  # type: ignore[arg-type]
                "RuntimeError: level_zero backend failed with error: 2147483646 (UR_RESULT_ERROR_UNKNOWN)",
            )
            m.sem_done.release()
            return True

        m.sem_ready.release = _fake_release  # type: ignore[method-assign]
        img = np.zeros((8, 12, 3), np.uint8)
        with self.assertRaises(stereo_backend.StereoWorkerError) as ctx:
            m.compute(img, img)
        self.assertIn("UR_RESULT_ERROR_UNKNOWN", str(ctx.exception))
        self.assertTrue(m._closed)
        self.assertIsNone(stereo_backend._sub)

    def test_st2_compile_dwell_limit_closes_worker(self) -> None:
        m = _make_fake_adapter(phase=stereo_backend.PHASE_COMPILING, timeout_s=0.05)
        self.addCleanup(m.close)
        img = np.zeros((8, 12, 3), np.uint8)
        with mock.patch.object(stereo_backend, "COMPILE_DWELL_TIMEOUT_S", 0.06), \
                mock.patch.object(stereo_backend, "COMPILE_STALL_S", 5.0):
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


class _MmapShm:
    """基于匿名 mmap 的共享内存替身：若 numpy 视图仍存活，close() 会触发真实 BufferError。"""

    def __init__(self, size: int, *, on_close: "object | None" = None) -> None:
        self._mm = mmap.mmap(-1, size)
        self.buf: memoryview | None = memoryview(self._mm)
        self._on_close = on_close
        self.closed = False
        self.close_errors = 0
        self.snapshot = b""

    def close(self) -> None:
        if callable(self._on_close):
            self._on_close()
        if not self.closed:
            self.snapshot = self._mm[: min(len(self._mm), stereo_worker.CTRL_BYTES)]
        if self.buf is not None:
            self.buf.release()
            self.buf = None
        try:
            self._mm.close()
        except BufferError:
            self.close_errors += 1
            raise
        self.closed = True


class StereoWorkerST12ContractTest(unittest.TestCase):
    """ST-12：heartbeat 单写者契约与退出路径零 BufferError 清理。"""

    def test_mmap_shm_enforces_buffer_error_when_view_alive(self) -> None:
        shm = _MmapShm(stereo_worker.CTRL_BYTES)
        arr = stereo_worker.control(shm.buf)  # type: ignore[arg-type]
        try:
            with self.assertRaises(BufferError):
                shm.close()
            self.assertEqual(shm.close_errors, 1)
            self.assertFalse(shm.closed)
        finally:
            del arr
            shm.close()
        self.assertTrue(shm.closed)

    def test_single_writer_heartbeat_ast_contract(self) -> None:
        src = (ROOT / "backend" / "stereo_worker.py").read_text(encoding="utf-8")
        tree = ast.parse(src, filename="stereo_worker.py")
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        start_hb = funcs["_start_heartbeat"]
        run_fn = funcs["run"]
        beat_fn = funcs["_beat"]
        warmup_fn = funcs["_warmup"]

        # _beat 默认写入 MAIN_HEARTBEAT，且所有调用不得改写为 HEARTBEAT。
        kw_defaults = {
            arg.arg: val for arg, val in zip(beat_fn.args.kwonlyargs, beat_fn.args.kw_defaults)
        }
        self.assertIsInstance(kw_defaults.get("index"), ast.Name)
        self.assertEqual(kw_defaults["index"].id, "MAIN_HEARTBEAT")  # type: ignore[union-attr]
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_beat":
                for kw in node.keywords:
                    if kw.arg == "index":
                        self.assertFalse(
                            isinstance(kw.value, ast.Name) and kw.value.id == "HEARTBEAT",
                            f"line {node.lineno}: _beat 不得写 HEARTBEAT",
                        )

        def _ctrl_writes(scope: ast.AST) -> list[tuple[int, str]]:
            hits: list[tuple[int, str]] = []
            for node in ast.walk(scope):
                targets: list[ast.expr] = []
                if isinstance(node, ast.Assign):
                    targets = list(node.targets)
                elif isinstance(node, ast.AugAssign):
                    targets = [node.target]
                for tgt in targets:
                    elems = tgt.elts if isinstance(tgt, ast.Tuple) else [tgt]
                    for el in elems:
                        if (
                            isinstance(el, ast.Subscript)
                            and isinstance(el.value, ast.Name)
                            and el.value.id == "ctrl"
                        ):
                            key = ast.unparse(el.slice)
                            hits.append((el.lineno, key))
            return hits

        # 找到 run() 中 _start_heartbeat(...) 调用行号。
        start_calls = [
            n.lineno for n in ast.walk(run_fn)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "_start_heartbeat"
        ]
        self.assertEqual(len(start_calls), 1)
        start_line = start_calls[0]

        # 全模块对 ctrl[HEARTBEAT] 的写入：仅允许 _start_heartbeat 内部，以及 run() 启动线程前的初始化。
        for lineno, key in _ctrl_writes(tree):
            if key == "HEARTBEAT":
                in_start_hb = start_hb.lineno <= lineno <= (start_hb.end_lineno or 0)
                pre_start_init = run_fn.lineno <= lineno < start_line
                self.assertTrue(
                    in_start_hb or pre_start_init,
                    f"line {lineno}: 非法写入 ctrl[HEARTBEAT]（必须在 _start_heartbeat 内或线程启动前初始化）",
                )
            elif key == "MAIN_HEARTBEAT":
                self.assertFalse(
                    start_hb.lineno <= lineno <= (start_hb.end_lineno or 0),
                    f"line {lineno}: _start_heartbeat 不得写 ctrl[MAIN_HEARTBEAT]",
                )
                self.assertFalse(
                    warmup_fn.lineno <= lineno <= (warmup_fn.end_lineno or 0),
                    f"line {lineno}: _warmup 不得写 ctrl[MAIN_HEARTBEAT]",
                )

        # run() 的外层 finally 必须在 del ctrl 与 shm.close() 之前执行 beat_stop.set() 与 beat_thread.join()。
        outer_tries = [n for n in run_fn.body if isinstance(n, ast.Try) and n.finalbody]
        self.assertEqual(len(outer_tries), 1)
        fin = outer_tries[0].finalbody
        fin_src = [ast.unparse(stmt) for stmt in fin]
        joined_fin = "\n".join(fin_src)
        self.assertLess(joined_fin.index("beat_stop.set()"), joined_fin.index("beat_thread.join("))
        self.assertLess(joined_fin.index("beat_thread.join("), joined_fin.index("del ctrl"))
        self.assertLess(joined_fin.index("del ctrl"), joined_fin.index("shm.close()"))

    def test_normal_exit_stops_heartbeat_and_closes_shm_without_buffer_error(self) -> None:
        h, w = 4, 8
        events: list[str] = []
        captured_hb: dict[str, object] = {}
        orig_start_hb = stereo_worker._start_heartbeat

        def spy_start_hb(ctrl: np.ndarray, alive: object):
            stop, th = orig_start_hb(ctrl, alive)
            captured_hb["stop"] = stop
            captured_hb["thread"] = th
            return stop, th

        def on_disp_close() -> None:
            stop = captured_hb.get("stop")
            th = captured_hb.get("thread")
            self.assertIsNotNone(stop)
            self.assertIsNotNone(th)
            self.assertTrue(stop.is_set(), "shm_disp.close() 前必须先调用 beat_stop.set()")  # type: ignore[union-attr]
            self.assertFalse(th.is_alive(), "shm_disp.close() 前心跳线程必须已退出")  # type: ignore[union-attr]
            events.append("disp_close")

        shm_l = _MmapShm(h * w * 3)
        shm_r = _MmapShm(h * w * 3)
        shm_d = _MmapShm(stereo_worker.CTRL_BYTES + h * w * 4, on_close=on_disp_close)
        sem_ready = _FakeSem()
        sem_done = _FakeSem()

        def driver() -> None:
            ctrl = stereo_worker.control(shm_d.buf)  # type: ignore[arg-type]
            deadline = time.monotonic() + 5.0
            while float(ctrl[stereo_worker.PHASE]) != stereo_worker.PHASE_READY and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(stereo_worker.HEARTBEAT_S * 2.5)
            ctrl[stereo_worker.SEQ_REQ] = 1.0
            sem_ready.release()
            self.assertTrue(sem_done.acquire(5.0))
            self.assertEqual(int(ctrl[stereo_worker.SEQ_DONE]), 1)
            ctrl[stereo_worker.CTRL] = 1.0
            del ctrl
            sem_ready.release()

        prev_sig = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
        drv = threading.Thread(target=driver, daemon=True)
        drv.start()
        try:
            with mock.patch.object(
                stereo_worker, "_open_bus", return_value=(shm_l, shm_r, shm_d, sem_ready, sem_done)
            ), mock.patch.object(stereo_worker, "_start_heartbeat", new=spy_start_hb):
                rc = stereo_worker.run({"h": h, "w": w, "engine": "echo", "parent_pid": 0})
        finally:
            drv.join(timeout=5.0)
            if hasattr(signal, "SIGTERM") and prev_sig is not None:
                after_sig = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, prev_sig)
            else:
                after_sig = None

        self.assertEqual(rc, 0)
        self.assertEqual(events, ["disp_close"])
        if hasattr(signal, "SIGTERM"):
            self.assertEqual(after_sig, prev_sig, "run() 退出后必须恢复原有 SIGTERM 处理器")
        for shm in (shm_l, shm_r, shm_d):
            self.assertTrue(shm.closed)
            self.assertEqual(shm.close_errors, 0)
        self.assertTrue(sem_ready.closed and sem_done.closed)
        ctrl_snap = np.frombuffer(shm_d.snapshot, np.float32, stereo_worker.CTRL_FLOATS, 0)
        self.assertEqual(float(ctrl_snap[stereo_worker.PHASE]), stereo_worker.PHASE_EXITED)
        self.assertGreaterEqual(float(ctrl_snap[stereo_worker.HEARTBEAT]), 2.0)
        self.assertGreaterEqual(float(ctrl_snap[stereo_worker.MAIN_HEARTBEAT]), 2.0)

    def test_warmup_failure_does_not_leak_ctrl_or_trigger_buffer_error(self) -> None:
        h, w = 4, 8
        captured_hb: dict[str, object] = {}
        orig_start_hb = stereo_worker._start_heartbeat

        def spy_start_hb(ctrl: np.ndarray, alive: object):
            stop, th = orig_start_hb(ctrl, alive)
            captured_hb["stop"] = stop
            captured_hb["thread"] = th
            return stop, th

        class _BoomEngine:
            compiled = True
            compile_error = None

            def compute(self, _left: np.ndarray, _right: np.ndarray):
                raise RuntimeError("warmup boom")

        shm_l = _MmapShm(h * w * 3)
        shm_r = _MmapShm(h * w * 3)
        shm_d = _MmapShm(stereo_worker.CTRL_BYTES + h * w * 4)
        sem_ready = _FakeSem()
        sem_done = _FakeSem()
        with mock.patch.object(
            stereo_worker, "_open_bus", return_value=(shm_l, shm_r, shm_d, sem_ready, sem_done)
        ), mock.patch.object(stereo_worker, "_load_las2", return_value=_BoomEngine()), \
                mock.patch.object(stereo_worker, "_start_heartbeat", new=spy_start_hb):
            rc = stereo_worker.run({"h": h, "w": w, "engine": "las2", "parent_pid": 0})

        self.assertEqual(rc, 1)
        self.assertTrue(captured_hb["stop"].is_set())  # type: ignore[union-attr]
        self.assertFalse(captured_hb["thread"].is_alive())  # type: ignore[union-attr]
        for shm in (shm_l, shm_r, shm_d):
            self.assertEqual(shm.close_errors, 0, "预热异常栈帧不得滞留 ctrl 导致 BufferError")
            self.assertTrue(shm.closed)
        self.assertTrue(sem_ready.closed and sem_done.closed)
        ctrl_snap = np.frombuffer(shm_d.snapshot, np.float32, stereo_worker.CTRL_FLOATS, 0)
        self.assertEqual(float(ctrl_snap[stereo_worker.PHASE]), stereo_worker.PHASE_FAILED)

    def test_setup_failure_parent_gone_and_non_main_thread_exit_cleanly(self) -> None:
        h, w = 4, 8
        # 1) 共享内存过小导致 disparity() 在启动心跳线程前抛错，仍应释放已打开的 shm 与信号量。
        shm_l = _MmapShm(h * w * 3)
        shm_r = _MmapShm(h * w * 3)
        shm_d = _MmapShm(stereo_worker.CTRL_BYTES)  # 缺少视差区
        sem_ready = _FakeSem()
        sem_done = _FakeSem()
        with mock.patch.object(
            stereo_worker, "_open_bus", return_value=(shm_l, shm_r, shm_d, sem_ready, sem_done)
        ):
            with self.assertRaises(ValueError):
                stereo_worker.run({"h": h, "w": w, "engine": "echo", "parent_pid": 0})
        for shm in (shm_l, shm_r, shm_d):
            self.assertEqual(shm.close_errors, 0)
            self.assertTrue(shm.closed)
        self.assertTrue(sem_ready.closed and sem_done.closed)

        # 2) 预热期间父进程消失 -> _ParentGone -> 返回 0 且无 BufferError。
        shm_l2 = _MmapShm(h * w * 3)
        shm_r2 = _MmapShm(h * w * 3)
        shm_d2 = _MmapShm(stereo_worker.CTRL_BYTES + h * w * 4)
        sr2, sd2 = _FakeSem(), _FakeSem()
        with mock.patch.object(
            stereo_worker, "_open_bus", return_value=(shm_l2, shm_r2, shm_d2, sr2, sd2)
        ), mock.patch.object(stereo_worker, "_parent_alive", return_value=False):
            rc = stereo_worker.run({"h": h, "w": w, "engine": "echo", "delay_s": 0.25, "parent_pid": 999999})
        self.assertEqual(rc, 0)
        for shm in (shm_l2, shm_r2, shm_d2):
            self.assertEqual(shm.close_errors, 0)
            self.assertTrue(shm.closed)
        self.assertTrue(sr2.closed and sd2.closed)

        # 3) 非主线程进程内调用 run() 不得因 signal.signal 抛 ValueError，且正常关闭。
        shm_l3 = _MmapShm(h * w * 3)
        shm_r3 = _MmapShm(h * w * 3)
        shm_d3 = _MmapShm(stereo_worker.CTRL_BYTES + h * w * 4)
        sr3, sd3 = _FakeSem(), _FakeSem()
        ctrl3 = stereo_worker.control(shm_d3.buf)  # type: ignore[arg-type]
        ctrl3[stereo_worker.CTRL] = 1.0
        del ctrl3
        sr3.release()
        result: dict[str, object] = {}

        def run_bg() -> None:
            try:
                result["rc"] = stereo_worker.run({"h": h, "w": w, "engine": "echo", "parent_pid": 0})
            except BaseException as exc:  # noqa: BLE001
                result["err"] = exc

        with mock.patch.object(
            stereo_worker, "_open_bus", return_value=(shm_l3, shm_r3, shm_d3, sr3, sd3)
        ):
            th = threading.Thread(target=run_bg)
            th.start()
            th.join(timeout=5.0)
        self.assertFalse(th.is_alive())
        self.assertNotIn("err", result)
        self.assertEqual(result.get("rc"), 0)
        for shm in (shm_l3, shm_r3, shm_d3):
            self.assertEqual(shm.close_errors, 0)
            self.assertTrue(shm.closed)
        self.assertTrue(sr3.closed and sd3.closed)


class LAS2AOTITest(unittest.TestCase):
    """AOTInductor .pt2 加速包路径、元数据校验、按钮按需构建与 worker 模式上报。"""

    def test_padded_shape_and_inspect_validation(self) -> None:
        from neko_anyadance_body.backend import las2_aoti
        import json as _json

        self.assertEqual(las2_aoti.padded_shape((606, 1080)), (608, 1088))
        self.assertEqual(las2_aoti.padded_shape((608, 1088)), (608, 1088))
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "LAS2_M.pth"
            ckpt.write_bytes(b"fake-las2-weights-v1")
            aoti_d = Path(td) / "aoti"
            aoti_d.mkdir()
            with mock.patch.dict(
                os.environ,
                {"NEKO_LAS_AOTI_DIR": str(aoti_d), "NEKO_LAS_DISABLE": "0", "NEKO_LAS_DEVICE": "xpu"},
                clear=False,
            ):
                miss = las2_aoti.inspect_aoti_package((606, 1080), ckpt_path=str(ckpt))
                self.assertFalse(miss["exists"])
                self.assertFalse(miss["valid"])

                pt2_p, meta_p = las2_aoti.aoti_package_path((606, 1080), ckpt_path=str(ckpt))
                Path(pt2_p).write_bytes(b"")
                empty = las2_aoti.inspect_aoti_package((606, 1080), ckpt_path=str(ckpt))
                self.assertFalse(empty["valid"])
                self.assertEqual(empty["stale_reason"], "empty_pt2_file")

                Path(pt2_p).write_bytes(b"PK\x03\x04fake-pt2")
                fp = las2_aoti.ckpt_fingerprint(str(ckpt))
                assert fp is not None
                Path(meta_p).write_text(_json.dumps({
                    "format": las2_aoti.AOTI_FORMAT_TAG,
                    "padded_shape": [608, 1088],
                    "ckpt_sha256": fp[0],
                    "torch_version": "2.14.1+xpu",
                    "size_mb": 22.8,
                    "mae": 0.006,
                }), encoding="utf-8")
                ok = las2_aoti.inspect_aoti_package(
                    (606, 1080), ckpt_path=str(ckpt), expected_torch_version="2.14.1+xpu"
                )
                self.assertTrue(ok["exists"])
                self.assertTrue(ok["valid"])
                self.assertEqual(ok["mae"], 0.006)

                # PyTorch 升级后版本不匹配必须自动判为过期，回退 torch.compile
                stale_ver = las2_aoti.inspect_aoti_package(
                    (606, 1080), ckpt_path=str(ckpt), expected_torch_version="2.15.0+xpu"
                )
                self.assertFalse(stale_ver["valid"])
                self.assertIn("torch_version_mismatch", stale_ver["stale_reason"])

                # 实验性非标准格式（例如旧 aoti_zebin_v1）必须自动判为过期，不得静默加载
                Path(meta_p).write_text(_json.dumps({
                    "format": "aoti_zebin_v1",
                    "padded_shape": [608, 1088],
                    "ckpt_sha256": fp[0],
                    "torch_version": "2.14.1+xpu",
                }), encoding="utf-8")
                stale_fmt = las2_aoti.inspect_aoti_package(
                    (606, 1080), ckpt_path=str(ckpt), expected_torch_version="2.14.1+xpu"
                )
                self.assertFalse(stale_fmt["valid"])
                self.assertIn("format_mismatch", stale_fmt["stale_reason"])

                # 恢复有效元数据供后续 build_start 断言
                Path(meta_p).write_text(_json.dumps({
                    "format": las2_aoti.AOTI_FORMAT_TAG,
                    "padded_shape": [608, 1088],
                    "ckpt_sha256": fp[0],
                    "torch_version": "2.14.1+xpu",
                    "size_mb": 22.8,
                    "mae": 0.006,
                }), encoding="utf-8")

                # 未显式传 force=True 且包已有效时，build_start 直接返回 already_ready，不重复起编译
                with mock.patch.object(las2_aoti, "aoti_toolchain_missing", return_value=[]), \
                        mock.patch.object(las2_aoti, "torch_version_of", return_value="2.14.1+xpu"):
                    res = las2_aoti.las2_aoti_build_start((606, 1080), force=False, ckpt_path=str(ckpt))
                self.assertTrue(res["ok"])
                self.assertTrue(res["already_ready"])
                self.assertFalse(res["already_building"])

    def test_aoti_loader_uses_run_single_threaded_true(self) -> None:
        # 回归防线：PyTorch 2.14 XPU AOTI 在 run_single_threaded=False 时每帧会提交
        # ext_oneapi_submit_barrier() + sycl::event，导致 Arc A770 Level-Zero 随机 DEVICE_LOST。
        src = (ROOT / "backend" / "las2_aoti.py").read_text(encoding="utf-8")
        tree = ast.parse(src, filename="las2_aoti.py")
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "AOTIModelPackageLoader"
        ]
        self.assertGreaterEqual(len(calls), 2)
        for call in calls:
            self.assertGreaterEqual(len(call.args), 3)
            self.assertIsInstance(call.args[2], ast.Constant)
            self.assertIs(call.args[2].value, True)

    def test_build_start_rejects_when_toolchain_missing(self) -> None:
        from neko_anyadance_body.backend import las2_aoti

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "LAS2_M.pth"
            ckpt.write_bytes(b"fake-las2-weights")
            with mock.patch.dict(
                os.environ,
                {"NEKO_LAS_AOTI_DIR": td, "NEKO_LAS_SKIP_ONEAPI": "1", "NEKO_LAS_DISABLE": "0",
                 "NEKO_LAS_DEVICE": "xpu"},
                clear=False,
            ):
                res = las2_aoti.las2_aoti_build_start((606, 1080), ckpt_path=str(ckpt))
            self.assertFalse(res["ok"])
            self.assertEqual(res["reason"], "oneapi_toolchain_missing")
            self.assertFalse(res["aoti"]["can_build"])

    def test_merge_env_case_insensitive_replaces_mixed_case_path(self) -> None:
        from neko_anyadance_body.backend import las2_aoti

        env = {"Path": r"C:\Windows", "OTHER": "1"}
        las2_aoti.merge_env_case_insensitive(env, {"PATH": r"C:\MSVC;C:\Windows", "Include": r"C:\Inc"})
        if os.name == "nt":
            self.assertNotIn("Path", env)
            self.assertEqual(env["PATH"], r"C:\MSVC;C:\Windows")
            self.assertEqual(env["INCLUDE"], r"C:\Inc")
        self.assertEqual(env["OTHER"], "1")

    def test_worker_reports_aoti_accel_mode_in_control_block(self) -> None:
        h, w = 4, 8
        shm_l = _MmapShm(h * w * 3)
        shm_r = _MmapShm(h * w * 3)
        shm_d = _MmapShm(stereo_worker.CTRL_BYTES + h * w * 4)
        sem_ready, sem_done = _FakeSem(), _FakeSem()
        ctrl = stereo_worker.control(shm_d.buf)  # type: ignore[arg-type]
        ctrl[stereo_worker.CTRL] = 1.0
        del ctrl
        sem_ready.release()

        class _AotiEngine:
            compiled = True
            compile_error = None
            accel_mode = "aoti"

            def compute(self, left, right):
                return np.zeros((h, w), np.float32), {"upload": 0.1, "launch": 1.0, "sync": 0.2}

        with mock.patch.object(
            stereo_worker, "_open_bus", return_value=(shm_l, shm_r, shm_d, sem_ready, sem_done)
        ), mock.patch.object(stereo_worker, "_load_las2", return_value=_AotiEngine()) as load_spy:
            rc = stereo_worker.run({"h": h, "w": w, "engine": "las2", "parent_pid": 0})
        self.assertEqual(rc, 0)
        load_spy.assert_called_once()
        self.assertEqual(load_spy.call_args.kwargs.get("shape_hw"), (h, w))
        ctrl_snap = np.frombuffer(shm_d.snapshot, np.float32, stereo_worker.CTRL_FLOATS, 0)
        self.assertEqual(float(ctrl_snap[stereo_worker.BACKEND_MODE]), stereo_worker.MODE_AOTI)

    def test_nav_online_exposes_aoti_status_only_in_las2_mode(self) -> None:
        h_sgbm = Harness(armed=False, vz=0.0)
        h_sgbm.nav.cfg.stereo_backend = "sgbm"
        self.assertNotIn("aoti", h_sgbm.nav.stereo_backend_status())

        h_las2 = Harness(armed=False, vz=0.0)
        h_las2.nav.cfg.stereo_backend = "las2"
        sb = h_las2.nav.stereo_backend_status()
        self.assertIn("aoti", sb)
        self.assertIn("state", sb["aoti"])
        self.assertIn("can_build", sb["aoti"])


if __name__ == "__main__":
    unittest.main()

