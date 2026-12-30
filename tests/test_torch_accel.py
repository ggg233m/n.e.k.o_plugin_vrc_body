"""LAS2 设备抽象（NVIDIA CUDA / Intel XPU）：选卡、显存上限、致命错误识别、工具链判定。

全部用假 torch，不需要 GPU，也不需要装 torch。
"""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import las2_aoti, local_perception, stereo_backend, torch_accel
from neko_anyadance_body.backend.torch_accel import AccelDevice

GB = 10 ** 9


def fake_torch(*, cuda: int = 0, xpu: int = 0, total: int = 8 * GB) -> types.SimpleNamespace:
    calls: list[tuple] = []

    def api(kind: str, count: int) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            is_available=lambda: count > 0,
            device_count=lambda: count,
            set_device=lambda i: calls.append((kind, "set_device", i)),
            get_device_properties=lambda i: types.SimpleNamespace(total_memory=total),
            set_per_process_memory_fraction=lambda f, i: calls.append((kind, "fraction", round(f, 4), i)),
        )

    return types.SimpleNamespace(
        __version__="2.14.1+fake", calls=calls,
        cuda=api("cuda", cuda), xpu=api("xpu", xpu),
        device=lambda *a: a,
        backends=types.SimpleNamespace(cudnn=types.SimpleNamespace(benchmark=False)),
    )


def env(**kv: str | None):
    """设/删环境变量；值为 None 表示删掉。"""
    patcher = mock.patch.dict(os.environ, {k: v for k, v in kv.items() if v is not None}, clear=False)

    class _Ctx:
        def __enter__(self):
            patcher.start()
            for k, v in kv.items():
                if v is None:
                    os.environ.pop(k, None)

        def __exit__(self, *exc):
            patcher.stop()

    return _Ctx()


class ResolveDeviceTest(unittest.TestCase):
    def test_auto_prefers_cuda_then_xpu_and_never_cpu(self) -> None:
        with env(NEKO_LAS_DEVICE=None):
            self.assertEqual(torch_accel.resolve_device(fake_torch(cuda=1, xpu=1)), AccelDevice("cuda", 0))
            self.assertEqual(torch_accel.resolve_device(fake_torch(xpu=1)), AccelDevice("xpu", 0))
            with self.assertRaises(RuntimeError):
                torch_accel.resolve_device(fake_torch())

    def test_explicit_index_is_honoured_and_range_checked(self) -> None:
        with env(NEKO_LAS_DEVICE="cuda:1"):
            self.assertEqual(torch_accel.resolve_device(fake_torch(cuda=2)), AccelDevice("cuda", 1))
            with self.assertRaisesRegex(RuntimeError, "超出范围"):
                torch_accel.resolve_device(fake_torch(cuda=1))
            with self.assertRaisesRegex(RuntimeError, "不可用"):
                torch_accel.resolve_device(fake_torch(xpu=1))

    def test_bad_value_raises_instead_of_silently_switching(self) -> None:
        for bad in ("gpu", "cuda:", "cuda:x", "cpu:0"):
            with self.subTest(bad), env(NEKO_LAS_DEVICE=bad), self.assertRaises(ValueError):
                torch_accel.resolve_device(fake_torch(cuda=1))


class MemoryCapTest(unittest.TestCase):
    def test_cap_is_absolute_so_8gb_card_can_hold_the_model(self) -> None:
        # 回归防线：沿用 XPU 的 0.25 比例，8 GB 卡只剩 2 GB，比 LAS2 自身的 ~2.3 GB 还小。
        with env(NEKO_LAS_MEM_GB=None, NEKO_LAS_XPU_MEM_FRACTION=None):
            for total_gb in (6, 8, 12, 16, 24):
                frac = torch_accel.memory_fraction(AccelDevice("cuda"), total_gb * GB)
                assert frac is not None
                self.assertGreater(frac * total_gb, 2.3, total_gb)
                self.assertLessEqual(frac * total_gb, torch_accel.DEFAULT_MEM_GB + 1e-6)

    def test_overrides(self) -> None:
        dev = AccelDevice("cuda")
        with env(NEKO_LAS_MEM_GB="0"):
            self.assertIsNone(torch_accel.memory_fraction(dev, 8 * GB))
        with env(NEKO_LAS_MEM_GB="3"):
            self.assertAlmostEqual(torch_accel.memory_fraction(dev, 8 * GB), 0.375)
        # 旧的 XPU 变量只管 XPU
        with env(NEKO_LAS_MEM_GB=None, NEKO_LAS_XPU_MEM_FRACTION="0.25"):
            self.assertEqual(torch_accel.memory_fraction(AccelDevice("xpu"), 16 * GB), 0.25)
            self.assertAlmostEqual(torch_accel.memory_fraction(dev, 8 * GB), 0.525)

    def test_setup_selects_card_and_enables_cudnn_benchmark(self) -> None:
        torch = fake_torch(cuda=2)
        with env(NEKO_LAS_MEM_GB=None):
            self.assertEqual(torch_accel.setup_device(torch, AccelDevice("cuda", 1)), ("cuda", 1))
        self.assertEqual(torch.calls, [("cuda", "set_device", 1), ("cuda", "fraction", 0.525, 1)])
        self.assertTrue(torch.backends.cudnn.benchmark)


class FatalErrorTest(unittest.TestCase):
    def test_cuda_and_xpu_context_errors_are_fatal(self) -> None:
        for text in (
            "RuntimeError: CUDA error: unspecified launch failure",
            "OutOfMemoryError: CUDA out of memory. Tried to allocate 64.00 MiB.",
            "RuntimeError: cuDNN error: CUDNN_STATUS_EXECUTION_FAILED",
            "RuntimeError: level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)",
        ):
            self.assertTrue(torch_accel.is_fatal_error(text), text)
        for text in ("", "ValueError: shape mismatch", "RuntimeError: size of tensor a (3) must match"):
            self.assertFalse(torch_accel.is_fatal_error(text), text)


class CompileBlockerTest(unittest.TestCase):
    def test_missing_triton_blocks_cuda_only(self) -> None:
        with env(NEKO_LAS_COMPILE=None), mock.patch("importlib.util.find_spec", return_value=None):
            self.assertIn("triton", torch_accel.compile_blocker(AccelDevice("cuda")) or "")
            self.assertIsNone(torch_accel.compile_blocker(AccelDevice("xpu")))
        with env(NEKO_LAS_COMPILE="0"):
            self.assertIn("disabled", torch_accel.compile_blocker(AccelDevice("xpu")) or "")


class InstalledFlavorTest(unittest.TestCase):
    def _venv(self, td: str, body: str) -> str:
        site = Path(td) / "Lib" / "site-packages" / "torch"
        site.mkdir(parents=True)
        (site / "version.py").write_text(body, encoding="utf-8")
        exe = Path(td) / "Scripts" / "python.exe"
        exe.parent.mkdir()
        exe.write_bytes(b"")
        return str(exe)

    def test_reads_torch_build_without_importing_it(self) -> None:
        cases = {
            "cuda: Optional[str] = '13.0'\nxpu: Optional[str] = None\n": ("cuda", "13.0"),
            "cuda: Optional[str] = None\nxpu: Optional[str] = '20260100'\n": ("xpu", "20260100"),
            "cuda: Optional[str] = None\nxpu: Optional[str] = None\n": (None, None),
        }
        for body, want in cases.items():
            with self.subTest(want), tempfile.TemporaryDirectory() as td:
                exe = self._venv(td, body)
                self.assertEqual(torch_accel.torch_build_of(exe), want)
                if want[0]:
                    with env(NEKO_LAS_DEVICE=None):
                        self.assertEqual(torch_accel.installed_device_type(exe), want[0])


class AotiPerDeviceTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(las2_aoti, "_TOOLCHAIN_CACHE", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_packages_do_not_collide_and_xpu_name_is_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as td, env(NEKO_LAS_AOTI_DIR=td):
            ckpt = Path(td) / "w.pth"
            ckpt.write_bytes(b"w")
            xpu, _ = las2_aoti.aoti_package_path((606, 1080), ckpt_path=str(ckpt), device_type="xpu")
            cuda, _ = las2_aoti.aoti_package_path((606, 1080), ckpt_path=str(ckpt), device_type="cuda")
        self.assertTrue(os.path.basename(xpu).startswith("las2_m_608x1088_"))
        self.assertTrue(os.path.basename(cuda).startswith("las2_m_cuda_608x1088_"))

    def test_cuda_build_reports_what_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td, env(
            NEKO_LAS_AOTI_DIR=td, NEKO_LAS_DISABLE="0", NEKO_LAS_DEVICE="cuda", NEKO_LAS_SKIP_CUDA_TOOLKIT="1",
        ):
            ckpt = Path(td) / "w.pth"
            ckpt.write_bytes(b"w")
            res = las2_aoti.las2_aoti_build_start((606, 1080), ckpt_path=str(ckpt))
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "cuda_toolchain_missing")
        self.assertIn("CUDA Toolkit", res["error"])
        self.assertEqual(res["aoti"]["device_type"], "cuda")
        self.assertFalse(res["aoti"]["can_build"])
        self.assertTrue(res["aoti"]["toolchain_missing"])

    def test_explicit_interpreter_decides_device_and_toolchain(self) -> None:
        # 默认解释器是 CUDA 版、但调用方点名用另一个 XPU 环境编包：必须按后者判断。
        def flavor(exe: str | None = None) -> str:
            return "xpu" if exe == "xpu-python" else "cuda"

        seen: list[tuple] = []

        def missing(kind: str | None = None, exe: str | None = None) -> list[str]:
            seen.append((kind, exe))
            return ["x"]

        with tempfile.TemporaryDirectory() as td, env(NEKO_LAS_AOTI_DIR=td, NEKO_LAS_DISABLE="0"), \
                mock.patch.object(las2_aoti, "installed_device_type", side_effect=flavor), \
                mock.patch.object(las2_aoti, "aoti_toolchain_missing", side_effect=missing):
            ckpt = Path(td) / "w.pth"
            ckpt.write_bytes(b"w")
            res = las2_aoti.las2_aoti_build_start((606, 1080), ckpt_path=str(ckpt), python_exe="xpu-python")
        self.assertEqual(seen[0], ("xpu", "xpu-python"))
        self.assertEqual(res["reason"], "oneapi_toolchain_missing")

    def test_bare_interpreter_name_resolved_via_path_before_device_probe(self) -> None:
        # 只传命令名时必须先按 PATH 解析成绝对路径，再探测 torch 版本与工具链（且不解开符号链接）。
        with tempfile.TemporaryDirectory() as td:
            bin_dir = Path(td) / "venv" / ("Scripts" if os.name == "nt" else "bin")
            bin_dir.mkdir(parents=True)
            sp_dir = Path(td) / "venv" / ("Lib" if os.name == "nt" else "lib/python3.12") / "site-packages" / "torch"
            sp_dir.mkdir(parents=True)
            (sp_dir / "version.py").write_text(
                "__version__ = '2.14.1+xpu'\ncuda = None\nxpu = '20260100'\n", encoding="utf-8"
            )
            bare = "xpu-python.cmd" if os.name == "nt" else "xpu-python"
            exe = bin_dir / bare
            exe.write_text("", encoding="utf-8")
            if os.name != "nt":
                exe.chmod(0o755)
            ckpt = Path(td) / "w.pth"
            ckpt.write_bytes(b"w")
            seen_device_exe: list[str | None] = []
            seen_missing: list[tuple[str | None, str | None]] = []
            real_installed = las2_aoti.installed_device_type

            def spy_installed(py: str | None = None) -> str:
                seen_device_exe.append(py)
                return real_installed(py)

            def spy_missing(kind: str | None = None, py: str | None = None) -> list[str]:
                seen_missing.append((kind, py))
                return ["x"]

            with env(
                NEKO_LAS_AOTI_DIR=td, NEKO_LAS_DISABLE="0", NEKO_LAS_DEVICE=None,
                PATH=str(bin_dir) + os.pathsep + os.environ.get("PATH", ""),
            ), mock.patch.object(las2_aoti, "installed_device_type", side_effect=spy_installed), \
                    mock.patch.object(las2_aoti, "aoti_toolchain_missing", side_effect=spy_missing):
                res = las2_aoti.las2_aoti_build_start((64, 64), ckpt_path=str(ckpt), python_exe=bare)
            expected = os.path.abspath(str(exe))
            self.assertEqual(os.path.normcase(seen_device_exe[0] or ""), os.path.normcase(expected))
            self.assertEqual(seen_missing[0][0], "xpu")
            self.assertEqual(os.path.normcase(seen_missing[0][1] or ""), os.path.normcase(expected))
            self.assertEqual(res["reason"], "oneapi_toolchain_missing")

    def test_status_describes_the_requested_interpreter(self) -> None:
        # 默认 CUDA、点名 XPU，且只有 XPU 包：响应里的 already_ready 与 aoti 必须说的是同一个包。
        def flavor(exe: str | None = None) -> str:
            return "xpu" if exe == "xpu-python" else "cuda"

        def inspect(shape, *, device_type=None, **_kw):
            ok = device_type == "xpu"
            return {"valid": ok, "exists": ok, "shape": shape, "padded_shape": shape, "path": f"{device_type}.pt2",
                    "size_mb": None, "built_at": None, "build_s": None, "torch_version": None, "format": None,
                    "mae": None, "stale_reason": None, "device_type": device_type}

        with tempfile.TemporaryDirectory() as td, env(NEKO_LAS_AOTI_DIR=td, NEKO_LAS_DISABLE="0"), \
                mock.patch.dict(las2_aoti._BUILD_STATE, {"state": "idle"}), \
                mock.patch.object(las2_aoti, "installed_device_type", side_effect=flavor), \
                mock.patch.object(las2_aoti, "inspect_aoti_package", side_effect=inspect), \
                mock.patch.object(las2_aoti, "aoti_toolchain_missing", return_value=[]):
            ckpt = Path(td) / "w.pth"
            ckpt.write_bytes(b"w")
            res = las2_aoti.las2_aoti_build_start((606, 1080), ckpt_path=str(ckpt), python_exe="xpu-python")
            default = las2_aoti.las2_aoti_status((606, 1080), ckpt_path=str(ckpt))
            las2_aoti._BUILD_STATE.update(state="failed", python_exe="xpu-python")
            after_failure = las2_aoti.las2_aoti_status((606, 1080), ckpt_path=str(ckpt))
            named = las2_aoti.las2_aoti_status((606, 1080), ckpt_path=str(ckpt), python_exe="xpu-python")
        self.assertTrue(res["already_ready"])
        self.assertTrue(res["aoti"]["ready"])
        self.assertEqual(res["aoti"]["device_type"], "xpu")
        self.assertEqual(default["device_type"], "cuda")
        # 默认视图永远说默认 worker 的事，不管上次是谁编的
        self.assertEqual((after_failure["device_type"], after_failure["state"]), ("cuda", "idle"))
        self.assertEqual(named["device_type"], "xpu")

    def test_rejection_is_not_mixed_with_another_interpreters_failure(self) -> None:
        # 上次点名 XPU 编包失败，这次用默认 CUDA 被拒：设备、缺失清单、报错都只能说 CUDA 的事。
        def flavor(exe: str | None = None) -> str:
            return "xpu" if exe == "xpu-python" else "cuda"

        failed = {"state": "failed", "python_exe": "xpu-python", "error": "xpu boom", "log": ["xpu log"],
                  "started": 1.0, "done": 2.0}
        with tempfile.TemporaryDirectory() as td, env(NEKO_LAS_AOTI_DIR=td, NEKO_LAS_DISABLE="0"), \
                mock.patch.dict(las2_aoti._BUILD_STATE, failed), \
                mock.patch.object(las2_aoti, "installed_device_type", side_effect=flavor), \
                mock.patch.object(las2_aoti, "aoti_toolchain_missing", side_effect=lambda kind, _exe: [kind]):
            ckpt = Path(td) / "w.pth"
            missing_ckpt = las2_aoti.las2_aoti_build_start((606, 1080), ckpt_path=str(ckpt))
            ckpt.write_bytes(b"w")
            res = las2_aoti.las2_aoti_build_start((606, 1080), ckpt_path=str(ckpt))
            named = las2_aoti.las2_aoti_status((606, 1080), ckpt_path=str(ckpt), python_exe="xpu-python")
        self.assertEqual(res["reason"], "cuda_toolchain_missing")
        for view in (res["aoti"], missing_ckpt["aoti"]):
            self.assertEqual((view["device_type"], view["toolchain_missing"]), ("cuda", ["cuda"]))
            self.assertEqual((view["error"], view["log"], view["elapsed_s"]), (None, [], None))
        self.assertEqual((named["device_type"], named["error"], named["log"]), ("xpu", "xpu boom", ["xpu log"]))

    def test_same_interpreter_spelled_differently_is_still_the_same_build(self) -> None:
        exe = os.path.join(os.getcwd(), "venv", "python")
        failed = {"state": "failed", "python_exe": exe, "error": "boom", "started": 1.0, "done": 2.0}
        with tempfile.TemporaryDirectory() as td, env(NEKO_LAS_DEVICE="cpu", NEKO_LAS_AOTI_DIR=td), \
                mock.patch.dict(las2_aoti._BUILD_STATE, failed):
            for other in (os.path.join("venv", "python"), os.path.join("venv", "..", "venv", "python")):
                with self.subTest(other=other):
                    self.assertEqual(las2_aoti.las2_aoti_status((64, 64), python_exe=other)["error"], "boom")

    def test_package_from_another_torch_is_not_reported_ready(self) -> None:
        # cu126 / cu130 的包同名：换过 torch 后 worker 会拒绝旧包，状态和「已就绪」判断必须跟它一致。
        with tempfile.TemporaryDirectory() as td, env(NEKO_LAS_DEVICE="cuda", NEKO_LAS_AOTI_DIR=td), \
                mock.patch.object(las2_aoti, "cuda_device_arch", return_value="sm_86"), \
                mock.patch.dict(las2_aoti._BUILD_STATE, {"state": "idle", "python_exe": None}):
            ckpt = Path(td) / "w.pth"
            ckpt.write_bytes(b"w")
            pt2, meta = las2_aoti.aoti_package_path((64, 64), ckpt_path=str(ckpt))
            Path(pt2).write_bytes(b"pt2")
            Path(meta).write_text('{"torch_version": "2.14.1+cu126", "device_arch": "sm_86"}', encoding="utf-8")
            for installed, ready in (("2.14.1+cu130", False), ("2.14.1+cu126", True), (None, True)):
                with self.subTest(installed=installed), \
                        mock.patch.object(las2_aoti, "torch_version_of", return_value=installed):
                    view = las2_aoti.las2_aoti_status((64, 64), ckpt_path=str(ckpt))
                    self.assertEqual(view["ready"], ready)

    def test_cuda_package_from_another_gpu_arch_is_rejected(self) -> None:
        # CUDA AOTI 含架构绑定内核：换卡或异构双卡上 SM 版本不一致时，状态查询、非强制构建与运行时加载必须一致判为过期。
        with tempfile.TemporaryDirectory() as td, env(NEKO_LAS_DEVICE="cuda", NEKO_LAS_AOTI_DIR=td, NEKO_LAS_DISABLE="0"), \
                mock.patch.dict(las2_aoti._BUILD_STATE, {"state": "idle", "python_exe": None}), \
                mock.patch.object(las2_aoti, "_BUILD_THREAD", None):
            ckpt = Path(td) / "w.pth"
            ckpt.write_bytes(b"w")
            pt2, meta = las2_aoti.aoti_package_path((64, 64), ckpt_path=str(ckpt), arch="")
            Path(pt2).write_bytes(b"pt2")
            Path(meta).write_text(
                '{"format": "aoti_cuda_v1", "torch_version": "2.14.1+cu130", "device_arch": "sm_86"}',
                encoding="utf-8",
            )
            ok = las2_aoti.inspect_aoti_package(
                (64, 64), ckpt_path=str(ckpt), device_type="cuda",
                expected_torch_version="2.14.1+cu130", expected_device_arch="sm_86",
            )
            bad = las2_aoti.inspect_aoti_package(
                (64, 64), ckpt_path=str(ckpt), device_type="cuda",
                expected_torch_version="2.14.1+cu130", expected_device_arch="sm_89",
            )
            with mock.patch.object(las2_aoti, "torch_version_of", return_value="2.14.1+cu130"), \
                    mock.patch.object(las2_aoti, "cuda_device_arch", return_value="sm_89"), \
                    mock.patch.object(las2_aoti, "aoti_toolchain_missing", return_value=[]):
                status_mismatch = las2_aoti.las2_aoti_status((64, 64), ckpt_path=str(ckpt))
                with mock.patch.object(las2_aoti.threading, "Thread") as fake_thread:
                    build_res = las2_aoti.las2_aoti_build_start((64, 64), force=False, ckpt_path=str(ckpt))
                fake_thread.assert_called_once()
        self.assertTrue(ok["valid"])
        self.assertFalse(bad["valid"])
        self.assertIn("device_arch_mismatch", bad["stale_reason"] or "")
        self.assertFalse(status_mismatch["ready"])
        self.assertIn("device_arch_mismatch", status_mismatch["stale_reason"] or "")
        self.assertFalse(build_res["already_ready"])

    def test_cuda_device_arch_follows_requested_index_and_pci_order(self) -> None:
        with mock.patch.object(torch_accel, "_probe_cuda_caps", return_value=("sm_86", "sm_89")):
            with env(NEKO_LAS_DEVICE=None, CUDA_DEVICE_ORDER=None, CUDA_VISIBLE_DEVICES=None):
                self.assertEqual(torch_accel.cuda_device_arch(), "sm_86")
            with env(NEKO_LAS_DEVICE="cuda:1", CUDA_DEVICE_ORDER=None, CUDA_VISIBLE_DEVICES=None):
                self.assertEqual(torch_accel.cuda_device_arch(), "sm_89")
            with env(NEKO_LAS_DEVICE="cuda:0", CUDA_DEVICE_ORDER=None, CUDA_VISIBLE_DEVICES="1,0"):
                self.assertEqual(torch_accel.cuda_device_arch(), "sm_89")
            with env(NEKO_LAS_DEVICE="cuda:1", CUDA_DEVICE_ORDER=None, CUDA_VISIBLE_DEVICES="1,0"):
                self.assertEqual(torch_accel.cuda_device_arch(), "sm_86")
            with env(NEKO_LAS_DEVICE="cuda:1", CUDA_DEVICE_ORDER=None, CUDA_VISIBLE_DEVICES="1"):
                self.assertIsNone(torch_accel.cuda_device_arch())
            for unmappable in ("", "GPU-1234", "0,-1", "0,5", "0,0", "²"):
                with self.subTest(cvd=unmappable), env(
                    NEKO_LAS_DEVICE="cuda:0", CUDA_DEVICE_ORDER=None, CUDA_VISIBLE_DEVICES=unmappable
                ):
                    self.assertIsNone(torch_accel.cuda_device_arch())
            with env(NEKO_LAS_DEVICE="cuda:²", CUDA_DEVICE_ORDER=None, CUDA_VISIBLE_DEVICES=None):
                with self.assertRaises(ValueError):
                    torch_accel.requested_device()
            with env(NEKO_LAS_DEVICE="cuda:1", CUDA_DEVICE_ORDER="FASTEST_FIRST", CUDA_VISIBLE_DEVICES=None):
                self.assertIsNone(torch_accel.cuda_device_arch())
            with env(NEKO_LAS_DEVICE="xpu", CUDA_DEVICE_ORDER=None, CUDA_VISIBLE_DEVICES=None):
                self.assertIsNone(torch_accel.cuda_device_arch())

    def test_probe_failure_can_recover(self):
        with mock.patch.object(torch_accel, "_CUDA_CAPS_PROBED", False), \
                mock.patch.object(torch_accel, "_CUDA_CAPS_CACHE", ()), \
                mock.patch.object(torch_accel.shutil, "which", return_value="nvidia-smi"), \
                mock.patch.object(torch_accel, "nvidia_present", return_value=True), \
                mock.patch.object(subprocess, "run", side_effect=[
                    OSError("暂不可用"), subprocess.CompletedProcess([], 0, stdout="8.9\n"),
                ]) as probe:
            self.assertEqual(torch_accel._probe_cuda_caps(), ())
            self.assertEqual(torch_accel._probe_cuda_caps(), ("sm_89",))
            self.assertEqual(torch_accel._probe_cuda_caps(), ("sm_89",))
            self.assertEqual(probe.call_count, 2)

    def test_cuda_package_requires_arch_and_uses_separate_paths(self):
        with tempfile.TemporaryDirectory() as td, env(NEKO_LAS_AOTI_DIR=td):
            ckpt = Path(td) / "w.pth"
            ckpt.write_bytes(b"w")
            args = dict(device_type="cuda", ckpt_path=str(ckpt))
            paths = [las2_aoti.aoti_package_path((64, 64), arch=a, **args) for a in ("sm_86", "sm_89")]
            self.assertNotEqual(paths[0], paths[1])
            package, meta = paths[0]
            Path(package).write_bytes(b"pt2")
            for payload in (None, '{"format":"aoti_cuda_v1","device_arch":""}'):
                if payload:
                    Path(meta).write_text(payload, encoding="utf-8")
                result = las2_aoti.inspect_aoti_package((64, 64), expected_device_arch="sm_86", **args)
                self.assertFalse(result["valid"])

    def test_cuda_checks_python_build_and_real_triton_files(self):
        with env(NEKO_LAS_DEVICE="cuda", NEKO_LAS_SKIP_CUDA_TOOLKIT=None), \
                mock.patch.object(las2_aoti, "torch_build_of", return_value=("xpu", "20260100")), \
                mock.patch.object(las2_aoti, "find_cuda_toolkit") as toolkit:
            self.assertIn("PyTorch", las2_aoti.aoti_toolchain_missing("cuda")[0])
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                las2_aoti.aoti_build_env()
            toolkit.assert_not_called()
        with env(NEKO_LAS_PYTHON="python", NEKO_LAS_COMPILE="1"), \
                mock.patch.object(torch_accel.shutil, "which", return_value=sys.executable), \
                mock.patch.object(torch_accel, "cuda_device_arch", return_value="sm_86") as arch, \
                mock.patch("importlib.util.find_spec", return_value=types.SimpleNamespace(origin=None)):
            self.assertEqual(torch_accel.las2_python(), sys.executable)
            self.assertIn("triton_missing", torch_accel.compile_blocker(AccelDevice("cuda")))
            arch.return_value = "sm_61"
            self.assertIn("unsupported_arch", torch_accel.compile_blocker(AccelDevice("cuda")))

    def test_probe_cuda_caps_preserves_index_for_unparseable_lines(self) -> None:
        import subprocess as _sp
        fake = _sp.CompletedProcess(args=[], returncode=0, stdout="[N/A]\n8.9\n", stderr="")
        with mock.patch.object(torch_accel, "_CUDA_CAPS_PROBED", False), \
                mock.patch.object(torch_accel, "_CUDA_CAPS_CACHE", ()), \
                mock.patch.object(torch_accel.shutil, "which", return_value="nvidia-smi"), \
                mock.patch.object(torch_accel, "nvidia_present", return_value=True), \
                mock.patch.object(_sp, "run", return_value=fake), \
                env(CUDA_DEVICE_ORDER=None, CUDA_VISIBLE_DEVICES=None):
            self.assertEqual(torch_accel._probe_cuda_caps(), ("", "sm_89"))
            self.assertIsNone(torch_accel.cuda_device_arch(0))
            self.assertEqual(torch_accel.cuda_device_arch(1), "sm_89")

    def test_compile_threads_follow_the_requested_interpreter(self) -> None:
        with mock.patch.object(las2_aoti, "installed_device_type",
                               side_effect=lambda exe=None: "xpu" if exe == "xpu-python" else "cuda"):
            self.assertLessEqual(las2_aoti.compile_threads(), 8)
            self.assertEqual(las2_aoti.compile_threads("xpu-python"), 16)

    def test_toolkit_major_must_match_torch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "v12.8"
            (home / "include" / "crt").mkdir(parents=True)
            (home / "include" / "crt" / "host_defines.h").write_text("")
            (home / "lib" / "x64").mkdir(parents=True)
            (home / "lib" / "x64" / "cudart.lib").write_bytes(b"")
            with mock.patch.object(las2_aoti, "_cuda_toolkit_candidates", return_value=[str(home)]):
                self.assertEqual(las2_aoti.find_cuda_toolkit("12.6"), str(home))
                self.assertIsNone(las2_aoti.find_cuda_toolkit("13.0"))

    def test_child_env_for_cuda(self) -> None:
        with env(NEKO_LAS_DEVICE="cuda", TORCHINDUCTOR_COMPILE_THREADS=None, CUDA_DEVICE_ORDER=None):
            child = stereo_backend._las2_env()
        self.assertLessEqual(int(child["TORCHINDUCTOR_COMPILE_THREADS"]), 8)
        self.assertEqual(child["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")


    @mock.patch.object(las2_aoti, "torch_build_of", return_value=("cuda", "13.0"))
    def test_build_env_uses_same_device_numbering_as_runtime(self, _build) -> None:
        with tempfile.TemporaryDirectory() as td:
            with env(NEKO_LAS_DEVICE="cuda", NEKO_LAS_AOTI_DIR=td, CUDA_DEVICE_ORDER=None):
                self.assertEqual(las2_aoti.aoti_build_env()["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
            with env(NEKO_LAS_DEVICE="cuda", NEKO_LAS_AOTI_DIR=td, CUDA_DEVICE_ORDER="FASTEST_FIRST"):
                self.assertEqual(las2_aoti.aoti_build_env()["CUDA_DEVICE_ORDER"], "FASTEST_FIRST")

    @contextlib.contextmanager
    def _stuck_build(self, *, limit_s: float, leader_exits: bool = False):
        """起一次注定卡住的编包：组长一行不写，孙进程（像编译池那样）握着 stderr 并不停写心跳文件。"""
        real_popen = las2_aoti._subprocess.Popen
        with tempfile.TemporaryDirectory() as td, env(NEKO_LAS_DEVICE="cpu", NEKO_LAS_AOTI_DIR=td), \
                mock.patch.object(las2_aoti, "_BUILD_MIN_TIMEOUT_S", limit_s), \
                mock.patch.dict(las2_aoti._BUILD_STATE), \
                mock.patch.object(las2_aoti, "_BUILD_THREAD", None):
            beat = Path(td) / "beat"
            pool = f"import time\nwhile True:\n    open({str(beat)!r}, 'ab').write(b'.'); time.sleep(0.05)\n"
            code = (f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {pool!r}])\n"
                    + ("" if leader_exits else "time.sleep(60)\n"))

            def stuck_child(args, **kw):
                if "backend.las2_aoti" not in args:      # Windows 上收尸要起 taskkill，放行
                    return real_popen(args, **kw)
                return real_popen([sys.executable, "-c", code], **kw)

            ckpt = Path(td) / "w.pth"
            ckpt.write_bytes(b"w")
            las2_aoti._BUILD_STOP.clear()
            with mock.patch.object(las2_aoti._subprocess, "Popen", side_effect=stuck_child):
                las2_aoti._BUILD_THREAD = threading.Thread(
                    target=las2_aoti._run_aoti_build_worker, daemon=True,
                    args=((64, 64), str(ckpt), sys.executable, limit_s))
                las2_aoti._BUILD_THREAD.start()
                try:
                    deadline = time.monotonic() + 15.0
                    while not beat.exists() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue(beat.exists(), "测试用的孙进程没起来")
                    yield las2_aoti._BUILD_THREAD
                    size = beat.stat().st_size
                    time.sleep(0.5)
                    self.assertEqual(beat.stat().st_size, size, "孙进程还活着")
                finally:
                    # 断言失败也要收干净：否则构建线程会在补丁撤掉之后改真的 _BUILD_STATE，连累后面的测试。
                    las2_aoti.stop_las2_aoti_build()
                    las2_aoti._BUILD_THREAD.join(10.0)
                    las2_aoti._BUILD_STOP.clear()

    def test_silent_build_child_times_out_and_whole_tree_dies(self) -> None:
        with self._stuck_build(limit_s=2.0) as thread:
            thread.join(20.0)
            self.assertFalse(thread.is_alive(), "静默的编包子进程把构建线程卡死了")
            self.assertEqual(las2_aoti._BUILD_STATE["state"], "failed")
            self.assertIn("超过上限", las2_aoti._BUILD_STATE["error"])

    def test_stop_returns_quickly_and_whole_tree_dies(self) -> None:
        with self._stuck_build(limit_s=60.0) as thread:
            t0 = time.monotonic()
            las2_aoti.stop_las2_aoti_build()
            self.assertLess(time.monotonic() - t0, 4.0)
            thread.join(10.0)
            self.assertFalse(thread.is_alive())
            self.assertIn("已取消", las2_aoti._BUILD_STATE["error"])
            self.assertIsNone(las2_aoti._BUILD_PROC)
            las2_aoti.stop_las2_aoti_build()             # 可重复调

    def test_stop_still_kills_the_pool_when_the_leader_died_first(self) -> None:
        # Windows 上未重定向 stderr 的孙进程同样继承管道写端，组长退出后仍靠 Job Object 收掉。
        with self._stuck_build(limit_s=60.0, leader_exits=True) as thread:
            time.sleep(0.3)                              # 等组长退出；它此时未被回收
            self.assertTrue(thread.is_alive())
            las2_aoti.stop_las2_aoti_build()
            thread.join(10.0)
            self.assertFalse(thread.is_alive())

    def test_stop_during_spawn_is_not_lost(self) -> None:
        # 取消落在 Popen 与登记之间：stop 看不到 proc，构建线程必须自己发现。
        real_popen = las2_aoti._subprocess.Popen
        started = []

        def spawn_then_stop(args, **kw):
            if "backend.las2_aoti" not in args:
                return real_popen(args, **kw)
            started.append(real_popen([sys.executable, "-c", "import time; time.sleep(60)"], **kw))
            las2_aoti._BUILD_STOP.set()
            return started[0]

        with tempfile.TemporaryDirectory() as td, env(NEKO_LAS_DEVICE="cpu", NEKO_LAS_AOTI_DIR=td), \
                mock.patch.dict(las2_aoti._BUILD_STATE), \
                mock.patch.object(las2_aoti._subprocess, "Popen", side_effect=spawn_then_stop):
            ckpt = Path(td) / "w.pth"
            ckpt.write_bytes(b"w")
            las2_aoti._BUILD_STOP.clear()
            t = threading.Thread(target=las2_aoti._run_aoti_build_worker, daemon=True,
                                 args=((64, 64), str(ckpt), sys.executable, 60.0))
            t.start()
            try:
                t.join(15.0)
                self.assertFalse(t.is_alive())
                self.assertIn("已取消", las2_aoti._BUILD_STATE["error"])
                self.assertIsNotNone(started[0].poll())
            finally:
                for proc in started:
                    proc.kill()
                t.join(10.0)
                las2_aoti._BUILD_STOP.clear()


@unittest.skipIf(os.name == "nt", "Windows 的命名信号量随最后一个句柄消失")
class PosixSemaphoreTest(unittest.TestCase):
    def test_unlinked_semaphore_keeps_working_but_leaves_no_name(self) -> None:
        name = f"neko_test_{os.getpid()}"
        a = stereo_backend.NamedSemaphore.create(name)
        b = stereo_backend.NamedSemaphore.open(name)
        a.unlink()
        self.assertTrue(a.release())
        self.assertTrue(b.acquire(1.0))
        with self.assertRaises(OSError):
            stereo_backend.NamedSemaphore.open(name)
        a.close()
        b.close()


class ParentGoneTest(unittest.TestCase):
    def test_worker_exits_even_if_main_thread_is_blocked(self) -> None:
        code = (
            "import time, numpy as np\n"
            "from backend import stereo_worker as w\n"
            "w.PARENT_GONE_GRACE_S = 0.3\n"
            "w._start_heartbeat(np.zeros(32, np.float32), lambda: False)\n"
            "time.sleep(60)\n"
        )
        root = Path(torch_accel.PROJECT_DIR)
        rc = subprocess.run([sys.executable, "-c", code], cwd=root, timeout=30).returncode
        self.assertEqual(rc, 0)


class OrtPreloadTest(unittest.TestCase):
    def test_preload_runs_once_and_captures_printed_diagnostics(self) -> None:
        count = []

        def preload_dlls() -> None:
            count.append(1)
            print("Failed to load cudnn64_9.dll")

        ort = types.SimpleNamespace(preload_dlls=preload_dlls)
        with mock.patch.dict(local_perception._ORT_CUDA_DLLS, clear=True), \
                mock.patch.dict(os.environ, {}, clear=False), mock.patch.object(sys, "stdout"):
            first = local_perception.preload_cuda_dlls(ort)
            second = local_perception.preload_cuda_dlls(ort)
        self.assertEqual(len(count), 1)
        self.assertIn("cudnn64_9.dll", first or "")
        self.assertEqual(first, second)

    def _cuda_error(self, error: str, printed: str) -> str:
        """让 CUDA Session 抛 ``error``、preload 打印 ``printed``，返回状态里留下的那句话。"""
        def session(*_args, **_kw):
            raise RuntimeError(error)

        ort = types.SimpleNamespace(
            get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
            InferenceSession=session,
            preload_dlls=lambda: print(printed),
        )
        base = Path(torch_accel.PROJECT_DIR) / "models" / "person_detect_v1.3_s" / "person_detect_v1.3_s_"
        # _ORT_IMPORT 也要隔离：不然用到的可能是别的测试缓存的 ORT，假 ORT 也会漏给后面的测试。
        with mock.patch.dict(local_perception._ORT_CUDA_DLLS, clear=True), \
                mock.patch.dict(local_perception._ORT_IMPORT, clear=True), \
                mock.patch.dict(os.environ, {}, clear=False), mock.patch.dict(sys.modules, {"onnxruntime": ort}):
            det = local_perception.OpenVinoLocalDetector(
                model_path=f"{base}model.onnx", labels_path=f"{base}labels.json", onnxruntime_cuda="prefer")
        return det._onnx_cuda_error or ""

    def test_preload_note_survives_a_long_session_error(self) -> None:
        text = self._cuda_error("E" * 1000, "Failed to load cudnn64_9.dll")
        self.assertIn("cudnn64_9.dll", text)
        self.assertIn("RuntimeError", text)

    def test_preload_note_keeps_dll_name_behind_a_long_path(self) -> None:
        folder = "C:\\Program Files\\" + "very long folder\\" * 12
        for error in ("short", "E" * 1000):
            with self.subTest(error=error[:5]):
                text = self._cuda_error(error, f"Failed to load {folder}cudnn64_9.dll: Could not find module")
                self.assertIn("Failed to load cudnn64_9.dll: Could not find module", text)
                self.assertIn("RuntimeError", text)

    def test_path_redaction_stops_at_dll_before_cuda_label(self):
        raw = r"C:\Program Files\NVIDIA\cudnn64_9.dll missing CUDA/cuDNN"
        self.assertEqual(local_perception._DLL_DIR_RE.sub("", raw), "cudnn64_9.dll missing CUDA/cuDNN")

    def test_detector_selfcheck_runs_openvino_fallback(self):
        from neko_anyadance_body.backend import gpu_selfcheck
        detector = mock.Mock(_infer=None)
        detector.status.return_value = {"runtime": "openvino", "available": True}
        with mock.patch.object(local_perception, "OpenVinoLocalDetector", return_value=detector), \
                mock.patch.object(local_perception, "preload_inference_runtime", return_value={}):
            self.assertFalse(gpu_selfcheck.check_detector())
        self.assertEqual(detector._run_openvino.call_count, 20)

    def test_old_onnxruntime_without_preload_is_fine(self) -> None:
        with mock.patch.dict(local_perception._ORT_CUDA_DLLS, clear=True), \
                mock.patch.dict(os.environ, {}, clear=False):
            self.assertIsNone(local_perception.preload_cuda_dlls(types.SimpleNamespace()))


if __name__ == "__main__":
    unittest.main()
