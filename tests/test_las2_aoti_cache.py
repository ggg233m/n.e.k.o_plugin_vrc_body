"""只在状态轮询中缓存编译工具链探测，构建和加速包检查仍以现场为准。"""
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import las2_aoti


class ToolchainCacheTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.ckpt = str(Path(directory) / "weights.pth")
        Path(self.ckpt).write_bytes(b"test")
        self.enterContext(mock.patch.dict(os.environ, NEKO_LAS_AOTI_DIR=directory, NEKO_LAS_DISABLE="0"))
        self.enterContext(mock.patch.object(las2_aoti, "_TOOLCHAIN_CACHE", None))
        self.device = self.enterContext(mock.patch.object(las2_aoti, "installed_device_type", return_value="xpu"))
        self.probe = self.enterContext(mock.patch.object(las2_aoti, "aoti_toolchain_missing", return_value=[]))

    def status(self, python_exe=None):
        return las2_aoti.las2_aoti_status((606, 1080), ckpt_path=self.ckpt, python_exe=python_exe)

    def test_polling_reuses_probe_but_checks_package_and_disable_switch(self):
        self.assertFalse(self.status()["ready"])
        package, meta = las2_aoti.aoti_package_path((606, 1080), ckpt_path=self.ckpt, device_type="xpu")
        Path(package).write_bytes(b"test")
        self.assertFalse(self.status()["ready"])
        Path(meta).write_text('{"format": "' + las2_aoti.AOTI_FORMAT_TAG + '"}', encoding="utf-8")
        self.assertTrue(self.status()["ready"])
        self.assertTrue(self.status()["can_build"])
        os.environ["NEKO_LAS_DISABLE"] = "1"
        self.assertFalse(self.status()["can_build"])
        self.probe.assert_called_once()
        self.assertEqual(self.probe.call_args.args[0], "xpu")

    def test_environment_change_and_expiration_invalidate_negative_result(self):
        with mock.patch.object(las2_aoti, "time") as clock:
            clock.monotonic.return_value = 10.0
            self.probe.return_value = ["Intel oneAPI"]
            self.assertFalse(self.status()["toolchain_available"])
            self.assertEqual(self.status()["toolchain_missing"], ["Intel oneAPI"])
            self.probe.assert_called_once()
            os.environ["NEKO_ONEAPI_SETVARS"] = self.ckpt + ".bat"
            self.assertFalse(self.status()["toolchain_available"])
            self.assertEqual(self.probe.call_count, 2)
            self.device.return_value = "cuda"
            self.probe.return_value = ["CUDA Toolkit"]
            self.assertEqual(self.status()["toolchain_missing"], ["CUDA Toolkit"])
            self.assertEqual(self.probe.call_count, 3)
            os.environ["CUDA_HOME"] = str(Path(self.ckpt).parent)
            self.assertEqual(self.status()["toolchain_missing"], ["CUDA Toolkit"])
            self.assertEqual(self.probe.call_count, 4)
            self.status(python_exe="other-python")
            self.assertEqual(self.probe.call_count, 5)
            self.probe.return_value = []
            clock.monotonic.return_value += las2_aoti._TOOLCHAIN_TTL_S
            self.assertTrue(self.status(python_exe="other-python")["toolchain_available"])
            self.assertEqual(self.probe.call_count, 6)

    def test_build_rechecks_toolchain_and_updates_status(self):
        self.assertTrue(self.status()["can_build"])
        self.probe.return_value = ["Intel oneAPI"]
        with mock.patch.object(las2_aoti.threading, "Thread") as thread:
            result = las2_aoti.las2_aoti_build_start((606, 1080), ckpt_path=self.ckpt)
            thread.assert_not_called()
        self.assertEqual(result["reason"], "oneapi_toolchain_missing")
        self.assertFalse(result["aoti"]["can_build"])
        self.assertEqual(result["aoti"]["toolchain_missing"], ["Intel oneAPI"])
        self.assertFalse(self.status()["toolchain_available"])
        self.assertEqual(self.probe.call_count, 2)
