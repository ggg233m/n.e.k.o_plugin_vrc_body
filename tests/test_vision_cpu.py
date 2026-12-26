"""视觉 CPU 优化的等价性和缓存生命周期。"""
import unittest
from unittest import mock

import numpy as np

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import nav_mapping, vision
from research.tools import wgc_capture


class VisionCpuTests(unittest.TestCase):
    def test_worker_passes_original_frame_without_geometry(self):
        runtime = mock.Mock()
        worker = vision.VisionWorker(runtime, object(), clock=lambda: 1.0)
        frame = np.zeros((30, 40, 3), dtype=np.uint8)
        runtime.process_frame.side_effect = lambda *a, **kw: worker._stop.set()
        worker.queue.put_nowait(vision.CapturedFrame(frame, 0.9, 1))
        with mock.patch.object(worker, "_record_error", side_effect=AssertionError):
            worker._process_loop()
        runtime.process_frame.assert_called_once_with(frame, observed_at=0.9, source_obscured=False)

    def test_padded_bgra_is_detached(self):
        try:
            import cv2
        except ImportError:
            cv2 = None
        for backend in (None, cv2):
            raw = np.arange(7 * 16 * 4, dtype=np.uint8).reshape(7, 16, 4)
            expected = raw[:, :11, :3][:, :, ::-1].copy()
            rgb = wgc_capture._bgra_to_rgb(raw[:, :11], backend)
            raw.fill(0)
            np.testing.assert_array_equal(rgb, expected)

    def test_jpeg_unchanged(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("未安装 Pillow")
        for dtype in (np.uint8, np.float32):
            frame = np.arange(21 * 31 * 3).reshape(21, 31, 3).astype(dtype)[:, ::-1]
            old = Image.fromarray(frame.astype(np.uint8))
            self.assertEqual(vision.encode_frame_jpeg(frame, max_width=15),
                             vision.encode_frame_jpeg(old, max_width=15))

    def test_grid_matches_mgrid(self):
        for h, w, step in [(13, 21, 2), (12, 20, 1), (13, 21, 3)]:
            grid = nav_mapping._stereo_grid(h, w, step)
            self.assertIs(grid, nav_mapping._stereo_grid(h, w, step))
            for axis, expected in zip(grid, np.mgrid[:h:step, :w:step]):
                np.testing.assert_array_equal(axis, expected)
                self.assertFalse(axis.flags.writeable)
