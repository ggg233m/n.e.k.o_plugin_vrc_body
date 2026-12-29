"""视觉 CPU 优化的等价性和缓存生命周期。"""
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import nav_mapping, vision
from research.tools import wgc_capture


class VisionCpuTests(unittest.TestCase):
    def test_detector_writes_contiguous_tensor_without_changing_pixels(self):
        detector = vision.OpenVinoLocalDetector(infer=lambda _: (), input_width=41, input_height=33)
        rng = np.random.default_rng(7)
        frame = rng.integers(0, 256, (61, 83, 3), dtype=np.uint8)[:, ::-1]
        frame.flags.writeable = False
        for layout in ("NCHW", "NHWC"):
            detector._input_layout = layout
            previous = None
            for rgb in (frame, frame.astype(np.float64) * 0.123, np.zeros_like(frame)):
                with self.subTest(layout=layout, dtype=rgb.dtype):
                    resized = cv2.resize(rgb, (41, 33), interpolation=cv2.INTER_LINEAR)
                    expected = resized.astype(np.float32) / 255.0
                    if layout == "NCHW":
                        expected = expected.transpose(2, 0, 1)
                    actual = detector._preprocess(rgb)
                    self.assertTrue(actual.flags.c_contiguous)
                    self.assertEqual(actual.dtype, np.float32)
                    np.testing.assert_array_equal(actual, expected[None])
                    if previous is not None:
                        self.assertIs(previous, actual)
                    previous = actual

    def test_numpy_resize_and_detector_buffers_are_independent(self):
        # 没有 OpenCV/Pillow 的后备路径会给出浮点缩放结果，仍须先转 float32 再除。
        a, b = (vision.OpenVinoLocalDetector(infer=lambda _: (), input_width=41, input_height=33)
                for _ in range(2))
        frame = np.arange(53 * 77 * 3, dtype=np.uint8).reshape(53, 77, 3)
        resized = a._resize_bilinear(np, frame, 41, 33)
        expected = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        with mock.patch.dict(sys.modules, {"cv2": None, "PIL": None}):
            first = a._preprocess(frame)
            second = b._preprocess(np.zeros_like(frame))
        self.assertFalse(np.shares_memory(first, second))
        np.testing.assert_array_equal(first, expected)

    def test_stereo_points_match_two_stage_filter_in_original_order(self):
        rng = np.random.default_rng(11)
        for dtype in (np.float32, np.float64, np.int16):
            disp = rng.uniform(-5, 80, (43, 79)).astype(dtype)[:, ::-1]
            disp[0, :6] = [0, 1, 2, 4, 10, 20]
            if np.issubdtype(dtype, np.floating):
                disp[3, :3] = [np.nan, np.inf, -np.inf]
            for step in (1, 2, 3):
                with self.subTest(dtype=dtype, step=step):
                    # 旧版先去掉无效视差，再按深度筛选，边界为 (0.5, 5.0]。
                    d = disp[::step, ::step]
                    v, u = np.mgrid[:43:step, :79:step]
                    ok = np.isfinite(d) & (d > 1.0)
                    z = 10.0 / d[ok]
                    keep = (z > 0.5) & (z <= 5.0)
                    z = z[keep]
                    x = (u[ok][keep] - 39.75) * z / 100.0
                    y = (v[ok][keep] - 21.0) * z / 100.0
                    expected = np.column_stack([z, -x, -y]).astype(np.float32)
                    actual = nav_mapping.stereo_points(
                        None, None, disp=disp, step=step, fx=100.0, cx=39.75, cy=21.0,
                        baseline_m=0.1, min_range_m=0.5, max_range_m=5.0,
                    )
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_worker_passes_original_frame_without_geometry(self):
        runtime = mock.Mock()
        worker = vision.VisionWorker(runtime, object(), clock=lambda: 1.0)
        frame = np.zeros((30, 40, 3), dtype=np.uint8)
        runtime.process_frame.side_effect = lambda *a, **kw: worker._stop.set()
        worker.queue.put_nowait(vision.CapturedFrame(frame, 0.9, 1))
        with mock.patch.object(worker, "_record_error", side_effect=AssertionError):
            worker._process_loop()
        runtime.process_frame.assert_called_once_with(
            frame, observed_at=0.9, source_obscured=False, return_snapshot=False,
        )

    def test_worker_keeps_pair_and_callback_without_extra_snapshot(self):
        now = [10.0]
        detector = mock.Mock()
        detector.status.return_value = {"available": True}
        detector.observe.return_value = vision.VisionObservation(
            source="local", observed_at=10.0, frame_id="local-1",
            entities=({"id": "p1", "label": "person", "confidence": 0.9, "bbox": [0.1, 0.2, 0.5, 0.8]},),
        )
        callback = mock.Mock()
        runtime = vision.VisionRuntime(
            detector=detector, clock=lambda: now[0], detect_interval_s=0.5, observation_callback=callback,
        )
        frame = np.zeros((40, 60, 3), np.uint8)
        with mock.patch.object(runtime.store, "snapshot", wraps=runtime.store.snapshot) as snapshot, \
                mock.patch.object(runtime, "status", wraps=runtime.status) as status:
            self.assertEqual(runtime.process_frame(frame, return_snapshot=False), {})
            # 入库时取一次快照，供同帧配对及回调共用。限流跳过时完全无需快照。
            self.assertEqual(snapshot.call_count, 1)
            self.assertEqual(status.call_count, 1)
            now[0] += 0.1
            runtime.process_frame(frame, return_snapshot=False)
            self.assertEqual(snapshot.call_count, 1)
            self.assertEqual(status.call_count, 2)
        callback.assert_called_once()
        detector.observe.assert_called_once()
        world = runtime.snapshot()
        paired = world["vision"]["frame_cache"]
        self.assertTrue(paired["paired"])
        self.assertEqual(paired["frame_id"], "local-1")
        self.assertEqual(paired["revision"], callback.call_args.args[1]["status"]["revision"])
        self.assertEqual(world["backends"]["vision_runtime"]["detect_throttle"]["skipped_frames"], 1)
        # 对外调用保持完整返回值，遮挡仍须通知自主控制。
        now[0] += 1
        runtime.process_frame(frame, source_obscured=True, return_snapshot=False)
        self.assertIn("visual_capture_occluded", callback.call_args.args[1]["uncertainties"])
        result = runtime.process_frame(frame, source_obscured=True)
        self.assertEqual(result["vision"]["obscured_frames"], 2)
        self.assertIn("visual_capture_occluded", result["uncertainties"])
        detector.observe.assert_called_once()

    def test_control_snapshot_checks_age_and_stopped_capture_without_diagnostics(self):
        now = [10.0]
        runtime = vision.VisionRuntime(clock=lambda: now[0])
        runtime.ingest({"entities": [{"id": "p1", "label": "person", "confidence": 0.9, "ttl_s": 1.0}]})
        with mock.patch.object(runtime, "status", side_effect=AssertionError):
            self.assertTrue(runtime.autonomy_snapshot()["available"])
            now[0] += 5.0
            self.assertFalse(runtime.autonomy_snapshot()["available"])
        runtime.set_capture_state(False, "test")
        stopped = runtime.autonomy_snapshot()
        self.assertFalse(stopped["capture_active"])
        self.assertIn("visual_capture_stopped", stopped["uncertainties"])
        self.assertEqual(runtime.process_frame(None, return_snapshot=False), {})

    def test_local_detector_uses_current_device_for_throttling_without_extra_diagnostics(self):
        now = [5.0]
        detector = vision.OpenVinoLocalDetector(infer=lambda _: ())
        detector._resolved_device = "GPU"
        runtime = vision.VisionRuntime(
            clock=lambda: now[0], detector=detector, detect_interval_s=0.05, cpu_detect_interval_s=0.4,
        )
        frame = np.zeros((32, 32, 3), np.uint8)
        with mock.patch.object(detector, "status", wraps=detector.status) as status, \
                mock.patch.object(detector, "observe", wraps=detector.observe) as observe:
            runtime.process_frame(frame, return_snapshot=False)
            detector._resolved_device = "CPU"
            detector._gpu_rebuilds = 1
            now[0] += 0.1
            result = runtime.process_frame(frame)
            self.assertEqual(observe.call_count, 1)
            self.assertEqual(status.call_count, 2)
            self.assertEqual(result["vision"]["detect_throttle"]["interval_s"], 0.4)
            self.assertEqual(result["vision"]["detect_throttle"]["skipped_frames"], 1)
            self.assertIsNone(result["vision"]["last_error"])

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
