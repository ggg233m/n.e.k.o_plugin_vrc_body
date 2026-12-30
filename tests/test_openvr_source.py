"""验证左眼共享、生命周期、按需编码以及旧配置迁移。"""
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import config
from neko_anyadance_body.backend import openvr_source, vision
from neko_anyadance_body.backend.world_state import WorldStateStore


class SharedEyeTests(unittest.TestCase):
    def setUp(self):
        self.nav = SimpleNamespace(
            running=True, cfg=SimpleNamespace(stereo_stale_s=0.5, capture_width=1080),
            vision_sample=mock.Mock(),
        )
        self.rgb = np.zeros((32, 48, 3), np.uint8)
        self.nav.vision_sample.return_value = (9.9, self.rgb, (0.5, 0.45))
        self.source = openvr_source.OpenVRFrameSource(lambda: self.nav, threading.RLock(), clock=lambda: 10.)
        self.addCleanup(self.source.close)

    def test_shared_read_is_zero_copy_deduplicated_and_fresh(self):
        with mock.patch.object(openvr_source, "_LeftEye", side_effect=AssertionError):
            view = self.source.read()
            self.assertEqual(view.projection, (0.5, 0.45))
            self.assertTrue(np.shares_memory(view, self.rgb))
            self.assertFalse(view.flags.writeable)
            self.assertTrue(self.rgb.flags.writeable)
            self.assertIsNone(self.source.read())
            self.assertFalse(self.source.unavailable_reason)
            for sample in [None, (8., self.rgb), (11., self.rgb)]:
                self.nav.vision_sample.return_value = sample
                self.assertIsNone(self.source.read())
                self.assertTrue(self.source.unavailable_reason)

    def test_handoff_releases_solo_before_navigation(self):
        with mock.patch.object(openvr_source, "_LeftEye") as eye:
            self.nav.running = False
            eye.return_value.read.return_value = self.rgb
            self.assertIsNotNone(self.source.read())
            self.source.release_solo()
            self.nav.running = True
            self.source.read()
            self.source.close()
            eye.return_value.close.assert_called_once()
            eye.return_value.read.assert_called_once()

    def test_left_eye_uses_projection_center(self):
        detector = vision.OpenVinoLocalDetector(infer=lambda frame: [[0.45, 0.5, 0.2, 0.4, 0.95, 0.9]])
        result = detector.observe(self.source.read(), now=10.)
        self.assertAlmostEqual(result.entities[0]["attributes"]["bearing_deg"], 0., places=3)

    def test_lazy_jpeg_and_delayed_detection(self):
        runtime = vision.VisionRuntime(WorldStateStore(clock=lambda: 10.), clock=lambda: 10.,
                                       frame_cache_interval_s=0.03)
        self.addCleanup(runtime.close)
        frame = self.source.read()
        observation = vision.VisionObservation(entities=(), observed_at=9.9, source="test", frame_id="pair")
        with mock.patch.object(vision, "encode_frame_jpeg", wraps=vision.encode_frame_jpeg) as encode:
            runtime.cache_frame_only(frame, observed_at=9.9)
            runtime.cache_frame_only(frame, observed_at=10.)
            runtime._cache_frame(frame, 9.9, observation=observation, world={})
            encode.assert_not_called()
            self.assertEqual(runtime.latest_frame()["age_ms"], 0)
            self.assertEqual(runtime.latest_frame(overlay=True)["frame_id"], "pair")
            runtime.latest_frame()
            self.assertEqual(encode.call_count, 2)
            runtime.set_capture_state(False, "stopped")
            self.assertFalse(runtime.latest_frame(overlay=True)["available"])

    def test_navigation_produces_shared_rgb_without_second_grab(self):
        from tests.test_nav_online import Harness, _FakeMatcher, ground_and_wall, nav_online
        h = Harness(armed=False)
        h.sensors.read_stereo_rgb = lambda: (self.rgb, self.rgb)
        h.nav.share_vision = True
        handoff = h.nav.before_sensors_open = mock.Mock()
        with mock.patch.object(openvr_source, "vrchat_scene", return_value=True), \
             mock.patch.object(nav_online, "stereo_points", return_value=ground_and_wall(None)), \
             mock.patch.object(nav_online, "make_stereo_backend", return_value=_FakeMatcher()):
            h.nav.start()
            try:
                deadline = time.monotonic() + 4
                while time.monotonic() < deadline and h.nav.vision_sample() is None:
                    time.sleep(0.02)
                handoff.assert_called_once()
                self.assertIs(h.nav.vision_sample()[1], self.rgb)
            finally:
                h.nav.stop()
            self.assertIsNone(h.nav.vision_sample())

    def test_old_config_migrates(self):
        cfg = config.BodyConfig.from_mapping({"vision": {"source": "wgc", "capture": "wgc"}})
        self.assertEqual(cfg.vision.capture, "openvr")
        self.assertEqual(cfg.vision.source, "openvr")
