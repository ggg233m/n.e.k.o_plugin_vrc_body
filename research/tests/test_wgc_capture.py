# -*- coding: utf-8 -*-
"""``research/tools/wgc_capture.py`` 的 CPU 像素转换单元测试。"""
from __future__ import annotations

import unittest

import numpy as np

from research.tools import wgc_capture


class WgcCaptureTests(unittest.TestCase):
    def test_padded_bgra_is_detached(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
