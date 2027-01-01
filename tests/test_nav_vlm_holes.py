"""VLM 孔洞填充混合阈值回归：少量洞原循环 / 多洞 LUT，语义逐像素一致。"""
from __future__ import annotations

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import nav_semantic_vlm as vlm
from neko_anyadance_body.backend.nav_semantic_vlm import _fill_enclosed_holes, apply_near_depth_dimming
from neko_anyadance_body.backend.nav_obb import PinholeIntrinsics


def _reference_fill(mask: np.ndarray) -> np.ndarray:
    """旧实现逐字拷贝，作为等价性基准。"""
    bg = (mask == 0).astype(np.uint8)
    n_cc, cc_labels = vlm.cv2.connectedComponents(bg, connectivity=4)
    if n_cc > 1:
        border_lbls = {
            int(x) for x in np.unique(np.concatenate([
                cc_labels[0, :], cc_labels[-1, :], cc_labels[:, 0], cc_labels[:, -1],
            ]))
        }
        border_lbls.discard(0)
        for lbl_id in range(1, n_cc):
            if lbl_id not in border_lbls:
                mask[cc_labels == lbl_id] = 255
    return mask


def _mask_with_holes(shape: tuple[int, int], count: int, *, border_touch: bool = False) -> np.ndarray:
    h, w = shape
    margin = 12
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[margin:h - margin, margin:w - margin] = 255
    if border_touch:
        # 一条贯穿上下外边框的 0 通道：它属于边界背景连通域，不能被填充
        mask[margin:h - margin, margin + 4:margin + 8] = 0
    half = 2
    start_x, start_y = margin + 12, margin + 12
    step_x, step_y = 10, 12
    max_cols = max(1, (w - 2 * margin - 24) // step_x + 1)
    cols = min(max(1, count), max_cols)
    for index in range(count):
        row, col = divmod(index, cols)
        x = start_x + col * step_x
        y = start_y + row * step_y
        assert x + half < w - margin and y + half < h - margin, (shape, count, x, y)
        mask[y - half:y + half + 1, x - half:x + half + 1] = 0
    return mask

@pytest.mark.parametrize("shape", [(160, 240), (606, 1080), (810, 1440)])
@pytest.mark.parametrize("count", [0, 1, 2, 5, 6, 7, 8, 16, 32, 128])
def test_fill_enclosed_holes_matches_reference(shape, count, monkeypatch) -> None:
    source = _mask_with_holes(shape, count, border_touch=(count % 2 == 0))
    expected = _reference_fill(source.copy())
    got = _fill_enclosed_holes(source.copy())
    assert got.dtype == np.uint8 and got.shape == source.shape
    assert np.array_equal(got, expected)
    # 强制 LUT 分支，保证同一拓扑下两条路径逐像素一致
    monkeypatch.setattr(vlm, "_DIMMING_HOLE_LOOP_MAX", 0)
    got_lut = _fill_enclosed_holes(source.copy())
    assert np.array_equal(got_lut, expected)
    # 强制原循环分支
    monkeypatch.setattr(vlm, "_DIMMING_HOLE_LOOP_MAX", 10_000)
    got_loop = _fill_enclosed_holes(source.copy())
    assert np.array_equal(got_loop, expected)


@pytest.mark.parametrize("mask", [
    np.zeros((32, 32), dtype=np.uint8),
    np.full((32, 32), 255, dtype=np.uint8),
    np.full((32, 32), 255, dtype=np.uint8)[:, :5].copy(),
])
def test_fill_enclosed_holes_edge_cases(mask) -> None:
    source = mask.copy()
    got = _fill_enclosed_holes(source)
    assert np.array_equal(got, _reference_fill(mask.copy()))


def test_apply_near_depth_dimming_still_preserves_closed_hole() -> None:
    rgb = np.full((200, 200, 3), 200, dtype=np.uint8)
    intr = PinholeIntrinsics(fx=100.0, fy=100.0, cx=100.0, cy=100.0, width=200, height=200)
    pts = []
    for vv in range(40, 161, 4):
        for uu in range(40, 161, 4):
            if 78 <= uu <= 122 and 78 <= vv <= 122:
                continue
            pts.append([2.0, -(uu - 100.0) / 100.0 * 2.0, -(vv - 100.0) / 100.0 * 2.0])
    out = apply_near_depth_dimming(rgb, np.asarray(pts, dtype=np.float32), intr, world_scale=1.0, max_range_world_m=3.775)
    assert int(out[100, 100, 0]) >= 195
    assert int(out[5, 5, 0]) <= 140
    assert out.dtype == np.uint8 and out.shape == rgb.shape
