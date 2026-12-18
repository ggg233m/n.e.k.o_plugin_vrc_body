"""backend/openvr_mirror.py 契约与 ST-5 设备丢失 / 纹理描述变化单元测试。"""
from __future__ import annotations

import ctypes
import sys
import types
import unittest
from unittest import mock

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import openvr_mirror
from neko_anyadance_body.backend.wgc_capture import _D3D11_TEXTURE2D_DESC, _release


class _MockBuf:
    """只提供 .value 的轻量指针替身，避免把假地址当真指针解引用。"""

    def __init__(self, value: int) -> None:
        self.value = value


def _make_stub_eye(
    *,
    device: object = None,
    texture: object = None,
    desc: dict[str, int] | None = None,
    eye: int = 0,
) -> openvr_mirror.MirrorEye:
    obj = openvr_mirror.MirrorEye.__new__(openvr_mirror.MirrorEye)
    obj.eye = eye
    obj._device = device
    obj._context = ctypes.c_void_p(0x2000)
    obj._staging = ctypes.c_void_p(0x3000)
    obj._texture = texture
    obj._scratch = ctypes.c_void_p()
    obj._scratch_srv = ctypes.c_void_p()
    obj._srv = ctypes.c_void_p()
    obj._compositor = None
    obj._mip = 0
    obj._bgra = False
    obj._stage_size = (64, 32)
    obj.gpu_size = None
    obj.last_hr = 0
    obj._closed = False
    obj.desc = dict(
        desc
        or {
            "Width": 64,
            "Height": 32,
            "MipLevels": 1,
            "ArraySize": 1,
            "Format": 28,
            "SampleDescCount": 1,
            "SampleDescQuality": 0,
            "Usage": 0,
            "BindFlags": 8,
            "CPUAccessFlags": 0,
            "MiscFlags": 0,
        }
    )
    return obj


class OpenVRMirrorContractTest(unittest.TestCase):
    def test_exports_and_exception_hierarchy(self) -> None:
        self.assertIn("D3D11DeviceRemovedError", openvr_mirror.__all__)
        self.assertIn("MirrorDescChangedError", openvr_mirror.__all__)
        self.assertTrue(issubclass(openvr_mirror.D3D11DeviceRemovedError, RuntimeError))
        self.assertTrue(issubclass(openvr_mirror.MirrorDescChangedError, RuntimeError))

        err = openvr_mirror.D3D11DeviceRemovedError("lost", hr=0x887A0005, reason=0x887A0006)
        self.assertEqual(err.hr, 0x887A0005)
        self.assertEqual(err.reason, 0x887A0006)
        self.assertIn("lost", str(err))

        err_none = openvr_mirror.D3D11DeviceRemovedError(hr=-2005270523, reason=None)
        self.assertEqual(err_none.hr, -2005270523)
        self.assertIsNone(err_none.reason)
        self.assertIn("887a0005", str(err_none).lower())

    def test_vtable_slot_matches_d3d11_sdk(self) -> None:
        self.assertEqual(openvr_mirror._VTBL_DEVICE_GET_REMOVED_REASON, 39)

    def test_init_sets_last_hr_zero(self) -> None:
        def fake_get_mirror(_eye: int, _dev: object, out_ptr: object) -> int:
            out_ptr._obj.value = 0x1001
            return 0

        compositor = types.SimpleNamespace(
            function_table=types.SimpleNamespace(
                getMirrorTextureD3D11=fake_get_mirror,
                releaseMirrorTextureD3D11=lambda _srv: None,
            )
        )

        def fake_vtbl(_ptr: object, index: int, *_args: object):
            if index == openvr_mirror._VTBL_VIEW_GET_RESOURCE:
                def get_res(_self: object, out_ptr: object) -> None:
                    out_ptr._obj.value = 0x1002
                return get_res
            if index == openvr_mirror._VTBL_TEXTURE2D_GET_DESC:
                def get_desc(_self: object, out_ptr: object) -> None:
                    d = out_ptr._obj
                    d.Width, d.Height = 128, 64
                    d.MipLevels, d.ArraySize = 1, 1
                    d.Format, d.SampleDescCount = 28, 1
                return get_desc
            if index == openvr_mirror._VTBL_CREATE_TEXTURE2D:
                def create_tex(_self: object, _desc: object, _init: object, out_ptr: object) -> int:
                    out_ptr._obj.value = 0x1004
                    return 0
                return create_tex
            raise AssertionError(f"unexpected vtbl index {index}")

        with mock.patch.object(openvr_mirror, "_vtbl_call", side_effect=fake_vtbl), \
                mock.patch.object(openvr_mirror, "_query_interface", return_value=ctypes.c_void_p(0x1003)), \
                mock.patch.object(openvr_mirror, "_release"):
            eye = openvr_mirror.MirrorEye(compositor, ctypes.c_void_p(0x1000), ctypes.c_void_p(0x1005), 0)
            self.assertEqual(eye.last_hr, 0)
            eye.close()


class DeviceRemovedReasonTest(unittest.TestCase):
    def test_null_or_zero_device_returns_zero_without_vtbl_call(self) -> None:
        for dev in (None, 0, ctypes.c_void_p(), ctypes.c_void_p(0), _MockBuf(0)):
            eye = _make_stub_eye(device=dev)
            with mock.patch.object(openvr_mirror, "_vtbl_call") as vc:
                self.assertEqual(eye.device_removed_reason(), 0)
                vc.assert_not_called()

    def test_non_null_device_calls_slot_39(self) -> None:
        dev = ctypes.c_void_p(0x4000)
        eye = _make_stub_eye(device=dev)
        with mock.patch.object(openvr_mirror, "_vtbl_call", return_value=lambda _d: -2005270522) as vc:
            self.assertEqual(eye.device_removed_reason(), -2005270522)
        vc.assert_called_once_with(dev, 39, ctypes.c_long)

    @unittest.skipUnless(sys.platform == "win32", "D3D11 仅在 Windows 可用")
    def test_real_create_device_removed_reason_is_ok(self) -> None:
        dev = ctx = None
        try:
            try:
                dev, ctx = openvr_mirror.create_device()
            except RuntimeError as exc:
                self.skipTest(f"当前环境无法创建 D3D11 硬件设备：{exc}")
            eye = _make_stub_eye(device=dev)
            self.assertEqual(eye.device_removed_reason(), 0)
        finally:
            if ctx is not None:
                _release(ctx)
            if dev is not None:
                _release(dev)


class DescChangedTest(unittest.TestCase):
    def test_null_or_closed_texture_returns_false(self) -> None:
        for tex in (None, 0, ctypes.c_void_p(), ctypes.c_void_p(0)):
            eye = _make_stub_eye(texture=tex)
            with mock.patch.object(openvr_mirror, "_vtbl_call") as vc:
                self.assertFalse(eye.desc_changed())
                vc.assert_not_called()

        eye = _make_stub_eye(texture=ctypes.c_void_p(0x5000))
        with mock.patch.object(openvr_mirror, "_release"):
            eye.close()
        self.assertFalse(eye._texture.value)
        with mock.patch.object(openvr_mirror, "_vtbl_call") as vc:
            self.assertFalse(eye.desc_changed())
            vc.assert_not_called()

    def test_detects_each_compared_field_and_ignores_others(self) -> None:
        def run_with(overrides: dict[str, int]) -> bool:
            eye = _make_stub_eye(texture=ctypes.c_void_p(0x5000))
            vals = dict(eye.desc)
            vals.update(overrides)

            def fake_get_desc(_self: object, out_ptr: object) -> None:
                d = out_ptr._obj
                for name, _ in _D3D11_TEXTURE2D_DESC._fields_:
                    setattr(d, name, vals[name])

            with mock.patch.object(openvr_mirror, "_vtbl_call", return_value=fake_get_desc) as vc:
                changed = eye.desc_changed()
            vc.assert_called_once()
            self.assertEqual(vc.call_args.args[1], openvr_mirror._VTBL_TEXTURE2D_GET_DESC)
            return changed

        self.assertFalse(run_with({}))
        self.assertFalse(run_with({"BindFlags": 999, "MiscFlags": 7}))
        for field, bad in (
            ("Width", 128),
            ("Height", 16),
            ("Format", 87),
            ("SampleDescCount", 4),
            ("MipLevels", 2),
            ("ArraySize", 2),
        ):
            self.assertTrue(run_with({field: bad}), f"field {field} change not detected")


class MapRgbDeviceRemovedTest(unittest.TestCase):
    def test_non_removed_error_records_last_hr_and_returns_none(self) -> None:
        was_still_drawing = -2005270518  # 0x887A000A
        for dev in (None, ctypes.c_void_p(0)):
            eye = _make_stub_eye(device=dev)
            with mock.patch.object(openvr_mirror, "_vtbl_call", return_value=lambda *a: was_still_drawing):
                self.assertIsNone(eye.map_rgb())
            self.assertEqual(eye.last_hr, was_still_drawing)

    def test_device_removed_and_reset_hrs_raise(self) -> None:
        for hr in (0x887A0005, -2005270523, 0x887A0007, -2005270521):
            eye = _make_stub_eye(device=None)
            with mock.patch.object(openvr_mirror, "_vtbl_call", return_value=lambda *a, _h=hr: _h):
                with self.assertRaises(openvr_mirror.D3D11DeviceRemovedError) as ctx:
                    eye.map_rgb()
            self.assertEqual(eye.last_hr, hr)
            self.assertEqual(ctx.exception.hr, hr)
            self.assertIsNone(ctx.exception.reason)

    def test_device_removed_reason_propagated_even_for_generic_hr(self) -> None:
        e_outofmemory = -2147024882  # 0x8007000E
        dxgi_hung = -2005270522      # 0x887A0006
        eye = _make_stub_eye(device=ctypes.c_void_p(0x9000))

        def fake_vtbl(_ptr: object, index: int, *_args: object):
            if index == openvr_mirror._VTBL_CONTEXT_MAP:
                return lambda *a: e_outofmemory
            if index == openvr_mirror._VTBL_DEVICE_GET_REMOVED_REASON:
                return lambda _d: dxgi_hung
            raise AssertionError(f"unexpected index {index}")

        with mock.patch.object(openvr_mirror, "_vtbl_call", side_effect=fake_vtbl):
            with self.assertRaises(openvr_mirror.D3D11DeviceRemovedError) as ctx:
                eye.map_rgb()
        self.assertEqual(eye.last_hr, e_outofmemory)
        self.assertEqual(ctx.exception.hr, e_outofmemory)
        self.assertEqual(ctx.exception.reason, dxgi_hung)

    def test_null_pdata_with_zero_hr_records_zero_and_returns_none(self) -> None:
        eye = _make_stub_eye(device=None)
        eye.last_hr = -1
        with mock.patch.object(openvr_mirror, "_vtbl_call", return_value=lambda *a: 0):
            self.assertIsNone(eye.map_rgb())
        self.assertEqual(eye.last_hr, 0)

    def test_close_clears_handles_for_idempotency(self) -> None:
        released: list[int] = []
        eye = _make_stub_eye(texture=ctypes.c_void_p(0x11))
        eye._scratch = ctypes.c_void_p(0x12)
        eye._scratch_srv = ctypes.c_void_p(0x13)
        eye._staging = ctypes.c_void_p(0x14)
        srv_releases: list[int] = []
        eye._srv = ctypes.c_void_p(0x15)
        eye._compositor = types.SimpleNamespace(
            function_table=types.SimpleNamespace(releaseMirrorTextureD3D11=lambda p: srv_releases.append(p.value))
        )
        with mock.patch.object(openvr_mirror, "_release", side_effect=lambda p: released.append(p.value) if p and p.value else None):
            eye.close()
            eye.close()
        self.assertEqual(sorted(released), [0x11, 0x12, 0x13, 0x14])
        self.assertEqual(srv_releases, [0x15])


if __name__ == "__main__":
    unittest.main()
