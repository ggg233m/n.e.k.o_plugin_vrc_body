"""backend/openvr_mirror.py 契约、ST-5 设备丢失/纹理描述变化与 ST-9 抓拍拆分单元测试。"""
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


class StereoSnapshotSplitTest(unittest.TestCase):
    @staticmethod
    def _make_pair(ctx: ctypes.c_void_p, mip: int) -> tuple[openvr_mirror.MirrorEye, openvr_mirror.MirrorEye]:
        left = _make_stub_eye(eye=0, texture=ctypes.c_void_p(0xA100))
        left._context = ctx
        left._scratch = ctypes.c_void_p(0xA200)
        left._scratch_srv = ctypes.c_void_p(0xA300)
        left._staging = ctypes.c_void_p(0xA400)
        left._mip = mip

        right = _make_stub_eye(eye=1, texture=ctypes.c_void_p(0xB100))
        right._context = ctx
        right._scratch = ctypes.c_void_p(0xB200)
        right._scratch_srv = ctypes.c_void_p(0xB300)
        right._staging = ctypes.c_void_p(0xB400)
        right._mip = mip
        return left, right

    def _recorder(self, events: list[tuple[object, ...]]):
        def fake_vtbl(_ptr: object, index: int, *sig: object):
            if index == openvr_mirror._VTBL_CONTEXT_COPY_RESOURCE:
                self.assertEqual(sig, (None, ctypes.c_void_p, ctypes.c_void_p))

                def copy_res(c: object, dst: object, src: object) -> None:
                    events.append(("copy_resource", c, dst, src))

                return copy_res
            if index == openvr_mirror._VTBL_CONTEXT_COPY_SUBRESOURCE_REGION:
                self.assertEqual(
                    sig,
                    (
                        None,
                        ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                        ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p,
                    ),
                )

                def copy_region(
                    c: object, dst: object, dst_sub: int, x: int, y: int, z: int,
                    src: object, src_sub: int, box: object,
                ) -> None:
                    events.append(("copy_region", c, dst, dst_sub, x, y, z, src, src_sub, box))

                return copy_region
            if index == openvr_mirror._VTBL_CONTEXT_GENERATE_MIPS:
                self.assertEqual(sig, (None, ctypes.c_void_p))

                def gen_mips(c: object, srv: object) -> None:
                    events.append(("gen_mips", c, srv))

                return gen_mips
            if index == openvr_mirror._VTBL_CONTEXT_MAP:
                def map_fn(c: object, res: object, sub: int, map_type: int, flags: int, _mapped: object) -> int:
                    events.append(("map", c, res, sub, map_type, flags))
                    return 0

                return map_fn
            raise AssertionError(f"unexpected vtbl index {index}")

        return fake_vtbl

    def test_read_stereo_mip_snapshots_both_eyes_before_gen_mips(self) -> None:
        ctx = ctypes.c_void_p(0x2000)
        left, right = self._make_pair(ctx, mip=2)
        right._mip = 3
        events: list[tuple[object, ...]] = []
        with mock.patch.object(openvr_mirror, "_vtbl_call", side_effect=self._recorder(events)):
            self.assertEqual(openvr_mirror.read_stereo(left, right), (None, None))

        expected = [
            ("copy_region", ctx, left._scratch, 0, 0, 0, 0, left._texture, 0, None),
            ("copy_region", ctx, right._scratch, 0, 0, 0, 0, right._texture, 0, None),
            ("gen_mips", ctx, left._scratch_srv),
            ("copy_region", ctx, left._staging, 0, 0, 0, 0, left._scratch, 2, None),
            ("gen_mips", ctx, right._scratch_srv),
            ("copy_region", ctx, right._staging, 0, 0, 0, 0, right._scratch, 3, None),
            ("map", ctx, left._staging, 0, openvr_mirror._D3D11_MAP_READ, 0),
            ("map", ctx, right._staging, 0, openvr_mirror._D3D11_MAP_READ, 0),
        ]
        self.assertEqual(events, expected)
        self.assertLess(events.index(expected[1]), events.index(expected[2]))

    def test_no_mip_snapshot_copy_resource_downsample_noop_and_read_stereo(self) -> None:
        ctx = ctypes.c_void_p(0x2000)
        left, right = self._make_pair(ctx, mip=0)
        events: list[tuple[object, ...]] = []
        with mock.patch.object(openvr_mirror, "_vtbl_call", side_effect=self._recorder(events)):
            left.snapshot()
            self.assertEqual(events, [("copy_resource", ctx, left._staging, left._texture)])
            events.clear()
            left.downsample()
            self.assertEqual(events, [])
            self.assertEqual(openvr_mirror.read_stereo(left, right), (None, None))

        self.assertEqual(
            events,
            [
                ("copy_resource", ctx, left._staging, left._texture),
                ("copy_resource", ctx, right._staging, right._texture),
                ("map", ctx, left._staging, 0, openvr_mirror._D3D11_MAP_READ, 0),
                ("map", ctx, right._staging, 0, openvr_mirror._D3D11_MAP_READ, 0),
            ],
        )

    def test_copy_delegates_to_snapshot_then_downsample(self) -> None:
        ctx = ctypes.c_void_p(0x2000)
        eye_mip, eye_full = self._make_pair(ctx, mip=2)
        eye_full._mip = 0

        events: list[tuple[object, ...]] = []
        with mock.patch.object(openvr_mirror, "_vtbl_call", side_effect=self._recorder(events)):
            eye_mip.copy()
        self.assertEqual(
            events,
            [
                ("copy_region", ctx, eye_mip._scratch, 0, 0, 0, 0, eye_mip._texture, 0, None),
                ("gen_mips", ctx, eye_mip._scratch_srv),
                ("copy_region", ctx, eye_mip._staging, 0, 0, 0, 0, eye_mip._scratch, 2, None),
            ],
        )

        events.clear()
        with mock.patch.object(openvr_mirror, "_vtbl_call", side_effect=self._recorder(events)):
            eye_full.copy()
        self.assertEqual(events, [("copy_resource", ctx, eye_full._staging, eye_full._texture)])

        order: list[str] = []
        with mock.patch.object(eye_mip, "snapshot", side_effect=lambda: order.append("snapshot")), \
                mock.patch.object(eye_mip, "downsample", side_effect=lambda: order.append("downsample")):
            eye_mip.copy()
        self.assertEqual(order, ["snapshot", "downsample"])

    def test_read_stereo_falls_back_to_copy_for_legacy_stubs(self) -> None:
        order: list[object] = []

        class _LegacyEye:
            def __init__(self, tag: str) -> None:
                self._tag = tag

            def copy(self) -> None:
                order.append(f"{self._tag}.copy")

            def map_rgb(self, size: tuple[int, int] | None = None) -> str:
                order.append((f"{self._tag}.map", size))
                return self._tag

        res = openvr_mirror.read_stereo(_LegacyEye("L"), _LegacyEye("R"), size=(320, 180))  # type: ignore[arg-type]
        self.assertEqual(res, ("L", "R"))
        self.assertEqual(order, ["L.copy", "R.copy", ("L.map", (320, 180)), ("R.map", (320, 180))])

        # 仅单侧具备 snapshot/downsample 时同样回退 copy()，不混调。
        order.clear()

        class _SplitEye(_LegacyEye):
            def snapshot(self) -> None:
                order.append(f"{self._tag}.snapshot")

            def downsample(self) -> None:
                order.append(f"{self._tag}.downsample")

        res = openvr_mirror.read_stereo(_SplitEye("L"), _LegacyEye("R"))  # type: ignore[arg-type]
        self.assertEqual(res, ("L", "R"))
        self.assertEqual(order, ["L.copy", "R.copy", ("L.map", None), ("R.map", None)])


if __name__ == "__main__":
    unittest.main()
