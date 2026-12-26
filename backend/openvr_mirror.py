# -*- coding: utf-8 -*-
"""SteamVR 合成器镜像纹理双目取帧（由 ``research/tools/openvr_mirror_probe.py`` 移入 backend）。

在线建图要用它，而 backend 不能依赖 ``research/tools/``；探针本身的说明（实测记录）仍在那个
文件的 docstring，这里只保留取帧所需的部分。``openvr`` 由调用方惰性导入。

pyopenvr 1.26 的 ``getMirrorTextureD3D11`` 封装把 ``byref(device)``（设备指针的地址）
传给了 C API，所以这里绕过封装直接调函数表。
"""
from __future__ import annotations

import ctypes
from typing import Any

import cv2
import numpy as np

from .d3d11 import (
    _D3D11_MAPPED_SUBRESOURCE,
    _D3D11_TEXTURE2D_DESC,
    _D3D_DRIVER_TYPE_HARDWARE,
    _D3D11_CPU_ACCESS_READ,
    _D3D11_CREATE_DEVICE_BGRA_SUPPORT,
    _D3D11_MAP_READ,
    _D3D11_SDK_VERSION,
    _D3D11_USAGE_STAGING,
    _IID_ID3D11TEXTURE2D,
    _VTBL_CONTEXT_COPY_RESOURCE,
    _VTBL_CONTEXT_MAP,
    _VTBL_CONTEXT_UNMAP,
    _VTBL_CREATE_TEXTURE2D,
    _query_interface,
    _release,
    _vtbl_call,
)

# ID3D11View::GetResource：IUnknown(0-2) + ID3D11DeviceChild(3-6) 之后第一个槽。
_VTBL_VIEW_GET_RESOURCE = 7
# ID3D11Texture2D::GetDesc：IUnknown(0-2) + DeviceChild(3-6) + Resource(7-9) 之后。
_VTBL_TEXTURE2D_GET_DESC = 10

# 只接受 8 位四通道；其余格式（HDR 浮点、10bit）如实报错，不猜转换。
_RGBA_FORMATS = {27, 28, 29}   # R8G8B8A8 TYPELESS / UNORM / UNORM_SRGB
_BGRA_FORMATS = {87, 90, 91}   # B8G8R8A8 UNORM / TYPELESS / UNORM_SRGB

# GPU 端缩小用。ID3D11DeviceContext 的槽位顺序已由 d3d11 里的
# Map=14 / Unmap=15 / CopyResource=47 对齐验证过，所以同一张表里
# CopySubresourceRegion=46、GenerateMips=54 可以直接用。
_VTBL_CREATE_SRV = 7                       # ID3D11Device::CreateShaderResourceView
_VTBL_CONTEXT_COPY_SUBRESOURCE_REGION = 46
_VTBL_CONTEXT_GENERATE_MIPS = 54
_VTBL_CONTEXT_FLUSH = 111                  # ID3D11DeviceContext::Flush
# ID3D11Device::GetDeviceRemovedReason（Windows SDK 10.0.22000.0 d3d11.h ID3D11DeviceVtbl 槽 39）。
_VTBL_DEVICE_GET_REMOVED_REASON = 39

_DXGI_ERROR_DEVICE_REMOVED = 0x887A0005
_DXGI_ERROR_DEVICE_RESET = 0x887A0007
_DEVICE_REMOVED_HRS = (_DXGI_ERROR_DEVICE_REMOVED, _DXGI_ERROR_DEVICE_RESET)
_DESC_COMPARE_FIELDS = ("Width", "Height", "Format", "SampleDescCount", "MipLevels", "ArraySize")

_D3D11_USAGE_DEFAULT = 0
_D3D11_BIND_SHADER_RESOURCE = 0x8
_D3D11_BIND_RENDER_TARGET = 0x20
_D3D11_RESOURCE_MISC_GENERATE_MIPS = 0x1

# GenerateMips 要求**有类型**的格式；TYPELESS 不能建 RTV。同族转换是位兼容的，
# CopySubresourceRegion 允许跨同族格式拷贝。
_TYPED_FORMAT = {27: 28, 90: 87}


class D3D11DeviceRemovedError(RuntimeError):
    """D3D11 设备丢失或被重置（如 DXGI_ERROR_DEVICE_REMOVED / DEVICE_RESET）。"""

    def __init__(self, message: str = "", hr: int = 0, reason: int | None = None) -> None:
        self.hr = int(hr)
        self.reason = None if reason is None else int(reason)
        if not message:
            reason_s = f"0x{self.reason & 0xFFFFFFFF:08x}" if self.reason is not None else "None"
            message = f"D3D11 device removed (hr=0x{self.hr & 0xFFFFFFFF:08x}, reason={reason_s})"
        super().__init__(message)


class MirrorDescChangedError(RuntimeError):
    """OpenVR 镜像源纹理的 D3D11 描述发生变化。"""


def _has_ptr(ptr: Any) -> bool:
    if ptr is None:
        return False
    if isinstance(ptr, ctypes.c_void_p):
        return bool(ptr.value)
    if isinstance(ptr, int):
        return ptr != 0
    return bool(getattr(ptr, "value", ptr))


def _mip_for(width: int, height: int, target: tuple[int, int]) -> int:
    """返回仍**不小于** target 的最深 mip。0 表示没有可用的缩小级别。

    mip 链是逐级折半，2880×1620 只能给 1440×810 / 720×405 / 360×202。
    640×360 不在链上，所以取 720×405（mip 2）再由 CPU 补最后一步——
    回读量已经降到 1/16，剩下那次缩放在 CPU 上是微秒级。
    """
    level = 0
    while width // 2 >= target[0] and height // 2 >= target[1]:
        width, height, level = width // 2, height // 2, level + 1
    return level


class LeftEyeRGB(np.ndarray):
    """共享原帧的只读视图，内参按画面宽度归一化，随帧传入人物检测。"""

    projection: tuple[float, float] | None = None
    stable_rgb = True


class MirrorEye:
    """一只眼的镜像纹理：SRV → 纹理 → staging，staging 只建一次。"""

    def __init__(self, compositor: Any, device: Any, context: Any, eye: int,
                 gpu_downscale: tuple[int, int] | None = None) -> None:
        self._compositor = compositor
        self._context = context
        self.eye = eye
        self._device = device
        self.last_hr = 0
        self._closed = False
        self._srv = ctypes.c_void_p()
        self._texture = ctypes.c_void_p()
        self._scratch = ctypes.c_void_p()
        self._scratch_srv = ctypes.c_void_p()
        self._staging = ctypes.c_void_p()
        self._mip = 0
        self.gpu_size: tuple[int, int] | None = None
        try:
            srv = ctypes.c_void_p()
            fn = compositor.function_table.getMirrorTextureD3D11
            error = fn(eye, device, ctypes.byref(srv))
            if error != 0 or not srv.value:
                raise RuntimeError(f"getMirrorTextureD3D11(eye={eye}) 失败：CompositorError={error}")
            self._srv = srv

            resource = ctypes.c_void_p()
            _vtbl_call(self._srv, _VTBL_VIEW_GET_RESOURCE, None,
                       ctypes.POINTER(ctypes.c_void_p))(self._srv, ctypes.byref(resource))
            if not resource.value:
                raise RuntimeError(f"eye={eye}: SRV.GetResource 返回空")
            try:
                texture = _query_interface(resource, _IID_ID3D11TEXTURE2D)
            finally:
                _release(resource)
            if texture is None or not _has_ptr(texture):
                raise RuntimeError(f"eye={eye}: 镜像资源不是 Texture2D")
            self._texture = texture

            desc = _D3D11_TEXTURE2D_DESC()
            _vtbl_call(texture, _VTBL_TEXTURE2D_GET_DESC, None,
                       ctypes.POINTER(_D3D11_TEXTURE2D_DESC))(texture, ctypes.byref(desc))
            self.desc = {name: int(getattr(desc, name)) for name, _ in desc._fields_}
            self.texture_ptr = int(texture.value)
            if desc.Format not in _RGBA_FORMATS | _BGRA_FORMATS:
                raise RuntimeError(f"eye={eye}: 不支持的纹理格式 DXGI_FORMAT={desc.Format}")
            if desc.SampleDescCount != 1:
                # 多重采样纹理不能直接 CopyResource 到 staging，需要先 resolve。
                raise RuntimeError(f"eye={eye}: 多重采样纹理（count={desc.SampleDescCount}）未处理")
            self._bgra = desc.Format in _BGRA_FORMATS

            if gpu_downscale is not None:
                self._mip = _mip_for(desc.Width, desc.Height, gpu_downscale)
                if self._mip:
                    self._setup_scratch(device, desc, eye)

            # 不缩小时 CopyResource 要求规格完全一致，所以照抄源规格；缩小时
            # staging 只需装得下那一级 mip。
            if self._mip:
                stage_w, stage_h = desc.Width >> self._mip, desc.Height >> self._mip
                stage_fmt, stage_mips = self._scratch_format, 1
                self.gpu_size = (stage_w, stage_h)
            else:
                stage_w, stage_h = desc.Width, desc.Height
                stage_fmt, stage_mips = desc.Format, desc.MipLevels
            staging_desc = _D3D11_TEXTURE2D_DESC(
                Width=stage_w, Height=stage_h, MipLevels=stage_mips,
                ArraySize=desc.ArraySize, Format=stage_fmt,
                SampleDescCount=1, SampleDescQuality=0,
                Usage=_D3D11_USAGE_STAGING, BindFlags=0,
                CPUAccessFlags=_D3D11_CPU_ACCESS_READ, MiscFlags=0,
            )
            staging = ctypes.c_void_p()
            hr = _vtbl_call(device, _VTBL_CREATE_TEXTURE2D, ctypes.c_long, ctypes.c_void_p,
                            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(
                device, ctypes.byref(staging_desc), None, ctypes.byref(staging))
            if hr != 0 or not staging.value:
                raise RuntimeError(f"eye={eye}: CreateTexture2D(staging) hr=0x{hr & 0xFFFFFFFF:08x}")
            self._staging = staging
            self._stage_size = (stage_w, stage_h)
        except BaseException:
            self.close()
            raise

    def _setup_scratch(self, device: Any, desc: Any, eye: int) -> None:
        """建一张带完整 mip 链的中间纹理 + 它的 SRV（GenerateMips 要 SRV）。

        失败时清掉 ``self._mip`` 退回全分辨率回读，而不是抛异常——GPU 缩放是
        纯优化，不该让取帧整体不可用。
        """
        fmt = _TYPED_FORMAT.get(int(desc.Format), int(desc.Format))
        scratch_desc = _D3D11_TEXTURE2D_DESC(
            Width=desc.Width, Height=desc.Height, MipLevels=self._mip + 1,
            ArraySize=1, Format=fmt, SampleDescCount=1, SampleDescQuality=0,
            Usage=_D3D11_USAGE_DEFAULT,
            BindFlags=_D3D11_BIND_SHADER_RESOURCE | _D3D11_BIND_RENDER_TARGET,
            CPUAccessFlags=0, MiscFlags=_D3D11_RESOURCE_MISC_GENERATE_MIPS,
        )
        scratch = ctypes.c_void_p()
        hr = _vtbl_call(device, _VTBL_CREATE_TEXTURE2D, ctypes.c_long, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(
            device, ctypes.byref(scratch_desc), None, ctypes.byref(scratch))
        if hr != 0 or not scratch.value:
            print(f"eye={eye}: mip 纹理创建失败 hr=0x{hr & 0xFFFFFFFF:08x}，退回全分辨率回读")
            self._mip = 0
            return
        self._scratch = scratch
        # SRV 传 NULL desc 即覆盖全部 mip，正是 GenerateMips 需要的。
        scratch_srv = ctypes.c_void_p()
        hr = _vtbl_call(device, _VTBL_CREATE_SRV, ctypes.c_long, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(
            device, self._scratch, None, ctypes.byref(scratch_srv))
        if hr != 0 or not scratch_srv.value:
            print(f"eye={eye}: mip SRV 创建失败 hr=0x{hr & 0xFFFFFFFF:08x}，退回全分辨率回读")
            self._scratch = ctypes.c_void_p()
            _release(scratch)
            self._mip = 0
            return
        self._scratch_srv = scratch_srv
        self._scratch_format = fmt

    def _copy_region_fn(self) -> Any:
        return _vtbl_call(
            self._context, _VTBL_CONTEXT_COPY_SUBRESOURCE_REGION, None,
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p)

    def snapshot(self) -> None:
        """只提交源镜像纹理的抓拍拷贝，不触发 ``GenerateMips`` 也不等待。

        未开 GPU 缩放时直接 ``CopyResource`` 到 staging；开启时仅把镜像拷贝到
        ``_scratch`` 的 mip 0，便于双目采集把左右眼 ``snapshot()`` 紧挨着入队，
        避免左眼 ``GenerateMips`` 插在右眼源拷贝之前拉宽采样间隔（ST-9）。
        """
        if not self._mip:
            _vtbl_call(self._context, _VTBL_CONTEXT_COPY_RESOURCE, None, ctypes.c_void_p,
                       ctypes.c_void_p)(self._context, self._staging, self._texture)
            return
        # 源 box 传 NULL = 整个 subresource。TYPELESS→UNORM 是同族，允许。
        self._copy_region_fn()(self._context, self._scratch, 0, 0, 0, 0, self._texture, 0, None)

    def downsample(self) -> None:
        """对已抓拍的 ``_scratch`` 入队 ``GenerateMips`` 并拷出目标 mip 到 staging。

        未开 GPU 缩放（``not self._mip``）时为空操作。
        """
        if not self._mip:
            return
        _vtbl_call(self._context, _VTBL_CONTEXT_GENERATE_MIPS, None, ctypes.c_void_p)(
            self._context, self._scratch_srv)
        self._copy_region_fn()(self._context, self._staging, 0, 0, 0, 0, self._scratch, self._mip, None)

    def copy(self) -> None:
        """只提交 GPU 拷贝，不等待。配合 :meth:`map_rgb` 实现两眼同帧取样。

        等价于顺序调用 :meth:`snapshot` 与 :meth:`downsample`：开了 GPU 缩放时是
        三步：镜像 → mip0（同分辨率，走显存内拷贝）→ GenerateMips → 取第
        ``_mip`` 级到 staging。三步都在 GPU 上排队，回读量降到 1/4**mip，
        这才是省掉那 37 MB PCIe 传输的地方。
        """
        self.snapshot()
        self.downsample()

    def flush(self) -> None:
        """显式冲刷 D3D11 立即上下文，促使已入队的拷贝命令提交到 GPU。"""
        if self._context and self._context.value:
            _vtbl_call(self._context, _VTBL_CONTEXT_FLUSH, None)(self._context)

    def device_removed_reason(self) -> int:
        """调用 ID3D11Device::GetDeviceRemovedReason；设备指针为空/0 时返回 0。"""
        dev = getattr(self, "_device", None)
        if not _has_ptr(dev):
            return 0
        return int(_vtbl_call(dev, _VTBL_DEVICE_GET_REMOVED_REASON, ctypes.c_long)(dev))

    def desc_changed(self) -> bool:
        """调用 ID3D11Texture2D::GetDesc 检测源纹理关键字段是否变化；空/已关闭返回 False。"""
        if getattr(self, "_closed", False):
            return False
        tex = getattr(self, "_texture", None)
        if not _has_ptr(tex):
            return False
        cur = _D3D11_TEXTURE2D_DESC()
        _vtbl_call(tex, _VTBL_TEXTURE2D_GET_DESC, None,
                   ctypes.POINTER(_D3D11_TEXTURE2D_DESC))(tex, ctypes.byref(cur))
        orig = self.desc
        return any(int(getattr(cur, f)) != int(orig[f]) for f in _DESC_COMPARE_FIELDS)

    def map_rgb(self, size: tuple[int, int] | None = None) -> Any:
        """把 staging 读成 RGB ndarray。Map 失败返回 ``None``，不返回半张图。

        ``size=(w, h)`` 时先在映射内存上直接 INTER_AREA 缩小再转通道。实测
        （2880×1620，2026-09-26）：原来的 ``[:, :, :3][:, :, ::-1].copy()``
        是负步长三通道收集，单眼 33 ms；四通道直接缩到 640×360 只要 8 ms，
        双目抓帧因此从 ~93 ms 降到 ~30 ms。

        构造时给了 ``gpu_downscale`` 的话，staging 里已经是缩过的图，这里
        只补 mip 链凑不出的最后一步（720×405 → 640×360）。
        """
        mapped = _D3D11_MAPPED_SUBRESOURCE()
        hr = _vtbl_call(self._context, _VTBL_CONTEXT_MAP, ctypes.c_long, ctypes.c_void_p,
                        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                        ctypes.POINTER(_D3D11_MAPPED_SUBRESOURCE))(
            self._context, self._staging, 0, _D3D11_MAP_READ, 0, ctypes.byref(mapped))
        hr_int = int(hr)
        self.last_hr = hr_int
        if hr_int != 0:
            reason_code = self.device_removed_reason()
            if (hr_int & 0xFFFFFFFF) in _DEVICE_REMOVED_HRS or reason_code != 0:
                reason = reason_code if reason_code != 0 else None
                reason_s = f"0x{reason & 0xFFFFFFFF:08x}" if reason is not None else "unknown"
                raise D3D11DeviceRemovedError(
                    f"eye={getattr(self, 'eye', '?')}: Map 失败，D3D11 设备已丢失/重置 "
                    f"(hr=0x{hr_int & 0xFFFFFFFF:08x}, reason={reason_s})",
                    hr=hr_int,
                    reason=reason,
                )
            return None
        if not mapped.pData:
            return None
        # staging 可能已经是 GPU 缩过的尺寸，不能用源纹理的 desc。
        width, height = self._stage_size
        if size is not None and (width, height) == tuple(size):
            size = None            # GPU 已经到位，省掉 CPU 这一次 resize
        try:
            stride = int(mapped.RowPitch)
            buffer = (ctypes.c_ubyte * (stride * height)).from_address(mapped.pData)
            raw = np.frombuffer(buffer, dtype=np.uint8).reshape(height, stride // 4, 4)[:, :width]
            # 结果必须是新分配的数组：Unmap 之后那块内存就不属于我们了。
            # cv2.resize / cvtColor 都写入新缓冲区，满足这一点。
            if size is not None:
                raw = cv2.resize(raw, size, interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB if self._bgra else cv2.COLOR_RGBA2RGB)
        finally:
            _vtbl_call(self._context, _VTBL_CONTEXT_UNMAP, None, ctypes.c_void_p,
                       ctypes.c_uint)(self._context, self._staging, 0)

    def read(self) -> Any:
        """单眼取一帧。**双目不要连续调两次它**，用 :func:`read_stereo`。"""
        self.copy()
        return self.map_rgb()

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        handles: list[Any] = []
        for attr in ("_scratch_srv", "_scratch", "_staging", "_texture"):
            ptr = getattr(self, attr, None)
            setattr(self, attr, ctypes.c_void_p())
            handles.append(ptr)
        srv = getattr(self, "_srv", None)
        self._srv = ctypes.c_void_p()
        for ptr in handles:
            if _has_ptr(ptr):
                try:
                    _release(ptr)
                except Exception:  # noqa: BLE001 - 释放路径尽力而为，不阻断其余句柄清理
                    pass
        if _has_ptr(srv):
            comp = getattr(self, "_compositor", None)
            fn_table = getattr(comp, "function_table", None) if comp is not None else None
            rel_fn = getattr(fn_table, "releaseMirrorTextureD3D11", None) if fn_table is not None else None
            if callable(rel_fn):
                try:
                    # 按文档用 ReleaseMirrorTextureD3D11，而不是对 SRV 直接 Release。
                    rel_fn(srv)
                except Exception:  # noqa: BLE001 - 释放路径尽力而为
                    pass


def validate_stereo_eyes(left: Any, right: Any) -> None:
    """校验左右眼镜像纹理非同一底层纹理且 staging 尺寸一致（ST-8）。"""
    left_ptr = int(left.texture_ptr)
    right_ptr = int(right.texture_ptr)
    if left_ptr == right_ptr:
        raise RuntimeError(
            f"left/right MirrorEye share the same texture_ptr (0x{left_ptr:x})"
        )
    left_size = tuple(left._stage_size)
    right_size = tuple(right._stage_size)
    if left_size != right_size:
        raise RuntimeError(
            f"left/right MirrorEye _stage_size mismatch "
            f"(left={left_size}, right={right_size})"
        )


def _has_stereo_eye_metadata(eye: Any) -> bool:
    return (
        getattr(eye, "texture_ptr", None) is not None
        and getattr(eye, "_stage_size", None) is not None
    )


def _enqueue_stereo_copy(left: Any, right: Any) -> None:
    """优先两眼连着 ``snapshot`` 再 ``downsample``；旧桩缺少接口时退回 ``copy``。"""
    l_snap = getattr(left, "snapshot", None)
    r_snap = getattr(right, "snapshot", None)
    l_down = getattr(left, "downsample", None)
    r_down = getattr(right, "downsample", None)
    if callable(l_snap) and callable(r_snap) and callable(l_down) and callable(r_down):
        l_snap()
        r_snap()
        l_down()
        r_down()
        return
    left.copy()
    right.copy()


def read_stereo(left: MirrorEye, right: MirrorEye,
                size: tuple[int, int] | None = None) -> tuple[Any, Any]:
    """两眼**同一合成帧**的画面。

    逐眼 ``read()`` 时，左眼的 Map 会阻塞到 GPU 完成（整张 2880×1620 回读约
    37 ms），右眼的拷贝要等它之后才提交，两眼因此相隔约 3 个 90 Hz 合成帧。
    静止时看不出来；行走时实测每帧立体点从 1118 掉到 155（run2），剩下的点
    水平视差里还混着运动光流，导致尺度随深度系统性漂移。

    这里先让两眼连续 :meth:`~MirrorEye.snapshot`（开启 GPU 缩放时仅拷镜像到
    各自 ``_scratch`` 的 mip 0，不让左眼 ``GenerateMips`` 插在右眼抓拍前），
    再分别 :meth:`~MirrorEye.downsample`，最后统一 Map；若传入仅实现 ``copy``
    的旧桩则自动回退到连续 ``copy()``。
    """
    if _has_stereo_eye_metadata(left) and _has_stereo_eye_metadata(right):
        validate_stereo_eyes(left, right)
    _enqueue_stereo_copy(left, right)
    return left.map_rgb(size), right.map_rgb(size)


def create_device() -> tuple[Any, Any]:
    d3d11 = ctypes.WinDLL("d3d11")
    d3d11.D3D11CreateDevice.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint,
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    device, context, level = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_uint()
    hr = d3d11.D3D11CreateDevice(None, _D3D_DRIVER_TYPE_HARDWARE, None,
                                 _D3D11_CREATE_DEVICE_BGRA_SUPPORT, None, 0,
                                 _D3D11_SDK_VERSION, ctypes.byref(device),
                                 ctypes.byref(level), ctypes.byref(context))
    if hr != 0 or not device.value:
        raise RuntimeError(f"D3D11CreateDevice failed: hr=0x{hr & 0xFFFFFFFF:08x}")
    return device, context


def projection_intrinsics(system: Any, eye: int, out_size: tuple[int, int],
                          src_size: tuple[int, int]) -> tuple[float, float, float, float]:
    """``getProjectionRaw`` 的半角正切 → 源分辨率内参，再按输出尺寸缩放。返回 fx, fy, cx, cy。"""
    left_b, right_b, top_b, bottom_b = system.getProjectionRaw(eye)
    src_w, src_h = src_size
    sx, sy = out_size[0] / src_w, out_size[1] / src_h
    fx = src_w / (right_b - left_b) * sx
    fy = src_h / (bottom_b - top_b) * sy
    cx = src_w * (-left_b) / (right_b - left_b) * sx
    cy = src_h * (-top_b) / (bottom_b - top_b) * sy
    return fx, fy, cx, cy


__all__ = [
    "D3D11DeviceRemovedError",
    "MirrorDescChangedError",
    "MirrorEye",
    "create_device",
    "projection_intrinsics",
    "read_stereo",
    "validate_stereo_eyes",
]
