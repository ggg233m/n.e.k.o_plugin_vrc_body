"""OpenVR 与离线采集工具共用的 D3D11 / COM 定义。"""
from __future__ import annotations

import ctypes
import uuid
from ctypes import wintypes
from typing import Any

#: ID3D11Texture2D
_IID_ID3D11TEXTURE2D = "6f15aaf2-d208-4e89-9ab4-489535d34f9c"
#: IDXGIDevice
_IID_IDXGIDEVICE = "54ec77fa-1377-44e6-8c32-88fd5f44c84c"

_D3D_DRIVER_TYPE_HARDWARE = 1
_D3D11_CREATE_DEVICE_BGRA_SUPPORT = 0x20
_D3D11_SDK_VERSION = 7
_D3D11_USAGE_STAGING = 3
_D3D11_CPU_ACCESS_READ = 0x20000
_D3D11_MAP_READ = 1
_DXGI_FORMAT_B8G8R8A8_UNORM = 87

# ID3D11Device / ID3D11DeviceContext 的 vtable 槽位。这些序号由接口定义固定，
# 不随驱动或 Windows 版本变化。
_VTBL_QUERY_INTERFACE = 0
_VTBL_RELEASE = 2
_VTBL_CREATE_TEXTURE2D = 5
_VTBL_CONTEXT_MAP = 14
_VTBL_CONTEXT_UNMAP = 15
_VTBL_CONTEXT_COPY_RESOURCE = 47


class _D3D11_TEXTURE2D_DESC(ctypes.Structure):
    _fields_ = [
        ("Width", ctypes.c_uint),
        ("Height", ctypes.c_uint),
        ("MipLevels", ctypes.c_uint),
        ("ArraySize", ctypes.c_uint),
        ("Format", ctypes.c_uint),
        ("SampleDescCount", ctypes.c_uint),
        ("SampleDescQuality", ctypes.c_uint),
        ("Usage", ctypes.c_uint),
        ("BindFlags", ctypes.c_uint),
        ("CPUAccessFlags", ctypes.c_uint),
        ("MiscFlags", ctypes.c_uint),
    ]


class _D3D11_MAPPED_SUBRESOURCE(ctypes.Structure):
    _fields_ = [
        ("pData", ctypes.c_void_p),
        ("RowPitch", ctypes.c_uint),
        ("DepthPitch", ctypes.c_uint),
    ]


def _vtbl_call(ptr: Any, index: int, restype: Any, *argtypes: Any) -> Any:
    """取 COM 对象 vtable 第 ``index`` 项并包成可调用对象。"""
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.CFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[index])


def _query_interface(ptr: Any, iid_str: str) -> Any:
    """COM QueryInterface。失败时返回 ``None`` 而不是抛异常。"""
    iid = (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(iid_str).bytes_le)
    out = ctypes.c_void_p()
    call = _vtbl_call(
        ptr,
        _VTBL_QUERY_INTERFACE,
        ctypes.c_long,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )
    if call(ptr, ctypes.byref(iid), ctypes.byref(out)) != 0:
        return None
    return out


def _release(ptr: Any) -> None:
    if not ptr:
        return
    try:
        _vtbl_call(ptr, _VTBL_RELEASE, ctypes.c_ulong)(ptr)
    except Exception:
        pass
