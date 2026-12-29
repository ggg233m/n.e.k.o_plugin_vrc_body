"""视觉只读 SteamVR 左眼。导航拥有镜像时，共享它已回读的 RGB。"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import time
from typing import Any, Callable


def vrchat_scene(compositor: Any) -> bool:
    """仅接收 VRChat 渲染的场景，无法确认时不把其它应用的画面交给视觉。"""
    try:
        pid = int(compositor.getCurrentSceneFocusProcess())
        if not pid:
            return False
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = wintypes.HANDLE
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            path = ctypes.create_unicode_buffer(1024)
            length = wintypes.DWORD(len(path))
            if not kernel.QueryFullProcessImageNameW(wintypes.HANDLE(handle), 0, path, ctypes.byref(length)):
                return False
            return os.path.basename(path.value).lower() == "vrchat.exe"
        finally:
            kernel.CloseHandle(wintypes.HANDLE(handle))
    except Exception:
        return False


class _LeftEye:
    """导航未运行时只读一只眼，缩放留在 CPU，不创建 GPU mip 链。"""

    def __init__(self) -> None:
        self.eye = self.device = self.context = self.vr = None

    def open(self) -> None:
        import openvr
        from .nav_sensors import _steamvr_preflight
        from .openvr_mirror import MirrorEye, create_device

        reason = _steamvr_preflight(openvr)
        if reason:
            raise RuntimeError(reason)
        system = openvr.init(openvr.VRApplication_Background)
        if system is None:
            raise RuntimeError("SteamVR 未就绪")
        self.vr = openvr
        left, right, _, _ = system.getProjectionRaw(openvr.Eye_Left)
        self.projection = (1.0 / (right - left), -left / (right - left))
        self.compositor = openvr.VRCompositor()
        self.overlay = openvr.VROverlay()
        self.device, self.context = create_device()
        self.eye = MirrorEye(self.compositor, self.device, self.context, openvr.Eye_Left)

    def read(self, width: int) -> Any:
        if self.overlay.isDashboardVisible() or not vrchat_scene(self.compositor):
            return None
        if self.eye.desc_changed():
            raise RuntimeError("左眼镜像分辨率变化，重建采集")
        w, h = self.eye.desc["Width"], self.eye.desc["Height"]
        size = (width, max(1, round(width * h / w))) if 0 < width < w else None
        self.eye.copy()
        return self.eye.map_rgb(size)

    def close(self) -> None:
        from .d3d11 import _release
        try:
            if self.eye is not None:
                self.eye.close()
        finally:
            _release(self.context)
            _release(self.device)
            if self.vr is not None:
                self.vr.shutdown()


class OpenVRFrameSource:
    name = "openvr_left"

    def __init__(self, navigator: Callable[[], Any], lock: Any, *, clock=time.perf_counter) -> None:
        self._navigator = navigator
        self._lock = lock
        self._clock = clock
        self._solo: _LeftEye | None = None
        self._closed = False
        self._retry_at = 0.0
        self._mode = "waiting"
        self._reason = "awaiting_first_frame"
        self.captured_at: float | None = None

    def release_solo(self) -> None:
        with self._lock:
            solo, self._solo = self._solo, None
            if solo is not None:
                solo.close()

    def read(self) -> Any:
        with self._lock:
            if self._closed:
                return None
            nav = self._navigator()
            now = self._clock()
            try:
                if nav.running:
                    self._mode = "shared"
                    sample = nav.vision_sample()
                    if sample is None or not 0 <= now - sample[0] <= nav.cfg.stereo_stale_s:
                        self._reason = "no_recent_vrchat_frame"
                        return None
                    at, frame, projection = sample
                else:
                    self._mode = "left_only"
                    if now < self._retry_at:
                        return None
                    if self._solo is None:
                        self._solo = _LeftEye()
                        self._solo.open()
                    at = self._clock()
                    frame = self._solo.read(nav.cfg.capture_width)
                    projection = self._solo.projection
                    if frame is None:
                        self._reason = "no_visible_vrchat_scene"
                        return None
                if self.captured_at is not None and at <= self.captured_at:
                    return None
                # 只冻结视觉侧的视图，不修改建图线程持有的数组。
                from .openvr_mirror import LeftEyeRGB
                view = frame.view(LeftEyeRGB)
                view.projection = projection
                view.flags.writeable = False
                self.captured_at = at
                self._reason = ""
                return view
            except Exception as exc:
                self._reason = str(exc)[:256]
                self._retry_at = self._clock() + 2.0
                self.release_solo()
                return None

    def status(self) -> dict[str, Any]:
        return {"name": self.name, "mode": self._mode, "available": not self._closed and not self._reason,
                "reason": self._reason, "window_obscured": bool(self._reason)}

    @property
    def unavailable_reason(self) -> str:
        return self._reason

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self.release_solo()
